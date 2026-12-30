"""Compare every result HDF of two release-parity runs.

Usage: python -I harness/tree_compare.py <reference run dir> <candidate run dir> <report.json>

Each *.hdf under the reference must exist in the candidate at the same relative path. A pair
passes when the files are byte-identical, or when every HDF5 object (groups, datasets and
attributes) is bitwise equal, with one exception: the compute-message text dataset
(`.../Compute Messages (text)`) is compared as decoded text, with trailing NUL or space padding
stripped, the deterministic solver/provenance banner lines at its head removed, and the
volatile `Engine wall time (s): ...` line masked. Attributes named `Fast Unsteady *` (the
engine's permanent solver/tier/provenance record) are likewise ignored: native HEC-RAS and
older builds write none of them. That dataset may therefore
differ in its fixed-length storage width (a wall time that gains a digit widens the string);
any other change in it, and any change anywhere else, is reported as DIFFERS.

That line is the whole list of allowed differences. docs/results-schema.md ("Repeated runs")
documents it, and crates/fast-unsteady-cli/tests/solve_repeat.rs checks that repeated solves
differ in nothing else.

The gate fails closed. Exit code 0 only when at least one file was compared, every pair passes,
and the reference and candidate hold the same *.hdf files (none missing from, none extra in the
candidate); 1 for any difference, missing or extra file. When either argument is not an existing
directory, or the reference holds no *.hdf, the tool exits 2 and still writes a report with
`all_bitwise: false` and the reason in `error`. Reports record both run directories as absolute
paths.
"""

import hashlib
import json
import re
import sys
from pathlib import Path

BYTES_IDENTICAL = "bytes-identical"
WALL_ONLY = "bitwise (volatile wall-time line only)"
DIFFERS = "DIFFERS"
MISSING = "MISSING"

# The only dataset whose text is normalised before comparison.
MESSAGES_SUFFIX = "Compute Messages (text)"
WALL = re.compile(rb"^Engine wall time \(s\): [^\r\n]*", re.M)
# The deterministic solver/provenance banner the engine prepends (docs/results-schema.md).
# It records which solver and tier ran, not hydraulics; a native or older reference has no
# banner, so its lines are stripped before comparison like the wall-time line.
BANNER = re.compile(
    rb"^(?:\[ras-commander-fast-unsteady [^\r\n]*)\r?\n"
    rb"(?:\*\*\* EXPERIMENTAL / UNQUALIFIED RUN \*\*\*[^\r\n]*\r?\n)?"
)
# Permanent engine provenance attributes on Results/Unsteady; native writes none of them.
METADATA_ATTR_PREFIX = "Fast Unsteady "
# Metadata datasets under Results/Summary: the RTF twin of the compared text dataset and the
# zero-time process table. Derived from compared content; native and older builds differ.
METADATA_DATASETS = {
    "Results/Summary/Compute Messages (rtf)",
    "Results/Summary/Compute Processes",
}
WALL_MASK = b"Engine wall time (s): <volatile>"


def normalise_messages(text: bytes) -> bytes:
    """Compute-message text with padding and the provenance banner stripped, wall time masked."""
    return WALL.sub(WALL_MASK, BANNER.sub(b"", text.rstrip(b"\0 "), count=1))


def _message_items(value):
    """The text items of a compute-message dataset value, as bytes (scalar or array)."""
    import numpy as np

    a = np.asarray(value)
    if a.dtype.kind not in "SOU":
        return None
    items = []
    for x in a.ravel():
        if isinstance(x, bytes):
            items.append(x)
        elif isinstance(x, str):
            items.append(x.encode("utf-8"))
        else:
            return None
    return a.shape, items


def messages_equal(x, y) -> bool:
    """True when two compute-message values hold the same text after normalisation."""
    ix, iy = _message_items(x), _message_items(y)
    if ix is None or iy is None:
        return False
    (sx, tx), (sy, ty) = ix, iy
    return sx == sy and [normalise_messages(t) for t in tx] == [
        normalise_messages(t) for t in ty
    ]


def raw(value):
    """A strict, storage-level key: bytes, dtype and shape."""
    import numpy as np

    a = np.asarray(value)
    if a.dtype.kind == "O":
        flat = [x if isinstance(x, bytes) else str(x).encode("utf-8") for x in a.ravel()]
        return (b"\0".join(flat), a.dtype.str, a.shape)
    # The full dtype, not dtype.str: a compound dtype's str holds only its record size, so a
    # field rename with the same bytes and shape would otherwise compare equal.
    return (a.tobytes(), a.dtype, a.shape)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def h5_diff(a: Path, b: Path):
    """(object count, differences) between two HDF5 files."""
    import h5py

    def objects(f):
        out = {"/": f}
        f.visititems(lambda name, obj: out.__setitem__(name, obj))
        return out

    diffs = []
    with h5py.File(a, "r") as fa, h5py.File(b, "r") as fb:
        ta, tb = objects(fa), objects(fb)
        for key in sorted(set(ta) | set(tb)):
            if key in METADATA_DATASETS:
                continue
            if key not in ta or key not in tb:
                diffs.append(f"missing {key}")
                continue
            x, y = ta[key], tb[key]
            if isinstance(x, h5py.Dataset) != isinstance(y, h5py.Dataset):
                diffs.append(f"kind {key}")
                continue
            if isinstance(x, h5py.Dataset):
                vx, vy = x[()], y[()]
                if key.rsplit("/", 1)[-1] == MESSAGES_SUFFIX:
                    same = raw(vx) == raw(vy) or messages_equal(vx, vy)
                else:
                    same = raw(vx) == raw(vy)
                if not same:
                    diffs.append(f"data {key}")
            for name in sorted(set(x.attrs) | set(y.attrs)):
                if name.startswith(METADATA_ATTR_PREFIX):
                    continue
                if name not in x.attrs or name not in y.attrs:
                    diffs.append(f"attr-missing {key}@{name}")
                elif raw(x.attrs[name]) != raw(y.attrs[name]):
                    diffs.append(f"attr {key}@{name}")
    return len(ta), diffs


def classify(reference: Path, candidate: Path) -> dict:
    """One comparison row for a reference file and its candidate."""
    row = {}
    if not candidate.exists():
        row["status"] = MISSING
    elif sha(reference) == sha(candidate):
        row["status"] = BYTES_IDENTICAL
    else:
        count, diffs = h5_diff(reference, candidate)
        row["objects"] = count
        row["status"] = WALL_ONLY if not diffs else DIFFERS
        row["diffs"] = diffs[:20]
    return row


def main(argv) -> int:
    if len(argv) != 4:
        print(__doc__)
        return 2
    # Absolute paths, so a report can be audited without knowing the working directory.
    ref, cand, out = (Path(a).resolve() for a in argv[1:4])

    def refuse(reason: str) -> int:
        print(f"error: {reason}", file=sys.stderr)
        failed = {
            "reference": str(ref),
            "candidate": str(cand),
            "files": 0,
            "all_bitwise": False,
            "error": reason,
        }
        try:
            out.write_text(json.dumps(failed, indent=1))
        except OSError as e:
            print(f"error: could not write {out}: {e}", file=sys.stderr)
        return 2

    for label, path in (("reference", ref), ("candidate", cand)):
        if not path.is_dir():
            what = "is not a directory" if path.exists() else "does not exist"
            return refuse(f"{label} run directory {what}: {path}")
    references = sorted(ref.rglob("*.hdf"))
    if not references:
        return refuse(f"reference run directory holds no *.hdf files: {ref}")
    candidates = sorted(cand.rglob("*.hdf"))
    rows = []
    for r in references:
        rel = r.relative_to(ref)
        row = {"file": rel.as_posix(), **classify(r, cand / rel)}
        rows.append(row)
        print(row["status"], row["file"], *row.get("diffs", [])[:3], flush=True)
    extra = sorted(
        p.relative_to(cand).as_posix()
        for p in candidates
        if not (ref / p.relative_to(cand)).exists()
    )
    missing = [r["file"] for r in rows if r["status"] == MISSING]
    # Fail closed: nothing compared, a file missing or extra, or any pair differing.
    ok = (
        bool(rows)
        and not extra
        and not missing
        and len(references) == len(candidates)
        and all(r["status"] in (BYTES_IDENTICAL, WALL_ONLY) for r in rows)
    )
    if extra or missing:
        print(
            f"error: file sets differ: {len(missing)} missing in candidate, "
            f"{len(extra)} extra in candidate",
            file=sys.stderr,
        )
    summary = {
        "reference": str(ref),
        "candidate": str(cand),
        "files": len(rows),
        "reference_files": len(references),
        "candidate_files": len(candidates),
        "all_bitwise": ok,
        "counts": {s: sum(r["status"] == s for r in rows) for s in {r["status"] for r in rows}},
        "missing_in_candidate": missing,
        "extra_in_candidate": extra,
        "rows": rows,
    }
    out.write_text(json.dumps(summary, indent=1))
    keys = ("files", "reference_files", "candidate_files", "all_bitwise", "counts",
            "missing_in_candidate", "extra_in_candidate")
    print(json.dumps({k: summary[k] for k in keys}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
