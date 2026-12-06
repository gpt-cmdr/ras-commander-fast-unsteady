"""Compare every result HDF of two release-parity runs.

Usage: python -I harness/tree_compare.py <reference run dir> <candidate run dir> <report.json>

Each *.hdf under the reference must exist in the candidate at the same relative path. A pair
passes when the files are byte-identical, or when every HDF5 object (groups, datasets and
attributes) is bitwise equal, with one exception: the compute-message text dataset
(`.../Compute Messages (text)`) is compared as decoded text, with trailing NUL or space padding
stripped and the volatile `Engine wall time (s): ...` line masked. That dataset may therefore
differ in its fixed-length storage width (a wall time that gains a digit widens the string);
any other change in it, and any change anywhere else, is reported as DIFFERS.

Exit code 0 when every pair passes and nothing is missing, 1 otherwise.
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
WALL_MASK = b"Engine wall time (s): <volatile>"


def normalise_messages(text: bytes) -> bytes:
    """Compute-message text with storage padding stripped and the wall-time line masked."""
    return WALL.sub(WALL_MASK, text.rstrip(b"\0 "))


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
    return (a.tobytes(), a.dtype.str, a.shape)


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
            if key not in ta or key not in tb:
                diffs.append(f"missing {key}")
                continue
            x, y = ta[key], tb[key]
            if isinstance(x, h5py.Dataset) != isinstance(y, h5py.Dataset):
                diffs.append(f"kind {key}")
                continue
            if isinstance(x, h5py.Dataset):
                vx, vy = x[()], y[()]
                if key.endswith(MESSAGES_SUFFIX):
                    same = raw(vx) == raw(vy) or messages_equal(vx, vy)
                else:
                    same = raw(vx) == raw(vy)
                if not same:
                    diffs.append(f"data {key}")
            for name in sorted(set(x.attrs) | set(y.attrs)):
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
    ref, cand, out = Path(argv[1]), Path(argv[2]), Path(argv[3])
    rows = []
    for r in sorted(ref.rglob("*.hdf")):
        rel = r.relative_to(ref)
        row = {"file": rel.as_posix(), **classify(r, cand / rel)}
        rows.append(row)
        print(row["status"], row["file"], *row.get("diffs", [])[:3], flush=True)
    extra = sorted(
        p.relative_to(cand).as_posix()
        for p in cand.rglob("*.hdf")
        if not (ref / p.relative_to(cand)).exists()
    )
    ok = all(r["status"] in (BYTES_IDENTICAL, WALL_ONLY) for r in rows)
    summary = {
        "reference": str(ref),
        "candidate": str(cand),
        "files": len(rows),
        "all_bitwise": ok,
        "counts": {s: sum(r["status"] == s for r in rows) for s in {r["status"] for r in rows}},
        "extra_in_candidate": extra,
        "rows": rows,
    }
    out.write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("files", "all_bitwise", "counts", "extra_in_candidate")}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
