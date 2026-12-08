"""Compare a candidate result HDF with a baseline (HEC-RAS or fast-unsteady) on the parity ladder.

Levels (README "Parity ladder"):

- L1 bitwise: every dataset under ``Results/Unsteady`` in the baseline exists in the candidate
  with the same shape and dtype and identical bytes, and every ``Results/Unsteady/Summary``
  attribute (except the run-clock attributes) is identical.
- L2 engineering: max |dWSE| <= --wse-tol (default 0.01 ft) on every water-surface time series,
  max |dQ| <= --flow-rel-tol x max |Q_baseline| on every flow time series, no NaN mismatches in
  either, and the candidate's volume-accounting error no larger in magnitude than the baseline's
  plus --volume-tol (acre-ft). For each 2D area, a cell is wet at a saved time when its water
  surface exceeds the cell minimum elevation by more than --wet-depth-tol (default 0.001 ft).
  L2 fails on any wet/dry disagreement that the WSE tolerance cannot explain (|dWSE| >
  --wse-tol at that cell and time). The check is "n/a" for 1D-only results, and for 2D areas
  without a saved cell minimum elevation.
- Proposed SWE-ELM L3: compare distributions and hydraulic outcomes against the aligned
  native eight-core versus one-core evidence using --swe-native-8. The strict wet/dry count
  (any positive-depth change on physical cells) is reported as an ungated metric.

The dataset and attribute comparison logic is reused from the native-baseline noise-floor script.

Usage:
    python harness/compare.py --baseline NATIVE.p04.hdf --candidate RUST.p04.hdf \\
        --out-dir reports/JH_p04 [--label JH_p04] [--noise-floor "bitwise (1D FD)"]

Writes ``report.json`` and ``report.md`` to --out-dir and prints the verdict. Exit code 0 when
the candidate reaches at least --require (default: none, so any verdict exits 0), 1 otherwise.
Requires numpy and h5py.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = "Results/Unsteady"
SUMMARY = "Results/Unsteady/Summary"
VOLUME = "Results/Unsteady/Summary/Volume Accounting"
TS = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series"
PLACEHOLDER_ATTR = "Fast Unsteady Placeholder"
# Written on Results/Unsteady by every fast-unsteady result file; HEC-RAS never writes it.
PRODUCER_ATTR = "Fast Unsteady Producer"
# Attributes that record the run clock; they differ between any two native runs.
VOLATILE_ATTRS = {"Run Time Window", "Computation Time Total", "Computation Time DSS"}


def result_source(unsteady) -> str:
    """Name the program that wrote a result file: "fast-unsteady" or "HEC-RAS"."""
    if unsteady is None:
        return "unknown"
    return "fast-unsteady" if PRODUCER_ATTR in unsteady.attrs else "HEC-RAS"


def category(path: str) -> str:
    n = path.lower()
    leaf = n.rsplit("/", 1)[-1]
    if "volume accounting" in n or leaf.startswith("volume") or "cell volume" in leaf:
        return "volume"
    if "face" in leaf and "velocity" in leaf:
        return "face velocity"
    if "face" in leaf and "flow" in leaf:
        return "face flow"
    if leaf.startswith("face") or " face " in leaf:
        return "face other"
    # Cell indices, solver corrections and error estimates are not stage series.
    if leaf.endswith(" cell") or "correction" in leaf or "error" in leaf:
        return "other"
    if "water surface" in leaf or "stage" in leaf or "wsel" in leaf:
        return "wse"
    if "velocity" in leaf:
        return "velocity"
    if "flow" in leaf:
        return "flow"
    if "depth" in leaf:
        return "depth"
    if "time" in leaf or "date" in leaf:
        return "time"
    return "other"


def walk(f: h5py.File, root: str = ROOT) -> dict:
    out = {}
    if root not in f:
        return out

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            out[f"{root}/{name}"] = obj

    f[root].visititems(visit)
    return out


def walk_attrs(f: h5py.File, root: str = SUMMARY) -> dict:
    out = {}
    if root not in f:
        return out

    def add(name, obj):
        for k, val in obj.attrs.items():
            out[f"{name}@{k}"] = val

    add(root, f[root])
    f[root].visititems(lambda n, o: add(f"{root}/{n}", o))
    return out


def cmp_ds(a: h5py.Dataset, b: h5py.Dataset) -> dict:
    r = {"shape_a": list(a.shape), "shape_b": list(b.shape), "dtype_a": str(a.dtype),
         "dtype_b": str(b.dtype)}
    if a.shape != b.shape or a.dtype != b.dtype:
        r["status"] = "shape/dtype differ"
        r["bitwise"] = False
        return r
    x, y = a[()], b[()]
    xb = np.ascontiguousarray(x).view(np.uint8) if x.size else np.array([], np.uint8)
    yb = np.ascontiguousarray(y).view(np.uint8) if y.size else np.array([], np.uint8)
    r["bitwise"] = bool(xb.shape == yb.shape and np.array_equal(xb, yb))
    r["n"] = int(x.size)
    if x.dtype.kind in "fiu" and x.size:
        xf, yf = x.astype(np.float64), y.astype(np.float64)
        fin = np.isfinite(xf) & np.isfinite(yf)
        nan_mismatch = int(np.sum(np.isnan(xf) != np.isnan(yf)))
        d = np.where(fin, np.abs(xf - yf), 0.0)
        r["max_abs"] = float(d.max())
        r["n_diff"] = int(np.sum(d > 0)) + nan_mismatch
        r["nan_mismatch"] = nan_mismatch
        r["candidate_all_nan"] = bool(np.isnan(yf).all()) if y.dtype.kind == "f" else False
        finite_a = xf[np.isfinite(xf)]
        r["max_abs_baseline"] = float(np.abs(finite_a).max()) if finite_a.size else 0.0
        if r["n_diff"] and x.ndim >= 2:
            bad = (d > 0) | (np.isnan(xf) != np.isnan(yf))
            rows = np.where(bad.reshape(x.shape[0], -1).any(axis=1))[0]
            r["first_diff_row"] = int(rows[0]) if len(rows) else None
        r["status"] = "numeric"
    else:
        r["status"] = "non-numeric"
        if not r["bitwise"] and x.dtype.kind == "S":
            idx = int(np.argmax(np.asarray(x).ravel() != np.asarray(y).ravel()))
            r["first_diff"] = {"index": idx, "baseline": np.asarray(x).ravel()[idx].decode("latin-1"),
                               "candidate": np.asarray(y).ravel()[idx].decode("latin-1")}
    return r


def _scalar(v):
    a = np.asarray(v)
    if a.dtype.kind in "fiu" and a.size == 1:
        return float(a.ravel()[0])
    if isinstance(v, bytes):
        return v.decode("latin-1")
    if a.dtype.kind == "S":
        return [s.decode("latin-1") for s in a.ravel()]
    return str(v)


def cmp_attrs(fa: h5py.File, fb: h5py.File) -> list:
    A, B = walk_attrs(fa), walk_attrs(fb)
    rows = []
    for k in sorted(set(A) | set(B)):
        name = k.rsplit("@", 1)[-1]
        if k not in A or k not in B:
            rows.append({"attr": k, "status": "only in " + ("baseline" if k in A else "candidate"),
                         "bitwise": False, "volatile": name in VOLATILE_ATTRS})
            continue
        va, vb = A[k], B[k]
        same = np.asarray(va).tobytes() == np.asarray(vb).tobytes() and \
            np.asarray(va).dtype == np.asarray(vb).dtype
        row = {"attr": k, "baseline": _scalar(va), "candidate": _scalar(vb), "bitwise": bool(same),
               "volatile": name in VOLATILE_ATTRS}
        if isinstance(row["baseline"], float) and isinstance(row["candidate"], float):
            row["abs_diff"] = abs(row["baseline"] - row["candidate"])
        rows.append(row)
    return rows


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def volume_error(f: h5py.File):
    g = f.get(VOLUME)
    if g is None or "Error" not in g.attrs:
        return None
    return float(np.asarray(g.attrs["Error"]).ravel()[0])


AREAS = "Geometry/2D Flow Areas"


def wet_dry_extent(fa: h5py.File, fb: h5py.File, wet_tol: float, wse_tol: float) -> dict:
    """Compare 2D wet/dry extent from saved cell water surfaces and cell minimum elevations."""
    areas, skipped = [], []
    group = fa.get(TS + "/2D Flow Areas")
    for name in sorted(group.keys()) if isinstance(group, h5py.Group) else []:
        path = f"{TS}/2D Flow Areas/{name}/Water Surface"
        bottom = fa.get(f"{AREAS}/{name}/Cells Minimum Elevation")
        if path not in fa or path not in fb or bottom is None:
            skipped.append(name)
            continue
        a, b = fa[path][()], fb[path][()]
        if a.shape != b.shape or a.ndim != 2:
            skipped.append(name)
            continue
        z = np.asarray(bottom[()], dtype=np.float64).ravel()
        n = min(z.size, a.shape[1])
        z, a, b = z[:n], a[:, :n].astype(np.float64), b[:, :n].astype(np.float64)
        valid = np.isfinite(z)[None, :] & np.isfinite(a) & np.isfinite(b)
        wet_a, wet_b = (a - z) > wet_tol, (b - z) > wet_tol
        disagree = valid & (wet_a != wet_b)
        unexplained = disagree & (np.abs(a - b) > wse_tol)
        areas.append({
            "area": name, "cell_times": int(valid.sum()),
            "wet_baseline": int((valid & wet_a).sum()), "wet_candidate": int((valid & wet_b).sum()),
            "disagreements": int(disagree.sum()), "unexplained": int(unexplained.sum()),
        })
    if not areas:
        return {"status": "n/a (no 2D cell minimum elevation)" if skipped else "n/a (no 2D areas)",
                "areas": [], "skipped": skipped}
    total = sum(r["disagreements"] for r in areas)
    bad = sum(r["unexplained"] for r in areas)
    status = (f"{total} disagreement(s), {bad} beyond the WSE tolerance, over "
              f"{sum(r['cell_times'] for r in areas)} cell-times in {len(areas)} area(s)")
    return {"status": status, "disagreements": total, "unexplained": bad, "areas": areas,
            "skipped": skipped, "wet_depth_ft": wet_tol}


def compare_2d_wet_dry(fa: h5py.File, fb: h5py.File) -> dict[str, int]:
    """Count changed wet/dry cell-time pairs on the physical Base Output mesh."""
    geometry = "Geometry/2D Flow Areas"
    output = f"{TS}/2D Flow Areas"
    if output not in fa or output not in fb:
        raise ValueError("missing 2D Base Output time series")
    for key in ("Time", "Time Date Stamp"):
        path = f"{TS}/{key}"
        if path not in fa and path not in fb and key == "Time Date Stamp":
            continue
        if path not in fa or path not in fb or not np.array_equal(fa[path][()], fb[path][()]):
            raise ValueError(f"2D output time axes differ at {key}")

    def counts(file):
        records = file[f"{geometry}/Attributes"]
        return {
            row["Name"].decode("utf-8").rstrip("\x00 "): int(row["Cell Count"])
            for row in records
            if int(row["Cell Count"]) > 0
        }

    physical = counts(fa)
    if not physical or physical != counts(fb):
        raise ValueError("2D physical cell counts differ or are unavailable")

    mismatches = {}
    for area, cells in physical.items():
        wse = f"{output}/{area}/Water Surface"
        a, b = fa[wse], fb[wse]
        if (a.ndim != 2 or a.shape != b.shape or a.shape[1] < cells
                or a.shape[0] != fa[f"{TS}/Time"].shape[0]):
            raise ValueError(f"{area}: 2D water-surface dimensions differ or omit physical cells")
        bed = f"{geometry}/{area}/Cells Minimum Elevation"
        minimum = fa[bed][:cells].ravel()
        if (minimum.shape != (cells,) or not np.isfinite(minimum).all()
                or not np.array_equal(minimum, fb[bed][:cells].ravel())):
            raise ValueError(f"{area}: physical cell minimum elevations differ or are unavailable")
        center = f"{geometry}/{area}/Cells Center Coordinate"
        if not np.array_equal(fa[center][:cells], fb[center][:cells]):
            raise ValueError(f"{area}: physical cell coordinates differ")

        changed = 0
        for start in range(0, a.shape[0], 32):
            x = a[start:start + 32, :cells]
            y = b[start:start + 32, :cells]
            if np.isinf(x).any() or np.isinf(y).any():
                raise ValueError(f"{area}: infinite physical-cell water surface")
            wet_a = np.isfinite(x) & (x > minimum)
            wet_b = np.isfinite(y) & (y > minimum)
            changed += int(np.count_nonzero(wet_a != wet_b))
        mismatches[area] = changed
    return mismatches


def _l3_field(delta: np.ndarray) -> dict:
    """Summarize a signed difference while leaving isolated maxima visible."""
    if delta.size == 0:
        raise ValueError("empty L3 comparison population")
    absolute = np.abs(delta)
    p95, p99, p999 = np.quantile(absolute, [0.95, 0.99, 0.999])
    stats = {
        "samples": int(delta.size),
        "abs_bias": float(abs(delta.mean())),
        "mae": float(absolute.mean()),
        "rmse": float(np.sqrt(np.mean(delta * delta))),
        "p95_abs": float(p95),
        "p99_abs": float(p99),
        "p99_9_abs": float(p999),
        "max_abs": float(absolute.max()),
    }
    return stats


def _l3_array(files, path: str, identical: bool = False, selection=()) -> list[np.ndarray]:
    arrays = [f[path][selection] for f in files]
    if any(a.shape != arrays[0].shape or a.dtype != arrays[0].dtype for a in arrays[1:]):
        raise ValueError(f"L3 shape or dtype differs at {path}")
    if identical and any(not np.array_equal(arrays[0], a) for a in arrays[1:]):
        raise ValueError(f"L3 input differs at {path}")
    if np.issubdtype(arrays[0].dtype, np.number) and not all(np.isfinite(a).all() for a in arrays):
        raise ValueError(f"L3 nonfinite values at {path}")
    return arrays


def compare_swe_l3(baseline: Path, cross_core: Path, candidate: Path) -> dict:
    """Apply the proposed SWE-ELM envelope using one native cross-core pair."""
    geometry = "Geometry/2D Flow Areas"
    output = f"{TS}/2D Flow Areas"
    peaks = f"{TS.rsplit('/', 1)[0]}/Summary Output/2D Flow Areas"
    params = "Plan Data/Plan Parameters"
    plan = "Plan Data/Plan Information"
    checks = []

    def check(name, native, rust, gated=True):
        checks.append({"metric": name, "native_8_vs_1": native, "candidate_vs_1": rust,
                       "gated": gated, "pass": rust <= native if gated else None})

    def field(name, native, rust):
        reference = _l3_field(native)
        measured = _l3_field(rust)
        for metric in reference:
            check(f"{name}/{metric}", reference[metric], measured[metric],
                  metric not in {"samples", "max_abs"})

    with h5py.File(baseline, "r") as fa, h5py.File(cross_core, "r") as fb, h5py.File(candidate, "r") as fc:
        files = (fa, fb, fc)
        for path in ("Plan Filename", "Geometry Filename", "Flow Filename", "Simulation Start Time",
                     "Simulation End Time", "Base Output Interval", "Computation Time Step Base"):
            if any(f[plan].attrs[path] != fa[plan].attrs[path] for f in files[1:]):
                raise ValueError(f"L3 plan differs at {path}")
        for f in files:
            if f.attrs["Units System"] != b"US Customary":
                raise ValueError("SWE L3 proposal requires US Customary data")
            if f[SUMMARY].attrs["Solution"] != b"Unsteady Finished Successfully":
                raise ValueError("SWE L3 proposal requires completed solutions")
            if not np.all(f[params].attrs["2D Equation Set"] == b"SWE-ELM"):
                raise ValueError("SWE L3 proposal requires SWE-ELM for all flow areas")
        native_cores = [int(f[SUMMARY].attrs["Maximum number of cores"]) for f in (fa, fb)]
        if native_cores != [1, 8] or fa.attrs["File Version"] != fb.attrs["File Version"]:
            raise ValueError("SWE L3 proposal requires one-core and eight-core native runs of the same build")
        if any(sorted(f[output]) != sorted(fa[output]) for f in files[1:]):
            raise ValueError("L3 Base Output flow areas differ")
        times = _l3_array(files, f"{TS}/Time", identical=True)[0]
        _l3_array(files, f"{TS}/Time Date Stamp", identical=True)
        if times.ndim != 1 or times.size < 2 or not np.all(np.diff(times) > 0):
            raise ValueError("L3 Base Output times must be strictly increasing")
        area_records = [{row["Name"].decode().rstrip("\x00 "): int(row["Cell Count"])
                         for row in f[f"{geometry}/Attributes"]} for f in files]
        if not area_records[0] or any(a != area_records[0] for a in area_records[1:]):
            raise ValueError("L3 physical cell counts differ or are unavailable")

        for area, cells in sorted(area_records[0].items()):
            if cells <= 0 or area not in fa[output]:
                raise ValueError(f"{area}: L3 comparison requires a physical 2D area with saved results")
            base = f"{geometry}/{area}"
            _l3_array(files, f"{base}/Cells Center Coordinate", identical=True, selection=slice(cells))
            _l3_array(files, f"{base}/FacePoints Coordinate", identical=True)
            _l3_array(files, f"{base}/Faces FacePoint Indexes", identical=True)
            bed = _l3_array(files, f"{base}/Cells Minimum Elevation", identical=True,
                            selection=slice(cells))[0].ravel()
            area_ft2 = _l3_array(files, f"{base}/Cells Surface Area", identical=True,
                                 selection=slice(cells))[0].ravel()
            if bed.shape != (cells,) or area_ft2.shape != (cells,) or np.any(area_ft2 <= 0):
                raise ValueError(f"{area}: invalid L3 physical cell elevations or surface areas")

            stage = _l3_array(files, f"{output}/{area}/Water Surface", selection=(slice(None), slice(cells)))
            velocity = _l3_array(files, f"{output}/{area}/Face Velocity")
            face_count = fa[f"{base}/Faces FacePoint Indexes"].shape[0]
            if (stage[0].ndim != 2 or stage[0].shape[0] != times.size or stage[0].shape[1] != cells
                    or velocity[0].shape != (times.size, face_count)):
                raise ValueError(f"{area}: invalid L3 Base Output dimensions")
            a, b, c = [z[:, :cells].astype(np.float64) for z in stage]
            wet_a, wet_b, wet_c = a > bed, b > bed, c > bed
            # The two native runs determine the reference population.
            # Candidate-only wetting is covered by the inundation checks.
            wet = wet_a | wet_b
            field(f"{area}/wse_ft", (b - a)[wet], (c - a)[wet])
            a_v, b_v, c_v = (v.astype(np.float64) for v in velocity)
            field(f"{area}/face_velocity_ft_s", b_v - a_v, c_v - a_v)

            maximum = _l3_array(files, f"{peaks}/{area}/Maximum Water Surface",
                                selection=(slice(None), slice(cells)))
            if maximum[0].ndim != 2 or maximum[0].shape[0] != 2 or maximum[0].shape[1] != cells:
                raise ValueError(f"{area}: invalid L3 maximum water-surface dimensions")
            p1, p8, pc = [p[:, :cells].astype(np.float64) for p in maximum]
            flooded = [(p[0] > bed) | wet_grid.any(axis=0)
                       for p, wet_grid in zip((p1, p8, pc), (wet_a, wet_b, wet_c))]
            common = flooded[0] & flooded[1]
            for p, mask in zip((p1, p8, pc), flooded):
                if np.any(p[1, mask] < 0) or np.any(p[1, mask] > times[-1] + np.spacing(np.float32(times[-1]))):
                    raise ValueError(f"{area}: peak time outside the common simulation window")
            check(f"{area}/missing_native_peak_cells", 0, int(np.count_nonzero(common & ~flooded[2])))
            field(f"{area}/peak_stage_ft", (p8[0] - p1[0])[common], (pc[0] - p1[0])[common])
            field(f"{area}/peak_timing_s", ((p8[1] - p1[1])[common]) * 86400,
                  ((pc[1] - p1[1])[common]) * 86400)
            # Compare the peak of the area-wide stage envelope, using the earliest tied time.
            def area_peak(p, mask):
                stage = p[0, mask].max()
                return stage, p[1, mask & (p[0] == stage)].min()

            peak_a, peak_b, peak_c = [area_peak(p, mask) for p, mask in zip((p1, p8, pc), flooded)]
            for i, (metric, scale) in enumerate((("stage_ft", 1), ("timing_s", 86400))):
                check(f"{area}/area_peak_{metric}", float(abs(peak_b[i] - peak_a[i]) * scale),
                      float(abs(peak_c[i] - peak_a[i]) * scale))

            native_xor, rust_xor = wet_a != wet_b, wet_a != wet_c
            native_extent = np.sum(native_xor * area_ft2, axis=1, dtype=np.float64)
            rust_extent = np.sum(rust_xor * area_ft2, axis=1, dtype=np.float64)
            for stat, reducer in (("mean", np.mean), ("max", np.max)):
                check(f"{area}/wet_extent_xor_{stat}_ft2",
                      float(reducer(native_extent)), float(reducer(rust_extent)))
            check(f"{area}/wet_cell_time_mismatches", int(native_xor.sum()), int(rust_xor.sum()))
            check(f"{area}/ever_wet_xor_ft2",
                  float(np.sum(area_ft2[flooded[0] != flooded[1]], dtype=np.float64)),
                  float(np.sum(area_ft2[flooded[0] != flooded[2]], dtype=np.float64)))

        errors = [volume_error(f) for f in files]
        if any(e is None or not np.isfinite(e) for e in errors):
            raise ValueError("L3 comparison requires finite volume accounting errors")
        v1, v8, vc = errors
        check("volume_error_delta_acre_ft", abs(v8 - v1), abs(vc - v1))
        check("volume_error_magnitude_acre_ft", max(abs(v1), abs(v8)), abs(vc))
        version = _scalar(fa.attrs["File Version"])

    return {"status": "proposed", "native_version": version, "native_cores": native_cores,
            "cross_core": {"path": str(cross_core), "sha256": sha256(cross_core)},
            "volume_errors_acre_ft": {"native_1": v1, "native_8": v8, "candidate": vc},
            "checks": checks, "pass": all(c["pass"] for c in checks if c["gated"])}


def compare(baseline: Path, candidate: Path, wse_tol: float, flow_rel_tol: float,
            volume_tol: float, wet_tol: float = 0.001) -> dict:
    rep = {
        "schema": "fast-unsteady-parity/v1",
        "generated": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "baseline": {"path": str(baseline), "sha256": sha256(baseline)},
        "candidate": {"path": str(candidate), "sha256": sha256(candidate)},
        "tolerances": {"wse_ft": wse_tol, "flow_rel": flow_rel_tol, "volume_acre_ft": volume_tol},
    }
    with h5py.File(baseline, "r") as fa, h5py.File(candidate, "r") as fb:
        for side, f in (("baseline", fa), ("candidate", fb)):
            u = f.get(ROOT)
            rep[side]["program_version"] = _scalar(u.attrs.get("Program Version", b"")) if u else None
            rep[side]["placeholder"] = bool(u is not None and _scalar(
                u.attrs.get(PLACEHOLDER_ATTR, b"")) == "TRUE")
            rep[side]["source"] = result_source(u)
            s = f.get(SUMMARY)
            rep[side]["solution"] = _scalar(s.attrs.get("Solution", b"")) if s else None
        DA, DB = walk(fa), walk(fb)
        ds = []
        for p in sorted(set(DA) | set(DB)):
            if p not in DA or p not in DB:
                ds.append({"path": p, "status": "only in " + ("baseline" if p in DA else "candidate"),
                           "cat": category(p), "bitwise": False})
                continue
            r = cmp_ds(DA[p], DB[p])
            r["path"], r["cat"] = p, category(p)
            ds.append(r)
        attrs = cmp_attrs(fa, fb)
        extent = wet_dry_extent(fa, fb, wet_tol, wse_tol)
        vol_a, vol_b = volume_error(fa), volume_error(fb)
        wet_dry_mismatches = None
        wet_dry_error = None
        if any("2D Flow Areas" in p for p in DA):
            try:
                wet_dry_mismatches = compare_2d_wet_dry(fa, fb)
            except (KeyError, ValueError) as e:
                wet_dry_error = str(e)


    base_paths = set(DA)
    in_base = [d for d in ds if d["path"] in base_paths]
    missing = [d["path"] for d in ds if d["status"] == "only in baseline"]
    extra = [d["path"] for d in ds if d["status"] == "only in candidate"]
    shape_bad = [d["path"] for d in ds if d["status"] == "shape/dtype differ"]

    # L1.
    l1_fail = []
    if missing:
        l1_fail.append(f"{len(missing)} baseline dataset(s) missing from candidate")
    if shape_bad:
        l1_fail.append(f"{len(shape_bad)} dataset(s) differ in shape or dtype")
    nb = [d["path"] for d in in_base if d["status"] in ("numeric", "non-numeric") and not d["bitwise"]]
    if nb:
        l1_fail.append(f"{len(nb)} dataset(s) not bitwise identical")
    attr_bad = [a["attr"] for a in attrs if not a["bitwise"] and not a["volatile"]]
    if attr_bad:
        l1_fail.append(f"{len(attr_bad)} summary attribute(s) differ")

    # L2.
    def ts(cat):
        return [d for d in in_base if d["path"].startswith(TS) and d["cat"] == cat]

    wse, flow = ts("wse"), ts("flow") + ts("face flow")
    l2_fail = []
    metrics = {}
    has_2d = any("2D Flow Areas" in p for p in base_paths)

    def worst(rows, key):
        vals = [r for r in rows if r.get("status") == "numeric"]
        return max(vals, key=lambda r: r[key], default=None)

    for label, rows in (("wse", wse), ("flow", flow)):
        bad_shape = [r["path"] for r in rows if r["status"] != "numeric"]
        nan_bad = sum(r.get("nan_mismatch", 0) for r in rows)
        w = worst(rows, "max_abs")
        metrics[label] = {
            "datasets": len(rows),
            "max_abs": None if w is None else w["max_abs"],
            "worst_dataset": None if w is None else w["path"],
            "nan_mismatch": int(nan_bad),
            "not_comparable": bad_shape,
        }
        # A 2D-only plan has no flow series; its stages and wet/dry extent are the L2 check.
        if not rows and not (label == "flow" and has_2d and wse):
            l2_fail.append(f"no {label} time series in baseline to compare")
        if bad_shape:
            l2_fail.append(f"{label}: {len(bad_shape)} dataset(s) missing or of different shape")
        if nan_bad:
            l2_fail.append(f"{label}: {nan_bad} value(s) NaN in one file but not the other")
    if metrics["wse"]["max_abs"] is not None and metrics["wse"]["max_abs"] > wse_tol:
        l2_fail.append(f"max |dWSE| {metrics['wse']['max_abs']:.6g} ft > {wse_tol} ft")
    flow_rel = []
    for r in flow:
        if r.get("status") == "numeric":
            scale = r["max_abs_baseline"] or 1.0
            flow_rel.append(r["max_abs"] / scale)
    metrics["flow"]["max_rel"] = max(flow_rel) if flow_rel else None
    if flow_rel and max(flow_rel) > flow_rel_tol:
        l2_fail.append(f"max |dQ|/max|Q| {max(flow_rel):.6g} > {flow_rel_tol}")
    metrics["volume"] = {"baseline_error_acre_ft": vol_a, "candidate_error_acre_ft": vol_b}
    if vol_a is None or vol_b is None or not np.isfinite(vol_b):
        l2_fail.append(f"volume accounting error not comparable (baseline {vol_a}, candidate {vol_b})")
    elif abs(vol_b) > abs(vol_a) + volume_tol:
        l2_fail.append(f"|volume error| {abs(vol_b):.6g} > |baseline ({rep['baseline']['source']})| "
                       f"{abs(vol_a):.6g} + {volume_tol}")
    metrics["wet_dry_extent"] = extent["status"]
    metrics["wet_dry"] = extent
    if extent.get("unexplained"):
        l2_fail.append(f"2D wet/dry extent: {extent['unexplained']} disagreement(s) with "
                       f"|dWSE| > {wse_tol} ft")
    # Strict count: any wet/dry change on physical cells, reported without gating L2.
    if wet_dry_error is not None:
        metrics["wet_dry_strict"] = f"unavailable: {wet_dry_error}"
    elif wet_dry_mismatches is not None:
        metrics["wet_dry_strict"] = (
            f"{sum(wet_dry_mismatches.values())} changed physical cell-time pairs")
        metrics["wet_dry_mismatches_by_area"] = wet_dry_mismatches

    if not l1_fail:
        verdict = "L1"
    elif not l2_fail:
        verdict = "L2"
    else:
        verdict = "not at parity"
    rep.update({
        "verdict": verdict,
        "at_parity": verdict != "not at parity",
        "l1": {"pass": not l1_fail, "reasons": l1_fail},
        "l2": {"pass": not l2_fail, "reasons": l2_fail, "metrics": metrics},
        "counts": {
            "baseline_datasets": len(DA), "candidate_datasets": len(DB),
            "bitwise": sum(1 for d in in_base if d.get("bitwise")),
            "missing_in_candidate": len(missing), "extra_in_candidate": len(extra),
            "shape_or_dtype_differ": len(shape_bad),
        },
        "missing_in_candidate": missing,
        "extra_in_candidate": extra,
        "datasets": ds,
        "summary_attrs": attrs,
    })
    return rep


def markdown(rep: dict, label: str, noise_floor: str | None) -> str:
    c, m = rep["counts"], rep["l2"]["metrics"]
    fmt = lambda v: "n/a" if v is None else f"{v:.6g}"
    lines = [
        f"# Parity report: {label}",
        "",
        f"Generated {rep['generated']} by `harness/compare.py` (schema `{rep['schema']}`).",
        "",
        f"**Verdict: {rep['verdict']}**" + ("" if rep["at_parity"] else " (not at parity)"),
        "",
        "| | Path | SHA-256 | Source | Program version | Placeholder |",
        "|---|---|---|---|---|---|",
    ]
    for side in ("baseline", "candidate"):
        s = rep[side]
        lines.append(f"| {side} | `{s['path']}` | `{s['sha256'][:16]}…` | {s['source']} | {s['program_version']} | "
                     f"{'yes' if s['placeholder'] else 'no'} |")
    if rep["candidate"]["placeholder"]:
        lines += ["", "The candidate is marked as a placeholder (`Fast Unsteady Placeholder = TRUE`): "
                  "its values are not computed hydraulics."]
    if noise_floor:
        lines += ["", f"Native noise floor for this plan: {noise_floor}."]
    lines += [
        "",
        "## L1 (bitwise)",
        "",
        f"{'Pass' if rep['l1']['pass'] else 'Fail'}. {c['bitwise']} of {c['baseline_datasets']} baseline "
        f"datasets bitwise identical; {c['missing_in_candidate']} missing from the candidate, "
        f"{c['extra_in_candidate']} extra, {c['shape_or_dtype_differ']} with a different shape or dtype.",
        "",
    ] + [f"- {r}" for r in rep["l1"]["reasons"]] + [
        "",
        "## L2 (engineering)",
        "",
        f"Tolerances: |dWSE| <= {rep['tolerances']['wse_ft']} ft; |dQ| <= {rep['tolerances']['flow_rel']} "
        f"x max|Q|; volume error within the baseline's + {rep['tolerances']['volume_acre_ft']} acre-ft.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| WSE datasets / max abs diff (ft) / NaN mismatches | {m['wse']['datasets']} / {fmt(m['wse']['max_abs'])} / {m['wse']['nan_mismatch']} |",
        f"| Flow datasets / max abs diff (cfs) / max rel / NaN mismatches | {m['flow']['datasets']} / {fmt(m['flow']['max_abs'])} / {fmt(m['flow'].get('max_rel'))} / {m['flow']['nan_mismatch']} |",
        f"| Volume error, baseline / candidate (acre-ft) | {fmt(m['volume']['baseline_error_acre_ft'])} / {fmt(m['volume']['candidate_error_acre_ft'])} |",
        f"| Wet/dry extent | {m['wet_dry_extent']} |",
        "",
        f"{'Pass' if rep['l2']['pass'] else 'Fail'}.",
        "",
    ] + [f"- {r}" for r in rep["l2"]["reasons"]]
    if "swe_l3" in rep:
        l3 = rep["swe_l3"]
        lines += ["", "## Proposed SWE-ELM L3", "",
                  f"{'Pass' if l3['pass'] else 'Fail'}. Native comparison: {l3['native_version']}, 8 vs 1 cores.",
                  "", "| Metric | Native envelope | Candidate vs one core | Gate |",
                  "|---|---:|---:|---|"]
        for check in l3["checks"]:
            gate = ("pass" if check["pass"] else "fail") if check["gated"] else "reported"
            lines.append(f"| {check['metric']} | {fmt(check['native_8_vs_1'])} | "
                         f"{fmt(check['candidate_vs_1'])} | {gate} |")
    if rep["missing_in_candidate"]:
        lines += ["", "## Baseline datasets missing from the candidate", ""]
        lines += [f"- `{p}`" for p in rep["missing_in_candidate"]]
    if rep["extra_in_candidate"]:
        lines += ["", "## Candidate datasets not in the baseline", ""]
        lines += [f"- `{p}`" for p in rep["extra_in_candidate"]]
    lines += ["", "## Datasets present in both", "", "| Dataset | Status | Bitwise | Max abs diff | NaN mismatch |",
              "|---|---|---|---|---|"]
    for d in rep["datasets"]:
        if d["status"].startswith("only in"):
            continue
        lines.append(f"| `{d['path'].removeprefix(ROOT + '/')}` | {d['status']} | {'yes' if d.get('bitwise') else 'no'} | "
                     f"{fmt(d.get('max_abs'))} | {d.get('nan_mismatch', '')} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--baseline", required=True, type=Path)
    ap.add_argument("--candidate", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--label", default=None)
    ap.add_argument("--noise-floor", default=None, help="text describing the native noise floor")
    ap.add_argument("--wse-tol", type=float, default=0.01)
    ap.add_argument("--flow-rel-tol", type=float, default=1e-3)
    ap.add_argument("--volume-tol", type=float, default=1e-3)
    ap.add_argument("--wet-depth-tol", type=float, default=0.001,
                    help="2D cell depth (ft) above which a cell counts as wet")
    ap.add_argument("--swe-native-8", type=Path,
                    help="evaluate the proposed SWE-ELM L3 gate with this eight-core native HDF")
    ap.add_argument("--require", choices=["L1", "L2", "L3"], default=None,
                    help="exit 1 unless this level (or stricter) is reached")
    a = ap.parse_args(argv)
    if a.require == "L3" and a.swe_native_8 is None:
        ap.error("--require L3 needs --swe-native-8")
    rep = compare(a.baseline, a.candidate, a.wse_tol, a.flow_rel_tol, a.volume_tol,
                  a.wet_depth_tol)
    if a.swe_native_8 is not None:
        try:
            rep["swe_l3"] = compare_swe_l3(a.baseline, a.swe_native_8, a.candidate)
        except (KeyError, ValueError, OSError) as error:
            ap.error(f"invalid SWE L3 evidence: {error}")
    label = a.label or a.candidate.name
    rep["label"] = label
    rep["noise_floor"] = a.noise_floor
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "report.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    (a.out_dir / "report.md").write_text(markdown(rep, label, a.noise_floor), encoding="utf-8")
    print(f"{label}: {rep['verdict']}  (L1 {'pass' if rep['l1']['pass'] else 'fail'}; "
          f"L2 {'pass' if rep['l2']['pass'] else 'fail'}) -> {a.out_dir / 'report.md'}")
    if "swe_l3" in rep:
        print(f"Proposed SWE L3: {'pass' if rep['swe_l3']['pass'] else 'fail'}")
    if a.require == "L3":
        return 0 if rep["swe_l3"]["pass"] else 1
    if a.require == "L1":
        return 0 if rep["verdict"] == "L1" else 1
    if a.require == "L2":
        return 0 if rep["at_parity"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
