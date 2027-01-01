"""Compare a candidate result HDF with a native HEC-RAS baseline on the parity ladder.

Levels (README "Parity ladder"; ASSESSMENT section 3):

- L1 bitwise: every dataset under ``Results/Unsteady`` in the baseline exists in the candidate
  with the same shape and dtype and identical bytes, and every ``Results/Unsteady/Summary``
  attribute (except the run-clock attributes) is identical.
- L2 engineering: max |dWSE| <= --wse-tol (default 0.01 ft; 0.003 m for SI results, which are
  compared in their own units) on every water-surface time series,
  max |dQ| <= --flow-rel-tol x max |Q_baseline| on every flow time series (a series that peaks
  below 0.2% of the native's largest boundary-line flow is measured against that 0.2% instead, and
  is listed separately), no NaN mismatches in either, the same boundary-line datasets in both files,
  the same Cum Inflow and Cum Outflow of every 2D area within --volume-rel-tol of the volume basis,
  and |candidate - baseline| volume-accounting error no more than --volume-rel-tol
  (default 0.001, i.e. 0.1%) of the baseline's volume basis. For 2D areas, bulk physical-cell WSE
  agreement (% of cells within --wse-tol, p99.99, and outlier-cell count) is reported alongside
  the strict L-infinity maximum so isolated cycling micro-slivers are visible without weakening L2. The basis is the native run's total
  boundary inflow; when the run has no inflow, or its starting volume exceeds its inflow, the
  basis is "Volume Starting" + inflow. Both terms come from the native's Volume Accounting, where
  Error = (Volume Ending + outflow) - (Volume Starting + inflow).
  L1 stays bitwise and ignores this tolerance. For each 2D area, a cell is wet at a saved time when its water
  surface exceeds the cell minimum elevation by more than --wet-depth-tol (default 0.001 ft; 0.0003 m for SI results).
  L2 fails on any wet/dry disagreement that the WSE tolerance cannot explain (|dWSE| >
  --wse-tol at that cell and time). The check is "n/a" for 1D-only results, and for 2D areas
  without a saved cell minimum elevation.
  Argmin-threshold rule (docs/argmin-threshold-rule.md): a 2D ``Computations/Min Water
  Surface`` or ``Max Water Surface`` row that fails the WSE tolerance and whose selected cell
  differs between the files is graded by membership instead of value. It passes only if
  (i) both selected cells have output WSE equal across the files within --wse-tol; (ii) the
  cell selected by the more extreme value, which is in that file's set and not the other's,
  has output depth within one f32 ULP of 0 in both files; and (iii) the candidate's value
  equals the minimum (maximum) of its own output WSE over cells with output depth > 0. If more
  than 1% of a dataset's rows need the rule, those rows fail. Rows whose cells agree keep the
  value test. Every row graded under the rule is listed in the report.
- L2-settled (docs/settled-parity.md): for a plan that misses L2 only on 2D water levels, wet/dry
  extent or flows at 2D cells that don't settle. Grades the cells that settle in a baseline that
  converged on every step, sorted from the baseline file alone. Cells that don't settle, and flows at
  their faces, are listed, not graded. A baseline that didn't converge gives "not graded". L1 and L2
  stay strict and are tried first.
- Proposed L3: compare distributions and hydraulic outcomes against the aligned native eight-core
  versus one-core evidence, using --swe-native-8 for SWE-ELM or --dw-native-8 for diffusion wave.
  The strict wet/dry count (any positive-depth change on physical cells) is reported as an ungated
  metric.

A dataset is graded by its quantity: the group it is in and the name HEC-RAS gives it. The name a
user gave a boundary line or a gate group never decides it. The Stage and Flow columns of a boundary
line's own table are graded one by one, as a stage and as a flow.

The dataset and attribute comparison logic is reused from our native-baseline noise-floor
script.

Usage:
    python harness/compare.py --baseline NATIVE.p04.hdf --candidate RUST.p04.hdf \\
        --out-dir reports/JH_p04 [--label JH_p04] [--noise-floor "bitwise (1D FD)"]

Writes ``report.json`` and ``report.md`` to --out-dir and prints the verdict. Exit code 0 when
the candidate reaches at least --require (default: none, so any verdict exits 0), 3 when
--require L2-settled is asked for and the pair can't be graded, 1 otherwise.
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
# Attributes that record the run clock; they differ between any two native runs.
VOLATILE_ATTRS = {"Run Time Window", "Computation Time Total", "Computation Time DSS"}
# Engine provenance attributes (permanent solver/tier/provenance record and the summary marks).
# Native HEC-RAS never writes them, so they never decide parity.
METADATA_ATTR_PREFIX = "Fast Unsteady "


def _volatile(name: str) -> bool:
    return name in VOLATILE_ATTRS or name.startswith(METADATA_ATTR_PREFIX)


BOUNDARY_GROUP = "/Boundary Conditions/"
# The datasets HEC-RAS writes for a boundary line are its name plus one of these.
BOUNDARY_SUFFIXES = {" - Stage per Face": "wse", " - Flow per Face": "face flow",
                     " - Flow per Cell": "flow"}
BOUNDARY_TABLE = "boundary table"  # the line's own table, graded column by column
BOUNDARY_COLUMNS = {"Stage": "wse", "Flow": "flow"}
# The other groups whose datasets carry a name the user chose. They hold tables of mixed quantities.
USER_NAMED_GROUPS = {"Gate Groups", "Rule Sets"}


def category(path: str, *datasets: h5py.Dataset) -> str:
    # The schema decides first: in these groups the last part of the path is a user's name.
    if BOUNDARY_GROUP in path:
        # A line name can itself end in a companion suffix such as " - Flow per Cell".
        if any(set(BOUNDARY_COLUMNS).issubset(_columns(ds)) for ds in datasets):
            return BOUNDARY_TABLE
        return next((cat for suffix, cat in BOUNDARY_SUFFIXES.items() if path.endswith(suffix)),
                    BOUNDARY_TABLE)
    if path.rpartition("/")[0].rpartition("/")[2] in USER_NAMED_GROUPS:
        return "other"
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
        d = np.zeros_like(xf)
        np.subtract(xf, yf, out=d, where=fin)
        np.abs(d, out=d)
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


def _columns(ds: h5py.Dataset) -> list[str]:
    """The column names HEC-RAS stores on a table, or [] when it has none."""
    return [_scalar(c).strip() for c in np.asarray(ds.attrs.get("Columns", [])).ravel()]


def boundary_columns(a: h5py.Dataset, b: h5py.Dataset, path: str) -> list[dict]:
    """Grade a boundary line's table by column: its stage as a stage, its flow as a flow."""
    rows = []
    names = _columns(a) or list(BOUNDARY_COLUMNS)  # HEC-RAS writes Stage, Flow
    bad = None
    if a.shape != b.shape or a.dtype != b.dtype:
        bad = "shape/dtype differ"
    elif a.ndim != 2 or a.shape[1] != len(names) or not a.size:
        bad = "not a table of " + ", ".join(names)
    elif _columns(a) != _columns(b):
        bad = "columns differ"
    x, y = (None, None) if bad else (a[()].astype(np.float64), b[()].astype(np.float64))
    for i, name in enumerate(names):
        if name not in BOUNDARY_COLUMNS:
            continue
        row = {"path": f"{path} [{name}]", "cat": BOUNDARY_COLUMNS[name], "status": bad or "numeric"}
        if not bad:
            u, v = x[:, i], y[:, i]
            both = np.isfinite(u) & np.isfinite(v)
            row["max_abs"] = float(np.abs(u[both] - v[both]).max(initial=0.0))
            row["max_abs_baseline"] = float(np.abs(u[np.isfinite(u)]).max(initial=0.0))
            row["nan_mismatch"] = int(np.sum(np.isnan(u) != np.isnan(v)))
        rows.append(row)
    return rows


def largest_boundary_flow(f: h5py.File) -> tuple[float, str | None]:
    """(largest |flow| through one 2D boundary line at a saved time, the line), or (0, None)."""
    best = (0.0, None)
    for path, ds in walk(f, TS).items():
        if category(path, ds) != BOUNDARY_TABLE or ds.ndim != 2:
            continue
        names = _columns(ds) or list(BOUNDARY_COLUMNS)
        if "Flow" not in names or ds.shape[1] != len(names):
            continue
        q = np.abs(ds[:, names.index("Flow")].astype(np.float64))
        peak = float(q[np.isfinite(q)].max(initial=0.0))
        if peak > best[0]:
            best = (peak, path.rsplit("/", 1)[-1])
    return best


def boundary_volumes(fa: h5py.File, fb: h5py.File) -> list[dict]:
    """Cum Inflow and Cum Outflow of every 2D area in either file."""
    a, b = ({k: float(np.asarray(v).ravel()[0]) for k, v in walk_attrs(f, VOLUME).items()
             if k.rsplit("@", 1)[-1] in ("Cum Inflow", "Cum Outflow")} for f in (fa, fb))
    rows = []
    for k in sorted(set(a) | set(b)):
        group, name = k.rsplit("@", 1)
        x, y = a.get(k), b.get(k)
        rows.append({"area": group.rsplit("/", 1)[-1], "name": name, "baseline": x, "candidate": y,
                     "gap": None if x is None or y is None else abs(y - x)})
    return rows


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
                         "bitwise": False, "volatile": _volatile(name)})
            continue
        va, vb = A[k], B[k]
        same = np.asarray(va).tobytes() == np.asarray(vb).tobytes() and \
            np.asarray(va).dtype == np.asarray(vb).dtype
        row = {"attr": k, "baseline": _scalar(va), "candidate": _scalar(vb), "bitwise": bool(same),
               "volatile": _volatile(name)}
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


# The unit labels of a report. Every number in it is in the units of the two results, which
# must share a unit system; the JSON keys keep their `_ft` and `_acre_ft` names in both.
US_UNITS = {"system": "US Customary", "length": "ft", "flow": "cfs", "volume": "acre-ft"}
SI_UNITS = {"system": "SI Units", "length": "m", "flow": "m^3/s", "volume": "1000 m^3"}
UNITS = dict(US_UNITS)
# L2 water-surface and wet-depth tolerances by unit system (0.01 ft is 0.003048 m).
DEFAULT_TOLERANCES = {"US Customary": (0.01, 0.001), "SI Units": (0.003, 0.0003)}


def units_system(path: Path) -> str:
    with h5py.File(path, "r") as f:
        value = np.asarray(f.attrs.get("Units System", b"US Customary")).ravel()[0]
    return value.decode("latin-1") if isinstance(value, bytes) else str(value)


def report_units(baseline: Path, candidate: Path) -> dict:
    """The unit labels of the two results. Results in different unit systems are not compared."""
    a, b = units_system(baseline), units_system(candidate)
    if a != b:
        raise ValueError(f"unit systems differ: baseline {a!r}, candidate {b!r}")
    if a not in DEFAULT_TOLERANCES:
        raise ValueError(f"unsupported unit system {a!r}")
    return dict(SI_UNITS if a == "SI Units" else US_UNITS)


VOLUME_INFLOW = "Total Boundary Flux of Water In"
VOLUME_START = "Volume Starting"
VOLUME_REL_TOL = 1e-3  # 0.1% of the native run's volume basis
# A flow series that peaks below this share of the native's largest boundary-line flow is measured
# against that share, not against its own peak. With the default --flow-rel-tol its limit is then two
# millionths of the largest boundary flow. The share was set on Muncie (diffusion wave): 2,000 cfs come
# in, and the line of a still pool that peaks at 0.0011 cfs is 0.00205 cfs off with every cell at parity.
FLOW_FLOOR_FRACTION = 2e-3


def _volume_attr(f: h5py.File, name: str):
    g = f.get(VOLUME)
    if g is None or name not in g.attrs:
        return None
    return float(np.asarray(g.attrs[name]).ravel()[0])


def volume_error(f: h5py.File):
    return _volume_attr(f, "Error")


def volume_basis(f: h5py.File):
    """Return (basis name, basis volume in acre-ft) from a native run's volume accounting.

    The basis is the total boundary inflow. A run with no inflow, or one whose starting volume
    exceeds its inflow, uses starting volume + inflow instead. Returns (None, None) when the
    attributes are missing or not finite.
    """
    inflow, start = _volume_attr(f, VOLUME_INFLOW), _volume_attr(f, VOLUME_START)
    if inflow is None or start is None or not np.isfinite(inflow) or not np.isfinite(start):
        return None, None
    if inflow > 0 and inflow >= start:
        return "inflow", inflow
    return "initial + inflow", start + inflow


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


def _physical_2d_cell_counts(f: h5py.File) -> dict[str, int]:
    """Return {area: physical_cell_count} from Geometry/2D Flow Areas/Attributes when present."""
    attrs_ds = f.get(f"{AREAS}/Attributes")
    if attrs_ds is None or attrs_ds.dtype.names is None:
        return {}
    if "Name" not in attrs_ds.dtype.names or "Cell Count" not in attrs_ds.dtype.names:
        return {}
    out = {}
    for row in attrs_ds[()]:
        raw = row["Name"]
        name = raw.decode("utf-8").rstrip("\x00 ") if isinstance(raw, (bytes, np.bytes_)) else str(raw).strip()
        count = int(row["Cell Count"])
        if count > 0:
            out[name] = count
    return out


def wse_2d_bulk_summary(fa: h5py.File, fb: h5py.File, wse_tol: float,
                        top_k: int = 5) -> dict:
    """Summarize 2D physical-cell WSE agreement alongside raw L-infinity outliers.

    Isolated degenerate micro-slivers can exhibit unphysical wet/dry limit cycles whose phase
    differs across solver orderings; reporting bulk cell agreement (% of physical cells within
    ``wse_tol`` and high quantiles) next to the raw outlier-cell count exposes whether a 2D
    difference is bulk or confined to isolated cycling cells without relaxing the strict L2 gate.
    """
    group = fa.get(TS + "/2D Flow Areas")
    if not isinstance(group, h5py.Group):
        return {"status": "n/a (no 2D areas)", "areas": [], "skipped": []}
    phys_counts = _physical_2d_cell_counts(fa)
    areas, skipped = [], []
    all_diffs = []
    for name in sorted(group.keys()):
        path = f"{TS}/2D Flow Areas/{name}/Water Surface"
        if path not in fa or path not in fb:
            skipped.append(name)
            continue
        da, db = fa[path], fb[path]
        if da.ndim != 2 or da.shape != db.shape or da.shape[0] == 0 or da.shape[1] == 0:
            skipped.append(name)
            continue
        n_cells = min(phys_counts.get(name, da.shape[1]), da.shape[1])
        a = da[:, :n_cells].astype(np.float64)
        b = db[:, :n_cells].astype(np.float64)
        fin = np.isfinite(a) & np.isfinite(b)
        nan_mis = np.isnan(a) != np.isnan(b)
        d = np.where(fin, np.abs(a - b), 0.0)
        # Per-cell worst absolute diff across saved rows; any NaN mismatch counts as over-tol.
        cell_max = d.max(axis=0)
        cell_bad = (cell_max > wse_tol) | nan_mis.any(axis=0)
        cells_over = int(cell_bad.sum())
        cells_within = int(n_cells - cells_over)
        ct_valid = fin | nan_mis
        ct_total = int(ct_valid.sum())
        ct_over = int(((d > wse_tol) | nan_mis).sum())
        ct_within = int(ct_total - ct_over)
        fin_diffs = d[fin]
        if fin_diffs.size:
            p99, p999, p9999 = np.quantile(fin_diffs, [0.99, 0.999, 0.9999])
            max_abs = float(fin_diffs.max())
            all_diffs.append(fin_diffs)
        else:
            p99 = p999 = p9999 = max_abs = 0.0
        outliers = []
        if cells_over > 0:
            over_idx = np.flatnonzero(cell_bad)
            order = np.argsort(-cell_max[over_idx])[:top_k]
            for idx in over_idx[order]:
                outliers.append({"cell": int(idx), "max_abs_ft": float(cell_max[idx])})
        areas.append({
            "area": name,
            "total_cells": int(n_cells),
            "cells_within_tol": cells_within,
            "cells_over_tol": cells_over,
            "pct_cells_within_tol": 100.0 * cells_within / n_cells if n_cells else 100.0,
            "cell_times_total": ct_total,
            "cell_times_within_tol": ct_within,
            "cell_times_over_tol": ct_over,
            "pct_cell_times_within_tol": 100.0 * ct_within / ct_total if ct_total else 100.0,
            "p99_abs_ft": float(p99),
            "p99_9_abs_ft": float(p999),
            "p99_99_abs_ft": float(p9999),
            "max_abs_ft": max_abs,
            "top_outlier_cells": outliers,
        })
    if not areas:
        return {"status": "n/a (no comparable 2D water-surface series)", "areas": [],
                "skipped": skipped}
    total_cells = sum(r["total_cells"] for r in areas)
    cells_within = sum(r["cells_within_tol"] for r in areas)
    cells_over = sum(r["cells_over_tol"] for r in areas)
    pct_cells = 100.0 * cells_within / total_cells if total_cells else 100.0
    ct_total = sum(r["cell_times_total"] for r in areas)
    ct_within = sum(r["cell_times_within_tol"] for r in areas)
    ct_over = sum(r["cell_times_over_tol"] for r in areas)
    pct_ct = 100.0 * ct_within / ct_total if ct_total else 100.0
    if len(all_diffs) == 1:
        p99 = areas[0]["p99_abs_ft"]
        p999 = areas[0]["p99_9_abs_ft"]
        p9999 = areas[0]["p99_99_abs_ft"]
        max_abs = areas[0]["max_abs_ft"]
    elif all_diffs:
        cat_d = np.concatenate(all_diffs)
        p99, p999, p9999 = (float(v) for v in np.quantile(cat_d, [0.99, 0.999, 0.9999]))
        max_abs = float(cat_d.max())
    else:
        p99 = p999 = p9999 = max_abs = 0.0
    ft = UNITS["length"]
    status = (f"{pct_cells:.4f}% of cells within {wse_tol} {ft} "
              f"({cells_within}/{total_cells}; {cells_over} > {wse_tol} {ft}), "
              f"p99.99 {p9999:.6g} {ft}, max {max_abs:.6g} {ft}")
    return {
        "status": status,
        "wse_tol_ft": wse_tol,
        "total_cells": total_cells,
        "cells_within_tol": cells_within,
        "cells_over_tol": cells_over,
        "pct_cells_within_tol": pct_cells,
        "cell_times_total": ct_total,
        "cell_times_within_tol": ct_within,
        "cell_times_over_tol": ct_over,
        "pct_cell_times_within_tol": pct_ct,
        "p99_abs_ft": p99,
        "p99_9_abs_ft": p999,
        "p99_99_abs_ft": p9999,
        "max_abs_ft": max_abs,
        "areas": areas,
        "skipped": skipped,
    }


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


ARGMIN_RULE_MAX_FRACTION = 0.01  # more than 1% of a dataset's rows under the rule fails them


def _depth_at_threshold(wse, invert) -> bool:
    """True when output depth is within one f32 ULP of 0: |WSE - invert| <= ulp(f32 invert)."""
    z = np.float32(invert)
    if not (np.isfinite(z) and np.isfinite(wse)):
        return False
    return abs(float(wse) - float(z)) <= float(np.spacing(np.abs(z)))


def argmin_threshold_row(kind: str, value_a, cell_a, value_b, cell_b, wse_a, wse_b, invert,
                         wse_tol: float) -> dict:
    """Grade one 2D Min/Max Water Surface row whose selected cell differs between the files.

    ``kind`` is "Min" or "Max". ``value_*`` and ``cell_*`` are the row's diagnostic value and
    0-based selected cell in the baseline (a) and candidate (b). ``wse_a``, ``wse_b`` and
    ``invert`` are the two files' output water surfaces at that row and the cell minimum
    elevations, all indexed by cell. Returns the row record; ``failed`` lists the conditions
    that do not hold:

    - "i": both selected cells have output WSE equal across the files within ``wse_tol``.
    - "ii": the cell selected by the more extreme value (in that file's set, not the other's)
      has output depth within one f32 ULP of 0 in both files.
    - "iii": the candidate's value equals the minimum (maximum) of its output WSE over the cells
      with output depth > 0.
    """
    if kind not in ("Min", "Max"):
        raise ValueError(f"kind must be 'Min' or 'Max', not {kind!r}")
    wse_a, wse_b, z = np.asarray(wse_a), np.asarray(wse_b), np.asarray(invert)
    n = min(wse_a.size, wse_b.size, z.size)
    va, vb, ca, cb = float(value_a), float(value_b), int(cell_a), int(cell_b)
    a_more = va < vb if kind == "Min" else va > vb
    threshold_cell = ca if a_more else cb
    rec = {"kind": kind, "baseline_cell": ca, "candidate_cell": cb, "baseline_value": va,
           "candidate_value": vb, "threshold_cell": threshold_cell}
    valid = all(0 <= c < n and np.isfinite(z[c]) for c in (ca, cb))
    failed = []
    if not valid or not all(abs(float(wse_a[c]) - float(wse_b[c])) <= wse_tol for c in (ca, cb)):
        failed.append("i")
    if not valid or not (_depth_at_threshold(wse_a[threshold_cell], z[threshold_cell])
                         and _depth_at_threshold(wse_b[threshold_cell], z[threshold_cell])):
        failed.append("ii")
    b, zb = wse_b[:n].astype(np.float64), z[:n].astype(np.float64)
    wet = np.isfinite(b) & np.isfinite(zb) & (b > zb)
    extreme = None
    if wet.any():
        extreme = float(b[wet].min() if kind == "Min" else b[wet].max())
    rec.update(candidate_wet_cells=int(wet.sum()), candidate_wet_extreme=extreme)
    if extreme is None or vb != extreme:
        failed.append("iii")
    rec["failed"], rec["pass"] = failed, not failed
    return rec


def argmin_threshold_rule(fa: h5py.File, fb: h5py.File, wse_tol: float) -> dict:
    """Apply the argmin-threshold rule to the 2D Min/Max Water Surface datasets.

    Only rows with |dWSE| > ``wse_tol`` and different selected cells are graded. Returns
    ``{path: record}`` for every dataset with such rows. A record holds ``rows`` (each graded
    row, from :func:`argmin_threshold_row`) and, when the rule could be applied,
    ``l2_max_abs``: the largest |dWSE| over the rows that did not pass under the rule.
    """
    out = {}
    group = fa.get(TS + "/2D Flow Areas")
    for area in sorted(group.keys()) if isinstance(group, h5py.Group) else []:
        for kind in ("Min", "Max"):
            path = f"{TS}/2D Flow Areas/{area}/Computations/{kind} Water Surface"
            if path not in fa or path not in fb or fa[path].shape != fb[path].shape:
                continue
            a = fa[path][()].astype(np.float64).reshape(fa[path].shape[0], -1)
            b = fb[path][()].astype(np.float64).reshape(a.shape)
            if a.shape[1] != 1:
                continue
            a, b = a[:, 0], b[:, 0]
            fin = np.isfinite(a) & np.isfinite(b)
            d = np.where(fin, np.abs(a - b), 0.0)
            over = np.flatnonzero(d > wse_tol)
            if not over.size:
                continue
            cell_path = path + " Cell"
            ws_path = f"{TS}/2D Flow Areas/{area}/Water Surface"
            bed_path = f"{AREAS}/{area}/Cells Minimum Elevation"
            rec = out[path] = {"rows_total": int(a.size), "rows": []}
            missing = [p for p in (cell_path, ws_path) if p not in fa or p not in fb]
            if missing or bed_path not in fa:
                rec["status"] = "n/a (missing " + ", ".join(missing or [bed_path]) + ")"
                continue
            ca, cb = fa[cell_path][()].reshape(-1), fb[cell_path][()].reshape(-1)
            wa, wb = fa[ws_path], fb[ws_path]
            if (ca.shape != (a.size,) or cb.shape != ca.shape or wa.ndim != 2
                    or wa.shape != wb.shape or wa.shape[0] != a.size):
                rec["status"] = "n/a (selected-cell or water-surface shape differs)"
                continue
            z = np.asarray(fa[bed_path][()]).reshape(-1)
            rule_rows = [int(r) for r in over if int(ca[r]) != int(cb[r])]
            bound = len(rule_rows) > ARGMIN_RULE_MAX_FRACTION * a.size
            passed = np.zeros(a.size, bool)
            for r in rule_rows:
                row = argmin_threshold_row(kind, fa[path][r].reshape(-1)[0], ca[r],
                                           fb[path][r].reshape(-1)[0], cb[r], wa[r], wb[r], z,
                                           wse_tol)
                if bound:
                    row["failed"].append("bound")
                    row["pass"] = False
                row["row"] = r
                rec["rows"].append(row)
                passed[r] = row["pass"]
            rec.update(status="applied", bound_exceeded=bool(bound),
                       passed=int(passed.sum()),
                       l2_max_abs=float(d[~passed].max()) if (~passed).any() else 0.0)
    return out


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


# The proposed L3 gate of each 2D equation set: its name, and the plan's own word for the set.
L3_GATES = {"swe_l3": ("SWE-ELM", b"SWE-ELM"), "dw_l3": ("diffusion wave", b"Diffusion Wave")}


def compare_native_l3(baseline: Path, cross_core: Path, candidate: Path, gate: str = "swe_l3") -> dict:
    """Apply the proposed L3 envelope of one equation set using one native cross-core pair."""
    title, equation_set = L3_GATES[gate]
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
                raise ValueError("L3 proposal requires US Customary data")
            if f[SUMMARY].attrs["Solution"] != b"Unsteady Finished Successfully":
                raise ValueError("L3 proposal requires completed solutions")
            if not np.all(f[params].attrs["2D Equation Set"] == equation_set):
                raise ValueError(f"this L3 proposal requires {title} for all flow areas")
        native_cores = [int(f[SUMMARY].attrs["Maximum number of cores"]) for f in (fa, fb)]
        if native_cores != [1, 8] or fa.attrs["File Version"] != fb.attrs["File Version"]:
            raise ValueError("L3 proposal requires one-core and eight-core native runs of the same build")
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

    return {"status": "proposed", "equation_set": title, "native_version": version, "native_cores": native_cores,
            "cross_core": {"path": str(cross_core), "sha256": sha256(cross_core)},
            "volume_errors_acre_ft": {"native_1": v1, "native_8": v8, "candidate": vc},
            "checks": checks, "pass": all(c["pass"] for c in checks if c["gated"])}


COMPUTATION = ROOT + "/Output/Output Blocks/Computation Block"
SETTLED_TURNS = 3  # a cell that turns around this often does not settle
SETTLED_FACES = 2  # cells within this many faces of one are not graded either
SETTLED_MAX_UNGRADED = 0.05  # with more ungraded cells than this the pair is not a parity case
SETTLED_MAX_OUTPUT_MIN = 1.0  # longest output interval, minutes


def _plan_2d_value(f: h5py.File, key: str, area: str) -> float:
    """A 2D plan parameter for one area; HEC-RAS stores one value per name in "2D Names"."""
    attrs = f["Plan Data/Plan Parameters"].attrs
    values = np.asarray(attrs[key]).ravel()
    names = [_scalar(n).strip() for n in np.asarray(attrs["2D Names"]).ravel()]
    if values.size == 1:
        return float(values[0])
    return float(values[names.index(area)])


def _steps_over_tolerance(f: h5py.File, area: str, tol: float) -> tuple[int, int]:
    """(steps accepted with a water-surface correction over ``tol``, steps)."""
    c = f[f"{COMPUTATION}/2D Flow Areas/{area}/Outer Max Water Surface Correction"][()].ravel()
    # The stored correction and tolerance are both f32. NaN counts as over.
    return int((~(c <= np.float32(tol))).sum()), int(c.size) - 1  # row 0 is the start


def _turns(ws: h5py.Dataset, cells: int, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Per cell: direction changes with more than ``tol`` on both sides, and their largest size."""
    turns, swing = np.zeros(cells, np.int64), np.zeros(cells)
    if ws.shape[0] < 3:
        return turns, swing
    last = ws[1, :cells].astype(np.float64)
    before = last - ws[0, :cells]
    for t in range(2, ws.shape[0]):
        now = ws[t, :cells].astype(np.float64)
        after = now - last
        size = np.minimum(np.abs(before), np.abs(after))
        hit = (before * after < 0) & (size > tol)
        turns += hit
        swing = np.where(hit, np.maximum(swing, size), swing)
        last, before = now, after
    return turns, swing


def settled_2d(fa: h5py.File, fb: h5py.File, wse_tol: float, flow_rel_tol: float) -> dict:
    """Grade 2D water levels on the cells that settle in a converged baseline.

    See docs/settled-parity.md. Which cells settle comes from the baseline file and the plan's
    tolerance only. ``status`` is:

    - "not graded": the baseline did not converge, or too many of its cells don't settle;
    - "n/a": the files can't show which cells settle, so the strict L2 result stands;
    - "fail" or "pass" otherwise.

    ``explained`` lists the 2D water-level datasets whose values over ``wse_tol`` all belong to
    cells that don't settle. ``flow_at_unsettled`` does the same for 2D flow series over
    ``flow_rel_tol``: those are listed, not graded.
    """
    out = {"status": "n/a", "reasons": [], "areas": [], "explained": [], "flow_at_unsettled": []}
    group = fa.get(TS + "/2D Flow Areas")
    if not isinstance(group, h5py.Group):
        return out
    found = {"unconverged": [], "unstable candidate": [], "different": []}
    try:
        for name in sorted(group.keys()):
            _settled_area(fa, fb, name, wse_tol, flow_rel_tol, found, out)
        minutes = np.asarray(fa[TS + "/Time"][()], np.float64).ravel() * 1440.0
        same_times = np.array_equal(fa[TS + "/Time"][()], fb[TS + "/Time"][()])
    except (KeyError, ValueError, IndexError) as e:
        return {"status": "n/a", "reasons": [f"can't tell which cells settle: {e}"], "areas": [],
                "explained": [], "flow_at_unsettled": []}
    total = sum(a["cells"] for a in out["areas"])
    ungraded = sum(a["flip_flop"] + a["beside"] for a in out["areas"])
    step = float(np.diff(minutes).max()) if minutes.size > 1 else np.inf
    if found["unconverged"]:
        out["status"], out["reasons"] = "not graded", found["unconverged"]
    elif not same_times:
        out["reasons"] = ["can't tell which cells settle: the output times differ"]
    elif minutes.size < SETTLED_TURNS + 2 or step > SETTLED_MAX_OUTPUT_MIN + 1e-3:
        out["reasons"] = [f"can't tell which cells settle: {minutes.size} saved times, {step:.6g} min "
                          f"apart; {SETTLED_MAX_OUTPUT_MIN:g} min or less is needed"]
    elif found["unstable candidate"]:
        out["status"], out["reasons"] = "fail", found["unstable candidate"] + found["different"]
    elif ungraded > SETTLED_MAX_UNGRADED * total:
        out["status"] = "not graded"
        out["reasons"] = [f"{ungraded} of {total} cells ({100.0 * ungraded / total:.3g}%) don't settle "
                          f"or are beside one that doesn't; the limit is {100.0 * SETTLED_MAX_UNGRADED:g}%"]
    elif found["different"]:
        out["status"], out["reasons"] = "fail", found["different"]
    else:
        out["status"] = "pass"
    return out


def _column_cells(f: h5py.File, path: str, faces: np.ndarray, cells: int, columns: int):
    """The cells each column of a 2D series belongs to, as a (columns, k) array, or None."""
    if "Faces" in f[path].attrs:
        owner = faces[np.asarray(f[path].attrs["Faces"]).astype(np.int64).ravel()]
        inside = (owner[:, 0] >= 0) & (owner[:, 0] < cells)
        out = np.where(inside, owner[:, 0], owner[:, 1])[:, None]
    elif "/2D Hyd Conn/" in path:
        # Per cell along the crest, or per crest station with a crest segment on either side.
        conn, kind, leaf = path.rsplit("/", 2)
        sides = [s for s, tag in (("Headwater Cells", "HW"), ("Tailwater Cells", "TW"))
                 if tag in leaf or "Flow" in leaf]
        lists = [f[f"{conn}/{s}"][()].astype(np.int64).ravel() for s in sides if f"{conn}/{s}" in f]
        if len(lists) != len(sides) or not lists:
            return None
        if kind == "HW TW Segments":
            lists = [side for c in lists for side in (np.r_[c[:1], c], np.r_[c, c[-1:]])]
        elif kind != "HW TW Cells":
            return None
        out = np.stack(lists, axis=1)
    else:
        return None
    ok = out.shape[0] == columns and ((out >= 0) & (out < cells)).all()
    return out if ok else None


def _settled_area(fa, fb, name: str, wse_tol: float, flow_rel_tol: float,
                  found: dict, out: dict) -> None:
    base = f"{TS}/2D Flow Areas/{name}"
    wa, wb = fa[f"{base}/Water Surface"], fb[f"{base}/Water Surface"]
    if wa.shape != wb.shape or wa.ndim != 2:
        raise ValueError(f"{name}: water-surface shapes differ")
    cells = _physical_2d_cell_counts(fa)[name]
    faces = fa[f"{AREAS}/{name}/Faces Cell Indexes"][()].astype(np.int64)
    if (not np.array_equal(faces, fb[f"{AREAS}/{name}/Faces Cell Indexes"][()])
            or not np.array_equal(fa[f"{AREAS}/{name}/Cells Minimum Elevation"][()],
                                  fb[f"{AREAS}/{name}/Cells Minimum Elevation"][()], equal_nan=True)):
        raise ValueError(f"{name}: the meshes differ")
    tol = _plan_2d_value(fa, "2D Water Surface Tolerance", name)
    over_a, steps = _steps_over_tolerance(fa, name, tol)
    over_b, steps_b = _steps_over_tolerance(fb, name, tol)
    if over_a:
        found["unconverged"].append(
            f"{name}: the baseline did not converge, {over_a} of {steps} steps "
            f"accepted over its {tol:g} {UNITS['length']} tolerance")
    if over_b:
        found["unstable candidate"].append(
            f"{name}: the candidate accepted {over_b} of {steps_b} steps over the "
            f"{tol:g} {UNITS['length']} tolerance")

    turns, swing = _turns(wa, cells, tol)
    turns_b, swing_b = _turns(wb, cells, tol)
    flip = turns >= SETTLED_TURNS
    pairs = faces[((faces >= 0) & (faces < cells)).all(axis=1)]
    near = flip.copy()
    for _ in range(SETTLED_FACES):
        grown = near.copy()
        grown[pairs[near[pairs[:, 0]], 1]] = True
        grown[pairs[near[pairs[:, 1]], 0]] = True
        near = grown
    beside, settled = near & ~flip, ~near
    only = np.flatnonzero((turns_b >= SETTLED_TURNS) & (turns == 0))
    if only.size:
        found["unstable candidate"].append(
            f"{name}: {only.size} cell(s) flip up and down in the candidate and never turn around in "
            f"the baseline (first: {only[:5].tolist()})")

    worst = np.zeros(cells)
    for t in range(wa.shape[0]):
        x, y = wa[t, :cells].astype(np.float64), wb[t, :cells].astype(np.float64)
        d = np.abs(x - y)
        d[np.isnan(x) & np.isnan(y)] = 0.0
        worst = np.maximum(worst, np.where(np.isfinite(d), d, np.inf))
    bad = np.flatnonzero(settled & (worst > wse_tol))
    if bad.size:
        found["different"].append(
            f"{name}: {bad.size} settled cell(s) differ by more than {wse_tol:g} {UNITS['length']} "
            f"(largest {worst[bad].max():.6g} {UNITS['length']}, cell {int(bad[np.argmax(worst[bad])])})")
    else:
        out["explained"].append(f"{base}/Water Surface")

    # The other water-level series and the flow series name the cell or face of each value.
    flow_floor = FLOW_FLOOR_FRACTION * largest_boundary_flow(fa)[0]
    for path, ds in sorted(walk(fa, base).items()):
        cat = category(path, ds)
        if cat == BOUNDARY_TABLE:
            # One value for the whole line: it is not settled if any of the line's faces isn't.
            by_face = path + " - Stage per Face"
            if path not in fb or by_face not in fa or "Faces" not in fa[by_face].attrs:
                continue
            owners = _column_cells(fa, by_face, faces, cells, fa[by_face].shape[-1])
            if owners is not None and near[owners].any():
                for row in boundary_columns(fa[path], fb[path], path):
                    out["explained" if row["cat"] == "wse" else "flow_at_unsettled"].append(row["path"])
            continue
        if cat not in ("wse", "flow", "face flow") or path == f"{base}/Water Surface":
            continue
        if path not in fb or fa[path].shape != fb[path].shape:
            continue  # strict L2 fails on this
        x, y = fa[path][()].astype(np.float64), fb[path][()].astype(np.float64)
        limit = wse_tol
        if cat != "wse":
            peak = float(np.nanmax(np.abs(x))) if np.isfinite(x).any() else 0.0
            limit = flow_rel_tol * max(peak, flow_floor)
        over = ~(np.abs(x - y) <= limit) & ~(np.isnan(x) & np.isnan(y))
        if not over.any():
            continue
        owners = _column_cells(fa, path, faces, cells, x.shape[1]) if x.ndim == 2 else None
        if owners is not None:
            unsettled = near[owners].any(axis=1)[None, :]
        elif path + " Cell" in fa and path + " Cell" in fb:
            ca, cb = fa[path + " Cell"][()].reshape(x.shape), fb[path + " Cell"][()].reshape(x.shape)
            unsettled = near[ca] | near[cb]
        else:
            continue
        if (unsettled | ~over).all():
            out["explained" if cat == "wse" else "flow_at_unsettled"].append(path)

    def largest(mask):
        return float(worst[mask].max()) if mask.any() else None

    listed = np.flatnonzero(near & (worst > wse_tol))
    listed = listed[np.argsort(-worst[listed])]
    out["areas"].append({
        "area": name, "tolerance_ft": tol, "cells": int(cells),
        "baseline_steps_over": over_a, "candidate_steps_over": over_b, "steps": steps,
        "settled": int(settled.sum()), "settled_over": int(bad.size), "settled_max_ft": largest(settled),
        "flip_flop": int(flip.sum()), "flip_flop_over": int((flip & (worst > wse_tol)).sum()),
        "flip_flop_max_ft": largest(flip),
        "beside": int(beside.sum()), "beside_over": int((beside & (worst > wse_tol)).sum()),
        "beside_max_ft": largest(beside),
        "candidate_flip_flop": int((turns_b >= SETTLED_TURNS).sum()),
        "flip_flop_in_both": int((flip & (turns_b >= SETTLED_TURNS)).sum()),
        "candidate_only": [int(c) for c in only[:20]],
        "not_graded_over": [{"cell": int(c), "kind": "flip-flop" if flip[c] else "beside",
                             "max_abs_ft": float(worst[c]), "turns_baseline": int(turns[c]),
                             "turns_candidate": int(turns_b[c]), "swing_baseline_ft": float(swing[c]),
                             "swing_candidate_ft": float(swing_b[c])} for c in listed[:20]],
        "not_graded_over_count": int(listed.size),
    })


def _boundary_line(path: str) -> str:
    """The "<area>/<line>" a boundary dataset belongs to."""
    group, line = path.split(BOUNDARY_GROUP, 1)
    for suffix in BOUNDARY_SUFFIXES:
        line = line.removesuffix(suffix)
    return f"{group.rsplit('/', 1)[-1]}/{line}"


def compare(baseline: Path, candidate: Path, wse_tol: float, flow_rel_tol: float,
            volume_rel_tol: float = VOLUME_REL_TOL, wet_tol: float = 0.001) -> dict:
    rep = {
        "schema": "fast-unsteady-parity/v1",
        "generated": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "baseline": {"path": str(baseline), "sha256": sha256(baseline)},
        "candidate": {"path": str(candidate), "sha256": sha256(candidate)},
        "tolerances": {"wse_ft": wse_tol, "flow_rel": flow_rel_tol, "volume_rel_of_basis": volume_rel_tol},
        "units": report_units(baseline, candidate),
    }
    UNITS.clear()
    UNITS.update(rep["units"])
    with h5py.File(baseline, "r") as fa, h5py.File(candidate, "r") as fb:
        for side, f in (("baseline", fa), ("candidate", fb)):
            u = f.get(ROOT)
            rep[side]["program_version"] = _scalar(u.attrs.get("Program Version", b"")) if u else None
            rep[side]["placeholder"] = bool(u is not None and _scalar(
                u.attrs.get(PLACEHOLDER_ATTR, b"")) == "TRUE")
            s = f.get(SUMMARY)
            rep[side]["solution"] = _scalar(s.attrs.get("Solution", b"")) if s else None
        DA, DB = walk(fa), walk(fb)
        ds, columns = [], []
        for p in sorted(set(DA) | set(DB)):
            if p not in DA or p not in DB:
                ds.append({"path": p, "status": "only in " + ("baseline" if p in DA else "candidate"),
                           "cat": category(p, DA[p] if p in DA else DB[p]), "bitwise": False})
                continue
            r = cmp_ds(DA[p], DB[p])
            r["path"], r["cat"] = p, category(p, DA[p], DB[p])
            ds.append(r)
            if r["cat"] == BOUNDARY_TABLE and p.startswith(TS):
                columns += boundary_columns(DA[p], DB[p], p)
        attrs = cmp_attrs(fa, fb)
        extent = wet_dry_extent(fa, fb, wet_tol, wse_tol)
        wse_bulk = wse_2d_bulk_summary(fa, fb, wse_tol)
        argmin_rule = argmin_threshold_rule(fa, fb, wse_tol)
        for d in ds:
            if "l2_max_abs" in argmin_rule.get(d["path"], {}):
                d["l2_max_abs"] = argmin_rule[d["path"]]["l2_max_abs"]
        settled = settled_2d(fa, fb, wse_tol, flow_rel_tol)
        largest_flow, largest_line = largest_boundary_flow(fa)
        line_volumes = boundary_volumes(fa, fb)
        vol_a, vol_b = volume_error(fa), volume_error(fb)
        basis, basis_volume = volume_basis(fa)
        vol_start, vol_inflow = _volume_attr(fa, VOLUME_START), _volume_attr(fa, VOLUME_INFLOW)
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
    # A boundary line that only one file has is another model, whatever the values in common are.
    unmatched_reasons = []
    for paths, side in ((missing, "baseline"), (extra, "candidate")):
        paths = [p for p in paths if BOUNDARY_GROUP in p]
        lines = sorted({_boundary_line(p) for p in paths})
        if paths:
            unmatched_reasons.append(f"boundary lines: {len(paths)} dataset(s) of {len(lines)} line(s) only in "
                                     f"the {side} (first line: {lines[0]})")
    l1_fail += unmatched_reasons

    # L2.
    def ts(cat):
        return [d for d in in_base + columns if d["path"].startswith(TS) and d["cat"] == cat]

    wse, flow = ts("wse"), ts("flow") + ts("face flow")
    l2_fail = list(unmatched_reasons)
    unsettled_ok = []  # the L2 failures the settled-cell grade decides instead
    flow_2d = []  # flow failures inside 2D areas, which an unconverged baseline can't grade
    metrics = {}
    has_2d = any("2D Flow Areas" in p for p in base_paths)

    def l2_abs(r):
        # Rows that pass the argmin-threshold rule do not count against the WSE tolerance.
        return r.get("l2_max_abs", r["max_abs"])

    def worst(rows):
        vals = [r for r in rows if r.get("status") == "numeric"]
        return max(vals, key=l2_abs, default=None)

    for label, rows in (("wse", wse), ("flow", flow)):
        bad_shape = [r["path"] for r in rows if r["status"] != "numeric"]
        nan_bad = sum(r.get("nan_mismatch", 0) for r in rows)
        w = worst(rows)
        metrics[label] = {
            "datasets": len(rows),
            "max_abs": None if w is None else l2_abs(w),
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
        l2_fail.append(f"max |dWSE| {metrics['wse']['max_abs']:.6g} {UNITS['length']} > {wse_tol} {UNITS['length']}")
        over = [r["path"] for r in wse if r.get("status") == "numeric" and l2_abs(r) > wse_tol]
        if all("/2D Flow Areas/" in p for p in over):
            outside = [p for p in over if p not in settled["explained"]]
            if settled["status"] == "pass" and outside:
                settled["status"] = "fail"
                settled["reasons"].append(
                    f"{len(outside)} other 2D water-level dataset(s) differ by more than "
                    f"{wse_tol} {UNITS['length']} at settled cells (first: {outside[0].removeprefix(TS + '/')})")
            unsettled_ok.append(l2_fail[-1])
    graded = []
    for path, rec in argmin_rule.items():
        short = path.removeprefix(TS + "/")
        if rec.get("status") != "applied":
            l2_fail.append(f"argmin-threshold rule: {short}: {rec.get('status')}")
            continue
        if rec["bound_exceeded"]:
            l2_fail.append(f"argmin-threshold rule: {len(rec['rows'])} of {rec['rows_total']} rows "
                           f"of {short} need the rule (> {100.0 * ARGMIN_RULE_MAX_FRACTION:g}%)")
            unsettled_ok.append(l2_fail[-1])
        for row in rec["rows"]:
            graded.append({"dataset": path, **row})
            if not row["pass"] and not rec["bound_exceeded"]:
                l2_fail.append(f"argmin-threshold rule: {short} row {row['row']} fails "
                               f"condition(s) {', '.join(row['failed'])}")
                unsettled_ok.append(l2_fail[-1])
    metrics["argmin_threshold"] = {"rows": sum(1 for g in graded if g["pass"]), "graded": graded}
    # A flow series is measured against its own peak, or against the floor when it peaks below it.
    flow_floor = FLOW_FLOOR_FRACTION * largest_flow
    flow_rows = [r for r in flow if r.get("status") == "numeric"]
    for r in flow_rows:
        r["rel"] = r["max_abs"] / max(r["max_abs_baseline"] or 1.0, flow_floor)
    below = [r for r in flow_rows if r["max_abs_baseline"] < flow_floor]
    worst_rel = max(flow_rows, key=lambda r: r["rel"], default=None)
    worst_below = max(below, key=lambda r: r["max_abs"], default=None)
    metrics["flow"].update({
        "max_rel": None if worst_rel is None else worst_rel["rel"],
        "worst_rel_dataset": None if worst_rel is None else worst_rel["path"],
        "floor": {
            "largest_boundary_flow": largest_flow, "line": largest_line, "fraction": FLOW_FLOOR_FRACTION,
            "scale": flow_floor, "limit": flow_rel_tol * flow_floor, "datasets_below": len(below),
            "max_abs_below": None if worst_below is None else worst_below["max_abs"],
            "worst_dataset_below": None if worst_below is None else worst_below["path"],
            # The ones the floor changes: over the tolerance if measured against their own peak.
            "series": [{"path": r["path"], "max_abs": r["max_abs"], "peak": r["max_abs_baseline"],
                        "pass": r["rel"] <= flow_rel_tol}
                       for r in sorted(below, key=lambda r: -r["max_abs"])
                       if r["max_abs"] > flow_rel_tol * (r["max_abs_baseline"] or 1.0)],
        },
    })
    if worst_rel is not None and worst_rel["rel"] > flow_rel_tol:
        l2_fail.append(f"max |dQ|/max|Q| {worst_rel['rel']:.6g} > {flow_rel_tol}")
        over = [r["path"] for r in flow_rows if r["rel"] > flow_rel_tol]
        if all("/2D Flow Areas/" in p for p in over):
            flow_2d.append(l2_fail[-1])
            outside = [p for p in over if p not in settled["flow_at_unsettled"]]
            if not outside:
                unsettled_ok.append(l2_fail[-1])
            elif settled["status"] == "pass":
                settled["status"] = "fail"
                settled["reasons"].append(
                    f"{len(outside)} 2D flow dataset(s) differ by more than {flow_rel_tol:g} of their peak "
                    f"away from ungraded cells (first: {outside[0].removeprefix(TS + '/')})")
        settled["flow_over"] = [
            {"path": r["path"], "max_abs_cfs": r["max_abs"], "peak_cfs": r["max_abs_baseline"],
             "graded": r["path"] not in settled["flow_at_unsettled"]}
            for r in flow if r["path"] in set(over)]
    vol = metrics["volume"] = {
        "baseline_error_acre_ft": vol_a, "candidate_error_acre_ft": vol_b,
        "gap_acre_ft": None, "basis": basis, "basis_volume_acre_ft": basis_volume,
        "initial_volume_acre_ft": vol_start, "inflow_acre_ft": vol_inflow,
        "gap_pct_of_basis": None, "limit_acre_ft": None,
    }
    if vol_a is None or vol_b is None or not np.isfinite(vol_a) or not np.isfinite(vol_b):
        l2_fail.append(f"volume: accounting error not comparable (baseline {vol_a}, candidate {vol_b})")
    elif basis_volume is None or basis_volume <= 0:
        l2_fail.append(f"volume: no positive volume basis in the baseline's {VOLUME} "
                       f"({VOLUME_INFLOW!r}, {VOLUME_START!r})")
    else:
        gap = abs(vol_b - vol_a)
        limit = volume_rel_tol * basis_volume
        vol.update(gap_acre_ft=gap, gap_pct_of_basis=100.0 * gap / basis_volume, limit_acre_ft=limit)
        if gap > limit:
            l2_fail.append(f"volume: |candidate - native| error {gap:.6g} {UNITS['volume']} "
                           f"({vol['gap_pct_of_basis']:.6g}% of {basis} {basis_volume:.6g} {UNITS['volume']}) "
                           f"> {100.0 * volume_rel_tol:g}%")
    # The accounting error can agree while water left through a line only one of the files has.
    vol["boundary_volumes"] = line_volumes
    vol["boundary_volumes_differ"] = []
    for row in line_volumes:
        name = f"{row['area']} {row['name']}"
        if row["gap"] is None or not np.isfinite(row["gap"]):
            why = f"{name}: baseline {row['baseline']}, candidate {row['candidate']}"
        elif basis_volume and row["gap"] > volume_rel_tol * basis_volume:
            why = (f"{name}: {row['candidate']:.6g} against native {row['baseline']:.6g} {UNITS['volume']}, more than "
                   f"{100.0 * volume_rel_tol:g}% of {basis} {basis_volume:.6g} {UNITS['volume']} apart")
        else:
            continue
        vol["boundary_volumes_differ"].append(name)
        l2_fail.append(f"boundary volume: {why}")
    metrics["wet_dry_extent"] = extent["status"]
    metrics["wet_dry"] = extent
    metrics["wse_2d_bulk"] = wse_bulk
    if extent.get("unexplained"):
        l2_fail.append(f"2D wet/dry extent: {extent['unexplained']} disagreement(s) with "
                       f"|dWSE| > {wse_tol} {UNITS['length']}")
        unsettled_ok.append(l2_fail[-1])
    # Strict count (p4b): any wet/dry change on physical cells, reported without gating L2.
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
    elif settled["status"] == "pass" and set(l2_fail) <= set(unsettled_ok):
        verdict = "L2-settled"
    elif settled["status"] == "not graded" and set(l2_fail) <= set(unsettled_ok + flow_2d):
        verdict = "not graded"
    else:
        verdict = "not at parity"
    detail = verdict
    if verdict == "L2" and metrics["argmin_threshold"]["rows"]:
        detail = f"L2 (argmin-threshold rule: {metrics['argmin_threshold']['rows']} rows)"
    rep.update({
        "verdict": verdict,
        "verdict_detail": detail,
        "at_parity": verdict in ("L1", "L2", "L2-settled"),
        "l1": {"pass": not l1_fail, "reasons": l1_fail},
        "l2": {"pass": not l2_fail, "reasons": l2_fail, "metrics": metrics},
        "settled_2d": settled,
        "counts": {
            "baseline_datasets": len(DA), "candidate_datasets": len(DB),
            "bitwise": sum(1 for d in in_base if d.get("bitwise")),
            "missing_in_candidate": len(missing), "extra_in_candidate": len(extra),
            "shape_or_dtype_differ": len(shape_bad),
        },
        "missing_in_candidate": missing,
        "extra_in_candidate": extra,
        "datasets": ds,
        "boundary_columns": columns,
        "summary_attrs": attrs,
    })
    return rep


def _settled_markdown(st: dict, fmt, units: dict) -> list[str]:
    ft, cfs = units["length"], units["flow"]
    if not st["areas"]:
        return ["", f"Settled 2D cells: {'; '.join(st['reasons'])}."] if st["reasons"] else []
    lines = ["", "## Settled 2D cells", "",
             f"{st['status'][0].upper() + st['status'][1:]}. Cells are sorted from the baseline alone (docs/settled-parity.md)."]
    lines += [""] + [f"- {r}" for r in st["reasons"]] if st["reasons"] else []
    if st.get("flow_over"):
        lines += ["", "Flow series over the flow tolerance. One that is over it only at faces of ungraded cells "
                  "is not graded.", "",
                  f"| Flow series | Largest difference ({cfs}) | Peak ({cfs}) | Graded |", "|---|---:|---:|---|"]
        lines += [f"| `{r['path'].removeprefix(TS + '/')}` | {fmt(r['max_abs_cfs'])} | {fmt(r['peak_cfs'])} | "
                  f"{'yes' if r['graded'] else 'no'} |" for r in st["flow_over"]]
    for a in st["areas"]:
        tol = f"{a['tolerance_ft']:g} {ft}"
        lines += ["", f"{a['area']}: steps accepted over {tol}: baseline {a['baseline_steps_over']}, "
                  f"candidate {a['candidate_steps_over']}, of {a['steps']}. Flip-flop cells: baseline "
                  f"{a['flip_flop']}, candidate {a['candidate_flip_flop']}, in both {a['flip_flop_in_both']}.",
                  "", f"| Cells | Number | Over the WSE tolerance | Largest difference ({ft}) | Graded |",
                  "|---|---:|---:|---:|---|"]
        for key, title in (("settled", "Settled"), ("flip_flop", "Flip-flop"),
                           ("beside", f"Within {SETTLED_FACES} faces of a flip-flop cell")):
            lines.append(f"| {title} | {a[key]} | {a[key + '_over']} | {fmt(a[key + '_max_ft'])} | "
                         f"{'yes' if key == 'settled' else 'no'} |")
        if a["not_graded_over"]:
            lines += ["", f"Ungraded cells over the WSE tolerance, largest first "
                      f"({len(a['not_graded_over'])} of {a['not_graded_over_count']}):", "",
                      f"| Cell | Kind | Largest difference ({ft}) | Turns, baseline / candidate | "
                      f"Largest turn ({ft}), baseline / candidate |", "|---:|---|---:|---:|---:|"]
            lines += [f"| {c['cell']} | {c['kind']} | {fmt(c['max_abs_ft'])} | {c['turns_baseline']} / "
                      f"{c['turns_candidate']} | {fmt(c['swing_baseline_ft'])} / "
                      f"{fmt(c['swing_candidate_ft'])} |" for c in a["not_graded_over"]]
    return lines


def _short(path: str | None) -> str:
    return "n/a" if path is None else f"`{path.removeprefix(TS + '/')}`"


def markdown(rep: dict, label: str, noise_floor: str | None) -> str:
    units = rep.get("units", US_UNITS)
    ft, vol = units["length"], units["volume"]
    c, m = rep["counts"], rep["l2"]["metrics"]
    fmt = lambda v: "n/a" if v is None else f"{v:.6g}"
    lines = [
        f"# Parity report: {label}",
        "",
        f"Generated {rep['generated']} by `harness/compare.py` (schema `{rep['schema']}`).",
        "",
        f"**Verdict: {rep.get('verdict_detail', rep['verdict'])}**"
        + ("" if rep["at_parity"] or rep["verdict"] != "not at parity" else " (not at parity)"),
        "",
        "| | Path | SHA-256 | Program version | Placeholder |",
        "|---|---|---|---|---|",
    ]
    for side in ("baseline", "candidate"):
        s = rep[side]
        lines.append(f"| {side} | `{s['path']}` | `{s['sha256'][:16]}…` | {s['program_version']} | "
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
        f"Tolerances: |dWSE| <= {rep['tolerances']['wse_ft']} {ft}; |dQ| <= {rep['tolerances']['flow_rel']} "
        f"x max|Q|; |volume error - native's| <= {100.0 * rep['tolerances']['volume_rel_of_basis']:g}% "
        f"of the native volume basis.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| WSE datasets / max abs diff ({ft}) / NaN mismatches | {m['wse']['datasets']} / {fmt(m['wse']['max_abs'])} / {m['wse']['nan_mismatch']} |",
        f"| Flow datasets / max abs diff ({rep.get('units', US_UNITS)['flow']}) / max rel / NaN mismatches | {m['flow']['datasets']} / {fmt(m['flow']['max_abs'])} / {fmt(m['flow'].get('max_rel'))} / {m['flow']['nan_mismatch']} |",
        f"| Largest WSE difference is in | {_short(m['wse']['worst_dataset'])} |",
        f"| Largest flow difference is in | {_short(m['flow']['worst_dataset'])} |",
        f"| Largest relative flow difference is in | {_short(m['flow'].get('worst_rel_dataset'))} |",
        f"| Volume error, baseline / candidate ({vol}) | {fmt(m['volume']['baseline_error_acre_ft'])} / {fmt(m['volume']['candidate_error_acre_ft'])} |",
        f"| Volume gap ({vol}) / % of basis | {fmt(m['volume']['gap_acre_ft'])} / {fmt(m['volume']['gap_pct_of_basis'])} |",
        f"| Volume basis / value ({vol}) | {m['volume']['basis'] or 'n/a'} / {fmt(m['volume']['basis_volume_acre_ft'])} |",
        f"| Native initial volume / boundary inflow ({vol}) | {fmt(m['volume'].get('initial_volume_acre_ft'))} / {fmt(m['volume'].get('inflow_acre_ft'))} |",
        f"| Wet/dry extent | {m['wet_dry_extent']} |",
    ]
    lines += [f"| {r['area']} {r['name']}, baseline / candidate ({vol}) | {fmt(r['baseline'])} / "
              f"{fmt(r['candidate'])} |" for r in m["volume"].get("boundary_volumes", [])]
    bulk = m.get("wse_2d_bulk") or {}
    if bulk.get("areas"):
        tol_s = f"{bulk.get('wse_tol_ft', rep['tolerances']['wse_ft']):g}"
        lines.append(
            f"| 2D bulk WSE (<= {tol_s} {ft}) / p99.99 / max | "
            f"{bulk['pct_cells_within_tol']:.4f}% of cells "
            f"({bulk['cells_within_tol']}/{bulk['total_cells']}, "
            f"{bulk['cells_over_tol']} > {tol_s} {ft}) / "
            f"{fmt(bulk['p99_99_abs_ft'])} {ft} / {fmt(bulk['max_abs_ft'])} {ft} |"
        )
    lines += [
        "",
        f"{'Pass' if rep['l2']['pass'] else 'Fail'}.",
        "",
    ] + [f"- {r}" for r in rep["l2"]["reasons"]]
    if (not rep["l2"]["pass"] and bulk.get("areas") and bulk.get("cells_over_tol", 0) > 0
            and bulk.get("pct_cells_within_tol", 0.0) >= 99.99):
        tol_s = f"{bulk.get('wse_tol_ft', rep['tolerances']['wse_ft']):g}"
        lines += [
            "",
            f"Isolated outlier cells: {bulk['cells_over_tol']} of {bulk['total_cells']} physical "
            f"2D cells ({100.0 - bulk['pct_cells_within_tol']:.4f}%) exceed {tol_s} {ft} while "
            f"{bulk['pct_cells_within_tol']:.4f}% stay within tolerance "
            "(see docs/known-gaps.md on isolated cycling slivers).",
        ]
    floor = m["flow"].get("floor") or {}
    if floor.get("datasets_below"):
        q = units["flow"]
        lines += ["", "### Flow series below the floor", "",
                  f"The largest boundary-line flow is {fmt(floor['largest_boundary_flow'])} {q} ({floor['line']}). "
                  f"{floor['datasets_below']} flow series peak below {100.0 * floor['fraction']:g}% of it. Their limit is "
                  f"{fmt(floor['limit'])} {q}, not a share of their own peak. The largest difference in them is "
                  f"{fmt(floor['max_abs_below'])} {q}, in {_short(floor['worst_dataset_below'])}."]
        if floor["series"]:
            lines += ["", "Those over the tolerance when measured against their own peak:", "",
                      f"| Flow series | Largest difference ({q}) | Peak ({q}) | Result |", "|---|---:|---:|---|"]
            lines += [f"| {_short(r['path'])} | {fmt(r['max_abs'])} | {fmt(r['peak'])} | "
                      f"{'pass' if r['pass'] else 'fail'} |" for r in floor["series"][:20]]
            if len(floor["series"]) > 20:
                lines += ["", f"The first 20 of {len(floor['series'])}; `report.json` has them all."]
    lines += _settled_markdown(rep["settled_2d"], fmt, units)
    rule = m.get("argmin_threshold", {})
    if rule.get("graded"):
        lines += ["", "### Argmin-threshold rule", "",
                  f"{len(rule['graded'])} row(s) graded by membership, {rule['rows']} passed "
                  "(docs/argmin-threshold-rule.md). The WSE maximum above excludes the rows that "
                  "passed.", "",
                  "| Dataset | Row | Baseline cell / value | Candidate cell / value | Threshold cell | Result |",
                  "|---|---|---|---|---|---|"]
        for g in rule["graded"]:
            result = "pass" if g["pass"] else "fail (" + ", ".join(g["failed"]) + ")"
            lines.append(f"| `{g['dataset'].removeprefix(TS + '/')}` | {g['row']} | "
                         f"{g['baseline_cell']} / {g['baseline_value']:.9g} | "
                         f"{g['candidate_cell']} / {g['candidate_value']:.9g} | "
                         f"{g['threshold_cell']} | {result} |")
    for gate in L3_GATES:
        if gate not in rep:
            continue
        l3 = rep[gate]
        lines += ["", f"## Proposed {L3_GATES[gate][0]} L3", "",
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
    ap.add_argument("--wse-tol", type=float, default=None,
                    help="L2 limit on |dWSE| in the results' length unit "
                         "(default 0.01 ft, or 0.003 m for SI results)")
    ap.add_argument("--flow-rel-tol", type=float, default=1e-3)
    ap.add_argument("--volume-rel-tol", type=float, default=VOLUME_REL_TOL,
                    help="L2 limit on |candidate - native| volume error as a fraction of the "
                         "native volume basis (default 0.001 = 0.1%%)")
    ap.add_argument("--wet-depth-tol", type=float, default=None,
                    help="2D cell depth above which a cell counts as wet "
                         "(default 0.001 ft, or 0.0003 m for SI results)")
    alt = ap.add_mutually_exclusive_group()
    alt.add_argument("--swe-native-8", type=Path,
                     help="evaluate the proposed SWE-ELM L3 gate with this eight-core native HDF; "
                          "--baseline is then the one-core native")
    alt.add_argument("--dw-native-8", type=Path,
                     help="the same for a diffusion-wave plan")
    ap.add_argument("--require", choices=["L1", "L2", "L2-settled", "L3"], default=None,
                    help="exit 1 unless this level (or stricter) is reached")
    a = ap.parse_args(argv)
    gate, native_8 = ("dw_l3", a.dw_native_8) if a.dw_native_8 else ("swe_l3", a.swe_native_8)
    if a.require == "L3" and native_8 is None:
        ap.error("--require L3 needs --swe-native-8 or --dw-native-8")
    try:
        default_wse, default_wet = DEFAULT_TOLERANCES[report_units(a.baseline, a.candidate)["system"]]
    except (ValueError, OSError) as error:
        ap.error(str(error))
    rep = compare(a.baseline, a.candidate,
                  default_wse if a.wse_tol is None else a.wse_tol, a.flow_rel_tol,
                  a.volume_rel_tol, default_wet if a.wet_depth_tol is None else a.wet_depth_tol)
    if native_8 is not None:
        try:
            rep[gate] = compare_native_l3(a.baseline, native_8, a.candidate, gate)
        except (KeyError, ValueError, OSError) as error:
            ap.error(f"invalid L3 evidence: {error}")
    label = a.label or a.candidate.name
    rep["label"] = label
    rep["noise_floor"] = a.noise_floor
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "report.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    (a.out_dir / "report.md").write_text(markdown(rep, label, a.noise_floor), encoding="utf-8")
    print(f"{label}: {rep['verdict_detail']}  (L1 {'pass' if rep['l1']['pass'] else 'fail'}; "
          f"L2 {'pass' if rep['l2']['pass'] else 'fail'}) -> {a.out_dir / 'report.md'}")
    if native_8 is not None:
        print(f"Proposed {L3_GATES[gate][0]} L3: {'pass' if rep[gate]['pass'] else 'fail'}")
    if a.require == "L3":
        return 0 if rep[gate]["pass"] else 1
    if a.require == "L1":
        return 0 if rep["verdict"] == "L1" else 1
    if a.require == "L2":
        return 0 if rep["verdict"] in ("L1", "L2") else 1
    if a.require == "L2-settled":
        return 0 if rep["at_parity"] else 3 if rep["verdict"] == "not graded" else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
