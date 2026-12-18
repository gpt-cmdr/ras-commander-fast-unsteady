"""Open result HDFs with ras-commander's HDF readers and report what each reader returns.

The P0 exit gate: a fast-unsteady result HDF must open in the same readers that consume native
results. Each reader is called on every file given; the report records success, the returned
shape or a short value, and any exception.

Usage:
    python harness/check_ras_commander_open.py FILE.hdf [FILE.hdf ...] [--json OUT.json]

Requires ras-commander (any recent release) in the active environment.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path


def describe(v):
    if v is None:
        return "None"
    shape = getattr(v, "shape", None)
    if shape is not None:
        return f"{type(v).__name__} shape={tuple(shape)}"
    dims = getattr(v, "sizes", None)
    if dims is not None:
        return f"{type(v).__name__} dims={dict(dims)}"
    if isinstance(v, str):
        return f"str[{len(v)}] {v[:80]!r}"
    return f"{type(v).__name__} {str(v)[:80]}"


def readers():
    from ras_commander.hdf import HdfResultsPlan, HdfResultsXsec

    return [
        ("HdfResultsPlan.is_steady_plan", HdfResultsPlan.is_steady_plan),
        ("HdfResultsPlan.get_unsteady_info", HdfResultsPlan.get_unsteady_info),
        ("HdfResultsPlan.get_unsteady_summary", HdfResultsPlan.get_unsteady_summary),
        ("HdfResultsPlan.get_volume_accounting", HdfResultsPlan.get_volume_accounting),
        ("HdfResultsPlan.get_compute_messages_hdf_only", HdfResultsPlan.get_compute_messages_hdf_only),
        ("HdfResultsXsec.get_xsec_timeseries", HdfResultsXsec.get_xsec_timeseries),
    ]


def check(path: Path) -> list:
    rows = []
    for name, fn in readers():
        try:
            v = fn(path)
            rows.append({"reader": name, "ok": v is not None, "result": describe(v)})
        except Exception as e:  # noqa: BLE001 - every failure is the evidence
            rows.append({"reader": name, "ok": False, "error": f"{type(e).__name__}: {e}",
                         "trace": traceback.format_exc(limit=3)})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    import ras_commander

    out = {"ras_commander_version": getattr(ras_commander, "__version__", "unknown"), "files": {}}
    all_ok = True
    for f in a.files:
        rows = check(f)
        out["files"][str(f)] = rows
        print(f"== {f}")
        for r in rows:
            all_ok &= r["ok"]
            print(f"  {'OK  ' if r['ok'] else 'FAIL'} {r['reader']}: {r.get('result') or r.get('error')}")
    out["all_ok"] = all_ok
    if a.json:
        a.json.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
