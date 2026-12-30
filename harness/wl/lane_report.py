#!/usr/bin/env python3
"""Write the WL lane's own outputs for one BE17b solve: the per-step exchange log and a summary.

    python -I lane_report.py --candidate <candidate.p17.hdf> --solve-log <solve.log>
        --report <compare report.json> --meta <lane-meta.json> --out <upload folder>

Outputs (all ours, no native values beyond the comparator's summary figures):
  exchange-log.csv   one row per exchange step from the candidate's
                     "Fast Unsteady Direct Interface Diagnostics" group: step, time stamp,
                     accepted FD inflow, mapped DW outflow, FD minus DW (cfs, full precision)
  lane-summary.json  head, solver, input and binary hashes, timings, verdict, WSE/flow/volume
  lane-summary.md    the same as a table (also appended to the job summary)
The candidate HDF itself is never copied to the upload folder.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import h5py

GROUP_NAME = "Fast Unsteady Direct Interface Diagnostics"
SERIES = ["Accepted FD Inflow", "Mapped DW Outflow", "FD Inflow Minus DW Outflow"]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_group(f: h5py.File) -> str | None:
    hits = []
    f.visit(lambda name: hits.append(name) if name.endswith(GROUP_NAME) else None)
    return hits[0] if hits else None


def exchange_log(candidate: Path, out: Path) -> dict:
    with h5py.File(candidate, "r") as f:
        group = find_group(f)
        if group is None:
            return {"status": f"absent: no '{GROUP_NAME}' group in the candidate (head without diagnostics?)"}
        g = f[group]
        stamps = [s.decode() if isinstance(s, bytes) else str(s) for s in g["Time Date Stamp"][()]]
        cols = {name: g[name][()] for name in SERIES}
    path = out / "exchange-log.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["step", "time_date_stamp"] + [n.lower().replace(" ", "_") + "_cfs" for n in SERIES])
        for i, stamp in enumerate(stamps):
            w.writerow([i + 1, stamp.strip()] + [repr(float(cols[n][i])) for n in SERIES])
    diff = cols["FD Inflow Minus DW Outflow"]
    return {
        "status": "written", "group": group, "steps": len(stamps), "file": path.name, "sha256": sha(path),
        "max_abs_fd_minus_dw_cfs": float(max(abs(float(x)) for x in diff)) if len(diff) else None,
    }


def solve_facts(log: Path) -> dict:
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    facts = {}
    m = re.search(r"(\d+) discarded sweeps; FD inflow and DW outflow integrals \(ft3\) \[([^\]]*)\]", text)
    if m:
        facts["discarded_sweeps"] = int(m.group(1))
        facts["fd_inflow_dw_outflow_ft3"] = [float(x) for x in m.group(2).split(",")]
    m = re.search(r"test result: (\w+)\. (\d+) passed; (\d+) failed.*finished in ([0-9.]+)s", text)
    if m:
        facts["test_result"] = m.group(1)
        facts["passed"], facts["failed"] = int(m.group(2)), int(m.group(3))
        facts["test_seconds"] = float(m.group(4))
    return facts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--solve-log", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--meta", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    meta = json.loads(a.meta.read_text(encoding="utf-8-sig"))
    rep = json.loads(a.report.read_text(encoding="utf-8"))
    m = rep["l2"]["metrics"]
    summary = {
        "schema": "wl-lane-summary/v1",
        **meta,
        "candidate_sha256": sha(a.candidate),
        "solve": solve_facts(a.solve_log),
        "exchange_log": exchange_log(a.candidate, a.out),
        "compare": {
            "verdict": rep["verdict_detail"],
            "l1_reasons": rep["l1"]["reasons"], "l2_reasons": rep["l2"]["reasons"],
            "datasets_bitwise": f"{rep['counts']['bitwise']}/{rep['counts']['baseline_datasets']}",
            "extra_in_candidate": rep["counts"]["extra_in_candidate"],
            "wse_max_abs_ft": m["wse"]["max_abs"], "wse_worst": m["wse"].get("worst_dataset"),
            "flow_max_rel": m["flow"].get("max_rel"), "flow_worst": m["flow"].get("worst_rel_dataset") or m["flow"].get("worst_dataset"),
            "volume_error_native_acre_ft": m["volume"].get("baseline_error_acre_ft"),
            "volume_error_candidate_acre_ft": m["volume"].get("candidate_error_acre_ft"),
            "volume_gap_pct_of_inflow": m["volume"].get("gap_pct_of_basis"),
            "wet_dry": m.get("wet_dry", {}).get("status") if isinstance(m.get("wet_dry"), dict) else m.get("wet_dry"),
            "report_json_sha256": sha(a.report),
        },
    }
    (a.out / "lane-summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    c, s, x = summary["compare"], summary["solve"], summary["exchange_log"]
    lines = [
        f"### WL lane: {meta.get('case')} / {meta.get('solver')} on {meta.get('head_sha')}", "",
        "| item | value |", "|---|---|",
        f"| verdict (native {meta.get('native_sha256', '')[:8]}) | {c['verdict']} |",
        f"| datasets bitwise | {c['datasets_bitwise']} (extra in candidate: {c['extra_in_candidate']}) |",
        f"| WSE max abs (ft), limit 0.01 | {c['wse_max_abs_ft']} |",
        f"| flow max rel, limit 1e-3 | {c['flow_max_rel']} ({c['flow_worst']}) |",
        f"| volume error native / candidate (acre-ft) | {c['volume_error_native_acre_ft']} / {c['volume_error_candidate_acre_ft']} |",
        f"| volume gap (% of inflow), limit 0.1 | {c['volume_gap_pct_of_inflow']} |",
        f"| wet/dry | {c['wet_dry']} |",
        f"| discarded sweeps | {s.get('discarded_sweeps')} |",
        f"| solve test seconds | {s.get('test_seconds')} |",
        f"| exchange log | {x.get('status')} {x.get('steps', '')} steps sha256 {x.get('sha256', '')} |",
        f"| libmmd.dll | {meta.get('libmmd_sha256')} |",
        f"| inputs SHA256SUMS | {meta.get('inputs_sha256sums')} |",
        f"| candidate sha256 (not uploaded) | {summary['candidate_sha256']} |",
    ]
    (a.out / "lane-summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
