"""Frozen stock FD 1D sweep: every one-core stock plan baseline through `fast-unsteady solve`.

usage: python harness/stock_sweep.py <exe> <oracle_root> <out_dir>

The plan list is <oracle_root>/p2c/round2/sweep-round2-verified/index.json, plus the JH p04,
3R p02 and JH p03 baselines. Recorded absolute paths are re-rooted at <oracle_root> after the
first "fast-unsteady" folder. Derived variants that have their own gates are skipped, as in the
qualification sweep. Set FAST_UNSTEADY_INTEL_LIBM to the libmmd.dll in HEC-RAS 7.0.2's x64 folder;
every solve runs with --require-intel-libm and is refused without it.
Prints one JSON line per plan and writes <out_dir>/index.json.
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import h5py

exe, root, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
here = Path(__file__).resolve().parent


def remap(p: str) -> Path:
    parts = p.replace("\\", "/").split("/fast-unsteady/", 1)
    return root / parts[1] if len(parts) == 2 else Path(p)


index = json.loads((root / "p2c/round2/sweep-round2-verified/index.json").read_text())
files = [remap(row["baseline"]) for row in index]
EXCLUDED = {"j03l_p03", "sain", "salat", "sacpure", "sacurve", "sacurve2", "sacurve3", "jh_lpi",
            "jh_pard", "3r_pard", "net3", "overflow03_1m"}
out.mkdir(parents=True, exist_ok=True)
seen, table = set(), []
for h in files:
    case = h.parent.parent.name
    if case.lower() in EXCLUDED:
        continue
    try:
        with h5py.File(h) as f:
            if "Results/Unsteady/Output" not in f:
                continue
            if int(f["Plan Data/Plan Parameters"].attrs.get("1D Cores", 1)) != 1:
                continue
            title = str(f["Plan Data/Plan Information"].attrs.get("Plan Title", ""))
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"plan": h.name, "skip": str(e)}), flush=True)
        continue
    key = (h.name.lower(), title)
    if key in seen:
        continue
    seen.add(key)
    dst = out / f"{len(table) + 1:02}-{h.name}"
    if dst.exists():
        dst.unlink()
    # A report left by an earlier sweep must not be read as this run's (refused or failed compare).
    shutil.rmtree(dst.with_suffix(""), ignore_errors=True)
    x = subprocess.run([str(exe), "solve", str(h), "--out", str(dst), "--require-intel-libm"],
                       text=True, capture_output=True)
    row = {"plan": h.name, "case": case, "title": title, "exit": x.returncode}
    # Exit 4 is "completed with omitted outputs" (docs/omitted-outputs.md): the results exist and
    # are compared exactly as for exit 0.
    if x.returncode in (0, 4):
        rep_dir = dst.with_suffix("")
        subprocess.run([sys.executable, str(here / "compare.py"), "--baseline", str(h), "--candidate", str(dst),
                        "--out-dir", str(rep_dir)], capture_output=True, text=True)
        rep = rep_dir / "report.json"
        if rep.exists():
            j = json.loads(rep.read_text())
            ic = next((e for e in j["datasets"] if e["path"].endswith("/Starting Differences WSE")), None)
            mism = None
            if ic:
                with h5py.File(h) as n, h5py.File(dst) as c:
                    a, b = n[ic["path"]][0], c[ic["path"]][0]
                    mism = int((a.view("u4") != b.view("u4")).sum())
            row.update(L1=j["l1"]["pass"] and j["counts"]["extra_in_candidate"] == 0, ic_mismatched=mism,
                       bitwise_datasets=sum(v.get("bitwise", False) for v in j["datasets"]),
                       datasets=len(j["datasets"]),
                       bitwise_summary=sum(v.get("bitwise", False) for v in j["summary_attrs"] if not v.get("volatile")),
                       summary=sum(not v.get("volatile") for v in j["summary_attrs"]))
        else:
            row["compare_error"] = True
    else:
        row["L1"] = False
        row["stdout"] = x.stdout[-400:]
    table.append(row)
    print(json.dumps(row), flush=True)
(out / "index.json").write_text(json.dumps(table, indent=2))
