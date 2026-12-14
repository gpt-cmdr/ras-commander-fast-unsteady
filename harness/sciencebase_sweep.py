"""ScienceBase FD 1D sweep against retained native references.

usage: python sweep-release.py <exe> <oracle_root> <out_dir>
Records: <oracle_root>/corpus-sciencebase/retry/*.json. Their absolute paths are re-rooted at\n<oracle_root> after the first "fast-unsteady" folder.
Compares with harness/compare.py at L1 and L2 (0.01 ft); prints one JSON line per case.
Every solve runs with --require-intel-libm: set FAST_UNSTEADY_INTEL_LIBM (docs/libm.md).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

exe, root, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(Path.cwd() / "harness"))
import compare  # noqa: E402

def remap(p: str) -> Path:
    parts = p.replace("\\", "/").split("/fast-unsteady/", 1)
    return root / parts[1] if len(parts) == 2 else Path(p)


out.mkdir(parents=True, exist_ok=True)
for rec in sorted((root / "corpus-sciencebase/retry").glob("*.json")):
    r = json.loads(rec.read_text())
    key = r["key"]
    status = {"key": key}
    if r.get("solution") != "Unsteady Finished Successfully" or not r.get("bundle") or not r.get("native"):
        status["status"] = "no native reference"
        print(json.dumps(status), flush=True)
        continue
    bundle, native = remap(r["bundle"]), remap(r["native"])
    folder = out / key
    folder.mkdir(exist_ok=True)
    result = folder / "result.hdf"
    # A report from an earlier sweep must not survive a refusal in this one.
    for stale in (result, folder / "report.json"):
        if stale.exists():
            stale.unlink()
    t0 = time.perf_counter()
    proc = subprocess.run([str(exe), "solve", str(bundle), "--out", str(result), "--require-intel-libm"],
                          capture_output=True, timeout=900)
    status["rust_process_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    (folder / "solve.json").write_bytes(proc.stdout)
    # The flag comes from the receipt's entries; every record with an entry exits 4.
    try:
        receipt = json.loads(proc.stdout)
        status["omitted_outputs"] = bool(receipt.get("omitted_outputs", {}).get("entries"))
    except (ValueError, AttributeError):
        status["omitted_outputs"] = proc.returncode == 4
    (folder / "solve.stderr").write_bytes(proc.stderr)
    # Exit 4 is "completed with omitted outputs" (docs/omitted-outputs.md): results were written.
    if proc.returncode not in (0, 4):
        try:
            s = json.loads(proc.stdout)
            status["refusals"] = [f.get("key") for f in s.get("refusals", [])] or s.get("error")
        except ValueError:
            status["refusals"] = proc.stderr.decode(errors="replace").strip()[:200]
        status["status"] = "refused" if proc.returncode == 3 else f"exit {proc.returncode}"
        print(json.dumps(status), flush=True)
        continue
    rep = compare.compare(native, result, 0.01, 0.005)
    (folder / "report.json").write_text(json.dumps(rep, indent=2))
    status["status"] = rep["verdict"] if rep["at_parity"] else "divergent"
    status["counts"] = rep["counts"]
    status["attrs_matched"] = sum(a["bitwise"] and not a["volatile"] for a in rep["summary_attrs"])
    status["attrs_total"] = sum(not a["volatile"] for a in rep["summary_attrs"])
    status["max_abs_wse"] = rep["l2"]["metrics"]["wse"]["max_abs"]
    print(json.dumps(status), flush=True)
