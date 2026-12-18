"""`fast-unsteady capabilities` for every unit of one shard (read-only on the inputs).

usage: python3 -I cap_run.py <units.csv> <shard> <n_shards> <out_dir> <fast-unsteady binary> [timeout_s]

Writes <out_dir>/cap/<unit_id>.json (the raw stdout) and <out_dir>/shard-<shard>.csv (one row per
unit). The units CSV needs the columns `unit_id` and `plan_path`. A report is read for exit 0
(admitted), 4 (admitted, with outputs omitted) and 3 (refused); see caps_report.py.
"""

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from caps_report import REPORT_EXITS, omitted_families, report_columns  # noqa: E402

FIELDS = ["unit_id", "exit", "verdict", "ruleset", "n_features", "n_refusals", "refusal_keys",
          "only_key", "unqualified_used", "supported_keys", "wall_ms", "note"]


def run_unit(unit, exe, out, timeout, env):
    row = dict.fromkeys(FIELDS, "")
    row["unit_id"] = unit["unit_id"]
    start = time.perf_counter()
    try:
        p = subprocess.run([exe, "capabilities", unit["plan_path"]], capture_output=True,
                           timeout=timeout, env=env)
        row["exit"] = p.returncode
        (out / "cap" / f"{unit['unit_id']}.json").write_bytes(p.stdout)
        if p.returncode in REPORT_EXITS:
            report = json.loads(p.stdout)
            row.update(report_columns(report))
            if p.returncode == 3 and not row["n_refusals"]:
                row["note"] = "exit 3 with no refusal parsed"
            if p.returncode == 4:
                row["note"] = "omitted: " + "|".join(omitted_families(report))
        else:
            row["note"] = (p.stderr.decode("utf-8", "replace").strip().splitlines() or [""])[0][:240]
            if p.returncode == 2 and p.stdout:
                try:
                    row["verdict"] = json.loads(p.stdout).get("verdict", "")
                except ValueError:
                    pass
    except subprocess.TimeoutExpired:
        row["exit"] = "timeout"
        row["note"] = f"timeout {timeout}s"
    except Exception as e:  # noqa: BLE001
        row["exit"] = "error"
        row["note"] = f"{type(e).__name__}: {e}"[:240]
    row["wall_ms"] = round((time.perf_counter() - start) * 1000)
    return row


def main(argv):
    units_csv, shard, shards, out, exe = argv[1], int(argv[2]), int(argv[3]), Path(argv[4]), argv[5]
    timeout = int(argv[6]) if len(argv) > 6 else 900
    (out / "cap").mkdir(parents=True, exist_ok=True)
    with open(units_csv, newline="", encoding="utf-8") as f:
        units = [r for i, r in enumerate(csv.DictReader(f)) if i % shards == shard]
    env = dict(os.environ, MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_DYNAMIC="FALSE",
               RAYON_NUM_THREADS="1")
    env.pop("FAST_UNSTEADY_INTEL_LIBM", None)
    rows = [run_unit(unit, exe, out, timeout, env) for unit in units]
    with open(out / f"shard-{shard:03d}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    exits = {k: sum(1 for r in rows if r["exit"] == k) for k in {r["exit"] for r in rows}}
    print(f"shard {shard}/{shards}: {len(rows)} units; exits", exits)


if __name__ == "__main__":
    main(sys.argv)
