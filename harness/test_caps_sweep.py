"""The capability sweep reads exit 4 as admitted with omitted outputs. No engine and no data."""

import csv
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CAPS = Path(__file__).resolve().parent / "caps"
sys.path.insert(0, str(CAPS))
from caps_report import admission  # noqa: E402

# Stands in for the engine: run as `python capabilities <plan>`, the plan name picks the outcome.
FAKE_ENGINE = """
import json, sys
kind = sys.argv[1]
report = {"features": [{"key": "a.b", "support": "supported"}], "ruleset": "r", "verdict": "supported",
          "omitted_outputs": {"entries": []}}
if kind == "omit":
    report["omitted_outputs"] = {"entries": [{"family": "dss_output"}]}
    print(json.dumps(report))
    sys.exit(4)
if kind == "refuse":
    report["features"] = [{"key": "a.b", "support": "refused"}]
    report["verdict"] = "refused"
    print(json.dumps(report))
    sys.exit(3)
if kind == "invalid":
    print(json.dumps({"verdict": "invalid"}))
    sys.exit(2)
print(json.dumps(report))
"""

LEDGER = """## HEC-RAS 7.0 example corpus
| # | Project | Plan | a | b | c | d | e | f | g | c1 | c2 | h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | omit | p01 | - | - | - | - | - | - | - | L1 | - | - |
"""

KINDS = ["admit", "omit", "refuse", "invalid"]
REPORT_CELLS = ["verdict", "ruleset", "n_features", "n_refusals", "refusal_keys", "only_key",
                "unqualified_used", "supported_keys", "note"]


class CapsSweep(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "capabilities").write_text(FAKE_ENGINE, encoding="utf-8")
        with open(self.root / "units.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["unit_id", "plan_path", "proj", "plan", "corpus_primary"])
            writer.writerows([[f"u{k}", k, k, "01", "x"] for k in KINDS])
        (self.root / "ledger.md").write_text(LEDGER, encoding="utf-8")
        self.run_script("cap_run.py", "units.csv", "0", "1", "new", sys.executable)

    def run_script(self, name, *args):
        subprocess.run([sys.executable, "-I", str(CAPS / name), *args], cwd=self.root, check=True,
                       capture_output=True)

    def shard(self, sweep):
        with open(self.root / sweep / "shard-000.csv", newline="", encoding="utf-8") as f:
            return {r["unit_id"]: r for r in csv.DictReader(f)}

    def test_admission_classes(self):
        self.assertEqual(
            [admission(c) for c in (0, "4", "3", 2, "1", "timeout")],
            ["admitted", "admitted-omitted-outputs", "refused", "invalid-bundle", "error:1",
             "error:timeout"])

    def test_runner_reads_the_report_on_exit_4(self):
        row = self.shard("new")["uomit"]
        self.assertEqual((row["exit"], row["verdict"], row["supported_keys"], row["note"]),
                         ("4", "supported", "a.b", "omitted: dss_output"))

    def test_an_old_sweep_is_summarised_from_its_stored_reports(self):
        # What a runner that did not read exit 4 wrote: the same stored report, empty columns.
        shutil.copytree(self.root / "new", self.root / "old")
        rows = self.shard("old")
        rows["uomit"].update(dict.fromkeys(REPORT_CELLS, ""))
        with open(self.root / "old" / "shard-000.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, list(rows["uomit"]))
            writer.writeheader()
            writer.writerows(rows.values())
        self.run_script("diff_caps.py", "units.csv", "ledger.md", "old", "new", "t", "diff")
        summary = json.loads((self.root / "diff" / "diff-t-summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["base_by_admission"],
                         {"admitted": 1, "admitted-omitted-outputs": 1, "refused": 1,
                          "invalid-bundle": 1})
        self.assertEqual(summary["base_admitted_total"], 2)
        self.assertEqual(summary["base_omitted_families"], {"dss_output": 1})
        self.assertEqual(summary["units_changed"], 0)
        self.assertEqual(summary["credited_in_sweep"], 1)
        self.assertEqual(summary["admitted_on_base_not_admitted_on_cand"], [])


if __name__ == "__main__":
    unittest.main()
