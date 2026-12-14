"""Regression tests for the rain/Courant wrapper's report-driven footer."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rain_courant_summary import CASES  # noqa: E402


class RainCourantSummary(unittest.TestCase):
    def setUp(self):
        run = tempfile.TemporaryDirectory()
        self.addCleanup(run.cleanup)
        self.root = Path(run.name)

    def write_report(self, case, *, verdict="L1", l1=True, extra=0, datasets=84):
        path = self.root / case / "report.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({
            "schema": "fast-unsteady-parity/v1",
            "label": case,
            "verdict": verdict,
            "l1": {"pass": l1},
            "counts": {
                "baseline_datasets": datasets,
                "candidate_datasets": datasets + extra,
                "bitwise": datasets,
                "missing_in_candidate": 0,
                "extra_in_candidate": extra,
            },
        }), encoding="utf-8")
        return path

    def run_footer(self):
        script = Path(__file__).with_name("rain_courant_summary.py")
        # Only reports exist in the run folder. The footer has no solver exit codes to count.
        return subprocess.run(
            [sys.executable, "-I", str(script), str(self.root)],
            capture_output=True, text=True, check=False,
        )

    def test_twelve_l1_reports_pass(self):
        for case in CASES:
            self.write_report(case)
        result = self.run_footer()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout.splitlines()[-1], "rain/Courant 12/12 L1")

    def test_mixed_results_count_only_complete_l1_reports(self):
        for case in CASES:
            self.write_report(case)
        self.write_report(CASES[0], verdict="L2", l1=False)
        self.write_report(CASES[1], extra=1)
        self.write_report(CASES[2], datasets=0)
        self.write_report(CASES[3], l1=False)
        result = self.run_footer()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertEqual(result.stdout.splitlines()[-1], "rain/Courant 8/12 L1")

    def test_absent_and_corrupt_reports_fail_without_counting_other_cases(self):
        for case in CASES[1:-1]:
            self.write_report(case)
        self.write_report(CASES[-1]).write_text("{", encoding="utf-8")
        self.write_report("unexpected_case")
        result = self.run_footer()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertEqual(result.stdout.splitlines()[-1], "rain/Courant 10/12 L1")


if __name__ == "__main__":
    unittest.main()
