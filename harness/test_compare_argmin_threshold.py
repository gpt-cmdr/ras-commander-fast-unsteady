"""Tests for the L2 argmin-threshold rule in harness/compare.py.

The fixture is the real BE18 case (docs/argmin-threshold-rule.md): BaldEagleCr Base Output row 71
of native HEC-RAS 7.0.2 and a GPU candidate, extracted as exact f32 bit patterns. It keeps every
cell with output depth > 0 in either file and both selected cells; the omitted cells have output
depth exactly 0 in both files, or are ghost cells.

Run: python -I harness/test_compare_argmin_threshold.py
Needs h5py and numpy (compare.py imports both).
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare as cmp  # noqa: E402

FIXTURE = HERE / "fixtures" / "be18_row71_min_water_surface.json"
AREA = "BaldEagleCr"
TOL = 0.01


def f32(hexes):
    return np.array([int(h, 16) for h in hexes], np.uint32).view(np.float32)


def load():
    fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
    cells = fx["cells"]
    return {
        "invert": f32(fx["invert_f32"]),
        "wse_a": f32(fx["baseline_wse_f32"]),
        "wse_b": f32(fx["candidate_wse_f32"]),
        "value_a": f32([fx["baseline_value_f32"]])[0],
        "value_b": f32([fx["candidate_value_f32"]])[0],
        # Positions of the selected cells within the fixture's cell list.
        "cell_a": cells.index(fx["baseline_cell"]),
        "cell_b": cells.index(fx["candidate_cell"]),
        "fx": fx,
    }


def grade(c):
    return cmp.argmin_threshold_row("Min", c["value_a"], c["cell_a"], c["value_b"], c["cell_b"],
                                    c["wse_a"], c["wse_b"], c["invert"], TOL)


class Be18Row71(unittest.TestCase):
    def setUp(self):
        self.c = load()

    def test_fixture_is_the_recorded_case(self):
        fx = self.c["fx"]
        self.assertEqual((fx["baseline_cell"], fx["candidate_cell"]), (1612, 1611))
        self.assertEqual(float(self.c["value_a"]), 549.1875)
        self.assertAlmostEqual(float(self.c["value_b"]), 549.2209, places=4)
        self.assertGreater(abs(float(self.c["value_b"]) - float(self.c["value_a"])), TOL)
        self.assertEqual(len(fx["cells"]) + fx["omitted_count"], fx["cells_in_row"])

    def test_real_row_passes(self):
        rec = grade(self.c)
        self.assertTrue(rec["pass"], rec["failed"])
        self.assertEqual(rec["threshold_cell"], self.c["cell_a"])
        self.assertEqual(rec["candidate_wet_cells"], 234)
        self.assertEqual(rec["candidate_wet_extreme"], float(self.c["value_b"]))

    def test_selected_cell_wse_off_by_002_fails_i(self):
        self.c["wse_a"][self.c["cell_b"]] += np.float32(0.02)
        self.assertEqual(grade(self.c)["failed"], ["i"])

    def test_wet_threshold_cell_fails_ii(self):
        # Cell 1612 genuinely wet (5 mm) in the baseline: within the WSE tolerance, so only (ii).
        a = self.c["cell_a"]
        self.c["wse_a"][a] = self.c["invert"][a] + np.float32(0.005)
        self.c["value_a"] = self.c["wse_a"][a]
        self.assertEqual(grade(self.c)["failed"], ["ii"])

    def test_value_not_the_wet_set_minimum_fails_iii(self):
        self.c["value_b"] = self.c["value_b"] + np.float32(0.001)
        self.assertEqual(grade(self.c)["failed"], ["iii"])

    def test_invalid_selected_cell_fails(self):
        self.c["cell_b"] = -1
        self.assertIn("i", grade(self.c)["failed"])


class MaxIsSymmetric(unittest.TestCase):
    # Cell 2 sits exactly at its minimum elevation; the baseline's set held it, the candidate's not.
    z = np.array([10.0, 11.0, 12.0], np.float32)
    wse = np.array([10.5, 11.5, 12.0], np.float32)

    def grade(self, value_a=12.0, wse_a=None, value_b=11.5):
        return cmp.argmin_threshold_row("Max", value_a, 2, value_b, 1,
                                        self.wse if wse_a is None else wse_a, self.wse, self.z, TOL)

    def test_threshold_max_passes(self):
        rec = self.grade()
        self.assertTrue(rec["pass"], rec["failed"])
        self.assertEqual(rec["threshold_cell"], 2)

    def test_value_not_the_wet_set_maximum_fails_iii(self):
        self.assertEqual(self.grade(value_b=11.4)["failed"], ["iii"])

    def test_wet_threshold_cell_fails_ii(self):
        # Cell 2 genuinely wet (5 mm) in the baseline: within the WSE tolerance, so only (ii).
        wse_a = self.wse.copy()
        wse_a[2] = np.float32(12.005)
        self.assertEqual(self.grade(value_a=wse_a[2], wse_a=wse_a)["failed"], ["ii"])


def write(path: Path, c: dict, rows: int, rule_rows=(), candidate_value=None) -> None:
    """Write a 2D result whose `rows` rows all hold the fixture's water surfaces `c["wse"]`.

    Every row reports the baseline's Min Water Surface selection, except `rule_rows`, which
    report the candidate's selection (or `candidate_value` with the candidate's cell).
    """
    with h5py.File(path, "w") as f:
        f.create_group(cmp.ROOT).attrs["Program Version"] = b"test"
        f.create_group(cmp.SUMMARY).attrs["Solution"] = b"Unsteady Finished Successfully"
        v = f.create_group(cmp.VOLUME)
        v.attrs["Error"] = np.float32(1.0)
        v.attrs[cmp.VOLUME_INFLOW] = np.float32(10000.0)
        v.attrs[cmp.VOLUME_START] = np.float32(100.0)
        f[f"{cmp.AREAS}/{AREA}/Cells Minimum Elevation"] = c["invert"]
        g = f.create_group(f"{cmp.TS}/2D Flow Areas/{AREA}")
        f[f"{cmp.TS}/Time"] = np.arange(rows, dtype=np.float64)
        g["Water Surface"] = np.tile(c["wse"], (rows, 1))
        value = np.full((rows, 1), c["value_a"], np.float32)
        cell = np.full((rows, 1), c["cell_a"], np.int32)
        for r in rule_rows:
            value[r, 0] = c["value_b"] if candidate_value is None else candidate_value
            cell[r, 0] = c["cell_b"]
        g["Computations/Min Water Surface"] = value
        g["Computations/Min Water Surface Cell"] = cell


class CompareIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.c = load()

    def tearDown(self):
        self.tmp.cleanup()

    def run_pair(self, rows, rule_rows, candidate_value=None):
        a, b = self.dir / "native.hdf", self.dir / "candidate.hdf"
        write(a, {**self.c, "wse": self.c["wse_a"]}, rows)
        write(b, {**self.c, "wse": self.c["wse_b"]}, rows, rule_rows, candidate_value)
        rep = cmp.compare(a, b, TOL, 1e-3)
        md = cmp.markdown(rep, "test", None)
        return rep, md

    def test_one_rule_row_in_101_reaches_l2_and_is_listed(self):
        rep, md = self.run_pair(101, [71])
        self.assertTrue(rep["l2"]["pass"], rep["l2"]["reasons"])
        self.assertEqual(rep["verdict"], "L2")
        self.assertEqual(rep["verdict_detail"], "L2 (argmin-threshold rule: 1 rows)")
        m = rep["l2"]["metrics"]
        self.assertLess(m["wse"]["max_abs"], 1e-4)
        (g,) = m["argmin_threshold"]["graded"]
        self.assertEqual((g["row"], g["baseline_cell"], g["candidate_cell"]),
                         (71, self.c["cell_a"], self.c["cell_b"]))
        self.assertEqual(g["baseline_value"], 549.1875)
        self.assertIn("**Verdict: L2 (argmin-threshold rule: 1 rows)**", md)
        self.assertIn("### Argmin-threshold rule", md)
        self.assertIn("Computations/Min Water Surface` | 71 |", md)

    def test_more_than_one_percent_of_rows_fails(self):
        rep, _ = self.run_pair(100, [10, 71])
        self.assertEqual(rep["verdict"], "not at parity")
        self.assertTrue(any("2 of 100 rows" in r and "need the rule" in r for r in rep["l2"]["reasons"]),
                        rep["l2"]["reasons"])
        self.assertGreater(rep["l2"]["metrics"]["wse"]["max_abs"], TOL)
        self.assertEqual(rep["l2"]["metrics"]["argmin_threshold"]["rows"], 0)

    def test_failing_row_is_reported_and_counts_against_the_tolerance(self):
        rep, md = self.run_pair(101, [71], candidate_value=self.c["value_b"] + np.float32(0.001))
        self.assertEqual(rep["verdict"], "not at parity")
        self.assertTrue(any("row 71 fails condition(s) iii" in r for r in rep["l2"]["reasons"]),
                        rep["l2"]["reasons"])
        self.assertGreater(rep["l2"]["metrics"]["wse"]["max_abs"], TOL)
        self.assertIn("fail (iii)", md)

    def test_identical_files_stay_l1(self):
        a = self.dir / "native.hdf"
        write(a, {**self.c, "wse": self.c["wse_a"]}, 5)
        rep = cmp.compare(a, a, TOL, 1e-3)
        self.assertEqual((rep["verdict"], rep["verdict_detail"]), ("L1", "L1"))
        self.assertEqual(rep["l2"]["metrics"]["argmin_threshold"]["graded"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
