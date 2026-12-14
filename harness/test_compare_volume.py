"""Tests for the L2 volume criterion in harness/compare.py.

Run: python -I harness/test_compare_volume.py
Needs h5py and numpy (compare.py imports both).
"""

import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare as cmp  # noqa: E402

SERIES = f"{cmp.TS}/Cross Sections"


def write(path: Path, error: float, inflow: float, start: float) -> Path:
    """Write a minimal 1D result whose only difference between files is volume accounting."""
    with h5py.File(path, "w") as f:
        f.create_group(cmp.ROOT).attrs["Program Version"] = b"test"
        f.create_group(cmp.SUMMARY).attrs["Solution"] = b"Unsteady Finished Successfully"
        v = f.create_group(cmp.VOLUME)
        v.attrs["Error"] = np.float32(error)
        v.attrs[cmp.VOLUME_INFLOW] = np.float32(inflow)
        v.attrs[cmp.VOLUME_START] = np.float32(start)
        g = f.create_group(SERIES)
        g["Water Surface"] = np.full((3, 2), 100.0, np.float32)
        g["Flow"] = np.full((3, 2), 50.0, np.float32)
    return path


class VolumeCriterion(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_pair(self, native, candidate, rel=cmp.VOLUME_REL_TOL):
        a = write(self.dir / "native.hdf", *native)
        b = write(self.dir / "candidate.hdf", *candidate)
        rep = cmp.compare(a, b, 0.01, 1e-3, rel)
        cmp.markdown(rep, "test", None)  # the report must render
        return rep, rep["l2"]["metrics"]["volume"]

    def volume_reasons(self, rep):
        return [r for r in rep["l2"]["reasons"] if r.startswith("volume:")]

    def test_gap_just_above_limit_fails(self):
        # Limit = 0.1% of 10000 = 10 acre-ft; gap 10.5.
        rep, vol = self.run_pair((2.0, 10000.0, 100.0), (12.5, 10000.0, 100.0))
        self.assertEqual(vol["basis"], "inflow")
        self.assertAlmostEqual(vol["basis_volume_acre_ft"], 10000.0)
        self.assertAlmostEqual(vol["gap_acre_ft"], 10.5)
        self.assertAlmostEqual(vol["gap_pct_of_basis"], 0.105)
        self.assertFalse(rep["l2"]["pass"])
        self.assertEqual(len(self.volume_reasons(rep)), 1)
        self.assertEqual(rep["verdict"], "not at parity")

    def test_gap_just_below_limit_passes(self):
        rep, vol = self.run_pair((2.0, 10000.0, 100.0), (11.5, 10000.0, 100.0))
        self.assertAlmostEqual(vol["gap_acre_ft"], 9.5)
        self.assertTrue(rep["l2"]["pass"], rep["l2"]["reasons"])
        self.assertEqual(rep["verdict"], "L2")

    def test_sign_flip_is_a_gap(self):
        # The old one-sided magnitude test passed |-6| <= |6| + tol; the gap is 12.
        rep, vol = self.run_pair((6.0, 10000.0, 100.0), (-6.0, 10000.0, 100.0))
        self.assertAlmostEqual(vol["gap_acre_ft"], 12.0)
        self.assertFalse(rep["l2"]["pass"])

    def test_one_sided_magnitude_form_is_gone(self):
        # The old check passed |cand| <= |native| + tol, whatever the gap. Errors from the
        # BE17DirectOnly measurement (native 21.511717 acre-ft), on a 1000 acre-ft inflow
        # so the limit is 1 acre-ft.
        native = (21.511717, 1000.0, 100.0)
        # Smaller magnitude than native but a 5.55 acre-ft gap: the old form passed it.
        rep, vol = self.run_pair(native, (15.960611, 1000.0, 100.0))
        self.assertAlmostEqual(vol["gap_acre_ft"], 5.551106, places=4)
        self.assertFalse(rep["l2"]["pass"])
        self.assertEqual(len(self.volume_reasons(rep)), 1)
        # Larger magnitude than native but a 0.184 acre-ft gap: the old form failed it.
        rep, vol = self.run_pair(native, (21.695784, 1000.0, 100.0))
        self.assertAlmostEqual(vol["gap_acre_ft"], 0.184067, places=4)
        self.assertTrue(rep["l2"]["pass"], rep["l2"]["reasons"])

    def test_no_inflow_uses_initial_plus_inflow(self):
        # Storage-only: basis = 5000 + 0; limit 5 acre-ft.
        rep, vol = self.run_pair((0.0, 0.0, 5000.0), (4.9, 0.0, 5000.0))
        self.assertEqual(vol["basis"], "initial + inflow")
        self.assertAlmostEqual(vol["basis_volume_acre_ft"], 5000.0)
        self.assertTrue(rep["l2"]["pass"], rep["l2"]["reasons"])
        rep, _ = self.run_pair((0.0, 0.0, 5000.0), (5.1, 0.0, 5000.0))
        self.assertEqual(len(self.volume_reasons(rep)), 1)

    def test_initial_dominated_uses_initial_plus_inflow(self):
        rep, vol = self.run_pair((0.0, 1000.0, 9000.0), (9.9, 1000.0, 9000.0))
        self.assertEqual(vol["basis"], "initial + inflow")
        self.assertAlmostEqual(vol["basis_volume_acre_ft"], 10000.0)
        self.assertTrue(rep["l2"]["pass"], rep["l2"]["reasons"])

    def test_start_exceeds_inflow_branch(self):
        # Coordinator ruling 2026-12-09: a run whose starting volume exceeds its inflow uses
        # initial + inflow. Start 9000, inflow 1000: basis 10000, limit 10 acre-ft. On an
        # inflow-only basis the limit would be 1 acre-ft and a 5 acre-ft gap would fail.
        rep, vol = self.run_pair((0.0, 1000.0, 9000.0), (5.0, 1000.0, 9000.0))
        self.assertEqual(vol["basis"], "initial + inflow")
        self.assertAlmostEqual(vol["basis_volume_acre_ft"], 10000.0)
        self.assertAlmostEqual(vol["limit_acre_ft"], 10.0)
        self.assertAlmostEqual(vol["initial_volume_acre_ft"], 9000.0)
        self.assertAlmostEqual(vol["inflow_acre_ft"], 1000.0)
        self.assertAlmostEqual(vol["gap_acre_ft"], 5.0)
        self.assertTrue(rep["l2"]["pass"], rep["l2"]["reasons"])
        md = cmp.markdown(rep, "test", None)
        self.assertIn("initial + inflow", md)
        self.assertIn("Native initial volume / boundary inflow", md)
        # Beyond the initial + inflow limit it still fails, naming the basis.
        rep, vol = self.run_pair((0.0, 1000.0, 9000.0), (10.5, 1000.0, 9000.0))
        self.assertFalse(rep["l2"]["pass"])
        reasons = self.volume_reasons(rep)
        self.assertEqual(len(reasons), 1)
        self.assertIn("initial + inflow", reasons[0])
        # Edge: start equal to inflow stays on the inflow basis.
        rep, vol = self.run_pair((0.0, 1000.0, 1000.0), (0.5, 1000.0, 1000.0))
        self.assertEqual(vol["basis"], "inflow")
        self.assertAlmostEqual(vol["limit_acre_ft"], 1.0)

    def test_raw_volume_terms_reported(self):
        rep, vol = self.run_pair((2.0, 10000.0, 100.0), (2.5, 10000.0, 100.0))
        for k in ("basis", "basis_volume_acre_ft", "initial_volume_acre_ft", "inflow_acre_ft",
                  "gap_acre_ft", "gap_pct_of_basis", "limit_acre_ft"):
            self.assertIsNotNone(vol[k], k)
        self.assertAlmostEqual(vol["initial_volume_acre_ft"], 100.0)
        self.assertAlmostEqual(vol["inflow_acre_ft"], 10000.0)

    def test_tolerance_is_configurable(self):
        rep, _ = self.run_pair((2.0, 10000.0, 100.0), (12.5, 10000.0, 100.0), rel=2e-3)
        self.assertTrue(rep["l2"]["pass"], rep["l2"]["reasons"])
        self.assertEqual(rep["tolerances"]["volume_rel_of_basis"], 2e-3)

    def test_missing_basis_fails_with_reason(self):
        a = write(self.dir / "native.hdf", 2.0, 10000.0, 100.0)
        with h5py.File(a, "r+") as f:
            del f[cmp.VOLUME].attrs[cmp.VOLUME_INFLOW]
        b = write(self.dir / "candidate.hdf", 2.0, 10000.0, 100.0)
        rep = cmp.compare(a, b, 0.01, 1e-3)
        self.assertEqual(len(self.volume_reasons(rep)), 1)
        self.assertIsNone(rep["l2"]["metrics"]["volume"]["basis"])

    def test_l1_stays_bitwise(self):
        rep, vol = self.run_pair((2.0, 10000.0, 100.0), (2.0, 10000.0, 100.0))
        self.assertEqual(rep["verdict"], "L1")
        self.assertEqual(vol["gap_acre_ft"], 0.0)
        # A volume gap inside the L2 limit still breaks L1.
        rep, _ = self.run_pair((2.0, 10000.0, 100.0), (2.5, 10000.0, 100.0))
        self.assertFalse(rep["l1"]["pass"])
        self.assertEqual(rep["verdict"], "L2")


if __name__ == "__main__":
    unittest.main()
