"""Tests for 2D bulk WSE agreement and isolated cycling-sliver reporting in harness/compare.py.

Run: python -I harness/test_compare_wse_bulk.py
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

AREA = "AreaA"
TOL = 0.01


def write_2d(path: Path, wse: np.ndarray, invert: np.ndarray,
             physical_cells: int | None = None) -> Path:
    with h5py.File(path, "w") as f:
        f.create_group(cmp.ROOT).attrs["Program Version"] = b"test"
        f.create_group(cmp.SUMMARY).attrs["Solution"] = b"Unsteady Finished Successfully"
        v = f.create_group(cmp.VOLUME)
        v.attrs["Error"] = np.float32(0.0)
        v.attrs[cmp.VOLUME_INFLOW] = np.float32(10000.0)
        v.attrs[cmp.VOLUME_START] = np.float32(100.0)
        if physical_cells is not None:
            dt = np.dtype([("Name", "S16"), ("Cell Count", "<i4")])
            rec = np.zeros(1, dtype=dt)
            rec["Name"][0] = AREA.encode("ascii")
            rec["Cell Count"][0] = physical_cells
            f[f"{cmp.AREAS}/Attributes"] = rec
        f[f"{cmp.AREAS}/{AREA}/Cells Minimum Elevation"] = invert
        f[f"{cmp.TS}/Time"] = np.arange(wse.shape[0], dtype=np.float64)
        g = f.create_group(f"{cmp.TS}/2D Flow Areas/{AREA}")
        g["Water Surface"] = wse
    return path


def write_1d(path: Path) -> Path:
    with h5py.File(path, "w") as f:
        f.create_group(cmp.ROOT).attrs["Program Version"] = b"test"
        f.create_group(cmp.SUMMARY).attrs["Solution"] = b"Unsteady Finished Successfully"
        v = f.create_group(cmp.VOLUME)
        v.attrs["Error"] = np.float32(0.0)
        v.attrs[cmp.VOLUME_INFLOW] = np.float32(10000.0)
        v.attrs[cmp.VOLUME_START] = np.float32(100.0)
        g = f.create_group(f"{cmp.TS}/Cross Sections")
        g["Water Surface"] = np.full((3, 2), 100.0, np.float32)
        g["Flow"] = np.full((3, 2), 50.0, np.float32)
    return path


class Wse2DBulkSummary(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_all_cells_within_tolerance(self):
        n_cells = 500
        invert = np.full(n_cells, 10.0, np.float32)
        wse_a = np.full((4, n_cells), 12.0, np.float32)
        wse_b = wse_a.copy()
        wse_b[:, 0] = np.float32(12.004)
        a = write_2d(self.dir / "native.hdf", wse_a, invert, physical_cells=n_cells)
        b = write_2d(self.dir / "cand.hdf", wse_b, invert, physical_cells=n_cells)
        rep = cmp.compare(a, b, TOL, 1e-3)
        md = cmp.markdown(rep, "clean_2d", None)
        bulk = rep["l2"]["metrics"]["wse_2d_bulk"]
        self.assertTrue(rep["l2"]["pass"], rep["l2"]["reasons"])
        self.assertEqual(bulk["total_cells"], n_cells)
        self.assertEqual(bulk["cells_within_tol"], n_cells)
        self.assertEqual(bulk["cells_over_tol"], 0)
        self.assertAlmostEqual(bulk["pct_cells_within_tol"], 100.0)
        self.assertEqual(bulk["areas"][0]["top_outlier_cells"], [])
        self.assertIn("2D bulk WSE (<= 0.01 ft)", md)
        self.assertNotIn("Isolated outlier cells:", md)

    def test_isolated_cycling_sliver_keeps_strict_l2_and_reports_bulk_agreement(self):
        # 10,000 physical cells: 9,999 match bitwise, 1 cycling sliver cell is off by 0.62 ft.
        n_cells = 10_000
        invert = np.full(n_cells, 100.0, np.float32)
        wse_a = np.full((5, n_cells), 105.0, np.float32)
        wse_b = wse_a.copy()
        wse_b[3, 7594] = np.float32(105.62)
        a = write_2d(self.dir / "native.hdf", wse_a, invert, physical_cells=n_cells)
        b = write_2d(self.dir / "cand.hdf", wse_b, invert, physical_cells=n_cells)
        rep = cmp.compare(a, b, TOL, 1e-3)
        md = cmp.markdown(rep, "sliver_2d", None)
        bulk = rep["l2"]["metrics"]["wse_2d_bulk"]
        # Strict L2 gate must stay unchanged.
        self.assertFalse(rep["l2"]["pass"])
        self.assertEqual(rep["verdict"], "not at parity")
        # Bulk summary captures 99.99% agreement + the single outlier cell.
        self.assertEqual(bulk["total_cells"], n_cells)
        self.assertEqual(bulk["cells_within_tol"], 9999)
        self.assertEqual(bulk["cells_over_tol"], 1)
        self.assertAlmostEqual(bulk["pct_cells_within_tol"], 99.99, places=4)
        self.assertLessEqual(bulk["p99_99_abs_ft"], TOL)
        self.assertAlmostEqual(bulk["max_abs_ft"], 0.62, places=2)
        self.assertEqual(len(bulk["areas"][0]["top_outlier_cells"]), 1)
        self.assertEqual(bulk["areas"][0]["top_outlier_cells"][0]["cell"], 7594)
        self.assertIn("99.9900% of cells (9999/10000, 1 > 0.01 ft)", md)
        self.assertIn("Isolated outlier cells: 1 of 10000 physical 2D cells", md)

    def test_ghost_cells_excluded_when_attributes_present(self):
        # 100 physical cells + 10 ghost cells; difference only on a ghost cell.
        invert = np.full(110, 10.0, np.float32)
        wse_a = np.full((3, 110), 12.0, np.float32)
        wse_b = wse_a.copy()
        wse_b[1, 105] = np.float32(15.0)
        a = write_2d(self.dir / "native.hdf", wse_a, invert, physical_cells=100)
        b = write_2d(self.dir / "cand.hdf", wse_b, invert, physical_cells=100)
        rep = cmp.compare(a, b, TOL, 1e-3)
        bulk = rep["l2"]["metrics"]["wse_2d_bulk"]
        self.assertEqual(bulk["total_cells"], 100)
        self.assertEqual(bulk["cells_over_tol"], 0)
        self.assertAlmostEqual(bulk["pct_cells_within_tol"], 100.0)

    def test_1d_only_plan_is_na(self):
        a = write_1d(self.dir / "n1d.hdf")
        b = write_1d(self.dir / "c1d.hdf")
        rep = cmp.compare(a, b, TOL, 1e-3)
        md = cmp.markdown(rep, "only_1d", None)
        bulk = rep["l2"]["metrics"]["wse_2d_bulk"]
        self.assertEqual(bulk["status"], "n/a (no 2D areas)")
        self.assertEqual(bulk["areas"], [])
        self.assertNotIn("2D bulk WSE", md)


if __name__ == "__main__":
    unittest.main(verbosity=2)
