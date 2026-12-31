"""Tests for the settled-cell grade in harness/compare.py (docs/settled-parity.md).

Run: python -I harness/test_compare_settled.py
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

AREA, N, ROWS = "AreaA", 1000, 20
CYCLER = 500
LINE = f"{cmp.TS}/2D Flow Areas/{AREA}/Boundary Conditions/Out - "


def level(cycler: bool = True) -> np.ndarray:
    """A row of ``N`` cells at 12 ft. Cell 500 swings by 0.4 ft every step."""
    w = np.full((ROWS, N), 12.0, np.float32)
    if cycler:
        w[1::2, CYCLER] += np.float32(0.4)
    return w


class Settled(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, wse, correction=0.005, minutes=1.0, record=True, stage=None, flow=None,
              volume_error=0.0) -> Path:
        path = self.dir / name
        with h5py.File(path, "w") as f:
            f.create_group(cmp.ROOT).attrs["Program Version"] = b"test"
            f.create_group(cmp.SUMMARY).attrs["Solution"] = b"Unsteady Finished Successfully"
            v = f.create_group(cmp.VOLUME)
            v.attrs["Error"] = np.float32(volume_error)
            v.attrs[cmp.VOLUME_INFLOW] = np.float32(10000.0)
            v.attrs[cmp.VOLUME_START] = np.float32(100.0)
            rec = np.zeros(1, np.dtype([("Name", "S16"), ("Cell Count", "<i4")]))
            rec[0] = (AREA.encode(), N)
            f[f"{cmp.AREAS}/Attributes"] = rec
            f[f"{cmp.AREAS}/{AREA}/Cells Minimum Elevation"] = np.full(N, 10.0, np.float32)
            # Face k joins cells k and k+1; the last face is the outer edge of cell 500.
            faces = np.stack([np.arange(N - 1), np.arange(1, N)], 1)
            f[f"{cmp.AREAS}/{AREA}/Faces Cell Indexes"] = np.vstack([faces, [[CYCLER, N]]]).astype("<i4")
            f[f"{cmp.TS}/Time"] = np.arange(ROWS) * minutes / 1440.0
            f[f"{cmp.TS}/2D Flow Areas/{AREA}/Water Surface"] = wse
            for kind, values in (("Stage", stage), ("Flow", flow)):
                if values is not None:
                    d = f.create_dataset(f"{LINE}{kind} per Face", data=values)
                    d.attrs["Faces"] = np.array([0, N - 1], "<i4")
            if record:
                p = f.create_group("Plan Data/Plan Parameters")
                p.attrs["2D Names"] = np.array([AREA.encode()])
                p.attrs["2D Water Surface Tolerance"] = np.array([0.01], np.float32)
                c = np.zeros((ROWS, 1), np.float32)
                c[5] = correction
                f[f"{cmp.COMPUTATION}/2D Flow Areas/{AREA}/Outer Max Water Surface Correction"] = c
        return path

    def grade(self, a, b):
        return cmp.compare(a, b, 0.01, 1e-3)

    def pair(self, change, **both):
        w = level()
        change(w)
        return self.grade(self.write("a.hdf", level(), **both), self.write("b.hdf", w, **both))

    def test_difference_at_a_flip_flop_cell_or_beside_one_is_listed_not_graded(self):
        def change(w):
            w[10, CYCLER] += np.float32(0.3)
            w[10, CYCLER + 2] += np.float32(0.05)
        rep = self.pair(change)
        st = rep["settled_2d"]
        self.assertEqual((rep["verdict"], st["status"]), ("L2-settled", "pass"))
        self.assertTrue(rep["at_parity"])
        self.assertFalse(rep["l2"]["pass"])  # strict L2 is unchanged
        a = st["areas"][0]
        self.assertEqual((a["flip_flop"], a["beside"], a["settled"]), (1, 4, N - 5))
        self.assertEqual((a["flip_flop_over"], a["beside_over"], a["settled_over"]), (1, 1, 0))
        self.assertEqual([c["cell"] for c in a["not_graded_over"]], [CYCLER, CYCLER + 2])
        self.assertIn("| Flip-flop | 1 | 1 | 0.3 | no |", cmp.markdown(rep, "t", None))

    def test_settled_cell_three_faces_away_fails(self):
        rep = self.pair(lambda w: w.__setitem__((10, CYCLER + 3), 12.05))
        self.assertEqual((rep["verdict"], rep["settled_2d"]["status"]), ("not at parity", "fail"))

    def test_our_mismatch_never_makes_a_cell_ungraded(self):
        # The candidate alone flips: the baseline never turns around there.
        rep = self.pair(lambda w: w.__setitem__((slice(1, None, 2), 100), 12.4))
        self.assertEqual(rep["verdict"], "not at parity")
        self.assertIn("never turn around in the baseline", rep["settled_2d"]["reasons"][0])

    def test_turns_smaller_than_the_tolerance_or_fewer_than_three_do_not_count(self):
        for size, rows in ((0.008, slice(1, None, 2)), (0.4, 5)):
            a, b = level(False), level(False)
            a[rows, 100] += np.float32(size)
            b[rows, 100] += np.float32(size)
            b[12, 100] += np.float32(0.05)
            rep = self.grade(self.write("a.hdf", a), self.write("b.hdf", b))
            self.assertEqual(rep["settled_2d"]["areas"][0]["flip_flop"], 0)
            self.assertEqual(rep["verdict"], "not at parity")

    def test_unconverged_baseline_is_not_graded_and_exits_3(self):
        flow = np.full((ROWS, 2), 50.0, np.float32)
        a = self.write("a.hdf", level(), correction=0.0101, flow=flow)
        w = level()
        w[10, 100] += 5
        b = self.write("b.hdf", w, flow=flow + np.float32(1.0))
        rep = self.grade(a, b)
        self.assertEqual((rep["verdict"], rep["at_parity"]), ("not graded", False))
        args = ["--baseline", str(a), "--candidate", str(b), "--out-dir", str(self.dir / "o")]
        self.assertEqual(cmp.main(args + ["--require", "L2-settled"]), 3)
        self.assertEqual(cmp.main(args + ["--require", "L2"]), 1)

    def test_unconverged_baseline_does_not_hide_a_volume_failure(self):
        a = self.write("a.hdf", level(), correction=0.5)
        rep = self.grade(a, self.write("b.hdf", level(False), volume_error=50.0))
        self.assertEqual(rep["verdict"], "not at parity")

    def test_a_correction_equal_to_the_tolerance_has_converged(self):
        rep = self.pair(lambda w: w.__setitem__((10, CYCLER), 12.9), correction=np.float32(0.01))
        self.assertEqual(rep["verdict"], "L2-settled")

    def test_unconverged_candidate_fails(self):
        w = level()
        w[10, CYCLER] += np.float32(0.3)
        rep = self.grade(self.write("a.hdf", level()), self.write("b.hdf", w, correction=0.02))
        self.assertEqual((rep["verdict"], rep["settled_2d"]["status"]), ("not at parity", "fail"))

    def test_too_many_unsettled_cells_is_not_a_parity_case(self):
        # With the 2 cells beside them: 50 of 1,000 cells are ungraded, then 51.
        for cycling, verdict in ((48, "L2-settled"), (49, "not graded")):
            a = level(False)
            a[1::2, :cycling] += np.float32(0.4)
            b = a.copy()
            b[10, 5] += np.float32(0.3)
            rep = self.grade(self.write("a.hdf", a), self.write("b.hdf", b))
            self.assertEqual(rep["verdict"], verdict)

    def test_strict_result_stands_when_the_cells_cannot_be_sorted(self):
        for args in ({"minutes": 5.0}, {"record": False}):
            rep = self.pair(lambda w: w.__setitem__((10, CYCLER), 12.9), **args)
            self.assertEqual((rep["verdict"], rep["settled_2d"]["status"]), ("not at parity", "n/a"), args)
            self.assertIn("can't tell which cells settle", cmp.markdown(rep, "t", None))

    def test_strict_l1_and_l2_come_first(self):
        self.assertEqual(self.pair(lambda w: None, correction=0.5)["verdict"], "L1")
        rep = self.pair(lambda w: w.__setitem__((10, 100), 12.005), correction=0.5)
        self.assertEqual(rep["verdict"], "L2")

    def test_nan_at_a_settled_cell_fails(self):
        rep = self.pair(lambda w: w.__setitem__((10, 100), np.nan))
        self.assertEqual((rep["verdict"], rep["settled_2d"]["status"]), ("not at parity", "fail"))

    def test_boundary_stage_follows_its_cell(self):
        stage = np.full((ROWS, 2), 12.0, np.float32)
        for column, verdict in ((1, "L2-settled"), (0, "not at parity")):
            other = stage.copy()
            other[10, column] += np.float32(0.2)
            rep = self.grade(self.write("a.hdf", level(), stage=stage),
                             self.write("b.hdf", level(), stage=other))
            self.assertEqual(rep["verdict"], verdict, column)

    def test_connection_stage_follows_its_cells(self):
        conn = f"{cmp.TS}/2D Flow Areas/{AREA}/2D Hyd Conn/Levee"
        for kind, columns, column, verdict in (
                ("HW TW Cells/Water Surface TW Cells", 3, 1, "L2-settled"),
                ("HW TW Cells/Water Surface TW Cells", 3, 0, "not at parity"),
                ("HW TW Cells/Water Surface HW Cells", 3, 1, "not at parity"),
                # Station 2 of 4 lies between segments 1 and 2, station 0 only on segment 0.
                ("HW TW Segments/Water Surface TW", 4, 2, "L2-settled"),
                ("HW TW Segments/Water Surface TW", 4, 0, "not at parity")):
            pair = [self.write(n, level()) for n in ("a.hdf", "b.hdf")]
            for i, path in enumerate(pair):
                with h5py.File(path, "a") as f:
                    f[f"{conn}/Headwater Cells"] = np.array([100, 101, 102], "<i4")
                    f[f"{conn}/Tailwater Cells"] = np.array([200, CYCLER, 202], "<i4")
                    values = np.full((ROWS, columns), 12.0, np.float32)
                    values[10, column] += np.float32(0.2 * i)
                    f[f"{conn}/{kind}"] = values
            self.assertEqual(self.grade(*pair)["verdict"], verdict, (kind, column))

    def test_flow_only_at_faces_of_ungraded_cells_is_listed_not_graded(self):
        flow = np.full((ROWS, 2), 50.0, np.float32)
        a = self.write("a.hdf", level(), flow=flow)
        other = flow.copy()
        other[10, 1] += np.float32(1.0)  # at the flip-flop cell
        rep = self.grade(a, self.write("b.hdf", level(), flow=other))
        self.assertEqual((rep["verdict"], rep["settled_2d"]["status"]), ("L2-settled", "pass"))
        self.assertFalse(rep["l2"]["pass"])
        self.assertEqual(rep["settled_2d"]["flow_over"], [
            {"path": f"{LINE}Flow per Face", "max_abs_cfs": 1.0, "peak_cfs": 50.0, "graded": False}])
        self.assertIn("Flow per Face` | 1 | 50 | no |", cmp.markdown(rep, "t", None))

        other[10, 0] += np.float32(1.0)  # and at a settled cell
        rep = self.grade(a, self.write("c.hdf", level(), flow=other))
        self.assertEqual((rep["verdict"], rep["settled_2d"]["status"]), ("not at parity", "fail"))
        self.assertIn("Flow per Face` | 1 | 50 | yes |", cmp.markdown(rep, "t", None))

    def test_flow_that_cannot_be_traced_to_cells_or_is_nan_still_fails(self):
        flow = np.full((ROWS, 2), 50.0, np.float32)
        other = flow.copy()
        other[10, 1] = np.nan  # at the flip-flop cell
        rep = self.grade(self.write("a.hdf", level(), flow=flow), self.write("b.hdf", level(), flow=other))
        self.assertEqual(rep["verdict"], "not at parity")
        for path in (f"{LINE}Flow", f"{cmp.TS}/Cross Sections/Flow"):
            pair = [self.write(n, level()) for n in ("a.hdf", "b.hdf")]
            for i, p in enumerate(pair):
                with h5py.File(p, "a") as f:
                    f[path] = np.full((ROWS, 1), 50.0 + i, np.float32)
            self.assertEqual(self.grade(*pair)["verdict"], "not at parity", path)

    def test_the_report_names_the_units_of_the_results(self):
        flow = np.full((ROWS, 2), 50.0, np.float32)
        apart = level()
        apart[10, [100, CYCLER]] += 5

        def report(system, wse, flow_b, correction_a=0.005, correction_b=0.005):
            files = (self.write("a.hdf", level(), flow=flow, correction=correction_a),
                     self.write("b.hdf", wse, flow=flow_b, correction=correction_b))
            for i, path in enumerate(files):
                with h5py.File(path, "a") as f:
                    f.attrs["Units System"] = system
                    # A water level that no cell explains.
                    f[f"{cmp.TS}/2D Flow Areas/{AREA}/Gate - Stage"] = np.full((ROWS, 1), 12.0 + i, np.float32)
            return cmp.markdown(cmp.compare(*files, 0.01, 1e-3), "t", None)

        for system, length, volume_flow in ((b"SI Units", "m", "m^3/s"), (b"US Customary", "ft", "cfs")):
            text = "".join((report(system, apart, flow, correction_a=0.5),
                            report(system, apart, flow + 1, correction_b=0.5),
                            report(system, level(), flow)))
            for part in (f"over its 0.01 {length} tolerance", f"over the 0.01 {length} tolerance",
                         f"by more than 0.01 {length} (largest 5 {length}, cell 100)",
                         f"steps accepted over 0.01 {length}:", f"by more than 0.01 {length} at settled cells",
                         f"Largest difference ({volume_flow}) | Peak ({volume_flow})",
                         f"tolerance | Largest difference ({length})", f"Kind | Largest difference ({length})",
                         f"Largest turn ({length})"):
                self.assertTrue(part in text, part)
            for unit in ("ft", "cfs") if length == "m" else ("m", "m^3/s"):
                self.assertFalse(f"({unit})" in text or f" {unit} " in text, unit)

    def test_volume_check_stays_strict(self):
        w = level()
        w[10, CYCLER] += np.float32(0.3)
        rep = self.grade(self.write("a.hdf", level()), self.write("b.hdf", w, volume_error=50.0))
        self.assertEqual(rep["verdict"], "not at parity")


if __name__ == "__main__":
    unittest.main(verbosity=2)
