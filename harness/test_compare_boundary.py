"""Tests for how harness/compare.py grades 2D boundary lines, small flows and the L3 gates.

Run: python -I harness/test_compare_boundary.py
Needs h5py and numpy (compare.py imports both).
"""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare as cmp  # noqa: E402

AREA = "AreaA"
GROUP = f"{cmp.TS}/2D Flow Areas/{AREA}/Boundary Conditions"
OTHER_BLOCK = GROUP.replace("Base Output", "DSS Hydrograph Output")
STAGE, FLOW = " - Stage per Face", " - Flow per Face"
NAMES = ["inflow", "outflow", "overflow_16", "stage", "face", "Upstream Inflow", "Volume Face Flow",
         "Water Surface error", "flow - Stage per Face line", "Coast1"]
MAIN = "River"  # carries the model's largest boundary flow
ROWS = 4


def write(path: Path, lines: dict, *, volumes=(5000.0, 4000.0), columns=(b"Stage", b"Flow"),
          other_block=False) -> Path:
    """A 2D result whose boundary lines have the given (stage, flow), constant in time."""
    with h5py.File(path, "w") as f:
        f.create_group(cmp.ROOT).attrs["Program Version"] = b"test"
        f.create_group(cmp.SUMMARY).attrs["Solution"] = b"Unsteady Finished Successfully"
        v = f.create_group(cmp.VOLUME)
        v.attrs["Error"] = np.float32(0.0)
        v.attrs[cmp.VOLUME_INFLOW] = np.float32(5000.0)
        v.attrs[cmp.VOLUME_START] = np.float32(100.0)
        a = v.create_group(f"Volume Accounting 2D/{AREA}")
        for name, value in zip(("Cum Inflow", "Cum Outflow"), volumes):
            if value is not None:
                a.attrs[name] = np.float32(value)
        f[f"{cmp.TS}/Time"] = np.arange(ROWS) / 24.0
        f[f"{cmp.TS}/2D Flow Areas/{AREA}/Water Surface"] = np.full((ROWS, 3), 100.0, np.float32)
        for group in (GROUP, OTHER_BLOCK) if other_block else (GROUP,):
            for name, (stage, flow) in lines.items():
                table = f.create_dataset(f"{group}/{name}", data=np.tile(np.float32([stage, flow]), (ROWS, 1)))
                if columns:
                    table.attrs["Columns"] = np.array(columns, "S16")
                f[f"{group}/{name}{STAGE}"] = np.full((ROWS, 2), stage, np.float32)
                f[f"{group}/{name}{FLOW}"] = np.full((ROWS, 2), flow / 2.0, np.float32)
    return path


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def pair(self, native: dict, candidate: dict, native_kw=None, candidate_kw=None):
        a = write(self.dir / "a.hdf", native, **(native_kw or {}))
        b = write(self.dir / "b.hdf", candidate, **(candidate_kw or {}))
        rep = cmp.compare(a, b, 0.01, 1e-3)
        self.text = cmp.markdown(rep, "test", None)  # the report must render
        return rep


class Category(unittest.TestCase):
    def test_a_line_is_graded_by_its_suffix_whatever_its_name(self):
        for name in NAMES:
            with self.subTest(name=name):
                self.assertEqual(cmp.category(f"{GROUP}/{name}{STAGE}"), "wse")
                self.assertEqual(cmp.category(f"{GROUP}/{name}{FLOW}"), "face flow")
                self.assertEqual(cmp.category(f"{GROUP}/{name}"), cmp.BOUNDARY_TABLE)
                self.assertEqual(cmp.category(f"{OTHER_BLOCK}/{name}{STAGE}"), "wse")

    def test_a_gate_group_is_a_mixed_table_whatever_its_name(self):
        for name in ("Gate #1", "Flow gate", "stage", "Face velocity"):
            self.assertEqual(cmp.category(f"{cmp.TS}/SA 2D Area Conn/Dam/Gate Groups/{name}"), "other")

    def test_the_fixed_names_keep_their_category(self):
        area = f"{cmp.TS}/2D Flow Areas/{AREA}"
        for path, want in ((f"{area}/Water Surface", "wse"), (f"{area}/Face Velocity", "face velocity"),
                           (f"{area}/Face Flow", "face flow"), (f"{area}/Reference Lines/Flow", "flow"),
                           (f"{area}/Computations/Max Water Surface Cell", "other"),
                           (f"{area}/Computations/Volume Error", "volume"),
                           (f"{cmp.TS}/Cross Sections/Flow", "flow"),
                           (f"{cmp.TS}/Storage Areas/Water Surface", "wse")):
            self.assertEqual(cmp.category(path), want, path)


class BoundaryLines(Case):
    def test_line_name_ending_in_flow_per_cell_still_grades_stage(self):
        name = "Outlet - Flow per Cell"
        a, b = [write(self.dir / path, {name: (200.0, 50.0)}) for path in ("a.hdf", "b.hdf")]
        # Change only the main table so the companion stages cannot trigger the failure.
        with h5py.File(b, "a") as f:
            f[f"{GROUP}/{name}"][0, 0] = 200.1
        report = cmp.compare(a, b, 0.01, 1e-3)
        self.assertFalse(report["l2"]["pass"])
        metrics = report["l2"]["metrics"]
        self.assertEqual(metrics["wse"]["worst_dataset"], f"{GROUP}/{name} [Stage]")
        self.assertAlmostEqual(metrics["wse"]["max_abs"], 0.1, places=4)
        self.assertEqual(metrics["flow"]["max_abs"], 0.0)
        self.assertEqual(metrics["flow"]["floor"]["line"], name)

    def test_internal_line_cells_are_all_flows(self):
        # The companion table has one flow column per cell, even for a two-cell line.
        key = f"{GROUP}/{MAIN} - Flow per Cell"
        for cells in (2, 4):
            with self.subTest(cells=cells):
                a, b = [write(self.dir / name, {MAIN: (100.0, 20.0)}) for name in ("a.hdf", "b.hdf")]
                for path in (a, b):
                    with h5py.File(path, "a") as f:
                        del f[f"{GROUP}/{MAIN}{FLOW}"]
                        f[key] = np.full((ROWS, cells), 20.0 / cells, np.float32)
                self.assertTrue(cmp.compare(a, b, 0.01, 1e-3)["l2"]["pass"])
                with h5py.File(b, "a") as f:
                    f[key][0, 0] += 1.0
                report = cmp.compare(a, b, 0.01, 1e-3)
                self.assertFalse(report["l2"]["pass"])
                metrics = report["l2"]["metrics"]
                self.assertEqual(metrics["wse"]["max_abs"], 0.0)
                self.assertEqual(metrics["flow"]["worst_dataset"], key)
                self.assertEqual(metrics["flow"]["max_abs"], 1.0)

    def test_a_stage_error_fails_as_a_stage_for_every_name(self):
        # 0.1 ft at 200 ft is 0.0005 of the stage: graded as a flow it would pass.
        for name in NAMES:
            with self.subTest(name=name):
                rep = self.pair({MAIN: (100.0, 2000.0), name: (200.0, 50.0)},
                                {MAIN: (100.0, 2000.0), name: (200.1, 50.0)})
                m = rep["l2"]["metrics"]
                self.assertEqual(rep["verdict"], "not at parity")
                self.assertAlmostEqual(m["wse"]["max_abs"], 0.1, places=4)
                self.assertTrue(m["wse"]["worst_dataset"].startswith(f"{GROUP}/{name}"))
                self.assertEqual(m["flow"]["max_abs"], 0.0)

    def test_a_flow_error_fails_as_a_flow_for_every_name(self):
        for name in NAMES:
            with self.subTest(name=name):
                rep = self.pair({MAIN: (100.0, 2000.0), name: (200.0, 50.0)},
                                {MAIN: (100.0, 2000.0), name: (200.0, 50.5)})
                m = rep["l2"]["metrics"]
                self.assertEqual(rep["verdict"], "not at parity")
                self.assertAlmostEqual(m["flow"]["max_rel"], 0.01, places=5)
                self.assertEqual(m["wse"]["max_abs"], 0.0)

    def test_small_differences_pass_for_every_name(self):
        native = {MAIN: (100.0, 2000.0), **{n: (200.0, 50.0) for n in NAMES}}
        near = {MAIN: (100.0, 2000.0), **{n: (200.005, 50.02) for n in NAMES}}
        rep = self.pair(native, near)
        self.assertEqual(rep["verdict"], "L2", rep["l2"]["reasons"])
        # Per line: two stages (per face, table column) and two flows. Plus the cells.
        m, lines = rep["l2"]["metrics"], len(native)
        self.assertEqual((m["wse"]["datasets"], m["flow"]["datasets"]), (2 * lines + 1, 2 * lines))
        self.assertEqual(self.pair(native, native)["verdict"], "L1")

    def test_a_table_without_column_names_is_read_as_stage_and_flow(self):
        kw = {"columns": None}
        rep = self.pair({"overflow_1": (200.0, 50.0)}, {"overflow_1": (200.1, 50.0)}, kw, kw)
        self.assertIn(f"{GROUP}/overflow_1 [Stage]", [r["path"] for r in rep["boundary_columns"]])
        self.assertAlmostEqual(rep["boundary_columns"][0]["max_abs"], 0.1, places=4)

    def test_tables_with_other_columns_are_not_compared_by_position(self):
        rep = self.pair({"A": (200.0, 50.0)}, {"A": (200.0, 50.0)}, None, {"columns": (b"Flow", b"Stage")})
        self.assertFalse(rep["l2"]["pass"])
        self.assertEqual({r["status"] for r in rep["boundary_columns"]}, {"columns differ"})

    def test_the_largest_absolute_and_relative_flow_errors_name_their_own_dataset(self):
        rep = self.pair({"big": (100.0, 100000.0), "small": (100.0, 500.0)},
                        {"big": (100.0, 100010.0), "small": (100.0, 501.0)})
        m = rep["l2"]["metrics"]["flow"]
        self.assertEqual(m["worst_dataset"], f"{GROUP}/big [Flow]")
        self.assertAlmostEqual(m["max_abs"], 10.0, places=1)
        self.assertIn(f"{GROUP}/small", m["worst_rel_dataset"])
        self.assertAlmostEqual(m["max_rel"], 0.002, places=5)
        self.assertIn("Largest relative flow difference is in", self.text)


class FlowFloor(Case):
    def test_noise_on_a_still_line_passes_and_is_listed(self):
        # Muncie: the inflow is 2,000 cfs. A still pool's line peaks at 0.0011 cfs, 0.00205 cfs off.
        rep = self.pair({MAIN: (100.0, 2000.0), "Pool": (90.0, 0.0011)},
                        {MAIN: (100.0, 2000.0), "Pool": (90.0, 0.00315)})
        floor = rep["l2"]["metrics"]["flow"]["floor"]
        self.assertEqual(rep["verdict"], "L2", rep["l2"]["reasons"])
        self.assertEqual((floor["line"], floor["scale"], floor["datasets_below"]), (MAIN, 4.0, 2))
        self.assertAlmostEqual(floor["limit"], 0.004)
        self.assertEqual({r["path"] for r in floor["series"]}, {f"{GROUP}/Pool [Flow]", f"{GROUP}/Pool{FLOW}"})
        self.assertTrue(all(r["pass"] for r in floor["series"]))
        self.assertIn("### Flow series below the floor", self.text)

    def test_a_line_below_the_floor_can_still_fail(self):
        rep = self.pair({MAIN: (100.0, 2000.0), "Pool": (90.0, 0.0007)},
                        {MAIN: (100.0, 2000.0), "Pool": (90.0, 0.01)})
        self.assertEqual(rep["verdict"], "not at parity")
        self.assertFalse(rep["l2"]["metrics"]["flow"]["floor"]["series"][0]["pass"])

    def test_a_line_above_the_floor_is_measured_against_its_own_peak(self):
        rep = self.pair({MAIN: (100.0, 2000.0), "Creek": (90.0, 5.0)},
                        {MAIN: (100.0, 2000.0), "Creek": (90.0, 5.01)})
        self.assertAlmostEqual(rep["l2"]["metrics"]["flow"]["max_rel"], 0.002, places=5)
        self.assertEqual(rep["verdict"], "not at parity")

    def test_the_floor_comes_from_the_native_and_not_the_candidate(self):
        rep = self.pair({"Pool": (90.0, 0.0007)}, {"Pool": (90.0, 5000.0)})
        self.assertAlmostEqual(rep["l2"]["metrics"]["flow"]["floor"]["largest_boundary_flow"], 0.0007)
        self.assertEqual(rep["verdict"], "not at parity")


class Unmatched(Case):
    def test_a_line_only_in_the_candidate_fails_both_levels(self):
        one, two = {MAIN: (100.0, 2000.0)}, {MAIN: (100.0, 2000.0), "Ghost": (90.0, 1.0)}
        kw = {"other_block": True}
        rep = self.pair(one, two, kw, kw)
        want = f"boundary lines: 6 dataset(s) of 1 line(s) only in the candidate (first line: {AREA}/Ghost)"
        self.assertEqual(rep["verdict"], "not at parity")
        self.assertEqual((rep["l1"]["reasons"], rep["l2"]["reasons"]), ([want], [want]))
        self.assertIn(want, self.text)
        # The other way around.
        rep = self.pair(two, one, kw, kw)
        self.assertEqual(rep["verdict"], "not at parity")
        self.assertIn(want.replace("candidate", "baseline"), rep["l2"]["reasons"])

    def test_an_extra_dataset_that_is_not_a_boundary_line_is_only_listed(self):
        lines = {MAIN: (100.0, 2000.0)}
        a, b = (write(self.dir / n, lines) for n in ("a.hdf", "b.hdf"))
        with h5py.File(b, "a") as f:
            f[f"{cmp.TS}/2D Flow Areas/{AREA}/Cell Courant"] = np.zeros(3)
        rep = cmp.compare(a, b, 0.01, 1e-3)
        self.assertEqual((rep["verdict"], rep["counts"]["extra_in_candidate"]), ("L1", 1))

    def test_boundary_volumes(self):
        lines = {MAIN: (100.0, 2000.0)}  # the limit is 0.1% of 5,000 acre-ft
        for native, candidate, want in (((5000.0, 0.0), (5000.0, 5.77), ["AreaA Cum Outflow"]),
                                        ((5000.0, 0.0), (5006.0, 0.0), ["AreaA Cum Inflow"]),
                                        ((5000.0, 0.0), (5000.0, None), ["AreaA Cum Outflow"]),
                                        ((5000.0, 4000.0), (5000.0, 4004.0), [])):
            with self.subTest(candidate=candidate):
                rep = self.pair(lines, lines, {"volumes": native}, {"volumes": candidate})
                self.assertEqual(rep["l2"]["metrics"]["volume"]["boundary_volumes_differ"], want)
                self.assertEqual(rep["verdict"], "not at parity" if want else "L2", rep["l2"]["reasons"])


def write_l3(path: Path, cores: int, equation: bytes, noise: float) -> Path:
    """A complete two-cell result for the L3 gates; ``noise`` shifts its stages and velocities."""
    with h5py.File(path, "w") as f:
        f.attrs["Units System"], f.attrs["File Version"] = np.bytes_("US Customary"), np.bytes_("HEC-RAS 7.0.2")
        plan = f.create_group("Plan Data/Plan Information")
        for name in ("Plan Filename", "Geometry Filename", "Flow Filename", "Simulation Start Time",
                     "Simulation End Time", "Base Output Interval", "Computation Time Step Base"):
            plan.attrs[name] = np.bytes_("x")
        f.create_group("Plan Data/Plan Parameters").attrs["2D Equation Set"] = np.array([equation])
        f.create_group(cmp.ROOT).attrs["Program Version"] = b"test"
        s = f.create_group(cmp.SUMMARY)
        s.attrs["Solution"] = np.bytes_("Unsteady Finished Successfully")
        s.attrs["Maximum number of cores"] = cores
        v = f.create_group(cmp.VOLUME)
        v.attrs["Error"] = np.float32(noise)
        v.attrs[cmp.VOLUME_INFLOW], v.attrs[cmp.VOLUME_START] = np.float32(5000.0), np.float32(100.0)
        rec = np.zeros(1, np.dtype([("Name", "S16"), ("Cell Count", "<i4")]))
        rec[0] = (AREA.encode(), 2)
        f[f"{cmp.AREAS}/Attributes"] = rec
        g = f.create_group(f"{cmp.AREAS}/{AREA}")
        g["Cells Center Coordinate"], g["FacePoints Coordinate"] = np.zeros((2, 2)), np.zeros((2, 2))
        g["Faces FacePoint Indexes"], g["Faces Cell Indexes"] = np.array([[0, 1]]), np.array([[0, 1]])
        g["Cells Minimum Elevation"] = np.float32([10.0, 10.0])
        g["Cells Surface Area"] = np.float32([100.0, 100.0])
        f[f"{cmp.TS}/Time"] = np.arange(ROWS) / 24.0
        f[f"{cmp.TS}/Time Date Stamp"] = np.array([b"01JAN2000 0%d:00:00" % i for i in range(ROWS)])
        out = f"{cmp.TS}/2D Flow Areas/{AREA}"
        f[f"{out}/Water Surface"] = np.full((ROWS, 2), 12.0 + noise)
        f[f"{out}/Face Velocity"] = np.full((ROWS, 1), 1.0 + noise)
        peak = f"{cmp.TS.rsplit('/', 1)[0]}/Summary Output/2D Flow Areas/{AREA}/Maximum Water Surface"
        f[peak] = np.array([[12.0 + noise] * 2, [0.0] * 2])
    return path


class NativePair(Case):
    def main(self, flag: str, equation: bytes, candidate_noise: float, require="L3", cores=8):
        one = write_l3(self.dir / "one.hdf", 1, equation, 0.0)
        eight = write_l3(self.dir / "eight.hdf", cores, equation, 0.5)
        ours = write_l3(self.dir / "ours.hdf", 1, equation, candidate_noise)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
            try:
                code = cmp.main(["--baseline", str(one), "--candidate", str(ours), "--out-dir", str(self.dir / "o"),
                                 *([flag, str(eight)] if flag else []), "--require", require])
            except SystemExit as e:
                code = e.code
        self.err = err.getvalue()
        return code

    def test_each_equation_set_has_its_gate(self):
        for flag, equation, title in (("--swe-native-8", b"SWE-ELM", "SWE-ELM"),
                                      ("--dw-native-8", b"Diffusion Wave", "diffusion wave")):
            with self.subTest(flag=flag):
                self.assertEqual(self.main(flag, equation, 0.25), 0, self.err)
                report = (self.dir / "o" / "report.md").read_text(encoding="utf-8")
                self.assertIn(f"## Proposed {title} L3", report)
                self.assertEqual(self.main(flag, equation, 0.75), 1)
                self.assertEqual(self.main(flag, equation, 0.25, require="L2"), 1)  # L2 is unchanged

    def test_a_gate_refuses_the_other_equation_set_and_other_core_counts(self):
        self.assertEqual(self.main("--dw-native-8", b"SWE-ELM", 0.25), 2)
        self.assertIn("requires diffusion wave", self.err)
        self.assertEqual(self.main("--swe-native-8", b"Diffusion Wave", 0.25), 2)
        self.assertEqual(self.main("--dw-native-8", b"Diffusion Wave", 0.25, cores=4), 2)
        self.assertEqual(self.main("", b"Diffusion Wave", 0.25), 2)
        self.assertIn("--dw-native-8", self.err)


if __name__ == "__main__":
    unittest.main()
