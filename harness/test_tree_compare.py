"""Tests for harness/tree_compare.py.

Run: python -I harness/test_tree_compare.py
The text-normalisation tests need only the standard library; the HDF5 pair tests need h5py
and numpy and are skipped (with a message) when those are not installed.
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tree_compare as tc  # noqa: E402

MESSAGES = "Results/Summary/Compute Messages (text)"


def text(wall: str, extra: str = "") -> bytes:
    return (
        "Computations completed\r\n"
        f"Engine wall time (s): {wall}\r\n"
        f"Solver: mkl{extra}\r\n"
    ).encode()


class NormaliseMessages(unittest.TestCase):
    def test_wall_time_digit_count_is_masked(self):
        a = tc.normalise_messages(text("95.234278"))
        b = tc.normalise_messages(text("137.784635"))
        self.assertEqual(a, b)

    def test_storage_padding_is_stripped(self):
        a = tc.normalise_messages(text("95.2") + b"\0\0\0")
        self.assertEqual(a, tc.normalise_messages(text("95.2")))

    def test_any_other_change_remains(self):
        a = tc.normalise_messages(text("95.2"))
        b = tc.normalise_messages(text("95.2", extra=" (sequential)"))
        self.assertNotEqual(a, b)

    def test_provenance_banner_is_stripped(self):
        banner = (b"[ras-commander-fast-unsteady 0.7.0 | solver=faer | target=host | "
                  b"physics=hecras-702 | tier=unqualified (EXPERIMENTAL)]\r\n"
                  b"*** EXPERIMENTAL / UNQUALIFIED RUN *** (unqualified=[x], corrections=[])\r\n")
        self.assertEqual(tc.normalise_messages(banner + text("95.2")),
                         tc.normalise_messages(text("95.2")))

    def test_a_line_that_only_starts_like_wall_time_is_not_masked_elsewhere(self):
        a = tc.normalise_messages(b"Note: Engine wall time (s): 1\r\n")
        b = tc.normalise_messages(b"Note: Engine wall time (s): 2\r\n")
        self.assertNotEqual(a, b)


class MainInputs(unittest.TestCase):
    """The gate must never pass when there is nothing to compare."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        self.report = self.root / "report.json"

    def tearDown(self):
        self.dir.cleanup()

    def run_main(self, ref: Path, cand: Path) -> int:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return tc.main(["tree_compare.py", str(ref), str(cand), str(self.report)])

    def trees(self, ref_files, cand_files):
        ref, cand = self.root / "ref", self.root / "cand"
        for base, files in ((ref, ref_files), (cand, cand_files)):
            base.mkdir()
            for name in files:
                (base / name).parent.mkdir(parents=True, exist_ok=True)
                (base / name).write_bytes(b"same")
        return ref, cand

    def failed_report(self, code: int, expected: int) -> dict:
        """The run failed with `expected` and left a report that does not pass."""
        self.assertEqual(code, expected)
        summary = json.loads(self.report.read_text())
        self.assertIs(summary["all_bitwise"], False)
        return summary

    # Condition 1: an argument is missing or not a directory.
    def test_missing_reference_directory_fails(self):
        cand = self.root / "cand"
        cand.mkdir()
        summary = self.failed_report(self.run_main(self.root / "no-such-ref", cand), 2)
        self.assertIn("reference run directory does not exist", summary["error"])

    def test_missing_candidate_directory_fails(self):
        ref = self.root / "ref"
        ref.mkdir()
        (ref / "a.hdf").write_bytes(b"x")
        summary = self.failed_report(self.run_main(ref, self.root / "no-such-cand"), 2)
        self.assertIn("candidate run directory does not exist", summary["error"])

    def test_reference_that_is_a_file_fails(self):
        ref = self.root / "ref.hdf"
        ref.write_bytes(b"x")
        cand = self.root / "cand"
        cand.mkdir()
        summary = self.failed_report(self.run_main(ref, cand), 2)
        self.assertIn("is not a directory", summary["error"])

    def test_candidate_that_is_a_file_fails(self):
        ref = self.root / "ref"
        ref.mkdir()
        (ref / "a.hdf").write_bytes(b"x")
        cand = self.root / "cand.hdf"
        cand.write_bytes(b"x")
        summary = self.failed_report(self.run_main(ref, cand), 2)
        self.assertIn("candidate run directory is not a directory", summary["error"])

    # Condition 2: nothing to compare.
    def test_empty_reference_tree_fails(self):
        ref, cand = self.trees([], ["a.hdf"])
        summary = self.failed_report(self.run_main(ref, cand), 2)
        self.assertEqual(summary["files"], 0)
        self.assertIn("holds no *.hdf", summary["error"])

    def test_both_trees_empty_fails(self):
        ref, cand = self.trees([], [])
        self.failed_report(self.run_main(ref, cand), 2)

    # Condition 3: the file sets differ.
    def test_missing_candidate_file_fails(self):
        ref, cand = self.trees(["a.hdf", "sub/b.hdf"], ["a.hdf"])
        summary = self.failed_report(self.run_main(ref, cand), 1)
        self.assertEqual(summary["missing_in_candidate"], ["sub/b.hdf"])
        self.assertEqual((summary["reference_files"], summary["candidate_files"]), (2, 1))

    def test_extra_candidate_file_fails(self):
        ref, cand = self.trees(["a.hdf"], ["a.hdf", "sub/extra.hdf"])
        summary = self.failed_report(self.run_main(ref, cand), 1)
        self.assertEqual(summary["extra_in_candidate"], ["sub/extra.hdf"])
        self.assertEqual((summary["reference_files"], summary["candidate_files"]), (1, 2))

    def test_identical_trees_pass_with_absolute_paths(self):
        ref, cand = self.trees(["sub/a.hdf"], ["sub/a.hdf"])
        # Relative arguments are recorded as absolute paths (run from the temporary root, since
        # a relative path cannot cross drives on Windows).
        cwd = os.getcwd()
        os.chdir(self.root)
        try:
            self.assertEqual(self.run_main(Path("ref"), Path("cand")), 0)
        finally:
            os.chdir(cwd)
        summary = json.loads(self.report.read_text())
        self.assertIs(summary["all_bitwise"], True)
        self.assertEqual(summary["files"], 1)
        self.assertTrue(Path(summary["reference"]).is_absolute())
        self.assertTrue(Path(summary["candidate"]).is_absolute())
        self.assertEqual(Path(summary["reference"]), ref.resolve())
        self.assertEqual(Path(summary["candidate"]), cand.resolve())

    def test_failed_report_paths_are_absolute(self):
        cand = self.root / "cand"
        cand.mkdir()
        summary = self.failed_report(self.run_main(self.root / "no-such-ref", cand), 2)
        self.assertTrue(Path(summary["reference"]).is_absolute())
        self.assertTrue(Path(summary["candidate"]).is_absolute())


try:
    import h5py
    import numpy as np
except ImportError:  # pragma: no cover - depends on the environment
    h5py = None


@unittest.skipIf(h5py is None, "h5py/numpy not installed")
class ClassifyPairs(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)

    def tearDown(self):
        self.dir.cleanup()

    def write(self, name: str, message: bytes, depth: float = 1.0) -> Path:
        path = self.root / name
        with h5py.File(path, "w") as f:
            # Fixed-length string sized to its content, as the engine writes it.
            f.create_dataset(MESSAGES, data=np.array(message, dtype=f"S{len(message)}"))
            f.create_dataset("Results/Depth", data=np.array([depth], dtype="f4"))
            f["Results/Depth"].attrs["Units"] = b"ft"
        return path

    def test_wall_time_digit_count_only_is_wall_time_only(self):
        a = self.write("a.hdf", text("95.234278"))
        b = self.write("b.hdf", text("137.784635"))
        row = tc.classify(a, b)
        self.assertEqual(row["status"], tc.WALL_ONLY, row)
        self.assertEqual(row["diffs"], [])

    def test_other_message_line_still_differs(self):
        a = self.write("a.hdf", text("95.234278"))
        b = self.write("b.hdf", text("137.784635", extra=" (sequential)"))
        row = tc.classify(a, b)
        self.assertEqual(row["status"], tc.DIFFERS, row)
        self.assertEqual(row["diffs"], [f"data {MESSAGES}"])

    def test_fast_unsteady_attrs_are_ignored(self):
        a = self.write("a.hdf", text("95.2"))
        b = self.write("b.hdf", text("95.2"))
        with h5py.File(b, "a") as f:
            f["Results"].attrs["Fast Unsteady Solver"] = b"faer"
            f["Results"].attrs["Fast Unsteady Provenance"] = b"{}"
        row = tc.classify(a, b)
        self.assertEqual(row["status"], tc.WALL_ONLY, row)

    def test_rtf_and_compute_processes_are_ignored(self):
        a = self.write("a.hdf", text("95.2"))
        b = self.write("b.hdf", text("95.2"))
        with h5py.File(b, "a") as f:
            f.create_dataset("Results/Summary/Compute Messages (rtf)",
                             data=np.array(b"{\\rtf1 x}", dtype="S8"))
            f.create_dataset("Results/Summary/Compute Processes",
                             data=np.zeros(1, dtype=[("Process", "S4")]))
        row = tc.classify(a, b)
        self.assertEqual(row["status"], tc.WALL_ONLY, row)

    def test_other_dataset_still_differs(self):
        a = self.write("a.hdf", text("95.2"))
        b = self.write("b.hdf", text("95.3"), depth=np.nextafter(np.float32(1.0), np.float32(2.0)))
        row = tc.classify(a, b)
        self.assertEqual(row["status"], tc.DIFFERS, row)
        self.assertEqual(row["diffs"], ["data Results/Depth"])

    def test_prefixed_message_dataset_is_not_normalised(self):
        name = "Results/Summary/Previous Compute Messages (text)"
        paths = []
        for i, wall in enumerate(("95.2", "95.3")):
            path = self.root / f"p{i}.hdf"
            message = text(wall)
            with h5py.File(path, "w") as f:
                f.create_dataset(name, data=np.array(message, dtype=f"S{len(message)}"))
            paths.append(path)
        row = tc.classify(*paths)
        self.assertEqual(row["status"], tc.DIFFERS, row)
        self.assertEqual(row["diffs"], [f"data {name}"])

    def test_compound_field_rename_differs(self):
        paths = []
        for i, field in enumerate(("depth", "velocity")):
            path = self.root / f"c{i}.hdf"
            with h5py.File(path, "w") as f:
                f.create_dataset(MESSAGES, data=np.array(b"x", dtype="S1"))
                f.create_dataset("Results/Table", data=np.zeros(2, dtype=[(field, "<f4")]))
            paths.append(path)
        row = tc.classify(*paths)
        self.assertEqual(row["status"], tc.DIFFERS, row)
        self.assertEqual(row["diffs"], ["data Results/Table"])

    def test_identical_files(self):
        a = self.write("a.hdf", text("95.2"))
        self.assertEqual(tc.classify(a, a)["status"], tc.BYTES_IDENTICAL)

    def test_missing_candidate(self):
        a = self.write("a.hdf", text("95.2"))
        self.assertEqual(tc.classify(a, self.root / "none.hdf")["status"], tc.MISSING)


if __name__ == "__main__":
    unittest.main(verbosity=2)
