"""Tests for harness/tree_compare.py.

Run: python -I harness/test_tree_compare.py
The text-normalisation tests need only the standard library; the HDF5 pair tests need h5py
and numpy and are skipped (with a message) when those are not installed.
"""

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

    def test_a_line_that_only_starts_like_wall_time_is_not_masked_elsewhere(self):
        a = tc.normalise_messages(b"Note: Engine wall time (s): 1\r\n")
        b = tc.normalise_messages(b"Note: Engine wall time (s): 2\r\n")
        self.assertNotEqual(a, b)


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

    def test_other_dataset_still_differs(self):
        a = self.write("a.hdf", text("95.2"))
        b = self.write("b.hdf", text("95.3"), depth=np.nextafter(np.float32(1.0), np.float32(2.0)))
        row = tc.classify(a, b)
        self.assertEqual(row["status"], tc.DIFFERS, row)
        self.assertEqual(row["diffs"], ["data Results/Depth"])

    def test_identical_files(self):
        a = self.write("a.hdf", text("95.2"))
        self.assertEqual(tc.classify(a, a)["status"], tc.BYTES_IDENTICAL)

    def test_missing_candidate(self):
        a = self.write("a.hdf", text("95.2"))
        self.assertEqual(tc.classify(a, self.root / "none.hdf")["status"], tc.MISSING)


if __name__ == "__main__":
    unittest.main(verbosity=2)
