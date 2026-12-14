#!/usr/bin/env python3
"""Tests of the changelog.d guard in github_release.py (standard library only, no network).

Usage:
  python -I scripts/test_github_release.py
"""
import contextlib
import importlib.util
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_SPEC = importlib.util.spec_from_file_location("github_release", Path(__file__).with_name("github_release.py"))
github_release = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(github_release)


@contextlib.contextmanager
def tree(entries):
    """A temporary checkout with CHANGELOG.md and, unless ``entries`` is None, changelog.d."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "CHANGELOG.md").write_text("# Changelog\n\n## 9.9.9\n\n- folded\n", encoding="utf-8")
        if entries is not None:
            (root / "changelog.d").mkdir()
            for name in entries:
                (root / "changelog.d" / name).write_text("### Entry\n", encoding="utf-8")
        back = os.getcwd()
        os.chdir(root)
        try:
            yield
        finally:
            os.chdir(back)


def create():
    """Run ``create v9.9.9`` with the GitHub calls replaced; return the mock request function."""
    request = mock.Mock(return_value={"id": 1})
    with mock.patch.object(github_release, "request", request), \
            mock.patch.object(github_release, "find_release", return_value=None), \
            mock.patch.object(sys, "argv", ["github_release.py", "create", "v9.9.9"]), \
            mock.patch.dict(os.environ, {"GITHUB_REPOSITORY": "owner/repo"}), \
            contextlib.redirect_stdout(io.StringIO()):
        github_release.main()
    return request


class ChangelogGuard(unittest.TestCase):
    def test_an_unfolded_entry_stops_the_release(self):
        with tree(["README.md", "134.md", "127.md", "135"]):
            with self.assertRaises(SystemExit) as stop:
                create()
        message = str(stop.exception)
        self.assertIn("3 entry file(s)", message)
        self.assertIn("127.md, 134.md, 135", message)
        self.assertIn("No release was created", message)

    def test_nothing_is_sent_when_the_release_is_stopped(self):
        request = mock.Mock()
        with tree(["README.md", "134.md"]), \
                mock.patch.object(github_release, "request", request), \
                mock.patch.object(sys, "argv", ["github_release.py", "create", "v9.9.9"]):
            with self.assertRaises(SystemExit):
                github_release.main()
        request.assert_not_called()

    def test_a_folded_changelog_is_released(self):
        for entries in (["README.md"], None):
            with self.subTest(entries=entries), tree(entries):
                request = create()
                body = request.call_args.args[2]["body"]
                self.assertIn("- folded", body)


if __name__ == "__main__":
    unittest.main()
