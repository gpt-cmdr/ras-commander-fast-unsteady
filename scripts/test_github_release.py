#!/usr/bin/env python3
"""Tests of the changelog.d guard and the release notes of github_release.py (standard library
only, no network).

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


CHANGELOG = "# Changelog\n\n## Unreleased\n\n- pending\n\n## 9.9.9 (2026-12-21)\n\n- folded\n\n## 9.9.8\n\n- older\n"


@contextlib.contextmanager
def tree(entries, changelog=CHANGELOG):
    """A temporary checkout with CHANGELOG.md and, unless ``entries`` is None, changelog.d."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "CHANGELOG.md").write_text(changelog, encoding="utf-8")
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


class ReleaseNotes(unittest.TestCase):
    def test_the_body_is_the_tag_section_only(self):
        with tree(None):
            body = create().call_args.args[2]["body"]
        self.assertTrue(body.startswith(github_release.PREAMBLE + "## 9.9.9 (2026-12-21)\n"))
        self.assertIn("- folded", body)
        self.assertNotIn("- older", body)
        self.assertNotIn("- pending", body)

    def test_the_last_section_runs_to_the_end(self):
        notes = github_release.release_notes(CHANGELOG, "9.9.8")
        self.assertEqual(notes, "## 9.9.8\n\n- older\n")

    def test_a_bracketed_version_with_a_date(self):
        notes = "## [0.7.0] - 2026-12-29\n\n- entry\n"
        self.assertEqual(github_release.release_notes(notes + "\n## 0.6.0\n", "0.7.0"), notes)

    def test_a_version_prefix_is_not_a_match(self):
        with self.assertRaises(SystemExit):
            github_release.release_notes("## 9.9.90\n\n- other\n", "9.9.9")

    def test_a_missing_section_stops_the_release(self):
        request = mock.Mock()
        with tree(None, changelog="# Changelog\n\n## 9.9.8\n\n- older\n"), \
                mock.patch.object(github_release, "request", request), \
                mock.patch.object(sys, "argv", ["github_release.py", "create", "v9.9.9"]):
            with self.assertRaises(SystemExit) as stop:
                github_release.main()
        self.assertIn("no '## 9.9.9' section", str(stop.exception))
        request.assert_not_called()

    def test_a_body_over_the_limit_stops_the_release(self):
        long = "## 9.9.9\n\n" + "- entry\n" * (github_release.BODY_LIMIT // 8 + 1)
        request = mock.Mock()
        with tree(None, changelog=long), \
                mock.patch.object(github_release, "request", request), \
                mock.patch.object(sys, "argv", ["github_release.py", "create", "v9.9.9"]):
            with self.assertRaises(SystemExit) as stop:
                github_release.main()
        self.assertIn("GitHub accepts at most", str(stop.exception))
        request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
