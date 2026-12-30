#!/usr/bin/env python3
"""Create a draft GitHub prerelease for a tag, or upload assets to it (standard library only).

Usage:
  python -I scripts/github_release.py create <tag>
  python -I scripts/github_release.py upload <tag> <file> [<file> ...]

Needs GITHUB_TOKEN and GITHUB_REPOSITORY in the environment. The release is created as a
**draft prerelease**: a maintainer reviews the assets and publishes it by hand. Its notes are the
tag's own ``## <version>`` section of CHANGELOG.md.
"""
import json
import mimetypes
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://api.github.com"
UPLOADS = "https://uploads.github.com"


class Transient(Exception):
    """A connection, TLS or 5xx failure that a retry may clear."""


def request(method: str, url: str, body=None, content_type="application/json"):
    data = None
    headers = {
        "Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "release-workflow",
    }
    if body is not None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        headers["Content-Type"] = content_type
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            raw = r.read()
            return json.loads(raw) if raw else None
    except urllib.error.HTTPError as e:
        text = e.read().decode(errors="replace")
        if e.code >= 500:
            raise Transient(f"{method} {url}: HTTP {e.code} {text}") from e
        raise SystemExit(f"{method} {url}: HTTP {e.code} {text}")
    except (urllib.error.URLError, OSError) as e:
        # Includes certificate verification failures: the upload host has served a chain that
        # did not verify on the Windows runner once and verified on the next connection.
        raise Transient(f"{method} {url}: {e}") from e


def with_retries(what: str, call, attempts: int = 4):
    for attempt in range(1, attempts + 1):
        try:
            return call()
        except Transient as e:
            if attempt == attempts:
                raise SystemExit(f"{what}: {e} (after {attempts} attempts)")
            delay = 15 * attempt
            print(f"{what}: {e}; retrying in {delay} s", flush=True)
            time.sleep(delay)


def find_release(repo: str, tag: str):
    # Drafts are not returned by /releases/tags/<tag>, so list them.
    for page in range(1, 6):
        url = f"{API}/repos/{repo}/releases?per_page=100&page={page}"
        releases = with_retries("list releases", lambda: request("GET", url))
        for r in releases:
            if r["tag_name"] == tag:
                return r
        if len(releases) < 100:
            break
    return None


# GitHub refuses a release body longer than this many characters.
BODY_LIMIT = 125_000
PREAMBLE = "Experimental release. Not for regulatory use.\n\n"


def release_notes(changelog: str, version: str) -> str:
    """The ``## <version>`` section of CHANGELOG.md, up to the next ``## `` heading.

    The whole file would outgrow GitHub's body limit as releases accumulate, so the notes of a
    release are its own section only. A changelog without that section stops the release.
    """
    lines = changelog.splitlines(keepends=True)
    start = None
    for i, line in enumerate(lines):
        if not line.startswith("## "):
            continue
        if start is not None:
            return "".join(lines[start:i]).rstrip() + "\n"
        title = line[3:].strip()
        if title.partition(" ")[0] in (version, f"[{version}]"):
            start = i
    if start is None:
        raise SystemExit(f"CHANGELOG.md has no '## {version}' section. No release was created.")
    return "".join(lines[start:]).rstrip() + "\n"


def unfolded_entries(root: Path = Path(".")) -> list:
    """Files in ``changelog.d`` other than its README: entries CHANGELOG.md does not yet hold."""
    folder = root / "changelog.d"
    if not folder.is_dir():
        return []
    return sorted(p.name for p in folder.iterdir() if p.is_file() and p.name != "README.md")


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    action, tag = sys.argv[1], sys.argv[2]
    if action == "create":
        pending = unfolded_entries()
        if pending:
            # The release notes and the packaged CHANGELOG.md would leave these out without a word.
            raise SystemExit(
                f"changelog.d holds {len(pending)} entry file(s) that are not in CHANGELOG.md: "
                f"{', '.join(pending)}\nMove them under the version heading in CHANGELOG.md, delete "
                "the files and tag again (see changelog.d/README.md). No release was created."
            )
        body = PREAMBLE + release_notes(Path("CHANGELOG.md").read_text(encoding="utf-8"), tag.lstrip("v"))
        if len(body) > BODY_LIMIT:
            raise SystemExit(
                f"the {tag} section of CHANGELOG.md gives a {len(body)}-character release body; "
                f"GitHub accepts at most {BODY_LIMIT}. Shorten the section. No release was created."
            )
    repo = os.environ["GITHUB_REPOSITORY"]
    if action == "create":
        existing = find_release(repo, tag)
        if existing:
            print(f"release for {tag} exists: id {existing['id']} draft={existing['draft']}")
            return
        r = request("POST", f"{API}/repos/{repo}/releases", {
            "tag_name": tag,
            "name": f"ras-commander-fast-unsteady {tag.lstrip('v')}",
            "body": body,
            "draft": True,
            "prerelease": True,
        })
        print(f"created draft prerelease {r['id']} for {tag}")
    elif action == "upload":
        if find_release(repo, tag) is None:
            raise SystemExit(f"no release for {tag}; run 'create' first")
        for f in map(Path, sys.argv[3:]):
            ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
            body = f.read_bytes()

            def upload():
                # Look the assets up on every attempt: a failed upload can leave a partial asset
                # with the same name, which must be removed before the next POST.
                r = find_release(repo, tag)
                for a in r.get("assets", []):
                    if a["name"] == f.name:
                        request("DELETE", f"{API}/repos/{repo}/releases/assets/{a['id']}")
                name = urllib.parse.quote(f.name)
                request("POST", f"{UPLOADS}/repos/{repo}/releases/{r['id']}/assets?name={name}", body, ctype)

            with_retries(f"upload {f.name}", upload)
            print(f"uploaded {f.name} ({f.stat().st_size} bytes)")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
