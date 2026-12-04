#!/usr/bin/env python3
"""List the crates.io packages compiled into the shipped CLI and their licenses.

Usage: python scripts/third-party-crates.py [--check FILE]

Resolves the dependency graph of `ras-commander-fast-unsteady-cli` with the `release`
features (faer + mkl-link) for x86-64 Windows and Linux through `cargo metadata`, and prints a
Markdown table. With --check, exits 1 if FILE does not contain that exact table, so the
notices cannot go stale.
"""
import json
import subprocess
import sys

CLI = "ras-commander-fast-unsteady-cli"
TARGETS = ["x86_64-pc-windows-msvc", "x86_64-unknown-linux-gnu"]


def graph(target: str) -> dict:
    out = subprocess.run(
        ["cargo", "metadata", "--locked", "--format-version", "1", "--filter-platform", target,
         "--features", f"{CLI}/release"],
        check=True, capture_output=True, text=True,
    ).stdout
    return json.loads(out)


def reachable(meta: dict) -> set:
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    root = next(p["id"] for p in meta["packages"] if p["name"] == CLI)
    seen, stack = set(), [root]
    while stack:
        nid = stack.pop()
        if nid in seen:
            continue
        seen.add(nid)
        for dep in nodes[nid]["deps"]:
            # normal (runtime) dependencies only; build-dependencies are not shipped
            if any(k["kind"] in (None, "normal") for k in dep["dep_kinds"]):
                stack.append(dep["pkg"])
    return seen


def table() -> str:
    rows = {}
    for target in TARGETS:
        meta = graph(target)
        ids = reachable(meta)
        for p in meta["packages"]:
            if p["id"] in ids and p.get("source"):  # registry/git packages, not workspace ones
                rows[(p["name"], p["version"])] = p.get("license") or "(see crate)"
    lines = ["| Crate | Version | License |", "|---|---|---|"]
    lines += [f"| `{n}` | {v} | {lic} |" for (n, v), lic in sorted(rows.items())]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    t = table()
    if len(sys.argv) == 3 and sys.argv[1] == "--check":
        text = open(sys.argv[2], encoding="utf-8").read()
        if t not in text:
            print("THIRD_PARTY_NOTICES.md is out of date; regenerate the crate table:\n" + t)
            sys.exit(1)
        print("crate table is current")
    else:
        sys.stdout.write(t)
