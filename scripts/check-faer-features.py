#!/usr/bin/env python3
"""Fail if faer resolves with its `nightly` or `rayon` feature in the shipped configuration.

Usage: python -I scripts/check-faer-features.py

`nightly` enables faer's AVX-512 kernels, which break bit equality across hosts; `rayon` brings
thread-count-dependent reductions. Both must stay off. The check reads the resolved feature graph
(`cargo tree --locked -e features -i faer`) for the release CLI on Windows and Linux x86-64, and
also prints the pinned private-gemm-x86 version (0.1.22, the version the baselines used).
"""
import re
import subprocess
import sys

FORBIDDEN = ("nightly", "rayon")
TARGETS = ("x86_64-pc-windows-msvc", "x86_64-unknown-linux-gnu")


def tree(target: str) -> str:
    return subprocess.run(
        ["cargo", "tree", "--locked", "-e", "features", "-i", "faer-fast", "--target", target,
         "-p", "ras-commander-fast-unsteady-cli", "--features", "release"],
        check=True, capture_output=True, text=True,
    ).stdout


def main() -> None:
    bad = []
    for target in TARGETS:
        out = tree(target)
        enabled = sorted(set(re.findall(r'faer-fast feature "([^"]+)"', out)))
        print(f"{target}: faer features {enabled}")
        bad += [f"{target}: {f}" for f in enabled if f in FORBIDDEN]
    lock = open("Cargo.lock", encoding="utf-8").read()
    gemm = re.search(r'name = "private-gemm-x86"\nversion = "([^"]+)"', lock)
    print(f"private-gemm-x86 {gemm.group(1) if gemm else 'absent'}")
    if gemm and gemm.group(1) != "0.1.22":
        bad.append(f"private-gemm-x86 is {gemm.group(1)}, expected 0.1.22")
    if bad:
        raise SystemExit("forbidden faer configuration: " + "; ".join(bad))
    print("faer: nightly and rayon are off")


if __name__ == "__main__":
    sys.exit(main())
