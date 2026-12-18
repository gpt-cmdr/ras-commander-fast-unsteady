#!/usr/bin/env python3
"""Fail if faer resolves with forbidden features in the shipped configuration.

Usage: python -I scripts/check-faer-features.py [--allow-rayon]

`nightly` enables faer's AVX-512 kernels, which break bit equality across hosts and must stay
off. `rayon` is forbidden in the default `release` build, and permitted only when `--allow-rayon`
is passed to check the opt-in `release,faer-parallel` feature set (where `Par::Seq` remains the
1-thread default and is bitwise identical to building without `rayon`).
"""
import argparse
import re
import subprocess
import sys

TARGETS = ("x86_64-pc-windows-msvc", "x86_64-unknown-linux-gnu")


def tree(target: str, features: str) -> str:
    return subprocess.run(
        ["cargo", "tree", "--locked", "-e", "features", "-i", "faer-fast", "--target", target,
         "-p", "ras-commander-fast-unsteady-cli", "--features", features],
        check=True, capture_output=True, text=True,
    ).stdout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-rayon", action="store_true",
                    help="check the opt-in `release,faer-parallel` configuration (permits `rayon`)")
    args = ap.parse_args()
    features = "release,faer-parallel" if args.allow_rayon else "release"
    forbidden = ("nightly",) if args.allow_rayon else ("nightly", "rayon")
    bad = []
    for target in TARGETS:
        out = tree(target, features)
        enabled = sorted(set(re.findall(r'faer-fast feature "([^"]+)"', out)))
        print(f"{target} ({features}): faer features {enabled}")
        # An empty list means the tree output did not parse (or faer is absent): fail, not pass.
        if not enabled:
            bad.append(f"{target}: no faer-fast features found in `cargo tree` output")
        bad += [f"{target}: {f}" for f in enabled if f in forbidden]
        # The opt-in check must see the feature it exists to admit.
        if args.allow_rayon and "rayon" not in enabled:
            bad.append(f"{target}: `rayon` is not enabled by {features}")
    lock = open("Cargo.lock", encoding="utf-8").read()
    gemm = re.search(r'name = "private-gemm-x86"\nversion = "([^"]+)"', lock)
    print(f"private-gemm-x86 {gemm.group(1) if gemm else 'absent'}")
    if gemm and gemm.group(1) != "0.1.22":
        bad.append(f"private-gemm-x86 is {gemm.group(1)}, expected 0.1.22")
    if bad:
        raise SystemExit("forbidden faer configuration: " + "; ".join(bad))
    print(f"faer ({features}): forbidden features {forbidden} are off")


if __name__ == "__main__":
    sys.exit(main())
