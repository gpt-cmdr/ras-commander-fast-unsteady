#!/usr/bin/env python3
"""Fail if faer resolves with forbidden features in the shipped configuration.

Usage: python -I scripts/check-faer-features.py [--allow-rayon]

`nightly`, `std`, and `rayon` must stay off on `faer-fast` (and `private-gemm-x86` must stay
absent from `Cargo.lock`) so neither `pulp`, `gemm`, `nano-gemm`, nor `private-gemm-x86` emits
FMA instructions into the shipped `release` binary. Multi-threaded supernodal factorization runs
through `rayon` + `spindle` directly with our pure-Rust 0-FMA SSE2/AVX2/AVX-512F kernels in
`crates/fast-unsteady-linalg/src/faer_0fma.rs`. `--allow-rayon` is kept for older callers.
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
                    help="accepted for older callers; `faer-fast` stays 0-FMA without `std`/`rayon`")
    ap.parse_args()
    features = "release"
    forbidden = ("nightly", "std", "rayon")
    bad = []
    for target in TARGETS:
        out = tree(target, features)
        enabled = sorted(set(re.findall(r'faer-fast feature "([^"]+)"', out)))
        print(f"{target} ({features}): faer features {enabled}")
        # An empty list means the tree output did not parse (or faer is absent): fail, not pass.
        if not enabled:
            bad.append(f"{target}: no faer-fast features found in `cargo tree` output")
        bad += [f"{target}: {f}" for f in enabled if f in forbidden]
        if "sparse-linalg" not in enabled:
            bad.append(f"{target}: `sparse-linalg` is not enabled by {features}")
    lock = open("Cargo.lock", encoding="utf-8").read()
    gemm = re.search(r'name = "private-gemm-x86"\nversion = "([^"]+)"', lock)
    print(f"private-gemm-x86 {gemm.group(1) if gemm else 'absent'}")
    if gemm:
        bad.append(f"private-gemm-x86 {gemm.group(1)} must be absent (0-FMA release build)")
    if bad:
        raise SystemExit("forbidden faer configuration: " + "; ".join(bad))
    print(f"faer ({features}): forbidden features {forbidden} are off and private-gemm-x86 is absent")


if __name__ == "__main__":
    sys.exit(main())
