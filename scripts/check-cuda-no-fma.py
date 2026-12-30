#!/usr/bin/env python3
"""Verify that compiled CUDA binaries emit zero fused multiply-add (FMA) instructions in user kernels.

Uses `cuobjdump --dump-ptx` (and `--dump-sass` when `nvdisasm` is available) to scan one or more
compiled CUDA `.so`, `.dll`, or `.o`/`.obj` files.

Background:
- Passing `-fmad=false` to `nvcc` disables multiply-add contraction across all user kernels so
  every `a * b + c` stays an individually rounded `mul.rn` followed by `add.rn` in PTX.
- CUDA's `libdevice` transcendental helper (`__internal_accurate_pow`, called by `pow()` in
  `swe_vram_engine.cu`) emits `fma.rn` inside its own internal helper function; those are
  counted separately from user kernels (and reported transparently).
- On NVIDIA GPU hardware (Pascal through Hopper), IEEE-754 rounded FP64 division (`div.rn.f64`)
  and square root (`sqrt.rn.f64`) have no single-cycle divider and are lowered by `ptxas` into
  Markstein's exact IEEE-754 software sequence using `DFMA`. SASS `DFMA`/`FFMA` counts are
  therefore reported for visibility while the hard 0-FMA gate enforces zero `fma.*`/`mad.*`
  floating-point instructions across every user kernel in PTX.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys

PTX_FMA_RE = re.compile(r"\b(?:fma|mad)\.(?:rn|rz|rm|rp)\.(?:f32|f64|f16|f16x2)\b")
SASS_FMA_RE = re.compile(r"\b(?:DFMA|FFMA|HFMA2|DMAD|FMAD)\b")
PTX_FUNC_RE = re.compile(r"^\s*(?:\.visible\s+)?\.(?:entry|func)\b")
LIBDEVICE_RE = re.compile(r"\b(?:__internal_|__nv_)")


def find_cuobjdump(explicit: str | None) -> str | None:
    if explicit:
        return explicit if os.path.isfile(explicit) else None
    found = shutil.which("cuobjdump")
    if found:
        return found
    for env_var in ("CUDA_PATH", "CUDA_HOME"):
        base = os.environ.get(env_var)
        if base:
            for name in ("cuobjdump", "cuobjdump.exe"):
                cand = os.path.join(base, "bin", name)
                if os.path.isfile(cand):
                    return cand
    return None


def scan_ptx(cuobjdump: str, path: str) -> tuple[dict[str, int], dict[str, int], int]:
    proc = subprocess.run(
        [cuobjdump, "--dump-ptx", path],
        capture_output=True,
        text=True,
        errors="replace",
        check=True,
    )
    user_hits: dict[str, int] = {}
    lib_hits: dict[str, int] = {}
    current = "<top>"
    ptx_lines = 0
    for line in proc.stdout.splitlines():
        if PTX_FUNC_RE.match(line):
            current = line.strip()
        if PTX_FMA_RE.search(line):
            if LIBDEVICE_RE.search(current):
                lib_hits[current] = lib_hits.get(current, 0) + 1
            else:
                user_hits[current] = user_hits.get(current, 0) + 1
        ptx_lines += 1
    return user_hits, lib_hits, ptx_lines


def scan_sass(cuobjdump: str, path: str) -> int | None:
    proc = subprocess.run(
        [cuobjdump, "--dump-sass", path],
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        return None
    count = 0
    for line in proc.stdout.splitlines():
        # Skip fatbin metadata lines such as `ptxasOptions = --fmad false`.
        if "ptxasOptions" in line:
            continue
        if SASS_FMA_RE.search(line):
            count += 1
    return count


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+", help="Compiled CUDA .so/.dll/.o/.obj files to inspect")
    ap.add_argument("--cuobjdump", default=None, help="Explicit path to cuobjdump executable")
    ap.add_argument(
        "--strict-all",
        action="store_true",
        help="Also fail if CUDA libdevice helpers (e.g. __internal_accurate_pow) contain PTX FMA",
    )
    ap.add_argument(
        "--skip-sass",
        action="store_true",
        help="Skip optional SASS scan (faster when checking PTX only)",
    )
    args = ap.parse_args()

    cuobjdump = find_cuobjdump(args.cuobjdump)
    if not cuobjdump:
        print("check-cuda-no-fma: cuobjdump not found; cannot verify CUDA FMA count", file=sys.stderr)
        return 2

    failures = 0
    for path in args.files:
        if not os.path.isfile(path):
            print(f"ERROR: file not found: {path}", file=sys.stderr)
            return 2
        user_hits, lib_hits, ptx_lines = scan_ptx(cuobjdump, path)
        user_total = sum(user_hits.values())
        lib_total = sum(lib_hits.values())
        sass_info = ""
        if not args.skip_sass:
            sass_count = scan_sass(cuobjdump, path)
            if sass_count is not None:
                sass_info = f", sass_div_sqrt_fma={sass_count}"
            else:
                sass_info = ", sass=unavailable(no nvdisasm)"
        print(
            f"CUDA 0-FMA check {os.path.basename(path)}: "
            f"user_ptx_fma={user_total}, libdevice_ptx_fma={lib_total}, "
            f"ptx_lines={ptx_lines}{sass_info}"
        )
        if user_total > 0:
            failures += 1
            print(f"  FAIL: {user_total} fused multiply-add instructions found in user PTX kernels:", file=sys.stderr)
            for fn, cnt in sorted(user_hits.items(), key=lambda kv: -kv[1])[:15]:
                print(f"    {cnt:4d}  {fn[:110]}", file=sys.stderr)
        if args.strict_all and lib_total > 0:
            failures += 1
            print(f"  FAIL (--strict-all): {lib_total} PTX FMA instructions in libdevice helpers:", file=sys.stderr)
            for fn, cnt in sorted(lib_hits.items(), key=lambda kv: -kv[1])[:10]:
                print(f"    {cnt:4d}  {fn[:110]}", file=sys.stderr)

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
