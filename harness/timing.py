"""Rust vs native wall time for the same plan, host and core count.

Native: `Results/Summary/Compute Processes` row "Unsteady Flow Computations" (RasUnsteady.exe
process wall time in ms, recorded by Ras.exe) of every native run folder given, plus the
"Computation Speed" line of the compute messages as a cross-check.

Rust: (a) end-to-end `fast-unsteady solve` process wall time (read bundle, solve, write the
results HDF), repeated; (b) engine-only time from `fast-unsteady time` (model loaded once,
engine run N times).

Usage:
    python harness/timing.py --exe target/release/fast-unsteady.exe --bundle X.p04.tmp.hdf \\
        [--oracle NATIVE.p04.hdf] --native RUN_DIR [RUN_DIR ...] --label JH_p04 --out-dir DIR \\
        [--repeat 20] [--solve-repeat 10]

Writes timing.json and timing.md. Requires h5py. Both commands run with --require-intel-libm,
so set FAST_UNSTEADY_INTEL_LIBM to the libmmd.dll in HEC-RAS 7.0.2's x64 folder (docs/libm.md).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import h5py


def run_checked(cmd: list[str]) -> str:
    """Run a command; on failure, exit with its code and show its stderr (a refusal reason)."""
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise SystemExit(
            f"{' '.join(cmd)} exited with {proc.returncode}\n{proc.stderr.strip()}"
        )
    return proc.stdout


def native_times(run_dir: Path) -> dict:
    hdfs = [p for p in run_dir.glob("*.p??.hdf")]
    out = {"run_dir": str(run_dir)}
    for h in hdfs:
        with h5py.File(h, "r") as f:
            if "Results/Summary/Compute Processes" not in f:
                continue
            for row in f["Results/Summary/Compute Processes"][()]:
                if row["Process"].decode().strip() == "Unsteady Flow Computations":
                    out["hdf"] = str(h)
                    out["rasunsteady_ms"] = int(row["Compute Time (ms)"])
            msg = f["Results/Summary/Compute Messages (text)"][()][0].decode("latin-1")
            for line in msg.splitlines():
                if line.startswith("Unsteady Flow Computations") and line.rstrip().endswith("x"):
                    out["speed_line"] = line.strip()
            cores = f["Results/Unsteady/Summary"].attrs.get("Maximum number of cores")
            out["cores"] = int(cores) if cores is not None else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--oracle", help="native plan HDF for --ic-oracle; default: computed IC")
    ap.add_argument("--native", nargs="+", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--solve-repeat", type=int, default=10)
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    native = [native_times(Path(d)) for d in a.native]
    nat_ms = [n["rasunsteady_ms"] for n in native if "rasunsteady_ms" in n]

    ic = ["--ic-oracle", a.oracle] if a.oracle else []
    eng = json.loads(run_checked([a.exe, "time", a.bundle, *ic, "--require-intel-libm",
                                  "--repeat", str(a.repeat)]))

    bundle = Path(a.bundle)
    stem = bundle.name[: -len(".tmp.hdf")]
    solve_s = []
    with tempfile.TemporaryDirectory(dir=out_dir) as td:
        for k in range(a.solve_repeat):
            dst = Path(td) / f"{stem}.{k}.hdf"
            t0 = time.perf_counter()
            run_checked([a.exe, "solve", a.bundle, "--out", str(dst), *ic, "--require-intel-libm"])
            solve_s.append(time.perf_counter() - t0)
            dst.unlink()
    rec = {
        "schema": "fast-unsteady-timing/v1",
        "label": a.label,
        "host": platform.node(),
        "cpu": platform.processor(),
        "native": native,
        "native_rasunsteady_ms_median": statistics.median(nat_ms) if nat_ms else None,
        "rust_engine": eng,
        "rust_solve_process_s": solve_s,
        "rust_solve_process_s_median": statistics.median(solve_s),
        "speedup_process": (statistics.median(nat_ms) / 1000.0 / statistics.median(solve_s))
        if nat_ms else None,
        "speedup_engine": (statistics.median(nat_ms) / 1000.0 / eng["run_s_median"]) if nat_ms else None,
        "cores": {"native": sorted({n.get("cores") for n in native}), "rust": 1},
    }
    (out_dir / "timing.json").write_text(json.dumps(rec, indent=1))
    md = [
        f"# Timing: {a.label}",
        "",
        f"Host {rec['host']} ({rec['cpu']}); native and Rust both single-core.",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| Native RasUnsteady.exe wall (ms), median of {len(nat_ms)} runs | {rec['native_rasunsteady_ms_median']} |",
        f"| Rust `solve` process wall (ms), median of {len(solve_s)} | {1000 * rec['rust_solve_process_s_median']:.1f} |",
        f"| Rust engine only (ms), median of {eng['repeat']} | {1000 * eng['run_s_median']:.3f} |",
        f"| Rust engine per linear solve (us) | {eng['us_per_solve_median']:.2f} |",
        f"| Speed-up, process vs process | {rec['speedup_process']:.1f}x |" if rec["speedup_process"] else "",
        f"| Speed-up, native process vs Rust engine | {rec['speedup_engine']:.0f}x |" if rec["speedup_engine"] else "",
    ]
    (out_dir / "timing.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
