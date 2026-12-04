#!/usr/bin/env python3
"""Run executables from a folder that holds only them and the staged oneMKL runtime.

Usage: python -I scripts/bundle-smoke.py <runtime-dir> <cli-exe> [<test-exe> ...]

Copies the runtime files and the executables into a fresh temporary folder and runs each one
with a clean environment: on Windows PATH is only the system folders; on Linux PATH is only
/usr/bin:/bin and LD_LIBRARY_PATH is unset (the binaries find oneMKL through their $ORIGIN
rpath). The CLI must start and print its usage, including '--solver mkl|faer'. Every test
executable must pass; the oneMKL tests in it call PARDISO, the vector-math functions and the
layer selection, so a library missing from the bundle fails here.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    # Strip each argument: paths read from a CRLF file in Git Bash keep a trailing carriage return.
    args = [a.strip() for a in sys.argv[1:] if a.strip()]
    runtime, cli, tests = Path(args[0]), Path(args[1]), [Path(p) for p in args[2:]]
    windows = os.name == "nt"
    with tempfile.TemporaryDirectory(prefix="fu-bundle-") as tmp:
        folder = Path(tmp)
        for f in runtime.iterdir():
            shutil.copy2(f, folder / f.name)
        exes = []
        for exe in [cli, *tests]:
            target = folder / exe.name
            shutil.copy2(exe, target)
            exes.append(target)
        if windows:
            root = os.environ.get("SystemRoot", r"C:\Windows")
            env = {"PATH": f"{root}\\System32;{root}", "SystemRoot": root,
                   "TEMP": tmp, "TMP": tmp}
        else:
            env = {"PATH": "/usr/bin:/bin", "HOME": tmp, "TMPDIR": tmp}
        failures = 0
        out = subprocess.run([str(exes[0])], env=env, cwd=folder, capture_output=True, text=True)
        usage = out.stdout + out.stderr
        ok = "--solver mkl|faer" in usage
        print(f"cli start: exit {out.returncode}, usage {'ok' if ok else 'MISSING'}")
        if not ok:
            print(usage[-2000:])
            failures += 1
        for exe in exes[1:]:
            out = subprocess.run([str(exe), "--test-threads=1"], env=env, cwd=folder,
                                 capture_output=True, text=True)
            summary = [l for l in out.stdout.splitlines() if l.startswith("test result")]
            print(f"{exe.name}: exit {out.returncode} {' '.join(summary)}")
            if out.returncode:
                print((out.stdout + out.stderr)[-3000:])
                failures += 1
        if failures:
            raise SystemExit(f"{failures} bundle smoke check(s) failed")
        print("bundle smoke: all checks passed")


if __name__ == "__main__":
    main()
