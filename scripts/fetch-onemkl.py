#!/usr/bin/env python3
"""Fetch the pinned oneMKL 2026.1.0 runtime and import library from PyPI and stage it.

Usage: python scripts/fetch-onemkl.py <dest>   (run with `python -I`)

Creates:
  <dest>/lib      the link-time library: mkl_rt.lib (Windows, from mkl-devel) or
                  libmkl_rt.so -> libmkl_rt.so.3 (Linux)
  <dest>/runtime  the redistributed runtime set that ships next to the executable
  <dest>/LICENSE-oneMKL.txt  the Intel Simplified Software License text from the wheel
  <dest>/onemkl-manifest.json  wheel and file SHA-256 values

Every wheel is verified against the SHA-256 pinned below before anything is extracted, so a
build gets exactly these bytes or fails. The runtime set is the minimum that oneMKL's single
dynamic library (mkl_rt) loads at run time with the LP64 interface and the sequential threading
layer, which the solvers select at start-up (fast_unsteady_linalg::mkl_sequential_layer): the
dispatcher, the LP64 interface library (Linux; it is built into mkl_rt on Windows), core,
sequential layer, the vector-math compatibility library, and the CPU-specific kernel and
vector-math libraries for every supported instruction set (MKL picks one at run time from the host CPU). Every file is under the Intel Simplified
Software License. The OpenMP, TBB and cluster libraries are not shipped.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

MKL_VERSION = "2026.1.0"

# (package, version, platform tag) -> wheel SHA-256, checked before extraction.
PINS = {
    ("mkl", "win_amd64"): "8194a8270d70622eff00eec84c793efc382b14848b98c3ace6bacdda42170a80",
    ("mkl-devel", "win_amd64"): "ead22e4683f121732ef9602de695496106ed01f452f1bea72bc8df71cc79a43c",
    ("mkl", "manylinux_2_28_x86_64"): "4d5a26449818a8aebd4b2aaf6b291831e691f9cf74b152df49b99cf48bbd5360",
}

KERNELS = ["def", "mc3", "avx2", "avx512", "avx10"]
WINDOWS_RUNTIME = (
    ["mkl_rt.3.dll", "mkl_core.3.dll", "mkl_sequential.3.dll", "mkl_vml_cmpt.3.dll"]
    + [f"mkl_{k}.3.dll" for k in KERNELS]
    + [f"mkl_vml_{k}.3.dll" for k in KERNELS]
)
LINUX_RUNTIME = (
    ["libmkl_rt.so.3", "libmkl_core.so.3", "libmkl_sequential.so.3", "libmkl_intel_lp64.so.3",
     "libmkl_vml_cmpt.so.3"]
    + [f"libmkl_{k}.so.3" for k in KERNELS]
    + [f"libmkl_vml_{k}.so.3" for k in KERNELS]
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(package: str, version: str, plat: str, into: Path) -> Path:
    subprocess.run(
        [sys.executable, "-m", "pip", "download", "--no-deps", "--only-binary", ":all:",
         "--platform", plat, "--python-version", "3.12", "--dest", str(into),
         f"{package}=={version}"],
        check=True,
    )
    stem = package.replace("-", "_")
    wheels = [w for w in into.glob(f"{stem}-{version}-*{plat}.whl")]
    if len(wheels) != 1:
        raise SystemExit(f"expected one {package} {version} {plat} wheel, found {wheels}")
    wheel = wheels[0]
    want = PINS[(package, plat)]
    got = sha256(wheel)
    if got != want:
        raise SystemExit(f"{wheel.name}: SHA-256 {got} does not match the pin {want}")
    return wheel


def extract(wheel: Path, names: list[str], dest: Path) -> dict[str, str]:
    found = {}
    with zipfile.ZipFile(wheel) as z:
        for info in z.infolist():
            base = info.filename.rsplit("/", 1)[-1]
            if base in names and "/data/" in info.filename:
                target = dest / base
                with z.open(info) as src, target.open("wb") as out:
                    shutil.copyfileobj(src, out)
                found[base] = sha256(target)
    return found


def license_text(wheel: Path) -> str:
    with zipfile.ZipFile(wheel) as z:
        for name in z.namelist():
            if name.endswith(".dist-info/LICENSE.txt"):
                raw = z.read(name)
                try:
                    return raw.decode("utf-8")
                except UnicodeDecodeError:
                    return raw.decode("cp1252")
    raise SystemExit(f"{wheel.name} has no LICENSE.txt")


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    dest = Path(sys.argv[1]).resolve()
    windows = os.name == "nt"
    plat = "win_amd64" if windows else "manylinux_2_28_x86_64"
    if platform.machine().lower() not in ("amd64", "x86_64"):
        raise SystemExit("oneMKL wheels are staged for x86-64 only")
    lib, runtime = dest / "lib", dest / "runtime"
    for d in (lib, runtime):
        d.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"onemkl": MKL_VERSION, "threading_layer": "sequential", "platform": plat,
                      "wheels": {}, "runtime": {}, "lib": {}}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        mkl = download("mkl", MKL_VERSION, plat, tmp_path)
        wheels = [mkl]
        names = WINDOWS_RUNTIME if windows else LINUX_RUNTIME
        manifest["runtime"].update(extract(mkl, names, runtime))
        if windows:
            devel = download("mkl-devel", MKL_VERSION, plat, tmp_path)
            wheels.append(devel)
            manifest["lib"].update(extract(devel, ["mkl_rt.lib"], lib))
        else:
            link = lib / "libmkl_rt.so"
            if link.exists() or link.is_symlink():
                link.unlink()
            shutil.copy2(runtime / "libmkl_rt.so.3", lib / "libmkl_rt.so.3")
            link.symlink_to("libmkl_rt.so.3")
            manifest["lib"]["libmkl_rt.so"] = "symlink to libmkl_rt.so.3"
        for w in wheels:
            manifest["wheels"][w.name] = sha256(w)
        (dest / "LICENSE-oneMKL.txt").write_text(license_text(mkl), encoding="utf-8")
    missing = sorted(set(names) - set(manifest["runtime"]))
    if missing:
        raise SystemExit(f"runtime files missing from the wheels: {missing}")
    (dest / "onemkl-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
