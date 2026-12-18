#!/usr/bin/env python3
"""Fetch a pinned oneMKL runtime and import library from PyPI and stage it.

Usage: python scripts/fetch-onemkl.py <dest> [--version 2026.1.0|2021.3.0]   (run with `python -I`)

2026.1.0 (the default) is the runtime of the standard build. 2021.3.0 is the runtime HEC-RAS 6.6
ships; the HEC-RAS 6.6 build links it, because 6.6 SWE-ELM parity depends on that PARDISO build
(docs/rulesets.md).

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
vector-math libraries for every supported instruction set (MKL picks one at run time from the host CPU). On Linux it
also holds the GNU OpenMP threading layer, which a multi-threaded 2D MKL solve selects (it uses
the system's libgomp). Every file is under the Intel Simplified Software License. The OpenMP,
TBB and cluster libraries are not shipped.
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

DEFAULT_VERSION = "2026.1.0"


def runtime_set(soname: str, kernels: list[str], vml_kernels: list[str], windows: bool) -> list[str]:
    if windows:
        return ([f"mkl_rt.{soname}.dll", f"mkl_core.{soname}.dll",
                 f"mkl_sequential.{soname}.dll", f"mkl_vml_cmpt.{soname}.dll"]
                + [f"mkl_{k}.{soname}.dll" for k in kernels]
                + [f"mkl_vml_{k}.{soname}.dll" for k in vml_kernels])
    return ([f"libmkl_rt.so.{soname}", f"libmkl_core.so.{soname}",
             f"libmkl_sequential.so.{soname}", f"libmkl_intel_lp64.so.{soname}",
             f"libmkl_vml_cmpt.so.{soname}", f"libmkl_gnu_thread.so.{soname}"]
            + [f"libmkl_{k}.so.{soname}" for k in kernels]
            + [f"libmkl_vml_{k}.so.{soname}" for k in vml_kernels])


# Per release: shared-library suffix, Linux wheel platform tag, CPU kernel sets, and the wheel
# SHA-256 pins, checked before extraction.
RELEASES = {
    "2026.1.0": {
        "soname": "3",
        "linux_platform": "manylinux_2_28_x86_64",
        "kernels": ["def", "mc3", "avx2", "avx512", "avx10"],
        "vml_kernels": ["def", "mc3", "avx2", "avx512", "avx10"],
        "pins": {
            ("mkl", "win_amd64"): "8194a8270d70622eff00eec84c793efc382b14848b98c3ace6bacdda42170a80",
            ("mkl-devel", "win_amd64"): "ead22e4683f121732ef9602de695496106ed01f452f1bea72bc8df71cc79a43c",
            ("mkl", "manylinux_2_28_x86_64"): "4d5a26449818a8aebd4b2aaf6b291831e691f9cf74b152df49b99cf48bbd5360",
        },
    },
    "2021.3.0": {
        "soname": "1",
        "linux_platform": "manylinux1_x86_64",
        "kernels": ["def", "mc", "mc3", "avx", "avx2", "avx512"],
        "vml_kernels": ["def", "mc", "mc2", "mc3", "avx", "avx2", "avx512"],
        "pins": {
            ("mkl", "win_amd64"): "f6d45341ecd327e4638f98c11c537d6b45b293ba6d661120b40d02fe3eb6c1e6",
            ("mkl-devel", "win_amd64"): "990549c0a787c32a6fa2db078ae00d36b0a1b2e77e97ec294b85e6e0680a9f19",
            ("mkl", "manylinux1_x86_64"): "20c74e9bc659b67006a0e1339f0ee022afe43236c05156894bcef2cad8d4c8a9",
        },
    },
}

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(package: str, version: str, plat: str, into: Path) -> Path:
    python_version = "3.12" if version == "2026.1.0" else "3.9"
    subprocess.run(
        [sys.executable, "-m", "pip", "download", "--no-deps", "--only-binary", ":all:",
         "--platform", plat, "--python-version", python_version, "--dest", str(into),
         f"{package}=={version}"],
        check=True,
    )
    stem = package.replace("-", "_")
    wheels = [w for w in into.glob(f"{stem}-{version}-*{plat}.whl")]
    if len(wheels) != 1:
        raise SystemExit(f"expected one {package} {version} {plat} wheel, found {wheels}")
    wheel = wheels[0]
    want = RELEASES[version]["pins"][(package, plat)]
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
    args = sys.argv[1:]
    version = DEFAULT_VERSION
    if len(args) == 3 and args[1] == "--version":
        version = args[2]
        args = args[:1]
    if len(args) != 1 or version not in RELEASES:
        raise SystemExit(__doc__)
    release = RELEASES[version]
    soname = release["soname"]
    dest = Path(args[0]).resolve()
    windows = os.name == "nt"
    plat = "win_amd64" if windows else release["linux_platform"]
    if platform.machine().lower() not in ("amd64", "x86_64"):
        raise SystemExit("oneMKL wheels are staged for x86-64 only")
    lib, runtime = dest / "lib", dest / "runtime"
    for d in (lib, runtime):
        d.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"onemkl": version, "threading_layer": "sequential" if windows else "sequential, gnu", "platform": plat,
                      "wheels": {}, "runtime": {}, "lib": {}}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        mkl = download("mkl", version, plat, tmp_path)
        wheels = [mkl]
        names = runtime_set(soname, release["kernels"], release["vml_kernels"], windows)
        manifest["runtime"].update(extract(mkl, names, runtime))
        if windows:
            devel = download("mkl-devel", version, plat, tmp_path)
            wheels.append(devel)
            manifest["lib"].update(extract(devel, ["mkl_rt.lib"], lib))
        else:
            link = lib / "libmkl_rt.so"
            if link.exists() or link.is_symlink():
                link.unlink()
            shutil.copy2(runtime / f"libmkl_rt.so.{soname}", lib / f"libmkl_rt.so.{soname}")
            link.symlink_to(f"libmkl_rt.so.{soname}")
            manifest["lib"]["libmkl_rt.so"] = f"symlink to libmkl_rt.so.{soname}"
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
