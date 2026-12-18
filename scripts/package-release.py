#!/usr/bin/env python3
"""Assemble a release archive: the executable, the oneMKL runtime and the license texts.

Usage: python -I scripts/package-release.py <exe> <onemkl-dir> <out-dir> <archive-stem>

Writes <out-dir>/<archive-stem>.zip (Windows) or .tar.gz (Linux) and a matching .sha256 file.
The archive holds one top-level folder, <archive-stem>/, so the executable and the runtime
libraries it loads stay together.
"""
import hashlib
import json
import os
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path

DOCS = ["LICENSE", "THIRD_PARTY_NOTICES.md", "README.md", "CHANGELOG.md"]
MKL_DOCS = ["LICENSE-oneMKL.txt", "onemkl-manifest.json"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    exe, onemkl, out_dir, stem = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
    repo = Path(__file__).resolve().parent.parent
    stage = out_dir / stem
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    shutil.copy2(exe, stage / exe.name)
    for f in sorted((onemkl / "runtime").iterdir()):
        shutil.copy2(f, stage / f.name)
    for name in DOCS:
        shutil.copy2(repo / name, stage / name)
    for name in MKL_DOCS:
        shutil.copy2(onemkl / name, stage / name)
    files = {p.name: sha256(p) for p in sorted(stage.iterdir())}
    (stage / "MANIFEST.json").write_text(json.dumps({"files": files}, indent=2), encoding="utf-8")

    if os.name == "nt":
        archive = out_dir / f"{stem}.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            for p in sorted(stage.iterdir()):
                z.write(p, f"{stem}/{p.name}")
    else:
        archive = out_dir / f"{stem}.tar.gz"
        with tarfile.open(archive, "w:gz", compresslevel=9) as t:
            for p in sorted(stage.iterdir()):
                t.add(p, f"{stem}/{p.name}")
    digest = sha256(archive)
    (out_dir / f"{archive.name}.sha256").write_text(f"{digest}  {archive.name}\n", encoding="utf-8")
    print(json.dumps({"archive": str(archive), "sha256": digest,
                      "bytes": archive.stat().st_size, "files": len(files) + 1}, indent=2))


if __name__ == "__main__":
    main()
