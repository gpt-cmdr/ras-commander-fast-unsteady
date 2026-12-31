"""Tests for benchmarks/reproduce_corpus.py and benchmarks/corpus_manifest.json."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pytest

BENCH_DIR = Path(__file__).resolve().parents[1]
SCRIPT = BENCH_DIR / "reproduce_corpus.py"
MANIFEST = BENCH_DIR / "corpus_manifest.json"


def load():
    spec = importlib.util.spec_from_file_location("fu_reproduce_corpus_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_manifest_integrity_and_zero_direct_ras_exe():
    mod = load()
    m = mod.load_manifest(MANIFEST)
    plans = mod.all_manifest_plans(m)
    assert len(plans) >= 18
    hex64 = re.compile(r"^[0-9a-f]{64}$")
    for p in plans:
        assert hex64.fullmatch(p["sha256"]), f"Invalid SHA-256 on {p['case']}"
    # Ensure neither script invokes Ras.exe / RasUnsteady.exe directly
    for py in (BENCH_DIR / "reproduce_corpus.py", BENCH_DIR / "bench_public.py"):
        src = py.read_text(encoding="utf-8")
        assert "subprocess.run([\"Ras.exe" not in src
        assert "RasUnsteady.exe" not in src.replace("Never invokes Ras.exe, RasUnsteady.exe, or ras.exe directly", "")


def _write_synthetic_guad_submodel(path: Path, area_name: str, n_real: int, n_ghost: int,
                                   bc_names: list[str], grid_kind: str) -> None:
    """Create a minimal structurally valid HEC-RAS 7.0.2 HDF5 sub-model for merge testing."""
    n_tot = n_real + n_ghost
    n_faces = n_real + 2
    n_fp = n_real + 3
    with h5py.File(path, "w") as h:
        h.attrs["File Version"] = np.bytes_("HEC-RAS 7.0.2 October 2026")
        pi = h.create_group("Plan Data/Plan Information")
        pi.attrs.create("Simulation Start Time", np.bytes_("01Jan2020 00:00:00".ljust(32)), dtype="S32")
        pi.attrs.create("Simulation End Time", np.bytes_("01Jan2020 01:00:00".ljust(32)), dtype="S32")
        pi.attrs.create("Time Window", np.bytes_("01Jan2020 00:00:00 to 01Jan2020 01:00:00".ljust(64)), dtype="S64")
        pi.attrs.create("Base Output Interval", np.bytes_("10MIN".ljust(16)), dtype="S16")
        h.create_group("Plan Data/Plan Parameters")

        fag = h.create_group("Geometry/2D Flow Areas")
        attr_dt = np.dtype([("Name", "S16"), ("Cell Count", "i4")])
        fag.create_dataset("Attributes", data=np.array([(area_name.encode(), n_real)], dtype=attr_dt))
        ag = fag.create_group(area_name)
        ag.create_dataset("Cells Center Coordinate", data=np.zeros((n_tot, 2), dtype="f8"))
        ag.create_dataset("Cells Center Manning's n", data=np.full(n_tot, 0.05, dtype="f4"))
        ag.create_dataset("Cells Minimum Elevation", data=np.full(n_tot, 100.0, dtype="f4"))
        ag.create_dataset("Cells Surface Area", data=np.full(n_tot, 40000.0, dtype="f4"))
        ag.create_dataset("Cells FacePoint Indexes", data=np.full((n_tot, 8), 0, dtype="i4"))
        ag.create_dataset("Cells Face and Orientation Info",
                          data=np.column_stack([np.arange(n_tot, dtype="i4"), np.ones(n_tot, dtype="i4")]))
        ag.create_dataset("Cells Face and Orientation Values", data=np.zeros((n_tot, 2), dtype="i4"))
        ag.create_dataset("Cells Volume Elevation Info",
                          data=np.column_stack([np.arange(n_tot, dtype="i4"), np.ones(n_tot, dtype="i4")]))
        ag.create_dataset("Cells Volume Elevation Values", data=np.zeros((n_tot, 2), dtype="f4"))
        ag.create_dataset("FacePoints Cell Info", data=np.column_stack([np.arange(n_fp, dtype="i4"), np.ones(n_fp, dtype="i4")]))
        ag.create_dataset("FacePoints Cell Index Values", data=np.zeros(n_fp, dtype="i4"))
        ag.create_dataset("FacePoints Coordinate", data=np.zeros((n_fp, 2), dtype="f8"))
        ag.create_dataset("FacePoints Face and Orientation Info",
                          data=np.column_stack([np.arange(n_fp, dtype="i4"), np.ones(n_fp, dtype="i4")]))
        ag.create_dataset("FacePoints Face and Orientation Values", data=np.zeros((n_fp, 2), dtype="i4"))
        ag.create_dataset("FacePoints Is Perimeter", data=np.zeros(n_fp, dtype="i1"))
        ag.create_dataset("Faces Area Elevation Info",
                          data=np.column_stack([np.arange(n_faces, dtype="i4"), np.ones(n_faces, dtype="i4")]))
        ag.create_dataset("Faces Area Elevation Values", data=np.zeros((n_faces, 4), dtype="f4"))
        ag.create_dataset("Faces Cell Indexes", data=np.zeros((n_faces, 2), dtype="i4"))
        ag.create_dataset("Faces FacePoint Indexes", data=np.zeros((n_faces, 2), dtype="i4"))
        ag.create_dataset("Faces Low Elevation Centroid", data=np.zeros(n_faces, dtype="f4"))
        ag.create_dataset("Faces Minimum Elevation", data=np.full(n_faces, 100.0, dtype="f4"))
        ag.create_dataset("Faces NormalUnitVector and Length", data=np.ones((n_faces, 3), dtype="f8"))
        ag.create_dataset("Faces Perimeter Info", data=np.zeros((n_faces, 2), dtype="i4"))
        ag.create_dataset("Faces Perimeter Values", data=np.zeros((0, 2), dtype="f8"))

        inf = ag.create_group("Infiltration")
        inf.create_dataset("Abstraction Ratio", data=np.full(n_tot, 0.2, dtype="f4"))
        inf.create_dataset("Cell Center Classifications", data=np.ones(n_tot, dtype="i4"))
        inf.create_dataset("Curve Number", data=np.full(n_tot, 75.0, dtype="f4"))
        inf.create_dataset("Face Center Classifications", data=np.ones(n_faces, dtype="i4"))
        inf.create_dataset("Minimum Infiltration Rate", data=np.zeros(n_tot, dtype="f4"))

        # Precip mapping
        pr = h.create_group("Event Conditions/Meteorology/Precipitation")
        n_pix = (174 * 128) if grid_kind == "midg" else (204 * 75)
        pr.create_dataset("Values", data=np.full((4, n_pix), 0.1, dtype="f4"))
        pm = pr.create_group(f"2D Flow Areas/{area_name}")
        pm.create_dataset("Cell Info", data=np.column_stack([np.arange(n_tot, dtype="i4"), np.ones(n_tot, dtype="i4")]))
        pm.create_dataset("Cell Indexes", data=np.zeros(n_tot, dtype="i4"))
        pm.create_dataset("Cell Weights", data=np.ones(n_tot, dtype="f4"))
        pm.create_dataset("Face Info", data=np.column_stack([np.arange(n_faces, dtype="i4"), np.ones(n_faces, dtype="i4")]))
        pm.create_dataset("Face Indexes", data=np.zeros(n_faces, dtype="i4"))
        pm.create_dataset("Face Weights", data=np.ones(n_faces, dtype="f4"))

        # Boundary condition lines + Normal Depth datasets
        bcl = h.create_group("Geometry/Boundary Condition Lines")
        bcl_dt = np.dtype([("Name", "S32"), ("SA-2D", "S16"), ("Type", "S16"), ("Length", "f4")])
        ext_dt = np.dtype([("BC Line ID", "i4"), ("Face Index", "i4"), ("FP Start Index", "i4"), ("FP End Index", "i4")])
        bcl.create_dataset("Attributes", data=np.array([(n.encode(), area_name.encode(), b"External", 100.0) for n in bc_names], dtype=bcl_dt))
        bcl.create_dataset("External Faces", data=np.array([(i, i, 0, 1) for i in range(len(bc_names))], dtype=ext_dt))
        bcl.create_dataset("Polyline Info", data=np.array([[i, 1, 2 * i, 2] for i in range(len(bc_names))], dtype="i4"))
        bcl.create_dataset("Polyline Parts", data=np.array([[2 * i, 2] for i in range(len(bc_names))], dtype="i4"))
        bcl.create_dataset("Polyline Points", data=np.zeros((2 * len(bc_names), 2), dtype="f8"))

        nd_grp = h.create_group("Event Conditions/Unsteady/Boundary Conditions/Normal Depths")
        for i, bn in enumerate(bc_names):
            ds = nd_grp.create_dataset(f"2D: {area_name} BCLine: {bn}", data=np.array([0.002], dtype="f4"))
            ds.attrs["2D Flow Area"] = np.bytes_(area_name.encode())
            ds.attrs["BC Line"] = np.bytes_(bn.encode())
            ds.attrs["Face Indexes"] = np.array([i], dtype="i4")
            ds.attrs["Face Point Indexes"] = np.array([0, 1], dtype="i4")
            ds.attrs["Node Index"] = np.int32(1)


def test_guadalupe_merge_node_index_default_and_legacy_opt_in(tmp_path):
    mod = load()
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    u1 = src_dir / "UPGU1.p01.tmp.hdf"
    m2 = src_dir / "MIDG02.p01.tmp.hdf"
    _write_synthetic_guad_submodel(u1, "Perimeter 1", n_real=5, n_ghost=1, bc_names=["OutA", "OutB"], grid_kind="upgu")
    _write_synthetic_guad_submodel(m2, "Perimeter 1", n_real=7, n_ghost=2, bc_names=["OutC"], grid_kind="midg")

    tpl = tmp_path / "tpl"
    tpl.mkdir()
    (tpl / "MIDG02.p01.tmp.hdf").write_bytes(m2.read_bytes())
    (tpl / "MIDG02.b01").write_text("HEC-RAS 7.0.2\r\n  End Date/Time         = 01Jan2020 0100\r\n", encoding="latin-1")
    (tpl / "MIDG02.x01").write_text("X01", encoding="latin-1")

    # Default: Node Index MUST be 1 for ALL 3 Normal Depth boundary lines!
    out_fixed = tmp_path / "merged_fixed"
    meta_fixed = mod.build_guadalupe_merged(
        {"UPGU1": ("upgu", u1), "MIDG02": ("midg", m2)},
        template_dir=tpl, out_dir=out_fixed, name="guad-test",
    )
    assert meta_fixed["n_cells"] == 12
    assert meta_fixed["n_normal_depth_bcs"] == 3
    assert meta_fixed["node_index_mode"] == "fixed_node_index_1"
    with h5py.File(out_fixed / "guad_test.p01.tmp.hdf", "r") as h:
        nd = h["Event Conditions/Unsteady/Boundary Conditions/Normal Depths"]
        node_indices = [int(nd[k].attrs["Node Index"]) for k in sorted(nd.keys())]
        assert node_indices == [1, 1, 1], f"Expected all Node Index == 1, got {node_indices}"

    # Opt-in legacy bug: Node Index == 1, 2, 3
    out_legacy = tmp_path / "merged_legacy"
    meta_legacy = mod.build_guadalupe_merged(
        {"UPGU1": ("upgu", u1), "MIDG02": ("midg", m2)},
        template_dir=tpl, out_dir=out_legacy, name="guad-test", legacy_node_index_bug=True,
    )
    assert meta_legacy["node_index_mode"] == "legacy_node_index_1_to_n"
    with h5py.File(out_legacy / "guad_test.p01.tmp.hdf", "r") as h:
        nd = h["Event Conditions/Unsteady/Boundary Conditions/Normal Depths"]
        node_indices = sorted(int(nd[k].attrs["Node Index"]) for k in nd.keys())
        assert node_indices == [1, 2, 3]


def test_deterministic_campaigns_and_atlas14_totals(tmp_path):
    mod = load()
    # 100-yr 24-hr NOAA PFDS intensity = 0.502 in/hr * 24 hr = 12.048 in
    hy = mod.alternating_block_hyetograph(ari_idx=6, dur_min=1440)
    assert np.isclose(hy.sum(), 12.048, atol=1e-6)
    assert len(hy) == 240

    # warmup32 deterministic across two independent runs
    d1, d2 = tmp_path / "c1", tmp_path / "c2"
    c1 = mod.generate_campaigns(None, d1, suites=("warmup32",))
    c2 = mod.generate_campaigns(None, d2, suites=("warmup32",))
    assert c1["suites"]["warmup32"]["count"] == 32
    assert [e["peak_cfs"] for e in c1["suites"]["warmup32"]["entries"]] == [
        e["peak_cfs"] for e in c2["suites"]["warmup32"]["entries"]
    ]
    assert [e["delta_sha256"] for e in c1["suites"]["warmup32"]["entries"]] == [
        e["delta_sha256"] for e in c2["suites"]["warmup32"]["entries"]
    ]


def test_fetch_cummins_checksum_and_zipslip(tmp_path):
    mod = load()
    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("Cummins2D.p01.tmp.hdf", b"fake-hdf")
    good_sha = hashlib.sha256(good_zip.read_bytes()).hexdigest()

    res = mod.fetch_cummins(tmp_path / "out_ok", local_archive=good_zip, expected_sha256=good_sha)
    assert res["archive_sha256"] == good_sha
    assert (tmp_path / "out_ok" / "Cummins2D" / "Cummins2D.p01.tmp.hdf").is_file()

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        mod.fetch_cummins(tmp_path / "out_bad_sha", local_archive=good_zip, expected_sha256="0" * 64)

    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.txt", b"nope")
    with pytest.raises(ValueError, match="Unsafe zip member"):
        mod.fetch_cummins(tmp_path / "out_evil", local_archive=evil_zip)


def test_verify_corpus_match_and_mismatch(tmp_path):
    mod = load()
    corpus = tmp_path / "c"
    corpus.mkdir()
    (corpus / "Chippewa_2D.p02.tmp.hdf").write_bytes(b"wrong-content")
    assert mod.main(["verify", "--corpus-dir", str(corpus), "--tier", "quick"]) == 3
