#!/usr/bin/env python3
"""Deterministic benchmark corpus download, rebuild, and SHA-256 verification tool
for ras-commander-fast-unsteady (v0.7.0 / preprint gpt-cmdr/floodproofs#55).

Core reproducibility policy:
  * Bucket A (public third-party models & scripted derivatives): downloaded directly from
    official USACE, USGS ScienceBase, or FEMA Region 6 eBFE origins and rebuilt deterministically.
    Never re-uploaded to a third-party DOI.
  * Bucket B (Cummins2D, 1.51M cells): in-house greenfield 2D model built from 100% public
    federal/state datasets (see ras-commander/examples/240_greenfield_2d_model_builder.ipynb).
    Fetched from Zenodo DOI as a single canonical pre-solve base bundle and verified by SHA-256.

Never invokes Ras.exe, RasUnsteady.exe, or ras.exe directly; all native HEC-RAS operations use
ras-commander / ras_commander.ras8 APIs.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

SCRIPT = Path(__file__).resolve()
MANIFEST_PATH = SCRIPT.parent / "corpus_manifest.json"

# Union 30-arcsec precipitation grid for Guadalupe 5.37M (exact integer pixel alignment)
GUAD_U_COLS, GUAD_U_ROWS = 335, 167  # 55,945 pixels
GUAD_U_LEFT, GUAD_U_TOP = -99.79166412353516, 30.341665267944336
GUAD_MIDG_COLS, GUAD_MIDG_ROWS, GUAD_MIDG_ROFF, GUAD_MIDG_COFF = 174, 128, 39, 161
GUAD_UPGU_COLS, GUAD_UPGU_ROWS, GUAD_UPGU_ROFF, GUAD_UPGU_COFF = 204, 75, 0, 0
GUAD_DEFAULT_ORDER = [
    "UPGU1", "UPGU2", "UPGU3", "UPGU4",
    "MIDG01", "MIDG02", "MIDG03", "MIDG04", "MIDG05", "MIDG06",
]

# Deterministic 323-storm campaign constants (MIDG02 291 storms + Kalamazoo 32 warm-up forks)
CAMPAIGN_SEED = 20261226
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
CAMPAIGN_START = dt.datetime(2020, 1, 1, 0, 0)
CAMPAIGN_DT_MIN = 6
MIDG02_RASTER = {
    "left": -98.44999694824219,
    "top": 30.016664505004883,
    "cell": 0.008333359641590338,
    "cols": 174,
    "rows": 128,
}

# NOAA Atlas 14 Vol 11 v2 (Texas), PDS intensity (in/hr) at lat=29.310, lon=-97.663
# Source: https://hdsc.nws.noaa.gov/cgi-bin/hdsc/new/fe_text.csv?lat=29.310&lon=-97.663&data=intensity&units=english&series=pds
ATLAS14_ARI = [1, 2, 5, 10, 25, 50, 100]
ATLAS14_DUR_MIN = [5, 10, 15, 30, 60, 120, 180, 360, 720, 1440, 2880, 4320, 5760]
ATLAS14_DUR_LBL = ["5m", "10m", "15m", "30m", "1h", "2h", "3h", "6h", "12h", "24h", "48h", "72h", "96h"]
ATLAS14_INT = {
    5: [5.40, 6.34, 7.87, 9.14, 10.9, 12.2, 13.5],
    10: [4.29, 5.04, 6.28, 7.29, 8.68, 9.76, 10.8],
    15: [3.62, 4.24, 5.26, 6.09, 7.22, 8.08, 8.94],
    30: [2.57, 3.00, 3.70, 4.28, 5.06, 5.63, 6.21],
    60: [1.67, 1.96, 2.43, 2.82, 3.36, 3.76, 4.17],
    120: [0.993, 1.19, 1.51, 1.79, 2.17, 2.47, 2.80],
    180: [0.717, 0.878, 1.12, 1.34, 1.66, 1.91, 2.19],
    360: [0.409, 0.513, 0.668, 0.809, 1.02, 1.20, 1.39],
    720: [0.229, 0.292, 0.384, 0.470, 0.601, 0.712, 0.840],
    1440: [0.129, 0.167, 0.221, 0.273, 0.352, 0.422, 0.502],
    2880: [0.073, 0.096, 0.128, 0.159, 0.206, 0.249, 0.297],
    4320: [0.053, 0.069, 0.093, 0.115, 0.149, 0.180, 0.214],
    5760: [0.042, 0.055, 0.073, 0.091, 0.118, 0.141, 0.167],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: Path = MANIFEST_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def all_manifest_plans(manifest: dict, tier: str | None = None) -> list[dict]:
    rows = []
    for bucket, key in (("A", "bucket_a_models"), ("B", "bucket_b_models")):
        for m in manifest.get(key, []):
            if tier and tier != "all" and m.get("tier") != tier:
                continue
            for p in m.get("plans", []):
                rows.append({
                    "bucket": bucket,
                    "model_id": m["id"],
                    "model_name": m["name"],
                    "tier": m.get("tier"),
                    "cells": m.get("cells"),
                    "case": p["case"],
                    "plan_file": p["plan_file"],
                    "physics": p["physics"],
                    "sha256": p["sha256"],
                })
    return rows


# --------------------------------------------------------------------------- verify / list


def verify_corpus(corpus_dir: Path, manifest: dict, tier: str | None = None) -> dict:
    """Walk corpus_dir and match discovered .tmp.hdf / .r2r.h5 files against manifest SHA-256."""
    expected = all_manifest_plans(manifest, tier=tier)
    by_name: dict[str, list[Path]] = {}
    if corpus_dir.is_dir():
        for p in sorted(corpus_dir.rglob("*")):
            if p.is_file() and (p.name.endswith(".tmp.hdf") or p.name.endswith(".r2r.h5")):
                by_name.setdefault(p.name, []).append(p)

    results = []
    matched = mismatched = missing = 0
    for row in expected:
        candidates = by_name.get(row["plan_file"], [])
        if not candidates:
            missing += 1
            results.append({**row, "status": "missing", "found_path": None, "actual_sha256": None})
            continue
        digests = [(c, sha256_file(c)) for c in candidates]
        hit = next(((c, d) for c, d in digests if d == row["sha256"]), None)
        if hit is not None:
            matched += 1
            results.append({
                **row,
                "status": "match",
                "found_path": str(hit[0].relative_to(corpus_dir)),
                "actual_sha256": hit[1],
            })
        else:
            mismatched += 1
            results.append({
                **row,
                "status": "mismatch",
                "found_path": str(digests[0][0].relative_to(corpus_dir)),
                "actual_sha256": digests[0][1],
            })
    return {
        "corpus_dir": str(corpus_dir),
        "tier": tier or "all",
        "counts": {"match": matched, "mismatch": mismatched, "missing": missing, "total": len(expected)},
        "entries": results,
    }


# --------------------------------------------------------------------------- Guadalupe 5.37M merge


def _put_fixed_str_attr(attrs, key: str, value: str) -> None:
    aid = attrs.get_id(key)
    atype = aid.get_type()
    size = atype.get_size()
    if len(value.encode("utf-8")) > size:
        raise ValueError(f"Attribute {key!r} value {value!r} exceeds fixed HDF5 string size {size}")
    import numpy as np
    arr = np.array(value.encode("utf-8").ljust(size, b"\0"), dtype=f"S{size}").reshape(aid.shape)
    aid.write(arr, mtype=atype)


def remap_guadalupe_precip_idx(idx_arr, grid_kind: str):
    """Remap 1D row-major pixel index from MIDG (174x128) or UPGU (204x75) onto union (335x167)."""
    import numpy as np
    arr = idx_arr.astype(np.int64)
    if grid_kind == "upgu":
        r = arr // GUAD_UPGU_COLS
        c = arr % GUAD_UPGU_COLS
        out = (r + GUAD_UPGU_ROFF) * GUAD_U_COLS + (c + GUAD_UPGU_COFF)
    elif grid_kind == "midg":
        r = arr // GUAD_MIDG_COLS
        c = arr % GUAD_MIDG_COLS
        out = (r + GUAD_MIDG_ROFF) * GUAD_U_COLS + (c + GUAD_MIDG_COFF)
    else:
        raise ValueError(f"Unknown Guadalupe grid_kind: {grid_kind!r}")
    return np.where(idx_arr >= 0, out, idx_arr).astype(idx_arr.dtype)


def build_guadalupe_merged(
    sources: dict[str, tuple[str, Path]],
    template_dir: Path,
    out_dir: Path,
    name: str = "huc8-guad-10model",
    minutes: int = 20,
    legacy_node_index_bug: bool = False,
    precip_union_mode: str = "auto",
) -> dict:
    """Merge Guadalupe HUC8 12100201 (UPGU1-4) + 12100202 (MIDG01-06) into one 7.0.2 HDF5 fixture.

    IMPORTANT — Node Index fix:
      By default (``legacy_node_index_bug=False``), every Normal Depth boundary dataset receives
      ``Node Index = int32(1)`` (the 1-based row index of the single 2D Flow Area in
      ``Geometry/GeomPreprocess/Node Info/Node Attributes``), keeping all 152 outflow lines active
      in HEC-RAS 7.0.2. Passing ``legacy_node_index_bug=True`` writes ``Node Index = nid + 1``
      (1..152) ONLY to reproduce the legacy v0.6.0 fixture hash (``e7c2d1b9...``).
    """
    import h5py
    import numpy as np

    t0_wall = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = name.replace("-", "_")
    out_hdf = out_dir / f"{stem}.p01.tmp.hdf"

    # Locate template bundle files (.p01.tmp.hdf, .b01, .x01)
    tpl_hdf = next(template_dir.glob("*.p*.tmp.hdf"))
    tpl_b = next(template_dir.glob("*.b[0-9][0-9]"))
    tpl_x = next(template_dir.glob("*.x[0-9][0-9]"))
    shutil.copyfile(tpl_hdf, out_hdf)
    shutil.copyfile(tpl_b, out_dir / f"{stem}.b01")
    shutil.copyfile(tpl_x, out_dir / f"{stem}.x01")

    counts = []
    for mk, (gkind, p) in sources.items():
        p = Path(p)
        with h5py.File(p, "r") as hs:
            fag = hs["Geometry/2D Flow Areas"]
            aname = next(k for k in fag.keys() if isinstance(fag[k], h5py.Group))
            ag = fag[aname]
            nr = int(fag["Attributes"][0]["Cell Count"])
            nt = int(len(ag["Cells Surface Area"]))
            counts.append({
                "key": mk,
                "gkind": gkind,
                "path": p,
                "aname": aname,
                "n_real": nr,
                "n_ghost": nt - nr,
                "n_tot": nt,
                "n_faces": int(len(ag["Faces Cell Indexes"])),
                "n_fp": int(len(ag["FacePoints Coordinate"])),
            })

    total_real = sum(c["n_real"] for c in counts)
    total_ghost = sum(c["n_ghost"] for c in counts)
    total_faces = sum(c["n_faces"] for c in counts)
    total_fp = sum(c["n_fp"] for c in counts)

    r_off = g_off = f_off = fp_off = 0
    for c in counts:
        c["r_off"] = r_off
        r_off += c["n_real"]
        c["g_off"] = total_real + g_off
        g_off += c["n_ghost"]
        c["f_off"] = f_off
        f_off += c["n_faces"]
        c["fp_off"] = fp_off
        fp_off += c["n_fp"]

    def cell_remap(arr, c):
        out = arr.copy()
        mr = (arr >= 0) & (arr < c["n_real"])
        mg = arr >= c["n_real"]
        out[mr] = arr[mr] + c["r_off"]
        out[mg] = (arr[mg] - c["n_real"]) + c["g_off"]
        return out

    real_cc, ghost_cc, real_mn, ghost_mn = [], [], [], []
    real_cfo_i, ghost_cfo_i, real_cfo_v, ghost_cfo_v = [], [], [], []
    real_cfp, ghost_cfp, real_z, ghost_z, real_sa, ghost_sa = [], [], [], [], [], []
    real_cve_i, ghost_cve_i, real_cve_v, ghost_cve_v = [], [], [], []
    fp_ci_v_l, fp_ci_i_l, fp_coord_l, fp_fo_i_l, fp_fo_v_l, fp_isper_l = [], [], [], [], [], []
    f_ae_i_l, f_ae_v_l, f_ci_l, f_fpi_l, f_lec_l, f_z_l, f_nvl_l, f_per_i_l, f_per_v_l = (
        [], [], [], [], [], [], [], [], [],
    )
    inf_ar, inf_ccc, inf_cn, inf_fcc, inf_mir = [], [], [], [], []
    pr_c_idx, pr_c_i, pr_c_w, pr_f_idx, pr_f_i, pr_f_w = [], [], [], [], [], []
    bcl_attrs, bcl_ext, bcl_pi, bcl_pp, bcl_pts, nd_bcs = [], [], [], [], [], []
    cn_sanitized_total = 0

    fpci_off = fpfo_off = fae_off = fper_off = prc_off = prf_off = 0
    bcl_id_off = bcl_part_off = bcl_pt_off = 0
    has_precip = True
    has_infiltration = True

    for idx_m, c in enumerate(counts):
        with h5py.File(c["path"], "r") as hs:
            ag = hs["Geometry/2D Flow Areas"][c["aname"]]
            nr = c["n_real"]
            cc = ag["Cells Center Coordinate"][()]
            real_cc.append(cc[:nr]); ghost_cc.append(cc[nr:])
            mn = ag["Cells Center Manning's n"][()]
            real_mn.append(mn[:nr]); ghost_mn.append(mn[nr:])
            zm = ag["Cells Minimum Elevation"][()]
            real_z.append(zm[:nr]); ghost_z.append(zm[nr:])
            sa = ag["Cells Surface Area"][()]
            real_sa.append(sa[:nr]); ghost_sa.append(sa[nr:])
            cfp = ag["Cells FacePoint Indexes"][()]
            if cfp.shape[1] < 8:
                pad = np.full((cfp.shape[0], 8 - cfp.shape[1]), -1, dtype=cfp.dtype)
                cfp = np.hstack([cfp, pad])
            elif cfp.shape[1] > 8:
                cfp = cfp[:, :8]
            cfp_m = np.where(cfp >= 0, cfp + c["fp_off"], cfp)
            real_cfp.append(cfp_m[:nr]); ghost_cfp.append(cfp_m[nr:])

            cfo_i = ag["Cells Face and Orientation Info"][()]
            cfo_v = ag["Cells Face and Orientation Values"][()].copy()
            cfo_v[:, 0] += c["f_off"]
            cfo_split = int(cfo_i[nr, 0]) if nr < len(cfo_i) else len(cfo_v)
            real_cfo_v.append(cfo_v[:cfo_split]); ghost_cfo_v.append(cfo_v[cfo_split:])
            real_cfo_i.append(cfo_i[:nr].copy())
            g_cfo_i = cfo_i[nr:].copy()
            if len(g_cfo_i):
                g_cfo_i[:, 0] -= cfo_split
            ghost_cfo_i.append(g_cfo_i)

            cve_i = ag["Cells Volume Elevation Info"][()]
            cve_v = ag["Cells Volume Elevation Values"][()]
            cve_split = int(cve_i[nr, 0]) if nr < len(cve_i) else len(cve_v)
            real_cve_v.append(cve_v[:cve_split]); ghost_cve_v.append(cve_v[cve_split:])
            real_cve_i.append(cve_i[:nr].copy())
            g_cve_i = cve_i[nr:].copy()
            if len(g_cve_i):
                g_cve_i[:, 0] -= cve_split
            ghost_cve_i.append(g_cve_i)

            fpci_i = ag["FacePoints Cell Info"][()].copy(); fpci_i[:, 0] += fpci_off; fp_ci_i_l.append(fpci_i)
            fpci_v = cell_remap(ag["FacePoints Cell Index Values"][()], c); fp_ci_v_l.append(fpci_v); fpci_off += len(fpci_v)
            fp_coord_l.append(ag["FacePoints Coordinate"][()]); fp_isper_l.append(ag["FacePoints Is Perimeter"][()])
            fpfo_i = ag["FacePoints Face and Orientation Info"][()].copy(); fpfo_i[:, 0] += fpfo_off; fp_fo_i_l.append(fpfo_i)
            fpfo_v = ag["FacePoints Face and Orientation Values"][()].copy(); fpfo_v[:, 0] += c["f_off"]; fp_fo_v_l.append(fpfo_v); fpfo_off += len(fpfo_v)

            fae_i = ag["Faces Area Elevation Info"][()].copy(); fae_i[:, 0] += fae_off; f_ae_i_l.append(fae_i)
            fae_v = ag["Faces Area Elevation Values"][()]; f_ae_v_l.append(fae_v); fae_off += len(fae_v)
            f_ci_l.append(cell_remap(ag["Faces Cell Indexes"][()], c))
            ffpi = ag["Faces FacePoint Indexes"][()].copy(); f_fpi_l.append(np.where(ffpi >= 0, ffpi + c["fp_off"], ffpi))
            f_lec_l.append(ag["Faces Low Elevation Centroid"][()]); f_z_l.append(ag["Faces Minimum Elevation"][()])
            f_nvl_l.append(ag["Faces NormalUnitVector and Length"][()])
            fper_i = ag["Faces Perimeter Info"][()].copy(); fper_i[:, 0] += fper_off; f_per_i_l.append(fper_i)
            fper_v = ag["Faces Perimeter Values"][()]; f_per_v_l.append(fper_v); fper_off += len(fper_v)

            if "Infiltration" in ag:
                inf = ag["Infiltration"]
                ar_a = inf["Abstraction Ratio"][()].copy()
                cn_a = inf["Curve Number"][()].copy()
                mir_a = inf["Minimum Infiltration Rate"][()].copy()
                bad_cn = (~np.isfinite(cn_a)) | (cn_a <= 0.0) | (cn_a > 100.0)
                if bad_cn.any():
                    med_cn = float(np.median(cn_a[~bad_cn])) if (~bad_cn).any() else 75.0
                    cn_a[bad_cn] = med_cn
                    cn_sanitized_total += int(bad_cn.sum())
                bad_ar = (~np.isfinite(ar_a)) | (ar_a < 0.0) | (ar_a > 1.0)
                if bad_ar.any():
                    ar_a[bad_ar] = 0.2
                bad_mir = (~np.isfinite(mir_a)) | (mir_a < 0.0)
                if bad_mir.any():
                    mir_a[bad_mir] = 0.0
                inf_ar.append(ar_a); inf_ccc.append(inf["Cell Center Classifications"][()])
                inf_cn.append(cn_a); inf_fcc.append(inf["Face Center Classifications"][()])
                inf_mir.append(mir_a)
            else:
                has_infiltration = False

            pm_path = f"Event Conditions/Meteorology/Precipitation/2D Flow Areas/{c['aname']}"
            if pm_path in hs:
                pm = hs[pm_path]
                pci = pm["Cell Info"][()].copy(); pci[:, 0] += prc_off
                pcx = remap_guadalupe_precip_idx(pm["Cell Indexes"][()], c["gkind"])
                pr_c_i.append(pci); pr_c_idx.append(pcx); pr_c_w.append(pm["Cell Weights"][()]); prc_off += len(pcx)
                pfi = pm["Face Info"][()].copy(); pfi[:, 0] += prf_off
                pfx = remap_guadalupe_precip_idx(pm["Face Indexes"][()], c["gkind"])
                pr_f_i.append(pfi); pr_f_idx.append(pfx); pr_f_w.append(pm["Face Weights"][()]); prf_off += len(pfx)
            else:
                has_precip = False

            bcl = hs["Geometry/Boundary Condition Lines"]
            ob_a = bcl["Attributes"][()]
            ob_e = bcl["External Faces"][()]
            ob_pi = bcl["Polyline Info"][()]
            ob_pp = bcl["Polyline Parts"][()]
            ob_pts = bcl["Polyline Points"][()]
            nd_grp = hs.get("Event Conditions/Unsteady/Boundary Conditions/Normal Depths")
            nd_by_line = {}
            if nd_grp is not None:
                for k in nd_grp.keys():
                    ds = nd_grp[k]
                    bn = ds.attrs["BC Line"].decode("utf-8", "replace").strip()
                    nd_by_line[bn] = (dict(ds.attrs), ds[()])
            for oid, row in enumerate(ob_a):
                oname = row["Name"].decode("utf-8", "replace").strip()
                if oname not in nd_by_line:
                    continue
                nid = bcl_id_off
                bcl_id_off += 1
                nname = f"G{idx_m + 1}_{oname}"[:31]
                nrow = np.zeros((), dtype=bcl_attrs[0].dtype if bcl_attrs else ob_a.dtype)
                nrow["Name"] = nname.encode()
                nrow["SA-2D"] = b"Perimeter 1"
                nrow["Type"] = row["Type"]
                nrow["Length"] = row["Length"]
                bcl_attrs.append(nrow)
                ef = ob_e[ob_e["BC Line ID"] == oid].copy()
                ef["BC Line ID"] = nid
                ef["Face Index"] += c["f_off"]
                ef["FP Start Index"] += c["fp_off"]
                ef["FP End Index"] += c["fp_off"]
                bcl_ext.append(ef)
                ps, pc, pts_s, pts_c = [int(x) for x in ob_pi[oid]]
                bcl_pi.append([bcl_part_off, pc, bcl_pt_off, pts_c])
                parts = ob_pp[ps:ps + pc].copy()
                if len(parts):
                    parts[:, 0] = parts[:, 0] - pts_s + bcl_pt_off
                bcl_pp.append(parts)
                bcl_pts.append(ob_pts[pts_s:pts_s + pts_c])
                bcl_part_off += pc
                bcl_pt_off += pts_c
                oa, ov = nd_by_line[oname]
                na = {}
                for ak, av in oa.items():
                    if ak == "2D Flow Area":
                        na[ak] = np.bytes_(b"Perimeter 1")
                    elif ak == "BC Line":
                        na[ak] = np.bytes_(nname.encode())
                    elif ak == "Face Indexes":
                        na[ak] = np.asarray(av, dtype=np.int32) + c["f_off"]
                    elif ak == "Face Point Indexes":
                        na[ak] = np.asarray(av, dtype=np.int32) + c["fp_off"]
                    elif ak == "Node Index":
                        # FIXED DEFAULT: Node Index = 1 (row index of the single 2D Flow Area).
                        # Legacy bug wrote nid + 1 (1..152), silently shutting 151/152 outlets!
                        na[ak] = np.int32(nid + 1) if legacy_node_index_bug else np.int32(1)
                    else:
                        na[ak] = av
                if "Node Index" not in na:
                    na["Node Index"] = np.int32(nid + 1) if legacy_node_index_bug else np.int32(1)
                nd_bcs.append((f"2D: Perimeter 1 BCLine: {nname}", na, ov))

    # Contiguous monotonic real-then-ghost offsets
    cfo_off = 0
    for i_m in range(len(real_cfo_i)):
        real_cfo_i[i_m][:, 0] += cfo_off; cfo_off += len(real_cfo_v[i_m])
    for i_m in range(len(ghost_cfo_i)):
        if len(ghost_cfo_i[i_m]):
            ghost_cfo_i[i_m][:, 0] += cfo_off
        cfo_off += len(ghost_cfo_v[i_m])
    cve_off = 0
    for i_m in range(len(real_cve_i)):
        real_cve_i[i_m][:, 0] += cve_off; cve_off += len(real_cve_v[i_m])
    for i_m in range(len(ghost_cve_i)):
        if len(ghost_cve_i[i_m]):
            ghost_cve_i[i_m][:, 0] += cve_off
        cve_off += len(ghost_cve_v[i_m])

    # Union 335x167 precipitation values if both MIDG and UPGU precip grids exist
    union_vals = None
    if has_precip and precip_union_mode != "skip":
        midg_src = next((c["path"] for c in counts if c["gkind"] == "midg"), None)
        upgu_src = next((c["path"] for c in counts if c["gkind"] == "upgu"), None)
        if midg_src is not None and upgu_src is not None:
            with h5py.File(midg_src, "r") as hm:
                mv = hm["Event Conditions/Meteorology/Precipitation/Values"][()]
            with h5py.File(upgu_src, "r") as hu:
                uv = hu["Event Conditions/Meteorology/Precipitation/Values"][()]
            if mv.shape[1] == GUAD_MIDG_ROWS * GUAD_MIDG_COLS and uv.shape[1] == GUAD_UPGU_ROWS * GUAD_UPGU_COLS:
                nt = min(mv.shape[0], uv.shape[0])
                grid = np.zeros((nt, GUAD_U_ROWS, GUAD_U_COLS), dtype=mv.dtype)
                grid[:, GUAD_MIDG_ROFF:GUAD_MIDG_ROFF + GUAD_MIDG_ROWS,
                     GUAD_MIDG_COFF:GUAD_MIDG_COFF + GUAD_MIDG_COLS] = mv[:nt].reshape(nt, GUAD_MIDG_ROWS, GUAD_MIDG_COLS)
                u_res = uv[:nt].reshape(nt, GUAD_UPGU_ROWS, GUAD_UPGU_COLS)
                sub = grid[:, GUAD_UPGU_ROFF:GUAD_UPGU_ROFF + GUAD_UPGU_ROWS,
                           GUAD_UPGU_COFF:GUAD_UPGU_COFF + GUAD_UPGU_COLS]
                grid[:, GUAD_UPGU_ROFF:GUAD_UPGU_ROFF + GUAD_UPGU_ROWS,
                     GUAD_UPGU_COFF:GUAD_UPGU_COFF + GUAD_UPGU_COLS] = np.maximum(sub, u_res)
                union_vals = grid.reshape(nt, GUAD_U_ROWS * GUAD_U_COLS)

    ver = "HEC-RAS 7.0.2 October 2026"
    fmt = "%d%b%Y %H:%M:%S"
    with h5py.File(out_hdf, "r+") as h:
        h.attrs["File Version"] = np.bytes_(ver)
        pi = h["Plan Data/Plan Information"].attrs
        pp = h["Plan Data/Plan Parameters"].attrs
        t0s = pi["Simulation Start Time"].decode().strip()
        t0 = dt.datetime.strptime(t0s, fmt)
        t1 = t0 + dt.timedelta(minutes=minutes)
        t1s = t1.strftime(fmt)
        _put_fixed_str_attr(pi, "Simulation End Time", t1s)
        _put_fixed_str_attr(pi, "Time Window", f"{t0s} to {t1s}")
        if "Base Output Interval" in pi:
            _put_fixed_str_attr(pi, "Base Output Interval", "5MIN")
        if "HDF Additional Output Variables" in pp:
            del pp["HDF Additional Output Variables"]
        if "Geometry/Reference Lines" in h:
            del h["Geometry/Reference Lines"]

        fag = h["Geometry/2D Flow Areas"]
        aa = fag["Attributes"][()].copy()
        aa[0]["Cell Count"] = total_real
        fag["Attributes"][...] = aa
        area_key = next(k for k in fag.keys() if isinstance(fag[k], h5py.Group))
        ag = fag[area_key]

        def rep(grp, k, arr):
            if k in grp:
                del grp[k]
            grp.create_dataset(k, data=arr, compression="gzip", compression_opts=1)

        rep(ag, "Cells Center Coordinate", np.concatenate(real_cc + ghost_cc))
        rep(ag, "Cells Center Manning's n", np.concatenate(real_mn + ghost_mn))
        rep(ag, "Cells Face and Orientation Info", np.concatenate(real_cfo_i + ghost_cfo_i))
        rep(ag, "Cells Face and Orientation Values", np.concatenate(real_cfo_v + ghost_cfo_v))
        rep(ag, "Cells FacePoint Indexes", np.concatenate(real_cfp + ghost_cfp))
        rep(ag, "Cells Minimum Elevation", np.concatenate(real_z + ghost_z))
        rep(ag, "Cells Surface Area", np.concatenate(real_sa + ghost_sa))
        rep(ag, "Cells Volume Elevation Info", np.concatenate(real_cve_i + ghost_cve_i))
        rep(ag, "Cells Volume Elevation Values", np.concatenate(real_cve_v + ghost_cve_v))
        rep(ag, "FacePoints Cell Info", np.concatenate(fp_ci_i_l))
        rep(ag, "FacePoints Cell Index Values", np.concatenate(fp_ci_v_l))
        rep(ag, "FacePoints Coordinate", np.concatenate(fp_coord_l))
        rep(ag, "FacePoints Face and Orientation Info", np.concatenate(fp_fo_i_l))
        rep(ag, "FacePoints Face and Orientation Values", np.concatenate(fp_fo_v_l))
        rep(ag, "FacePoints Is Perimeter", np.concatenate(fp_isper_l))
        rep(ag, "Faces Area Elevation Info", np.concatenate(f_ae_i_l))
        rep(ag, "Faces Area Elevation Values", np.concatenate(f_ae_v_l))
        rep(ag, "Faces Cell Indexes", np.concatenate(f_ci_l))
        rep(ag, "Faces FacePoint Indexes", np.concatenate(f_fpi_l))
        rep(ag, "Faces Low Elevation Centroid", np.concatenate(f_lec_l))
        rep(ag, "Faces Minimum Elevation", np.concatenate(f_z_l))
        rep(ag, "Faces NormalUnitVector and Length", np.concatenate(f_nvl_l))
        rep(ag, "Faces Perimeter Info", np.concatenate(f_per_i_l))
        rep(ag, "Faces Perimeter Values", np.concatenate(f_per_v_l))

        if has_infiltration and "Infiltration" in ag:
            inf = ag["Infiltration"]
            rep(inf, "Abstraction Ratio", np.concatenate(inf_ar))
            rep(inf, "Cell Center Classifications", np.concatenate(inf_ccc))
            rep(inf, "Curve Number", np.concatenate(inf_cn))
            rep(inf, "Face Center Classifications", np.concatenate(inf_fcc))
            rep(inf, "Minimum Infiltration Rate", np.concatenate(inf_mir))

        if has_precip and union_vals is not None and "Event Conditions/Meteorology/Precipitation" in h:
            pr_grp = h["Event Conditions/Meteorology/Precipitation"]
            pr_grp.attrs["Raster Cols"] = np.int32(GUAD_U_COLS)
            pr_grp.attrs["Raster Rows"] = np.int32(GUAD_U_ROWS)
            pr_grp.attrs["Raster Left"] = np.float64(GUAD_U_LEFT)
            pr_grp.attrs["Raster Top"] = np.float64(GUAD_U_TOP)
            rep(pr_grp, "Values", union_vals)
            pm = pr_grp[f"2D Flow Areas/{area_key}"]
            rep(pm, "Cell Info", np.concatenate(pr_c_i))
            rep(pm, "Cell Indexes", np.concatenate(pr_c_idx))
            rep(pm, "Cell Weights", np.concatenate(pr_c_w))
            rep(pm, "Face Info", np.concatenate(pr_f_i))
            rep(pm, "Face Indexes", np.concatenate(pr_f_idx))
            rep(pm, "Face Weights", np.concatenate(pr_f_w))

        bcl = h["Geometry/Boundary Condition Lines"]
        if bcl_attrs:
            rep(bcl, "Attributes", np.array(bcl_attrs, dtype=bcl["Attributes"].dtype))
            rep(bcl, "External Faces", np.concatenate(bcl_ext))
            rep(bcl, "Polyline Info", np.array(bcl_pi, dtype=np.int32))
            rep(bcl, "Polyline Parts", np.concatenate(bcl_pp))
            rep(bcl, "Polyline Points", np.concatenate(bcl_pts))
        bc_root = h["Event Conditions/Unsteady/Boundary Conditions"]
        for k in list(bc_root.keys()):
            if k in ("Normal Depths", "Flow Hydrographs", "Stage Hydrographs"):
                del bc_root[k]
        nd_g = bc_root.create_group("Normal Depths")
        for k, na, ov in nd_bcs:
            ds = nd_g.create_dataset(k, data=ov)
            for ak, av in na.items():
                ds.attrs[ak] = av

    b_p = out_dir / f"{stem}.b01"
    b_txt = b_p.read_text(encoding="latin-1", errors="replace")
    b_txt = re.sub(r"HEC-RAS \d[^\r\n]*", ver, b_txt, count=1)
    b_txt = re.sub(r"(  Instantaneous Profile\s*= )[^\r\n]+", r"\g<1>5MIN", b_txt)
    b_txt = re.sub(r"(  Hydrograph Interval\s*= )[^\r\n]+", r"\g<1>5MIN", b_txt)
    b_txt = re.sub(r"(  End Date/Time\s*= )\d\d[A-Za-z]{3}\d{4} \d{4}", r"\g<1>" + t1.strftime("%d%b%Y %H%M"), b_txt)
    b_p.write_text(b_txt, encoding="latin-1")

    hashes = {f.name: sha256_file(f) for f in sorted(out_dir.glob(f"{stem}.*"))}
    meta = {
        "name": name,
        "stem": stem,
        "models": list(sources.keys()),
        "n_models": len(sources),
        "n_cells": total_real,
        "n_ghost": total_ghost,
        "n_faces": total_faces,
        "n_fp": total_fp,
        "n_normal_depth_bcs": len(nd_bcs),
        "node_index_mode": "legacy_node_index_1_to_n" if legacy_node_index_bug else "fixed_node_index_1",
        "hdf_size_mb": round(out_hdf.stat().st_size / 1e6, 2),
        "build_s": round(time.time() - t0_wall, 2),
        "cn_sanitized_cells": cn_sanitized_total,
        "precip_union": [GUAD_U_ROWS, GUAD_U_COLS] if union_vals is not None else None,
        "minutes": minutes,
        "fixture_sha256": hashes,
    }
    (out_dir / "transform.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out_dir / "SHA256SUMS").write_text("".join(f"{v}  {k}\n" for k, v in hashes.items()), encoding="utf-8")
    return meta


# --------------------------------------------------------------------------- 323-storm campaigns


def _atlas14_depths():
    import numpy as np
    return {d: np.array(ATLAS14_INT[d], dtype=np.float64) * d / 60.0 for d in ATLAS14_DUR_MIN}


def _depth_at(depths, ari_idx: int, dur_min: float) -> float:
    import numpy as np
    xs = np.log(np.array(ATLAS14_DUR_MIN, dtype=np.float64))
    ys = np.log(np.array([depths[d][ari_idx] for d in ATLAS14_DUR_MIN], dtype=np.float64))
    return float(np.exp(np.interp(np.log(dur_min), xs, ys)))


def alternating_block_hyetograph(ari_idx: int, dur_min: int):
    import numpy as np
    depths = _atlas14_depths()
    nb = max(1, int(round(dur_min / CAMPAIGN_DT_MIN)))
    cum = np.array([_depth_at(depths, ari_idx, CAMPAIGN_DT_MIN * (k + 1)) for k in range(nb)])
    inc = np.clip(np.diff(np.concatenate([[0.0], cum])), 0.0, None)
    total = depths[dur_min][ari_idx]
    if inc.sum() > 0:
        inc *= total / inc.sum()
    order = np.argsort(-inc)
    hy = np.zeros(nb, dtype=np.float64)
    c = nb // 2
    pos = [c]
    left = right = c
    while len(pos) < nb:
        right += 1
        if right < nb:
            pos.append(right)
        if len(pos) >= nb:
            break
        left -= 1
        if left >= 0:
            pos.append(left)
    for rank, idx in enumerate(order):
        hy[pos[rank]] = inc[idx]
    return hy


def _campaign_timestamps(nt: int):
    import numpy as np
    out = []
    for i in range(1, nt + 1):
        t = CAMPAIGN_START + dt.timedelta(minutes=CAMPAIGN_DT_MIN * i)
        out.append(f"{t.day:02d}{MONTHS[t.month - 1]}{t.year} {t.hour:02d}:{t.minute:02d}:00.000")
    return np.array(out, dtype="S22")


def _sim_end_str(nt: int) -> tuple[str, dt.datetime]:
    t = CAMPAIGN_START + dt.timedelta(minutes=CAMPAIGN_DT_MIN * nt)
    return f"{t.day:02d}{MONTHS[t.month - 1]}{t.year} {t.hour:02d}:{t.minute:02d}:00", t


def _tail_h(dur_h: float) -> float:
    return 1.0 if dur_h < 1 else 2.0 if dur_h <= 3 else 3.0 if dur_h <= 12 else 6.0


def _lhs(rng, n: int, dims: int):
    import numpy as np
    cut = np.linspace(0.0, 1.0, n + 1)
    u = np.zeros((n, dims), dtype=np.float64)
    for j in range(dims):
        p = rng.permutation(n)
        u[:, j] = cut[p] + rng.random(n) / n
    return u


def _write_delta(path: Path, values, meta: dict) -> tuple[str, int]:
    import h5py
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("Values", data=values.astype(np.float32), compression="gzip", compression_opts=6, shuffle=True)
        f.create_dataset("Timestamp", data=_campaign_timestamps(values.shape[0]))
        for k, v in meta.items():
            f.attrs[k] = v
    return sha256_file(path), path.stat().st_size


def generate_campaigns(
    midg02_hdf: Path | None,
    out_dir: Path,
    suites: tuple[str, ...] = ("atlas14", "sst", "mc", "warmup32"),
    seed: int = CAMPAIGN_SEED,
) -> dict:
    """Deterministically generate compact HDF5 storm deltas + CAMPAIGN_CATALOG.json (seed 20261226).

    Matches pareto-real-storm-campaigns-20261226/scripts/gen_campaigns.py RNG stream order so
    every storm delta is reproducible. Note: to match the exact RNG stream for ``mc`` and
    ``warmup32``, keep ``suites`` in canonical order or include preceding stochastic suites.
    """
    import h5py
    import numpy as np

    out_dir.mkdir(parents=True, exist_ok=True)
    deltas_dir = out_dir / "deltas"
    man_dir = out_dir / "manifests"
    man_dir.mkdir(parents=True, exist_ok=True)

    base_vals = None
    if any(s in suites for s in ("atlas14", "sst", "mc")):
        if midg02_hdf is None:
            raise ValueError("--midg02-hdf is required for atlas14, sst, and mc suites")
        with h5py.File(midg02_hdf, "r") as f:
            base_vals = f["Event Conditions/Meteorology/Precipitation/Values"][:].astype(np.float32)

    rng = np.random.default_rng(seed)
    depths = _atlas14_depths()
    catalog = {
        "seed": seed,
        "base_model": "MIDG02 (507853 cells)",
        "centroid_lonlat": [-97.663, 29.310],
        "atlas14_source": "NOAA PFDS fe_text.csv Atlas14 Vol11 v2 PDS, lat=29.310 lon=-97.663",
        "precip_grid": MIDG02_RASTER,
        "precip_dt_min": CAMPAIGN_DT_MIN,
        "suites": {},
    }

    if "atlas14" in suites:
        entries = []
        for ai, ari in enumerate(ATLAS14_ARI):
            for dm, lbl in zip(ATLAS14_DUR_MIN, ATLAS14_DUR_LBL):
                hy = alternating_block_hyetograph(ai, dm)
                nt = int(round((dm / 60.0 + _tail_h(dm / 60.0)) * 60 / CAMPAIGN_DT_MIN))
                vals = np.zeros((nt, base_vals.shape[1]), dtype=np.float32)
                vals[:len(hy), :] = hy[:, None].astype(np.float32)
                name = f"atlas14_{ari:03d}yr_{lbl}"
                sha, sz = _write_delta(deltas_dir / "atlas14" / f"{name}.delta.hdf", vals,
                                       {"suite": "atlas14", "ari_yr": ari, "duration": lbl})
                end, _ = _sim_end_str(nt)
                entries.append({
                    "id": name, "suite": "atlas14", "ari_yr": ari, "duration_min": dm, "duration": lbl,
                    "depth_in": round(float(depths[dm][ai]), 4), "window_h": nt * CAMPAIGN_DT_MIN / 60.0,
                    "nt": nt, "sim_end": end, "delta": f"deltas/atlas14/{name}.delta.hdf",
                    "delta_sha256": sha, "delta_bytes": sz, "peak_6min_in": round(float(hy.max()), 4),
                })
        catalog["suites"]["atlas14"] = {"count": len(entries), "entries": entries}
        (man_dir / "atlas14_manifest.json").write_text(json.dumps(entries, indent=1), encoding="utf-8")

    if "sst" in suites:
        from scipy import ndimage
        nt_b = 300
        rows, cols = MIDG02_RASTER["rows"], MIDG02_RASTER["cols"]
        base3 = base_vals.reshape(base_vals.shape[0], rows, cols)
        n_src = base3.shape[0]
        entries = []
        for i in range(100):
            dx, dy, rot, scl, inten, ph = (
                rng.uniform(-40, 40), rng.uniform(-30, 30), rng.uniform(-35, 35),
                rng.uniform(0.85, 1.20), rng.uniform(0.6, 1.5), int(rng.integers(-20, 21)),
            )
            th = np.radians(rot)
            cy, cx = rows / 2.0, cols / 2.0
            m = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) / scl
            off = np.array([cy, cx]) - m @ np.array([cy + dy, cx + dx])
            warped = np.stack([
                ndimage.affine_transform(base3[t], m, offset=off, order=1, mode="constant", cval=0.0)
                for t in range(n_src)
            ])
            warped = np.clip(warped, 0.0, None) * np.float32(inten)
            vals = np.zeros((nt_b, base_vals.shape[1]), dtype=np.float32)
            s0 = max(0, ph); src0 = max(0, -ph); k = min(n_src - src0, nt_b - s0)
            if k > 0:
                vals[s0:s0 + k] = warped[src0:src0 + k].reshape(k, -1)
            name = f"sst_{i:03d}"
            sha, sz = _write_delta(deltas_dir / "sst" / f"{name}.delta.hdf", vals, {"suite": "sst", "idx": i})
            tot = vals.sum(0).reshape(rows, cols)
            wsum = float(tot.sum())
            yy, xx = np.mgrid[0:rows, 0:cols]
            clon = MIDG02_RASTER["left"] + (float((tot * xx).sum() / wsum) + 0.5) * MIDG02_RASTER["cell"] if wsum > 0 else None
            clat = MIDG02_RASTER["top"] - (float((tot * yy).sum() / wsum) + 0.5) * MIDG02_RASTER["cell"] if wsum > 0 else None
            end, _ = _sim_end_str(nt_b)
            entries.append({
                "id": name, "suite": "sst", "dx_cells": round(float(dx), 2), "dy_cells": round(float(dy), 2),
                "rotation_deg": round(float(rot), 2), "scale": round(float(scl), 3),
                "intensity": round(float(inten), 3), "phase_steps": int(ph),
                "mean_total_in": round(float(tot.mean()), 4), "max_total_in": round(float(tot.max()), 3),
                "centroid_lonlat": [round(clon, 4) if clon else None, round(clat, 4) if clat else None],
                "window_h": 30.0, "nt": nt_b, "sim_end": end,
                "delta": f"deltas/sst/{name}.delta.hdf", "delta_sha256": sha, "delta_bytes": sz,
            })
        catalog["suites"]["sst"] = {"count": len(entries), "entries": entries}
        (man_dir / "sst_manifest.json").write_text(json.dumps(entries, indent=1), encoding="utf-8")

    if "mc" in suites:
        u = _lhs(rng, 100, 4)
        n_src = base_vals.shape[0]
        cum_base = np.cumsum(base_vals, axis=0)
        entries = []
        for i in range(100):
            dm_, gam, mann, cn = 0.75 + 0.55 * u[i, 0], 0.7 + 0.7 * u[i, 1], 0.80 + 0.45 * u[i, 2], -8 + 16 * u[i, 3]
            src_idx = (np.arange(n_src) / max(n_src - 1, 1)) ** gam * (n_src - 1)
            lo = np.floor(src_idx).astype(int)
            hi = np.minimum(lo + 1, n_src - 1)
            fr = (src_idx - lo)[:, None].astype(np.float32)
            cum_w = cum_base[lo] * (1 - fr) + cum_base[hi] * fr
            vals_src = np.diff(np.concatenate([np.zeros((1, base_vals.shape[1]), np.float32), cum_w], axis=0), axis=0)
            nt_mc = max(300, n_src)
            vals = np.zeros((nt_mc, base_vals.shape[1]), dtype=np.float32)
            vals[:n_src] = np.clip(vals_src, 0.0, None) * np.float32(dm_)
            name = f"mc_{i:03d}"
            sha, sz = _write_delta(deltas_dir / "mc" / f"{name}.delta.hdf", vals, {"suite": "mc", "idx": i})
            end, _ = _sim_end_str(nt_mc)
            entries.append({
                "id": name, "suite": "mc", "depth_mult": round(float(dm_), 4),
                "time_warp_gamma": round(float(gam), 4), "manning_mult": round(float(mann), 4),
                "cn_shift": round(float(cn), 2), "mean_total_in": round(float(vals.sum(0).mean()), 4),
                "window_h": nt_mc * CAMPAIGN_DT_MIN / 60.0, "nt": nt_mc, "sim_end": end,
                "delta": f"deltas/mc/{name}.delta.hdf", "delta_sha256": sha, "delta_bytes": sz,
            })
        catalog["suites"]["mc"] = {"count": len(entries), "entries": entries}
        (man_dir / "mc_manifest.json").write_text(json.dumps(entries, indent=1), encoding="utf-8")

    if "warmup32" in suites:
        u2 = _lhs(rng, 32, 3)
        hrs = np.arange(0, 13, 1.0)
        entries = []
        for i in range(32):
            peak_m, tp, end_m = 0.5 + 2.0 * u2[i, 0], 7.0 + 3.0 * u2[i, 1], 0.6 + 0.6 * u2[i, 2]
            q = np.where(
                hrs <= 6, 2000.0,
                np.where(
                    hrs <= tp,
                    2000.0 * (1.0 + (peak_m - 1.0) * (hrs - 6.0) / max(tp - 6.0, 1e-6)),
                    2000.0 * (peak_m + (end_m - peak_m) * (hrs - tp) / max(12.0 - tp, 1e-6)),
                ),
            )
            hg = np.column_stack([hrs / 24.0, q]).astype(np.float32)
            p = deltas_dir / "warmup32" / f"kzfork_{i:02d}.delta.hdf"
            p.parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(p, "w") as f:
                f.create_dataset("FlowHydrograph", data=hg)
                f.attrs["suite"] = "warmup32"
                f.attrs["idx"] = i
            sha = sha256_file(p)
            entries.append({
                "id": f"kzfork_{i:02d}", "suite": "warmup32",
                "base": "Kalamazoo (kalamazoo_trowbridg.p52)", "warmup_h": 6.0, "window_h": 12.0,
                "base_flow_cfs": 2000.0, "peak_mult": round(float(peak_m), 3),
                "peak_hour": round(float(tp), 2), "end_mult": round(float(end_m), 3),
                "peak_cfs": round(float(q.max()), 1),
                "delta": f"deltas/warmup32/kzfork_{i:02d}.delta.hdf",
                "delta_sha256": sha, "delta_bytes": p.stat().st_size,
            })
        catalog["suites"]["warmup32"] = {"count": len(entries), "entries": entries}
        (man_dir / "warmup32_manifest.json").write_text(json.dumps(entries, indent=1), encoding="utf-8")

    (out_dir / "CAMPAIGN_CATALOG.json").write_text(json.dumps(catalog, indent=1), encoding="utf-8")
    return catalog


def materialize_storm(
    catalog_path: Path,
    storm_id: str,
    base_dir: Path,
    out_dir: Path,
    end_hours: float | None = None,
) -> dict:
    """Materialize one delta from CAMPAIGN_CATALOG.json into a full pre-solve 7.0.2 bundle."""
    import h5py
    import numpy as np

    root = catalog_path.parent
    cat = json.loads(catalog_path.read_text(encoding="utf-8"))
    entry = None
    for s in cat["suites"].values():
        for e in s["entries"]:
            if e["id"] == storm_id:
                entry = e
                break
    if entry is None:
        raise KeyError(f"Unknown storm_id {storm_id!r}")

    out_dir.mkdir(parents=True, exist_ok=True)
    for f in base_dir.iterdir():
        if f.is_file():
            shutil.copyfile(f, out_dir / f.name)

    def fmt(t: dt.datetime) -> str:
        return f"{t.day:02d}{MONTHS[t.month - 1]}{t.year} {t.hour:02d}:{t.minute:02d}:00"

    def fmtb(t: dt.datetime) -> str:
        return f"{t.day:02d}{MONTHS[t.month - 1]}{t.year} {t.hour:02d}{t.minute:02d}"

    def patch_b(path: Path, end_t: dt.datetime) -> None:
        if not path.is_file():
            return
        lines = path.read_text(encoding="latin-1", errors="ignore").splitlines()
        for i, line in enumerate(lines):
            if line.strip().startswith("End Date/Time"):
                lines[i] = "  End Date/Time         = " + fmtb(end_t)
        path.write_text("\r\n".join(lines) + "\r\n", encoding="latin-1")

    if entry["suite"] == "warmup32":
        hdf = out_dir / "kalamazoo_trowbridg.p52.tmp.hdf"
        end_h = end_hours or float(entry["window_h"])
        end_t = dt.datetime(2000, 1, 1) + dt.timedelta(hours=end_h)
        with h5py.File(root / entry["delta"], "r") as d:
            hg = d["FlowHydrograph"][:]
        if end_hours is not None:
            hg = hg[hg[:, 0] <= end_hours / 24.0 + 1e-9]
        with h5py.File(hdf, "r+") as f:
            def swap(k: str, data, end_b: str):
                old = f[k]
                attrs = {a: old.attrs[a] for a in old.attrs}
                del f[k]
                nd = f.create_dataset(k, data=data.astype(np.float32))
                for a, v in attrs.items():
                    nd.attrs[a] = np.bytes_(end_b) if a == "End Date" else v

            swap("Event Conditions/Unsteady/Boundary Conditions/Flow Hydrographs/2D: perimeter_1 BCLine: input_discharge",
                 hg, fmtb(end_t))
            st = np.column_stack([hg[:, 0], np.full(len(hg), 627.8, dtype=np.float32)]).astype(np.float32)
            swap("Event Conditions/Unsteady/Boundary Conditions/Stage Hydrographs/2D: perimeter_1 BCLine: downstream_elevation",
                 st, fmtb(end_t))
            a = f["Plan Data/Plan Information"].attrs
            a.modify("Simulation End Time", np.bytes_(fmt(end_t)))
            a.modify("Time Window", np.bytes_(f"01Jan2000 00:00:00 to {fmt(end_t)}"))
        patch_b(out_dir / "kalamazoo_trowbridg.b52", end_t)
        return {"storm_id": storm_id, "suite": "warmup32", "hdf": str(hdf), "end": fmt(end_t), "points": len(hg)}

    hdf = out_dir / "MIDG02.p01.tmp.hdf"
    with h5py.File(root / entry["delta"], "r") as d:
        vals = d["Values"][:]
        ts = d["Timestamp"][:]
    nt = int(entry["nt"])
    if end_hours is not None:
        nt = min(nt, int(round(end_hours * 10)))
        vals, ts = vals[:nt], ts[:nt]
    end_t = CAMPAIGN_START + dt.timedelta(minutes=CAMPAIGN_DT_MIN * nt)
    with h5py.File(hdf, "r+") as f:
        g = f["Event Conditions/Meteorology/Precipitation"]
        del g["Values"]
        del g["Timestamp"]
        g.create_dataset("Values", data=vals.astype(np.float32))
        g.create_dataset("Timestamp", data=ts)
        a = f["Plan Data/Plan Information"].attrs
        a.modify("Simulation End Time", np.bytes_(fmt(end_t)))
        a.modify("Time Window", np.bytes_(f"01Jan2020 00:00:00 to {fmt(end_t)}"))
        if entry["suite"] == "mc":
            mk = "Geometry/2D Flow Areas/Perimeter 1/Cells Center Manning's n"
            f[mk][:] = (f[mk][:] * np.float32(entry["manning_mult"])).astype(np.float32)
            ck = "Geometry/2D Flow Areas/Perimeter 1/Infiltration/Curve Number"
            f[ck][:] = np.clip(f[ck][:] + np.float32(entry["cn_shift"]), 30.0, 99.0).astype(np.float32)
    patch_b(out_dir / "MIDG02.b01", end_t)
    return {"storm_id": storm_id, "suite": entry["suite"], "hdf": str(hdf), "end": fmt(end_t), "nt": nt}


# --------------------------------------------------------------------------- public download / fetch


def prepare_public_tier(tier: str, out_dir: Path, dry_run: bool = False) -> dict:
    """Prepare public Bucket A models via ras-commander APIs (never direct Ras.exe calls)."""
    manifest = load_manifest()
    actions = []
    for m in manifest["bucket_a_models"]:
        if tier != "all" and m.get("tier") != tier:
            continue
        otype = m["origin_type"]
        target = out_dir / m["id"]
        if otype == "ras_examples":
            step = f"RasExamples.extract_project({m['origin_project']!r}, output_path={str(target)!r})"
            actions.append({"id": m["id"], "action": step, "executed": False})
            if not dry_run:
                from ras_commander import RasExamples
                target.mkdir(parents=True, exist_ok=True)
                RasExamples.extract_project(m["origin_project"], output_path=str(target))
                actions[-1]["executed"] = True
        elif otype == "ras2025_manifest":
            step = f"Download {m['origin_project']!r} from {m['origin_url']} (USACE HEC-RAS 2025 manifest)"
            actions.append({"id": m["id"], "action": step, "executed": False})
            if not dry_run:
                target.mkdir(parents=True, exist_ok=True)
                manifest_json = json.loads(urllib.request.urlopen(m["origin_url"], timeout=60).read().decode("utf-8"))
                (target / "globalmanifest.json").write_text(json.dumps(manifest_json, indent=2), encoding="utf-8")
                actions[-1]["executed"] = True
        else:
            urls = m.get("origin_urls") or ([m["origin_url"]] if m.get("origin_url") else [])
            helper = m.get("ras_commander_helper")
            step = f"Public origin: {', '.join(urls)}" + (f" (helper: {helper})" if helper else "")
            actions.append({"id": m["id"], "action": step, "executed": False})
    return {"tier": tier, "out_dir": str(out_dir), "dry_run": dry_run, "actions": actions}


def fetch_cummins(
    out_dir: Path,
    url: str | None = None,
    local_archive: Path | None = None,
    expected_sha256: str | None = None,
) -> dict:
    """Download or stage Bucket B Cummins2D_base_v702.zip, verify SHA-256, and extract."""
    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / "Cummins2D_base_v702.zip"
    if local_archive is not None:
        if not local_archive.is_file():
            raise FileNotFoundError(f"Local archive not found: {local_archive}")
        shutil.copy2(local_archive, archive)
        source = str(local_archive)
    else:
        url = url or os.environ.get("CUMMINS2D_ZENODO_URL") or "https://zenodo.org/records/25829787/files/Cummins2D_base_v702.zip?download=1"
        if expected_sha256 is None and url == "https://zenodo.org/records/25829787/files/Cummins2D_base_v702.zip?download=1":
            expected_sha256 = "909efcea66cbd4d558235f1f3a758132421ae9d8d42cbf058d8c29a8ecc3055f"
        urllib.request.urlretrieve(url, archive)
        source = url

    digest = sha256_file(archive)
    if expected_sha256 and digest.lower() != expected_sha256.lower():
        raise ValueError(f"Cummins2D archive SHA-256 mismatch: got {digest}, expected {expected_sha256}")

    extract_dir = out_dir / "Cummins2D"
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "r") as zf:
        for member in zf.infolist():
            # Prevent path traversal
            dest = (extract_dir / member.filename).resolve()
            if not str(dest).startswith(str(extract_dir.resolve())):
                raise ValueError(f"Unsafe zip member path: {member.filename}")
        zf.extractall(extract_dir)

    return {
        "source": source,
        "archive": str(archive),
        "archive_sha256": digest,
        "extracted_dir": str(extract_dir),
    }


# --------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Deterministic benchmark corpus rebuild & verification CLI.")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_list = sub.add_parser("list", help="List Bucket A and Bucket B models from corpus_manifest.json")
    sp_list.add_argument("--tier", default="all", choices=("all", "quick", "ebfe", "ras2025", "cummins"))
    sp_list.add_argument("--json", action="store_true")

    sp_ver = sub.add_parser("verify", help="Verify pre-solve HDF5 / .r2r.h5 files against locked SHA-256s")
    sp_ver.add_argument("--corpus-dir", type=Path, required=True)
    sp_ver.add_argument("--tier", default="all", choices=("all", "quick", "ebfe", "ras2025", "cummins"))

    sp_prep = sub.add_parser("prepare", help="Prepare Bucket A public models via ras-commander APIs")
    sp_prep.add_argument("--tier", default="quick", choices=("quick", "ebfe", "ras2025", "all"))
    sp_prep.add_argument("--out-dir", type=Path, required=True)
    sp_prep.add_argument("--dry-run", action="store_true")

    sp_guad = sub.add_parser("merge-guadalupe", help="Build 5.37M Guadalupe combined fixture (Node Index = 1 default)")
    sp_guad.add_argument("--sources-json", type=Path, required=True,
                         help="JSON mapping model key -> [grid_kind ('upgu'|'midg'), hdf_path]")
    sp_guad.add_argument("--template-dir", type=Path, required=True)
    sp_guad.add_argument("--out-dir", type=Path, required=True)
    sp_guad.add_argument("--name", default="huc8-guad-10model")
    sp_guad.add_argument("--minutes", type=int, default=20)
    sp_guad.add_argument("--legacy-node-index-bug", action="store_true",
                         help="Opt-in ONLY: write Node Index 1..N (shuts 151/152 outlets) to reproduce legacy v0.6.0 hash")

    sp_camp = sub.add_parser("generate-campaigns", help="Generate deterministic 323-storm deltas (seed 20261226)")
    sp_camp.add_argument("--midg02-hdf", type=Path, default=None)
    sp_camp.add_argument("--out-dir", type=Path, required=True)
    sp_camp.add_argument("--suites", default="atlas14,sst,mc,warmup32")
    sp_camp.add_argument("--seed", type=int, default=CAMPAIGN_SEED)

    sp_mat = sub.add_parser("materialize-storm", help="Materialize one campaign delta into a 7.0.2 bundle")
    sp_mat.add_argument("--catalog", type=Path, required=True)
    sp_mat.add_argument("--storm-id", required=True)
    sp_mat.add_argument("--base-dir", type=Path, required=True)
    sp_mat.add_argument("--out-dir", type=Path, required=True)
    sp_mat.add_argument("--end-hours", type=float, default=None)

    sp_cum = sub.add_parser("fetch-cummins", help="Download or extract Bucket B Cummins2D base bundle")
    sp_cum.add_argument("--out-dir", type=Path, required=True)
    sp_cum.add_argument("--url", default=None)
    sp_cum.add_argument("--local-archive", type=Path, default=None)
    sp_cum.add_argument("--expected-sha256", default=None)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = load_manifest()

    if args.cmd == "list":
        rows = all_manifest_plans(manifest, tier=args.tier)
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            for r in rows:
                print(f"[Bucket {r['bucket']}] {r['case']:<28} {r['cells']:>9,} cells  {r['physics']:<18} {r['sha256'][:12]}")
        return 0

    if args.cmd == "verify":
        rep = verify_corpus(args.corpus_dir, manifest, tier=args.tier)
        print(json.dumps(rep, indent=2))
        return 3 if rep["counts"]["mismatch"] > 0 else 0

    if args.cmd == "prepare":
        rep = prepare_public_tier(args.tier, args.out_dir, dry_run=args.dry_run)
        print(json.dumps(rep, indent=2))
        return 0

    if args.cmd == "merge-guadalupe":
        raw = json.loads(args.sources_json.read_text(encoding="utf-8"))
        sources = {k: (v[0], Path(v[1])) for k, v in raw.items()}
        meta = build_guadalupe_merged(
            sources=sources,
            template_dir=args.template_dir,
            out_dir=args.out_dir,
            name=args.name,
            minutes=args.minutes,
            legacy_node_index_bug=args.legacy_node_index_bug,
        )
        print(json.dumps(meta, indent=2))
        return 0

    if args.cmd == "generate-campaigns":
        suites = tuple(s.strip() for s in args.suites.split(",") if s.strip())
        cat = generate_campaigns(args.midg02_hdf, args.out_dir, suites=suites, seed=args.seed)
        summary = {k: v["count"] for k, v in cat["suites"].items()}
        print(json.dumps({"seed": cat["seed"], "suites": summary}, indent=2))
        return 0

    if args.cmd == "materialize-storm":
        res = materialize_storm(args.catalog, args.storm_id, args.base_dir, args.out_dir, end_hours=args.end_hours)
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "fetch-cummins":
        res = fetch_cummins(args.out_dir, url=args.url, local_archive=args.local_archive,
                            expected_sha256=args.expected_sha256)
        print(json.dumps(res, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
