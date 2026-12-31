# Public Benchmark Corpus Provenance & SHA-256 Registry

No HEC-RAS model files (`.hdf`, `.dss`, `.b*`, `.x*`) are committed to this Git repository.
Every benchmark model used in `ras-commander-fast-unsteady` `v0.7.0` and the accompanying preprint
(`gpt-cmdr/floodproofs#55`) falls into one of two reproducibility buckets:

- **Bucket A — Public Download + Scripted Rebuild (NO third-party re-upload to DOI):**
  Downloaded directly from official USACE, USGS ScienceBase, or FEMA Region 6 eBFE public portals
  and prepared deterministically via [`benchmarks/reproduce_corpus.py`](../../benchmarks/reproduce_corpus.py)
  and the RAS Commander example notebook `examples/702_fast_unsteady_benchmark_corpus.ipynb`.
- **Bucket B — Zenodo DOI Archive (`Cummins2D` only):**
  Models authored in-house from 100% public US federal/state data where no official pre-built 2D
  HEC-RAS model exists for direct download. The single canonical pre-solve `Cummins2D` 7.0.2 base
  bundle (`2.12 GB`, CC-BY-4.0) is archived on Zenodo, and its full from-scratch build workflow is
  documented in RAS Commander `examples/240_greenfield_2d_model_builder.ipynb`.

Zero private, client, or non-public models are used anywhere in the benchmark corpus.

---

## Bucket A — Official Public Models & Deterministic Derivatives

| Model | Cells | Physics / Suite | License | Official Public Origin | Target Pre-Solve SHA-256 |
|---|---:|---|---|---|---|
| **Chippewa_2D** (`p02`) | 2,441 | DW | US Gov Public Domain | USACE HEC-RAS 6.x Examples (`RasExamples.extract_project("Chippewa_2D")`) | `f6340964...3ca69d8` |
| **BaldEagle** (`p06`) | 5,391 | DW | US Gov Public Domain | USACE HEC-RAS 6.x Examples (`RasExamples.extract_project("BaldEagleCrkMulti2D")`) | `2c961a9d...667afe76` |
| **BaldEagle** (`p19`) | 5,391 | SWE-ELM | US Gov Public Domain | Same (`BaldEagleCrkMulti2D`) | `e16dd93b...943c2285` |
| **BaldEagle** (`p01`) | 5,391 | DW + Breach | US Gov Public Domain | Same (`BaldEagleCrkMulti2D`) | `a62541bd...29888b6` |
| **Muncie_v7** (`p01`) | 7,257 | SWE-ELM | US Gov Public Domain | USACE HEC-RAS 2025 Examples (`https://s3.hecdev.net/ras-public-examples/globalmanifest.json`, `Muncie 2025`) | `500336aa...61c6bdf4` |
| **Tuolumne_v7** (`p01`) | 25,462 | SWE-ELM | US Gov Public Domain | Same (`Tuolumne River`) | `3f9d53c8...110656a4` |
| **Tuolumne 25k** (`.r2r.h5`) | 25,462 | Mode 2b | US Gov Public Domain | Same (`Tuolumne River`, migrated via `ras_commander.ras8`) | `138b470c...3b695fe` |
| **Kalamazoo** (`p52` / `p44`) | 48,124 | SWE-ELM / DW / 32-storm fork / Mode 2b | CC0 1.0 (USGS) | USGS ScienceBase [doi:10.5066/P13CPA5B](https://doi.org/10.5066/P13CPA5B) | `p52`: `88dd0203...a1e8ee5` · `p44`: `fef4ba93...6b80c230` · `.r2r.h5`: `9b5355d5...88dbe23` |
| **Amite WA2** (`p01`) | 138,005 | DW | US Gov Public Domain | FEMA Region 6 eBFE HUC8 `08070202` (`RasEbfeModels.organize_amite()`): `https://ebfedata.s3-us-west-2.amazonaws.com/08070202_Amite/Models/Input.zip` + `Output/WA2.zip` | `51420382...1da3c684` |
| **UPGU3** (`p01`) | 292,381 | DW | US Gov Public Domain | FEMA Region 6 eBFE HUC8 `12100201` (`RasEbfeModels.organize_upper_guadalupe()`): `https://ebfedata.s3.amazonaws.com/12100201_UpperGuadalupe/12100201_Models.zip` | `af316611...78d7c74` |
| **MIDG02** (`p01`) | 507,853 | SWE-ELM / DW / 291-storm campaign / Mode 2b | US Gov Public Domain | FEMA Region 6 eBFE HUC8 `12100202`: `https://ebfedata.s3.amazonaws.com/12100202_MiddleGuadalupe/12100202_Models.zip` | `SWE`: `9d6ce5c3...2ab8bd0` · `DW`: `44956ebf...7ed32969f3` · `base`: `c74f3b23...1c2698a` |
| **Galveston** (`GalIsWGalBay`) | 533,639 | SWE-ELM / Mode 2b | US Gov Public Domain | FEMA Region 6 eBFE HUC8 `12040204`: `https://ebfedata.s3.amazonaws.com/12040204_WestGalvestonBay/12040204_Models.zip` | `24a3a66a...43fffde39` · `.r2r.h5`: `eb25945d...aca51bd7` |
| **DMF_1** (`p01`) | 980,635 | Reference scaling / kill-test | US Gov Public Domain | FEMA Region 6 eBFE HUC8 `12050004`: `https://ebfedata.s3-us-west-2.amazonaws.com/12050004_DoubleMountainForkBrazos/Models/DMF1.zip` | — |
| **EastGalvBay** (`p08`) | 1,133,288 | DW | US Gov Public Domain | FEMA Region 6 eBFE HUC8 `12040202` (`RasEbfeModels.organize_east_galveston_bay()`): `https://ebfedata.s3.amazonaws.com/12040202_EastGalvestonBay/12040202_Models.zip` | `39f72c24...f6cbdb7a` |
| **Guadalupe 5.37M** | 5,365,818 | DW / Mode 2b (1-area & 10-area) | Derived from US Gov Public Domain | Deterministic merge of `UPGU1–4` (`12100201`) + `MIDG01–06` (`12100202`) via `benchmarks/reproduce_corpus.py merge-guadalupe` | `.r2r.h5`: `b6d206d8...cff800f83` · `10areas.r2r.h5`: `c85ff615...81fb68b8` · legacy `Node Index 1..152`: `e7c2d1b9...61254af` |

Full 64-character SHA-256 digests are stored in [`benchmarks/corpus_manifest.json`](../../benchmarks/corpus_manifest.json).

### Important Note on Guadalupe 5.37M `Node Index`

Earlier ad-hoc merge scripts (`build_guad_5m.py` / `build_huc8_combined.py`) wrote `Node Index = nid + 1`
(`1..152`) on the 152 Normal Depth boundary datasets instead of `Node Index = 1` (the 1-based row
index of the single 2D flow area in `Geometry/GeomPreprocess/Node Info/Node Attributes`). In native
HEC-RAS 7.0.2, `Node Index = 2..152` silently closed 151 of the 152 outflow lines.

- **`benchmarks/reproduce_corpus.py merge-guadalupe` writes `Node Index = 1` by default**, keeping
  all 152 outflow lines active (matching the `guad-dw-20m-nodeidx1` OCI baseline and Mode 2b
  `guadalupe_537m.r2r.h5`).
- Pass `--legacy-node-index-bug` **only** if you explicitly need to recreate the legacy `v0.6.0`
  pre-solve HDF5 digest (`e7c2d1b962474532fa48188f1f7531c24b62cc6d50b6d557922f9e72b61254af`) for
  historical regression comparison.

### Deterministic 323-Storm Campaign Suite

All 291 MIDG02 storms (`atlas14` 91, `sst` 100, `mc` 100) and 32 Kalamazoo post-warm-up forks
(`warmup32` 32) are deterministically regenerated from seed `20261226` using the embedded NOAA Atlas
14 Vol 11 v2 PFDS intensity table at `(29.310, -97.663)` via:

```sh
python benchmarks/reproduce_corpus.py generate-campaigns --midg02-hdf <path> --out-dir <dir>
python benchmarks/reproduce_corpus.py materialize-storm --catalog <dir>/CAMPAIGN_CATALOG.json \
    --storm-id atlas14_100yr_24h --base-dir <base_dir> --out-dir <out_dir>
```

---

## Bucket B — Zenodo DOI Archive (`Cummins2D`)

| Model | Cells | License | Archive | Why Archived on DOI |
|---|---:|---|---|---|
| **Cummins2D** (Lower Colorado–Cummins, HUC8 `12090301`) | 1,511,766 | CC-BY-4.0 (CLB Engineering Corporation) | `Cummins2D_base_v702.zip` (`2.12 GB`) at Zenodo DOI `10.5281/zenodo.25829787` | Official FEMA HUC8 `12090301` is 1D-only. `Cummins2D` is a lower-detail 200 ft greenfield 2D model built in-house from 100% public US federal/state datasets (USGS 1 m 3DEP DEM, TauDEM breaklines, NLCD 2021, USDA SSURGO, NOAA Atlas 14, adjacent FEMA eBFE Austin-Travis Lakes A10 face transfers). Archiving the single canonical pre-solve base bundle enables instant bit-identical benchmark reproduction without multi-hour GIS/mesh preprocessing. |

To rebuild the full greenfield 2D workflow from scratch using RAS Commander public APIs, see
`ras-commander/examples/240_greenfield_2d_model_builder.ipynb`.

To download and verify `Cummins2D` and derive the DW (`30 s, 3 h`), SWE (`2 s, 10 m`), and Mode 2b
(`.r2r.h5`) variants from the single canonical Zenodo base bundle:

```sh
python benchmarks/reproduce_corpus.py fetch-cummins --url <zenodo_url> --out-dir <dir>
```
