# 1D preprocessing handoff

## 2026-12-01 discovery checkpoint

- Branch `prep/1d-bundle` starts at `88b63835aff2707573554ccabadff382489d610b`. validation host checkout is `D:\CLB-Dev\fast-unsteady\preprocess-1d`. validation host scratch is `the configured working directory`.
- Reuse the experimental plan compiler for its established p04 profile and serialization rules. Retained 7.0.2 comparison covers 85 datasets and both sidecars with refreshed geometry. [Existing qualification](../../pure_rust_plan_precompute/VALIDATION.md#stock-hec-example-qualification)
- Coordinate with the active `feat/1d-xs-htab` geometry branch. Plan-stage work consumes qualified geometry and does not recreate the HTAB or XSEC hydraulic calculations. Compare the three target caches independently before claiming a cold-start chain. [Geometry branch record](https://github.com/gpt-cmdr/ras-commander-fast-preprocess/blob/3acdceac5514d58ffa6ccca3f4d3f090865c5d47/docs/status/workstream-d1-xs-htab.md)
- The validation host interactive task ran six API captures, covering an authored-cache start and a refreshed-cache start for each plan. Its process and file traces are under `native01`. The artifact-level comparison and stage timing analysis are in progress.

## Native profile checkpoint

Measurements use the RAS Commander APIs on the validation host, Windows HEC-RAS 7.0.2 and one configured core. `Ras.exe` SHA-256 is `1681d635f2fb681a17b24d26e2237dcd70ed58a88458c5e3bd87d84defe0bac5`. The observed intervals include native process startup and are bounded by sampling. `CompletePreProcess` overlaps RasPlotDriver. The bridge notice was acknowledged by the API's owned dialog watchdog. API wall excludes copying and lock wait. Stock geometry means the geometry files distributed with the example or, for 3ReachUnsteady, no initial geometry HDF.

| Plan | Stock / refreshed preprocess API (s) | Stock / refreshed CompletePreProcess observed (s) | Stock / refreshed RasGeomPreprocess observed (s) | Stock native full API (s) |
|---|---:|---:|---:|---:|
| JunctionHydraulics p03 | 13.665 / 4.822 | 4.958 / 1.215 | 0.316 / 0.062 | 37.006 |
| JunctionHydraulics p04 | 7.344 / 5.913 | 2.702 / 1.641 | 0.068 / 0.062 | 16.630 |
| 3ReachUnsteady p02 | 6.591 / 4.851 | 2.422 / 1.285 | 0.190 / 0.096 | 20.362 |

The native solver had a visible PID before teardown in all six samples. JH p04 stock and 3R p02 refreshed temporary HDFs contain a Results group and were excluded as pre-solve HDF oracles. The selected JH p03 stock, JH p04 refreshed and 3R p02 stock artifacts have no Results group, no final plan HDF and complete Event Conditions. Native timing records are under `native01` and `native-full01`. The task was unregistered after both runs.

## Rust plan assembly checkpoint

`fast-unsteady-prep` consumes authored files and an explicit completed 7.0.2 geometry cache. It adapts the plan precompute prototype's boundary, execution and metadata rules and uses the existing fast-unsteady HDF image and encoder. It validates the supported authored revisions and cache node order, then reopens the assembled bundle and runs the solver capability gate before publishing the new directory.

| Plan | Sidecars | Pre-solve HDF datasets | L1 results datasets / attributes | Rust prep / solve / combined median (s) |
|---|---|---:|---:|---:|
| JunctionHydraulics p03 | both bytewise | 85/85 | 48/48, 24/24 | 0.035 / 0.030 / 0.065 |
| JunctionHydraulics p04 | both bytewise | 85/85 | 48/48, 24/24 | 0.036 / 0.030 / 0.068 |
| 3ReachUnsteady p02 | both bytewise | 87/87 | 48/48, 24/24 | 0.043 / 0.036 / 0.080 |

Seven new-process repetitions per case are retained under `rust02`. The HDF comparison covers payload bytes, datatype encodings and storage layouts. Native processing time and the authored project path are the two recorded attribute differences. The solver uses computed initial conditions and HEC-RAS 7.0.2's Intel libm. The matrix cites the existing 1-core native result oracles. The Rust timings above start with a ready geometry cache. Geometry regeneration is a separate measurement.

## Dependency freshness

The workspace retains `hdf5-reader` 0.12.1, the version shared with the base solver. Its 0.13.0 release changes the HDF5 core and cache dependencies. The current work already uses the stable typed read APIs and verifies the actual encodings independently. Keep the workspace pin and run the full fixture comparison before a reader update. The new crate uses `sha2` 0.10.9 for authored-input fingerprints, matching the experimental compiler. RustCrypto's 0.11 line moves to Digest 0.11 and changes backend and feature configuration. It adds no functionality required for these one-shot fingerprints. Keep the tested version here. [HDF reader release](https://docs.rs/crate/hdf5-reader/0.13.0) · [RustCrypto SHA-2 changelog](https://github.com/RustCrypto/hashes/blob/master/sha2/CHANGELOG.md)

## Rust geometry table import checkpoint

Built the D1 `xs_htab.rs` command module and its cross-section and HDF crates from `3acdceac5514d58ffa6ccca3f4d3f090865c5d47`, through a small validation host probe workspace. The full geometry workspace requires a separate terrio checkout. The probe omits that unrelated dependency and uses the unchanged D1 engine and export code. Rust regenerated all 27 specified datasets per case from the qualified geometry and authored geometry text. A diagnostic replay used the upstream Python writer first. The final chain imported the same native-layout arrays directly into the Rust plan HDF.

| Plan | D1 datasets imported | HDF parity after import | Result parity | D1 process / Rust prep / Rust solve / combined median (s) |
|---|---:|---:|---|---:|
| JunctionHydraulics p03 | 27 | 85/85 | L1 | 0.072 / 0.068 / 0.037 / 0.172 |
| JunctionHydraulics p04 | 27 | 85/85 | L1 | 0.059 / 0.047 / 0.030 / 0.136 |
| 3ReachUnsteady p02 | 27 | 87/87 | L1 | 0.054 / 0.052 / 0.032 / 0.139 |

The final comparison uses fresh local native full runs and confirms both sidecars, all typed HDF datasets and 48/48 result datasets plus 24/24 nonvolatile summary attributes per plan. Native `RasUnsteady.exe` is `5d9efa539681a5f80830c1c4bdee43c686bb5aa22deb2e783ad2858e7e07c95f`; native `RasGeomPreprocess.exe` is `0b994adec51534939348987cd57a84e9a6d748daafb7b2ab1d732fd86096c7d6d`. `rust-chain01` holds seven process timings per case and the strict qualification. Total is the median of each complete chain. `negative01` verifies refusal for changed authored flow, old cache, wrong geometry, existing output and an invalid table path.

The Rust chain starts from a qualified 7.0.2 geometry HDF. The sibling tables kernel runs during the 0.136–0.172 s chain. The legacy geometry upgrade and compiled connectivity groups still require the upstream cache producer. The native full times above start with stock geometry and include API supervision and native postprocessing.

## Verification and handoff

- The workspace formatted, built, and tested on the validation host using the stable MSVC toolchain. Default, faer and MKL Clippy checks passed with warnings denied. The existing single-core P1 plan, variant and captured-solve tests used their real fixture paths and passed. The no-FMA guard reported zero instructions in 365,919 scanned.
- Reproduce the strict plan and solve comparisons with `harness/qualify_prep.py`, passing the existing experimental bundle comparator and Intel math DLL. The validation host work folder retains `profile_1d.py`, `native_full.py`, `qualify_rust_chain.py` and the small probe workspace for the geometry replay.
- Geometry handoff for D1. Both split profiles and the 3ReachUnsteady confluence now pass with its 27 Rust-computed geometry datasets. The legacy-to-7.0.2 cache conversion and compiled connectivity remain the upstream dependency for a cold chain. The plan assembler can accept that cache through the existing geometry argument.

## Round 2 first text-only runs

The 7.0.2 1-core native solver finished nine runs from copies containing only the selected `.prj`, `.p##`, `.g##` and `.u##` files. validation host `preprocess-1d/native-cold01` retains each result, native stage trace and API wall time. The dedicated interactive task was unregistered after the queue exited successfully. The Rust implementation uses `ras-preprocess-xs` at the D1 geometry branch revision `3acdceac`, and compiles the solver-facing HDF from authored text using the existing Rust HDF encoder. The upstream geometry thread received a request to confirm ownership of the text-to-HDF writer and connectivity. Its published D1 code handles the 27 hydraulic datasets. No solver connectivity producer was found in its published branches. The Linux ELF locates `rtable_skyline_` at `0x98f870`, `rtable_node2ics_` at `0x990170` and `ibc_to_node2ics_` at `0x4cd6f0`. The independent 7.0.2 HDFs establish the write-side schema.

| Plan | Input | Native full API (s) | Rust prep / solve, first sample (s) | Result |
|---|---|---:|---:|---|
| JunctionHydraulics p03 | Four authored text files | 15.232 | 0.036 / 0.097 | L1 |
| JunctionHydraulics p04 | Four authored text files | 15.915 | 0.039 / 0.028 | L1 |

Both cases reproduce all 27 geometry kernel datasets. validation host `cold-rust01` retains the first outputs and HDF comparisons. These measurements precede the native skyline packing refinement and repeated process timing.

## Round 2 cold qualification

Each native case started from four text files in its own folder. The comparison uses Windows HEC-RAS 7.0.2 October 2026 with one core on the validation host. The result metric is 48/48 bitwise unsteady datasets and 24/24 bitwise nonvolatile summary attributes on each plan. Rust initializes the stages from the generated bundle. The P1 rows use this branch's solver. The six P2 rows use `p2/control-network` at `babc3adc609b44d4463eec89519f0c9a55d6c1f3`, with linked oneMKL 2026.1 for the two PARDISO rows. All rows use the fixture's Intel libm for parity.

| Plan | Geometry payloads exact | Native prep / solve / total (s) | Rust prep / solve / total (s) | Native full API (s) |
|---|---:|---:|---:|---:|
| JunctionHydraulics p03 | 66/67 | 4.933 / 0.476 / 5.409 | 0.039 / 0.030 / 0.069 | 15.232 |
| JunctionHydraulics p04 | 66/67 | 5.613 / 0.246 / 5.859 | 0.038 / 0.028 / 0.067 | 15.915 |
| 3ReachUnsteady p02 | 68/69 | 5.179 / 0.189 / 5.368 | 0.047 / 0.035 / 0.082 | 14.215 |
| ModPulsRoutingTes p06 | 65/65 | 6.819 / 2.023 / 8.842 | 0.591 / 0.228 / 0.819 | 18.676 |
| MixedFlow p02 | 62/63 | 4.637 / 3.638 / 8.276 | 0.158 / 0.272 / 0.428 | 18.241 |
| Net3 p04 | 66/67 | 4.883 / 2.146 / 7.029 | 0.047 / 0.044 / 0.091 | 16.654 |
| JunctionHydraulics p04 PARDISO | 66/67 | 5.436 / 0.639 / 6.076 | 0.040 / 0.266 / 0.306 | 15.456 |
| 3ReachUnsteady p02 PARDISO | 68/69 | 4.877 / 0.524 / 5.401 | 0.043 / 0.286 / 0.329 | 14.959 |
| JunctionHydraulics p04 LPI | 66/67 | 14.057 / 0.400 / 14.457 | 0.038 / 0.030 / 0.069 | 24.978 |

Native prep is the observed interval from `Ras.exe` launch to the selected plan's `RasUnsteady.exe` launch. Native solve is the lifetime observed at roughly 40–100 ms sampling resolution. Each is one measurement. The full native API wall also includes launcher supervision and postprocessing. Rust reports medians from seven fresh processes per case, with one Rayon preprocessing worker and a one-core solve. Total is the median of the paired sum. Other validation host work ran concurrently. See `preprocess-1d/native-cold01` and `preprocess-1d/qualified-cold01-p1` and `qualified-cold01-p2` on the validation host for input and executable digests, timings, per-dataset verdicts and traces.

Native SHA-256 fingerprints remain `1681d635f2fb681a17b24d26e2237dcd70ed58a88458c5e3bd87d84defe0bac5` for Ras.exe, `5d9efa539681a5f80830c1c4bdee43c686bb5aa22deb2e783ad2858e7e07c95f` for RasUnsteady.exe and `0b994adec51534939348987cd57a84e9a6d748daafb7b2ab1d732fd86096c7d6d` for RasGeomPreprocess.exe.

Both sidecar files match byte for byte in all nine cases. All emitted geometry layouts match. The single differing payload in each synthetic-cutline case is the unrounded cross-section polyline position. ModPuls uses authored cutlines and matches all 65 emitted datasets. Each cache also has 15 RAS Mapper datasets outside the solver image. Those datasets cover interpolation surfaces, orthogonal vectors, bank and edge lines and the display calibration table.

### Geometry and dependency ownership

The cold command calls the D1 `ras-preprocess-xs` kernel pinned at `3acdceac5514d58ffa6ccca3f4d3f090865c5d47`. The geometry owner has the scope and interface request. Its published branch still supplies the hydraulic computation and accepts prepared geometry inputs. The solver-facing text adapter, schema and connectivity in this branch fill that input gap for the bounded plans. The validation host build uses a local mirror of the same pinned revision. Authenticated Git access to the private sibling repository is required on a fresh build host without the mirror.

The upstream D1 source mandates Rust 1.90 and pins `hdf5-reader` 0.10.1. This workspace keeps its established 0.12.1 reader, and cold qualification exercises both versions. The upstream 0.13.0 release changes HDF core and cache dependencies. It does not remove the D1 pin and was left out of the parity run. Rayon resolves to 1.12.0 with Rust 1.80 compatibility and no changes needed to D1's parallel iterator calls. SHA-2 stays on 0.10.9. Its 0.11 API and backend changes do not improve the authored-input digest check. [D1 revision](https://github.com/gpt-cmdr/ras-commander-fast-preprocess/tree/3acdceac5514d58ffa6ccca3f4d3f090865c5d47) · [HDF reader 0.13.0](https://docs.rs/crate/hdf5-reader/0.13.0) · [Rayon releases](https://docs.rs/crate/rayon/1.12.0/source/RELEASES.md) · [RustCrypto SHA-2 changelog](https://github.com/RustCrypto/hashes/blob/master/sha2/CHANGELOG.md)

### Verification

validation host MSVC Rust 1.100.1 passed formatting, default/faer/MKL Clippy with warnings denied, and release workspace tests. The P1 plan tests used the real fixture paths, all nine P1 regression variants were bitwise, and the captured-skyline oracle ran. The no-FMA scan found zero FMA instructions in 365,822 P1 solver instructions and zero in 379,200 P2 solver instructions. The three cache-backed regressions still pass the strict typed HDF and bytewise sidecar comparator. A changed authored plan was rejected before output publication. The cold harness checks both sidecars, the geometry payload and layout inventory, and whole-file result L1. See [the cold qualification harness](../harness/qualify_cold_prep.py).

## Round 3 internal-boundary topology and inline HTAB checkpoint

All nine Windows HEC-RAS 7.0.2 October 2026 runs started from copies containing only the selected project, plan, geometry and unsteady-flow text files. validation host `preprocess-1d/native-structure01` retains the final results, fresh geometry HDFs, sidecars and process timing receipts. The interactive task was unregistered after the queue finished. The runs used one core and skyline. The geometry preprocessor SHA-256 is `0b994adec51534939348987cd57a84e9a6d748daafb7b2ab1d732fd86096c7d6d`.

| Plan | Native prep / solve observed (s) | Native full API (s) | Rust topology payloads | Rust auxiliary HTAB rows |
|---|---:|---:|---:|---:|
| Overflow p01 | 5.818 / 0.827 | 19.224 | 18/18 | 102/102 |
| Overflow p02 | 3.772 / 0.860 | 13.455 | 18/18 | 102/102 |
| Overflow p06 | 6.232 / 1.235 | 19.611 | 18/18 | 102/102 |
| Overflow p07 | 5.941 / 0.832 | 16.725 | 18/18 | 102/102 |
| JunctionHydraulics p01 | 22.228 / 0.705 | 34.731 | 18/18 | — |
| JunctionHydraulics p02 | 29.606 / 0.381 | 39.932 | 18/18 | — |
| 3ReachUnsteady p01 | 44.288 / 1.500 | 57.462 | 18/18 | — |
| UnsteadyEncroachment p02 | 21.746 / 1.135 | 33.752 | 18/18 | — |
| Beav_Culvert p01 | 7.751 / 1.055 | 19.287 | 18/18 | — |

The Rust timings for table construction in the release regression test were 58–230 µs for topology and 98–211 µs for the Overflow auxiliary HTAB. These are in-process measurements for individual routines. The native stage windows are sampled process lifetimes. The full API times also include monitoring and postprocessing.

The validation host Linux 7.0.1 image inventory includes the unstripped `RasUnsteady` ELF and no `RasGeomPreprocess` executable. Windows 7.0.2 uses a separate `x64/RasGeomPreprocess.exe`. The Linux symbols locate `ibc_to_node_` at `0x4cc960`, `ibc_to_node2ics_` at `0x4cd6f0`, `rfamrc_read_htab_` at `0x97f310`, `hdf_write_ib_famrc_` at `0xac5250` and `rtable_cvar_xs_htab_` at `0x98b870`. The write-side table checks compare against the fresh Windows outputs. The test build combines `prep/1d-bundle` and `p2/structures` at `efa6f2848941fa4754dc17f61b2deb98a8e858b5` locally.

The qualified scope at this checkpoint is the internal-boundary topology and the Overflow auxiliary HTAB. Bridge and culvert rating-family generation and the cold structure solves are open. The P2b reference uses computed initial stages for the three junction plans and native initial stages for the four Overflow runs, UnsteadyEncroachment and Beav_Culvert. Cold end-to-end qualification therefore also requires closing the initialization gap.

## Round 3 Overflow preparation and solver replay

The four Overflow plans now compile from their four text files. Both sidecars and 80 of 81 emitted geometry datasets match the cold native reference on each plan. The matching payloads include every emitted structure, gate, internal-boundary and hydraulic property table. All 81 dataset layouts match. The differing payload is the unrounded default cross-section polyline. The three structure centerline datasets and the existing 15 Mapper display datasets are outside the emitted solver image.

The following measurements use HEC-RAS 7.0.2 October 2026, one core, skyline, and the local `p2/structures` merge at `efa6f28`. Each Rust solve used the native initial-stage oracle. The prep command only read the four authored text files.

| Plan | L1 result datasets / summary attributes | Native prep / solve / combined observed (s) | Rust prep / solve / combined median (s) |
|---|---:|---:|---:|
| Overflow p01 | 54/54, 24/24 | 5.818 / 0.827 / 6.645 | 0.050 / 0.047 / 0.098 |
| Overflow p02 | 54/54, 24/24 | 3.772 / 0.860 / 4.633 | 0.040 / 0.043 / 0.083 |
| Overflow p06 | 54/54, 24/24 | 6.232 / 1.235 / 7.467 | 0.054 / 0.058 / 0.115 |
| Overflow p07 | 54/54, 24/24 | 5.941 / 0.832 / 6.773 | 0.040 / 0.044 / 0.088 |

The Rust medians are from seven fresh process pairs with one Rayon preprocessing worker. The retained receipt is `preprocess-1d/qualified-inline01/matrix.json` on the validation host. The harness labels these rows as native-stage replays. Run without `--native-initial-stages` to gate a fully independent computation. Native preprocessor and solver hashes are recorded above.

The Windows preprocessor's HDF family metadata occurs in PE function ranges beginning at `0x14027eb10`, `0x140427f60`, `0x140429e70` and `0x14042b5c0`. These ranges locate the schema and I/O. The Linux `rfamrc_htab_` calls `rfamrc_read_htab_` to ingest existing HDF data. The retained `family_probe01.txt` records 51 ranges per crossing in the native files, with 787, 832, 832, 860 and 811 packed rows across the five distinct families. The remaining port is the adaptive discharge and tailwater sampling and the steady crossing hydraulics that supply those ordinates.

The direct HDF reader calls still use `hdf5-reader` 0.12.1. The public 0.13.0 release on 2026-11-11 updates the core and caching dependencies. The required typed reads and raw payload comparisons work on the current pin. The pinned D1 revision already exports the required HTAB and reach-cell evaluators. Dependency manifests and the lockfile are unchanged. [Reader release](https://docs.rs/crate/hdf5-reader/0.13.0)

The final regression also used the original plan bytes from the example archive. All four stock replays matched the same 54/54 results datasets, 24/24 summary attributes and 80/81 geometry payloads. Their prep and solve combined medians were 0.081, 0.077, 0.077 and 0.079 s. The corresponding receipt is `qualified-inline-stock01/matrix.json`. The three P1 text-only regressions, release workspace tests, P1 captured solves and all nine P1 variants passed. Default, faer and MKL Clippy passed with warnings denied. The merged release solver had zero FMA-family instructions in 412,483 scanned.

## Round 3 computed Overflow startup

The local merge of `prep/1d-bundle` at `feca7a6d8eee66f538544e515112b0294ff9564c` and `p2/structures` at `aebf530b8f7ea49d1ea71dbeecad207bd4541629` reached **cold whole-file L1** on all four Overflow plans. Rust starts with only the four original text files and computes its own initial stages. The seven fresh-process runs per plan use one Rayon preprocessing worker and the single-core skyline solver. The reference is Windows HEC-RAS 7.0.2 October 2026, one core, skyline, with the executable hashes recorded above. Both sidecars remain bytewise. All 81 emitted geometry dataset layouts match and 80 payloads match. The difference is the unrounded default section cutline coordinates.

| Plan | Result datasets / nonvolatile summary attributes | Native prep / solve / total observed (s) | Native full API (s) | Rust prep / solve / total median (s) |
|---|---:|---:|---:|---:|
| Overflow p01 | 54/54, 24/24 | 5.818 / 0.827 / 6.645 | 19.224 | 0.052 / 0.049 / 0.101 |
| Overflow p02 | 54/54, 24/24 | 3.772 / 0.860 / 4.633 | 13.455 | 0.042 / 0.044 / 0.087 |
| Overflow p06 | 54/54, 24/24 | 6.232 / 1.235 / 7.467 | 19.611 | 0.042 / 0.043 / 0.084 |
| Overflow p07 | 54/54, 24/24 | 5.941 / 0.832 / 6.773 | 16.725 | 0.042 / 0.044 / 0.084 |

Reproduce with `harness/qualify_cold_prep.py` using `structure-stock01` and `native-structure01`. The output under validation host `preprocess-1d/qualified-inline-computed01` records the executable and input hashes, per-run comparisons, timing samples and `cold_l1=true` for all four plans.

The computed-start merge passed formatting, default/faer/MKL Clippy with warnings denied, release workspace tests, the P1 capture gate and all nine P1 variants. Its no-FMA check found zero instructions in 424,486 scanned. Three earlier P1 text-only bundles and the six P2 control-network bundles also passed their strict geometry, sidecar and result checks with the round 3 preprocessor.

### Crossing rating-family discovery

Fresh native repeats on JunctionHydraulics p01 and Beav_Culvert p01 reproduced all eight `Info` and `Values` datasets bitwise. Their full API wall times with the observer were 40.227 s and 13.165 s. The receipts are in `family-capture02`. The observer attached to owned descendants of the RAS Commander launch and its scheduled task was unregistered after completion.

In the Windows geometry binary, the JunctionHydraulics run reports family progress from routines beginning at `0x14013e2e0`, `0x14031d6c0`, `0x14025c480` and `0x1402e8c70`. The Beav_Culvert run reached the progress call in `0x14025c480`. The same capture reaches the family writer at `0x140427f60` three times for JunctionHydraulics and once for Beav_Culvert. This locates the numerical producer and the output serializer independently. Across three of the five distinct native families, multiplication by one inferred binary32 increment reproduces all first 34 nonzero free-flow discharges. Two bridge families switch grids after 24 nonzero ordinates, and the same rule hits 19 and 16 of those 24 ordinates. Continue from the discharge scale and grid transitions before porting the steady crossing evaluations.

A follow-up at the culvert-family driver captured a control fraction of `0.14 + ((0.96 - 0.14) * i) / 50`, with each operation rounded in binary32. This evaluation matches all 50 samples for JunctionHydraulics p01 and all 39 captured samples for Beav_Culvert p01. The JunctionHydraulics culvert driver also selects one quarter of its first nonzero free-flow discharge, producing 2.128443 cfs. The fraction is an intermediate input to the evaluator. The conversion to curve ordinates still requires the crossing calculation. See the owned validation host `family-capture03` receipts and `family_control_grid_check.py`. The observer task was unregistered.

The five crossing plans still need Rust rating-family generation and a cold end-to-end comparison. Their internal-boundary topology remains bitwise. The prep branch stays based on `c8aa0c4`; both solver merges were local.

## Round 4 crossing qualification

The local integration build pairs `prep/1d-bundle` at `417904f` with
`p2/structures` at `423f61d5f12d38b9206a922ee66c29e0fb8e3595`.
The local merge is `c4559217604a33c70ae58c43d74fbe6022955ea3`.
It reran cold Overflow p01, p02, p06 and p07 at whole-file L1. Paired
Rust prep-and-solve medians were 0.084, 0.079, 0.075 and 0.076 s,
respectively, across seven fresh processes. The reference is Windows
HEC-RAS 7.0.2 October 2026 on the validation host, one core, skyline, with the native
executable fingerprints recorded above.

All five crossing plans also reach whole-file L1 with computed initial
stages when Rust reads the retained P2b native pre-solve bundles. Each
matches all 24 nonvolatile summary attributes. The table gives the
native cold full API wall time and the median of seven Rust solve
processes on those ready bundles. Evidence is in validation host
`preprocess-1d/round4-warm-crossing` and `qualified-inline-round4`.

| Plan | Bitwise result datasets | Native cold API (s) | Rust solve from native bundle (s) |
|---|---:|---:|---:|
| JunctionHydraulics p01 | 57/57 | 34.731 | 0.041 |
| JunctionHydraulics p02 | 57/57 | 39.932 | 0.038 |
| 3ReachUnsteady p01 | 57/57 | 57.462 | 0.037 |
| UnsteadyEncroachment p02 | 51/51 | 33.752 | 0.061 |
| Beav_Culvert p01 | 51/51 | 19.287 | 0.084 |

The new curve comparator checks typed ranges, every discharge and
headwater ordinate, and family metadata. It passed the cold native
repeats for all three JunctionHydraulics p01 families and the
Beav_Culvert p01 family. It is part of the cold qualification gate.
An independently perturbed native copy changed one submerged headwater
by one ULP. The comparator flagged that curve and column. All eleven
families in the ready native bundles matched the cold geometry references.

The `write_crossing_tables` Rust example repacked 561 supplied native
curves, including both arrays and all family attributes. Results by case
were JH01 153/153, JH02 153/153, 3R01 153/153, UE02 51/51 and
CU01 51/51. The check reassembles `Info` from the curve vectors and
exercises the Rust HDF encoder from those native ordinates. Reports are in
`preprocess-1d/round4-curve-writer` on the validation host.

The geometry thread's published prototype at `bd51ecb` supplies bridge
and culvert grid arithmetic and the earlier inlet coefficient work.
Its C1 status and the RAS Commander archaeology note
`2026-11-29-1d-structures-native-7.0.2.md` record the coefficient tests.
The later `2026-12-01-1d-culverts-multiple-openings-7.0.2.md` records
range, outlet and submerged controls. The Linux 7.0.1 symbols
`c_inlet_` (0x43c900), `c_ic_eq_` (0x43c840), `c_outlet_` (0x443870),
`b_yarnel_` (0x431620) and `b_co_` (0x4120d0) give the inner hydraulic
routine map. The ELF includes a family read path. The Windows
RasGeomPreprocess routines provide the family production path and
the binary32 operation order exercised in the inlet check.

The owned Windows 7.0.2 trace at `family-capture04/JH01.json`
contains 93,190 positive-flow inlet evaluations. Run
`cargo run --locked --release -p fast-unsteady-prep --example qualify_culvert_inlet -- PATH`.
It matches the normalized discharge and inlet energy bitwise for all
61,824 unsubmerged, 8,875 transitional and 22,491 submerged evaluations.
The trace supplies barrel area, selected coefficients, and the native
critical depth and velocity head where used. The proof is at the inlet
equation boundary. Outlet control, group allocation, and the conversion
to the crossing headwater remain part of the cold generation work.

From the measured range anchors, the `bd51ecb` Rust generator replay
reproduced 51/51 free-flow discharges each for Fall River Upper Reach
10.1 and Lower Reach 9.55 in JH01. The range anchors and accepted prefix
came from the native trace. Evidence is in `family-capture04` and the
`round4-grid-prototype` probe.

The denser Beav_Culvert observer exceeded eight minutes in geometry
preprocessing. Its owned process was stopped. A capped repeat finished
the native run but missed the geometry process before it exited. These
attempts added no Beav_Culvert inlet samples. The gated observer also
yielded no usable sample. The observer tasks were unregistered.

The text-only qualification attempt returned exit 3 for each of JH01,
JH02, 3R01, UE02 and CU01 at the unqualified authored-plan check. The
reports are in `preprocess-1d/round4-cold-crossing-attempt`. These plans
still need the coupled bridge and culvert point evaluations, adaptive
submerged curves and their integration with authored geometry and plan
preparation before cold parity and Rust end-to-end timings can be reported.

The local merge passed formatting, default/faer/MKL Clippy, the captured
solve gate, the nine P1 variants, and the 18 topology payload comparisons
for all five crossing plans. The release solver scan found zero FMA
instructions in 467,170. The dependency review covered the pinned
D1 kernel and the `hdf5-reader` 0.12.1 and 0.10.1 decoders. The newer
0.13.0 reader changes HDF5 core and cache dependencies. The existing
pins cover the HDF5 operations used here. The curve harness uses the
available h5py 3.16.0. [Reader release](https://docs.rs/crate/hdf5-reader/0.13.0) · [h5py release](https://docs.h5py.org/en/3.16.0/whatsnew/3.16.html)
