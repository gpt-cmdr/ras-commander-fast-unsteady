# Finite-difference 1D integration, round 2

## Merge checkpoint

The integration starts at 0edd330f9bdf35212e62da9d71a037a12692dcc3. The following snapshots were fetched and pinned on December 1, 2026.

| Branch | Snapshot | Local merge |
|---|---|---|
| p2/structures | 423f61d5f12d38b9206a922ee66c29e0fb8e3595 | 708c8de |
| p2/storage-lateral | dc30718ae7981e45a33163a15f3ee008858f7925 | 0045d4c |
| prep/1d-bundle | 417904fdcc59ead55015e8840bd3fabd66911f42 | c3d3428 |

The structures snapshot incorporates P2a through 5e20d5d. The P2a merge preserves that integration and applies the remaining LatMultXS submerged and reverse flow change. Conflict resolution retains the integration branch's mixed-flow startup, flow distribution at time zero and geometric-mean math backend alongside the structure startup, pool residual and lateral-flow paths. Boundary, lateral and pool volume accounting share one initialization-step call.

The validation host clone and qualification receipts are under `the configured working directory`. The qualified source commit is 9015fa4bf6c3da280e99eebcf0105bdeb09d96ed.

## Qualification checkpoint

Native HEC-RAS 7.0.2 October 2026 ran on the validation host through RAS Commander at one core. The retained native unsteady executable SHA-256 is 5d9efa539681a5f80830c1c4bdee43c686bb5aa22deb2e783ad2858e7e07c95f. The qualified release Skyline SHA-256 is a95ab7319beb5f4cf6f858386c1339808a456baaa4a4266dbbaa19cb160841cb.

- Format, release tests and Clippy passed on default, faer and linked MKL. The MKL-only binding tests and Clippy and the all-feature Clippy run also passed. The P1 variants and six capture-oracle systems passed with both Intel and Rust math. The no-FMA scan found zero instructions in 473,751 Skyline and 476,116 linked-MKL disassembly lines.
- All 19 P2a cases reached whole-file L1. Stock LatMultXS with native initial stages and flows matched 1,036/1,036 packed matrices, right-hand sides and solution vectors bitwise.
- The earlier nine P2b plans retained L1 with native stages and reached L1 with computed stages. Inline_3Gates p01 and IBStageFlowTest p01 reached L1 with native initial stages. RAS Commander reopened the nine earlier result HDFs using all six checked readers.
- All earlier cache, D1-table import, cold preparation, sidecar and negative-path checks passed. Four more text-only Overflow plans reached L1 with computed starts. Each matched both sidecars, all 81 emitted geometry layouts and 80 geometry payloads. The unrounded default cross-section polyline differs. The comparison accounts for Mapper display datasets omitted from the solver image.
- The merge initially reported a one-float boundary flux difference on five control-network fixture runs. The correction retained float32-per-step accumulation for channel-only plans and retained the qualified handling for pools and prescribed lateral inflows. The full matrix and both capture gates then passed on the same source commit.

### Stock computed-start sweep

Sixteen of 31 stock plans reached whole-file L1, up from nine. The seven additions are Beav_Culvert p01, UnsteadyEncroachment p02, Overflow p01/p02/p06/p07 and Ungaged_area p03. LatMultXS p01 completed with 34 of 85 result datasets bitwise and five initial-stage differences. Fourteen plans refused before writing output. See the [stock refusal ledger](../specs/P2-00-refusal-ledger.md).

### validation host evidence

| Evidence | Path relative to integration-2 |
|---|---|
| Release gates and executable identities | final-gates.ps1, final-gates/, gate-status.txt, binary-hashes.json |
| Previous matrix, cold and cache-based requalification | qualify-matrix.ps1, final/matrix.json, final/cold.json |
| P2a and added P2b comparisons | extra_matrix.py, final-extra/matrix.json |
| LatMultXS packed-system replay | final-extra/capture.json |
| Text-only Overflow | final/cold-inline/matrix.json, final/cold-inline.json |
| Stock sweep and RAS Commander readers | frozen-sweep/index.json, final/ras-commander-open.json |
| Gate exit receipts | qualification-status.txt, combined-timing-status.txt |

Dependency manifests and the lockfile match 0edd330. The solver retains hdf5-reader 0.12.1, and the pinned D1 preprocessing crate retains its 0.10.1 reader. The hdf5-reader 0.13.0 release of November 11, 2026 changes the core and cache dependencies. An upgrade needs the typed HDF and sidecar checks. [hdf5-reader releases](https://docs.rs/crate/hdf5-reader/0.13.0)

The existing faer 0.24.4 and oneMKL 2026.1.0 pins reproduce their expected comparison levels. Intel released 2026.2 on October 23, 2026, including Schur-complement changes. A oneMKL change needs the existing captured-system and whole-plan checks. [faer releases](https://docs.rs/crate/faer/latest) · [oneMKL release notes](https://www.intel.com/content/www/us/en/developer/articles/release-notes/onemkl/2026.html)

The pinned D1 commit is 3acdceac5514d58ffa6ccca3f4d3f090865c5d47 and still uses Rayon 1.12.0. The authored-input fingerprint path retains SHA-2 0.10.9. SHA-2 0.11.3 was released November 30, 2026 on the separate Digest 0.11 API. A SHA-2 change needs the existing fingerprint and edited-input refusal checks. [Rayon releases](https://github.com/rayon-rs/rayon/blob/main/RELEASES.md) · [SHA-2 changelog](https://github.com/RustCrypto/hashes/blob/master/sha2/CHANGELOG.md)

## Combined control and lateral gate checkpoint

The elevation-control implementation is 12e914ca8e9ce7269a3008304ee2b6f50363e0fa. The structures branch later published 8006e9303e996fdabfab8004737ee78029468eb8, which merged as 5902842. It adds prescribed lateral sluice groups and already carries the LatMultXS change as a cherry-pick. The merge preserves the existing LatMultXS code and adds the gate implementation. Both inline and lateral gate checks run during warm-up. The prep branch later published e88bc5aa4e41e1960261fa14593c02af8c4da360, which merged as 00cf2a8. It adds crossing-table serialization evidence and a culvert inlet arithmetic probe.

The combined source tested on the validation host is 00cf2a87289178da111b313867c319b3c5a2aa65. Formatting, the release suites, all five Clippy configurations, cached and cold preparation, edited-input refusals, native repeat comparison, and both capture gates passed. The no-FMA scans found zero instructions in 488,240 Skyline and 493,495 linked-MKL disassembly lines. RAS Commander returned all six checked reader outputs on 13 result HDFs, including the new inline and lateral gate cases.

### Elevation-controlled gates

Overflow p03 and its one-minute-output derivative match 54/54 result datasets and 24/24 nonvolatile Summary attributes with computed and native initial stages. The control advances each opening once at the transient step boundary using the previous accepted headwater. Linux 7.0.1 UN_GATE_OPEN_CON at 0x999ac0 gives the threshold comparisons and the float32 rate multiplication order. The opening stays within the prescribed travel limits. A fresh p03 repeat through RAS Commander matched the retained one-core native baseline at L1.

The Linux WI_ITR1 branch and two fresh Windows startup traces resolve the computed initial headwater. The preliminary trial subtracts the upstream critical-section velocity head from the minimum embankment crest plus 0.01 ft. For p03 the trial was 94.6677856 ft and the accepted stage after bracketing was 95.2196198 ft. The capture is under capture/OV03/r2ic3 on the validation host. Both owned native tasks were unregistered after their runs.

ElevControledGates p01 matches 54/54 datasets and 24/24 attributes with native initial stages. Its gate holds the minimum opening during 20 warm-up steps. Computed startup through the ogee spillway continues to return ic.inline_regime.

### Gated lateral and stock sweep

TwoGateGrps p01 matches 91/91 datasets and 24/24 Summary attributes with native initial stages. The integrated regression matches the upstream wet-start route for twelve lateral sluice gates, one receiving pool, and flow in both directions. The computed start returns structure.lateral_wet_start. The structures workstream's paired profiling median fell from 8.928 ms to 7.384 ms after reusing gate buffers.

The final frozen sweep used the same 31 stock plans and computed initial stages. Seventeen reached L1, including the new Overflow p03 result. Thirteen refused before writing output, and LatMultXS p01 completed with 34/85 bitwise datasets. All 19 dedicated P2a cases and the LatMultXS native-start capture replay still pass. The [stock refusal ledger](../specs/P2-00-refusal-ledger.md) records each computed result.

Overflow p04 still requires navigation-dam control. Rule-controlled operations, Pumps p01, CulvertFlap p01, LatWeirCulverts p01, Beaver_LS_SAConn p01 and Diamond p01 remain outside the qualified solver paths. The retained native-start and computed-start probes record the input capability refusals for those compound plans. The prep family probe leaves cold crossing generation open.

### Profiling and reproduction

The elevation-control optimization moves the dry crest cutoff outside the segment loop and avoids temporary allocations when verifying the control record. Sampled release profiles and paired before-and-after timings are retained. Overflow p03's computed-start engine medians were 6.187 and 6.255 ms. The one-minute variant's computed-start medians were 18.213 and 11.527 ms, and ElevControledGates p01's native-start medians were 8.485 and 6.715 ms. Process times and repeat spreads varied on the shared host. The integrated TwoGateGrps profile collected 2,452 samples in the standalone run. The profiles retain some frames as executable offsets.

| Evidence | Path relative to validation host integration-2 |
|---|---|
| Final source, executable hashes and release gates | combined-repo/, combined-binary-hashes.json, gates-combined/, combined-status.txt |
| Previous parity gates and final added comparisons | combined/matrix.json, combined-extra/matrix.json, combined-feature-timings/matrix.json, elevation-timings.json |
| P2a LatMultXS capture oracle | combined-extra/capture.json |
| Cold and cached prep | combined/cold.json, combined/cold-inline/matrix.json, prep-negatives-combined/status.txt |
| Native repeat and current compound probes | overflow03-native-repeat/report.json, combined-compound/matrix.json |
| Startup trial captures | capture/OV03/r2ic2/, capture/OV03/r2ic3/ |
| Sampling profiles and reader output | profile-before/, profile-combined/, combined-ras-commander-open.json |
| Frozen stock computed-start sweep | frozen-sweep-combined/index.json |

## Combined parity and timing

152 runs across the listed plans, variants and initial-stage modes reached their expected levels. 146 reached L1 and 6 reached L2.

Native ms is the retained HDF's Unsteady Flow Computations time, with the median of two native repeats for the two P1 base plans. Rust process time is the median of seven CLI solves including model load, initialization and HDF output. Rust engine time is the median of 31 in-process transient runs and excludes initialization and HDF I/O. The shared validation host host also ran other workstreams. Initial stages marked Oracle came from the native result HDF. The models retain their authored coordinates and use feet and cfs. L1 counts cover datasets under Results/Unsteady and nonvolatile Summary attributes. The L2 comparator uses a 0.01 ft WSE tolerance, 0.1% normalized flow tolerance and 0.001 acre-ft volume error allowance.

| Gate | Plan or variant | Solver / math | Initial stages | Level | Datasets / attributes bitwise | Max WSE delta (ft) | Native ms | Rust process ms | Rust engine ms |
|---|---|---|---|---|---|---:|---:|---:|---:|
| P1 | JunctionHydraulics p04 | Skyline / Rust | Computed | L1 | 48/48 · 24/24 | 0 | 648.5 | 28.532 | 1.385 |
| P1 | JunctionHydraulics p04 | Skyline / Rust | Oracle | L1 | 48/48 · 24/24 | 0 | 648.5 | 33.418 | 1.388 |
| P1 | JunctionHydraulics p04 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 648.5 | 31.590 | 1.440 |
| P1 | JunctionHydraulics p04 | Skyline / Intel | Oracle | L1 | 48/48 · 24/24 | 0 | 648.5 | 32.652 | 1.372 |
| P1 | 3ReachUnsteady p02 | Skyline / Rust | Computed | L1 | 48/48 · 24/24 | 0 | 976.5 | 35.845 | 2.103 |
| P1 | 3ReachUnsteady p02 | Skyline / Rust | Oracle | L1 | 48/48 · 24/24 | 0 | 976.5 | 41.134 | 2.087 |
| P1 | 3ReachUnsteady p02 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 976.5 | 34.254 | 2.063 |
| P1 | 3ReachUnsteady p02 | Skyline / Intel | Oracle | L1 | 48/48 · 24/24 | 0 | 976.5 | 32.873 | 2.085 |
| P1 | JunctionHydraulics p03 | Skyline / Rust | Computed | L1 | 48/48 · 24/24 | 0 | 547 | 29.575 | 2.843 |
| P1 | JunctionHydraulics p03 | Skyline / Rust | Oracle | L1 | 48/48 · 24/24 | 0 | 547 | 29.900 | 2.852 |
| P1 | JunctionHydraulics p03 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 547 | 29.842 | 2.850 |
| P1 | JunctionHydraulics p03 | Skyline / Intel | Oracle | L1 | 48/48 · 24/24 | 0 | 547 | 31.221 | 2.941 |
| P1 | J03L p03 (energy-junction lengths) | Skyline / Rust | Computed | L1 | 48/48 · 24/24 | 0 | 547 | 30.760 | 2.921 |
| P1 | J03L p03 (energy-junction lengths) | Skyline / Rust | Oracle | L1 | 48/48 · 24/24 | 0 | 547 | 32.490 | 2.945 |
| P1 | J03L p03 (energy-junction lengths) | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 547 | 31.687 | 2.959 |
| P1 | J03L p03 (energy-junction lengths) | Skyline / Intel | Oracle | L1 | 48/48 · 24/24 | 0 | 547 | 32.226 | 2.947 |
| P1 | JH_fs1 | Skyline / Rust | Computed | L1 | 48/48 · 24/24 | 0 | 641 | 29.346 | 1.463 |
| P1 | JH_fs1 | Skyline / Rust | Oracle | L1 | 48/48 · 24/24 | 0 | 641 | 30.362 | 1.428 |
| P1 | JH_fs1 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 641 | 30.411 | 1.476 |
| P1 | JH_fs1 | Skyline / Intel | Oracle | L1 | 48/48 · 24/24 | 0 | 641 | 31.466 | 1.430 |
| P1 | JH_fs3 | Skyline / Rust | Computed | L2 | 27/48 · 20/24 | 7.6293945e-06 | 500 | 28.977 | 1.412 |
| P1 | JH_fs3 | Skyline / Rust | Oracle | L2 | 27/48 · 20/24 | 7.6293945e-06 | 500 | 29.602 | 1.418 |
| P1 | JH_fs3 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 500 | 29.723 | 1.496 |
| P1 | JH_fs3 | Skyline / Intel | Oracle | L1 | 48/48 · 24/24 | 0 | 500 | 31.377 | 1.474 |
| P1 | JH_fs4 | Skyline / Rust | Computed | L1 | 48/48 · 24/24 | 0 | 938 | 29.605 | 1.410 |
| P1 | JH_fs4 | Skyline / Rust | Oracle | L1 | 48/48 · 24/24 | 0 | 938 | 30.656 | 1.422 |
| P1 | JH_fs4 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 938 | 31.507 | 1.413 |
| P1 | JH_fs4 | Skyline / Intel | Oracle | L1 | 48/48 · 24/24 | 0 | 938 | 31.087 | 1.417 |
| P1 | JH_rc2 | Skyline / Rust | Computed | L1 | 48/48 · 24/24 | 0 | 563 | 29.482 | 1.454 |
| P1 | JH_rc2 | Skyline / Rust | Oracle | L1 | 48/48 · 24/24 | 0 | 563 | 31.536 | 1.508 |
| P1 | JH_rc2 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 563 | 28.877 | 1.442 |
| P1 | JH_rc2 | Skyline / Intel | Oracle | L1 | 48/48 · 24/24 | 0 | 563 | 33.150 | 1.474 |
| P1 | JH_sh | Skyline / Rust | Computed | L1 | 48/48 · 24/24 | 0 | 485 | 34.048 | 1.540 |
| P1 | JH_sh | Skyline / Rust | Oracle | L1 | 48/48 · 24/24 | 0 | 485 | 33.062 | 1.495 |
| P1 | JH_sh | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 485 | 31.574 | 1.557 |
| P1 | JH_sh | Skyline / Intel | Oracle | L1 | 48/48 · 24/24 | 0 | 485 | 32.344 | 1.543 |
| P1 | JH_th | Skyline / Rust | Computed | L1 | 48/48 · 24/24 | 0 | 453 | 29.792 | 1.414 |
| P1 | JH_th | Skyline / Rust | Oracle | L1 | 48/48 · 24/24 | 0 | 453 | 32.677 | 1.452 |
| P1 | JH_th | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 453 | 36.736 | 1.458 |
| P1 | JH_th | Skyline / Intel | Oracle | L1 | 48/48 · 24/24 | 0 | 453 | 35.695 | 1.527 |
| P1 | R4_fs0 | Skyline / Rust | Computed | L1 | 48/48 · 24/24 | 0 | 1015 | 43.067 | 1.533 |
| P1 | R4_fs0 | Skyline / Rust | Oracle | L1 | 48/48 · 24/24 | 0 | 1015 | 43.771 | 1.585 |
| P1 | R4_fs0 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 1015 | 47.917 | 1.688 |
| P1 | R4_fs0 | Skyline / Intel | Oracle | L1 | 48/48 · 24/24 | 0 | 1015 | 48.071 | 2.752 |
| P1 | R4_thrc | Skyline / Rust | Computed | L1 | 48/48 · 24/24 | 0 | 4657 | 81.979 | 17.997 |
| P1 | R4_thrc | Skyline / Rust | Oracle | L1 | 48/48 · 24/24 | 0 | 4657 | 95.544 | 15.068 |
| P1 | R4_thrc | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 4657 | 54.981 | 13.925 |
| P1 | R4_thrc | Skyline / Intel | Oracle | L1 | 48/48 · 24/24 | 0 | 4657 | 57.963 | 22.083 |
| P1 | R4_thsh | Skyline / Rust | Computed | L1 | 48/48 · 24/24 | 0 | 609 | 77.445 | 5.070 |
| P1 | R4_thsh | Skyline / Rust | Oracle | L1 | 48/48 · 24/24 | 0 | 609 | 111.186 | 6.212 |
| P1 | R4_thsh | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 609 | 115.301 | 5.885 |
| P1 | R4_thsh | Skyline / Intel | Oracle | L1 | 48/48 · 24/24 | 0 | 609 | 60.974 | 2.486 |
| P2c | Net3 p04 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 2953 | 66.255 | 11.441 |
| P2c | Net3 p04 | Skyline / Intel | Oracle | L1 | 48/48 · 24/24 | 0 | 2953 | 94.521 | 16.237 |
| P2c | JunctionHydraulics p04 LPI | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 13187 | 48.857 | 1.841 |
| P2c | JunctionHydraulics p04 LPI | Skyline / Intel | Oracle | L1 | 48/48 · 24/24 | 0 | 13187 | 47.419 | 3.496 |
| P2c | MixedFlow p02 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 11187 | 317.633 | 172.106 |
| P2c | MixedFlow p02 | Skyline / Intel | Oracle | L1 | 48/48 · 24/24 | 0 | 11187 | 272.427 | 165.187 |
| P2c | MixedBlock p02 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 3735 | 270.010 | 175.477 |
| P2c | MixedBlock p02 | Skyline / Intel | Oracle | L1 | 48/48 · 24/24 | 0 | 3735 | 283.478 | 173.900 |
| P2c | MixedJunction p04 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 2000 | 31.262 | 3.629 |
| P2c | MixedJunction p04 | Skyline / Intel | Oracle | L1 | 48/48 · 24/24 | 0 | 2000 | 30.772 | 3.560 |
| P2c | MixedConfluence4h p02 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 2375 | 29.402 | 1.700 |
| P2c | MixedConfluence4h p02 | Skyline / Intel | Oracle | L1 | 48/48 · 24/24 | 0 | 2375 | 31.205 | 1.680 |
| P2c | ModPulsRoutingTes p06 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 4344 | 259.656 | 75.233 |
| P2c | ModPulsRoutingTes p06 | Skyline / Intel | Oracle | L1 | 48/48 · 24/24 | 0 | 4344 | 251.294 | 74.371 |
| P2c | ModPulsPermanentWet p06 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 2203 | 242.322 | 75.146 |
| P2c | ModPulsPermanentWet p06 | Skyline / Intel | Oracle | L1 | 48/48 · 24/24 | 0 | 2203 | 253.716 | 77.396 |
| P2c | ModPulsPermanentRight p06 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 2109 | 268.153 | 76.998 |
| P2c | ModPulsPermanentRight p06 | Skyline / Intel | Oracle | L1 | 48/48 · 24/24 | 0 | 2109 | 254.145 | 75.265 |
| P2c | ModPulsPermanentLevee p06 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 2109 | 248.621 | 75.901 |
| P2c | ModPulsPermanentLevee p06 | Skyline / Intel | Oracle | L1 | 48/48 · 24/24 | 0 | 2109 | 252.666 | 77.377 |
| P2c | ModPulsPermanentOvertop p06 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 2250 | 250.582 | 74.840 |
| P2c | ModPulsPermanentOvertop p06 | Skyline / Intel | Oracle | L1 | 48/48 · 24/24 | 0 | 2250 | 254.494 | 74.655 |
| P2c | JHObservedHwm p04 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 875 | 25.457 | 0.277 |
| P2c | JHObservedHwm p04 | Skyline / Intel | Oracle | L1 | 48/48 · 24/24 | 0 | 875 | 26.058 | 0.285 |
| P2c | JHCriticalTailwater p04 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 1688 | 25.007 | 0.307 |
| P2c | JHCriticalTailwater p04 | Skyline / Intel | Oracle | L1 | 48/48 · 24/24 | 0 | 1688 | 26.246 | 0.309 |
| P2b | Overflow p01 | Skyline / Intel | Oracle | L1 | 54/54 · 24/24 | 0 | 953 | 41.869 | 6.014 |
| P2b | Overflow p02 | Skyline / Intel | Oracle | L1 | 54/54 · 24/24 | 0 | 766 | 41.179 | 5.833 |
| P2b | Overflow p06 | Skyline / Intel | Oracle | L1 | 54/54 · 24/24 | 0 | 2157 | 40.778 | 6.005 |
| P2b | Overflow p07 | Skyline / Intel | Oracle | L1 | 54/54 · 24/24 | 0 | 891 | 41.006 | 6.009 |
| P2b | JunctionHydraulics p01 | Skyline / Intel | Computed | L1 | 57/57 · 24/24 | 0 | 703 | 32.407 | 2.802 |
| P2b | JunctionHydraulics p01 | Skyline / Intel | Oracle | L1 | 57/57 · 24/24 | 0 | 703 | 33.880 | 2.903 |
| P2b | JunctionHydraulics p02 | Skyline / Intel | Computed | L1 | 57/57 · 24/24 | 0 | 454 | 34.688 | 4.983 |
| P2b | JunctionHydraulics p02 | Skyline / Intel | Oracle | L1 | 57/57 · 24/24 | 0 | 454 | 35.609 | 4.910 |
| P2b | 3ReachUnsteady p01 | Skyline / Intel | Computed | L1 | 57/57 · 24/24 | 0 | 750 | 32.662 | 2.683 |
| P2b | 3ReachUnsteady p01 | Skyline / Intel | Oracle | L1 | 57/57 · 24/24 | 0 | 750 | 34.402 | 2.681 |
| P2b | UnsteadyEncroachment p02 | Skyline / Intel | Oracle | L1 | 51/51 · 24/24 | 0 | 1282 | 57.314 | 18.266 |
| P2b | Beav_Culvert p01 | Skyline / Intel | Oracle | L1 | 51/51 · 24/24 | 0 | 1062 | 75.023 | 23.893 |
| P2c | JunctionHydraulics p04 PARDISO | oneMKL / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 1235 | 267.525 | 117.396 |
| P2c | JunctionHydraulics p04 PARDISO | oneMKL / Intel | Oracle | L1 | 48/48 · 24/24 | 0 | 1235 | 259.690 | 115.895 |
| P2c | JunctionHydraulics p04 PARDISO | faer / Intel | Computed | L2 | 26/48 · 19/24 | 1.5258789e-05 | 1235 | 32.872 | 5.059 |
| P2c | JunctionHydraulics p04 PARDISO | faer / Intel | Oracle | L2 | 26/48 · 19/24 | 1.5258789e-05 | 1235 | 33.223 | 5.066 |
| P2c | 3ReachUnsteady p02 PARDISO | oneMKL / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 1000 | 283.575 | 140.224 |
| P2c | 3ReachUnsteady p02 PARDISO | oneMKL / Intel | Oracle | L1 | 48/48 · 24/24 | 0 | 1000 | 287.527 | 136.989 |
| P2c | 3ReachUnsteady p02 PARDISO | faer / Intel | Computed | L2 | 27/48 · 19/24 | 1.5258789e-05 | 1000 | 38.077 | 8.672 |
| P2c | 3ReachUnsteady p02 PARDISO | faer / Intel | Oracle | L2 | 27/48 · 19/24 | 1.5258789e-05 | 1000 | 37.831 | 8.686 |
| Cached prep | JunctionHydraulics p03 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 547 | 28.217 | 2.872 |
| Cached prep with D1 tables | JunctionHydraulics p03 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 1500 | 28.315 | 2.845 |
| Cached prep | JunctionHydraulics p04 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 656 | 26.950 | 1.342 |
| Cached prep with D1 tables | JunctionHydraulics p04 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 610 | 26.776 | 1.336 |
| Cached prep | 3ReachUnsteady p02 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 1094 | 29.903 | 2.050 |
| Cached prep with D1 tables | 3ReachUnsteady p02 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 1328 | 29.443 | 2.060 |
| Text-only prep | 3ReachUnsteady p02 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 437 | 30.585 | 2.103 |
| Text-only prep | JunctionHydraulics p04 LPI | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 672 | 28.124 | 1.665 |
| Text-only prep | JunctionHydraulics p03 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 828 | 29.010 | 2.806 |
| Text-only prep | JunctionHydraulics p04 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 922 | 27.227 | 1.342 |
| Text-only prep | MixedFlow p02 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 3735 | 256.200 | 155.133 |
| Text-only prep | ModPulsRoutingTes p06 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 2172 | 222.943 | 74.335 |
| Text-only prep | Net3 p04 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 2782 | 40.651 | 10.216 |
| Text-only prep | 3ReachUnsteady p02 PARDISO | oneMKL / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 734 | 302.412 | 138.425 |
| Text-only prep | JunctionHydraulics p04 PARDISO | oneMKL / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 828 | 264.044 | 116.120 |
| Text-only prep | Overflow p01 | Skyline / Intel | Computed | L1 | 54/54 · 24/24 | 0 | 937 | 41.005 | 6.559 |
| Text-only prep | Overflow p02 | Skyline / Intel | Computed | L1 | 54/54 · 24/24 | 0 | 921 | 42.570 | 7.404 |
| Text-only prep | Overflow p06 | Skyline / Intel | Computed | L1 | 54/54 · 24/24 | 0 | 1375 | 41.246 | 6.841 |
| Text-only prep | Overflow p07 | Skyline / Intel | Computed | L1 | 54/54 · 24/24 | 0 | 937 | 43.085 | 6.727 |
| P2a | HagerLatWeir p06 | Skyline / Intel | Oracle | L1 | 69/69 · 24/24 | 0 | 516 | 39.819 | 2.880 |
| P2a | HagerLatWeir p07 | Skyline / Intel | Oracle | L1 | 69/69 · 24/24 | 0 | 469 | 39.656 | 3.009 |
| P2a | HagerLatWeir p08 | Skyline / Intel | Oracle | L1 | 69/69 · 24/24 | 0 | 797 | 42.114 | 2.858 |
| P2a | Ungaged_area p03 | Skyline / Intel | Computed | L1 | 48/48 · 24/24 | 0 | 985 | 50.031 | 3.056 |
| P2a | Ungaged_area p03 | Skyline / Intel | Oracle | L1 | 48/48 · 24/24 | 0 | 985 | 51.401 | 3.082 |
| P2a | LatMultXS p01 | Skyline / Intel | Oracle | L1 | 85/85 · 24/24 | 0 | 610 | 55.882 | 5.765 |
| P2a | LatMultXS p01 (LMXfree) | Skyline / Intel | Oracle | L1 | 85/85 · 24/24 | 0 | 765 | 55.533 | 5.143 |
| P2a | LSWfree | Skyline / Intel | Oracle | L1 | 69/69 · 24/24 | 0 | 750 | 37.514 | 2.636 |
| P2a | LSWpool | Skyline / Intel | Oracle | L1 | 85/85 · 24/24 | 0 | 1094 | 37.350 | 2.894 |
| P2a | LSWreach | Skyline / Intel | Oracle | L1 | 72/72 · 24/24 | 0 | 859 | 42.491 | 5.217 |
| P2a | LSWreachF2 | Skyline / Intel | Oracle | L1 | 72/72 · 24/24 | 0 | 1594 | 71.926 | 20.310 |
| P2a | SACpure | Skyline / Intel | Computed | L1 | 73/73 · 24/24 | 0 | 641 | 52.327 | 3.082 |
| P2a | SACpure | Skyline / Intel | Oracle | L1 | 73/73 · 24/24 | 0 | 641 | 53.866 | 3.116 |
| P2a | SAcurve3 | Skyline / Intel | Oracle | L1 | 64/64 · 24/24 | 0 | 844 | 51.567 | 4.588 |
| P2a | SAin | Skyline / Intel | Oracle | L1 | 64/64 · 24/24 | 0 | 1421 | 51.935 | 4.645 |
| P2a | SAlat | Skyline / Intel | Computed | L1 | 64/64 · 24/24 | 0 | 797 | 50.341 | 3.115 |
| P2a | SAlat | Skyline / Intel | Oracle | L1 | 64/64 · 24/24 | 0 | 797 | 50.858 | 3.099 |
| P2a | SAlatCurve | Skyline / Intel | Computed | L1 | 64/64 · 24/24 | 0 | 641 | 50.129 | 3.140 |
| P2a | SAlatCurve | Skyline / Intel | Oracle | L1 | 64/64 · 24/24 | 0 | 641 | 51.405 | 3.099 |
| P2b | Inline_3Gates p01 | Skyline / Intel | Oracle | L1 | 60/60 · 24/24 | 0 | 719 | 49.692 | 6.325 |
| P2b | IBStageFlowTest p01 | Skyline / Intel | Oracle | L1 | 60/60 · 24/24 | 0 | 1250 | 49.050 | 6.104 |
| P2b | Overflow p01 | Skyline / Intel | Computed | L1 | 54/54 · 24/24 | 0 | 953 | 39.826 | 6.001 |
| P2b | Overflow p02 | Skyline / Intel | Computed | L1 | 54/54 · 24/24 | 0 | 766 | 40.830 | 5.926 |
| P2b | Overflow p06 | Skyline / Intel | Computed | L1 | 54/54 · 24/24 | 0 | 2157 | 39.675 | 6.018 |
| P2b | Overflow p07 | Skyline / Intel | Computed | L1 | 54/54 · 24/24 | 0 | 891 | 40.446 | 6.015 |
| P2b | UnsteadyEncroachment p02 | Skyline / Intel | Computed | L1 | 51/51 · 24/24 | 0 | 1282 | 56.045 | 18.189 |
| P2b | Beav_Culvert p01 | Skyline / Intel | Computed | L1 | 51/51 · 24/24 | 0 | 1062 | 72.403 | 23.112 |
| Elevation control | Overflow p03 | Skyline / Intel | Computed | L1 | 54/54 · 24/24 | 0 | 1218 | 52.413 | 6.255 |
| Elevation control | Overflow p03 | Skyline / Intel | Oracle | L1 | 54/54 · 24/24 | 0 | 1218 | 57.443 | 6.716 |
| Elevation control | Overflow p03 (one-minute output) | Skyline / Intel | Computed | L1 | 54/54 · 24/24 | 0 | 1938 | 159.066 | 11.527 |
| Elevation control | Overflow p03 (one-minute output) | Skyline / Intel | Oracle | L1 | 54/54 · 24/24 | 0 | 1938 | 144.682 | 15.914 |
| Elevation control | ElevControledGates p01 | Skyline / Intel | Oracle | L1 | 54/54 · 24/24 | 0 | 625 | 71.054 | 6.715 |
| P2b | TwoGateGrps p01 | Skyline / Intel | Oracle | L1 | 91/91 · 24/24 | 0 | 703 | 61.071 | 8.749 |
| Frozen sweep | beaver p03 | Skyline / Intel | Computed | L1 | 51/51 · 24/24 | 0 | 860 | 117.087 | 13.651 |
| Frozen sweep | beaver p03 | Skyline / Intel | Oracle | L1 | 51/51 · 24/24 | 0 | 860 | 152.060 | 11.674 |

### Preprocessing measurements

The imported D1 tables were retained outputs from the pinned geometry kernel. The cold command computes geometry directly from the four authored files using one Rayon worker. Native prep is the sampled time from launcher start to solver start. Native full wall also includes native postprocessing. Rust prep and combined times are medians of seven samples.

| Path | Plan | Native prep ms | Native full API ms | Rust prep ms | Rust prep + solve ms |
|---|---|---:|---:|---:|---:|
| Cached prep | JunctionHydraulics p03 | — | — | 31.313 | — |
| Cached prep with D1 tables | JunctionHydraulics p03 | — | — | 42.503 | — |
| Cached prep | JunctionHydraulics p04 | — | — | 31.273 | — |
| Cached prep with D1 tables | JunctionHydraulics p04 | — | — | 42.047 | — |
| Cached prep | 3ReachUnsteady p02 | — | — | 32.148 | — |
| Cached prep with D1 tables | 3ReachUnsteady p02 | — | — | 46.175 | — |
| Text-only prep | 3ReachUnsteady p02 | 5178.996 | 14215.227 | 43.086 | 74.820 |
| Text-only prep | JunctionHydraulics p04 LPI | 14056.589 | 24978.489 | 37.364 | 66.463 |
| Text-only prep | JunctionHydraulics p03 | 4933.193 | 15231.602 | 36.964 | 66.501 |
| Text-only prep | JunctionHydraulics p04 | 5613.287 | 15915.206 | 36.414 | 64.314 |
| Text-only prep | MixedFlow p02 | 4637.500 | 18241.335 | 143.177 | 399.290 |
| Text-only prep | ModPulsRoutingTes p06 | 6819.110 | 18676.041 | 585.333 | 801.918 |
| Text-only prep | Net3 p04 | 4882.541 | 16653.912 | 42.636 | 80.470 |
| Text-only prep | 3ReachUnsteady p02 PARDISO | 4877.462 | 14958.930 | 45.902 | 351.957 |
| Text-only prep | JunctionHydraulics p04 PARDISO | 5436.133 | 15455.524 | 40.325 | 306.471 |
| Text-only prep | Overflow p01 | 5818.021 | 19223.988 | 39.764 | 81.519 |
| Text-only prep | Overflow p02 | 3772.382 | 13455.140 | 40.841 | 84.280 |
| Text-only prep | Overflow p06 | 6231.735 | 19611.158 | 38.867 | 79.889 |
| Text-only prep | Overflow p07 | 5941.197 | 16725.102 | 39.084 | 81.533 |
