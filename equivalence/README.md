# Equivalence evidence

[`evidence.json`](evidence.json) lists, per plan, how the fast-unsteady result compares with
official HEC-RAS. Each row follows the shared RAS Commander engine-status schema:

| Field | Meaning |
|---|---|
| `source` | Model collection: `HEC` (HEC-RAS example projects) or `ScienceBase` (USGS) |
| `project`, `prj`, `plan`, `geom` | Project and plan identifiers |
| `stage` | Always `unsteady` here |
| `status` | `exact` (bitwise, L1), `near` (within tolerance, L2), `partial`, `open`, `refused` |
| `detail` | What matched or differs, with numbers |
| `hec_version` | HEC-RAS reference version (one core unless stated) |
| `evidence` | Where the record is kept |
| `as_of` | Date of the newest evidence |

Status `refused` means the engine refuses the plan before writing anything; see
[docs/known-gaps.md](../docs/known-gaps.md).

## Maximum-difference labels

Solver results are labelled by their maximum difference from the HEC-RAS reference (user decision,
2026-12-13). The labels replace the bitwise L1 / 0.01 ft L2 tiers below for solver results. The
current solver is the experimental parity solver, and native HEC-RAS is not bitwise repeatable in
every case. The labels describe the result; they are not a pass/fail gate.

| Label | 1D | 2D |
|---|---|---|
| L1 | max WSE difference ≤ 0.01 ft | max WSE difference ≤ 0.02 ft |
| L2 | max WSE difference ≤ 0.1 ft | max WSE difference ≤ 0.1 ft |

- **Volume.** Both labels also need a volume error gap of at most 0.1% of the reference run's inflow.
- **Worse than L2.** Recorded as it is, with its numbers.
- **Coupled plans** (a 1D reach and a 2D area) use the 1D bound unless the row says where the
  maximum lies.
- **Numbers on every graded row.** Max WSE difference (ft), max flow difference relative to the
  reference's maximum flow, volume gap (% of inflow), and bitwise datasets n/N. "Bitwise" means the
  first three are 0 and n = N. A number the record does not hold is written as not recorded.
- **Labels are computed from these numbers.** `harness/compare.py` is unchanged: its `verdict` field
  still applies the earlier tiers, so it is not used as the label.
- **`status` is unchanged.** It keeps its meaning (`exact` bitwise, `near` within the earlier L2).

## Native solver settings

As the regrade campaign reaches each row, the row gains the settings the HEC-RAS reference solved
with. They are read from the reference result through RAS Commander, so a WSE difference can be
read against the tolerance the reference itself solved to. The fields are optional and appear only
on rows that have been reached.

| Field | Meaning |
|---|---|
| `ws_tolerance_1d` | 1D water-surface tolerance of the reference run (ft) |
| `ws_tolerance_2d` | 2D water-surface tolerance of the reference run (ft); when the 2D areas differ, a list per area |
| `max_iter` | Maximum iterations per time step (1D, 2D, or both for coupled plans) |
| `theta` | Implicit weighting factor (1D, 2D, or both) |
| `equation_set` | 2D equation set (diffusion wave or shallow water); absent for 1D-only plans |
| `wse_diff_over_ws_tolerance` | Max WSE difference divided by the water-surface tolerance of the label's dimension |

**HEC-RAS result hashes.** [`native-results.json`](native-results.json) holds, per row of
`evidence.json` and in the same order, the sha256 of the HEC-RAS result file the row was graded
against. A hash is listed where that file is held and either the retained 2026-12-03 final-sweep
report names the same sha256 (`final_sweep_report`), the retained report that credited the row
names it (`credited_report`), or a search of the retained results found the file and the row's
figure reproduces against it (`baseline_search`). Where a file is held but its tie to the row's
grade is not shown, the entry says `not_shown`. A row's `state` says what is missing: `recorded`,
`partial` (what is held is listed and what is missing is named), `not_recorded`, `not_credited`, or
`nothing_compared` (a `refused` row writes no result). A row with a breach-disabled reference is
marked as derived from the HEC example. `crates/fast-unsteady-cli/tests/native_results.rs` checks
that the file lines up with `evidence.json` without reading any result.

**Release-build matrix.** Every row was re-run on the 0.1.0-exp release binary (oneMKL 2026.1 with
its sequential threading layer, Windows) through `fast-unsteady solve` and `harness/compare.py`, and
the fixture gates passed on the same build. Each row's `detail` ends with the release-build result.
`harness/release-parity.ps1` reproduces the run given a root of retained reference runs.

The references are runs of official HEC-RAS 7.0.2 on public models, driven through RAS Commander.
Pin the Windows reference, its frozen solver inputs, reproducibility mode, effective 1D and per-area
2D cores, and output times. Four study cases repeated bitwise at fixed settings. Some HEC-RAS
7.0.2 cases fail bitwise repeatability with multiple cores, as shown by the
[C7 mode-0 repeat pairs](#c7-mode-0-repeat-pairs). Across cores and platforms, the spread depended
on the case.

## Muncie finite volume with diffusion wave

Muncie p03 meets the coupled 1D L1 bounds through `--allow-unqualified-feature
plan.2d_with_fv1d`. The fixed 10-second solve used one thread with oneMKL and
the one-core 7.0.2 reference has 289 aligned output rows. The coupled solve took
26.64 s. The native compute took 93 s.

| Max WSE difference (ft) | Max relative discharge difference | Volume gap (% of reference inflow) | Bitwise datasets |
| ---: | ---: | ---: | ---: |
| 0.00006103515625 | 8.267195767195767e-8 | 2.375973831460639e-9 | 135/175 |

The maximum WSE difference was 0.00006103515625 ft for both river and mesh
series. The saved lateral segment tailwater and FV cell stages matched
bitwise. Above the final cell storage-table elevation, the coupled solver
extends the stage-volume curve using the full cross-section footprint.

## Proposed equivalence tiers

For solver results these tiers are superseded by the [maximum-difference labels](#maximum-difference-labels).
The `status` field and existing `detail` text still use them.

| Tier | Criterion |
| --- | --- |
| L1 exact | Bitwise agreement against the pinned Windows HEC-RAS 7.0.2 native with the same frozen inputs, mode, and effective cores. |
| L2 | Maximum WSE difference within 0.01 ft and relative discharge within 0.1%. The comparator also applies its existing volume-accounting, aligned-time and wet/dry checks. 2D `Computations/Min` and `Max Water Surface` rows whose selected cell differs are graded by the [argmin-threshold rule](../docs/argmin-threshold-rule.md). |
| Envelope | The candidate's difference from the pinned Windows native falls within the HEC-RAS spread measured for the same case across the tested cores, operating systems, and modes, including any spread among repeats at fixed settings. Report each metric, its measured envelope, and the native pair count. |

The observed envelope is a lower bound on HEC-RAS variation, measured with two platforms, two core
settings, three modes, and one host per platform. Additional configurations can only expand the
measured envelope, which applies only to its own case and metric. An envelope claim requires signed
differences free of systematic bias, such as persistent one-sided error or growth over time.

Report the most stringent tier attained, the reference and candidate configurations, and the measured
differences. An envelope claim requires the same case, geometry, output clock, and comparison metric.
Use L1 or L2 wherever the comparison meets those criteria. The proposal describes reporting and leaves
the stored status schema, solver admission, and comparator flags in place. The SWE-ELM
cross-core L3 gate and its open scope are listed in [Known gaps](../docs/known-gaps.md).

## HEC-RAS 7.0.2 native envelopes

These maxima come from same-version Windows and Linux HEC-RAS pairs. The 32 comparisons per completed
case cover 12 repeats, eight fixed-core mode contrasts, six core-count contrasts and six platform
contrasts. Relative discharge is the maximum, over datasets, of peak absolute difference divided by
peak absolute baseline discharge. Compare discharge rates and cumulative volume as separate quantities.

| Case | Native pairs | Max WSE difference (ft) | Max relative discharge difference |
| --- | ---: | ---: | ---: |
| Muncie p03, breach-disabled Diffusion Wave variant | 32 | 0 | 0% |
| BaldEagleCrkMulti2D p19, active dam breach variant | 32 | 0.00006104 | 0.000006871% |
| BaldEagleCrkMulti2D p17, 2D to 1D No Dam variant | 32 | 0.012573 | 0.316829% |
| Chippewa_2D p02, sediment-off SWE-ELM | 32 | 0.162720 | 0.013385% |
| BaldEagleCrkMulti2D p05, bridges-only Diffusion Wave (C7) | 32 | 0.00073242 | 0.00001523% |

The study used frozen geometry and enabled detailed computation logging (`Write Detailed`) for all
three variants.

- **Muncie p03** derives from **Unsteady Run with 2D 50ft Grid**. The study disabled the levee breach.
- **BaldEagleCrkMulti2D p19** derives from **SA to 2D Dam Break Run**, with its active dam breach.
- **BaldEagleCrkMulti2D p17** derives from **2D to 1D No Dam**. Preparation upgraded its geometry HDF
  to 7.0.2 before freezing it for the study.

The Chippewa SWE-ELM native pairs that varied platform or cores failed L2 on WSE. Within the same run
configuration, its repeated native solves met L1. The retained fast-unsteady Linux oneMKL comparison
against the common one-core Windows reference differed by 0.165771 ft WSE, exceeding the observed
0.162720 ft WSE envelope. The retained Linux faer comparison differed by 0.155640 ft WSE, inside that
WSE envelope. Agreement on that metric alone leaves an overall Envelope verdict unresolved. Compare
the full set of relevant metrics and inspect where the differences occur.

For p17, all 12 core-count and platform pairs exceed the L2 relative discharge limit. Linux at one
versus eight cores and Windows versus Linux at eight cores also exceed 0.01 ft WSE. Model-specific
spread of this size makes core counts and platform material to the equivalence claim.

### C7 mode-0 repeat pairs

| Setup | Pairs | Differing datasets per pair | Max WSE (ft) | Max relative discharge | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| Windows, one core | 3 | 0/216 | 0 | 0% | Meets L1 |
| Windows, eight cores | 3 | 0/216 | 0 | 0% | Meets L1 |
| Linux, one core | 3 | 0/216 | 0 | 0% | Meets L1 |
| Linux, eight cores | 3 | 81–83/216 | 0.00018311 | 0.00000812% | Fails L1, meets L2 |

Windows repeated bitwise at both core counts. On Linux, all three one-core repeat pairs matched
bitwise. At eight cores, all three Linux repeat pairs differed at identical settings and met the L2
limits of 0.01 ft WSE and 0.1% relative discharge.

### C7 mode pairs

| Mode contrast at fixed cores | Pairs | Differing datasets per pair | Max WSE (ft) | Max relative discharge | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| Windows, mode 0 vs. 1 or 2, one core | 2 | 0/216 | 0 | 0% | Meets L1 |
| Windows, mode 0 vs. 1 or 2, eight cores | 2 | 0/216 | 0 | 0% | Meets L1 |
| Linux, mode 0 vs. 1, one core | 1 | 0/216 | 0 | 0% | Meets L1 |
| Linux, mode 0 vs. 2, one core | 1 | 0/216 | 0 | 0% | Meets L1 |
| Linux, mode 0 vs. 1, eight cores | 1 | 83/216 | 0.00067139 | 0.00001320% | Fails L1, meets L2 |
| Linux, mode 0 vs. 2, eight cores | 1 | 81/216 | 0.00006104 | 0.00000812% | Fails L1, meets L2 |

The eight-core Linux mode-0 repeats already varied, so the mode pairs cannot isolate a mode effect.

### C7 core-count and platform pairs

| Contrast | Pairs | Max WSE (ft) | Max relative discharge | Result |
| --- | ---: | ---: | ---: | --- |
| Windows, one vs. eight cores | 3 | 0.00006104 | 0.00000812% | Meets L2 |
| Linux, one vs. eight cores | 3 | 0.00073242 | 0.00001523% | Meets L2 |
| Windows vs. Linux, one core | 3 | 0.00073242 | 0.00001320% | Meets L2 |
| Windows vs. Linux, eight cores | 3 | 0.00073242 | 0.00000914% | Meets L2 |

Geometry and wet/dry extent matched in all 32 pairs. All pairs meet L2, and 15 also meet L1.
