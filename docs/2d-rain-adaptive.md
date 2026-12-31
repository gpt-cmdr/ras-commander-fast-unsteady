# 2D rainfall and adaptive time steps (HEC-RAS 7.0.2 first)

Work order: qualify each feature on the default 7.0.2 rule set, then backport it to the 6.6 rule
set ([rulesets.md](rulesets.md)). Outside its qualified form a feature is refused; a
qualification run admits it with `--allow-unqualified-feature <key>`, and the capability report
marks it "admitted unqualified".

## Default admission

Rainfall (`event.2d_rainfall`) and Courant stepping (`plan.2d_adaptive_time_step`) are admitted
by default only inside one form (`route::QUALIFIED_FORM`):

- the HEC-RAS 7.0 or 6.6 rule set (6.6 on diffusion wave only; see [rulesets.md](rulesets.md));
- a 2D-only plan (no 1D reaches);
- exactly one 2D flow area;
- the diffusion-wave equation set;
- no structures (`Geometry/Structures/Attributes` has no rows) other than same-mesh
  connections admitted by default ([same-mesh-connections.md](same-mesh-connections.md); those
  without gates with gridded rain or with Courant steps, not both), and no
  storage areas. A plan with such a connection also needs no active breach record and no loss
  layer other than the qualified curve number.

A standalone SWE-ELM area is inside a second form (`route::SWE_QUALIFIED_FORM`) under Courant
stepping only: the same conditions with the SWE-ELM equation set in place of diffusion wave. Its
switches are `SWE_COURANT` (no rain), `SWE_RAIN_COURANT` (gridded rain) and
`SWE_RAIN_COURANT_CURVE_NUMBER` (gridded rain with a curve-number layer, no percent-impervious
layer, and a run shorter than the layer's reset time), with the evidence under
`plan.2d_adaptive_time_step` in [known gaps](known-gaps.md#major-gaps). SWE-ELM rain on a fixed step keeps its
opt-in (`event.2d_rainfall`).

A standalone SWE-LIA area is inside a third form (`route::lia::QUALIFIED_FORM`), which covers
fixed and Courant steps with and without gridded rainfall. Its switches are in
`route::lia::admitted`, its refusals carry `plan.2d_equation_set`, and its evidence is under
that key in [known gaps](known-gaps.md#major-gaps).

Inside the form, each feature combination has its own switch in `route::admitted`:

| Form | Switch | Evidence (Chippewa_2D p02, HEC-RAS 7.0.2) |
|---|---|---|
| Rain, fixed step, no infiltration | `RAIN` | `702_fixed_rain` L2 69/85 |
| Courant stepping, no rain | `COURANT` | `702_adapt_norain` L2 122/123 |
| Rain with Courant stepping, no infiltration | `RAIN_COURANT` | `702_adapt_rain` L2 104/124; `b2m_c4`, `b1m_o10`, `b20s` L2 103/124; `b20s_o1m` L2 99/124 |
| Rain, fixed step, curve-number layer | `RAIN_CURVE_NUMBER` | `cn_clamp_m2` L1 87/87; `cn_reset24_m2` L2 69/87, `cn_reset05_m2` L2 71/87 ([2d-infiltration.md](2d-infiltration.md)) |

In every case water surface and flow are bitwise (max_abs 0) with no wet/dry disagreement. The
capability report marks an admitted feature `supported` and names the form. A combination whose
switch is off, and any plan outside the form, is refused with a detail naming why.
`--allow-unqualified-feature` still admits a feature outside the form for qualification runs.

**Provenance in the solve report.** A 2D solve admitted by default through this form reports it
under `qualified_form`; a plan without rain or Courant stepping, or one admitted outside the form
by `--allow-unqualified-feature`, reports `null`. The field is in the JSON report only; the HDF
output does not change.

```json
"qualified_form": {
  "switch": "route::admitted::RAIN_COURANT",
  "rule_set": "HEC-RAS 7.0",
  "form": "qualified only on HEC-RAS 7.0 and 6.6 2D-only diffusion-wave plans with one 2D area, no structures other than qualified same-mesh connections, and no storage areas",
  "evidence": "Chippewa_2D p02, L2 against HEC-RAS 7.0.2 (docs/2d-rain-adaptive.md)"
}
```

**Scope caveat.** The evidence for admission is HEC example projects. The first large-watershed
comparison is in, on Linux x86_64 for a fixed step with gridded rain and a curve-number layer, and
it is not L2: on an 87k-cell watershed mesh 0.03% to 0.12% of the cells differ from HEC-RAS 7.0.2
by more than 0.01 ft at some output time, with flow, volume and every peak water surface inside the
L2 bounds. HEC-RAS on two cores leaves the same bound against its own one-core run in 0.07% of
the cells ([Linux qualification](linux-qualification.md#rain-on-grid)). Large plans inside the form still
run by default; check such results against HEC-RAS ([known-gaps.md](known-gaps.md)).

Remaining differences, and what L1 needs:

- **Courant stepping alone**: only the summary `Maximum Face Courant`, one face of 1,628, by
  2.98e-8 at 0.842 (one float32 ulp). L1 needs native's exact per-face Courant operand order.
- **Rain**: from the first rain step, the residual diagnostics differ in their last bits: Inner
  Max Volume Residual within 4.3e-10, Outer Max WS Correction within 5.8e-11, Cell Max WS Error
  within 4.7e-10, iteration counters (Cell Last Iteration ±2 in 24 of 433 cells), face velocity
  within 3.7e-9 ft/s in 17 of 7,326 values, and the volume error 0.0077102678 against native
  0.0077103088 acre-ft. The per-cell rain rate itself matches native (the four-lane stencil sum
  makes the curve-number excess bitwise, #21, and no summation order changes these diagnostics),
  so the difference lies in how the rain source enters the residual. L1 needs native 7.0.2's rain
  residual arithmetic; the current rule comes from reading the Linux 6.6/6.7 solver.
- **Rain with Courant stepping**: the rain differences, plus `2D Max Courant` by 5.96e-8 at 2 of
  765 steps. Because native replaces a face's summary record by comparing the Courant number with
  the stored time in days (ND-1, reproduced), these ulp differences change which step's record a
  face keeps: the summary `Maximum Face Courant` differs by up to 0.133 in 7 faces.

Only Chippewa_2D among the HEC-RAS 7.0 example projects falls inside the form. Weise_2D is metric,
Davis has two areas and a storm-sewer network, Muncie couples 1D and 2D, and the BaldEagleCrkMulti2D
plans have storage areas, connections, lateral structures or several areas. BaldEagle p06 (g09)
is the exception: its one structure is the gated Sayers Dam connection inside its one mesh, its
breach record is inactive, and its curve-number and percent-impervious layers are qualified, so
it runs by default (`SAME_MESH_GATED_RAIN_COURANT_CURVE_NUMBER`, L2 against HEC-RAS 7.0.2,
[2d-infiltration.md](2d-infiltration.md#admission-basis-hec-example-projects)). BaldEagle p03 (same
geometry) has an active breach.

## Default-on bar (D-4): re-measure and edge cases

Decision D-4 sets L2 as the default-on bar: water surface within 0.01 ft, flow within 1e-3
relative, and the absolute difference in volume error within 0.1% of the native volume basis,
graded by `harness/compare.py`. L1 (bitwise on every Results/Unsteady dataset) is not required for
default admission. Rain and Courant stepping meet the L2 bar inside the qualified form and not
the L1 bar, and the solve report says so (see "Reported tier" below).

**What the "12/12 L1" footer is.** `harness/regress_rain12.ps1` and `rain_courant_summary.py`
compare each default-admission solve with the same bundle solved under
`--allow-unqualified-feature`. That is a Rust-versus-Rust regression check: it proves that
default admission changes no output byte, not that the output matches HEC-RAS. Native parity
is the L2 column below.

**Native parity, Chippewa_2D p02 (HEC-RAS 7.0.2, one core, Intel libm, oneMKL, native run on
Windows).** Every case solved with no `--allow-unqualified-feature` flag. Capabilities marked
`event.2d_rainfall` and `plan.2d_adaptive_time_step` `supported`.

| Case | Verdict | Bitwise datasets | WSE max abs (ft) | Flow max rel | Wet/dry disagreements | Volume error, native vs engine (acre-ft) |
|---|---|---|---|---|---|---|
| `fixed_norain` (control) | L1 | 84/84 | 0 | 0 | 0 | 0.0002688347, identical |
| `adapt_norain` | L2 | 122/123 | 0 | 0 | 0 | 0.0000535768, identical |
| `fixed_rain` | L2 | 69/85 | 0 | 0 | 0 | 0.0077103088 vs 0.0077102678 (4.1e-8) |
| `adapt_rain` | L2 | 104/124 | 0 | 0 | 0 | 0.0277553555 vs 0.0277553536 (1.9e-9) |
| `b2m_c4` (max Courant 4) | L2 | 103/124 | 0 | 0 | 0 | 0.0067488831 vs 0.0067488919 (8.9e-9) |
| `b1m_o10` (60 s base) | L2 | 103/124 | 0 | 0 | 0 | 0.0245635789 vs 0.0245635659 (1.3e-8) |
| `b20s` (20 s base) | L2 | 103/124 | 0 | 0 | 0 | 0.0272173155 vs 0.0272173211 (5.6e-9) |
| `b20s_o1m` (1 min output) | L2 | 99/124 | 0 | 0 | 0 | 0.0272173155 vs 0.0272173211 (5.6e-9) |

The largest volume-error difference, 4.1e-8 acre-ft, is about 1.4e-7 % of the 29.12 acre-ft
precipitation excess it accompanies, six orders of magnitude inside the 0.1% criterion.

**Re-measure on the pinned tuple (2026-12-09).** One release build
re-solved the eight bundles on the Windows test host with `--solver mkl --threads 1 --require-intel-libm` and no
`--allow-unqualified-feature`. All eight result files have the SHA-256 recorded for the stored
native comparison, so the L2 verdicts above carry over unchanged. The four 6.6 variants behave as
documented: `66_fixed_rain`, `66_adapt_rain` and `66_adapt_norain` are refused with
`event.2d_rainfall` or `plan.2d_adaptive_time_step`, and the 6.6 plan without rain or Courant
stepping solves. Since 2026-12-26 the 6.6 rule set admits the first three by default too: each is L2
against its own HEC-RAS 6.6 native ([rulesets.md](rulesets.md#66-qualification-on-2026-12-26)).

**Edge cases.** None of these needs a typed refusal, because each stays inside the L2 tolerances
and each has a cause documented above.

| Edge case | Where it shows | Handling |
|---|---|---|
| Residual diagnostics differ in their last bits once rain starts | Inner Max Volume Residual, Outer Max WS Correction, Cell Max WS Error, iteration counters, face velocity | Tolerance edge case. Not graded at L2; L1 needs native 7.0.2's rain residual arithmetic. |
| `Maximum Face Courant` one float32 ulp on one face (Courant alone) | `adapt_norain`, face record 0.842 | Tolerance edge case; native's per-face operand order is not established. |
| `Maximum Face Courant` differs by up to 0.133 on 7 faces (rain plus Courant) | `adapt_rain` and variants | Tolerance edge case. Native compares the Courant number with the stored time in days (ND-1, reproduced), so an ulp difference in `2D Max Courant` changes which step's record a face keeps. Not a water-surface or flow difference. |
| `Cell Cumulative Precipitation Depth` one float32 ulp in some cells | `fixed_rain` | Tolerance edge case; native appears to accumulate in single precision. |
| Hydrograph instants between steps | Adaptive stepping | Snap thresholds lie in [6.818, 8.182) s and [5.455, 6.818) s (see "Still to establish"). No row disagreement in 224 off-grid instants of `b20s_o1m`. |
| Platform | Evidence is Windows, oneMKL, Intel libm | On Linux x86_64 a rain solve reports `unqualified` and a Courant solve without rain reports L2, with oneMKL and with faer ([Linux qualification](linux-qualification.md)). Other platforms and solvers report `unqualified` through the accuracy-tier table. |

**Reported tier.** The route entry for `2d_diffusion_wave` / `mkl` / Windows is L1, and its
rows contain no rain or Courant solve. A solve that uses `event.2d_rainfall` or
`plan.2d_adaptive_time_step` therefore reports `engine_report.accuracy_tier` `L2`, with
`engine_report.accuracy_tier_cap` naming the feature, instead of the route's L1. A solve that
uses neither keeps the route's tier. Before this cap, the default-admitted rain and Courant
solves reported `L1`, which the L2 evidence above does not support.

**Scope caveat and pending evidence.** One reference project falls inside the form, so the
evidence is Chippewa_2D only. A large-watershed reference is pending: the candidate regional
plan is a SWE-ELM plan, so it does not supply a diffusion-wave rain and Courant reference, and a
diffusion-wave large-watershed reference needs its own native run.

A fixed-step diffusion-wave reference of that size now exists: two rain events with a curve-number
layer on an 87k-cell watershed mesh, run by HEC-RAS 7.0.2 on Linux. The engine on Linux is not L2
against them. With oneMKL and with faer, 95 and 102 of 87,096 cells are over 0.01 ft on one event
and 32 and 28 of 87,097 on the other; flow, volume and every peak water surface are within L2.
HEC-RAS on two cores leaves the same bound against its own one-core run in 61 cells of the first
event, and in 121 cells when half of the rain depths move by one unit in the last place
([Linux qualification](linux-qualification.md#rain-on-grid)). A large-watershed reference with
Courant stepping is still pending.

## Area precipitation hydrograph: the first ordinate

An area-wide precipitation hydrograph (`bc.2d_precipitation_hydrograph`, see
[known gaps](known-gaps.md#input-admitted-on-request)) stores period depths at elapsed-day
ordinates. HEC-RAS 7.0.2 ignores the depth in row 0 of a regular record. The timing of that
row determines which periods the subsequent rows cover.

- **Row 0 at the simulation start (`t0 = t_start`).** The period that ends at row 0 lies before
  the run, so there is no preceding interval to rain over. Ignoring row 0 is the standard
  end-of-period reading of a `PER-CUM` record.
- **Row 0 one record interval after the start (`t0 > t_start`).** The leading period, from the
  start to row 0, rains at the depth of the next period (row 1). Row 0's own depth is still not
  read, and HEC-RAS 7.0.2 gives no warning. The published San Gabriel 503 p04 (FEMA BLE
  12070205, a 1-minute record that starts at 1 min) has this form: its one-core HEC-RAS 7.0.2
  results with row 0 at 0.0 in, at 0.5 in and as published (0.0012060 in) are L1 against each
  other on 141 of 141 datasets (three-way native ablation).
- **Row 0 more than one interval late.** Row 1 still sets the rate from simulation start.
  To keep the lead dry, set row 1 to zero and give the first wet interval its own ending row.
  Changing the compiled `Start Date` alone does not shift the ordinates.

Because HEC-RAS 7.0.2 drops a depth in row 0 silently, `solve` prints a non-fatal warning on
stderr and lists it under `warnings` in its receipt whenever row 0 is not zero (`|row 0| > 0`).
To retain an intended first depth, include a zero ordinate one interval before it and
include that period in the simulation.

## Area rain with inflow at time zero

These public Chippewa_2D p02 derivatives use g01 (354 physical cells) for two
hours from 02 Apr 2019 00:00. Each uses US customary units, no sediment, no
warm-up steps, no initial ramp, a 20 s base step and 2 min output. Courant runs
use limits 0.45 and 1.5, five low steps to double and up to two halvings or
doublings. The area starts dry or at a 679 ft pool level. The five-face
Upstream line takes 500, 750, 900, 950, 1000, 900, 800, 650 and 500 cfs at
15 min intervals. Downstream has eight normal-depth faces at slope 0.00022.
The area record gives 0, 0.25, 0.25, 0.5, 0.25, 0.5, 0.25, 0 and 0 inches at
the same times. CN runs use curve numbers 70 to 100 and a 24 h reset. The
two withdrawal runs use a constant -100 cfs in place of the inflow.

On row 0 the flow hydrograph already supplies its full line value. Its face
stages come from the starting cells. The mesh itself is still, including the
wet outlet faces. The outlet line takes the lowest face stage after raising
the initial pool to each face invert. On a pooled start both lines report
679 ft and Downstream reports 0 cfs. On Courant SWE-ELM the area computation
record starts at 20 s and the base time axis at 15 s. The Courant number uses
the mean of the old reported velocity and the new sweep velocity.

Each reference used HEC-RAS 7.0.2 on one core. The direct comparisons used
one thread, Intel libm and `--follow-ras-exactly`. All cases opted into
`bc.2d_precipitation_hydrograph` and SWE-ELM also opted into
`bc.2d_normal_depth.swe_elm`. All 24 direct runs passed strict
L2 in `harness/compare.py`. On row 0 water surface, face flow, face velocity,
line stage and flow, and stage and flow per face matched bitwise across the
base and hydrograph blocks. The full runs differ at L1, including summary
attributes. At the first computation record of the dry Courant SWE-ELM
case the maximum Courant number differed by 5.96e-8.

All 12 default runs completed with zero unconverged steps. The two fixed
SWE-ELM runs each redid one step. The dry Courant SWE-ELM run redid 47.
These three runs exceeded the L2 limits. The harness reports them as
ungraded because HEC-RAS accepted steps above its tolerance.
For example, on the dry Courant run HEC-RAS accepted 65 of 129 steps above
tolerance. The default result differed by up to 0.861572 ft (p99.99
0.691593 ft, 75.99% within 0.01 ft, 85/354 cells over, volume gap
0.009876% of basis). The same steps were redone with MKL, faer and Jacobi-PCG.
The table covers the direct comparisons that follow the native steps.

Times are seconds for native wall time and the two CLI receipts. Error columns
give the larger value across the two direct solvers. All 354 physical cells
were within 0.01 ft at every saved time (100%, 0/354 over) in each comparison.
The WSE maximum includes ghosts. The percentile and cell maximum cover physical
cells. The volume column is the absolute difference in balance error as a
percentage of the comparison basis.

| Start and clock | HEC-RAS | MKL / faer | Max WSE (ft) | p99.99 (ft) | Cell max (ft) | Relative flow | Volume gap (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DW, pool, fixed | 7.855 | 0.4025 / 0.0796 | 6.103516e-05 | 6.103516e-05 | 6.103516e-05 | 1.714702e-08 | 1.359534e-08 |
| DW, pool, Courant | 5.507 | 0.4303 / 0.0825 | 0 | 0 | 0 | 3.487588e-08 | 7.423567e-08 |
| DW, dry, fixed | 8.838 | 0.3726 / 0.0998 | 6.103516e-05 | 6.103516e-05 | 6.103516e-05 | 1.571151e-07 | 4.237289e-08 |
| DW, dry, Courant | 4.901 | 0.2487 / 0.0747 | 6.103516e-05 | 5.131226e-05 | 6.103516e-05 | 1.563921e-07 | 2.066011e-09 |
| DW, pool, CN, fixed | 8.179 | 0.3820 / 0.0930 | 6.103516e-05 | 5.131226e-05 | 6.103516e-05 | 3.416005e-08 | 3.944418e-07 |
| DW, pool, CN, Courant | 13.119 | 0.3765 / 0.0972 | 6.103516e-05 | 6.103516e-05 | 6.103516e-05 | 3.471495e-08 | 1.44023e-07 |
| DW, pool, withdrawal, fixed | 34.195 | 0.3453 / 0.0811 | 6.103516e-05 | 6.103516e-05 | 6.103516e-05 | 9.194262e-08 | 2.132827e-07 |
| DW, pool, withdrawal, Courant | 7.643 | 0.3368 / 0.0851 | 6.103516e-05 | 0 | 6.103516e-05 | 3.380032e-08 | 0 |
| SWE-ELM, pool, fixed | 5.681 | 0.4444 / 0.1551 | 6.103516e-05 | 0 | 6.103516e-05 | 2.019219e-08 | 3.806694e-09 |
| SWE-ELM, pool, Courant | 5.667 | 0.4253 / 0.1297 | 6.103516e-05 | 5.131226e-05 | 6.103516e-05 | 4.0341e-08 | 3.625487e-10 |
| SWE-ELM, dry, fixed | 5.683 | 0.5485 / 0.1908 | 6.103516e-05 | 5.131226e-05 | 6.103516e-05 | 4.141762e-07 | 7.343166e-08 |
| SWE-ELM, dry, Courant | 8.964 | 0.8521 / 0.2337 | 6.103516e-05 | 6.103516e-05 | 6.103516e-05 | 4.123545e-07 | 3.988397e-08 |

Four fixed-step DW controls gave L1 against the same solver on main
(`25f84f7`) for MKL, faer and default. These cover dry starts at zero
flow with and without a one-hour ramp, plus dry and pooled starts at
500 cfs with a one-hour ramp. The two ramped
500 cfs controls retain earlier differences from HEC-RAS in flow and, for
the pool, WSE. They are regression checks only.

## Flow lines that withdraw water under rain

A flow hydrograph below zero takes water out of the cells on its line. HEC-RAS 7.0.2 gives each face at most what its
cell holds at the start of the step, plus the rain (less losses) of the step, plus what flows in through the cell's other
faces, set again at each outer iteration. The engine left out the rain and used the inflow of the step before, on fixed
and on Courant steps. In a mesh that starts dry HEC-RAS also divides the flow by an area of 1e-20 ft² for the face
velocity, so the Courant number of that step is enormous and the clock halves its step.

Thirteen derived Chippewa_2D p02 plans, one core, 4 h, the same by default and with `--follow-ras-exactly`:

| Plans | Result |
|---|---|
| 8 under rain, a withdrawal that grows by 0 to 4 cfs an hour, fixed 60 s and Courant steps | L2: 0.000061 ft, relative flow 2.0e-5, step times bitwise equal (0.34 ft before on Courant steps) |
| 2 without rain, filled and then drawn down by 300 cfs | L2, water surface bitwise |
| 2 under rain, 40 cfs more each hour, the cells run empty again and again | **misses L2** on flow: 0.4 % and 0.8 % on one face; water surface within 0.0017 ft (1.5 ft before) |
| 1 under rain, 400 cfs more each hour | **misses L2**: 4.9 % on one face, water surface within 0.0084 ft, another cell in some rows of `Min Water Surface` |

A withdrawal from a mesh that stays dry is described under [native defects](native-defects.md). HEC-RAS takes 3.8 to
5.0 s for each plan with its start-up, the engine 0.1 to 0.3 s. `gpu-amg-vram` refuses a withdrawal under rain.

## Rain at the record edges

For a gridded `PER-CUM` record the first period begins one grid interval before the first
timestamp. Cumulative depth is zero up to that start and constant after the last timestamp.
A step across either edge receives just the rain that falls inside the record. Grid times are
stored in binary32 hours, so a nominally aligned step can include a very small overlap.

For a regular area record, fixed and Courant steps take the whole rate from the first row
`k >= 1` whose time is at or after the step end in binary32 hours. A step ending exactly on
the last timestamp receives that rate. Every step ending later is dry, including a step that
began inside the final period. An `INST-VAL` label on the same compiled area table gave the
same result. This check covers the compiled table only.

On Chippewa_2D p02 with 2-minute fixed steps, moving the end of a 5-minute, 0.5-inch final
period to minute 61 gave 0.1 inch of gridded rain and zero area rain on the step from minute
60 to 62. In the delayed area case, row 1 held 0.0625 inch over 5 minutes, giving 0.375 inch
in the first half hour. With row 1 zero the entire lead was dry. The one-core HEC-RAS 6.6
and 7.0.2 runs agreed on all saved precipitation depths in the shared probes. For the
7.0.2 curve-number cases both gross and excess depth stayed flat through the dry tail.
See [the comparison results](rain-tail-parity.md).

## Stages

| Stage | Feature | Refusal key | 7.0.2 | 6.6 |
|---|---|---|---|---|
| a1 | Gridded rainfall, infiltration off, fixed step | `event.2d_rainfall` | L2 on Chippewa (WSE, flow, volume bitwise); residual last bits open; admitted by default in the qualified form | L2 on Chippewa; admitted by default in the qualified form |
| a2 | Courant-controlled stepping | `plan.2d_adaptive_time_step` | 122/123 without rain (summary Courant envelope open); WSE bitwise on every variant; admitted by default in the qualified form | L2 on Chippewa with the step clock bitwise, with and without rain; admitted by default in the qualified form |
| a3 | Reference-line output | `geometry.2d_reference_output` | not started | — |
| b | Rainfall with infiltration (curve number, then deficit and constant) | `geometry.2d_infiltration` | curve number: L2 on Chippewa (WSE, infiltration bitwise; excess within 2e-17 in), [2d-infiltration.md](2d-infiltration.md); curve number under Courant stepping (run shorter than the reset time, no percent impervious): L2 on Chippewa (WSE, flow and loss series bitwise), admitted by default; percent impervious beside curve number: L2 on two Chippewa derivations (excess within 1e-17 in); deficit and constant: engine rules in place, refused until native references | — |
| c | Connection inside one 2D area | gated same-mesh connections by default (`SAME_MESH_GATED_*` cells); those without gates run by default with gridded rain alone on a fixed step ([rain](same-mesh-connections.md#rain-with-connections-without-gates)) and with Courant steps without gridded rain ([Courant steps](same-mesh-connections.md#courant-steps-without-gates)), and need `geometry.same_mesh_experimental` with gridded rain and a loss layer or Courant steps (two-mesh and storage-area connections: `route.model_rejected`) | stock BaldEagle p06 and its derivations with rain, loss layers or Courant stepping taken out are L2; derived p03 with Courant stepping after its 20 h initial ramp fails on 6 cycling cells and needs the opt-in, [same-mesh-connections.md](same-mesh-connections.md#courant-stepping) | — |
| d | Multi-threaded 2D on Linux | — | diffusion wave: graded on two threads against the Linux solver of HEC-RAS; BaldEagle p18 and p06 and Chippewa_2D (fixed and Courant) give the same bytes at 1, 2 and 4 threads, [linux-qualification.md](linux-qualification.md#thread-count). SWE-ELM: not started | — |

## Public references

All runs go through RAS Commander on local disk, one core, HEC-RAS 7.0.2 (Windows). Model data
stays outside the repository.

- **Chippewa_2D p02 + uniform storm** (primary): the qualified sediment-off 2D-only
  diffusion-wave plan (`RasPlan.update_run_flags(run_sediment=False)`; the stock plan runs mobile
  bed) with a storm shaped like the pluvial burst plans: one-minute amount frames, 30 dry minutes,
  then 1 inch over 30 minutes, uniform in space, in a four-hour run. Variants `fixed_rain` and
  `adapt_rain` (minimum Courant 0.45, maximum 1.5, five low steps to double, two doublings, two
  halvings). HEC-RAS refuses gridded rain without a RAS Mapper projection ("No projection set");
  the stock `.rasmap` names a missing out-of-project `.prj`, so the script sets the geometry CRS
  with `RasMap.set_project_projection` (ras-commander PR #958).
- **BaldEagleCrkMulti2D p06**: gridded rain, Courant stepping and curve-number infiltration
  beside an internal gated dam. Its breach record is inactive. It first served as the output
  layout reference (variants `fixed_noinf` and `adapt_noinf`, infiltration association cleared);
  stock p06 now runs by default and grades L2.

With the full multi-plan BaldEagle project, `Ras.exe -c <prj> <p06>` (7.0.2) computed p13 and p15
instead of p06. Each reference project therefore lists only the plan under test.

## Native 7.0.2 output layout

### Rainfall (BaldEagle p06, fixed step)

- `Base Output/Unsteady Time Series/2D Flow Areas/<area>/Cell Cumulative Precipitation Depth`:
  float32, base-output rows by all cells, inches, gross depth (before losses), ghost cells 0.
  Attributes: Can Plot, Columns = Cell, Coverage = Average, Location = Cell, Maximum and Minimum
  Value of Data Set, Name = Cumulative Precipitation Depth, Orientation = Scalar, Rows = Time,
  Units = in.
- Per-area `Volume Accounting 2D/<area>`: adds `Precip Excess (acre feet)` and
  `Precip Excess (inches)`. Acre-feet is the source volume; inches is that volume over the summed
  physical cell surface area (760.55756 ac-ft over 26,400.85 ac = 0.34569693 in).
- `Cum Inflow` and `Total Boundary Flux of Water In` include the precipitation excess:
  Vol Ending − Vol Starting − (In − Out) = Error.
- Plan `Volume Accounting` adds `Precipitation Excess (acre feet)` and `(inches)`;
  `Volume Accounting 1D` adds `Precip Excess (inches)` = 0.

Implemented: the run accumulates each accepted step's gross depth per cell, the writer emits the
dataset and the attributes above. Time after the last rain frame is dry: native holds the
cumulative depth constant once the record ends.

Result (Chippewa `fixed_rain`, one core, oneMKL): **L2**. All water-surface and flow series are
bitwise, with no wet/dry disagreement. Precip Excess (29.123281 acre-ft, 1.0000004 in) is bitwise
at area and plan level. The volume error is 0.00771027 acre-ft against native 0.00771031. L1 is
65/85: `Cell Cumulative Precipitation Depth` differs by one float32 ulp in some cells (native
appears to accumulate in single precision), plus face velocities within 7.7e-7 ft/s and
iteration counters. The engine took 1.4 s, native 53 s.

### Courant-controlled stepping (BaldEagle p06, 20 s base, one doubling, no halving)

- `Computation Block/Global/Time` has one row per accepted step (543 rows: 4 at 20 s, then 40 s).
- `Base Output` stays on its own interval; its `Time Step` records the accepted step.
- `DSS Hydrograph Output` stays on its fixed 60 s grid (361 rows) although the solver stepped at
  40 s. Rows between computation steps (180 s, 300 s, …) exist and the block's `Time Step` is 0:
  native samples the hydrograph between steps instead of limiting the step. The rule (hold or
  interpolate) is not yet established.
- New datasets: `Computation Block/2D Global/2D Max Courant` (per step) and
  `2D Max Courant Face` (per step, `[area pointer, face]`); per-area
  `Computation Block/2D Flow Areas/<area>/Max Courant` and `Max Courant Face` with shape (1,):
  the run maximum, not a series; `Computations/Max Courant` and `Max Courant Face` in the base and
  DSS blocks; `Summary Output/2D Flow Areas/<area>/Maximum Face Courant` (2 × faces).
- The SA/2D connection's `HW TW Segments` datasets collapse to one row under adaptive stepping
  (361 rows with a fixed step). Not needed for 2D-only plans without connections.

### Courant stepping rules (Chippewa sweep, 27 native runs)

**Assumed ladder top and output rows (switch; off by default except beside a same-mesh connection).**
`FAST_UNSTEADY_COURANT_ACCEPT_NATIVE=1` turns on the four rules marked "(switch)" below. They are
our assumptions, checked against HEC-RAS 7.0.2 results. `0` leaves them off; any value other than
`0`, `1` or empty exits 2. Unset or empty, they are on for a Courant plan with a same-mesh
connection (with them stock BaldEagle p06 writes every native dataset at its native shape;
without them 50 of its 246 datasets have another number of rows) and off for every other plan.
With the rules on, `solve` prints a note and records `courant_accept_native` in its report.

The switch does not combine with the Courant assumption switches
`FAST_UNSTEADY_2D_COURANT_FACE_VELOCITY`, `FAST_UNSTEADY_2D_COURANT_STEP_FROM_HOURS` and
`FAST_UNSTEADY_2D_COURANT_LADDER_EDGES`: both sides change the same stepping and no test covers
them together. With one of them also on, `capabilities` and `solve` refuse every 2D plan (exit 3)
with a key `switch_conflict.<this variable>+<the other variable>`, and no opt-in waives it.

| Rule (switch) | Off (default) | On |
|---|---|---|
| Largest step | b x 2^(maximum doublings) | assumed ladder period D |
| Adaptive and profile output rows | rows around each instant inside a step | assumed row rule after every step |
| Step of 0.288 s or less | taken | `solve` stops before it unless `plan.2d_adaptive_time_step.short_step` is given |
| Min Courant not below half of Max Courant | solved | refused (`plan.2d_adaptive_time_step.courant_bounds`) |

Established with native 7.0.2 runs of the Chippewa `adapt_rain` source in which one plan setting
changes per run (base step 15 s to 10 min; mapping interval 10 min to 2 h; output and
instantaneous intervals; minimum and maximum Courant; maximum doublings 0 to 3; maximum
halvings 2 and 4; start time; run length). Script: `rain-refs/scripts/step_sweep.py` (outside the
repository).

**Starting step.** Let S = mapping interval / 2^(maximum doublings). With base step b:

- b divides S: the run starts at b (15 s and 30 s with S = 450 s; 120 s with S = 1800 s);
- b > S: it starts at the largest S x 2^m not above b, with m at most the maximum doublings
  (10 min with S = 450 s starts at S; Chippewa p02 with a 2 min mapping interval and four
  doublings, S = 7.5 s, starts a 20 s base step at 15 s and a 1 min base step at 60 s, under both
  the diffusion-wave and the SWE-ELM equation sets: native 7.0.2 runs of that plan, with every
  step of the run in the reproduced ladder). Halvings count down from that starting rung, so a
  maximum Courant of 0.1 takes the 20 s run to 15, 7.5 and then 3.75 s;
- otherwise it starts at S / floor(S / b), halved once (60 s -> 450/7 -> 32.14 s; 120 s -> 150 s
  -> 75 s; 300 s -> 450 s -> 225 s; 20 s -> 20.45 s -> 10.23 s).

The Courant limits, maximum halvings, output and instantaneous intervals, start time and run
length do not change it. Every mapping instant therefore falls on a step boundary; hydrograph
output instants need not. BaldEagle p06 (20 s, 10 min mapping, one doubling: S = 300 s) starts at
20 s, as the rule predicts.

**Step changes.** A step whose `2D Max Courant` exceeds the maximum is accepted and the next step
is halved (75 -> 37.5 -> 18.75 s at Courant 3.33 and 1.66 against 1.5); halvings and doublings
count from the starting step.

**Still steps.** A step in which nothing moves (Courant number 0) is not a low step. It restarts the
count to double, so HEC-RAS holds its starting step while a dry mesh is still. Replaying the ladder on
the Courant numbers HEC-RAS 7.0.2 stored, for a derived Chippewa_2D p02 with a dry mesh and no inflow
for 10 minutes (20 s base step, one core), predicts every step it took:

| Equation set | Steps | Still steps | Wrong steps, still steps restart the count | Wrong steps, still steps count as low |
|---|---:|---:|---:|---:|
| Diffusion wave | 127 | 32 | 0 | 13 |
| SWE-ELM | 143 | 32 | 0 | 13 |

HEC-RAS 6.6 does the same on diffusion wave: eBFE MIDG02 starts dry, doubles its 37.5 s step after
375 s and not after 225 s, and the rule predicts all 984 steps. The other rule that fits MIDG02 (a
count that completes off the doubled grid starts again) fails on a derived BaldEagle p06 with a count
of 3. No SWE-ELM result of 6.6 with still steps was compared; the engine applies the rule there too.
Through 0.6.0 it counted still steps as low under the 7.0 rule set, and on SWE-ELM under both, and
doubled too early on such plans.

**No step is repeated.** Our assumption: a Courant-controlled step is never redone. The Courant
number observed on a step changes only the size of the *next* step, and the step itself stays
accepted, even at 3.33 against a maximum of 1.5. Checked against HEC-RAS 7.0.2 results:

- `Computation Block/Global/Time` has one row per step. It is the running sum of those steps,
  reproduced bitwise (see "Time values"). No rejected or shortened step appears between them.
- `adaptive::NativeStepController::accept(elapsed_ticks, courant)` is the engine's form of this
  rule. It only moves the power-of-two level for the following interval and has no reject
  path. With it, the engine reproduces native water surfaces bitwise in every Courant case in the
  table below. That includes `adapt_rain`, whose first steps exceed the maximum. A redo at the
  halved step would change the state after those steps.

So per-step state that the engine carries across steps needs no rollback. This covers the
infiltration loss state (`LossState::route_trial` once per step, `accept_trial` after it;
docs/2d-infiltration.md, "Courant stepping").

**Largest step (switch).** By default the engine stops at b x 2^(maximum doublings). With
`FAST_UNSTEADY_COURANT_ACCEPT_NATIVE=1` it stops at a ladder period D instead. D is our
assumption, checked against HEC-RAS 7.0.2 run logs and clocks. With P the Plan Information `Base
Output Interval` (the plan's mapping interval) and bmax = b x 2^(maximum doublings), D = P /
trunc(P / bmax) when bmax < P, and D = P otherwise. When P is a whole multiple of bmax, D = bmax;
when it is not, D lies between bmax and 2 x bmax and the ladder climbs one level more than the
setting. For BaldEagle p18c (b = 20 s, P = 5 min, one doubling) the HEC-RAS 7.0.2 run log reports
a largest adaptive step of 42.857 s, not 40 s; for p06 (P = 10 min) it reports 40.0 s. The
assumption uses P, not the plan's Output Interval: for `b20s` (30 min base output, 10 min output)
the Output Interval would give 85.71 / 10.71 s instead of the reported 81.82 / 10.23 s.

A HEC-RAS 7.0.2 run that takes the rung above bmax agrees with the assumption. Chippewa_2D p02
with b = 20 s, one doubling, P = 1 min, Min Courant 5 and Max Courant 11 (bmax = 40 s, D = 60 s)
takes 6 steps of 15 s, 5 of 30 s and then 236 of 60 s from 240 s, and its run log reports a
largest adaptive step of 60 s; the clock has 248 rows. With the switch on, the engine takes the
60 s step without an opt-in and writes the same clock bitwise. Row 0 of
`Computation Block/Global/Time` is -0.0 in the native, as in the engine, and +0.0 in the retained
prediction file; the two compare equal.

"Derived" means the stock p02 with its Courant controls and Base Output Interval changed to those
values. HEC-RAS 7.0.2 ran it on Linux with one core, and it kept no pre-solve file, so the engine
ran on a copy of the native's completed plan file with the four root groups a pre-solve file lacks
removed (Computation Block, DSS Time Series, Results, Unsteady Time Series). The same removal on a
different plan's completed native matches that plan's real pre-solve file in 139 groups and
datasets and differs in three attribute sets only (dates and a file name). The result is L2, not
L1, on one plan and one mesh, and it is not a Windows run.

**Time values.** `Computation Block/Global/Time` (days) is the running sum of the step in hours,
(S / 3600) / k for a step S / k, divided by 24; the last row is the exact end time. This
reproduces every row of four runs bitwise.

**Hydrograph blocks.** `DSS Adaptive Hydrograph Output` records the accepted steps on either side
of each hydrograph instant (578.57 s and 610.71 s around 600 s) with their step in `Time Step`.
`DSS Hydrograph Output` keeps the fixed instants with `Time Step` 0. An instant within 0.002 h
(7.2 s) of a step end takes that end's row unchanged, checking the earlier end first. When it takes
the later end's row and lies at most 0.0017 h (6.12 s) before it, the default adaptive block omits
the row at the step start (480 s in the run below: one adaptive row at +0.68 s, none at -9.55 s). At
6.818 s before the end (the `b20s` 600 s instant) the row is kept although the value snaps. Otherwise
boundary-condition series are interpolated linearly in time between the step start and end (f64
weight, float32 result, bitwise), and `Computations` diagnostics take the nearer row.

**Adaptive rows (switch).** After every step, our row rule (an assumption that matches HEC-RAS
7.0.2 on p18c and stock p06 row for row) decides one row at the step end t, in double-precision
hours, against the next instant T:

- t + 1e-6 h ≥ T: a row. T then advances by one interval, and again while T ≤ t, so instants
  inside one step share the row.
- Otherwise the last row before the instant, when T − t ≤ 2 ((t + dt) − T) + 2e-5 h and
  t + p > T + 2e-5 h (strict). dt is the step just taken and p the predicted step (binary32);
  in seconds, with a = T − t: 3a ≤ 2 dt + 0.072 s and a < dt − 0.072 s.

dt is the step just taken even when the next step is halved or doubled: the HEC-RAS 7.0.2 result
of stock p06 has the row at 39,280 s, where a 40-s step is followed by a 20-s step whose end is the 1-min instant 39,300 s.
The rule gives every row of p18c (6,913) and stock p06 (7,528). `DSS Profile Output` follows the
same rule on the instantaneous-profile instants.

**Steps of 0.288 s or less (switch).** For a step above 0.288 s the first test alone decides every
row: the predicted step p, doubled or not, cannot change it. The row rule is our assumption;
HEC-RAS results agree with it on p18c and stock p06 at the steps those runs take, and no HEC-RAS
run we hold has a step this short, so the engine stops there. `solve` stops before the first
Courant step of 0.288 s or less (exit 3, `verdict` "failed", nothing written, the key
`plan.2d_adaptive_time_step.short_step` in `refusals` and `error`).
`--allow-unqualified-feature plan.2d_adaptive_time_step.short_step` runs it instead and marks the
run unqualified; the `plan.2d_adaptive_time_step` opt-in does not.

**The predicted step.** p above is an assumed predicted next step, chosen with the step itself:
binary32(2 h), with h the step in hours, when a larger ladder step exists and one more step below
the minimum Courant number would complete the count to double, else binary32(h). The test that the
elapsed time lies on the doubled step's grid, and the last step's shortening, are not part of it.
It can change a row only for steps of 0.288 s or less, which no HEC-RAS result we hold reaches.

The default rule (switch off) writes the row at a step start only for an instant inside the next
step, and omits it when the instant is more than 7.2 s past the start and at most 6.12 s before the
end. When the step is longer than the one just taken (the ladder doubled), it writes that row only
where the switch's rule writes the last row before the instant, judged with the step just taken:
3a ≤ 2 dt + 0.072 s, with a the time from the step start to the instant and dt the step just taken.
HEC-RAS 7.0.2 confirms this on a 292,677-cell rain-on-grid plan with a 30-min hydrograph interval:
120-s steps end at 1,680 s and a 240-s step at 1,920 s, and native writes adaptive rows at 0 s and
1,920 s only. The fixed rows then interpolate between the adaptive rows written, not between the
step ends: native's fixed 1,800-s row is the 0-s row moved toward the 1,920-s row by 0.9375 (a
calibration region's WSE Max of 1860.0176 ft, where both step ends hold 1912.125 ft). The earlier
default rule wrote the 1,680-s row and interpolated from it.

The default rule agrees with HEC-RAS 7.0.2 on every credited Chippewa run, but it leaves out a row
of the HEC-RAS result, without a warning, in three cases: after a halving when the instant falls on
the end of the halved step or past it within two thirds of the step just taken (p06 at 39,280 s);
after a halving when the instant falls inside the halved step within 6.12 s of its end; and at a
constant step shorter than about 18.4 s, for an instant more than 7.2 s past the start and within
6.12 s of the end but not within (dt − 0.072 s)/3. It writes an extra row at a constant step longer
than about 18.4 s, for an instant past two thirds of the step just taken. All of these need an
instant off the step grid.

**Snap distance evidence.** Native 7.0.2 snaps an instant to a step end at 6.818 s and
interpolates at 8.182 s, so the threshold lies in [6.818, 8.182) s. The 27-run Chippewa sweep and
one added run (`b20s` settings with a 1-minute hydrograph interval: 224 off-grid instants at every
1.36 s offset from the step ends) match row for row with 0.002 h; 0.0024 h (8.64 s) mismatches 28
rows. The adaptive start row is omitted at 0.68-5.45 s before the step end (64 instants, steps
10.23 s and 20.45 s) and kept at 6.82 s and beyond (all runs), so the default rule's threshold lies
in [5.455, 6.818) s. The assumed row rule's threshold, (dt − 0.072 s)/3, is 3.385 s for 10.23-s
steps and 6.794 s for 20.45-s steps ("Adaptive rows" above).

**Start-up and diagnostics** (found while matching the engine):

- The 2D warmup step is capped at the starting step (0.01 h warmup: 36 s with a 75 s start,
  32.14 s with a 32.14 s start). The first computation row reports the warmup step.
- `DSS Hydrograph Output` diagnostics at an instant inside a step take the nearer adaptive row
  (weight below one half: the earlier); `Time` is elapsed seconds over 86400 (+0 at time zero).
- `DSS Profile Output` carries the adaptive rows. Stamps round the elapsed time to milliseconds.
- `2D Max Courant` is the largest face Courant number of the step (velocity x step / face
  spacing), as the engine's `FaceForcing::maximum_courant` (within 7.5e-8 relative, same faces).
  Row zero is 0 with face -1. Each output row reports the step that ends on it. The per-area
  `Computation Block/.../Max Courant` (shape (1,)) is the last step's value, not the maximum.

### Engine (stage a2)

`Model::run_native_courant` steps on the integer tick clock of `NativeStepController`, writes
native's hour-sum clock, and records the adaptive rows around each hydrograph instant (with the
switch, the assumed row rule, `AdaptiveSchedule`);
`Model::courant_result_tree` writes the four output blocks and the Courant records. The fixed-step
loop is unchanged (the fixed rain output is byte-identical to the previous build).

Comparisons use the parity environment of `harness/release-parity.ps1`: `FAST_UNSTEADY_INTEL_LIBM`
set to HEC-RAS 7.0.2 `x64\libmmd.dll`, and one MKL, OpenMP and rayon thread. Without the Intel
math library the water surfaces stay bitwise but residual and face-velocity bits differ.

Further native rules found while matching:

- The last step closes the window: its length is the end time less the accumulated clock.
- The area warmup step count truncates a binary32 quotient of binary32 hours (352 steps of
  10.23 s and 111 steps of 32.14 s in one hour).

| Chippewa case | Steps | Engine | L1 | WSE |
|---|---|---|---|---|
| fixed step, no rain | 120 s | 0.3 s | 84/84 | bitwise |
| Courant, no rain | 75, 37.5, 18.75 s | 0.5-0.8 s | 122/123 | bitwise |
| `adapt_rain` (rain) | 75, 37.5, 18.75 s | 0.6-1.2 s | 96/124 | bitwise |
| `b2m_c4` (rain, max Courant 4) | 75 s | 0.4 s | 96/124 | bitwise |
| `b1m_o10` (rain, 60 s base) | 32.14 s | 0.5-0.7 s | 89/124 | bitwise |
| `b20s` (rain, 20 s base) | 10.23 s, then 20.45 s | 0.9-1.1 s | 85/124 | bitwise |

### Arithmetic rules

These rules are our own, and their constants are assumptions until HEC-RAS results confirm them.
The results that check each rule are named with it.

- **Rain** (`precipitation.rs`, both rule sets): record times in binary32 hours with
  one extrapolated time before the first record; grid cumulative depths in binary32 (the
  period depth times the fraction, plus the cumulative depth), divided by 12 in binary32; independent step-begin and step-end
  interpolation objects that push the first grid column at or after the binary32 step begin and
  end, interpolate it to the cells as a sequential binary64 weighted sum, and interpolate in time
  linearly; rate = (end - begin) / (3600 x step hours), flushed below 1e-15; the cumulative depth
  sums rate x step seconds in binary64 and is written as binary32(cum) x 12. Chippewa: cumulative
  depth bitwise at every output; residual diagnostics after convergence differ at about 1e-10.
- **Maximum Face Courant** (summary, Courant stepping only): each step, a face's record is
  replaced when the binary32 Courant number exceeds the record's stored *time in days*
  (binary32(binary32(hours) / 24)), not its stored value. Chippewa without rain: 813 of 814 faces
  bitwise against the native record, one face one float32 ulp.
- **6.6 Courant**: under the 6.6 rule set the face Courant number is half the 7.0 value (scale
  0.5, an assumption). Checked by the Chippewa 6.6 step clock, bitwise over 383 rows.

### Still to establish

- The exact thresholds inside [6.818, 8.182) s (value snap) and [5.455, 6.818) s (adaptive start
  row), and whether 6.6/6.7 use the same ones.
- Doubling: count and alignment agree with `b20s`; no run yet doubles more than once.
- Accepted float32-ulp differences: residual diagnostics after convergence with rain, one face of
  the Maximum Face Courant record, the 6.6 rule set's noise-level arithmetic (PARDISO settings).

## Assumption switches

Static-confirmed, ungraded. Each switch is off by default, and no HEC-RAS result has graded it
yet. Set a variable to `1` to turn its rule on. Only the diffusion-wave 2D engine reads them.

| Variable | What changes when it is on |
|---|---|
| `FAST_UNSTEADY_2D_RAIN_AFTER_BOUNDARY_TERMS` | A cell's rain joins its volume balance after every boundary term instead of before them. |
| `FAST_UNSTEADY_2D_COURANT_FACE_VELOCITY` | For the Courant number only: a closed perimeter face carries a velocity while its cell drains below the face invert, a normal-depth face uses its normal-depth flow, and a flow-line face uses the binary32 velocity. |
| `FAST_UNSTEADY_2D_COURANT_STEP_FROM_HOURS` | A Courant step in seconds is its step in hours times 3600. |
| `FAST_UNSTEADY_2D_COURANT_LADDER_EDGES` | A Courant number equal to the minimum counts as low; a step in which nothing moves never does, with or without the switch ([Still steps](#courant-stepping-rules-chippewa-sweep-27-native-runs)); a count to double of 101 or more reads as 0, and 0 doubles at once; the last step also takes a remainder of up to a quarter of itself. |
| `FAST_UNSTEADY_2D_RAIN_SUM_ORDER` | The rain volume is added cell by cell, and each rain interpolation sum runs over two lanes. |

A result made with a switch on is for qualification only.
