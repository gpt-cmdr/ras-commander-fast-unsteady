# 2D rainfall and adaptive time steps (HEC-RAS 7.0.2 first)

Work order: qualify each feature on the default 7.0.2 rule set, then backport it to the 6.6 rule
set ([rulesets.md](rulesets.md)). Until a feature is qualified, the 2D route refuses it; a
qualification run admits it with `--allow-unqualified-feature <key>`, and the capability report
marks it "admitted unqualified".

| Stage | Feature | Refusal key | 7.0.2 | 6.6 |
|---|---|---|---|---|
| a1 | Gridded rainfall, infiltration off, fixed step | `event.2d_rainfall` | L2 on Chippewa (WSE, flow, volume bitwise); rain-depth last bits open | — |
| a2 | Courant-controlled stepping | `plan.2d_adaptive_time_step` | 122/123 without rain (summary Courant envelope open); WSE bitwise on every variant | — |
| a3 | Reference-line output | `geometry.2d_reference_output` | not started | — |
| b | Rainfall with infiltration (curve number, then deficit and constant) | `geometry.2d_infiltration` | curve number: L2 on Chippewa (WSE, infiltration bitwise; excess within 2e-17 in), [2d-infiltration.md](2d-infiltration.md); deficit and constant not started | — |
| c | Connection inside one 2D area | `route.model_rejected` | not started | — |
| d | Multi-threaded 2D on Linux | — | not started | — |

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
- **BaldEagleCrkMulti2D p06** (layout reference only): gridded rain, Courant stepping and
  curve-number infiltration. Its geometry (g09) has an internal dam with active breach data, so
  the engine refuses it; its native files still define the output layout. Variants
  `fixed_noinf` and `adapt_noinf` (infiltration association cleared).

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

Established with native 7.0.2 runs of the Chippewa `adapt_rain` source in which one plan setting
changes per run (base step 15 s to 10 min; mapping interval 10 min to 2 h; output and
instantaneous intervals; minimum and maximum Courant; maximum doublings 0 to 3; maximum
halvings 2 and 4; start time; run length).

**Starting step.** Let S = mapping interval / 2^(maximum doublings). With base step b:

- b divides S: the run starts at b (15 s and 30 s with S = 450 s; 120 s with S = 1800 s);
- b > S: it starts at S (10 min with S = 450 s);
- otherwise it starts at S / floor(S / b), halved once (60 s -> 450/7 -> 32.14 s; 120 s -> 150 s
  -> 75 s; 300 s -> 450 s -> 225 s; 20 s -> 20.45 s -> 10.23 s).

The Courant limits, maximum halvings, output and instantaneous intervals, start time and run
length do not change it. Every mapping instant therefore falls on a step boundary; hydrograph
output instants need not. BaldEagle p06 (20 s, 10 min mapping, one doubling: S = 300 s) starts at
20 s, as the rule predicts.

**Step changes.** A step whose `2D Max Courant` exceeds the maximum is accepted and the next step
is halved (75 -> 37.5 -> 18.75 s at Courant 3.33 and 1.66 against 1.5); halvings and doublings
count from the starting step.

**Time values.** `Computation Block/Global/Time` (days) is the running sum of the step in hours,
(S / 3600) / k for a step S / k, divided by 24; the last row is the exact end time. This
reproduces every row of four runs bitwise.

**Hydrograph blocks.** `DSS Adaptive Hydrograph Output` records the accepted steps on either side
of each hydrograph instant (578.57 s and 610.71 s around 600 s) with their step in `Time Step`.
`DSS Hydrograph Output` keeps the fixed instants with `Time Step` 0. An instant within 0.002 h
(7.2 s) of a step end takes that end's row unchanged, checking the earlier end first. When it takes
the later end's row and lies at most 0.0017 h (6.12 s) before it, the adaptive block omits the row
at the step start (480 s in the run below: one adaptive row at +0.68 s, none at -9.55 s). At
6.818 s before the end (the `b20s` 600 s instant) the row is kept although the value snaps. Otherwise
boundary-condition series are interpolated linearly in time between the two adaptive rows (f64
weight, float32 result, bitwise), and `Computations` diagnostics take the nearer row.

**Snap distance evidence.** Native 7.0.2 snaps an instant to a step end at 6.818 s and
interpolates at 8.182 s, so the threshold lies in [6.818, 8.182) s. The 27-run Chippewa sweep and
one added run (`b20s` settings with a 1-minute hydrograph interval: 224 off-grid instants at every
1.36 s offset from the step ends) match row for row with 0.002 h; 0.0024 h (8.64 s) mismatches 28
rows. The adaptive start row is omitted at 0.68-5.45 s before the step end (64 instants, steps
10.23 s and 20.45 s) and kept at 6.82 s and beyond (all runs), so that threshold lies in
[5.455, 6.818) s. The rule also explains the `b20s` 600 s row that the earlier nearest-row rule missed.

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
native's hour-sum clock, and records the adaptive rows around each hydrograph instant;
`Model::courant_result_tree` writes the four output blocks and the Courant records. The fixed-step
loop is unchanged (the fixed rain output is byte-identical to the previous build).

Comparisons use the parity environment: `FAST_UNSTEADY_INTEL_LIBM`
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

### Native arithmetic

Further native rules, now implemented:

- **Rain** (`precipitation.rs`): record times in binary32 hours with
  one extrapolated time before the first record; grid cumulative depths in binary32
  (`per * fraction + cum`), divided by 12 in binary32; independent step-begin and step-end
  interpolations that take the first grid column at or after the binary32 step begin and
  end, interpolate it to the cells as a sequential binary64 weighted sum, and interpolate in time
  linearly; rate = (end - begin) / (3600 x step hours), flushed below 1e-15; the cumulative depth
  sums rate x step seconds in binary64 and is written as binary32(cum) x 12. Chippewa: cumulative
  depth bitwise at every output; residual diagnostics after convergence differ at about 1e-10.
- **Maximum Face Courant** (summary, Courant stepping only): each step, a face's record is
  replaced when the binary32 Courant number exceeds the record's stored *time in days*
  (binary32(binary32(hours) / 24)), not its stored value. This is native's comparison and is
  reproduced as is. Chippewa without rain: 813 of 814 faces bitwise, one face one float32 ulp.
- **6.6 Courant**: (|vA + vB| x 0.5 x step) x inverse length with vB zero under diffusion wave,
  exactly half the 7.0 value (|v| x step x inverse length under diffusion wave).

### Still to establish

- The exact thresholds inside [6.818, 8.182) s (value snap) and [5.455, 6.818) s (adaptive start
  row), and whether 6.6 uses the same ones.
- Doubling: count and alignment agree with `b20s`; no run yet doubles more than once.
- Accepted float32-ulp differences: residual diagnostics after convergence with rain, one face of
  the Maximum Face Courant record, the 6.6 rule set's noise-level arithmetic (PARDISO settings).
