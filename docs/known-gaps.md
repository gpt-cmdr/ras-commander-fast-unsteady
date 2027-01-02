# Known gaps

This page is the full technical list of what `fast-unsteady` refuses, runs with a warning or computes
differently from HEC-RAS. To check one plan, run `fast-unsteady capabilities <PLAN_HDF>` rather than
reading the whole page.

## At a glance

| Area | Main limits | Details |
|---|---|---|
| 1D | Pipe networks are refused. Some gate, culvert and pump forms, and options such as a 1D theta below 0.6, are refused or need an opt-in. | [Structures and boundaries](#structure-and-boundary-condition-gaps) |
| 1D with 2D | Lateral weirs into one diffusion-wave area are supported. Direct reach-to-area connections, finite volume with 2D and several coupled areas need an opt-in. Shallow water coupled to 1D is limited. | [Major gaps](#major-gaps) |
| 2D equations | Diffusion wave has the widest support. Shallow water (SWE-ELM, SWE-LIA) supports fewer structures, boundaries and options. Mixed equation sets are refused. | [Solver coverage](solver-coverage.md) |
| Rain and infiltration | Gridded rain with curve-number, Green-Ampt or deficit-and-constant losses runs in the tested forms. | [Infiltration](2d-infiltration.md) |
| Breaches and 2D bridges | Breaches within one 2D area, or from storage into it, run by default in the tested form. 2D bridges run with a warning or need an opt-in. | [Breach](2d-breach.md), [bridges](2d-bridges.md) |
| GPU | Every GPU solver is experimental and unqualified. | [Solvers and platforms](#solvers-and-platforms) |
| Platforms | On Linux, qualified results are limited mainly to 2D diffusion wave. | [Linux qualification](linux-qualification.md) |
| SI units | Limited to tested 2D forms, without DSS output. | [SI units](si-units.md) |
| Outputs | Some DSS records, restart files and extra variables are not written. The run reports each one and exits with code 4. | [Omitted outputs](#omitted-outputs-reported-not-refused) |
| Cells that do not settle | Where HEC-RAS itself oscillates or does not converge, the two can differ by several feet in isolated cells. | [Cells that never settle](#cells-that-never-settle-ebfe-spring) |

## How refusals work

The engine refuses any plan feature it cannot reproduce, **before any output is written**. A refused
plan exits with code 3, and `fast-unsteady capabilities <PLAN_HDF>` lists every refusal with a
stable key and a short detail. Run that plan with official HEC-RAS. A plan that
runs but requests outputs the engine does not produce exits with code 4 (see
[omitted outputs](#omitted-outputs-reported-not-refused)).

A feature the engine does reproduce, but that is not qualified against HEC-RAS, either runs with a
warning or stops the plan: see [run with a warning, stop, or a choice](#run-with-a-warning-stop-or-a-choice).

The refusal policy is default-deny: a plan group, boundary-condition type or option the engine does
not recognize is refused even if it has no specific key below.

## Omitted outputs (reported, not refused)

Five plan outputs are outside what the engine produces, and one results dataset is left out. A plan that requests one still runs: the
results HDF is written, `<RESULT_HDF>.omitted_outputs.json` records each omission, stderr carries a
warning line per omission, and the CLI exits **4** instead of 0, for every omitted output, a DSS record included. `capabilities` reports the same
record and exits 4 for a supported plan with omissions. Parity covers the results HDF only. The
layout, the keys read and the exit-code rules are in [omitted outputs](omitted-outputs.md).

| Family | Output not produced | Request seen in |
|---|---|---|
| `restart_write` | A restart or initial-conditions file at a time, at simulation end, or at a fixed date and time. A later plan that starts from it will not find it. | `.b##` `Write Restart File`; plan text `Write IC File*` |
| `dss_output` | Records of the [project DSS file](dss-output.md) without a writer: 1D cross sections and profiles, inline and lateral structures, bridges, pump stations, pipe networks and internal boundary lines. The whole file for an SI Units plan, an ensemble, `--no-dss`, or an existing file that is not HEC-DSS 7. The entry goes when every requested record was written. | `.b##` `Write DSS File = T` (every sidecar in the retained oracle mirror) |
| `write_detailed` | Detailed computation output. | plan text `Write Detailed` |
| `computation_level_output` | Computation-level output. | plan text `Computation Level Output *` |
| `hdf_additional_output` | The additional 2D result variables the plan names that the run did not write: any name other than the five in [additional 2D outputs](#additional-2d-outputs), or those five on a SWE-ELM area coupled laterally to a 1D river. Names the run wrote are dropped from the entry after the solve; the entry goes when none is left. | plan HDF `Plan Parameters` `HDF Additional Output Variables` |
| `connection_output` | `Structure Variables` and its station attributes for a same-mesh SA/2D connection without gates and without a centerline profile. HEC-RAS 7.0.2 reports that dataset's stages at the low point of the profile; without one the dataset is left out, never filled. | plan HDF `Geometry/Structures/Attributes` (no `Gate Groups/Attributes` row for the connection) and `Table Info` |

The 2D diffusion-wave restart writer writes the files of a qualified plan and drops
`restart_write` from the omission record. A refused plan records the refusal in
`restart_write.refusal` and keeps the output in the omission record:

- `restart.write_2d_version`: release, units and rule set.
- `restart.write_2d_scope`: model form (any infiltration layer other than a fixed-step
  curve-number layer without percent impervious; on the VRAM-resident backend, any
  infiltration layer).
- `restart.write_time_unaligned`: a Courant write time off the ladder's largest step.
- `restart.write_2d_missing_step` and `restart.write_2d_state`: the accepted checkpoint.

See [restart output](restart-write.md).

Only `hdf_additional_output` is requested in the plan HDF; `connection_output` is read from its structure table. The plan text is read only when it sits beside
the plan HDF; without it the `write_detailed` and `computation_level_output` families and the
fixed-date and recurring restart requests are listed as `unchecked` in the record.

### Inputs the solver does not read

These run by default and are listed in the capability report. No HEC-RAS result has been compared
for any of them (assumed, ungraded).

| Input | What the run does |
|---|---|
| Reference lines and points (2D) | Written by default on standalone 2D plans in US customary units, on both equation sets; other routes list them as omitted outputs (exit 4). See [omitted outputs](omitted-outputs.md#2d-reference-locations). A line whose name contains `centerline` is refused. |
| `Observed Data` | Runs; the solver does not read the observations. |
| Ineffective-area polygon layer (2D) | Runs; the solver reads the stored mesh and cross section tables, not the polygons. |

### Input admitted on request

`--allow-unqualified-feature geometry.2d_ic_points`, on 2D-only diffusion wave, sets cells to the
initial-condition point levels stored in the plan HDF where they are above the start level. A level
below the area's starting level, or a nonzero `IC Point Fixed`, is refused. No HEC-RAS result has
been compared (assumed, ungraded).

[Independent fixed-step diffusion-wave areas](2d-independent-areas.md) accept one regular
period-depth record per area by default. A mesh can also have no record. Repeated or
unknown targets stop the plan before the solver starts.

For a single area, `--allow-unqualified-feature bc.2d_precipitation_hydrograph` enables rainfall excess from one
area-wide record in a US customary 7.0 diffusion-wave or standalone SWE-ELM plan. The
compiled times are elapsed days from simulation start. Each step applies one rate uniformly
across the physical cells. Rainfall stops after the last ordinate on fixed and Courant steps.
The form requires one 2D area without storage areas or global precipitation. Only diffusion
wave allows opted-in same-mesh connections with this record. An area record also selects
the precipitation form of the reported normal-depth line stage.

With no initial ramp or warm-up steps, a fresh start may have nonzero imposed inflow.
Row 0 reports that flow on the boundary line and divides it among its faces at their
initial cell stages. The mesh starts at rest. A normal-depth outlet reports zero flow
and the initial pool level raised to each face invert, or the inverts for a dry start.
The line reports the lowest of those stages. The first hydraulic step then applies the
outlet and the first rain rate. A withdrawal at time zero requires diffusion wave with
an initial pool above at least one physical cell bed. Restart, prior-water-surface and
combined warm-up starts remain outside this zero-ramp form with imposed flow. See the
[one-core comparisons](2d-rain-adaptive.md#area-rain-with-inflow-at-time-zero).

Flooding from a stage boundary alone leaves a still normal-depth outlet at its inverts
on row 0. In a fixed-step SWE-ELM variant of Chippewa_2D p02, a 679 ft stage on
Downstream flooded the cells at Upstream. The five outlet faces reported their inverts
and the outlet line reported 667.67474 ft with zero discharge (HEC-RAS 7.0.2).

On regular records, the second ordinate sets the first rate back to simulation start, even
when the first ordinate is later than one interval. Use a zero second depth for a dry lead.
On same-mesh connections with a record starting at zero or one interval late, warm-up steps
take the same rate, counted in cumulative depth and starting volume, and so do those of an area
without connections ([warm-up steps](#warm-up-steps-short-steps-and-windows-of-part-intervals)). A loss
layer takes its part of that rain, and its state carries on into the run.

The first ordinate's own depth is not read when the record starts one interval after time zero
or at time zero (that period ends before the simulation), wet or dry. HEC-RAS 7.0.2 gives bitwise
the same results for a wet and a dry first ordinate in both forms: San Gabriel 503 p04 (122,457
cells, diffusion wave, 30 s step, 1-minute PER-CUM record from DSS), one-core Wine runs of the
plan as compiled (first ordinate 0.0012060 in at 1 min), with it set to 0.5 in and to 0, and of
the record shifted to start at time zero with 0.5 in and 0: L1, 141 of 141 datasets per pair.
The engine reproduces that equality bitwise. The same rule holds for later regular records
in the [Chippewa checks](2d-rain-adaptive.md#rain-at-the-record-edges). With the first ordinate at the
simulation start (`t0 = t_start`) this is the standard HEC-DSS `PER-CUM` (end-of-period) reading:
row 0 has no preceding interval inside the run. With the record one interval late
(`t0 > t_start`, as the published San Gabriel 503 p04 is), HEC-RAS 7.0.2 still drops row 0's
depth and gives no warning (a three-way native ablation, row 0 at 0.0 in, 0.5 in and as
published: L1, 141/141 bitwise). The engine reads it the same way, and `solve` warns on stderr and
under `warnings` in its receipt whenever row 0 is not zero; the results are the same with and
without the warning. To retain the first depth, include a zero one interval before it
and cover that period in the simulation ([first ordinate](2d-rain-adaptive.md#area-precipitation-hydrograph-the-first-ordinate)). Against the native runs, the
engine's San Gabriel 503 results (1 h, `bc.2d_precipitation_hydrograph`) keep 99.9992% of cells
within 0.01 ft (p99.99 0.00012 ft; one cell at 0.0102 ft) and a volume gap of 7e-7% of inflow;
the record shifted to time zero keeps every cell within 0.0036 ft. Neither meets L2: the
reference-line series are omitted outputs, and the largest boundary-line flow difference is 10%
(as compiled) and 3.7% (shifted) of a peak of about 0.3 cfs.

The one cell over 0.01 ft and that flow are one isolated cycling sliver (see the normal-depth
outlet cells below). The cell drains through one face of the normal-depth line `BC Line 2`. Its
wetted surface is 52 ft2 at 0.07 ft deep, and the face's outflow rises about 5 cfs per foot of
stage. The outflow is taken at the step-start stage, so over a 30 s step it removes about three
times the change it reacts to, and the cell alternates on successive steps. A native run of the
plan as compiled with its output every step (30 s, 121 rows) shows the cycle starting about
3,300 s in. Both results agree to the stored precision before then (within 6e-5 ft), and their
difference grows by about 1.7 times a step after it. In the final minute the native stage
alternates 657.1695, 657.1673, 657.1765, 657.1649 ft and the engine's 657.1712, 657.1643,
657.1817, 657.1547 ft. Over the 121 steps one other cell exceeds 0.01 ft: a second cycling cell
(about 33 ft2 of wetted surface), whose native stage alternates by up to 0.13 ft between about
37 and 43 minutes. The engine follows that cycle within 0.0154 ft. Damping either cycle would
move the engine away from the native result.

A plan whose only connections are same-mesh ones runs its connection warm-up at the stored
warm-up step taken to five decimals of an hour: a stored 0.008333 h (30 s to six decimals) runs as
0.00833 h, 29.988 s, which is the first row's step length and the warm-up rain depth of that same
comparison. A stored value of five or fewer decimals is unchanged. Assumption, from one plan.

The record composes with the SCS curve-number layer and with Courant-controlled stepping (the
latter behind `plan.2d_adaptive_time_step` where the plan needs it, the curve-number layer under
Courant stepping behind `geometry.2d_infiltration.courant`, which acts only with
`FAST_UNSTEADY_CN_ROUNDING_NATIVE=1`). Under Courant stepping the record is a constant-rate
period series: with ordinates `[days, inches]` stored as `f32`, `hours = f32(days * 24)`, the
constant interval `dt = hours[1] - hours[0]` and `ft_per_hour[k] = depth[k] * f32(1 / (dt * 12))`,
a step takes the row `k >= 1` with the smallest `hours[k] >= t_end` (`t_end` the step end in `f32`
hours), at the uniform rate `f64(f32(ft_per_hour[k] / 3600))` ft/s over the whole step. If
there is no such row, the step is dry. A step ending on the last ordinate takes the last rate.

Fixed steps use the same row selection, including across record times, with different rounding.
The period rate and a difference of cumulative depths differ by about 1e-7 of the rate.
The precise `f32` operations in HEC-RAS are unknown. The closest form found is
`depth / interval * seconds * f32(1 / 43200) / seconds`, the
interval in hours and in seconds. Two HEC-RAS 7.0.2 plans give the native rates of 22 periods, read
back from their water surfaces (a 15-minute and a 30-minute record). The form has 16 of them and is
one digit high on the other six. No product or quotient chain with two constants fits: over every
`f32` first constant and any second one, the best matches 19 of the 21 periods of the 15-minute
record. Starting such a chain with one of 16 usual unit or interval constants gives at most 20 of
21, as often as chance would. The digit matters where a mesh amplifies it. One digit in the first
period of a 138,000-cell plan decides between 0.005 and 0.035 ft. One digit in a few periods of a
300,000-cell plan moves 1,506 cells by more than 0.01 ft. Irregular fixed-step records retain
the cumulative-depth fallback.

Curve-number layers that mark missing data are read only with `FAST_UNSTEADY_CN_ROUNDING_NATIVE=1`
(assumptions, ungraded): a negative minimum infiltration rate other than -9999 sets no floor (`0`), and a `NaN`
`SCS Initial Loss Reset Time` never resets, because the strict test `dry + dt > reset` is then
never true. Without the switch both layers keep their `route.model_rejected` refusal. Under the
HEC-RAS 6.6 rule set the first rule needs no switch ([graded on eBFE MIDG02](2d-infiltration.md#base-overrides)).
The empty value, -9999, needs none under either rule set.

The default boundary refusal is `bc.unsupported_type`. With the opt-in, an empty group,
duplicate records or an unsupported table returns `bc.precip_hydrograph_out_of_scope`.


One-core HEC-RAS 7.0.2 reference runs of four derived Chippewa_2D p02 cases were compared
against Linux oneMKL. Each meets the 2D comparison limits of 0.02 ft for water-surface
elevation and 0.1% of inflow for volume. The dry-start case uses two normal-depth perimeter boundaries and starts without any wet cells or imposed inflow.

| Case | Max WSE difference (ft) | Max relative flow difference | Volume difference (% of inflow) | Bitwise datasets |
|---|---:|---:|---:|---:|
| uniform | 0 | 2.72062915e-08 | 2.29403316e-10 | 63/85 |
| dry-start | 6.10351562e-05 | 7.20820103e-08 | 1.15922571e-08 | 55/85 |
| truncated | 0 | 2.72062915e-08 | 2.29403316e-10 | 63/85 |
| zero-control | 0 | 0 | 9.2202281e-11 | 65/85 |

A separate dry-start run with upstream flow and downstream stage boundaries is at L2: the
largest WSE difference is 6.10351562e-05 ft and the flow difference is zero (Windows, faer,
2026-12-29). Every stage and flow of both lines is HEC-RAS's on the first row. Before v0.7.0 the
initial downstream stage per face was 14.7094727 ft off, because the engine reported the
hydrograph of a stage line whose `Use Initial Stage` is off.

`--allow-unqualified-feature plan.2d_equation_set` admits one finite-difference reach linked to one
SWE-ELM area by broad-crested lateral weirs. This route uses fixed steps, unit theta and computed
initial conditions. The separate area warm-up and `Use Velocity into 2D` settings must be zero. The
same discharge enters both continuity equations with opposite signs. The SWE-ELM face velocity
uses the wetted crest area. The CLI takes this key with a warning on oneMKL unless
`--qualified-only` is set. Other admitted solvers need it explicitly. All these runs are
`unqualified`. The same key admits the SWE-LIA forms that are not at L2
(`plan.2d_equation_set` under [Major gaps](#major-gaps)).

### Additional 2D outputs

A plan that names `Face Flow`, `Face Water Surface`, `Face Shear Stress`, `Face Eddy Viscosity` or
`Cell Velocity` in `HDF Additional Output Variables` gets them in the results HDF, in the native
7.0.2 layout and attributes. The routes that write them are the fixed-step and Courant routes of
a standalone diffusion-wave area and of a 2D-only SWE-ELM area. A written name leaves the
`hdf_additional_output` omission entry, so it no longer makes the solve exit with code 4. A name
the route does not write stays in that entry: a SWE-ELM area coupled laterally to a 1D river
writes none of the five time series. A SWE-LIA plan on a fixed step without rainfall writes them
by default: L2 against HEC-RAS 7.0.2, with `Face Flow` within 0.045 cfs (3.5e-6 of the peak). Beside
rainfall or Courant stepping, where no HEC-RAS SWE-LIA result has them, the plan is refused unless
`--allow-unqualified-feature plan.2d_equation_set` is given.
The explicit VRAM-resident backend refuses such a plan, as it refuses reference outputs.

- **`Face Flow`** (cfs): the face discharge the solver stored, through the table the face
  velocity uses.
- **`Face Water Surface`** (ft): the stage the face section was taken at. For an interior face
  this is the bed-limited stage of its two cells; a perimeter face is floored at its invert.
- **`Face Shear Stress`** (lb/ft², signed with the face velocity): water density 1.94 times
  `R g / K^2` times the friction speed times the face velocity. `g` is the plan's float32
  gravity; `R` and `K = R^(2/3) / n'` are the face section's. The friction speed is the solver's
  own: for diffusion wave, `K` times the root of the face's water-surface gradient magnitude from
  the step's face terms; for SWE-ELM, the speed of the accepted sweep's friction factor.
- **Summary `Maximum Face Shear Stress`**: zeros for every face, as HEC-RAS 7.0.2 writes it. It is
  not a usable maximum; take the maximum from the `Face Shear Stress` series.
- **`Face Eddy Viscosity`** with `Cell Eddy Viscosity - Eddy Viscosity X` and `- Y`: zeros, and only
  for a plan whose turbulence formulation is `None`; any other formulation is refused.
- **`Cell Velocity - Velocity X` and `- Y`** (ft/s): per cell, the least-squares fit of the face
  normal velocities weighted by each face's flow area over the cell plan area, floored at 0.001.
  The area is the one the reported `Face Flow` and `Face Velocity` imply. With HEC-RAS's own face
  values as inputs, this rule gives HEC-RAS's cell velocity for every cell of every row of the
  diffusion-wave and SWE-ELM natives below, so a cell that differs inherits the difference of its
  face velocities. Not written for SI projects, or for a plan that carries a
  `CELL_VELOCITY_PEROT`, `PEROT_UH` or `WLS` keyword.
- **Starting row.** On the first output row a perimeter face reports its own cell's stage,
  floored at the face invert, and its shear comes from that section. A face of a stage line
  differs:
  - `Face Water Surface` is the line stage where the cell stands no higher. Otherwise it is the
    bed-limited stage between the cell stage `c` and the lower stage `s - (c - s)`, with `s` the
    line stage floored at the invert and a bed step from the face invert to the top of the
    cell's volume table.
  - `Face Flow` on diffusion wave is the boundary flow times the ratio of the conveyance at that
    `Face Water Surface` to the conveyance at the line stage. On SWE-ELM and SWE-LIA it is the
    written face velocity times the area there. `Flow per Face` of the line keeps the boundary
    flow, as in HEC-RAS.

  Five references hold these rules on all 79 perimeter faces: `Face Water Surface` is bitwise, and
  `Face Flow` within 0.0005 cfs. They are one
  mesh with flow and stage lines: the four below and a SWE-LIA run. A normal-depth line takes the
  own-cell rule by assumption. No reference has a line stage above its cell on this row, or a
  stage face whose ghost cell is on its first side.

One-core Linux HEC-RAS 7.0.2 references of Chippewa_2D p02 (20 s base step, flow and stage
boundaries) name all five variables. The engine was graded against them on Windows with faer
(2026-12-29). All four are at L2. The SWE-ELM reference's 36 standard datasets are bitwise those of
the same plan without the request. Each cell is the largest absolute difference, with the first
row (the starting state) left out in brackets:

| Dataset (largest native value, diffusion wave) | Diffusion wave, fixed step | SWE-ELM, fixed step | Diffusion wave, Courant | SWE-ELM, Courant |
|---|---:|---:|---:|---:|
| `Face Velocity`, standard, for scale (4.9 ft/s) | 2.4e-7 (2.4e-7) | 1.1e-6 (1.1e-6) | 2.4e-7 (2.4e-7) | 7.6e-7 (7.1e-7) |
| `Face Flow` (13,060 cfs) | 0.20 (0.00049) | 0.060 (0.00049) | 0.14 (0.00049) | 0.048 (0.00049) |
| `Face Water Surface` (708 ft) | 0.00055 (0) | 0.00012 (0) | 0.00043 (0) | 6.1e-5 (0) |
| `Face Shear Stress` (0.23 lb/ft²) | 2.3e-6 (1.5e-8) | 9.2e-7 (1.5e-8) | 1.5e-6 (1.5e-8) | 6.9e-7 (1.5e-8) |
| `Cell Velocity - Velocity X` (1.8 ft/s) | 0.0011 (1.2e-7) | 0.00041 (1.8e-7) | 0.0011 (1.2e-7) | 0.00042 (1.2e-7) |
| `Cell Velocity - Velocity Y` (4.8 ft/s) | 0.012 (4.8e-7) | 0.0061 (5.1e-7) | 0.012 (4.8e-7) | 0.0061 (4.8e-7) |
| `Face Eddy Viscosity`, `Cell Eddy Viscosity - X` / `- Y` | bitwise | bitwise | bitwise | bitwise |
| Summary `Maximum Face Shear Stress` | bitwise | bitwise | bitwise | bitwise |

Every additional dataset carries the native attributes. After the first row every additional
dataset is HEC-RAS's to float32 rounding. On the first row only interior faces, and the cell
velocities, still differ.

Known differences:

- **Starting-row flow on interior faces.** On the first row, interior faces differ from HEC-RAS
  by up to 0.20 cfs in `Face Flow` (1.5e-5 of the peak) and 0.0006 ft in `Face Water Surface`.
  `Cell Velocity` differs by up to 0.012 ft/s there, on a few cells.
- **Starting row on the `gpu-amg-vram` route.** Its stage faces take the new `Face Flow` and
  shear, but their first-row `Face Water Surface` is still the own-cell stage, up to 0.02 ft
  off on the references. Later rows are not affected.

## Equivalence claims and native spread

Use L1 exact for bitwise agreement with the pinned Windows HEC-RAS 7.0.2 native at fixed inputs, mode,
and effective cores. Use L2 when WSE is within 0.01 ft, relative discharge is within 0.1%, and the
other L2 comparator checks pass. The proposed Envelope tier compares against the measured HEC-RAS
spread for the same case, including any spread among repeats at fixed settings. Report the metric,
observed envelope, and pair count. Use the strongest tier reached.

For 2D plans, `harness/compare.py` also reports bulk physical-cell WSE agreement (`%` of cells within
the WSE tolerance, `p99.99`, and the count of cells exceeding the tolerance) alongside the strict
`L∞` maximum. Isolated cycling micro-slivers — degenerate mesh cells undergoing unphysical
step-to-step wet/dry limit cycles whose phase shifts even under mathematically equivalent solver
orderings — are not behavior the engine seeks to mimic; strict L1/L2 gates remain unchanged, and
both bulk agreement and the isolated outlier count are reported side by side.

### Cells that never settle: eBFE Spring

Compare engines on converged answers. A cell that HEC-RAS leaves over its own tolerance, or that flips back
and forth from step to step, has no settled answer to match: small rounding differences shift its phase, and
two correct runs then disagree by the size of the flip. eBFE Spring (343,014 cells, 340,163 of them physical,
Diffusion Wave, 3 h, HEC-RAS 7.0.2 on Linux with one core, main `c829726`) shows both sides. The storm is typed
in, 10 inches in 7 h, because the model's rainfall record is missing.

| Computation step | HEC-RAS steps accepted over its 0.01 ft tolerance | Cells ever over 0.01 ft, output every 30 min | Largest difference, ft |
|---|---|---|---|
| 1 min, as delivered | 128 of 180 | 302 | 5.20 |
| 10 s | 0 of 1,080 | 1 | 0.38 |

With output every minute, the cells sort as follows. The sort uses only the HEC-RAS file and the plan's 0.01 ft
tolerance, never the differences between the engines.

| Cell, according to HEC-RAS | 1 min step: cells | over 0.01 ft | largest, ft | 10 s step: cells | over 0.01 ft | largest, ft |
|---|---|---|---|---|---|---|
| Unconverged: over tolerance in an accepted step | 41 | 41 | 7.20 | 0 | 0 | |
| Flip-flop: turns around on consecutive saved rows by more than 0.01 ft both ways, 3 times or more | 12,659 | 353 | 5.23 | 429 | 3 | 0.46 |
| Beside: within 2 faces of one of those | 80,469 | 75 | 0.27 | 3,443 | 2 | 0.030 |
| Settled: all others | 246,994 | 4 | 0.0548 | 336,291 | 0 | 0.0086 |

- The flip-flop is HEC-RAS's own behavior, and the engine follows it with
  [`--follow-ras-exactly`](converged-steps.md), as in these runs. By default it now redoes the steps that do not
  converge. The same sort on the engine's file finds
  12,704 flip-flop cells at the 1 min step, 12,696 of them the same cells, and exactly the same 429 at 10 s.
  Of the 8 that only the engine has, none swings by more than 0.05 ft, and each also turns around once or twice in HEC-RAS.
- At the 1 min step, three of the four settled cells over 0.01 ft are 3 faces from a flip-flop cell. The other
  alternates by about 0.006 ft in HEC-RAS, below the 0.01 ft that counts as a flip-flop here.
- At 10 s, the one cell over 0.01 ft in 30 min output holds under 1 ft of water and drains through the
  normal-depth line `BC Line 15`. It is one of the 429.
- At 10 s, rows are saved every sixth step, so a flip-flop from step to step can be missed. A missed one would
  count as settled, which makes the last row stricter, not looser.

`harness/compare.py` grades such plans as `L2-settled` by the rules in [settled-parity.md](settled-parity.md).
At the 1 min step Spring is `not graded`. At 10 s it is `L2-settled`. Flow through `BC Line 15` differs by up to
53.6 cfs (33% of its peak), only at faces of cells that don't settle, so it is listed, not graded.

The native Chippewa SWE-ELM case spans 0.162720 ft WSE across 32 pairs. The p17 study variant spans
0.012573 ft WSE and 0.316829% relative discharge across 32 pairs. The C7 bridges-only Diffusion Wave
envelope is 0.00073242 ft WSE and 0.00001523% relative discharge across 32 pairs. Its Windows repeat
pairs at one and eight cores and Linux repeat pairs at one core meet L1. The Linux eight-core
mode-0 repeats fail L1 and meet L2, with maximum differences of 0.00018311 ft WSE and 0.00000812%
relative discharge. The measured envelope can explain the scale of a difference while the applicable
L2 limits and feature-admission rules remain in effect. See the
[C7 repeat and mode comparisons](../equivalence/README.md#c7-mode-0-repeat-pairs).

Known discrepancy, Rio Grande de Manati Lower Reach (MN01, MN02, MN03, MN06, MN07, MN09):

L1 on Windows 0.1.0-exp (Dec 2). Linux main against the same natives, labelled by maximum difference (1D L1 ≤ 0.01 ft, L2 ≤ 0.1 ft; volume ≤ 0.1% of inflow): MN01, MN02, MN03 and MN06 are 1D L1 (max WSE diff 3.05e-5, 6.87e-5, 0.0045 and 0.00061 ft); MN07 and MN09 are 1D L2 (0.0133 and 0.0102 ft). Every volume gap is at most 2.1e-4% of inflow. Each row's flow difference and bitwise count are in `equivalence/evidence.json`. Windows check of current main pending.

Known discrepancy, open-data refinement study, 2M-cell level (OB-Ref-2M, 3 h rain on the mesh):

Four cells at the toe of an overtopped berm differ from the single native run by 0.09 to
0.225 ft in Maximum Water Surface. These cells lie on the steep spill slope below the berm.

- **The engine runs agree in envelope.** faer at 8 threads and `gpu-amg-vram` at default and
  tight tolerance, three repeats each, differ by 0.016 ft at most at these cells. The
  `gpu-amg-vram` repeats are bitwise identical. Their rows part inside the window below and
  then come back together.
- **When it starts.** The two berm faces start to overtop at about 1.55 h, at a stage 0.1 to
  0.2 ft above the last knot of their property tables. The engine's rows at these cells equal
  the native rows to the output resolution through 1.6 h.
- **Step-scale swings.** At 1-minute output, the engine's spill cells swing by up to 1.5 ft
  between consecutive minutes from 1.55 h to 1.75 h, and again from 2.42 h. The maximum falls in
  the first window: 1.62 to 1.74 h in the engine, 1.74 to 1.76 h in native.

With native 1-minute output and native per-step iteration records over 1.5 to 2.0 h, these
causes are ruled out:

- **Native thread count.** The native 4-core and 8-core runs agree within 0.0006 ft at the
  pocket cells, and their envelopes agree within 0.0031 ft. Native is repeatable here.
- **The local re-solve rule.** The engine gives the same 0.2253 ft with the host local rule of
  this tree and with the host rule of the same-mesh breach work, on faer and on `gpu-amg-vram`
  (`FAST_UNSTEADY_GPU_DW_LOCAL_RULE` `solve` and `outer`).
- **The iteration limit.** Native never reaches it. Every step from 1.5 to 2.0 h ends after
  one outer iteration of 3 to 5 inner solves (limit 20), and the outer correction stays below
  0.009 ft. The engine's native iteration cap therefore has nothing to act on.
- **The berm faces.** The engine's velocities at the two berm faces equal native's within
  0.01 ft/s through 1.70 h.

What the rows show:

- **How the difference grows.** Both models swing the spill cells by up to 1.5 ft between
  consecutive minutes from 1.55 h. Native's per-step outer correction alternates step by step,
  about 0.0053 ft and then 0.0007 ft.
  - Through 1.6 h the engine's rows equal native's to the float32 output resolution (about
    1e-4 ft at these stages). The difference reaches 0.0002 ft at 1.633 h and 0.003 ft at
    1.65 h.
  - From 1.68 h it grows roughly tenfold a minute: 0.0007 ft at 1.683 h, 0.012 ft at 1.70 h,
    0.056 ft at 1.717 h and 0.69 ft at 1.733 h. These are the faer figures; `gpu-amg-vram`
    is within 15% of them.
  - By 1.85 h the two models sit in different states. Native holds cell 1920214 at 1107.5 ft;
    the engine drains it to 1105.05 ft, against a cell bottom of 1104.85 ft.
- **The window amplifies any difference.** The engine's two solvers are faer (direct) and
  `gpu-amg-vram` (iterative). They differ by 0.0003 ft at 1.65 h, 0.0013 ft at 1.70 h,
  0.15 ft at 1.733 h and 0.42 ft at 1.75 h, the same growth as the engine-native difference.
  After 1.75 h both come back to one branch (within 0.0003 ft from 1.85 h, 0.0000 ft from
  1.90 h); native ends on the other.
  - Up to 1.7167 h, the engine-native difference is about ten times the engine's own
    solver-to-solver difference.
  - The native 4-core and 8-core runs stay within 0.0002 ft through the window. That is
    consistent with a perturbation too small to show at the output resolution, not with a
    stable spill.
- **Root cause.** The spill is dynamically unstable from about 1.65 h to 1.75 h and bistable
  afterwards. A difference of about 1e-4 ft at 1.63 h grows by a factor of about 10^4 and
  decides which branch the toe cells settle on. The envelope difference is
  the transient peak inside that window: native's maximum falls at 1.74 to 1.76 h, the
  engine's at 1.62 to 1.74 h. Matching native's branch would need the engine to reproduce
  native's state to well below 1e-4 ft at 1.63 h. That is not a tolerance any change of rule
  can promise.
- **Where the seed enters.** The toe faces 3842735 (1920214 to 1921628) and 3842739
  (1920215 to 1921629) run up to 1.5 ft above the last knot of their property tables from
  about 1.56 h, and the divergence is confined to the cells on either side of them. These are
  the deepest above-table reads in the pocket. The engine continues a table above its last
  knot with area growing by face length times depth and the wetted perimeter held. That is
  the rule the L1 and L2 plans use, where submerged faces are common; this pocket has not
  confirmed it directly.

No engine defect has been established, and the engine has not been changed. The pocket remains
an envelope difference of 0.2253 ft at 4 cells, on every local rule and solver tried. At 1M
cells, the native 8-core and 1-core runs differ by up to 0.235 ft at output rows, although their
envelopes agree within 0.0017 ft: the same kind of sensitivity within native itself.

Narrowing the seed further needs native per-step (10 s) output at the two toe faces from 1.55
to 1.65 h.

Zero 1D-2D warm-up step, Kalamazoo River MI (48,124 cells, 6 h initial-conditions ramp, 10 s
step):

A plan that stores `1D-2D Warmup Time Step (hours)` = 0 (`UNET DtIC= 0`) runs its 2D
initial-conditions ramp at the computation interval. All 21 published plans store it, and they
were refused before (`route.model_rejected`, invalid warmup time step). Graded with
`harness/compare.py` against one-core HEC-RAS 7.0.2 recompiles (Wine executor image) of the
published plans, one core and oneMKL on Linux. The engine wrote no reference-point series at the
time, so both plans were also recompiled natively on a copy of the geometry with its two reference
points removed, and graded against that:

- **p44, diffusion wave: L2.** Every water surface is within 6.1e-5 ft (one float32 step), and
  every flow within 1.5e-5 cfs (1.0e-7 relative). Volume gap 3.0e-8% of the basis, no wet/dry
  disagreement over 336,868 cell-times, 97 of 123 datasets bitwise. Native 461 s, engine 333 s.
  Against the published geometry, the figures are the same. Its 18 reference-point datasets,
  missing at the time, are now written, and no dataset is missing.
- **p52, SWE-ELM: not L2.** The ramp takes the diffusion-wave step count, 2,159 steps.
  99.9958% of
  cells are within 0.01 ft (p99.99 0.0060 ft). Two isolated cells are above: 0.0251 ft on the
  first row only (a cell 0.06 ft deep at the end of the ramp) and 0.0103 ft on the last row (a
  pond cell). Rows 1 to 5 are within 0.009 ft. Flow is within 1.1e-6 relative, the volume gap is
  1.1e-7%, with no wet/dry disagreement. 77 of 126 datasets are bitwise; `Cell Hydraulic Depth`
  is not written, and `Cell Cumulative Iter Lookup` differs in shape. Native 1,023 s, engine
  991 s. With the earlier ramp count (2,160 steps) a cell alternating between two states was
  0.0325 ft off on every row, and 65 datasets were bitwise.

What-if bundles of all 21 plans were relabelled as 7.0.2 and given each equation set in turn.
By default, all 21 diffusion-wave bundles and all 21 SWE-ELM bundles are now admitted; none were
before. The last three, SWE-ELM p35, p41 and p51, have an output interval that does not divide the
run. HEC-RAS 7.0.2 then writes no Base Output row at the end of the window: the rows stop at the
last whole interval, while the steps, the DSS rows and the summary go through the end. Each was
graded over 7 h (their 2 h output interval does not divide it) against its own one-core HEC-RAS
7.0.2 run, after the 6 h ramp:

| Plan | Largest water-surface difference | Cells above 0.01 ft | Flow, relative | Missing |
|---|---|---|---|---|
| p35 (49,747 cells) | 0.0129 ft | 1, on one row | 5.5e-6 | `Cell Hydraulic Depth` |
| p41 (48,124 cells) | 0.0312 ft | 3 | 3.5e-6 | `Cell Hydraulic Depth` |
| p51 (48,124 cells) | 0.0148 ft | about 10 | 8.4e-7 | `Cell Hydraulic Depth` |

None is L2: isolated cells miss on ordinary rows, as on the other SWE-ELM plans of this model, not
at the end of the window. The missing dataset is an optional output variable that these plans
request, listed as [omitted](omitted-outputs.md).

On Chippewa_2D p02 derivatives, the same rule on diffusion wave and SWE-ELM, with and without a
reference line, is L2 (water surface 0 ft apart, flow within 1.1e-7 relative, no dataset
missing). Gridded rain whose window is not a whole number of steps keeps its refusal. Courant-stepped
plans run too: see [windows of part intervals](#warm-up-steps-short-steps-and-windows-of-part-intervals).

**Stage lines on the first row.** A stage-hydrograph line with `Use Initial Stage` off, on a
diffusion-wave plan that starts without a warm-up or ramp, reports the cells' starting stages on the
first output row, as HEC-RAS 7.0.2 does (one plan, three lines, 102 faces, exact). SWE-ELM plans with
such a line still report the hydrograph there: no HEC-RAS result shows that case.

**Warm-up step longer than the computation interval.** HEC-RAS 7.0.2 cuts the stored `1D-2D Warmup
Time Step` to the computation interval on every plan compared (Chippewa_2D on both equation sets,
0.01 h stored at a 20 s interval, BaldEagle p18, and a 138k-cell plan that stores 30 s and steps at
2 s). The engine always takes the cut; `FAST_UNSTEADY_CAP_WARMUP_STEP` changes nothing any more.

### 2D startup records and signed zero

On the Chippewa_2D p02 derivatives below, HEC-RAS 6.6 and 7.0.2 agree on the following
output rules. Both ran through RAS Commander on one core in US customary units.

- Before the first sweep, diffusion wave and SWE-ELM report 100% active cells and
  cell `-1` for both iteration maxima. A warm-up can leave actual iteration results
  on row 0. For example, the 7.0.2 BaldEagle p18 reference has 4.584698% active
  cells and cell 3189 for both maxima in BaldEagleCr.
- At a fresh start without a ramp, the stage of an imposed-flow face is the physical
  cell bed raised to the initial pool, if present. Flooding from a stage boundary
  comes later for this report. On the second upstream face the bed was 672.79095 ft,
  the invert 675.12665 ft and the stage-seeded water surface 679.743 ft. Row 0
  reported 672.79095 ft. With a 680 ft pool that face reported 680 ft and the
  higher, dry first face stayed at 683.6363 ft.
- In diffusion wave a skipped dry step reports positive zero on the inflow faces.
  On a solved step, a zero hydrograph has positive zero for line flow and velocity,
  but negative zero for the individual face flows. A dry share on a line carrying
  water can have negative zero velocity. A skipped dry step following an IC ramp
  retains the velocity signs from the ramp.

For the zero-flow test, turn off sediment in Chippewa_2D p02 and use the 10 minutes
starting 02 Apr 2019 00:00. Set the computation, output and mapping intervals to
2 minutes, the ramp and warm-up count to zero, and the upstream hydrograph to
0, 0, 0, 500, 500, 0, 0 cfs at 2-minute intervals. Use only the two Perimeter 1
boundaries. Compare a dry start with downstream normal depth (slope 0.0003),
the same start with the example's downstream stage, and a 680 ft initial pool
with normal depth. For the pool test with an initial discharge, change the first
ordinate to 500 cfs. The pool starts with zero outlet flow, then the first step
applies normal depth.

Before the first step a pool also sets a lower bound on the ghost-cell water
surface. On the 680 ft pool run five ghost cells on the downstream stage line
started at 680 ft, above the prescribed 679.743 ft. With two combined warm-up
steps and no area ramp, the standalone pool's starting differences compare
the still pool with the first warm-up step. The saved row 0 comes later.

The following diffusion-wave runs used the release build with sequential oneMKL
2026.1 and Intel math on Windows. Times in seconds are the RAS Commander compute
call and the solver's total time, respectively, including startup and I/O. Each
comparison used `harness/compare.py` on all six saved rows.

| Start and downstream boundary | Initial inflow (cfs) | HEC-RAS (1 core) | Native (s) | Engine (s) | Level | Bitwise datasets |
|---|---:|---|---:|---:|---|---:|
| Dry, normal depth | 0 | 6.6 | 71.900 | 0.34841 | L2 | 76/84 |
| Dry, normal depth | 0 | 7.0.2 | 46.697 | 0.31176 | L1 | 84/84 |
| Dry, prescribed stage | 0 | 6.6 | 12.977 | 0.29807 | L2 | 61/84 |
| Dry, prescribed stage | 0 | 7.0.2 | 27.655 | 0.21401 | L1 | 84/84 |
| 680 ft pool, normal depth | 500 | 6.6 | 12.748 | 0.28069 | L2 | 53/84 |
| 680 ft pool, normal depth | 500 | 7.0.2 | 13.712 | 0.32546 | L1 | 84/84 |
| 680 ft pool, prescribed stage | 500 | 6.6 | 39.473 | 0.40448 | L2 | 55/84 |
| 680 ft pool, prescribed stage | 500 | 7.0.2 | 27.995 | 0.35921 | L1 | 84/84 |

On both versions all 354 physical cells were within 0.01 ft (100%, 0 over).
For 7.0.2 the maximum and 99.99th-percentile water-surface differences, maximum
flow difference and volume gap were all zero. On 6.6 small numerical differences
remain. The [evidence table](../equivalence/evidence.json) gives the errors for
each run.

### Warm-up steps, short steps and windows of part intervals

Rules measured on one-core HEC-RAS 7.0.2 runs of derived plans, and followed by the engine on diffusion wave
and SWE-ELM.

**Warm-up steps of an area without connections.** HEC-RAS takes the plan's `1D-2D Number of Warmup Steps`
there as well, after the area's own ramp.

- The count comes from `Number Warmup Steps` of the boundary file, not from the plan HDF, when the two differ.
- Each step lasts the stored warm-up step, cut to the computation interval, or the computation interval when
  the plan stores 0. It uses the warm-up theta (`2D Theta Warmup`); the run then uses `2D Theta`.
- Area-wide rain falls in these steps at the first period's rate, and the loss layer takes its part. Gridded
  rain does not fall in them.
- The first output row then reports the full imposed flows, and `Time Step` holds the warm-up step.

| Plan | Largest water-surface difference | Flow, relative |
|---|---|---|
| 138k cells, rain, diffusion wave, 100 steps of 2 s, 1 h | 0 ft | 0 |
| Same, with a curve-number layer | 0 ft | 0 |
| Same rain, SWE-ELM, theta 0.6 after a warm-up at 1.0, 10 min | 0.00007 ft | 1.4e-4 |
| Chippewa_2D, 20 steps, fixed and Courant steps, both equation sets | 0 ft | 3.4e-9 |

Two cases still skip the warm-up steps, because no result covers them: a start from a restart file or from
a prior water surface, and an area beside a 1D reach. Evapotranspiration with warm-up steps is refused. On the GPU, SWE-ELM
needs a theta of 1 in both the warm-up and the run.

**Boundary ramp precision.** Diffusion wave and SWE-ELM now use the same double-precision
ramp calculation and round the boundary weight once. On the [Weise SWE-ELM flume](si-units.md#weise-boundary-flow)
the upstream face flows agree at time zero. The downstream face flows still miss L2 in SI
units. The largest difference also appears between two native runs of the same flume, one in SI
and one with its converted tables stored in US Customary units. The SI tier stays unqualified.

**Computation intervals below one second.** `0.1SEC`, `0.2SEC` and `0.5SEC` run on fixed-step 2D-only plans.
A 25,462-cell SWE-ELM plan at 0.2 s for 1 h is 0 ft and 0 cfs from HEC-RAS on every row. Weise (2,702 cells) at 0.1, 0.2
and 0.5 s is within 6e-8 ft on diffusion wave and 8e-6 ft on SWE-ELM. The 0.5 s SWE-ELM run is not L2: its
largest flow difference is 1.5e-5 cfs, 0.13 % of a very small peak. The same plan misses that limit at whole seconds too. Courant
stepping, connections, bridges, 1D reaches, restart files and written warm-up rows refuse such an interval
(`plan.fractional_step` in the refusal text).

**Windows of part intervals.** When an output interval does not divide the simulation window, every block
ends at its last whole interval. The steps go on to the window's end. There is one exception, under Courant
stepping: `DSS Hydrograph Output` holds the nearest whole number of intervals, so a window of 6.5 h with
hourly rows has a row at 7 h, after the end of the run. That row is the straight line through the last two adaptive rows, not
a computed state. The engine writes it too, because HEC-RAS does.

| Plan | Largest water-surface difference | Flow, relative |
|---|---|---|
| Chippewa_2D, hourly rows, 6 h 10 min to 7 h, fixed and Courant steps, both equation sets | 0 ft | 0 |
| MIDG02 (507,853 cells), 4 min rows, 66 min and 90 min | 0.00003 ft | 2.3e-7 |

On MIDG02, HEC-RAS stores one row instead of all rows in two datasets of this block, the largest and smallest water surface of the
area's reference lines. The engine stores every row.

A Courant-stepped window must be a whole number of base steps: HEC-RAS runs on to one (6 h 45 min with a
2 min base step ends at 6 h 46 min), and the engine refuses such a plan.

USGS ScienceBase Silver Creek at Scott AFB (`SAFB_RAS2D`, 37 plans, area `Scott_AFB_2D`,
diffusion wave, 1 s step) and Millstone River at Blackwells Mills (`BWM_2D_SurveyFT`, 66,155
cells, area `nearBlackwells`, SWE-ELM, 2 s step) stay refused by default. Representative plans were
recompiled by one-core HEC-RAS 7.0.2 (Wine executor image) and checked with `capabilities`:

- **Silver Creek p10, p02, p33** (geometries g05, g03, g15): 35 to 49 same-mesh connections in
  the one area (`geometry.same_mesh_connection`). Most are culvert groups with weir-equation
  overflow; 11 are bridge-mode connections (routing type 32). With the opt-ins
  `geometry.same_mesh_experimental`, `geometry.2d_bridges` and `bc.2d_internal_line` each plan is
  still refused for the same 12 culvert connections: six have a bottom lining depth or a blocked depth
  (AC1, AC9, AC10, CC3, SD1, Hwy161_AshCk_CUL), three hold a ConSpan arch (shape 9: AC2, AC6, AC8)
  and three use entrance chart 10 (RR_SD_overflow, SC1, SC1-2). p02 (g03) adds a coupled storage
  area and a weir submergence decay exponent of 2. A derived p10 with every connection removed (1 h, a 1 h ramp)
  then refuses `bc.2d_internal_line` by default: 14 of its 27 flow-hydrograph lines are internal
  lines, each crossing one or two cells. Under `--allow-unqualified-feature bc.2d_internal_line`
  it runs, L2 on every graded quantity against one-core HEC-RAS 7.0.2 (see the key below), and its
  12 reference-point datasets are written.
- **Millstone p08 (geometry g07), p19, p23, p24**: the one connection,
  `SA2D Conn 1` (Blackwells Mills Weir, a non-level 14- to 18-point crest), uses weir-equation
  overflow, now routed on SWE-ELM under the opt-in ([weir-equation overflow on
  SWE-ELM](same-mesh-connections.md#weir-equation-overflow-on-swe-elm)). The percent-impervious
  layer is inert ([2d-infiltration.md](2d-infiltration.md#percent-impervious-without-a-loss-layer)).
  Their upstream flow line has an `EG Slope For Distributing Flow` of 0: HEC-RAS 7.0.2 splits such
  a flow equally over the line's faces, holds each face's saved stage and reports the lowest one,
  and so does the engine on SWE-ELM (diffusion wave stays refused, `route.model_rejected`). They run
  with `geometry.same_mesh_experimental`, `geometry.calibration_region_output.2d_swe_elm` and
  `bc.2d_normal_depth.swe_elm`. Against one-core HEC-RAS 7.0.2, no dataset missing, shortened
  windows:
  - **p19, p23 and p24 are L2:** water surface within 0.0047, 0.0050 and 0.0052 ft, flow within
    3.3e-7 relative. Their weir never overtops in the window, so they show the coupling around a
    dry crest and the zero-slope split, not the weir flow.
  - **p08 is not L2:** 0.126 ft and 0.259 relative on the region's `Inflow - Perimeter` with one
    engine thread, 0.138 ft and 0.289 with two. Its weir
    overtops from the fourth output row. Every water surface is within 0.0062 ft before; after, 295
    of 66,155 cells are above 0.01 ft, all within 400 ft of the weir. The total weir flow stays
    within 0.2% (269.21 against 269.65 cfs). HEC-RAS itself stops the fifth row's step at its
    iteration limit (`Outer Status` -1). It also needs
    `geometry.same_mesh_crest_above_last_knot`.

### Near misses traced on 2026-12-22

Each was traced against HEC-RAS 7.0.2 (one core, Linux) and is not closed:

- **Beav_Lateral p01** (`geometry.lateral_gate_and_culvert`; 0.0026 ft, 1.5e-3 relative flow).
  The run is bitwise to 5-minute step 56. At step 57 the gate flow is 846.7605 cfs natively and
  846.7324 cfs here, with every opening just below the 0.67 submergence threshold. The gate law
  applied to the native stages reproduces the native gate flow within 6e-4 cfs through the
  threshold, so the difference is in that step's linearization: the native iteration error is
  6.04 cfs, here 5.56. No Jacobian variant reproduces the step bitwise, and neither does a
  finite-difference tailwater slope from 0.01 ft to 0.2 ft.
- **StPaul p03** (`bc.navigation_dam`). The `.b03` record is `2 11 1000 6 1 T T .01 30 1`,
  followed by an 11-row flow, pool and hinge target table and a 36-value stage list. That is
  mode 2: hinge-point and pool control from a flow-target table. The reader covers mode 1 (`1 0`,
  one gate group and one hinge point). Mode 2 is a separate operating law with no qualified
  reference, and it stays refused.
- **BaldEagleCrkMulti2D p05 `dwnb`** (2 rows of `Computations/Min Water Surface`). HEC-RAS itself
  reports a minimum at a cell that is dry in its own float32 output on 72 of 433 rows (none on
  `Max Water Surface`), so there is no output filter to copy. The two failing rows (37 and 75;
  cells 11515 and 21533) are wetting-front cells. They are dry in both outputs and wet on the next
  row, and here they are wet by less than one float32 step of depth.

### Near misses traced for 0.6.1 (2026-12-28)

- **Still pool on a stage line** (7.3k-cell plan, diffusion wave). Stage, iteration counts and every other series match
  HEC-RAS 7.0.2. The line's flow is the rounding of a pool at rest: at most 0.0011 cfs in both results. It differs by
  about its own size, so the relative flow test (0.001 of the series peak) fails. No limit was loosened.
- **Rain with a curve-number loss, Linux result.** The Windows and Linux builds of HEC-RAS 7.0.2 round the loss rate
  differently, and the engine follows Windows by default. Pass `--cn-loss-mode linux` (or set the legacy fallback
  `FAST_UNSTEADY_CN_LOSS_DIVIDES=1`) to match a Linux result (`0.0000 ft` bitwise L2 on the 292,677-cell UPGU3
  diffusion-wave plan; [2d-infiltration.md](2d-infiltration.md#windows-and-linux-builds-of-hec-ras-702)).
- **One pit on a steep face** (508k-cell plan `MIDG02`, diffusion wave, Courant stepping). **Native bifurcation,
  isolated.** Cell `355078` has a single-segment storage curve (`dV/dz = 399 ft²` vs 40,000 ft² cell area) fed down a
  14 ft drop across uphill face `989266` and drained by faces `988804`/`989263`, entering a sensitive relaxation
  oscillation on output rows 12–14. HEC-RAS 7.0.2 does not repeat itself there: on the identical Linux 7.0.2 binary,
  1-core vs 8-core differs by `3.228 ft` (Lambda Xeon, 4 cells > 0.01 ft) and `3.290 ft` (OCI EPYC, 5 cells > 0.01 ft)
  at row 12, and two 8-core runs on Xeon vs EPYC differ by `0.751 ft` at row 13 and `0.503 ft` at row 14 (3 cells
  > 0.01 ft). With the 0-FMA `faer` solver and default `--cn-loss-mode windows`, all 1,132 time steps and iteration
  counts match native bitwise, all 379,382 settled cells stay within `0.0017 ft`, the transient difference at row 12
  drops to `0.882 ft` vs Lambda 8c (`0.821 ft` vs OCI 8c), and cell `355078` re-converges bitwise (`0.000000 ft`) with
  OCI 8c on rows 14–16 and with all three native runs (`<= 0.000031 ft` across all 507,853 cells) at row 16. A 1-ULP
  change in loss rounding (`--cn-loss-mode linux`) sends the same oscillator into the lower-stage branch (`1.04 ft` at
  row 16), confirming extreme rounding sensitivity rather than a solver defect.
- **Device engine.** `gpu-amg-vram` still seeds a local re-solve grid from the ghosts of a stage line, and it does not
  seed the step's active grid from dry cells that rain fills. The host engine follows HEC-RAS on both.

### Computation and mapping intervals

The engine takes both intervals from the `.b##`, as HEC-RAS 7.0.2 does, and warns when the plan HDF holds others.
Two forms that HEC-RAS runs are refused:

- a blank mapping interval, with which HEC-RAS writes every computation step;
- a Courant-stepped window that is not a whole number of mapping intervals.

## Run with a warning, stop, or a choice

Many rows below name a key for `--allow-unqualified-feature`. You need to give it only when a comparison with
HEC-RAS showed a difference, or when the key is a choice of method:

- **Run with a warning.** The feature was never compared with HEC-RAS, or it matched in the few runs compared.
  The plan runs without the key. `solve` and `capabilities` name the feature on stderr, say what is known of it
  and ask you to share a comparison ([how](https://github.com/gpt-cmdr/ras-commander-fast-unsteady/blob/main/CONTRIBUTING.md#share-a-comparison-with-hec-ras)).
  The report and the receipt list it under `run_with_warning` and `unqualified_features_used`, and the results are
  marked unqualified.
- **Stop.** A comparison showed a difference from HEC-RAS beyond 0.01 ft, or 0.1 % of flow. The plan is refused and
  the hint says what differs. The key runs it anyway.
- **Choice.** The key selects a solver, a rule, a partial run or another physics, or changes nothing any more. It is
  never taken for you.

A plan that the default admission supports is not affected: it takes no key and gives the same results.
`--qualified-only` refuses every feature that is not qualified, unless its key is given. Use it where a run
must stop instead of warn.

For a diffusion-wave bridge plan with an internal flow hydrograph, both rule sets require
`--allow-unqualified-feature geometry.2d_bridges`. If the line crosses a [bridge deck cell](2d-bridges.md#internal-flow-boundaries-in-deck-cells),
both rule sets refuse the plan even with the flag and even at zero flow.

| Key | Without the key |
|---|---|
| `event.2d_rainfall` | Runs with a warning. Fixed-step SWE-ELM rain matches HEC-RAS on few models. |
| `plan.2d_adaptive_time_step`, `event.2d_rainfall.straddling_step` (fixed steps) | Runs with a warning: not compared. |
| `plan.2d_adaptive_time_step.short_step` | Runs with a warning if the run takes such a step: not compared. |
| `plan.breach` | 2D-only diffusion wave on a CPU solver runs with a warning; so does a 1D plan without storage areas and lateral structures. Stops on a GPU solver (0.89 ft), on SWE-ELM (7.4 ft), for a lateral weir into a 2D area (0.10 ft) and for other 1D plans (0.020 ft, 9 % of flow). |
| `geometry.same_mesh_experimental` | Runs with a warning, except what a comparison contradicts: culverts (1.9 ft), overflow by the weir equation on SWE-ELM (5.4 ft), SWE-ELM beside a storage-area connection (7.4 ft), an outlet rating curve beside a gate group (flow 0.64 %, against a limit of 0.1 %), and a gated connection after an initial ramp-up under Courant stepping (0.0174 ft) or in a HEC-RAS 6.6 plan (0.0126 ft with oneMKL). |
| `geometry.same_mesh_crest_above_last_knot` | Taken with the key above. A gated connection of a HEC-RAS 6.6 plan still stops (5.6 ft). |
| `geometry.2d_multiple_areas` | Three or more **connected** areas run with a warning. Independent areas have a separate [fixed-step qualification](2d-independent-areas.md). |
| `geometry.2d_bridges` | Under 7.0 diffusion wave runs with a warning except with internal inflow. That combination and SWE-ELM need the bridge opt-in. Under 6.6 only fixed-step diffusion wave with explicit opt-in runs. Shared cells always stop 7.0. |
| `bc.2d_internal_line` | Diffusion wave runs with a warning. With bridges, the [combined trial](2d-bridges.md#bridges-with-an-internal-inflow) missed L2 at both output intervals. SWE-ELM stops (0.019 ft). |
| `plan.2d_equation_set` | A reach beside a SWE-ELM area runs with a warning on oneMKL and stops on another solver (0.037 ft). SWE-LIA runs with a warning, and stops with the Coriolis term (0.016 ft). |
| `plan.2d_with_fv1d`, `ic.2d_startup_mode`, `geometry.modified_puls_experimental`, `plan.2d_advanced_convergence` | Runs with a warning: each matches on one model. |
| `geometry.2d_infiltration.swe_elm`, `bc.2d_normal_depth.swe_elm`, `plan.weir_submergence_decay_exponent` | Runs with a warning: few comparisons. |
| `bc.2d_precipitation_hydrograph` | Runs with a warning. Stops when a 2D area has an implicit weighting factor other than 1 (1.45 ft in some cells of a coastal model). |
| `geometry.reach_pump`, `structure.inline_gate_centerline`, `geometry.2d_ic_points` | Runs with a warning: not compared on their own. |
| `geometry.direct_1d_2d_interface` | A reach that drains into a 2D area runs with a warning: it matches on one model. A reach fed by a 2D area stops: the area matches within 0.009 ft, but the flow over nearly level side weirs of the reach is up to 6.3 % off. |
| `geometry.coupled_2d_multiple_areas`, `structure.lateral_culvert_to_2d`, `structure.lateral_gate_to_2d` | Stops (2.84 ft). A reach beside one area runs by default. |
| `geometry.calibration_region_output.2d_swe_elm` | Stops: the flow through a region's perimeter is up to 29 % off. |
| `geometry.pool_network` (HEC-RAS 7.0), `geometry.lateral_gate_and_culvert`, `structure.inline_gate_regimes` | Stops: flow is off by more than 0.1 %. |
| `event.wind` | Stops: 30 ft/s and more is up to 0.13 ft off. |
| `solver.*`, `physics.*`, `run.slab_checkpoint`, `native_iteration_cap`, `dw.native_partial_structure_seeds`, `structure.bridge_curve_memory`, `structure.inline_ic_native`, `restart.write_time_name` | A choice: nothing changes unless you give it. |
| `geometry.coupled_bridges`, `geometry.2d_infiltration.courant`, `geometry.2d_percent_impervious.courant`, `geometry.2d_infiltration_deficit_constant`, `geometry.2d_infiltration_green_ampt`, `geometry.calibration_region_output.2d_diffusion_wave`, `ic.prior_ws` | Still accepted; changes nothing. |

The figures are the largest differences recorded. Some come from a few cells that swing from step to step or sit
at a flood front, where HEC-RAS itself may not have converged ([settled parity](settled-parity.md)); such a feature
stops until that is shown. A rain step that straddles a change of rain rate under Courant stepping beside
structures still stops the run (`event.2d_rainfall.straddling_step`).

## Major gaps

| Key | Meaning |
|---|---|
| `units.si` | A plan whose `Units System` is `SI Units`, outside the form that is solved: 2D-only diffusion-wave and SWE-ELM plans with a fixed time step, flow and stage hydrographs, normal-depth lines and, on the diffusion wave, gridded precipitation in millimetres with or without curve-number infiltration. An SI plan with 1D reaches or on a coupled route is refused with this key, and a feature outside the SI list is named by `route.unqualified_feature`; no opt-in waives either. An admitted SI plan is solved in US Customary units and written in SI units, and reports `accuracy_tier: unqualified`: it equals HEC-RAS 7.0.2 on the same plan written in US Customary units (to the bit on Chippewa_2D relabelled SI), while HEC-RAS's own SI run keeps its converted tables in double precision and differs from that by up to 0.29 m in 0.6% of the cells of a rain-on-grid plan. See [SI Units plans](si-units.md). |
| `correction.face_courant_record`, `correction.bc_withdrawal_volume`, `correction.si_swe_gravity` | A `--correct-*` flag on a route that does not have that correction of a [native defect](native-defects.md): the first two cover standalone 2D diffusion-wave plans, the third standalone SWE-ELM plans. Without the flag the plan runs and reproduces HEC-RAS. |
| `ruleset.hecras_6_6` | The plan was compiled by HEC-RAS 6.6. The 6.6 rule set covers 1D finite-difference plans, admitted by default ([what was measured](rulesets.md#66-1d-qualification-on-2026-12-27)), and 2D-only plans. 6.6 diffusion-wave plans are qualified and admitted by default (L2 on Chippewa_2D and on BaldEagle p06, p18 and p19, one core; [what was measured](rulesets.md#66-qualification-on-2026-12-26)), with gridded rainfall, a curve-number layer, Courant stepping and gated same-mesh connections. Under the 6.6 rule set these stay refused or need an opt-in: deficit-and-constant and Green-Ampt losses, evapotranspiration, a prior water surface, restart files, 2D bridges, breaches of a same-mesh connection, SWE-LIA, and on SWE-ELM rainfall, losses and same-mesh connections. 6.6 SWE-ELM is qualified only in the HEC-RAS 6.6 build (oneMKL 2021.3) and is otherwise refused unless `--allow-unqualified-ruleset` is given. Finite-volume 1D plans and coupled 1D + 2D plans always refuse it. See [rulesets.md](rulesets.md). Releases other than 7.0.x and 6.6 fail bundle validation unless [`--ruleset`](rulesets.md#naming-the-rule-set) names the rules; the result is then unqualified. |
| `ruleset.named` | Not a refusal. The plan was solved under rules named with [`--ruleset`](rulesets.md#naming-the-rule-set) that are not those of the release that wrote it. Listed in `unqualified_features_used`. |
| `execution_sidecar.sibling_plan` | Not a refusal. The plan was opened with `--x-from-sibling-plan` using an `.x##` execution sidecar written by a sibling plan on the same geometry (different Line 3 `Short Identifier`, or overridden geometry suffix via `--x`). Strict geometry and schematic invariants (release header, `Section - Arrays Sizes`, `NODE2IBC` schematic node count, `River`/`Reach`/`RS` cross-section order, storage/2D areas, structures, connections, pump stations, junctions, gate groups, and absence of flow-dependent ungaged `NODE 7` or rule-gate mismatches) are still enforced fail-closed. Both the plan short ID and the sibling `.x##` short ID are recorded under `sibling_execution_sidecar`, and the run is listed in `unqualified_features_used` with `accuracy_tier: unqualified`. |
| `plan.breach` | Active or unresolved breach data. A breach of a connection inside one 2D area, or from a storage area into it, [runs by default](2d-breach.md#breaches-that-run-by-default) on a CPU solver in a fixed-step HEC-RAS 7.0 diffusion-wave plan in US Customary units without 1D reaches, precipitation or 2D bridges. Any other breach is refused. An opt-in covers three routes: [one breach of a lateral weir from a reach into a 2D area](2d-breach.md#lateral-weirs-into-a-2d-area) on the coupled diffusion-wave route with one 2D area and no 1D/2D iterations (stock Muncie p03 and p04 run and are not at L2: breach flow within 0.032 % and 99.85 % of 2D cells within 0.01 ft, but 7 or 8 cells up to 0.10 ft off and one segment of an unbreached weir 0.36 cfs off), [1D inline and lateral structures](2d-breach.md#1d-inline-and-lateral-structures), and [breaches of SA/2D connections](2d-breach.md#breaches-of-sa2d-connections) on fixed-step 2D plans: on diffusion wave a storage area to a 2D area, a connection inside one 2D area (the default-admitted gated form needs nothing more; any other form also needs `geometry.same_mesh_experimental`) and a connection between two 2D areas; on SWE-ELM, in a plan of one 2D area, a storage-to-2D breach and breaches of mesh-overflow connections inside the area. The 1D route is at L2 on three derived BaldEagleDamBrk p05 breaches (inline piping, inline overtopping, lateral overtopping) and not on the stock breach plans ([results](2d-breach.md#1d-results)). On diffusion wave, against HEC-RAS 7.0.2 at the stock output interval, derived BaldEagle p03 (same-mesh dam), p04 (same-mesh levee, and the storage-area dam), p18 (two-mesh dam) and p19 (storage-area dam, also with 20-second output) reach L2, with the largest water-surface difference 0.00995 ft (p03, before the breach), and the breach faces report the native face velocity (within 0.0031 ft/s on p04 and 0.01 ft/s on p18). The opt-in stays because other plans do not: on derived p02 the levee breach matches, but at the plan's 10 s step HEC-RAS does not converge while one cell at the dam's toe alternates, and the runs differ there by up to 0.1653 ft and 0.29 percent of the dam's flow; at a 2 s step, where it converges, the first 24 hours are at L2 (0.0052 ft). With output at every step, p03, p18 and a 40-hour levee breach on p04 exceed 0.01 ft in a few rows, up to 0.0831 ft ([parity](2d-breach.md#parity)). Under SWE-ELM the storage-to-2D route is at L2 on p19 with a 2 s, 5 s or 10 s step (0.0052 ft; at 2 s HEC-RAS converges on every step) and misses it at the stock 20 s step (0.4313 ft with one-minute output), where HEC-RAS does not converge on 645 of 12,960 steps ([SWE-ELM breach](2d-breach.md#swe-elm)). A SWE-ELM same-mesh breach is graded on derived Chippewa_2D p02 (water surface 0.00995 ft, as without the breach; breach geometry bitwise; breach flow within 0.007 cfs, with a remaining connection-flow discrepancy at time zero). It is also graded on stock BaldEagleDamBrk p01, as authored and with its calibration region removed, which is not at L2. Its largest difference is 7.36 ft, at Dam segment 18 and in the wake of its limit cycle from 19.15 h; HEC-RAS 7.0.2 runs the same cycle on the other phase ([p01](2d-breach.md#baldeagledambrk-p01)). The Upper Levee breach geometry is bitwise and its flow within 0.21 % ([SWE-ELM same-mesh breach](2d-breach.md#same-mesh-breach-on-swe-elm)). Overtopping failures, other triggers and growth controls, reverse flow through a two-mesh breach, flow through a same-mesh pipe beside a gate out of a dry cell (a run-time stop, [limit](2d-breach.md#reverse-flow-through-a-pipe)), Courant time steps, gridded rain, 1D reaches, two-mesh breaches on SWE-ELM, and a SWE-ELM same-mesh cut below a cell bed (a run-time stop) stay refused. The 1D route also refuses a Simplified Physical Breach (velocity-dependent downcutting and widening tables; stock BaldEDmbrk p01, "unsupported breach controls or progression"): its HEC-RAS 7.0.2 `Breaching Variables` show bottom downcutting of about 0.974 ft per 60 s step to the breach bottom, widening at twice that rate and side slopes grown 0.105 a step to their final value, a law not yet identified. Plans with only phantom or inactive records may run when the rest of the bundle is supported. Reports list those records under `plan.breach_ignored`. See [breach admission](breach-admission.md). |
| `plan.2d_coriolis` | A SWE-ELM plan whose `Plan Data/Plan Parameters` attribute `2D Coriolis` cannot be used: a value other than the text `True` or `False`, or `True` with a `2D Latitude for Coriolis` that is absent, unset (the float32 maximum), outside -90 to 90 degrees, or different between areas. `True` with one usable latitude also refuses on a SWE-ELM area coupled to 1D reaches, which no native grades. A 2D-only SWE-ELM plan with Coriolis on runs by default with the Coriolis term. The same settings are refused on SWE-LIA, where a usable latitude still needs the `plan.2d_equation_set` opt-in. A latitude alone, with `2D Coriolis = False`, is not refused and changes nothing. Diffusion-wave plans are not affected. |
| `solver.nepin_face` | Experimental. Use `--allow-unqualified-feature solver.nepin_face` for fixed-step, unit-theta CPU SWE-ELM without structures. A correction that reverses sign, exceeds 0.0005 ft and retains more than half its previous magnitude flags the cell for subsequent sweeps of this step. Interior flagged cells solve a scalar volume balance with updated face hydraulics and implicit normal drag. Perimeter cells retain the global solve. The convergence test includes the water depth lost by a cell emptied during a sweep. This changes the nonlinear trajectory and is off by default. |
| `event.2d_rainfall` | 2D gridded rainfall outside the qualified form. Admitted by default only on HEC-RAS 7.0 2D-only diffusion-wave plans with one 2D area, no storage areas and no structures other than default-admitted same-mesh connections, those without gates only on a fixed step without an infiltration layer (L2 against HEC-RAS 7.0.2 on Chippewa_2D, water surface and flow bitwise, and on stock BaldEagle p06 and its derivations; see [2d-rain-adaptive.md](2d-rain-adaptive.md#default-admission)). Outside that form `--allow-unqualified-feature event.2d_rainfall` admits supported experimental combinations for qualification runs. SWE-ELM rain under Courant stepping is admitted by default (form under `plan.2d_adaptive_time_step`); on a fixed step it needs this opt-in, and the graded fixed-step references (rain alone, curve number, deficit and constant, prior water surface) are L2 with bitwise water surface and flow. The fixed-step combination requires one 7.0 area with prescribed flow or stage boundaries and standard convergence. For experimental SWE-ELM combinations see [the fixed-step opt-ins](omitted-outputs.md#2d-reference-locations). Other structures and storage areas still refuse with rain. Each raining step opens on the full cell continuity system. Rainfall enters the cell target as volume (ft³) and is included in cumulative inflow, precipitation excess and the mass balance. On Windows, a solve that uses rainfall or Courant stepping reports `accuracy_tier` L2, not the diffusion-wave route's L1 ([default-on bar](2d-rain-adaptive.md#default-on-bar-d-4-re-measure-and-edge-cases)). On Linux every such solve reports `unqualified`, and so does the no-rain fixed-step control, because Linux builds are experimental ([Solvers and platforms](#solvers-and-platforms)). Under gridded rainfall the written `Stage` of a 2D normal-depth line follows a stage-band test on the line's last face, and that rule is confirmed against HEC-RAS only where the last face carries no flow: the flow thresholds (0.01, 0.1, 1 and 5 cfs) and the 20, 30 and 50 ft band edges are an assumption not yet seen in a result, and the stock BaldEagleDamBrk p06 result fits the rule on all 1,442 rows without depending on those thresholds. When a flow threshold or one of those band edges decides a written row, `solve` prints a warning on stderr and lists the line under `warnings` in its receipt. The hydraulic results do not depend on this column. |
| `event.meteorology` | Meteorology other than gridded period-cumulative precipitation in inches or the wind record below, gridded precipitation in a plan without 2D flow areas, and wind outside its experimental form: wind without 2D flow areas, on a diffusion-wave area, on more than one area, beside a structure or 1D reaches, with the Lagrangian `Wind Reference`, an unknown `Wind Formulation`, a wind raster of more than one cell, or an air density other than one constant in kg/m3. No opt-in waives these. Evapotranspiration runs by default only as a constant in in/hr, beside a qualified deficit-and-constant layer without percent impervious, on a fixed-step HEC-RAS 7.0 single-area 2D-only diffusion-wave plan with gridded rain, a computed start and no structures or storage areas (`route::admitted::EVAPOTRANSPIRATION_DEFICIT_CONSTANT`). Standing water gives up the potential depth first. On a step whose rain rate is below 1e-10 ft/s, the soil gives up the rest and the deficit grows by it, up to the maximum. Eight HEC-RAS 7.0.2 references are L2 with 0 ft water-surface difference and flow within 5.3e-8 relative, two of them graded unadjusted. Any other form refuses under this key: another mode, `mm/day` (HEC-RAS 7.0.2 applies the value per hour whatever `Constant Units` says), Green-Ampt, curve number, no loss layer, SWE-ELM, SWE-LIA and Courant stepping ([2d-infiltration.md](2d-infiltration.md#evapotranspiration)). HEC-RAS 7.0.2 stores wind under `Event Conditions/Meteorology` as a `Wind` group (`VX` and `VY` in ft/s toward which the air moves, one row per `Timestamp`, a 1 x 1 raster for a uniform wind; a constant speed and direction give two rows, at the start and end) beside `Wind Speed`, `Wind Direction` and `Air Density` groups that carry the unsteady-file settings, and the plan's `Wind Formulation` and `Wind Reference` attributes. |
| `event.wind` | Uniform Eulerian 2D wind forcing on one 2D-only SWE-ELM area without structures. Refused by default; `--allow-unqualified-feature event.wind` runs it and records the run as unqualified. The face takes `(rho_air / rho_water) Cd \|W\| (W . n) / h` over the step, added to the departure velocity before friction, with `h` the face section's area over its wetted perimeter (over the face length on a boundary face, where the section has no closing side), the published drag law the plan names (wind speed in m/s; Large and Pond as its linear law `Cd = (0.49 + 0.065 U) 1e-3` at every speed up to 25 m/s), water at 1000 kg/m3, and no stress during the initial-condition warm-up. This rule is fitted to HEC-RAS 7.0.2 results, not taken from a description of it. Against one-core Linux HEC-RAS 7.0.2 runs of derived Chippewa_2D SWE-ELM Courant plans (constant wind from 45 degrees unless stated, Linux oneMKL, the opt-in): L2 at 10 ft/s under Hsu (0.0017 ft), Large and Pond (0.0018 ft) and Andreas (0.0018 ft), and at 30 ft/s under Garratt (0.0094 ft), Large and Pond (0.0075 ft) and Andreas (0.0075 ft). Outside L2: 30 ft/s under Hsu (0.0126 ft; flow 9.2e-4, within L2), 30 ft/s from 120 degrees (Hsu, 0.0223 ft), 30 ft/s with twice the air density (0.0343 ft), 50 ft/s under Large and Pond (0.0404 ft), and 60 ft/s (Hsu 0.129 ft and 4.4e-3, Andreas 0.125 ft, Garratt 0.121 ft). The no-wind control is 0.00043 ft. Forms tried and rejected against these results: the stress during the warm-up (0.128 ft at 30 ft/s) or ramped through it, the hydraulic radius or the face depth for `h` (0.042 and 0.045 ft), cell depths (their mean, larger or smaller) and a cut-off depth, the stress added after friction, and the drag law in ft/s. The error grows with the stress, so the form is not established and the key stays opt-in. Diffusion-wave HEC-RAS 7.0.2 wind runs report a large volume accounting error of their own (5.1% at 30 ft/s, 0.37% at 10 ft/s, against about 5e-6% for SWE-ELM) and are not graded. Gridded and time-varying wind has no HEC-RAS 7.0.2 reference yet; the reader interpolates the record linearly in time. |
| `event.2d_rainfall.straddling_step` | With structures, a step across an interior change in gridded rain rate is refused at admission for fixed steps or at run time for Courant steps (`route.solve_rejected`). The opt-in integrates cumulative depths at the two endpoints without changing the hydraulic step duration. Steps across the start or end of the record alone require no opt-in. |
| `event.2d_rainfall.normal_depth_without_gridded_rain` | A 2D normal-depth line in a plan that holds a `Precipitation` group without gridded rainfall (`Mode` = `None`, for example). The written `Stage` rule of the line follows the group, not the rain; no HEC-RAS run confirms that case, so it is refused. No opt-in waives it. |
| `plan.2d_equation_set` | A missing or unknown 2D equation set, mixed per-area equation sets, SWE-ELM coupled to 1D reaches, and SWE-LIA outside its qualified form. Supported: diffusion wave, SWE-ELM in 2D-only plans, and SWE-LIA on a HEC-RAS 7.0 2D-only plan with one 2D area, flow and stage boundaries, no structures, storage areas or infiltration, on fixed or Courant steps, with or without gridded rainfall (L2 against HEC-RAS 7.0.2 on six Chippewa_2D fixtures, at most 0.0052 ft), and with `HDF Additional Output Variables` on a fixed step without rainfall (L2 on two fixtures: 0.0052 ft, 1.9e-4 relative flow, 44/90 datasets bitwise). `--allow-unqualified-feature plan.2d_equation_set` also runs SWE-LIA with the Coriolis term (four fixtures, 0.0027 to 0.0155 ft and 0.012 relative flow, outside L2; neither a half nor no tangential velocity on prescribed faces closes it), with additional outputs beside rainfall or Courant stepping, and with a normal-depth boundary, which no HEC-RAS result covers. Every other SWE-LIA form stays refused, with or without the opt-in. |
| `geometry.2d_multiple_areas` | More than one 2D flow area outside the [independent fixed-step form](2d-independent-areas.md) or the SA/2D two-mesh form with diffusion-wave areas in a 2D-only plan, joined only by SA/2D connections between different areas, each a qualified connection (see `route.model_rejected`). Two such areas are admitted by default (BaldEagle p18). The model steps any number of areas and links, but no HEC-RAS result with three or more connected areas has been compared, so three or more are refused under this key unless `--allow-unqualified-feature geometry.2d_multiple_areas` is given; the run is then recorded as unqualified. A connection may have one gate group, culvert groups or neither (weir only). The ungated forms take an ogee crest of approach ratio 0.6 or a broad crest, whose spans may slope, and forward flow only. Derived BaldEagle p18 (42 h, one core each, HEC-RAS 7.0.2) is L2 on each: weir only with the ogee crest (6.1e-5 ft, flow 2.0e-6 relative), a broad crest whose spans all slope (6.1e-5 ft, 4.3e-6), and a broad crest over three culvert groups (6.1e-5 ft, 4.9e-8), no dataset missing. Gates beside culverts, a gated broad crest, reverse flow, a barrel below its cells and a breach of a connection without gates stay refused. For a connected three-area comparison, the only BaldEagle geometry with three 2D areas couples them to 1D reaches (`geometry.coupled_2d_multiple_areas`), and building one needs new meshes and geometry completion. |
| `geometry.coupled_2d_multiple_areas` | One finite-difference reach whose plain lateral weirs reach two or more diffusion-wave areas, with or without storage-area pools beside them. `--allow-unqualified-feature geometry.coupled_2d_multiple_areas` runs it (`1d_2d_coupled_diffusion_wave`, fixed steps, no additional 1D/2D iterations) and reports `unqualified`: on derived BaldEagle p13d (three areas, three pools, eight bridges, no breach or 2D-to-storage connection) it misses L2 against HEC-RAS 7.0.2. With the lateral-weir rules of 0.4.0-exp (the plan's weir submergence decay exponent, the tailwater line between interval midpoints, no flow over a crest piece across a river bridge) the fine-output p13dF32 run to 32 h grades 0.0104 ft and 9.3e-3 relative flow (from 0.138 ft and 0.270). The full p13d run grades 2.84 ft and 0.84, with 146 of 503 datasets bitwise (before: 2.76 ft, 140 bitwise, and 3,400 cfs over a segment native holds at zero). Area 194 departs near level from 32.7 h. Stock p13 stays refused for its 2D-to-storage connection and breaches. See [multi-area coupling](2d-coupled-multiple-areas.md). |
| `route.model_rejected` | The plan passed the first checks but its model is outside the qualified forms. Examples include a river reach connected directly to a 2D area and two areas joined by a connection outside the forms listed under `geometry.2d_multiple_areas`. |
| `bc.2d_internal_line` | A boundary condition on an internal 2D boundary-condition line: a line drawn inside the area, stored with `Type = Internal`, `Internal Cells` and `Internal Faces` rows and no perimeter faces. On a 2D-only diffusion-wave plan, or a fixed-step SWE-ELM plan without rain and structures, `--allow-unqualified-feature bc.2d_internal_line` runs a flow hydrograph on such a line: the line's flow, sampled at the step's end and ramped through the area warm-up as a flow line is, enters the cells it crosses as volume sources, each cell `Q x (Station End - Station Start) / Length` in binary32; the line reports `Flow per Cell` (the `Cells` attribute), each cell's water surface in `Stage per Face` (named by cell), the lowest as the line stage, and the binary32 sum of the cell flows; its row 0 follows the flow-line start-row rule; the inflow is booked as boundary inflow and, per calibration region, in `Net Inflow - Internal`. Against one-core HEC-RAS 7.0.2 on derived Silver Creek p10 (every connection cut, 1 h, a 1 h ramp, 14 internal lines at a constant 5 cfs, 19 regions): every water surface within 0.0013 ft (27,125 cells), flow 2.1e-5 relative, volume gap 1.2e-5 ac-ft, 213/266 datasets bitwise, every internal-line dataset bitwise, and no dataset missing. With hydrographs that rise from 5 to 65 cfs over the hour, the same plan is L2 as well (0.0026 ft, flow 1.0e-7 relative), so the sampling at the step's end is tested. On SWE-ELM that plan gives every internal-line flow bitwise and every internal-line stage within 0.0009 ft, but the file is not L2: on the first row the dry faces of its normal-depth line carry another stage (3.6 ft; `bc.2d_normal_depth.swe_elm`), six cells or fewer are up to 0.019 ft off on the first two rows and none later, and the perimeter flows of its calibration regions differ by up to 0.25 relative (`geometry.calibration_region_output.2d_swe_elm`). SWE-ELM requires the line opt-in. Diffusion wave accepts the line with a warning, including beside [mode-32 bridges](2d-bridges.md#bridges-with-an-internal-inflow) when the bridge opt-in is given. A [line that re-enters a cell](2d-bridges.md#when-an-internal-line-re-enters-a-cell) has one flow column per interval under both rule sets. Native 6.6 repeats the combined cell flow in those columns and overstates the line total. Full GPU uses host-managed area steps for internal lines and refuses a same-mesh connection alongside them. Other conditions on internal lines, coupled plans, restart and prior water-surface starts stay refused. |
| `geometry.same_mesh_connection` | An SA/2D connection within one 2D area that falls outside the default forms ([with a gate](same-mesh-connections.md#experimental-form), [without](same-mesh-connections.md#connections-without-gates)) and the experimental forms. The detail names the connection and each disqualifying property. The route covers 2D-only diffusion-wave plans under the HEC-RAS 7.0 rule set without override HW/TW connectivity or velocity transfer into 2D (a breach [runs by default](2d-breach.md#breaches-that-run-by-default) in one form and else needs the further opt-in `plan.breach`), and fixed-step SWE-ELM plans whose connections have no gate or culvert and overflow through the mesh or by the weir equation (a breach of one with mesh overflow, in a plan of one 2D area, needs `plan.breach`). On both equation sets one storage-to-2D connection may stand beside them. On diffusion wave an ungated connection may also overflow by the weir equation (broad crest) and hold culvert groups of circular (charts 1 and 2) or box (chart 8) barrels with a uniform lining; refused are gated weir-equation overflow, culverts beside a gate group, other culvert shapes, charts, linings or blocked depths, and a barrel invert below its cells (`route.model_rejected`). A weir-equation crest below a cell bed is refused (`route.model_rejected`, [crests below a cell bed](same-mesh-connections.md#crests-below-a-cell-bed)). See [weir-equation overflow](same-mesh-connections.md#weir-equation-overflow) and [culvert groups](same-mesh-connections.md#culvert-groups). A default-off switch enables a method-4 user gate with weir-equation overflow ([switches](same-mesh-connections.md#additional-experimental-switches)). Mode-32 bridges are not classified here; they refuse under `geometry.2d_bridges`. |
| `geometry.structure_outlets` | An outlet rating curve or outlet time series that no route applies: on an SA/2D connection between two areas, on a bridge-mode connection or on an inline structure, and any time series. Before v0.7.0 such an outlet was left out without a message. A rating curve on a connection within one 2D area is judged under `geometry.same_mesh_connection` ([outlet rating curve](same-mesh-connections.md#outlet-rating-curve)), and a lateral structure's under `structure.lateral_diversion_curve`. |
| `geometry.2d_bridges` | A mode-32 bridge inside one 2D area. Under 6.6, fixed-step diffusion wave requires `--allow-unqualified-feature geometry.2d_bridges` even on aligned bridges. Shared cells retain their separate weights on both sides with a warning. The 72-hour 6.6 aligned trial missed L2 (13 of 24,718 cells over 0.01 ft, maximum 0.015686 ft). The single-face and shared-cell trials passed L2. Under 7.0 all such overlaps are refused with bridge names and cell IDs. Aligned 7.0 diffusion wave without internal inflows runs with a warning (BaldEagle p05 derivative at L2, maximum WSE difference 0.00055 ft). With an internal flow hydrograph both rule sets require the bridge opt-in. The 7.0 SWE-ELM opt-in remains experimental (1.76 ft). Multiple areas, Courant stepping, restarts, SWE-LIA and 6.6 SWE-ELM bridges stay refused. Missing tables in a 6.4.1 or 6.6 file are derived from the mesh and execution sidecar where supported, including a chain of one face. Neither rule set reproduces native 6.4.1 bridge hydraulics. See [2D bridges](2d-bridges.md) and [native comparisons](2d-bridges.md#native-bridge-comparisons). |
| `geometry.same_mesh_experimental` | Same-mesh SA/2D routing outside the default form. A connection with one sluice gate group in the [qualified form](same-mesh-connections.md#experimental-form) runs by default on diffusion wave (`same_mesh::GATED_QUALIFIED`): stock BaldEagle p06 is L2 against one-core HEC-RAS 7.0.2 (0.00067 ft, flow 5.2e-6 relative, 137/246 datasets bitwise) and so are its derivations and derived p03 (0.00995 ft). A connection without gates that overflows through the mesh or by the weir equation runs by default in a HEC-RAS 7.0 diffusion-wave plan with one 2D area, on fixed or Courant steps, without precipitation, with gridded rain on a fixed step, or with an area precipitation hydrograph (with or without an SCS curve-number layer and its percent-impervious layer; [connections without gates](same-mesh-connections.md#connections-without-gates)). A run in which the tail water drowns a weir-equation crest (submergence 0.95 or more) is recorded under this key when it ends, with a warning: HEC-RAS does not repeat its own result there, by up to 3 ft for 0.1 cfs more inflow ([drowned crests](same-mesh-connections.md#drowned-crests)). On the stock BaldEagle dam plan with Courant steps two `Face Flow` output rows, in the still pool, are 1.3e-3 of the largest flow off against the 1e-3 limit; its water surfaces are within 0.0052 ft ([figures](same-mesh-connections.md#courant-steps-without-gates)). This key's opt-in is still needed for any other connection without a gate group, a gate on a user curve, a gate group beside an outlet rating curve (`same_mesh::OUTLET_CURVE`; compared on one model, not at L2, see [outlet rating curve](same-mesh-connections.md#outlet-rating-curve)), a connection whose `Use RC Family` selects no curve, a diffusion-wave connection whose weir or gate heads are set to the energy grade (`Use WS for Weir Reference = 0`, which HEC-RAS 6.x writes for every connection; HEC-RAS 7.0.2 gives bitwise identical results for 0 and 1 on diffusion wave, and the engine runs both with water-surface heads, `same_mesh::ENERGY_REFERENCE`, see [energy-grade weir reference](same-mesh-connections.md#energy-grade-weir-reference)), and a gated connection under Courant stepping on a plan with `2D Initial Conditions Ramp Up Time` above 0 (`same_mesh::COURANT_AFTER_RAMP`: derived p03 under stock p06's Courant controls misses L2 on 2 of 18,066 cells with faer, up to 0.0174 ft). Under the 6.6 rule set a gated connection needs no opt-in for the flag 0, and needs it after an initial ramp-up on a fixed step too (`same_mesh::HECRAS_66_AFTER_RAMP`). [BaldEagle p03](same-mesh-connections.md#initial-ramp-results) passes with faer and misses by one cell with oneMKL. The gate coupling has these parts: the gate flow is held with no tangent at every head; the flow, Gate Area and submergence are relaxed with the same weights; the gate is settled when two consecutive evaluations differ by less than 0.001 cfs (in a combined warm-up step, the evaluations scaled by the warm-up outflow fraction); the local grid starts while gate flows still move; the segment reports the law at the last evaluation. All are read off HEC-RAS 7.0.2 results, not a description. During an initial-condition ramp-up each iteration applies 15% of the new flow and 85% of the previous flow. The step starts from the preceding step's last evaluation and ends on the stage test alone. The gate face keeps its crest flux beside the gate transfer. Weir Flow is the sum over all faces, and the gate's segment reports the gate flow plus that face's overflow; a derived p03 plan whose gate face overtops matches native's Weir Flow to 0.013 cfs. On stock p06 Gate Groups and Structure Variables are within 0.0071 cfs. A plan with a same-mesh gate and a gate submergence decay exponent other than 1 stays refused. Under SWE-ELM two ungated Chippewa_2D weirs on a 2 min step match the water surface to 0.000427 ft and the connection flow to 2.0e-6 relative after time zero; HEC-RAS writes connection flows at time zero by a rule not established, so the form fails L2 on that row and stays opt-in ([SWE-ELM](same-mesh-connections.md#swe-elm)). See [same-mesh-connections.md](same-mesh-connections.md). |
| `geometry.same_mesh_crest_above_last_knot` | A run-time stop on a same-mesh connection in a SWE-ELM or HEC-RAS 6.6 plan: a step would read a stepped crest face's table (more than one knot) above its last knot, which is the crest range's top rounded up by the knot rule (683.00098 ft for BaldEagle's Sayers Dam). In a 2D-only HEC-RAS 7.0 diffusion-wave plan the face is read there by default: 7.0.2 results confirm the section above that knot on 22 levee runs with eleven crest profiles, on faces a breach has cut ([water above the crest](2d-breach.md#water-above-the-crest)) and on the plans named below. `capabilities` still reports the plan as supported, because the stages are not known before the run; the solve exits 3 under this key with `output_written` false. The detail names the connection, the mesh face, the height above the knot and the hour. A flat face (one knot) is not stopped; a gate face is checked too. The retained BaldEagle N1 and p06 results stay at least 12 ft below the knot. `--allow-unqualified-feature geometry.same_mesh_crest_above_last_knot` or, where the connection needs it anyway, `geometry.same_mesh_experimental` lifts the stop for a qualification run. Four derived gated p03 plans (Manning's n x5, x15, x40, x80) read the Sayers Dam stepped faces up to 9.12 ft above the knot, each against its own HEC-RAS 7.0.2 result: all four reach L2 (water surface within 6.1e-5 ft, flows within 3.9e-7 relative, 82 to 99 of 144 datasets bitwise). Two derived p04 breach runs read further stepped levee faces up to 2.93 ft above the knot and reach L2. A face that an open breach has cut is not stopped ([breach parity](2d-breach.md#parity)). See [same-mesh-connections.md](same-mesh-connections.md). |
| `geometry.same_mesh_gate_range` | A run-time stop on a same-mesh connection with a gate group, default-admitted or experimental. It applies when the run would take a submerged gate state outside the compared band (the lower water at 0.67 of the higher above the invert or more with the tail water above the head water, or at 0.9 or more either way round; weir flow through a broad-crested opening, with the higher water at or below the opening, is compared to 0.98 in both directions and runs), when an outlet rating curve has emptied its head-water cell, when the gate law has no value where it is evaluated (head below 1.25 openings with submergence 0.76 or more on a spillway that is not broad-crested), or when the prescribed opening is above the gate height. Submergence from 0.67 to below 0.9 with the head water higher runs. Derived BaldEagle p03 plans with Manning's n x40 and x80, against their own HEC-RAS 7.0.2 results, cover submerged sluice and orifice rows to S 0.85 and transition rows to 0.88, with cell water surface within 6.1e-5 ft through the submerged event. Above the opening, the reverse pieces and states at 0.9 or more remain assumptions. `capabilities` still reports the plan as supported, because the stages are not known before the run; the solve exits 3 under this key with `output_written` false. The detail names the connection, the gate group, the hour, the head and tail water and the opening. A stage the solver only passes through does not raise it. See [same-mesh-connections.md](same-mesh-connections.md). |
| *(admitted; two-mesh flow back over a dry head-water piece)* | A two-mesh crest piece whose head-water line is at or below the crest, under a wet tail-water line above it, computes zero flow: the flow back over it is dropped. `FAST_UNSTEADY_TWO_MESH_DRY_HEAD_STOP=1` (default off) stops the run there instead. The stop stays off until a verification run shows that it changes no verified result. |
| *(run-time stop; storage-connection gate outside the graded states)* | The level-pool SA/2D connection computes free sluice flow and, by default, the submerged band: submergence `S` (tail water over pool above the gate invert) from 0.67 to below 0.9 with the head above 1.25 openings, by the gate law of the same-mesh connections (the sluice law with `3 (H - T)` for `H`, blended linearly in `S` toward the group's orifice flow up to 0.8, and orifice flow `Co W B sqrt(2g (H - T))` from 0.8). Graded against HEC-RAS 7.0.2 one-core natives of derived BaldEagleDamBrk p19 (breach off, gate invert 582 ft, 2D Manning's n raised to 12, 20, 40 and 80 so that the tail water submerges the gate; 27 h windows before the pool reaches the ogee crest): water surface within 0.0025, 0.00085, 0.00012 and 0.000061 ft; gate flow within 0.021 cfs (8e-6 relative) on 407 submerged-sluice and 122 orifice base rows (4051 and 1221 hydrograph rows) at output-row `S` from 0.67 to 0.863. The bound 0.9 leaves the steps between rows that margin within the orifice equation. Any other state outside free sluice flow (weir flow through the opening and its band below 1.25 openings, `S` of 0.9 or more, reverse flow) stops the run with `storage connection left the free sluice range` (or `reverse flow through a storage gate`), as does every submerged state under a `1D-2D Gate Flow Submergence Decay Exponent` other than 1. `FAST_UNSTEADY_POOL_GATE_SUBMERGED=1` (default off) computes those weir and high-submergence states by the same law and records `structure.storage_gate_submerged_unverified`; reverse flow still stops. A submerged ogee crest (tail water at or above the crest) runs on diffusion-wave plans: on derived BaldEagle p04 (breaches off) the dam flow is within 0.016 cfs of HEC-RAS 7.0.2. Where the mean tail water over a crest span is above the pool, water flows back into the storage area by the same crest law with the two sides exchanged; fed HEC-RAS stages of derived BaldEagle p02, it gives the native segment flow within 0.001 cfs on the rows whose stages are known, up to 990 cfs. The mesh cell gives no more than it holds at the start of the step plus the inflow through its other faces, counted again at each outer iteration; the connection reports, and the storage area receives, the flow of the crest law. Two cases remain open. With the pool below the crest, tail water above it moves no water. A span at a face point whose two cells share no face stops the run when its tail water reaches the crest. On SWE-ELM plans the submerged crest is computed by default by the diffusion-wave crest law, with the tail-water face points at the last accepted sweep's section stages. `FAST_UNSTEADY_SWE_SUBMERGED_CREST=0` restores the earlier stop, which BaldEagleDamBrk p01 reaches at 17.83 hours. p01 completes 72 h, outside L2 at one Dam segment. From 19.15 h, Dam segment 18 and its tail cell 83699 settle into a two-step limit cycle, in HEC-RAS 7.0.2 and in the engine alike. The two runs take opposite phases of it, set by round-off at the onset ([p01](2d-breach.md#baldeagledambrk-p01)). The SWE-ELM pool route shares this gate; its submerged states are L2 under SWE-ELM too, on the same derivation with Manning's n of 20, 40 and 80: water surface within 0.000244, 0.00061 and 0.000061 ft and flow within 8.2e-6 relative. |
| `geometry.sa_2d_crest_below_cells` | A two-mesh connection with a stored crest point more than 0.005 ft below the higher cell minimum of its saved segment. Two retained HEC-RAS 7.0.2 run logs report such a crest raised when the run started, so the stored crest is not the one those runs computed with. With the environment variable `FAST_UNSTEADY_TWO_MESH_CREST_LAWS=1` the run takes the raised crest, an assumption for a segment boundary. |
| `plan.2d_adaptive_time_step` | Courant-controlled 2D time stepping outside the qualified form. Admitted by default only on HEC-RAS 7.0 and 6.6 2D-only diffusion-wave plans with one 2D area, no storage areas and no structures other than default-admitted same-mesh connections (with a gate: stock BaldEagle p06, L2 with its step clock bitwise; without gates, through the mesh or by the weir equation and without gridded rain or an initial-condition ramp-up: derived BaldEagle p05 and Chippewa_2D p02, [Courant steps without gates](same-mesh-connections.md#courant-steps-without-gates)), and on the same form without structures with one standalone SWE-ELM area (with or without gridded rain, and with gridded rain and a curve-number layer without percent impervious on a run shorter than its reset time), which is L2 against HEC-RAS 7.0.2 with the native step count on the Chippewa_2D fixtures. On Windows, every dataset is bitwise against HEC-RAS 7.0.2 on Chippewa_2D without rain except one float32 ulp in one face of the summary `Maximum Face Courant` record (122 of 123 datasets); with rain, residual diagnostics after convergence differ at about 1e-10. On Linux (one thread, oneMKL, Rust math library) the same no-rain solve is L2 with 103 of 123 datasets bitwise: water surface and flow are bitwise and 20 diagnostic datasets differ. Outside that form `--allow-unqualified-feature plan.2d_adaptive_time_step` admits it for qualification runs. The Courant loop steps same-mesh connections: the gated form (stock BaldEagle p06 and its derivations L2, step clocks bitwise) and the form without gates by default, other forms and a gated connection after an initial-condition ramp-up only with `geometry.same_mesh_experimental` (derived p03 under Courant fails L2; see [same-mesh-connections.md](same-mesh-connections.md#courant-stepping)). With a two-mesh or storage-area connection the route refuses the plan (`route.model_rejected`, in `capabilities` and `solve`, nothing written). The VRAM-resident driver steps the same same-mesh connections, except overflow by the weir equation, which it refuses under Courant steps (`solver.vram_resident_unavailable`). |
| *(admitted)* Courant ladder and output rows | By default (`FAST_UNSTEADY_COURANT_ACCEPT_NATIVE` unset, on a plan without a same-mesh connection) the Courant ladder stops at b x 2^(maximum doublings). A Courant plan with a same-mesh connection takes the assumed rules below unless the variable is `0`: with them stock BaldEagle p06 writes every native dataset at its native shape. When the base output interval is not a whole multiple of that step, HEC-RAS 7.0.2 run logs report a largest step one level higher, and the adaptive and profile blocks can leave out a row of the HEC-RAS result without a warning (three cases, each needing an instant off the step grid). Set the variable to `1` for our assumed ladder top and row rule, checked against HEC-RAS 7.0.2 results. See [2d-rain-adaptive.md](2d-rain-adaptive.md). |
| `plan.2d_adaptive_time_step.short_step` | Only with the Courant acceptance rules on (`FAST_UNSTEADY_COURANT_ACCEPT_NATIVE=1`, the default beside a same-mesh connection): a Courant step of 0.288 s or less. The rule that decides which steps write an adaptive or profile output row is our assumption. HEC-RAS results agree with it on BaldEagleDamBrk p18c and stock p06 at the steps those runs take, and no HEC-RAS run we hold has a step this short, so the engine stops there: `solve` stops before the first one, exit 3, nothing written, the key in `refusals` and `error`, built as `engine.abort` is. `--allow-unqualified-feature plan.2d_adaptive_time_step.short_step` runs it and marks the run unqualified; the `plan.2d_adaptive_time_step` opt-in does not. `capabilities` keeps such a plan supported, because whether a run reaches a step that short depends on its Courant numbers. The bound is four times the rule's assumed 2e-5 h tolerance: above it the first test of the rule decides every row, at or below it the predicted step can change a row. A run whose steps all exceed it is unchanged. |
| `plan.2d_adaptive_time_step.courant_bounds` | Only with the Courant acceptance rules on (`FAST_UNSTEADY_COURANT_ACCEPT_NATIVE=1`, the default beside a same-mesh connection): a Courant-controlled 2D plan whose Min Courant is not below half of its Max Courant. HEC-RAS 7.0.2 stopped such a plan at its data check and computed nothing, for a derived Chippewa_2D p02 with Min 5 and Max 10. The engine refuses it at `capabilities` and `solve`, and no opt-in waives it. |
| *(admitted; scope caveat)* | Large regional plans inside the rain and Courant qualified form. Default admission of gridded rainfall, Courant stepping, both together, and rainfall with a curve-number layer rests on HEC example evidence (Chippewa_2D p02, L2 against HEC-RAS 7.0.2). The first large-watershed comparison (Linux HEC-RAS 7.0.2, fixed step, gridded rainfall with a curve-number layer, two events on an 87k-cell mesh) is not L2: 0.03% to 0.12% of the cells differ by more than 0.01 ft at some output time, while flow, volume and every peak water surface are within L2, and HEC-RAS on two cores leaves the same bound against its own one-core run in 61 cells of that mesh ([Linux qualification](linux-qualification.md#rain-on-grid)). A large-watershed comparison with Courant stepping is still open. Large single-area plans inside the form run by default meanwhile; check such results against HEC-RAS. The solve report's `qualified_form` field names the switch and evidence behind each such admission. |
| `plan.2d_matrix_solver` | 2D matrix solvers other than PARDISO (for example the iterative solvers). |
| `plan.hdf_output_flag` | A 2D plan whose `Plan Data/Plan Parameters` switches on `HDF Write Warmup` while the plan has warm-up steps (`1D-2D Number of Warmup Steps` above 0, or a count that cannot be read), or switches on `HDF Face Node Velocities`. `HDF Write Warmup = True` with no warm-up steps (the attribute absent or 0) is admitted by default: HEC-RAS 7.0.2 then writes the standard result set, every `Results` dataset bitwise identical to the same plan with the flag off on six derived Chippewa_2D fixtures (diffusion wave and SWE-ELM; fixed step, Courant stepping and gridded rain), and the Rust solves of those fixtures grade as their flag-off bases do. With warm-up steps HEC-RAS prepends one Base Output row per warm-up step, at negative times (BaldEagle p18 with 20 steps: 885 rows against 865, the 20 extra rows at -400 s to -20 s in 20 s steps, every other row and every DSS block unchanged). The engine writes them on fixed-step 2D-only plans under the HEC-RAS 7.0 rules, on diffusion wave and SWE-ELM, beside two-mesh, storage-area and reference-line output: p18 with the flag and 20 steps is L2 against its own native (885 rows, 6.1e-5 ft, flow 9.1e-7 relative, no dataset missing), and so are four Chippewa_2D derivations. Courant stepping, gridded rain, a restart, 1D reaches, infiltration, 2D bridges and the VRAM engines keep the refusal, and the detail names the form. HEC-RAS 7.0.2 neither stores nor honours `HDF Face Node Velocities` (a plan text that sets it gives no attribute and a result bitwise identical to the plan without it), so that refusal can only come from another release. Off forms are an absent attribute, `False`, `0`, and integer 0; any other value, including one that cannot be read, refuses. The layout flags (`HDF Chunk Size`, `HDF Compression`, `HDF Fixed Rows`, `HDF Flush`, `HDF Spatial Parts`, `HDF Use Max Rows`) change storage, not content, and do not refuse. The completed BaldEagleDamBrk p06 result HDF (`BE06_met_2h`) stores `HDF Write Warmup = True`. `HDF Write Time Slices` is refused under `plan.time_slicing`. `HDF Additional Output Variables` is reported as an [omitted output](#omitted-outputs-reported-not-refused), not refused. |
| `plan.2d_with_fv1d` | One US Customary theta-one FV reach can be coupled to one fixed-step diffusion-wave area through plain broad-crested lateral weirs with `--allow-unqualified-feature plan.2d_with_fv1d`. The result reports `unqualified`. The route requires a flow hydrograph at the inlet, normal depth at the outlet, dry laterals at steady startup, and the computation interval during warm-up. |
| `geometry.direct_1d_2d_interface` | A 1D reach end directly attached to a 2D flow area, as on BaldEagle p17 (upstream end) and p15 (downstream end). The detail identifies the endpoint and its compiled perimeter map. An upstream-end route (`1d_2d_direct_diffusion_wave`) runs only with `--allow-unqualified-feature geometry.direct_1d_2d_interface` and reports `unqualified`: on BE17b (p17 with the Lock Haven RS 21200 breach disabled) the Windows build misses the L2 bar against the one-core Windows native on both measures (0.010498 ft against the 0.01 ft limit and 2.8605e-3 relative flow against 1e-3; the Linux build gave 0.00964 ft and 2.88e-3), and on its lateral-free variant the Linux result misses it too (0.01007 ft and 1.06e-3). Re-measured on the current route (Linux build, oneMKL, one thread, against the one-core Windows native): 0.01007 ft and 2.95e-3 with the reach-end stage handed to the mesh as the binary64 accumulator, 0.00903 ft and 1.84e-3 with it handed as the binary32 sum `f32(theta * dz) + z_start`. With the sum every mesh water surface stays within 1e-4 ft of native through base row 38; with the accumulator it departs at row 2. The sum is therefore the default handover; `FAST_UNSTEADY_DIRECT_NATIVE_HANDOVER=0` restores the accumulator. Those figures were measured on the handover's own branch, where the Lock Haven 35300 lateral structure flow differed by 1.22 cfs on a 665 cfs peak (1.84e-3) and every other flow series was within 7.4e-4. On the integrated route (December 19 census, same native and build settings) the run is 0.00916 ft and 3.63e-3: the stage measure passes, and the flow measure misses on that one series, now 2.42 cfs (3.63e-3). The lateral structure tail waters are within 0.00055 ft (0.0101 ft with the accumulator) and the Lock Haven 2700 lateral structure flow within 0.93 cfs (30.9 cfs with the accumulator). The Windows and Linux natives differ from each other by 0.0087 ft and 2.1e-3, so the remaining flow difference is above the native spread. The rise from 1.84e-3 to 3.63e-3 comes from the 1D lateral-weir rule for a reverse flow over a partly wet crest piece, which now takes the lower surface as the river's mean over the whole piece rather than over its wet part. Restoring the wet-part mean on the integrated build gives back exactly 0.00903 ft and 1.84e-3 on BE17b. However, it breaks the 1D BaldEagle p04 breach plan cut at 32 seconds, which passes L2 with the whole-piece mean (6.1e-5 ft, 8.8e-4) and fails it with the wet-part mean (0.0172 ft, 2.07e-2). The rule is now the river's mean over the union of the river-wet and tailwater-wet parts of the piece: the whole piece when that union is the piece (as on the p04 cut), the wet part otherwise (as on BE17b). With it BE17b grades 0.00903 ft and 1.84e-3 (from 0.00916 ft and 3.63e-3, volume gap 1.72 from 2.53 acre-ft), and the three shortened 1D BaldEagle plans stay within L2 (p04cut32sec 6.1e-5 ft, 5.3e-4; p04cut25sec and p05cut41sec unchanged). The 1.84e-3 still misses the 1e-3 flow bar; the Lock Haven 35300 weir runs submerged near level there. Stock p17 stays refused under `plan.breach` even with the opt-in: its Lock Haven RS 21200 lateral breach discharges into the 2D area, and only an overtopping breach of a plain lateral weir into a storage area is implemented. A downstream-end attachment (p15) runs on the same route, with a warning and without the opt-in unless `--qualified-only` is given, and reports `unqualified`. The area takes the reach-end flow through the mapped perimeter faces, split by the end section's conveyance between each face's fractions along the section (`Face Point Fraction Along XS`) at the reach water surface; `FAST_UNSTEADY_DIRECT_XS_SPLIT=0` restores the earlier split by face conveyance (faces above the reach water surface take none). Where the water stands in several pools, the last pool of the whole section is a subsection of its own and the pools before it within one face's range count as one. Read off HEC-RAS's face velocities on p15 with 20-second output, this gives each face's share within 2e-6 on all 4,680 steps; with one subsection per face 2,097 steps are off by more than 1e-5, with one per pool 189. The reach closes at the conveyance-weighted water surface of the wet interface cells. The area first warms up with the reach's initial flow, and that interface stage closes the reach's initial profile. The warm-up is repeated with the flow split at the new reach-end stage until the stage stands still: 584.6891 (critical depth), 586.2562, then 586.2609 ft, where HEC-RAS 7.0.2 starts. A step is repeated (1D/2D iterations) only while the area moves the interface stage by more than the 1D-2D water surface tolerance, and after a repeat the reach-end flows of the last two sweeps must also agree within the 1D-2D flow tolerance. With up to three iterations p15 is L2: 0.0028 ft in the area, 0.0076 ft in the reach and 1.9e-4 of flow; repeating every step, as before, gives 0.041 ft. Against HEC-RAS 7.0.2 Linux, one core, on derived p15 (without the RS 81454 dam, its gate series, breach, reservoir starting elevation and extra computation command), the largest 2D water-surface difference is 0.0017 ft at a 20-second step, 0.0186 ft at 10 seconds (one cell in one of 865 rows; no other above 0.0087 ft) and 0.0068 ft at 5 seconds, from 0.089 ft before; with every 20-second step written, 0.0085 ft over 4,681 rows, from 0.101 ft. The cross-section water surface is within 0.0009 ft and every flow within 1.3e-4 relative. All but the 10-second run are L2. This is one river and one end section, and none of it was run on Windows. With `--solver gpu-amg` the largest difference is 0.0017 ft at 20 seconds and 0.0038 ft at 5 seconds; `gpu-amg-vram` does not run such a plan. The stock p15 plan also needs its reservoir starting elevation (`ic.prescribed_internal_stage`), its dam and breach. |
| `bc.2d_node_index` | A 2D boundary-condition line whose `Node Index` is the number of another 2D flow area. HEC-RAS puts the line on that area or stops with an error. A line with the number of no 2D flow area is left out, as in HEC-RAS, with a warning ([ND-5](native-defects.md)). |
| `structure.lateral_to_2d` | 1D-to-2D lateral structures outside the qualified lateral-weir form, or with active breach data (one breach runs under the opt-in `plan.breach`). This includes culvert flap gates, and culvert or gate groups outside the forms under `structure.lateral_culvert_to_2d` and `structure.lateral_gate_to_2d`. |
| `structure.lateral_gate_to_2d` | One prescribed sluice-gate group (method 0, broad-crested, head referenced to the gate invert) beside a plain lateral weir into a diffusion-wave area. It runs by default when the plan has one finite-difference reach and one diffusion-wave area and the reach is not attached to the area directly. On the multi-area lateral route it needs `--allow-unqualified-feature structure.lateral_gate_to_2d` and reports `unqualified`. Under the same key, the reader refuses several gate groups on one lateral, or a gate group beside a culvert group. Each opening discharges between the reach water line at its station and the width-weighted held stage of the 2D cells its width crosses (cells above the gate invert). The flow is booked at the cross section upstream of the crest piece that holds the station, and in each crossed cell's face. On four derived Muncie p03 fixtures (one or two 8 ft openings through the RS 7300 lateral, free and submerged, the second opening on and either side of a tailwater face point), against HEC-RAS 7.0.2 Linux on one core, the runs grade L2: within 0.00024 ft, 1.7e-4 relative flow and 2.3e-6 % volume. A head referenced to the opening centerline refuses under `structure.lateral_gate_type`. See [lateral gates into 2D](2d-lateral-gates.md). |
| `structure.lateral_culvert_to_2d` | A circular culvert group beside a plain lateral weir into a diffusion-wave area. It runs by default in the one-reach, one-area form above; derived Muncie `lat-culvert-2d` grades L2 against HEC-RAS 7.0.2 (0.0066 ft, 5.8e-5 relative flow, 1.0e-4 % volume), now that the culvert flow is also booked in the cross-section `Flow Lateral` as HEC-RAS books it. `--allow-unqualified-feature structure.lateral_culvert_to_2d` runs it on the multi-area lateral route and reports `unqualified`. The barrels discharge between the reach water line at their station and the tailwater cell of the weir interval that holds them; HEC-RAS names that cell in the result (`Culvert CL Cell TW`). On derived BaldEagle p13c (p13d with one 4 ft culvert through the RS 23100 lateral into LockHaven, up to 271 cfs), against HEC-RAS 7.0.2: the outlet cell matches (1806), and the culvert flow is within 0.01 cfs while the reach and areas still agree (rows 64 to 76, up to 269 cfs). Over the whole run it is within 6.0 cfs (2.2 % of the peak), following the base plan's own departure (0.934 ft largest water-surface difference, 0.894 ft without the culvert). It stays opt-in on that route because the base plan misses L2. See [lateral culverts into 2D](2d-lateral-culverts.md). |
| `geometry.pool_network` | A 1D finite-difference reach with bridges, two or more plain lateral weirs into storage areas, any inline structures and any linear-routing connections between storage areas, in one plan. A HEC-RAS 6.6 plan of this form runs by default; a 6.6 river geometry with zero storage areas, zero storage-area connections and only out-of-system (`DS Type = "--"`) lateral structures cannot form submerged lateral weirs and is classified under `geometry.lateral_weir` instead of emitting the `geometry.pool_network` submerged-weir warning. On a 7.0 plan `--allow-unqualified-feature geometry.pool_network` runs it and reports `unqualified`; without it the plan is refused under `geometry.storage_areas` and `geometry.structures`. A storage area may also head a reach. With it all ten stock BaldEagleDamBrk 1D plans (p02 to p11) solve; p06 is no longer stopped by `plan.max_iterations_without_improvement`. Against HEC-RAS 7.0.2 none of the whole plans reaches L2; each misses the flow limit (p06: 0.00018 ft and 1.79e-3 relative flow, first 33 hours L2). Baxter p02 under the opt-in is L2 (0.00043 ft, 1.4e-4 relative flow). See [storage areas in a 1D network](1d-pool-network.md). |
| `geometry.pipe_networks` | Pipe networks (out of scope). |
| `engine.nonfinite_solution` | A 1D finite-difference step whose solution, or the state it leads to, is not finite: at any iteration of a 7.0.x plan, and at the first iteration of a 6.6 plan (at a later one the step keeps its best iteration). The state is checked before it is changed. No result is written, and the message names the step and the simulation hour. The plan needs a setup that converges, for example a smaller time step; [what 6.6 plans do](rulesets.md#what-stays-open-for-1d-plans-under-the-66-rule-set). |
| `storage.unset_level` | A storage area of a HEC-RAS 6.6 plan without a starting level, where the engine cannot give it one. It takes the flow-weighted mean river stage along the lateral structure that is open to it, and its minimum when none is. Refused: two structures that would each set a level, a structure with gates or a diversion curve, and a storage area that heads or ends a reach. |
| `structure.lateral_diversion_curve` | A lateral structure with a diversion rating curve. HEC-RAS 6.6 plans take curves against stage or flow; 7.0 plans refuse them, because no 7.0.2 result was compared. |
| `structure.lateral_energy_reference` | A lateral weir with `Use WS for Weir Reference` off, so that its head counts from the energy grade line. HEC-RAS 6.6 plans take it; 7.0 plans refuse it, because no 7.0.2 result was compared. |
| `geometry.2d_infiltration` | 2D infiltration outside the qualified form. Qualified: an SCS curve-number layer (exactly the native per-cell datasets and the single `SCS Initial Loss Reset Time` property) on a 2D-only diffusion-wave plan with one 2D area, a fixed step and gridded rainfall; against HEC-RAS 7.0.2 on Chippewa_2D every infiltration dataset is bitwise. On Windows, `cn_clamp_m2` is whole-file L1 and the reset fixtures are L2 only for the rain-only residual and iteration diagnostics, face velocities near 1e-7 ft/s and four volume-error attributes. On Linux (one thread, oneMKL, Rust math library) `cn_clamp_m2` is L2 with 69 of 87 datasets bitwise, and the reset fixtures are L2 at 69 of 87 as well; the 18 datasets that differ in `cn_clamp_m2` are iteration counts, residual and correction diagnostics and `Face Velocity` (up to 4.8e-7). Such plans run by default within the rainfall qualified form. On diffusion wave the layer also runs by default under Courant stepping, across its reset time and beside its native percent-impervious layer (Chippewa_2D p02 Courant references L2 against HEC-RAS 7.0.2, water surface, flow and loss series bitwise, and stock BaldEagle p06, 120 h with a 24 h reset, L2 at 0.00067 ft with the loss series bitwise; [Courant stepping](2d-infiltration.md#courant-stepping)). On SWE-ELM the layer runs by default under Courant stepping (L2, water surface and flow bitwise; form under `plan.2d_adaptive_time_step`) and on a fixed step with `--allow-unqualified-feature geometry.2d_infiltration.swe_elm` beside `event.2d_rainfall`. A top-level `Geometry/Infiltration` group also refuses when an area carries infiltration or impervious parameters, except when HEC-RAS has compiled it into the cells (`geometry.infiltration_base_overrides`): when `Base Overrides` is its only member, under the 7.0 rule set only beside per-cell curve numbers in every 2D area ([why](2d-infiltration.md#base-overrides)), and under the 7.0 one also when it is the complete curve-number override-region layer ([why](2d-infiltration.md#override-regions-hec-ras-70)). A qualified curve-number layer (with or without its native percent-impervious layer) in a plan without precipitation input runs by default on a 2D-only HEC-RAS 7.0 plan with one area, diffusion wave or SWE-ELM, fixed or Courant step, and on a 6.6 one on diffusion wave: HEC-RAS 7.0.2 leaves it inert (derived BaldEagle p03 bitwise with and without the layers, 144/144 datasets fixed step and 204/204 Courant), and so does the engine ([form](2d-infiltration.md#curve-number-without-precipitation)). See [2d-infiltration.md](2d-infiltration.md). |
| `geometry.2d_infiltration_deficit_constant` | Deficit-and-constant infiltration outside its admitted form. Admitted by default: the expected cell datasets and no `Properties`, with or without a native percent-impervious layer, on a fixed-step HEC-RAS 7.0 single-area 2D-only diffusion-wave or SWE-ELM plan with gridded rainfall (diffusion wave L2 at 72/88 datasets bitwise with bitwise loss series; SWE-ELM L2 at 77/88 with bitwise water surface and flow; beside percent impervious, diffusion wave L2 with zero WSE and flow differences on two references and SWE-ELM L2 at 0.00055 ft, loss series bitwise; one core, oneMKL, Linux). On diffusion wave a constant evapotranspiration beside the layer is admitted too (`event.meteorology`). Courant stepping stays refused, and so does evapotranspiration on SWE-ELM. See [2d-infiltration.md](2d-infiltration.md#deficit-and-constant-qualification). |
| `geometry.2d_infiltration_green_ampt` | Green-Ampt infiltration outside its admitted form. Admitted by default (`route::admitted::GREEN_AMPT_DIFFUSION_WAVE` and `GREEN_AMPT_SWE_ELM`): exactly the eight native members without a percent-impervious layer on a fixed-step HEC-RAS 7.0 single-area 2D-only diffusion-wave or SWE-ELM plan with gridded rainfall. The rule drains the initial soil water below the wetting front and, in a pause in the rain, redistributes the content behind it (Ogden and Saghafian); rain after the pause enters through a second front that joins the first. Against HEC-RAS 7.0.2 (one core, oneMKL, Linux, no opt-in) every reference is L2: ten continuous-rain soils on diffusion wave and two on SWE-ELM with zero WSE and flow differences, and eighteen storms with dry spells (four, five and nine bursts, a pause with rain below the conductivity, a varying rate, an interrupted storm; loam, clay, sand, near saturation and a mid content) at 0 ft except clay at 6.1e-5 ft, flow at most 1.6e-9 relative, and loss series within 2e-6 in. Six of these were graded after the rule was fixed, with nothing adjusted. Two four-burst storms on SWE-ELM (loam and near saturation, `event.2d_rainfall` for the SWE-ELM rain) are L2 with bitwise water surface and flow. Percent impervious, Courant stepping and other contexts stay refused. See [2d-infiltration.md](2d-infiltration.md#green-ampt). |
| `geometry.2d_percent_impervious` | 2D percent-impervious layers outside the qualified form. Qualified: exactly the three native members (`Cell Center Classifications`, `Face Center Classifications`, `Percent Impervious`) beside a qualified curve-number layer, in the curve-number plan context; L2 against HEC-RAS 7.0.2 on two Chippewa_2D derivations. On Windows the two derivations are 68/87 and 69/87 datasets bitwise, the curve-number base's level when they were measured; they predate the four-lane rain-rate sum described in [2d-infiltration.md](2d-infiltration.md#why-l2-and-what-l1-takes), after which the curve-number base is 69/87, and have not been re-measured: water surface, flow, infiltration and precipitation bitwise, `Cell Cumulative Excess Depth` bitwise or within 9.76e-18 in (3 values). On Linux (one thread, oneMKL, Rust math library) they are 69/87 and 70/87, and the curve-number base is 69/87; water surface, flow, infiltration and precipitation are bitwise there as well. Under Courant stepping beside a qualified curve-number layer the layer runs by default as well (stock BaldEagle p06 and a derived Chippewa_2D p02, L2). Also qualified: the same three members beside a qualified deficit-and-constant layer in its admitted context (see `geometry.2d_infiltration_deficit_constant`). Also admitted as inert: the same three members with no infiltration layer in a plan with no precipitation input (2D-only, one diffusion-wave area under the HEC-RAS 7.0 or 6.6 rule set, or one SWE-ELM area under the 7.0 rule set; native with and without the layer bitwise on 164 datasets of Millstone River p08 under 7.0.2, and on 84 (fixed step) and 123 (Courant steps) of Chippewa_2D p02 under 6.6; [2d-infiltration.md](2d-infiltration.md#percent-impervious-without-a-loss-layer)). Refused: other members, no infiltration layer outside that inert form, or beside deficit and constant outside its admitted context. See [2d-infiltration.md](2d-infiltration.md#percent-impervious). |
| *(admitted)* curve-number rounding forms | **Assumption.** The default rounding forms of the curve-number loss are not confirmed by any HEC-RAS 7.0.2 result. `FAST_UNSTEADY_CN_ROUNDING_NATIVE=1`, off by default, applies an alternative set of forms that are also our own assumptions ([2d-infiltration.md](2d-infiltration.md#native-rounding-forms-switch-off-by-default)). Its forms of the retention S and the SCS denominator move last bits of the hydraulics; they are consistent with HEC-RAS 7.0.2 results, exact form not singled out. Its forms of the minimum rate, the pervious fraction and the reported infiltration depth are **assumptions**: on every native held they give the same bits as the default forms, so no held result tells them apart. What would close it: a HEC-RAS 7.0.2 run of a curve-number plan where the forms differ in an output (a minimum rate that binds at a value where the two products differ, and a percent-impervious layer with values where f differs), then a per-form A/B against that native. |
| *(admitted)* `geometry.2d_mesh_authoring` | 2D mesh-authoring inputs (`2D Flow Area Break Lines`, `2D Flow Area Refinement Regions`) are admitted, empty or populated, whenever the geometry stores the built mesh for every 2D area. Admission assumes the bundle's mesh was built by HEC-RAS from the same geometry. HEC-RAS reads them only while it generates the mesh; the solver reads the stored cells, faces and face points. On BaldEagle p18 (frozen 7.0.2 bundle, break lines present), solving with the break-line group removed is bitwise equal to solving with it. The report lists one `supported` feature per group and its authored-feature count, with the same classification on every route and whether or not another feature refuses the plan. |
| `geometry.2d_mesh_authoring_unbuilt` | Authoring groups beside a geometry that does not store the built mesh. The mesh would have to be regenerated from the authoring inputs. |
| `geometry.2d_ic_points`, `ic.2d_startup_mode` | 2D initial-condition points and 2D startup modes other than the qualified ones. |
| `geometry.xs_minor_loss` | A non-zero cross section `Minor Loss` (`Geometry/Cross Sections/Attributes`) on a route other than the FD 1D one (FV 1D and the coupled 1D/2D routes), which do not apply it. The FD 1D route applies it by default and reports the key as supported: the steady initial profile adds `K` times the section's velocity head over the reach to the next section downstream, and the unsteady momentum equation adds `K V\|V\|/(2 g dx)` with the section's velocity to the segment that ends at the section, as it places the contraction/expansion loss. Graded against HEC-RAS 7.0.2 (Linux Wine build, one core): bitwise on all 32 result datasets of three derived 3ReachUnsteady fixtures (K 0.3 and 0.6 at one section, 0.3 at two); ContExp p04 (26 loss sections) 0.0026 ft and 1.9e-4 relative flow, the same stage residual as the loss-free p01 (the inline gate initialization below). |
| `ic.2d_initial_conditions` | Per-cell initial conditions. A `2D Flow Areas/<area>` dataset under `Initial Conditions` with a finite value (the form a prior water surface would take; HEC-RAS writes the dataset NaN where none is set) or any member the engine does not know. On a 2D plan the all-NaN group and the IC point datasets are named by this key too. No route applies other per-cell values. A prior water surface (`Startup Mode = Prior WS` with the per-area `Water Surface` and `Face Velocity` datasets) is reported under `ic.prior_ws` instead. |
| `ic.prior_ws` | A prior water-surface start (`Startup Mode = Prior WS`) outside the applied form, or a prior water-surface group without that startup mode. Applied: one standalone 2D area on a HEC-RAS 7.0 plan (2D-only, no structures or storage areas, fixed step, the area's two prior datasets alone). Both equation sets run by default: L2 against HEC-RAS 7.0.2 on Chippewa_2D p02 started from p01 (one core, oneMKL, Linux), diffusion wave at 0.00916 ft with 52/85 datasets bitwise, SWE-ELM with bitwise water surface and flow and 67/85. Gridded rain on a fixed-step SWE-ELM plan keeps its own opt-in (`event.2d_rainfall`). See [2d-prior-ws.md](2d-prior-ws.md). |
| `structure.bridge_family_gap_state` | Only with `FAST_UNSTEADY_LOW_TAILWATER_LOOKUP=0`: a run-time stop on a 1D bridge or culvert whose accepted state (the initial condition or any step) has a tailwater below the lowest submerged curve of its rating family and more than 0.1 ft above the free-flow headwater, a state the table does not cover. `capabilities` still reports the plan as supported. The detail names the river, reach and RS, the time step or IC, the tailwater, the free-flow headwater and the first submerged curve's tailwater. BaldEagle p01 (RS 23828) ends here with the lookup off. `FAST_UNSTEADY_LOW_TAILWATER_LOOKUP` (an assumption, on by default; `0` turns it off) turns the stop off and takes an extrapolated headwater. See the paragraphs on river crossings below. |
| `structure.gate_regime_unqualified` | A run-time stop on a broad-crested sluice gate (Method 0, Head Reference 0) whose state, trial or accepted, fails a free-flow test (a closed gate, a head below 1.25 openings, or a tailwater fraction of 0.67 or more). `capabilities` still reports the plan as supported and L2-capped. The detail names the structure, the gate, the failed test, the state and the step. `engine.structure_flow` is kept for a structure that cannot be assembled without a recorded gate test. The opt-in `--allow-unqualified-feature structure.inline_gate_regimes` evaluates those regimes instead (see the inline gate paragraph below); it is not qualified. |
| `geometry.calibration_region_output` | Land-cover calibration regions on a plan that does not reach a diffusion-wave 2D route. The `Calibration Regions` output is written by default on the 2D-only diffusion-wave route (fixed or Courant stepping, rain, infiltration, same-mesh gates, storage-area connections and two-mesh links) and on the coupled diffusion-wave path. When a precheck blocks construction, this key can appear alongside it. If construction fails with `route.model_rejected`, the report omits this provisional refusal. On the stock BaldEagle multi-2D p02 to p06 plans the other refusals are what remain (active and same-mesh breaches and coupled storage areas on p02 and p04, the same-mesh breach on p03, SWE-ELM same-mesh connections with weir-equation overflow on p05). Stock p06 runs by default with its region: against its one-core HEC-RAS 7.0.2 result the plan is L2 and its 30 region datasets follow it (water surface within 6.1e-5 ft). Against HEC-RAS 7.0.2 on derived BaldEagle plans the region series follow the plan's own hydraulic parity ([qualification](calibration-regions.md#qualification)). A region's override Manning's n acts through the preprocessed face and cell tables, which the engine reads; the solver reads nothing else of it ([where the override is](calibration-regions.md#where-the-override-mannings-n-is)). The former opt-in `geometry.calibration_region_output.2d_diffusion_wave` is accepted and changes nothing. For fixed-step SWE-ELM, `--allow-unqualified-feature geometry.calibration_region_output.2d_swe_elm` enables the experimental writer. It works standalone, beside a storage-area connection and beside same-mesh connections, but not beside a two-mesh link. Stock BaldEagleDamBrk p01 grades it ([calibration regions](calibration-regions.md)). |
| `ic.restart_file` | Restart starts are qualified for 1D finite-difference plans when a HEC-RAS 7.0.2 Windows restart file is staged beside the bundle (Rio Grande de Manati p03 and p06 are whole-file L1). This key refuses a restart file that is missing, is not beside the bundle, or is not in the 7.0.2 Windows format. For a 7.0.2 Windows standalone single-area diffusion-wave plan, `--allow-unqualified-feature ic.2d_startup_mode` enables a fully implicit restart with fixed or Courant stepping, with or without precipitation, for manual qualification. Chippewa_2D p02 reached whole-file L1 across its 00:20–00:40 restart window, with all 82 datasets bitwise. Against a HEC-RAS 7.0.2 restart from the same native file, every derived Chippewa_2D p02 restart is L2 with no wet/dry flips: fixed 2 min steps from 00:20 (hydraulic datasets 14/14 bitwise), gridded rain with Courant stepping from 01:00 (14/15, face velocity within 1.5E-11 ft/s), and gridded rain with fixed 20 s steps from 00:45 (12/15, face velocity within 3.0E-8 ft/s, flow within 1.1E-7 of peak) and from 01:00 (14/15, within 1.5E-11 ft/s); the other differences are solver diagnostics within 1.2E-7 ([restart-write.md](restart-write.md#starting-a-2d-plan-from-a-restart-file)). A Courant restart starts the ladder at its starting step, as HEC-RAS 7.0.2 does. The VRAM-resident backend (`--solver gpu-amg-vram`) starts from the same saved state, without a loss state. The 2D reader also refuses, with this key and in `capabilities` as well as `solve`, a checkpoint whose file name or recorded clock time differs from the plan start, a mesh dimension that differs from the bundle, non-finite saved state, a window that does not end on a computation step, a Courant window that is not a whole number of base output intervals, a 2D infiltration layer other than a fixed-step curve-number layer without percent impervious, and additional output variables. A fixed-step curve-number plan restores its soil state from the file; restarted from a HEC-RAS 7.0.2 file written mid-storm (Chippewa_2D p02 at 00:50) the engine is L2 against HEC-RAS restarted from the same file (6.1E-5 ft, loss within 1.2E-7 in, no wet/dry flips). Default 2D admission still requires the opt-in. 1D finite volume, SWE-ELM and coupled 1D + 2D restart starts remain refused. |
| `restart.write_*` | Restart-file output. A plan that asks for a restart (`Write IC File`) solves as before; the file is written only for a single river reach with an inflow hydrograph upstream and a stage hydrograph downstream, no structures, storage or warm-up, and a write time on the computation grid. Other plans report the typed refusal in the `restart_write` block of the solve receipt and write no file. A write at midnight is refused as `restart.write_time_name` unless that key is given to `--allow-unqualified-feature`; the file is then named with the previous date and `2400`, the form of held HEC-RAS 6.3.1 and 6.5 files (assumption for 7.0.2). 2D diffusion-wave restart output is written, without a template, for a 7.0.2 Windows, US Customary, 7.0-rule standalone single-area plan from computed initial conditions, with fixed or Courant stepping, with or without precipitation; a fixed-step curve-number layer without percent impervious writes its loss trailer (HEC-RAS 7.0.2 started from an engine file written mid-storm matches HEC-RAS started from its own file with zero WSE and flow differences and bitwise loss series); it is refused (`restart.write_2d_*`) for any other infiltration layer, theta other than 1, additional output variables, pools, links, bridges and a run started from a restart. The VRAM-resident backend writes the same file from the state it reads back at each save; beside an infiltration layer it stops before stepping (`restart.write_2d_scope`), because its checkpoints carry no loss trailer. On Chippewa_2D p02 derivations the written file has the native prefix, clock and step words and footer, and HEC-RAS 7.0.2 started from it matches HEC-RAS started from its own file: every hydraulic dataset bitwise for fixed and rain Courant plans, L2 (7.9E-4 ft) for a rain fixed-step plan, the engine's own difference on that plan. Shallow-water and coupled restart output is not implemented. See [restart-write.md](restart-write.md). |
| `plan.1d_methodology`, `plan.window`, `plan.friction_slope_method` | 1D methods and options outside the qualified set. |
| `plan.theta` | Finite difference: a `1D Theta` below 0.6, above 1 or not finite, refused as unmeasured. The finite-difference route has L1 evidence against HEC-RAS 7.0.2 at 1 and at 0.6 (Ungaged_area p03). A value strictly between 0.6 and 1 is admitted as **interpolated, not measured**, and `capabilities` says so in the feature detail. A stored float32 value within 1e-6 of 0.6 or 1 counts as that end (0.6 is stored as 0.6000000238). `capabilities` and the finite-difference model read apply the same check. Finite volume: any value other than 1. On the 2D and coupled paths a value other than 1 is refused as `route.unqualified_feature`, except on a 6.6 2D-only diffusion-wave plan without storage areas, where it changes nothing: HEC-RAS 6.6 gives BaldEagle p03 bitwise the same with 1 and with 0.6 (164 of 164 datasets, 2026-12-26). The HEC-RAS User's Manual gives 0.6 to 1.0 as the range of the factor ([Unsteady Flow Simulation Options](https://www.hec.usace.army.mil/confluence/rasdocs/rasum/latest/performing-a-1d-unsteady-flow-analysis/performing-unsteady-flow-calculations/unsteady-flow-simulation-options), Computational Options and Tolerances). |
| `plan.theta_warmup` | Finite difference: a `1D Theta Warmup` below 0.6, above 1 or not finite, the same range as `plan.theta`. The value is read, but a 1D-only finite-difference warm-up steps with `1D Theta`; only the placeholder reach of an all-2D plan steps with it. The L1 evidence against HEC-RAS 7.0.2 is at warm-up theta 0.8: Ungaged_area p03, 1D ledger row 74, graded input u9e762e612600 (1D Theta 0.6, one warm-up step). Other admitted values are interpolated, not measured, and the feature detail says so. A multi-step warm-up (`1D-2D Number of Warmup Steps` > 1) with a warm-up theta different from `1D Theta` is admitted on a plan without `2D Flow Areas`: HEC-RAS 7.0.2 (Linux Wine build, one core) does not read the warm-up theta there either. Against derived natives the engine, whose warm-up steps with `1D Theta`, is whole-file L1: Ungaged_area p03 with 4 warm-up steps at warm-up theta 0.8 and `1D Theta` 0.6 (48/48 datasets bitwise, also with a 25 s computation interval) and JunctionHydraulics p01 with 20 warm-up steps at warm-up theta 0.6 and `1D Theta` 1 (57/57). Stepping the warm-up with the warm-up theta instead misses L2 on the same fixtures (0.018 ft on JunctionHydraulics p01). The feature detail of such a plan names the step count and this evidence. Beside 2D areas the combination is still refused (stored float32 values compared exactly; this includes the default warm-up theta 1 against a `1D Theta` below 1), detail "multi-step warm-up with warm-up theta ≠ 1D Theta beside 2D areas: engine warm-up uses 1D Theta; unmeasured"; there one step, or equal values, stays admitted. Finite volume: any value other than 1 (the finite-volume solver does not read it). On the 2D and coupled paths a value other than 1 is refused as `route.unqualified_feature`. |
| `plan.encroachments`, `geometry.encroachment_tables` | Encroachment inputs. `plan.encroachments` is reported when the plan HDF holds `Plan Data/Encroachments` (the unsteady 1D encroachment table and options, or a 2D floodway analysis). `geometry.encroachment_tables` is reported when the cross-section property tables carry the native `Encroachment_L_R` dataset, which marks tables the preprocessor rebuilt with encroachment stations applied. A 1D finite-difference river plan that carries both markers is admitted by default: the transient solve reads the encroached tables, and the steady initial profile blocks each section's ground outside its `Encroachment_L_R` stations as a blocked obstruction above the section top. The solvers never read `Plan Data/Encroachments` itself, so either marker alone still refuses, and so do both on the 1D finite-volume and 2D routes, in the library readers as well as in the capability report. Stock evidence: UnsteadyEncroachment p03 (an iterative target-rise analysis based on p02) carries both markers; p02 carries neither and is whole-file L1. Against the HEC-RAS 7.0.2 result of p03 (Linux Wine build, one core, default admission) the solve is L2: 0.0015 ft, 5.2e-5 relative flow, volume gap 9.8e-6% of the inflow basis, 25/62 datasets bitwise. It was 0.0140 ft before the conveyance above encroached property tables followed HEC-RAS ([below](#conveyance-above-the-property-tables)). The eleven encroachment analysis datasets HEC-RAS writes (`Results/Unsteady/Unsteady Encroachment` and `Unsteady Encroachment Trials`) are not written; the run lists them as the omitted output `encroachment_output` and exits 4 ([omitted outputs](omitted-outputs.md)). |
| `plan.hdf_write_warmup` | Writing warm-up steps to the HDF in finite-volume plans. |
| `plan.time_slicing` | Time slicing requested by plan setting: `HDF Write Time Slices` true or the boundary-sidecar `Time Slicing Parameters` flag set, on any route; `1D-2D Maximum Number of Time Slices` other than 20 or `1D-2D Minimum Time Step for Slicing(hours)` other than 0 on the finite-volume route or a plan with 2D flow areas. On a 1D finite-difference plan without 2D flow areas the two limits are admitted by default and reported as supported: HEC-RAS 7.0.2 (Linux Wine build, one core) wrote results bitwise identical to the stock plan with 5, 20 and 50 slices and with a 0.005 or 0.01 hour minimum on derived 3ReachUnsteady p02 fixtures, with critical-boundary slicing of up to 28 slices a step (thresholds 1 and 0.4 cfs on the upstream inflow) and without it, so neither limit caps the critical-boundary slice count; the engine's solve of each is bitwise on all 32 graded datasets. With the plan-level slicing switch on (`Time Slicing Parameters` T), the same plan did not finish in HEC-RAS 7.0.2 within 50 minutes (the stock plan takes 41 s), so no reference exists and it stays refused. Critical-boundary slicing (per-boundary `Critical Flow`) is a separate, qualified path. |
| `plan.2d_ws_convergence_tolerance` | A non-zero `2D WS Max Tolerance`, `2D WS RMS Tolerance` or `2D WS Stalling Tolerance` while `2D Advanced Convergence` is on (or in an unknown form). With the test off or absent the tolerances are admitted: HEC-RAS 7.0.2 wrote a result bitwise identical to the stock plan's on a derived Chippewa_2D fixture with 0.15 / 0.002 / 1 and the test off, and the Rust solve of that fixture grades as the stock plan does (water surface 0 ft). The opt-in below admits them with the test. |
| `plan.2d_advanced_convergence` | A 2D plan with `2D Advanced Convergence` on for any 2D area. HEC-RAS then also ends iterations by its max/RMS/stalling tests, which are not implemented. A missing attribute means off. `--allow-unqualified-feature plan.2d_advanced_convergence` (2D-only diffusion wave) solves the plan with the standard water-surface test and reports it unqualified. Native evidence on derived Chippewa_2D fixtures: with the default 2D tolerance the test changed nothing (bitwise, three settings); with a 0.0001 ft tolerance and a 3-iteration cap it changed the iteration diagnostics (iteration counts, status, corrections) but no water surface (bitwise) and no flow by more than 0.002 cfs. With the opt-in, the solve grades L2 (harness/compare.py) against every advanced-on native: 0 ft with the default tolerance (three settings), 0.00006 ft with the cap (three settings), the figures of the same plans with the test off. The rule itself is not identified and the evidence is one model, so the key is not admitted by default. |
| `plan.friction_slope_method_br` | `Friction Slope Average Method (BR)` other than `Average Conveyance`. |
| `bc.old_river_diversion`, `bc.ground_water_interflow`, `bc.stage_flow_ungaged` | Boundary-sidecar sections the solve does not read (old river diversions, ground-water interflows, stage-and-flow boundaries with ungaged areas) when they are not at their default (empty) value. |
| `plan.gate_submergence_decay_exponent` | `1D-2D Gate Flow Submergence Decay Exponent` other than 1.0 when a structure has a gate group. The 1D finite-difference route reads it on inline structures of HEC-RAS 6.6 plans, for values from 1 to 3. No other route reads the exponent. |
| `plan.weir_submergence_decay_exponent` | `1D-2D Weir Flow Submergence Decay Exponent` other than 1.0 when a structure is a `Connection`. On HEC-RAS 6.6 plans the 1D finite-difference route applies it to inline crests, for values from 1 to 3, and to the crest of a storage connection with a culvert group that has no rating table. The direct-coupled lateral weir and the lateral weir into a diffusion-wave area (BaldEagle p13, at 3) read it. The experimental same-mesh route accounts for it, and the opt-in of the same name admits it on a 2D-only diffusion-wave plan whose connections all overflow through mesh faces ([same-mesh connections](same-mesh-connections.md)). |
| `plan.extra_commands` | A boundary-sidecar `Extra Commands` list with any command other than `SOFT_LINK` (measured on Chippewa_2D p02), or with `1D_Q2D_VEL` on a plan that is not HEC-RAS 7.0 with every 2D area on diffusion wave. No solver reads the list. `1D_Q2D_VEL` is admitted as a no-op on HEC-RAS 7.0 diffusion-wave plans: one-core HEC-RAS 7.0.2 runs of BaldEagleDamBrk p15 (a 1D reach joined to a diffusion-wave 2D area by its downstream end and a lateral structure), with the command removed from both the sidecar and the plan HDF (`Plan Data/Plan Information/Debug Commands`), are bitwise identical to the runs with it, on every dataset and value: 165 datasets with the stock breach and 162 with the breach off. The diffusion-wave 2D equations carry no momentum for a 1D velocity to enter. p15 itself stays refused for its downstream-end direct interface, its inline gate and its breach. With SWE-ELM the command is not measured and stays refused. |
| `plan.auto_calibration` | A Manning's n auto-calibration in the boundary sidecar (the `Manning's n Calibration` block with its iteration controller or any `Observed DSS stage data for Calibration` series). The engine does not iterate on roughness, so an unrefused run would write one uncalibrated solve in place of the native iterated result. The plan HDF alone does not show it; the key reads the sidecar. |
| `plan.flow_roughness_factors` | Plan-level flow-roughness factor tables other than all 1.0, any seasonal table, or a block whose layout does not match the observed one (`Flow and Seasonal Roughness Factors (plan)`). The engine applies no factor, so the roughness is not the native one. The factors live only in the boundary sidecar. Identity tables (every factor 1.0) are not refused. |
| `bc.forced_stage_internal` | Internal boundaries of class `IBCTYP` 10 (`UF`, forced stage) in `Geometry/GeomPreprocess/IBC_CON/IBCTYP`. The solver has no model for them. |
| `input.boundary_sidecar_unreadable` | The boundary sidecar could not be read to check for the sidecar-only inputs above. |
| `route.backend_unavailable` | The build has no linear solver for the plan (only possible in custom builds without the `faer` or `mkl-link` features). |
| `solver.dw_local_substep` | Explicit opt-in only. [Experimental local time refinement](dw-local-substepping.md) is NOT HEC-RAS parity. Requires one standalone fixed-step or Courant-adaptive diffusion-wave area, theta 1 and a CPU direct solver. Supports qualified SCS curve-number losses, land-cover calibration regions and volume-limited external withdrawals. Structures and internal boundary lines are refused. |
| `solver.strict_volume` | `FAST_UNSTEADY_STRICT_VOLUME=1` without its opt-in, or on a run without that test. The variable makes every cell (wet and dry) of a diffusion-wave step pass the post-solve volume test after the first solve instead of keeping HEC-RAS's wet-only mask and pre-solve pass-0 acceptance, which changes the result. `--allow-unqualified-feature solver.strict_volume` admits it on a 2D-only diffusion-wave plan with a CPU solver or `gpu-amg`, and the report names it. `gpu-amg-vram`, SWE, coupled and 1D plans refuse it ([volume balance](volume-balance.md)). |
| `correction.bc_node_index` | `--correct-bc-node-index` on a 1D or coupled plan: it covers standalone 2D plans ([ND-5](native-defects.md)). |
| `correction.drying_cell_mass` | `--correct-drying-cell-mass` on a run that cannot apply it, in `solve` and `capabilities`: a plan with a 2D connection, a storage area, a bridge, a flow on an internal boundary line or evapotranspiration, `gpu-amg-vram`, SWE, coupled and 1D plans ([ND-4](native-defects.md#nd-4-water-made-by-draining-cells)). |
| `run.slab_checkpoint` | `FAST_UNSTEADY_STATE_OUT` or `FAST_UNSTEADY_STATE_INJECT` without its opt-in: the run would be a part of the plan's window, or go on from a state that was put in on the way. `--allow-unqualified-feature run.slab_checkpoint` admits it, and the report names it. State files written on the way (`FAST_UNSTEADY_STATE_DUMP_DIR`) change nothing and need no opt-in. |
| `physics.swe_hll_tsg`, `physics.swe_sx`, `physics.not_wired` | `--physics swe-hll-tsg` or `swe-sx`: research shallow-water engines that claim no parity with HEC-RAS 7.0.2. Without `--allow-unqualified-feature` and the key of the engine named, the run is refused under that key. With it only `solve --physics swe-sx` on one plan with saved rows runs; every other command, and `swe-hll-tsg`, is refused as `physics.not_wired`. The `swe-sx` run is refused (exit 3, `output_written` false) when the plan has rain and the file holds neither its excess depth nor, on a plan without losses, its precipitation depth; when those depths are all zero while HEC-RAS booked a rain excess; and when a depth is negative or not finite. The receipt names the rain used as `rain_forcing` (`none`, `net-excess`, `lossless-precipitation`). `--physics auto`, the default, is `hecras-702` on every plan. `capabilities`, `solve`, `time`, `solve-ensemble`, `solve-dag` and `advise` refuse alike, before a plan is opened. |
| `physics.ras2025_explicit.infiltration` | Mode 2b refuses infiltration layers by default. With this additional key, it applies the [in-solver loss extension](ras2025-explicit.md#in-solver-infiltration) to gross rain. HEC-RAS 2025 `0.1.0.5048-dev` has no such physics. The key is never chosen automatically. |
| `physics.ras2025_explicit` | `--physics ras2025-explicit` without `--allow-unqualified-feature physics.ras2025_explicit`. With it, `solve` runs a prepared HEC-RAS 2025 `0.1.0.5048-dev` file with the explicit scheme of that development release, on the CPU (`--threads N`, with the same bits for any N) or on a CUDA device (`--solver gpu`), and refuses by name what it does not model ([HEC-RAS 2025 explicit scheme](ras2025-explicit.md)). It claims no parity with HEC-RAS 7.0.2. Every other command refuses it as `physics.not_wired`. |
| `physics.ras2025_explicit.first_step_dry_rain` | Only for [`solve --physics ras2025-explicit`](ras2025-explicit.md#rain), in addition to its physics key. Each cell takes positive rain immediately, including on dry ground. HEC-RAS 2025 `0.1.0.5048-dev` skips the first step on cells with no marked face. This departure requires explicit opt-in. |
| `output.volume_balance`, `output.step_stats` | A record the run cannot give: the water balance (`FAST_UNSTEADY_VOLUME_BALANCE`) of a plan that couples a 2D area to a 1D reach, or one file for the balance or the steps (`FAST_UNSTEADY_STEP_STATS`) of several plans solved at once, also when all of them are 1D plans. No opt-in waives them. Two uses are not refused although the balance file is then wrong: a slab restart, and library calls at once that share a file ([known limits](volume-balance.md#known-limits)). |
| `run.probe_setting`, `run.probe_unsupported` | A variable whose name starts with `FAST_UNSTEADY_PROBE_` (on Windows in upper or lower case), in any run: only the probes of `advise` may shift a storm or shorten a warm-up, and they write no result. And a probe of a plan that couples a 2D area to a 1D reach, beside slab checkpoints, or (in the library) on a thread that gives flow to a linked solve or takes flow from one ([advise](advise.md)). |
| `run.stop_after_hours_exceeds_window` | `--stop-after-hours <HOURS>` (or `FAST_UNSTEADY_STOP_AFTER_HOURS`) exceeds the plan's simulation duration: refused fail-closed before solving or writing any output ([uniform benchmark primitives](benchmark-primitives.md)). |

## Structure and boundary-condition gaps

Specific structure and boundary forms that have not been qualified are refused with keys in these
families. The detail text names the structure and the unsupported option.

| Family | Examples |
|---|---|
| `geometry.*` | `geometry.structures`, `geometry.inline_structure`, `geometry.river_crossings`, `geometry.pump_station`, `geometry.storage_areas`, `geometry.sa_2d_connections`, `geometry.preissmann_slot`, `geometry.routing_reach` (a Modified Puls routing reach, whose routing tables in the execution sidecar no engine evaluates) |
| `structure.*` | lateral weir, culvert and gate variants (`structure.lateral_culvert_*`, `structure.lateral_gate_*`), storage-area culvert and gate variants (`structure.storage_culvert_*`, `structure.storage_gate_flow`), weir crest and submergence variants |
| `bc.*` | boundary types and forms outside the qualified set: `bc.navigation_dam`, `bc.operation_rules`, `bc.gate_control`, `bc.interior`, `bc.nested`, irregular or offset hydrographs, unknown datasets |
| `ic.*` | initial-condition forms such as `ic.prescribed_internal_stage`, `ic.storage_stage`, `ic.zero_flow` |
| `event.*`, `plan.*`, `geometry.*` `unknown_group` | Any plan, event or geometry group the engine does not recognize |

Boundary-line output follows HEC-RAS 7.0.2 as follows. On SWE-ELM an imposed-flow face's ghost
cell is written at the higher of its cell stage and the face invert on every row, whatever the
sweep left in the ghost (the engine's own ghost is unchanged). A first row with no warm-up reports
each flow face at its cell stage with the unramped first ordinate, and each normal-depth face at
its invert without flow and at the higher of its cell stage and invert with flow.

A flow-hydrograph line whose flow is zero in a step reports, on every face:

- **Diffusion wave:** the higher of the face invert and the cell stage at the start of the step.
- **SWE-ELM:** in the first sweep the same value; from the second sweep the mean of that value and
  the cell's stage in the running sweep, which has no floor at the invert. The stage written is
  that of the last sweep. It can lie below the invert, as it does in native.

The CPU engines and the VRAM-resident GPU engines report the same. No native result held has a line
whose flow returns to zero after it was positive, so the rule is unchecked there. What was compared
with HEC-RAS 7.0.2 on Cummins2D (1,511,766 cells, gridded rain, curve-number losses):

- **Diffusion wave, 20 minutes of peak rain: L2.** The plan is derived. Its rain starts 13 hours
  early, so that the peak falls on a dry mesh, and it ends after three output rows. In them all 15
  water-surface series and all 12 flow series are bitwise equal to native's. Before the rule the lines
  were up to 4.639 ft off the same native result, with every cell and flow already equal. The files as a
  whole are not bitwise equal: 192 of 216 datasets are with oneMKL and faer, 189 with `gpu-amg-vram`. The
  others are solver records, Courant numbers and face velocities (at most 1.2e-7 ft/s apart).
- **Diffusion wave, the first 3 hours of the plan's own storm: not L2.** Every line is equal to
  native's, and one cell is 0.0169 ft off. With the assumed rules `FAST_UNSTEADY_CN_ROUNDING_NATIVE=1`
  and `FAST_UNSTEADY_2D_COURANT_LADDER_EDGES=1` it is L2 (6.1e-5 ft). This was graded before still
  steps restarted the count to double by default, and has not been graded again.
- **SWE-ELM, the same 3 hours: not L2.** The lines are within 0.109 ft (12.729 ft before the rule, against
  the same native result). The cells are within 0.217 ft, as before.
- The plan's whole storm of a week has not been compared.

The 20-minute run took HEC-RAS 353 s on 4 cores under Wine. On another machine, with 8 threads, it took
the engine 296 s with oneMKL, 88 s with faer and 37 s with `gpu-amg-vram` on a GTX 1660 Ti.

Of the other SWE-ELM benchmark meshes (3 h against 7.0.2 natives), m012k matches every compared
stage (0 ft) and flow (4e-6 cfs). It still does not grade as L2, because the run leaves out 46
datasets (reference lines and Courant numbers). m413k is limited by its cells (8.76 ft; 94.37
percent of cells within 0.01 ft), not the reporting. m293k, m553k and m623k were last compared before
the rule: their cells were up to 0.80, 1.42 and 2.19 ft off (99.80, 81.27 and 99.68 percent within
0.01 ft). The 0.391 ft of GalIs SWE-ELM is a cell difference.

A dry normal-depth face on SWE-ELM reports its stage by the same mean, so it too can lie below the
invert. The rule is confirmed; the value cannot be matched once the native solve stops converging.
On m981k (981k cells, one-minute steps) written every step for 30 minutes, all 175,894 face stages
match native to within 0.0003 ft, among them 73,045 that lie up to 38 ft below their inverts. The
native run ends every step from the fourth on without meeting its tolerance (`Outer Status` -1), and
that is the first step where cells differ (9 cells, by up to 0.029 ft). By hour 3 the unconverged
iterates have drifted apart, and a dry face shows half of that. Over the 3 h run the largest
difference is 508 ft with `faer`, as before the rule, and 61 ft on the GPU. No flow passes such a
face.

Operation rules of a pump station between a storage area and a reach are followed by default on
the 1D finite-difference route: `Turn Pump On`, `Turn Pump Off` and `WSEL On`, each unconditional
or behind a stage condition. They replace the geometry `WS On` / `WS Off` elevations, as in
HEC-RAS. The rules live in the `Rules` block of the boundary sidecar; the plan HDF holds no trace
of them. Any other operation refuses under `bc.operation_rules`, and so do a station flow limit
(`Station.Pump Flow Maximum`) low enough to bind and any pump rule on a finite-volume plan. Pump
start-up and shut-down times also run by default there (`geometry.pump_ramps`). The grades are
under [1D pump fixtures](#1d-pump-fixtures).

A pump that draws from a reach needs `geometry.reach_pump`. With it and
`structure.inline_gate_regimes` the stock "Pumping Station with Rules" plan (p03) reads past
its structures: its inline gate at RS 2.5 (Method 0 on a broad-crested spillway, operated by its
own rule set, read only under the regime opt-in) reads, and a rule opening above the gate
height (10 ft asked of a 5 ft gate) is taken at the gate height. That is consistent with the
HEC-RAS 7.0.2 first row, whose 81.5 cfs gate flow is the orifice flow of the full 5 ft gate at
0.066 ft of head, but no engine gate flow of this plan has been compared. The solve stops at the steady initial
profile under `ic.inline_regime` (without the regime opt-in it is refused at the gate under
`geometry.inline_structure`): native starts
that gate fully submerged (tailwater fraction 0.99) with the reach flow falling from 100 to
81.5 cfs above it, which is not a steady profile the engine forms. The plan stays refused and
those two opt-ins stay off by default.

### 1D pump fixtures

The stock Pumps example p01 (a pool-fed station of three pumps lifting into Beaver Creek on a
head-discharge curve) and derived variants, each run by HEC-RAS 7.0.2 (Linux Wine build, one
core) and solved with the default admission (no opt-in), graded by the harness comparator:

| Fixture | What changes from p01 | Level | Max WSE diff (ft) | Max rel flow diff | Volume gap (% basis) | Bitwise datasets |
|---|---|---|---:|---:|---:|---:|
| base | the geometry `WS On` / `WS Off` levels | L1 | 0 | 0 | 0 | 91/91 |
| curve | another head-discharge curve and levels | L2 | 1.5e-5 | 3.5e-6 | 4.0e-8 | 49/91 |
| ramp 5 | 5-minute start-up and shut-down | L2 | 1.5e-5 | 1.6e-6 | 1.5e-7 | 39/91 |
| ramp 15 | 15-minute start-up, 20-minute shut-down | L2 | 1.5e-5 | 1.2e-6 | 3.4e-7 | 43/91 |
| rules | the stock rule set | L2 | 1.5e-5 | 1.2e-6 | 5.6e-7 | 44/93 |
| rules and ramps | the rule set with the 15/20-minute ramps | L2 | 1.5e-5 | 1.8e-6 | 2.5e-8 | 44/93 |
| on/off rules | `Turn Pump On` at 205.8, 206.3 and 206.8 ft, `Turn Pump Off` at 205.1, 205.4 and 205.7 ft | L2 | 1.5e-5 | 0 | 0 | 85/93 |
| `WSEL On` | rules that move `WSEL On` | L2 | 1.5e-5 | 1.1e-6 | 3.9e-7 | 52/93 |
| station maximum | `Pump Flow Maximum` 500 cfs | refused, `bc.operation_rules` (a station flow limit that could bind) | | | | |

The stock "Pumping Station with Rules" plan stays refused: by default under
`geometry.pump_station` (a reach-fed station) and `bc.operation_rules`, and with the reach-pump and
gate-regime opt-ins at its steady initial profile under `ic.inline_regime` (above). The 1.5e-5 ft
is one binary32 step of the stage near 206 ft.

With `bc.pump_rules`, `geometry.pump_ramps`, `geometry.reach_pump` and
`structure.inline_gate_regimes` the stock "Pumping Station with Rules" plan (p03) now reads past
its structures: its inline gate at RS 2.5 (Method 0 on a broad-crested spillway, operated by its
own rule set, read only under the regime opt-in) reads, and a rule opening above the gate
height (10 ft asked of a 5 ft gate) is taken at the gate height. That is consistent with the
HEC-RAS 7.0.2 first row, whose 81.5 cfs gate flow is the orifice flow of the full 5 ft gate at
0.066 ft of head, but no engine gate flow of this plan has been compared. The solve stops at the steady initial
profile under `ic.inline_regime` (without the regime opt-in it is refused at the gate under
`geometry.inline_structure`): native starts
that gate fully submerged (tailwater fraction 0.99) with the reach flow falling from 100 to
81.5 cfs above it, which is not a steady profile the engine forms. The plan stays refused and
the opt-ins stay off by default.

The CLI refuses FD inline gates with opening-centerline head under `geometry.inline_structure`.
`--allow-unqualified-feature structure.inline_gate_centerline` admits prescribed Method 0 sluices
with a broad-crested sill and the energy equation.

A prescribed Method 0 sluice gate on a broad-crested spillway with Head Reference 0 (head from the
gate invert, `Sluice Coef` the free coefficient) is admitted for free flow only. The evidence is
one structure, Bald Eagle Loc Hav 81500 gate #1, on BaldEagle p01 and ContExp p01, p03 and p04:
every native row of those four results is free sluice flow (Linux census run). A closed
gate, a head below 1.25 openings (the native sill regime) or a tailwater fraction of 0.67 or more
(the blended and submerged regimes) ends the solve with `structure.gate_regime_unqualified` (a
run-time stop, phase P2; it is not an admission refusal, because `capabilities` reports the plan
as supported, and `engine.structure_flow` is kept for a structure that cannot be assembled
without a recorded gate test); the sill, blend and submerged equations of this form are not
implemented. The detail names the structure, the gate, the failed test, the state and the step.
The test applies to every evaluation, including the trial states of the Newton iteration and the
differencing states that the accepted result never takes, so a plan whose accepted states are all
free flow can still end on a trial state: a possible false refusal, never a wrong result. The
retained ContExp p01 and p03 results differ from
the Windows natives by at most 0.0027 ft in stage and 3.4e-4 relative in flow on the Linux build.
The residual follows the headwater the steady initialization selects: on BaldEagle p01, whose
first output row is that initialization, native stops its iteration 0.0025 ft below the iterate
this engine converges on. The native initial-condition termination chain is not reproduced; a
constant fitted to one structure would be overfit and was not made. The opt-in
`--allow-unqualified-feature structure.inline_ic_native` starts that search from the upstream
critical stage and the stage at which the gates alone pass the flow, and takes standard gravity
in the gate law in place of the plan gravity; for a plan that stores 32.17405 the two are the same
number. It is off by default on 7.0 plans and always on under the 6.6 rule set, where the start profiles of
BaldEagle p01 and ContExp p01, p03 and p04 are bitwise with it. The BaldEagleDamBrk grades in
[storage areas in a 1D network](1d-pool-network.md#results) were run with it. A plan with this gate
reports
the supported feature `geometry.inline_gate_sluice_broad` in `capabilities`, and that key is in
`L2_CAPPED_FEATURES`: a Windows solve reports `accuracy_tier` `L2` with `accuracy_tier_cap` naming
the feature, never `L1`. Lifting the cap needs a bitwise (L1) comparison on Windows. With
`FAST_UNSTEADY_LOW_TAILWATER_LOOKUP=0`, BaldEagle p01 is refused at its initial condition under
`structure.bridge_family_gap_state` (next paragraph); by default it solves. ContExp p04, whose
cross sections carry minor losses, solves at 0.0026 ft and 1.9e-4 relative flow.

The opt-in `--allow-unqualified-feature structure.inline_gate_regimes` replaces the stop for this
gate with every regime: a closed gate or a head of 0.001 ft or less passes nothing; at 1.25
openings of head or more the free sluice law (bitwise the qualified one), blended from a tailwater
fraction of 0.67 toward the orifice equation with the group's `Orifice Coef`, which applies alone
from 0.8; at one opening or less the broad-crested weir over the gate invert with the group's
`Weir Coef` and its submergence factor; between them the weir blended into the sluice law. The
partially submerged band uses the free law by default; `FAST_UNSTEADY_GATE_REGIME_LAW=mesh`
(qualification switch) takes the 2D gate law's `3 (HW - TW)` sluice head instead. Measured against
HEC-RAS 7.0.2 (Linux Wine build) on derived ContExp p01 fixtures with the gate schedule changed,
the result is not at L2: gates fully open for the whole event (the sill regime) 0.0071 ft and
3.2e-3 relative flow; a 1 ft opening 0.0103 ft and 1.7e-4. Neither fixture reaches the partially
or fully submerged bands, so the two laws give one result. Fixtures that close the gate made the
native solution go unstable and grade nothing. On the stock BaldEagleDamBrk p08 and p11, which
stop under `structure.gate_regime_unqualified` without it, the opt-in (with
`geometry.pool_network` and `plan.breach`; Linux, one core, oneMKL) brings p08 to L2: 0.00092 ft,
9.6e-4 relative flow, 80/325 datasets bitwise. p11 stays below L2 (0.0216 ft, 4.0e-3); the
`mesh` law gives 0.0157 ft on p11 and takes p08 out of L2 (1.1e-3 relative flow). The opt-in
stays off by default.

An inline weir without gates or culverts (`structure.inline_weir_only`, reported as supported)
is admitted by default when no rule set, elevation control, navigation or observed operation
drives it; an operated one keeps the refusal under that key. Against HEC-RAS 7.0.2 (Linux Wine
build, one core) on ContExp p01 with the inline gate removed it is L2: 0.0020 ft and 3.7e-4
relative flow (crest 657 ft, 13/35 datasets bitwise) and 0.0002 ft and 8e-5 (crest lowered to
645 ft, 12/35).

Inline culvert groups of a structure without gates (`structure.inline_culvert`, reported as
supported) are admitted by default. The barrels see the downstream water surface, not the
downstream energy grade; the headwater is the upstream energy. That rule was identified from
HEC-RAS 7.0.2 results: with the energy grade on both sides the second fixture below was off by
0.49 ft. An inlet-controlled result is solved again under outlet control when the
downstream stage reaches the outlet invert plus the depth and velocity head at the barrel inlet,
with the velocity head at the plan gravity. The structure writes the native culvert output. In
each output block that is `Culvert Groups/<name>` (one `Culvert Flow` column per group, in cfs)
and a fifth `Structure Variables` column, `Total Culvert Flow`. The first row holds the unscaled
flows of the starting state; on later rows weir and culvert flow add up to the total.

Against HEC-RAS 7.0.2 (Linux Wine build, one core, default admission, oneMKL, Linux) on two
derived ContExp p01 fixtures with the inline gate replaced by culverts:

| Fixture | Grade | Max WSE (ft) | Max flow (relative) | Volume gap | Bitwise datasets |
|---|---|---:|---:|---:|---:|
| two 10 x 10 ft boxes low in the dam, submerged outlet | L2 | 0.0040 | 5.6e-4 | 1.1e-4% | 25 of 54 |
| two 8 ft circular barrels high in the dam, free outlet | L2 | 0.0078 | 1.9e-4 | 1.2e-5% | 24 of 54 |

All 54 native datasets are written in the native shape. `Culvert Flow` differs by up to 9.9 cfs
on the first fixture. A submergence reduction of culvert flow at small energy differences is not
modelled. Culverts beside gate groups in one inline structure stay
refused: no HEC-RAS result covers them.

### Conveyance above the property tables

A stage above the last row of a cross section's property table needs a rule of its own. On a
table built with encroachment stations (the plan's tables carry `Encroachment_L_R`) the left
overbank, the channel and the right overbank are extended separately: the wetted perimeter of the
last row is held, the area grows linearly with the stage, and each conveyance follows
`K = Kt (A / At)^(5/3)` from the last row's `Kt` and `At`. Every other table keeps the linear
extension of conveyance it had before (`htab::XsTable::set_encroached`).

The rule is fitted to HEC-RAS 7.0.2 results on one reference, UnsteadyEncroachment p03, whose
encroached sections run above their tables. There the linear extension misses L2 at 0.0140 ft, a
power law on the whole section at 0.038 ft, and other exponents at 0.0175 ft or more, while this
form gives 0.0015 ft. Three other forms also pass on p03 (a perimeter that grows with the stage,
0.0021 ft; the two overbanks combined, 0.0094 ft; the overbanks only, 0.0069 ft), so p03 does not
single out the exact form; the separate 5/3 law is the best of the four. Applied to every 1D
plan it broke UnsteadyEncroachment p02 (whole-file L1 with the linear extension, a section 0.23 ft
above its table) and moved the inline culvert fixtures, so it is scoped to encroached tables,
where p02 is L1 again.

With `FAST_UNSTEADY_LOW_TAILWATER_LOOKUP=0`, a river crossing whose accepted state is in the gap of
its preprocessor rating table ends the solve with `structure.bridge_family_gap_state`. The gap is a tailwater below the lowest submerged
curve, where the family has no entry, that is also more than 0.1 ft above the free-flow headwater,
where the free-flow curve is not the control. The initial condition is checked like a step; the
detail names the river, reach and RS, the time step or IC, the tailwater (TW), the free-flow
headwater (HW) and the first submerged curve's TW, and says `result not produced`; a unit test
pins the full text. The check depends on the solution state, so
`capabilities` still reports the plan as supported. Evidence: BaldEagle p01's bridge at RS 23828 is
in this state in 15 of its 150 native rows, where native headwater stays within 0.06 ft of the
tailwater and the free-flow curve gives a headwater 1.0 to 1.1 ft below it; the engine followed
the free-flow curve and was 1.12 ft low. The only L1 crossing with rows below its lowest curve is
Rio Grande de Manati RS 9.1, where the free-flow headwater matches native (Linux census run).
Over every accepted step and the initial condition of the 13 L1 bridge plans (Linux margin run, a
measurement build that logs the same state the rule reads), the states of that crossing with a
tailwater below the lowest curve keep the free-flow headwater at least 4.08 ft above the
tailwater, so the 0.1 ft tolerance has 4.18 ft of room, and no state in the 13 plans reaches it.
BaldEagle p01 sits at +1.05 ft at its initial condition. The Rust check over the L1 crossing plans
is recorded in the 1D legacy receipt.

The initial condition at a rated crossing is the largest of the free-flow headwater (kept a
small depth above the first point of that curve), the submerged headwater where the family applies,
and the tailwater. At every rated crossing of the 13 L1 bridge plans this and the previous initial
condition give the same headwater bit for bit, at the recorded row-0 flow and tailwater and from
the engine's own initial condition where the plan computes one. Row 0 of JunctionHydraulics p01
and p02, UnsteadyEncroachment p02, Canal p01 and Diamond p01 follows 1 to 20 warm-up steps, and
four Rio Grande de Manati plans start from a restart file, so those rows do not grade the initial
condition. The 13 plans' solves are bitwise identical at this head and the previous one.

`FAST_UNSTEADY_LOW_TAILWATER_LOOKUP` (environment variable, on by default; `0` turns it off) is an
assumption: below the lowest submerged curve the free-flow row applies when the flow reaches that
curve's last flow, and otherwise the two lowest submerged curves are extrapolated down to the
tailwater, and the stop above does not apply. With it, the initial-condition headwater of
BaldEagle p01 RS 23828 in the retained HEC-RAS 7.0.2 result is reproduced bit for bit from
recorded values; that bridge is below its lowest curve in 15 of its 150 native rows. Solved with
it, BaldEagle p01 (bundle and native-run inputs) grades L2 against its stored result. Over the 55
capability units with a rated crossing, solved with it on, with it at `0` and at the previous head,
53 units and the 14 inputs of the 13 L1 bridge plans are bitwise
identical in all three, and only the two BaldEagle p01 inputs differ: they stop with it at `0` and
solve with it on. The solve receipt records it as `low_tailwater_lookup`; a note goes to standard
error only when the variable is set.

`structure.bridge_curve_memory` (`--allow-unqualified-feature`, off by default) is an assumption:
each rated crossing keeps the curve pair it last used and searches from it.
It differs from the default only where the tailwater equals a curve's base tailwater exactly, and
no retained result has such a tie.

In a replay of a mixed 1D/2D dam-break variant of BaldEagleDamBrk (river bridges beside lateral
structures, not admitted by default), one bridge regime change at RS 36737 falls one output minute
before HEC-RAS's (minute 4974 against 4975). The published tailwater of the preceding step differs
from HEC-RAS's by one unit in the last binary32 place, a difference that starts upstream in the
reach state, so no change to the bridge lookup is planned. The event is expected to move with the
correction of that stage state and has not been measured again.

`capabilities` reads the FD 1D model that `solve` reads and reports its refusals, so the two
commands give one verdict on a plan (ContExp p04 reports `geometry.xs_minor_loss` as supported at both; the
ScienceBase Toro Negro and Rio Grande Manati plans whose `.rst` restart header is the legacy
"Version 4.1.0" one report `ic.restart_file` at both; an FV plan with a stage hydrograph on faer needs
`solver.faer_fv_stage` at both).
Critical-boundary time slicing combined with storage areas, pump stations, lateral or inline
structures, operation rules or a computed-start warm-up is predicted at model build from the
boundary ordinates and reported as `bc.critical_flow` at both commands; a plan whose boundaries
never request a slice stays supported. Two divergences remain by construction. A refusal that
depends on the solution state, such as a gate leaving the regime in which its equation is
qualified, is raised during the solve and cannot be predicted from the bundle; the solve then ends
with exit 3, `verdict` `failed` and `output_written` false, and the stop is the one entry of its
`refusals` list. The same holds for `engine.abort`, a stage change beyond the plan's abort
tolerance (`UNET DZMax Abort`): the 12-hour MixedConfluence p02 plan aborts at 475.99445 ft against
100 ft while the 4-hour plan, which differs from it only in the simulation end time, completes, so
no bundle feature predicts it. The slice prediction takes each flow hydrograph's node flow as the
hydrograph value at the previous step end, so a step whose change lies within the solved flow's
departure from that value of the threshold can still be refused in the step loop, under the same
key.

BE17 total inflow shifts −5.43 acre-ft (≈8e-6 of inlet volume, 0.0007% of total boundary inflow)
under the duration fix. 97% of the duration-fix increment falls in steps 2401–2600 on the
rising limb (onset step 2401). The qualified build applies native's 60.0 s time step exactly; the shift follows
FD head sweep/retry decision divergence, which separates both builds from native from step 10. The
specific acceptance test that flips is not identified, because per-sweep values are retained only
for that build's replay.

Direct connections between a river reach end and a 2D area remain outside the qualified routes;
the opt-in upstream-end route in `geometry.direct_1d_2d_interface` above is unqualified.
The DW solver can apply an internally supplied stage to mapped perimeter faces during warmup and
time stepping. A qualified reach-end route still requires the coupled flow exchange.

The first output row of a flow-hydrograph boundary line follows the plan's `1D-2D Number of Warmup
Steps` (count) and the area's `2D Initial Conditions Ramp Up Time (hrs)` (ramp). With count 0 and a
ramp above 0 the row holds 0. With a count above 0, or a ramp of 0, it holds the hydrograph's
first ordinate, unramped. Later rows follow the hydrograph. A line driven by a stage keeps its
computed first-row flow. In a same-mesh area that has taken no step (no warm-up steps), row 0
also reports each face of a flow line at its cell stage, not floored at the face invert, and the
line at its lowest face stage, as BaldEagle p06 holds it; that rests on p06 alone and is an
assumption for another such plan. An area with no connection, no warm-up steps and a zero ramp
does the same (one rain-on-grid reference plan whose inflow line starts dry: the faces of the
line hold their dry cells' stages, below the face inverts, on row 0 only). When a stage line has
already flooded such an area, row 0 still shows the level before it: the starting pool on the flow
lines, and the face inverts with no flow on the normal-depth lines. Other areas keep the floored
stage. After warm-up steps, a line that starts at zero flow reports each face at the cell stage that
the last warm-up step started from, floored at the face invert, as later rows with zero flow do
(one plan, 100 connection warm-up steps, 50 faces). On row 0 the `Time` value is +0.0 for a count above 0 and -0.0 for count
0, and a dry face's zero is +0.0 when the count is 0 (-0.0 otherwise); every later row writes -0.0.
Evidence is ten retained 7.0.2 results. BaldEagle p17 and five Chippewa p02 results (count 0,
ramp above 0) hold 0 on the flow line; Chippewa's stage-driven Downstream line holds 18057.734
cfs. BaldEagle N1 (p03), p05 and p18 (count above 0) hold the first ordinate: 1000 cfs on N1 and
p18, 499.99997 cfs on p05 as a float32 sum over the line's faces. BaldEagle p06 (count 0, ramp 0)
holds 1000 cfs with +0.0 on its dry faces. The engine reproduces row 0 bitwise on N1 and p18 for
every boundary-line dataset, and N1's `Time` now matches native. A scratch copy of N1 with count 0
and ramp 0, a plan no native ran, writes 1000 cfs and +0.0 on its dry faces on row 0, and with
count 0 and a 1 h ramp it still writes 0. p05 and p17 are refused, so only their inputs are
checked, in unit tests.

A 2D area without a connection (storage pool, mesh link, same-mesh connection or bridge trial),
with a count of 0 and a ramp of 0, follows the rule by default: HEC-RAS 7.0.2 runs of the 12,926-cell
m012k benchmark area, diffusion wave and SWE-ELM, hold each inflow line's unramped first ordinate on
row 0 (74.98 and 116.77 cfs) with +0.0 on the dry faces, and the engine now writes both bitwise
(before, it wrote 0 there). With a count above 0 the area takes the warm-up steps and follows the rule
too. No retained result covers an area that skips those steps, beside a 1D reach. By default
that area keeps 0 on row 0, and row 0's `Time` of a plan without any connection stays -0.0.
`--experimental-first-row-rule` applies the rule there too, as an assumption; the run lists
`output.first_row_rule_unverified` among its unqualified features. A plan that starts from a
restart file is not covered either, and is refused before the run. No default-admitted 2D unit of
the 863-unit set has a flow line in the uncovered cases. Its 120 2D units are five plan families
(Chippewa p02, Muncie p03 and p04, BaldEagle p18 and p19, the last in diffusion-wave and SWE-ELM
forms), and one solve of each family before and after this rule differs in no dataset except the
wall-clock line of the compute messages. With the switch off, the sign of row 0 `Time` changes only
for a plan whose connections are all same-mesh ones and whose count is above 0 (before, -0.0), such
as the N1 plan, which is not default-admitted. When the count is 0 and the ramp is 0, the first-row
flow is split over the line's faces by the stage search the later rows use; a line with no stage
for that flow stops the run. The retained p06 face split has not been compared with an engine
result, so the line total is graded and the per-face split is not. The SWE-ELM boundary writer
keeps its own first-row handling.

Two cases apply the rule by default and are static-confirmed, no HEC-RAS result yet: the flow line
on row 0 of a storage-pool plan (it writes the first ordinate when the count is above 0 or the ramp
is 0, and wrote 0 before), and a two-mesh plan with 0 warm-up steps and a ramp above 0 (it writes 0,
and wrote the face flows before).

A collapsed cell, whose face ring doubles back over the same two points and encloses no area, lies at
the mean of its face points for the gradient distances. On a 300,219-cell rain plan (HEC-RAS 7.0.2)
the face velocity beside each of the three such cells gives that position. The stored center, used
before, put them 100 to 141 ft further away, and cut the velocity by up to 35%. The error then
spread downstream. On a perimeter face such a cell keeps its stored center, because the ghost cell
sits at the same point (an assumption).

On a same-mesh plan with a connection whose printed crest lies below both cells of a face, the
engine no longer raises the crest to the cell minimum (see `docs/same-mesh-connections.md`). The
headwater and tailwater stages at the connection now match the native result to 0.01 ft on the
connection's segments. The native file reports a flow on faces whose two cells stay dry: the face
conductance at the bed-limited stage times the difference of the two cell minimums. The engine now
reports discharges from the floored stages by default and matches that flow to 0.2% on the
largest such face; the worst connection flow relative to its peak is 0.16, from 1.0. With the
native solve limit (on by default for ungated same-mesh plans) the six-hour maximum cell WSE
difference is 4.927 ft, from 6.318. That is at the plan's 3-minute step, where HEC-RAS stops at its iteration
limit on 97 of the 100 steps after the first hour; at 10 s it is 0.00998 ft over the first three hours
([time-step study](same-mesh-connections.md#rain-with-connections-without-gates)).

Before any rain falls, the native result of that plan records no solve, no wet cell and a zero
face velocity for the first 30 minutes. The engine now skips the solve of a diffusion-wave step
that starts with every cell at its minimum, with no cell source and no face term that brings water
into a cell (`FAST_UNSTEADY_DW_SKIP_DRY_STEP`, on by default). Before, it moved water into a cell
next to the connection through two dry neighbors whose faces carry a large conductance at their
bed-limited stage (0.149 ft after ten 3-minute steps, 0.064 ft still at one hour). At the 3-minute
output interval the first 16 rows now match the native water surface to 0.008 ft, the native row-0
display of a few cells below their minimum. The worst connection flow error over the six hours
falls from 0.162 to 0.040 of the connection's peak (0.0134 on the connection beside that cell, from
0.162). The VRAM-resident backend applies the same rule on the device (kernel dw_dry_check_kernel, plugin switch fu_gpu_dw_set_dry_step_skip, on by default through FAST_UNSTEADY_DW_SKIP_DRY_STEP): a dry, unfed step is left unsolved there too, its discharge the prescribed flows and zero elsewhere; a plugin without the switch reports the dry-step mode unsupported and solves the step.
u_gpu_dw_set_dry_step_skip, on by default through FAST_UNSTEADY_DW_SKIP_DRY_STEP): a dry, unfed step is left unsolved there too, its discharge the prescribed flows and zero elsewhere; a plugin without the switch reports dry_step_skip=unsupported and solves the step.

The normal-depth outflow lines do not lose a rule. Their outlet cells empty and refill on
alternate 3-minute steps in both results (0 and about 3 ft deep, 0 and over 1,000 cfs), because
the explicit outflow taken at the step-start stage drains more than such a cell holds. The two
results follow the same cycle to 0.01 cfs for 4.5 hours, after which differences from elsewhere in
the mesh shift its phase, and each sampled row then compares opposite halves of the cycle (0.77
of the line's peak on one row). Over the six hours the volume through each of the four lines
agrees to 0.4% or better. The differences elsewhere start at about 0.85 h in shallow cells that
also alternate wet and dry, on steps that both solvers end at the 20-solve limit with the same
iteration counts. Smoothing either cycle would move the engine away from the native result.

On a Courant-stepped rain plan with 980,635 cells, one cell with a 49 ft2 storage slope over its
first 4.69 ft alternates by up to 3.2 ft on successive 15-s steps from about 1.6 h on. Its outlet
conductance, evaluated at the step-start stage, changes between 1.74 and 0.009 ft2/s from one
step to the next. The native result shows the same cycle: the engine's stage at 2 h, taken in the
middle of it, equals the native stage to the stored precision (3037.6277 ft). After 2 h the cycle
amplifies differences below 0.05 ft elsewhere in the mesh, and the 3-h sample lands on another
phase (3.49 ft off with oneMKL, between -0.26 and 1.87 on the GPU backends; with faer 3.00 in the
earlier ordering and 0.62 in the current `nd2` ordering). Over the 3-h window only 20 to 23 of the
cells are ever more than 0.01 ft off — **99.998% of cells stay within 0.01 ft** with 0.0% volume
error on both CPU and GPU. These isolated cycling sliver cells are unphysical native limit-cycle
artifacts that will not match bit-for-bit across solver orderings and are not behavior the engine
seeks to mimic; strict L2 stays unchanged while `harness/compare.py` reports both bulk cell
agreement and the isolated outlier count side by side.

## Solvers and platforms

- [GPU SWE section readback](gpu-swe-vram.md#compact-section-readback-in-060) reaches strict L2
  on both MIDG02 windows. GPU SWE remains opt-in and unqualified.

- Standalone CPU SWE-ELM defaults to [certified Jacobi-PCG](cpu-swe-jacobi.md), with L2
  restricted to covered platform features. Explicit `mkl` and `faer` select direct solves.
- The experimental Fenchel stop can alter stages. It requires both
  `FAST_UNSTEADY_2D_FENCHEL_GATE=1` and `--allow-unqualified-feature solver.fenchel_gate`
  on host diffusion wave. The receipt and result record the unqualified feature.
- SI plans require full output. See [profile restrictions](output-and-ensembles.md) for
  lossy outputs, external links and recovery of a staged result.

See [Solver coverage](solver-coverage.md) for the full plan and solver matrix.

- **FV downstream stage on faer** requires the explicit key `solver.faer_fv_stage`
  even when faer is the only direct solver built. This standalone route uses scalar math and
  a different residual reduction order. The synthetic comparison with oneMKL covers four wet
  steps. No native grade carries over. Use linked oneMKL for the reference path.
- **faer** (`--solver faer`) is not bitwise against HEC-RAS on SWE-ELM and some 1D finite-volume
  plans. It misses L2 on SWE-ELM Chippewa p02 and on the 1D finite-volume river-crossing plan 3R p01
  (0.0111 ft WSE; 6.7% relative discharge). The river-crossing plans JH p01 and JH p02 meet L2 under
  faer (0.0018 ft WSE; 0.017% relative discharge). faer has no qualified row on the river-crossing
  route, so the CLI reports those runs as `unqualified`. Use `--solver mkl` for exact
  comparisons (the default everywhere but on the standalone 2D diffusion wave, where faer is);
  with oneMKL all three river-crossing plans are L1.
- **faer path refactorization is on by default** (`FAST_UNSTEADY_FAER_PATH_REFACTOR`; `0` turns
  it off). On a repeated Newton solve of the same step, faer refactors only the supernodes that
  hold a changed entry and their elimination-tree ancestors, for supernodal factors from 16,000
  rows. The factor is bitwise that of a full factorization, so results do not change: Chippewa_2D,
  a 6 h window of the 292k-cell plan and a 3 h window of the 980k-cell plan are bitwise with it
  on and off. Path-Woodbury solves (`FAST_UNSTEADY_FAER_WOODBURY`) stay off by default: they are
  not bitwise on long windows.
- **A faer diffusion-wave result differs in its last bits with 4 threads or more.** From 16,000 rows
  a run with 4 or more faer threads (from 40,000 rows, 2 or more) factors in dense blocks on those
  threads, over a nested dissection order. Results are the same at any of these thread counts and
  stay L2, but are not bitwise those of a run on one thread. `FAST_UNSTEADY_FAER_MESH_PARALLEL=0`
  turns the rule off, and `engine_report.faer.mesh_parallel` records it.
- **The faer ordering is part of the result's last bits.** From 20,000 rows faer factors in a nested
  dissection order (`nd2`) that replaced an earlier one, so a faer result is not bitwise that of an
  older build. `FAST_UNSTEADY_FAER_ORDERING=nd1` restores the earlier order. The order does not
  depend on the thread count, and smaller systems and oneMKL are unaffected.
- **1D finite-volume JH p04** is L2, not L1, with oneMKL and faer. Every hydraulic dataset is bitwise.
  One value of the diagnostic `1D Iteration Error` dataset differs from native by one float32 ULP.
- **Linux x86_64.** The 2D-only diffusion wave is qualified at L2 with `--solver mkl` and with
  `--solver faer` against the HEC-RAS 7.0.2 Linux solver, for plans that use only the features of
  the graded rows ([Linux qualification](linux-qualification.md)). Outside that DW scope and the certified PCG rows, Linux solves report
  `unqualified`: rain on grid, plans with reference lines, SI Units plans, SWE-ELM, the 1D and
  coupled routes, and the AMG and GPU solvers.
  Those builds stay experimental. The 1D finite-difference engine with pure-Rust math is bitwise
  equal to the Windows result on four plans.
- **HEC-RAS Intel math library** (`FAST_UNSTEADY_INTEL_LIBM`) is Windows-only and uses the file from
  the user's own HEC-RAS 7.0.2 installation. Without it, 1D and 2D results can differ from native;
  `--require-intel-libm` refuses such runs ([libm](libm.md)).
- SWE-ELM runs one worker thread by default. `--threads N` is opt-in; on the qualified SWE-ELM plans
  every thread count above 1 was slower
  ([benchmark](benchmarks/2026-12-04-thread-scaling.md)). From 50,000 cells `--threads N` also gives
  `--solver mkl` N oneMKL threads on SWE; no plan of that size is qualified against HEC-RAS.
- **Diffusion wave: an accepted step can leave a cell outside the plan's balance tolerance.** A run
  warns only when the balance of the whole run is off by 0.1 % or more. HEC-RAS 7.0.2 does the same
  ([ND-4](native-defects.md#nd-4-water-made-by-draining-cells)), and `--correct-drying-cell-mass` closes the
  balance of every step. By default the solver tests the balance of wet cells only, a rule taken from
  HEC-RAS; the opt-in strict volume switch also tests dry cells. A cell that drains completely within
  a step can end below its bed, and raising it back to the bed adds water. The balance of a cell that
  stays wet can also change after the last test, with or without that switch.
  - Across four public plans, 2 of 71,157 audited area steps ended with a cell outside the plan's
    balance tolerance. On p03 a cell drained and its balance was off by 58 ft³. On p18 a cell stayed
    wet and was off by 324 ft³ after the last correction. The solver accepted that correction without
    checking the new balance again.
  - The audit covered the whole events of BaldEagle p03, p06, p18 and p19 (single-rate, faer, one
    thread). An area step is one step of one 2D area. The volume error reported for each whole run is
    within 0.01 acre-ft of the one HEC-RAS 7.0.2 reports. That compares totals of whole runs and says
    nothing about a single cell or step.
- **A 2D flow line that asks for more water than its cells hold** misses L2 on flow. On three derived
  Chippewa_2D plans under rain one face is 0.4 to 4.9 % off, with water surfaces within 0.0084 ft
  ([figures](2d-rain-adaptive.md#flow-lines-that-withdraw-water-under-rain)). The run gives no warning.
- **BaldEagle with rain, Courant steps and a weir-equation dam** misses L2 on one tail-water value of a
  levee that carries no flow (3.4 ft), with `--follow-ras-exactly`; every cell is within 0.0074 ft. By
  default the engine takes 1,195 unconverged steps again and differs by up to 4.14 ft
  ([figures](same-mesh-connections.md#courant-steps-without-gates)).
- **Multirate stepping was withdrawn.** This opt-in mode (`solver.multirate_screening`) could return
  wrong results without a message. If the options, the environment or a `solve-dag` node still ask
  for it, `capabilities`, `solve`, `time`, `solve-ensemble`, `solve-dag` and `advise` end with exit
  code 3, before a plan is opened or a file is written. `inspect` and `strip-results` run no solver
  and ignore the old variables. Run the plan unchanged: the default solver keeps the plan's own time
  step. Rerun results made with the mode; such a file names the key in the attribute `Fast Unsteady
  Unqualified Features Used` of `Results/Unsteady/Summary`. The code is kept for experiments only,
  on the branch `experimental/multirate-not-for-project-use` of the public repository.
- **AMG solvers (`--solver amg`, `--solver gpu-amg`) are opt-in, experimental and capped at L2.**
  A run with either solver reports an accuracy tier of `unqualified` for now: the earlier L2 entry
  for `gpu-amg` on the diffusion wave came from a build that was never distributed, and it returns
  only with the release grade of the exact shipped plugin file.
  CPU AMG runs on standalone and FD lateral diffusion wave. Standalone SWE-ELM requires
  the explicit key `solver.amg_swe_elm`. Earlier comparisons missed L2
  (0.371 ft stage error in one case and a failure at 1e-6 in another). The key admits
  neither SWE-LIA nor coupled SWE. All AMG solvers refuse pure 1D
  (`solver.amg_route_unqualified`). Hybrid `gpu-amg` also handles direct and FV lateral
  diffusion wave and, with `solver.gpu_swe`, standalone SWE-ELM, SWE-LIA and coupled
  SWE-ELM. The other plan keys still apply. `gpu-amg` needs a build with the
  `gpu-amg` feature and the CUDA plugin at run time; a GPU failure ends the run and nothing falls
  back. The tolerance the CPU AMG solver stops at is 1e-10 and the GPU hybrid's is 1e-9, and
  **the GPU solver accepts a solve when its squared residual is within 1.05 times the squared
  tolerance**: a residual up to 1.0247 times the tolerance (about 1.025e-9) is accepted. The report
  prints the factor (`gpu_amg.acceptance_factor_squared`) and the effective tolerance. A setting
  in `FAST_UNSTEADY_AMG_*` or `FAST_UNSTEADY_GPU_AMG_*` that cannot be used is refused
  (`solver.setting_invalid`), never replaced by a default. `engine_report.solver` names the solver
  that ran: a `gpu-amg` run in which the GPU solved no system is a CPU AMG result and reports
  `amg`, whatever the device name is.
- **GPU ensembles gain little once the card is busy.** Storms of one `solve-ensemble` run share
  static device arrays and one host copy of the plan, not kernel launches. On a GTX 1660 Ti, four
  storms at once on a 980k-cell mesh give 21.5 storms per hour against 19.2 for one, and need
  7.3 GB of host memory. Spreading storms over several cards (`--gpu-devices`) is tested with
  simulated devices and on one card only; no run on several cards has been made
  ([gpu-dw-vram.md](gpu-dw-vram.md)).
- **`solve-dag` links 2D plans in one direction only.** Models that feed each other
  are refused (`dag.cycle_unsupported`), as are 1D and coupled plans as nodes, reference
  lines on `--solver gpu-amg-vram`, and upstream runs that do not cover the downstream window.
  The flow multiplier and minimum flow of the downstream plan's own DSS link are not read. A
  linked run is bitwise the same plans run one by one through files with this engine; it has not
  been compared with HEC-RAS runs linked through DSS
  ([linked watersheds](linked-watersheds-dag.md)).
- **The GPU hybrid is not faster than oneMKL in general.** On the tested card (a GTX 1660 Ti, one
  core of oneMKL, one thread per solve) the shipped default is 5 % to 19 % faster than oneMKL on
  three 5,391-cell Muncie plans, and slower on both Bald Eagle plans: there every system is under
  `min_n` (4,096 unknowns), so the default sends both plans to the CPU AMG solver (2.5 and 3.2
  times the oneMKL time), and forcing the GPU still leaves them 1.10 and 1.41 times slower. For
  plans like these two, oneMKL, the default solver of that release, is the faster choice. CPU AMG is slower than
  oneMKL on all five plans (1.38 to 3.19 times). `min_n` is not changed in this release. No Windows machine, other card, multi-core oneMKL
  run or plan above 5,391 cells has been timed (clean node-exclusive run, three
  repeats, redone on the merging head before release).
- **GPU solver: the VRAM-resident diffusion-wave path is experimental and unqualified.**
  `--solver gpu-amg-vram` with `--allow-unqualified-feature solver.gpu_dw_vram` steps a
  standalone single-area diffusion-wave plan on the device ([gpu-dw-vram.md](gpu-dw-vram.md)):
  fixed or Courant stepping; gridded rain with any loss layer (uniform rain without a loss or with
  a curve-number loss on the device, every other rain and loss form computed on the host and
  uploaded as per-cell sources each step, Deficit-Constant included); same-mesh
  connections on a fixed step or the Courant clock, with their breaches, gates, culverts and weir
  equations and with additional outputs (on the Courant clock checked on a CPU emulation of the engine
  only: no run on a card has been graded); several areas, storage pools and two-mesh links with their
  breaches, internal flow lines, evapotranspiration, mode-32 bridges, additional and reference
  outputs, each area stepped on the device inside the host driver
  ([GPU feature parity](gpu-feature-parity.md)); a prior water-surface start; restart starts and
  restart output. It refuses, naming the form
  (`solver.vram_resident_unavailable`, exit 3; `capabilities` reports a refusal of the plan form when the opt-in
  is given): a same-mesh connection beside any form of the host driver; rain
  applied after the boundary terms; local-grid structure seeds; and
  the strict volume switch. Several areas with rain, or on the Courant clock, are admitted but
  no such plan has been graded. `Percent Active Cells` is always 100 on this path, except on a fixed step in one
  area and on a Courant plan with a same-mesh connection. The summary record `Cell Maximum Water Surface Error`
  is written as zeros on this path; its values stay within the plan's stage tolerance on the CPU. A request for
  the path without the opt-in, or through the `FAST_UNSTEADY_GPU_DW_VRAM` switch beside
  `--solver amg` or `--solver gpu-amg`, is refused before the model is read and never run on
  another path. The default solver and `mkl`/`faer` do not read the switch.
- **VRAM-resident linear-solve stop: the default estimate is not a bound.** By default a solve may
  end once `max |r_i| / max(surf_i, 0.1 |Omega_i|)` is small ([gpu-dw-vram.md](gpu-dw-vram.md)). At
  a sliver or dry cell coupled to a wet one, the true stage error of the linear solve can be many
  times larger than that estimate. The step's volume-balance test still has to pass, and the
  graded plans stay within the parity tolerances. `FAST_UNSTEADY_GPU_AMG_CERT_STRICT=1` replaces the
  estimate with the Schur-Collatz bound and is slower; `FAST_UNSTEADY_GPU_DW_CERT_TOL=0` removes
  this stop and leaves only the residual norm.
- **Schur-Collatz stop (opt-in): limits of the bound.** The bound is proved for the exact matrix;
  its FP64 evaluation keeps a margin of a few ulps of the diagonal per row and a 1e-12 relative slack,
  which covers the rounding of the row sums and transfer terms but is not a machine-checked
  floating-point bound. A row without margin whose residual is exactly 0 is accepted, and on a
  made-up 3-cell system the stop then certifies 1e-7 ft where the error is 1.8e9 ft; none of 216
  real systems had such a row. `FAST_UNSTEADY_GPU_DW_CERT_MODE=enclosure` refuses that system
  ([gpu-dw-vram.md](gpu-dw-vram.md)). It gives no bound (the solve stops on its residual norm alone) when two
  dry rows without margin touch, when a row without margin outside the sliver set carries a
  residual, or when an off-diagonal is positive. Only one ring of slivers is eliminated, so a
  cluster of slivers can make the bound loose. The bitwise invariance of results under
  `FAST_UNSTEADY_GPU_AMG_MAX_ITERS` holds only for solves that end at least one 8-iteration Krylov
  check below the smaller cap; a solve that reaches a cap ends differently under different caps.
- **GPU solver: the VRAM-resident SWE-ELM / SWE-LIA path is experimental, unqualified and
  opt-in.**
  - **How to run it.** `--solver gpu-amg-vram` with `--allow-unqualified-feature solver.gpu_swe`
    (or `FAST_UNSTEADY_GPU_SWE=1`) steps a single-area SWE plan on the device
    ([gpu-swe-vram.md](gpu-swe-vram.md)). Fixed or Courant stepping, uniform or gridded rain, and
    host-evaluated storage-area flows are supported subject to the plan's own gates.
  - **Limits.** The resident driver refuses the 6.6 SWE rules and two-mesh links.
    Coriolis, uniform wind, bridge drag and extra outputs depend on plugin extensions.
    A same-mesh breach needs `fu_gpu_swe_set_cut_faces` to upload the changed crest tables
    before the step reads them. A plugin without that export refuses a changing crest.
  - **Parity.** Against HEC-RAS 7.0.2 (harness/compare.py, GTX 1660 Ti, Linux), the device run is
    at L2 wherever the host oneMKL run is:
    - all six SWE-LIA fixtures of the equation-set work (max WSE 0 to 0.00518799 ft);
    - three Chippewa SWE-ELM Courant fixtures (0.000427246 ft);
    - BaldEagle p19 with its breach disabled (0.0065918 ft, 2.98e-7 relative flow, 0 wet/dry
      disagreements, 79/136 datasets bitwise).
  - **Known miss.** The Chippewa fixed-step dry-start fixture misses L2 on the device
    (0.0101929 ft, 1.30e-3 relative flow, 1 wet/dry cell-time) exactly as it does on the host.
  - **Speed against the 8-core oneMKL run.**
    - 0.34x to 0.37x on the 433-cell Chippewa plans;
    - 1.08x on BaldEagle p19 (4,026 cells);
    - 5.97x on a 252k-cell SWE-ELM plan with rain. That plan has no native run, and its device
      result differs from the CPU by up to 0.0206 ft.
  - **Not the default.** Nothing selects the path by default: the fixed-step dry-start miss and
    the ungraded large-mesh difference keep it behind the opt-in.

## Reporting a gap

Open an issue with the output of `fast-unsteady capabilities` for the plan and, if the model is
public, where to obtain it. Do not attach confidential model data.


### Fixed-step SWE-ELM qualification notes

The CPU and opt-in GPU pressure assemblies support theta from 0.5 to 1 for standalone fixed-step and Courant SWE-ELM
without structures. For non-unit theta they include the prior stage gradient in the momentum
forcing, the explicit prior velocity in continuity, and two implicit weights in the pressure
matrix. The GPU still requires `solver.gpu_swe`. See the
[GPU comparisons](gpu-swe-vram.md#theta-below-one) for the fixed-step windows.

The Kalamazoo p52 start at 2,000 cfs and 627.8 ft is unstable in HEC-RAS 7.0.2
at theta 0.6 with 2 s steps. Even the completed first minute fails strict L2.
A lower-stage run with a gradual inflow tests the same mesh under different
forcing. It does not qualify the original boundary conditions.

Against HEC-RAS 7.0.2 at theta 0.6 with 2 s steps:

- **138k-cell plan with an area rain record, ten minutes: L2.** No cell is more than 0.0006 ft
  away, the largest flow difference is 1.3e-4 of the peak and the volume gap 4e-6 %.
- **1.1M-cell coastal plan with gridded rain and Courant stepping, ten minutes: not L2, and
  HEC-RAS does not reproduce itself within L2 there.** Two native reruns, one of the
  same hydraulics with another output interval in the plan and one with the rain two parts in a
  million higher, differ from the first by up to 0.33 ft at five minutes and 7.4 ft at ten. Their
  step sequences part near 511 s.

  | Compared | Cells over 0.01 ft at 5 min (largest) | Cells over 0.01 ft at 10 min (largest) |
  |---|---|---|
  | HEC-RAS and HEC-RAS | 5 and 5 (0.14 and 0.33 ft) | 740 and 684 (7.4 and 4.8 ft) |
  | Engine and HEC-RAS | 5 and 7 (0.30 and 0.36 ft) | 1,384 and 1,227 (5.1 and 7.6 ft) |

  At five minutes the engine is as far from HEC-RAS as HEC-RAS is from itself. At ten minutes it is
  farther in nearly twice as many of the 1,133,288 cells, 706 of them among the 740 HEC-RAS does not
  reproduce; its steps part from native's at 436 s. The cause is the instability described under the
  native rules. A plan that must be reproducible needs theta 1 or shorter steps.

Do not take a theta below one as qualified on a new plan without a native run of that plan, and
compare two native runs first.

A single area-wide `Precipitation Hydrographs` record uses the existing
`--allow-unqualified-feature bc.2d_precipitation_hydrograph` switch. Add
`--allow-unqualified-feature bc.2d_normal_depth.swe_elm` when the area also has normal-depth
outlets. These switches preserve the existing dataset, units, warmup and geometry checks.

With a nonzero `1D-2D Number of Warmup Steps`, HEC-RAS 7.0.2 takes those steps on such a plan
although it has no connection, and rain falls in them at the first period's rate. The engine does
the same, on fixed and Courant steps, with or without a loss layer: that depth joins the cumulative precipitation and the
starting volume ([rules and figures](#warm-up-steps-short-steps-and-windows-of-part-intervals)). A
138k-cell plan with 100 such steps is L2 over ten minutes. Changing that plan's rain by two parts in a million moves
HEC-RAS itself by 0.0043 ft.

Fixed-step CPU SWE-ELM rain plans with normal-depth outlets and reference lines, without
structures, request reference sampling for both the base and DSS hydrograph blocks.
The CLI records the additional output as `output.2d_reference`.
