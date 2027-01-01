# HEC-RAS 2025 explicit scheme (Mode 2b)

`--physics ras2025-explicit` solves a prepared HEC-RAS 2025 file with the explicit shallow-water
scheme of that program, local time stepping included. It is graded against HEC-RAS 2025
`0.1.0.5048-dev`, a development release. It says nothing about HEC-RAS 6.x or 7.0.2, it is off
unless asked for, and its results are not for regulatory use.

```text
fast-unsteady solve "<plan>.r2r.h5" --physics ras2025-explicit \
    --allow-unqualified-feature physics.ras2025_explicit --out <new file>.h5 [--threads N]
```

The input can be the ready-to-run file that HEC-RAS 2025 prepares or a result file containing
the same input groups. The solver reads the input and writes a new file. Choose the CPU with
`--threads N` (default 1) or CUDA with `--solver gpu`. The CPU uses the same summation order
at every thread count.

## Output and flow areas

For one 2D flow area, `Results/Unsteady/FastUnsteady/Mode2` contains `Time`, `Cell Depth`,
`Water Surface`, `Face Velocity` and `Face Flow`, with one row per output time. An area with
culverts also has `Culvert Names`, `Culvert Flow`, `Culvert Velocity` and `Culvert Outside Depth`.
Rain adds `Rain` and `Rain Not Taken` to the volume ledger, in cubic feet.

For several independent areas, the same group holds shared times, provenance and the total
ledger. Each area has its own datasets and ledger under `Mode2/<area>`. Boundary lines must
belong to one area. Both ends of each culvert must lie in cells of the same area. Each area
uses its own clock, local time steps, refinements and retries. The solver releases one area's
device memory before allocating the next. Rain is sampled at each area's own cell locations.

HEC-RAS 2025 `0.1.0.5048-dev` accepts only one mesh. Comparisons with that version use
one single-area reference run for each area.

## The scheme

Cells hold a volume, faces a normal velocity `u`. `V(z)` and `A(z)` come from the stored tables,
linear between rows. Above the last row a cell grows by its plan area and a face by its straight
length. A migrated flat cell can have one table row. Its plan area applies from that row up.
For friction a face uses `X = max(A/P, 0.01 ft) / n^1.5`, taken at the rows and linear
between them.

1. **Face stage.** The stage of the cell the flow comes from, by the sign of `u`. With `u = 0`, the
   higher stage of the two cells.
2. **Cell velocity.** A weighted least-squares fit to the face velocities of the cell. A face
   weighs its area, or a thousandth of the cell's plan area if that is more.
3. **Advection.** The inflow of momentum of both cells, upwind, weighted by the distances from the
   face to the two centres and divided by the depth between them (at least 0.01 m).
4. **Velocity step.** With `C0` and `C1` the inflow and the momentum inflow per unit of water at
   the face, `V` the speed at the face, `d` the distance of the centres along the normal, and
   `θ` the plan's advection implicit factor:

   ```text
   u' = (u - dt g Δη/d + dt (C1 - (1-θ) C0 u)) / (1 + dt K |V| / X^(4/3) + dt θ C0)
   ```

   A new velocity that points out of a cell without water is zero.
5. **Volume step.** The volume changes by the sum of `A u` over the faces.

With `Use FBF` on, a step is half a volume step, a velocity step and half a volume step. Else it is
a volume step and then a velocity step.

**Step length.** A cell allows the shorter of its wave limit `sqrt(2 S / Σ g A/d)` and its outflow
limit `V / Σ Q_out`, times the plan's safety factor. A global step is at most what the most limited
cell allows on the finest level times `2^(levels-1)`, and at most 1.05 times the last one. When
eight steps or fewer are left in a base step, they are made equal. All times are whole ticks of
100 ns, so rows fall exactly on the output times. A run fails when its stable step is under ten ticks
(1 µs). What is left of a base step may be shorter than that: 11 ticks at a stable step of 10 are
taken as 5 and 6.

**Least outflow step.** With `Use Min Advective Time Step` on, the outflow limit of a cell that is
wet over at most the plan's maximum wet ratio is raised to the plan's minimum step, or to the
shortest wave limit of any cell if that is less. The new velocities that empty such a cell are cut
by the factor its limit was raised by.

**Levels.** A cell steps at the coarsest level its own limit allows. A face takes the finer level
of its two cells, and a cell the finest level of its faces, so both sides of a face see the same
flow and volume is kept to rounding. A dry cell beside a wet one takes its level from its wave
limit; other dry cells sit at the coarsest level. With `Use FBF` on, velocities are fitted in a
cell as often as its fastest neighbour steps. Advection takes the latest fit. Friction takes the fit
from the middle of each cell's own step; a face that has carried nothing yet in a global step,
beside a cell of a finer level, takes the velocities before that step, and none from a cell that was dry
then. Only wet cells and three rings of cells around them are computed; this does not change any bit of
a result. A plan with rain computes every cell.

**Steps taken again.** When a cell gives away more water than it holds, the global step stops there
and is taken again with that cell one level finer, at most three times. Then, or when a stage has
moved more than 0.25 m by the end of the step, or when a volume, stage, velocity or flow is no longer
a finite number, the step is refused and taken again at half its length. The report counts both, as `refined_steps` and `refused_steps`. A step taken with finer
levels lets in the flow of the step before it at the boundary lines, as in HEC-RAS 2025.

**Turbulent mixing.** With `Use Diffusion` on, a cell also takes in the momentum
`Σ ν A/d (V_other - V)` over its inner faces. It joins the momentum inflow of step 3, without adding to
`C0`, and works the same with `Use Advection` off. The perimeter exchanges nothing. The viscosity of a
face is

```text
ν = ν0 + (DL cos² + DT sin²) u* R + Cs Ā S̄
```

with the plan's base eddy viscosity `ν0`, its longitudinal, transverse and Smagorinsky coefficients
`DL`, `DT` and `Cs`, the angle between the velocity and the face's normal, the shear velocity `u*` and
hydraulic radius `R` at the face, and `Ā` and `S̄` the plan area and strain rate
`sqrt(2 ux² + 2 vy² + (uy + vx)²)` of its two cells, weighted by their distances. The strain rate sums the
face velocities round a cell; a wall adds no shear. The velocities along the faces, the strain rates
and the viscosities are renewed when the level of a cell beside them is due. A shut face keeps its last
viscosity.

The mixing limits the global step, not the levels, to `2 max(V, 0.01 m · S) / Σ ν A/d` with the
viscosities of the step before. A cell that asks for less than the least outflow step has its mixing cut
in proportion instead.

**One global step.** `GlobalStepping` is not the same as one level. With `Use FBF` on, each step starts
from the flows and areas the inner faces had in the middle of the last one, and a normal-depth line from
the stages there. The cell velocities are fitted to the areas of the last flows. A step taken again
starts from the same flows, not from new ones.

**Boundaries.**

- *Flow*: the faces of a line share its flow by their conveyance at one stage. That stage is the
  highest of the line's wet cells, and at least the stage that carries the flow at a slope of 0.01.
  Both come from a table of stages made at the start, so a face just above the stage may still
  give its cell a little water. Below the first full row of that table the shares add up to less
  than one, and the rest of the flow does not enter, as in HEC-RAS 2025. The report gives that
  volume as `inflow_not_entered_ft3`. It matters only for a trickle onto a dry line.
- *Flow on a line inside the area*: goes to the cells under the line by length.
  A migrated boundary can weave across the mesh edge even when both ends are inside.
  If an intermediate vertex is outside, the solver treats the line as a perimeter boundary
  only when its ends project to distinct faces, the nearest faces follow the shorter arc
  in order, and each vertex is within one local face length of its nearest face.
  It rejects other such crossings. Check this inferred placement against the source geometry.
- *Normal depth*: Manning's equation at the plan's slope with the stage of the cell. Area, perimeter
  and roughness are each linear between the table rows. With `Use FBF` on, or with one level, the flow
  holds through a global step. With `Use FBF` off and several levels it is found again at the start of
  each of the face's own steps.
- *Stage* (a stage hydrograph or a constant, on the edge of the area): see below.

**Stage lines.** The line holds the water outside its faces at a stage `Z`. Water goes either way over
it, by the scheme's own velocity step. Each face keeps a velocity, as an inner face does. Four things
differ from an inner face:

- The face stage is the mean of the cell's stage and `Z`, whichever way the water goes. When that mean is
  not over the lowest point of the face, nothing crosses.
- The slope is `(Z - η) / d`, with `d` the distance from the centre of the cell to the face.
- Friction takes the speed along the face from the one cell. A face that has carried nothing yet in a
  global step, beside a cell of a finer level, takes its own speed alone.
- Nothing is advected into the velocity of the face. What enters carries the velocity of the face into
  the cell.

`Z` is read from the series at the start of each global step and holds through it, linear between the
times of the series. It first acts at the velocity step: volumes moved before that still go with the flow
the last global step ended with. A stage line has no part in the wave limit of its cells. What leaves over
it counts in their outflow limit.

A dry cell under a line floods when `Z` rises over its faces, and a cell without water gives none. Several
stage lines can be used together, and with flow and normal-depth lines.

**Start.** In an area with a prescribed stage, the solver rounds the initial water surface to
single precision before recovering the depth. At rest that last bit can decide which way
the first trickle goes. Other areas keep the file's initial depths.

**Culverts.** See [below](#culverts).

**Warm-up.** From dry with base steps of 1 s. The first flows rise over the first half and then
hold. The stage of a line rises in step with them, from the lowest point of the line's faces to its first
value.

## Culverts

A barrel of `Geometry/Culverts` joins the two cells its ends lie in. Its flow depends on the two stages
and the water's velocity along it, and is a number of its own: what leaves one cell enters the other,
to the bit, and each cell adds its barrels in the order of the file. So volume is kept to rounding, and
a result is the same for any number of threads. A barrel takes no part of the mesh away: water also
runs over it where the faces let it.

**Table.** Loading makes a table for each direction of each barrel: the headwater that 42 flows need
over a row of tailwaters a tenth of the open height apart. It is the greater of

- *inlet control*, the FHWA equations (HDS-5) with the coefficients of the opening's chart and scale:
  form 1 up to `Q/(A √D) = 3.5`, submerged from 4, in proportion between them; and
- *outlet control*, a water surface profile from the depth where the water leaves (the critical depth, or
  the depth whose energy less the exit loss is the tailwater) up the barrel, and the entrance loss.

Between its entries a flow is linear in the headwater. With both ends under water there is a closed form:
the friction and the losses of a full barrel, or inlet control if that carries less. A bottom of its own
Manning n is mixed in by Horton's rule. A blocked depth is taken off the bottom.

**Head.** Each cell adds `v²/2g` for a velocity `v` along the barrel's line, from its first point to its
last. A velocity against the line adds nothing, at either end. The flow runs from the higher energy to
the lower, by the energy where it enters and the stage alone where it leaves. A fall under 0.0001 ft
drives none.

**In time.** A flow along the line moves towards the table's by one part in `1 + dt (∂Q/∂V)`, summed over
both cells; one against the line is the table's. This is done for every barrel at the start of a global
step with `dt` the whole step, and in the middle of each local step with half the finest step the plan has
levels for. What comes out brings its momentum into the cell, along the barrel. A barrel counts in the
outflow limit of its cells and gives both the finer level of the two. When a step is refused the cells go
back and the barrel's flow does not, as in HEC-RAS 2025; when it is taken again with finer levels both do.
The saved flow is the table's at the saved stages.

| | Modelled | Refused by name |
|---|---|---|
| Shape | `Box`, `Circle` | every other one, such as ellipses and arches |
| Opening | chart:scale 1:1, 1:2, 1:3, 2:1, 2:3, 3:1, 3:2, 8:1, 8:2, 8:3 | 2:2 and every other one |
| Line | two points in two different cells | bends; an end in no cell; both ends in one |
| Blocked depth | whole 1024ths of a foot; of a circle up to about 0.48, with a bottom n | other depths |

HEC-RAS 2025 takes an opening it does not know for 1:1 without a word. For some blocked depths that are
not exact in binary, 0.2 of 1 ft among them, it gives up to twice the flow; that is why those are refused.
Bridges, weirs, gates, pumps and anything else under `Geometry` that is not listed stay refused by name,
and so does any other member of `Geometry/Culverts`. The Tulsa example has no others.

No rain falls during warm-up.

## Rain

Rain is read from `Boundary Conditions/Meteorology/Precipitation`, in inches an hour. The rules
below were worked out from what HEC-RAS 2025 `0.1.0.5048-dev` does with made-up inputs.

- *Constant*: `Constant` times `Ratio`, on every cell.
- *Gridded*: the dataset `Imported Raster`, one row for each of its `Times`, in tiles of 256 by 256
  values from the upper left corner. A cell takes the value its stored point falls in; there is no
  interpolation. A row holds from its time to the next one, and the last to the end. Before the first
  there is no rain. −9999 is no rain. `Ratio` does not scale a raster, but 0 turns it off. This layout
  comes from what the solver accepts, and not from a file its interface wrote.
- A cell gets the mean rate over a global step, times its plan area. There is no loss.

**Which cells take the rain.** HEC-RAS 2025 does not rain on every cell in every step. At the start of
a global step it marks the faces that can carry water: those of a cell that has an open face, that a
boundary or a source touches, or that it rained on in the step before. Only cells with a marked face
take the rain, and only marked faces move. So rain that starts on dry ground misses, for one global step,
the cells away from the water. By default this program does the same and gives what was missed as
`rain_not_taken_ft3`. A run that starts wet, or that had rain in the step before, misses none.

**Rain on dry ground from the first step (opt-in).** To go beyond HEC-RAS 2025
`0.1.0.5048-dev`, give both keys explicitly.

```text
fast-unsteady solve input.r2r.h5 --physics ras2025-explicit \
    --allow-unqualified-feature physics.ras2025_explicit \
    --allow-unqualified-feature physics.ras2025_explicit.first_step_dry_rain \
    --out rain.h5
```

Every cell with a positive mean rain rate over the current global step takes that rain
and activates its faces, even if the cell was dry. This applies to constant and gridded
rain in each area, including rain that starts later in the run. Warm-up stays rain-free.
The full volume goes into `rain_ft3` and `rain_not_taken_ft3` is zero. For example, on
a dry 8,000 ft² cell, 54 in/hr for 8 seconds adds 80 ft³ in that step.

The solve receipt lists the extra key in `unqualified_features_used`. The Mode 2 HDF
group records it in `UnqualifiedFeaturesUsed`. The run remains non-regulatory.
The extra key cannot authorize the physics by itself. With `--solver gpu`, an older
CUDA library without this option refuses the request. It still runs the default scheme.

**Overdrawn cells in rain.** A dry cell that takes no part of its own starts two levels over the
coarsest one. Each attempt that overdraws it takes it down one level. At the coarsest level its own faces
are marked, and once it is finer than that, those of its neighbours too. The marks stay until the next
global step. The limit of three further attempts counts only those that made the level of a cell
finer. A step in which a cell on the finest level is overdrawn is refused at once. With `Use FBF` on the
coarsest cells are filled first, and the step stops after the first level with an overdrawn cell. The
outflow limit of a cell counts the rain of the step before against its outflow.

A run without rain takes none of these paths, and its results are the same to the bit as before rain was
added.

### In-solver infiltration

HEC-RAS 2025 `0.1.0.5048-dev` has no infiltration model. Its converter drops loss
layers. By default Mode 2b refuses files that name one. The following **non-regulatory
extension** requires both keys and takes **gross precipitation**. Feeding it previously
computed excess would subtract losses twice.

```sh
fast-unsteady solve "<plan>.r2r.h5" --physics ras2025-explicit \
    --allow-unqualified-feature physics.ras2025_explicit \
    --allow-unqualified-feature physics.ras2025_explicit.infiltration \
    --out <new-file>.h5
```

Supply a US Customary prepared 2025 file with `Geometry/2D Flow Areas/<area>/Infiltration`
groups in the [2D loss format](2d-infiltration.md). A 7.0.2 plan HDF is a different
input format. Each parameter is a binary32 array in physical cell order, one value per
cell, without ghost cells. The supported parameter sets are

- **SCS Curve Number** uses `Curve Number`, `Abstraction Ratio`, `Minimum Infiltration Rate`
  (in/hr) and one `Properties` row named `SCS Initial Loss Reset Time` (hours).
- **Green-Ampt** uses `Wetting Front Suction` (in), `Saturated Hydraulic Conductivity`
  (in/hr), `Initial Soil Water Content`, `Saturated Soil Water Content`,
  `Residual Soil Water Content` and `Pore Size Distribution Index`.
- **Deficit and Constant** uses `Initial Deficit` and `Maximum Deficit` (in) and
  `Potential Percolation Rate` (in/hr).

An optional sibling `Percent Impervious/Percent Impervious` array gives the percent
that bypasses infiltration. A negative entry uses the 2D default of fully pervious.
An area without a layer passes all rain through. Mixed methods within a layer,
unknown datasets, a percent layer alone and active evapotranspiration are refused.

For each attempted global step after warm-up, the host takes the mean rain in ft/s,
applies the same per-cell trial calculation as the 2D solver, and feeds the resulting
excess rates to all local levels. Refinement reuses that trial. A shortened retry
recalculates from the last accepted soil state. Only acceptance advances the storm
and its volume counters. CUDA needs a rebuilt ABI 3 library with
`fu_gpu_r25_read_rain_flow` to read back the water each cell actually took.

The receipt records `unqualified_features_used` and gives cumulative volumes in ft³
for the run and each area, with arrays under `rain_by_cell` in physical cell order.
The HDF records `InfiltrationFeature` and the four cell volumes. These totals span
the entire run, including any curve-number resets. To rounding,

- `rain_gross_ft3 = infiltration_loss_ft3 + rain_excess_ft3`
- `rain_ft3 = rain_excess_ft3 - rain_not_taken_ft3`. The reference rule for missed
  rain on dry ground applies to excess. Infiltration alone never changes that rule.
- `end_volume_ft3 - start_volume_ft3 = boundary_inflow_ft3 + internal_sources_ft3 + rain_ft3 - boundary_outflow_ft3`.

#### Native and synthetic comparisons

The native checks used HEC-RAS 7.0.2 cumulative depths, stored as binary32
inches. A test build combined infiltration with the separate first-step dry-rain
change in [PR #93](https://github.com/gpt-cmdr/ras-commander-fast-unsteady/pull/93).
Both options were on. The driver supplied full meshes, gross precipitation
and loss parameters to Mode 2b. Dry starts, closed external faces and omitted
structures isolate rainfall partitioning. The checks cover cumulative rain
loss and excess. They do not qualify the hydraulic solution.

Cummins2D and MIDG02 both use SCS Curve Number without Percent Impervious.
The other three checks used public four-hour p02 derivatives identified by row
in [the native result inventory](../equivalence/native-results.json). The table
gives the largest absolute depth differences over physical cells at the end of
each window. All five runs reported zero missed rain.

| Method | Native case | Max loss difference (in) | Max excess difference (in) |
|---|---|---:|---:|
| Curve Number | Cummins2D, 20-minute peak storm | 2.623e-7 | 2.490e-7 |
| Curve Number | MIDG02, four hours | 1.808e-6 | 2.148e-6 |
| Curve Number with Percent Impervious | p02, row 303 | 7.582e-8 | 3.401e-7 |
| Green-Ampt | p02, row 100 | 7.989e-6 | 7.999e-6 |
| Deficit and Constant | p02, row 97 | 1.514e-8 | 6.845e-8 |

Green-Ampt is sensitive to the time step. Mode 2b subdivided the 120 s base
intervals into 1,263 accepted steps. A separate replay of the loss equations
at the native 120 s interval reduced the maximum excess difference to 5.267e-8 in.

In synthetic tests all four configurations matched the 2D accepted-state loss
and excess calculations within 1e-12 ft. CPU and physical GTX 1660 Ti results
matched bit for bit for constant and gridded rain with first-step dry rain both
off and on. The two large storms also matched bit for bit on CPU and GPU for
the saved hydraulic rows, step counts and rain ledgers.

## What it refuses

Mode 2b refuses the following inputs by name before writing output (exit code 3).

- Other solver versions, SI projects, the implicit solver, diffusion wave, Coriolis,
  linear friction and turbulence models other than `Smagorinsky`.
- Missing or duplicate area names, connections between areas, ambiguous boundary lines,
  unsupported structures or [culvert types](#culverts), stage lines inside an area and
  unsupported boundary types.
- Unsupported precipitation types, infiltration without its extension, other losses, nonzero wind or
  evapotranspiration, an advection implicit factor outside the supported values 0 and 1,
  and a plan window different from the boundary-condition window.
- *Units that disagree.* The project units must be `USC` and the results units `USCustomary`, the pair
  every US Customary file seen of that version carries, and the projection, where there is one, must be in
  feet. The international and the US survey foot are both taken as they stand. A file that says `SI`
  in one place and `USCustomary` in another is not guessed at.
- *Two boundary lines on one face*, or one line twice, by the names of both and the number of the face.
  A face carries one flow, so one of the two would lose its water, and which one would follow the order
  of the lines.
- *A line inside the area whose length is not all in its cells*: it runs along a face, leaves the area
  or crosses a cell that is not convex.
- *Rain that is not sound*: a rate that is negative or not finite (−9999 in a raster aside), times that
  do not rise, a raster that is not stored in the file or not in tiles, and one that does not cover every
  cell. HEC-RAS 2025 stops with an error on the last.
- *Evapotranspiration*, though HEC-RAS 2025 takes it without a word: it changes nothing there.
- *Data that is not sound*: tables that do not rise, a Manning n that is not positive, a face with area
  and no wetted perimeter, series whose times do not rise, columns of different lengths, ranges outside
  the data, and any number that is not finite.

The file is written only when every saved value is a finite number, the rows run from the start of the
plan to its end, and the provenance is that of this physics on the CPU. It never replaces a file.

An inflow line on a face with a Manning n under 0.0075 is refused too: HEC-RAS 2025 limits the
entry velocity there, and that limit is not modelled.

`Use Partial Grid` is accepted and has no effect here. Turning it on or off changed no bit of the
HEC-RAS 2025 results it was tried on.

## How close it comes

Depth differences from HEC-RAS 2025 `0.1.0.5048-dev` over every cell and row that is wet in either,
in feet. All are example projects of HEC-RAS 2025. The Tulsa rows had their culverts taken out. All
of them were looked at while the scheme was written, so none is a blind test.

| Example | Cells | Hours | Levels | Median | 99 % | Largest | Wet or dry alike |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tulsa, no culverts | 1,651 | 8 | 3 | 0 | 0.0001 | 0.035 | 100 % |
| Tulsa, no culverts | 1,651 | 8 | 1 | 0 | 0.0001 | 0.032 | 100 % |
| Escondida Creek | 2,657 | 48 | 3 | 0 | 0 | 0.009 | 100 % |
| Tuolumne | 25,462 | 24 | 3 | 0 | 0.0001 | 0.086 | 100 % |
| Iao, one level | 2,862 | 10.2 | 1 | 0 | 0.006 | 0.53 | 99.997 % |
| Iao, volume step first | 2,862 | 10.2 | 3 | 0.0003 | 0.023 | 1.17 | 99.989 % |
| Iao, as it comes, to 10 h | 2,862 | 10 | 3 | 0.0008 | 0.27 | 1.65 | 99.978 % |

In Tuolumne one cell at one hour is more than 0.01 ft apart, and in Tulsa one cell for half an hour.

**Iao is at the limit of what can be told apart.** It is steep, fast and thin, and the last bit of a
number grows there. Two builds of this program that differ only in the last bits of a cube root part
from each other about as far as they part from HEC-RAS 2025: 0.26 ft at 99 % for the example as it comes,
0.023 ft with the volume step first, 0.004 ft with one level. Tulsa, Escondida Creek and Tuolumne do
not have this spread at 99 %.

A harder check is a made-up mesh of 15 cells with random settings, depths, flows and roughness. Of
270 cases drawn after the scheme was finished, 264 give the saved depths of HEC-RAS 2025 to
0.0001 ft or better. The six others start a trickle onto dry sloping cells, or differ by 0.00014 ft.

**With turbulent mixing.** On the same made-up mesh, with random coefficients, levels and
`GlobalStepping`, 156 of 160 cases drawn after this part was finished give the saved depths to 0.0001 ft,
and the largest difference in the other four is 0.0005 ft. Mixing matters there: it moves a depth by more
than 0.001 ft in 131 of the 160, and all of those match. The four misses are two trickles onto dry sloping
cells, each run with levels and with one global step. They miss by as much with mixing off.

**Berryessa** (45,971 cells, `GlobalStepping`, mixing on) cannot be graded as it comes, because HEC-RAS
2025 stops there: "Could not honor Courant condition". The inflow enters over dry faces, where its
velocity is the flow over a stand-in area of 0.0001 ft², more than 400,000 ft/s. For the first 160 s,
with 19 cells wet at most, the depths agree to 0.0001 ft. After that the last bit decides: with the
inflow scaled by 1.000000001, HEC-RAS 2025 parts from its own run by up to 2 ft within 20 s, and that run
does not stop. Neither does this program, but its result past that point means no more than theirs. With
water standing 20 ft over the inflow the example is sound: over one hour all 318,646 wet depths agree to
0.00002 ft.

**Muncie 2025** (7,257 cells, 24 h, with stage lines, mixing and `GlobalStepping`) agrees to
0.0001 ft at 99.9 % of 69,861 wet depths, with every cell wet or dry alike at every hour. The largest difference,
0.08 ft, is in cells that are just getting wet and is gone by the next hour. HEC-RAS 2025 took 34 steps again, this
program 38. With `GlobalStepping` and `Use FBF`, a face under a stage line hands its flow on from the middle of one
step to the start of the next, as an inner face does; 40 random cases of that and of mixing beside a stage line all match
to 0.0001 ft.

**Stage lines** were checked on the same made-up mesh. The rules were read from official runs. Then 115
new cases were drawn: tides, rising and falling stages, dry beds and warm-ups, alone and with flow,
normal-depth and second stage lines, with one to four levels and `Use FBF` on and off. Of them 114 give
every saved depth of HEC-RAS 2025 to 0.0001 ft or better, and the volume closes to rounding in all. The
other uses the least outflow step and has refused steps; it is 0.0025 ft apart. Muncie 2025, above, is the check
on a real mesh.

**With rain.** Differences in depth from HEC-RAS 2025 `0.1.0.5048-dev`. The first table has cases of a
few steps, where a wrong rule shows and rounding has no time to grow. "99 %" and "every cell" count the
cases in which that share of the wet depths is within 0.0001 ft.

| Cases | Number | 99 % | Every cell |
|---|---:|---:|---:|
| 15 level cells, random rain, flow, plan and start | 229 | 226 | 225 |
| 15 sloping cells, the same | 141 | 111 | 111 |
| 15 cells, violent rain beside fast water | 50 | 49 | 49 |
| 15 cells, rain into dry pits | 50 | 48 | 48 |
| Tulsa, no culverts, 1 level | 72 | 72 | 71 |
| Tulsa, no culverts, 2 levels | 80 | 80 | 66 |
| Tulsa, no culverts, 3 levels | 96 | 85 | 45 |
| Iao, 1 level | 66 | 66 | 62 |
| Iao, 2 levels | 39 | 33 | 22 |
| Iao, 3 levels | 39 | 30 | 16 |
| Escondida Creek, 1 level | 101 | 89 | 50 |
| Escondida Creek, 2 levels | 35 | 25 | 10 |
| Escondida Creek, 3 levels | 35 | 26 | 10 |

- Of the 30 sloping cases that miss, 27 have a trickle of an inflow and miss without rain too: see the
  known gaps.
- Stages in Escondida Creek are near 4,600 ft, where the saved single-precision numbers are 0.0005 ft
  apart. Within that, 169 of its 171 cases agree at 99 %.
- Most of these cases were used to find the rules. Drawn after the rules were settled: 60 of the random
  ones, of which 57 agree in every cell, and 60 of the Iao and Escondida Creek ones. In all of those 60 the
  number of refused steps is that of HEC-RAS 2025. 99 % of the depths are within 0.0001 ft in 46 of them, and
  in 56 when Escondida Creek is given its 0.0005 ft.
- With one level the same holds in all 239 cases, and the largest difference in a cell is 0.009 ft. With two
  or three, some first steps on dry ground still wake a few cells too many or too few: up to 0.5 ft in single
  cells.

Longer runs with rain part from HEC-RAS 2025. The last two columns are HEC-RAS 2025 against HEC-RAS 2025 with
the rain changed by a millionth. This was measured on Tulsa only. There, with three levels and 2 in/hr or the
gridded rain, the two differences are about as large. With 0.2 in/hr, or with one level, HEC-RAS 2025 hardly
moves, and the difference is this program's own. An empty place was not measured.

| Run | Rain | Levels | 99 % | Largest | Itself, 99 % | Itself, largest |
|---|---|---:|---:|---:|---:|---:|
| Tulsa, no culverts, 1 min | 2 in/hr | 1 | 0.0001 | 0.027 | 0 | 0.0001 |
| Tulsa, no culverts, 1 min | 2 in/hr | 3 | 0.020 | 0.39 | 0.014 | 0.42 |
| Tulsa, no culverts, 1 min | 0.2 in/hr | 3 | 0.0005 | 0.032 | 0 | 0.0001 |
| Tulsa, no culverts, 10 min | 2 in/hr | 3 | 0.025 | 0.58 | 0.026 | 0.82 |
| Tulsa, no culverts, 10 min | gridded | 3 | 0.004 | 0.48 | 0.004 | 0.82 |
| Tulsa, no culverts, 10 min | none | 3 | 0.0002 | 0.0008 | | |
| Escondida Creek, 20 min | 2 in/hr | 3 | 0.0005 | 0.078 | | |
| Iao, 20 min | 3 in/hr | 3 | 0.011 | 0.27 | | |
| Tulsa, no culverts, 2 h | gridded | 3 | 0.050 | 0.61 | | |

A thin film on dry ground is why: whether it moves in a step hangs on the last bits. So a difference of a
few hundredths of a foot between two such runs on Tulsa with local time stepping says little, whichever
program made them.

**Iao after 10 h.** In the example as it comes, HEC-RAS 2025 stops updating the inflow: for short
spells from minute 309 and for good from 10 h, at 2,555 cfs. The input goes on. This program follows
the input, so from there the two solve different floods: 4.6 ft apart at 99 % over the whole 24 h. It
happens only with `Use FBF` and local time stepping both on.

### Culverts

**Tulsa as it comes**, 17 barrels, 8 h, 3 levels. HEC-RAS 2025 does not repeat itself here: four runs of
the same file on one core differ from each other, and runs on the four cores the plan asks for are up to
0.49 ft from those. Depths below are over every cell and row that is wet in either, flows over every
barrel and row, and the runs are the four on one core. Runs 3 and 4 are the closest to each other.

| | Depth, 99 % | Depth, largest | Barrel flow, 99 % | Barrel flow, largest |
|---|---:|---:|---:|---:|
| This program and HEC-RAS 2025, run 1 | 0.0021 ft | 0.054 ft | 13 ft³/s | 61 ft³/s |
| This program and run 2 | 0.0022 | 0.026 | 9.0 | 17 |
| This program and run 3 | 0.0012 | 0.007 | 0.15 | 0.41 |
| This program and run 4 | 0.0012 | 0.007 | 0.12 | 0.81 |
| HEC-RAS 2025, run 1 and run 2 | 0.0023 | 0.052 | 3.0 | 78 |
| HEC-RAS 2025, run 1 and run 3 | 0.0021 | 0.054 | 13 | 61 |
| HEC-RAS 2025, run 2 and run 3 | 0.0021 | 0.026 | 9.0 | 17 |
| HEC-RAS 2025, run 3 and run 4 | 0.0004 | 0.007 | 0.14 | 0.81 |

Wet and dry cells are the same in all of them. The barrels peak at 75 to 529 ft³/s, and what each
carries in the 8 h is within 0.04 % of run 3. Every difference of flow over 4 ft³/s is in the two Middle
Creek barrels. They run nearly level, where a few thousandths of a foot of stage move them by 10 ft³/s or
more. The volume error is 2e-13. Tulsa was looked at while the rules were worked out, so it is not a blind
test.

**A thousand random barrels** between still pools, drawn after the tables were settled: all ten openings,
both shapes, 1.5 to 10 ft, 30 to 300 ft long, level to 2 %, a fifth of them with water against the line. The
flow is within 0.01 % for 91.3 %, within 0.1 % for 97.9 % and within 1 % for 99.7 %; the largest difference
is 4.8 %, in a full 10 ft pipe that runs uphill.

**Whole runs.** Eleven runs with three barrels on the 15-cell mesh, with one to four levels, refused and
retaken steps, a warm-up and nearly level barrels, give the depths of HEC-RAS 2025 to one bit of single
precision (8e-6 ft) and the barrel flows to 0.002 ft³/s or 0.1 %. `tests/ras2025_culverts.rs` holds the
program to them.

## Time to solve

Wall seconds on one Core i7-11700K, one run at a time with a quarter to a third of the machine busy
with other work, so take them as rough. HEC-RAS 2025 ran with the cores its plan asks for, this program
on one thread. The last column is this program on a Core i9-11900K under Linux; its files are the same
to the bit.

| Example | HEC-RAS 2025 | Cores | This program, one thread | Linux |
|---|---:|---:|---:|---:|
| Tulsa, no culverts, 8 h | 7.6 | 4 | 8.7 | 7.9 |
| Iao, one level, 10.2 h | 34.9 | 6 | 50.3 | |
| Escondida Creek, 48 h | 73.6 | 8 | 101.6 | 89.4 |
| Tuolumne, 24 h | 199 | 8 | 315 | 237 |

HEC-RAS 2025 finishes first, by 1.1 to 1.6 times, on 4 to 8 times the threads.

**With more threads.** A development benchmark of Tuolumne, 24 h, on one Xeon W-1370P (8 cores) under Linux.
HEC-RAS 2025 was not run on that machine, so these times say nothing about it.

| Threads | Seconds | Against one thread |
|---:|---:|---:|
| 1 | 239.6 | 1 |
| 2 | 150.8 | 1.6 |
| 4 | 100.8 | 2.4 |
| 8 | 80 | 3.0 |

All give the same file to the bit. A mesh of a few thousand cells gains next to nothing: its loops are too short to
share out.

## On a CUDA device

`--solver gpu` runs the same scheme on a CUDA device, through its own library
(`libfast_unsteady_gpu_ras2025.so`, `fast_unsteady_gpu_ras2025.dll`; build it with
`crates/fast-unsteady-gpu-dw-cuda/cuda/build_plugin.sh` or `.ps1`, and name it with
`FAST_UNSTEADY_GPU_RAS2025_LIB` when it is not next to the program). The kernels are the CPU
engine's operations in the same order, in uncontracted double arithmetic (the file is compiled
with `-fmad=false`, and the build checks that its PTX holds no contracted `fma.rn.f64`), so a GPU
run writes the bits of the CPU run and its provenance says `gpu`. Nothing is silently substituted:
with no library or no device the run refuses before writing anything.

Two parts of the scheme shape the device code. A cell that gives away more than it holds must stop
the advance at that local step, so the fill kernel raises a device flag that every later kernel of
the step obeys, and only one readback ends the step; the fines, retakes and refusals run where the
state is. And a global step is dozens of kernel launches over lists sorted by level, so with
`FAST_UNSTEADY_R25_GRAPHS=1` one advance is captured as a CUDA graph per list shape and replayed
while the shape holds, reading its step lengths from device memory.

Rebuild the Mode 2b library for ABI 3. To build only this library, pass `--ras2025-only` to
`build_plugin.sh` or `-Ras2025Only` to `build_plugin.ps1`. The build compares its exports with
`ras2025_lts.h`. Earlier plugins have different mesh or step arguments.

The GPU computes the two time-step minima in parallel. Ordered lists restrict the volume
ledger to boundary faces and source cells, keeping the CPU's addition order. The device
keeps the cell-to-raster map and current rain rates. An interval within the same raster
row in time reuses those rates. A step spanning a change uses the weighted mean for that
interval, which is recalculated if the solver retries with a shorter step. The host prepares
culvert tables once, and GPU threads interpolate each barrel's flow from those tables.
Small meshes with many steps can spend more time launching kernels than computing flows.

## Known gaps

- Two rules of HEC-RAS 2025 are applied only with turbulent mixing or `GlobalStepping`: the wave limit of a
  dry cell also holds the global step, and a velocity is cut by the cell the water left before the step,
  not after it. Other plans can part for want of them: 9 of 92 random cases with mixing off did, by 0.008
  to 0.55 ft, and all nine match to 0.0001 ft with the rules applied. They would also change the last bits
  of the results above, so they are left for a change of their own (`strict` in `ras2025/engine.rs`).
- With four levels and mixing, 4 of 30 random cases were up to 0.0006 ft apart.
- Culvert barrels: some circles blocked by about a quarter or more are off by up to 29 % in flow, where they
  run nearly full. Of 400 random blocked barrels 94 % were within 0.01 % and 97.5 % within 0.1 %. Water that
  climbs a steep barrel is up to 16 % off where the barrel is about to fill; of 58 such barrels, up to 1 in 32,
  83 % were within 0.01 %. In 1 of 60 barrels whose flow agrees
  the velocity is more than 0.1 % off, at most 4 %.
- A run whose barrels are nearly level starts a last bit apart from HEC-RAS 2025, which rounds the starting
  stage to single precision, and such barrels can enlarge that.
- The GPU engine is one storm on one device; there is no multi-storm batching for this mode.
- On a device the two searches for the shortest limit and the sums of the boundary ledger run on a single
  device thread over all cells or faces, and the sources of every cell are sent for each step. That is
  slow on a mesh of millions of cells.
- With rain and two or three levels, which cells wake after an overdrawn attempt is not always as in
  HEC-RAS 2025. See the table above.
- The rows of the inflow stage table do not always fall where HEC-RAS 2025 puts them: 93 of 95
  intervals agreed on the lines compared. It matters for a trickle onto dry sloping cells: 62 of 75
  such cases matched, and the others were up to 0.024 ft apart.
- With several levels and fast, thin flow some cells part for a while: up to 0.4 ft in the first half
  hour of a variant of Iao. The last bit does not explain all of it.
- The least outflow step, `Use FBF`, advection and refused steps together can part from HEC-RAS 2025:
  by up to 0.03 ft on the made-up mesh, with a stage line or with a flow line. The cause is not known.
- On the made-up mesh, 12 of 120 random cases with flow and normal-depth lines alone were more than 0.0001 ft
  apart in some cell, and 6 of 120 with a stage line as well: most by under 0.01 ft, the largest by 0.15 ft.
- An inner face that has carried nothing yet, beside a cell of a finer level, seems to take no speed along
  itself in HEC-RAS 2025. This program takes that of the wet cells before the step: 0.0008 ft in the one
  case seen.
- A sudden rise of 15 ft at a stage line, with water at 40 ft/s, was 0.00005 ft apart after 16 s and
  0.005 ft after 64 s.
- The number of refused steps on a long run is close, not equal: 330 against 269 in Escondida Creek.
