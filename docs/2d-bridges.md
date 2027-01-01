# 2D bridges (mode-32 SA/2D bridge openings)

A same-area SA/2D connection with HDF mode `Bridge Opening` (geometry routing type 32) is a
bridge inside one 2D flow area, modeled with the preprocessor's 1D rating-curve family
([HEC-RAS 7.0 2D User's Manual, 2D Bridge with 1D Rating Curves](https://www.hec.usace.army.mil/confluence/rasdocs/r2dum/7.0/development-of-a-2d-or-combined-1d-2d-model/modeling-bridges-inside-2d-flow-areas/2d-bridge-with-1d-rating-curves)).
Under the 6.6 rules, fixed-step diffusion wave needs the explicit opt-in
`--allow-unqualified-feature geometry.2d_bridges`. This applies even when the plan selects
6.6 by file version and every bridge is aligned. Under the 7.0 rules diffusion wave runs with
a warning unless the plan also has an [internal inflow](#bridges-with-an-internal-inflow).
That combination and SWE-ELM require the bridge opt-in. The engine reports these runs as unqualified.
Under 7.0, **no opt-in allows a cell on both sides**. A refusal names all failing bridges
and gives the reason for each.

## What runs

- One 2D flow area, fixed step, a computed start (no restart). Under the HEC-RAS 7.0 rule set:
  diffusion wave or SWE-ELM. Under the HEC-RAS 6.6 rule set: diffusion wave only, with the
  [controller of 6.6](#the-hec-ras-66-rules). Every structure of the plan is a mode-32 bridge or a same-mesh
  SA/2D connection of routing type 1 (levees, a gated dam, culverts) that
  [same-mesh connections](same-mesh-connections.md) admits on its own, and there are no storage
  areas. Beside a bridge each such connection needs that route's opt-in
  (`geometry.same_mesh_experimental`) as well as `geometry.2d_bridges`; it is refused where the
  same-mesh route refuses it (for instance SWE-ELM beside a gate group, culvert or weir-equation
  overflow). Several areas, Courant stepping and SWE-LIA are refused. The GPU solvers run the
  bridges-only form ([GPU feature parity](gpu-feature-parity.md)); `gpu-amg-vram` refuses a bridge
  beside a same-mesh connection.
- Under both rule sets, fixed-step diffusion wave can also take internal flow hydrographs.
  Grant the bridge opt-in. The line (`bc.2d_internal_line`) runs with a warning. With
  `--qualified-only`, give both `--allow-unqualified-feature geometry.2d_bridges` and
  `--allow-unqualified-feature bc.2d_internal_line`. A failed read lists each invalid line
  and its reason. SWE-ELM still refuses internal lines beside structures. An area precipitation
  hydrograph can accompany admitted same-mesh connections only when there are no bridges.
- Each bridge reads its footprint faces (`2DBR Faces`), approach samples (`2DBR US Cells`,
  `2DBR DS Cells`), deck cells (`2DBR Cells`), the ordered centerline from the `Conn  32`
  execution record, and the rating family at `Geometry/Structures/Property Tables/<area>,
  <bridge>` (`IB Curve Number`, `SSN ID` checked against the structure's `SNN ID`). Files of
  HEC-RAS 6.6 and 6.4.1 lack some or all of the `2DBR *` tables; see
  [Files of HEC-RAS 6.6 and 6.4.1](#files-of-hec-ras-66-and-641).
- Under the 7.0 rules, before each step (area warm-up, the 20 combined warm-up steps and the run) a drag controller
  per bridge reads the step-start state. The flow is the signed sum of the centerline face flows
  (positive from headwater to tailwater). The two approach stages are volume- and
  interval-weighted averages of the sample cells; the higher is the headwater, the lower the
  tailwater. The controller is reset (drag 1, zero error and rate) while the headwater is below
  the free-flow curve's zero-flow stage. Otherwise the rated headwater is the family lookup's
  value at the flow and tailwater: inside the tailwater range the submerged curves; below the
  lowest submerged curve the two lowest curves extrapolated down, while the flow is below that
  curve's last flow; above the highest the two highest extrapolated; else the free-flow curve.
  The error is rated minus headwater; it is blended half-and-half with the previous error, and
  the PID increment (gains 5, 0.1 and 5, rate smoothing 0.1) times the step is added to the drag.
  A drag below 1 or a flow below 1e-6 cfs resets the controller.
- Every footprint face of an engaged bridge (drag above 1) takes the effective Manning's
  roughness `n sqrt(drag)`: the diffusion-wave conductance is divided by `sqrt(drag)`, and the
  SWE-ELM friction term uses `n sqrt(drag)`.
- Both rule sets check for [internal flow boundaries in deck cells](#internal-flow-boundaries-in-deck-cells)
  before writing results. For a noncolliding internal flow line on diffusion wave, grant
  `geometry.2d_bridges` explicitly. With `--qualified-only`, also grant `bc.2d_internal_line`.
- The deck cells seed the diffusion-wave step-start active grid. An SWE-ELM bridge plan opens
  each step through the coupled partial-grid entry (no connection transfers).
- Output: `2D Bridges/<area> <bridge>` in the Base and DSS hydrograph blocks, with
  `Cell WS US`, `Cell WS DS`, `Face Flow`, `Headwater Cells`, `Tailwater Cells` and
  `Structure Variables` (Flow, Stage HW, Stage TW, Head loss, Drag Factor, Error HW), and the
  native hard links under `SA 2D Area Conn` and the area's `Bridges` group.

Two qualification knobs, unset by default, replace the controller rules for a comparison run:
`FAST_UNSTEADY_BRIDGE_LOOKUP=max|direct|max-direct` (the 7.0 default is `direct`, 6.6 has its own lookup, and `max` takes the
largest of the free-flow headwater, the tailwater and the in-range submerged headwater) and
`FAST_UNSTEADY_BRIDGE_PID=kp:ki:kd:smoothing:blend`.

## Bridges with an internal inflow

Both rule sets require `--allow-unqualified-feature geometry.2d_bridges` for this combination.
The line runs with a warning unless `--qualified-only` is set. To grant both keys explicitly,
use `--solver faer --threads 1 --follow-ras-exactly --allow-unqualified-feature geometry.2d_bridges
--allow-unqualified-feature bc.2d_internal_line` with `--ruleset 6.6` or `--ruleset 7.0`.

For this comparison we kept the seven aligned bridges and calibration region of public
BaldEagleCrkMulti2D p05 (g03, u02), removed the four other connections, gate input and
breaches, and added an internal line from (2036430, 344565) to (2036540, 344740) in
NAD83 Pennsylvania North, US survey feet. Its flow rises linearly from 300 cfs at noon
to 800 cfs at 13:00. The run covers 12:00–12:30 on 1 January 1999 with no area ramp,
20 warm-up steps and a five-second diffusion-wave step. We ran HEC-RAS through RAS
Commander on one core and release faer with Rust math on one thread on Windows.
Each output interval had its own native run and matching engine run.

All four comparisons had **242 datasets on each side** with matching names, shapes and
types. The four cells received exactly the native inflow at every saved time. The flow
column below gives the largest absolute flow difference graded by `harness/compare.py`,
in a calibration-region perimeter series. Bridge Q is checked separately across the flow
column of all seven Base Output `Structure Variables` tables.

| HEC-RAS | Output | Native / faer (s) | Bitwise | Max ΔWSE (ft) | Max Δflow (cfs) | Max Δbridge Q (cfs) | WSE p99.99 (ft) | Volume gap (% inflow) |
|---|---|---|---|---|---|---|---|---|
| 6.6 | 60 s | 9 / 6.380 | 192/242 | 1.128723 | 0.111511 | 0.461914 | 0.00006104 | 3.177e-7 |
| 7.0.2 | 60 s | 15 / 5.049 | 190/242 | 1.195435 | 0.088654 | 4.415664 | 0.00030518 | 3.152e-6 |
| 6.6 | 5 s | 10 / 5.505 | 186/242 | 1.269104 | 2.329559 | 0.636230 | 0.00006104 | 3.177e-7 |
| 7.0.2 | 5 s | 9 / 4.552 | 188/242 | 1.241943 | 2.503540 | 4.444875 | 0.00036621 | 3.152e-6 |

**None meets strict L2.** In each comparison 99.98382% of physical cells stayed within
0.01 ft (4 of 24,718 exceeded it). The worst cell oscillates in both native runs at
five-second output. The 31 one-minute rows meet [L2-settled](settled-parity.md).
The 361 five-second rows also show three wet/dry disagreements beyond tolerance per
run and maximum relative flow errors of 0.4622% and 2.4085%, above the 0.1% limit.
The five-second runs therefore fail even the settled comparison.

### When an internal line re-enters a cell

An internal line can cross a cell, pass through its neighbor and return to the first
cell. Each row of `Internal Cells` contributes its own share of the hydrograph, based on
the interval length divided by the line length. Diffusion wave and SWE-ELM add the shares
in the cell balance. Both Base Output and DSS Hydrograph Output keep the original row
order. Repeated cells have identical stages in `Stage per Face` and separate shares in
`Flow per Cell`. The line total counts each share once.

**HEC-RAS 6.6 reports a different flow.** It writes the sum received by a cell into
each of that cell's columns, then adds those columns to form the line total. That
overstates the reported flow. The native water balance counts the source once.
Fast-unsteady uses the per-interval convention of HEC-RAS 7.0.2 under both rule sets.

For a separate five-minute check we used the same public p05 derivative and hydrograph
as above, ending at 12:05. The internal line bends from (2036467, 344680) through
(2036525, 344630) to (2036520, 344730) in the same US survey foot projection. Both
native preprocessors produced three intervals in A–B–A order. We saved every five-second
step with face flows enabled and compared all 61 rows on Windows with one HEC-RAS core
and one release faer thread.

| HEC-RAS | Native / faer (s) | Bitwise datasets | Max ΔWSE (ft) | Max Δflow (cfs) | Volume gap (% inflow) | Strict L2 |
|---|---|---|---|---|---|---|
| 6.6 | 3 / 1.359 | 206/243 | 0 | 221.792145 | 7.363e-8 | Fails on flow reporting |
| 7.0.2 | 3 / 1.066 | 241/243 | 0 | 0 | 7.363e-8 | Passes |

All dataset names, shapes and types matched. Both mesh water-surface tables were
bitwise identical to their references (100% within 0.01 ft, 0 of 24,718 over,
p99.99 0 ft). Discharge matched at all seven bridges in both runs. The largest
mesh face flow difference was 0.00001526 cfs under 6.6 and zero under 7.0.
The repeated stages matched in both output blocks. The largest 6.6 difference in
a single interval was 133.442261 cfs. The larger difference in the table is the
line total.

The two intervals in A supplied 24,915.748 and 37,632.345 ft³ over 60 steps. As an
independent check, we interpolated storage from the cell's elevation-volume table
and integrated its signed outward face flows at the step ends. In each native and
faer run, storage rose by 389.136 ft³ and net outflow was 62,158.943 ft³. Their sum
of 62,548.079 ft³ was within 0.015 ft³ of the two shares combined.

## The HEC-RAS 6.6 rules

We measured the controller against native 6.6 drag and `Error HW` at every step
on seven bridges, at 5 and 10 seconds. The 6.6 lookup uses single precision for flow,
tailwater and the rated stage. The error subtracts the measured headwater at full
precision. Replaying the lookup on the saved flow and tailwater recovered the rated
stage (headwater plus error, rounded to single precision) on all 19,820 active rows
in the four 72-hour runs [below](#native-bridge-comparisons).

| | 6.6 | 7.0.2 |
|---|---|---|
| Gains (proportional, integral, derivative) | 0.5, 3, 1 | 5, 0.1, 5 |
| Rate smoothing | 0.1 | 0.1 |
| Error | as it is | blended half-and-half with the previous one |
| Change of the drag in one step | at most 10% of the drag, except when the controller resets drag to 1 for flow below 1e-6 cfs | no limit |
| Headwater below the zero-flow stage of the free-flow curve | no reset | reset |
| Flow past the end of the upper submerged curve of the pair | that curve's last segment extended | free-flow curve |
| Tailwater at or below the lowest submerged curve, flow past its end | rated headwater **zero** | free-flow curve |
| Stages, flow and cell levels in a saved `2D Bridges` row | those at the start of the step that ends at the row's time | those at the row's time |
| `2DBR Faces` (where the drag acts) | the stored footprint, which can omit [one end face](#end-face-controls) | the band described [below](#files-of-hec-ras-66-and-641) |

The engine preserves the 6.6 zero. For a step or two the error is minus
the headwater elevation (`Error HW` of -551 ft on Highway 150), the drag drops by 10% a step, and
the smoothed rate carries the jump for some fifty steps more. A tailwater above the highest curve
did not occur in the runs; the engine extends the two highest curves there.

### A cell on both sides of a bridge

For the public BaldEagleCrkMulti2D trial we translated both ends of Railroad Bridge
by (+24.12, -40.48) ft and, separately, by (+25.60, -43.00) ft. The first case shares
cell 24559 (11 upstream samples, 12 downstream). The second shares 21876, 22747,
24558, 24559, 24560, 24561, 24563, 24564, 24565 and 24566 (12 samples on each side).
HEC-RAS 7.0.2 rejects both. The 7.0 rules report every shared ID for each bridge,
including on a file written by 6.6 or 6.4.1.

HEC-RAS 6.6 keeps each shared cell in both averages. Its weight on each side is the
cell volume times that section's own interval length. Reconstructing the stages from
the saved cell states gave maximum headwater and tailwater differences of 0.000047
and 0.000064 ft with one shared cell, and 0.000043 and 0.000180 ft with ten.
Dropping the ten cells from both lists missed by up to 1.36 and 0.60 ft.
Discharge is a single signed sum over the centerline faces. Membership in two
approach sections adds no second flux. Native 6.6 writes zeros in the bridge
`Face Flow` arrays here. Its `Structure Variables` record lets us check net flow
but cannot establish individual face fluxes.

**Realign a bridge with shared cells before relying on its results.** Native 6.6
peaked at 34,389 cfs on the aligned bridge, 33,800 cfs with one shared cell and
17,491 cfs with ten. As the two averages approach each other the apparent head
loss shrinks. Peak drag rose from 50 to 2,484 with ten shared cells. The engine
warns with the bridge name and cell IDs even with the opt-in.

### Chords and end faces in 6.6

The 6.6 diffusion-wave solver uses **deck cell membership** for the active grid.
It accepts an undefined (`NaN`) low chord or a low chord above the high chord,
preserving the stored numbers. An infinite low chord or any non-finite high
chord stops the run. The 7.0 rules still require two finite, ordered elevations.
The diagnostic lists every invalid cell of the bridge.

On a 6.6 file, **drag follows the stored `2DBR Faces`**. Discharge uses the
entire signed `.x##` chain. One extra leading or trailing face is allowed
only when the other faces match the footprint exactly, both cells of every
matched face belong to the deck, and the extra face repeats its neighbor's
headwater cell with a tailwater cell outside the deck. The chain must have
distinct face points, agree with the mesh, and pass the station, direction,
endpoint and interior checks [below](#files-of-hec-ras-66-and-641). The same
checks distinguish a shorter chain on a wide deck from a truncated sidecar.
For example, native 6.6 used 16 centerline faces and 89 drag faces on
Hwy 220 Upper in the seven-bridge control. Equal face sets use the stored
6.6 layout directly. Under 7.0 an extra sidecar face stops the run.

#### Public controls

Each chord and end-face trial used a fresh copy of the **6.6** BaldEagleCrkMulti2D p05/g03/u02
example with the original mesh and one bridge, no other connections, gate
boundary, active breaches or calibration polygon. The Railroad Bridge rating
tables used 12 free-flow points, 12 submerged curves and 12 points per curve.
The two highway bridges used 50, 50 and 20 respectively. To wet the deck
promptly we set the initial area elevation to 570 ft and the area initialization time to
0.05 h. The 10-minute diffusion-wave runs start at noon on 1 January 1999.
The step and both output intervals are 5 s (121 rows). These are diagnostic
conditions, separate from the [72-hour hydrographs](#native-bridge-comparisons).

RAS Commander prepared the inputs with HEC-RAS 6.6 on Windows. For repeated
one-core solves of the same compiled bundle we used a scratch copy of RAS
Commander 0.130.0 with 6.6 enabled in its precompiled Windows runner and a
relative DSS output filename. A standard `compute_plan` run on the original
mesh matched all 108 common result datasets bitwise on the aligned Railroad
Bridge and the trailing Highway 150 case. The standard launcher added three
datasets for compute processes and messages. Forcing a mesh rebuild changed
the face count from 54,636 to 54,655, so that separate run cannot serve as
a matched control. The engine ran on one thread with release faer, Intel math, the 6.6
rules and the bridge opt-in. It reported omitted external DSS, detailed and
connection requests. All measurements below use completed result HDFs.

#### Low chord controls

For Railroad Bridge the preprocessor produced crossed chords on cells 24207
and 24208. On both deck profiles we used stations 0, 60, 135, 240 and 292.7 ft,
a constant high chord of 567 ft, and low chords blank, 560, 559, 565.5 and
568.5 ft. Both cells had a low chord of 567.612060546875 ft. Blanking the
first two entries in a second trial extended the next finite elevation to
the end. We tested NaN directly in the compiled HDF.

From the aligned control, only the `Low Chord` field of `2DBR Cells` changed.
The sidecars were byte-identical. We changed cell 24198 from 560.5 ft to NaN
and separately to 568 ft (high plus 1 ft), then tested NaN on both 24198 and
24197. Water surface at 24198 ranged from 569.7159423828125 to 569.9452514648438 ft
over a 538.479736328125 ft minimum. Peak bridge discharge was 14213.802734375 cfs.

Native 6.6 retained the altered geometry in each result file. **All 108 result
datasets matched bitwise** in every comparison with the control, including
cell stages, velocities and bridge rows. Water surface, p99.99, flow and volume
differences were zero. The harness graded L2 because the summary attribute
`Maximum WSEL Error` differed at about 1e-42, also on an unchanged rerun.
The control, single NaN, crossed row and NaN pair took 14, 14, 14 and 9 s.
These edits had no observable effect on the solved datasets. Changing the authored deck
before preprocessing can also change the rating curves.

Against the respective native runs, the control, single NaN, crossed row and
NaN pair each graded L2 (64/108 bitwise). The preprocessed slope graded L2
(66/108). All five had maximum and p99.99 WSE differences of 0.00006103515625 ft,
maximum bridge discharge difference 0.00390625 cfs and a volume gap below
8.22e-10% of initial volume plus inflow. All 24,718 cells were within 0.01 ft.

#### End face controls

With deck and weir widths of 1 ft, the following straight lines produced
a final turn in the native sidecar beyond the HDF footprint. Coordinates
are NAD83 Pennsylvania North in US survey feet. The leading turn is a
controlled sidecar test. We kept the compiled geometry and used the
connectivity and station maps from a second native preprocessing with the
start moved 0.0002 ft across the nearest-point tie.

| Case | Start (east, north) | End (east, north) | Sidecar / HDF face count | Extra face | Repeated US / absent DS cell |
|---|---|---|---:|---:|---:|
| Highway 150, trailing | 2036937.03424189, 344732.69158268 | 2037208.38823079, 344650.81764765 | 6 / 5 | 50017 | 23861 / 23863 |
| Highway 150 Lowe, trailing | 2044805.57146441, 347864.52025518 | 2044727.40440040, 347589.96377674 | 7 / 6 | 54218 | 24715 / 24717 |
| Highway 150, leading | 2036940.51404835, 344686.29487486 | 2037223.85269393, 344694.84527375 | 6 / 5 | 53632 | 23851 / 23853 |

In each case 6.6 wrote one zero-filled `Face Flow` column per **sidecar**
face. The `Faces` attribute preserved the full order in both Base Output
and DSS Hydrograph Output. The engine matched both lists. The velocity
below comes from the area's `Face Velocity` and net
discharge from column one of `Structure Variables`. On Highway 150 Lowe
the native peak absolute velocity on the extra face was 0.5874361395835876 ft/s.
Adding that face to the native HDF footprint changed its velocity by up to
0.5177735388278961 ft/s. Removing it from the sidecar alone reduced the
output width to six and changed native discharge by up to 140.30810546875 cfs.

The engine comparisons keep the same native baseline per bridge. **A** uses
the original HDF footprint and complete sidecar. **B** adds the extra face
to the HDF footprint. **Short** keeps the original footprint and shortens
the sidecar chain and station maps by one face. Each Short run missed L2 with
three shape differences. Both A and B passed the harness L2 thresholds.
The separate velocity and bridge discharge measurements distinguish them.

| Case | Test | Bitwise / 108 | Max WSE (ft) | p99.99 (ft) | Max bridge Q difference (cfs) | Max extra-face velocity difference (ft/s) | Volume gap (%) | Seconds, native / engine |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Highway 150, trailing | A | 70 | 0.00006103515625 | 0.00006103515625 | 0.000732421875 | 2.60770320892334e-08 | 1.94461e-09 | 11 / 6.156 |
| Highway 150, trailing | B | 66 | 0.00006103515625 | 0.00006103515625 | 0.562255859375 | 0.04619316756725311 | 1.91379e-09 | 11 / 5.557 |
| Highway 150, trailing | Short | 63 | 0.00006103515625 | 0.00006103515625 | 0.824462890625 | 1.952052116394043e-05 | 2.02218e-09 | 11 / 5.626 |
| Highway 150 Lowe, trailing | A | 66 | 0.00006103515625 | 0.00006103515625 | 0.03076171875 | 7.748603820800781e-07 | 3.47024e-10 | 10 / 5.976 |
| Highway 150 Lowe, trailing | B | 60 | 0.00335693359375 | 0.00048828125 | 91.58740234375 | 0.5177738517522812 | 2.7562e-10 | 10 / 5.556 |
| Highway 150 Lowe, trailing | Short | 60 | 0.00018310546875 | 0.00018310546875 | 140.3154296875 | 0.0020705461502075195 | 2.82026e-10 | 10 / 5.459 |
| Highway 150, leading | A | 68 | 0.00006103515625 | 0.00006103515625 | 0.000732421875 | 7.450580596923828e-08 | 1.93929e-09 | 9 / 6.160 |
| Highway 150, leading | B | 66 | 0.0001220703125 | 0.00006103515625 | 4.21630859375 | 0.1124027669429779 | 1.93634e-09 | 9 / 5.690 |
| Highway 150, leading | Short | 63 | 0.00006103515625 | 0.00006103515625 | 6.57177734375 | 0.0003670156002044678 | 1.97781e-09 | 9 / 5.626 |

All nine comparisons had 100% within 0.01 ft (0 of 24,718 cells over) and no
wet/dry disagreements. The percentile covers finite cell-time differences.
The volume basis here is initial volume plus inflow. In these short tests
the initial storage dominates. Grades use the existing `harness/compare.py`
thresholds. The 6.6 bridge route remains experimental.

### Mixed bridge and weir records

In a 6.6 execution sidecar, `Section - Storage Area Connection Data` can
hold both `Conn  32` (bridge) and `Conn   6` (weir with optional culverts).
The weir reader takes the integer from columns 5–8. The bridge reader
handles type 32. An unknown type stops the run with the type and connection
name. The bridge's `Connectivity Stationing Maps` line and six internal
`Section - XS Manning's/Roughness Data` headings preceded the next weir
in the bridge-first files. In both orders `Section - Pump Station Data`
ended the connection section. Replacing type 6 with 17 in a copy made both
rulesets refuse the named connection before writing output (exit 3).

These public **BaldEagleCrkMulti2D p05/g03/u02** derivatives used the
[short control settings](#public-controls) with Railroad Bridge and Lower
Levee in the same mesh. HEC-RAS 6.6 wrote the weir first in either authored
order. Renaming the bridge to A Rail Bridge put it first in the sidecar.
We ran each plan on one core through RAS Commander 0.123.0 on Windows.
The candidate used one-thread release faer with Intel math, `--ruleset 6.6`
and both `geometry.2d_bridges` and `geometry.same_mesh_experimental`
opt-ins. The usual external DSS, detailed and connection output warnings
remained. We compared completed HDFs at 5 s intervals over 10 minutes.

The two pipes are circular, 3 ft in diameter, 60 ft long, with invert
564 ft at both ends, Manning's n of 0.014, entrance and exit losses of
0.5 and 1, chart 1 and scale 1. Both ends of each barrel use the same
station. The pair at 2,750 and 2,760 ft shares one segment. Moving the
second barrel to 2,900 ft put it in the next segment. Mesh overflow keeps
the pair together and changes only the overflow method. All other levee
runs use the weir equation. The seven-bridge control has all original
bridges, 12 points and curves as on Railroad Bridge and no other connections.

#### What the HDF reports

All three native output blocks have three columns per culvert group
(flow and two stages). Under 6.6 the reported segment includes each
barrel's signed discharge at the last evaluation. The group and structure
totals retain the flow taken by the step. The mesh-overflow control
distinguishes those two flows. Adding the group total to the old segment
left a maximum difference of 0.058517456 cfs. Evaluating the two barrels
at the reported stages reduced it to 0.002349854 cfs. For separate segments
the omitted flows peaked at 40.859375 and 40.7603302 cfs in adjacent columns.
The 7.0 rules retain both velocity columns and the previous segment values.

The first comparisons below used the corrected reader with the earlier
output code. All four missed L2 with three shape differences. The later
output correction left water surfaces, structure totals and the first
three culvert columns unchanged.

| Max segment flow difference | Before (cfs) | After (cfs) | Earlier engine seconds |
|---|---:|---:|---:|
| Bridge first, pipes | 81.69198608398438 | 0.0765533447265625 | 10.03054 |
| Weir first, pipes | 81.69198608398438 | 0.0765533447265625 | 11.72389 |
| Separate segments | 40.859375 | 0.0765533447265625 | 10.39863 |
| Mesh overflow | 83.43402862548828 | 0.002349853515625 | 8.88233 |

#### Comparison with one-core 6.6

The following maxima are absolute differences. WSE and flow use the
unchanged `harness/compare.py` L2 dataset selections. The last three
columns separately compare discharge in the bridge and levee
`Structure Variables` and the group `Culvert Flow` across all 121 rows.

| Case | Grade | Bitwise datasets | WSE (ft) | Flow (cfs) | Bridge Q (cfs) | Levee Q (cfs) | Culvert Q (cfs) |
|---|---|---:|---:|---:|---:|---:|---:|
| Bridge first | L2 | 87/156 | 0.0001220703125 | 0.08087158203125 | 0.0595703125 | 0.656005859375 | - |
| Weir first | L2 | 87/156 | 0.0001220703125 | 0.08087158203125 | 0.0595703125 | 0.656005859375 | - |
| Bridge first, pipes | L2 | 100/165 | 0.0001220703125 | 0.078125 | 0.0712890625 | 0.744140625 | 0.005001068115234375 |
| Weir first, pipes | L2 | 100/165 | 0.0001220703125 | 0.078125 | 0.0712890625 | 0.744140625 | 0.005001068115234375 |
| Separate segments | L2 | 99/165 | 0.0001220703125 | 0.0765533447265625 | 0.068359375 | 0.71875 | 0.004230499267578125 |
| Mesh overflow | L2 | 96/162 | 0.00897216796875 | 0.03125 | 0.00390625 | 0.0020751953125 | 0.00212860107421875 |
| Seven bridges | L2 | 147/216 | 6.103515625e-05 | 0.03125 | 0.115234375 | - | - |

All runs had 100% of physical cells within 0.01 ft (0 of 24,718 over)
and zero wet/dry disagreements. The physical-cell maximum and p99.99
exclude the connection tables. The volume basis is initial storage plus
inflow. Seconds are the native HDF computation time and engine wall time.

| Case | Max relative flow difference | Cell p99.99 (ft) | Cell max (ft) | Volume gap (%) | Seconds, native / engine |
|---|---:|---:|---:|---:|---:|
| Bridge first | 0.00015739782 | 6.103515625e-05 | 6.103515625e-05 | 1.5975781e-09 | 18 / 16.37673 |
| Weir first | 0.00015739782 | 6.103515625e-05 | 6.103515625e-05 | 1.5975781e-09 | 17 / 11.96612 |
| Bridge first, pipes | 0.00014899335 | 6.103515625e-05 | 6.103515625e-05 | 5.5884438e-10 | 18 / 7.60209 |
| Weir first, pipes | 0.00014899335 | 6.103515625e-05 | 6.103515625e-05 | 5.5884438e-10 | 23 / 6.29721 |
| Separate segments | 0.00014899335 | 6.103515625e-05 | 6.103515625e-05 | 9.6964755e-10 | 19 / 5.82968 |
| Mesh overflow | 4.5736932e-06 | 6.103515625e-05 | 6.103515625e-05 | 3.3677449e-10 | 16 / 6.85424 |
| Seven bridges | 1.2161359e-07 | 6.103515625e-05 | 6.103515625e-05 | 1.0646031e-09 | 19 / 5.44491 |

Both record orders also ran under `--ruleset 7.0` on these 6.6 files.
Across those six runs, all 987 datasets under `Results` retained the same
shapes, types and bytes before and after the reporting correction. This
checks loading and output compatibility. Only the 6.6 rules are graded
against the 6.6 references.

### Single-face centerlines

On a second derivative three authored lines each snapped to one face. Both native
versions ran all three. The face chain supplies the discharge and has its own
stationing. Approach sections span the authored line under the 6.6 rules.

| Bridge | Authored length (ft) | Face ID | Face length (ft) | Samples per side, 6.6 / 6.4.1 | Native peak flow (cfs), 6.6 / 6.4.1 |
|---|---:|---:|---:|---:|---:|
| Highway 150 | 81.01 | 41569 | 57.86 | 3 / 1 | 13,061.97 / 260.30 |
| Highway 150 Lowe | 91.98 | 54593 | 48.41 | 3 / 1 | 7,621.50 / 106.73 |
| Mountain Rd | 79.63 | 53885 | 49.77 | 3 / 1 | 4,538.85 / 0 |

### HEC-RAS 6.4.1 is another method

HEC-RAS 6.4.1 has no `2DBR *` tables or bridge drag factor. On the two shifted
Railroad Bridge cases it uses the 13 immediate face neighbours on each side, with
no overlap. Weighting those stages by absolute face discharge reproduces both
stages within 0.00005 ft when the sum of absolute flows exceeds 1 cfs. Summing
the signed face flows reproduces the net within 0.002 cfs. The aligned and two
shifted peaks were 34,294, 33,694 and 33,696 cfs, respectively.

**There is no native 6.4.1 bridge rule set.** A 6.4.1 file needs a named rule set.
The engine derives its missing tables for that choice and retains the input's
rating curves. The [comparisons](#native-bridge-comparisons) quantify the difference
from the original 6.4.1 computation, including the single-face cases.

## Internal flow boundaries in deck cells

Under both `--ruleset 6.6` and `--ruleset 7.0`, a bridge deck cannot share a cell
with an internal flow boundary. No opt-in waives this check. `capabilities --all-solvers`
and `solve` report one `geometry.2d_bridges` refusal listing each affected area and
zero-based cell index, all bridges owning that cell and the conflicting sources.
Use the index in that area's geometry tables to locate the cell.

The check uses the whole deck (`2DBR Cells`, or the derived layout in older files).
A wider deck can reach a boundary even when the bridge centerline stays put.

| What shares the cell | Startup rule |
| --- | --- |
| An internal line with an assigned flow hydrograph | Refuse every intersection, even at zero flow |
| A same-mesh connection using the weir equation | Refuse on either side along the entire crest |
| A same-mesh connection with gates or culverts | Refuse along both full sides and at every mapped upstream and downstream opening or barrel cell, including remote endpoints |
| A same-mesh crest using the 2D equations without gates or culverts | Allowed |
| Another 2D bridge deck | Allowed if the bridges have distinct footprint faces |

An internal flow line may cross an approach sample (`2DBR US Cells` or
`2DBR DS Cells`) outside all decks. The separate [check for a cell on both
sides of one bridge](#a-cell-on-both-sides-of-a-bridge) still applies.
Moving a line or endpoint clear of every deck can resolve the conflict.
Setting its flow to zero cannot.

The controls used public BaldEagleCrkMulti2D p05 with fixed five-second
diffusion-wave steps. In 19 configurations run with each of HEC-RAS 6.6
and 7.0.2, both versions identified the same conflict cells in 11 cases
and completed the other eight. This tests startup only. It does not
establish hydraulic agreement or cover pumps, drop inlets or internal stage lines.

### Bridges with an internal inflow

With the line clear of every deck, the [BaldEagle inflow trial](https://github.com/gpt-cmdr/ras-commander-fast-unsteady/blob/232935770f237406df2a93e9e8918700c7db5684/docs/2d-bridges.md#bridges-with-an-internal-inflow)
missed L2 at both output intervals. Both rule sets therefore require
`--allow-unqualified-feature geometry.2d_bridges` for this combination.

## Files of HEC-RAS 6.6 and 6.4.1

The engine fills in the `2DBR *` tables a file lacks under the rule set of the run, and says so on
stderr. Under `--ruleset 6.6` the four tables of a 6.6 file are used as they are. Under
`--ruleset 7.0`:

| Written by | Tables in `Geometry/Structures` | Read | Derived |
|---|---|---|---|
| 7.0 | all six | all six | nothing |
| 6.6 | `2DBR US Cells`, `2DBR DS Cells`, `2DBR Cells`, `2DBR Faces` | the three cell tables, plus a check of the stored footprint | the footprint faces |
| 6.4.1 | none | nothing | approach samples, deck cells and footprint faces |

The 7.0 rules check the sidecar against the stored 6.6 footprint, then derive the 7.0 drag faces.
The two versions can give different sets (6 against 16 on one narrow deck, 90 against 54 on a skewed one).
`2DBR BU Faces` and `2DBR BD Faces` (deck edges) and the deck chords are not derived, because no
solver reads them. On a deck wider than its cells the edge faces are not the centerline faces.

The inputs are the mesh, the structure's centerline, `Weir Width` (the deck width) and
`Upstream Distance`, and from the bridge's `Conn  32` record in the `.x##` file the
`Mesh Connectivity` lists and the `Connectivity Stationing Maps`. The rules:

- Upstream is right of the centerline.
- The centerline faces are the chain in the `.x##` file. HEC-RAS takes the faces between the face
  points nearest to the two ends of the centerline, so the chain can be shorter than the centerline,
  down to a single face, or lie beside it. The sections and the deck edges always have the full length
  of the centerline. The stations in the file count along the faces, from the first face point.
  To guard against a sidecar that detours between matching endpoints, the engine checks
  each interior face point. The authored line must pass within 0.05 ft of that point or
  cross the interior of a cell beside either adjoining face.
- An approach section is the centerline moved sideways by half the deck width plus the upstream
  distance. At a bend its segments meet on the inside, and a straight cut joins them on the
  outside. It is cut where it crosses the cell boundaries. HEC-RAS also lists some cells the section
  only touches, with an interval of zero length; these are left out, as they have no weight.
- When deriving a deck, a cell has its center between the deck edges or touches a centerline face.
  A derived 6.6 footprint includes the chain and every face of each cell centered between the deck edges.
  A stored 6.6 footprint takes precedence, including the [end turn](#end-face-controls).
  On a straight bridge a cell included in a derived 6.6 deck only because it touches a
  centerline face must extend into the authored span. One end cell of the shifted bridge lay wholly beyond it by 0.0037 ft
  in the first case and extended 0.0146 ft inside it in the second. Native 6.6 retained
  the end face in both and listed the cell only in the second.
- Under 7.0 a footprint face lies between two deck cells, or belongs to one and has its face center within
  1.02 half widths of the centerline. The face center is where the line between the two cell
  centers crosses the face, or the middle of the face where that crossing is within about 5% of a
  face end.

The plan is refused, with the bridge and the reason named, when only some other part of the tables
is there, when the `.x##` record or its stationing maps are missing or malformed, when the section
lengths or face stations in the `.x##` file differ from the geometry by more than 0.05 ft, and wherever the rules are not established: a section
that leaves the mesh, runs along a face or crosses a cell twice, a centerline that turns by more
than 60 degrees at one point, a cell center on a deck edge, a perimeter face inside the footprint,
a face at the very edge of the footprint, and SI plans.

Under the 7.0 rules a cell on both the upstream and the downstream side of a bridge is refused for
every file and never moved to one side or dropped. For the 6.6 rules see
[above](#a-cell-on-both-sides-of-a-bridge).

A HEC-RAS 6.4.1 file with a land-cover calibration region is still refused for another reason: its
`Land Cover (Manning's n)/Attributes` has no `2D Area Name`.

### Evidence for the derived tables

All on derivatives of the public BaldEagleCrkMulti2D p05/g03 with seven bridges, preprocessed by
official HEC-RAS on Windows through RAS Commander.

- Tables: twelve geometries (deck widths 15 to 300 ft, straight and bent centerlines) preprocessed
  by 7.0.2 give 84 bridges. The derived cells, footprint faces and centerlines equal the stored
  tables, and the stations agree within 3.3e-9 ft. HEC-RAS lists 66 more cells with a zero-length
  interval. (`derived_layouts_match_the_native_tables`)
- Chains that do not span the centerline: four more geometries (single faces, short chains, lines
  shorter than their faces, and faces up to 40 ft beside the line) give 28 bridges, all equal to the
  7.0.2 tables. HEC-RAS 6.6 and 6.4.1 take the same geometries.
- On five pairs of 6.4.1 and 6.6 files, the 6.6 reconstruction matched the centerline,
  deck cells, footprint face set and positive-length approach samples on 35 bridges.
  Stations agreed within 0.0005 ft (`older_geometries_give_the_66_layout`).
  The 7.0 check passed on 42 bridges from six file pairs, including
  the three single faces (`older_geometries_give_the_native_layout`). The earlier
  7.0 trial also matched 28 bridges from two geometries prepared by both older releases.
- Solves: 72 h of diffusion wave at 5 s on the bridges alone (as `dwbr` below, with this engine's
  faer build), each compared with the solve on the complete 7.0.2 file by `harness/compare.py`. These
  compare the engine with itself, not with HEC-RAS.

| File | Largest water-surface difference | Remarks |
|---|---|---|
| 7.0.2, all six tables removed | 0 | every series bitwise, except that the cell lists of `2D Bridges` leave out the cells the sections only touch |
| 6.6 | 0 | every series bitwise, except for the order of the cells in some `2D Bridges` lists; the file's 1D placeholder groups (`GeomPreprocess`, `Cross Sections`) are those of 7.0.2, because HEC-RAS 6.6 stopped on this derivative before it kept them |
| 6.4.1 | 0.0066 ft | flows within 8e-5 relative; the rating family of one bridge differs between the versions; the land-cover table is that of 7.0.2 |
| 7.0.2 with the `2DBR Faces` of 6.6 | 0.33 ft | why the engine does not use them |

## Native bridge comparisons

**The 6.6 route remains experimental.** The single-face and both shifted cases
passed L2 over 72 hours. The aligned case missed L2 on 13 of 24,718 cells with
both Intel and Rust math. Its shorter 52-hour controls passed at both step sizes.
The same four 72-hour grades hold when deriving layouts from 6.4.1 files and
comparing against 6.6. All four comparisons against 6.4.1 itself missed L2.

These runs use the public BaldEagleCrkMulti2D p05/g03/u02 example on Windows,
in US survey feet (NAD83 Pennsylvania North) and cfs. We retained the seven mode-32
bridges, removed the four other connections and the land-cover calibration region,
and disabled breaches. Each main case ran 72 hours of diffusion wave at 5 seconds
with 10-minute Base Output and 1-minute hydrographs. Native HEC-RAS ran through
RAS Commander with geometry preprocessing on one core unless specified. The engine ran with
`--solver faer --ruleset 6.6 --allow-unqualified-feature geometry.2d_bridges`
on one thread, using the release build and Intel math library.

`harness/compare.py` graded the result HDFs without changing its tolerances.
The first four rows compare 6.6 files against 6.6. The next four show how the
6.6 rules differ from native 6.4.1 on its own files. Rows 9 to 12 compare the
same 6.4.1-input solves with the corresponding 6.6 references. Four additional 6.6 controls follow.
One repeats the full aligned case with Rust math. Three use the 52-hour runs
with bridge output at every 5 or 10 s step and Intel math, retaining the native
10-minute Base Output. A miss means the strict L2 gate failed. The denominator
for bitwise matches is the number of native result datasets.
The 6.4.1 references have two fewer datasets and a three-column bridge record
where 6.6 writes six. No native dataset is missing.

All differences are absolute maxima unless marked relative. **Flow** is the
harness metric. It includes `Face Flow`, populated by 6.4.1 and zero in 6.6.
**Bridge Q** separately compares the first `Structure Variables` column on all
seven bridges at all 4,321 one-minute rows (37,441 or 18,721 rows in the 52-hour controls). **Selected Q** restricts that maximum
to the three single faces in the short-span case or to Railroad Bridge otherwise.
An L2 grade does not certify those extra columns.

| Input / native | Case | Grade | Bitwise | Max WSE (ft) | Max flow (cfs) | Max bridge Q (cfs) | Selected Q (cfs) |
|---|---|---|---:|---:|---:|---:|---:|
| 6.6 / 6.6 | Aligned | miss | 106/216 | 0.01568603515625 | 0.025390625 | 1075.85546875 | 0.572265625 |
| 6.6 / 6.6 | Short spans | L2 | 112/216 | 0.000732421875 | 0.005859375 | 4.271484375 | 4.271484375 |
| 6.6 / 6.6 | One shared | L2 | 105/216 | 0.006103515625 | 0.0546875 | 336.2734375 | 0.66796875 |
| 6.6 / 6.6 | Ten shared | L2 | 108/216 | 0.00372314453125 | 0.0283203125 | 229.828125 | 0.1064453125 |
| 6.4.1 / 6.4.1 | Aligned | miss | 41/214 | 9.26922607421875 | 13036.78515625 | 543.25 | 322.8515625 |
| 6.4.1 / 6.4.1 | Short spans | miss | 25/214 | 12.18212890625 | 13489.3603515625 | 12820.619247436523 | 12820.619247436523 |
| 6.4.1 / 6.4.1 | One shared | miss | 37/214 | 9.26922607421875 | 13037.73828125 | 537.44140625 | 330.953125 |
| 6.4.1 / 6.4.1 | Ten shared | miss | 32/214 | 11.6910400390625 | 13037.642578125 | 17799.7783203125 | 17799.7783203125 |
| 6.4.1 / 6.6 | Aligned | miss | 73/216 | 0.01568603515625 | 0.025390625 | 1075.85546875 | 0.572265625 |
| 6.4.1 / 6.6 | Short spans | L2 | 106/216 | 0.000732421875 | 0.005859375 | 4.271484375 | 4.271484375 |
| 6.4.1 / 6.6 | One shared | L2 | 78/216 | 0.006103515625 | 0.0546875 | 336.2734375 | 0.66796875 |
| 6.4.1 / 6.6 | Ten shared | L2 | 87/216 | 0.00372314453125 | 0.029296875 | 229.828125 | 0.1064453125 |
| 6.6 / 6.6 | Aligned, Rust math | miss | 106/216 | 0.01568603515625 | 0.025390625 | 1075.85546875 | 0.572265625 |
| 6.6 / 6.6 | Aligned, 52 h, 5 s | L2 | 125/216 | 0.00018310546875 | 0.0 | 0.743896484375 | 0.12060546875 |
| 6.6 / 6.6 | Aligned, 52 h, 10 s | L2 | 136/216 | 0.00018310546875 | 0.0 | 0.71875 | 0.1025390625 |
| 6.6 / 6.6 | Ten shared, 52 h, 5 s | L2 | 123/216 | 0.00018310546875 | 0.0 | 1.7584228515625 | 0.017333984375 |

On the aligned 72-hour case with Intel math, the largest bridge discharge
difference occurred at Highway 150 at 56 h 24 min. The two discharges differed
by 1,075.85546875 cfs at that instant, while the peaks were 31,582.68945 cfs
native and 31,582.77148 cfs in the engine. The signed headwater errors at that instant were
+0.38037 ft in native and -0.41481 ft in the engine. The 52-hour controls end before this difference appears.
On the shifted bridges the largest overall discharge differences also occurred
at Highway 150. On Railroad Bridge itself they were below 0.67 cfs in both cases.

A native 6.6 control with two cores took 1,205 s against 2,335 s on one core.
It graded L2 (129/216 datasets bitwise). All 24,718 cells were within 0.01 ft,
with zero over, maximum and p99.99 both 0.00006103515625 ft, volume gap
2.24182e-7% and maximum flow difference 0.001953125 cfs. The largest net bridge
discharge difference was 0.57421875 cfs. The engine's larger difference remains
unresolved.

The within-tolerance percentage and outlier count use each physical cell's largest
absolute WSE difference over 433 Base Output rows (313 in the 52-hour controls).
A NaN mismatch also counts as an outlier. The p99.99 column gives the 99.99th
percentile of all finite absolute WSE differences across cells and saved times.
The volume gap compares volume-accounting errors as a percentage of inflow.
Times are native unsteady computation and engine `total_s` on a shared workstation
with other jobs running.

| Input / native | Case | Within 0.01 ft | Over / cells | p99.99 (ft) | Volume gap (%) | Wet/dry disagreements | Time (s), native / engine |
|---|---|---:|---:|---:|---:|---:|---:|
| 6.6 / 6.6 | Aligned | 99.94741% | 13/24718 | 0.0009765625 | 2.0846904e-06 | 0 | 2335 / 1292.26 |
| 6.6 / 6.6 | Short spans | 100.00000% | 0/24718 | 6.1035156e-05 | 5.823472e-07 | 0 | 2632 / 1316.63 |
| 6.6 / 6.6 | One shared | 100.00000% | 0/24718 | 0.00036621094 | 1.5598273e-06 | 0 | 2186 / 1208.40 |
| 6.6 / 6.6 | Ten shared | 100.00000% | 0/24718 | 0.00036621094 | 1.8716426e-06 | 1 | 2336 / 1323.19 |
| 6.4.1 / 6.4.1 | Aligned | 67.01189% | 8154/24718 | 0.20202637 | 0.00069208037 | 997 | 1967 / 1212.78 |
| 6.4.1 / 6.4.1 | Short spans | 64.06263% | 8883/24718 | 0.85021013 | 0.00056878446 | 4082 | 2148 / 1236.86 |
| 6.4.1 / 6.4.1 | One shared | 67.10090% | 8132/24718 | 0.21525334 | 0.0006804323 | 1025 | 1970 / 1145.54 |
| 6.4.1 / 6.4.1 | Ten shared | 63.31014% | 9069/24718 | 4.1312866 | 0.00065766215 | 27116 | 1991 / 1220.58 |
| 6.4.1 / 6.6 | Aligned | 99.94741% | 13/24718 | 0.0009765625 | 2.0636108e-06 | 0 | 2335 / 1212.78 |
| 6.4.1 / 6.6 | Short spans | 100.00000% | 0/24718 | 6.1035156e-05 | 5.823472e-07 | 0 | 2632 / 1236.86 |
| 6.4.1 / 6.6 | One shared | 100.00000% | 0/24718 | 0.00036621094 | 1.5466291e-06 | 0 | 2186 / 1145.54 |
| 6.4.1 / 6.6 | Ten shared | 100.00000% | 0/24718 | 0.00042724609 | 1.7115128e-06 | 1 | 2336 / 1220.58 |
| 6.6 / 6.6 | Aligned, Rust math | 99.94741% | 13/24718 | 0.0009765625 | 2.037277e-06 | 0 | 2335 / 933.80 |
| 6.6 / 6.6 | Aligned, 52 h, 5 s | 100.00000% | 0/24718 | 6.1035156e-05 | 2.6407468e-08 | 0 | 1171 / 679.23 |
| 6.6 / 6.6 | Aligned, 52 h, 10 s | 100.00000% | 0/24718 | 6.1035156e-05 | 1.5816571e-07 | 0 | 611 / 437.39 |
| 6.6 / 6.6 | Ten shared, 52 h, 5 s | 100.00000% | 0/24718 | 6.1035156e-05 | 5.3551033e-08 | 0 | 1118 / 676.53 |

The stage maxima below use the two remaining common columns of `Structure Variables`.
The release build reported omitted external DSS, detailed and connection output
requests (exit 4). All comparisons use completed HDF results.

| Input / native | Case | Max relative flow | Max HW (ft) | Max TW (ft) | Shape or type differences |
|---|---|---:|---:|---:|---:|
| 6.6 / 6.6 | Aligned | 3.9249722e-06 | 0.014648438 | 0.024536133 | 0 |
| 6.6 / 6.6 | Short spans | 3.5325381e-06 | 0.0013427734 | 0.00042724609 | 0 |
| 6.6 / 6.6 | One shared | 2.4633049e-06 | 0.0078735352 | 0.013671875 | 0 |
| 6.6 / 6.6 | Ten shared | 1.1171294e-06 | 0.0044555664 | 0.0076293945 | 0 |
| 6.4.1 / 6.4.1 | Aligned | 1 | 2.0321045 | 1.0646362 | 51 |
| 6.4.1 / 6.4.1 | Short spans | 1 | 3.5344238 | 3.3922729 | 105 |
| 6.4.1 / 6.4.1 | One shared | 1 | 2.029541 | 1.0638428 | 63 |
| 6.4.1 / 6.4.1 | Ten shared | 1 | 3.3671875 | 4.4606323 | 75 |
| 6.4.1 / 6.6 | Aligned | 3.9249722e-06 | 0.014648438 | 0.024536133 | 66 |
| 6.4.1 / 6.6 | Short spans | 3.5325381e-06 | 0.0013427734 | 0.00042724609 | 12 |
| 6.4.1 / 6.6 | One shared | 2.5050558e-06 | 0.0078735352 | 0.013671875 | 54 |
| 6.4.1 / 6.6 | Ten shared | 1.2030624e-06 | 0.0044555664 | 0.0076293945 | 42 |
| 6.6 / 6.6 | Aligned, Rust math | 3.7728415e-06 | 0.014648438 | 0.024536133 | 0 |
| 6.6 / 6.6 | Aligned, 52 h, 5 s | 0 | 0.00012207031 | 0.00012207031 | 0 |
| 6.6 / 6.6 | Aligned, 52 h, 10 s | 0 | 6.1035156e-05 | 0.00018310547 | 0 |
| 6.6 / 6.6 | Ten shared, 52 h, 5 s | 0 | 0.00048828125 | 0.00024414062 | 0 |

## Evidence

BaldEagleCrkMulti2D p05/g03/u02 derivatives, HEC-RAS 7.0.2 Linux (Wine executor SIF) on one
core through RAS Commander (`RasExecutionRequest`, preprocess `rebuild`), graded with
`harness/compare.py` against the release build (oneMKL):

| Fixture | Change from stock | Equation | Result |
|---|---|---|---|
| `dwbr` | four mode-1 connections removed, two active breach records off, one core | DW | L2: 114/236 bitwise, WSE within 0.00055 ft (100% of cells within 0.01 ft), flows within 3.6e-7 relative, volume gap 2.0e-4 acre-ft (1.1e-7 %), no wet/dry disagreement; bridge drag within 3e-4 of native (peak 53.6) |
| `swebr` | as `dwbr` | SWE-ELM | Not at parity: 98/236 bitwise; 99.976% of cells within 0.01 ft, six cells above it at one wetting front (rows 280 to 282, max 1.76 ft at cell 11065, about 19,000 ft from the nearest bridge deck); flows within 6.4e-5 relative; volume gap 3.1e-3 acre-ft (1.6e-6 %). Bridge rows: stages within 0.008 ft, drag within 0.19 (peak 43), Error HW within 0.007 ft |

Native drag and error rows (4,321 one-minute rows per bridge) establish the reset rule (no live
controller below the zero-flow stage on any of the seven bridges, DW or SWE-ELM) and the direct
lookup (the first engagement of Highway 120, Highway 150 Lowe and Railroad Bridge occurs with
the tailwater below the lowest submerged curve). With the previous maximum rule the `dwbr` grade
was 0.136 ft WSE (Highway 120 engaging one minute late).

On SWE-ELM the controller engages a little faster than native with the diffusion-wave gains
(Highway 120's first live row: drag 1.228 against 1.193). Rate smoothing 0.01, or gains of 1,
fit no better over the seven bridges, so the SWE-ELM gains and update timing stay unestablished.
Two SWE-ELM writer rules came from this fixture. With opted-in 2D bridges, a dry imposed-flow
face's ghost cell is floored at the face invert, as normal-depth faces already were (Upstream
Inflow ghost cells 26145 and 26175 to 26177 were 0.8 to 12.3 ft low). Without bridges the ghost
keeps the boundary cell's stage: on Kalamazoo p52 (SWE-ELM, no bridges) the floor took the grade
against HEC-RAS 7.0.2 from 0.0251 ft to 0.0325 ft WSE (77 to 65 of 126 datasets bitwise), so it
is not applied there. On every SWE-ELM plan, after a combined warm-up the first row reports the
imposed inflow (499.99997 cfs), as the diffusion-wave writer does.

## Stock p05

Stock p05 (and `swenb`, the stock geometry with the breach records off) still refuses: the
three levees are weir-equation overflow connections (`Use 2D for Overflow = 0`) and Sayers Dam
is a gated connection with 2D overflow, all under SWE-ELM, which `geometry.same_mesh_connection`
covers only with mesh overflow and without gates. The stock plan also carries active breach
records for a `Dam` that g03 lacks and for a 1D station (Lock Haven 81454) outside it.

On diffusion wave the full structure set runs. `dwnb` is the stock g03 geometry (7 bridges, 3
weir-equation levees, gated Sayers Dam with mesh overflow) with the breach records off and the
equation set switched to diffusion wave; `dwweq` also switches Sayers Dam to an ungated
weir-equation connection. Both have their own one-core HEC-RAS 7.0.2 reference; the grades are
in [same-mesh connections](same-mesh-connections.md#weir-equation-overflow).
