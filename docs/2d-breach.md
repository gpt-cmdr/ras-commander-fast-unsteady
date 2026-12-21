# Structure breaches

`--allow-unqualified-feature plan.breach` covers two routes: breaches of SA/2D connections in 2D
plans (below) and [1D inline and lateral structures](#1d-inline-and-lateral-structures). Both read
the same executable record of the boundary sidecar and grow the opening by the same rules
([growth of the opening](#growth-of-the-opening)). Without the opt-in an active breach is refused
under `plan.breach`.

## Breaches of SA/2D connections

The opt-in admits breaches of SA/2D connections on fixed-step HEC-RAS 7.0 plans without 1D reaches. Three kinds of connection can breach on diffusion wave; SWE-ELM takes the storage-to-2D breach only ([SWE-ELM](#swe-elm)):

| Connection | Further opt-in | Equation sets |
|---|---|---|
| Storage area to 2D area | none | diffusion wave, SWE-ELM |
| Inside one 2D area (same mesh) | `geometry.same_mesh_experimental` | diffusion wave |
| Between two 2D areas (two mesh) | none | diffusion wave |

## Breach records

The boundary sidecar decides which connections breach. Each record is bound to a structure by its hydraulic node, and a plan may hold several records. On HEC-RAS 7.0.2 a record without a name in `Plan Data/Breach Data` still breaches (BaldEagle p18 with the p19 Dam record), and a name without a record has no effect (BaldEagle p04 with one levee record). The engine follows the same rule. It refuses a record that no modelled connection holds, and a connection named twice.

A supported record is user-entered, with a piping failure, a water-surface trigger and the default growth ratio. The formation table may have 2 to 21 points from (0, 0) to (1, 1), with time increasing and progress never falling; it is read linearly between points.

Refused: overtopping failures, other triggers and growth controls, Courant time steps, gridded rain, 1D reaches, a same-mesh or two-mesh breach on SWE-ELM, more than one breach on SWE-ELM, and a breach beside a same-mesh culvert or weir-equation overflow.

## The opening

The breach starts in the first step whose starting head water reaches the trigger. The pipe grows evenly up and down from its centre. Once its bottom is at the final invert, only its top rises, at the full rate, so it stays square (derived BaldEagle p03: bottom 590 ft, width 75.4954 ft, top 665.4954 ft). When the top reaches the head water the pipe collapses, and the breach widens as a trapezoid. The rate of growth is that of the larger of the final width and the final height ([growth of the opening](#growth-of-the-opening)).

A rejected step does not advance the breach.

### Growth rules

The rules below were replayed on the `Breaching Variables` rows of HEC-RAS 7.0.2 results of
BaldEagleDamBrk. Width, bottom, side slope and top match bit for bit on every row of the 1D plans
p02, p03, p08 and p11 and of 2D p15 (inline structures, piping), except one pipe top of p03 that is
one float32 step off. Width and bottom match on every row of 2D p17 (lateral structure,
overtopping).

- **Start.** The breach starts at the beginning of the first step whose starting headwater is at or
  above the trigger. It never starts in the first step of the run, even when the starting stage is
  at the trigger. In a 1D plan only the accepted stage at the start of the step counts, not a later
  iterate of the same step.
- **Width.** The progression table (2 to 21 points) gives the fraction of the final size, which is
  the larger of the final width and the final height (crest at the breach station minus final
  bottom). The last interval is extended past the formation time and the width is capped at its
  final value. An opening taller than wide therefore reaches its full width early while the bottom
  keeps falling. Two derived plans with a breach 12 ft wide and 65 ft tall show this rule (below);
  no stock BaldEagle breach is taller than wide. The SA/2D routes use the same rule without a native
  comparison.
- **Piping.** The pipe grows evenly about its starting elevation until the bottom would pass the
  final bottom. From then on the bottom stays and the top is the final bottom plus the growth. The
  pipe opens when its top reaches the headwater. The bottom and the side slopes then reach their
  final values at a constant rate over the rest of the formation time.
- **Overtopping.** The bottom falls from the crest as fast as the opening grows, and the side
  slopes have their final value from the start.

## Piping flow

The pipe is an orifice, blended into a weir when the head over the bottom is less than 1.25 pipe heights. The weir coefficient is corrected first (ogee ratio and submergence factor), then scaled by the opening width and the head to the 1.5 power. With this order all 38 piping rows of BaldEagle p19 (minutes 1835 to 1872) match the HEC-RAS 7.0.2 Breach Flow bit for bit. The same law, given the reported stages, matches all 113 piping rows of derived p18 to 1.4e-7.

A broad crest takes no ogee correction. On derived p04 with the Upper Levee breach slowed to 40 hours, the rows with a weir part give a free factor of 1 to 1e-4, with a dry tail water. Under a wet tail water the broad-crested submergence factor applies, an assumption that no HEC-RAS result covers.

## Storage area to 2D

The solver carries trigger and pipe-collapse state with the accepted hydraulic step. It adds the transfer to pool outflow. The pipe discharges to one 2D perimeter face, the one that holds the breach station, however wide the pipe is: on derived p04 (breach station 5700, 14 ft from a face point) the next face takes nothing until the collapse, at a width of 70 ft. The open breach discharges to every face it crosses. During active breach flow it rebuilds the pool and connection assembly if the elevation correction reaches the configured storage-area tolerance. The iteration requires a 1D theta of 1. After collapse, the weir series includes the open breach's effective head and flow-weighted submergence.

As for every storage-to-2D pool run, breach or not, the plan's `Error Percent` adds positive net pool release to the starting mesh volume and external inflow. The release comes from the reported `SA Starting` and `SA Final` volumes. The acre-foot error uses the system balance.

- **Breach face total.** The breach transfer and the other transfers of its receiving face (on p19, two gate openings) are totalled in float32: breach first, then gate openings, then crest spans. That total is the native segment flow; applying the transfers separately in double precision is not.
- **Open breach.** The trapezoid is cut into the level crest span that holds the breach station: each side slope runs from the crest down to the breach bottom and is clipped where it rises out of the water. Every half-face piece adds to one running float32 discharge and one running flow area, in station order. Fed the native stages, this form matches 644 to 645 of the 646 fully formed open rows of p19 (side slope 0.5) on the native flow area; a cut taken from the water surface instead matches 197. In the full run 636 of 646 fully formed rows match bit for bit.
- **Limit.** The full cut must lie within one level crest span (station plus or minus the final half-width and the final side slope over the crest height).

## Same mesh

- **Trigger.** The water surface in the head-water cell of the face interval that holds the breach station. On derived p04 the levee's head water falls along the crest, and only the cell stage gives the native start time.
- **Piping, with a gate.** The pipe moves water between the two cells of that interval, beside the gate transfer and relaxed with it. It is evaluated again in every outer iteration, at 0.9 of that iteration's heads and 0.1 of the step's starting heads. Its heads are the connection's face-point stages interpolated to the breach station. `Breaching Variables` reports the stages at the first face point of the interval instead.
- **Piping, without a gate.** HEC-RAS 7.0.2 reports the pipe's flow in `Breaching Variables`, Total Flow and the segment flow, but moves no water with it. On derived p04 with a slowed Upper Levee breach, every cell water surface and face velocity equals the run without the breach, bit for bit, until the pipe has collapsed, while up to 35 cfs is reported. The engine does the same.
- **Collapse.** The step in which the pipe reaches the head water carries no breach flow.
- **Open breach.** From the next step the opening is cut into the crest profile, and the affected mesh faces take new crest tables by the knot rule of [same-mesh connections](same-mesh-connections.md#method). The faces then carry the breach flow with the ordinary diffusion-wave equations. A step reads the opening the step before ended with, and reports its own. The crest does not have to be level: each side runs up until it meets the crest.
- **Lowered cell beds.** When the opening cuts a connection face below the bed of a cell beside it, HEC-RAS 7.0.2 takes the cut as that cell's bed. The cell's volume table slides down by the difference at an unchanged water surface, so the run gains that water: 3.56 and 66.41 ac-ft at two steps of derived p03. The output row of the step that ends with the opening counts it already. Beds never rise again.
- **Faces of a lowered cell.** On every face of the cell the depth of the higher water counts from its lowered bed, while the drop to the other cell stays the one between the two original beds. Face tables do not change. This rule was read off the volume balance of the six cells beside the p03 breach over 582 steps of 30 s. The median residual is 0.02 to 0.15 cfs and the 90th percentile at most 0.37 cfs. Other forms of the rule left residuals of 57 to 223 cfs.
- **Reported flow.** Breach Flow of an open breach is the sum over the cut faces, without gate flow. Where the water also covers crest beside the opening, only the part of the face's flow area inside the opening counts (an assumption).

## Two mesh

- **Piping.** The pipe flow is evaluated once per step from the starting stages, interpolated to the breach station, and is booked with the gate flow.
- **Open breach.** The sides and bottom of the cut are further crest pieces with the breach's weir coefficient. They split at the same stations as the crest and take the same water lines and submergence.
- **Limits.** The crest must be an ogee, level over the full cut. The run stops on reverse flow through the breach, or when water tops the crest beside an open breach; no HEC-RAS result has been compared with either.

## Reported totals

- **Piping.** Total Flow is Weir Flow plus Gate Flow plus Breach Flow. The segment that holds the breach station carries the pipe flow.
- **After collapse.** Total Flow is Weir Flow plus Gate Flow, and Weir Flow includes Breach Flow.
- **Structure stages.** A connection that can breach reports the stages of the cells at the breach station, before the breach as well.
- **Columns.** `Breaching Variables` holds NaN until the breach starts. Top Elevation is NaN after collapse.

## Face velocity

A face that takes the flow of a storage-to-2D or two-mesh connection reports that flow over the connection's flow area on the face, capped at the velocity of the critical section ([connection velocity](same-mesh-connections.md)). Two rules of the breach face were read off HEC-RAS 7.0.2:

- **The pipe has no area.** A flowing pipe adds its flow to the face but not its area. On derived p04 the two last piping rows of the dam's breach face (28.75 h) report 25.06 and 28.67 ft/s, the critical velocity of the face flow; counting the pipe area gave 24.55 and 24.48 ft/s.
- **Head-water faces of a two-mesh breach.** On the head-water side, a face that holds gates reports zero while no breach flows through it, as before. Once the open breach is wet on it, it reports the segment flow (breach and gates) over the area of the breach and crest pieces on the face, without the gate area. On p18 this is the `Breach Flow Area` exactly; the engine had reported zero there. The tail-water face counts the gate area as well, as before.

With both rules the breach faces match: on p04 every face velocity is within 0.0031 ft/s of HEC-RAS 7.0.2 (24.8 against 31.3 ft/s before), and on p18 within 0.01 ft/s on every output row (0 against 21.7 ft/s before). One p18 row of HEC-RAS still reports the floor of the critical-section rule on the head-water breach face.

## Parity

Each row compares one run of the engine (oneMKL, one thread, Linux) with its own one-core HEC-RAS 7.0.2 result, over all output rows of the event (72 hours, 60 hours on p02). The plans are derived from BaldEagleCrkMulti2D: infiltration and calibration regions are removed where the stock plan has them, and the breach triggers are set so that the breach fires. L2 is water surface within 0.01 ft, flow within 1e-3 relative, volume within 0.1 percent and no wet/dry mismatch beyond 0.01 ft. No breach run reaches L1.

| Breach | Plan | Output | Bitwise datasets | Max dWSE | Max connection flow difference | Result |
|---|---|---|---|---|---|---|
| Same mesh, gated dam | p03, Sayers Dam | stock | 69 of 147 | 0.0088 ft (before the breach) | 3.6 cfs (9.8e-6) | L2 |
| Same mesh, gated dam | p03, Sayers Dam | every 30 s step | – | 0.0250 ft (before the breach; 14 of 5,281 rows above 0.01 ft) | 19.4 cfs (5.3e-5) | L2 fail |
| Same mesh, ungated levee | p04, Upper Levee | stock | 146 of 274 | 0.0039 ft | 0.11 cfs (2.8e-5) | L2 |
| Same mesh, ungated levee, formed over 40 h | p04, Upper Levee | every 20 s step | – | 0.0831 ft (8 rows above 0.01 ft) | 15.1 cfs (9.4e-3) | L2 fail |
| Same mesh, ungated levee, beside a storage-area dam | p02, Upper Levee | stock | 124 of 274 | 0.1653 ft (12 of 721 rows above 0.01 ft) | 281 cfs (2.9e-3) on the dam, which does not breach, and 385 cfs (1.7e-2) on one of its segments; levees 0.2 cfs (1.7e-5) | L2 fail |
| Storage area to 2D, beside three levee connections | p04, Dam | stock | 141 of 274 | 0.0004 ft | 1.1 cfs (6.2e-5) | L2 |
| Storage area to 2D | p19, Dam | every 20 s step | 47 of 139 | 0.1113 ft | 2.2 cfs (2.3e-5) | L2 fail |
| Two mesh | p18, Dam | stock | 105 of 205 | 0.0031 ft | 66.4 cfs (2.2e-4) | L2 |
| Two mesh | p18, Dam | every 20 s step | 105 of 205 | 0.0559 ft (2 of 6,841 rows above 0.01 ft) | 55.0 cfs (1.8e-4) | L2 fail |

The levee runs also need `geometry.same_mesh_crest_above_last_knot`, because faces beside the breach are read above their last knot. The p03 run does not: only the cut face is, by up to 39 ft, and [a cut face is not stopped](same-mesh-connections.md#method).

The grade does not cover the stage columns of `Breaching Variables`. On p03 the tail water reported there, at the breach station, is up to 0.21 ft off before the breach (27 of 433 rows above 0.01 ft), while the tail-water cell itself is within 0.0081 ft. That face-point stage at low flow is not explained.

The p02 miss is not in the breach. The levee breach starts in the same minute (2269) as in HEC-RAS, and its flow stays within 0.22 cfs of up to 12,916 cfs. The difference is at the dam, earlier in the run:

- **Minutes 1355 to 1395.** One spillway segment stopped flowing back into the pool half an hour earlier. From minute 1354 its flow swings by up to 300 cfs between one-minute rows in HEC-RAS 7.0.2 itself (1,274 to 759 cfs) and in the engine alike, while the pool rises evenly; the two swing out of phase. Over the 250 minutes before, engine and HEC-RAS agree on the dam's flow to about 2 cfs. Here they separate, by up to 476 cfs on that segment and 430 cfs on the dam with one-minute output, and from minute 1397 on they agree within 3 cfs. Nine of the twelve rows and the 0.1653 ft belong to this transient, all at or beside the cell at the dam's toe.
- **Three single rows.** Minutes 90, 105 and 340 have one cell each, at most 0.0120 ft off.
- **One reported stage.** In one row the tail water of a dry Lower Levee segment differs by 0.438 ft, with no difference in flow.

Output at every step shows transients that stock output steps over, so a run can pass L2 at the stock interval and fail at the step interval. `plan.breach` therefore stays an opt-in.

In the 40-hour levee breach all eight rows come from one transient, two steps after the pipe collapses, when the tail-water cell of the cut face takes water for the first time. On steps 6989 and 6990 HEC-RAS moves 17.6 percent more and then 12.7 percent less water through the cut face than the engine does from the same starting stages. Both take the same number of inner and outer iterations on those steps (4 and 1, then 3 and 1), so the difference is in the face's flow on its first wet step, not in the convergence. The cause is not known.

## Steps that reach the iteration limit

On derived p02 one spillway segment of the dam flows back into the pool from minute 1074 to minute 1323. The mesh cell at its toe then gives back all the water it can, and its stage alternates from one step to the next. Between steps 6970 and 7724 every other step reaches HEC-RAS's limit of 21 solves, with a correction of up to 0.045 ft still left on that cell. The accepted stage then depends on how many solves each outer iteration takes, so the engine has to iterate the way HEC-RAS does. These rules were read off the HEC-RAS 7.0.2 iteration records and stages of this run:

- The water the cell can give is its volume at the start of the step plus the inflow through its other faces, counted again at each outer iteration.
- An outer iteration on a local grid runs like one on the full mesh: it solves with the storage slopes of the stages reached until the volume residual is in tolerance. At step 7232 the toe cell crosses a knot of its volume table, and HEC-RAS takes one solve more there than with the slope of the first solve.
- When the cells that still move call for a grid under 30 percent of the one in use, that smaller grid takes over. It stays inside the grid in use, and the flow through a face that grid had cut stays as it was. With one grid for the whole step, the first differences from HEC-RAS appear on the faces five and six cells from the toe cell, the edge of such a smaller grid, and grow to 2.7 ft elsewhere within two hours.

The last two rules apply to every diffusion-wave run.

When the first change of grid happens is only partly known. From the third local outer iteration on, the rule gives the HEC-RAS grid on all 372 steps that could be tested. At the second one HEC-RAS keeps its first grid on some steps where the engine already changes: 152 of 501 tested. No condition that was tried separates them all. A version that did not change at the second iteration gave the same water-surface and dam-flow differences on p02, and larger ones in face velocity (9.1 against 4.0 ft/s at the worst face).

## Remaining difference on p19

While the open breach widens on BaldEagle p19 (82 one-minute rows from collapse to full width), the native flow area differs from every tested construction by up to 0.035 ft2, about 1e-5 relative. That is the size of one float32 station step times the depth. The geometry columns (bottom width, bottom elevation, side slopes) and the headwater stage match native bit for bit on those rows, so the difference is in the area arithmetic, not its inputs. Tested and rejected on the 82 rows, each fed the native stages and geometry:

- orderings of the corner, slope, clip and total arithmetic: at most 4 rows;
- the crest cut: 1 row; float64 pieces or stations taken relative to the breach centre: at most 2;
- the geometry of the previous or the next row (a lagged widening clock): 0;
- every combination of up to 2 float32 ulps on the width, the bottom and the side slope: 7 rows, with no offset fitting more than 2, so the stored geometry is not a rounded copy of a finer one.

The run carries this difference forward, and at 70.5 hours one cell's convergence test takes one more outer iteration than HEC-RAS. That transient gives the peak water-surface difference: 0.010437 ft against the stock output and 0.111267 ft against the run with 20-second output, above the 0.01 ft L2 limit. There are no wet/dry mismatches and the result is otherwise within 1e-4 ft until 62.5 hours.

## SWE-ELM

The SWE-ELM pool route uses the same breach state and laws. One rule differs. The breach tail water is the perimeter face stage of the last accepted hydraulic sweep, not a stage rebuilt from the step's starting cells. With the diffusion-wave rule the open-breach flow was about 3 cfs off in 95,000 and the water surface 0.2234 ft off; with the sweep stage the flow is within about 0.1 cfs.

Graded on derived BaldEagleDamBrk p19 with the SWE-ELM equation set and the stock piping breach, 72 h, against a one-core HEC-RAS 7.0.2 run (one core, oneMKL, Linux):

| Measure | Value |
|---|---|
| Level | fails L2 on water surface |
| Water surface, max difference | 0.0718 ft |
| Flow, max relative difference | 7.2e-6 |
| Volume gap | 1.1e-5 % of basis |
| Wet/dry disagreements | 0 |
| Bitwise datasets | 49 of 139 |

The breach hydrograph is bitwise through minute 1872, the end of piping. The cause of the rest is the widening difference above: its 0.035 ft2 changes the outer iteration count of 326 of 12,961 steps, and those steps show as short spikes at a few cells. 23 cells ever differ by more than 0.01 ft, and 99.9 % of cell values after the breach starts are within 0.0006 ft. About 1,500 float32 forms of the widening edges were fed the native stages; the best matched 210 of 328 edges, no better than chance. `plan.breach` stays an opt-in on both equation sets until that form is known.

The same plan with the breach off is L2 (the storage-connection gate row in [known gaps](known-gaps.md#major-gaps)).

On SWE-ELM the storage-to-2D connection may stand beside same-mesh connections that overflow through the mesh (`geometry.same_mesh_experimental`). BaldEagleDamBrk p01 has that form: the Dam from its storage area beside three levees. Its breaches off and calibration regions removed, the run follows HEC-RAS 7.0.2 (one core, 72 h native) for 17.7 hours: water surface within 0.0043 ft and the Dam's flow identical, up to 2,388 cfs. The levees carry no water in that time, so their overflow beside a storage connection is not graded. At hour 17.8 the tail water rises above the Dam's ogee crest, and the run stops there, because a submerged storage crest is not computed on SWE-ELM. The crest law that matches diffusion wave does not carry over: with it the run ended 6.28 ft off, with up to 25 percent of the Dam's flow, starting in the row where the crest submerges, so it is not offered. With its breach records p01 also needs the levee breach below.

A same-mesh breach does not run on SWE-ELM. The SWE-ELM step reads the face and cell tables of the mesh as they were built, for the whole run; a breach inside the mesh needs crest tables that are cut as the opening grows and cell beds that are lowered, as on diffusion wave. Stock BaldEagleDamBrk p01 (the Dam breach from its storage area and an Upper Levee breach inside the mesh, SWE-ELM) is therefore refused under `plan.breach`.

## Growth of the opening

The rules below were replayed on the `Breaching Variables` rows of HEC-RAS 7.0.2 results of
BaldEagleDamBrk. Width, bottom, side slope and top match bit for bit on every row of the 1D plans
p02, p03, p08 and p11 and of 2D p15 (inline structures, piping), except one pipe top of p03 that is
one float32 step off. Width and bottom match on every row of 2D p17 (lateral structure,
overtopping).

- **Start.** The breach starts at the beginning of the first step whose starting headwater is at or
  above the trigger. It never starts in the first step of the run, even when the starting stage is
  at the trigger. In a 1D plan only the accepted stage at the start of the step counts, not a later
  iterate of the same step.
- **Width.** The progression table (2 to 21 points) gives the fraction of the final size, which is
  the larger of the final width and the final height (crest at the breach station minus final
  bottom). The last interval is extended past the formation time and the width is capped at its
  final value. An opening taller than wide therefore reaches its full width early while the bottom
  keeps falling. Two derived plans with a breach 12 ft wide and 65 ft tall show this rule (below);
  no stock BaldEagle breach is taller than wide. The storage-to-2D route uses the same rule without
  a native comparison.
- **Piping.** The pipe grows evenly about its starting elevation until the bottom would pass the
  final bottom. From then on the bottom stays and the top is the final bottom plus the growth. The
  pipe opens when its top reaches the headwater. The bottom and the side slopes then reach their
  final values at a constant rate over the rest of the formation time.
- **Overtopping.** The bottom falls from the crest as fast as the opening grows, and the side
  slopes have their final value from the start.

## 1D inline and lateral structures

A 1D finite-difference plan without 2D areas runs with a breach under
`--allow-unqualified-feature plan.breach`. Each executable record must bind to an inline or a
lateral structure by its hydraulic node, and a record that binds to none refuses the plan.

| Structure | Admitted form | Refused |
|---|---|---|
| Inline | Ogee crest, sluice gates with prescribed openings, piping or overtopping | Rules, navigation, elevation-controlled or observed gates, user gate curves, culverts, a final breach that reaches a gate bay or the end of the crest |
| Lateral | Plain weir with a fixed coefficient into a storage area, overtopping | Gates, culverts, Hager coefficients, a receiver that is not a storage area, piping |

Time triggers, growth ratios other than the default, unequal side slopes and breach repair are
refused for both.

The pipe flow is the orifice law with the headwater energy, blended into a weir below 1.25 pipe
heights, as on the storage-to-2D route. An open breach is cut into the crest and replaces that part
of it: the weir law of the structure integrates over the cut crest with the breach weir
coefficient. The flow of an open breach is part of `Weir Flow`; the flow of a pipe is part of the
total only.

In the matrix a flowing pipe has analytic slopes. At full orifice flow the headwater slope is half the
discharge over the head, and the tailwater takes the opposite value even when the pipe discharges
freely. In the weir blend the headwater slope covers both parts, but only the orifice part acts on
the tailwater. Both rules were read from the steps of BaldEagleDamBrk p02 that HEC-RAS 7.0.2 solves
without iteration, in a derived run that writes every 20-second step. An open breach follows the
rule of the crest it is cut into.

The result writes `Breaching Variables` for each breached structure on the three output clocks, with
the start-time attributes: seven columns for an inline piping breach, six for an inline overtopping
breach (no pipe top) and nine for a lateral breach. Until water reaches the opening, flow and
velocity of an inline breach are empty (NaN) if the rest of the weir runs, and zero if it does not.

The submergence of an inline weir, breach or gate uses the velocity head of the section below the
structure. With the velocity head of the section above it, the pool of BaldEagleDamBrk p03 stands
0.07 ft too high for hours after the breach. This rule applies to every inline structure.

### 1D results

Compared with HEC-RAS 7.0.2, with `geometry.pool_network` and the inline structure opt-ins on. Flow is
the largest difference relative to the peak of its own dataset.

Derived plans. Each is BaldEagleDamBrk p05 with one added breach, an earlier end time and 20-second
output:

| Breach | Run | Grade | Bitwise datasets | Max WSE (ft) | Max flow (relative) | Volume gap (acre-ft) |
|---|---|---|---|---|---|---|
| Inline RS 81454, piping | 36 h | L2 | 249 of 370 | 0.00012 | 0.00039 | 0.0054 |
| Inline RS 81454, overtopping | 36 h | L2 | 249 of 370 | 0.00012 | 0.00027 | 0.012 |
| Lateral RS 21200, overtopping | 40 h | L2 | 243 of 370 | 0.000061 | 0.000015 | 0.00094 |

Whole plans. The last three are stock plans with the breach changed or added:

| BaldEagleDamBrk plan | Breach | Grade | Max WSE (ft) | Max flow (relative) | Volume gap (acre-ft) |
|---|---|---|---|---|---|
| p02 | Inline, piping | Below L2 | 0.0020 | 0.088 | 0.17 |
| p03 | Inline, piping | Below L2 | 0.0137 | 0.0074 | 0.087 |
| p07 | Inline, piping | Below L2 | 0.0018 | 0.0060 | 0.012 |
| p08 | Inline, piping | Below L2 | 0.00098 | 0.0013 | 1.15 |
| p09 | Inline, piping | Below L2 | 0.00012 | 0.0028 | 0.061 |
| p10 | Inline, piping | Below L2 | 0.0016 | 0.0018 | 0.49 |
| p11 | Inline, piping | Below L2 | 0.0173 | 0.0147 | 2.24 |
| p08 changed | Inline, overtopping | Below L2 | 0.00092 | 0.0015 | 0.90 |
| p11 changed | Inline, overtopping | Below L2 | 0.0099 | 0.0179 | 0.36 |
| p04 changed | Lateral RS 21200 | Below L2 | 0.0197 | 0.0170 | 0.019 |

All but p03, p11 and the changed p04 are within the 0.01 ft water-surface limit. Every plan fails on flows
of submerged lateral weirs or of storage areas, for the reason given in
[storage areas in a 1D network](1d-pool-network.md#results). No whole plan is at L2, so the breaches stay an
opt-in.

The three stock 2D plans that carry 1D breaches (BaldEagleCrkMulti2D p13, p15 and p17) are still
refused under `plan.breach`: the 1D breach route runs only in plans without 2D areas.
