# Structure breaches

A breach of a connection inside one 2D area, or from a storage area into a 2D area, runs by default in
[one form](#breaches-that-run-by-default). For the rest, `--allow-unqualified-feature plan.breach`
covers three routes: breaches of SA/2D connections in 2D
plans (below), [1D inline and lateral structures](#1d-inline-and-lateral-structures) and
[lateral weirs from a reach into a 2D area](#lateral-weirs-into-a-2d-area). All read
the same executable record of the boundary sidecar and grow the opening by the same rules
([growth of the opening](#growth-of-the-opening)). Without the opt-in a breach on a 2D-only diffusion-wave
plan outside that form [runs with a warning](known-gaps.md#run-with-a-warning-stop-or-a-choice), and so does one in a
1D plan without storage areas and lateral structures. Any other active breach is refused under `plan.breach`, because
a comparison with HEC-RAS showed a difference.

## Breaches of SA/2D connections

Breaches of SA/2D connections run on fixed-step HEC-RAS 7.0 plans without 1D reaches, by default in the [form below](#breaches-that-run-by-default) and else under the opt-in. Three kinds of connection can breach on diffusion wave; SWE-ELM takes the storage-to-2D breach and, in a plan of one 2D area, the breach of a connection inside it that overflows through the mesh ([SWE-ELM](#swe-elm)):

| Connection | Further opt-in | Equation sets |
|---|---|---|
| Storage area to 2D area | none | diffusion wave, SWE-ELM |
| Inside one 2D area (same mesh) | none for the forms admitted by default ([same-mesh connections](same-mesh-connections.md)), with or without gates; `geometry.same_mesh_experimental` for any other form | diffusion wave; SWE-ELM for a mesh-overflow connection whose cut stays above the cell beds |
| Between two 2D areas (two mesh) | none | diffusion wave |

### Breaches that run by default

`plan.breach` is not needed when all of these hold:

- the plan is 2D only, with one 2D area, under the HEC-RAS 7.0 rule set and in US Customary units;
- diffusion wave with a fixed step, starting from computed initial conditions;
- no precipitation and no 2D bridge;
- a CPU solver (`mkl`, `faer` or `amg`).

The connection keeps its own admission. A dam with one constant sluice gate group, and a storage-area
connection alone, need no opt-in at all, and neither does a connection without gates (a plain levee) in
[its default form](same-mesh-connections.md#connections-without-gates). Such a levee also runs by default with
gridded rain alone, but its breach does not.

A breach that runs by default is not listed under `unqualified_features_used`, but its report gives no
accuracy tier (`accuracy_tier` is `unqualified`, and `accuracy_tier_cap` names `plan.breach`): not every
graded run is within L2 ([parity](#parity)), and none was made on Windows.

Everything else is not qualified. On the CPU a diffusion-wave plan runs with a warning: a breach between two 2D
areas, Courant steps, precipitation, SI units and HEC-RAS 6.6 plans, as far as the engine supports them. The GPU
solvers, 1D reaches beside a 2D area and SWE-ELM need the opt-in.

A pipe breach beside a gate that drains its source cell dry stops the run with a message, as under the
opt-in; HEC-RAS carries on there.

## Breach records

The boundary sidecar decides which connections breach. Each record is bound to a structure by its hydraulic node, and a plan may hold several records. On HEC-RAS 7.0.2 a record without a name in `Plan Data/Breach Data` still breaches (BaldEagle p18 with the p19 Dam record), and a name without a record has no effect (BaldEagle p04 with one levee record). The engine follows the same rule. It refuses a record that no modelled connection holds, and a connection named twice.

A supported record is user-entered, with a piping failure, a water-surface trigger, non-negative left and right side slopes (equal or unequal), and the default growth ratio. The formation table may have 2 to 21 points from (0, 0) to (1, 1), with time increasing and progress never falling; it is read linearly between points. The boundary sidecar's fourth and fifth geometry fields give the left (low-station) and right (high-station) side slopes respectively.

Refused: overtopping failures, other triggers and growth controls, Courant time steps, gridded rain, 1D reaches, a two-mesh breach on SWE-ELM, a SWE-ELM breach in a plan of more than one 2D area, a SWE-ELM same-mesh breach whose cut would reach below a cell bed (a run-time stop; lowering a bed is diffusion wave only), and a breach beside a same-mesh culvert or weir-equation overflow.

## The opening

The breach starts in the first step whose starting head water reaches the trigger. The pipe grows evenly up and down from its centre. Once its bottom is at the final invert, only its top rises, at the full rate, so it stays square (derived BaldEagle p03: bottom 590 ft, width 75.4954 ft, top 665.4954 ft). A pipe centred on the final invert (the Upper Levee record of stock BaldEagleDamBrk p01) grows up from the invert from its first step; a centre below the invert is refused. When the top reaches the head water the pipe collapses, and the breach widens as a trapezoid. The rate of growth is that of the larger of the final width and the final height ([growth of the opening](#growth-of-the-opening)).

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
  pipe opens when its top reaches the headwater. The bottom and the left and right side slopes then
  each reach their final values at independent constant rates over the rest of the formation time.
- **Overtopping.** The bottom falls from the crest as fast as the opening grows, and the left and
  right side slopes have their final values from the start.

## Piping flow

The pipe is an orifice, blended into a weir when the head over the bottom is less than 1.25 pipe heights. The weir coefficient is corrected first (ogee ratio and submergence factor), then scaled by the opening width and the head to the 1.5 power. With this order all 38 piping rows of BaldEagle p19 (minutes 1835 to 1872) match the HEC-RAS 7.0.2 Breach Flow bit for bit. The same law, given the reported stages, matches all 113 piping rows of derived p18 to 1.4e-7.

A broad crest takes no ogee correction. On derived p04 with the Upper Levee breach slowed to 40 hours, the rows with a weir part give a free factor of 1 to 1e-4, with a dry tail water. Under a wet tail water the broad-crested submergence factor applies, an assumption that no HEC-RAS result covers.

## Storage area to 2D

The solver carries trigger and pipe-collapse state with the accepted hydraulic step. It adds the transfer to pool outflow. The pipe discharges to one 2D perimeter face, the one that holds the breach station, however wide the pipe is: on derived p04 (breach station 5700, 14 ft from a face point) the next face takes nothing until the collapse, at a width of 70 ft. The open breach discharges to every face it crosses. During active breach flow it rebuilds the pool and connection assembly if the elevation correction reaches the configured storage-area tolerance. The iteration requires a 1D theta of 1. After collapse, the weir series includes the open breach's effective head and flow-weighted submergence.

As for every storage-to-2D pool run, breach or not, the plan's `Error Percent` adds positive net pool release to the starting mesh volume and external inflow. The release comes from the reported `SA Starting` and `SA Final` volumes. The acre-foot error uses the system balance.

- **Breach face total.** The breach transfer and the other transfers of its receiving face (on p19, two gate openings) are totalled in float32: breach first, then gate openings, then crest spans. That total is the native segment flow; applying the transfers separately in double precision is not.
- **Open breach.** The trapezoid is cut into the level crest span that holds the breach station: each side slope runs from the crest down to the breach bottom and is clipped where it rises out of the water. The tail water is not clipped with it ([below](#tail-water-of-a-partly-dry-side)). Every half-face piece adds to one running float32 discharge and one running flow area, in station order. Fed the native stages, this form matches 644 to 645 of the 646 fully formed open rows of p19 (side slope 0.5) on the native flow area; a cut taken from the water surface instead matches 197. In the full run 636 of 646 fully formed rows match bit for bit.
- **Limit.** The full cut must lie within one level crest span (`station - half_width - left_slope * height` to `station + half_width + right_slope * height`).

### Tail water of a partly dry side

A crest piece runs between two neighbouring stations of the crest, the face points and the mid-face points. Where a piece slopes out of the water, HEC-RAS 7.0.2 cuts the dry end off the crest and off the head water. The tail water of the submergence ratio stays the mean of the two stages at the ends of the whole piece, dry end included. The same rule holds for a breach out of a storage area or between two meshes, and for a sloping crest without a breach.

Three checks agree, on p19 with the stages of HEC-RAS:

- The left side of the breach runs from station 5556 at the crest to 5600 at the bottom. The submergence that explains its flow puts the tail water at station 5578.1. The middle of the side is 5578.0; the middle of its wet part is about 5593.5.
- One face-point stage in the segment is not reported. Solved from the flow of one face interval, it gives the flow of the other within 2.3e-6 relative and the reported `Weir Submergence` within 4e-5, at 24 times. With the wet part's tail water the flow is up to 1.2e-4 off.
- In the full run the largest water-surface difference falls from 0.1113 ft to 0.0004 ft.

p18 does not test the rule, because its breach sides are hardly submerged. No HEC-RAS result with a sloping crest and no breach has been compared.

## Same mesh

- **Trigger.** The water surface in the higher of the two cells of the face interval that holds the breach station, whichever side of the connection it is on. On derived p04 the levee's head water falls along the crest, and only the cell stage gives the native start time. As on the other routes, no breach starts in the first step of the run.
- **Piping, with a gate.** The pipe moves water between the two cells of that interval, beside the gate transfer and relaxed with it. It is evaluated again in every outer iteration, at 0.9 of that iteration's heads and 0.1 of the step's starting heads. Its heads are the connection's face-point stages interpolated to the breach station. `Breaching Variables` reports the stages at the first face point of the interval. Beside a gate, these stages follow the same successive blends as the gate flow through the outer iterations. The 0.9 and 0.1 weights above still govern the pipe law.
- **Piping, without a gate.** HEC-RAS 7.0.2 reports the pipe's flow in `Breaching Variables`, Total Flow and the segment flow, but moves no water with it. On derived p04 with a slowed Upper Levee breach, every cell water surface and face velocity equals the run without the breach, bit for bit, until the pipe has collapsed, while up to 35 cfs is reported. The engine does the same.
- **Piping in reverse.** Where the tail water stands above the head water, the pipe flows back by the same law, with the tail water as the driving head. Flow and velocity are negative and the area stays positive ([reverse flow through a pipe](#reverse-flow-through-a-pipe)). At level water the flow is zero and the area is still reported.
- **Collapse.** The pipe opens in the step in which its top reaches the water surface of the higher cell. Under a crest that is itself under water it opens earlier: in the step in which its last top plus the whole growth of the step reaches the crest. Five slow pipes of derived Chippewa_2D p02 (1 to 4 steps long) set that rule. The top never passes the crest: where a step would take it further, it stays at the crest and the bottom takes the rest of the growth. Both rules are for same-mesh breaches only; they are not applied to storage-area, two-mesh or 1D breaches, where nothing has tested it. The step moves no water through the breach. Where water already covers the crest, the breach reports the flow and area of the uncut face in that step.
- **Open breach.** From the next step the opening is cut into the crest profile, and the affected mesh faces take new crest tables by the knot rule of [same-mesh connections](same-mesh-connections.md#method). The faces then carry the breach flow with the ordinary equations of the plan. With water above the crest, the bottom of the cut decides whether the crest beside the opening still conveys ([water above the crest](#water-above-the-crest)). A step reads the opening the step before ended with, and reports its own. The crest does not have to be level: each side runs up until it meets the crest.
- **Lowered cell beds.** When the opening cuts a connection face below the bed of a cell beside it, HEC-RAS 7.0.2 takes the cut as that cell's bed. The cell's volume table slides down by the difference at an unchanged water surface, so the run gains that water: 3.56 and 66.41 ac-ft at two steps of derived p03. The output row of the step that ends with the opening counts it already. Beds never rise again.
- **Water that is not counted anew.** HEC-RAS 7.0.2 counts the water of a lowered cell anew only where the cell is wet and the step solved for it to its end. Two kinds of cell keep the volume they had, and their water surface, and the next step starts from both. The first is a dry cell: it gains no water, the row of the step still reports its old bed as the water surface, and the next step takes the slopes on its faces from that surface. The second is a wet cell outside the local grid on which the step ended. In the next step it takes the missing water from its neighbors. Three derived p03 plans show the dry cell (cell 17766, bed from 627.40 ft to 590 or 591.37 ft, water surface at 592.16 to 593.80 ft one step later). One of them shows the wet cell once, with 43.5 ac-ft that the area volume does not count.
- **Limit: the device and local grids.** `gpu-amg-vram` does not report which cells its last local grid held, so it counts every wet lowered cell anew. Only the dry cell follows the rule there.
- **Faces of a lowered cell.** On every face of the cell the depth of the higher water counts from its lowered bed, while the drop to the other cell stays the one between the two original beds. Face tables do not change. This rule was read off the volume balance of the six cells beside the p03 breach over 582 steps of 30 s. The median residual is 0.02 to 0.15 cfs and the 90th percentile at most 0.37 cfs. Other forms of the rule left residuals of 57 to 223 cfs.
- **Reported flow.** Breach Flow and Breach Flow Area of an open breach are the sums over every face that the present opening reaches, without gate flow. Each face counts whole, as the step read it. A face that the opening has only just reached was still uncut in that step, so its whole crest counts once and the reported flow jumps for one step.

### Reverse flow through a pipe

Compared with one-core HEC-RAS 7.0.2. "Turned" cases are derived plans in which the connection's face points run the other way, so that its head-water and tail-water sides change places:

| Case | Connection | Piping rows with a negative flow | Reverse flow up to | Largest breach flow difference on the piping rows |
|---|---|---:|---:|---:|
| Nine Chippewa_2D p02 breaches ([below](#same-mesh-breach-on-swe-elm)) | ungated | 43 | 0.11 cfs | 0.061 cfs |
| BaldEagle p04, Upper Levee turned, 36 h | ungated | 90 | 106.4 cfs | 0.045 cfs |
| BaldEagle p03, Sayers Dam turned, trigger at 610 ft, formed over 50 h | gated | 767 | 12,303 cfs | 1.31 cfs |
| The same, formed over 25 h | gated | 454 | 13,579 cfs | 1.78 cfs |

- **Flow.** The heads, their weights and the 1.25 rule of the weir part are those of forward flow, with the two waters exchanged. The 25 h case passes from the orifice into the weir part before the pipe opens; on those 99 rows the flow is within 0.57 cfs.
- **Which water counts.** On the turned dam the valley is the head-water side. HEC-RAS starts the breach when the pool reaches the trigger, 20 ft above the valley, and opens the pipe when its top reaches the pool: at 616.3 ft, over a valley at 600.2 ft. The engine opens it in the same step. A turned Chippewa connection also starts its breach at the native step, on both equation sets.
- **Water surface.** While these two gated pipes flow, the water surface is up to 0.089 ft off, and up to 0.183 ft before the breach starts. The 50 h plan gives the same figures when it is not turned, so this is not an effect of reverse flow. In the weir part every cell is within 0.0007 ft.
- **Without a gate** the reverse flow moves no water either. On the turned levee every cell stays within 0.00006 ft of HEC-RAS while up to 106 cfs is reported out of the river, and the dry land-side cell stays dry.
- **First step.** With a trigger of 678 ft, below the 680.4 ft at the start, HEC-RAS starts the Chippewa breach in the second step on both equation sets, and so does the engine.

**Limit: a pipe beside a gate that empties its source cell.** Once the cell the pipe draws from is dry, HEC-RAS moves far less water than the law gives at the cell's bed. The engine does not reproduce this, so the run then stops, in either direction, with `flow through a piping breach out of a dry head-water cell` or `tail-water cell`. Until then two such turned plans match (flow within 0.07 of 37.5 cfs and 0.32 of 28 cfs, water surface within 0.0102 ft). The stop also ends forward runs that went on before, with wrong results. On derived p03 with a low trigger (589 ft, pipe centre 580 ft, formed over 20 h) HEC-RAS reports up to 120 cfs and the engine, without the stop, up to 2,886 cfs, and water surfaces differ by up to 4.8 ft before the pipe opens. The turned form of that plan gives the same figures with the opposite sign, so the gap is not one of reverse flow.

### Feet of nearly vertical sides

HEC-RAS 7.0.2 does not measure the wetted perimeter of a breach side from the bottom of the cut, but along the side's float32 line. Just after the pipe opens the sides are almost vertical, and that line can pass the bottom corner several feet above or below the bottom.

- **The top of the side.** The side is drawn from the bottom corner to 1 ft above the highest crest elevation of the connection. Stations count from the first crest station, which is the first face point (-0.08 ft on p03, 0.0895 ft on p04).
- **The crossing.** Where the side meets the crest is measured from the start of the crest span that holds it, and then counted from the first crest station again.
- **The line.** `z = m x + b` runs through that crossing and the corner. `b` is taken from the end at the lower station: the crossing on the left side, the corner on the right. For a side slope of 7.0e-5 at station 3,200, `b` is near 4.5e7 ft, where float32 numbers are 4 ft apart.
- **The wetted side.** A side counts from the line's height at the corner, its foot. A table row up to the crest, itself included, wets it up to the water, or up to the line's height at the crossing where that is lower. A row above the crest wets the whole side, up to the line's height at the crossing. Above its last knot the table goes on as that knot left it.
- **The effect.** A foot below the bottom adds wetted perimeter and slows the face. A foot above it takes perimeter away, and a side whose foot stands above a row is dry in that row. The flow area does not change.
- **How long it lasts.** The spacing of `b` falls as the side leans: 0.25 ft at a side slope of 0.001, 0.004 ft at 0.1. On most steps of a breach with ordinary side slopes the foot is at the bottom. A vertical side (slope 0) has no line and no error. Where crest and bottom are both whole feet, as on p03, both products round alike and the error cancels unless the spacing is 2 ft or more.

The rule was read off the flow through each cut face, step by step. In the 40-hour levee breach (side slope 0.5) it puts the left foot 3 ft above the bottom and the right foot 1 ft below on step 6989, and both 1 ft below on step 6990. The face coefficient against the exact section is then 1.1757 and 0.8702; HEC-RAS gives 1.1757 and 0.8704. A face departs when the rule puts its coefficient more than 0.0004 from 1. It counts as matched when the HEC-RAS coefficient agrees within 0.0004 plus 2 percent of the departure:

| Plan, breach station, final side slope | Crest at the breach | Gates | Cut-face rows compared | Rows that depart | Matched | Largest departure, HEC-RAS and rule |
|---|---|---|---:|---:|---:|---|
| p04, 3,200 ft, 0.5, formed over 40 h | sloping | no | 573 | 59 | 59 | 1.1757 and 1.1757 |
| p04, 3,200 ft, 0.5, 2 h | sloping | no | 1,484 | 4 | 4 | 0.9764 and 0.9763 |
| p04, 3,200 ft, 0.02, 40 h | sloping | no | 573 | 226 | 226 | 2.0559 and 2.0559 |
| p04, 3,500 ft, 0.1, 40 h | sloping | no | 463 | 73 | 73 | 2.0464 and 2.0464 |
| p04, 2,600 ft, 1, 20 h | sloping | no | 821 | 27 | 27 | 0.9903 and 0.9903 |
| p04, 3,900 ft, 0.3, 10 h, 10 s step | sloping | no | 726 | 81 | 81 | 0.6882 and 0.6881 |
| p04, 3,200 ft, 0.02, 20 h | level, 576.7 ft | no | 628 | 215 | 215 | 1.9717 and 1.9717 |
| p03, 5,250 ft, 0.1 | level | yes | 1,111 | 0 | – | none |
| p03, 5,250 ft, 0.001 | level | yes | 1,128 | 112 | 112 | 0.9270 and 0.9270 |
| p03, 5,250 ft, 0.02, bottom 591.37 ft | level | yes | 1,145 | 64 | 64 | 1.0157 and 1.0157 |
| p03, 5,250 ft, 0.01 | sloping, 0.0004 ft/ft | yes | 1,160 | 60 | 60 | 1.0117 and 1.0117 |
| p03, 4,503.7 ft, 0.004, bottom 588.6 ft | level | yes | 1,091 | 157 | 156 | 0.9345 and 0.9345 |

- **The unseen run.** The last run was not looked at until the line was fixed. Its one missed departure is 1.0009 in HEC-RAS and 1.0014 by the rule. How a side ends at the crest was settled afterwards, on the Chippewa runs below, and does not change a figure of this table.
- **Rows that do not depart.** Late in the five p03 runs the head over the last cut face falls below about 0.15 ft and the measured coefficient scatters by up to 0.0026. The first p03 run, where the rule changes nothing, scatters alike.
- **Gates do not matter,** and neither does a level or a sloping crest.
- **Crest heights matter to the last float32 digit.** The engine reads the crest from the geometry text file. HEC-RAS uses the one in the plan's HDF file. In the run with the edited sloping crest the two differ in the fourth decimal (683.9498 and 683.94972 ft), and single steps then get other feet.
- **Not tested: a side that crosses from one mesh face into the next.** Only two compared rows hold one, both with the foot at the bottom. The engine follows the line in the face of the corner and leaves the other part as it was.

Over whole runs against HEC-RAS 7.0.2, every step written:

| Run | Largest water-surface difference without the rule | With it | Largest breach flow difference without the rule | With it |
|---|---:|---:|---:|---:|
| p04, 3,200 ft, 0.5, 40 h | 0.0831 ft | 0.0005 ft | 15.1 cfs | 0.04 cfs |
| p04, 3,200 ft, 0.5, 2 h | 0.0076 ft | 0.0001 ft | 1.23 cfs | 0.06 cfs |
| p04, 3,200 ft, 0.02, 40 h | 0.3869 ft | 0.0001 ft | 104.5 cfs | 0.06 cfs |
| p04, 3,500 ft, 0.1, 40 h | 0.2448 ft | 0.0003 ft | 77.9 cfs | 0.05 cfs |
| p04, 2,600 ft, 1, 20 h | 0.0048 ft | 0.0003 ft | 0.73 cfs | 0.08 cfs |
| p04, 3,900 ft, 0.3, 10 h | 0.0378 ft | 0.0001 ft | 22.7 cfs | 0.04 cfs |
| p04, 3,200 ft, 0.02, 20 h, level crest | 0.4022 ft | 0.0003 ft | 92.9 cfs | 0.05 cfs |
| p03, 5,250 ft, 0.1, from the breach on | 0.0010 ft | 0.0010 ft | 19.4 cfs | 19.4 cfs |
| p03, 5,250 ft, 0.001, first 17 open steps | 0.7020 ft | 0.0007 ft | 12,829 cfs | 1.8 cfs |
| p03, 5,250 ft, 0.02, first 18 open steps | 0.1491 ft | 0.0003 ft | 2,321 cfs | 2.0 cfs |
| p03, 5,250 ft, 0.01, first 17 open steps | 0.1216 ft | 0.0003 ft | 1,975 cfs | 3.0 cfs |

- **The last three p03 runs** are compared up to the step in which the opening reaches the face of a dry cell. From there on the lowered bed of that cell decides the result, not the sides.
- **The unseen p03 run (4,503.7 ft) is not graded as a whole,** because HEC-RAS itself is unstable in it. After the pipe opens, two cells below the dam change by up to 14.7 and 21.8 ft from one 30 s step to the next, and reverse by more than 0.5 ft 54 and 42 times. The engine leaves that run while the pipe still flows, before this rule acts. Only the face coefficients in the table above, which take each step from the HEC-RAS stages, are used.
- **One step of the first p03 run gets worse.** At step 4920 the rule puts the left foot one float32 step (0.004 ft) below the bottom where HEC-RAS has it at the bottom: 0.22 cfs of 530,000 cfs.

How a side ends at the crest comes from derived Chippewa_2D p02, with sides about 0.5 to 1.9 ft high under 6 ft of water (21 breaches, each with a 20 s and a 5 s step). Where the last knot passes the crest, the whole side counts; where it [lands on the crest](#water-above-the-crest), HEC-RAS measures the side up to the water of that knot. Two simpler rules each fail one group: the whole side always leaves 0.374 cfs on a 900 ft breach cut 0.5 ft into the crest (0.002 cfs with the rule), and the lowest of water, crest and line always raises another run from 0.044 to 0.074 cfs. The rule lowers the largest breach flow difference by more than 0.0005 cfs in 22 of the 42 runs. It raises it in two, from 0.005 to 0.007 cfs of 399 cfs and by at most 0.001 cfs of 106 cfs. The largest that remains is 0.060 cfs of 389 cfs.

### Water above the crest

HEC-RAS 7.0.2 tabulates a cut face from the bottom of the cut upward, in steps of at least 0.5 ft, until one step reaches the crest top. Above that last knot the face widens only by the part of its profile that is wet at the knot:

- When the last step passes the crest top, the crest beside the opening is wet at the knot, and the whole face conveys. A cut 0.8 ft deep does this.
- When the last step lands on the crest top exactly, that crest is dry at the knot, and it conveys nothing at any stage. Only the opening does. A cut 1 ft deep into the same crest does this.

A 0.2 ft change in the final bottom elevation can therefore change the flow over the dam a great deal, in HEC-RAS and in the engine alike. It comes from the table, not from the hydraulics.

The rule was read off HEC-RAS 7.0.2 results of derived Chippewa_2D p02, where 6 ft of water stands on the crest, on both equation sets. For ten breaches (100 to 900 ft wide, cut 0.42 to 1.5 ft into the crest), the reported breach flow equals the HEC-RAS face velocity times the area by this rule within 0.15 cfs on every row, at flows up to 1,650 cfs. With the whole face counted always, or the opening alone always, it misses by up to 2,236 and 1,015 cfs.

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
| Same mesh, gated dam | p03, Sayers Dam | stock | 72 of 147 | 0.00995 ft (before the breach) | 3.5 cfs (9.7e-6) | L2 |
| Same mesh, gated dam | p03, Sayers Dam (`--solver faer`) | stock | 70 of 147 | 0.0194 ft (before the breach; 3 of 433 rows above 0.01 ft; 0.0004 ft from the breach on) | 2.1 cfs (4.0e-6) | L2 fail |
| Same mesh, gated dam | p03, Sayers Dam (`--solver faer`) | every 30 s step | – | 0.1825 ft (before the breach; 27 of 5,281 rows above 0.01 ft; 0.0010 ft from the breach on) | 19.4 cfs (3.6e-5) | L2 fail |
| Same mesh, ungated levee | p04, Upper Levee (`--solver faer`) | stock | 150 of 274 | 0.0001 ft | 0.03 cfs (2.8e-5) | L2 |
| Same mesh, ungated levee, formed over 40 h | p04, Upper Levee (`--solver faer`) | every 20 s step | 189 of 274 | 0.0005 ft | 0.04 cfs (2.8e-5) | L2 |
| Same mesh, ungated levee, beside a storage-area dam | p02, Upper Levee | stock | 128 of 274 | 0.1653 ft (9 of 721 rows above 0.01 ft, all from the unstable cell at the dam's toe) | 281 cfs (2.9e-3) on the dam, which does not breach, and 385 cfs (1.7e-2) on one of its segments; levees 0.2 cfs (1.7e-5) | L2 fail |
| Storage area to 2D, beside three levee connections | p04, Dam | stock | 143 of 274 | 0.0004 ft | 1.1 cfs (6.2e-5) | L2 |
| Storage area to 2D | p19, Dam | stock | 65 of 139 | 0.0001 ft | 0.6 cfs (2.8e-6) | L2 |
| Storage area to 2D | p19, Dam | every 20 s step | 62 of 139 | 0.0004 ft | 1.4 cfs (6.6e-6) | L2 |
| Storage area to 2D (unequal side slopes, Windows `--solver faer`) | p19, Dam (`left=0.25, right=0.75`) | stock | 63 of 139 | 0.0010 ft | 0.66 cfs (3.1e-6) | L2 |
| Storage area to 2D (unequal side slopes, Windows `--solver faer`) | p19, Dam (`left=0.75, right=0.25`) | stock | 64 of 139 | 0.00006 ft | 1.39 cfs (6.5e-6) | L2 |
| Storage area to 2D (unequal side slopes, Windows `--solver faer`) | p19, Dam (`left=0.0, right=0.6`) | stock | 65 of 139 | 0.00006 ft | 0.67 cfs (3.3e-6) | L2 |
| Two mesh | p18, Dam | stock | 110 of 205 | 0.0024 ft | 66.4 cfs (2.2e-4) | L2 |
| Two mesh | p18, Dam | every 20 s step | 105 of 205 | 0.0559 ft (2 of 6,841 rows above 0.01 ft) | 55.0 cfs (1.8e-4) | L2 fail |

In the levee runs faces beside the breach are read above their last knot, and in the p03 run the cut face is, by up to 39 ft. Neither needs an opt-in ([water above the last knot](same-mesh-connections.md#water-above-the-last-knot)).

The grade does not cover the stage columns of `Breaching Variables`. On p03 the tail water reported there, at the breach station, is up to 0.21 ft off before the breach, while the tail-water cells themselves are within 0.005 ft. That face-point stage at low flow is not explained.

The p02 miss is not in the breach. The levee breach starts in the same minute (2269) as in HEC-RAS, and its flow stays within 0.22 cfs of up to 12,916 cfs. The difference is at the dam, earlier in the run, and it is an instability that a shorter step removes ([below](#p02-with-a-shorter-step)):

- **Minutes 1355 to 1395.** One spillway segment stopped flowing back into the pool half an hour earlier. From minute 1354 its flow swings by up to 300 cfs between one-minute rows in HEC-RAS 7.0.2 itself (1,274 to 759 cfs) and in the engine alike, while the pool rises evenly; the two swing out of phase. Over the 250 minutes before, engine and HEC-RAS agree on the dam's flow to about 2 cfs. Here they separate, by up to 476 cfs on that segment and 430 cfs on the dam with one-minute output, and from minute 1397 on they agree within 3 cfs. All nine rows and the 0.1653 ft belong to this transient, at or beside the cell at the dam's toe.
- **One reported stage.** In one row (minute 2555) the tail water of a dry Lower Levee segment differs by 0.438 ft, with no difference in flow. One step before the row, a face that had just opened moved 4e-5 ft3 into the dry tail-water cell, about 1e-9 ft of depth. HEC-RAS reports that cell's bed at the face point, as for a dry cell; the engine counts the cell wet and takes the mean with its wet neighbour. Two rules that give the HEC-RAS value on this row were tested and rejected, because each moves other face points by more than 0.01 ft. A cell wet only above its bed in single precision moves the face points of derived p03 by up to 10 ft and those of p04 by up to 4.5 ft. The wet state of the step before the reported one moves p04's by up to 4.2 ft. HEC-RAS counts cells less than a single-precision step deep as wet on p03 and p04, so its limit lies between 1e-9 ft and that step. It is not known.

### p02 with a shorter step

At the plan's 10 s step HEC-RAS accepts 371 of 21,600 steps over the plan's 0.01 ft tolerance, all between hours 19 and 22, so the run is `not graded` under the [settled-cell rules](settled-parity.md). The first 24 to 27 hours were run again with one-minute output (one thread, `--solver faer`, each against its own one-core HEC-RAS 7.0.2 run). They end before the levee breaches.

| Step | HEC-RAS steps over its tolerance | Cell at the dam's toe | Settled cells above 0.01 ft | Largest at settled cells | Largest at any cell | Total dam flow | Result |
|---|---|---|---|---|---|---|---|
| 10 s | 371 of 9,720 | alternates in both, minutes 1355 to 1395 | 1 | 0.0109 ft | 0.3655 ft | 476 cfs | not graded |
| 5 s | none | alternates in both, minutes 1190 to 1212 | 28 | 0.0426 ft | 1.4948 ft | 414 cfs | fail |
| 2 s | none | smooth in both | 0 | 0.0052 ft | 0.0052 ft | 1.3 cfs (1.6e-4) | L2 |

At 5 s every row above 0.01 ft is at minute 1190 or later, after the toe cell has started to alternate. At 10 s one cell is 0.0109 ft off at minute 663, and the other rows are those of the toe cell and the cells within 320 ft of it.

These runs also showed an error of the engine, now corrected. The dry levees were counted in the step's [active grid](same-mesh-connections.md#method), which HEC-RAS leaves them out of. On some steps the engine then solved a local grid where HEC-RAS solves the whole active grid, and the front of the flood ran about a second early. Before the correction 126 settled cells were above 0.01 ft at 2 s (0.041 ft), 52 at 5 s and 4 at 10 s. Sixteen shorter runs, at steps of 1 to 20 s from a dry bed or after the warm-up, now give the water surface of HEC-RAS bit for bit on every saved row in 14 cases, and within 0.0001 ft in the other two.

Output at every step shows transients that stock output steps over, so a run can pass L2 at the stock interval and fail at the step interval. A breach that runs by default therefore reports no accuracy tier.

In the 40-hour levee breach all eight rows above 0.01 ft came from the steps just after the pipe collapses, when the sides of the opening are nearly vertical and HEC-RAS measures their wetted length from [where their float32 line meets the bottom](#feet-of-nearly-vertical-sides). With that rule the run is at L2, and its largest difference (0.0005 ft) is at a cell away from the breach. The same rule removes the one row above 0.01 ft of p02 with a 2 s step (0.0197 ft on the cells behind the Upper Levee breach, one minute after it starts).

The p03 run with output at every step differs from HEC-RAS before the breach by the solver alone. With `--solver mkl` every cell is within 0.00995 ft on all 5,281 rows, and with `--solver faer` the same build is 0.1825 ft off at hour 2 (27 rows above 0.01 ft, up to 0.1077 ft on the row 2 minutes later). The cell is 17721, the gate's tail-water cell, in every one of the largest rows. HEC-RAS itself alternates there by about 1.8 ft from step to step (588.61, 590.35, 588.75, 590.48 ft on four rows in a row), so a difference of one stored digit grows. 0.6.0 gives the same two figures. The derived p03 breaches that cut below the bed behave the same way: 0.00995 ft with `mkl` and 0.1825 ft with `faer`; one with a sloping crest reaches 0.0159 ft with `mkl`, on two rows before the breach.

The 20 s two-mesh run (p18) is limited by the mesh solve, not the breach. On p18 the Dam's `Breaching Variables` rows are bitwise identical until the tail-water stage first differs by one float32 step (rows 5701 to 5710). From there the breach flow follows the stage, for example 95,422.27 against 95,421.73 cfs at row 5716. The 0.0559 ft peak is at cells whose stage alternates from step to step, where a difference that small shifts the alternation by a step. In the earlier p03 runs, the first output row after the 20-hour ramp-up and 20 warm-up steps differed before any breach. With the breach disabled, 39 cells differed by up to 0.0087 ft and the gate flow was 15.0112 against 15.0128 cfs. The [gate ramp and clock changes](same-mesh-connections.md#initial-ramp-results) address that initial difference.

## p03 with the AMG solvers

Two plans derived from p03 were graded with `--solver amg` (CPU) and with `--solver gpu-amg`, the hybrid whose time loop stays on the CPU (on a Quadro P2200, and again on a GTX 1660 Ti with the same differences). Stock p03 was not. In the first plan, that of the first row above, the dam breaches to the bed. In the second the breach is switched off, and the water leaves over the crest and through the gates.

On `gpu-amg` and `gpu-amg-vram` the breach needs `--allow-unqualified-feature plan.breach`; on `amg` it [runs by default](#breaches-that-run-by-default). A run with any AMG solver reports `unqualified`.

| Breach | Solver | Max dWSE | Max structure flow difference | Peak structure flow, HEC-RAS / engine | Peak head water, HEC-RAS / engine | Volume error, HEC-RAS / engine | Result |
|---|---|---|---|---|---|---|---|
| to the bed | `gpu-amg`, limit of 1000 iterations | 0.00995 ft | 3.5 cfs (9.7e-6) | 531,956.94 / 531,956.63 cfs | 666.6735 / 666.6735 ft | 112.0861 / 112.0866 acre-ft | L2 |
| to the bed | `amg` | 0.0194 ft on one cell | (9.7e-6) | – | – | – | one cell short of L2 |
| to the bed | `gpu-amg-vram` | 0.0129 ft (one cell, one row) | 3.5 cfs (9.7e-6) | 531,956.94 / 531,956.63 cfs | 666.6735 / 666.6735 ft | 112.0861 / 112.0865 acre-ft | misses L2 |
| switched off | `gpu-amg`, limit of 1000 iterations | 0.00995 ft | 0.8 cfs (2.05e-5) | 92,868.63 / 92,868.63 cfs | 670.5137 / 670.5137 ft | 0.0004 / 0.0001 acre-ft | L2 |
| switched off | `amg` | 0.00995 ft | 0.8 cfs (2.05e-5) | 92,868.63 / 92,868.63 cfs | 670.5137 / 670.5137 ft | 0.0004 / 0.0005 acre-ft | L2 |
| switched off | `gpu-amg-vram` | 0.0129 ft (one cell, one row) | 1.6 cfs (4.1e-5) | 92,868.63 / 92,868.63 cfs | 670.5137 / 670.5137 ft | 0.0004 / -0.0002 acre-ft | misses L2 |

In the breach to the bed the breach itself peaks at 530,806.13 cfs in HEC-RAS and 530,805.81 cfs with `gpu-amg`.

- **`amg` finishes the breach to the bed** in 326 s on four threads. Earlier builds stopped at hour 44.5 with a residual of 4.0e-9 against a tolerance of 1e-10. Two causes: the coarse grid dropped small groups of cells joined by one very conductive face, so their error was never corrected, and the tolerance lay below what rounding allows on those rows. The groups are now kept. A solve at its rounding floor is accepted only when a bound proves every stage correction within 1e-6 ft.
- **The one cell over 0.01 ft** is 17721, the gate's tail-water cell, at hour 2, long before the breach. `amg` and `faer` give 0.0194 ft there, `mkl` and `gpu-amg` 0.00995 ft. The cell amplifies differences of one stored digit, so the solver's rounding decides on which side of 0.01 ft it lands.
- **`gpu-amg` needs more than 100 iterations for the breach.** Both of its runs had `FAST_UNSTEADY_GPU_AMG_MAX_ITERS=1000` (now the default) and the default tolerance of 1e-9. The breach to the bed took up to 107 iterations a solve. At the former default limit of 100 the run stops at 165,180 s (hour 45.9) and writes no result.
- **Opt-ins of the two `gpu-amg` runs.** The reports of both name `geometry.same_mesh_crest_above_last_knot` as used, and that of the run with the breach also names `plan.breach`. This says what ran, not what the plans need: neither report counts a crest face read above its last knot.
- **Speed.** `amg` took 69 minutes for the plan without the breach in an earlier build, on a shared node, against 5 minutes with `gpu-amg`. The breach to the bed now takes 326 s with `amg` and 107 s with `faer`, both on four threads. On a Quadro RTX 6000 with 4 CPU threads, `gpu-amg-vram` takes 89 s for the breach to the bed and 105 s for the plan without it, against 244 s and 288 s with `gpu-amg` (mean of two runs each, 2026-12-24). Its repeated runs are byte-identical.
- **`gpu-amg-vram`** (experimental, `solver.gpu_dw_vram`) runs both plans, with the breach and the gates evaluated on the host ([gpu-dw-vram.md](gpu-dw-vram.md#breaches-gates-culverts-and-weir-equations)). Both miss L2 by the same cell (17721) in the same row, 2.2 hours into the run and before the breach. Every other value of 18,066 cells by 433 rows is within 0.0090 ft. That cell alternates by about 2 ft from one 30 s step to the next in HEC-RAS itself (588.86, 590.53, 588.49 ft in three steps), and solver differences near 1e-10 ft shift the alternation. With output at every step (the p03 row of the table above) 11 of its rows are off, at most 0.072 ft; every other cell stays within 0.01 ft. `gpu-amg` is at most 0.0107 ft off there. Over the first five hours the largest difference is 0.0098 to 0.0100 ft with a `FAST_UNSTEADY_GPU_AMG_TOL` of 1e-8, 1e-10, 1e-11 or 1e-13, and 0.0129 to 0.0134 ft with 1e-9 (the default) or 1e-12. `faer` is 0.0194 ft off in the same window. The default was not changed to a value that happens to pass.

## Steps that reach the iteration limit

On derived p02 one spillway segment of the dam flows back into the pool from minute 1074 to minute 1323. The mesh cell at its toe then gives back all the water it can, and its stage alternates from one step to the next. Between steps 6970 and 7724 every other step reaches HEC-RAS's limit of 21 solves, with a correction of up to 0.045 ft still left on that cell. The accepted stage then depends on how many solves each outer iteration takes, so the engine has to iterate the way HEC-RAS does. These rules were read off the HEC-RAS 7.0.2 iteration records and stages of this run:

- The water the cell can give is its volume at the start of the step plus the inflow through its other faces, counted again at each outer iteration.
- An outer iteration on a local grid runs like one on the full mesh: it solves with the storage slopes of the stages reached until the volume residual is in tolerance. At step 7232 the toe cell crosses a knot of its volume table, and HEC-RAS takes one solve more there than with the slope of the first solve.
- When the cells that still move call for a grid under 30 percent of the one in use, that smaller grid takes over. It may reach past the edge of the grid in use, but the flow through a face that an earlier grid of the step had cut stays as it was. With one grid for the whole step, the first differences from HEC-RAS appear on the faces five and six cells from the toe cell, the edge of such a smaller grid, and grow to 2.7 ft elsewhere within two hours.

The last two rules apply to every diffusion-wave run.

The seeds of that smaller grid are the cells that moved in the last outer iteration, plus, once, the ghosts that joined the step with the grid in use. A ghost outside the step's active grid still holds its stage from the start of the step, which is not below the invert of its face. After the first outer iteration it takes part in, it is compared with that value. A ghost beside a dry cell then differs by the height of the face above the bed and seeds the next grid; one iteration later it no longer does. So at the second local outer iteration the grid can be larger than the moving cells ask for, or go over the 30 percent and leave the first grid in use. HEC-RAS does not follow a separate rule there.

This was tested by starting every step of the engine from the HEC-RAS stages and comparing the size of the step's last grid with `Percent Active Cells`, on p02 at steps of 2, 4, 10 and 20 s:

| Local outer iterations of the step | Steps | Same grid as HEC-RAS, earlier rule | This rule |
|---|---|---|---|
| Two, the grid of the second one decides | 274 | 0 | 274 |
| Three to eighteen (10 s step, steps 4,200 to 7,725) | 476 | 357 | 476 |

The two sides of the limit are close together: at the 10 s step HEC-RAS keeps its first grid where the next one would have 582 cells and ghosts against a limit of 581, and changes where it would have 591 against 593. On p03, p04 and p19 no step tells the two rules apart. Counted over every replayed step of the four plans, 770 of 773 steps with two local outer iterations end on the HEC-RAS grid (495 before), and none that did before has stopped. The replay of p02 at 10 s after step 7,725 is left out: its stages drift from those of HEC-RAS at the dam toe, for a reason not known.

## Remaining difference on p19

While the open breach widens on BaldEagle p19 (82 one-minute rows from collapse to full width), the native flow area differs from every tested construction by up to 0.035 ft2, about 1e-5 relative. That is the size of one float32 station step times the depth. The geometry columns (bottom width, bottom elevation, side slopes) and the headwater stage match native bit for bit on those rows, so the difference is in the area arithmetic, not its inputs. Tested and rejected on the 82 rows, each fed the native stages and geometry:

- orderings of the corner, slope, clip and total arithmetic: at most 4 rows;
- the crest cut: 1 row; float64 pieces or stations taken relative to the breach centre: at most 2;
- the geometry of the previous or the next row (a lagged widening clock): 0;
- every combination of up to 2 float32 ulps on the width, the bottom and the side slope: 7 rows, with no offset fitting more than 2, so the stored geometry is not a rounded copy of a finer one.

The effect on the water surface is small: against 20-second output the largest difference of the run is 0.0004 ft.

Until the [tail-water rule of a partly dry side](#tail-water-of-a-partly-dry-side) was corrected, p19 was 0.111267 ft off against 20-second output and 0.010437 ft against the stock output, and this area difference was held responsible. It was not. The flow of the left side was up to 1.7 cfs high from hour 62 on, and at 70.2 hours one face spilled 47 steps before it does in HEC-RAS.

## SWE-ELM

The SWE-ELM pool route uses the same breach state and laws. One rule differs. The breach tail water is the perimeter face stage of the last accepted hydraulic sweep, not a stage rebuilt from the step's starting cells. With the diffusion-wave rule the open-breach flow was about 3 cfs off in 95,000 and the water surface 0.2234 ft off; with the sweep stage the flow is within about 0.1 cfs.

Graded on derived BaldEagleDamBrk p19 with the SWE-ELM equation set and the stock piping breach, 72 h, output every minute, `--solver faer`, against one-core HEC-RAS 7.0.2 runs at the same step. "Steps over tolerance" are steps accepted with a water-surface correction above the plan's 0.01 ft:

| Computation step | HEC-RAS steps over tolerance | Engine steps over tolerance | Largest water-surface difference | Largest connection flow difference | Level |
|---|---|---|---|---|---|
| 2 s | 0 of 129,600 | 0 | 0.0052 ft | 1.3 cfs (9.4e-6) | L2 |
| 5 s | 110 of 51,840 | 110 | 0.0047 ft | 1.4 cfs (6.6e-6) | L2 |
| 10 s | 67 of 25,920 | 67 | 0.0035 ft | 1.2 cfs (5.4e-6) | L2 |
| 20 s (stock) | 645 of 12,960 | 653 | 0.4313 ft (130 of 4,321 rows above 0.01 ft) | 1.5 cfs (7.0e-6) | not graded |

Where HEC-RAS converges on every step, the engine is at L2. At the stock 20 s step HEC-RAS does not converge: its largest accepted correction is 12.6 ft, and the differences are in hours 34 to 55, the hours that hold most of the steps over tolerance. The 20 s run is a record of unstable behaviour, not a parity case. The [tail-water correction](#tail-water-of-a-partly-dry-side) counts here too: before it, the 10 s run missed L2 at 0.0663 ft (flow 6.1 cfs off), while the 2 s run was at L2 either way. Raising the limit from 20 to 100 iterations at 20 s could not be compared, because HEC-RAS stopped with an error while writing output at hour 35.6.

The stock 20 s run in detail, with output every 10 minutes (oneMKL solver, before the [tail-water correction](#tail-water-of-a-partly-dry-side)):

| Measure | Value |
|---|---|
| Level | fails L2 on water surface; HEC-RAS not converged |
| Water surface, max difference | 0.2106 ft |
| Flow, max relative difference | 7.2e-6 |
| Volume gap | 1.1e-5 % of basis |
| Wet/dry disagreements | 0 |
| Cells within 0.01 ft at every row | 3,410 of 3,439 (99.16 %) |
| Bitwise datasets | 49 of 139 |

The breach hydrograph is bitwise through minute 1872, the end of piping. After it the outer iteration count differs on 341 of 12,961 steps, and those steps show as short spikes at a few cells (12 output rows hold a cell beyond 0.01 ft). 99.9 % of cell values after the breach starts are within 0.0011 ft. About 1,500 float32 forms of the widening edges were fed the native stages; the best matched 210 of 328 edges, no better than chance. `plan.breach` stays an opt-in on both equation sets.

The corrected [tail water of a partly dry side](#tail-water-of-a-partly-dry-side) does not change the water surface of the 20 s run. Run with `--solver faer` before and after it, the largest flow difference falls from 1.7 to 1.0 cfs (7.2e-6 to 4.8e-6 relative) and the largest water-surface difference stays at 0.2403 ft, because the 20 s step does not converge.

The peak was 0.2278 ft (3,396 cells within 0.01 ft) under the earlier crest-face area below, and 0.0718 ft (23 cells beyond 0.01 ft) before the side slopes of the open breach were cut at the crest rather than at the water surface, a rule shared with diffusion wave (the two give the same wetted figure with other float32 corner stations). The change brings this run closer to HEC-RAS, not further: the open-breach `Breach Flow Area` is bitwise on 150 of the 245 rows from the end of piping, against 36 before, and the breach flow stays within 1.3 cfs in 95,000. Its spikes land in other cells and steps. The comparison was rerun on each main merge from the SWE-ELM pool breach on; only that change moves the result.

A storage-area crest face's velocity is its flow over the wetted crest area alone, by default. That is the section the crest flow passes through, and the area HEC-RAS 7.0.2 divides by on the BaldEagleDamBrk p01 Dam faces it was traced on (`Q / A` to the float32 bit, and `crit / 3` where the limiter acts). `FAST_UNSTEADY_SWE_CREST_WETTED_AREA=0` divides by the earlier area instead: the larger of the wetted crest area and the face's own section at the tail cell's stage. That area mixes the crest flow with a section it does not pass through. On this p19 run the earlier area gives 0.2278 ft (3,396 of 3,439 cells within 0.01 ft, same flow and volume). On the breach-off p19 run and the submerged-gate runs the two areas give the same graded figures.

The same plan with the breach off is L2 (the storage-connection gate row in [known gaps](known-gaps.md#major-gaps)).

On SWE-ELM the storage-to-2D connection may stand beside same-mesh connections that overflow through the mesh (`geometry.same_mesh_experimental`). BaldEagleDamBrk p01 has that form: the Dam from its storage area beside three levees.

### Same-mesh breach on SWE-ELM

In a plan of one 2D area, the breach of a mesh-overflow connection runs on SWE-ELM under `plan.breach` and `geometry.same_mesh_experimental`. It uses the breach state and laws of diffusion wave. At the start of each step the crest table of every face in the opening is cut to the opening, as on diffusion wave, and the SWE-ELM face equations read the cut table for that face in place of the mesh's own. The sweep cannot lower a cell bed, so an opening whose cut would reach below the bed of a cell beside a cut face stops the run at that step. The step at which a pipe collapses moves no water through it, as on diffusion wave.

Derived Chippewa_2D p02 (SWE-ELM, 20 s step, 6 h; the same-mesh weir SeedWeir given a piping breach at station 2,600 ft: final width 100 ft, final bottom 673.42 ft, side slopes 0.5, pipe centre 673.9 ft, trigger 680.60 ft, formation 0.05 h), against one-core HEC-RAS 7.0.2:

| Measure | With the breach | Same plan, no breach record |
|---|---|---|
| Water surface, max difference | 0.00995 ft | 0.00995 ft |
| Cells within 0.01 ft at every row | 354 of 354 | 354 of 354 |
| Water surface once the breach has started, max difference | 0.00281 ft | |
| Volume gap | 1.2e-6 % of basis | 1.1e-6 % of basis |
| Wet/dry disagreements beyond 0.01 ft | 0 | 0 |
| Connection flow, max relative | 1.02 (the time-zero row alone) | 1.02 (the same row) |
| Bitwise datasets | 68 of 132 | 68 of 129 |

The breach starts at the native time (02APR2019 01:53:40), and its width, bottom and side slopes are bitwise on every row. `Breach Flow` is within 0.007 cfs of up to 85 cfs on every row, the collapse row (68.6 cfs) included, and `Breach Flow Area` within 0.003 ft².

This is one of 42 runs with water over the crest: 21 breaches (50 to 900 ft wide, cut 0.42 to 1.92 ft into the crest), 10 on SWE-ELM and 11 on diffusion wave, each at a 20 s and a 5 s step. All 42 runs finish. On every row, the breach's bottom is within one float32 step (0.00006 ft), `Breach Flow` within 0.38 cfs (flows up to 1,650 cfs) and `Breach Flow Area` within 0.02 ft²; the water surface is within 0.0057 ft once the breach has started. Before the breach the 5 s SWE-ELM runs reach 0.0101 ft in the warm-up. In nine of the runs the tail water stands up to 0.001 ft above the head water while the pipe is still closed at its top, and the pipe [flows back](#reverse-flow-through-a-pipe). On every piping row the pipe's size and area are those of HEC-RAS. Its flow is within 0.061 cfs; with heads that nearly level, one float32 step in either changes it by that much.

### BaldEagleDamBrk p01

Stock p01 holds the Dam breach from its storage area and an Upper Levee breach inside the mesh. It was run against one-core HEC-RAS 7.0.2 over 72 h. It needs `plan.breach` and `geometry.same_mesh_experimental`, as the Chippewa plan above does. As authored, with its calibration region, it also needs `geometry.calibration_region_output.2d_swe_elm`:

- **The submerged crest** is computed by default, and so is flow back into the storage area. Both use the crest law of the diffusion-wave route, with the tail-water face points at the section stages of the last accepted sweep. `FAST_UNSTEADY_SWE_SUBMERGED_CREST=0` restores the earlier stop at 17.83 h, where the tail water of cell 83699 reaches the Dam's 657 ft ogee crest (`storage connection left the free ogee range`). Until then the run follows HEC-RAS: water surface within 0.0043 ft, with the Dam's flow identical.
- **The calibration region** of stock p01 runs beside the storage and same-mesh connections. HEC-RAS 7.0.2 bakes a region's Manning's n into the preprocessed face and cell tables, which the engine reads. The region's `Calibration Regions` output books the connection flow on its perimeter faces. That output needs `geometry.calibration_region_output.2d_swe_elm` as on any SWE-ELM plan. A region beside a two-mesh link stays refused.
- **Through 19.15 h** the run follows HEC-RAS within 0.0145 ft at every cell. The Dam's segment flows match to 19.1 h.
- **From 19.15 h** Dam segment 18 runs a two-step limit cycle, in HEC-RAS and in the engine alike ([below](#dam-segment-18-limit-cycle)). Its phase differs between the two runs, and the difference at the segment and its tail cell is what keeps p01 from L2.

#### Dam segment 18 limit cycle

Dam segment 18 spans stations 2,425 to 2,524 ft. About 25 ft of it lie on the 683 ft embankment and 74 ft on the 657 ft spillway. Its tail cell 83699 (bed 655.99 ft) holds about 900 ft³ below 659 ft. That is less than one 5 s step of the segment's crest flow: 300 cfs moves 1,500 ft³. From 19.15 h the cell's stage is above the pool. From then on the segment flips at every step between two states:

- flow into the cell, about +320 cfs, with the cell drained to its bed;
- flow back into the storage area, −260 to −470 cfs, with the cell at about 659.5 ft. On these steps HEC-RAS reports the segment's tail water as 659.421 ft, the bed of the dry neighbouring cell 83698.

The swing grows to between −1,458 and +2,981 cfs by 24 h and fades after 26 h.

The engine reproduces the cycle. With output at every 5 s step (derived p01, breaches off, calibration region removed, 27 h):

| Over 19.2 to 26 h | HEC-RAS 7.0.2 | Engine |
|---|---:|---:|
| Segment 18 mean flow | 648.8 cfs | 642.6 cfs |
| Segment 18 extremes | −1,458 and 2,981 cfs | −1,458 and 2,975 cfs |
| Storage-area volume change | 22,022.06 ac-ft | 22,023.29 ac-ft |
| Volume change less integral of reported net inflow | −8.65 ac-ft | −8.50 ac-ft |

The phase of the cycle comes from round-off. The two runs agree within 0.0005 ft at the tail cell until 19.15 h. The cycle then grows out of a difference near 0.001 ft, and the engine's run takes the other phase. The 1-minute hydrograph interval spans twelve steps, so each run's rows sample one phase only:

- The HEC-RAS rows report flow back (a segment mean of −587 cfs over 19.2 to 26 h, about −482 ac-ft reversed).
- The engine's rows report flow in (+1,888 cfs).

Neither is the mean flow. On the 72 h runs, the reported Dam flow integrated over the 1-minute rows misses the pool's volume change as follows:

| Window | HEC-RAS 7.0.2 | Engine |
|---|---:|---:|
| 0 to 18 h | −2.07 ac-ft | −2.07 ac-ft |
| 18 to 19.2 h | −2.17 ac-ft | −2.13 ac-ft |
| 19.2 to 26 h | −715.07 ac-ft | +701.88 ac-ft |
| 26 to 40 h | −24.13 ac-ft | −1.66 ac-ft |

Yet the two pools change by the same 22,022 ac-ft over 19.2 to 26 h, within 1.3 ac-ft, and by the same 65,134.76 ac-ft over 72 h. Their stages agree within 0.0007 ft throughout. Integrated at every step, each run's reported flow closes its own pool balance (the table above).

The 1-minute balance of HEC-RAS 7.0.2 is therefore a sampling artefact of an undamped crest cycle, not a mass error. The engine keeps the same cycle and reports the flow it applies, so neither of them loses water. The cycle is not damped and its phase is not tuned ([agent contract](../AGENTS.md)). Away from the segment the water surface agrees in bulk: with breaches off, 99.77 % of the cells ever wet stay within 0.1 ft and 98.98 % within 0.05 ft at every row. The two largest differences are cell 83699 (5.65 ft) and cell 81551 (7.36 ft at 25 h), which HEC-RAS's own run log names as its largest cell water-surface error (7.78 ft).

| p01 | Switches | WSE max | Cells within 0.01 ft | Dam flow, max difference | Levee flow, max relative | Volume gap | Bitwise |
|---|---|---:|---:|---:|---:|---:|---:|
| Stock, as authored | default | 7.36 ft | 90.7 % | 3,902 cfs (4.1 % of peak) | 2.1e-3 | 5.5e-4 % | 125/297 |
| Stock breaches, calibration region removed | default | 7.36 ft | 90.7 % | 3,902 cfs (4.1 %) | 2.1e-3 | 5.5e-4 % | 119/277 |
| Stock breaches, calibration region removed | `CREST_WETTED_AREA=0` | 6.15 ft | 87.9 % | 3,900 cfs (4.1 %) | 5.3e-3 | 5.0e-4 % | 118/277 |
| Stock breaches, calibration region removed | `SUBMERGED_CREST=0` | stops at 17.83 h | - | - | - | - | - |
| Breaches off, calibration region removed | default | 7.36 ft | 90.6 % | 3,902 cfs (4.1 %) | 2.9e-3 | 5.5e-4 % | 119/271 |
| Breaches off, calibration region removed | `CREST_WETTED_AREA=0` | 6.15 ft | 90.1 % | 3,900 cfs (4.1 %) | 8.2e-3 | 5.0e-4 % | 118/271 |
| Breaches off, calibration region removed | `SUBMERGED_CREST=0` | stops at 17.83 h | - | - | - | - | - |

None is at L2. The switch names drop the `FAST_UNSTEADY_SWE_` prefix. By default the largest difference is at cell 81551 (7.36 ft at 25 h), the cell with the largest water-surface error in HEC-RAS's own run log. With the earlier crest-face area it is 6.15 ft. The wetted area still puts more cells within 0.01 ft, brings the levee flows closer, and starts the Upper Levee breach on the native step.

The Dam breach does not trigger within 72 h in HEC-RAS or in the engine. The Upper Levee breach does, inside the mesh. It starts at the native time (03JAN1999 04:11:30). Its width, bottom and side slopes are bitwise on all 382 rows from then, and the top on 381 of them. Breach flow is within 0.21 % (31.7 cfs of 18,000), and head and tail water within 0.001 ft. With the earlier crest-face area it starts 5 s (one step) late. The levee pipe of p01 is centred on its final invert; such a pipe grows up from the invert ([the opening](#the-opening)).

Stock p01 as authored gives the same hydraulics as with its calibration region removed, bit for bit in every graded figure, and adds the region's 20 datasets ([calibration regions](calibration-regions.md#swe-elm)).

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
  pipe opens when its top reaches the headwater. The bottom and the left and right side slopes then
  each reach their final values at independent constant rates over the rest of the formation time.
- **Overtopping.** The bottom falls from the crest as fast as the opening grows, and the left and
  right side slopes have their final values from the start.

## 1D inline and lateral structures

A 1D finite-difference plan without 2D areas runs with a breach under
`--allow-unqualified-feature plan.breach`. Each executable record must bind to an inline or a
lateral structure by its hydraulic node, and a record that binds to none refuses the plan.

| Structure | Admitted form | Refused |
|---|---|---|
| Inline | Ogee crest, sluice gates with prescribed openings, piping or overtopping | Rules, navigation, elevation-controlled or observed gates, user gate curves, culverts, a final breach that reaches a gate bay or the end of the crest |
| Lateral | Plain weir with a fixed coefficient into a storage area, overtopping | Gates, culverts, Hager coefficients, a receiver that is not a storage area, piping |

Time triggers, growth ratios other than the default and breach repair are
refused for both. Unequal non-negative left and right side slopes are supported.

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
refused. Their other features keep them off the route below.

## Lateral weirs into a 2D area

On the coupled 1D + 2D diffusion-wave route the same opt-in admits one breach, piping or overtopping,
of a lateral weir from a river reach into the 2D area.

Refused: more than one 2D area, 1D/2D iterations, more than one breach on a weir, a final breach that
reaches past the end of the crest, and a gate or culvert group in the breached weir. The SWE-ELM and 1D
finite-volume coupled routes refuse the breach as well.

The opening grows by the [rules above](#growth-rules). An open breach is cut into the crest pieces,
which take the breach weir coefficient and are split at the 2D face points like the rest of the
crest. A pipe discharges into the one cell behind its station, and its flow is part of the
structure and segment totals only.

**Tailwater in the opening.** Along the closed crest the tailwater runs linearly between the midpoints of
neighbouring 2D cells. Inside an open breach it follows another line, read from the segment flows
of three HEC-RAS 7.0.2 runs of Muncie: a cell's own stage at its midpoint, running to the *higher* of the
two neighbouring stages at the face point they share. With the reported stages this gives the
submerged segment flows within 0.5 cfs of 3,100 cfs; the closed-crest line is 8 cfs off. While the breach is
open, `Weir Submergence` is the flow-weighted mean over the pieces and `Weir Max Depth` is measured from the
higher of crest and tailwater.

**Results.** Stock Muncie p03 and p04 (72-hour event with a piping breach at lateral 13214), and p03 with
the breach changed to overtopping, each against its own one-core HEC-RAS 7.0.2 run made through RAS
Commander on Windows:

| Plan | Breach | Grade | Bitwise datasets | Max WSE (ft) | 2D cells within 0.01 ft | Breach flow (relative) | Any flow (relative) | Volume gap (acre-ft) |
|---|---|---|---|---|---|---|---|---|
| p03 | Piping | Below L2 | 73 of 175 | 0.0861 | 5,384 of 5,391 | 0.00031 | 0.0032 | 0.97 |
| p03 changed | Overtopping | Below L2 | 75 of 175 | 0.1038 | 5,383 of 5,391 | 0.00030 | 0.0031 | 0.97 |
| p04, with its calibration region | Piping | Below L2 | 77 of 195 | 0.0800 | 5,383 of 5,391 | 0.00032 | 0.0034 | 1.09 |

No plan is at L2, so the route stays an opt-in. The start time of the breach and its width, bottom and
side slopes match on every row, and its flow is within the L2 limit. What misses is elsewhere: 0.34 to
0.36 cfs in one 105 cfs segment of the unbreached lateral 7300, and the water surface of 7 or 8 cells for
some rows (largest at cell 1202, while the area fills). Cross sections are within 0.0041 ft and 0.03 %
of flow. The volume gap is 0.003 % of the inflow.

**Not compared.** A pipe whose outlet cell stands above the pipe bottom uses the storage-to-2D
submergence rule, which no HEC-RAS result here covers for this route.
