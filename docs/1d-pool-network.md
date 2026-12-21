# Storage areas in a 1D network

`--allow-unqualified-feature geometry.pool_network` runs a 1D finite-difference plan that joins one
river with several storage areas. Without the opt-in such a plan is refused under
`geometry.storage_areas` and `geometry.structures`. The result reports `unqualified`.

## Admitted form

The plan has bridges rated by the geometry preprocessor and at least two lateral weirs into storage
areas. It may also have inline structures and linear-routing connections between storage areas. Every
other structure type refuses the plan, as do 2D areas and the finite-volume engine.

| Part | Admitted |
|---|---|
| Lateral weir | Broad-crested with a fixed coefficient, from the reach into a storage area, without gates or culverts |
| Connection | Linear routing between two storage areas |
| Reach end | A storage area at the upstream end of a reach (end type 5 of the preprocessor) |
| Storage area | Constant area or an elevation-volume curve, with or without a lateral inflow hydrograph |
| Inline structure | The forms the 1D engine already solves, each under its own feature key |

Breaches of these structures need `plan.breach` as well. See [structure breaches](2d-breach.md).

## Equations

Each coupled storage area has its own row and column in the 1D matrix, so levels, river stages and
flows are solved together in each Newton iteration.

- **Storage row.** The change of volume over the step, with the surface area at the iterate, equals
  the sum of the lateral, connection, reach-end and hydrograph flows.
- **Lateral weirs.** Each weir enters the rows of its river sections and of its storage area. Several
  weirs may feed one storage area. The stations that attach the river sections to the crest are read
  as the execution text holds them, in eight-character fields. With the HDF values, the crest of
  RS 2700 on BaldEagleDamBrk sits 4.5e-5 ft off.
- **Crest pieces of lateral weirs.** The stations of the river sections on the crest split it into
  pieces, as the crest points do. On rows with bitwise equal stages, the segment flows of RS 11950,
  14800, 21200 and 74000 differ from HEC-RAS on nearly every row without this split and on almost
  none with it.
- **Submerged lateral weirs.** Where water flows back to the river over a partly wet crest piece, the
  submergence ratio takes the mean river stage of the whole piece. The crest and the storage level
  are averaged over the wet part only.
- **Linear routing.** When the higher level is above the connection's elevation, the hourly fraction
  given by the routing coefficient of that direction moves between the two storage areas. The volume
  is that of the receiving area between the two levels, counted from the connection elevation up. The
  flow enters the two storage rows without slopes, so it follows a changing level only through
  further iterations.
- **A storage area that heads a reach.** The first section stands at the level of the storage area.
  That equation takes the flow row of the section. The section's stage row (the continuity equation of
  the first segment) is then added to it, as for a reach fed by a 2D area. The flow of the first
  section leaves the storage area.

## Start

Levels come from the plan HDF. A storage area that heads a reach can be missing there; its level is
then read from the boundary sidecar, which lists every storage area after the steady boundary cards. A
storage area that heads a reach starts by supplying the initial flow of the first section.

With scheduled gates and a prescribed starting headwater, the steady profile uses that headwater above
the inline structure. The first output row of the structure holds the steady solution found before
the prescribed headwater replaced it.

## Output of a step that reaches the iteration limit

Such a step keeps the iteration with the smallest error. The rows of the lateral structures are those
of that iteration, as the velocities already were. On p04 step 5119 the native weir total and
tailwater equal the native storage-area row bit for bit. This rule applies to every 1D plan.

## Inflow hydrographs

The ordinates of an upstream flow hydrograph come from the boundary sidecar, which HEC-RAS reads, and
not from the plan HDF. The two differ by float32 rounding of the text. This rule applies to every 1D
plan; a count that differs, or a value more than 1e-4 of itself away, refuses the plan.

## Uniform lateral inflow across structures

A uniform lateral inflow is shared by segment length. Segments spanned by a bridge, culvert or
inline structure take no inflow and do not count in the length, so the other segments receive the
whole hydrograph. This rule applies to every 1D plan. Before, the engine counted the structure
segments and lost their share. `Flow Lateral` still shows the uniform rate times the length at the
section above a bridge, as HEC-RAS writes it.

## Results

Compared with HEC-RAS 7.0.2. The shortened runs are the same plans with an earlier end time and
20-second output. Flow is the largest difference relative to the peak of its own dataset.

| Run | Grade | Bitwise datasets | Max WSE (ft) | Max flow (relative) | Volume gap (acre-ft) |
|---|---|---|---|---|---|
| BaldEagleDamBrk p04, first 25 h | L2 | 354 of 367 | 0 | 0 | 0 |
| BaldEagleDamBrk p04, first 32 h | L2 | 233 of 367 | 0.000061 | 0.00088 | 0.031 |
| BaldEagleDamBrk p05, first 41 h | L2 | 265 of 367 | 0.000061 | 0.000023 | 0.0052 |
| BaldEagleDamBrk p06, first 25 h | L2 | 267 of 370 | 0.000061 | 0.000018 | 0.0020 |
| BaldEagleDamBrk p06, first 33 h | L2 | 179 of 370 | 0.00012 | 0.000041 | 0.064 |
| BaldEagleDamBrk p06, first 35 h | Below L2 | 176 of 370 | 0.00012 | 0.00115 | 0.091 |
| BaldEagleDamBrk p04, whole plan | Below L2 | 108 of 367 | 0.00031 | 0.0152 | 0.038 |
| BaldEagleDamBrk p05, whole plan | Below L2 | 201 of 367 | 0.0093 | 2.91 | 0.028 |
| BaldEagleDamBrk p06, whole plan, 20-second output | Below L2 | 93 of 370 | 0.00018 | 0.00179 | 0.056 |

All ten stock 1D plans of BaldEagleDamBrk (p02 to p11) solve under the opt-in. p06 needed the
iteration rule [below](#max-iter-wo-improvement). Against HEC-RAS 7.0.2 (one core, oneMKL, Linux),
every whole plan has water levels within 0.01 ft except p03 (0.0137 ft) and p11 (0.0173 ft). Every
whole plan misses the flow limit, at 1.3e-3 (p08) to 2.91 (p05) of the peak. p06 misses it at
1.79e-3; its first 33 hours are L2.

The shortened runs stop before the differences of the whole plans begin, so they show the equations
and not a whole flood. Water levels of both whole plans are within the 0.01 ft limit. Their flows are
not: the largest p05 value is a difference of 527 cfs in the storage-area flows, whose peak on the
hourly rows is 181 cfs. It comes from the lateral weir at RS 2700.

The flows that fail belong to lateral weir segments and storage areas. Where the two levels of a
submerged weir are almost equal, both programs change between two flows from step to step, and one
float32 step of the stage decides which. On p04, 924 of the 941 differing rows of one segment at
RS 102900, and 983 of the 1,109 of one at RS 35300, stand at such a change. Both programs change
about equally often, at different steps. Such rows match only when the stages are bitwise equal, so
the network stays an opt-in.

## Max Iter WO Improvement

BaldEagleDamBrk p06 sets `1D Maximum Iterations Without Improvement`. It used to stop under
`plan.max_iterations_without_improvement` and now solves. This rule applies to every 1D
finite-difference plan; `0` sets no limit, and a negative or non-finite value is refused under
`plan.max_iterations_without_improvement`.

Every iteration whose error is not below the best error of the step adds one to a count, and an
improvement sets it back to zero. When the count reaches the setting, the iterations end and the step
keeps its best iteration, as it does at the iteration limit. Converging in the same iteration comes
first.

The rule was identified on p06 rebuilt with one-second output and with settings other than its own. It
gives the native iteration count on every stalled step, except near steps 7126 to 7131, 7643 and 10510,
where the stages already differ by a float32 step. Two variants of the count give the same result on
all of these runs, so the data cannot tell them apart.
