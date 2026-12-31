# Storage areas in a 1D network

A 1D finite-difference plan can join one river with several storage areas. A plan compiled by HEC-RAS
6.6 runs [by default](#hec-ras-66). A 7.0 plan needs
`--allow-unqualified-feature geometry.pool_network` and its result reports `unqualified`; without the
opt-in it is refused under `geometry.storage_areas` and `geometry.structures`.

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

## Bridge and culvert rating warnings

During a 1D finite-difference solve the engine checks each bridge and culvert against its stored
rating family. If any lookup leaves the table, the solve receipt includes a warning and a
`engine_report.summary.htab_extrapolations` list. Each entry gives the structure, kind and counts.
The same summary is available when the solve stops during time stepping. In-range solves omit
the list.

- `trials` counts out-of-range matrix evaluations, including Newton iterations later discarded.
  `accepted` counts out-of-range states at the start, during warm-up and after accepted steps.
- `high_tailwater` and `low_tailwater` count lookups outside the elevations of the selected
  submerged pair. A dry tailwater that selects free flow alone does not count as extrapolation.
- `free_flow` and `submerged_flow` count discharges above the last point of the corresponding
  curve. A single lookup can cross several limits. The endpoints themselves are in range.

Review the indicated HTAB limits and convergence history before relying on the affected results.
The range check leaves the interpolation, curve selection and solve status unchanged.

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
  submergence ratio takes the mean river stage over the part of the piece where the river or the
  storage level is above the crest. That is the whole piece on these plans, and it keeps the
  direct-coupled BE17b at the error of the wet part. The crest and the storage level are averaged over
  the wet part only.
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

A storage area that starts above the lowest crest of a lateral weir draining into it, on a plan
without warm-up, takes the submerged crest law at the start, as a reach receiver does. Its first
output row books that weir's spill, not only the spill of the first weir of the network (Baxter
p02, RS 33042 into Southside: native -81.51 cfs; every segment flow of the row is bitwise). Such
a start used to stop the solve under `structure.lateral_submerged_start`; a Hager weir keeps its
own start. Baxter p02 (with `geometry.pool_network`, one core, oneMKL, Linux) now solves at
0.0028 ft and 5.8e-3 relative flow, 42/127 datasets bitwise, below L2: from row 18 the stages part
by float32 steps, and at row 38 the one wet crest piece of RS 33042 turns to reverse flow at
-12.10 cfs against the native -15.28 cfs (the storage level 0.0009 ft apart).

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
1.79e-3; its first 33 hours are L2. p08 and p11 need `structure.inline_gate_regimes` as well
([known gaps](known-gaps.md)); with it p08 is L2 (9.6e-4).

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

The lower surface of a reverse flow over a crest piece is the river's mean over the wet union of the
piece. Where the river-wet and tailwater-wet parts overlap, that mean is not taken below the river's
mean over the whole piece, which is the surface that chooses the direction. Without the floor, a
piece that turned reverse jumped from no flow to a ratio below one. On Baxter p02 the notch of
RS 33042 (crest 70 ft to 66.08 ft over 40 ft) lies under a pool within 0.0005 ft of the river mean,
and each switch added about 12.7 cfs of reverse flow: a sawtooth of 5 to 6 steps that HEC-RAS 7.0.2
does not show. On the plan rebuilt with 20-second output the floor takes it from 0.0029 ft and
2.1e-2 relative flow to 0.00056 ft and 1.4e-3. The stock plan under the opt-in is L2: 0.00043 ft,
1.4e-4 relative flow, 43 of 127 datasets bitwise (0.0028 ft and 5.8e-3 before). The shortened
BaldEagleDamBrk runs above keep their figures. The direct-coupled BE17b derivative keeps its
largest differences (0.0121 ft, 2.27e-3), though not every value.

Traced at 20-second output, the remaining BaldEagleDamBrk misses are of the kind described above.
The natives were rebuilt with the output interval at the computation interval, and their hourly
rows are bitwise the stock natives'.

- **p04:** no water level differs by more than four float32 steps (0.00024 ft) in the whole plan,
  while lateral segment flows differ by up to 33 cfs.
- **p06, p07 and p10:** the failing row is RS 102900 segment 1 at hour 36. Stages one float32 step
  apart (675.493286 ft and 675.493347 ft) give a submerged reverse flow, at 0.019 ft of head, that
  differs by 17 cfs.
- **p02:** RS 2700 segment 3 changes direction at hour 15 on a 0.002 ft state difference. Natively
  the river mean is 542.8834 ft against the pool's 542.8808 ft.

With the floor, p09 falls from 1.7e-2 to 1.7e-3 relative flow. p02 rises from 3.6e-2 to 1.1e-1 at
that hour-15 row (forward 94.9 cfs natively, reverse 64.4 cfs here), and its later rows come
closer. p08 stays L2, and p02 to p07 and p09 to p11 stay below it.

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

## HEC-RAS 6.6

A plan compiled by HEC-RAS 6.6 runs without an opt-in. The form is wider than the 7.0 one: one lateral
weir is enough, lateral weirs may have culverts, a connection between two storage areas may be a weir
rated by the geometry preprocessor or a level weir with one culvert group that has no table, and a storage area may lack a starting level. The rules that
differ from 7.0.2 are in the [rule table](rulesets.md#rule-differences): crest points at every attached
section, the river mean of a whole crest piece in reverse flow, and a storage balance that rounds segment
by segment.

Why it is admitted, when the 7.0 network is not:

- With 20-second output, every river section of BaldEagleDamBrk p04 is bitwise for the first 7,142 of
  its 15,120 steps, 39 of 84 hours.
- After that the levels differ by one float32 step (0.00006 ft). RS 35300 is then a nearly drowned weir,
  with 0.04 ft between the two levels. That one step moves its flow by 2 to 37 cfs from one step to
  the next, up to 1.5 % of the peak. No water level in the hourly output differs by more than 0.00025 ft.
- BaldEagleDamBrk p05 and Baxter p02 are L2 over the whole plan.

So a 6.6 plan of this form can miss the 0.001 flow limit on a nearly drowned lateral weir or storage
connection, as p04 does, while its water levels hold. Such a miss cannot be closed by a rule: both
programs solve the same equations from levels that differ in their last digit.
