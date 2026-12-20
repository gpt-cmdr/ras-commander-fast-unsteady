# Same-mesh SA/2D connections (design C)

A same-mesh SA/2D connection is a weir, dam or levee whose upstream and downstream sides are the
same 2D flow area. Supported forms run through an **experimental opt-in**, on diffusion wave and,
for mesh overflow without a gate or culvert, on fixed-step [SWE-ELM](#swe-elm).
The default path refuses it. To run the experiment, pass:

```text
fast-unsteady solve <PLAN_HDF> --out <RESULT_HDF> --allow-unqualified-feature geometry.same_mesh_experimental
```

The capabilities report lists `geometry.same_mesh_experimental` in `unqualified_features_used` when
it admits the experimental route. A completed solve records that key in the top-level
`unqualified_features_used` array of the `fast-unsteady-solve/v1` receipt. It also adds
`unqualified feature used: geometry.same_mesh_experimental` to JSON `corrections` and writes the
key to the `Fast Unsteady Unqualified Features Used` attribute on `Results/Unsteady/Summary`.
The attribute joins multiple keys with `; `. Each recorded key produces one stderr warning:

```text
Warning: unqualified feature used: geometry.same_mesh_experimental. Experimental results are for qualification only.
```

The `geometry.same_mesh_connection` refusal lists the properties that place a connection outside
the experiment's scope.

### Connection lines and area precipitation

With the opt-in, on a 2D-only diffusion-wave plan:

- A `Geometry/Connections` group that holds only `Names`, `Polyline Info`, `Polyline Parts` and
  `Polyline Points` is accepted as `geometry.same_mesh_connection_lines`. Its names must be those
  of the structure rows, every row a connection with the same 2D area on both sides. Any other
  member or row keeps the `geometry.sa_2d_connections` refusal.
- An opted-in area precipitation record (`bc.2d_precipitation_hydrograph`) may run beside the
  connections when every structure row is one of them. No HEC-RAS comparison of the combination
  is recorded here; grade a result before relying on it.

## Experimental form

- routing type 1 (`Weir/Gate/Culverts`), with no rating-curve family. `Use RC Family` may be set
  only where the structure's `RC (Count)` in `Geometry/Structures/Table Info` is 0: the flag then
  selects no curve. Such a connection always needs the opt-in;
- overflow through the 2D equations (`Use 2D for Overflow`), on a broad-crested or ogee crest;
- at most one conventional sluice gate group (method 0, head reference 0), cut to what stock
  BaldEagle p06 uses: no momentum, Rehbok or Kindsvater-Carter option, a broad-crested gate
  spillway shape, no user curve set, and a prescribed opening that is constant over the run,
  above 0 and at most the gate height. Anything else is refused before the run, with one
  detail per gate group;
- with a gate group, the water surface as the weir reference (`Use WS for Weir Reference = 1`).
  With it off the plan is taken to ask for energy-grade heads (assumption), which are not
  implemented;
- no override HW/TW connectivity, or velocity transfer into 2D;
- a breach only with the further opt-in `plan.breach`, on a diffusion-wave plan, and not beside a
  culvert or weir-equation overflow ([breaches](2d-breach.md#same-mesh));
- a 2D-only plan under the HEC-RAS 7.0 rule set. On diffusion wave one storage area with one
  storage-to-2D connection may stand beside the same-mesh connections. SWE-ELM takes only the mesh
  overflow, without a gate group, culvert or storage connection, on a fixed step.

The original form uses mesh overflow. The crest tables below apply to that method. The plan HDF's
`Use 2D for Overflow` (`Geometry/Structures/Attributes`) is the setting of the geometry card
`Conn OverFlow Method 2D`: BaldEagle g09's Sayers Dam (the retained N1, p03 and p06 results) and
g11's Dam (p18) have the card `True` and the column 1.

### Additional experimental switches

Set these environment variables to `1` alongside the `geometry.same_mesh_experimental` opt-in.
Each variable defaults to `0`. The capability guard reports unsupported combinations under
`geometry.same_mesh_connection`.

| Variable | Admitted form |
| --- | --- |
| `FAST_UNSTEADY_SAME_MESH_CULVERT` | One level barrel with coincident end stations in an ungated connection with mesh overflow. The barrel moves water between its two cells while the crest continues to overflow through the mesh. |
| `FAST_UNSTEADY_SAME_MESH_WEIR_EQUATION` | A level broad crest over one mesh face with `Use 2D for Overflow = 0`, and a plan submergence decay exponent from 1 to 3. |
| `FAST_UNSTEADY_SAME_MESH_USER_GATE` | One method-4 gate group with head reference 0, a compiled headwater-only curve, and prescribed openings. This form also requires the weir-equation switch. |

For a method-4 gate, the higher water surface supplies the curve's stage. Flow is signed from the
geometric headwater side to the tailwater side. A closed gate passes zero flow. Below the first
tabulated opening, flow increases linearly from zero to that opening's curve. A one-core HEC-RAS
7.0.2 Chippewa reference exercised reverse flow and closure with `Use WS for Weir Reference = 1`.
The configuration with that flag off still needs a native comparison.

These routes are limited to US customary units. Qualified production routing, bridge mode, culvert
groups with multiple barrels, and cross-area culverts remain outside this experiment.

### Weir submergence decay exponent

A non-default `1D-2D Weir Flow Submergence Decay Exponent` acts only on weir-equation overflow.
The same-mesh route above already accounts for it. `--allow-unqualified-feature
plan.weir_submergence_decay_exponent` also admits it on any 2D-only diffusion-wave plan whose
structures are all connections between 2D flow areas with `Use 2D for Overflow = 1`. The run is
recorded as unqualified; no HEC-RAS comparison covers it.

## Method

- **Crest preparation.** Before the face tables are built, each interior face-point station the
  crest profile lacks is inserted by linear interpolation (float32). Each face's table then spans
  exactly its own stations, so a stepped face's last knot comes from its own crest section. Water
  above that knot stops the run (`geometry.same_mesh_crest_above_last_knot`), which can happen at a
  lower stage than it did when the table reached the neighbouring profile points.

  A crest that lies below a face's cells keeps its printed elevations. HEC-RAS 7.0.2 logs that it
  raises such a weir to the cell minimum ("The weir was raised a maximum of ..."), but the face
  sections are not raised. On a 26-face connection whose crest lies up to 18.33 ft below both
  cells of four faces, native reports flow over those faces while both cells stay dry. On the
  deepest face the reported flow over the face velocity is 401.21 ft2 on six rows, the printed
  crest's section at the bed-limited face stage of the two dry cells (80.777 ft; 401.21 ft2). A
  crest raised to the 82.838 ft cell minimum has no section at that stage. The earlier preparation
  raised such crests, which blocked these faces until a cell rose above its minimum, ponded water
  on both sides of the connection and moved the water surface of the area downstream.
- **Overflow.** The crest overflows through the connection's ordinary mesh faces. Each crest face
  gets a new face table, built from the prepared crest profile at elevation knots (HEC-RAS 7.0.2's
  rule as read from the solver; see the coverage below):
  - the crest points that bracket the face give bottom and top; the knots run from bottom in steps
    of `max((top - bottom) / 50, 0.5)` ft (float32, repeated addition) until one reaches top;
  - each row holds the exact section there: area and wetted perimeter, vertical steps included,
    with zero area at the bottom; `R = A/P` per row;
  - one more row 100 ft above the crest top is ours: the section above the last knot is not
    established. A flat face reads it and the row keeps the face exact; a stepped face never reads
    it, because the run stops first (see below);
  - the face table's first-row Manning's n;
  - between rows the ordinary face-table interpolation applies (area and `R` linear in stage).

  What the natives cover. On BaldEagle N1 (gate group removed, 7.0.2, one core), the rows at these
  knots reproduce native's flow on the two stepped spillway faces to float32 rounding (residual rms
  5e-7 over 41 minutes) and on the two flat faces (5e-7). The stepped faces there use
  `dz = 26/50` ft and reach knot 2, counting the bottom as knot 0 (658.04 ft; heads up to
  1.45 ft over the 657 ft notch). The stock p06 native confirms the section's area to knot 5
  (659.60 ft; heads up to 2.78 ft), but area is linear in stage below the crest top, so it does
  not test the knot positions. Not covered by any native:
  - the 0.5 ft floor of `dz` (crest ranges under 25 ft), and crest ranges other than 26 ft;
  - stepped faces above knot 2 for the radius, and above knot 5 for the area;
  - the range above a stepped face's last knot (stages above the crest top): the run stops there.
    On a flat face the cap row is the only row above the single knot; N1 matches it to heads of
    1.45 ft in the fit window, and N1's flat faces read it at heads up to 13.4 ft over the whole
    run, which grades L2 against HEC-RAS 7.0.2.

  p06 cannot settle the radius above knot 2. A back-out of `R` from its face flows was planned
  before its results were read. The method's own error is 2.2e-3 to 7.0e-3, measured on the flat
  faces, where both sections give `R` = depth. That error is larger than the predicted difference
  between the knot table and the exact section in intervals 3 to 5 (0 at the knots, 1.2e-4 to
  2.8e-3 at the interval middles).
- **Reads above the last knot.** A step reads each crest face's table at the face water surface
  of the step's start state. When a stepped face (more than one knot) would be read above its
  last knot, the run stops before that step under the key
  `geometry.same_mesh_crest_above_last_knot`: exit 3, `verdict` `refused`, no results. The detail
  names the connection, the mesh face, the height above the knot and the hour. The section above
  the last knot is not established, and no HEC-RAS result has been compared with that range. The
  stop is a run-time stop: `capabilities` cannot know the stages, so it reports the plan as
  before. A gate face is checked like any other: its crest flux runs beside the gate transfer
  (see the gate group below). In the retained 7.0.2 results of BaldEagle N1 and p06 the highest
  headwater or tailwater cell report is 670.63 ft and 667.07 ft, against the stepped faces' last
  knot of 683.00098 ft, so neither plan reaches the stop.

  A face that an open breach has cut is not stopped, because HEC-RAS results do cover it:
  [breaches of same-mesh connections](2d-breach.md#parity) read such faces up to 39 ft above the
  last knot of the cut table and stay within L2. The faces beside the cut keep the stop.

  `--allow-unqualified-feature geometry.same_mesh_crest_above_last_knot` (with the same-mesh
  opt-in) lifts the stop and reads the row above the crest top there: the exact section, so the
  area grows by the face's station width per foot of stage and the wetted perimeter stays that of
  the top. The run is recorded as unqualified and its stepped reads are still counted in
  `same_mesh_cap_rows`.

  What the natives cover above the last knot. Four derived gated p03 plans multiply every face
  and cell Manning's n by 5, 15, 40 and 80, so that the reservoir rises over the crest. Each has
  its own one-core HEC-RAS 7.0.2 result. With the opt-in, the engine's reads on the stepped Sayers
  Dam faces reach 0.38, 4.34, 9.12 and 7.08 ft above 683.00098 ft:

  | Plan | Largest read above the knot | Max dWSE | Connection flows | Result |
  |---|---|---|---|---|
  | n x5 | 0.38 ft | 0.0089 ft | 0.65 cfs | L2 |
  | n x15 | 4.34 ft | 0.0193 ft (cell 17720, far from the dam) | 0.40 cfs | L2 fail |
  | n x40 | 9.12 ft | 0.0092 ft | 0.82 cfs | L2 |
  | n x80 | 7.08 ft | 0.0115 ft (headwater samples) | 1.56 cfs | L2 fail |

  On x15 the connection's `Structure Variables` match native to 0.02 cfs on every row above the
  crest. The miss is a high cell (bed 736.8 ft) far from the connection, whose slow drainage drifts
  to 0.019 ft, plus one 0.019 ft row on the headwater cell as the gate first opens. On x80 every
  cell is within 0.0097 ft, and `Maximum Water Surface` is bitwise. The 0.0115 ft is on the
  connection's headwater samples during the submerged event, before the crest overtops. These
  four plans cover one crest geometry: Sayers Dam's 26 ft range with `dz = 0.52` ft. They do not
  test the 0.5 ft floor or other ranges, so the stop stays the default.

  A flat face (one knot) is not stopped: it reads the cap row at every wet step. For runs with a
  same-mesh connection, `engine_report` carries `same_mesh_cap_rows` with the largest head over a
  flat face's knot in `flat_largest_head_ft` and `range_compared_with_hecras: false`. Its
  `steps`, `faces`, `largest_height_ft` and `at` count stepped-face reads above the last knot, which
  a finished run cannot have, so they stay 0 and `null`. The tally resets only at hour 0, the start
  of a CLI run. A caller that restarts a model in the middle of a run without passing hour 0 gets
  the counts of both runs together.
- **Gate group.** Each opening moves flow between its headwater and tailwater cells. The mesh face
  that holds the opening keeps its own crest flux beside that transfer: once the water is over the
  crest, HEC-RAS 7.0.2 reports velocity on the gate face too. On the derived p03 plan with n x80,
  the gate's segment carries the gate flow plus 588 cfs over its face, 9.9 ft above the crest. `H` and `T`
  are the head water and tail water above the gate invert, `B` is the gate opening, `W` its width
  and `S = max(T, 0) / H`, all in float32:

  | Flow | Where | Law |
  |---|---|---|
  | Weir through the opening | `H <= B` | `Cw W H^1.5` |
  | Transition | `B < H < 1.25 B` | linear in `H` from the weir flow to the flow above the opening |
  | Free sluice | above the opening, `S < 0.67` | `sqrt(2g) Cs W B sqrt(H)` |
  | Submerged sluice | above the opening, `0.67 <= S < 0.8` | the sluice law with `3 (H - T)` for `H`, moved linearly in `S` toward the orifice flow above 0.67 |
  | Orifice | above the opening, `S >= 0.8` | `Co W B sqrt(2g (H - T))` |

  With the tail water above the head water the two sides swap: the same law from the tail water,
  and the flow is negative. Level water moves nothing.

  What HEC-RAS results cover: free sluice flow (below) and, with the tail water below the invert,
  weir flow and the transition. With the head water higher, the derived p03 plans with n x40 and
  x80 (above) also cover:
  - weir flow with the tail water above the invert, to `S = 0.71`;
  - the transition, to `S = 0.88`;
  - the submerged sluice with the `3 (H - T)` head and its blend, from `S = 0.67`;
  - orifice flow with the gate group's `Orifice Coef`, at `S = 0.80` to 0.85.

  On those rows the law at native's reported stages is within 0.7% of native's Gate Flow, the same
  spread as the free-sluice rows, where the reported stage lags the evaluated one. The engine's
  own Gate Flow is within 0.45 cfs, and the cell water surface within 0.0097 ft, through the
  submerged event. **Assumptions**, not compared with HEC-RAS on a same-mesh connection: any state
  at `S >= 0.9`; weir flow on the broad-crested submergence curve of the 1D weirs from
  `S = 0.76`; and the swap of sides (tail water above head water). On another spillway shape the
  law has no value below `1.25 B` of head with `S >= 0.76`.

  `2g` is twice the plan's `Gravity` attribute (`Plan Data/Plan Parameters`), in float32; a plan
  without the attribute uses 64.348 (2 x 32.174, an assumption: no such plan has been compared),
  and a value that is not a positive number stops the read. BaldEagle p06 stores 32.174, so its 2g is 64.348, and its results confirm the
  law on their own: on 3161 free-sluice rows of steps without outer iterations, Gate Flow is
  within one float32 step of the law, while 64.3481 puts every row 6e-7 to 8e-7 high. These rows
  cover heads of 40.9 to 66.8 ft; the weir and transition rows are covered only by a full p06
  comparison. The gated BaldEagle p03 base plan stores 32.17405: of its 3994 free-sluice rows,
  110 are within one float32 step of the law with 2 x 32.17405 and 49 with 64.348. The check does
  not separate steps without outer iterations, so those rows support the plan value without
  isolating it.
  The storage-area connection gates, the two-mesh connection gates and the breach pipe orifice read
  the same `Gravity` (with the same default); on the plans that store 32.17405 they give the
  64.3481 they used before. That these three laws take the same 2g is an assumption: only the
  same-mesh gate on p06 has HEC-RAS rows that decide it. Other structures keep their own constant
  until their own HEC-RAS results decide it.

  The run stops under `geometry.same_mesh_gate_range`, with exit 3 and no results:
  - on a submerged state outside the compared band, with the gate open, at the stage a step
    starts from or ends at: `S >= 0.67` with the tail water above the head water, or `S >= 0.9`
    either way round. No accepted state may rest on a piece that has not been compared with
    HEC-RAS. A state from `S = 0.67` up to 0.9 with the head water higher runs (see above);
  - where the law has no value at a stage it is evaluated at (`H < 1.25 B` with `S >= 0.76` on a
    spillway that is not broad-crested);
  - on an opening above the gate height (a schedule that shows one is refused before the run).

  The detail names the connection, the gate group, the hour, the head and tail water and the
  opening. `capabilities` cannot know the stages, so it reports the plan as supported; the stop is
  a run-time stop (see `known-gaps.md`).
- **Coupling.** These are this engine's own rules, and each is an assumption. A gate is
  evaluated once per outer iteration, at the stage entering it: on the first, the stage the step
  starts from. With the higher water at or above `1.25 B` (sluice and orifice), the transfer
  inside the iteration is the applied value plus the upstream cell's tangent, and its `dt dQ/dH`
  is added to that cell's diagonal; the other side is held. Below `1.25 B` (weir and transition)
  the applied value is held for the whole iteration, with no tangent. The stages the inner solves
  pass through never reach the law.
  - **Tangent.** It is the slope of the flow at the held stage, above the opening. In the
    submerged branches it is the flow exponent over the branch head. Below `1.25 B` there is none.
    On the derived p03 plan an earlier form carried a weir tangent and a blended one through the
    transition. It converged in fewer outer iterations than HEC-RAS 7.0.2 and missed L2 by
    0.405 ft. With the flow held, all 22 weir rows and 6 of the 8 transition rows take native's
    outer-iteration count, and the plan grades L2 (Parity, below).
  - **Relaxation.** Entering each outer iteration after the first, each gate group's flow is
    relaxed toward the flow applied before, with weights that depend on the iteration and on how
    much the flow changed (`gate_coupling.rs`; assumption).
  - **Flow test.** A step does not end on an iteration whose evaluation moved a group's flow by
    more than the plan's `1D-2D Minimum Flow Tolerance` (0 when unset) and by more than
    `1D-2D Flow Tolerance` percent of the larger of the two flows, unless the plan's maximum
    iterations are reached. A plan with a gate and without a positive `1D-2D Flow Tolerance`
    stops the read.
  - **Local grid.** A later outer iteration's local grid takes the applied value without the
    tangent. It ends the step, so it is skipped while the flow test holds the step open. Its
    right-hand side carries every transfer that moves water between two cells beside a face's own
    flux: the gate and the same-mesh culvert barrel. Before, the local grid left those transfers
    out, which is harmless only while the gate replaced its face's flux. The barrel's results have
    not been graded again since this change.
- **Reported flows.** Gate Flow is the relaxed flow of the step's last evaluation. The segment
  that holds a gate reports that value plus the gate face's crest flux; the volume balance carries
  the gate value plus the tangent (none below `1.25 B`). Before any step (a run without warm-up steps) the first row is the law at the starting
  stages.

  Set `FAST_UNSTEADY_ZERO_INITIAL_WEIR_FLOW=1` to write zero segment flow at time zero for an
  ungated connection. The one-core Chippewa weir reference reports that initial value while the
  crest face already carries velocity. The switch defaults to off and affects only that report
  row.

  A level culvert with a single-face broad crest and usable weir equation settings reports the
  weir equation discharge at time zero. Following rows report the mesh-face overflow. The one-core
  Chippewa 7.0.2 culvert reference exercises this transition during a wet start.
- **Warm-up and wetting.** The connection's headwater and tailwater cells seed the active grid at
  level 0, like wet cells (five hops). Boundary-condition cells start one hop out. The area takes
  the connection warm-up steps.
- **Outputs.** `2D Flow Areas/<area>/2D Hyd Conn/<name>` and `SA 2D Area Conn/<area> <name>`, in
  the native layout without `Weir Variables`. In the base block the second name is a hard link to
  the first, one group under two names, as in the BaldEagle N1, p03 and p06 natives; the DSS blocks
  hold only the second. A connection without gates reports its `HW TW Cells` water surfaces and
  its `HW TW Segments` stages at the stage the step started from: the accepted state of the step
  before, and on the first row the start of the last warm-up step (BaldEagle N1,
  7.0.2). Segment flows, the mesh and every other output keep the accepted state, and a
  connection with gates reports the accepted state. On N1, Base rows 0-193 match native bitwise;
  from the first overflow row on, cells match to one float32 step, as the mesh does, and a
  segment stage, the mean of two cells, to two. The DSS block
  is not bitwise: minutes 77 and 1399 differ by one float32 step. Those steps fall between Base rows,
  so the input of those steps cannot be compared there. An area with a same-mesh connection reports its
  flow-boundary flows on the first row after its warm-up steps, as later rows (N1 `Upstream Inflow`
  1000 cfs). Without warm-up steps the first row follows the first-output-row rule in
  [known gaps](known-gaps.md): 0 with a ramp above 0, the hydrograph's first ordinate with a
  ramp of 0 (BaldEagle p06). That row's flow lines report each face at its cell stage, not
  floored at the face invert, and the line at its lowest face stage (BaldEagle p06; an
  assumption for another such plan).
  Without warm-up steps a gated connection's first row is computed at
  the starting stages (an assumption; with the headwater below the gate invert every opening reads
  0 cfs, as on BaldEagle p06).
  A connection without gates gets no gate datasets
  or groups, as native writes none. Its `Structure Variables` has four columns: Total Flow and
  Weir Flow (both the sum of the segment flows) and Stage HW and Stage TW, the accepted stages of
  the headwater and tailwater cells of the face interval that holds the low point of the
  centerline profile (the first one on a tie). `Weir Sta for WS HW` and `TW` are that station.
  On two benchmark plans this matched all 19 such connections on every row. A connection
  without a centerline profile has no such station: the dataset is left out and reported as an
  [omitted output](omitted-outputs.md) (`connection_output`, exit 4).
- **Gated outputs.** `Structure Variables` holds Total Flow (weir plus gate, in float32), Weir
  Flow, Stage HW, Stage TW and Total Gate Flow; the stages are the accepted stages of the first
  opening's cells.
  - The segment that holds a gate reports the step's final gate flow (the value in Total Gate
    Flow) plus its face's crest flux. The law is not evaluated again at the accepted stage.
  - Weir Flow is the crest flux summed over every face, the gate's face included. That is the
    segment total minus the gate flow. BaldEagle p06 matches it on all 257 rows with overflow (to
    7.3e-4 cfs), but its gate face never overtops. The derived p03 plan with n x80 overtops it,
    and native's Weir Flow there equals the segment total minus Gate Flow. The engine matches
    native's Weir Flow on those rows to 0.013 cfs.
  - The stages refer to the midpoint of the openings' station extent, as read from the
    HEC-RAS 7.0.2 solver. p06's two openings confirm 5268 ft but cannot tell the midpoint from
    the mean; for three or more unevenly spaced openings it is an assumption.
  - Gate Area is the area of one opening at the head the law was last evaluated at, the stage
    entering the step's last outer iteration. Known difference: on five one-minute p06 rows with that head just below the full opening,
    native's area is up to 0.155 ft2 smaller. It is not reproduced.

## Parity

The fixture is the derived BaldEagle p03: Sayers Dam, breach disabled, calibration region removed.
The derivative has its own one-core HEC-RAS 7.0.2 reference. The candidate run used oneMKL; faer
was not measured on this form of the gate coupling. The run passes
`--allow-unqualified-feature geometry.same_mesh_experimental` and is graded with
`harness/compare.py`.

The derived p03 result **reaches L2** (L1 fail).

| Measure | oneMKL |
|---|---|
| Water surface, max difference | 0.00879 ft (row 98, cell 17848); no row above 0.01 ft |
| Boundary and structure flows, max difference | 0.742 cfs (relative 1.9e-5) |
| Face velocity, max difference | 0.063 ft/s |
| Volume gap | 3.9e-7 % of the inflow basis |
| Wet/dry extent | 1 disagreement, 0 beyond the water-surface limit |
| Bitwise result datasets | 69 of 144 |

- **Iteration counts.** On the 433 output rows the outer count equals native's on 428. All 22
  weir rows take native's three outer iterations.
- **Connection outputs.** Geometry datasets are bitwise. Gate Flow is within 0.41 cfs. Headwater
  and tailwater stages are within 0.0068 and 0.0082 ft. Gate Area is within 0.054 ft2.
- **Before the present coupling.** The weir and transition tangent converged the weir rows in
  one or two outer iterations against native's three, and missed L2 at 0.405 ft. An earlier
  form, without relaxation and the flow test, missed at 0.042 ft.

### Derived plans

The derived plans below take the same opt-in. The four with raised Manning's n also pass
`--allow-unqualified-feature geometry.same_mesh_crest_above_last_knot` (see the table in
Method). The inflow-scaled plan (every hydrograph ordinate x8) misses L2 at 0.396 ft from row 0.
That plan already differs at the end of warm-up, before any gate flow, so its miss is not a
connection result.

Follow-up toward L1: private issue #24.

## Courant stepping

The diffusion-wave Courant loop steps same-mesh connections. Gates and crest faces run inside
each accepted step at that step's own length, as on a fixed step, and an ungated connection
reports the stage its step started from. The connection rows are taken at time zero and after
every accepted step, and each output block picks its rows from them:

| Block | Rows |
|---|---|
| Base Output | the computation rows at the base output instants |
| DSS Adaptive Hydrograph Output | every accepted step |
| DSS Hydrograph Output | the rows of the block's own instants; `HW TW Segments` `Flow`, `Water Surface HW` and `Water Surface TW` are one row of zeros (shape 1 x segments), as HEC-RAS 7.0.2 writes them under Courant stepping |
| DSS Profile Output | the computation row at each profile instant |

The plan needs `--allow-unqualified-feature plan.2d_adaptive_time_step` beside
`geometry.same_mesh_experimental`. Two-mesh and storage-area connections are still refused under
Courant stepping (`route.model_rejected`), and so is any connection under the multirate screen
and the VRAM-resident driver.

Graded against one-core HEC-RAS 7.0.2 (oneMKL, Linux, one thread) on derivations of
BaldEagleCrkMulti2D, all with the calibration region removed. Each fixture has its own native.

| Fixture | Plan | Step clock | Water surface, max | Flow, max rel | Level |
|---|---|---|---:|---:|---|
| p03, fixed step | breach off, Sayers Dam gate, no rain | - | 0.00879 ft | 1.9e-5 | L2 |
| p03, Courant | the same with stock p06's Courant controls (Representative Length/Velocity, 20 s base, Max Courant 1, Min 0.45, 4 steps to double, 1 doubling, no halving) | 4321 of 4321 adaptive rows bitwise (Time and Time Step) | 2.33 ft, one cell | 1.9e-5 | fails |
| p06, Courant | stock p06 (Sayers Dam gate, gridded rain, Courant), infiltration removed | 7500 of 7500 adaptive rows bitwise | 0.160 ft | 3.8e-3 | fails |
| p06, fixed step | the same with the Courant controls removed (20 s) | - | 0.160 ft | 5.9e-3 | fails |

Derived p03 under Courant stepping fails L2 on 8 of 19,597 cells. Each of them is a cell whose
native water surface swings by 0.4 to 2.3 ft from one base row to the next (the gate's
tail-water cell 17721 is the 2.33 ft one). The other 19,589 cells are within 0.0097 ft, the 99.9th
percentile of all cell-times is 6.1e-5 ft, and the flows are within 1.9e-5 relative. Those
cells amplify any difference. The fixed-step run of the same plan stays within 0.0088 ft on
every cell.

Derived p06 fails on a cluster of about 15 cells about 39,000 ft from the dam. They match
native to 0.001 ft through the first 30 hours, then drain up to 0.16 ft slower during the
recession of the rain event. On the base rows the connection's Total Flow is within 7.9e-5
relative and its structure stages within 0.004 ft. The fixed-step run of the same plan fails at
the same cells by the same amount (0.160 ft), so this residual is not a Courant-stepping one;
the cluster is far from the connection, and the same gate on derived p03 without rain is L2.

The form stays opt-in: `GATED_QUALIFIED` stays `false`, and Courant stepping with structures
stays behind `plan.2d_adaptive_time_step`.

## SWE-ELM

The mesh overflow needs no structure law of its own: the crest tables above replace the face tables
and the SWE-ELM momentum step uses them like any other face. Two derived Chippewa_2D p02 plans with
a weir across the area, overflow through the mesh and the SWE-ELM equation set were graded against
one-core HEC-RAS 7.0.2 (one core, oneMKL, Linux). They derive from two separate weir fixtures, with
the weir-equation overflow and the gates or culverts taken out. Both opt-ins
were used (`geometry.same_mesh_experimental`, `geometry.same_mesh_crest_above_last_knot`), because
the water rises above the last knot of the stepped crest faces.

| Plan | Step | Water surface, max (ft) | Connection flow after time zero, max rel | Volume gap (% of basis) | Wet/dry | Bitwise datasets |
|---|---|---:|---:|---:|---:|---:|
| A | 2 min | 0.000427 | 2.0e-6 | 1e-10 | 0 | 84/129 |
| B | 2 min | 0.000122 | 2.0e-6 | 2e-10 | 0 | 85/129 |
| A | 20 s | 0.00995 | 2.0e-3 | 1.1e-6 | 1 (within tolerance) | 68/129 |
| B | 20 s | 0.01001 | 2.0e-3 | 2.8e-7 | 1 (within tolerance) | 68/129 |

None is formally L2:

- **Time zero of the connection report.** HEC-RAS writes segment flows at time zero (960.09,
  -1366.30, -21.48 and 385.90 cfs on four faces of plan A, a total of -41.79 cfs) that match no
  flow of the accepted state. They are the same with diffusion wave and SWE-ELM. The engine
  reports the accepted state there. The rule behind the native row is not established, and the
  engine does not guess it.
- **20 s step.** The first rows carry the warm-up difference of every fixed 20 s SWE-ELM run;
  it is absent on the 2 min step.
- `Structure Variables` reports a tail-water stage up to 0.019 ft from native on plan A (both
  steps); the cells themselves are within the table's values.

## Qualification status

BaldEagle qualification with this route requires the derived p03 result to reach at least L2.
It does (Parity, above). Stock BaldEagle p06 still cannot run in this engine for reasons outside
the connection, so the gated form has no stock-plan grade.

The weir-only form (no gate group) stays unqualified. One condition must hold before it can be
qualified: either a HEC-RAS result confirms the crest tables above the last knot of a stepped face,
or a plan whose stepped faces enter that range stops. It does stop, at run time with
`geometry.same_mesh_crest_above_last_knot`: an admission refusal cannot know the stages. No
HEC-RAS result confirms that range yet.

The gated form (one sluice gate group) stays unqualified. The constants
`same_mesh::WEIR_ONLY_QUALIFIED` and `same_mesh::GATED_QUALIFIED` are both `false`, so either form
runs only with `--allow-unqualified-feature geometry.same_mesh_experimental`. Admitting the gated
form by default needs a stock BaldEagle p06 run that grades against HEC-RAS 7.0.2. Until then a
plan that would take a submerged gate state outside the compared band (reverse, or `S >= 0.9`)
stops at run time under `geometry.same_mesh_gate_range`.

A plan with a gated connection is refused under
`switch_conflict.native_iteration_cap.geometry.same_mesh_experimental` when
`native_iteration_cap` is also on: the two have not run together.

A plan whose same-mesh connections are all ungated takes `native_iteration_cap` by default: each
diffusion-wave step makes at most `2D Maximum Iterations + 1` solves, local re-solves included, and
keeps the state reached there. On a 300,219-cell rain plan with 17 such connections, HEC-RAS 7.0.2
reports its maximum of 20 iterations on 97 of the 100 steps after the first hour; with the limit the
engine reports 20 on the same 97 steps, and without it up to 32. The six-hour maximum cell WSE
difference falls from 6.318 to 4.927 ft. `FAST_UNSTEADY_SAME_MESH_ITERATION_CAP=0` turns the default
off.
