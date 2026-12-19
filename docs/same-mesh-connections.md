# Same-mesh SA/2D connections (design C)

A same-mesh SA/2D connection is a weir, dam or levee whose upstream and downstream sides are the
same 2D flow area. The diffusion-wave engine routes supported forms through an **experimental opt-in**.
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
- no breach, override HW/TW connectivity, or velocity transfer into 2D;
- a 2D-only diffusion-wave plan under the HEC-RAS 7.0 rule set.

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
  before. A gate face is skipped, because the gate transfer replaces its flux. In the retained
  7.0.2 results of BaldEagle N1 and p06 the highest headwater or tailwater cell report is 670.63 ft
  and 667.07 ft, against the stepped faces' last knot of 683.00098 ft, so neither plan reaches the
  stop.

  `--allow-unqualified-feature geometry.same_mesh_crest_above_last_knot` (with the same-mesh
  opt-in) lifts the stop and reads the row above the crest top there: the exact section, so the
  area grows by the face's station width per foot of stage and the wetted perimeter stays that of
  the top. The run is recorded as unqualified and its stepped reads are still counted in
  `same_mesh_cap_rows`.

  A flat face (one knot) is not stopped: it reads the cap row at every wet step. For runs with a
  same-mesh connection, `engine_report` carries `same_mesh_cap_rows` with the largest head over a
  flat face's knot in `flat_largest_head_ft` and `range_compared_with_hecras: false`. Its
  `steps`, `faces`, `largest_height_ft` and `at` count stepped-face reads above the last knot, which
  a finished run cannot have, so they stay 0 and `null`. The tally resets only at hour 0, the start
  of a CLI run. A caller that restarts a model in the middle of a run without passing hour 0 gets
  the counts of both runs together.
- **Gate group.** Each opening moves flow between its headwater and tailwater cells. `H` and `T`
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
  weir flow and the transition. **Assumptions**, none compared with HEC-RAS on a same-mesh
  connection: weir flow with the tail water above the invert, with no submergence reduction below
  `S = 0.76` and, on a broad-crested spillway, the broad-crested submergence curve of the 1D weirs
  from there; the `3 (H - T)` head; orifice flow with the gate group's `Orifice Coef`; the blend
  from `S = 0.67` to 0.8; and the swap of sides. On another spillway shape the law has no value
  below `1.25 B` of head with `S >= 0.76`.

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
  - on a submerged state it would take: `S >= 0.67`, either way round, with the gate open, at the
    stage a step starts from or ends at. The submerged pieces above are not compared with HEC-RAS,
    so no accepted state may rest on them;
  - where the law has no value at a stage it is evaluated at (`H < 1.25 B` with `S >= 0.76` on a
    spillway that is not broad-crested);
  - on an opening above the gate height (a schedule that shows one is refused before the run).

  The detail names the connection, the gate group, the hour, the head and tail water and the
  opening. `capabilities` cannot know the stages, so it reports the plan as supported; the stop is
  a run-time stop (see `known-gaps.md`).
- **Coupling.** These are this engine's own rules, and each is an assumption. A gate is
  evaluated once per outer iteration, at the stage entering it: on the first, the stage the step
  starts from. Inside the iteration the transfer is the applied value plus the upstream cell's
  tangent, and its `dt dQ/dH` is added to that cell's diagonal; the other side is held. The stages
  the inner solves pass through never reach the law.
  - **Tangent.** It is the slope of the flow at the held stage. Through the opening-height blend
    it is the weir slope and the slope above the opening, weighted by where the head lies in the
    band; the rise of the weight itself is left out. In the submerged branches it is the flow
    exponent over the branch head.
  - **Relaxation.** Entering each outer iteration after the first, each gate group's flow is
    relaxed toward the flow applied before, with weights that depend on the iteration and on how
    much the flow changed (`gate_coupling.rs`; assumption).
  - **Flow test.** A step does not end on an iteration whose evaluation moved a group's flow by
    more than the plan's `1D-2D Minimum Flow Tolerance` (0 when unset) and by more than
    `1D-2D Flow Tolerance` percent of the larger of the two flows, unless the plan's maximum
    iterations are reached. A plan with a gate and without a positive `1D-2D Flow Tolerance`
    stops the read.
  - **Local grid.** A later outer iteration's local grid takes the applied value without the
    tangent. It ends the step, so it is skipped while the flow test holds the step open.
- **Reported flows.** Gate Flow is the relaxed flow of the step's last evaluation, and the segment
  that holds a gate reports the same value; the volume balance carries that value plus the
  tangent. Before any step (a run without warm-up steps) the first row is the law at the starting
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
  - The segment that holds a gate reports the step's final gate flow, the value in Total Gate
    Flow; the law is not evaluated again at the accepted stage (an assumption until a HEC-RAS
    comparison confirms it).
  - Weir Flow is the sum over the faces without a gate opening. BaldEagle p06 matches it on all
    257 rows with overflow (to 7.3e-4 cfs), but its gate face never overtops, so p06 cannot tell
    it from the sum over all faces minus the gate flow.
  - The stages refer to the midpoint of the openings' station extent, as read from the
    HEC-RAS 7.0.2 solver. p06's two openings confirm 5268 ft but cannot tell the midpoint from
    the mean; for three or more unevenly spaced openings it is an assumption.
  - Gate Area is the area of one opening at the head the law was last evaluated at, the stage
    entering the step's last outer iteration. Known difference: on five one-minute p06 rows with that head just below the full opening,
    native's area is up to 0.155 ft2 smaller. It is not reproduced.

## Parity

The fixture is the derived BaldEagle p03: Sayers Dam, breach disabled, calibration region removed.
The derivative has its own one-core HEC-RAS 7.0.2 reference. The candidate run used oneMKL; faer
was not measured on this form of the gate coupling.
The figures in this section were measured before the coupling above took its present form
(relaxation, flow test and a band tangent without the weight's rise). The present form has not
been compared with a HEC-RAS result, so they do not describe it.

The derived p03 result **failed L2** on water surface alone (0.042 ft > 0.01 ft).

| Measure | oneMKL |
|---|---|
| Water surface, max difference | 0.0422 ft (row 98, cell 17844) |
| Face velocity, max difference | 0.215 ft/s (row 26) |
| First water-surface difference | row 0, cell 13261, 0.0007 ft |
| Boundary and structure flows, max difference | 0.85 cfs (within the flow limit) |
| Bitwise result datasets | 65 of 144 |

- **L2 limits.** The water-surface limit is 0.01 ft. Two `Min Water Surface` rows also fail the
  [argmin-threshold rule](argmin-threshold-rule.md).
- **Iteration counts:** on the 433 output rows the outer count equals native's on 397 and the
  inner count on 428; on the 8,641 steps, on 7,957 and 8,557.
- **Connection outputs:** geometry datasets are bitwise. Gate and segment flows are within
  0.85 cfs; headwater stages are within 0.008 ft and tailwater stages within 0.041 ft.
- **Active cells:** `Percent Active Cells` matches on 403 of 433 rows.

### First water-surface difference during gate coupling

Startup is `Computed` with no initial-condition data, so row 0 is the end of warm-up.

While the gate is in the weir regime with a nearly dry headwater cell, native takes three outer
iterations per step and evaluates the gate one outer iterate behind the final stage:
- its reported connection headwater stage trails the cell's water surface by about the last outer
  correction;
- its gate flow equals `Cw W h^1.5` at that trailing stage.

In that earlier form the engine converged in one outer iteration. The same mechanism accounts for the 30
`Percent Active Cells` rows: there, native reports the local grid of an extra outer iteration.

Follow-up toward L1: private issue #24.

## Qualification status

BaldEagle qualification with this route requires the derived p03 result to reach at least L2.

The weir-only form (no gate group) stays unqualified. One condition must hold before it can be
qualified: either a HEC-RAS result confirms the crest tables above the last knot of a stepped face,
or a plan whose stepped faces enter that range stops. It does stop, at run time with
`geometry.same_mesh_crest_above_last_knot`: an admission refusal cannot know the stages. No
HEC-RAS result confirms that range yet.

The gated form (one sluice gate group) stays unqualified. The constants
`same_mesh::WEIR_ONLY_QUALIFIED` and `same_mesh::GATED_QUALIFIED` are both `false`, so either form
runs only with `--allow-unqualified-feature geometry.same_mesh_experimental`. Admitting the gated
form by default needs a stock BaldEagle p06 run whose accepted states stay below `S = 0.67` and
that grades against HEC-RAS 7.0.2; until then a plan that would take a submerged gate state stops
at run time under `geometry.same_mesh_gate_range`.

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
