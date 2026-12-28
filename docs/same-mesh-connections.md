# Same-mesh SA/2D connections (design C)

A same-mesh SA/2D connection is a weir, dam or levee whose upstream and downstream sides are the
same 2D flow area. A connection with one sluice gate group in the form below runs **by default**
on diffusion wave (`same_mesh::GATED_QUALIFIED`): stock BaldEagle p06 and its derivations grade
L2 against HEC-RAS 7.0.2 ([Parity](#parity)). Three gated cases still need the opt-in: a gate on
a user curve, a connection whose `Use RC Family` selects no curve, and a gated connection under
Courant stepping on a plan that starts with an initial-condition ramp-up
([Courant stepping](#courant-stepping)). Every other supported form, mesh overflow without a gate
on diffusion wave and on fixed-step [SWE-ELM](#swe-elm) included, runs through an
**experimental opt-in**, and the default path refuses it. To run the experiment, pass:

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
- overflow through the 2D equations (`Use 2D for Overflow = 1`), on a broad-crested or ogee crest;
  or, without a gate group, overflow by the weir equation (`Use 2D for Overflow = 0`) over a
  broad crest ([weir-equation overflow](#weir-equation-overflow));
- without a gate group, culvert groups of HDS-5 form-1 barrels
  ([culvert groups](#culvert-groups)), beside either overflow method;
- at most one conventional sluice gate group (method 0, head reference 0), cut to what stock
  BaldEagle p06 uses: no momentum, Rehbok or Kindsvater-Carter option, a broad-crested gate
  spillway shape, no user curve set, and a prescribed opening that is constant over the run,
  above 0 and at most the gate height. Anything else is refused before the run, with one
  detail per gate group;
- weir and gate heads from the cell water surfaces. With `Use WS for Weir Reference = 0` (the
  energy grade, which every HEC-RAS 6.x compile writes) a diffusion-wave connection runs with the
  same heads behind the opt-in, as HEC-RAS 7.0.2 does
  ([energy-grade weir reference](#energy-grade-weir-reference)); on SWE-ELM it is refused;
- no override HW/TW connectivity, or velocity transfer into 2D;
- a breach only with the further opt-in `plan.breach`, only on diffusion wave, and not beside a
  culvert or weir-equation overflow ([breaches](2d-breach.md#same-mesh));
- a 2D-only plan under the HEC-RAS 7.0 rule set, or a diffusion-wave one under the
  [6.6 rule set](#hec-ras-66). SWE-ELM takes only the mesh overflow, without a
  gate group or culvert, on a fixed step. On either equation set one storage area with one
  storage-to-2D connection may stand beside the same-mesh connections.

The original form uses mesh overflow. The crest tables below apply to that method. The plan HDF's
`Use 2D for Overflow` (`Geometry/Structures/Attributes`) is the setting of the geometry card
`Conn OverFlow Method 2D`: BaldEagle g09's Sayers Dam (the retained N1, p03 and p06 results) and
g11's Dam (p18) have the card `True` and the column 1.

### Additional experimental switches

Set these environment variables to `1` alongside the `geometry.same_mesh_experimental` opt-in
(the forms they admit are never default).
Each variable defaults to `0`. The capability guard reports unsupported combinations under
`geometry.same_mesh_connection`.

| Variable | Admitted form |
| --- | --- |
| `FAST_UNSTEADY_SAME_MESH_CULVERT` | No effect. Culvert groups in ungated connections are part of the experimental form above. |
| `FAST_UNSTEADY_SAME_MESH_WEIR_EQUATION` | No effect on its own. Ungated weir-equation overflow is part of the experimental form above. |
| `FAST_UNSTEADY_SAME_MESH_USER_GATE` | One method-4 gate group with head reference 0, a compiled headwater-only curve, and prescribed openings. This form also requires the weir-equation switch. |

For a method-4 gate, the higher water surface supplies the curve's stage. Flow is signed from the
geometric headwater side to the tailwater side. A closed gate passes zero flow. Below the first
tabulated opening, flow increases linearly from zero to that opening's curve. A one-core HEC-RAS
7.0.2 Chippewa reference exercised reverse flow and closure with `Use WS for Weir Reference = 1`.
The configuration with that flag off still needs a native comparison.

These routes are limited to US customary units. Qualified production routing, bridge mode on a
plan without `geometry.2d_bridges` (see [2D bridges](2d-bridges.md)), culverts beside a gate group
and cross-area culverts remain outside this experiment.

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

  A crest at most 0.01 ft below a cell beside it becomes that cell's bed on diffusion wave: the dry
  cell starts at the crest's lowest point on the face, and its volume table slides down with its
  bed. Read off the starting stages of two HEC-RAS 7.0.2 results. On a 300,219-cell rain plan all
  37 dry cells beside a crest 1e-4 to 0.0082 ft below them start at the crest, and the eleven
  beside a crest 0.0155 to 18.33 ft below them keep their beds. On the ten such faces of the
  drowned barrel plan the drop is 0.0666 ft or more, and no bed moves. No result covers a drop
  between 0.0082 and 0.0155 ft. SWE-ELM keeps the beds: no result of it was examined.

  A face between such a cell and another cell still weighs the two sides by the step between their
  own beds, as compiled, not the lowered ones. With that rule the 300,219-cell plan matches HEC-RAS
  bitwise on all 300,219 cells for the first 15 output rows (45 min); with the lowered beds 37
  cells were up to 0.0070 ft off on the first wet row.
- **Overflow.** The crest overflows through the connection's ordinary mesh faces. Each crest face
  gets a new face table, built from the prepared crest profile at elevation knots (HEC-RAS 7.0.2's
  rule as read from the solver; see the coverage below):
  - the crest points that bracket the face give bottom and top; the knots run from bottom in steps
    of `max((top - bottom) / 50, 0.5)` ft (float32, repeated addition) until one reaches top;
  - each row holds the exact section there: area and wetted perimeter, vertical steps included,
    with zero area at the bottom; `R = A/P` per row;
  - one more row 100 ft above the crest top continues the section. A stepped face widens there by
    the part of its crest that is wet at the last knot, so crest that lies exactly at that knot
    adds nothing (read off [breaches with water above the
    crest](2d-breach.md#water-above-the-crest)). A flat face, with its single knot, keeps its whole
    width. A stepped face that no breach has cut never reads this row by default, because the run
    stops first (see below);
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
  - the range above the last knot of a stepped face without a breach: the run stops there by
    default. On a flat face the cap row is the only row above the single knot; N1 matches it to heads of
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
  the last knot is known from faces that a breach has cut, and from the plans below. The stop
  stays the default until more crests without a breach have been compared there. The stop is a run-time stop: `capabilities` cannot know the stages, so it reports the plan as
  before. A gate face is checked like any other: its crest flux runs beside the gate transfer
  (see the gate group below). In the retained 7.0.2 results of BaldEagle N1 and p06 the highest
  headwater or tailwater cell report is 670.63 ft and 667.07 ft, against the stepped faces' last
  knot of 683.00098 ft, so neither plan reaches the stop.

  A face that an open breach has cut is not stopped, because HEC-RAS results do cover it:
  [breaches of same-mesh connections](2d-breach.md#parity) read such faces up to 39 ft above the
  last knot of the cut table and stay within L2. The faces beside the cut keep the stop.

  `--allow-unqualified-feature geometry.same_mesh_crest_above_last_knot` lifts the stop and reads
  the row above the crest top there: the area grows per foot of stage by the station width wet at
  the last knot, and the wetted perimeter stays that of the knot. On a gated connection
  admitted by default it needs no other opt-in. The run is recorded as unqualified and its stepped
  reads are still counted in `same_mesh_cap_rows`.

  What the natives cover above the last knot. Four derived gated p03 plans multiply every face
  and cell Manning's n by 5, 15, 40 and 80, so that the reservoir rises over the crest. Each has
  its own one-core HEC-RAS 7.0.2 result. With the opt-in alone, the engine's reads on the stepped
  Sayers Dam faces reach several feet above 683.00098 ft (up to 9.12 ft on x40), and each plan is
  L2 (oneMKL, one thread):

  | Plan | Max dWSE | Connection and boundary flows, max | Bitwise datasets |
  |---|---|---|---|
  | n x5 | 6.1e-5 ft | 0.012 cfs (3.9e-7 rel) | 82/144 |
  | n x15 | 6.1e-5 ft | 0.0049 cfs (3.8e-7 rel) | 92/144 |
  | n x40 | 6.1e-5 ft | 0.0024 cfs (3.2e-7 rel) | 98/144 |
  | n x80 | 6.1e-5 ft | 0.00098 cfs (2.6e-7 rel) | 99/144 |

  Before the coupling rules of [Coupling](#method) were found, x15 and x80 missed L2 (0.019 and
  0.0115 ft). These four plans cover one crest geometry: Sayers Dam's 26 ft range with
  `dz = 0.52` ft. They do not test the 0.5 ft floor or other ranges, so the stop stays the
  default.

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
- **Coupling.** These are this engine's rules, read from HEC-RAS 7.0.2 results (one core) as a
  black box; the weights are assumptions that reproduce those results. A gate is evaluated once
  per outer iteration, at the stage entering it: on the first, the stage the step starts from.
  The flow evaluated there is held for the whole iteration at every head, with no tangent. The
  stages the inner solves pass through never reach the law.
  - **No tangent.** Stock p06's first 30 free-sluice steps (heads of 2.55 to 4.9 ft over a 2 ft
    opening) take native's outer iterations only with the flow held; a sluice tangent there left
    the head-water cell 0.011 ft off. On derived p03 a weir tangent had missed L2 by 0.405 ft.
    The derived p03 plans (weir, transition band, free and submerged sluice) agree as well.
  - **Relaxation.** Entering each outer iteration after the first, each gate group's flow is
    relaxed toward the flow applied before, with weights that depend on the iteration and on
    whether the flow has settled (`gate_coupling.rs`). The opening's area and submergence are
    relaxed with the same weight: native reports them relaxed (stock p06 Gate Area on partly
    open rows, Gate Submergence at row 974).
  - **Settled test.** A group's flow counts as settled when its last two evaluations, before
    relaxation, differ by less than 0.001 cfs. Comparing the evaluation with the applied flow
    instead does not reproduce the first gated steps of stock p06; this test reproduces every
    reported relaxed flow and area there.
  - **Flow test.** A step does not end on an iteration whose evaluation moved a group's flow by
    more than the plan's `1D-2D Minimum Flow Tolerance` (0 when unset) and by more than
    `1D-2D Flow Tolerance` percent of the larger of the two flows, unless the plan's maximum
    iterations are reached. A plan with a gate and without a positive `1D-2D Flow Tolerance`
    stops the read.
  - **Local grid.** A later outer iteration evaluates a local grid at its start also while the
    gate flows still move; the local iterations carry the gate on, relaxed and tested as the full
    mesh does (`dw_partial::LocalTransfers`). Its right-hand side carries every transfer that
    moves water between two cells beside a face's own flux: the gate and the same-mesh culvert
    barrel. When the local grid gives up, the full mesh goes on from that stage with the
    transfers held there. The barrel's results have not been graded again since this change.
- **Reported flows.** Gate Flow is the relaxed flow of the step's last evaluation. The segment
  that holds a gate reports the law at that last evaluation (not the relaxed flow) plus the gate
  face's crest flux. With a gate, the `HW TW Cells` and `HW TW Segments` water surfaces and the
  gate's own stages are those of the last evaluation; only `Structure Variables` holds the
  accepted stages (stock p06: `Structure Variables` equals the mesh water surface on all 721 base
  rows, the other stages on 400 head-water and 266 tail-water rows, and the gate segment's flow is
  the law at those other stages). Before any step (a run without warm-up steps) the first row is
  the law at the starting stages.

  Set `FAST_UNSTEADY_ZERO_INITIAL_WEIR_FLOW=1` to write zero segment flow at time zero for an
  ungated connection. The one-core Chippewa weir reference reports that initial value while the
  crest face already carries velocity. The switch defaults to off and affects only that report
  row.

  A level culvert with a single-face broad crest and usable weir equation settings reports the
  weir equation discharge at time zero. Following rows report the mesh-face overflow. The one-core
  Chippewa 7.0.2 culvert reference exercises this transition during a wet start.
- **Warm-up and wetting.** The headwater and tailwater cells of a connection with a gate, a culvert
  or weir-equation overflow seed the active grid at level 0, like wet cells (five hops).
  Boundary-condition cells start one hop out. The area takes the connection warm-up steps.
  - **Mesh overflow only: no seeds.** A connection without outlets, whose overflow the 2D equations
    carry, adds nothing to the grid while the cells beside it are dry. HEC-RAS 7.0.2 reports the
    grid's size in `Percent Active Cells`: with the three levees of BaldEagle p02 seeded the engine's
    grid was 4,625 cells larger than that. Without them the two agree on all but 11 of 1,441 rows
    at a 2 s step, and on every saved row of seven derived p04 runs, levee breaches included.
  - **Why it matters.** The size of this grid sets the size limit of the local grid (30 percent of
    it), so a grid that is too large sends steps to a local solve that HEC-RAS solves in full.
  - **Combined warm-up.** Each of the plan's `1D-2D Number of Warmup Steps` moves only a part of
    the gate's flow, the outflow fraction of a storage connection's warm-up
    (`coupling::warmup_outflow_fraction`): on derived p03 written with its warm-up rows, native's
    Total Flow over Gate Flow is that fraction in each of the 20 steps (0.013458, 0.03295, ...,
    1 from step 14), with Gate Flow reported whole. The settled test compares the scaled
    evaluations; with them every warm-up step takes native's outer iterations and most step flows
    match to seven or eight digits.
  - **Initial-condition ramp-up (not established).** On the area's initial-condition warm-up
    (`2D Initial Conditions Ramp Up Time`, 20 h on p03) the gate starts to flow near its end.
    Seven HEC-RAS 7.0.2 runs of p03 with that warm-up cut to 2162 to 2190 steps show that native
    takes one outer iteration per warm-up step there, with the flow evaluated at the stage the step
    starts from. That rule reproduces the first two gated steps exactly but not the later ones,
    and over the whole warm-up it ends further from native than the engine's iterated coupling,
    which leaves up to 0.002 ft on a few cells beside the gate at time zero. The engine keeps the
    iterated coupling. On a fixed step that difference stays below 0.01 ft (Parity); under
    Courant stepping it grows on cycling cells beside the gate, so that form needs the opt-in.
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
  - The segment that holds a gate reports the law at the step's last evaluation plus its face's
    crest flux. The law is not evaluated again at the accepted stage.
  - Weir Flow is the crest flux summed over every face, the gate's face included. That is the
    segment total minus the gate flow. BaldEagle p06 matches it on all 257 rows with overflow (to
    7.3e-4 cfs), but its gate face never overtops. The derived p03 plan with n x80 overtops it,
    and native's Weir Flow there equals the segment total minus Gate Flow. The engine matches
    native's Weir Flow on those rows to 0.013 cfs.
  - The stages refer to the midpoint of the openings' station extent, as read from the
    HEC-RAS 7.0.2 solver. p06's two openings confirm 5268 ft but cannot tell the midpoint from
    the mean; for three or more unevenly spaced openings it is an assumption.
  - The gate table (`Gate Groups`) reports Stage HW and Stage TW at the
    stages the law was last evaluated at, not the accepted ones that `Structure Variables`
    reports. On derived p03 with 30 s output the gate Stage HW is exact on 4478 of 5281 rows
    (4922 within one float32 step) against 4124 at the accepted stage, Stage TW on 1039 against
    725. The rest differ from native by the drift of the evaluation stage itself.
  - Gate Area is the area of one opening, relaxed over the outer iterations with the weights of
    the flow, and Gate Submergence the first opening's submergence, relaxed the same way. On stock
    p06 every `Gate Groups` column is within 0.0071 of native on every row of every block (the
    earlier gap of up to 0.155 ft2 on partly open rows is closed).

## Weir-equation overflow

An ungated connection with `Use 2D for Overflow = 0` passes its overflow by the weir equation
instead of through the mesh faces. Admitted: a broad crest, either weir reference
([energy-grade weir reference](#energy-grade-weir-reference)), US customary units, diffusion
wave, and fixed-step SWE-ELM without culverts ([below](#weir-equation-overflow-on-swe-elm)). A
gated weir-equation connection is refused under `geometry.same_mesh_connection`.

- **Faces.** Each connection face whose span holds crest replaces its mesh flux with the weir
  flow over its own stretch of the prepared crest profile (`Transfer::ReplaceFace`). The crest
  is raised to the higher bed of the face's two cells.
- **Heads.** On each side the water surface is two straight lines: from the face point at the start
  of the face to the cell stage at its middle, and on to the face point at its end. This is the rule
  of a connection between two meshes. The stage at a face point is the water surface of the mesh face
  between the two cells beside it, at the start of the step. Where a third cell lies between those
  two, the higher of its two faces counts.
- **Flow.** The crest is cut at its profile points and at the middle of the face. Where head and
  crest run within 1e-4 ft/ft of each other a piece passes `C L H^1.5` with the head at its start,
  else the exact integral of `C h^1.5` over its wet part. Each piece is reduced by the broad-crested
  submergence curve, raised to the plan's 1D-2D weir submergence decay exponent. Flow runs from the
  higher water line to the lower.
- **How the rule was found.** Sayers Dam as such a weir overtops on three faces for 26 h. From
  HEC-RAS's own cell stages the rule gives each face's flow to 1e-4 ft of head, the rounding of the
  reported stages. The two cell stages alone miss by up to 0.015 ft, 17% of the flow in the first
  minute.
- **Coupling.** The weir faces are evaluated with the gates, once per outer iteration at the
  stage entering it, and held without a tangent.
- **Outputs.** `Weir Variables` (nine columns) follows the two-mesh rule. `Structure Variables`
  Stage HW and Stage TW are the accepted stages of the cells of the face interval that holds the
  weir reference station (`Weir Sta for WS HW/TW`). That station is the middle of the first run
  of lowest points of the centerline profile (BaldEagle levees: their single low points 7990.29,
  10025.5 and 2819.67 ft; Sayers Dam made weir-equation: 2074.3 ft, the middle of the level crest
  1774.3 to 2374.3 ft). With culverts it is the middle of the barrel stations of the
  [reference culvert group](#culvert-groups). These stages matched native on all 432 rows of the
  weir-equation reference. `HW TW Cells` and `HW TW Segments` report the stage of the step's last
  evaluation; a segment's stage is the mean of its two cells.
- **Known differences.** Native's flow differs from face to face even where every headwater cell
  has one stage: its water surface slopes along each face, as on a two-mesh crest. The diffusion
  wave keeps the cell levels, which miss native's segment flows by 0.03% to 0.35% per face on the stock
  Sayers crest at peak; SWE-ELM follows the lines. Inverted from `dwweq`'s own flows and velocities,
  the section of a face is off by 0.07% in the median with the cell levels and by 0.03% with the
  lines, so the lines may close part of that plan's gap. The rule is not switched on there because it
  changes results. Where the pool rises fast, at the first
  overflow rows, native's flow is also 1% to 2% below the value at the accepted state, so it is
  evaluated a little behind it; that rule is not reproduced.
- **Sign of the face velocity.** Native writes the `Face Velocity` of a weir face as positive from
  headwater to tailwater, whichever way the mesh face points: on 100% of the wet rows of `dwweq` (489
  face rows), its SWE-ELM twin (489) and Millstone p08 (51). The diffusion-wave route keeps the
  mesh face's own sign, so about two thirds of those faces have the opposite sign there; SWE-ELM
  writes native's.
- **Grades.** Derived BaldEagle p05/g03 on diffusion wave, breach records off, each against its
  own one-core HEC-RAS 7.0.2 reference. `dwnb` (stock structures: 7 bridges, 3 weir-equation
  levees, gated Sayers Dam with mesh overflow) has every cell within 0.0048 ft, flows within
  3.4e-6 relative, 251 of 434 datasets bitwise and the levee `Structure Variables` bitwise, but
  misses L2 on two `Computations/Min Water Surface` rows: the candidate selects a cell at its bed
  that is wet by less than one float32 step (argmin-threshold condition iii). `dwweq` (Sayers Dam
  made ungated weir-equation) has 6 of 24,718 cells off by 0.012 to 0.062 ft, each on one output
  row where the flood front raises it by several feet in 10 minutes. It misses L2 by those (1.3 ft
  and 29% of cells before the water-line rule above). On zero-flow rows native leaves Weir
  Variables Top Width, Max Depth and Flow Area NaN on some rows and 0 on others, the same rows for
  every levee; the engine writes NaN, 0 and NaN.

### Weir-equation overflow on SWE-ELM

Under `geometry.same_mesh_experimental`, on fixed steps, without gates, culverts or a breach.

- **Continuity.** The weir discharge of a face replaces its flux, evaluated once per outer iteration
  at the stage entering it and then held, as on the diffusion wave. The face takes no momentum
  equation and no pressure gradient.
- **Water lines.** On each side the water surface is a line from the cell's stage at the middle of
  the face to the mesh water surface at its two face points: that of the mesh face the two
  neighbouring cells share there, and the cell's own stage at the ends of the connection. The crest is
  also cut at each middle, and a piece takes the two-mesh discharge with the broad-crested law. On
  derived Sayers Dam the section implied by native's flow and velocity is off by 0.22% in the median
  with the cell levels and by 0.04% with these lines.
- **Velocity.** The neighbouring faces read `discharge / section` of the weir face, positive from
  headwater to tailwater whichever way the mesh face points, as native stores it. On Millstone p08
  that sign took the largest difference from 0.206 to 0.139 ft, with one engine thread and with two.
  The water lines did not show there: 0.126 ft with one thread and 0.138 ft with two.
- **Grades.** Millstone p19, p23 and p24 are L2 with a crest that stays dry; p08, whose crest
  overtops, is not ([known gaps](known-gaps.md)). The derived BaldEagle p05
  `sweweq` (Sayers Dam, 120 h) is not L2 either: every water surface is within 0.0022 ft until the
  crest overtops, then the weir flow is 0.1% to 1.6% low (peak 35,067 against 35,255 cfs), the water beside
  the crest is about 0.1 ft low, wetting cells downstream are up to 3.1 ft off
  and face stages of its normal-depth line up to 5.4 ft. The form
  therefore stays opt-in.

## Culvert groups

An ungated connection may hold culvert groups beside either overflow method. Each barrel moves
water between the headwater and tailwater cells of the face interval that holds its station, as
an added transfer between the two cells, with the 1D engine's culvert hydraulics (HDS-5 form 1,
inlet and outlet control, flap gates, flow either way through the barrel turned end for end). The
flow is evaluated once per outer iteration and held, without a tangent, as HEC-RAS 7.0.2 does.

- **An opening over several cells.** The compiled geometry lists the cells each barrel's opening
  spans, with the station range over each (`Culvert Groups/Barrels/Upstream Cells` and
  `Downstream Cells`). The stage at the opening is the mean over those ranges of the cells that
  stand above the barrel's invert, or the invert when none does. The flow is shared between the same
  cells by the same widths. On derived BaldEagle the 5 ft pipe opens over two tailwater cells, 0.21
  ft of it over the first. With one cell only, the toe cell got its first water four minutes late
  and was 1.65 ft off on those rows. A plan whose opening reaches a cell that is not beside the
  connection is refused.

- Admitted: circular barrels (chart 1 or 2, span equal to rise) and box barrels (chart 8),
  entrance scales 1 to 3, a uniform lining, no blocked depth, no momentum option, and the same
  station at both ends of each barrel. Anything else is refused under `geometry.same_mesh_connection` with
  the group and the reason (shape, chart, lining).
- A barrel whose headwater invert lies below its headwater cell's bed, or whose tailwater
  invert lies below its tailwater cell's bed, is refused at build
  (`route.model_rejected`, "lies below its cells"). Native reports barrel stages below the bed and
  flow from dry cells there; that rule is not reproduced.
- Culverts beside a gate group and SWE-ELM stay refused. A connection between two 2D areas takes
  the same groups by default on diffusion wave (`geometry.2d_multiple_areas` in
  [known gaps](known-gaps.md)): each barrel moves water between the two perimeter cells at its
  station, evaluated once per step. Native books barrel flow in no `HW TW Segments` row there.
- **Outputs.** One `Culvert Groups/<group>` dataset per group (Culvert Flow, Stage HW, Stage TW,
  Velocity HW, Velocity TW), and the group's barrel cells under
  `Geometric Info/Gates and Culverts/<group>/Culvert CL Cell HW` and `TW`. A group of several
  barrels reports as its velocity the group flow over the flow area of one barrel (two 6 ft pipes: 60.36 ft/s for
  1706.6 cfs, twice the barrel velocity). `Structure Variables` adds Total Culvert Flow, and Total
  Flow includes it.
- **Reference group.** The group with the lowest invert, the first on a tie. `Weir Sta for WS
  HW/TW` is the middle of its barrel stations (derived BaldEagle Sayers Dam: 5115 ft for a
  two-pipe group at 592 ft; 5400 ft for a box at 594.9 ft once that group is raised to 615.2 ft).
  Beside mesh overflow the `Structure Variables` stages are that group's stages (an assumption: the
  earlier first-group rule came from Chippewa, and no mesh-overflow plan with several groups has
  been compared).
- **Grades.** Derived BaldEagle p05/g03, diffusion wave, Sayers Dam ungated with weir-equation
  overflow and three groups (two 6 ft concrete pipes, chart 1 scale 1; one box 6 ft wide and 8 ft
  high, chart 8 scale 1;
  one 5 ft corrugated metal pipe projecting, chart 2 scale 3), inverts 0.1 ft above their cells,
  each against its own one-core HEC-RAS 7.0.2 reference. `dwcul2` (no bridges) has 7 of 24,718
  cells off by more than 0.01 ft, and `dwall2` (with the 7 bridges and 3 weir-equation levees) 10
  (1,287 and 1,650 before the weir, bed and opening rules on this page). Both stay just outside L2.
  - Up to minute 1590 the whole mesh is within one stored digit (6e-5 ft) of HEC-RAS on nearly every
    cell.
  - Then one cell near the dam, 19235, drains and swings by several feet from one output row to the
    next. It is up to 1.86 ft off (`dwcul2`) and 1.27 ft (`dwall2`) for three to five rows, moves
    its neighbours by up to 0.05 ft, and returns.
  - The dam's flow is within 8.4 of 18,800 cfs on every minute.
- **A barrel drowned by its tailwater.** A culvert under inlet control is solved again under outlet
  control when the tailwater is at or above the outlet invert plus the diameter plus the velocity
  head of the full barrel. The test uses the inlet-controlled flow. A steep barrel whose critical
  depth fills it then enters at its own crown: the headwater is the inlet invert, the diameter, and
  the velocity head with the entrance loss. The rule gives the branch native takes on all 9,587
  flowing rows of the three culvert groups. It also explains why the projecting pipe drops from
  338.26 to 281.47 cfs between rows 1600 and 1601 while the headwater rises. There the full-barrel
  energy goes from 8.187 to 8.194 ft and passes the tailwater depth of 8.193 ft, so the barrel goes
  back to the HDS-5 form-1 submerged inlet law (chart 2 scale 3: K 0.0340, M 1.5, c 0.0553,
  Y 0.54). Before this rule the engine passed up to 57 cfs less than native on 207 rows. Inline
  structures keep an older test that uses the depth at the barrel's inlet; it is an assumption.
  Lateral and storage-area culverts of the 1D route have no such test: no native result held shows
  one in that state.

- **A full barrel that ends above its tailwater** leaves with its velocity head on top of the
  crown: its head is the outlet crown plus the velocity head, friction and entrance loss. On the three
  820 ft groups of a derived two-mesh BaldEagle p18 this gives the flow of every row within 0.0015 cfs.
  With the crown alone, two of them pass 16% too much. Culverts of 1D structures keep the crown alone:
  no 1D result was compared with either rule in that state.

## Energy-grade weir reference

No geometry card sets `Use WS for Weir Reference`: HEC-RAS 6.4.1 writes 0 (the energy grade) for
every connection of a large corpus geometry, and 7.0.1 writes 1 (the water surface) for the same
geometry text. On a diffusion-wave mesh HEC-RAS 7.0.2 takes the same weir and gate heads for both:
the equations carry no velocity head. One-core 7.0.2 runs of derived plans with the flag set to
0 on every structure write results bitwise identical to the same plans with 1:

| Derived plan | Connections that flow | Datasets identical |
|---|---|---:|
| BaldEagle p05 `dwnb` (7 bridges, 3 weir-equation levees, gated Sayers Dam, 72 h) | Sayers gate, up to 1,234 cfs | 280/280 |
| BaldEagle p05 `dwweq` (3 levees, Sayers Dam ungated with weir-equation overflow, 72 h) | Sayers weir, up to 16,053 cfs | 196/196 |
| BaldEagle p05 `dwcul2` (`dwweq` plus three culvert groups at Sayers Dam, 72 h) | weir and culverts | 205/205 |
| BaldEagle p06 stock (gated Sayers Dam, gridded rain, region, 120 h) | Sayers gate | 164/164 |

The engine runs the water-surface heads for both settings: under the opt-in
`geometry.same_mesh_experimental` (`same_mesh::ENERGY_REFERENCE`) a diffusion-wave connection with
the flag 0 runs as it does with 1. It stays opt-in under the 7.0 rule set because only 6.x compiles write 0;
a gated connection under the 6.6 rule set needs no opt-in for it ([HEC-RAS 6.6](#hec-ras-66)). Against its own flag-0 native,
stock p06 with the flag 0 is L2 (water surface within 0.00067 ft, flow 5.2e-6 relative, volume
gap 3.5e-7 percent, 138/246 datasets bitwise; refused before), and `dwnb` with the flag 0 gives
the result it gives with 1 (cells within 0.0047 ft, 251/434 datasets bitwise, short of L2 only
on the two `Min Water Surface` argmin rows it misses with 1). As stored, with no edit to the
plan HDF, the capability probe of the 6.4.1-compiled West Fork Calcasieu p05 and Upper Calcasieu p44
plans (diffusion wave) refuses 12 of 105 and 29 of 124 connections, down from 63 and 68: the same
counts as with the flag rewritten to 1. What still refuses is culvert shapes, charts and linings,
and gated weir-equation overflow. SWE-ELM keeps refusing the flag 0 for weir-equation and gate
heads.

## HEC-RAS 6.6

A diffusion-wave plan compiled by HEC-RAS 6.6 takes the rules above, with these differences:

- **An empty local grid ends the step.** From the third outer iteration on, when no cell moved by more
  than the stage tolerance, HEC-RAS 6.6 has no cell left to solve for and accepts the stage, even
  while a gate flow still moves by more than the flow tolerance. The step reports status 7, no cell
  and 0 % active, and counts one more iteration. HEC-RAS 7.0.2 goes on over the full mesh until the
  flow settles. The adaptive output rows record how their step ended. On BaldEagle p06 (6.6, one core)
  131 of 9,995 rows end so, and none past its second outer iteration solves the full mesh again; on
  p03, 30 of 432 base output rows. The 7.0.2 native of the
  same p06 plan has no such ending in 7,527 rows, and 67 rows that solve the full mesh past the
  second iteration. `DiffusionWave::set_empty_grid_ends_step`
  turns the rule on under `RuleSet::Hecras66` only.
- **Weir connectivity** is read from the `.x##` file, because the 6.6 plan HDF has no such table.
- **`Use Momentum`** is not a column of the 6.6 gate table; the option is newer, so it reads as 0.
- **`Use WS for Weir Reference`** is 0 on every connection a 6.6 compile writes. A gated connection
  needs no opt-in for it.
- **After an initial-condition ramp-up** (`2D Initial Conditions Ramp Up Time` above 0) a gated
  connection needs the opt-in on a fixed step too (`same_mesh::HECRAS_66_AFTER_RAMP`).
- A breach, and any same-mesh connection on SWE-ELM, stay refused.

| Plan (one-core HEC-RAS 6.6 native) | Without the first rule | With it | Two HEC-RAS releases against each other |
|---|---|---|---|
| BaldEagle p06, breach off (Courant, gridded rain, curve number, region, 120 h) | 5.14 ft, 8 cells over 0.01 ft | **L2**: 0.00012 ft, 0 cells | 4.60 ft, 1,361 cells |
| BaldEagle p03, breach off (20 s, 20 h ramp-up) | 0.41 ft, 2 cells | 0.65 ft, 3 of 18,066 cells: not at parity, opt-in | 0.41 ft, 2 cells |

The misses sit in the gate's tail-water cell 17721, whose water surface jumps by up to 5 ft from one
row to the next. Any small difference turns that cycle into the opposite phase, so the largest
difference does not measure how good a rule is. The p03 rows that still differ start from the
initial ramp-up, whose rule is not established (Warm-up, above); under the 7.0 rule set
the same plan stays just inside the limit with oneMKL (0.00995 ft) and misses it with faer
(0.019 ft on one cell).

## Parity

Every plan below has its own one-core HEC-RAS 7.0.2 (Linux) reference and was solved with no
opt-in unless stated (Linux build, oneMKL, one thread), graded with `harness/compare.py`. None is
L1. No cell of any L2 plan is 0.01 ft or more from native, and wet and dry cells agree on every
plan.

| Plan | Step | Water surface, max | Flow, max rel | Volume gap (% of basis) | Bitwise datasets | Level |
|---|---|---:|---:|---:|---:|---|
| stock p06 (gridded rain, curve number and percent impervious, calibration region, 120 h) | Courant | 0.00067 ft | 5.2e-6 | 3.8e-7 | 137/246 | L2 |
| p06, breach record removed | Courant | identical to stock | | | 137/246 | L2 |
| p06, calibration region removed | Courant | 0.00067 ft | 5.2e-6 | 3.8e-7 | 132/216 | L2 |
| p06, region and loss layers removed | Courant | 0.00031 ft | 6.7e-5 | 3.6e-8 | 121/214 | L2 |
| p06, rain, region and loss layers removed, 36 h | Courant | 6.1e-5 ft | 6.8e-8 | 7.7e-9 | 167/213 | L2 |
| p06 36 h, breach record removed | Courant | 6.1e-5 ft | 1.6e-5 | 1.1e-9 | 166/246 | L2 |
| p06 36 h, Manning's n raised inside the region | Courant | 6.1e-5 ft | 6.1e-8 | 6.5e-8 | 174/246 | L2 |
| p06, region removed | 20 s | 0.0016 ft | 9.8e-6 | 8.7e-7 | 98/156 | L2 |
| p06, region and loss layers removed | 20 s | 6.1e-5 ft | 4.2e-5 | 1.4e-7 | 88/154 | L2 |
| p03, breach off, curve-number layer and region removed | 30 s | 0.00995 ft | 2.0e-5 | 5.1e-8 | 73/144 | L2 |
| the same without combined warm-up steps | 30 s | 0.0051 ft | 1.1e-5 | 3.3e-8 | 72/144 | L2 |
| p03 as above, Manning's n x5, x15, x40, x80 (`geometry.same_mesh_crest_above_last_knot`) | 30 s | 6.1e-5 ft | 3.9e-7 or less | 1.9e-9 or less | 82 to 99/144 | L2 |
| p03, Courant (stock p06's controls) after its 20 h initial ramp, with and without combined warm-up (`geometry.same_mesh_experimental`) | Courant | 2.52 ft and 1.54 ft on 6 cells | 1.8e-5, 1.6e-5 | 8.2e-8, 2.2e-7 | 95/204, 101/204 | fails |

The p03 fixed-step plan is L2 by a small margin: its largest difference is on the gate's
tail-water cell 17721, which amplifies differences of one float32 step. The 20 h initial
ramp-up of every p03 plan leaves up to 0.002 ft beside the gate at time zero (Warm-up, above).
Under Courant stepping that difference grows on six cells beside the gate whose native water
surface swings by 0.4 to 2.3 ft from one base row to the next; the other 18,060 cells are within
0.01 ft (99.97 % of the cells; the 99.99th percentile of all cell-times is 6.1e-5 ft) and flows are
within 1.8e-5 relative. No solver rule is added for these cycling cells; the form needs the opt-in
instead (`same_mesh::COURANT_AFTER_RAMP`). On Courant p06 plans, which have no initial ramp, every
cell is within 0.00067 ft.

- **Connection outputs (stock p06).** Geometry datasets are bitwise. `Structure Variables` is
  within 0.0071 cfs (8.4e-7 relative), `Gate Groups` within 0.0071, segment flows within 0.016 cfs
  and the cell and segment water surfaces within 1.2e-4 ft, on every block.
- **Before the present coupling.** The derived p03 plan was L2 at 0.0088 ft with the earlier
  coupling (sluice tangent, settled test against the applied flow), but stock p06 and its
  derivations missed at 0.16 to 0.20 ft and the raised-n p03 plans x15 and x80 at 0.019 and
  0.0115 ft. The 0.16 ft p06 miss was a cell cluster far from the dam draining slower in the
  rain recession: an inflow face perched above its cell, which keeps its drop in native once it
  has carried water (`forcing.rs`).

The inflow-scaled p03 plan (every hydrograph ordinate x8) missed L2 at 0.396 ft from row 0 with
the earlier coupling; it already differs at the end of warm-up, before any gate flow, and has
not been graded again.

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

A gated connection admitted by default runs under Courant stepping with no opt-in, with or
without gridded rain and a qualified curve-number layer (the `SAME_MESH_GATED_*` cells of
`route::admission::structures`). On such a plan the Courant acceptance rules of
[2d-rain-adaptive.md](2d-rain-adaptive.md) (`FAST_UNSTEADY_COURANT_ACCEPT_NATIVE`) are on unless
the variable is `0`: without them 50 of stock p06's 246 datasets have another number of rows than
native. A plan that starts with an initial-condition ramp-up needs
`--allow-unqualified-feature geometry.same_mesh_experimental` (`same_mesh::COURANT_AFTER_RAMP`;
derived p03, [Parity](#parity)). A weir-only connection under Courant stepping needs that opt-in
and `plan.2d_adaptive_time_step`. Two-mesh and storage-area connections are still refused under
Courant stepping (`route.model_rejected`), and so is any connection under the VRAM-resident driver.

The step clock is bitwise on the graded plans (stock p06: `Time` and `Time Step` of all 7528
adaptive rows and of the computation block; derived p03: 4321 of 4321 adaptive rows). The grades are in the [Parity](#parity) table.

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

BaldEagle qualification with this route required the derived p03 result to reach at least L2,
and a stock BaldEagle p06 run to grade against HEC-RAS 7.0.2. Both do ([Parity](#parity)): stock
p06 runs by default and grades L2 at 0.00067 ft.

The weir-only form (no gate group) stays unqualified. One condition must hold before it can be
qualified: either a HEC-RAS result confirms the crest tables above the last knot of a stepped face,
or a plan whose stepped faces enter that range stops. It does stop, at run time with
`geometry.same_mesh_crest_above_last_knot`: an admission refusal cannot know the stages.
HEC-RAS results confirm that range on faces a breach has cut
([2d-breach.md](2d-breach.md#water-above-the-crest)); an uncut stepped crest of the weir-only form
has not been compared there on its own.

The gated form (one sluice gate group) is qualified: `same_mesh::GATED_QUALIFIED` is `true` and
`same_mesh::WEIR_ONLY_QUALIFIED` is `false`. A gated connection runs without the opt-in except in
the three cases named at the top of this page. A plan that would take a submerged gate state
outside the compared band (reverse, or `S >= 0.9`) still stops at run time under
`geometry.same_mesh_gate_range`, with or without the opt-in.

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
