# VRAM-resident diffusion wave (experimental)

`--solver gpu-amg-vram` steps a standalone 2D diffusion-wave plan with the
resident CUDA engine in `crates/fast-unsteady-gpu-dw-cuda/cuda/dw_vram_engine.cu`: face
forcing, matrix assembly, the inner volume-balance iteration and the AGMG Krylov solves
run on the device. On the fixed-step path the stage/discharge state leaves the card only at
output rows, beside the solver where the plan allows it (and once after warm-up and after the
first modeled step, for the summary state); the Courant path reads it back every accepted step
(see below). [Output transfers](gpu-output-transfers.md) has the details.

It is experimental and unqualified. It runs only when both are given:

```
--solver gpu-amg-vram --allow-unqualified-feature solver.gpu_dw_vram
```

Every other request for the resident path is refused before the model is read
(`solver.vram_resident_unavailable`, exit 3, nothing written): the solver value without
the opt-in, any other solver value naming the path, and `FAST_UNSTEADY_GPU_DW_VRAM` set
beside `--solver amg` or `--solver gpu-amg`. The variable never selects the path; set to
`0`, `false` or `off` it disables even the explicit solver. The default and hybrid
`gpu-amg` paths are unchanged. A qualifying run records `solver.gpu_dw_vram` in
`unqualified_features_used`, reports tier `unqualified`, and reports the device counters
under `engine_report.gpu_amg.vram_dw` (`vram_resident_path: "resident"`).

## Admitted form

One 2D area, HEC-RAS 7.0 or 6.6 rules, diffusion wave, flow/stage/normal-depth boundary lines, on
either a fixed computation step or the native Courant (adaptive) clock, starting from
computed initial conditions, a prior water surface (`Startup Mode = Prior WS`) or a
restart file (see below). The host area loop can manage several 2D areas, pool and
two-mesh links, internal flow lines, evaporation, reference and additional outputs,
loss-state checkpoints, ordered rain sums and face Courant reporting. It retains
the same model and time-step restrictions as the CPU driver. Each mesh still runs
its volume solve on the GPU. The host-managed route excludes same-mesh links,
legacy rules, strict volume checks, local structure
seeds and rain applied after boundary terms. Mode-32 bridges use the host controller and a sparse list of
interior conveyance multipliers before gradient weighting. The dedicated single-area route
steps same-mesh connections itself, on a fixed step and on the Courant clock, with breaches, gates,
culverts and weir equations ([below](#same-mesh-connections)). It then also writes every additional
2D output variable, which other plans take through the host-managed route. The
hybrid solver's `min_n` cutoff does not apply: the backend was explicitly selected, so
every qualifying mesh steps on the device.

## Prior water surface and restart files

- **Prior WS**: the device starts from the prior water surface (raised to each cell's
  minimum elevation), skips the area warm-up, and the first output row reports the ghost
  cells at their prior value raised to the face invert and the imposed-flow faces at
  their inverts raised to the area's initial elevation, as the host does.
- **Restart start**: the device starts from the saved stage with zero face discharge,
  skips the area warm-up, and the first output row reports the saved stage (ghost cells
  included) with a signed zero velocity on every face. A fixed-step window that ends
  between output intervals runs its tail to the end, as the host driver does.
- **Restart output**: at each planned save the driver reads the state back, rebuilds the
  boundary forcing of the step just taken and captures the checkpoint with the host
  function and the host clock words (fixed step: the base step after the save; Courant:
  the ladder's next step, none at the window's end). The written file is the one the
  host would write from the same state.

Warm-up steps run on the device on the warm-up step. The fixed-step `Time Step` series
records the modeled (base) step from event time zero on and event times advance on the
modeled grid, while the per-area computations record at time zero keeps the warm-up
step, both as native and the hybrid driver record them. The first modeled step starts
from the warmed stage/discharge read back after warm-up.

## Rainfall and infiltration (fixed step)

Supported, on the host side of each step, exactly as the hybrid fixed-step driver
computes them: gridded-rain rates from the native interpolation state, routed through
the plan's loss model (SCS curve number included; the curve-number rounding switch is
read when the layer is read, as on every path), then uploaded as per-cell source rates
for that step. Cumulative precipitation, infiltration, excess and percolation outputs
are written. The rain and loss states are therefore host work and one host-to-device
upload per step; they are not device-resident.

## Per-step boundary reporting (ABI v2)

Every accepted device step reports, in the step output, the largest face Courant number
(`|discharge / flow area| * dt * inverse spacing` over every face, with the step-start
flow areas, exactly as the host forcing computes it) and the step's boundary inflow and
outflow volumes over the stage and normal-depth faces, theta-weighted between the
previous and current discharges as the host volume tally books them (imposed-flow lines
are booked on the host from the prescribed ordinate, as on every path). The device also
keeps the step-start stages read-backable (`fu_gpu_dw_read_prev_stage`): a fixed-step
output row rebuilds the last step's host forcing from those stages and the flow-stage
snapshot taken before that step, so boundary-line hydrographs report the step's own
forcing rather than a forcing refreshed at the read-back stage.

## Same-mesh connections

A plan whose only connections are same-mesh connections in its one area runs on
the device, on a fixed step or on the Courant clock. An overflow that crosses its own mesh faces does so through the crest tables the
reader installed, and needs no host coupling: every cell stays resident. A breach and the
structure flows are described [below](#breaches-gates-culverts-and-weir-equations). For what
it reports the host keeps:

- **Connection watch** (`fu_gpu_dw_set_watch` / `fu_gpu_dw_read_watch`): every accepted
  step gathers the accepted and step-start stages of the connection cells (headwater,
  tailwater and both cells of each connection face) and the connection face discharges,
  one small device-to-host copy per step. The host connection rows, the crest-read stop
  and the crest cap-row tally run unchanged on those entries.
- **Iteration cap** (`fu_gpu_dw_set_iteration_cap`): the dispatcher turns the native
  iteration cap on by default for these plans; the device step then follows the host cap
  rules (solves count toward `max_iterations + 1`, the state at the limit is kept, and a
  local re-solve grid counts its solves toward the same limit).
- **Active grid** (`fu_gpu_dw_set_active_seeds`): each step of the fixed-step driver for one area,
  and of the Courant driver on a plan with a same-mesh connection, first chooses the host's step-start active grid: the wet cells, the cells beside gates, culverts
  and weir equations, and all cells within five hops of them, with the boundary-condition cells one
  hop out. A connection whose overflow is left to the mesh faces adds no cells, as in HEC-RAS (see
  [same-mesh connections](same-mesh-connections.md#method)). A grid above 30 percent of the mesh is
  dropped for the whole mesh. Only cells of this grid seed a local re-solve grid, which may hold 30
  percent of it, and `Percent Active Cells` reports the grid that solved the step. The Courant
  driver on a plan without a same-mesh connection and the driver for several areas do not choose it
  yet: they take 30 percent of the whole mesh and report 100 percent.
- **HEC-RAS 6.6 step ending** (`fu_gpu_dw_set_empty_grid_rule`): under the 6.6 rule set a step beside
  a gate, culvert or weir equation ends where no cell seeds the next local grid, from the third outer
  iteration on, although a structure flow still moves ([rule sets](rulesets.md)). The step reports
  status 7, no cell and 0 percent active. A plugin without this entry point refuses such a 6.6 plan.
- **Local grid solve**: up to 256 rows the local system is factored on the host by the sparse
  Cholesky named below, which takes some tens of microseconds where one block of the device takes
  milliseconds (Muncie, 60 min on a Quadro P2200: 12.0 s before, 5.7 s after, with the same output
  file). A matrix that is not positive definite there is factored densely on the device, with
  clamped pivots; above that it is solved by Jacobi-PCG and then by the AMG solver to the 1e-9 relative
  tolerance. When the AMG solve misses that tolerance, the grid is factored exactly on the
  host (sparse Cholesky in reverse Cuthill-McKee order, at most 32 Mi stored entries;
  `cuda/pg_host_cholesky.h`, tested by `cuda/test_pg_host_cholesky.cpp`) and that
  factor serves the grid's later solves while its matrix stands. From then on the run's
  later local grids above 256 rows go to the host factor first, after the Jacobi-PCG, so
  each one does not pay for a failing AGMG solve first. A run whose AGMG solves all converge
  is unchanged. Kalamazoo p44 (48,124 cells) needs this in its warm-up: an 11,548-row local
  grid made of 8,366 separate pieces, some of them floating clusters joined by conductances
  up to 6e10 with storage terms near 5e2, that no Krylov setting brought from 1e-7 to 1e-9 in
  1,000 iterations; the host factor (99,684 stored entries) solves it to 4e-14. If the factor
  would be larger or a pivot is not positive, the step fails with the AMG error as before.
- **Combined warm-up**: the area warm-up is followed by the plan's combined warm-up steps,
  the ramp weight continuing by step index and an area-wide rain record falling at its
  first period's rate through the loss layer, as on the host start. An area without
  connections takes these steps too, on fixed and Courant steps. The first output
  row reports the boundary flows the warm-up left on the faces.
- The unmasked outer-2 skip is switched off once connections are registered, as the host
  step never applies it with interior structures.

**Krylov cap.** Set `FAST_UNSTEADY_GPU_AMG_MAX_ITERS` above the largest solve a plan needs.
A 138k-cell rain-on-mesh plan with two outlet-free same-mesh connections needs up to 2,026
iterations per solve. With the cap at 5000 it runs the whole 88 h window. Against native HEC-RAS
7.0.2, the Maximum Water Surface envelope differs by at most 0.0004 ft, with 0 wet/dry
disagreements over 12.3 M cell-times. The connection flows differ by at most 6.3e-6 of peak.

Leaked switches do not change a fixed-step plan. With
`FAST_UNSTEADY_2D_COURANT_LADDER_EDGES=1` and `FAST_UNSTEADY_CN_ROUNDING_NATIVE=1` set, the same
plan's results are bitwise identical to the run without them (207 of 207 datasets):

- the fixed-step driver ignores the Courant ladder switches;
- the curve-number rounding switch acts only on a curve-number loss, which this plan does not
  have.

Before this, the driver refused any assumed-rule switch with a generic reason.

**On the Courant clock** the connections run inside each accepted step at that step's own length, and
their rows are taken at time zero and after every accepted step, as in the CPU loop
([same-mesh connections](same-mesh-connections.md#courant-stepping)). The same acceptance rules
(`FAST_UNSTEADY_COURANT_ACCEPT_NATIVE`) and the same opt-ins apply: a gated connection needs none
beyond `solver.gpu_dw_vram`.

**Still refused, by name, in `capabilities` and in `solve`:** a same-mesh connection beside anything
only the host-managed route does (a bridge, a storage pool, a two-mesh link, an internal flow line,
evapotranspiration, ordered rain sums), the face Courant record correction, local-grid structure
seeds, and an assumed rule that changes the device arithmetic. An active breach together with Courant
stepping and gridded rain is refused by the route for every solver. A plugin without the connection
entry points refuses the plan when it starts to run.

### Checked without a GPU: BaldEagle p06

Stock BaldEagle p06 (18,066 cells, a gate inside the mesh, Courant stepping, gridded rain, curve
number with percent impervious, all additional outputs) now runs on this path. **No GPU was available
for this change.** What was measured is a CPU emulation of the engine: `dw_vram_engine.cu` compiled as
C++ with its kernels run as loops on the host. It runs the real engine and driver code. It says nothing
about speed, and a real card can differ in the last digits, because `nvcc` may fuse multiply-add
in this file and the emulation does not.

| Run (emulated engine) | Against | Water surface | Face flow | Identical datasets |
|---|---|---|---|---|
| 7.0.2 plan, first hour | CPU (`faer`) | identical | 2.9e-11 cfs | 218 of 246 |
| 7.0.2 plan, first hour | HEC-RAS 7.0.2 | identical | 2.9e-11 cfs | 202 of 246 |
| 6.6 plan, first four hours | CPU (`faer`) | identical | 6.1e-5 cfs of 3,800 | 214 of 246 |
| 6.6 plan, first four hours | HEC-RAS 6.6 | identical | 6.1e-5 cfs of 3,800 | 184 of 246 |

"Water surface" and "Face flow" are the Base Output series. The steps, the connection rows and
`Percent Active Cells` equal the CPU's, and the 6.6 step ending falls on the same 44 adaptive rows. What
differs from the CPU is solver residuals and corrections and their cells, `Cell Last Iteration` (up to 6)
and two summary records: `Maximum Face Courant` (up to 0.06) and `Cell Maximum Water Surface Error`, which
this path writes as zeros where the CPU has up to 0.01 ft. No L2 metric reads either.
A window is shorter than the native run, so these are dataset comparisons over the shared rows (whole-run
summary records differ for that reason) and not a `harness/compare.py` grade.
The CPU solver is at L2 on the whole plan under both versions (0.00067 ft and 0.00012 ft).

**Flood stage.** The hybrid GPU solver stops on this plan at hour 46. The emulated engine was run through
that hour on the same mesh, started from the CPU water surface of hour 45.5 with the inflow shifted to
match and without rain (a local test build; the CPU solver ran the same start). All 180 steps finished: water
surface within 6.1e-5 ft of the CPU, face flow within 0.021 cfs of 15,300. A pressure solve took 56
iterations at the median and **737 at the most, against the default limit of 1,000**. A run that
stops at the limit needs a larger `FAST_UNSTEADY_GPU_AMG_MAX_ITERS`; it sets a cap only.

The whole 120 h on a card, against HEC-RAS 7.0.2, is still to be run:

```
fast-unsteady solve BaldEagleDamBrk.p06.tmp.hdf --out p06.hdf \
  --solver gpu-amg-vram --allow-unqualified-feature solver.gpu_dw_vram
python harness/compare.py --baseline <native>.p06.hdf --candidate p06.hdf --out-dir grade --label p06-vram
```

### Breaches, gates, culverts and weir equations

The structure formulas stay on the host, in the code the CPU solvers run; the mesh solve stays
on the device.

- **An open breach** cuts the crest of its faces and lowers the beds beside them. Before a step
  the host grows the breach, and when that changed something it uploads the cut crest tables
  and the lowered beds (`fu_gpu_dw_set_sections`). The device then reads those faces and cells
  through them in every kernel. The breach's own flow is face flow and needs no host call.
- **Gates, culverts, piping breaches and weir equations** are flows between two cells. The
  device asks the host for them once per outer iteration of the full mesh and of a local grid
  (`fu_gpu_dw_step_linked`): it copies the stages of the watched cells to the host, which
  returns each flow, relaxed as on the CPU, with its slopes against the two stages. Inside the
  iteration the flow follows its tangent, and the slopes join the two diagonals.
- **A weir equation** also replaces the flow of its faces. Such a face has no conveyance in the
  matrix, and its velocity is reported over the weir's flow area
  (`fu_gpu_dw_set_face_areas`). HEC-RAS gives such a face no Courant number and the device does, so
  a plan with a weir equation inside the mesh is refused on the Courant clock
  (`solver.vram_resident_unavailable`); the CPU solvers and `gpu-amg` run it
  ([rules](same-mesh-connections.md#weir-equation-overflow)).

A plan without outlets makes no host call inside a step. `cuda/test_dw_vram.cpp` (test 1g)
checks the device side: a flow between cells against the same flow as a source and a sink, the
tangent against a fixed-point iteration, a cut equal to the face's own table against no cut,
and the water balance of a breach and of a prescribed face.

**BaldEagle p03 (Sayers Dam breach), against HEC-RAS 7.0.2.** Both graded derivatives run to the end at
the default settings and **miss L2 by one cell in one output row**: 0.0129 ft against the 0.01 ft limit, in a
cell and a row before the breach opens, of 18,066 cells by 433 rows. Every other value is within 0.0090 ft,
and the breach flow, the pool and the water balance agree as closely as with `gpu-amg`. The table and the
cause are in [2d-breach.md](2d-breach.md#p03-with-the-amg-solvers).

## Several 2D areas, storage pools and two-mesh links (fixed step)

A fixed-step plan with more than one 2D area, a storage pool connected to a 2D area or a
two-mesh link runs every area's cell solve on the device, inside the host multi-area
driver. The host keeps what couples the areas, as it does on the CPU solvers:

- the connection stepper computes the two-mesh link and storage-pool flows once per step
  from the step-start stages, steps the pools, and runs the connection warm-up;
- each area's face forcing (flow, stage and normal-depth lines, mapped stage and flow, the
  connection inflows and the withdrawal limit) is built on the host with the host
  formulas, then uploaded as stage and flux faces with the face stage and flow area of each
  imposed flow. The conveyance and pressure terms of interior faces, which the device computes
  itself, are left out of it;
- each area keeps one device session for the run, and its stage and discharge are read
  back after every step for the connection stepper, the outputs and the summary.

Each area's step is the resident engine's step, so each accepted step costs one upload of
the boundary faces and one read-back of the area. There is no further opt-in key beyond
`solver.gpu_dw_vram`.

Refused under `solver.vram_resident_unavailable`, naming the form: the Courant clock,
same-mesh connections, bridges, rain or infiltration, calibration-region outputs,
additional or reference outputs, the face Courant record
correction, an assumed rule that changes the device arithmetic, local-grid structure seeds, and a
restart that carries a loss state. A breach of a pool or two-mesh connection is part of
the host connection flow and still needs its own `plan.breach` opt-in; no breached plan
has been graded on this path.

Measured on derived BaldEagle plans (GTX 1660 Ti, one run each, against HEC-RAS 7.0.2):

| Plan | GPU vs native: WSE | GPU vs native: flow | CPU (oneMKL) vs native: WSE | GPU vs CPU: WSE | Wall: CPU / GPU |
|---|---|---|---|---|---|
| p18, two areas and a two-mesh link, no breach | 0.0028 ft (summary), 6.1e-5 ft (series) | 0.69 cfs, rel 1.8e-5 | 0.0028 ft (summary), 6.1e-5 ft (series) | 0.0025 ft | 67.6 s / 50.8 s |
| p19, storage pool to 2D, breach off | 0.0035 ft (summary), 6.1e-5 ft (series) | rel 1.4e-8 | 0.00023 ft | 0.0035 ft | 53.5 s / 30.1 s |

Both plans are L2 with 0 wet/dry disagreements; the p18 face velocities are within
0.0028 ft/s.

## Local re-solve grids

When a step's full solve leaves only a few cells out of tolerance, the device re-solves a
local grid around them, as the host step does. The engine carries two local rules:

- **`outer`** (the default): the host local rule of the same-mesh breach work,
  which the host step uses, so the CPU and GPU paths take the same rule. Within each outer
  iteration, the grid is solved until its volume residual is within tolerance, and the
  storage diagonal is refreshed after every solve. Only the first solve is unconditional;
  it ends the outer iteration at once when the residual was already within tolerance.
  - The grid settles when its outer correction falls below the water-surface tolerance.
  - A grid that does not settle picks a smaller nested grid from the cells that moved, capped
    at 0.3 of its own size, which grows only through the faces the current grid keeps. A cut
    face carries the discharge it held in the outer grid. The host rule has changed since: its
    next grid may grow past the current one, and the ghosts that joined with a local grid seed
    the next choice once ([when the grid changes](2d-breach.md#steps-that-reach-the-iteration-limit)).
    The device does not have this yet, so the two can differ from the second local outer
    iteration on.
  - At any `2D Theta` the grid takes the step-start share of the flows of its faces, cut faces
    included. HEC-RAS 7.0.2 makes the local re-solve at theta 0.6 too.
  - Solves and outer iterations are counted the way the host counts them, with the same cap
    rule: with the native iteration cap set, `max_iterations + 1` solves in all; otherwise
    `max_iterations` inner solves, after which the full mesh takes over.
- **`solve`** (opt-out): the earlier device rule. The grid holds one matrix, and each local
  solve counts as one outer iteration.

`FAST_UNSTEADY_GPU_DW_LOCAL_RULE=solve` selects the opt-out rule; `outer` is the default, and any
other value is refused. `FAST_UNSTEADY_DW_DIAG=1` prints the
counts at session end (`pg_calls`, `pg_accepted`, `pg_solves`, `pg_outers`, `pg_nested`,
`local_rule`).

Measured on a GTX 1660 Ti. "CPU new rule" is the host step with the `outer` local rule (faer,
8 threads):

| Plan | GPU `outer` vs GPU `solve` | GPU `outer` vs CPU new rule | GPU `solve` vs CPU new rule | Wall, GPU `outer` / `solve` |
|---|---|---|---|---|
| p18 and p19 (pool) | bitwise | — | — | unchanged |
| 292k-cell rain-on-mesh plan, 6 h | 0.0031 ft series, 0.016 ft summary | 0.0020 ft | 0.0031 ft | 35.6 s / 36.0 s |
| 980k-cell rain-on-mesh plan, 3 h | 0.039 ft envelope | 0.0098 ft envelope | 0.041 ft envelope | 190 s / 190 s |

- On p18 and p19, the CPU new rule is bitwise identical to the CPU old rule, so neither plan
  needed a local grid that the two rules treat differently.
- On the 980k-cell plan, the GPU `outer` rule's envelope difference from the CPU new rule is
  about a quarter of the GPU `solve` rule's.
- On the OB-Ref-2M west-boundary pocket, both rules leave the 0.225 ft envelope difference
  unchanged; see `known-gaps.md`.

The table was measured before the CPU faer step took its current nested-dissection order. The
same comparison on the released build, with `outer` and `solve` (980k-cell plan, 3 h, GTX 1660 Ti):

| Measure | GPU `outer` (default) | GPU `solve` |
|---|---|---|
| Envelope difference from the CPU step (faer, 8 threads) | 0.029 ft | 0.033 ft |
| Largest water-surface difference from HEC-RAS 7.0.2 | 0.590 ft | 0.745 ft |
| Envelope difference from HEC-RAS 7.0.2 | 0.015 ft | 0.012 ft |
| Wall time | 184 s | 184 s |

Neither rule is at L2 on this plan: the largest differences are at isolated cycling cells (see
`known-gaps.md`). The two GPU rules differ by up to 0.020 ft in the envelope. On the 292k-cell
plan the default GPU run is within 0.0012 ft of HEC-RAS 7.0.2 (envelope 0.0006 ft).

## Courant stepping

A Courant plan runs the host Courant driver's contract for one area on the device: the
same step ladder, output-row schedules (including the assumed row rule and short-step
stop under its switch), rain and curve-number stepping, warm-up capped at the starting
step, and result tree. The ladder is driven by the device per-step maximum face Courant
number; state is read back every accepted step, so host forcing, volume accounting,
summary envelopes and the per-face Courant summary follow the host formulas. The ladder
edge rules (`FAST_UNSTEADY_2D_COURANT_LADDER_EDGES=1`) act only in the host step
controller and are honoured here; every other assumed rule and the face Courant
record correction stay refused on this path. The device reports the unscaled 7.0 Courant number; under
the 6.6 rule set the host halves it, as on the host path.

## Subgrid tables in device memory

The cell volume and face property curves are stored back to back, one unsigned 32-bit offset per
curve and no padding: `4*(N+F+2) + 8*C + 16*K` bytes for `N` cells, `F` faces, `C` cell rows and `K`
face rows. All columns of a curve use the same interval, found from a one-byte hint per cell and face.

## Several storms at once (`solve-ensemble`)

`fast-unsteady solve-ensemble` runs one complete `solve` per rain scale, all at once by
default. Every storm has its own session, CUDA stream, matrix values and solver hierarchy,
and steps on its own clock, so its result is the result of the same storm run alone.

- **One host copy of the plan.** The plan HDF is opened and decoded once. The mesh, the
  property tables, the gradient stencils, the arrays prepared for upload, the rain stencils
  and loss layers, and the input datasets copied into each result are built once and shared
  by all storms, which only read them. Each storm keeps its own forcing, state, output
  records and property-table lookup hints. A storm that must change the geometry (a same-mesh
  connection edits its face tables) shares the edited copy, since the edit is the same for
  every storm. The summary counts what was opened, built and reused as `host_shared`. The
  files are read when the first storm opens them: do not change them while an ensemble runs.
- **Several devices.** Storms that run at once are spread over every visible CUDA device, or
  over those named with `--gpu-devices` (next section).
- **Shared static arrays.** While storms run at once, mesh, property-table and fine-level
  matrix index arrays with the same content are held once per device and counted by
  reference. A match is confirmed byte for byte against the device copy before it is
  shared. Matrix values, state and the coarse solver levels are never shared: how cells
  are grouped into coarse levels depends on each storm's matrix. The ensemble summary
  reports the shared bytes and the bytes sharing avoided as `gpu_shared_static`. The
  `vram_used_bytes` of a storm still counts the shared arrays in full.
- **Admission.** A storm that does not fit in the free memory of any device waits for a
  running one to finish instead of failing. The check uses the memory estimate made when the
  session is created; a storm that does not fit on an empty device is refused as before.
- **Hierarchy rebuilds on the device.** On plans with 16,384 or more cells, a storm that has the
  card to itself (among the storms of its process) forms the
  matrix products, source maps and values of the hierarchy on the GPU, and prepares the pairing of
  cells there. The matrix stays on the card. One host thread per storm runs the pairing itself, whose
  result depends on its order, on a list of 4 bytes per strong coupling; it also builds the levels
  below 4,096 rows. The hierarchy is the one the host builds, bit for bit
  (`cuda/test_device_setup.cu`), so the choice of side only changes the time. Storms that share a
  card rebuild on the host, beside each other's GPU work. `FAST_UNSTEADY_GPU_AMG_SETUP=device` or
  `host` forces one side; the default is `auto`. A rebuild that finds too little device memory for
  its work arrays moves to the host by itself.

  Quadro RTX 6000 with 14 host CPUs, 2026-12-24, mean of two runs in alternating order, results
  byte-identical in every run. *Before* is the version without device rebuilds, *device* forces them:

  | Plan | Storms | Rebuilds, on the device (`auto`) | Rebuild s: before / auto / device | Wall s: before / auto / device | `auto` |
  |---|---|---|---|---|---|
  | Cummins2D, 1.51 M cells | 1 | 17 of 17 | 14.4 / 3.3 / 3.3 | 45.4 / 33.6 / 33.6 | -26 % |
  | Cummins2D, 1.51 M cells | 12 | 1 of 204 | 469 / 438 / 314 (sum over storms) | 144.3 / 142.7 / 139.9 | -1 % |
  | GalIs, diffusion wave | 1 | 6 of 6 | 2.0 / 0.6 / 0.6 | 15.1 / 13.8 / 13.7 | -9 % |
  | UPGU1, diffusion wave, 3 h | 1 | 47 of 575 | 33.1 / 22.6 / 23.4 | 101.4 / 90.9 / 92.7 | -10 % |
  | UPGU1, SWE-ELM, 15 min | 1 | 15 of 15 | 4.3 / 1.0 / 1.0 | 47.8 / 44.4 / 44.3 | -7 % |
  | DMF_1, 3 h | 1 | 34 of 602 | 41.0 / 28.0 / 27.3 | 133.1 / 119.8 / 118.8 | -10 % |

  The rebuilds that stay on the host on UPGU1 and DMF_1 are of matrices under 16,384 rows. With 12
  storms the runs of one setting differ by up to 6 s, more than the settings do.

- **Host threads of a hierarchy rebuild.** A rebuild on the host (small matrices, `gpu-amg`, or the
  setting above) runs on up to 8 threads, divided among the storms rebuilding at that moment
  (`FAST_UNSTEADY_GPU_AMG_HOST_THREADS` sets the count). The hierarchy does not depend on
  the number of threads. `FAST_UNSTEADY_GPU_REBUILD_STATS` prints the rebuild count and the
  time of each stage when a session ends.
- **Local solves.** A step's small local systems each need their own solver hierarchy. A
  session passes the device buffers, pinned host buffers and stream of one on to the next
  (at most 32 MiB of each kept); no solver state is passed on.
- **Not shared: kernel launches.** Storms step on their own clocks and have different coarse
  levels, so only the fine-level smoother, residual and matrix product could run for several
  storms in one kernel. A test of that (GTX 1660 Ti, separate arrays per storm, one read of
  the shared index) made the smoother and residual 1.3 to 1.6 times faster for 2 to 4 storms,
  but slower for 8, and the matrix product slower in most cases. Storing the storms' values
  interleaved (`x[cell * storms + storm]`) was up to 4.5 times slower at 8 storms. With the
  measured share of those kernels the best case is under 10 % of a run, before any storm
  waits for another, so launches are not grouped.

Measured on a GTX 1660 Ti (6 GB) with 8 host CPUs, one run per entry, before and after the
shared arrays, the threaded rebuild and the reused buffers. Storms per hour counts the whole
command; every storm is bitwise identical to the same storm run alone.

| Mesh, window | Storms at once | Storms/h before | after | Device MiB before | after |
|---|---|---|---|---|---|
| 292k cells, 6 h | 1 | 88.9 | 105.0 | 930 | 988 |
| 292k cells, 6 h | 2 | 137.0 | 163.5 | 1,770 | 1,346 |
| 292k cells, 6 h | 4 | 130.3 | 157.9 | 3,476 | 2,050 |
| 292k cells, 6 h | 8 | 3 of 8 failed | 148.6 | 5,456 | 3,358 |
| 980k cells, 3 h | 1 | 18.2 | 19.1 | 1,984 | 2,018 |
| 980k cells, 3 h | 2 | 19.3 | 20.0 | 3,796 | 3,002 |
| 980k cells, 3 h | 4 | 3 of 4 failed | 21.5 | 5,760 | 4,874 |

With the hierarchy rebuild guards described below added, the same card gives 103.5 storms per hour
for one storm (34.8 s) and 156.1 for four at once (92.3 s) on the 292k mesh, and 19.4 for one storm
(185.3 s) on the 980k mesh. Four storms at once are again bitwise the same storms run alone.

The rain scales differ between rows, and wetter storms take more steps, so compare before with
after in one row. On the 980k mesh one storm already keeps the card 89 % busy, and two keep it
98 % busy: running storms together saves little time there.

The one host copy of the plan was measured afterwards on the same machine, against the version of
the "after" columns above, again with one run per entry. Start is the time from the command to the
first computation step of the last storm. Every storm was bitwise identical to the same storm run
alone, and the rest of each result file matched the earlier version. Device memory did not change.

| Mesh, window | Storms at once | Storms/h before | after | Start s before | after | Host MiB before | after |
|---|---|---|---|---|---|---|---|
| 292k cells, 6 h | 1 | 104.1 | 105.7 | 2.5 | 2.3 | 2,264 | 2,318 |
| 292k cells, 6 h | 4 | 157.0 | 160.4 | 4.4 | 3.3 | 8,579 | 3,147 |
| 292k cells, 6 h | 8 | 148.3 | 150.6 | 7.3 | 4.6 | 16,935 | 4,580 |
| 980k cells, 3 h | 1 | 19.1 | 19.2 | 3.5 | 3.1 | 4,196 | 4,215 |
| 980k cells, 3 h | 4 | 21.4 | 21.5 | 6.6 | 4.9 | 16,393 | 7,254 |
| 250k cells (second mesh), 3 h | 1 | 51.6 | 51.6 | 1.0 | 0.9 | 1,106 | 1,129 |
| 250k cells (second mesh), 3 h | 4 | 77.8 | 78.1 | 1.7 | 1.4 | 3,610 | 2,011 |

Each further storm now takes 323 MiB of host memory instead of 2,096 on the 292k mesh, 1,013
instead of 4,066 on the 980k mesh and 294 instead of 835 on the 250k mesh. The storms per hour
differ by about 2 % at most, which single runs do not resolve: the gain is memory and start-up
time.

### Several devices

`--gpu-devices 0,1` names the CUDA devices storms may use, `--gpu-devices auto` takes every
visible one. `auto` is the default of concurrent mode; `CUDA_VISIBLE_DEVICES` limits what is
visible. With `FAST_UNSTEADY_GPU_AMG_DEVICE` set, every storm uses that device, and naming
devices as well is refused. A device the plugin has no code for is left out by `auto` and
refused when it is named.

- **Placement.** A storm is placed when it creates its session and stays on that device. It
  goes to the device with the fewest running storms that has room for it; between equals to
  the one with the most free memory, then to the one listed first. The load is the number of
  storms, not their speed, so a slow card beside a fast one gets as many storms as fit: name
  the devices if that is not wanted.
- **Per device.** Each device holds its own copy of the shared static arrays, its own memory
  gate with the memory its storms have yet to allocate, and its own session cap
  (`FAST_UNSTEADY_GPU_AMG_MAX_VRAM_MB`, or the default share of that card). Sessions are
  created one at a time on a device, and at the same time on different devices.
- **Waiting.** A storm that fits on no device waits until a storm ends on any of them.
- **Reporting.** The summary gives the device of each storm (`per_storm[].gpu_device`) and,
  per device, the storms it ran, the most at once and its shared bytes (`gpu_devices`).
- **Results.** A storm's result does not depend on which storms run beside it or on which of
  several equal cards it runs. Cards of different models were not compared.

The placement rule has no CUDA dependency (`cuda/session_scheduler.h`) and is tested with
simulated devices (`cuda/test_session_scheduler.cpp`). No machine with two CUDA cards was
available, so a run on several real cards has not been tested or timed.

### Planning 16 to 32 storms

These are projections from the runs above, not measurements. Memory grows by a fixed amount per
storm, so it can be added up: the first storm on a card brings the shared arrays, and each further
one brings only its own state.

| Mesh | Device MiB, first storm | each further | Host MiB, first storm | each further |
|---|---|---|---|---|
| 250k cells (second mesh) | 546 | 241 | 1,129 | 294 |
| 292k cells | 988 | 337 | 2,318 | 323 |
| 980k cells | 1,960 | 971 | 4,215 | 1,013 |

| Ensemble | Device memory, one card | Split over two cards | Host memory |
|---|---|---|---|
| 292k cells, 16 storms | 5.9 GiB | 3.3 GiB each | 7.0 GiB |
| 292k cells, 32 storms | 11.2 GiB | 5.9 GiB each | 12.0 GiB |
| 980k cells, 16 storms | 16.1 GiB | 8.6 GiB each | 19.0 GiB |
| 980k cells, 32 storms | 31.3 GiB | 16.1 GiB each | 34.8 GiB |

- **Memory.** By these numbers 16 storms of the 980k mesh fit one 24 GB card, and 32 fit two of
  them or one card of 40 GB or more. Leave a margin: admission works with an estimate made
  before the hierarchy exists, and a rebuild may need more than the one before it. A second card
  adds its own copy of the shared device arrays but no second host copy of the plan; what its
  driver context takes on the host was not measured.
- **Time.** Memory is not what limits throughput. On the tested card the storms per hour stop
  rising at 2 to 4 storms, when the card is busy, so more storms per card only help on a faster
  card. The scheduler admits every storm that fits and has no limit on storms per card: if too
  many slow each other down, run the ensemble in smaller parts.
- **Host processors.** Each running storm has a host thread of its own, and the hierarchy
  rebuilds running on the host at one moment, for all cards, divide the host's processors among
  them (at most 8 threads each). With several fast cards the host part may become the limit.
- **Waiting storms hold host memory.** All storms of an ensemble start at once, and one that
  waits for a card has already built its own host state. Size the host for the whole ensemble,
  not for the storms that run at one time. One command takes at most 64 storms.

## Arithmetic of the device step

The diffusion-wave engine, the AMG solver and the ensemble solver are compiled with multiply-add
contraction, and the SWE engine without it ([its arithmetic](gpu-swe-vram.md)). The device functions of
the diffusion wave are therefore the algebra of the Rust functions they are named after, not their
arithmetic, and a device run is not bitwise the host run. `cuda/dw_golden_vectors.h`, which a Rust test
writes and keeps current, holds results of the Rust engine: `test_dw_vram` compares the host form of the
rules with them bit for bit, and eight steps on the device within 1e-6 ft and 1e-3 cfs.

## Linear solve stop and solver policy

Each inner solve of `A z = b` (A an M-matrix: off-diagonals `-conductance`, row sums
`s_i = storage surface + stage-boundary diagonal >= 0`) stops when the relative residual
norm meets the AGMG tolerance or, with `FAST_UNSTEADY_GPU_DW_CERT_TOL` (ft, default 1e-6,
`0`/`off` disables), when an estimate of the stage error `max_i |e_i|` of the solve,
`e = A^{-1} r`, is at most `min(CERT_TOL, 1e-3 x the step's volume tolerance)`. The outer
volume-balance test is not changed by any of this.

The stop is read after a batch of iterations, not after each one. The first solve checks after 8.
Each later solve first checks at the iteration where the one before it stopped, or 2 iterations
earlier when that one was accepted on the estimate without a failed check just before, and then
every 2 iterations (`cuda/krylov_check.h`). Solves that need 3 to 5 iterations so no longer run 8.
The tests of the stop are the same.

`FAST_UNSTEADY_GPU_AMG_CERT_STRICT` (default `0`) chooses between speed and a proven bound:

- `0`: the stop uses the `legacy-floor` estimate below, and the smoother weights use the stored
  reciprocal of the diagonal. This is the setting of the published timings.
- `1`: the stop uses the `schur-collatz` bound, and the smoother weights are rounded down exactly
  (last item of this section). It takes more iterations per solve: on a GTX 1660 Ti the 292k-cell
  6 h window takes 44.7 s instead of 35.3 s, and Chippewa_2D 26.3 s instead of 25.7 s.

`FAST_UNSTEADY_GPU_DW_CERT_MODE` names the stop's estimate by itself and wins over the switch:

- `legacy-floor` (default): `max_i |r_i| / max(surf_i, 0.1 |Omega_i|)`. It is fast and **not a
  bound** on the stage error at sliver and dry rows: a coupled dry cell can carry an error many
  times larger.
- `schur-collatz` (strict): the 1-ring Schur-Collatz barrier. The row evaluation writes, per
  row, `1 / s_i` (rounded up after a margin of a few ulps of the diagonal, `-1` for a row
  without margin) and flags sliver and dry candidates (`s_i < 0.1 |Omega_i|`, `A_ii > 0`).
  Each solve picks from them an independent set `S` (no two joined by a coupling, the
  smallest row sum winning, ties to the lower index). With `delta_j = |r_j| / A_jj` on `S`
  and `rho = max_{k not in S} (|r_k| + sum_{j in S} (-A_kj) delta_j) / s_k`, the bound is
  `(rho + max_j delta_j) (1 + 1e-12)`: `A b >= |r|` for the barrier `b`, so `|e| <= b`
  everywhere, also on a dry row coupled to wet ones (`s_j = 0`). A row outside `S` without
  margin gives no bound, also at a zero residual: rounding can leave its stored row sum below
  zero. Two touching dry rows therefore give none (the solve then stops on the residual norm
  alone). A positive off-diagonal
  or a non-finite term gives no bound either.
- `row-sum`: the same bound with `S` empty (no bound once any dry row carries a residual).
- `enclosure`: the solve stops as with `schur-collatz`, and the solution `x` it is about to return
  then has to pass one more check, on the matrix, `b` and `x` as they are stored: two bounds
  `lo < x < hi` within `CERT_TOL` of `x` with `A hi > b` and `A lo < b` in every row, in sums
  rounded down, and no positive off-diagonal. If it passes, every exact solution is within `CERT_TOL`
  of `x` in every cell. That statement, rounding included, is machine-checked (Rattle) for the
  program this check was copied from by hand (`cuda/cert_enclosure.h`); the CUDA copy is tested
  against that program, not proved. It says nothing about the assembly of `A` and `b`, or about the
  outer iteration. A solution that fails gets up to 3 times 8 more iterations against tighter
  stops. One that still fails is accepted by the tests above, as before, and counted.

The receipt reports the mode and how the solves ended in
`engine_report.gpu_amg.vram_dw`: `cert_mode`, `cert_accept.{norm_only, cert_only, both,
none}` (the final decision of each armed solve: only the residual norm passed, only the
estimate, both, neither) and `cert_sliver_cells` (cells placed in `S`, summed over solves);
the run's `[gpu-amg-vram] cert_mode=...` stderr line repeats them. With `enclosure`,
`cert_enclosure.{shown, not_shown, extra_iters}` counts the solutions that passed the check, those
accepted without it, and the iterations spent after a first failure (`null` in the other modes).
A solve whose right side is zero returns zero and isn't counted.

The embedded AGMG solver's policy no longer depends on the iteration cap
(`FAST_UNSTEADY_GPU_AMG_MAX_ITERS`, a cap only):

- **Escalation.** The adaptive cycle probes V-PCG for `min(max_iters, 160)` iterations
  (`adaptive_switch_iters`, `FAST_UNSTEADY_GPU_AMG_SWITCH_ITERS`; formerly 160 clamped to
  `max(16, max_iters / 2)`, so caps 100 and 1000 escalated at 50 and 160), then escalates to
  K-top2 FCG. 160 keeps the path the release benchmarks took at cap 1000: an earlier switch
  (48) cut the iterations of the stiffest solves but moved them into the costlier K-top2
  cycle, and every 1660 Ti benchmark ran slower with it (292k cells 6 h tight 2.1x, 980k
  cells 3 h tight 1.28x, 2M cells 3 h tight 1.08x). It latches K-top2 after two
  escalations in a row (formerly after one whenever the probe was under 100), and a latched
  solver probes V-PCG again after `FAST_UNSTEADY_GPU_AMG_K_REPROBE` (20) K-solves or after
  one K-solve of 12 iterations or fewer. A solve that ends at least one 8-iteration Krylov
  check below both caps therefore takes the same path, bit for bit, under any cap.
- **Frozen hierarchy staleness.** Between full rebuilds the hierarchy is refreshed by a
  device Galerkin product over the frozen aggregation. It is now also rebuilt when more
  than `FAST_UNSTEADY_GPU_AMG_REBUILD_WET_FRAC` (2 %) of the level-0 off-diagonals that were
  zero at the build became nonzero (a wetting front), when the step `dt` leaves
  `[dt_build / 4, 4 dt_build]` (`FAST_UNSTEADY_GPU_AMG_REBUILD_DT_RATIO`), or when the
  iterations grow past `max(32, 1.5 x base)` for a full solve or `max(48, 2 x base)` for any
  solve (`FAST_UNSTEADY_GPU_AMG_LEGACY_DEGRADE=1` restores `max(60, 2 x base)` /
  `max(80, 3 x base)`). The operator itself is always the current one; staleness only
  weakens the preconditioner. `rebuilds.{wet, dt, iters}` in the receipt count the reasons.
- **Selective Galerkin refresh (experimental).** Set
  `FAST_UNSTEADY_GPU_AMG_SELECTIVE_REFRESH=1` for the resident DW solver. This
  defaults off and requires a positive certified tolerance. It selects Schur-Collatz
  unless enclosure is requested. With a reusable hierarchy the solver compares every
  upper-triangle entry to its value at the last complete coarse update. A new coupling
  or a maximum relative change of at least 0.1% requires a full refresh. Otherwise
  the current fine operator, smoother and tile masks are updated in place. A trial
  needs a true-residual certificate and, when requested, a successful enclosure.
  If verification fails or the iteration count grows by more than the larger of four
  iterations and half the previous full-update count, the solver refreshes the entire
  Galerkin product and retries before applying a correction. The receipt records
  `coarse_refresh.full`, `skipped` and `retries`. The comparison requires one
  FP64 upper triangle per session. Use the same certificate mode for control runs
  and recheck full hydraulic outputs before adopting this option.
- **Rebuilds that cannot help (opt-in).** `FAST_UNSTEADY_GPU_REBUILD_BACKOFF` turns on two rules that
  keep the host rebuilds down: `rows`, `slow`, or `1` for both. The default `0` keeps the rules above.
  - `rows`: the hierarchy is also rebuilt when more than 2 % of the rows (at least 512) are coupled but
    belong to no aggregate, as newly wet cells do. The pairwise aggregation leaves strongly dominant
    rows out on purpose, and those count too, so a rain plan with many thin-water cells can ask for a
    rebuild right after one. With the rule, only rows that came on top of those of the last build count.
  - `slow`: when a rebuild for slow solves does not cut the largest iteration count by 15 %, the
    operator is hard and not the hierarchy stale, and the slow-solve rules rest for 2 refreshes, then
    4, up to 64. A solve of twice the judged count, a wetting rebuild or a time-step rebuild ends the
    rest.

  Only the storm's own counts enter, so a storm rebuilds at the same steps alone and in an ensemble
  (checked bit for bit with four storms on two meshes). With both rules on a Quadro P2200:

  | Plan | Rebuilds | Krylov iterations | Wall (s) | Largest difference from HEC-RAS 7.0.2 (ft) |
  |---|---|---|---|---|
  | 292k cells, 6 h (`rows` acts) | 134 / 53 | 34,275 / 31,267 | 44.3 / 36.0 | 0.0012 / **0.0151** |
  | 413k cells, 3 h (`slow` acts) | 47 / 21 | 70,319 / 71,949 | 179.1 / 187.9 | 0.0105 / 0.0002 |
  | 981k cells, 3 h | 34 / 31 | 71,578 / 71,923 | 279.5 / 278.7 | 2.12 / 1.27 |

  (off / on.) They are off by default for two reasons. On the 292k-cell plan one of 2.0 million
  water-surface values leaves the 0.01 ft tolerance, so a qualified plan loses L2. On the 413k-cell plan
  the kept hierarchies cost more solve time than the rebuilds did. A faster card shifts that balance
  towards fewer rebuilds, because part of each runs on the host; it was not measured. These runs
  predate the rebuilds on the device.
  `FAST_UNSTEADY_GPU_REBUILD_STATS=1` prints the reasons for the rebuilds.
- **Large local grids (opt-in).** A local grid above 4,096 cells gets 32 Jacobi-PCG iterations, then
  its own AMG hierarchy, aggregated on the host. `FAST_UNSTEADY_GPU_PG_PCG_CAP` raises the 32 (up to
  4096); the PCG gives up early when its rate says it will not finish. With 256 the 292k-cell window
  builds 6 local hierarchies instead of 291 and saves 1.8 s of 44.3 s. On the 981k-cell window 542
  of 568 local solves give up, the run is 1.6 % slower, and isolated cells move by up to 0.88 ft. So
  the default stays 32.
- **Local grids on the global aggregates: not built.** The global hierarchy could solve a local grid
  with identity rows outside it, and no local hierarchy would be needed. On the 981k-cell window
  (P2200) a local solve takes 37 ms in all, 20 ms of it for the hierarchy, while one Krylov
  iteration on the full mesh takes 5.0 ms and a full-mesh solve 17 of them. The scattered solve would
  cost about 85 ms to save 20.
- **Relaxed W-cycle on slow solves (opt-in).** `FAST_UNSTEADY_GPU_AMG_W_REGIME=n` moves an adaptive
  solver to the relaxed W-cycle once a V-PCG solve converges in `n` iterations or more, until the next
  rebuild or K re-probe. The trigger reads only the storm's own iteration counts.
  `FAST_UNSTEADY_GPU_AMG_CYCLE=relaxed-w` uses the W-cycle from the start. On a GTX 1660 Ti it loses
  with four storms at once: 135.4 s against 91.0 s on the 292k-cell mesh, 78.5 s against 53.5 s on the
  413k-cell one, for 2 to 4 % fewer iterations. A W-cycle visits the small coarse levels many times,
  and each visit costs a kernel launch however little it computes, so it can only pay where many
  storms keep a much larger card busy. Try 16 to 32 storms there, starting with `n` = 24.
- **Q0.16 smoother weights.** The packed weights are `floor(65536 |a_ij| / a_ii)`. With
  `FAST_UNSTEADY_GPU_AMG_CERT_STRICT=1` they are the exact floor of the quotient, so a stored
  weight never exceeds it. The default multiplies by the stored, rounded `1 / a_ii`, which can
  round up across a step (`a_ii = 5`, `|a_ij| = 3.75 - 2^-51` stores 49152 instead of 49151).
  The weights only shape the preconditioner; the matrix and the residual the solve is judged by
  are FP64 either way. The strict floor is formed without a directed-rounding division per
  entry: one round-to-nearest reciprocal per row, `q = floor(65536 |a_ij| r)`, accepted directly
  when the fraction of the product is at least `2^-30` from an integer (the product is within
  `2^-32` of the exact quotient below `2^17`), and otherwise corrected with the exact sign of
  `q a_ii - 65536 |a_ij|` from one fused multiply-add per step. The device kernels and the host
  twin run the same code and store bit-identical weights; `cuda/test_cert_rtz.cu` checks them
  against the `__ddiv_rd` reference on 500,000 boundary values and 120,000 adversarial ones,
  and times the refresh kernel against the earlier per-entry `__ddiv_rd` rebuild. The default
  path keeps the reciprocal product and computes no per-row reciprocal of its own.

## What a large rain-on-mesh plan still needs

For a 292k-cell watershed plan (about 292k cells, gridded rain with curve-number loss):

- **Structures are the blocker when the plan has them.** Outlet-free same-mesh
  connections run on the device, and pools and two-mesh links on a fixed step through
  the host multi-area driver (above). Same-mesh gates, culverts, breaches and weir equations
  run on a fixed step; bridges are refused.
- **Device memory is measured per run.** Indices are 32-bit and 292k cells is far
  inside them, and the AGMG memory budget is enforced at session creation; the step
  output reports `vram_used_bytes` for the mesh, property tables and hierarchy.
- Known reporting limits: the summary maximum-error field is not filled (there is no
  host outer reference), and on the fixed-step path summary velocity envelopes see
  read-back rows only. A withdrawing imposed-flow line is split at the last read-back
  stage on the fixed-step path rather than the step-start stage (the device step does
  not limit withdrawals); the Courant path splits it at the step-start stage like the
  host driver, still without the withdrawal limit. A plan with rain and a flow line that withdraws
  is refused, because the limit there counts the rain of the step
  ([the rule](2d-rain-adaptive.md#flow-lines-that-withdraw-water-under-rain)).
