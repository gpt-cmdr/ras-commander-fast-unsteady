# VRAM-resident diffusion wave (experimental)

`--solver gpu-amg-vram` steps a standalone 2D diffusion-wave plan with the
resident CUDA engine in `crates/fast-unsteady-gpu-dw-cuda/cuda/dw_vram_engine.cu`: face
forcing, matrix assembly, the inner volume-balance iteration and the AGMG Krylov solves
run on the device. On the fixed-step path the stage/discharge state is read back only at
output rows (and once after warm-up and after the first modeled step, for the summary
state); the Courant path reads it back every accepted step (see below).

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

One 2D area, 7.0 rules, diffusion wave, flow/stage/normal-depth boundary lines, on
either a fixed computation step or the native Courant (adaptive) clock, starting from
computed initial conditions, a prior water surface (`Startup Mode = Prior WS`) or a
restart file (see below). Anything else is refused at solve time under the same key,
and the message names the first form that fails, for example `solver.vram_resident_unavailable:
the plan does not qualify for the VRAM-resident diffusion-wave path: more than one 2D area`:
more areas, a storage pool, two-mesh links (a multi-area plan such as BaldEagle p18),
same-mesh connections other than the outlet-free form below (and any same-mesh
connection on the Courant clock), bridges, a restart that carries an infiltration loss
state, additional or reference outputs, a native-defect correction, local-grid structure
seeds, or a plugin without the resident entry points. Of the assumed rules
(`FAST_UNSTEADY_2D_*`), the Courant ladder switches are honoured on the Courant clock
and ignored on a fixed step, where they act nowhere on the host either; the two rain
switches are refused, as they change arithmetic the device step does not carry. The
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

## Same-mesh connections without outlets (fixed step)

A fixed-step plan whose only connections are same-mesh connections in its one area, none
with a gate, culvert or weir equation, runs on the device. Such a connection's overflow
crosses its own mesh faces through the crest tables the reader installed, so the solve
needs no host coupling and every cell stays resident. The host keeps only what it reports:

- **Connection watch** (`fu_gpu_dw_set_watch` / `fu_gpu_dw_read_watch`): every accepted
  step gathers the accepted and step-start stages of the connection cells (headwater,
  tailwater and both cells of each connection face) and the connection face discharges,
  one small device-to-host copy per step. The host connection rows, the crest-read stop
  and the crest cap-row tally run unchanged on those entries.
- **Iteration cap** (`fu_gpu_dw_set_iteration_cap`): the dispatcher turns the native
  iteration cap on by default for these plans; the device step then follows the host cap
  rules (solves count toward `max_iterations + 1`, the state at the limit is kept, and a
  local re-solve grid counts its solves toward the same limit).
- **Combined warm-up**: the area warm-up is followed by the plan's combined warm-up steps,
  the ramp weight continuing by step index and an area-wide rain record falling at its
  first period's rate when there is no loss layer, as on the host start. The first output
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

Still refused: gated, culverted or equation connections (their transfers are evaluated
once per outer iteration on the host), an area warm-up followed by a combined warm-up
(that start records its starting state mid-warm-up), and same-mesh connections on the
Courant clock. A plugin without the connection entry points refuses such a plan.

## Courant stepping

A Courant plan runs the host Courant driver's contract for one area on the device: the
same step ladder, output-row schedules (including the assumed row rule and short-step
stop under its switch), rain and curve-number stepping, warm-up capped at the starting
step, and result tree. The ladder is driven by the device per-step maximum face Courant
number; state is read back every accepted step, so host forcing, volume accounting,
summary envelopes and the per-face Courant summary follow the host formulas. The ladder
edge rules (`FAST_UNSTEADY_2D_COURANT_LADDER_EDGES=1`) act only in the host step
controller and are honoured here; every other assumed rule and the native-defect
corrections stay refused on this path, so the Courant number is the unscaled 7.0 one.

## What a large rain-on-mesh plan still needs

For a 292k-cell watershed plan (about 292k cells, gridded rain with curve-number loss):

- **Structures are the blocker when the plan has them.** Outlet-free same-mesh
  connections run on the device (above); gated, culverted or equation connections,
  bridges, pool and two-mesh links are refused, as the device step has no structure
  transfers.
- **Device memory is measured per run.** Indices are 32-bit and 292k cells is far
  inside them, and the AGMG memory budget is enforced at session creation; the step
  output reports `vram_used_bytes` for the mesh, property tables and hierarchy.
- Known reporting limits: the summary maximum-error field is not filled (there is no
  host outer reference), and on the fixed-step path summary velocity envelopes see
  read-back rows only. A withdrawing imposed-flow line is split at the last read-back
  stage on the fixed-step path rather than the step-start stage (the device step does
  not limit withdrawals); the Courant path splits it at the step-start stage like the
  host driver, still without the withdrawal limit.
