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

One 2D area, 7.0 rules, diffusion wave, computed initial conditions,
flow/stage/normal-depth boundary lines, on either a fixed computation step or the
native Courant (adaptive) clock. Anything else is refused at solve time under the same
key: more areas, a storage pool, two-mesh links, same-mesh connections, bridges, a
restart start or restart output, calibration regions, additional or reference outputs,
the DW rule opt-ins, a native-defect correction, an assumed rule, or a plugin without
the resident entry points. The hybrid solver's `min_n` cutoff does not apply: the
backend was explicitly selected, so every qualifying mesh steps on the device.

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

- **Structures are the blocker when the plan has them.** Same-mesh connections, bridges,
  pool and two-mesh links are refused; the device step has no structure transfers.
- **Device memory is measured per run.** Indices are 32-bit and 292k cells is far
  inside them, and the AGMG memory budget is enforced at session creation; the step
  output reports `vram_used_bytes` for the mesh, property tables and hierarchy.
- Known reporting limits: the summary maximum-error field is not filled (there is no
  host outer reference), and on the fixed-step path summary velocity envelopes see
  read-back rows only. A withdrawing imposed-flow line is split at the last read-back
  stage on the fixed-step path rather than the step-start stage (the device step does
  not limit withdrawals); the Courant path splits it at the step-start stage like the
  host driver, still without the withdrawal limit.
