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
- **Local grid, difference from the host**: the device keeps one local re-solve grid, with the
  matrix of its first solve, for the rest of the step. The host chooses a smaller grid when
  only a few cells still move, and takes the storage slopes of the stages reached. The two
  agree on steps with one local solve. They have not been compared on the others since the
  host changed.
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

## Several storms at once (`solve-ensemble`)

`fast-unsteady solve-ensemble` runs one complete `solve` per rain scale, all at once by
default. Every storm has its own session, CUDA stream, matrix values and solver hierarchy,
and steps on its own clock, so its result is the result of the same storm run alone.

- **Shared static arrays.** While storms run at once, mesh, property-table and fine-level
  matrix index arrays with the same content are held once on the device and counted by
  reference. A match is confirmed byte for byte against the device copy before it is
  shared. Matrix values, state and the coarse solver levels are never shared: how cells
  are grouped into coarse levels depends on each storm's matrix. The ensemble summary
  reports the shared bytes and the bytes sharing avoided as `gpu_shared_static`. The
  `vram_used_bytes` of a storm still counts the shared arrays in full.
- **Admission.** A storm that does not fit in the free device memory waits for a running
  one to finish instead of failing. The check uses the memory estimate made when the
  session is created; a storm that does not fit on an empty device is refused as before.
- **Host threads of a hierarchy rebuild.** The host part of a rebuild runs on up to 8
  threads, divided among the storms rebuilding at that moment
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
98 % busy: running storms together saves little time there. Host memory is not shared (about
2.1 GB per storm on the 292k mesh and 4 GB on the 980k mesh).

## Linear solve stop and solver policy

Each inner solve of `A z = b` (A an M-matrix: off-diagonals `-conductance`, row sums
`s_i = storage surface + stage-boundary diagonal >= 0`) stops when the relative residual
norm meets the AGMG tolerance or, with `FAST_UNSTEADY_GPU_DW_CERT_TOL` (ft, default 1e-6,
`0`/`off` disables), when an estimate of the stage error `max_i |e_i|` of the solve,
`e = A^{-1} r`, is at most `min(CERT_TOL, 1e-3 x the step's volume tolerance)`. The outer
volume-balance test is not changed by any of this.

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
  margin is accepted only at an exact zero residual and transfer, so two touching dry rows
  give no bound (the solve then stops on the residual norm alone). A positive off-diagonal
  or a non-finite term gives no bound either.
- `row-sum`: the same bound with `S` empty (no bound once any dry row carries a residual).

The receipt reports the mode and how the solves ended in
`engine_report.gpu_amg.vram_dw`: `cert_mode`, `cert_accept.{norm_only, cert_only, both,
none}` (the final decision of each armed solve: only the residual norm passed, only the
estimate, both, neither) and `cert_sliver_cells` (cells placed in `S`, summed over solves);
the run's `[gpu-amg-vram] cert_mode=...` stderr line repeats them.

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
- **Q0.16 smoother weights.** The packed weights are `floor(65536 |a_ij| / a_ii)`. With
  `FAST_UNSTEADY_GPU_AMG_CERT_STRICT=1` they are formed with a round-down division
  (`__ddiv_rd`), so a stored weight never exceeds the exact quotient. The default multiplies by
  the stored, rounded `1 / a_ii`, which can round up across a step (`a_ii = 5`,
  `|a_ij| = 3.75 - 2^-51` stores 49152 instead of 49151). The weights only shape the
  preconditioner; the matrix and the residual the solve is judged by are FP64 either way.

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
