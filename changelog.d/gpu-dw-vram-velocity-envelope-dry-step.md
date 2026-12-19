### VRAM-resident backend: dry steps and the face-velocity envelope

- The dry-step rule of the diffusion-wave engine now holds on the device. With
  `FAST_UNSTEADY_DW_SKIP_DRY_STEP` on (the default), a step that starts with every cell at its
  minimum elevation, no cell source, no prescribed inflow and no imposed stage above its cell keeps
  its stages, carries only the prescribed flows, and records a step without a solve, as the host
  engine does. The check costs one 4-byte readback per step while the rule is on; `=0` solves every
  step. `engine_report.gpu_amg.vram_dw` records the mode as `dry_step_skip` (`device`, `off`, or
  `unsupported` for a plugin without the switch, which solves dry steps and prints a warning) and
  the count as `dry_steps_skipped`.
- The summary Maximum and Minimum Face Velocity are folded on the device after every accepted
  step, with the host rule: the same binary32 output velocity, the first nonzero velocity only
  starting the Maximum record, magnitude ties keeping the earliest day, and a Minimum only from a
  step that names a correction cell. The records were sampled only at output readbacks before.
  No per-step readback is added: the envelope is read once at the end and merged with the sampled
  records. A plugin without the envelope exports keeps the readback sampling and prints a warning;
  `engine_report.gpu_amg.vram_dw.face_velocity_envelope` records `device` or `readback`.
- `FAST_UNSTEADY_GPU_VRAM_ENVELOPE_CHECK=1` reads the device state back after every step into
  separate buffers, rebuilds the host output velocity per step, and prints how the readback-sampled
  and the merged records compare with that per-step result. It is a diagnostic and leaves the run
  unchanged.

### CPU `amg`: persistent thread pool, Chebyshev smoother, binary32 V-cycle

- The CPU `amg` solver keeps persistent thread pools (feature `amg-parallel`, implied by
  `faer-parallel`) and lowers the parallel row threshold from 65536 to 8192
  (`FAST_UNSTEADY_AMG_PAR_MIN_N`). Two opt-ins: an l1-Chebyshev smoother
  (`FAST_UNSTEADY_AMG_SMOOTHER=chebyshev`, `FAST_UNSTEADY_AMG_CHEB_{DEGREE,RATIO}`) and a binary32
  V-cycle preconditioner inside the binary64 FCG (`FAST_UNSTEADY_AMG_V_FP32=1`, with a counted
  fallback to the binary64 cycle). The defaults (symmetric Gauss-Seidel, one thread, binary64)
  are unchanged.
