### Phased, never-silent progress reporting (`--progress`)

- Added a backwards-compatible `"phase"` field (`"read"`, `"setup"`, `"solve"`, `"write"`) to every
  `fast-unsteady-progress/v1` JSON line emitted by `fast-unsteady solve --progress` across all
  routes (1D FD, 1D FV, 2D DW, 2D SWE-ELM / SWE-LIA, and coupled 1D/2D) and all five solvers
  (`mkl`, `faer`, `amg`, `gpu-amg`, `gpu-amg-vram`), emitting immediately at every phase
  transition and guaranteeing a 1 Hz stderr heartbeat in every phase (including large bundle/mesh
  reads, solver and CUDA/VRAM initialization, warm-up, long individual time steps, and HDF5 writes)
  with zero thread spawn or overhead when `--progress` is off and bit-for-bit identical output HDF5
  files.
- Marked warm-up under `"phase": "setup"` with additive `"warmup": true` while holding plan
  stepping fields (`steps`, `sim_hours`, `step_seconds`) at `0` so progress bars never jump
  backward when `"solve"` starts.
- Added lock-free chunk/dataset write tracking in `fast-unsteady-h5` to emit exact additive
  `"write_fraction"` (`0.0..=1.0`) during `"phase": "write"` once work units are known (omitted
  outside `"write"` or when unavailable), finishing the stream with `"done": true` once output
  writing completes and tearing down cleanly without `"done": true` on refused or failed runs.
- Advertised `"progress_phases": ["read", "setup", "solve", "write"]` and
  `"progress_heartbeat": true` in `fast-unsteady describe` (both top-level and under
  `benchmark_primitives`) for GUI feature detection without version checks.
