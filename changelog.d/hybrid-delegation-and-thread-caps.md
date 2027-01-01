### Hybrid GPU CPU-delegation telemetry and pre-run route thread limits

- Added backwards-compatible `execution_backend` (`"cpu"`, `"cpu_delegated"`, `"hybrid"`, `"gpu"`,
  or `null` for `--placeholder`), `device_note`, and `gpu_delegation` (`reason`, `gpu_solves`,
  `cpu_delegated_solves`, `min_n`, `max_delegated_n`) top-level fields to `fast-unsteady-solve/v1`
  JSON receipts (and mirrored `execution_backend`, `delegated_to_cpu_reason`, `max_delegated_n`,
  and `device_note` inside `engine_report.gpu_amg`), while keeping `"device": null` when no GPU
  solve ran. Callers can now distinguish hybrid `gpu-amg` runs whose active systems all fell below
  `min_n` (4,096 by default) from CPU-only solvers and GPU-executed runs.
- Tracked `max_delegated_n` in `fast-unsteady-gpu-dw-cuda` `GpuAmgStats` for delegated CPU AMG
  solves.
- Added additive `route`, `threading` (`"single"`, `"multi"`, `"device"`, or `null` when refused),
  and `max_threads` (`1`, `4` for standalone 2D diffusion wave below 10,000 physical cells, or
  `null`) fields to every solver row in `fast-unsteady capabilities --all-solvers`
  (`fast-unsteady-solver-matrix/v1`) and to supported single-solver `capabilities` reports, so UIs
  know beforehand when a plan's route (1D FD, 1D FV, or coupled 1D+2D diffusion wave) ignores
  `--threads N > 1`.
- Aligned `solve` receipt `threads` reporting for 1D FD, 1D FV, and coupled/small-mesh `faer` runs
  with the actual thread count executed and advertised by `capabilities`.
- Advertised `route_threading`, `hybrid_gpu_min_n_default`, and the new `benchmark_primitives`
  capability flags (`solve_execution_backend`, `solve_device_note`, `solve_gpu_delegation`,
  `solver_matrix_threading`) in `fast-unsteady describe`.
