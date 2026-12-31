### Uniform benchmark primitives across all solver routes

- Added uniform additive benchmark fields to every `fast-unsteady solve` JSON report across all
  routes (1D FD, 1D FV, 2D DW, 2D SWE-ELM / SWE-LIA, coupled 1D/2D, placeholder, and Mode 2)
  without changing existing `0.7.0`/`0.7.1` report fields: `timings` (`read_s`, `setup_s`,
  `solve_s`, `write_s`, independently measured end-to-end `total_s`; unmeasured phases are `null`,
  never `0.0`), `memory` (`peak_rss_bytes` via cross-platform OS/procfs APIs, `peak_device_bytes`
  for CUDA runs or `null` on CPU), `threads`, `device`, and `truncated_hours`.
- Extended stderr-only progress reporting (`--progress` emitting `fast-unsteady-progress/v1` JSON
  lines and `FAST_UNSTEADY_PROGRESS=1` emitting `[progress]` heartbeats) to all routes, and
  advertised `progress_routes` and `benchmark_primitives` in `fast-unsteady describe` for GUI
  feature detection.
- Added the supported `--stop-after-hours <HOURS>` CLI flag across all routes with strict
  validation (exit 2 on `<= 0`, `NaN`, or `Inf`), fail-closed refusal when the requested duration
  exceeds the plan simulation window (exit 3, `run.stop_after_hours_exceeds_window`), clean early
  termination writing a valid HDF marked `unqualified` (`run.truncated_window`), and backwards-compatible
  `FAST_UNSTEADY_STOP_AFTER_HOURS` fallback (CLI flag takes precedence).
