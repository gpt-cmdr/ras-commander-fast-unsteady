# Uniform Benchmark Primitives

`fast-unsteady` exposes uniform benchmarking, timing, memory, progress, and window-truncation
primitives across every solver route (**1D finite difference**, **1D finite volume**, **2D
diffusion wave**, **2D SWE-ELM / SWE-LIA**, and **coupled 1D/2D**), while preserving every
existing `fast-unsteady-solve/v1` receipt field for backwards compatibility.

## Additive `solve` JSON report fields

Every `fast-unsteady solve` JSON receipt adds five top-level fields alongside the existing
`timing`, `phases_s`, `total_s`, `engine_report`, and `provenance` fields:

| Field | Type | Semantics |
|---|---|---|
| `timings` | `{ read_s, setup_s, solve_s, write_s, total_s }` | Per-phase wall times in seconds (`Option<f64>` for the four sub-phases; `f64` for `total_s`). Any phase that cannot be measured for a run (for example `setup_s` and `solve_s` on `--placeholder`, or `write_s` on pack-only collection) is `null` — never `0.0`. `total_s` is measured independently end-to-end rather than summed from the sub-phases. |
| `memory` | `{ peak_rss_bytes, peak_device_bytes }` | Process peak resident memory in bytes (`Option<u64>`, from Win32 `K32GetProcessMemoryInfo` `PeakWorkingSetSize` on Windows, `/proc/self/status` `VmHWM` with `getrusage` fallback on Linux, and `getrusage` `ru_maxrss` on macOS/BSD) and peak GPU allocation in bytes (`Option<u64>`, `null` on CPU solvers or when no GPU solve ran). |
| `threads` | `Option<usize>` | Actual CPU solver thread count used for the run (`null` when no CPU solver stepped, e.g. `--placeholder` or VRAM-resident GPU stepping). |
| `device` | `Option<String>` | GPU device name when running on a CUDA device, or `null` on CPU. |
| `truncated_hours` | `Option<f64>` | Requested truncation window in hours when `--stop-after-hours` or `FAST_UNSTEADY_STOP_AFTER_HOURS` was active, or `null` for a full-window solve. |

Example (synthetic 2-hour 2D solve truncated at 0.5 h on CPU):

```json
{
  "timings": {
    "read_s": 0.012,
    "setup_s": 0.008,
    "solve_s": 0.041,
    "write_s": 0.019,
    "total_s": 0.084
  },
  "memory": {
    "peak_rss_bytes": 48234496,
    "peak_device_bytes": null
  },
  "threads": 1,
  "device": null,
  "truncated_hours": 0.5
}
```

## Uniform stderr progress lines (`--progress` and `FAST_UNSTEADY_PROGRESS=1`)

All routes emit progress on **stderr only**, keeping **stdout** strictly reserved for the single
final JSON receipt:

- `fast-unsteady solve ... --progress` emits newline-delimited JSON records on stderr using the
  `fast-unsteady-progress/v1` schema at loop start (`done: false`), about once per second while
  stepping, and at loop completion (`done: true`):

  ```json
  {"schema":"fast-unsteady-progress/v1","sim_hours":0.5,"total_hours":2,"steps":60,"step_seconds":30,"wall_seconds":0.041,"done":true}
  ```

- `FAST_UNSTEADY_PROGRESS=1` emits human-readable `[progress]` heartbeat lines on stderr at loop
  start, about once per minute, and on completion. Invalid values (anything other than `0`, `1`,
  or empty) exit 2.

- `--progress` is accepted by `solve` only; multi-solve batch commands exit 2 if passed
  `--progress`.

### Feature detection via `describe`

Callers such as desktop GUIs can detect uniform progress and benchmark primitive support without
checking binary versions by reading `fast-unsteady describe`:

```json
{
  "progress_schema": "fast-unsteady-progress/v1",
  "progress_routes": [
    "fd1d",
    "fv1d",
    "fv1d_crossings",
    "2d_diffusion_wave",
    "2d_swe_elm",
    "2d_swe_lia",
    "1d_2d_coupled_diffusion_wave",
    "1d_2d_coupled_swe_elm",
    "fv1d_2d_coupled_diffusion_wave",
    "1d_2d_direct_diffusion_wave"
  ],
  "benchmark_primitives": {
    "progress_schema": "fast-unsteady-progress/v1",
    "progress_all_routes": true,
    "stop_after_hours_flag": "--stop-after-hours",
    "stop_after_hours_all_routes": true,
    "solve_timings": true,
    "solve_memory": true
  }
}
```

## Early stopping (`--stop-after-hours <HOURS>`)

`fast-unsteady solve <PLAN_HDF> --out <RESULT_HDF> --stop-after-hours <HOURS>` caps any route
(1D FD, 1D FV, 2D DW, 2D SWE-ELM / SWE-LIA, coupled 1D/2D) to stop cleanly at the first
computation time step reaching or exceeding `t0 + HOURS * 3600` (or the first whole second
reaching or exceeding `t0 + HOURS * 3600` under Courant stepping):

- **Validation (exit 2):** `<HOURS>` must be finite and strictly positive (`> 0.0`). Values `<= 0`,
  `NaN`, `inf`, `-inf`, or non-numeric strings fail with exit code 2 before opening the bundle.
- **Fail-closed window check (exit 3):** If the plan's simulation duration is shorter than
  `<HOURS>`, `solve` refuses fail-closed with exit code 3, key
  `run.stop_after_hours_exceeds_window`, `output_written: false`, and writes no output file.
- **Output & qualification:** A truncated solve writes a valid results HDF containing only the
  output steps within the truncated window, sets `truncated_hours` (and
  `engine_report.truncated_hours`) in the JSON receipt, records `run.truncated_window` in
  `unqualified_features_used`, and marks the run `accuracy_tier: "unqualified"`.
- **Environment fallback:** `FAST_UNSTEADY_STOP_AFTER_HOURS` continues to work as a
  backwards-compatible fallback when `--stop-after-hours` is omitted. When both are supplied,
  `--stop-after-hours` takes precedence; invalid environment values exit 2.
