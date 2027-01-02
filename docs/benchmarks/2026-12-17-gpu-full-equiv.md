# GPU diffusion wave: maximum water surface and full-length runs (2026-12-17)

!!! note "Development record"
    These results come from a development build of December 2026 and do not describe the
    current release. See [Benchmarks](https://rascommander.info/ras/native-unsteady-engine/#unsteady-benchmarks)
    for current figures.

One release binary (`--features release,gpu-amg`, dual-arch `sm_61`+`sm_75` CUDA plugin) of
2026-12-17. GPU runs use `--solver gpu-amg-vram`, its defaults
and one host thread, unless the row says otherwise. Each run uses the verified pre-solve inputs
of the [CPU and GPU solver comparison](2026-12-17-unified-sprint.md). The reference is native HEC-RAS
7.0.2. "Envelope" is the largest per-cell difference of the Summary Output
`Maximum Water Surface`.

## The envelope gap and its fix

The VRAM-resident drivers read the device state back only for output rows: base and hydrograph
rows, adaptive rows and the first modeled step. They also updated the summary water-surface
extremes only at those readbacks. The CPU drivers update them after every step. A cell whose
peak fell between two readbacks therefore reported a lower maximum, at a readback time. In the
earlier GPU results the summary maximum was never above native. It was below native by more
than 0.01 ft in 171 cells (292k-cell plan) and in 412,474 cells (980k-cell plan), and every
GPU maximum time fell on a readback instant.

The engine now folds every accepted step into a per-cell envelope held in VRAM. The envelope
stores the binary32-rounded stage and the binary32 day it was first reached. It costs one kernel
over the cells per step and no readback. The driver merges it into the summary once, at the end
of the run.

| plan (window) | device | wall s | envelope before → after ft | CPU faer 8c envelope ft | cell WSE ft | rel flow | vol % | wet/dry | datasets bitwise with the earlier GPU run |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 292k cells, 6 h | GTX 1660 Ti | 59.3 | 0.137 → 0.000732 | 0.0007 | 0.003052 | 8.4e-5 | 4e-6 | 0 | 173/174 (only `Maximum Water Surface` differs) |
| 980k cells, 3 h | GTX 1660 Ti | 330.7 | 1.80 → 0.0142 | 0.014 | 0.954 | 4.3e-7 | 0.0 | 0 | 134/135 (only `Maximum Water Surface` differs) |

The wall times equal the earlier ones (58.9 s and 330.5 s). The face-velocity summary envelopes
are still sampled at readbacks.

## Full-length GPU runs

| plan | window | device | wall s | VRAM | cell WSE max / L1 / RMS / p99 ft | rel flow | vol % | wet/dry | envelope max / p99 ft |
|---|---|---|---:|---:|---|---:|---:|---:|---|
| 292k cells, rain-on-grid | 36 h, the whole captured plan and native reference (7,679 steps) | Quadro P2200 | 2902.8 | 708 MiB (device) | 6.39 / 8.9e-5 / 0.011 / 0.0 | 1.25e-5 | 6e-6 | 18 of 10.8 M cell-times | 0.760 / 0.0 (67 cells > 0.1) |
| 980k cells | 14 h of 48 h (3,267 steps), the longest window inside a 2.5 h wall cap | GTX 1660 Ti | 6973.2 | 1940 MiB | 0.954 / 7.7e-7 / 5.1e-4 / 0.0 | 1.5e-6 | 6e-6 | 0 | not comparable (native window 48 h); row-max 0.546 |
| 138k cells, 2 same-mesh connections | 88 h (10,561 steps) | Quadro P2200, hybrid `gpu-amg` | 9162.5 | — | 0.038 / 3.7e-7 / 4.3e-5 / 1.9e-6 | 0.0032 | 1.6e-5 | 0 | 0.00029 / 1.9e-6 |
| Chippewa 2D (public), 433 cells | 816 h, whole plan | GTX 1660 Ti / Quadro P2200 | 30.1 / 39.9 | — | 0.0024 (L2 verdict) | 5.9e-8 | 2.8e-9 | 0 | 0.0 (bitwise) |

Notes:

- The 292k-cell 36 h run grades clean through hour 8 and from hour 26 on (per-row maximum
  0.007 ft or less). Between hours 9 and 25 a handful of cells diverge, up to 6.39 ft at hour
  13: 1,363 of 10.9 M cell-times exceed 0.1 ft, and the 99.9th percentile is 0.00037 ft. No
  CPU run of the full 36 h window was made here, so these runs do not show whether the
  divergence is specific to the GPU.
- On the 980k-cell plan a step costs 2.1 s once the domain is wet, against 0.53 s in the first
  3 h. Embedded Krylov iterations per solve have a median of 70, a p95 of 329 and a maximum of
  568, and the solve is 96 % of the run. At that rate the whole 48 h window would need roughly 6.5 h of wall time.
  A first attempt at it was stopped at 14.5 h of simulation after 2 h.
- The VRAM-resident path refuses the 138k-cell plan cleanly
  (`solver.vram_resident_unavailable`: same-mesh connections). The hybrid `gpu-amg` path at
  `FAST_UNSTEADY_GPU_AMG_MAX_ITERS=1000` also refuses it: the solve at t = 0 stalls at a
  relative residual of 2.3e-8 against a tolerance of 2.7e-9. With the cap raised to 5000 it
  runs the whole 88 h and matches the faer 8c grades of the solver comparison: cell WSE 0.038 ft
  (1.55 ft at the outflow stage boundary, as on faer), rel flow 0.0032, envelope 0.0003 ft, worst
  structure dQ/peak 6.3e-6. Six native datasets, all structure variables, are not written.
- C ABI gates on both GPUs: `test_c_abi` (with the `dw_500k` matrix) and `test_dw_vram` all pass,
  including the new per-step envelope test.
