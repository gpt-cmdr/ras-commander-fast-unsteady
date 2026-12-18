# Thread scaling and peak memory: fast-unsteady 0.1.1-exp vs HEC-RAS 7.0.2 (2026-12-04)

This benchmark measures the fast-unsteady 0.1.1-exp release source at `--threads` 1, 2, 4, 6 and 8, with the oneMKL PARDISO (`--solver mkl`, the default)
and faer (`--solver faer`) linear solvers, against HEC-RAS 7.0.2 unsteady computation run through
RAS Commander. It covers the nine qualified parity cases from a 12-section 1D model to the largest
qualified 2D model (5,391 cells), on one quiet 8-core Windows host.

![fast-unsteady 0.1.1-exp thread scaling, speedup over HEC-RAS 7.0.2, parallel efficiency and peak memory](2026-12-04-thread-scaling.png)

## Summary

- **1D: 8–15× faster than HEC-RAS's own unsteady computation time at its default core setting
  (2.1–15× at its best measured core count), 9.7–243× faster than the whole HEC-RAS run.** JunctionHydraulics p04 solves in 0.025 s (HEC-RAS: 0.38 s unsteady, 6.1 s wall),
  Canal p01 (775 cross sections) in 0.40 s (3.8 s / 29.5 s), MixedFlow p02 finite volume in 3.8 s
  (30.2 s / 36.6 s at HEC-RAS's default cores; 7.7 s / 14.1 s at one core).
- **2D with the default oneMKL solver: about the speed of HEC-RAS on these small meshes.** Against
  HEC-RAS at its default core setting, 0.9× (Muncie, coupled) to 3.4× (Chippewa). Against HEC-RAS at
  the best core count measured for each case, 0.62× (BaldEagle p19 SWE-ELM, where HEC-RAS is fastest
  at 4 cores) to 1.24×.
- **2D with faer: 1.9–11.6× faster than HEC-RAS at its default, 1.3–4.3× faster than HEC-RAS at its
  best measured core count**, at faer's validated level (L2 on these plans; not qualified on Chippewa
  SWE-ELM).
- **`--threads` makes SWE-ELM slower at these sizes.** On Chippewa (354 cells) and BaldEagle p19
  (3,439 cells), every thread count above 1 was slower than one thread with both solvers: 1.1–1.9× slower
  already at 2 threads, and parallel efficiency was 6–10% at 8 threads. Results are bitwise identical at
  every thread count, and peak memory does not change.
- **HEC-RAS cores are not free either.** HEC-RAS's default (all 8 cores) was slower than one core on
  Chippewa (54.4 s vs 21.1 s SWE-ELM, 34.7 s vs 12.7 s DW) and MixedFlow (30.2 s vs 7.7 s), and its
  multi-core results differ from its one-core results (up to 0.136 ft WSE on Chippewa SWE-ELM). BaldEagle p19
  SWE-ELM gained most (2.05× at 4 cores); BaldEagle p19 DW and Muncie gained 1.19× and 1.32× at the
  default.
- **Peak memory: fast-unsteady used 3–51% of the HEC-RAS process tree's peak on every case**
  (9 MiB vs 292 MiB on JunctionHydraulics; 226 MiB vs 445 MiB on BaldEagle p18 with oneMKL; faer
  uses less than oneMKL on every 2D case).
- **Correctness held at every configuration:** oneMKL reproduced the one-core HEC-RAS reference
  bitwise (L1) on all nine cases at every thread count; faer kept its qualified level; every
  multi-thread result was bitwise identical to the one-thread result, and every repeat to its
  warm-up.

## Recommended thread count

**Use the default: one thread (`--threads 1`) with `--solver mkl`.** On every measured case and
solver, more threads were slower, so `--threads` stays an opt-in for experiments and should not be
set in production runs. RAS Commander's `compute_plan(engine="rust")` already runs the CLI default.

Choose `--solver faer` for speed only after validating the plan with it: on these plans it is
2.1–3.4× faster than oneMKL at the same thread count, at L2 rather than L1, and it is not qualified on
Chippewa SWE-ELM.

The face loops that `--threads` parallelises are small at 354–3,439 cells: the work per step is
shorter than the cost of distributing it to worker threads, and the linear solve and reductions stay
single-threaded. Larger SWE-ELM meshes may behave differently; they are not yet qualified, and this
benchmark does not measure them.

## Results at one thread

Medians of n = 5. HEC-RAS "default" is All Available (8 cores on this host). Speedup = HEC-RAS
unsteady computation time / fast-unsteady process wall time.

| Case | Engine | Size | HEC-RAS unsteady, 1 core / default (s) | HEC-RAS wall, default (s) | HEC-RAS peak (MiB) | fast-unsteady mkl (s) | fast-unsteady faer (s) | Speedup vs HEC-RAS unsteady, default cores (mkl / faer) | fast-unsteady peak, mkl (MiB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| JunctionHydraulics p04 | 1D FD | 12 XS | 0.44 / 0.38 | 6.08 | 292 | 0.025 | — | 15.0× | 9 |
| Canal p01 | 1D FD | 775 XS | 3.70 / 3.84 | 29.48 | 722 | 0.402 | — | 9.6× | 133 |
| MixedFlow p02 | 1D FV | 153 XS | 7.72 / 30.23 | 36.62 | 295 | 3.767 | — | 8.0× | 26 |
| Chippewa p02 | 2D DW | 354 cells | 12.73 / 34.69 | 38.54 | 271 | 10.300 | 2.995 | 3.4× / 11.6× | 38 |
| Chippewa p02 | 2D SWE-ELM | 354 cells | 21.09 / 54.36 | 58.21 | 273 | 16.663 | 7.933 | 3.3× / 6.9× | 48 |
| BaldEagle p19 | 2D DW | 3,439 cells | 73.94 / 62.05 | 66.49 | 427 | 62.152 | 20.553 | 1.0× / 3.0× | 150 |
| BaldEagle p19 | 2D SWE-ELM | 3,439 cells | 142.41 / 151.27 | 155.67 | 434 | 110.962 | 53.795 | 1.4× / 2.8× | 122 |
| BaldEagle p18 (2 areas) | 2D DW | 4,425 cells | 95.11 / 98.41 | 103.09 | 445 | 81.554 | 27.016 | 1.2× / 3.6× | 226 |
| Muncie p03 active | 1D FD + 2D DW | 5,391 cells + 61 XS | 31.50 / 23.88 | 29.67 | 475 | 27.185 | 12.691 | 0.9× / 1.9× | 190 |

Against HEC-RAS at the best core count measured for each case, and against HEC-RAS wall time (the
whole `compute_plan` call) at its default:

| Case | Engine | HEC-RAS best measured cores | HEC-RAS unsteady at best (s) | Speedup vs that, mkl | Speedup vs that, faer | Speedup vs HEC-RAS wall at default, mkl / faer |
|---|---|---:|---:|---:|---:|---:|
| JunctionHydraulics p04 | 1D FD | default (8) | 0.38 | 15.02× | — | 243.4× |
| Canal p01 | 1D FD | 1 | 3.70 | 9.21× | — | 73.3× |
| MixedFlow p02 | 1D FV | 1 | 7.72 | 2.05× | — | 9.7× |
| Chippewa p02 | 2D DW | 1 | 12.73 | 1.24× | 4.25× | 3.7× / 12.9× |
| Chippewa p02 | 2D SWE-ELM | 4 | 19.98 | 1.20× | 2.52× | 3.5× / 7.3× |
| BaldEagle p19 | 2D DW | default (8) | 62.05 | 1.00× | 3.02× | 1.1× / 3.2× |
| BaldEagle p19 | 2D SWE-ELM | 4 | 69.31 | 0.62× | 1.29× | 1.4× / 2.9× |
| BaldEagle p18 (2 areas) | 2D DW | 1 | 95.11 | 1.17× | 3.52× | 1.3× / 3.8× |
| Muncie p03 active | 1D FD + 2D DW | default (8) | 23.88 | 0.88× | 1.88× | 1.1× / 2.3× |

## SWE-ELM: `--threads` and HEC-RAS cores

Medians of n = 5 (HEC-RAS at 2, 4 and 6 cores: n = 3). The last row of each case is HEC-RAS 7.0.2
unsteady computation time at 1, 2, 4, 6 cores and its default (8).

| Case | Solver | T=1 | T=2 | T=4 | T=6 | T=8 | Best vs T=1 | Efficiency at 4 / 8 | Peak MiB T=1 → T=8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Chippewa p02 | mkl | 16.66 s | 25.51 s | 26.72 s | 27.08 s | 26.97 s | 1.00× | 16% / 8% | 48 → 48 |
| Chippewa p02 | faer | 7.93 s | 15.19 s | 15.98 s | 16.08 s | 16.09 s | 1.00× | 12% / 6% | 37 → 37 |
| Chippewa p02 | HEC-RAS 7.0.2 (unsteady; cores 1, 2, 4, 6, default) | 21.09 s | 27.28 s | 19.98 s | 31.67 s | 54.36 s | 1.06× | | 273 → 273 |
| BaldEagle p19 | mkl | 110.96 s | 126.63 s | 129.47 s | 134.08 s | 140.56 s | 1.00× | 21% / 10% | 122 → 122 |
| BaldEagle p19 | faer | 53.80 s | 66.21 s | 67.10 s | 68.36 s | 79.02 s | 1.00× | 20% / 9% | 81 → 81 |
| BaldEagle p19 | HEC-RAS 7.0.2 (unsteady; cores 1, 2, 4, 6, default) | 142.41 s | 78.56 s | 69.31 s | 88.36 s | 151.27 s | 2.05× | | 321 → 434 |

## Where the time goes

fast-unsteady process wall time split by the solve report's `phases_s` (medians):

| Case | Solver | Threads | Open bundle s | Read s | Engine s | Write s | Process wall s |
|---|---|---:|---:|---:|---:|---:|---:|
| dw-be18 | faer | 1 | 0.003 | 0.007 | 26.681 | 0.278 | 27.016 |
| dw-be18 | mkl | 1 | 0.003 | 0.007 | 81.191 | 0.280 | 81.554 |
| dw-be19 | faer | 1 | 0.002 | 0.005 | 20.396 | 0.102 | 20.553 |
| dw-be19 | mkl | 1 | 0.002 | 0.005 | 61.973 | 0.102 | 62.152 |
| dw-chippewa | faer | 1 | 0.001 | 0.002 | 2.901 | 0.070 | 2.995 |
| dw-chippewa | mkl | 1 | 0.001 | 0.002 | 10.205 | 0.070 | 10.300 |
| dw-mu03active | faer | 1 | 0.003 | 0.007 | 12.555 | 0.067 | 12.691 |
| dw-mu03active | mkl | 1 | 0.003 | 0.005 | 27.031 | 0.066 | 27.185 |
| fd-canal | default | 1 | 0.012 | 0.046 | 0.192 | 0.123 | 0.402 |
| fd-jh04 | default | 1 | 0.001 | 0.002 | 0.005 | 0.004 | 0.025 |
| fv-mixed | mkl | 1 | 0.002 | 0.004 | 3.717 | 0.015 | 3.767 |
| swe-be19 | faer | 1 | 0.002 | 0.005 | 53.609 | 0.122 | 53.795 |
| swe-be19 | faer | 2 | 0.003 | 0.005 | 66.028 | 0.120 | 66.209 |
| swe-be19 | faer | 4 | 0.003 | 0.005 | 66.918 | 0.118 | 67.100 |
| swe-be19 | faer | 6 | 0.002 | 0.006 | 68.186 | 0.119 | 68.364 |
| swe-be19 | faer | 8 | 0.002 | 0.005 | 78.845 | 0.119 | 79.019 |
| swe-be19 | mkl | 1 | 0.003 | 0.005 | 110.774 | 0.120 | 110.962 |
| swe-be19 | mkl | 2 | 0.003 | 0.005 | 126.452 | 0.118 | 126.632 |
| swe-be19 | mkl | 4 | 0.002 | 0.005 | 129.285 | 0.116 | 129.472 |
| swe-be19 | mkl | 6 | 0.002 | 0.005 | 133.891 | 0.119 | 134.084 |
| swe-be19 | mkl | 8 | 0.003 | 0.005 | 140.372 | 0.120 | 140.559 |
| swe-chippewa | faer | 1 | 0.001 | 0.002 | 7.824 | 0.070 | 7.933 |
| swe-chippewa | faer | 2 | 0.001 | 0.002 | 15.090 | 0.070 | 15.186 |
| swe-chippewa | faer | 4 | 0.001 | 0.002 | 15.882 | 0.072 | 15.980 |
| swe-chippewa | faer | 6 | 0.001 | 0.002 | 15.993 | 0.070 | 16.083 |
| swe-chippewa | faer | 8 | 0.001 | 0.002 | 15.981 | 0.072 | 16.086 |
| swe-chippewa | mkl | 1 | 0.001 | 0.002 | 16.561 | 0.071 | 16.663 |
| swe-chippewa | mkl | 2 | 0.001 | 0.002 | 25.402 | 0.070 | 25.510 |
| swe-chippewa | mkl | 4 | 0.001 | 0.002 | 26.621 | 0.071 | 26.724 |
| swe-chippewa | mkl | 6 | 0.001 | 0.002 | 26.966 | 0.071 | 27.078 |
| swe-chippewa | mkl | 8 | 0.001 | 0.002 | 26.873 | 0.070 | 26.975 |

## Scope

**These are small cases.** The largest qualified 2D model is 5,391 cells (Muncie p03, coupled to a
61-section 1D reach); the qualified 2D meshes run from 354 to 5,391 cells. The numbers below describe
those models, not large regional-scale meshes, which are not yet qualified.

**`--threads` acts on SWE-ELM only.** It gives the SWE-ELM face loops N workers. The 1D finite
difference, 1D finite volume, 2D diffusion-wave and coupled routes run one worker whatever `--threads`
says, and they are measured at one thread. oneMKL runs its sequential layer (one thread) in every
configuration.

## Cases

Every case is a qualified parity case: the plan's one-core HEC-RAS 7.0.2 run is the reference, and
the level shown is the qualified level with that solver (see [equivalence](../../equivalence/README.md)).

| Case | Engine | Size | Solvers measured | Qualified level (mkl / faer) |
|---|---|---|---|---|
| JunctionHydraulics p04 | 1D FD | 12 cross sections | default (skyline) | L1 |
| Canal p01 | 1D FD | 775 cross sections | default (skyline) | L1 |
| MixedFlow p02 | 1D FV | 153 cross sections | mkl | L1 / refused |
| Chippewa p02 | 2D diffusion wave | 354 cells | mkl, faer | L1 / L2 |
| Chippewa p02 | 2D SWE-ELM | 354 cells | mkl, faer | L1 / not qualified (0.145 ft) |
| BaldEagle p19, no breach | 2D diffusion wave | 3,439 cells | mkl, faer | L1 / L2 |
| BaldEagle p19, no breach | 2D SWE-ELM | 3,439 cells | mkl, faer | L1 / L2 |
| BaldEagle p18, two areas | 2D diffusion wave | 4,425 cells | mkl, faer | L1 / L2 |
| Muncie p03 active | 1D FD + 2D diffusion wave | 5,391 cells + 61 cross sections | mkl, faer | L1 / L2 |

All models are HEC-RAS example projects or variants derived from them (sediment disabled, breach
disabled, raised inflow), as recorded in the equivalence evidence.

## What each timer measures

- **fast-unsteady:** wall time of the `fast-unsteady solve` process, from launch to exit: open the
  pre-solve bundle, read it, run the engine, write the result HDF. The per-step table splits that time
  with the solve report's `phases_s`.
- **HEC-RAS 7.0.2, wall:** the `RasCmdr.compute_plan` call (RAS Commander), from launch to return:
  Ras.exe start-up, project load, the geometry check, the unsteady computation, post-processing and
  RAS Commander's checks.
- **HEC-RAS 7.0.2, unsteady:** the "Unsteady Flow Computations" time that HEC-RAS records in the plan
  HDF (`Results/Summary/Compute Processes`). The speedups use this figure, the conservative choice:
  it leaves out HEC-RAS start-up, geometry preprocessing and post-processing, while the fast-unsteady
  time includes reading and writing its files.
- **Core counts.** HEC-RAS ran at its default (`num_cores=0`, "All Available", 8 cores on this host)
  and at one core for every case, and at 2, 4 and 6 cores for the two SWE-ELM cases. HEC-RAS 2D
  results depend on the core count; only the one-core runs are parity references.
- **Peak memory.** fast-unsteady: the kernel `PeakWorkingSetSize` of the process, read from its
  handle at exit. HEC-RAS: the peak of the summed working set of the process tree started by the
  call (Ras.exe and its children), sampled every 20 ms. 1 MiB = 2^20 bytes.

## Method

- One quiet-host session. Round 0 is a warm-up (one HEC-RAS default run and one fast-unsteady run per
  solver at one thread for each case) and is discarded. Rounds 1–5 are timed; within each case the
  configuration order rotates by one each round. HEC-RAS at 2, 4 and 6 cores ran in rounds 1–3 (n = 3).
- One process at a time. fast-unsteady ran from the release folder layout with a clean `PATH`
  (the folder and the Windows system folders), `MKL_NUM_THREADS=OMP_NUM_THREADS=RAYON_NUM_THREADS=1`,
  `MKL_DYNAMIC=FALSE`, and `FAST_UNSTEADY_INTEL_LIBM` pointing at the HEC-RAS 7.0.2 `libmmd.dll`
  (the parity configuration).
- HEC-RAS ran through RAS Commander only (`RasCmdr.compute_plan(..., num_cores=N, force_rerun=True)`)
  on a fresh copy of each native project made before the timed rounds.

## Correctness at every configuration

The first timed result of every fast-unsteady configuration (each case, solver and thread count) was
kept and compared with `harness/compare.py` against:
1. the one-core HEC-RAS 7.0.2 reference (the qualification reference);
2. the one-thread result of the same solver (thread invariance);
3. the warm-up result of the same configuration (run-to-run repeatability).

Results (110 comparisons):

| Check | Comparisons | Result |
|---|---:|---|
| fast-unsteady vs the one-core HEC-RAS 7.0.2 reference | 46 | oneMKL: L1 on all 9 cases at every thread count. faer: L2 on Chippewa DW, BaldEagle p19 DW and SWE-ELM, BaldEagle p18 and Muncie (max \|ΔWSE\| ≤ 0.0066 ft); Chippewa SWE-ELM 0.145 ft (faer is not qualified there). Every level equals the qualified level. |
| fast-unsteady at 2, 4, 6, 8 threads vs 1 thread | 16 | all whole-file bitwise (L1) |
| fast-unsteady repeat vs warm-up | 15 | all whole-file bitwise (L1) |
| HEC-RAS 7.0.2 at 1 core vs its reference | 9 | all whole-file bitwise (L1): the timed HEC-RAS runs reproduce the references |
| HEC-RAS 7.0.2 at 2, 4, 6 cores and default vs its one-core reference | 24 | 1D FD bitwise; MixedFlow FV L2 (0.0075 ft); 2D DW L2 (≤ 6.1e-5 ft); BaldEagle p19 SWE-ELM L2 (≤ 0.0065 ft); Chippewa SWE-ELM 0.136 ft (outside L2) at every multi-core setting |

## Complete per-configuration measurements

| Case | Engine | Solver | Threads / cores | n | Median s | Min s | Max s | IQR s | HEC unsteady s | vs HEC unsteady (default / 1 core) | vs T1 | Efficiency | Peak MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dw-be18 | fast-unsteady | faer | 1 | 5 | 27.016 | 26.820 | 27.133 | 0.105 | | 3.64× / 3.52× | 1.00× | 100% | 174 |
| dw-be18 | fast-unsteady | mkl | 1 | 5 | 81.554 | 81.418 | 81.650 | 0.157 | | 1.21× / 1.17× | 1.00× | 100% | 226 |
| dw-be18 | HEC-RAS 7.0.2 | | all (0) | 5 | 103.093 | 102.189 | 113.002 | 0.947 | 98.407 | |  |  | 445 |
| dw-be18 | HEC-RAS 7.0.2 | | 1 | 5 | 99.771 | 99.526 | 100.696 | 0.159 | 95.110 | | 1.00× | 100% | 336 |
| dw-be19 | fast-unsteady | faer | 1 | 5 | 20.553 | 20.508 | 20.611 | 0.036 | | 3.02× / 3.60× | 1.00× | 100% | 96 |
| dw-be19 | fast-unsteady | mkl | 1 | 5 | 62.152 | 61.984 | 63.271 | 0.043 | | 1.00× / 1.19× | 1.00× | 100% | 150 |
| dw-be19 | HEC-RAS 7.0.2 | | all (0) | 5 | 66.488 | 65.557 | 73.195 | 1.034 | 62.047 | |  |  | 427 |
| dw-be19 | HEC-RAS 7.0.2 | | 1 | 5 | 78.495 | 78.368 | 78.620 | 0.126 | 73.937 | | 1.00× | 100% | 318 |
| dw-chippewa | fast-unsteady | faer | 1 | 5 | 2.995 | 2.929 | 3.057 | 0.063 | | 11.58× / 4.25× | 1.00× | 100% | 35 |
| dw-chippewa | fast-unsteady | mkl | 1 | 5 | 10.300 | 10.264 | 10.441 | 0.042 | | 3.37× / 1.24× | 1.00× | 100% | 38 |
| dw-chippewa | HEC-RAS 7.0.2 | | all (0) | 5 | 38.541 | 37.440 | 39.079 | 0.131 | 34.688 | |  |  | 271 |
| dw-chippewa | HEC-RAS 7.0.2 | | 1 | 5 | 16.859 | 16.676 | 17.027 | 0.172 | 12.735 | | 1.00× | 100% | 272 |
| dw-mu03active | fast-unsteady | faer | 1 | 5 | 12.691 | 12.672 | 12.815 | 0.062 | | 1.88× / 2.48× | 1.00× | 100% | 122 |
| dw-mu03active | fast-unsteady | mkl | 1 | 5 | 27.185 | 27.124 | 27.305 | 0.081 | | 0.88× / 1.16× | 1.00× | 100% | 190 |
| dw-mu03active | HEC-RAS 7.0.2 | | all (0) | 5 | 29.672 | 29.270 | 30.941 | 0.686 | 23.875 | |  |  | 475 |
| dw-mu03active | HEC-RAS 7.0.2 | | 1 | 5 | 37.278 | 37.133 | 37.547 | 0.176 | 31.500 | | 1.00× | 100% | 429 |
| fd-canal | fast-unsteady | default | 1 | 5 | 0.402 | 0.401 | 0.423 | 0.001 | | 9.56× / 9.21× | 1.00× | 100% | 133 |
| fd-canal | HEC-RAS 7.0.2 | | all (0) | 5 | 29.476 | 29.281 | 29.524 | 0.088 | 3.843 | |  |  | 722 |
| fd-canal | HEC-RAS 7.0.2 | | 1 | 5 | 29.252 | 29.023 | 29.719 | 0.367 | 3.703 | | 1.00× | 100% | 721 |
| fd-jh04 | fast-unsteady | default | 1 | 5 | 0.025 | 0.025 | 0.046 | 0.021 | | 15.02× / 17.50× | 1.00× | 100% | 9 |
| fd-jh04 | HEC-RAS 7.0.2 | | all (0) | 5 | 6.078 | 5.861 | 6.102 | 0.159 | 0.375 | |  |  | 292 |
| fd-jh04 | HEC-RAS 7.0.2 | | 1 | 5 | 6.053 | 5.966 | 6.126 | 0.062 | 0.437 | | 1.00× | 100% | 292 |
| fv-mixed | fast-unsteady | mkl | 1 | 5 | 3.767 | 3.766 | 3.812 | 0.027 | | 8.03× / 2.05× | 1.00× | 100% | 26 |
| fv-mixed | HEC-RAS 7.0.2 | | all (0) | 5 | 36.619 | 35.581 | 37.107 | 0.329 | 30.234 | |  |  | 295 |
| fv-mixed | HEC-RAS 7.0.2 | | 1 | 5 | 14.092 | 13.976 | 14.244 | 0.175 | 7.719 | | 1.00× | 100% | 295 |
| swe-be19 | fast-unsteady | faer | 1 | 5 | 53.795 | 53.531 | 54.389 | 0.245 | | 2.81× / 2.65× | 1.00× | 100% | 81 |
| swe-be19 | fast-unsteady | faer | 2 | 5 | 66.209 | 66.089 | 66.493 | 0.143 | | 2.28× / 2.15× | 0.81× | 41% | 81 |
| swe-be19 | fast-unsteady | faer | 4 | 5 | 67.100 | 66.926 | 67.922 | 0.308 | | 2.25× / 2.12× | 0.80× | 20% | 81 |
| swe-be19 | fast-unsteady | faer | 6 | 5 | 68.364 | 67.909 | 68.649 | 0.435 | | 2.21× / 2.08× | 0.79× | 13% | 81 |
| swe-be19 | fast-unsteady | faer | 8 | 5 | 79.019 | 78.285 | 79.439 | 0.662 | | 1.91× / 1.80× | 0.68× | 9% | 81 |
| swe-be19 | fast-unsteady | mkl | 1 | 5 | 110.962 | 110.820 | 111.770 | 0.198 | | 1.36× / 1.28× | 1.00× | 100% | 122 |
| swe-be19 | fast-unsteady | mkl | 2 | 5 | 126.632 | 126.445 | 127.243 | 0.122 | | 1.19× / 1.12× | 0.88× | 44% | 122 |
| swe-be19 | fast-unsteady | mkl | 4 | 5 | 129.472 | 128.871 | 129.869 | 0.484 | | 1.17× / 1.10× | 0.86× | 21% | 123 |
| swe-be19 | fast-unsteady | mkl | 6 | 5 | 134.084 | 133.894 | 134.318 | 0.168 | | 1.13× / 1.06× | 0.83× | 14% | 123 |
| swe-be19 | fast-unsteady | mkl | 8 | 5 | 140.559 | 140.069 | 140.623 | 0.114 | | 1.08× / 1.01× | 0.79× | 10% | 122 |
| swe-be19 | HEC-RAS 7.0.2 | | all (0) | 5 | 155.671 | 154.397 | 156.600 | 0.644 | 151.266 | |  |  | 434 |
| swe-be19 | HEC-RAS 7.0.2 | | 1 | 5 | 146.967 | 146.673 | 147.144 | 0.115 | 142.406 | | 1.00× | 100% | 321 |
| swe-be19 | HEC-RAS 7.0.2 | | 2 | 3 | 83.132 | 83.131 | 83.228 | 0.048 | 78.563 | | 1.81× | 91% | 341 |
| swe-be19 | HEC-RAS 7.0.2 | | 4 | 3 | 73.944 | 73.259 | 74.069 | 0.405 | 69.312 | | 2.05× | 51% | 381 |
| swe-be19 | HEC-RAS 7.0.2 | | 6 | 3 | 93.046 | 92.882 | 94.639 | 0.879 | 88.359 | | 1.61× | 27% | 401 |
| swe-chippewa | fast-unsteady | faer | 1 | 5 | 7.933 | 7.868 | 7.941 | 0.047 | | 6.85× / 2.66× | 1.00× | 100% | 37 |
| swe-chippewa | fast-unsteady | faer | 2 | 5 | 15.186 | 15.120 | 15.225 | 0.033 | | 3.58× / 1.39× | 0.52× | 26% | 37 |
| swe-chippewa | fast-unsteady | faer | 4 | 5 | 15.980 | 15.921 | 16.199 | 0.027 | | 3.40× / 1.32× | 0.50× | 12% | 37 |
| swe-chippewa | fast-unsteady | faer | 6 | 5 | 16.083 | 16.024 | 16.473 | 0.176 | | 3.38× / 1.31× | 0.49× | 8% | 37 |
| swe-chippewa | fast-unsteady | faer | 8 | 5 | 16.086 | 16.075 | 16.146 | 0.017 | | 3.38× / 1.31× | 0.49× | 6% | 37 |
| swe-chippewa | fast-unsteady | mkl | 1 | 5 | 16.663 | 16.581 | 16.849 | 0.167 | | 3.26× / 1.27× | 1.00× | 100% | 48 |
| swe-chippewa | fast-unsteady | mkl | 2 | 5 | 25.510 | 25.432 | 25.593 | 0.021 | | 2.13× / 0.83× | 0.65× | 33% | 48 |
| swe-chippewa | fast-unsteady | mkl | 4 | 5 | 26.724 | 26.691 | 26.806 | 0.041 | | 2.03× / 0.79× | 0.62× | 16% | 48 |
| swe-chippewa | fast-unsteady | mkl | 6 | 5 | 27.078 | 26.937 | 27.112 | 0.085 | | 2.01× / 0.78× | 0.62× | 10% | 48 |
| swe-chippewa | fast-unsteady | mkl | 8 | 5 | 26.975 | 26.946 | 27.044 | 0.050 | | 2.02× / 0.78× | 0.62× | 8% | 48 |
| swe-chippewa | HEC-RAS 7.0.2 | | all (0) | 5 | 58.207 | 57.751 | 69.910 | 0.415 | 54.359 | |  |  | 273 |
| swe-chippewa | HEC-RAS 7.0.2 | | 1 | 5 | 24.996 | 24.920 | 33.995 | 0.131 | 21.094 | | 1.00× | 100% | 273 |
| swe-chippewa | HEC-RAS 7.0.2 | | 2 | 3 | 31.244 | 23.566 | 31.941 | 4.188 | 27.281 | | 0.77× | 39% | 272 |
| swe-chippewa | HEC-RAS 7.0.2 | | 4 | 3 | 24.054 | 23.750 | 31.340 | 3.795 | 19.984 | | 1.06× | 26% | 272 |
| swe-chippewa | HEC-RAS 7.0.2 | | 6 | 3 | 35.647 | 35.512 | 41.082 | 2.785 | 31.672 | | 0.67× | 11% | 272 |

## Host, protocol and provenance

- **Host:** a dedicated benchmark workstation (Windows 11 Pro 10.0.26300, Intel Xeon W-1370P @ 3.60 GHz, 8 cores / 8 threads,
  24 GB RAM, dedicated virtio-SCSI benchmark volume, High performance power plan; hypervisor CPU
  governor and energy preference set to `performance` for the window and restored exactly after).
- **Quiet window:** entered as SYSTEM at 2026-12-04T11:38:24Z (`quiet-enter-20261204T113824Z.json`:
  60 background tasks disabled, Windows Search, DiagTrack and Veeam stopped, no failures); exited at
  15:40:41Z (`quiet-exit-20261204T154041Z.json`: 60/60 tasks re-enabled, 3/3 services restarted).
  Timed runs 11:44–15:38Z, one process at a time; Defender real-time protection on with the benchmark
  volume excluded. Pre-run host CPU load (median of each run's pre-launch sample): median 8.4%, 90th percentile 17.6% (0.15 s system-wide samples, including the harness itself).
- **fast-unsteady:** release-layout folder (`fast-unsteady.exe` + oneMKL 2026.1.0 sequential runtime),
  executable SHA-256 `9242bae6a154d4d05217be77ec0ad0c8268c4a9955cfd6861fd5a8eb3357ac57`; faer from
  `faer-fast` 0.24.401.
- **HEC-RAS 7.0.2:** `Ras.exe` SHA-256 `1681d635f2fb681a17b24d26e2237dcd70ed58a88458c5e3bd87d84defe0bac5`,
  `RasUnsteady.exe` SHA-256 `5d9efa539681a5f80830c1c4bdee43c686bb5aa22deb2e783ad2858e7e07c95f` (the
  engine of the parity references), driven by ras-commander 0.125.1 (Python 3.12.15, psutil 7.2.2,
  h5py 3.16.0, numpy 2.5.5).
- **Input pre-solve bundles (SHA-256):**
  - `fd-jh04`: `7ad655e9b99226b59f2c51b3569780a0a9c550ee7b8176387fed12694c6733ef`
  - `fd-canal`: `b1bc35f888838f50da8a3cf53bb5cf61ec5240eb19c4ff13ffa3bff8cc2bebc1`
  - `fv-mixed`: `ebd1ee48e10dac662c0ec32597dba2d05c7c0a277c952bbc004d7d150a05a9e8`
  - `dw-chippewa`: `46c66b31bb38bf877ab2088911fbf725c7831357364a2857049bf13fcba8992d`
  - `dw-mu03active`: `2e8ca21f534cb6394f273f8520dcafe9e763e2b50bba2c972c4700477ee87c8b`
  - `dw-be19`: `10829ea4d3b0f071bc849b6a1d193e46913d8e6657a636de13a7d9dc66e3edd1`
  - `dw-be18`: `7c30795b769395e5b8fdf7086e099536575030a215d9c114610a263a73cda086`
  - `swe-chippewa`: `94862165a92f2eeda767f72018daf1a76c87e0cce6c52d805c0b9509085bed08`
  - `swe-be19`: `f410515a67d6cf072f090cb5e3a5d272886d24cf34d79592a731645fc076b471`
