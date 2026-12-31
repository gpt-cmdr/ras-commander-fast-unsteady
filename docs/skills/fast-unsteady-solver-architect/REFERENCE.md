# Solver selection evidence and checks

The figures below describe specific DW windows and December 2026 rates. Use them to select comparisons. Recheck installed options and rates before estimating a new study.

## Sharing and memory

The shared-hierarchy experiment is separate from the `advise` v2 build. A variable can silently do nothing on another binary. Require an ensemble-capable CLI and matching CUDA plugin exposing `fu_gpu_dw_ensemble_lane`, one visible GPU, concurrent `gpu-amg-vram`, 2–16 lanes and a common mesh. Check for actual shared builds and solves in `[dw-ensemble]` diagnostics. Leave FP32 AMG and stage extrapolation off.

- Pilot homogeneous calibration, Manning’s *n* or curve number (CN) sweeps only if inputs pass geometry compatibility. A parameter change can alter hydraulic tables. Never bypass the geometry check. Run incompatible plans separately.
- For stochastic storm transposition (SST), group similar intensity, wetting onset and timestep histories. Time the slowest members together. Within a shared solve, slow peers delay the others. Keep heterogeneous Atlas 14 ladders and unclustered SST independent.
- For a compatible short DW window, compare the following two trials in isolated environments. Start with the sharing variable unset. The second command uses POSIX process-local assignment.

```sh
fast-unsteady solve-ensemble WINDOW.tmp.hdf --rain-scales 1,1 --out-dir independent --ensemble-mode concurrent --solver gpu-amg-vram --threads 1 --output-profile full
FAST_UNSTEADY_GPU_ENSEMBLE_AGMG=1 fast-unsteady solve-ensemble WINDOW.tmp.hdf --rain-scales 1,1 --out-dir shared --ensemble-mode concurrent --solver gpu-amg-vram --threads 1 --output-profile full
```

Identical rain is a capacity smoke test. Repeat with representative inputs and intended width before drawing conclusions. Unset the switch to restore independent sessions.

| GTX 1660 Ti, 6 GB, full output | Shared versus independent |
|---|---|
| UPGU1 mixed scales, B4 and B8 | 0.59× and 0.62× storms/h |
| GalIs B8 | 1.12×, maximum stage change 0.306 ft |
| DMF_1 B4 and B8 | 3.751 ft at B4. Both B8 runs ran out of memory. Shared local-grid allocation failed at 5,718 MiB sampled usage. |
| Cummins2D peak B4 | Shared fit at 5,454 MiB, independent lost one lane. Stage change 0.000061 ft against available identical-forcing references. |

Across completed pairs, 12–85× lower summed setup and about 20–27% less sampled VRAM in the two complete B8 pairs yielded only 0.59–1.12× end-to-end throughput. No shared Results digest matched independent execution. Treat an 8 GB card and parameter sweeps as untested cases. Reduce width first for memory pressure. Reserve headroom for local grids and later wetting.

## Hardware decision tree

```sh
fast-unsteady advise PLAN.tmp.hdf --probe-steps 80 --probe-window auto --gpu-probe auto --hardware local,e5-32c,rtx6000,a100 > advice.json
```

The command probes the local machine and predicts the other profiles. Check the report for an actual device probe, dry onset, equation model, stiffness, predicted peak RSS and VRAM. A probe writes no hydraulic results. A dry onset needs a wet probe. If unavailable, flag GPU estimates as uncertain and measure directly.

1. For DW, divide full Cholesky `flops_per_cell` by measured GPU `iterations_per_solve` on the same representative window. Use an actual wet solve count. If missing, zero, dominated by skipped dry rows or unrepresentative, skip R and compare feasible candidates. For SWE-ELM use its separate estimates and matched pilots.
2. **R below 200** — pilot Genoa `--solver faer` first. With 32 physical cores use `--cpu-workers 8 --cpu-threads-per-worker 4` for a balanced start. Try 16 workers with 2 threads each for minimum cost if memory permits. Spread workers across chiplets. Count physical cores only.
3. **200 ≤ R < 220** — pilot both CPU and GPU. MIDG02 (201) favored Genoa. Even below the bracket GalIs (169) cost less on RTX 6000.
4. **R ≥ 220** — pilot independent `gpu-amg-vram` on RTX 6000 for minimum cost, A100 for maximum throughput. EastGalvBay (220) and UPGU2 (405) favored RTX B12 for cost and A100 B8 and B16 respectively for speed. Never assume those widths fit another mesh.
5. Reject over-budget layouts. At 128 GB Native ran six Cummins2D storms (1.51M cells). EastGalvBay (1.13M) projects to 151 GiB for 16 Native processes from 9.46 GiB each, while 16 `faer` storms measured 30.4 GiB. The Native 16-way peak was never observed.

At $1.216/h Genoa, $0.69/h RTX 6000 and $1.99/h A100, the bracket describes a trend across nine meshes with incomplete coverage. Reprice using `100 × hourly rate / completed storms per hour`. With post-0.4.0-exp `advise` v2, held-out DW constants gave 17% MAPE on 146 runs and 19% on 21 new cloud runs. Cloud winners were correct 8/10 per objective. Local 6/6 includes one in-fit SWE case. Keep shared overhead separate from bandwidth-scaled work. The fitted A100 multiplier was 1.00.

## Output and accuracy

- `--output-profile envelope-only` stores compact HDF extrema and times in days, without the plan or hydrographs. Roughly 200× smaller is a screening estimate dependent on cadence and duration. Measure bytes locally. Use `full` for time series and downstream exchange. Check required datasets and DSS separately. Full output alone grants no regulatory acceptance.
- `FAST_UNSTEADY_VOLUME_BALANCE=1` reports each area on stderr. A unique file path instead appends step CSV data in ft³. Use separate invocations for attributable lane diagnostics if needed. Check support for each build. Coupled 1D–2D and finite-volume paths lack this report. Missing data cannot mean zero.
- `FAST_UNSTEADY_STRICT_VOLUME=1` enforces post-solve all-cell (wet and dry) convergence checks after pass 0 on CPU DW and `gpu-amg` (still within `volume_tolerance * max(A_i, 0.1 * surface_area)` per cell per step, and keeps the Fenchel outer gate closed). It changes the Native stopping rule. `gpu-amg-vram` refuses it and SWE-ELM ignores it. Use a separate diagnostic run.
- For independent VRAM DW sliver or dry rows trial `FAST_UNSTEADY_GPU_DW_CERT_MODE=schur-collatz`. This addresses linear stage error only. Check for residual-only fallback when no bound exists. Do not assume the experimental shared solver implements this certificate.
- When a study needs evidence that each GPU pressure solve is accurate, or when comparing solver settings against a trusted run, trial `FAST_UNSTEADY_GPU_DW_CERT_MODE=enclosure` (SWE-ELM: `FAST_UNSTEADY_GPU_SWE_CERT_MODE=enclosure`). It checks each returned solution from the matrix, right side and solution alone, with a test copied from a Rattle-proved program. Read `cert_enclosure.not_shown` in the receipt: those solutions were accepted without the check. Measured cost against the default was 15% on Kalamazoo (363 of 5,996 not shown) and 17% on East Galveston Bay (0 of 1,484). It covers the linear solve only, not matrix assembly, the outer iteration or agreement with Native.
- The active BaldEagle p03 breach was studied with `gpu-amg` on a revision that allowed 100 iterations, and one solve required 107. The default is now 1,000, and the resident route takes same-mesh breaches, gates and weirs (`docs/gpu-dw-vram.md`). Regional model A failed at 1,000 and ran at 5,000 on the resident GPU path. Check convergence independently since Native itself exceeded tolerance on 81/120 steps. Raise the cap only with evidence of progress. Preserve tolerances and stop on stagnation.

## Acceptance checks

Compute throughput as `3600 × completed storms / elapsed seconds` and speedup as candidate throughput divided by baseline throughput for identical work. Never quote speedup against an incomplete batch. If the target width fails independently, grade each candidate lane against a successful smaller independent run with the same forcing. Report a capacity result separately and compare sustained throughput against a feasible baseline.

Compare all saved water levels at matched times and locations. Report raw max |ΔWSE|, physical-cell p99.99, count above 0.01 ft / total, percent within 0.01 ft and any changed wet/dry status. Check cumulative, absolute-summed and worst-step balance by area, with units and denominator. Retain all strict gates. For bitwise requirements compare the required digests. For Native parity use the comparison harness and record level, plan, version, core count and both times. Candidate versus independent comparisons alone cannot establish Native parity.

Recommend a change only when the chosen objective improves beyond timing noise, memory fits and every specified accuracy and output check passes. Repeat close timings. If limits are missing, present the observations without declaring a pass. Keep the independent baseline when evidence is ambiguous.
