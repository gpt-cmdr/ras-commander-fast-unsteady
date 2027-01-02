# Fast-Unsteady Documentation

<p align="center"><img src="images/logo/ras-commander-fast-unsteady_logo.svg" alt="RAS Commander Fast-Unsteady: Experimental Rust Unsteady-Flow Engine (Opt-In)" width="450"></p>

!!! warning "Experimental · Opt-In Only · Not for Regulatory Use"
    `ras-commander-fast-unsteady` (`fast-unsteady`) is an **experimental,
    opt-in** Rust unsteady-flow solver engine for HEC-RAS plans. Native HEC-RAS (`engine="native"`)
    remains the default solver in [RAS Commander](https://rascommander.info/ras/native-unsteady-engine/).
    This engine is independent of HEC/USACE and is **not for regulatory use** (FEMA flood studies,
    permitting, certification, or any submittal requiring HEC-RAS must use official HEC-RAS).
    Run the built-in comparison harness (`RasValidate.compare_engines()` or `harness/compare.py`)
    to grade your own model against native HEC-RAS (**L1**, **L2**, **L3**, or **other**) so you
    can decide whether the outputs are useful for your **research and non-regulatory** work.

Developer and qualification documentation for `ras-commander-fast-unsteady`
(**Stage 3** of the experimental Rust compute pipeline): it reads a HEC-RAS pre-solve bundle
(`.pNN.tmp.hdf` + `.bNN` + `.xGG`) and writes a `Results/Unsteady` tree in the HEC-RAS plan HDF
layout so RAS Commander's `Hdf*` readers open its output like a native run. Unsupported features
are **refused before any output is written** (exit code 3).

For user-facing Python integration (`RasCmdr.compute_plan(engine="rust")` and
`RasValidate.compare_engines()`), see the
[RAS Commander Unsteady Engine guide](https://rascommander.info/ras/native-unsteady-engine/)
and [Compare a plan with the Rust unsteady engine](https://rascommander.info/ras/user-guide/plan-execution/#compare-a-plan-with-the-rust-unsteady-engine).

## Research Paper & Linear Scaling Architecture

The GPU solver architecture and scaling behavior are detailed in the FloodProofs working preprint:

> **[Semi-Implicit 2D Subgrid Diffusion-Wave Hydrodynamics on GPUs: Unscaled Aggregation AMG, Two-Tier Casulli Matrix Reuse, and Formally Checked Exact-Arithmetic Model Properties](https://floodproofs.com/papers/gpu-semi-implicit-2d-diffusion-wave)**
> — William M. Katzenmeyer, P.E., C.F.M. (CLB Engineering Corporation, 2026-12-12, working preprint; not journal peer-reviewed and not for regulatory use).

- **Linear O(N) scaling like explicit GPU methods:** Explicit finite-volume GPU solvers scale
  linearly with mesh size but are restricted by global explicit CFL timesteps and solve a
  different discrete formulation from HEC-RAS. Traditional semi-implicit Casulli subgrid solvers
  avoid the CFL step limit but rely on sparse direct factorization (Cholesky/PARDISO), whose
  fill-in and solve cost grow superlinearly on 200k–1M+ cell meshes.
- **Computational continuity with HEC-RAS 6.x/7.x implicit solvers:** `fast-unsteady` combines
  **unscaled double-pairwise aggregation algebraic multigrid (AMG)**, **two-tier Casulli matrix
  reuse**, and **VRAM-resident 2D diffusion-wave kernels** to eliminate repeated sparse direct
  refactorization. Work scales **linearly with mesh size like explicit GPU methods** while
  **maintaining computational continuity with the semi-implicit solver solutions from the
  HEC-RAS 6.x/7.x solver series** (targeting L2 stage parity ≤ 0.01 ft on qualifying
  2D diffusion-wave plans, with exact-arithmetic mathematical model properties formally checked
  by 207 Lean 4 theorems).

## Earlier benchmarks (0.3.0-exp)

For current figures see the [RAS Commander benchmarks](https://rascommander.info/ras/native-unsteady-engine/#unsteady-benchmarks).
The tables below are for the **`0.3.0-exp`** release (2026-12-21), and [the changelog](https://github.com/gpt-cmdr/ras-commander-fast-unsteady/blob/main/CHANGELOG.md)
records the changes since. `0.3.0-exp` improves both the CPU direct solver (better
nested-dissection ordering in `faer`, path refactorization, and thread-invariant parallel
non-solver loops) and the opt-in VRAM-resident GPU engines, and adds experimental opt-in
VRAM-resident GPU SWE-ELM/SWE-LIA plus batched multi-GPU ensembles (`solve-ensemble`).

### Large 2D diffusion-wave meshes (0.3.0-exp vs. 0.2.0-exp vs. HEC-RAS 7.0.2)

Anonymous benchmark watersheds, same plans, windows, and hardware as `0.2.0-exp`, graded against
one-core HEC-RAS 7.0.2 of the same window (one or two runs per entry):

| Plan | Configuration | 0.3.0-exp wall | × HEC-RAS 1c / 8c | 0.2.0-exp wall | Native HEC-RAS 1c / 8c | WSE envelope vs. HEC-RAS |
|---|---|---:|---:|---:|---:|---:|
| 980k cells, 3 h (628 steps) | `--solver faer --threads 8` (CPU) | **372.8 s** | **11.9× / 2.83×** | 646.6 s | 4,422.4 s / 1,056.1 s | 0.014 ft (not L2) |
| 980k cells, 3 h (628 steps) | `--solver gpu-amg-vram`, GTX 1660 Ti (opt-in) | **185.3 s** | **23.9× / 5.70×** | 195.9 s | 4,422.4 s / 1,056.1 s | 0.015 ft env / 0.590 ft max series (0.029 ft vs. CPU; not L2) |
| 292k cells, 6 h (480 steps) | `--solver faer --threads 8` (CPU) | **45.8 s** | **5.41× / 1.88×** | 71.4 s | 248.0 s / 86.0 s | 0.0007 ft |
| 292k cells, 6 h (480 steps) | `--solver gpu-amg-vram`, GTX 1660 Ti (opt-in) | **34.8 s** | **7.13× / 2.47×** | 40.4 s | 248.0 s / 86.0 s | 0.0006 ft env / 0.0012 ft max series |

These two rows compare **different anonymous watersheds and simulation windows** (292k cells / 480
steps vs. 980k cells / 628 steps), so they report measured end-to-end speedups rather than a
controlled single-watershed mesh-refinement sweep. On the 292k-cell plan, `gpu-amg-vram` reaches
**7.13×** 1-core / **2.47×** 8-core HEC-RAS within `0.0012 ft` max WSE (`0.0006 ft` envelope); on
the 980k-cell plan it reaches **23.9×** 1-core / **5.70×** 8-core HEC-RAS with a `0.015 ft` WSE
envelope (`0.029 ft` envelope vs. CPU `faer` 8c, and `0.590 ft` largest instantaneous WSE delta
at isolated cycling cells — **not at L2 parity**; see [GPU DW VRAM](gpu-dw-vram.md)). For the
architectural scaling analysis and per-phase solver breakdowns, see the
[FloodProofs preprint](https://floodproofs.com/papers/gpu-semi-implicit-2d-diffusion-wave) and
[GPU early stop](benchmarks/2026-12-17-gpu-wave5.md).

### VRAM-resident GPU SWE-ELM / SWE-LIA (0.3.0-exp, opt-in)

Single-area 2D SWE-ELM and SWE-LIA plans via
`--solver gpu-amg-vram --allow-unqualified-feature solver.gpu_swe` (median of 3 runs on one node:
8-core i9-11900K `--solver mkl --threads 8` vs. GTX 1660 Ti; see [GPU SWE-ELM/SWE-LIA](gpu-swe-vram.md)):

| Plan | Cells | 8-core CPU (s) | GPU (s) | GPU speedup | Parity note |
|---|---:|---:|---:|---:|---|
| OB-Ref SWE-ELM with rain, first 0.5 h (released build) | 252,000 | 122.30 | **20.86** | **5.86×** | Not compared with HEC-RAS; 0.0022 ft max WSE envelope vs. 8-core CPU |
| BaldEagle p19, breach disabled, 72 h | 4,026 | 81.70 | **75.97** | **1.08×** | **L2** vs. HEC-RAS 7.0.2 (0.0066 ft max WSE, 0 wet/dry) |
| Chippewa SWE-LIA / SWE-ELM (fixed 20 s / Courant) | 433 | 0.41 / 0.62 | 1.22 / 1.68 | 0.34× / 0.37× | **L2** vs. HEC-RAS 7.0.2 (433-cell Chippewa plans stay faster on CPU) |

### Concurrent & multi-GPU storm ensembles (`solve-ensemble`, 0.3.0-exp)

One shared host plan copy and reference-counted shared static GPU arrays. On one card
(GTX 1660 Ti 6 GB, 8 host CPUs; see [GPU DW VRAM](gpu-dw-vram.md)), every concurrent storm is
**bitwise identical** to running that storm alone. Spreading storms across several cards
(`--gpu-devices auto`) is implemented and unit-tested with simulated devices, but has not yet been
tested or timed on real multi-card hardware:

| Mesh, window | Concurrent storms | Throughput (storms/h) | Device VRAM | Host RSS (shared plan) | Parity vs. solo run |
|---|---:|---:|---:|---:|---|
| 292k cells, 6 h | 1 (34.8 s) | 103.5 | 988 MiB | 2,318 MiB | Bitwise identical |
| 292k cells, 6 h | 4 (92.3 s) | **156.1** | 2,050 MiB | 3,147 MiB | 4/4 bitwise identical |
| 292k cells, 6 h | 8 | 150.6 | 3,358 MiB | 4,580 MiB | 8/8 bitwise identical |
| 980k cells, 3 h | 1 (185.3 s) | 19.4 | 2,018 MiB | 4,215 MiB | Bitwise identical |
| 980k cells, 3 h | 4 | **21.5** | 4,874 MiB | 7,254 MiB | 4/4 bitwise identical |

*Large regional plans and opt-in GPU runs are benchmarks, not qualified parity rows. Always grade
your own model with the exact solver configuration you plan to use: `RasValidate.compare_engines()`
grades the oneMKL solver, while `--solver faer` (the default on the diffusion wave) and GPU (`--solver gpu-amg`,
`--solver gpu-amg-vram`) runs should be graded by running `fast-unsteady solve` with those flags
and comparing the output HDF directly against one-core native HEC-RAS with
`harness/compare.py --baseline <native.p##.hdf> --candidate <rust.p##.hdf> --out-dir <dir>`.*

## Native vs. Fast-Unsteady Comparison Harness (L1, L2, L3, or Other)

`fast-unsteady` ships with `harness/compare.py`, wrapped by RAS Commander's
`RasValidate.compare_engines()`, which executes native HEC-RAS and `fast-unsteady` on independent
copies of your project and grades the comparison on a transparent parity ladder:

| Grade | Criterion |
|---|---|
| **L1** (exact) | Every compared result dataset is byte-for-byte identical (matching shape and dtype) and every non-volatile `Results/Unsteady/Summary` attribute matches one-core native HEC-RAS. |
| **L2** (engineering) | Max absolute water-surface difference `<= 0.01 ft`, flow series within `flow_rel_tol` (default `0.001`) of peak native flow, volume-accounting error within tolerance, and wet/dry agreement (with the [argmin-threshold rule](argmin-threshold-rule.md) for 2D `Min`/`Max Water Surface` tie cells). |
| **L2-settled** | `harness/compare.py` only, for a 2D plan that misses L2 only on water levels, wet/dry extent or flows at cells that don't settle: HEC-RAS converged on every step, and every cell that settles in HEC-RAS is within `0.01 ft`. Cells that don't settle, and flows at their faces, are listed, not graded, and an unconverged HEC-RAS run is `not graded` ([settled-cell parity](settled-parity.md)). |
| **L3** (statistical) | Opt-in (`check_l3=True`): compares dataset error distributions against a same-core native repeat noise floor when L1 and L2 do not pass. |
| **Other** (`not_at_parity` / `refused`) | Either differences exceed L1/L2/L3 bounds (detailed per dataset in `report.md` and `report.json`) or the scope guard refused an unsupported feature with a named key before writing output. |

## Parity and Scope Reference

| Page | Covers |
|---|---|
| [Solver coverage](solver-coverage.md) | Which solver runs each plan type, the opt-in keys and what was measured. |
| [Known Gaps](known-gaps.md) | Refused features, scope-guard keys, solver/platform limits, and open work. |
| [HEC-RAS 2025 Explicit Scheme](ras2025-explicit.md) | Opt-in `--physics ras2025-explicit`: the scheme, what it refuses, and how close it comes to HEC-RAS 2025. |
| [Shared warm-up](warmup-fork.md) | `solve-ensemble --warmup-fork`: when storms share an SWE-ELM warm-up, and what the receipt records. |
| [Compare Solvers](all-solvers.md) | `capabilities --all-solvers` checks the five solver choices and recommends one available on this host. |
| [Early Check](early-check.md) | `early-check`: what no solver runs of a 2D plan, found before HEC-RAS spends hours preparing it. |
| [Omitted Outputs](omitted-outputs.md) | Exit code 4 behavior and `<RESULT_HDF>.omitted_outputs.json` contract. |
| [Project DSS File](dss-output.md) | The HEC-DSS 7 file of a plan with `Write DSS File = T`: records, rules, and what is not written. |
| [Results Schema](results-schema.md) | Output datasets and attributes written under `Results/Unsteady`. |
| [Rulesets (HEC-RAS 7.0 & 6.6)](rulesets.md) | HEC-RAS 7.0.2 vs. 6.6 ruleset selection and oneMKL runtime requirements. |
| [Argmin-Threshold L2 Rule](argmin-threshold-rule.md) | Membership-based L2 grading for 2D `Min`/`Max Water Surface` dry-threshold tie cells. |
| [Settled-Cell Parity](settled-parity.md) | Grading 2D plans on the cells that settle in a converged HEC-RAS run. |
| [Steps That Do Not Converge](converged-steps.md) | What the engine does with a 2D step HEC-RAS accepts over its tolerance, and `--follow-ras-exactly`. |
| [Intel libm Parity](libm.md) | Optional `libmmd.dll` transcendental parity mode. |
| [Volume Balance](volume-balance.md) | Opt-in step-by-step water balance of every 2D cell, and the strict volume test. |
| [Native Defects](native-defects.md) | Documented native HEC-RAS behaviors observed during comparison. |
| [SI Units Plans](si-units.md) | How HEC-RAS computes an SI plan, how the engine solves one, its scope and its accuracy. |
| [Linux Qualification](linux-qualification.md) | The 2D diffusion-wave rows graded against the HEC-RAS 7.0.2 Linux solver, what reports L2 on Linux and what does not. |

## Hydraulic Routes, Features, and Benchmarks

- **Routes & Features:** [1D Pool Networks](1d-pool-network.md) ·
  [Same-Mesh Connections](same-mesh-connections.md) ·
  [2D Coupled Multiple Areas](2d-coupled-multiple-areas.md) ·
  [2D Rain & Adaptive Timestep](2d-rain-adaptive.md) ·
  [2D Infiltration](2d-infiltration.md) ·
  [2D Prior Water Surface](2d-prior-ws.md) ·
  [2D Lateral Culverts](2d-lateral-culverts.md) ·
  [2D Lateral Gates](2d-lateral-gates.md) ·
  [2D Bridges](2d-bridges.md) ·
  [2D Breach](2d-breach.md) ·
  [Breach Admission](breach-admission.md) ·
  [Calibration Regions](calibration-regions.md) ·
  [Restart File Writer](restart-write.md) ·
  [Linked Watersheds (`solve-dag`)](linked-watersheds-dag.md) ·
  [Choosing Hardware, Solver and Packing (`advise`)](advise.md) ·
  [GPU VRAM-Resident DW Solver](gpu-dw-vram.md) ·
  [GPU VRAM-Resident SWE Solver (opt-in)](gpu-swe-vram.md) ·
  [Jacobi-PCG for the CPU SWE Systems (opt-in)](cpu-swe-jacobi.md) ·
  [GPU Output Transfers](gpu-output-transfers.md)
- **Development benchmarks:** [Uniform Benchmark Primitives](benchmark-primitives.md) ·
  [Thread Scaling (2026-12-04)](benchmarks/2026-12-04-thread-scaling.md) ·
  [CPU and GPU Solver Comparison (2026-12-17)](benchmarks/2026-12-17-unified-sprint.md) ·
  [GPU Full-Length Runs (2026-12-17)](benchmarks/2026-12-17-gpu-full-equiv.md) ·
  [GPU Early Stop (2026-12-17)](benchmarks/2026-12-17-gpu-wave5.md) ·
  [GPU Solver Settings (2026-12-16)](benchmarks/2026-12-16-gpu-wave3.md) ·
  [GPU Storm Ensembles (2026-12-18)](benchmarks/2026-12-18-gpu-kron-graph-ensemble.md)

## Related Experimental Pipeline Engines

- **Stage 1 — Geometry Preprocessor:** [Fast-Preprocess Docs](https://rascommander.info/fastpreprocess/) (`ras-commander-fast-preprocess`)
- **Stage 2 — Plan Pre-Compute:** [Fast-Precompute Docs](https://rascommander.info/fastprecompute/) (`ras-commander-fast-precompute`)
- **RAS Commander Native Rust Engines Overview:** [rascommander.info/ras/native-engine/](https://rascommander.info/ras/native-engine/)
