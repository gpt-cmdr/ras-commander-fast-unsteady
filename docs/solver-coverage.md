# Solver coverage

Choose a column by the Desktop label or pass the name in parentheses to `--solver`.
For a specific bundle, run `capabilities` with the same solver and keys as `solve`.
For example, to test standalone SWE-ELM with CPU multigrid, run

```text
fast-unsteady capabilities Channel.p01.tmp.hdf --solver amg --allow-unqualified-feature solver.amg_swe_elm
fast-unsteady solve Channel.p01.tmp.hdf --out Channel-results.hdf --solver amg --allow-unqualified-feature solver.amg_swe_elm
```

## Plan kind × solver

Each cell gives **admission** first, then the **accuracy basis** or the reason for refusal.
The tables assume US Customary units, an otherwise admissible plan and a build containing the
selected backend. Check `fast-unsteady describe` for installed solvers and plugin availability.

- **Supported** means the named solver needs no extra solver key for that form.
  **Opt-in** means pass `--allow-unqualified-feature` once per listed key. A **+** requires both.
  **Not supported** means a key cannot enable that combination.
- **7.0.2** and **6.6** identify existing comparisons with native HEC-RAS on specific fixtures.
  L1 is bitwise agreement and L2 requires the full tolerance checks. **Mixed** means some
  comparisons missed L2. **Unqualified** means there is no applicable grade or a feature
  caps the run. Every AMG variant remains experimental and unqualified, including measured cases.
- `--qualified-only` requires explicit keys even for forms that normally run with a warning.
  The tables name those keys and mark automatic cases **warning**. Extra structures, boundaries,
  output requests and corrections can impose further limits. Read `unqualified_features_used`
  and `engine_report.accuracy_tier` in the solve receipt for the actual result.

### Standalone plans

| Plan kind and rules | Pure Rust (faer) | Intel MKL (mkl) | Multigrid (amg) | GPU-assisted (gpu-amg) | Full GPU (gpu-amg-vram) |
|---|---|---|---|---|---|
| 1D finite difference, 7.0 | Supported · 7.0.2 L2 | Supported · 7.0.2 L1 | Not supported · no 2D system | Not supported · no 2D system | Not supported · no mesh |
| 1D finite difference, 6.6 | Supported · 6.6 mixed | Supported · 6.6 measured | Not supported · no 2D system | Not supported · no 2D system | Not supported · no mesh |
| 1D finite volume, 7.0, normal depth | Supported · 7.0.2 L1/L2 | Supported · 7.0.2 L1/L2 | Not supported · 1D grid | Not supported · 1D grid | Not supported · no 2D mesh |
| 1D finite volume, 7.0, downstream stage hydrograph | Opt-in (`solver.faer_fv_stage`) · matches MKL on synthetic steps, unqualified | Supported · 7.0.2 L1 case | Not supported · 1D grid | Not supported · 1D grid | Not supported · no 2D mesh |
| 1D finite volume, 7.0, rated crossings | Supported · 7.0.2 mixed, unqualified | Supported · 7.0.2 L1 | Not supported · 1D grid | Not supported · 1D grid | Not supported · no 2D mesh |
| 2D diffusion wave, 7.0 | Supported · 7.0.2 L2 measured, unqualified on Windows | Supported · 7.0.2 L1/L2 | Supported · unqualified | Supported · 7.0.2 mixed, unqualified | Opt-in (`solver.gpu_dw_vram`) · 7.0.2 mixed, unqualified |
| 2D diffusion wave, 6.6 | Supported · 6.6 mixed | Supported · 6.6 mixed | Supported · unqualified | Supported · unqualified | Opt-in (`solver.gpu_dw_vram`) · 6.6 mixed, unqualified |
| 2D SWE-ELM, 7.0 | Supported · 7.0.2 mixed, unqualified | Supported · 7.0.2 L1 on covered Windows plans | Opt-in (`solver.amg_swe_elm`) · missed L2, unqualified | Opt-in (`solver.gpu_swe`) · 7.0.2 mixed, unqualified | Opt-in (`solver.gpu_swe`) · 7.0.2 mixed, unqualified |
| 2D SWE-ELM, 6.6 | Supported · unqualified | Supported · 6.6 measured with oneMKL 2021.3 | Opt-in (`solver.amg_swe_elm`) · unqualified | Opt-in (`solver.gpu_swe`) · unqualified | Not supported · missing 6.6 device rules |
| 2D SWE-ELM, 7.0, same-mesh breach | Opt-in (`plan.breach` + `geometry.same_mesh_experimental`) · unqualified | Opt-in (`plan.breach` + `geometry.same_mesh_experimental`) · unqualified | Opt-in (`solver.amg_swe_elm` + breach keys) · unqualified | Opt-in (`solver.gpu_swe` + breach keys) · unqualified | Opt-in (`solver.gpu_swe` + breach keys) · cut-face plugin required, unqualified |
| 2D SWE-ELM, 6.6, same-mesh breach | Not supported · 7.0 crest rules only | Not supported · 7.0 crest rules only | Not supported · 7.0 crest rules only | Not supported · 7.0 crest rules only | Not supported · missing 6.6 device rules |
| 2D SWE-LIA, 7.0 | Supported · 7.0.2 measured, unqualified tier | Supported · unqualified tier | Not supported · outside ELM opt-in | Opt-in (`solver.gpu_swe`) · 7.0.2 measured, unqualified | Opt-in (`solver.gpu_swe`) · 7.0.2 measured, unqualified |

**Rule sets.** The 6.6 rules exclude 1D finite volume, SWE-LIA and all coupled plans on every solver.
For standalone SWE-ELM, the process must load oneMKL 2021.3 for the 6.6 qualification.
On the standard build add `--allow-unqualified-ruleset` for 6.6 SWE-ELM, including faer,
CPU AMG and hybrid GPU. The 6.6 build similarly needs that flag for 7.0 SWE-ELM.
The flag never supplies missing physics. See [rule sets and measurements](rulesets.md).

**1D.** Finite difference follows the plan's skyline solver unless the plan selects PARDISO.
Only in the latter case do `faer` and `mkl` choose the sparse factorization. Finite volume uses
a staggered 1D grid. Neither route has a 2D pressure solve to offload. A downstream stage on
faer needs its key even with crossings or when faer is the only direct backend built. A lateral
pool with a prescribed downstream stage still stops. The stage key applies only to standalone FV.

**SWE-LIA.** The base form uses one area, flow and stage boundaries, no structures, storage,
infiltration or Coriolis. Fixed and Courant steps can include gridded rain. Normal depth,
Coriolis and some extra outputs need `plan.2d_equation_set`. The [feature limits](known-gaps.md)
and [GPU comparisons](gpu-feature-parity.md) distinguish the measured forms.

### Coupled plans under 7.0 rules

| Plan kind | Pure Rust (faer) | Intel MKL (mkl) | Multigrid (amg) | GPU-assisted (gpu-amg) | Full GPU (gpu-amg-vram) |
|---|---|---|---|---|---|
| 1D FD + 2D diffusion wave, lateral | Supported · 7.0.2 L1/L2 measured, unqualified | Supported · 7.0.2 L1 | Supported · unqualified | Supported · unqualified | Not supported · no reach exchange |
| 1D FV + 2D diffusion wave, lateral | Opt-in (`plan.2d_with_fv1d`, warning) · unqualified | Opt-in (`plan.2d_with_fv1d`, warning) · unqualified | Not supported · no FV coupling route for CPU AMG | Opt-in (`plan.2d_with_fv1d`, warning) · unqualified | Not supported · no reach exchange |
| 1D FD + 2D diffusion wave, direct reach end | Opt-in (`geometry.direct_1d_2d_interface`) · unqualified | Opt-in (`geometry.direct_1d_2d_interface`) · 7.0.2 mixed, unqualified | Not supported · direct interface excluded | Opt-in (`geometry.direct_1d_2d_interface`) · 7.0.2 measured, unqualified | Not supported · no reach exchange |
| 1D FD + 2D SWE-ELM, lateral | Opt-in (`plan.2d_equation_set`) · 7.0.2 missed L2, unqualified | Opt-in (`plan.2d_equation_set`, warning) · limited 7.0.2 evidence, unqualified | Not supported · standalone ELM only | Opt-in (`plan.2d_equation_set` + `solver.gpu_swe`) · 7.0.2 missed L2, unqualified | Not supported · no reach exchange |

The direct interface takes its key with a warning when a reach drains into the area. A reach
fed by the area requires the key explicitly. Coupled SWE covers a fixed-step FD reach beside
one SWE-ELM area. Coupled SWE-LIA and FV plus SWE have no route. Hybrid GPU keeps the reach,
exchange flows and retries on the host. The resident drivers cannot repeat a coupled trial
from the saved reach and mesh state. See [coupled limits](known-gaps.md) and
[hybrid measurements](gpu-feature-parity.md#larger-plans).

## Breaches and GPU limits

The **breach keys** above are `plan.breach` and `geometry.same_mesh_experimental`. Give both
explicitly for reproducibility. The latter can be taken with a warning on some connections.
The [SWE-ELM same-mesh form](2d-breach.md#same-mesh-breach-on-swe-elm) requires one area,
fixed steps, mesh overflow without gates, culverts or a weir equation, and no gridded rain.
A cut below either adjacent cell bed stops the solve. With Full GPU the host computes the cut
and uploads the changed crest tables before the next step. In a published 7.0.2 comparison,
all 354 cells stayed within 0.01 ft, but time-zero connection flow missed tolerance. A plugin missing
`fu_gpu_swe_set_cut_faces` stops at a changing crest. No device grade is inferred from the host.

[Resident diffusion wave](gpu-dw-vram.md) already implements 6.6, including the optional
`fu_gpu_dw_set_empty_grid_rule` export needed for the 6.6 gate step ending.
[Resident SWE](gpu-swe-vram.md#admitted-form) lacks 6.6 velocity stencils, boundary friction
and pressure arithmetic. Use the hybrid route to retain those host calculations.
Both GPU choices require a GPU-enabled build and a compatible CUDA plugin for device work.
`FAST_UNSTEADY_GPU_SWE=1` is an alternative to the GPU SWE key only.

## Choosing a solver

- **Pure Rust (faer)** is the usual standalone diffusion-wave default. With faer built in,
  explicit `--solver auto` picks direct faer for 1–7,999 physical cells summed over a 2D-only
  plan. From 8,000 it leaves the defaults in place. Omitting the flag on standalone CPU
  SWE-ELM selects [certified Jacobi-PCG](cpu-swe-jacobi.md) with direct fallback.
- **Intel MKL (mkl)** is the reference direct choice for parity checks. Standalone SWE
  normally uses one MKL thread below 50,000 cells. Standalone diffusion-wave loops and MKL
  use at most four threads below 10,000 cells.
- **Multigrid (amg)** is for CPU experiments on large pressure systems. It took 1.38 to 3.19 times
  as long as oneMKL on [five small benchmarks](known-gaps.md#solvers-and-platforms). Compare
  against a direct run first. Earlier SWE-ELM testing found a 0.371 ft stage error and a separate
  failure at tolerance `1e-6`. The explicit key keeps these runs unqualified.
- **GPU-assisted (gpu-amg)** keeps host physics and is the GPU choice for coupled plans.
  The default threshold is 4,096 **unknowns per system** (`FAST_UNSTEADY_GPU_AMG_MIN_N`). Smaller
  systems run on CPU AMG. If none reach the GPU, the receipt keeps `"device": null` and reports
  `"execution_backend": "cpu_delegated"`, a human-readable `"device_note"`, structured
  `"gpu_delegation"` counts (`reason: "below_min_n"`, `gpu_solves: 0`, `cpu_delegated_solves`,
  `min_n`, `max_delegated_n`), and `engine_report.solver: "amg"` so callers can tell CPU
  delegation apart from CPU-only solvers (`"execution_backend": "cpu"`) and GPU runs
  (`"hybrid"` / `"gpu"`). On three 5,391-cell plans, the hybrid solver was 5–19% faster than
  single-threaded MKL on the tested card.
- **Full GPU (gpu-amg-vram)** suits large standalone meshes that fit on the device.
  In [measured SWE runs](gpu-swe-vram.md) it was slower at 433 cells, 1.08× as fast at
  4,026 and 5.97× at 252,000 on the tested hardware. The largest timing case had no native grade.
  Use [advise](advise.md) and time the actual plan. These examples give no universal cutoff.
- **Pre-run thread limits:** 1D FD, 1D FV, and coupled 1D+2D diffusion-wave routes run
  single-threaded (`max_threads: 1`) even when `--threads N > 1` is passed; standalone 2D
  diffusion wave caps small meshes below 10,000 physical cells at 4 threads; standalone SWE-ELM,
  SWE-LIA, and coupled SWE-ELM honor `--threads N` without a route cap. Check `threading` and
  `max_threads` per solver in `capabilities --all-solvers` (or `route_threading` in `describe`)
  before running.

## What the evidence covers

The new faer stage route uses the existing boundary interpolation and pressure equations with
scalar conveyance, velocity and residual arithmetic. On a synthetic 10 ft wide reach with
40 cfs inflow, the outlet rises from 2 to 2.25 ft over 10 seconds. Four 2-second steps compared
eight cell stages and twelve face discharges before output rounding against oneMKL 2026.1 on
Windows. The maximum absolute differences were **4.44 × 10⁻¹⁶ ft** in stage and **4.62 × 10⁻¹⁴ cfs**
in discharge. The saved single-precision cell stages matched exactly. This checks a small wet reach only.
No HEC-RAS qualification was added. The new CPU AMG test checks admission and completion on a
synthetic SWE-ELM channel under 7.0 and explicitly selected 6.6 rules. This uses the same
synthetic input for both runs and supplies no native accuracy grade.

For the historical results, see the [comparison ledger](https://github.com/gpt-cmdr/ras-commander-fast-unsteady/blob/main/equivalence/evidence.json),
[platform tiers](https://github.com/gpt-cmdr/ras-commander-fast-unsteady/blob/main/crates/fast-unsteady-cli/src/accuracy_tiers.json),
[known gaps](known-gaps.md#solvers-and-platforms) and [6.6 comparisons](rulesets.md).
Measured levels describe examples. The CLI applies the weakest covered tier for the route,
solver, platform and features. For example, the MKL downstream-stage comparison reached L1,
but the Windows FV route as a whole has an L2 entry.
An absent entry, excluded feature or unqualified opt-in yields `unqualified`.
