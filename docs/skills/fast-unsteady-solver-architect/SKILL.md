---
name: fast-unsteady-solver-architect
description: Select and pilot fast-unsteady solvers, CPU packing, GPU batches, output profiles and conservation settings for 2D storm ensembles. Use for hardware sizing, cost or throughput comparisons, memory pressure, drift or convergence failures before scaling a study.
---

# Choose a solver for a storm ensemble

First establish the plan, equation set, build and plugin, machine limits, storm distribution, required outputs, acceptable water-level and volume differences, and objective (cost, throughput or capacity). Preserve explicit choices. Keep oneMKL as the parity backend; faer is the default of the standalone 2D diffusion wave. Run `fast-unsteady capabilities PLAN.tmp.hdf --solver SOLVER` for the intended path. Honor refusals. A predictor row alone cannot establish support.

## Choose the pilot

1. **Sharing.** Leave `FAST_UNSTEADY_GPU_ENSEMBLE_AGMG` unset. Consider a paired trial only for compatible, similar diffusion-wave (DW) storms or a capacity constraint on a 6–8 GB card. Exclude strict bitwise work and mixed-intensity ladders. Verify prototype support first. [Sharing and memory](REFERENCE.md#sharing-and-memory) covers the separate build, calibration cases and failure data.
2. **Hardware.** Use [the hardware decision tree](REFERENCE.md#hardware-decision-tree) with a wet `advise` v2 probe. On 32 physical Genoa cores start with `faer` 8×4c, try 16×2c for cost. Around R = 200–220 test both CPU and GPU. Above that range try RTX 6000 for cost or A100 for throughput. Check actual memory and rates. Treat SWE-ELM separately.
3. **Output.** Start with `--output-profile full`. Keep full for regulatory review, RASMapper, `solve-dag` and grading. Use `envelope-only` only for screening of standalone 2D plans that needs extrema and their times. [Output and accuracy](REFERENCE.md#output-and-accuracy) explains what is lost.
4. **Conservation.** Enable balance reporting where supported. Distinguish dry-cell convergence, the linear error bound and the iteration cap. Follow [the route-specific settings](REFERENCE.md#output-and-accuracy) before changing one control at a time.

## Mandatory two-minute pilot before 100–1,000 storms

Use authorized resources only. If execution is outside scope, return a pilot plan marked **unverified**. Advice alone never authorizes provisioning or production.

- **First 30 seconds** — Record the baseline and candidate, acceptance limits, physical cores, RAM and VRAM. Choose an existing short representative wet window including a difficult step. Include the extremes of each proposed intensity band. Keep plan, forcing, initial state, timestep policy, saved times and tolerances matched.
- **Next 60 seconds** — Time independent baseline and candidate separately in fresh output directories, including startup and writes. Require all lanes to finish. Capture effective settings, warnings, memory peaks, iterations and balance reports. Grade with full output. If screening is requested, also time the intended compact profile separately.
- **Last 30 seconds** — Apply [the acceptance checks](REFERENCE.md#acceptance-checks). Report completed storms/h, speedup, max |ΔWSE| in ft, bulk errors, volume balance and resource headroom. Name the reference and explain any exception.

Two minutes is a diagnostic budget. If a representative comparison cannot finish or a required metric is missing, record **inconclusive** and withhold scale-up. A dry-only window, partial batch, unsupported option, unresolved warning or failed limit cannot pass. Revert a failed option in the proposed configuration and pilot a smaller or independent batch. A short pilot does not qualify an entire hydrograph. Require coverage of later memory or convergence peaks before recommending production.

Return a compact decision record with the chosen configuration, measured versus predicted results, rejected alternatives, remaining uncertainty and the exact rollback. Keep experimental switches local to the trial.
