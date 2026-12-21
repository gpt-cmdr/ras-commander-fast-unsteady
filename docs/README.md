# Fast-Unsteady Documentation

<p align="center"><img src="images/logo/ras-commander-fast-unsteady_logo.svg" alt="RAS Commander Fast-Unsteady: Experimental Rust Unsteady-Flow Engine (Opt-In)" width="450"></p>

!!! warning "Experimental · Opt-In Only · Not for Regulatory Use"
    `ras-commander-fast-unsteady` (`fast-unsteady`) is an **experimental, opt-in** Rust
    unsteady-flow solver engine for HEC-RAS plans. Native HEC-RAS (`engine="native"`) remains the
    default solver in [RAS Commander](https://rascommander.info/ras/native-engine/#unsteady-engine).
    This engine is independent of HEC/USACE and is **not for regulatory use** (FEMA flood studies,
    permitting, certification, or any submittal requiring HEC-RAS must use official HEC-RAS).
    Run the built-in comparison harness (`RasValidate.compare_engines()` or `harness/compare.py`)
    to grade your own model against native HEC-RAS (**L1**, **L2**, **L3**, or **other**) so you
    can decide whether the outputs are useful for your **research and non-regulatory** work.

Developer and qualification documentation for `ras-commander-fast-unsteady` (**Stage 3** of the
experimental Rust compute pipeline): it reads a HEC-RAS pre-solve bundle (`.pNN.tmp.hdf` + `.bNN`
+ `.xGG`) and writes a `Results/Unsteady` tree in the HEC-RAS plan HDF layout so RAS Commander's
`Hdf*` readers open its output like a native run. Unsupported features are **refused before any
output is written** (exit code 3).

For user-facing Python integration (`RasCmdr.compute_plan(engine="rust")` and
`RasValidate.compare_engines()`), see the
[RAS Commander Unsteady Engine guide](https://rascommander.info/ras/native-engine/#unsteady-engine)
and [Compare a plan with the Rust unsteady engine](https://rascommander.info/ras/user-guide/plan-execution/#compare-a-plan-with-the-rust-unsteady-engine).

## Native vs. Fast-Unsteady Comparison Harness (L1, L2, L3, or Other)

`fast-unsteady` ships with `harness/compare.py`, wrapped by RAS Commander's
`RasValidate.compare_engines()`, which executes native HEC-RAS and `fast-unsteady` on independent
copies of your project and grades the comparison on a transparent parity ladder:

| Grade | Criterion |
|---|---|
| **L1** (exact) | Every compared result dataset is byte-for-byte identical (matching shape and dtype) and every non-volatile `Results/Unsteady/Summary` attribute matches one-core native HEC-RAS. |
| **L2** (engineering) | Max absolute water-surface difference `<= 0.01 ft`, flow series within `flow_rel_tol` (default `0.001`) of peak native flow, volume-accounting error within tolerance, and wet/dry agreement (with the [argmin-threshold rule](argmin-threshold-rule.md) for 2D `Min`/`Max Water Surface` tie cells). |
| **L3** (statistical) | Opt-in (`check_l3=True`): compares dataset error distributions against a same-core native repeat noise floor when L1 and L2 do not pass. |
| **Other** (`not_at_parity` / `refused`) | Either differences exceed L1/L2/L3 bounds (detailed per dataset in `report.md` and `report.json`) or the scope guard refused an unsupported feature with a named key before writing output. |

## Parity and Scope Reference

| Page | Covers |
|---|---|
| [Known Gaps](known-gaps.md) | Refused features, scope-guard keys, solver/platform limits, and open work. |
| [Omitted Outputs](omitted-outputs.md) | Exit code 4 behavior and `<RESULT_HDF>.omitted_outputs.json` contract. |
| [Results Schema](results-schema.md) | Output datasets and attributes written under `Results/Unsteady`. |
| [Rulesets (HEC-RAS 7.0 & 6.6)](rulesets.md) | HEC-RAS 7.0.2 vs. 6.6 ruleset selection and oneMKL runtime requirements. |
| [Argmin-Threshold L2 Rule](argmin-threshold-rule.md) | Membership-based L2 grading for 2D `Min`/`Max Water Surface` dry-threshold tie cells. |
| [Q019 L1 Gate](q019-l1-gate.md) | Bitwise L1 qualification gate notes. |
| [Intel libm Parity](libm.md) | Optional `libmmd.dll` transcendental parity mode. |
| [Native Defects](native-defects.md) | Documented native HEC-RAS behaviors observed during comparison. |

## Hydraulic Routes, Features, and Benchmarks

- **Routes & Features:** [1D Pool Networks](1d-pool-network.md) ·
  [Same-Mesh Connections](same-mesh-connections.md) ·
  [2D Coupled Multiple Areas](2d-coupled-multiple-areas.md) ·
  [2D Rain & Adaptive Timestep](2d-rain-adaptive.md) ·
  [2D Infiltration](2d-infiltration.md) ·
  [2D Prior Water Surface](2d-prior-ws.md) ·
  [2D Lateral Culverts](2d-lateral-culverts.md) ·
  [2D Lateral Gates](2d-lateral-gates.md) ·
  [2D Breach](2d-breach.md) ·
  [Breach Admission](breach-admission.md) ·
  [Calibration Regions](calibration-regions.md) ·
  [Restart File Writer](restart-write.md) ·
  [GPU VRAM-Resident DW Solver](gpu-dw-vram.md) ·
  [GPU VRAM-Resident SWE Solver (opt-in)](gpu-swe-vram.md)
- **Benchmarks:** [Thread Scaling (2026-12-04)](benchmarks/2026-12-04-thread-scaling.md) ·
  [Unified Sprint Matrix (2026-12-17)](benchmarks/2026-12-17-unified-sprint.md) ·
  [GPU Full Equivalence (2026-12-17)](benchmarks/2026-12-17-gpu-full-equiv.md) ·
  [GPU Wave 5 Certified Stop (2026-12-17)](benchmarks/2026-12-17-gpu-wave5.md) ·
  [GPU Wave 3 (2026-12-16)](benchmarks/2026-12-16-gpu-wave3.md) ·
  [GPU Ensemble & Graph (2026-12-18)](benchmarks/2026-12-18-gpu-kron-graph-ensemble.md)

## Related Experimental Pipeline Engines

- **Stage 1 — Geometry Preprocessor:** [Fast-Preprocess Docs](https://rascommander.info/fastpreprocess/) (`ras-commander-fast-preprocess`)
- **Stage 2 — Plan Pre-Compute:** [Fast-Precompute Docs](https://rascommander.info/fastprecompute/) (`ras-commander-fast-precompute`)
- **RAS Commander Native Rust Engines Overview:** [rascommander.info/ras/native-engine/](https://rascommander.info/ras/native-engine/)
