# HEC-RAS rule sets

fast-unsteady solves a plan under the rules of the HEC-RAS release that compiled it. A bundle
written by HEC-RAS 6.6 must reproduce 6.6 results, not 7.0.2 results. The rule set is a property of
the input, not a user preference, and it is recorded in every output.

## How the rule set is chosen

The root `File Version` attribute of the plan HDF selects the rule set. The boundary (`.b##`) and
execution (`.x##`) sidecars must carry the same release header.

| Rule set | `File Version` | Routes | Status |
|---|---|---|---|
| `hecras_7_0` | `HEC-RAS 7.0.x ...` | all | Qualified; see `equivalence/evidence.json`. |
| `hecras_6_6` | `HEC-RAS 6.6 ...` | 2D-only plans | DW: L2 on Chippewa_2D (fixed and Courant stepping, with and without rain) and BaldEagle p18 and p19 (SA/2D connections). Qualified: DW plans solve without an opt-in. SWE-ELM: qualified in the HEC-RAS 6.6 build (oneMKL 2021.3): Chippewa_2D p02 bitwise in every time-series dataset, BaldEagle p19 within 0.0037 ft (a one-ulp departure at the downstream normal-depth boundary from output row 120, accepted as a float32-ulp difference). In the standard build (oneMKL 2026) Chippewa reaches 0.18 ft, so 6.6 SWE-ELM is refused unless `--allow-unqualified-ruleset` is given. |

Any other release fails bundle validation.

The 6.6 rule set is limited to 2D-only plans: 2D diffusion wave and SWE-ELM. The FD 1D, FV 1D and
coupled 1D + 2D routes refuse a 6.6 plan with `ruleset.hecras_6_6`, and the restart reader stays
7.0.2-only.

Qualification is per 2D equation set, read from the plan parameter `2D Equation Set` (one entry per
2D area), and for shallow water per oneMKL runtime. A 6.6 plan whose areas all use diffusion wave
is qualified and admitted in either build. A 6.6 plan with any shallow-water area (SWE-ELM or
SWE-EM), or with no equation set recorded, is qualified only on the oneMKL 2021.3 runtime HEC-RAS
6.6 ships (the HEC-RAS 6.6 build), because its PARDISO last-bit results decide long SWE-ELM runs.
A 7.0 shallow-water plan is qualified on any other runtime (the standard build). On the 2021.3
runtime, 7.0 diffusion-wave plans stay L2 but are not bitwise against 7.0.2, and 1D plans are
unchanged.

## Where the rule set is recorded

- `capabilities` and `inspect`: the report's top-level `ruleset` field, and the
  `ruleset.hecras_7_0` or `ruleset.hecras_6_6` feature with the plan's `File Version`.
- `solve`: the `ruleset`, `ruleset_label` and `mkl_runtime` (the loaded oneMKL version string)
  fields of the JSON report.
- The solve report's `ruleset_label`: `HEC-RAS 7.0`, `HEC-RAS 6.6` (qualified) or
  `HEC-RAS 6.6 (unqualified)` (SWE admitted by `--allow-unqualified-ruleset`).

The result HDF carries no rule-set attribute, so result files keep the native layout and compare
bitwise with results written before rule sets existed.

## Admitting an unqualified rule set

`--allow-unqualified-ruleset` admits an unqualified rule set on a 2D-only route. It exists for
qualification runs. It does not relax any other refusal, and the output is labelled
`(unqualified)`. Results from an unqualified rule set are not parity claims.

## Rule differences

Where the 6.6 and 7.0 2D solvers differ, the difference is implemented as an explicit rule selected
by `RuleSet`, listed in this table, and qualified against 6.6 reference runs. A rule set is never a
tolerance band around 7.0 results.

| Area | 6.6 behaviour | 7.0 behaviour | Rule | Evidence |
|---|---|---|---|---|
| 2D Courant number (Courant stepping) | Half the 7.0 face Courant number: 1.663 on the Chippewa 75 s first step, so one halving to 37.5 s settles at 0.831 | Velocity x step x inverse face spacing: 3.325 on the same step, two halvings to 18.75 s | `courant_scale` 0.5 in `model/adaptive_run.rs` (reported and limited value) | Chippewa 6.6 `adapt_norain` and `adapt_rain`: step clock bitwise (383 rows) |
| 2D solver arithmetic | Same algorithms at the noise level of the build: face velocities a median 2 float32 ulps from 7.0.2, volume residuals about 1e-6 relative, water surface one ulp in a few cells | 7.0.2 | None: accepted as a float32-ulp difference. Neither oneMKL 2021.3 (the 6.6 release) nor leaving PARDISO iparm(34) unset (6.6 never sets it) changes the engine result | Comparison of the 6.6 and 7.0.2 native runs |
| SA/2D connection weir connectivity (input) | `Geometry/Structures/Default Weir Connectivity` is absent from the plan HDF; 6.6 reads the HW/TW `(face_point, station)` tables from `Section - Storage Area Connection Data` in the `.x##` execution sidecar | Written to both `.x##` and `Geometry/Structures/Default Weir Connectivity` in the plan HDF | `WeirConnectivityTable::read` selects the `.x##` parser under `RuleSet::Hecras66` (`weir_connectivity.rs`) | BaldEagle `p18` and `p19` `.x11`/`.x12` tables match 7.0.2 `Default Weir Connectivity` identically |
| SA/2D connection gate schedule header count (input) | `.b##` under `Number of Gate Groups and Internal Boundaries with Gates` writes `0` in field 2 (summary ordinate count) and gives the series length on the per-gate line | Writes the series length (e.g. `73`) in both field 2 and the per-gate line | `Series::gate` admits `0` in header field 2 under `RuleSet::Hecras66` (`coupling/series.rs`) | BaldEagle 6.6 `.b18` and `.b19` line 59 (`1 0 1 0` vs `1 73 1 0`) |
| SA/2D connection dry `Weir Variables` column 7 (`Weir Coef`) | The dry `Weir Coef` slot stays `0.0`, so `0.0` is written when crest flow is zero | Writes `NaN` when crest flow is zero | `dry_weir_variables` in `coupling.rs` (used by both pool and two-mesh connections) | BaldEagle 6.6 `be18_dw_nobreach` (346 dry rows) and `be19_dw` (169 dry rows) |
| 2D-to-2D connection `Tailwater Cells` dataset length | `Tailwater Cells` takes the length of `Headwater Cells`, truncating that 1D index dataset to the headwater cell count while keeping every tailwater column in `HW TW Cells/Water Surface TW Cells` | Writes every tailwater cell | `MeshLinkGeometry::truncate_tailwater_cells_to_headwater` set under `RuleSet::Hecras66` (`mesh_connection.rs`, `twod/mesh_link.rs`) | BaldEagle 6.6 `be18_dw_nobreach` (`Headwater Cells` 11, `Tailwater Cells` 11, `Water Surface TW Cells` 12) |
| Placeholder `Fake Reach` `.x##` pilot channel card (input) | Writes `0 T` followed by `0 0 0` (zero width and roughness) on placeholder cross-section nodes | Writes `0 F` with no pilot-channel card | `placeholder.rs` passes `allow_zero_pilot` under `RuleSet::Hecras66` (`SteadyModel::build_placeholder` / `XGeometry::read_placeholder`) | BaldEagle 6.6 `be19_dw` / `be19_swe` `.x12` (`NODE 1Fake Reach 100` and `0`) |

| SWE-ELM face normals (in memory) | Widens the stored float32 face normal as supplied | Snaps near-axis components and renormalizes in double (`Face::solver_normal`) | `Mesh::swe_normal` returns the raw normal under `RuleSet::Hecras66` (inverse distances, advection trace, velocity fits) | All 814 Chippewa 6.6 inverse face separations reproduced bitwise |
| SWE-ELM Manning friction at boundary faces | Face friction is evaluated before the boundary override, so friction uses the face section at the averaged cell stage (stage boundaries: the 6.6 face-stage limiter between cell and ghost stage) | Boundary override first: friction uses the prescribed face section | `legacy_boundary_face_stage` and the friction section in `swe_elm/step.rs` under `RuleSet::Hecras66` | Chippewa_2D p02 under 6.6: bitwise with the full set of SWE-ELM rules (see the references below) |
| SWE-ELM pressure right-hand-side product | Eight independent accumulators over complete blocks, lanes added in order, trailing entries in reverse | Ordered row product | `native_pressure_product` with `reverse_upper_product` (`swe_elm/pressure.rs`) | First Chippewa 6.6 RHS reproduced bitwise from the reference matrix recorded from a native run |
| SWE-ELM velocity fits (tangential and nodal) | Ascending sequential accumulation | Ordered row product | `swe_elm/terminal.rs` and `swe_elm/velocity.rs` under `RuleSet::Hecras66` | Removes the last float32 differences on the Chippewa per-step case |
| SWE-ELM PARDISO settings (complete- and partial-grid solves) | Leaves `iparm(34)` (conditional numerical reproducibility) at 0 | Sets `iparm(34)` = 1 | `PardisoSolver::native_spd_with_legacy_cnr` (`fast-unsteady-linalg`) | Reference PARDISO systems recorded from native 6.6 runs; replay with MKL 2021.3 bitwise. The partial-grid setting removes the first full-Chippewa departure (2019-04-14 00:24) |
| 2D `Computations/Volume` report (diffusion wave and SWE-ELM) | Rounds the cubic-foot total to float32, then multiplies by the rounded factor 2.2957e-5 in double | Rounds to float32 and divides by 43,560 in float32 | `Mesh::reported_acre_feet` under `RuleSet::Hecras66` (`model.rs`, `swe_elm/model.rs`) | Chippewa 6.6 SWE-ELM p02: all 1,633 rows bitwise (a constant 1.0000069 ratio before); BaldEagle p19 bitwise until its water surface departs |

## 6.6 qualification plan (2D only)

1. **Inputs.** Accept 6.6 bundles (done). Confirm that every 2D reader gives the same values on a
   6.6 bundle as on a 7.0.2 bundle compiled from the same project: geometry, hydraulic tables,
   boundary series, plan parameters and the sidecars. Record any layout difference as a reader rule.
2. **References.** Run official HEC-RAS 6.6 through RAS Commander on public 2D models (BaldEagle
   2D plans, Muncie 2D, Chippewa 2D, and public FEMA eBFE models published from 6.6), at one core
   for bitwise work and at the production core count for timing. Keep each 6.6 run beside a 7.0.2
   run of the same plan.
3. **Divergence map.** Solve each 6.6 bundle under the 7.0 rules, and compare it with both
   references. Where the result matches 6.6, no rule is needed. Where it matches 7.0.2 but not 6.6,
   find the first differing step and variable, and record the
   difference in the table above before writing the rule.
4. **Rules.** Implement each difference behind `RuleSet::Hecras66`, with a unit test pinned to the
   6.6 value.
5. **Qualification.** Diffusion wave first, then SWE-ELM. Claim L1 or L2 through
   `harness/compare.py` with the 6.6 reference version and core count recorded in
   `equivalence/evidence.json`. When a route reaches L2 on the qualification set, set
   `RuleSet::qualified_2d` for that route and remove the opt-in requirement.

The 6.6 rule set applies on top of the 2D feature set: a 6.6 plan with rainfall, adaptive time
steps or infiltration is still refused until those features are qualified.

## 6.6 references and sources

- Chippewa_2D references (HEC-RAS 6.6 September 2024, one core, RAS Commander): `fixed_norain`,
  `adapt_norain`, `fixed_rain`, `adapt_rain`. Every case is L2 under the 6.6 rule set with the 6.6 Intel math
  library: water surface within 6.1e-5 ft (one float32 ulp), flows within 1e-7 relative, volume
  error as native.
- BaldEagleCrkMulti2D p18 and p19, breach disabled (HEC-RAS 6.6, one core, RAS Commander), with matching 7.0.2 runs. DW is L2:
  p18 117/202 and p19 106/136 datasets bitwise, water surface within one float32 ulp. Native 6.6
  and native 7.0.2 agree on these plans to one ulp.
- SWE-ELM: native 6.6 differs from 7.0, 7.0.1 and 7.0.2 (which agree with
  each other) from the first step: 230 of 395 moving Chippewa face velocities, 1 to 53 float32
  ulps, growing to 0.24 ft. With the SWE-ELM rules above and MKL 2021.3 (the 6.6 release), every
  face velocity and water surface bit of Chippewa_2D p02 matches native 6.6, over a 2-hour
  per-step run and over the full event. With the oneMKL 2026 runtime the engine ships, the
  per-step run keeps water surface bitwise (9 face velocities within 7.5e-9 ft/s), but PARDISO's
  last-bit differences grow over the full Chippewa event to 0.18 ft. BaldEagle p19 is within
  0.0065 ft (0.0037 ft with MKL 2021.3). 7.0.2 SWE-ELM results are unchanged (bitwise).
