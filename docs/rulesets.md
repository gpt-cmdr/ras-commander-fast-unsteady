# HEC-RAS rule sets

fast-unsteady solves a plan under the rules of the HEC-RAS release that compiled it. A bundle
written by HEC-RAS 6.6 must reproduce 6.6 results, not 7.0.2 results. The rule set is a property of
the input unless the caller names another with `--ruleset`, and it is recorded in every output.

## How the rule set is chosen

The root `File Version` attribute of the plan HDF selects the rule set. The boundary (`.b##`) and
execution (`.x##`) sidecars must carry the same release header.

| Rule set | `File Version` | Routes | Status |
|---|---|---|---|
| `hecras_7_0` | `HEC-RAS 7.0.x ...` | all | Qualified; see `equivalence/evidence.json`. |
| `hecras_6_6` | `HEC-RAS 6.6 ...` | 1D finite-difference and 2D-only plans | 1D finite difference: qualified, solves without an opt-in; see [1D qualification](#66-1d-qualification-on-2026-12-27). DW: L2 on Chippewa_2D (fixed and Courant stepping, with and without rain), BaldEagle p06 (rain, curve number, Courant stepping, a gate inside the mesh), p18 and p19 (SA/2D connections); two Texas eBFE models run by default and are not at parity. Qualified: DW plans solve without an opt-in, in the forms of [6.6 qualification on 2026-12-26](#66-qualification-on-2026-12-26). SWE-ELM: qualified in the HEC-RAS 6.6 build (oneMKL 2021.3): Chippewa_2D p02 bitwise in every time-series dataset, BaldEagle p19 within 0.0037 ft (a one-ulp departure at the downstream normal-depth boundary from output row 120, accepted as a float32-ulp difference). In the standard build (oneMKL 2026) Chippewa reaches 0.18 ft, so 6.6 SWE-ELM is refused unless `--allow-unqualified-ruleset` is given. |

Any other release fails bundle validation unless `--ruleset` names the rules.

### Naming the rule set

`capabilities`, `inspect`, `solve` and `advise` take `--ruleset 6.6` or `--ruleset 7.0` (`7.0.1` and
`7.0.2` mean 7.0). The plan is then solved under those rules, whatever release wrote it: a plan
prepared by HEC-RAS 6.4.1 can be solved as 6.6 or 7.0.2 would solve it, and a 6.6 plan as 7.0.2 would.
`describe` lists the names under `rulesets`. `solve-ensemble` and `solve-dag` do not take the option.

- It changes the solver rules only. The tables of the input are read as the release that wrote them
  lays them out; a file from any release before 7.0 is read as a 6.6 file. A table that differs from
  both is refused by its reader.
- It waives no refusal: coupled and finite-volume 1D plans stay refused under the 6.6 rules, and a
  6.6 SWE plan on the standard build still needs `--allow-unqualified-ruleset`.
- The geometry tables are those of the release that preprocessed the plan. HEC-RAS 6.6 or 7.0.2
  would preprocess it again, so a release that computes other tables gives other results.
- The result is unqualified. `ruleset_label` says `(named with --ruleset; unqualified)`,
  `ruleset_requested` is true, `file_version` keeps the release that wrote the plan, and
  `ruleset.named` is listed in `unqualified_features_used` and marked in the results file.
- Naming the rules of the release that wrote the plan is the same as leaving the option out: the
  label and `ruleset_requested` stay as they were.

For 2D bridges under 6.6 use `--allow-unqualified-feature geometry.2d_bridges` on
fixed-step diffusion wave, even when the file selects 6.6 automatically. A shared
upstream/downstream cell participates in both stages under 6.6 and stops the run
under 7.0. A 6.4.1 file supplies geometry for the requested rules. Its original
bridge hydraulics differ from both. See the [native comparisons](2d-bridges.md#native-bridge-comparisons).

Measured on 2026-12-29, one thread: three public example plans, each prepared by HEC-RAS 6.4.1, 6.6
and 7.0.2 and solved under both rule sets, against the HEC-RAS release the rules are named after.

| Plan | Rules | Largest WSE difference, any preparing release | Grade |
|---|---|---|---|
| Chippewa_2D without its sediment data (2D diffusion wave) | 6.6 | 0.000061 ft | L2, 3 of 3 |
| Chippewa_2D without its sediment data | 7.0 | 0 | L2 or better, 3 of 3 |
| BaldEagle p01 (1D, bridges and a dam) | 6.6 | 0.00098 ft | L2, 3 of 3 |
| BaldEagle p01 | 7.0 | 0.0025 ft | L2, 3 of 3 |
| 3ReachUnsteady p01 (1D, hydraulic structures) | 6.6 and 7.0 | 0 | L2 or better, 6 of 6 |

The 6.6 rule set covers 2D-only plans (diffusion wave and SWE-ELM) and 1D finite-difference plans.
The finite-volume 1D route and the coupled 1D + 2D route refuse a 6.6 plan with
`ruleset.hecras_6_6`, and the restart reader stays 7.0.2-only.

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
- `solve`: `ruleset_requested` and `file_version`, when the rules are not those of the release that
  wrote the plan.
- The solve report's `ruleset_label`: `HEC-RAS 7.0`, `HEC-RAS 6.6` (qualified) or
  `HEC-RAS 6.6 (unqualified)` (SWE admitted by `--allow-unqualified-ruleset`).

The result HDF carries no rule-set attribute, so result files keep the native layout and compare
bitwise with results written before rule sets existed.

## Admitting an unqualified rule set

`--allow-unqualified-ruleset` admits an unqualified rule set on a 2D-only route. The 1D
finite-difference route needs no opt-in, and the flag opens neither the finite-volume 1D route nor
the coupled route. It exists for
qualification runs. It does not relax any other refusal, and the output is labelled
`(unqualified)`. Results from an unqualified rule set are not parity claims.

## Rule differences

Where 6.6 and 7.0.2 reference results differ, this engine applies an explicit rule of its own,
selected by `RuleSet`, listed in this table, and checked against 6.6 reference runs. A rule set is
never a tolerance band around 7.0 results.

Each rule below is our own, and its constants are assumptions
until HEC-RAS results confirm them. The evidence column names the results that check it.

| Area | Difference seen in 6.6 reference results | Rule in this engine (assumption) | Evidence (results) |
|---|---|---|---|
| 2D Courant number (Courant stepping) | The 6.6 step clock halves less often: on the Chippewa 75 s first step, 6.6 settles at 37.5 s and 7.0.2 at 18.75 s | `courant_scale` 0.5 under the 6.6 rule set in `model/adaptive_run.rs` (reported and limiting value) | Chippewa 6.6 `adapt_norain` and `adapt_rain`: step clock bitwise (383 rows) |
| Step ending beside a gate inside the mesh (diffusion wave) | From the third outer iteration on, when no cell moved more than the stage tolerance, 6.6 accepts the step although the gate flow still moves: status 7, no cell, 0 % active. 7.0.2 goes on over the full mesh until the flow settles | `DiffusionWave::set_empty_grid_ends_step` under `RuleSet::Hecras66` (`dw.rs`, `dw_partial.rs`) | BaldEagle p06: 131 of the 9,995 adaptive output rows of the 6.6 native end so, none of the 7.0.2 native's 7,527. Largest difference 5.14 ft without the rule, 0.00012 ft with it |
| Empty minimum infiltration rate (input) | 6.6 bundles of regional models hold -9999 in every cell and run without a floor on the loss | A negative rate is 0 under `RuleSet::Hecras66`. Under `RuleSet::Hecras70` only -9999 is 0, and any other negative rate is refused (`infiltration.rs`) | 6.6: eBFE MIDG02 and UPGU3, cumulative infiltration bitwise in every cell and output row. 7.0.2: BaldEagle p06 with -9999 against 0, 246 of 246 datasets bitwise |
| Infiltration `Base Overrides` table (input) | The geometry holds the edited layer table beside the per-cell datasets compiled from it | `geometry.infiltration_base_overrides`: admitted and not read, when it is the group's only member (`capability.rs`) | eBFE MIDG02: cumulative infiltration bitwise in all 17 rows of 510,312 cells |
| `1D Theta` in a plan without 1D parts (input) | None: a value of 0.6 gives the result of 1 | Admitted on 2D-only diffusion-wave plans without storage areas (`one_d_theta_inert`, `dispatch.rs`) | BaldEagle p03: the two 6.6 natives are bitwise equal, 164 of 164 datasets |
| Gate table `Use Momentum` (input) | The 6.6 gate table has no such column | Absent reads as 0 (`same_mesh.rs`) | BaldEagle p03 and p06 |
| `Use WS for Weir Reference` (input) | 6.6 writes 0 for every connection, 7.0.2 writes 1 | Both run with water-surface heads on diffusion wave; a gated connection needs no opt-in for it (`same_mesh.rs`) | BaldEagle p06 |
| 2D solver arithmetic | Face velocities a median 2 float32 ulps from 7.0.2, volume residuals about 1e-6 relative, water surface one ulp in a few cells | None: accepted as a float32-ulp difference | `rain-refs` comparison of the 6.6 and 7.0.2 native runs |
| SA/2D connection weir connectivity (input) | The 6.6 plan HDF has no weir connectivity table; the 6.6 execution sidecar does | `WeirConnectivityTable::read` takes the table from the `.x##` sidecar under `RuleSet::Hecras66` (`weir_connectivity.rs`) | BaldEagle p18 and p19: the 6.6 sidecar tables equal the 7.0.2 plan-HDF tables |
| SA/2D connection gate schedule header count (input) | The 6.6 boundary sidecar gives 0 as the summary ordinate count of a gate series and the length on the per-gate line | `Series::gate` admits 0 in that header field under `RuleSet::Hecras66` (`coupling/series.rs`) | BaldEagle 6.6 `.b18` and `.b19` |
| SA/2D connection dry weir coefficient (output) | 6.6 results hold 0.0 in the weir-coefficient column of a dry connection row; 7.0.2 results hold NaN | `dry_weir_variables` in `coupling.rs` (pool and two-mesh connections) | BaldEagle 6.6 `be18_dw_nobreach` (346 dry rows) and `be19_dw` (169 dry rows) |
| 2D bridge drag controller, curve lookup and drag faces (diffusion wave) | 6.6 uses other gains, limits the drag to a 10% change per step, extends the upper submerged curve past its end, returns zero headwater when tailwater is at or below the lowest submerged curve and flow reaches its last point, and puts the drag on another set of faces | `Rules::of` in `bridge.rs`, `RatingFamily::hecras66_bridge_headwater` in `structure_rating.rs`; needs `geometry.2d_bridges` | BaldEagle p05 derivatives: [rules and figures](2d-bridges.md#the-hec-ras-66-rules) |
| 2D-to-2D connection tailwater cell index length (output) | In 6.6 results the tailwater cell index has the headwater cell count, while the tailwater water-surface table keeps every tailwater column | `MeshLinkGeometry::truncate_tailwater_cells_to_headwater` under `RuleSet::Hecras66` (`mesh_connection.rs`, `twod/mesh_link.rs`) | BaldEagle 6.6 `be18_dw_nobreach` (11 headwater, 11 tailwater index entries, 12 tailwater columns) |
| Placeholder reach pilot channel card (input) | The 6.6 execution sidecar gives placeholder cross-section nodes a pilot-channel card of zero width and roughness | `placeholder.rs` passes `allow_zero_pilot` under `RuleSet::Hecras66` | BaldEagle 6.6 `be19_dw` and `be19_swe` `.x12` |
| SWE-ELM face normals (in memory) | 6.6 inverse face separations differ from 7.0.2 in the last bits | `Mesh::swe_normal` uses the stored float32 normal as supplied under `RuleSet::Hecras66` (inverse distances, advection trace, velocity fits); 7.0 rules snap near-axis components and renormalize in double | All 814 Chippewa 6.6 inverse face separations reproduced bitwise |
| SWE-ELM Manning friction at boundary faces | 6.6 boundary-face results differ from a prescribed-section friction | `legacy_boundary_face_stage` and the friction section in `swe_elm/step.rs` under `RuleSet::Hecras66`: friction uses the face section at the averaged cell stage (for stage boundaries, a limited stage between cell and ghost) | Chippewa 6.6 stage-boundary face results |
| SWE-ELM pressure right-hand-side product | Last-bit differences in the first right-hand side | `native_pressure_product` with `reverse_upper_product` (`swe_elm/pressure.rs`): eight accumulators over complete blocks, lanes added in order, trailing entries in reverse | First Chippewa 6.6 right-hand side reproduced bitwise |
| SWE-ELM velocity fits (tangential and nodal) | Last float32 differences on the per-step case | Ascending sequential accumulation in `swe_elm/terminal.rs` and `swe_elm/velocity.rs` under `RuleSet::Hecras66` | Removes the last float32 differences on the Chippewa per-step case |
| SWE-ELM PARDISO settings (complete- and partial-grid solves) | Long 6.6 SWE-ELM runs depend on PARDISO's last bits | `PardisoSolver::native_spd_with_legacy_cnr` (`fast-unsteady-linalg`) leaves conditional numerical reproducibility off under the 6.6 rule set | Replay with MKL 2021.3 bitwise; the partial-grid setting removes the first full-Chippewa departure (2019-04-14 00:24) |
| 2D `Computations/Volume` report (diffusion wave and SWE-ELM) | A constant 1.0000069 ratio between 6.6 and 7.0-rule reports | `Mesh::reported_acre_feet` under `RuleSet::Hecras66` (`model.rs`, `swe_elm/model.rs`): the float32 cubic-foot total times a rounded factor 2.2957e-5 in double | Chippewa 6.6 SWE-ELM p02: all 1,633 rows bitwise; BaldEagle p19 bitwise until its water surface departs |
| 1D lateral weir crest (finite difference) | Segment flows of 6.6 results hold a crest point at every river section that attaches to the crest | `split_crest` in `lateral_weir.rs`: each interior attachment station becomes a crest point. 7.0.2 plans use this only in a storage-area network or with `FAST_UNSTEADY_LATERAL_HEADWATER_CREST_POINTS` | LatMultXS p01 and seven derived crest shapes: every dataset bitwise in six of them |
| 1D lateral weir, reverse flow | A crest piece that returns water to the river takes the mean river stage of the whole piece, wet or not | `whole_river_mean` in `lateral_weir.rs` | Derived LatMultXS p01 cases with a high receiving level |
| 1D lateral weir, energy grade reference | `Use WS for Weir Reference` off is taken: the head is measured from the energy grade line of the river | `energy_reference` in `lateral_weir.rs`; 7.0.2 plans still refuse it (`structure.lateral_energy_reference`) | LatMultXS p01 with the option changed |
| 1D lateral weir, storage-area balance | Each crest segment rounds into the storage-area row on its own | `per_segment_pool_balance` in `lateral_weir.rs` is always on. 7.0.2 plans need `FAST_UNSTEADY_PER_SEGMENT_POOL_BALANCE` | Float32 rounding only: with 20-second output, every section of BaldEagleDamBrk p04 stays bitwise for 7,142 steps, against 5,891 with the summed form |
| 1D lateral diversion curves | A lateral structure may divert by a curve against stage or flow | `DiversionCurve` in `lateral_weir.rs`; 7.0.2 plans still refuse it (`structure.lateral_diversion_curve`) | Ten LatMultXS p01 variants with a curve |
| 1D start profile, laterals | With warm-up steps the 6.6 start profile takes no lateral exchange, and the warm-up blends from zero exchange for both calculated and oracle profiles. Changes in entered section flow are not lateral spill | `initial.rs`, `lateral_weir.rs` | LatMultXS p01 variants with a wet crest |
| 1D start flows of a network | A plan without entered flows starts each reach with its hydrograph, or with the flows that meet at its head, and adds the side inflows down the reach. Segments spanned by a structure take none | `fill_start_flows` in `initial.rs`. 7.0.2 plans take the junction sum, but not the side inflows | First output row of 6.6 plans with three reaches and point and uniform inflows |
| 1D start profile, ineffective areas | 6.6 solves a section once for each range between its ineffective-area levels and keeps a solution that lies in its range | `step_by_level` in `steady/step.rs` takes the highest such range. When several ranges hold a solution, 6.6 sometimes keeps a lower one; see [known gaps](known-gaps.md) | Derived LatMultXS p01 sections with one to three levels |
| 1D Manning's n | n may vary with elevation; a main channel with several n values and no bank steeper than 5H:1V is summed by n region, not given a composite n | `VerticalN` and `subdivided` in `steady/xgeom.rs`, `steady/hydpar.rs` | Public 6.6 plans with several channel n values |
| 1D inline structure, direction of flow | Flow turns when the energy grade line falls the other way, and reverse flow takes the same laws mirrored | `mirrored` in `structure_path.rs` | Overflow p01 and seven derived tidal cases: every dataset bitwise |
| 1D inline structure, submergence | `1D-2D Weir` and `Gate Flow Submergence Decay Exponent` are powers on the submergence factors of the crest and of the gate sill | `decay_exponents` in `structure_path.rs`; values from 1 to 3 | Derived Overflow p01 cases with an exponent of 3 |
| 1D storage connection, culvert without a table | Internal boundary type 8 is solved at every step: the crest, with the plan's weir submergence decay exponent as a power on its factor, plus the culvert barrels. Type 9 keeps the rating table | `solved_directly` and `Weir::submergence` in `storage_connection.rs`, `flap.rs` | Crest flow of 48 hourly native rows with an exponent of 3: within 0.002 cfs |
| 1D inline structure, stability factor | `1D-2D IS Stablity Factor` multiplies the slopes of the structure row, not its discharge | `InlineOverflow::stability` | Derived Overflow p01 cases with a factor of 3 |
| 1D inline structure, ineffective areas | Crest pieces inside an ineffective area of the upstream section pass no weir flow below the level of that area | `split_at_ineffective` in `structure_path.rs` | Native rows of crest flow |
| 1D gates, submerged orifice | The head runs from the headwater to the tailwater energy, not to its surface | `energy_tail` in `structure_radial.rs` | Derived Overflow p01 tidal cases, bitwise |
| 1D gate start | A prescribed headwater is found by the gate trials that 7.0.2 plans need `structure.inline_ic_native` for | `model.rs` | Overflow p01 |
| 1D gate start, small openings | When the gates cannot pass the initial flow even with water at the top of the embankment, the headwater search begins at the gate sill and skips the trial at the crest | `sill_start` in `structure_path.rs` | BaldEagleDamBrk p04 and p05: the first inline-structure row is bitwise; it was 1 % off |
| 1D bridges, reverse flow | A reversed crossing on the free-flow curve gives the stage of the section the flow comes from | `structure_bridge.rs` | Native per-step rows |
| 1D step without a finite solution | When an iteration of an unstable step has no finite solution, the next one starts halfway back to the state the step began with. The step still ends at the iteration limit and keeps its best iteration. If the first iteration already has no finite solution, the run stops with `engine.nonfinite_solution`. A 7.0.2 plan stops at any such iteration. Both rule sets check the solution and prospective state before applying it | `overflow_steps_back` in `engine.rs` | Our own rule: no public plan reaches it |
| 1D dry lateral weir (output) | The depth and coefficient columns of a dry row hold 0; 7.0.2 rows hold NaN | `lateral_weir.rs` | All 116,247 dry rows of the public 6.6 plans |
| 1D node labels (output) | `Node Info` holds the node's name after its station and fills the label with spaces to 64 characters | `named_nodes` in `fast-unsteady-results` | All public 6.6 1D plans |
| 1D plan files (input) | 6.6 writes no `Default Weir Connectivity` table and no `Use Momentum` column, 0 as the ordinate total of gate series, and shorter gate records | Connectivity comes from the `.x##` sidecar (`execution_nodes.rs`); `written_by_6_6` in `structure_gate.rs` | All public 6.6 1D plans |

## 6.6 qualification plan (2D only)

1. **Inputs.** Accept 6.6 bundles (done). Confirm that every 2D reader gives the same values on a
   6.6 bundle as on a 7.0.2 bundle compiled from the same project: geometry, hydraulic tables,
   boundary series, plan parameters and the sidecars. Record any layout difference as a reader rule.
2. **References.** Run official HEC-RAS 6.6 through RAS Commander on public 2D models (BaldEagle
   2D plans, Muncie 2D, Chippewa 2D, and public regional models published from 6.6), at one core
   for bitwise work and at the production core count for timing. Keep each 6.6 run beside a 7.0.2
   run of the same plan.
3. **Divergence map.** Solve each 6.6 bundle under the 7.0 rules, and compare it with both
   references. Where the result matches 6.6, no rule is needed. Where it matches 7.0.2 but not 6.6,
   find the first differing step and variable with the existing capture harness, and record the
   difference in the table above before writing the rule.
4. **Rules.** Implement each difference behind `RuleSet::Hecras66`, with a unit test pinned to the
   6.6 value.
5. **Qualification.** Diffusion wave first, then SWE-ELM. Claim L1 or L2 through
   `harness/compare.py` with the 6.6 reference version and core count recorded in
   `equivalence/evidence.json`. When a route reaches L2 on the qualification set, set
   `RuleSet::qualified_2d` for that route and remove the opt-in requirement.

The 6.6 rule set applies on top of the 2D feature set. Which features it covers is listed next.

## 6.6 qualification on 2026-12-26

**References.** Every native below was made on Linux with one core by RAS Commander 0.105.0
from the project files: HEC-RAS 6.6 rebuilt the geometry preprocessor tables, wrote the plan HDF and
sidecars, and ran the unsteady plan. The Chippewa_2D natives are the ones of 2026-12-04. Each engine
run used one thread on Linux, took the bundle that 6.6 wrote, and was graded by `harness/compare.py`
against the 6.6 native of the same plan. "Bitwise" counts result datasets.

| Plan | What it covers | Before (`c829726`) | oneMKL 2026 | oneMKL 2021.3 | faer | `gpu-amg-vram` (opt-in) |
|---|---|---|---|---|---|---|
| Chippewa_2D p02, fixed step | 4 h, 354 cells | L2 61/84 | L2 61/84 | L2 61/84 | L2 61/84 | L2 55/84 |
| Chippewa_2D p02, Courant | variable step | refused by default (L2 86/123 with opt-ins) | L2 86/123 | L2 86/123 | L2 86/123 | L2 80/123 |
| Chippewa_2D p02, rain | gridded rainfall | refused by default (L2 57/85 with opt-ins) | L2 57/85 | L2 57/85 | L2 57/85 | L2 52/85 |
| Chippewa_2D p02, Courant and rain | both | refused by default (L2 84/124 with opt-ins) | L2 84/124 | L2 84/124 | L2 84/124 | L2 78/124 |
| BaldEagle p18, breach off | two 2D areas, SA/2D connection | L2 120/202 | L2 120/202 | L2 116/202 | L2 118/202 | L2 119/202 |
| BaldEagle p19, breach off | storage area, SA/2D connection | L2 98/136 | L2 98/136 | L2 98/136 | L2 98/136 | L2 87/136 |
| BaldEagle p06, breach off | 120 h, Courant, rain, curve number, percent impervious, a gate inside the mesh | refused | L2 132/246 | L2 128/246 | L2 129/246 | refused |
| BaldEagle p03, breach off (opt-in) | 20 h ramp-up, a gate inside the mesh | refused | 0.65 ft, 3 cells | 0.65 ft, 3 cells | 0.65 ft, 3 cells | refused |
| eBFE MIDG02 (Texas) | first 4 h, 507,853 cells, dry start, Courant, rain, curve number | refused | 2.5 ft, 3 cells | 1.7 ft, 3 cells | 1.7 ft, 4 cells | refused |
| eBFE UPGU3 (Texas) | 6 h, 292,677 cells, dry start, Courant, rain, curve number | refused | 3.6 ft, 440 cells | 3.3 ft, 421 cells | 2.7 ft, 1,277 cells | 3.1 ft, 617 cells |
| Regional model A (opt-ins) | first 18 h, 300,219 cells, three connections inside the mesh | refused | 5.6 ft, 9,320 cells | 5.6 ft, 9,260 cells | 5.6 ft, 9,307 cells | refused |
| Regional model B (opt-ins) | first 24 h, 284,008 cells, two connections inside the mesh | refused | 0.12 ft, 11 cells | 0.12 ft, 16 cells | 0.12 ft, 14 cells | refused |

"Refused" in the Before column means that the engine wrote no result, with or without an opt-in.
"Refused by default" plans were already L2 with the qualification opt-ins.

Compared with the grades of 2026-12-05 (below), p18 went from 117 to 120 bitwise datasets and p19 from
106 to 98. Both are still L2 with the same largest difference. The change came before this work: the
Before column has the same counts.

Run times in seconds, one thread on shared cluster nodes of different speed, so they do not rank the
solvers. Each Chippewa_2D run takes less than 2 s.

| Plan | oneMKL 2026 | oneMKL 2021.3 | faer | `gpu-amg-vram` |
|---|---|---|---|---|
| BaldEagle p18, breach off | 69 | 68 | 25 | 49 |
| BaldEagle p19, breach off | 55 | 54 | 19 | 28 |
| BaldEagle p06, breach off | 418 | 424 | 193 | - |
| BaldEagle p03, breach off | 415 | 403 | 159 | - |
| eBFE MIDG02 | 3,609 | 3,383 | 850 | - |
| eBFE UPGU3 | 4,375 | 3,995 | 1,079 | 267 |
| Regional model A | 733 | 709 | 392 | - |
| Regional model B | 4,961 | 4,700 | 1,391 | - |

The oneMKL 2026 cell of model B comes from an earlier build of this work. The later code changes do not touch
that plan: with faer, both builds write the same file.

**Not at parity**, with the largest water-surface difference and the cells over 0.01 ft:

| Plan | Solver | Water surface, max | Cells over 0.01 ft | 99.99th percentile | Flow, relative | Bitwise datasets |
|---|---|---|---|---|---|---|
| BaldEagle p03 | oneMKL 2026 | 0.65 ft | 3 of 18,066 | 6.1e-05 ft | 1 | 69/164 |
| BaldEagle p03 | oneMKL 2021.3 | 0.65 ft | 3 of 18,066 | 6.1e-05 ft | 1 | 70/164 |
| BaldEagle p03 | faer | 0.65 ft | 3 of 18,066 | 6.1e-05 ft | 1 | 71/164 |
| eBFE MIDG02 | oneMKL 2026 | 2.5 ft | 3 of 507,853 | 6.1e-05 ft | 0.0001 | 240/504 |
| eBFE MIDG02 | oneMKL 2021.3 | 1.7 ft | 3 of 507,853 | 6.1e-05 ft | 0.0001 | 240/504 |
| eBFE MIDG02 | faer | 1.7 ft | 4 of 507,853 | 6.1e-05 ft | 0.0001 | 240/504 |
| eBFE UPGU3 | oneMKL 2026 | 3.6 ft | 440 of 292,677 | 0.014 ft | 0.0005 | 84/216 |
| eBFE UPGU3 | oneMKL 2021.3 | 3.3 ft | 421 of 292,677 | 0.014 ft | 0.0005 | 84/216 |
| eBFE UPGU3 | faer | 2.7 ft | 1,277 of 292,677 | 0.043 ft | 0.00051 | 84/216 |
| eBFE UPGU3 | gpu-amg-vram | 3.1 ft | 617 of 292,677 | 0.016 ft | 0.0005 | 82/216 |
| Regional model A | oneMKL 2026 | 5.6 ft | 9,320 of 300,219 | 1.3 ft | 0.65 | 486/910 |
| Regional model A | oneMKL 2021.3 | 5.6 ft | 9,260 of 300,219 | 1.3 ft | 0.66 | 486/910 |
| Regional model A | faer | 5.6 ft | 9,307 of 300,219 | 1.2 ft | 0.4 | 486/910 |
| Regional model B | oneMKL 2026 | 0.12 ft | 11 of 284,008 | 6.6e-05 ft | 0.001 | 152/248 |
| Regional model B | oneMKL 2021.3 | 0.12 ft | 16 of 284,008 | 8.3e-05 ft | 0.00099 | 152/248 |
| Regional model B | faer | 0.12 ft | 14 of 284,008 | 6.3e-05 ft | 0.0005 | 152/248 |

**HEC-RAS 6.6 against HEC-RAS 7.0.2**, one core each, same project files, graded the same way. This is
how far the choice of release alone moves a plan:

| Plan | Water surface, max | Cells over 0.01 ft | Flow, relative | Bitwise datasets | L2 |
|---|---|---|---|---|---|
| BaldEagle p03, breach off | 0.41 ft | 2 of 18,066 | 1 | 68/164 | no |
| BaldEagle p06, breach off | 4.6 ft | 1,361 of 18,066 | 0.085 | 73/246 | no |
| BaldEagle p18, breach off | 6.1e-05 ft | 0 of 4,425 | 9.1e-07 | 113/202 | yes |
| BaldEagle p19, breach off | 6.1e-05 ft | 0 of 3,439 | 1.5e-08 | 103/136 | yes |
| eBFE MIDG02 | 1.9 ft | 14,775 of 507,853 | 0.088 | 55/504 | no |
| Regional model A | 5.1 ft | 4,752 of 300,219 | 1.3 | 495/910 | no |
| Regional model B | 0.065 ft | 2 of 284,008 | 0.00021 | 166/248 | no |

UPGU3 has no 7.0.2 result: RAS Commander stopped that run because HEC-RAS 7.0.2 did not complete the
geometry of the plan's reference lines.

### What the 6.6 geometry step writes

The plan HDFs that 6.6 and 7.0.2 wrote for BaldEagle p03, p06, p18 and p19 and regional model A were compared
dataset by dataset (97 to 130 input datasets bitwise equal in each, results left out).

- **All 2D property tables are bitwise equal:** cell volume, face area, face geometry, Manning's n and
  infiltration datasets.
- **The bundle this engine reads equals what 6.6 hands to its own solver.** On p19 the plan HDF taken
  after preprocessing and before the unsteady run matches the bundle that `strip-results` makes from
  the finished result in all 123 datasets.
- **Absent in 6.6:** `Default Weir Connectivity`, `FacePoints Elevation`, `Faces Profile Info/Values`,
  the cross-section `Flow Distribution` tables of area, conveyance, top width and wetted perimeter,
  the gate column `Use Momentum`, and the attributes `Reproducibility Mode` and
  `Percent Impervious Override Table Hash`.
- **Different values:** `Use WS for Weir Reference` is 0 (7.0.2 writes 1); the placeholder cross
  sections of a 2D-only plan have two more table rows and a pilot channel.
- **Sidecars:** the 6.6 `.b##` gives the DSS file by its full path and a gate ordinate count of 0; the
  6.6 `.x##` has a pilot-channel card and two more sections, and no gate flag at the end.
- **Results only:** `Tailwater Cells` has the headwater length, the volume units read `Acre-Feet` and
  `ft^3`, and the first gate rows of a connection inside the mesh hold other placeholder numbers. The
  engine does not copy those last ones.

[ras-commander-fast-preprocess](https://github.com/gpt-cmdr/ras-commander-fast-preprocess) was read but
not run: its maintainers dropped 6.6 support, because 6.6 stores no face profiles to compare with.

### Percent impervious alone, without precipitation (2026-12-31)

A percent-impervious layer with no infiltration layer beside it runs without an opt-in on a 6.6
diffusion-wave plan without precipitation, on a fixed or a Courant step. On Chippewa_2D p02, one-core
HEC-RAS 6.6 writes the same results with and without the layer: 84 of 84 datasets on the fixed step and
123 of 123 on Courant steps are bitwise equal. The engine is L2 against both natives. SWE-ELM under the
6.6 rule set keeps the refusal
([form and figures](2d-infiltration.md#percent-impervious-without-a-loss-layer)).

### What stays open under the 6.6 rule set

- **BaldEagle p03** (gate inside the mesh after a 20 h initial ramp-up): needs
  `geometry.same_mesh_experimental`. The comparisons above predate the gate ramp and the
  6.6 calibration region fix. The [new grades](same-mesh-connections.md#initial-ramp-results)
  still depend on the solver.
- **Regional models A and B** (connections inside the mesh without a gate): need the same opt-in, beside
  `bc.2d_precipitation_hydrograph` and `geometry.same_mesh_crest_above_last_knot`. Model A misses 7.0.2 by
  the same 5.56 ft, so its gap is not a 6.6 one. HEC-RAS 6.6 itself accepts 228 of its 360 steps
  above the plan's 0.01 ft tolerance (7.0.2: 227), so at this step length model A is no parity case. In model B both connections agree with 6.6 to 0.023 cfs
  per face; the 11 to 16 cells over the limit lie elsewhere in the mesh, and their cause was not traced.
  Its flow passes with faer and oneMKL 2021.3 and just misses with oneMKL 2026 (0.00105 relative).
- **Still refused:** finite-volume 1D and coupled plans, deficit and constant, Green-Ampt, evapotranspiration, prior
  water surface, restart files, breaches of a connection inside the mesh, SWE-LIA, and on
  SWE-ELM rainfall, losses, 2D bridges and connections inside the mesh.
- **SWE-ELM** was not extended. It stays qualified on the oneMKL 2021.3 runtime only.
- **eBFE MIDG02 and UPGU3** run by default. The step clock (984 and 1,894 steps), rainfall and
  infiltration are bitwise, and flow, volume and wet/dry extent pass, but the water surface does not.
  With faer, all MIDG02 misses are one channel cell and its neighbours, for three output rows. The
  UPGU3 misses form 33 groups of cells; one cell is over the limit at 0:45, the others from 2:15 on.
  The worst cells swing by feet from row to row in HEC-RAS as well, and each of the engine's solvers
  misses by a different amount, which fits small differences deciding which way a cell swings. What
  starts the difference was not traced. HEC-RAS 6.6 converged on every step of both plans. The
  [settled-cell grade](settled-parity.md) needs output at least every minute; these plans write every
  15 minutes, so it was not tried.
- **Reference lines.** Both eBFE models hold reference lines, which the engine omits; that alone would
  keep a plan from L2 (8 water-surface and 2 flow datasets). The experimental writer
  (`FAST_UNSTEADY_WRITE_REFERENCE_OUTPUT`) is for 7.0 plans. Switched on here, its line flow agrees to
  5.1e-4 relative on UPGU3, but its line water surface misses by up to 98 ft in 39 of 375 values.
- **UPGU3 with SWE-ELM** is refused: rainfall and curve numbers on SWE-ELM have no 6.6 rule. A 6.6
  reference was made for that work.
- **eBFE EastGalvBay p08** (1,133,288 cells, 48 h) was not graded: the CPU run was stopped after three
  hours, unfinished and on an earlier build, and the GPU solver does not converge on the first step in its
  default 100 iterations.
- **GPU.** In this grading `gpu-amg-vram` gave no result for four plans from the start: BaldEagle p03 (a
  gate inside the mesh), p06 (a connection inside the mesh with Courant stepping), model B (additional
  2D output variables) and EastGalvBay. It now takes p06, whose 6.6 step ending the device engine
  carries; no run on a card has been graded. Model A stops at 45 simulated minutes in the default 100 iterations, and MIDG02 at
  1 h 14 min in 1,000 iterations, because the pressure system does not converge.

## 6.6 1D qualification on 2026-12-27

**References.** The natives are one-core HEC-RAS 6.6 runs made by RAS Commander from the project files.
Geometry preprocessing, the plan HDF, the sidecars and the unsteady run all come from 6.6. All ran on
Linux, except 3ReachUnsteady p02 and JunctionHydraulics p03 and p04, which ran on Windows with
`UNET Convert EG Bridges` set to 0: with the stock value 6.6 waits on a message box. The engine ran on
Windows with one thread. `harness/compare.py` graded every result against the 6.6 native of the same plan.

**Two configurations.** *Parity* is the oneMKL solver with the math library of HEC-RAS 6.6
(`--solver mkl`, `FAST_UNSTEADY_INTEL_LIBM`). *Default* is faer with Rust's math functions. "L1" is a
bitwise file, "L2" the 0.01 ft, 0.001 relative flow and 0.1 % volume limits, "no" neither. "Bitwise"
counts result datasets in the parity configuration. Engine seconds are for the whole run in the parity
configuration, HEC-RAS seconds for its unsteady step alone.

| Plan | Parity | Bitwise | WSE, ft | Flow, rel. | Default | WSE, ft | Flow, rel. | Engine, s | HEC-RAS, s |
|---|---|---|---|---|---|---|---|---|---|
| 3Reach_with_Lat p01 | L2 | 81/81 | 0 | 0 | no | 3.8e-05 | 0.0015 | 0.1 | 1.5 |
| 3ReachUnsteady p01 | L1 | 57/57 | 0 | 0 | L1 | 0 | 0 | 0.1 | 1.3 |
| 3ReachUnsteady p02 | L1 | 48/48 | 0 | 0 | L1 | 0 | 0 | 0.1 | 1.7 |
| BaldEagle p01 | L1 | 84/84 | 0 | 0 | L2 | 0.00098 | 0.0008 | 0.4 | 7.1 |
| BaldEagleDamBrk p02 (opt-in) | no | 186/370 | 0.0027 | 0.12 | not run | | | 2.2 | 12.3 |
| BaldEagleDamBrk p03 (opt-in) | no | 97/370 | 0.00037 | 0.0015 | not run | | | 4.0 | 47.7 |
| BaldEagleDamBrk p04 | no | 109/367 | 0.00024 | 0.015 | no | 0.00031 | 0.0051 | 1.8 | 45.5 |
| BaldEagleDamBrk p05 | L2 | 235/367 | 0.00012 | 0.00016 | no | 0.0093 | 2.9 | 1.5 | 50.5 |
| BaldEagleDamBrk p06 (opt-in) | no | 94/370 | 0.0018 | 0.001 | not run | | | 3.3 | 47.0 |
| BaldEagleDamBrk p07 (opt-in) | no | 103/370 | 0.0017 | 0.0059 | not run | | | 5.4 | 47.1 |
| BaldEagleDamBrk p08 (opt-in) | L2 | 81/325 | 0.00092 | 0.00079 | not run | | | 4.3 | 42.1 |
| BaldEagleDamBrk p09 (opt-in) | no | 118/370 | 0.00031 | 0.0012 | not run | | | 12.3 | 132.2 |
| BaldEagleDamBrk p10 (opt-in) | no | 103/370 | 0.004 | 0.002 | not run | | | 4.6 | 39.8 |
| BaldEagleDamBrk p11 (opt-in) | no | 135/370 | 0.0026 | 0.0022 | not run | | | 3.8 | 45.7 |
| Baxter p02 | L2 | 112/127 | 3.8e-06 | 0 | L2 | 1.5e-05 | 0.00013 | 0.9 | 18.6 |
| Beav_Culvert p01 | L1 | 51/51 | 0 | 0 | L1 | 0 | 0 | 0.1 | 7.2 |
| Beav_Lateral p01 (opt-in) | no | 35/91 | 0.0026 | 0.0015 | not run | | | 0.2 | 4.0 |
| Beaver_LS_SAConn p01 | L2 | 91/100 | 0 | 0 | L2 | 1.5e-05 | 0.00026 | 1.7 | 4.0 |
| beaver p03 | L1 | 51/51 | 0 | 0 | L1 | 0 | 0 | 0.1 | 2.2 |
| Canal p01 | L2 | 95/98 | 0 | 0 | L2 | 1.9e-06 | 4e-06 | 0.6 | 4.6 |
| ContExp p01 | L1 | 54/54 | 0 | 0 | L2 | 0.003 | 0.00058 | 0.3 | 7.1 |
| ContExp p03 | L1 | 54/54 | 0 | 0 | L2 | 0.00018 | 7.8e-05 | 0.2 | 5.9 |
| ContExp p04 | L1 | 54/54 | 0 | 0 | L2 | 0.0012 | 0.00022 | 0.2 | 7.0 |
| CulvertFlap p01 | L2 | 85/88 | 0 | 0 | L2 | 1.5e-05 | 3e-05 | 0.1 | 5.7 |
| Diamond p01 | L2 | 136/145 | 0 | 0 | L2 | 3.8e-06 | 5.6e-06 | 0.1 | 1.3 |
| ElevControledGates p01 | L1 | 54/54 | 0 | 0 | L2 | 1.9e-06 | 3.1e-07 | 0.1 | 3.4 |
| HagerLatWeir p06 | L1 | 69/69 | 0 | 0 | L2 | 1.9e-06 | 6.6e-07 | 0.1 | 4.6 |
| HagerLatWeir p07 | L1 | 69/69 | 0 | 0 | L2 | 1.9e-06 | 2.9e-07 | 0.1 | 4.3 |
| HagerLatWeir p08 | L1 | 69/69 | 0 | 0 | L2 | 1.9e-06 | 4.9e-07 | 0.1 | 4.8 |
| IBStageFlowTest p01 | L1 | 60/60 | 0 | 0 | L1 | 0 | 0 | 0.1 | 4.3 |
| Inline_3Gates p01 | L2 | 35/60 | 1.9e-06 | 2.6e-07 | L2 | 1.9e-06 | 3.1e-07 | 0.1 | 3.4 |
| JunctionHydraulics p01 | L1 | 57/57 | 0 | 0 | L1 | 0 | 0 | 0.1 | 1.2 |
| JunctionHydraulics p02 | L1 | 57/57 | 0 | 0 | L1 | 0 | 0 | 0.1 | 1.2 |
| JunctionHydraulics p03 | L1 | 48/48 | 0 | 0 | L1 | 0 | 0 | 0.1 | 1.7 |
| JunctionHydraulics p04 | L1 | 48/48 | 0 | 0 | L1 | 0 | 0 | 0.1 | 1.6 |
| LatMultXS p01 | L1 | 85/85 | 0 | 0 | L2 | 1.5e-05 | 0.00041 | 0.1 | 4.0 |
| LatWeirCulverts p01 | L2 | 85/88 | 0 | 0 | no | 0.00029 | 0.0032 | 0.1 | 5.5 |
| MixedFlow p02 | L1 | 48/48 | 0 | 0 | L2 | 1.5e-05 | 1.8e-06 | 0.4 | 16.3 |
| ModPulsRoutingTes p06 | L1 | 48/48 | 0 | 0 | L1 | 0 | 0 | 0.4 | 5.8 |
| Overflow p01 | L1 | 54/54 | 0 | 0 | L2 | 7.6e-06 | 1.8e-05 | 0.1 | 10.6 |
| Overflow p02 | L1 | 54/54 | 0 | 0 | L2 | 7.6e-06 | 1.1e-05 | 0.1 | 9.2 |
| Overflow p03 | L1 | 54/54 | 0 | 0 | L2 | 7.6e-06 | 8.8e-06 | 0.1 | 10.6 |
| Overflow p04 | L1 | 54/54 | 0 | 0 | no | 0.045 | 0.017 | 0.1 | 9.8 |
| Overflow p06 | L1 | 54/54 | 0 | 0 | L2 | 7.6e-06 | 1.2e-05 | 0.1 | 9.2 |
| Overflow p07 | L1 | 54/54 | 0 | 0 | L2 | 7.6e-06 | 1.2e-05 | 0.2 | 9.1 |
| Pumps p01 | L2 | 83/93 | 1.5e-05 | 0 | L2 | 1.5e-05 | 1.2e-06 | 0.2 | 5.9 |
| Pumps p01 (second example) | L2 | 88/91 | 0 | 0 | L2 | 0 | 0 | 0.1 | 4.9 |
| RuleAndTimeSeries p01 | L1 | 84/84 | 0 | 0 | L2 | 1.9e-06 | 1.9e-05 | 0.1 | 2.9 |
| RulePoolAndLat p01 | L1 | 82/82 | 0 | 0 | L1 | 0 | 0 | 0.2 | 4.0 |
| RuleTimeofDay p01 | L1 | 56/56 | 0 | 0 | L1 | 0 | 0 | 0.1 | 4.0 |
| TwoGateGrps p01 | L1 | 91/91 | 0 | 0 | L2 | 1.5e-05 | 0.00013 | 0.1 | 4.3 |
| Ungaged_area p03 | L1 | 48/48 | 0 | 0 | L1 | 0 | 0 | 0.1 | 2.5 |
| UnsteadyEncroachment p02 | L1 | 51/51 | 0 | 0 | L1 | 0 | 0 | 0.1 | 5.8 |

**Plans admitted by default: 43 of 44 are L2 or better in the parity configuration, 32 of them bitwise
files.** The other one, BaldEagleDamBrk p04, stays within 0.00024 ft and misses the flow limit. In the
default configuration 39 of 44 are L2 or better.

**The five default-configuration misses are not 6.6 gaps.** Four of these plans were also graded in the
default configuration against HEC-RAS 7.0.2, and miss there in the same way: Overflow p04 (0.045 ft and
0.017 under both releases), LatWeirCulverts p01 (0.0032 under both), BaldEagleDamBrk p04 (0.015 under
7.0.2) and p05 (0.79 under 7.0.2). 3Reach_with_Lat p01 is bitwise in the parity configuration.

**Derived cases.** 66 further 6.6 natives, 15 of them with output at every step, were made from LatMultXS p01, LatWeirCulverts p01, Overflow p01
and similar public plans by changing one input at a time: crest shape, receiving level, ineffective areas,
diversion curves, gate schedules, tidal boundaries, exponents, warm-up and time weighting. In the parity
configuration 64 are L2 or better, 34 of them bitwise files; in the default configuration 52. The two
parity misses are both starts of sections with several ineffective-area levels, described below.

**HEC-RAS 7.0.2 is unchanged.** The 50 public 1D plans of the 7.0.2 regression set that solve give the
same bytes in every dataset (11,386) before and after this work, apart from the text that states the
engine's own run time. BaldEagle p03, p06, p18 and p19 give byte-identical 2D files under both rule sets.

### What stays open for 1D plans under the 6.6 rule set

- **BaldEagleDamBrk p04.** Every section is bitwise for 7,142 of 15,120 steps. Then one float32 step of
  stage moves the flow over a nearly drowned lateral weir. Moving one section by one float32 step in our
  own run changes its result by the same 0.015, so the flow limit is below what this plan resolves.
- **Several ineffective-area levels at the start.** The start profile keeps the highest level range that
  holds a solution, and 6.6 sometimes keeps a lower one. One derived case misses by 1.1 ft, another by
  0.015 ft in one dataset. No stock plan does.
- **Plans that do not converge.** When the last digit of a stage decides whether a step converges, the
  engine and 6.6 can take different paths, and so can two of the engine's own solvers. Compare the
  `Maximum WSEL Error` of the plan with its tolerance before reading a difference as an error.
- **Breaches** of an inline structure, and the gate forms of the BaldEagleDamBrk breach plans, keep their
  opt-ins. With them all eight breach plans run and stay within 0.0041 ft; only p08 meets the flow limit.
- **Lateral gates beside culverts** (Beav_Lateral p01) keep `geometry.lateral_gate_and_culvert`: 0.0026 ft
  and 0.0015 relative flow.
- **Refused:** Overflow p05 (a storage area behind the structure), ModPulsRoutingTes p03 (a hydrologic
  routing reach), Mannings p02 (its gate control), Muncie p01, BaldEDmbrk p01 and L40_Levee p06 (their
  breach controls), every finite-volume 1D plan and every coupled 1D + 2D plan.
- **No 6.6 reference:** Ungaged_area p02 and UnsteadyEncroachment p03 end in HEC-RAS 6.6 without a result
  file, and ROCK_TEST p02 ran out of memory.

## 6.6 references and sources

- Chippewa_2D references (HEC-RAS 6.6 September 2024, one core, RAS Commander): `fixed_norain`,
  `adapt_norain`, `fixed_rain`, `adapt_rain`, built by `rain-refs/scripts/make_rain_refs.py 6.6`
  (outside the repository). Every case is L2 under the 6.6 rule set with the 6.6 Intel math
  library: water surface within 6.1e-5 ft (one float32 ulp), flows within 1e-7 relative, volume
  error as native.
- BaldEagleCrkMulti2D p18 and p19, breach disabled (HEC-RAS 6.6, one core, RAS Commander), built by
  `rain-refs/scripts/make_refs66.py` (outside the repository) with matching 7.0.2 runs. DW is L2:
  p18 117/202 and p19 106/136 datasets bitwise, water surface within one float32 ulp. Native 6.6
  and native 7.0.2 agree on these plans to one ulp.
- SWE-ELM: native 6.6 differs from 6.7 Beta 4, 6.7 Beta 5, 7.0, 7.0.1 and 7.0.2 (which agree with
  each other) from the first step: 230 of 395 moving Chippewa face velocities, 1 to 53 float32
  ulps, growing to 0.24 ft. With the SWE-ELM rules above and MKL 2021.3 (the 6.6 release), every
  face velocity and water surface bit of Chippewa_2D p02 matches native 6.6, over a 2-hour
  per-step run and over the full event. With the oneMKL 2026 runtime the engine ships, the
  per-step run keeps water surface bitwise (9 face velocities within 7.5e-9 ft/s), but PARDISO's
  last-bit differences grow over the full Chippewa event to 0.18 ft. BaldEagle p19 is within
  0.0065 ft (0.0037 ft with MKL 2021.3). 7.0.2 SWE-ELM results are unchanged (bitwise).
