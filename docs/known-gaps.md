# Known gaps (0.1.1-exp)

The engine refuses any plan feature it cannot reproduce, **before any output is written**. A refused
plan exits with code 3, and `fast-unsteady capabilities <PLAN_HDF>` lists every refusal with a
stable key, a short detail and the planned phase. Run that plan with official HEC-RAS.

The refusal policy is default-deny: a plan group, boundary-condition type or option the engine does
not recognize is refused even if it has no specific key below.

## Major gaps

| Key | Meaning |
|---|---|
| `ruleset.hecras_6_6` | The plan was compiled by HEC-RAS 6.6. The 6.6 rule set covers 2D-only plans and is not yet qualified; it is refused unless `--allow-unqualified-ruleset` is given, and 1D and coupled plans always refuse it. See [rulesets.md](rulesets.md). Releases other than 7.0.x and 6.6 fail bundle validation. |
| `plan.breach` | Dam or levee breach data is present and active. Breach is not supported. Plans with breach disabled may run. |
| `event.meteorology` | Meteorology other than gridded period-cumulative precipitation in inches, or gridded precipitation in a plan without 2D flow areas. |
| `event.2d_rainfall` | 2D gridded rainfall without infiltration. L2 against HEC-RAS 7.0.2 on Chippewa_2D (water surface bitwise); refused by default until more plans qualify. `--allow-unqualified-feature event.2d_rainfall` admits it for qualification runs. |
| `plan.2d_equation_set` | SWE-LIA, a missing or unknown 2D equation set, mixed per-area equation sets, and SWE-ELM coupled to 1D reaches. Supported: diffusion wave, and SWE-ELM in 2D-only plans. |
| `geometry.2d_multiple_areas` | More than one 2D flow area. The one exception is the qualified form: exactly two diffusion-wave areas in a 2D-only plan, joined only by SA/2D connections between different areas. |
| `route.model_rejected` | The plan passed the first checks but its model is outside the qualified forms. Example: two areas joined by a connection other than the qualified SA/2D Dam (ogee crest, approach ratio 0.6, one sluice gate group, no culverts). |
| `geometry.same_mesh_connection` | An SA/2D connection whose upstream and downstream sides are the same 2D area (a weir, dam or levee inside one mesh). Every such connection is refused for now. The detail names the connection and each property outside the qualified form: routing type 1 (weir/gate/culverts) with no rating-curve family; overflow through the 2D equations (`Use 2D for Overflow`); a broad-crested or ogee crest; at most one sluice gate group; no culverts, breach, override HW/TW connectivity or velocity transfer into 2D; a 2D-only diffusion-wave plan. A connection in the qualified form is reported as pending admission. Weir-equation overflow and bridge mode are later, separate gates. |
| `plan.2d_adaptive_time_step` | Courant-controlled 2D time stepping on 2D-only plans. Every dataset bitwise against HEC-RAS 7.0.2 on Chippewa_2D without rain except one float32 ulp in one face of the summary `Maximum Face Courant` record; with rain, residual diagnostics after convergence differ at about 1e-10. Refused by default; `--allow-unqualified-feature plan.2d_adaptive_time_step` admits it for qualification runs. Plans with connections refuse it. |
| `plan.2d_matrix_solver` | 2D matrix solvers other than PARDISO (for example the iterative solvers). |
| `plan.2d_with_fv1d` | 2D areas combined with the 1D finite-volume method. |
| `structure.lateral_to_2d` | 1D-to-2D lateral structures outside the qualified lateral-weir form, or with active breach data. |
| `geometry.pipe_networks` | Pipe networks (out of scope). |
| `geometry.2d_infiltration` | 2D infiltration outside the qualified form. Qualified: an SCS curve-number layer (exactly the native per-cell datasets and the single `SCS Initial Loss Reset Time` property) on a 2D-only diffusion-wave plan with one 2D area, a fixed step and gridded rainfall; L2 against HEC-RAS 7.0.2 on Chippewa_2D: water surface, flow, infiltration, precipitation and Precip Excess bitwise; `Cell Cumulative Excess Depth` differs by at most 1.95e-17 in (from the first rain step, 14 to 246 of 42,834 values), only where native excess is exactly 0. Because gridded rainfall is itself refused by default, such plans run only with `--allow-unqualified-feature event.2d_rainfall`. See [2d-infiltration.md](2d-infiltration.md). |
| `geometry.2d_infiltration_deficit_constant`, `geometry.2d_infiltration_green_ampt` | 2D deficit-and-constant and Green-Ampt infiltration layers. |
| `geometry.2d_percent_impervious` | 2D percent-impervious layers. |
| `geometry.2d_ic_points`, `ic.2d_startup_mode` | 2D initial-condition points and 2D startup modes other than the qualified ones. |
| `geometry.2d_ineffective_areas` | 2D ineffective flow areas. |
| `ic.restart_file` | Restart starts are qualified for 1D finite-difference plans when a HEC-RAS 7.0.2 Windows restart file is staged beside the bundle (Rio Grande de Manati p03 and p06 are whole-file L1). This key refuses a restart file that is missing, is not beside the bundle, or is not in the 7.0.2 Windows format. On every other path (1D finite volume, 2D, coupled 1D + 2D), a restart start is refused as `route.unqualified_feature`. |
| `plan.1d_methodology`, `plan.theta`, `plan.window`, `plan.friction_slope_method` | 1D methods and options outside the qualified set. |
| `plan.hdf_write_warmup` | Writing warm-up steps to the HDF in finite-volume plans. |
| `route.backend_unavailable` | The build has no linear solver for the plan (only possible in custom builds without the `faer` or `mkl-link` features). |

## Structure and boundary-condition gaps

Specific structure and boundary forms that have not been qualified are refused with keys in these
families. The detail text names the structure and the unsupported option.

| Family | Examples |
|---|---|
| `geometry.*` | `geometry.structures`, `geometry.inline_structure`, `geometry.river_crossings`, `geometry.pump_station`, `geometry.storage_areas`, `geometry.sa_2d_connections`, `geometry.preissmann_slot` |
| `structure.*` | lateral weir, culvert and gate variants (`structure.lateral_culvert_*`, `structure.lateral_gate_*`), storage-area culvert and gate variants (`structure.storage_culvert_*`, `structure.storage_gate_flow`), weir crest and submergence variants |
| `bc.*` | boundary types and forms outside the qualified set: `bc.navigation_dam`, `bc.operation_rules`, `bc.gate_control`, `bc.interior`, `bc.nested`, irregular or offset hydrographs, unknown datasets |
| `ic.*` | initial-condition forms such as `ic.prescribed_internal_stage`, `ic.storage_stage`, `ic.zero_flow` |
| `event.*`, `plan.*`, `geometry.*` `unknown_group` | Any plan, event or geometry group the engine does not recognize |

## Solvers and platforms

- **faer** (`--solver faer`) is not bitwise against HEC-RAS on SWE-ELM and some 1D finite-volume
  plans. It misses L2 on SWE-ELM Chippewa p02 and on the 1D finite-volume river-crossing plans. Use the
  default oneMKL solver for exact comparisons.
- **Linux** builds are experimental. Only the 1D finite-difference engine with pure-Rust math has a
  Linux qualification (bitwise equal to the Windows result on four plans).
- **HEC-RAS Intel math library** (`FAST_UNSTEADY_INTEL_LIBM`) is Windows-only and uses the file from
  the user's own HEC-RAS 7.0.2 installation. Without it, 1D and 2D results can differ from native;
  `--require-intel-libm` refuses such runs ([libm](libm.md)).
- SWE-ELM runs one worker thread by default. `--threads N` is opt-in; on the qualified SWE-ELM plans
  every thread count above 1 was slower
  ([benchmark](benchmarks/2026-12-04-thread-scaling.md)).

## Reporting a gap

Open an issue with the output of `fast-unsteady capabilities` for the plan and, if the model is
public, where to obtain it. Do not attach confidential model data.
