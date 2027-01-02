//! `fast-unsteady`: command-line driver.
//!
//! Exit codes: 0 success; 1 I/O or runtime error; 2 invalid input (a command-line usage error,
//! a value an environment switch does not accept, or an invalid or incomplete bundle); 3 refused
//! (an unsupported plan feature; nothing was written); 4 completed with omitted outputs (the plan
//! requests outputs the engine does not produce; see `fast_unsteady_bundle::omitted_outputs`).

// The engine-report `json!` object is large enough to need a higher recursion limit.
#![recursion_limit = "256"]

mod accuracy_tier;
mod advise;
mod all_solvers;
mod dag;
mod describe;
mod dispatch;
mod dss_out;
mod early_check;
mod ensemble;
#[cfg(test)]
mod flag_policy;
mod memory;
mod mode2;
mod opt_in_hints;
mod profile;
mod provenance;
mod request;
mod run_with_warning;
mod solver_env;
mod timing;
mod withdrawn;

use dispatch::Route;
use fast_unsteady_2d::RuleSwitches;
use fast_unsteady_2d::dw::DwOptIns;
use fast_unsteady_2d::route::admission::{Gate, GateSet};
use fast_unsteady_2d::route::{
    Backend, Engine as Engine2d, ExecutionTarget, LinearMethod, PhysicsMode,
};
use fast_unsteady_2d::step_stats;
use fast_unsteady_bundle::capability::{
    self, Admissions, CENTERLINE_GATE_KEY, CapabilityReport, Feature, Forms, GATE_AND_CULVERT_KEY,
    POOL_NETWORK_KEY, REACH_PUMP_KEY, Support,
};
use fast_unsteady_bundle::node_index;
use fast_unsteady_bundle::omitted_outputs::{self, OmittedOutputs, RestartWritten};
use fast_unsteady_bundle::ruleset::{self, RuleSet};
use fast_unsteady_bundle::{Bundle, BundleError, OpenOptions, RUN_PRODUCT_GROUPS};
use fast_unsteady_fd1d::{LateralWeirSwitches, engine::Engine, libm, model::Model, report};
use fast_unsteady_fv1d::plan::PlanResult;
use fast_unsteady_linalg::settings;
use fast_unsteady_results::{
    PLACEHOLDER_SOLUTION, PRODUCER, computed_1d_through, placeholder_1d_through,
};
use provenance::RunProvenance;
use request::{RunRequest, Stop};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

/// The `libm` block of the solve report. `two_d_pow` is present on 2D routes only.
fn libm_report(source: &libm::PowfSource, two_d: Option<&libm::PowfSource>) -> serde_json::Value {
    let mut report = json!({
        "unsteady_friction_powf": source,
        "steady_conveyance_powf": "fixed_two_thirds",
        "steady_other_powf": "f64_promoted",
    });
    if let Some(two_d) = two_d {
        report["two_d_pow"] = json!(two_d);
    }
    report
}

/// The report fields that would use Rust math although `--require-intel-libm` asks for Intel.
fn missing_intel_libm(
    friction: &libm::PowfSource,
    two_d: Option<&libm::PowfSource>,
) -> Vec<&'static str> {
    let mut missing = Vec::new();
    if *friction == libm::PowfSource::Rust {
        missing.push("unsteady_friction_powf");
    }
    if two_d == Some(&libm::PowfSource::Rust) {
        missing.push("two_d_pow");
    }
    missing
}

fn intel_libm_detail(missing: &[&str]) -> String {
    format!(
        "--require-intel-libm: {} would use Rust math; set FAST_UNSTEADY_INTEL_LIBM to the \
         x64\\libmmd.dll shipped with HEC-RAS 7.0.2 (Windows only)",
        missing.join(" and ")
    )
}

/// `--require-intel-libm` refusal: nothing was written.
fn intel_libm_refused(libm: &serde_json::Value, missing: &[&str]) -> ExitCode {
    print(&json!({
        "schema": "fast-unsteady-solve/v1",
        "verdict": "refused",
        "output_written": false,
        "libm": libm,
        "refusals": [{
            "key": "libm.intel_required",
            "detail": intel_libm_detail(missing),
            "support": "refused",
            "planned": "unknown",
        }],
    }));
    ExitCode::from(3)
}

/// One-line warning for a 2D route on Windows that runs on Rust `pow`/`powf`.
fn rust_2d_pow_warning(windows: bool, two_d: Option<&libm::PowfSource>) -> Option<&'static str> {
    (windows && two_d == Some(&libm::PowfSource::Rust)).then_some(
        "fast-unsteady: warning: the 2D engine uses Rust pow/powf because the Intel libm is not \
         loaded, so results can differ from native HEC-RAS 7.0.2; set FAST_UNSTEADY_INTEL_LIBM \
         (docs/libm.md)",
    )
}

/// Solve-report provenance of a default admission through the rain/Courant qualified form:
/// the `route::admitted` switch, the rule set, the admitted form and its qualification
/// evidence. `null` when the plan was not admitted that way. Report only; no HDF change.
fn qualified_form_report(
    admission: Option<fast_unsteady_2d::route::QualifiedAdmission>,
) -> serde_json::Value {
    admission.map_or(serde_json::Value::Null, |a| {
        json!({
            "switch": format!("route::admitted::{}", a.switch),
            "rule_set": a.rule_set,
            "form": a.form,
            "evidence": a.evidence,
        })
    })
}

const USAGE: &str = "\
ras-commander-fast-unsteady (1D finite difference, 1D finite volume, 2D diffusion wave and
SWE-ELM, and 1D finite difference coupled to 2D diffusion wave)

USAGE:
  fast-unsteady --help | --version
  fast-unsteady inspect <PLAN_HDF> [--x XNN] [--x-from-sibling-plan]
      Open the pre-solve bundle (<project>.p##.tmp.hdf, or a completed <project>.p##.hdf),
      validate it, identify the .b## and .x## sidecars and print a JSON report.
  fast-unsteady capabilities <PLAN_HDF> [--x XNN] [--x-from-sibling-plan] [--ruleset 6.6|7.0] [--allow-unqualified-ruleset]
        [--all-solvers | --solver auto|direct|mkl|faer|amg|gpu-amg|gpu-amg-vram]
        [--allow-unqualified-feature KEY]... [--qualified-only] [--no-opt-in-hints]
      Classify every plan feature as supported or refused (JSON). Exit 3 when refused. Exit 4
      when the plan is supported but requests outputs the engine does not produce (a restart or
      initial-conditions file, a DSS record without a writer, Write Detailed, Computation Level
      Output, additional HDF output variables, the unsteady encroachment analysis); the report's
      omitted_outputs record lists them (docs/omitted-outputs.md).
      --all-solvers opens the bundle once. Its JSON schema is fast-unsteady-solver-matrix/v1
      with ruleset, prepared_by, plan_summary, solvers and recommended. Each solver row has
      status (supported, supported_with_opt_in or refused), opt_in_keys, plain_reason, reason_key,
      available_on_host, unavailable_reason, qualified, route, threading (single, multi or device),
      max_threads and the individual exit_code and diagnostics.
      Exit 0 when any available solver can run the plan, including with the listed opt-ins.
      Exit 3 with the full matrix if none can. Input and bundle errors retain their usual codes.
      Do not combine with --solver. In matrix mode --allow-unqualified KEY and --allow-experimental KEY
      are aliases for --allow-unqualified-feature KEY. Each requires one explicit feature key.
      recommended is null or a solver and a hint of at most 10 words
      based on plan and host facts. Prefer supported over opt-in and skip unavailable solvers.
      Prefer Intel MKL for 1D and coupled plans, Pure Rust for 2D-only plans below 8,000 cells and for
      standalone diffusion wave, and GPU for standalone diffusion wave from 292,000 cells.
      See docs/all-solvers.md.
      --solver names the FV 1D backend a later solve will use, so a plan that backend rejects
      (such as a stage hydrograph on faer without its key) is refused here too. Both commands
      refuse a plan whose route, solver or structures cannot apply a requested correction.
      The report names the HEC-RAS rule set (ruleset): 7.0 for HEC-RAS 7.0.x bundles, 6.6
      for HEC-RAS 6.6 bundles. --ruleset names the rules instead, for a bundle written by any
      release (7.0.2 and 7.0.1 mean 7.0). The result is then unqualified, and the report says so.
      The 6.6 rule set covers 1D finite-difference plans and 2D-only plans; finite-volume 1D and coupled 1D + 2D plans are refused. 1D finite difference and 2D
      diffusion wave are qualified; SWE-ELM is qualified in the HEC-RAS 6.6 build only (oneMKL
      2021.3). Elsewhere
      a 6.6 SWE-ELM plan is refused unless --allow-unqualified-ruleset is given, and the
      report then records HEC-RAS 6.6 (unqualified).
      A plan that needs a feature nobody has compared with HEC-RAS, or that matched in the few
      runs compared, runs without a key: the report's run_with_warning list and a warning on
      stderr name the feature and what is known of it, and the results are marked unqualified. A
      feature that a comparison showed to differ from HEC-RAS stops the plan; the hint says what
      differs and which key runs it anyway. Keys that choose a solver, a rule or another physics
      are never taken by themselves. --qualified-only refuses the features not qualified too,
      unless their key is given (docs/known-gaps.md).
      Gridded rainfall and Courant stepping are qualified on 2D-only
      diffusion-wave plans with one 2D area, no storage areas and no structures other than
      connections inside the area with one prescribed sluice gate group and overflow through
      the mesh. Such a gated connection runs by default without rain or Courant stepping too.
      So does a connection without gates or culverts that overflows through the mesh or by the
      weir equation, on a HEC-RAS 7.0 diffusion-wave plan with one 2D area, on a fixed step or
      with Courant stepping from the start of the run (docs/same-mesh-connections.md).
      --allow-unqualified-feature KEY admits one unqualified 2D-only feature for a
      qualification run (solve --help lists every KEY): event.2d_rainfall, plan.2d_adaptive_time_step,
      geometry.same_mesh_experimental (same-mesh SA/2D routing outside the default form) or
      plan.breach. A breach of a connection inside one 2D area or from a storage area into it
      needs no plan.breach on a fixed-step HEC-RAS 7.0 diffusion-wave plan without 1D reaches or
      precipitation, on a CPU solver; a connection outside the default form needs its own key.
      On a finite-difference 1D plan, plan.breach admits breaches of inline structures (piping or
      overtopping) and of lateral weirs into a storage area (overtopping). On a coupled 1D + 2D
      diffusion-wave plan it admits one breach of a lateral weir into the 2D area. On a 1D plan,
      structure.inline_gate_centerline admits inline gates with opening-centerline head.
      plan.weir_submergence_decay_exponent admits a non-default 1D-2D weir submergence decay
      exponent on a 2D-only diffusion-wave plan whose SA/2D connections all route overflow
      through mesh faces (Use 2D for Overflow) or join a storage area to a 2D area by the
      level-pool coupling; crest and breach submergence factors are raised to the exponent.
      With geometry.same_mesh_experimental, the Geometry/Connections names and polylines of the
      admitted connections are accepted, and an area precipitation record may run beside them.
      geometry.same_mesh_crest_above_last_knot reads a stepped same-mesh crest face above its
      last table knot (area grows by the face width, wetted perimeter held) where a SWE-ELM or
      HEC-RAS 6.6 run would stop. HEC-RAS 7.0 diffusion-wave plans do so without a key.
      bc.2d_precipitation_hydrograph admits a single area-wide precipitation record on a
      US customary 2D diffusion-wave plan for qualification, beside the SCS curve-number layer
      and Courant-controlled stepping.
      ic.2d_startup_mode enables standalone diffusion-wave restart replay.
      restart.write_time_name uses the previous date and 2400 for a 1D restart at midnight.
      On a finite-difference 1D plan, geometry.modified_puls_experimental admits a Modified Puls
      routing reach, which is not natively qualified.
      The capability report lists the same-mesh, breach and Modified Puls paths in
      unqualified_features_used when admitted. A gate key (geometry.coupled_bridges,
      geometry.direct_1d_2d_interface, plan.2d_with_fv1d, geometry.2d_infiltration.courant,
       geometry.2d_percent_impervious.courant, event.2d_rainfall.straddling_step or
       geometry.2d_infiltration_deficit_constant or geometry.2d_infiltration_green_ampt) waives
       only the refusals tagged with it, and
       only once the route behind it is built; until then it is accepted and changes nothing.
       The curve-number and percent-impervious layers run under Courant stepping by default, so
       the two .courant gate keys change nothing. FAST_UNSTEADY_CN_ROUNDING_NATIVE=1 takes
       other rounding forms of the 2D curve-number loss (docs/2d-infiltration.md).
       --cn-loss-mode linux (or FAST_UNSTEADY_CN_LOSS_DIVIDES=1) rounds its rate as the Linux
       build of HEC-RAS 7.0.2 does, for a comparison with a result of that build.
      plan.2d_with_fv1d admits one fixed-step, theta-one finite-volume reach connected
      to one diffusion-wave area by plain broad-crested lateral weirs. The route is unqualified.
      The 2D-only diffusion-wave route writes calibration-region output by default;
      geometry.calibration_region_output.2d_diffusion_wave is still accepted and changes nothing.
      geometry.calibration_region_output.2d_swe_elm permits the fixed-step SWE-ELM writer
      (beside storage and same-mesh connections, not two-mesh links) and marks the output
      unqualified.
      geometry.pool_network admits, for a qualification run, a finite-difference 1D plan with
      river crossings beside several lateral weirs into storage areas, with any inline structures
      and linear-routing connections between the storage areas. The capability report lists it in
      unqualified_features_used when admitted. geometry.lateral_gate_and_culvert does the same
      for one lateral structure that carries both gates and a culvert, and geometry.reach_pump
      for a pump from a cross section to a cross section beside an inline structure. A circular
      culvert group or one prescribed, invert-referenced sluice-gate group beside a plain lateral
      weir into one diffusion-wave area runs by default; structure.lateral_culvert_to_2d and
      structure.lateral_gate_to_2d admit them on the other lateral routes (several 2D areas),
      where the run is unqualified.
      FAST_UNSTEADY_COURANT_ACCEPT_NATIVE=1 makes Courant runs climb one ladder rung higher and
      write output rows under our row rule (assumptions, checked against HEC-RAS 7.0.2 results),
      and refuses Courant bounds that HEC-RAS 7.0.2 did not run. It is the default on a Courant
      plan with a connection inside one 2D area (0 turns it off). Such a run then stops before a
      step of 0.288 s or less (exit 3, nothing written): the row rule is not confirmed there. The
      key plan.2d_adaptive_time_step.short_step runs it, marked unqualified, and
      plan.2d_adaptive_time_step does not; without the switch the key changes nothing. With the
      switch on, every 2D plan is refused (exit 3) if one of
      FAST_UNSTEADY_2D_COURANT_FACE_VELOCITY, FAST_UNSTEADY_2D_COURANT_STEP_FROM_HOURS or
      FAST_UNSTEADY_2D_COURANT_LADDER_EDGES is 1; the refusal key names both switches.
      Two diffusion-wave rules are off unless asked for (static-confirmed, ungraded: no HEC-RAS
      result has been compared). --allow-unqualified-feature native_iteration_cap limits each
      step to 2D Maximum Iterations + 1 solves and accepts the step there. A plan with a gated
      same-mesh connection is refused when it is on.
      --allow-unqualified-feature dw.native_partial_structure_seeds also seeds later local
      re-solve grids with internal-structure cells. Each is listed in unqualified_features_used;
      other engines ignore them.
      --allow-unqualified-feature structure.bridge_curve_memory (FD 1D, assumption) keeps each
      rated crossing's submerged curve index across lookups.
      --allow-unqualified-feature geometry.2d_bridges admits mode-32 SA/2D bridges (rating-curve
      drag on the bridge faces) inside one fixed-step 2D-only area, marked unqualified. The
      6.6 rules require this key and diffusion wave, counting shared cells in both approach
      stages. The 7.0 rules refuse shared cells and also support SWE-ELM (docs/2d-bridges.md).
      --allow-unqualified-feature geometry.2d_ic_points raises cells to initial-condition point
      levels on 2D-only diffusion wave and refuses a level below the area's starting level.
      --x-from-sibling-plan admits an .x## execution sidecar written by a sibling plan on the
      same geometry (relaxing only the execution sidecar's Line 3 plan short-ID match). The
      boundary sidecar (.b##) short ID, the .x## release header, Section - Arrays Sizes, and
      strict geometry and schematic cross-checks (NODE2IBC schematic count, River/Reach/RS
      cross-section ordering, storage/2D areas, structures, connections, pump stations,
      junctions, gate groups, no ungaged NODE 7 or rule-gate mismatch) remain strictly enforced.
      When sibling reuse occurs, both the plan's short ID and the sibling .x## short ID are
      recorded in the JSON reports and result provenance, and the run is marked unqualified
      (execution_sidecar.sibling_plan).
      Opt-in hints: when the plan is refused, capabilities assesses it again with the opt-in
      keys not already given and names, for each refusal one of them admits, the key that does
      (the refused feature's opt_in_keys and the report's opt_in block: keys, flags, the verdict
      with them and the refusals no key admits), with one stderr hint line each. The verdict and
      exit code stay those of the flags given; the keys run unqualified. --no-opt-in-hints skips
      the extra assessments.
  fast-unsteady solve <PLAN_HDF> --out <RESULT_HDF> [--ic-oracle <NATIVE_HDF>] [--solver auto|direct|mkl|faer|amg|gpu-amg|gpu-amg-vram] [--threads N] [--x XNN] [--x-from-sibling-plan]
        [--rust-mode strict] [--spd-cache-mb N] [--ruleset 6.6|7.0] [--allow-unqualified-ruleset] [--require-intel-libm]
        [--qualified-only] [--no-opt-in-hints] [--no-dss]
        [--allow-unqualified-feature KEY]... [--linear-solver auto|direct] [--faer-threads N]
        [--cn-loss-mode windows|linux]
        [--rain-scale X] [--correct-face-courant-record] [--correct-bc-withdrawal-volume]
        [--correct-si-swe-gravity] [--correct-drying-cell-mass] [--correct-bc-node-index]
        [--follow-ras-exactly]
        [--progress] [--stop-after-hours HOURS]
        [--experimental-first-row-rule]
      KEY is one of:
      event.2d_rainfall, plan.2d_adaptive_time_step, plan.breach, geometry.same_mesh_experimental,
      geometry.coupled_bridges, geometry.direct_1d_2d_interface, plan.2d_equation_set,
      geometry.2d_infiltration.courant, geometry.2d_percent_impervious.courant,
      event.2d_rainfall.straddling_step, geometry.2d_infiltration_deficit_constant,
      plan.2d_with_fv1d, geometry.calibration_region_output.2d_diffusion_wave,
      geometry.2d_infiltration.swe_elm, geometry.calibration_region_output.2d_swe_elm,
      bc.2d_normal_depth.swe_elm, solver.nepin_face, geometry.2d_multiple_areas,
      geometry.2d_infiltration_green_ampt, ic.prior_ws, geometry.coupled_2d_multiple_areas,
      structure.lateral_culvert_to_2d, structure.lateral_gate_to_2d, geometry.2d_bridges,
      bc.2d_internal_line, geometry.pool_network, geometry.lateral_gate_and_culvert,
      geometry.reach_pump, structure.inline_gate_centerline, native_iteration_cap,
      dw.native_partial_structure_seeds, geometry.modified_puls_experimental,
      structure.bridge_curve_memory, structure.inline_ic_native, structure.inline_gate_regimes,
      geometry.2d_ic_points, plan.2d_adaptive_time_step.short_step,
      bc.2d_precipitation_hydrograph, ic.2d_startup_mode, restart.write_time_name,
      plan.weir_submergence_decay_exponent, geometry.same_mesh_crest_above_last_knot,
      solver.gpu_dw_vram, solver.gpu_swe, solver.amg_swe_elm, solver.faer_fv_stage,
      solver.fenchel_gate, solver.strict_volume, solver.dw_local_substep,
      run.slab_checkpoint, plan.2d_advanced_convergence, event.wind,
      physics.ras2025_explicit.infiltration, physics.swe_hll_tsg, physics.swe_sx,
      physics.ras2025_explicit,
      physics.ras2025_explicit.first_step_dry_rain; see docs/known-gaps.md for defaults.
      solver.dw_local_substep is experimental, NOT HEC-RAS parity. With the explicit key,
      FAST_UNSTEADY_DW_LOCAL_TOL_FT (0.003), FAST_UNSTEADY_DW_LOCAL_M (8),
      FAST_UNSTEADY_DW_LOCAL_RINGS (2), FAST_UNSTEADY_DW_LOCAL_MAX_FRACTION (0.05) and
      FAST_UNSTEADY_DW_LOCAL_ESTIMATOR (stage or hydraulic, default stage) tune standalone DW refinement.
      FAST_UNSTEADY_DW_LOCAL_CONVERGENCE selects roundoff (default) or volume.
      FAST_UNSTEADY_DW_LOCAL_FULL_CLOSURE defaults to 1 for whole-mesh balance. Set to 0 for patch balance.
      FAST_UNSTEADY_DW_LOCAL_CUT_GUARD selects full (default), wet_dry or off.
      FAST_UNSTEADY_DW_LOCAL_CUT_ACTION selects drop (default) or keep after a cut cannot be cleared.
      Reduced guards and keep are diagnostic only. They can admit physically inconsistent transfers.
      Refuse unsupported features before writing anything; otherwise run the engine the
      plan content selects (FD 1D, FV 1D, 2D DW, 2D SWE-ELM, or FD 1D + 2D DW) and write a
      native-layout Results tree. --solver picks the sparse linear solver for FV 1D, 2D, and
      FD 1D plans that select the PARDISO solver: mkl (oneMKL PARDISO, the L1 proof solver) or
      faer (not bitwise on SWE-ELM and some FV plans, see the README). The default is faer on a
      standalone 2D diffusion-wave plan, with the threads of --threads, and mkl elsewhere. A
      build without one of them falls back to the other and says so. --solver auto
      selects CPU faer directly when built in for 2D-only plans with fewer than 8,000
      physical cells across all areas. Otherwise it uses the usual defaults. Explicit
      GPU requests are unaffected. --backend and
      --fv-backend are deprecated aliases of --solver. engine_report.solver records the
      solver that ran and engine_report.solver_choice why. engine_report.accuracy_tier is
      the tier the qualification table records for this route, solver and platform (L1, L2,
      or unqualified; unqualified also when an unqualified feature was used, or when the plan
      uses a feature the graded rows of that entry do not cover, which
      engine_report.accuracy_tier_cap names with the reason), with
      engine_report.accuracy_tier_evidence citing the evidence by SHA-256. --rust-mode strict
      is the default (turbo is not in this build).
      FV downstream stage hydrographs on faer require --allow-unqualified-feature
      solver.faer_fv_stage (scalar arithmetic, no native grade).
      --solver amg and --solver gpu-amg are experimental. CPU AMG runs on diffusion wave
      and FD lateral diffusion wave. Standalone SWE-ELM needs --allow-unqualified-feature
      solver.amg_swe_elm (prior 0.371 ft stage error). gpu-amg also runs the 2D systems of
      direct and FV lateral routes. SWE-ELM, SWE-LIA and coupled SWE-ELM require
      --allow-unqualified-feature solver.gpu_swe with gpu-amg. Their physics and 1D
      solves stay on the host. Pure 1D routes refuse AMG. Hybrid systems of
      at least min_n unknowns (default 4096) are solved on the GPU by a plugin loaded at run
      time (libfast_unsteady_gpu_agmg; FAST_UNSTEADY_GPU_AMG_LIB names it), smaller systems by
      the CPU AMG solver. A GPU failure, a solve that misses the tolerance included, ends the
      run; nothing falls back. gpu-amg needs a build with the gpu-amg feature and is otherwise
      refused (route.backend_unavailable). Settings come from FAST_UNSTEADY_AMG_{TOL,MAX_ITERS,
      THREADS,PAR_MIN_N,SMOOTHER,V_FP32,CHEB_DEGREE,CHEB_RATIO} and FAST_UNSTEADY_GPU_AMG_{TOL,MAX_ITERS,
      MIN_N,DEVICE,CYCLE,FP64,V_FP32,PRECISION,FREEZE_STEPS,MAX_VRAM_MB,HOST_THREADS,SETUP} plus FAST_UNSTEADY_GPU_POD_K
      and FAST_UNSTEADY_GPU_VRAM_ACTIVE; a value that cannot be used is refused (solver.setting_invalid) and never
      replaced by a default. The GPU solver accepts a solve when its squared residual is within
      1.05 times the squared tolerance, a residual up to 1.0247 times the tolerance. The
      VRAM-resident diffusion-wave path is experimental and unqualified: it runs only as
      --solver gpu-amg-vram together with --allow-unqualified-feature solver.gpu_dw_vram, on a
      standalone fixed-step or Courant-stepping diffusion-wave plan, and is otherwise refused
      (solver.vram_resident_unavailable): with --solver amg or gpu-amg,
      FAST_UNSTEADY_GPU_DW_VRAM set to anything but 0, false or off stays such a refusal, and
      the variable alone never selects it (0, false or off disables even the explicit solver).
      The VRAM-resident SWE-ELM / SWE-LIA engine is experimental too: --solver gpu-amg-vram
      together with --allow-unqualified-feature solver.gpu_swe (or FAST_UNSTEADY_GPU_SWE=1) steps a
      standalone single-area SWE plan on the device. Coriolis, uniform wind, bridge drag
      and face outputs need the corresponding plugin extensions. Changing mesh crests
      require fu_gpu_swe_set_cut_faces. The resident SWE engine requires 7.0 rules.
      Without an AMG solver none of these variables is read. engine_report.solver names the
      solver that ran (gpu-amg with no GPU solve reports amg), solver_requested the one asked
      for, and the amg and gpu_amg blocks the settings in force and the solve counts.
      Benchmark primitives (all routes: 1D FD, 1D FV, 2D DW, 2D SWE-ELM/LIA, and coupled 1D/2D):
      --stop-after-hours HOURS (or FAST_UNSTEADY_STOP_AFTER_HOURS when the flag is omitted) ends
      the simulation cleanly at the first computation step reaching or exceeding t0 + HOURS*3600
      and writes a valid result HDF and JSON report (recording truncated_hours and marking the run
      unqualified with run.truncated_window). Values <= 0, NaN or Inf exit 2; a plan whose
      simulation window is shorter than HOURS is refused fail-closed (exit 3,
      run.stop_after_hours_exceeds_window, nothing written).
      --progress prints phased JSON progress lines to stderr across read, setup (with warmup
      marked), solve, and write (with write_fraction during HDF5 encoding), guaranteed at least
      once per second in every phase (schema fast-unsteady-progress/v1), leaving stdout clean for
      the final JSON receipt. The results are bit-for-bit identical with and without it.
      FAST_UNSTEADY_PROGRESS=1 prints steps, simulated hours and ms per step to stderr about
      once a minute. Every solve JSON report includes additive timings (read_s, setup_s, solve_s,
      write_s, total_s; null when a phase cannot be measured), memory (peak_rss_bytes,
      peak_device_bytes), threads, device, execution_backend (cpu, cpu_delegated, hybrid or gpu),
      device_note, gpu_delegation and truncated_hours fields.
      --spd-cache-mb sets the per-thread byte budget of the SPD pattern cache (0: off).
      --ic-oracle applies to FD 1D only. --threads N gives SWE-ELM plans N workers for their
      face loops, and standalone 2D diffusion-wave plans N threads for their face, cell and
      row loops (default 1); the result is bitwise the one-thread result. The same holds for
      --physics ras2025-explicit, whose cell and face loops take N threads. Other routes run
      one worker. On Linux an --solver mkl 2D diffusion-wave solve also gives oneMKL N
      threads (FAST_UNSTEADY_MKL_THREADS overrides the count), and then the result is not
      bitwise the one-thread result. FAST_UNSTEADY_MKL_FLUSH_SUBNORMALS=1 runs the 2D PARDISO
      calls with x86 subnormals flushed to zero (off by default).
      FAST_UNSTEADY_IO_THREADS=N sets the threads that inflate the plan HDF's large datasets
      and compress the results (default: every CPU the process may use, whatever
      RAYON_NUM_THREADS says); the files read and written are byte-identical for any N.
      The initial stages are the steady backwater profile computed from the bundle; with
      --ic-oracle they are read from a native results HDF of the same plan instead (labelled).
      Native HEC-RAS defects are reproduced by default (docs/native-defects.md). A correction
      flag selects the corrected behaviour for one defect; the report's corrections field and
      the Results/Unsteady attribute Fast Unsteady Corrections record it. A route without the
      correction refuses its flag (correction.<name>, exit 3) before anything is written.
      --follow-ras-exactly: a 2D step that does not converge within the plan's iterations is
      accepted as it is, which is what HEC-RAS does. By default such a step is taken again in
      halves, down to 1/16 of it, until it converges; steps that converge are the same either
      way. The report counts the steps in engine_report.converged_steps. The steps
      of a plan that couples a 2D area to a 1D reach always follow HEC-RAS
      (docs/converged-steps.md). Also set by FAST_UNSTEADY_FOLLOW_RAS_EXACTLY=1.
      --correct-face-courant-record (ND-1): the 2D summary Maximum Face Courant keeps each
      face's largest Courant number (native compares it with the stored time of maximum).
      --correct-bc-withdrawal-volume (ND-2): the 2D volume accounting books the water a
      flow-hydrograph line withdraws (negative flow) as outflow (native books it nowhere).
      --correct-si-swe-gravity (ND-3): the SWE-ELM equations of an SI Units plan are solved
      with the plan's gravity, 32.174 ft/s^2 (native solves them with 32.174 m/s^2).
      --correct-drying-cell-mass (ND-4): a diffusion-wave cell that drains gives no more water
      than it holds (native raises it back to its bed, which makes water). Results differ from
      HEC-RAS where cells drain. Standalone 2D diffusion wave on the CPU without internal
      structures, internal boundary lines or evapotranspiration; refused elsewhere
      (correction.drying_cell_mass).
      --correct-bc-node-index (ND-5): the 2D boundary-condition lines whose Node Index is the
      number of no 2D flow area are applied (native leaves them out without a message).
      --experimental-first-row-rule: apply the diffusion-wave rule for the first output row of a
      flow-hydrograph line (docs/known-gaps.md) also to a 2D area without a connection that has
      warmup steps or a zero ramp. No HEC-RAS result covers those cases, so the run is marked
      unqualified.
      --cn-loss-mode windows|linux: choose the 2D SCS curve-number loss-rate rounding below the
      initial abstraction (docs/2d-infiltration.md). windows (default) uses P * (1 / dt), matching
      the Windows build of HEC-RAS 7.0.2; linux uses P / dt, matching the Linux build of HEC-RAS
      7.0.2. When omitted, falls back to FAST_UNSTEADY_CN_LOSS_DIVIDES (1 -> linux, 0/unset ->
      windows). Recorded in the receipt (cn_loss_mode, cn_loss_divides) and tier inputs.
      --require-intel-libm (or FAST_UNSTEADY_REQUIRE_INTEL_LIBM=1) refuses, exit 3 with
      nothing written, unless the Intel libm named by FAST_UNSTEADY_INTEL_LIBM is loaded for
      every power function the route uses. libm in the report records the selection.
      A plan with `Write DSS File = T` gets its project DSS file (HEC-DSS 7), in the folder of
      <RESULT_HDF> and under the name in the .b##: the records of 2D boundary lines, storage
      areas, SA/2D connections, reference lines and reference points. Other records of an
      existing file are kept. What is not written stays in omitted_outputs as dss_output (exit
      4); dss_output in the report says what was done. --no-dss leaves the file unwritten. It
      needs the cargo feature dss, which release builds have (docs/dss-output.md).
      A plan that requests outputs the engine does not produce still solves. The results are
      written, <RESULT_HDF>.omitted_outputs.json records each omission (schema
      fast-unsteady-omitted-outputs/v1), stderr carries one warning line per omission, and the
      exit code is 4 instead of 0, for every omitted output, a DSS record included. Parity
      covers the results HDF only (docs/omitted-outputs.md).
      --output-profile full (default), envelope-only, fim-slim, or fim-slim-full-geom (standalone
      2D areas only). full is 100% bitwise HEC-RAS parity. envelope-only writes compact summary
      extrema without a plan or time series. fim-slim writes the exact FIM Commander / fast-map
      slimmed HDF5 schema directly (minimal mapping geometry or --shared-geometry
      external link; kept 2D time series tiled 16x16384 with shuffle+deflate(4), canonicalizing
      dry cells to exact bed_min and skipping the multi-GB hydraulic property table copy).
      fim-slim-full-geom keeps full Geometry + Event Conditions via passthrough while emitting
      the exact FIM Commander slimmed 2D time series directly. Optional modifiers:
      --shared-geometry <PATH>, --slim-deflate-level <0..=9>, --extra-series <NAME> (repeatable),
      --slim-quantize <FT> (opt-in mantissa bit-grooming <= tol, never active in full or default
      fim-slim), --mesh-cache <DIR> (or FAST_UNSTEADY_MESH_CACHE, SHA-256-keyed .fumesh mmap
      cache), --stage-dir <LOCAL_DIR> (or FAST_UNSTEADY_STAGE_DIR, local NVMe stage + 16 MiB
      async contiguous flush to SMB/NAS), --in-place (write results atomically back into a
      pre-staged working bundle with full or fim-slim-full-geom).
      --physics auto|hecras-702 uses the parity route. CPU SWE-ELM defaults to certified PCG.
      --linear-solver direct selects the default direct solver (see --solver).
      --physics swe-sx --allow-unqualified-feature physics.swe_sx selects experimental Mode 2.
      Supply a result with saved initial state and output times. Add --mode2-sidecar <plan.b##>
      for structures. CPU LTS is the default. --solver gpu-amg-vram selects CUDA LTS (L5, CFL 0.7).
      Writes only a new, non-regulatory Mode 2 final state. swe-hll-tsg is unavailable here.
      --physics ras2025-explicit --allow-unqualified-feature physics.ras2025_explicit runs a
      prepared HEC-RAS 2025 file (.r2r.h5) with the explicit scheme of that release, on the CPU.
      Add --allow-unqualified-feature physics.ras2025_explicit.infiltration to route gross
      rain through per-cell loss layers during the solve, beyond the reference scheme.
      --solver gpu runs it on a CUDA device instead, through the fast_unsteady_gpu_ras2025
      library (FAST_UNSTEADY_GPU_RAS2025_LIB names it), with the same bits or a refusal.
      Add --allow-unqualified-feature physics.ras2025_explicit.first_step_dry_rain to take
      rain on dry ground immediately, beyond the reference scheme.

  fast-unsteady solve-ensemble <PLAN_HDF> --rain-scales X1,X2,... --out-dir <DIR> [--no-warmup-fork] [--no-cluster-storms] [--events ndjson]
        [--ensemble-mode concurrent|sequential] [--gpu-devices auto|N1,N2,...]
        [--cluster-storms] [--campaign-pack <FILE.h5>] (alias --envelope-pack) [--campaign-checkpoint N]
        [--writer-threads N]
        [--cpu-workers W] [--cpu-threads-per-worker T] [--cpu-pin auto|ccd|none] [solve flags...]
  fast-unsteady solve-ensemble --bundles <PLAN_HDF1>,<PLAN_HDF2>,... [--rain-scales X1,X2,...] --out-dir <DIR> [...]
  fast-unsteady solve-ensemble <PLAN_HDF> --manifest <FILE.json> --out-dir <DIR> [...]
      One standalone 2D plan with absolute flow and stage overrides in its own units.
      {\"members\":[{\"id\":\"q100\",\"flows\":{\"In\":500},\"stages\":{\"Out\":100}}]}
      Unlisted lines keep their series. Stage replaces Normal Depth or Stage Hydrograph.
      Do not combine with --rain-scales, --bundles or --correct-bc-node-index.
  fast-unsteady solve-ensemble --manifest <FILE.json> --out-dir <DIR> [...]
      Opt-in, experimental: run one solve per rain scale (each as solve --rain-scale Xk --out
      <DIR>/storm-k.hdf with the remaining solve flags), or one solve per plan of --bundles or
      of the manifest (a JSON list of plan HDFs, or {\"storms\": [{\"plan\": P, \"rain_scale\": X}]},
      paths relative to the manifest; rain_scale optional): several hyetographs, such as the
      AEPs of a design-storm set, on one mesh. The solver checks Geometry before starting
      any storm (exit 2 on mismatch). Only compile timestamps, infiltration, per-area percent
      impervious, land cover and Manning's n may differ. Elevation, area and wetted perimeter
      must match bit for bit at every face table row. Each storm uses its own rain, boundary
      forcing, roughness and loss parameters. A shared external geometry still requires an
      exact geometry match apart from compile timestamps.
      concurrent (the default) advances all
      storms at once in one process, each in its own thread and, with --solver gpu-amg-vram, its
      own VRAM-resident session and CUDA stream; sequential runs them one after another. The
      storms share the mesh and cell volume tables in host memory. Prints a JSON
      summary (wall time, storms per hour, per-storm exit and wall time). Exit 0 when every storm
      exits 0 or 4, else 1.
      --warmup-fork (default, fixed-step SWE-ELM): storms whose initial-condition
      warm-up is identical, which is checked byte for byte, take it once. The first runs it and
      the others start from its end state; the results do not change. Each storm's report
      records its role in warmup_fork, with the reason when it took its own warm-up.
      --campaign-checkpoint N writes the campaign pack again after every N storms added to it, so
      an ensemble that ends early leaves the storms finished so far (default 1; 0 writes the pack
      only at the end).
      CPU options bound simultaneous solves to W (default one per storm). T sets --threads
      (default 1) and parallel faer threads unless --faer-threads sets a smaller count.
      auto spreads workers across Linux L3 caches, using T distinct physical cores each,
      or runs unpinned if unavailable. ccd requires this placement. none skips binding.
      --gpu-devices (with --solver gpu-amg-vram) names the CUDA devices storms are spread over;
      auto, the default of concurrent mode, takes every visible one (CUDA_VISIBLE_DEVICES
      applies). A storm goes to the device with the fewest storms that has room for it, and waits
      while it fits on none. With FAST_UNSTEADY_GPU_AMG_DEVICE set all storms use that device.
  fast-unsteady advise <PLAN_HDF> [--probe-steps N] [--probe-seconds S]
        [--probe-window auto|onset|peak] [--gpu-probe auto|on|off]
        [--hardware NAME1,NAME2,...] [--usd-per-hour X] [solve flags...]
      Predict the cheapest and the fastest machine, solver and packing for storms on a 2D plan
      (docs/advise.md). Reads the mesh, the storm and the exact fill and work of the sparse
      Cholesky factor without a hydraulic step. --probe-steps N (1 to 1000; 80 is a good number)
      then takes steps of a 2D-only plan with faer until N of them have solved a system, and
      with auto once more from the peak of the storm if the start left cells dry. A probe also
      ends after S seconds of time stepping (1 to 86400; default 300), and its process is stopped
      half an hour later if it has not ended. The probes count the solves, the wet share and the
      iterations a multigrid solver takes on the same systems; without them all are assumed, which
      ranks configurations but does not time them. A GPU of this machine runs the same steps if the
      build has gpu-amg and its plugin; with --gpu-probe on it must (exit 1 if it does not). The
      probes take the solve flags and write no result. CPU rows of a diffusion wave need a build
      with faer, which analyses the factor. --hardware bounds the table (local, e5-32c, x9-32c,
      rtx6000, a10, a100, h100, w1370p, gtx1660ti; default this machine and the rented ones). The
      storms a machine runs at once are bounded by its cores and its memory, by the cores alone
      where the memory is unknown (the report says so). --usd-per-hour prices this machine. JSON on
      stdout, the table on stderr. Exit 1 when the probe fails; the report then uses the priors.
  fast-unsteady solve-dag --graph <FILE.toml|FILE.json> --out-dir <DIR>
        [--dag-mode wave|stream|sequential] [--jobs N] [--rain-scales X1,X2,...]
        [--cpu-workers W] [--cpu-threads-per-worker T] [--cpu-pin auto|ccd|none]
        [--gpu-devices auto|N1,N2,...] [--check] [solve flags...]
      Opt-in, experimental: solve a watershed of linked 2D plans in one process. The graph names
      the plans (nodes), the outlet or reference line of one plan that feeds an inflow line of
      another (edges, summed where several feed one line), and optionally several storms to run
      through all of them (docs/linked-watersheds-dag.md). The upstream flows reach the
      downstream solve in memory, with no DSS file and no edited plan, and its Results are those
      of a solve of the same plan holding the upstream flows as its flow table.
      Each result is written to <DIR>/<node>/<storm>.hdf. wave (the default) starts a solve when
      the hydrographs it takes are complete; stream starts it when their first rows exist and
      lets it advance behind the upstream solves; sequential runs one solve at a time. --jobs
      bounds the solves at once (default: the CPUs divided by --threads, or every solve with
      --solver gpu-amg-vram). --cpu-workers W runs at most W solves at once instead, each with T
      threads of its own for the time loop and the factorization, bound to cores as
      solve-ensemble's workers are. --check validates the graph and prints it without solving.
      A graph with a cycle, an unknown line, or hydrographs that do not fit the downstream window
      is refused before any solve starts (exit 3; dag.cycle_unsupported names the cycle's edges).
      When a solve fails, the solves downstream of it do not run or stop without a result. Prints
      a JSON summary. Exit 0 when every solve exits 0 or 4, else 1.
  fast-unsteady solve <PLAN_HDF> --out <RESULT_HDF> --placeholder [--x XNN] [--x-from-sibling-plan]
      As P0: write a schema-only placeholder (every hydraulic value NaN, marked).
  fast-unsteady time <PLAN_HDF> [--ic-oracle <NATIVE_HDF>] [--solver mkl|faer] [--repeat N] [--x XNN] [--x-from-sibling-plan]
        [--require-intel-libm]
      Load once, run the engine N times (default 20) and print wall-time statistics (JSON).
  fast-unsteady describe
      Print, as JSON, what this build can do: version, commands, solvers (and whether each is in
      the build), whether the CUDA plugin loads, opt-in keys and exit codes. Opens no plan.
  fast-unsteady early-check <PLAN_FILE> [--ruleset 6.6|7.0]
      For a 2D plan that HEC-RAS has not prepared yet (Model.p01, its text file): print, as JSON,
      what no solver runs whatever is opted in to. Preparing a large plan can take hours. Reads the
      plan and flow files and the geometry HDF beside them. --ruleset: the release that will
      prepare it (default: the one the plan was saved in, at least 6.6). Exit 3 when something is
      refused, else 0; 0 does not say that the plan can run (docs/early-check.md).
  fast-unsteady strip-results <PLAN_HDF> <OUT_TMP_HDF>
      Copy a plan HDF without the groups a native run writes (Results, Computation Block, DSS
      Time Series, Unsteady Time Series; skipped unread, so a dataset in them that the copy cannot
      decode does not stop the command). Derives a pre-solve-shaped HDF from a
      completed native run, for testing.
";

fn fail(code: u8, msg: impl std::fmt::Display) -> ExitCode {
    eprintln!("fast-unsteady: {msg}");
    ExitCode::from(code)
}

fn bundle_error(e: BundleError) -> ExitCode {
    if let BundleError::Invalid(checks) = &e {
        print(&json!({"verdict":"invalid","validation":checks}));
    }
    fail(2, e)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum OutputProfile {
    /// Full regulatory-parity HEC-RAS result HDF (100% bitwise unchanged).
    #[default]
    Full,
    /// Compact summary-only extrema HDF without time series or full plan copy.
    EnvelopeOnly,
    /// Direct pre-slimmed FIM Commander / fast-map HDF5 (minimal mapping geometry or
    /// `--shared-geometry` external link; kept 2D time series tiled 16x16384 shuffle+deflate).
    FimSlim,
    /// Direct pre-slimmed FIM Commander HDF5 keeping full `Geometry` + `Event Conditions`
    /// via zero-recompression passthrough (schema-identical to post-hoc `hdf_slim.py`).
    FimSlimFullGeom,
}

impl OutputProfile {
    fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::EnvelopeOnly => "envelope-only",
            Self::FimSlim => "fim-slim",
            Self::FimSlimFullGeom => "fim-slim-full-geom",
        }
    }

    fn is_slim(self) -> bool {
        matches!(self, Self::FimSlim | Self::FimSlimFullGeom)
    }
}

const SMALL_MESH_LIMIT: u64 = 8_000;

#[derive(Clone)]
struct Args {
    positional: Vec<String>,
    x: Option<String>,
    /// `--x-from-sibling-plan`: admit an `.x##` execution sidecar written by a sibling plan on the
    /// same geometry after strict geometry and schematic validation.
    x_from_sibling_plan: bool,
    out: Option<PathBuf>,
    placeholder: bool,
    ic_oracle: Option<PathBuf>,
    backend: Option<String>,
    auto_solver: bool,
    all_solvers: bool,
    /// A `--solver` value that names an AMG solver and the VRAM-resident path; refused before the
    /// model is read.
    vram_flag: Option<String>,
    repeat: usize,
    threads: usize,
    faer_threads: Option<usize>,
    rust_mode: String,
    spd_cache_mb: Option<usize>,
    allow_unqualified_ruleset: bool,
    /// `--ruleset`: the HEC-RAS release whose rules to solve under, whatever release wrote the plan.
    ruleset: Option<RuleSet>,
    allow_unqualified: Vec<String>,
    /// `--no-opt-in-hints`: `capabilities` skips the extra assessments that name the opt-in keys
    /// admitting its refusals.
    no_opt_in_hints: bool,
    /// `--qualified-only`: a plan runs only on what is admitted by default and the keys given.
    qualified_only: bool,
    /// The keys [`admit`] took because the plan needs them, each with what is known of it. They
    /// are in `allow_unqualified` too.
    run_with_warning: Vec<(&'static str, String)>,
    corrections: fast_unsteady_2d::corrections::Corrections,
    switches: fast_unsteady_2d::route::Switches,
    output_profile: OutputProfile,
    shared_geometry: Option<String>,
    slim_deflate_level: Option<u32>,
    slim_quantize: Option<f32>,
    extra_series: Vec<String>,
    mesh_cache: Option<PathBuf>,
    stage_dir: Option<PathBuf>,
    in_place: bool,
    /// `--no-dss`: leave the project DSS output file unwritten.
    no_dss: bool,
    require_intel_libm: bool,
    /// `--rain-scale`: the opt-in storm multiplier on the 2D rain.
    rain_scale: Option<f64>,
    /// `--physics`: the HEC-RAS 7.0.2 mode unless a research mode is named.
    physics: PhysicsMode,
    mode2_sidecar: Option<PathBuf>,
    /// `--cn-loss-mode`: curve-number loss-rate rounding mode (`windows` or `linux`).
    cn_loss_mode: Option<fast_unsteady_2d::infiltration::CnLossMode>,
    /// `--stop-after-hours`: stop the simulation cleanly after this many simulated hours.
    stop_after_hours: Option<f64>,
    /// `--progress`: emit phased 1 Hz `fast-unsteady-progress/v1` JSON lines on stderr.
    progress: bool,
}

impl Args {
    fn open_options(&self) -> OpenOptions {
        OpenOptions {
            allow_sibling_execution_sidecar: self.x_from_sibling_plan,
        }
    }

    fn resolve_vram(&mut self) {
        // The one VRAM-resident request that runs: the exact solver value with an opt-in of the
        // diffusion-wave or the SWE engine (the SWE one also by its environment switch), in either
        // flag order. It becomes the backend; every other such value stays a recorded request for
        // `run` to refuse before the model is read. The dispatcher refuses a SWE plan without the
        // SWE opt-in.
        if self.vram_flag.as_deref() == Some("gpu-amg-vram")
            && (self.allow_unqualified.iter().any(|key| {
                key == fast_unsteady_2d::route::UNQUALIFIED_GPU_DW_VRAM
                    || key == fast_unsteady_2d::route::UNQUALIFIED_GPU_SWE
            }) || fast_unsteady_2d::route::gpu_swe_env())
        {
            self.backend = self.vram_flag.take();
        }
    }

    fn select_small_mesh_solver(&mut self, cells: u64) {
        if self.auto_solver && cfg!(feature = "faer") && (1..SMALL_MESH_LIMIT).contains(&cells) {
            self.backend = Some("faer".into());
            self.switches.force_direct = true;
        }
    }

    /// Which solver family the caller chose, for the settings that apply to it. A recorded
    /// VRAM-resident request named an AMG solver, so it belongs to an AMG family (the GPU one when
    /// it names the GPU).
    fn solver_family(&self) -> solver_env::Family {
        match (self.backend.as_deref(), self.vram_flag.as_deref()) {
            (Some("amg"), _) => solver_env::Family::CpuAmg,
            (Some("gpu-amg"), _) => solver_env::Family::GpuAmg,
            (Some("gpu-amg-vram"), _) => solver_env::Family::GpuAmgVram,
            (None, Some(v)) if v.to_ascii_lowercase().contains("gpu") => solver_env::Family::GpuAmg,
            (None, Some(_)) => solver_env::Family::CpuAmg,
            _ => solver_env::Family::Direct,
        }
    }

    /// The settings [`dss_out::plan`] reads; `batch` for one solve of an ensemble.
    fn dss_run(&self, batch: bool) -> dss_out::Run {
        dss_out::Run {
            declined: self.no_dss,
            batch,
            placeholder: self.placeholder,
        }
    }

    fn dispatch_options(&self) -> dispatch::Options {
        self.dispatch_options_with(&[], false)
    }

    /// [`Self::dispatch_options`] with `extra` opt-in keys, and the rule-set opt-in when
    /// `ruleset`, on top of the caller's own (the `capabilities` opt-in hints).
    fn dispatch_options_with(&self, extra: &[&str], ruleset: bool) -> dispatch::Options {
        let has =
            |key: &str| self.allow_unqualified.iter().any(|k| k == key) || extra.contains(&key);
        dispatch::Options {
            solver: match self.backend.as_deref() {
                Some("mkl") => dispatch::SolverChoice::Mkl,
                Some("faer") => dispatch::SolverChoice::Faer,
                Some("amg") => dispatch::SolverChoice::Amg,
                Some("gpu-amg") => dispatch::SolverChoice::GpuAmg,
                Some("gpu-amg-vram") => dispatch::SolverChoice::GpuAmgVram,
                _ => dispatch::SolverChoice::Default,
            },
            resident_plan_probe: self.all_solvers
                && self.backend.as_deref() == Some("gpu-amg-vram"),
            allow_unqualified_ruleset: self.allow_unqualified_ruleset || ruleset,
            allow_unqualified_rain: has(fast_unsteady_2d::route::UNQUALIFIED_RAIN),
            allow_unqualified_adaptive: has(fast_unsteady_2d::route::UNQUALIFIED_ADAPTIVE),
            allow_unqualified_breach: has(fast_unsteady_2d::route::UNQUALIFIED_BREACH),
            // `assess` sets it from the plan and the solver.
            default_breach: false,
            default_crest_extension: false,
            allow_unqualified_same_mesh: has(fast_unsteady_2d::same_mesh::UNQUALIFIED_KEY),
            allow_unqualified_weir_decay: has(fast_unsteady_2d::route::UNQUALIFIED_WEIR_DECAY),
            allow_unqualified_modified_puls: has(dispatch::UNQUALIFIED_MODIFIED_PULS),
            allow_unqualified_inline_ic: has(dispatch::INLINE_IC_KEY),
            allow_unqualified_gate_regimes: has(dispatch::GATE_REGIMES_KEY),
            allow_unqualified_crest_extension: has(
                fast_unsteady_2d::same_mesh::CREST_ABOVE_LAST_KNOT_KEY,
            ),
            // `assess` sets the same-mesh admissions from the flags above.
            admissions: Admissions {
                ic_point_levels: has(capability::IC_POINTS),
                precipitation_hydrograph: has(fast_unsteady_bundle::precipitation_hydrograph::KEY),
                advanced_convergence: has(fast_unsteady_2d::route::ADVANCED_CONVERGENCE),
                wind: has(fast_unsteady_2d::wind::WIND_KEY),
                ..Admissions::default()
            },
            allow_unqualified_short_step: has(fast_unsteady_2d::route::UNQUALIFIED_SHORT_STEP),
            allow_unqualified_dw_restart: has(fast_unsteady_2d::route::UNQUALIFIED_DW_RESTART),
            allow_unqualified_midnight_restart_name: has(dispatch::MIDNIGHT_RESTART_NAME),
            gates: Gate::ALL
                .into_iter()
                .filter(|gate| has(gate.name()))
                .fold(GateSet::default(), GateSet::with),
            forms: Forms {
                pool_network: has(POOL_NETWORK_KEY),
                lateral_gate_and_culvert: has(GATE_AND_CULVERT_KEY),
                reach_pump: has(REACH_PUMP_KEY),
                breach: has(fast_unsteady_2d::route::UNQUALIFIED_BREACH),
                centerline_gate: has(CENTERLINE_GATE_KEY),
            },
            dw: DwOptIns {
                iteration_cap: has(fast_unsteady_2d::route::UNQUALIFIED_ITERATION_CAP),
                partial_structure_seeds: has(
                    fast_unsteady_2d::route::UNQUALIFIED_PARTIAL_STRUCTURE_SEEDS,
                ),
            },
            corrections: self.corrections,
            allow_unqualified_bridge_curve_memory: has(dispatch::BRIDGE_CURVE_MEMORY_KEY),
            allow_unqualified_gpu_dw_vram: has(fast_unsteady_2d::route::UNQUALIFIED_GPU_DW_VRAM),
            allow_unqualified_gpu_swe: has(fast_unsteady_2d::route::UNQUALIFIED_GPU_SWE)
                || fast_unsteady_2d::route::gpu_swe_env(),
            // The opt-in without the variable changes nothing; the variable without the opt-in is
            // refused before a plan is opened.
            allow_fenchel: has(dispatch::FENCHEL_KEY),
            allow_amg_swe: has(fast_unsteady_2d::route::UNQUALIFIED_AMG_SWE),
            allow_faer_fv_stage: has(dispatch::FAER_FV_STAGE),
            // A search for plan admissions must never select a different time integrator.
            dw_local_substep: self.allows(fast_unsteady_2d::dw_substep::KEY),
            follow_ras_exactly: self.switches.follows_ras_exactly(),
            strict_volume: has(fast_unsteady_2d::route::UNQUALIFIED_STRICT_VOLUME)
                && fast_unsteady_2d::dw::strict_volume_from_env() == Ok(true),
        }
    }

    /// The switches a 2D solve runs with, including the explicit admission opt-ins.
    fn route_switches(&self) -> fast_unsteady_2d::route::Switches {
        let options = self.dispatch_options();
        fast_unsteady_2d::route::Switches {
            allow_short_step: options.allow_unqualified_short_step,
            allow_swe_rain: options.allow_unqualified_rain,
            swe_gates: options.gates,
            allow_swe_area_rain: options.admissions.precipitation_hydrograph,
            allow_swe_breach: options.allow_unqualified_breach,
            allow_lateral_breach: options.allow_unqualified_breach,
            allow_swe_crest_extension: options.allow_unqualified_crest_extension
                || options.allow_unqualified_same_mesh,
            gpu_swe: options.allow_unqualified_gpu_swe,
            amg_swe: options.allow_amg_swe,
            strict_volume: options.strict_volume,
            dw_local_substep: options.dw_local_substep,
            physics: self.physics,
            ..self.switches
        }
    }

    fn allows(&self, key: &str) -> bool {
        self.allow_unqualified.iter().any(|k| k == key)
    }

    /// Why the physics asked for cannot run: its key is not granted, or it has no engine yet.
    fn physics_refusal(&self) -> Option<solver_env::SettingRefusal> {
        self.physics
            .refusal(|key| self.allows(key))
            .map(|refused| solver_env::SettingRefusal {
                key: refused.key,
                detail: refused.detail,
            })
    }
}

/// The `solve` flags that take a value. Only `--allow-unqualified-feature` may be given more than
/// once.
const VALUE_FLAGS: &[&str] = &[
    "--x",
    "--out",
    "--ic-oracle",
    "--backend",
    "--fv-backend",
    "--solver",
    "--output-profile",
    "--threads",
    "--faer-threads",
    "--rust-mode",
    "--spd-cache-mb",
    "--allow-unqualified-feature",
    "--shared-geometry",
    "--slim-deflate-level",
    "--slim-quantize",
    "--extra-series",
    "--mesh-cache",
    "--stage-dir",
    "--linear-solver",
    "--mode2-sidecar",
    "--rain-scale",
    "--physics",
    "--cn-loss-mode",
    "--stop-after-hours",
    "--repeat",
    "--ruleset",
];

/// The refusal of the physics that `flags`, passed on to every solve of a batch, ask for. Flags
/// that do not parse are reported by the solves.
pub(crate) fn batch_physics_refusal(flags: &[String]) -> Option<solver_env::SettingRefusal> {
    parse(flags).ok()?.physics_refusal()
}

/// The value of `--ruleset`.
fn named_ruleset(name: Option<&String>) -> Result<RuleSet, String> {
    let name = name.ok_or("--ruleset needs a value")?;
    RuleSet::parse(name).ok_or_else(|| format!("--ruleset takes 6.6 or 7.0, not {name}"))
}

fn parse(args: &[String]) -> Result<Args, String> {
    let mut a = Args {
        positional: Vec::new(),
        x: None,
        x_from_sibling_plan: false,
        out: None,
        placeholder: false,
        ic_oracle: None,
        backend: None,
        auto_solver: false,
        all_solvers: false,
        vram_flag: None,
        repeat: 20,
        threads: 1,
        faer_threads: None,
        rust_mode: "strict".into(),
        spd_cache_mb: None,
        allow_unqualified_ruleset: false,
        ruleset: None,
        allow_unqualified: Vec::new(),
        no_opt_in_hints: false,
        qualified_only: false,
        run_with_warning: Vec::new(),
        corrections: Default::default(),
        switches: Default::default(),
        output_profile: OutputProfile::Full,
        shared_geometry: None,
        slim_deflate_level: None,
        slim_quantize: None,
        extra_series: Vec::new(),
        mesh_cache: None,
        stage_dir: None,
        in_place: false,
        no_dss: false,
        require_intel_libm: false,
        rain_scale: None,
        physics: PhysicsMode::default(),
        mode2_sidecar: None,
        cn_loss_mode: None,
        stop_after_hours: None,
        progress: false,
    };
    let mut it = args.iter();
    let mut seen: Vec<&str> = Vec::new();
    let mut solver_seen = false;
    let mut direct = false;
    while let Some(s) = it.next() {
        // The solver flags name one choice under three names and are checked together below.
        if VALUE_FLAGS.contains(&s.as_str())
            && !matches!(
                s.as_str(),
                "--allow-unqualified-feature"
                    | "--extra-series"
                    | "--solver"
                    | "--backend"
                    | "--fv-backend"
            )
        {
            if seen.contains(&s.as_str()) {
                return Err(format!("{s} is given more than once"));
            }
            seen.push(s);
        }
        match s.as_str() {
            "--x" => a.x = Some(it.next().ok_or("--x needs a value")?.clone()),
            "--x-from-sibling-plan" => a.x_from_sibling_plan = true,
            "--all-solvers" => a.all_solvers = true,
            "--out" => a.out = Some(it.next().ok_or("--out needs a value")?.into()),
            "--placeholder" => a.placeholder = true,
            "--allow-unqualified-ruleset" => a.allow_unqualified_ruleset = true,
            "--ruleset" => {
                a.ruleset = Some(named_ruleset(it.next())?);
            }
            "--no-opt-in-hints" => a.no_opt_in_hints = true,
            run_with_warning::QUALIFIED_ONLY_FLAG => a.qualified_only = true,
            "--progress" => a.progress = true,
            fast_unsteady_2d::corrections::CORRECT_FACE_COURANT_RECORD => {
                a.corrections.face_courant_record = true
            }
            fast_unsteady_2d::corrections::CORRECT_BC_WITHDRAWAL_VOLUME => {
                a.corrections.bc_withdrawal_volume = true
            }
            fast_unsteady_2d::corrections::CORRECT_SI_SWE_GRAVITY => {
                a.corrections.si_swe_gravity = true
            }
            fast_unsteady_2d::corrections::CORRECT_DRYING_CELL_MASS => {
                a.corrections.drying_cell_mass = true
            }
            fast_unsteady_2d::corrections::CORRECT_BC_NODE_INDEX => {
                a.corrections.bc_node_index = true
            }
            fast_unsteady_2d::route::UNVERIFIED_FIRST_ROW_FLAG => {
                a.switches.unverified_first_row = true
            }
            "--allow-unqualified-feature" => {
                let key = it
                    .next()
                    .ok_or("--allow-unqualified-feature needs a capability key")?;
                if !dispatch::UNQUALIFIED_FEATURE_KEYS.contains(&key.as_str()) {
                    return Err(format!(
                        "--allow-unqualified-feature accepts {:?}, not {key}",
                        dispatch::UNQUALIFIED_FEATURE_KEYS
                    ));
                }
                a.allow_unqualified.push(key.clone());
            }
            fast_unsteady_2d::route::FOLLOW_RAS_EXACTLY_FLAG => {
                a.switches.follow_ras_exactly = true
            }
            "--require-intel-libm" => a.require_intel_libm = true,
            "--ic-oracle" => {
                a.ic_oracle = Some(it.next().ok_or("--ic-oracle needs a value")?.into())
            }
            flag @ ("--solver" | "--backend" | "--fv-backend") => {
                let backend = it.next().ok_or(format!(
                    "{flag} needs auto, direct, mkl, faer, amg, gpu-amg or gpu-amg-vram"
                ))?;
                if std::mem::replace(&mut solver_seen, true) {
                    return Err("give one of --solver, --backend or --fv-backend".into());
                }
                if flag == "--solver"
                    && solver_env::names_amg_solver(backend)
                    && solver_env::names_vram_path(backend)
                {
                    // An AMG solver asked for with the retired VRAM-resident path is a typed
                    // refusal made in `run`, before the model is read. Any other unknown value,
                    // one naming only that path included, is an unsupported solver as before.
                    a.vram_flag = Some(backend.clone());
                    continue;
                }
                match backend.as_str() {
                    "auto" if flag == "--solver" => {
                        a.auto_solver = true;
                        continue;
                    }
                    "direct" if flag == "--solver" => {
                        direct = true;
                        continue;
                    }
                    "faer" | "mkl" => direct = true,
                    // The AMG solvers are opt-in and experimental: only the flag that names
                    // them as a solver choice accepts them, never the deprecated aliases.
                    "amg" | "gpu-amg" if flag == "--solver" => {}
                    // The CUDA engine of one research physics (ras2025-explicit), not a sparse
                    // solver; the run refuses it for every other route.
                    "gpu" if flag == "--solver" => {}
                    "amg" | "gpu-amg" => {
                        return Err(format!(
                            "{flag} does not accept {backend}; use --solver {backend}"
                        ));
                    }
                    _ => return Err(format!("unsupported solver {backend}")),
                }
                a.backend = Some(backend.clone());
            }
            "--rust-mode" => {
                let mode = it.next().ok_or("--rust-mode needs strict")?;
                match mode.as_str() {
                    "strict" => a.rust_mode = mode.clone(),
                    "turbo" => {
                        return Err("--rust-mode turbo is not available in this build".into());
                    }
                    _ => return Err(format!("unknown rust mode {mode}")),
                }
            }
            "--spd-cache-mb" => {
                a.spd_cache_mb = Some(
                    it.next()
                        .ok_or("--spd-cache-mb needs a value")?
                        .parse()
                        .map_err(|_| "--spd-cache-mb needs an integer")?,
                );
            }
            "--threads" => {
                a.threads = it
                    .next()
                    .ok_or("--threads needs a value")?
                    .parse()
                    .map_err(|_| "--threads needs an integer")?;
                if a.threads == 0 {
                    return Err("--threads must be at least 1".into());
                }
            }
            "--faer-threads" => {
                let n: usize = it
                    .next()
                    .ok_or("--faer-threads needs a value")?
                    .parse()
                    .map_err(|_| "--faer-threads needs an integer")?;
                if n == 0 {
                    return Err("--faer-threads must be at least 1".into());
                }
                a.faer_threads = Some(n);
            }
            "--output-profile" => {
                a.output_profile = match it.next().map(String::as_str) {
                    Some("full") => OutputProfile::Full,
                    Some("envelope-only") => OutputProfile::EnvelopeOnly,
                    Some("fim-slim") => OutputProfile::FimSlim,
                    Some("fim-slim-full-geom") => OutputProfile::FimSlimFullGeom,
                    _ => {
                        return Err(
                            "--output-profile must be full, envelope-only, fim-slim or fim-slim-full-geom"
                                .into(),
                        );
                    }
                };
                a.switches.envelope_only = a.output_profile == OutputProfile::EnvelopeOnly;
            }
            "--shared-geometry" => {
                let path = it
                    .next()
                    .ok_or("--shared-geometry needs a path to a shared HDF5 geometry file")?;
                if path.trim().is_empty() {
                    return Err("--shared-geometry path must not be empty".into());
                }
                a.shared_geometry = Some(path.clone());
            }
            "--slim-deflate-level" => {
                let level: u32 = it
                    .next()
                    .ok_or("--slim-deflate-level needs an integer 0..=9")?
                    .parse()
                    .map_err(|_| "--slim-deflate-level needs an integer 0..=9")?;
                if level > 9 {
                    return Err("--slim-deflate-level must be 0..=9".into());
                }
                a.slim_deflate_level = Some(level);
            }
            "--extra-series" => {
                let name = it
                    .next()
                    .ok_or("--extra-series needs a dataset name")?
                    .clone();
                if name.trim().is_empty() || name.contains('/') {
                    return Err(format!("invalid --extra-series name {name:?}"));
                }
                a.extra_series.push(name);
            }
            "--slim-quantize" => {
                let tol: f32 = it
                    .next()
                    .ok_or("--slim-quantize needs a positive tolerance in feet (e.g. 1e-4)")?
                    .parse()
                    .map_err(|_| "--slim-quantize needs a finite positive number in feet")?;
                if !tol.is_finite() || tol <= 0.0 {
                    return Err("--slim-quantize must be finite and positive".into());
                }
                a.slim_quantize = Some(tol);
            }
            "--mesh-cache" => {
                let dir = it.next().ok_or("--mesh-cache needs a directory path")?;
                if dir.trim().is_empty() {
                    return Err("--mesh-cache path must not be empty".into());
                }
                a.mesh_cache = Some(PathBuf::from(dir));
            }
            "--stage-dir" => {
                let dir = it
                    .next()
                    .ok_or("--stage-dir needs a local staging directory path")?;
                if dir.trim().is_empty() {
                    return Err("--stage-dir path must not be empty".into());
                }
                a.stage_dir = Some(PathBuf::from(dir));
            }
            "--in-place" => a.in_place = true,
            "--no-dss" => a.no_dss = true,
            "--linear-solver" => match it.next().map(String::as_str) {
                Some("direct") => a.switches.force_direct = true,
                Some("auto") => a.switches.force_direct = false,
                _ => return Err("--linear-solver must be auto or direct".into()),
            },
            "--warmup-fork" => a.switches.warmup_fork = true,
            "--rain-scale" => {
                let x: f64 = it
                    .next()
                    .ok_or("--rain-scale needs a positive number")?
                    .parse()
                    .map_err(|_| "--rain-scale needs a finite positive number")?;
                if !x.is_finite() || x <= 0.0 {
                    return Err("--rain-scale must be finite and positive".into());
                }
                a.rain_scale = Some(x);
            }
            "--mode2-sidecar" => {
                a.mode2_sidecar = Some(it.next().ok_or("--mode2-sidecar needs a .b## path")?.into())
            }
            "--physics" => {
                let name = it.next().ok_or("--physics needs a value")?;
                a.physics = PhysicsMode::from_name(name).ok_or_else(|| {
                    let names = PhysicsMode::ALL.map(PhysicsMode::name).join(", ");
                    format!("--physics accepts auto, {names}, not {name}")
                })?;
            }
            "--cn-loss-mode" => {
                let mode = it.next().ok_or("--cn-loss-mode needs windows or linux")?;
                a.cn_loss_mode = Some(
                    fast_unsteady_2d::infiltration::CnLossMode::from_name(mode).ok_or_else(
                        || format!("--cn-loss-mode must be windows or linux, not {mode}"),
                    )?,
                );
            }
            "--stop-after-hours" => {
                let raw = it
                    .next()
                    .ok_or("--stop-after-hours needs a positive finite number of hours")?;
                a.stop_after_hours = Some(
                    fast_unsteady_results::bench_window::parse_stop_after_hours_str(
                        "--stop-after-hours",
                        raw,
                    )?,
                );
            }
            "--repeat" => {
                a.repeat = it
                    .next()
                    .ok_or("--repeat needs a value")?
                    .parse()
                    .map_err(|_| "--repeat needs an integer")?
            }
            f if f.starts_with("--") => return Err(format!("unknown flag {f}")),
            p => a.positional.push(p.to_owned()),
        }
    }
    if a.all_solvers && solver_seen {
        return Err(
            "--all-solvers cannot be combined with --solver, --backend or --fv-backend".into(),
        );
    }
    a.resolve_vram();
    // An explicit backend is a direct request regardless of flag order.
    a.switches.force_direct |= direct;
    if a.in_place
        && !matches!(
            a.output_profile,
            OutputProfile::Full | OutputProfile::FimSlimFullGeom
        )
    {
        return Err("--in-place requires full or fim-slim-full-geom to preserve the plan".into());
    }
    Ok(a)
}

/// faer backend options and the factorization kinds analysed (faer builds only).
fn faer_report() -> serde_json::Value {
    #[cfg(feature = "faer")]
    {
        let o = fast_unsteady_linalg::faer_spd::options();
        let (simplicial, supernodal) = fast_unsteady_linalg::faer_spd::kind_counts();
        json!({
            "direct": o.direct,
            "supernodal": format!("{:?}", o.supernodal),
            "ordering": format!("{:?}", o.ordering),
            "tuned_relax": o.tuned_relax,
            "fast_1rhs_solve": o.fast_1rhs_solve,
            "threads": o.threads,
            "small_rhs": o.small_rhs,
            "subtree": o.subtree,
            "top_parallel": o.top_parallel,
            "mesh_parallel": o.mesh_parallel,
            "analyses_simplicial": simplicial,
            "analyses_supernodal": supernodal,
        })
    }
    #[cfg(not(feature = "faer"))]
    serde_json::Value::Null
}

/// Set during the unpublished runs of `FAST_UNSTEADY_PROFILE_REPEAT`: stdout holds one receipt,
/// that of the result at `--out`.
static RECEIPT_TO_STDERR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

static NDJSON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn print(v: &serde_json::Value) {
    let events = NDJSON.load(std::sync::atomic::Ordering::Relaxed);
    if !events && provenance::in_batch() {
        return;
    }
    let text = if events {
        v.to_string()
    } else {
        serde_json::to_string_pretty(v).unwrap()
    };
    if RECEIPT_TO_STDERR.load(std::sync::atomic::Ordering::SeqCst) {
        eprintln!("{text}");
    } else {
        println!("{text}");
    }
}

/// The record file written beside `--out`: `<out file name>.omitted_outputs.json`.
fn omitted_outputs_path(out: &Path) -> PathBuf {
    let mut name = out.file_name().unwrap_or_default().to_os_string();
    name.push(omitted_outputs::SIDECAR_SUFFIX);
    out.with_file_name(name)
}

/// The exit code of a run that finished: success, or the warning code when any output was
/// omitted (a DSS record included).
fn completion_code(omitted: &OmittedOutputs) -> ExitCode {
    ExitCode::from(omitted.exit_code())
}

/// A command or flag that does not apply to the plan's route is a usage error: says so and
/// returns exit code 2. The route is known only once the plan is open and assessed.
fn refuse_for_route(command: &str, route: Route, args: &Args) -> Option<ExitCode> {
    let fv = matches!(route, Route::Fv1d { .. });
    let message = match command {
        "solve" if route != Route::Fd1d && (args.placeholder || args.ic_oracle.is_some()) => {
            format!(
                "--placeholder and --ic-oracle apply to FD 1D plans only (route {})",
                route.name()
            )
        }
        "time" if matches!(route, Route::TwoD(_)) => {
            "time supports 1D plans only; use solve for 2D plans".to_owned()
        }
        "time" if fv && args.ic_oracle.is_some() => {
            "the FV engine requires computed initial conditions".to_owned()
        }
        _ => return None,
    };
    Some(fail(2, message))
}

/// Refuses a `--correct-*` flag that the plan's route, its solver or the plan does not have.
fn refuse_corrections(b: &Bundle, route: Route, args: &Args) -> Result<(), String> {
    match route {
        Route::TwoD(engine) => {
            let backend = two_d_backend(args, engine).map(|(backend, _)| backend);
            fast_unsteady_2d::route::refuse_corrections(b, engine, backend, args.corrections)
        }
        Route::Fd1d | Route::Fv1d { .. } => {
            fast_unsteady_2d::corrections::refuse(None, args.corrections)
        }
    }
}

/// Whether the plan is refused for a correction flag, which no opt-in key admits.
fn correction_refused(caps: &CapabilityReport) -> bool {
    let keys = fast_unsteady_2d::corrections::REFUSAL_KEYS;
    caps.refusals().any(|f| keys.contains(&f.key.as_str()))
}

/// The settings in force that change when a diffusion-wave step is accepted, and with it the
/// results. Both are off by default.
fn step_shortcuts() -> Result<Vec<&'static str>, String> {
    use fast_unsteady_2d::dw::{OUTER2_SKIP_ENV, Outer2Skip, outer2_skip_from_env};
    const ASPIN_ENV: &str = "FAST_UNSTEADY_DW_ASPIN";
    let mut on = Vec::new();
    if settings::switch(ASPIN_ENV, false) {
        on.push(ASPIN_ENV);
    }
    if outer2_skip_from_env()? != Outer2Skip::Off {
        on.push(OUTER2_SKIP_ENV);
    }
    Ok(on)
}

/// Removes the restart outputs `written` from the record. The solve passes what it wrote;
/// `capabilities` passes what the writer plans to write ([`plan_restart`]), so the two agree.
fn drop_written_restarts(omitted: &mut OmittedOutputs, written: RestartWritten) {
    *omitted = std::mem::replace(omitted, OmittedOutputs::empty()).without_restart_written(written);
}

/// What `capabilities` and `inspect` know about the restart write before any solve.
///
/// A standalone 2D diffusion-wave plan is planned on the model the router read, as `solve`
/// plans it (`fast_unsteady_2d::route::planned_restart_write`).
///
/// A plan on the FD 1D route whose omitted-output record lists a restart is run through the same
/// request and refusal logic the solve uses (`Model::from_bundle` builds the plan; the typed
/// refusal, if any, is the one `solve` reports in its `restart_write` block). When the writer will
/// write the file, the restart entries leave the record, so `capabilities` and `solve` agree on
/// the omission and on exit code 4. A refused plan keeps its entries. A write that only a run can
/// withhold (critical-boundary time slicing, an order-dependent lateral volume) cannot be known
/// here: `solve` re-adds the omission and reports the refusal. Returns `null` when the plan
/// carries no restart request or the model cannot be built (the solve reports that refusal).
fn plan_restart(
    b: &Bundle,
    route: Option<Route>,
    caps: &mut CapabilityReport,
    ic_oracle: Option<&Path>,
    options: dispatch::Options,
) -> serde_json::Value {
    let requested = caps
        .omitted_outputs
        .entries
        .iter()
        .any(|e| e.family == omitted_outputs::FAMILY_RESTART_WRITE);
    if !requested {
        return serde_json::Value::Null;
    }
    // A standalone diffusion-wave plan: planned on the model the router read.
    if let Some(Route::TwoD(engine)) = route {
        let Ok(Some(planned)) =
            fast_unsteady_2d::route::planned_restart_write(b, engine, options.solver.backend())
        else {
            return serde_json::Value::Null;
        };
        drop_written_restarts(&mut caps.omitted_outputs, planned.written);
        return json!({
            "request": planned.request,
            "refusal": planned.refusal,
            "planned_outputs": planned.written,
        });
    }
    if route != Some(Route::Fd1d) {
        return serde_json::Value::Null;
    }
    let Ok(model) = dispatch::read_fd_model(b, ic_oracle, options) else {
        return serde_json::Value::Null;
    };
    let Some(write) = model.restart_write.as_ref() else {
        return serde_json::Value::Null;
    };
    let planned = write.planned_outputs();
    drop_written_restarts(&mut caps.omitted_outputs, planned);
    json!({
        "request": write.request,
        "steps": write.steps,
        "refusal": write.refusal,
        "planned_outputs": planned,
    })
}

/// The refused and supported feature keys of one capability report.
fn hint_probe(caps: &CapabilityReport) -> opt_in_hints::Probe {
    opt_in_hints::Probe {
        model_rejected: false,
        refused: caps
            .refusals()
            .map(|f| (f.key.clone(), f.detail.clone()))
            .collect(),
        supported: caps
            .features
            .iter()
            .filter(|f| f.support == capability::Support::Supported)
            .map(|f| f.key.clone())
            .collect(),
    }
}

/// The assessment `capabilities` and `solve` act on. A plan the caller's own keys do not admit is
/// assessed again with the keys that [`run_with_warning`] lets run, and the ones it needs are added
/// to `args`, so every later step sees them as given. A supported plan is assessed once and gets
/// no key but the one for short Courant steps, which acts and is recorded only when a run takes
/// such a step.
fn admit(b: &Bundle, args: &mut Args) -> Result<(CapabilityReport, Option<Route>), String> {
    use fast_unsteady_2d::route::UNQUALIFIED_SHORT_STEP;
    // Resolve explicit auto before admission so capabilities, solve and probes
    // agree. The count excludes ghosts and spans every area of the plan.
    if args.auto_solver
        && b.summary
            .plan_parameters
            .get("2D Only")
            .and_then(|value| value.as_text())
            == Some("True")
        && let Ok(cells) = fast_unsteady_2d::route::physical_cells(b)
    {
        args.select_small_mesh_solver(cells);
    }
    let initial = dispatch::assess(b, args.dispatch_options())?;
    let first = (initial.report, initial.route);
    if args.qualified_only {
        return Ok(first);
    }
    if !args.allows(UNQUALIFIED_SHORT_STEP) {
        args.allow_unqualified
            .push(UNQUALIFIED_SHORT_STEP.to_owned());
    }
    if first.0.is_supported() {
        return Ok(first);
    }
    let plan = run_with_warning::Plan::read(b, args.dispatch_options().solver)?;
    let candidates: Vec<&'static str> = run_with_warning::candidates(&plan)
        .into_iter()
        .filter(|key| !args.allows(key))
        .collect();
    let refused: Vec<String> = first.0.refusals().map(|f| f.key.clone()).collect();
    let mut last = None;
    let chosen = run_with_warning::choose(&candidates, &refused, |keys| {
        let trial = dispatch::assess(b, args.dispatch_options_with(keys, false))?;
        let caps = &trial.report;
        let supported = caps.is_supported();
        let named = hint_probe(caps)
            .supported
            .into_iter()
            .chain(caps.unqualified_features_used.iter().map(|&k| k.into()))
            .collect();
        last = Some(trial);
        Ok(run_with_warning::Trial { supported, named })
    });
    let keys = match chosen {
        Ok(Some(keys)) => keys,
        Ok(None) => {
            // The warning trial reached the model. Its refusal can have the same key
            // as a precheck it passed, so use the origin of the refusal, not its key.
            if let Some(trial) = last
                && trial.model_rejection.is_some()
                && initial.model_rejection.is_none()
            {
                return Ok((trial.report, None));
            }
            return Ok(first);
        }
        // The refusal stands; only the second look failed.
        Err(e) => {
            eprintln!(
                "fast-unsteady: note: could not assess the plan with unqualified features: {e}"
            );
            return Ok(first);
        }
    };
    let dispatch::Assessment {
        report: mut caps,
        route,
        ..
    } = last.expect("the set was assessed");
    for key in keys {
        caps.record_unqualified_feature_used(key);
        let known = run_with_warning::known(key, &plan).unwrap_or_default();
        // The detail names the flag that was not given.
        for f in &mut caps.features {
            for given in [
                format!(" (admitted unqualified by --allow-unqualified-feature {key};"),
                " (admitted unqualified by --allow-unqualified-feature;".to_owned(),
            ] {
                if f.key == key {
                    f.detail = f.detail.replace(&given, " (runs with a warning;");
                }
            }
        }
        args.allow_unqualified.push(key.to_owned());
        args.run_with_warning.push((key, known));
    }
    Ok((caps, route))
}

/// The admission, requested outputs and corrections shared by inspect and both capability reports.
/// The matrix verifies the source once after its last assessment.
struct Assessment {
    caps: CapabilityReport,
    route: Option<Route>,
    restart: serde_json::Value,
}

fn assess_capabilities(b: &Bundle, args: &mut Args) -> Result<Assessment, (u8, String)> {
    let (mut caps, route) = admit(b, args).map_err(|e| (1, e))?;
    let options = args.dispatch_options();
    if let Some(Route::TwoD(engine)) = route
        && engine.standalone()
        && b.summary.ruleset == Some(fast_unsteady_bundle::ruleset::RuleSet::Hecras70)
    {
        match fast_unsteady_2d::route::reference_output_requested() {
            Ok(true) => caps.omitted_outputs.entries.retain(|entry| {
                if entry.family != omitted_outputs::FAMILY_REFERENCE_OUTPUT {
                    return true;
                }
                // Keep an omission if preprocessing assigned no locations.
                let path = match entry.output {
                    omitted_outputs::REFERENCE_LINES_OUTPUT => {
                        "Geometry/Reference Lines/Internal Faces"
                    }
                    omitted_outputs::REFERENCE_POINTS_OUTPUT => {
                        return !b
                            .h5
                            .compound_number("Geometry/Reference Points/Attributes", "Cell Index")
                            .is_ok_and(|cells| cells.iter().any(|&cell| cell >= 0.0));
                    }
                    _ => return true,
                };
                !b.h5
                    .shape(path)
                    .is_ok_and(|s| s.is_some_and(|dims| dims.first().is_some_and(|n| *n > 0)))
            }),
            Ok(false) => {}
            Err(e) => return Err((2, e)),
        }
    }
    let restart = plan_restart(b, route, &mut caps, args.ic_oracle.as_deref(), options);
    let dss = dss_out::plan(b, &caps.omitted_outputs, args.dss_run(false));
    caps.omitted_outputs.settle_dss_output(&dss.missing());
    if !args.all_solvers
        && let Err(e) = b.h5.verify_source()
    {
        return Err((1, e));
    }
    // As `solve` refuses it, with the same key and detail.
    if caps.is_supported()
        && let Some(route) = route
        && let Err(e) = refuse_corrections(b, route, args)
    {
        let (key, detail) = solve_rejection(route.name(), &e);
        caps.features.push(Feature {
            key: key.to_owned(),
            detail,
            support: Support::Refused {
                planned: "unknown".to_owned(),
            },
        });
        caps.verdict = "refused";
    }
    Ok(Assessment {
        caps,
        route,
        restart,
    })
}

fn capability_exit_code(caps: &CapabilityReport) -> u8 {
    if caps.is_supported() {
        caps.omitted_outputs.exit_code()
    } else {
        3
    }
}

/// Applies `--correct-bc-node-index` to a bundle no other run uses.
fn apply_line_correction(b: &mut Arc<Bundle>, args: &Args) -> Result<(), String> {
    if args.corrections.bc_node_index {
        Arc::get_mut(b)
            .ok_or_else(|| {
                format!(
                    "{} needs a run of its own, not a shared plan",
                    node_index::CORRECT_BC_NODE_INDEX
                )
            })?
            .apply_every_boundary_line();
    }
    Ok(())
}

/// Says on stderr, before a run starts, what the plan uses that is not qualified and what is known
/// of it, and asks for a comparison.
fn warn_unqualified(args: &Args) {
    for (key, known) in &args.run_with_warning {
        eprintln!("{}", run_with_warning::warning(key, known));
    }
    if !args.run_with_warning.is_empty() {
        eprintln!("{}", run_with_warning::invitation());
    }
}

fn warning_records(args: &Args) -> Vec<serde_json::Value> {
    args.run_with_warning
        .iter()
        .map(|(key, known)| json!({"key": key, "known": known}))
        .collect()
}

/// Adds to a report the features the plan runs with although they are not qualified.
fn record_run_with_warning(report: &mut serde_json::Value, args: &Args) {
    if args.allows(fast_unsteady_2d::dw_substep::KEY) {
        report["known_differences"][fast_unsteady_2d::dw_substep::KEY] =
            json!(fast_unsteady_2d::dw_substep::DIFFERENCE);
    }
    if args.run_with_warning.is_empty() {
        return;
    }
    report["run_with_warning"] = serde_json::Value::Array(warning_records(args));
    report["share_results"] = json!(run_with_warning::invitation());
}

/// The `--allow-unqualified-feature` keys (and `--allow-unqualified-ruleset`) that would admit
/// the refusals of `caps`, found by assessing the plan again as `capabilities` does
/// ([`opt_in_hints`]). The caller's own opt-ins stay on in every assessment.
fn capability_hints(
    b: &Bundle,
    args: &Args,
    caps: &mut CapabilityReport,
) -> Result<Option<opt_in_hints::Hints>, String> {
    let candidates: Vec<&str> = dispatch::UNQUALIFIED_FEATURE_KEYS
        .iter()
        .copied()
        .filter(|key| !args.allow_unqualified.iter().any(|k| k == key))
        .collect();
    // find finishes with the exact grants it suggests. Keep that trial's typed
    // rejection so neither the broad search nor a failed elimination sets the verdict.
    let mut model_rejection = None;
    let hints = opt_in_hints::find(
        &hint_probe(caps),
        &candidates,
        !args.allow_unqualified_ruleset,
        |keys, ruleset| {
            let options = args.dispatch_options_with(keys, ruleset);
            let mut trial = dispatch::assess(b, options)?;
            plan_restart(
                b,
                trial.route,
                &mut trial.report,
                args.ic_oracle.as_deref(),
                options,
            );
            model_rejection = trial.model_rejection;
            Ok(opt_in_hints::Probe {
                model_rejected: model_rejection.is_some(),
                ..hint_probe(&trial.report)
            })
        },
    )?;
    let Some(mut hints) = hints else {
        return Ok(None);
    };
    let plan = run_with_warning::Plan::read(b, args.dispatch_options().solver)?;
    for key in &hints.keys {
        if let run_with_warning::Stance::Stop(what) = run_with_warning::stance(key, &plan) {
            hints.known_differences.insert(key.clone(), what);
        }
    }
    // Only refine the diagnostics of an already refused plan. A probe must
    // never grant features or replace independent refusals with trial results.
    if let Some(rejection) = model_rejection {
        caps.features.retain(|f| {
            matches!(f.support, Support::Supported)
                || !(dispatch::provisional_2d_key(&f.key)
                    || hints.admits.contains_key(&f.key)
                    || f.key == rejection.key)
        });
        caps.features.push(rejection);
    } else if plan.two_d
        && caps
            .refusals()
            .any(|f| !dispatch::provisional_2d_key(&f.key))
    {
        // A built route settled these bundle markers. Keep the actual gates
        // and their grants, including any still-unresolved structural refusal.
        caps.features.retain(|f| {
            matches!(f.support, Support::Supported)
                || !dispatch::provisional_2d_key(&f.key)
                || !hints.admits.contains_key(&f.key)
        });
        hints
            .admits
            .retain(|key, _| !dispatch::provisional_2d_key(key));
    }
    Ok(Some(hints))
}

/// The hints for a refused plan on stderr, unless the caller declined them.
fn print_hints(
    b: &Bundle,
    args: &Args,
    caps: &mut CapabilityReport,
) -> Option<opt_in_hints::Hints> {
    if args.no_opt_in_hints {
        return None;
    }
    match capability_hints(b, args, caps) {
        Ok(hints) => {
            for line in hints.iter().flat_map(opt_in_hints::lines) {
                eprintln!("{line}");
            }
            hints
        }
        // The verdict stands; only the hint is missing.
        Err(e) => {
            eprintln!("fast-unsteady: hint: opt-in probe failed: {e}");
            None
        }
    }
}

/// One stderr line per omitted output, and a note for each family that could not be checked.
fn warn_omitted(omitted: &OmittedOutputs) {
    for line in omitted.warning_lines() {
        eprintln!("{line}");
    }
    for u in &omitted.unchecked {
        eprintln!(
            "fast-unsteady: note: could not check {}: {}",
            u.family, u.reason
        );
    }
}

/// Expected total simulated hours for `read`/`setup` progress lines before the time loop starts,
/// matching the route's own `--stop-after-hours` cap (`capped_end_courant` for Courant-controlled
/// plans; base-step-aligned `capped_end_for_plan` for fixed-step plans).
fn expected_total_hours(
    plan: &fast_unsteady_bundle::PlanInfo,
    stop_after_hours: Option<f64>,
    is_courant: bool,
) -> Option<f64> {
    let start = fast_unsteady_results::time::parse_datetime(&plan.simulation_start).ok()?;
    let end = fast_unsteady_results::time::parse_datetime(&plan.simulation_end).ok()?;
    if let Some(hours) = stop_after_hours {
        let capped = if is_courant {
            fast_unsteady_results::bench_window::capped_end_courant(start, end, hours)
        } else {
            fast_unsteady_results::bench_window::capped_end_for_plan(plan, hours)
        };
        if let Ok(capped_end) = capped {
            let duration = capped_end - start;
            if duration > 0 {
                return Some(duration as f64 / 3600.0);
            }
        }
        return (hours.is_finite() && hours > 0.0).then_some(hours);
    }
    let duration = end - start;
    (duration > 0).then_some(duration as f64 / 3600.0)
}

/// The user-facing solver name (`mkl` or `faer`) for a backend label.
fn solver_of(backend: &str) -> &'static str {
    if backend.starts_with("mkl") || backend.starts_with("oneMKL") {
        "mkl"
    } else if backend.starts_with("faer") {
        "faer"
    } else {
        "native-skyline"
    }
}

/// Applies `--solver` to FD 1D plans that select the PARDISO solver (oneMKL by default).
fn select_fd_solver(requested: Option<&str>) -> Result<(), String> {
    use fast_unsteady_fd1d::{SparseBackend, set_sparse_backend};
    match requested {
        None => Ok(()),
        Some("mkl") => set_sparse_backend(SparseBackend::Mkl),
        Some("faer") => set_sparse_backend(SparseBackend::Faer),
        Some(other) => Err(format!("unsupported solver {other}")),
    }
}

fn solve_fv(
    b: &Bundle,
    args: &Args,
    crossings: bool,
    stop_end: Option<fast_unsteady_results::time::Instant>,
) -> Result<(PlanResult, &'static str), String> {
    let solve = if crossings {
        fast_unsteady_fv1d::plan::solve_crossings_with_stop
    } else {
        fast_unsteady_fv1d::plan::solve_with_stop
    };
    let options = args.dispatch_options();
    let backend = dispatch::fv_backend(options.solver, cfg!(feature = "mkl-link"));
    let _ = (b, solve, stop_end);
    match backend {
        #[cfg(feature = "faer")]
        dispatch::SolverChoice::Faer if options.allow_faer_fv_stage => {
            fast_unsteady_fv1d::plan::solve_faer_stage_with_stop(b, crossings, stop_end)
                .map(|r| (r, "faer-sparse-llt"))
        }
        #[cfg(feature = "faer")]
        dispatch::SolverChoice::Faer => solve(
            b,
            &mut fast_unsteady_fv1d::DefaultSolver::default(),
            stop_end,
        )
        .map(|r| (r, "faer-sparse-llt")),
        #[cfg(feature = "mkl-link")]
        dispatch::SolverChoice::Mkl => {
            solve(b, &mut fast_unsteady_fv1d::native_parity_solver(), stop_end)
                .map(|r| (r, "mkl-pardiso"))
        }
        _ => Err(format!(
            "FV backend {} is unavailable in this build",
            args.backend.as_deref().unwrap_or("default")
        )),
    }
}

/// The refusal key and detail of an engine error at solve time. A stop that opens with one of
/// the stable keys in `STOP_KEYS` reports under it; every other error is `route.solve_rejected`.
fn solve_rejection<'a>(route: &str, detail: &'a str) -> (&'a str, String) {
    match detail.split_once(": ") {
        Some((key, rest))
            if fast_unsteady_2d::same_mesh::STOP_KEYS.contains(&key)
                || fast_unsteady_2d::route::DIAGNOSTIC_KEYS.contains(&key)
                || fast_unsteady_2d::corrections::REFUSAL_KEYS.contains(&key) =>
        {
            (key, format!("{route}: {rest}"))
        }
        _ => ("route.solve_rejected", format!("{route}: {detail}")),
    }
}

/// A routed plan whose engine rejected it at solve time: nothing was written.
fn refused_at_solve(libm: &Option<serde_json::Value>, route: Route, detail: String) -> ExitCode {
    let (key, detail) = solve_rejection(route.name(), &detail);
    print(&json!({
        "schema": "fast-unsteady-solve/v1",
        "verdict": "refused",
        "output_written": false,
        "libm": libm,
        "refusals": [{
            "key": key,
            "detail": detail,
            "support": "refused",
            "planned": "unknown",
        }],
    }));
    ExitCode::from(3)
}

fn setting_refusal_entry(refusal: &solver_env::SettingRefusal) -> serde_json::Value {
    json!({
        "key": refusal.key,
        "detail": refusal.detail,
        "support": "refused",
        "planned": "unknown",
    })
}

/// A solver setting that cannot be used, a request for the VRAM-resident path or for the withdrawn
/// multirate mode: refused before the model is read, exit 3, nothing written. `solve`,
/// `capabilities` and the batch commands print the typed entry in their usual report shape; `time`
/// and `advise` follow their other refusals (a line on stderr).
fn setting_refused(cmd: &str, refusal: &solver_env::SettingRefusal) -> ExitCode {
    let entry = setting_refusal_entry(refusal);
    eprintln!(
        "fast-unsteady: refused: {}: {}",
        refusal.key, refusal.detail
    );
    match cmd {
        "capabilities" => print(&json!({
            "schema": "fast-unsteady-capabilities/v1",
            "verdict": "refused",
            "refusals": [entry],
        })),
        "solve" | advise::PROBE => print(&json!({
            "schema": "fast-unsteady-solve/v1",
            "verdict": "refused",
            "output_written": false,
            "libm": null,
            "refusals": [entry],
        })),
        "solve-ensemble" => print(&json!({"solve_ensemble": {
            "verdict": "refused",
            "output_written": false,
            "all_ok": false,
            "refusals": [entry],
        }})),
        "solve-dag" => print(&json!({
            "schema": dag::SCHEMA,
            "verdict": "refused",
            "output_written": false,
            "refusals": [entry],
        })),
        _ => {}
    }
    ExitCode::from(3)
}

/// The GPU AGMG plugin accepts a solve when `||r||^2 <= (tol * ||b||)^2 * 1.05`
/// (`cuda/agmg_plugin.cu`, the `converged` test), so the residual it accepts is up to
/// `sqrt(1.05)` times the tolerance. Reported with the settings so the figure a run records is
/// the one the solver applied.
#[cfg(feature = "gpu-amg")]
const GPU_ACCEPTANCE_FACTOR_SQUARED: f64 = 1.05;

/// The solver that ran. A `gpu-amg` run that made no GPU solve ran every system on the CPU AMG
/// solver and is reported as `amg`; the device name is never the evidence, the solve count is.
fn solver_ran(backend: Backend) -> &'static str {
    if backend.is_resident() {
        backend.name()
    } else {
        method_ran(backend).name()
    }
}

/// The linear method that ran, by the same evidence.
fn method_ran(backend: Backend) -> LinearMethod {
    #[cfg(feature = "gpu-amg")]
    if backend == Backend::GpuAmg && fast_unsteady_gpu_dw_cuda::stats().solves == 0 {
        return LinearMethod::Amg;
    }
    backend.method()
}

/// The CPU AMG settings in force and what the solver did, for `amg` and `gpu-amg` (whose small
/// systems go to this solver). `null` for every other solver.
fn amg_report(backend: Backend) -> serde_json::Value {
    if !backend.is_amg() {
        return serde_json::Value::Null;
    }
    let o = fast_unsteady_linalg::amg::options();
    let s = fast_unsteady_linalg::amg::run_stats();
    json!({
        "role": if backend == Backend::GpuAmg {
            "the CPU solver for systems under min_n (delegated by gpu-amg)"
        } else if backend.is_resident() {
            "not run (the VRAM-resident engine steps on the device)"
        } else {
            "the solver that ran"
        },
        "tolerance": o.tol,
        "max_iters": o.max_iters,
        "threads": o.threads,
        "threads_note": "0 means all available cores",
        "par_min_n": o.par_min_n,
        "smoother": o.effective_smoother().name(),
        "v_fp32": o.v_fp32,
        "chebyshev_degree": o.cheb_degree,
        "chebyshev_ratio": o.cheb_ratio,
        "fp32_cycles": s.fp32_cycles,
        "fp32_cycle_fallbacks": s.fp32_cycle_fallback,
        "solves": s.solves,
        "dense_direct_solves": s.dense_direct_solves,
        "iterations": s.iterations,
        "max_iterations": s.max_iterations,
        "full_setups": s.full_setups,
        "diag_refreshes": s.diag_refreshes,
        "skipped_factors": s.skipped_factors,
        "guard_events": s.guard_events(),
    })
}

/// The CPU Jacobi settings in force and what the solver did; `null` when it did not run.
fn cpu_jacobi_report(linear_solver: &str) -> serde_json::Value {
    use fast_unsteady_linalg::jacobi;
    if linear_solver != "jacobi-pcg" {
        return serde_json::Value::Null;
    }
    let s = jacobi::run_stats();
    // The solve read the same environment, so this cannot fail here.
    let o = match jacobi::request(
        |name| {
            std::env::var(name)
                .ok()
                .or_else(|| (name == jacobi::SWE_JACOBI_ENV).then(|| "1".into()))
        },
        1,
    ) {
        Ok(Some((_, options))) => options,
        _ => jacobi::JacobiOptions::default(),
    };
    json!({
        "tolerance": o.tol,
        "absolute_tolerance": o.abs_tol,
        "max_iters": o.max_iters,
        "polish": o.polish,
        "certificate": "strict-schur-collatz",
        "enclosure_audit": o.audit,
        "kernel": o.kernel.name(),
        "solves": s.solves,
        "iterations": s.iterations,
        "iterations_per_solve": s.iterations as f64 / s.solves.max(1) as f64,
        "iterations_per_row": s.row_iterations as f64 / s.rows.max(1) as f64,
        "max_iterations": s.max_iterations,
        "rows": s.rows,
        "fallback_solves": s.fallbacks,
        "direct_solvers_made": s.direct_solvers,
        "solve_s": s.solve_ns as f64 * 1e-9,
        "peak_bytes": s.peak_bytes,
    })
}

/// The cycle a `FAST_UNSTEADY_GPU_AMG_CYCLE` value selects, by name.
#[cfg(feature = "gpu-amg")]
fn cycle_name(mode: i32) -> &'static str {
    use fast_unsteady_gpu_dw_cuda::loader::{CYCLE_ADAPTIVE, CYCLE_KTOP2_FCG1, CYCLE_V_PCG};
    match mode {
        CYCLE_ADAPTIVE => "adaptive",
        CYCLE_V_PCG => "v-pcg",
        CYCLE_KTOP2_FCG1 => "k-top2-fcg4",
        fast_unsteady_gpu_dw_cuda::loader::CYCLE_RELAXED_W => "relaxed-w-fcg4",
        _ => "unknown",
    }
}

/// The GPU hybrid settings in force and what the run did, for `gpu-amg`; `null` otherwise. The
/// settings are read back from the solver crate (the set `solver_env` validated and installed),
/// not parsed a second time. `gpu_solves` is the evidence the GPU ran; with 0 the run is a CPU
/// AMG result and `solver` says `amg`.
#[cfg(feature = "gpu-amg")]
fn gpu_amg_report(backend: Backend) -> serde_json::Value {
    if backend.method() != LinearMethod::GpuAmg {
        return serde_json::Value::Null;
    }
    let o = fast_unsteady_gpu_dw_cuda::options();
    let s = fast_unsteady_gpu_dw_cuda::stats();
    let cpu = fast_unsteady_linalg::amg::options();
    let swe = fast_unsteady_gpu_dw_cuda::vram_swe_stats();
    // The plugin is named only when this run loaded it; asking otherwise would load it now.
    let plugin = (s.solves > 0 || s.vram_dw.vram_dw_steps > 0 || swe.is_some())
        .then(|| fast_unsteady_gpu_dw_cuda::AgmgLibrary::global().ok())
        .flatten()
        .map(|library| library.loaded_path().to_owned());
    let plugin_bytes = plugin
        .as_deref()
        .and_then(|path| std::fs::metadata(path).ok())
        .map(|m| m.len());
    let exec = classify_gpu_execution(
        backend,
        s.solves,
        s.cpu_delegated_solves,
        s.max_delegated_n,
        o.min_n,
    );
    json!({
        "execution_backend": exec.execution_backend,
        "delegated_to_cpu_reason": exec.gpu_delegation.as_ref().map(|d| d.reason),
        "device_note": exec.device_note,
        "gpu_solves": s.solves,
        "cpu_delegated_solves": s.cpu_delegated_solves,
        "max_delegated_n": (s.max_delegated_n > 0).then_some(s.max_delegated_n),
        "device_name": s.device_name,
        "device_vram_bytes": s.vram_bytes,
        "gpu_iterations": s.total_iters,
        "gpu_solve_s": s.gpu_solve_s,
        "gpu_setup_s": s.gpu_setup_s,
        "krylov_iters_median": s.iters_median,
        "krylov_iters_p95": s.iters_p95,
        "krylov_iters_max": s.iters_max,
        "num_levels": s.num_levels,
        "coarsest_n": s.coarsest_n,
        "operator_complexity": s.operator_complexity,
        "diag_refreshes": s.diag_refreshes,
        "galerkin_refreshes": s.galerkin_refreshes,
        "min_n": o.min_n,
        "tolerance": o.tol,
        "max_iters": o.max_iters,
        "acceptance_factor_squared": GPU_ACCEPTANCE_FACTOR_SQUARED,
        "effective_relative_tolerance": o.tol * GPU_ACCEPTANCE_FACTOR_SQUARED.sqrt(),
        "cycle": cycle_name(o.cycle_mode),
        "precision": o.precision.name(),
        "freeze_steps": o.freeze_steps,
        "pod_k": o.pod_k,
        "vram_active": o.vram_active,
        "device_id": o.device_id,
        "max_vram_mb": o.max_vram_mb,
        "cpu_delegate_tolerance": o.tol.min(cpu.tol),
        "cpu_delegate_max_iters": o.max_iters.max(cpu.max_iters),
        "plugin": plugin,
        "plugin_bytes": plugin_bytes,
        "vram_resident_path": if backend.is_resident() { "resident" } else { "absent" },
        "vram_dw": {
            "vram_dw_steps": s.vram_dw.vram_dw_steps,
            "gpu_forcing_s": s.vram_dw.gpu_forcing_s,
            "gpu_assemble_s": s.vram_dw.gpu_assemble_s,
            "gpu_refresh_s": s.vram_dw.gpu_refresh_s,
            "gpu_rows_spmv_s": s.vram_dw.gpu_rows_spmv_s,
            "gpu_solve_s": s.vram_dw.gpu_solve_s,
            "readbacks": s.vram_dw.readbacks,
            "vram_used_bytes": s.vram_dw.vram_used_bytes,
            "num_levels": s.vram_dw.num_levels,
            "coarsest_n": s.vram_dw.coarsest_n,
            "operator_complexity": s.vram_dw.operator_complexity,
            "krylov_iters_median": s.vram_dw.krylov_iters_median,
            "krylov_iters_p95": s.vram_dw.krylov_iters_p95,
            "krylov_iters_max": s.vram_dw.krylov_iters_max,
            "newton_solves": s.vram_dw.newton_solves,
            "outer_iterations": s.vram_dw.outer_iterations,
            "krylov_iters_total": s.vram_dw.krylov_iters_total,
            "dry_step_skip": s.vram_dw.dry_step_skip,
            "dry_steps_skipped": s.vram_dw.dry_steps_skipped,
            "face_velocity_envelope": s.vram_dw.face_velocity_envelope,
            "cert_mode": s.vram_dw.cert_mode,
            "coarse_refresh": {
                "selective": fast_unsteady_linalg::settings::switch("FAST_UNSTEADY_GPU_AMG_SELECTIVE_REFRESH", false),
                "full": s.vram_dw.coarse_full,
                "skipped": s.vram_dw.coarse_skipped,
                "retries": s.vram_dw.coarse_retries,
            },
            "cert_accept": {
                "norm_only": s.vram_dw.cert_accept_norm_only,
                "cert_only": s.vram_dw.cert_accept_cert_only,
                "both": s.vram_dw.cert_accept_both,
                "none": s.vram_dw.cert_accept_none,
            },
            "cert_sliver_cells": s.vram_dw.cert_sliver_cells,
            "cert_enclosure": (s.vram_dw.cert_mode == "enclosure").then(|| json!({
                "shown": s.vram_dw.enclosure_shown,
                "not_shown": s.vram_dw.enclosure_not_shown,
                "extra_iters": s.vram_dw.enclosure_extra_iters,
            })),
            "rebuilds": {
                "wet": s.vram_dw.rebuilds_wet,
                "dt": s.vram_dw.rebuilds_dt,
                "iters": s.vram_dw.rebuilds_iters,
            },
        },
        // The device-to-host transfers of the resident engines. `blocking` ones held the solver;
        // `rows` went over on a stream of their own.
        "vram_io": (backend == Backend::GpuAmgVram).then(|| {
            let io = fast_unsteady_gpu_dw_cuda::gpu_io_stats();
            json!({
                "mode": if fast_unsteady_gpu_dw_cuda::async_io_enabled() {"async"} else {"sync"},
                "async_sessions": io.async_sessions,
                "rows": io.rows,
                "row_bytes": io.row_bytes,
                "row_copy_s": io.copy_s,
                "solver_wait_s": io.slot_wait_s,
                "ring_pinned_bytes": io.pinned_bytes,
                "ring_vram_bytes": io.vram_bytes,
                "blocking_reads": io.blocking_reads,
                "blocking_bytes": io.blocking_bytes,
                "blocking_s": io.blocking_s,
            })
        }),
        "vram_swe": swe.map(|swe| json!({
            "steps": swe.steps,
            "sweeps": swe.sweeps,
            "pressure_solves": swe.pressure_solves,
            "fp32_ir": {
                "enabled": fast_unsteady_linalg::settings::switch("FAST_UNSTEADY_GPU_SWE_FP32_IR", false),
                "attempts": swe.ir_attempts,
                "certified": swe.ir_certified,
                "fallbacks": swe.ir_fallbacks,
            },
            "krylov_iters_total": swe.krylov_iters,
            "gpu_solve_s": swe.solve_s,
            "gpu_refresh_s": swe.refresh_s,
            "gpu_step_s": swe.step_s,
            "readback_s": swe.readback_s,
            "vram_used_bytes": swe.vram_used_bytes,
            "device_name": swe.device_name,
        })),
    })
}

#[cfg(not(feature = "gpu-amg"))]
fn gpu_amg_report(_backend: Backend) -> serde_json::Value {
    serde_json::Value::Null
}

/// GPU device name and peak device allocation bytes for a 2D solve, or `(None, None)` when
/// running on the CPU (including `gpu-amg` runs where all solves delegated to CPU AMG).
#[cfg(feature = "gpu-amg")]
fn gpu_device_metrics(backend: Backend) -> (Option<String>, Option<u64>) {
    if backend.method() != LinearMethod::GpuAmg {
        return (None, None);
    }
    let s = fast_unsteady_gpu_dw_cuda::stats();
    let swe = fast_unsteady_gpu_dw_cuda::vram_swe_stats();
    if backend == Backend::GpuAmg && s.solves == 0 {
        return (None, None);
    }
    let device = swe
        .as_ref()
        .and_then(|st| (!st.device_name.is_empty()).then(|| st.device_name.clone()))
        .or_else(|| s.device_name.filter(|n| !n.is_empty()));
    let peak_bytes = if backend.is_resident() {
        let io_vram = fast_unsteady_gpu_dw_cuda::gpu_io_stats().vram_bytes;
        if let Some(st) = swe.as_ref() {
            st.vram_used_bytes.saturating_add(io_vram)
        } else {
            s.vram_dw.vram_used_bytes.saturating_add(io_vram)
        }
    } else {
        s.peak_vram_used_bytes
    };
    (device, (peak_bytes > 0).then_some(peak_bytes))
}

#[cfg(not(feature = "gpu-amg"))]
fn gpu_device_metrics(_backend: Backend) -> (Option<String>, Option<u64>) {
    (None, None)
}

/// Machine-readable CPU delegation summary for a hybrid `gpu-amg` solve that delegated some or
/// all linear solves to CPU AMG (or made zero GPU solves). `None` for CPU-only solvers, resident
/// GPU runs, `--placeholder`, and hybrid runs where every solve ran on the GPU.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
struct GpuDelegation {
    /// `"below_min_n"`, `"partial_below_min_n"`, or `"no_linear_solves"`.
    reason: &'static str,
    gpu_solves: u64,
    cpu_delegated_solves: u64,
    min_n: usize,
    max_delegated_n: Option<u64>,
}

/// Top-level execution backend and device-delegation telemetry for a `solve` JSON receipt.
#[derive(Clone, Debug, PartialEq, Eq)]
struct DeviceExecution {
    /// `"cpu"`, `"cpu_delegated"`, `"hybrid"`, or `"gpu"`.
    execution_backend: &'static str,
    /// Human-readable explanation when `gpu-amg` ran on CPU or split GPU/CPU; `None` otherwise.
    device_note: Option<String>,
    /// Machine-readable hybrid CPU delegation counts and threshold; `None` when not applicable.
    gpu_delegation: Option<GpuDelegation>,
}

impl DeviceExecution {
    const fn cpu() -> Self {
        Self {
            execution_backend: "cpu",
            device_note: None,
            gpu_delegation: None,
        }
    }

    const fn gpu() -> Self {
        Self {
            execution_backend: "gpu",
            device_note: None,
            gpu_delegation: None,
        }
    }
}

/// Classify what executed a 2D solve (`cpu`, `cpu_delegated`, `hybrid`, or `gpu`) and explain why
/// `device` is `null` (or why some solves delegated to CPU) on hybrid `gpu-amg` runs.
fn classify_gpu_execution(
    backend: Backend,
    gpu_solves: u64,
    cpu_delegated_solves: u64,
    max_delegated_n: u64,
    min_n: usize,
) -> DeviceExecution {
    if backend.is_resident() {
        return DeviceExecution::gpu();
    }
    if backend != Backend::GpuAmg {
        return DeviceExecution::cpu();
    }
    let max_n = (max_delegated_n > 0).then_some(max_delegated_n);
    if gpu_solves == 0 {
        let (reason, device_note) = if cpu_delegated_solves > 0 {
            let note = match max_n {
                Some(n) => format!(
                    "Ran on CPU AMG: all {cpu_delegated_solves} linear solves had at most {n} \
                     active unknowns, below the hybrid GPU threshold (min_n={min_n})."
                ),
                None => format!(
                    "Ran on CPU AMG: all {cpu_delegated_solves} linear solves were below the \
                     hybrid GPU threshold (min_n={min_n})."
                ),
            };
            ("below_min_n", note)
        } else {
            (
                "no_linear_solves",
                format!(
                    "No GPU linear solves ran (0 linear solves; hybrid GPU threshold min_n={min_n})."
                ),
            )
        };
        DeviceExecution {
            execution_backend: "cpu_delegated",
            device_note: Some(device_note),
            gpu_delegation: Some(GpuDelegation {
                reason,
                gpu_solves: 0,
                cpu_delegated_solves,
                min_n,
                max_delegated_n: max_n,
            }),
        }
    } else if cpu_delegated_solves > 0 {
        let note = match max_n {
            Some(n) => format!(
                "Hybrid GPU/CPU AMG: {gpu_solves} linear solves ran on GPU and \
                 {cpu_delegated_solves} smaller systems (max n={n} < min_n={min_n}) ran on CPU AMG."
            ),
            None => format!(
                "Hybrid GPU/CPU AMG: {gpu_solves} linear solves ran on GPU and \
                 {cpu_delegated_solves} smaller systems (< min_n={min_n}) ran on CPU AMG."
            ),
        };
        DeviceExecution {
            execution_backend: "hybrid",
            device_note: Some(note),
            gpu_delegation: Some(GpuDelegation {
                reason: "partial_below_min_n",
                gpu_solves,
                cpu_delegated_solves,
                min_n,
                max_delegated_n: max_n,
            }),
        }
    } else {
        DeviceExecution {
            execution_backend: "hybrid",
            device_note: None,
            gpu_delegation: None,
        }
    }
}

/// Execution backend and CPU-delegation telemetry for a 2D solve from process GPU statistics.
#[cfg(feature = "gpu-amg")]
fn device_execution(backend: Backend) -> DeviceExecution {
    let o = fast_unsteady_gpu_dw_cuda::options();
    let s = fast_unsteady_gpu_dw_cuda::stats();
    classify_gpu_execution(
        backend,
        s.solves,
        s.cpu_delegated_solves,
        s.max_delegated_n,
        o.min_n,
    )
}

#[cfg(not(feature = "gpu-amg"))]
fn device_execution(backend: Backend) -> DeviceExecution {
    classify_gpu_execution(backend, 0, 0, 0, 4096)
}

/// Actual CPU solver thread count used for a 2D/coupled solve, or `None` when stepping on a GPU.
fn actual_2d_threads(
    engine: Engine2d,
    backend: Backend,
    cells: Option<u64>,
    loop_threads: usize,
) -> Option<usize> {
    if backend.is_resident() {
        return None;
    }
    let solver_threads = match method_ran(backend) {
        LinearMethod::Faer => {
            #[cfg(feature = "faer")]
            {
                let opts = *fast_unsteady_linalg::faer_spd::options();
                let is_dw = matches!(
                    engine,
                    Engine2d::DiffusionWave
                        | Engine2d::CoupledDiffusionWave
                        | Engine2d::CoupledFv1dDiffusionWave
                        | Engine2d::DirectCoupledDiffusionWave
                );
                match cells {
                    Some(n) => {
                        let rows = usize::try_from(n).unwrap_or(usize::MAX);
                        let effective = if is_dw { opts.for_mesh(rows) } else { opts };
                        effective.factor_threads(rows).max(1)
                    }
                    None => opts.threads.max(1),
                }
            }
            #[cfg(not(feature = "faer"))]
            {
                1
            }
        }
        LinearMethod::Mkl => fast_unsteady_2d::route::mkl_threads(engine, cells).max(1),
        LinearMethod::Amg => {
            let t = fast_unsteady_linalg::amg::options().threads;
            if t == 0 {
                std::thread::available_parallelism().map_or(1, usize::from)
            } else {
                t
            }
        }
        LinearMethod::GpuAmg => 1,
    };
    Some(loop_threads.max(solver_threads))
}

fn htab_warning(entries: &[fast_unsteady_fd1d::engine::RatingExtrapolation]) -> Option<String> {
    if entries.is_empty() {
        return None;
    }
    let trials: u64 = entries.iter().map(|e| e.counts.trials).sum();
    let accepted: u64 = entries.iter().map(|e| e.counts.accepted).sum();
    Some(format!(
        "Extrapolated beyond bridge/culvert HTAB rating curves at {} crossing(s) \
         in {trials} trials and {accepted} accepted states. See engine_report.summary.htab_extrapolations.",
        entries.len()
    ))
}

/// Actual CPU solver thread count used for a 1D solve.
fn actual_1d_threads(route: Route, solver: &str, rows: usize) -> usize {
    #[cfg(feature = "faer")]
    if matches!(route, Route::Fv1d { .. }) && solver == "faer" {
        return fast_unsteady_linalg::faer_spd::options()
            .factor_threads(rows)
            .max(1);
    }
    let _ = (route, solver, rows);
    1
}

/// The stderr note for a `gpu-amg` run in which some or all systems were solved on the CPU, or
/// `None` when every solve ran on the GPU. A run with no GPU solve is a CPU AMG result.
#[cfg(feature = "gpu-amg")]
fn gpu_amg_notice(s: &fast_unsteady_gpu_dw_cuda::GpuAmgStats, min_n: usize) -> Option<String> {
    if s.solves == 0 {
        Some(format!(
            "fast-unsteady: note: --solver gpu-amg made no GPU solve ({} solves of systems under \
             min_n={min_n} ran on the CPU AMG solver); this is a CPU AMG result, and \
             engine_report.solver says amg",
            s.cpu_delegated_solves
        ))
    } else if s.cpu_delegated_solves > 0 {
        Some(format!(
            "fast-unsteady: note: --solver gpu-amg made {} GPU solves; {} solves of systems under \
             min_n={min_n} ran on the CPU AMG solver",
            s.solves, s.cpu_delegated_solves
        ))
    } else {
        None
    }
}

fn check_output_policy(full: bool, pack: bool, si: bool) -> Result<(), String> {
    if si && (!full || pack) {
        return Err("SI Units require --output-profile full without --campaign-pack".into());
    }
    Ok(())
}

/// An HDF external filename is relative to the containing output file, even
/// when a writer builds the file in another directory before publication.
fn validate_shared_geometry(b: &Bundle, dest: &Path, link: &str) -> Result<(), String> {
    let path = dest.parent().unwrap_or(Path::new("")).join(link);
    let shared = fast_unsteady_bundle::hdf::H5::open(&path)
        .map_err(|e| format!("--shared-geometry {}: {e}", path.display()))?;
    if !shared.exists("Geometry")? {
        return Err(format!(
            "--shared-geometry {} has no Geometry group",
            path.display()
        ));
    }
    if let Some(diff) = b.h5.mesh_difference(&shared, "Geometry")? {
        return Err(format!(
            "--shared-geometry {} differs from the plan at {diff}",
            path.display()
        ));
    }
    shared.verify_source()
}

fn command_help(command: &str) -> Option<String> {
    let mut help = String::new();
    let mut include = false;
    for line in USAGE.lines() {
        if let Some(rest) = line.strip_prefix("  fast-unsteady ") {
            include = rest.split_whitespace().next() == Some(command);
        }
        if include {
            help.push_str(line);
            help.push('\n');
        }
    }
    (!help.is_empty()).then_some(help)
}

/// The start of a process that runs one solve, until that solve takes it for its receipt.
static PROCESS_START: std::sync::Mutex<Option<Instant>> = std::sync::Mutex::new(None);

fn main() -> ExitCode {
    let started = Instant::now();
    let mut argv: Vec<String> = std::env::args().skip(1).collect();
    match argv.as_slice() {
        [flag] if matches!(flag.as_str(), "--version" | "-V") => {
            println!("fast-unsteady {}", env!("CARGO_PKG_VERSION"));
            return ExitCode::SUCCESS;
        }
        [command, flag] if matches!(flag.as_str(), "--help" | "-h") => {
            if let Some(help) = command_help(command) {
                print!("{help}");
                return ExitCode::SUCCESS;
            }
        }
        _ => {}
    }
    // Desktop's two spellings grant one named feature each. Keep every other command,
    // including the individual capability check, on its existing argument grammar.
    if argv.first().is_some_and(|cmd| cmd == "capabilities")
        && argv.iter().any(|s| s == "--all-solvers")
    {
        for flag in &mut argv {
            if matches!(
                flag.as_str(),
                "--allow-unqualified" | "--allow-experimental"
            ) {
                *flag = "--allow-unqualified-feature".into();
            }
        }
    }
    if let Some(i) = argv.iter().position(|s| s == "--events") {
        if !matches!(
            argv.first().map(String::as_str),
            Some("solve" | "solve-ensemble" | "solve-dag")
        ) || argv.get(i + 1).map(String::as_str) != Some("ndjson")
        {
            return fail(
                2,
                "use --events ndjson with solve, solve-ensemble or solve-dag",
            );
        }
        argv.drain(i..i + 2);
        NDJSON.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    // Before a command that reads a plan opens or creates anything. `advise` starts its probes
    // without such a setting.
    if let Some(
        cmd @ ("inspect" | "capabilities" | "solve" | "time" | "solve-ensemble" | "solve-dag"),
    ) = argv.first().map(String::as_str)
        && let Err(e) = step_stats::refuse_probe_settings()
    {
        let key = step_stats::PROBE_SETTING_KEY;
        let detail = e
            .trim_start_matches(key)
            .trim_start_matches(": ")
            .to_owned();
        return setting_refused(cmd, &solver_env::SettingRefusal { key, detail });
    }
    let command = argv.first().map_or("", String::as_str);
    if matches!(
        command,
        "capabilities"
            | "solve"
            | "time"
            | "solve-ensemble"
            | "solve-dag"
            | "advise"
            | advise::PROBE
    ) {
        // `process_env` takes a value that is not Unicode for unset; here it still is a request.
        let asked = withdrawn::multirate_requests(&argv, &|name| {
            std::env::var_os(name).map(|value| value.to_string_lossy().into_owned())
        });
        if let Some(refusal) = withdrawn::multirate_refusal(&asked) {
            return setting_refused(command, &refusal);
        }
    }
    // The lines name no plan, so several solves in one process could not be told apart.
    if command != "solve" && argv.iter().any(|a| a == "--progress") {
        return fail(2, "--progress is for solve");
    }
    // Each plan of a batch is solved under its own rules.
    if matches!(command, "solve-ensemble" | "solve-dag") && argv.iter().any(|a| a == "--ruleset") {
        return fail(2, format!("--ruleset does not go with {command}"));
    }
    if command == "solve-ensemble" {
        return ensemble::run(
            &argv[1..],
            run_with_writer,
            ExitCode::from(omitted_outputs::WARNING_EXIT_CODE),
        );
    }
    if command == "advise" {
        // It opens the plan itself before it passes the flags on to its probes.
        if let Some(i) = argv.iter().position(|a| a == "--ruleset")
            && let Err(e) = named_ruleset(argv.get(i + 1)).and_then(ruleset::request)
        {
            return fail(2, e);
        }
        return advise::run(&argv[1..]);
    }
    if argv.first().map(String::as_str) == Some(advise::PROBE) {
        return match advise::read_probe(&argv[1..]) {
            Ok((command, probe)) => run_command(&command, None, Some(probe)),
            Err(e) => fail(2, e),
        };
    }
    if command == "solve-dag" {
        return dag::run(
            &argv[1..],
            run,
            ExitCode::from(omitted_outputs::WARNING_EXIT_CODE),
        );
    }
    if argv.first().map(String::as_str) == Some("solve") {
        *PROCESS_START.lock().unwrap_or_else(|e| e.into_inner()) = Some(started);
        let repeat = match profile::repeat(std::env::var(profile::REPEAT_ENV).ok().as_deref()) {
            Ok(repeat) => repeat,
            Err(e) => return fail(2, e),
        };
        if repeat > 1 {
            // A command line that does not parse is reported by the one run it then gets.
            let out = parse(&argv[1..]).ok().and_then(|args| args.out);
            return profile::run(&argv, out.as_deref(), repeat, |argv, publish| {
                RECEIPT_TO_STDERR.store(!publish, std::sync::atomic::Ordering::SeqCst);
                run(argv)
            });
        }
    }
    run(&argv)
}

/// Overrides `--threads` as the oneMKL thread count of a 2D diffusion-wave solve.
const MKL_THREADS_ENV: &str = "FAST_UNSTEADY_MKL_THREADS";

fn mkl_thread_request(threads: usize, env: Option<String>) -> Result<usize, String> {
    match env {
        Some(value) if !value.is_empty() => value
            .parse::<usize>()
            .ok()
            .filter(|&n| n >= 1)
            .ok_or_else(|| {
                format!("{MKL_THREADS_ENV} needs an integer of at least 1, got {value}")
            }),
        _ => Ok(threads),
    }
}

fn run(argv: &[String]) -> ExitCode {
    run_command(argv, None, None)
}

fn run_with_writer(argv: &[String], writer: Option<ensemble::Writer<'_>>) -> ExitCode {
    run_command(argv, writer, None)
}

/// `probe` goes with the command [`advise::PROBE`], and with no other.
fn run_command(
    argv: &[String],
    writer: Option<ensemble::Writer<'_>>,
    probe: Option<step_stats::Probe>,
) -> ExitCode {
    // The solve's clock: its receipt's `total_s` is the wall time from here. A process of one
    // solve starts it at `main`; a storm of an ensemble, or a repeat, starts its own.
    let t0 = (PROCESS_START.lock().unwrap_or_else(|e| e.into_inner()))
        .take()
        .unwrap_or_else(Instant::now);
    let _ = fast_unsteady_2d::phases::take();
    let Some(cmd) = argv.first() else {
        return fail(2, USAGE);
    };
    if cmd == "--help" || cmd == "-h" || cmd == "help" {
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let mut args = match parse(&argv[1..]) {
        Ok(a) => a,
        Err(e) => return fail(2, format!("{e}\n\n{USAGE}")),
    };
    if args.allows(dispatch::RAS2025_INFILTRATION)
        && (cmd != "solve" || args.physics != PhysicsMode::Ras2025Explicit)
    {
        return setting_refused(
            cmd,
            &solver_env::SettingRefusal {
                key: dispatch::RAS2025_INFILTRATION,
                detail: "in-solver infiltration requires solve --physics ras2025-explicit".into(),
            },
        );
    }
    if args.all_solvers && cmd != "capabilities" {
        return fail(2, "--all-solvers is for capabilities");
    }
    if args.allows(dispatch::FIRST_STEP_DRY_RAIN)
        && (cmd != "solve" || args.physics != PhysicsMode::Ras2025Explicit)
    {
        return setting_refused(
            cmd,
            &solver_env::SettingRefusal {
                key: dispatch::FIRST_STEP_DRY_RAIN,
                detail: "first-step dry rain requires solve --physics ras2025-explicit".into(),
            },
        );
    }
    // Keep every research result in the Mode 2 namespace. The Mode 1 admission
    // guard still refuses batch calls and any request missing the physics grant.
    if cmd == "solve"
        && let Some(code) = mode2::admitted(&args, &argv[1..])
    {
        return code;
    }
    if args.mode2_sidecar.is_some() && args.physics != PhysicsMode::SweSx {
        return fail(2, "--mode2-sidecar requires --physics swe-sx");
    }
    if args.backend.as_deref() == Some("gpu")
        && !matches!(
            args.physics,
            PhysicsMode::Ras2025Explicit | PhysicsMode::SweSx
        )
    {
        return fail(2, "--solver gpu requires --physics ras2025-explicit");
    }
    if (args.switches.envelope_only || args.output_profile.is_slim())
        && (!matches!(cmd.as_str(), "solve" | advise::PROBE) || args.placeholder)
    {
        return fail(
            2,
            format!(
                "--output-profile {} requires a computed 2D solve",
                args.output_profile.as_str()
            ),
        );
    }
    if args.shared_geometry.is_some()
        && matches!(
            args.output_profile,
            OutputProfile::Full | OutputProfile::FimSlimFullGeom
        )
    {
        return fail(
            2,
            "--shared-geometry requires --output-profile fim-slim or envelope-only",
        );
    }
    // oneMKL fixes its threading layer at its first call (the capability report reads the runtime
    // version), so the thread count of a 2D MKL solve (`route::mkl_threads`) is asked for here.
    if matches!(cmd.as_str(), "solve" | "time" | advise::PROBE)
        && args.backend.as_deref().is_none_or(|b| b == "mkl")
    {
        match mkl_thread_request(args.threads, std::env::var(MKL_THREADS_ENV).ok()) {
            Ok(threads) => fast_unsteady_linalg::request_mkl_threads(threads),
            Err(e) => return fail(2, e),
        }
    }
    let takes_settings = matches!(
        cmd.as_str(),
        "capabilities" | "solve" | "time" | advise::PROBE
    );
    let request = match RunRequest::settle(&args, takes_settings) {
        Ok(request) => request,
        Err(Stop::Invalid(e)) => return fail(2, e),
        Err(Stop::Refused(refusal)) => return setting_refused(cmd, &refusal),
    };
    // The AMG settings in the environment are read strictly, and a request for the VRAM-resident
    // path is refused, before the model is opened. The validated settings are installed in the
    // solver crates, so the values a run reports are the values its solver used.
    if takes_settings {
        if let Err(refusal) = solver_env::check_switches(&settings::process_env) {
            return setting_refused(cmd, &refusal);
        }
        match solver_env::check(
            args.solver_family(),
            args.vram_flag.as_deref(),
            &settings::process_env,
        ) {
            Ok(settings) => settings.install(),
            Err(refusal) => return setting_refused(cmd, &refusal),
        }
    }
    // The opt-in storm multiplier holds for the rest of this command.
    let _rain_scale = match request.begin() {
        Ok(guard) => guard,
        Err(e) => return fail(2, e),
    };
    let require_intel_libm = match libm::intel_required_by_env() {
        Ok(by_env) => args.require_intel_libm || by_env,
        Err(e) => return fail(2, e),
    };
    let env_stop_after_hours =
        match fast_unsteady_results::bench_window::stop_after_hours_from_env() {
            Ok(hours) => hours,
            Err(e) => return fail(2, e),
        };
    let stop_after_hours = args.stop_after_hours.or(env_stop_after_hours);
    if let Err(e) = fast_unsteady_results::bench_window::progress_env_enabled() {
        return fail(2, e);
    }
    // A value the switch does not accept is invalid input: exit 2, as for an invalid bundle.
    let per_segment_pool_balance = match fast_unsteady_fd1d::per_segment_pool_balance_from_env() {
        Ok(on) => on,
        Err(e) => return fail(2, e),
    };
    let low_tailwater_lookup = match fast_unsteady_fd1d::low_tailwater_lookup_from_env() {
        Ok(on) => on,
        Err(e) => return fail(2, e),
    };
    // Only 2D solves act on this switch; a value it does not accept is refused up front, like
    // the other switches.
    let ghosts_do_not_seed = match fast_unsteady_2d::imposed_ghosts_do_not_seed_from_env() {
        Ok(on) => on,
        Err(e) => return fail(2, e),
    };
    let lateral_weir_switches = match LateralWeirSwitches::from_env() {
        Ok(switches) => switches,
        Err(e) => return fail(2, e),
    };
    let rule_switches = match RuleSwitches::from_env() {
        Ok(switches) => switches,
        Err(e) => return fail(2, e),
    };
    let direct_native_handover = match fast_unsteady_2d::direct_native_handover_from_env() {
        Ok(on) => on,
        Err(e) => return fail(2, e),
    };
    let direct_xs_split =
        match fast_unsteady_2d::env_switch_default_on(fast_unsteady_2d::DIRECT_XS_SPLIT_ENV) {
            Ok(on) => on,
            Err(e) => return fail(2, e),
        };
    if !direct_xs_split {
        eprintln!(
            "fast-unsteady: note: {}=0 (the earlier rule: a downstream reach-end flow is split \
             over the mapped faces by face conveyance).",
            fast_unsteady_2d::DIRECT_XS_SPLIT_ENV
        );
    }
    let dw_discharge_after_floor = match fast_unsteady_2d::discharge_after_floor_from_env() {
        Ok(on) => on,
        Err(e) => return fail(2, e),
    };
    if !direct_native_handover {
        eprintln!(
            "fast-unsteady: note: {}=0 (the earlier rule: the reach-end stage handed to the \
             mesh is the binary64 accumulator).",
            fast_unsteady_2d::DIRECT_NATIVE_HANDOVER_ENV
        );
    }
    if !dw_discharge_after_floor {
        eprintln!(
            "fast-unsteady: note: {}=0 (the earlier rule: face discharges from the unfloored \
             stages).",
            fast_unsteady_2d::DISCHARGE_AFTER_FLOOR_ENV
        );
    }
    let dw_skip_dry_step = match fast_unsteady_2d::dry_step_skip_from_env() {
        Ok(on) => on,
        Err(e) => return fail(2, e),
    };
    if !dw_skip_dry_step {
        eprintln!(
            "fast-unsteady: note: {}=0 (the earlier rule: a dry, unfed step is solved).",
            fast_unsteady_2d::DRY_STEP_SKIP_ENV
        );
    }
    let direct_rule_switches = [
        ("direct_native_handover", direct_native_handover),
        ("dw_discharge_after_floor", dw_discharge_after_floor),
        ("dw_skip_dry_step", dw_skip_dry_step),
    ];
    let cn_rounding_native = match fast_unsteady_2d::infiltration::cn_rounding_native_from_env() {
        Ok(on) => on,
        Err(e) => return fail(2, e),
    };
    if cn_rounding_native {
        eprintln!(
            "fast-unsteady: note: {}=1 (2D curve-number rounding forms, our assumptions; \
             Courant infiltration gates live).",
            fast_unsteady_2d::infiltration::CN_ROUNDING_NATIVE_ENV
        );
    }
    let env_cn_loss_divides = match fast_unsteady_2d::infiltration::cn_loss_divides_from_env() {
        Ok(on) => on,
        Err(e) => return fail(2, e),
    };
    let cn_loss_mode = args.cn_loss_mode.unwrap_or(if env_cn_loss_divides {
        fast_unsteady_2d::infiltration::CnLossMode::Linux
    } else {
        fast_unsteady_2d::infiltration::CnLossMode::Windows
    });
    fast_unsteady_2d::infiltration::set_cn_loss_mode(Some(cn_loss_mode));
    let cn_loss_divides = cn_loss_mode.divides();
    if cn_loss_divides {
        if args.cn_loss_mode.is_some() {
            eprintln!(
                "fast-unsteady: note: --cn-loss-mode linux (2D curve-number loss rate as the \
                 Linux build of HEC-RAS 7.0.2 rounds it)."
            );
        } else {
            eprintln!(
                "fast-unsteady: note: {}=1 (2D curve-number loss rate as the Linux build of \
                 HEC-RAS 7.0.2 rounds it; prefer --cn-loss-mode linux).",
                fast_unsteady_2d::infiltration::CN_LOSS_DIVIDES_ENV
            );
        }
    }
    let courant_accept_native = match fast_unsteady_2d::adaptive::courant_accept_native_from_env() {
        Ok(on) => on,
        Err(e) => return fail(2, e),
    };
    if courant_accept_native {
        eprintln!(
            "fast-unsteady: note: {}=1 (2D Courant ladder top, output rows, short-step stop and \
             bounds refusal, our assumptions).",
            fast_unsteady_2d::adaptive::COURANT_ACCEPT_NATIVE_ENV
        );
    }
    let core_switches = match fast_unsteady_fd1d::CoreSwitches::from_env() {
        Ok(switches) => switches,
        Err(e) => return fail(2, e),
    };
    for name in core_switches.enabled() {
        // The run log shows the switch was on, so a grade cannot mistake the two.
        eprintln!("Note: {name}=1 (static-confirmed, ungraded).");
    }
    let switches_set = match fast_unsteady_2d::assumed_rules::AssumedRules::from_env() {
        Ok(rules) => rules.on(),
        Err(e) => return fail(2, e),
    };
    if let Some(mb) = args.spd_cache_mb {
        let mut options = fast_unsteady_linalg::spd_reuse::Options::from_env();
        options.pattern_cache = mb > 0;
        options.budget_bytes = mb.saturating_mul(1 << 20);
        // The options are read by the first solver, after this point.
        let _ = fast_unsteady_linalg::spd_reuse::configure(options);
    }
    #[cfg(feature = "faer")]
    if let Some(n) = args.faer_threads {
        if n > 1 && !cfg!(feature = "faer-parallel") {
            return fail(
                2,
                "--faer-threads > 1 requires a build with the `faer-parallel` feature",
            );
        }
        let mut options = fast_unsteady_linalg::faer_spd::FaerOptions::from_env();
        options.threads = n;
        let _ = fast_unsteady_linalg::faer_spd::configure(options);
    } else if cmd == "solve"
        && args.backend.is_none()
        && args.threads > 1
        && cfg!(feature = "faer-parallel")
        && std::env::var_os("FAST_UNSTEADY_FAER_THREADS").is_none()
    {
        // The solver this run chooses by itself follows `--threads`, as oneMKL's threads do.
        let mut options = fast_unsteady_linalg::faer_spd::FaerOptions::from_env();
        options.threads = args.threads;
        let _ = fast_unsteady_linalg::faer_spd::configure(options);
    }
    if let Some(ruleset) = args.ruleset
        && let Err(e) = ruleset::request(ruleset)
    {
        return fail(2, e);
    }
    if let Some(dir) = &args.mesh_cache {
        fast_unsteady_2d::mesh_cache::set_cache_dir(Some(dir.clone()));
    }
    // `admit` adds to the arguments while the plan path is in use.
    let positional = args.positional.clone();
    match cmd.as_str() {
        "inspect" | "capabilities" => {
            let [hdf] = positional.as_slice() else {
                return fail(2, USAGE);
            };
            let mut b = match Bundle::open_with_options(
                Path::new(hdf),
                args.x.as_deref(),
                args.open_options(),
            ) {
                Ok(b) => b,
                Err(e) => return bundle_error(e),
            };
            if args.corrections.bc_node_index {
                b.apply_every_boundary_line();
            }
            if args.all_solvers {
                return match all_solvers::report(&b, &args) {
                    Ok((report, code)) => {
                        print(&report);
                        ExitCode::from(code)
                    }
                    Err((code, e)) => fail(code, e),
                };
            }
            let Assessment {
                mut caps,
                route,
                restart,
            } = match assess_capabilities(&b, &mut args) {
                Ok(result) => result,
                Err((code, e)) => return fail(code, e),
            };
            if cmd == "inspect" {
                let mut report = json!({"schema": "fast-unsteady-inspect/v1", "bundle": b.summary, "capabilities": caps});
                if !restart.is_null() {
                    report["restart_write"] = restart;
                }
                print(&report);
                ExitCode::SUCCESS
            } else {
                let hints = if !caps.is_supported() && !correction_refused(&caps) {
                    print_hints(&b, &args, &mut caps)
                } else {
                    None
                };
                let mut report = serde_json::to_value(&caps).unwrap();
                if caps.is_supported()
                    && let Some(r) = route
                {
                    let cells = matches!(r, Route::TwoD(_))
                        .then(|| fast_unsteady_2d::route::physical_cells(&b).ok())
                        .flatten();
                    let (threading, max_threads) = all_solvers::route_threading(
                        r,
                        args.dispatch_options().solver.backend(),
                        cells,
                    );
                    report["route"] = json!(r.name());
                    report["threading"] = json!(threading);
                    report["max_threads"] = json!(max_threads);
                }
                if !restart.is_null() {
                    report["restart_write"] = restart;
                }
                record_run_with_warning(&mut report, &args);
                warn_unqualified(&args);
                if let Some(sibling) = &b.summary.sibling_execution_sidecar {
                    let file = b
                        .summary
                        .execution_sidecar
                        .path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    eprintln!(
                        "Warning: execution sidecar {file} (short ID {:?}) reused for plan short \
                         ID {:?} via --x-from-sibling-plan; geometry and schematic invariants \
                         matched (unqualified).",
                        sibling.sidecar_short_id, sibling.plan_short_id,
                    );
                }
                if let Some(hints) = hints {
                    opt_in_hints::annotate(&mut report, &hints);
                }
                print(&report);
                if caps.is_supported() {
                    warn_omitted(&caps.omitted_outputs);
                }
                ExitCode::from(capability_exit_code(&caps))
            }
        }
        "solve" => {
            let [hdf] = positional.as_slice() else {
                return fail(2, USAGE);
            };
            let pack_only = writer
                .as_ref()
                .and_then(|w| w.campaign_collector())
                .is_some_and(|c| c.pack_only);
            let out = if args.in_place {
                if let Some(given) = &args.out
                    && given != Path::new(hdf)
                {
                    return fail(
                        2,
                        "--in-place writes back to <PLAN_HDF>; omit --out or match <PLAN_HDF>",
                    );
                }
                PathBuf::from(hdf)
            } else {
                let Some(out) = args.out.clone() else {
                    return fail(2, "solve needs --out (or --in-place)");
                };
                if !pack_only && out.exists() {
                    return fail(1, format!("refusing to overwrite {}", out.display()));
                }
                out
            };
            if args.slim_quantize.is_some() && args.output_profile == OutputProfile::Full {
                return fail(
                    2,
                    "--slim-quantize is strictly opt-in for slim/envelope profiles and cannot be used with --output-profile full",
                );
            }
            let effective_stage_dir = args.stage_dir.clone().or_else(|| {
                std::env::var_os("FAST_UNSTEADY_STAGE_DIR")
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
            });
            let powf_source = if args.placeholder {
                None
            } else {
                match libm::try_source() {
                    Ok(source) => Some(source),
                    Err(e) => return fail(1, e),
                }
            };
            // Placeholder solves compute no hydraulics, so the requirement does not apply.
            if let Some(source) = powf_source.as_ref()
                && require_intel_libm
            {
                let missing = missing_intel_libm(source, None);
                if !missing.is_empty() {
                    return intel_libm_refused(&libm_report(source, None), &missing);
                }
            }
            // The device starts while the plan is read. A storm of an ensemble finds it started.
            #[cfg(feature = "gpu-amg")]
            let _device = (writer.is_none()
                && matches!(args.solver_family(), solver_env::Family::GpuAmgVram))
            .then(fast_unsteady_gpu_dw_cuda::start_early);
            let mut progress_session = args
                .progress
                .then(fast_unsteady_results::bench_window::ProgressSession::start);
            let t_open = Instant::now();
            let open_opts = args.open_options();
            let mut b = if args.in_place {
                match Bundle::open_in_memory_with_options(
                    Path::new(hdf),
                    args.x.as_deref(),
                    open_opts,
                ) {
                    Ok(b) => Arc::new(b),
                    Err(e) => return bundle_error(e),
                }
            } else if args.corrections.bc_node_index {
                match Bundle::open_with_options(Path::new(hdf), args.x.as_deref(), open_opts) {
                    Ok(b) => Arc::new(b),
                    Err(e) => return bundle_error(e),
                }
            } else {
                match Bundle::open_shared_with_options(Path::new(hdf), args.x.as_deref(), open_opts)
                {
                    Ok(b) => b,
                    Err(e) => return bundle_error(e),
                }
            };
            if let Err(e) = apply_line_correction(&mut b, &args) {
                return fail(2, e);
            }
            let mut input_warnings = b.summary.interval_notes.clone();
            input_warnings.extend(b.boundary_line_warning());
            if let Some(sibling) = &b.summary.sibling_execution_sidecar {
                let file = b
                    .summary
                    .execution_sidecar
                    .path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                input_warnings.push(format!(
                    "execution sidecar {file} (short ID {:?}) reused for plan short ID {:?} via \
                     --x-from-sibling-plan; geometry and schematic invariants matched (unqualified)",
                    sibling.sidecar_short_id, sibling.plan_short_id,
                ));
            }
            for warning in &input_warnings {
                eprintln!("fast-unsteady: warning: {warning}");
            }
            let pack = writer.as_ref().and_then(|w| w.campaign_path());
            if let Err(e) = check_output_policy(
                args.output_profile == OutputProfile::Full,
                pack.is_some(),
                b.summary.units_system == fast_unsteady_bundle::units::SI,
            ) {
                return fail(2, e);
            }
            if let Some(link) = args.shared_geometry.as_deref() {
                // Pack-only storms have no per-storm output to resolve against.
                for dest in pack
                    .into_iter()
                    .chain((!pack_only).then_some(out.as_path()))
                {
                    if let Err(e) = validate_shared_geometry(&b, dest, link) {
                        return fail(2, e);
                    }
                }
            }
            let open_s = t_open.elapsed().as_secs_f64();
            let opened_s = t0.elapsed().as_secs_f64();
            // Fail closed when `--stop-after-hours` / `FAST_UNSTEADY_STOP_AFTER_HOURS` exceeds
            // the plan's simulation window, before building models or writing any output.
            if let Some(hours) = stop_after_hours
                && let Err(e) = fast_unsteady_results::bench_window::validate_plan_duration(
                    &b.summary.plan,
                    hours,
                )
            {
                let key = fast_unsteady_results::bench_window::STOP_AFTER_HOURS_EXCEEDS_WINDOW_KEY;
                if let Some(detail) = e.strip_prefix(&format!("{key}: ")) {
                    return setting_refused(
                        cmd,
                        &solver_env::SettingRefusal {
                            key,
                            detail: detail.to_owned(),
                        },
                    );
                }
                return fail(2, e);
            }
            let is_courant = fast_unsteady_2d::adaptive::NativeCourantControls::read(&b.h5)
                .ok()
                .flatten()
                .is_some();
            let plan_total_hours =
                expected_total_hours(&b.summary.plan, stop_after_hours, is_courant);
            if let (Some(session), Some(hours)) = (&progress_session, plan_total_hours) {
                session.set_total_hours(hours);
            }
            // The variable's default depends on the plan. Courant controls that cannot be read are
            // reported by the assessment below, on the plans that use them.
            let courant_accept_native =
                fast_unsteady_2d::route::courant_accept_native(&b).unwrap_or(courant_accept_native);
            // Refusal happens here, before anything is read for writing or written.
            let (mut caps, route) = match admit(&b, &mut args) {
                Ok(c) => c,
                Err(e) => return fail(1, e),
            };
            let Some(route) = route else {
                return refused_by(&b, &args, caps);
            };
            if writer.as_ref().is_some_and(|w| w.member.is_some())
                && !matches!(route, Route::TwoD(engine) if engine.standalone())
            {
                return fail(2, "boundary manifests require a standalone 2D plan");
            }
            warn_unqualified(&args);
            // Keep every research result in the Mode 2 namespace. The Mode 1 admission
            // guard still refuses batch calls and any request missing the physics grant.
            if cmd == "solve"
                && let Some(code) = mode2::admitted(&args, &argv[1..])
            {
                return code;
            }
            if args.mode2_sidecar.is_some() && args.physics != PhysicsMode::SweSx {
                return fail(2, "--mode2-sidecar requires --physics swe-sx");
            }
            if (pack.is_some() || args.switches.envelope_only || args.output_profile.is_slim())
                && !matches!(route, Route::TwoD(_))
            {
                return fail(
                    2,
                    format!(
                        "--output-profile {} requires a standalone 2D plan",
                        args.output_profile.as_str()
                    ),
                );
            }
            // A plan with omitted outputs still solves; its record goes beside the results.
            let omitted_path = omitted_outputs_path(&out);
            if !pack_only
                && !args.in_place
                && !caps.omitted_outputs.is_empty()
                && omitted_path.exists()
            {
                return fail(
                    1,
                    format!("refusing to overwrite {}", omitted_path.display()),
                );
            }
            if let Some(code) = refuse_for_route("solve", route, &args) {
                return code;
            }
            if route == Route::Fd1d
                && let Err(e) = select_fd_solver(args.backend.as_deref())
            {
                return fail(2, e);
            }
            let two_d_pow = matches!(route, Route::TwoD(_)).then(fast_unsteady_2d::libm_source);
            if let Some(source) = powf_source.as_ref() {
                let missing = missing_intel_libm(source, two_d_pow.as_ref());
                if require_intel_libm && !missing.is_empty() {
                    return intel_libm_refused(&libm_report(source, two_d_pow.as_ref()), &missing);
                }
            }
            if let Some(warning) = rust_2d_pow_warning(cfg!(windows), two_d_pow.as_ref()) {
                eprintln!("{warning}");
            }
            if matches!(route, Route::TwoD(_)) {
                for name in &switches_set {
                    eprintln!(
                        "fast-unsteady: note: {name} is on: an assumption (static-confirmed, \
                         ungraded) of the diffusion-wave 2D engine"
                    );
                }
            }
            // On by default; the note appears only when the variable is set, so a default solve
            // prints what it printed before the default changed. The receipt always records it.
            if low_tailwater_lookup
                && std::env::var_os(fast_unsteady_fd1d::LOW_TAILWATER_LOOKUP_ENV).is_some()
            {
                eprintln!(
                    "fast-unsteady: note: {} is on: below the lowest submerged curve a rated \
                     bridge or culvert takes the free-flow row or the extrapolated headwater, and \
                     the stop structure.bridge_family_gap_state is off (an assumption, not yet \
                     confirmed by a solve)",
                    fast_unsteady_fd1d::LOW_TAILWATER_LOOKUP_ENV
                );
            }
            if matches!(route, Route::TwoD(_)) && !ghosts_do_not_seed {
                eprintln!(
                    "fast-unsteady: note: {}=0 (the earlier rule: a ghost with an imposed stage \
                     can seed the diffusion-wave local re-solve grid, unlike in HEC-RAS 7.0.2)",
                    fast_unsteady_2d::IMPOSED_GHOSTS_DO_NOT_SEED_ENV
                );
            }
            if !matches!(route, Route::Fv1d { .. }) {
                for name in lateral_weir_switches.enabled() {
                    eprintln!(
                        "fast-unsteady: note: {name} is on: a lateral-structure rule that is \
                         static-confirmed and ungraded"
                    );
                }
                match fast_unsteady_2d::mesh_connection::two_mesh_crest_laws_from_env() {
                    Ok(true) => {
                        eprintln!(
                            "fast-unsteady: note: {} is on: connection crest rules that no \
                             HEC-RAS result has been compared with",
                            fast_unsteady_2d::mesh_connection::TWO_MESH_CREST_LAWS_ENV
                        );
                        caps.unqualified_features_used
                            .push(fast_unsteady_2d::mesh_connection::TWO_MESH_CREST_LAWS_FEATURE);
                    }
                    Ok(false) => {}
                    Err(e) => return fail(1, e),
                }
                match fast_unsteady_2d::pool_gate_submerged_from_env() {
                    Ok(true) => {
                        eprintln!(
                            "fast-unsteady: note: {} is on: storage-connection gate states \
                             outside free sluice flow take the same-mesh gate law",
                            fast_unsteady_2d::POOL_GATE_SUBMERGED_ENV
                        );
                        caps.unqualified_features_used
                            .push(fast_unsteady_2d::POOL_GATE_SUBMERGED_FEATURE);
                    }
                    Ok(false) => {}
                    Err(e) => return fail(1, e),
                }
            }
            // The admission reads the model a 2D route then runs; that time is the phases' own.
            let admission_s = {
                let read = fast_unsteady_2d::phases::so_far();
                t0.elapsed().as_secs_f64() - opened_s - read.geometry_read - read.model_build
            };
            let t_solve = Instant::now();
            let libm = powf_source
                .as_ref()
                .map(|source| libm_report(source, two_d_pow.as_ref()));
            // Before the result file is begun.
            if let Err(e) = refuse_corrections(&b, route, &args) {
                return refused_at_solve(&libm, route, e);
            }
            let mut engine_report = serde_json::Value::Null;
            // The linear method and the execution target of a 2D run.
            let mut two_d_execution = None;
            let mut applied_corrections = Vec::new();
            let mut solve_warnings: Vec<String> = Vec::new();
            let mut redone_steps: Option<fast_unsteady_2d::RedoneSteps> = None;
            // The assumption switches the executed route read.
            let mut applied_switches: Vec<&'static str> = Vec::new();
            // The benchmark stop time, when it cut the run short.
            let mut truncated_hours: Option<f64> = None;
            let mut solve_threads: Option<usize> = None;
            let mut solve_device: Option<String> = None;
            let mut solve_execution: Option<DeviceExecution> = None;
            let mut peak_device_bytes: Option<u64> = None;
            let mut xs_count = b.summary.cross_sections as usize;
            let mut restart_report = serde_json::Value::Null;
            let mut restart_files: Vec<(String, Vec<u8>)> = Vec::new();
            let mut restart_written = RestartWritten::default();
            let mut dw_restart_files = false;
            let slim = args.output_profile.is_slim().then(|| {
                let policy = fast_unsteady_h5::slim::FimSlimPolicy {
                    extra_series: args.extra_series.clone(),
                    deflate_level: args
                        .slim_deflate_level
                        .unwrap_or(fast_unsteady_h5::slim::DEFAULT_DEFLATE_LEVEL),
                    quantize_ft: args.slim_quantize,
                    ..Default::default()
                };
                let beds = b
                    .shared_geometry("h5.bed_elevations", || {
                        let mut map = std::collections::BTreeMap::new();
                        if let Ok((meshes, _)) = b.h5.members("Geometry/2D Flow Areas") {
                            for m in meshes {
                                let p =
                                    format!("Geometry/2D Flow Areas/{m}/Cells Minimum Elevation");
                                if let Ok((_, v)) = b.h5.f32_array(&p) {
                                    map.insert(m, v);
                                }
                            }
                        }
                        Ok::<_, String>(map)
                    })
                    .ok();
                fast_unsteady_h5::stage::SlimStage { policy, beds }
            });
            let mut staged = None;
            let mut solved_envelopes: Vec<fast_unsteady_2d::route::AreaEnvelope> = Vec::new();
            fn read_template(b: &Bundle) -> fast_unsteady_h5::Result<Arc<fast_unsteady_h5::File>> {
                b.shared("h5.image", || {
                    fast_unsteady_h5::image::read_open_image_passthrough(
                        &b.h5.file,
                        RUN_PRODUCT_GROUPS,
                    )
                })
            }
            fn read_minimal_template(
                b: &Bundle,
            ) -> fast_unsteady_h5::Result<Arc<fast_unsteady_h5::File>> {
                b.shared_geometry("h5.minimal_geometry", || {
                    fast_unsteady_h5::image::read_open_minimal_geometry(
                        &b.h5.file,
                        RUN_PRODUCT_GROUPS,
                    )
                })
            }
            fn read_external_template(
                b: &Bundle,
                shared_geom: &str,
            ) -> fast_unsteady_h5::Result<Arc<fast_unsteady_h5::File>> {
                b.shared_geometry(&format!("h5.ext_geometry:{shared_geom}"), || {
                    fast_unsteady_h5::image::read_open_external_geometry_shell(
                        &b.h5.file,
                        RUN_PRODUCT_GROUPS,
                        shared_geom,
                    )
                })
            }
            let tree = match route {
                Route::Fv1d { crossings } => {
                    let stop_end = match stop_after_hours {
                        Some(hours) => {
                            match fast_unsteady_results::bench_window::capped_end_for_plan(
                                &b.summary.plan,
                                hours,
                            ) {
                                Ok(end) => Some(end),
                                Err(e) => return refused_at_solve(&libm, route, e),
                            }
                        }
                        None => None,
                    };
                    if let Some(session) = &progress_session {
                        session.enter_setup(plan_total_hours);
                    }
                    let (result, backend) = match solve_fv(&b, &args, crossings, stop_end) {
                        Ok(r) => r,
                        Err(e) => return refused_at_solve(&libm, route, e),
                    };
                    let solver_name = solver_of(backend);
                    solve_threads = Some(actual_1d_threads(route, solver_name, xs_count));
                    solve_execution = Some(DeviceExecution::cpu());
                    engine_report = json!({
                        "engine": "fv1d",
                        "route": route.name(),
                        "rust_mode": args.rust_mode,
                        "solver": solver_name,
                        "solver_choice": if args.backend.is_some() { "--solver" } else { "default" },
                        "backend": backend,
                        "ic_source": "computed",
                        "powf": powf_source,
                        "run_s": result.hydraulic_time.as_secs_f64(),
                        "simulation_steps": result.simulation_steps,
                        "warmup_steps": result.warmup_steps,
                        "solves": result.solves,
                    });
                    if let Some(hours) = stop_after_hours {
                        truncated_hours = Some(hours);
                        caps.record_unqualified_feature_used(
                            fast_unsteady_results::bench_window::TRUNCATED_WINDOW_KEY,
                        );
                        engine_report["truncated_hours"] = json!(hours);
                    }
                    result.tree
                }
                Route::TwoD(engine) => {
                    // The run log shows each rule that was on, so a grade cannot mistake runs.
                    for name in rule_switches.enabled() {
                        eprintln!("Note: {name}=1 (static-confirmed, ungraded).");
                    }
                    let cells = fast_unsteady_2d::route::physical_cells(&b).ok();
                    let qualified_form = match fast_unsteady_2d::route::qualified_admission(&b) {
                        Ok(admission) => qualified_form_report(admission),
                        Err(e) => return refused_at_solve(&libm, route, e),
                    };
                    let Some((backend, reason)) = two_d_backend(&args, engine) else {
                        return refused_at_solve(&libm, route, "no 2D solver".into());
                    };
                    let dw_opt_ins = admitted_dw_opt_ins(&caps.features);
                    let mut switches = args.route_switches();
                    switches.stop_after_hours = stop_after_hours;
                    switches.collect_envelopes = writer
                        .as_ref()
                        .is_some_and(|w| w.campaign_collector().is_some());
                    // Before the result file is begun, below.
                    if let Err(e) =
                        fast_unsteady_2d::route::refuse_diagnostics(engine, backend, &switches)
                    {
                        return refused_at_solve(&libm, route, e);
                    }
                    if args.switches.unverified_first_row {
                        caps.unqualified_features_used
                            .push(fast_unsteady_2d::route::UNVERIFIED_FIRST_ROW_KEY);
                    }
                    // Slim tiles do not require native one-row chunks. Even narrow meshes
                    // can stream, using only the template selected by the profile.
                    let stage_target = if let Some(ref sdir) = effective_stage_dir {
                        match fast_unsteady_h5::flush::allocate_stage_path(sdir, &out) {
                            Ok(p) => Some(p),
                            Err(e) => return fail(1, e),
                        }
                    } else {
                        None
                    };
                    if slim.is_some()
                        || (args.output_profile == OutputProfile::Full
                            && cells.is_some_and(|n| n >= 50_000))
                    {
                        let start = Instant::now();
                        let template = match if args.output_profile == OutputProfile::FimSlim {
                            match &args.shared_geometry {
                                Some(shared) => read_external_template(&b, shared),
                                None => read_minimal_template(&b),
                            }
                        } else {
                            read_template(&b)
                        } {
                            Ok(t) => t,
                            Err(e) => return fail(1, e),
                        };
                        let stage_dest = stage_target.as_deref().unwrap_or(&out);
                        let stage_opts = fast_unsteady_h5::stage::StageOptions {
                            overwrite_dest: args.in_place && stage_target.is_none(),
                            prefix_cache_path: None,
                        };
                        use fast_unsteady_h5::stage::Stage;
                        let stage = match if let Some(config) = &slim {
                            Stage::start_slim(
                                template.clone(),
                                stage_dest,
                                stage_opts,
                                config.clone(),
                            )
                        } else {
                            Stage::start_with_options(template.clone(), stage_dest, stage_opts)
                        } {
                            Ok(s) => s,
                            Err(e) => return fail(1, e),
                        };
                        staged = Some((
                            stage,
                            template,
                            start.elapsed().as_secs_f64(),
                            stage_target.clone(),
                        ));
                    }
                    if let Some(session) = &progress_session {
                        session.enter_setup(plan_total_hours);
                    }
                    let run = || {
                        fast_unsteady_2d::route::solve_with(
                            &b,
                            engine,
                            backend,
                            args.threads,
                            args.corrections,
                            dw_opt_ins,
                            switches,
                        )
                    };
                    let solved = match if let Some((stage, _, _, _)) = &staged {
                        stage.during(run)
                    } else {
                        run()
                    } {
                        Ok(fast_unsteady_2d::route::Outcome::Solved(s)) => *s,
                        Ok(fast_unsteady_2d::route::Outcome::SlabState(path)) => {
                            let phases = fast_unsteady_2d::phases::take();
                            let (device_name, device_bytes) = gpu_device_metrics(backend);
                            let slab_execution = device_execution(backend);
                            let loop_threads = match engine {
                                Engine2d::DiffusionWave => cells.map_or(args.threads, |cells| {
                                    fast_unsteady_2d::route::dw_loop_threads(
                                        cells as usize,
                                        args.threads,
                                    )
                                }),
                                Engine2d::SweElm | Engine2d::SweLia | Engine2d::CoupledSweElm => {
                                    args.threads
                                }
                                _ => 1,
                            };
                            let slab_threads =
                                actual_2d_threads(engine, backend, cells, loop_threads);
                            caps.record_unqualified_feature_used(
                                fast_unsteady_2d::route::UNQUALIFIED_SLAB_CHECKPOINT,
                            );
                            let mut run = RunProvenance::new(
                                &request,
                                (
                                    Some(method_ran(backend).name().to_owned()),
                                    backend.target().name(),
                                ),
                                &caps.unqualified_features_used,
                                &[],
                            )
                            .with_sibling_execution_sidecar(
                                b.summary.sibling_execution_sidecar.clone(),
                            );
                            run.member = writer.as_ref().and_then(|w| w.member).cloned();
                            provenance::publish(&run);
                            let total_s = t0.elapsed().as_secs_f64();
                            let mut receipt = json!({"schema": "fast-unsteady-solve/v1",
                                "verdict": "slab_state_written", "output_written": false,
                                "libm": libm, "slab_state": path,
                                "timings": timing::benchmark_report(&timing::BenchmarkTimings {
                                    read_s: Some(open_s + phases.geometry_read),
                                    setup_s: Some(
                                        admission_s.max(0.0) + phases.model_build + phases.session,
                                    ),
                                    solve_s: phases.loop_timed.then_some(phases.time_loop),
                                    write_s: None,
                                    total_s,
                                }),
                                "memory": memory::report(device_bytes),
                                "threads": slab_threads,
                                "device": device_name,
                                "execution_backend": slab_execution.execution_backend,
                                "device_note": slab_execution.device_note,
                                "gpu_delegation": slab_execution.gpu_delegation,
                                "truncated_hours": stop_after_hours,
                            });
                            run.record(&mut receipt);
                            if let Some(session) = progress_session.take() {
                                session.enter_write();
                                session.finish();
                            }
                            print(&receipt);
                            return ExitCode::SUCCESS;
                        }
                        Err(e) => {
                            // A run-time stop is a typed entry, built as `engine.abort` is.
                            if let Some((key, detail)) = fast_unsteady_2d::route::run_time_stop(&e)
                            {
                                let r = fast_unsteady_fd1d::Refusal::unsupported(key, detail, "P4");
                                print(&json!({"schema": "fast-unsteady-solve/v1",
                                    "verdict": "failed", "output_written": false,
                                    "libm": libm, "error": r, "refusals": [r]}));
                                return ExitCode::from(3);
                            }
                            return refused_at_solve(&libm, route, e);
                        }
                    };
                    for &key in &solved.unqualified_used {
                        caps.record_unqualified_feature_used(key);
                    }
                    applied_corrections = solved.corrections.clone();
                    if args.corrections.bc_node_index
                        && !b.summary.unloaded_boundary_lines.is_empty()
                    {
                        applied_corrections.push(node_index::CORRECTION);
                    }
                    solve_warnings = solved.warnings.clone();
                    redone_steps = solved.redone.clone();
                    // A wet first precipitation ordinate is not read, as in HEC-RAS 7.0.2; the
                    // results do not change, so this is a warning only.
                    solve_warnings
                        .extend(fast_unsteady_bundle::precipitation_hydrograph::warnings(&b));
                    applied_switches = solved.assumption_switches.clone();
                    if route.steps_diffusion_wave() {
                        match step_shortcuts() {
                            Ok(on) => applied_switches.extend(on),
                            Err(e) => return fail(2, e),
                        }
                    }
                    truncated_hours = solved.truncated_hours;
                    if let Some(restart) = solved.restart_output {
                        restart_report = json!({
                            "request": restart.request,
                            "refusal": restart.refusal,
                            "written": restart.written,
                            "files": restart.files.iter().map(|(name, _)| name).collect::<Vec<_>>(),
                        });
                        restart_written = restart.written;
                        restart_files = restart.files;
                        dw_restart_files = !restart_files.is_empty();
                    }
                    caps.omitted_outputs.entries.retain(|entry| {
                        entry.family != omitted_outputs::FAMILY_REFERENCE_OUTPUT
                            || !fast_unsteady_results::twod::wrote_reference_output(
                                &solved.tree,
                                entry.output,
                            )
                    });
                    omitted_outputs::clear_written_additional_outputs(
                        &mut caps.omitted_outputs,
                        |name| {
                            fast_unsteady_results::twod::wrote_additional_output(&solved.tree, name)
                        },
                    );
                    let cap_rows = solved.same_mesh_cap_rows.as_ref();
                    let crest_reads_compared = dispatch::crest_extension_by_default(&b);
                    if !crest_reads_compared
                        && let Some(warning) = cap_rows.and_then(|c| c.warning())
                    {
                        eprintln!("Warning: {warning}");
                    }
                    eprint!("{}", fast_unsteady_2d::prof::report());
                    #[cfg(feature = "gpu-amg")]
                    if backend == Backend::GpuAmg
                        && let Some(note) = gpu_amg_notice(
                            &fast_unsteady_gpu_dw_cuda::stats(),
                            fast_unsteady_gpu_dw_cuda::options().min_n,
                        )
                    {
                        eprintln!("{note}");
                    }
                    let method = if solved.linear_solver == "jacobi-pcg" {
                        solved.linear_solver
                    } else {
                        method_ran(backend).name()
                    };
                    two_d_execution = Some((method, backend.target()));
                    let loop_threads = match engine {
                        Engine2d::DiffusionWave => cells.map_or(args.threads, |cells| {
                            fast_unsteady_2d::route::dw_loop_threads(cells as usize, args.threads)
                        }),
                        Engine2d::SweElm | Engine2d::SweLia | Engine2d::CoupledSweElm => {
                            args.threads
                        }
                        _ => 1,
                    };
                    solve_threads = actual_2d_threads(engine, backend, cells, loop_threads);
                    (solve_device, peak_device_bytes) = gpu_device_metrics(backend);
                    solve_execution = Some(device_execution(backend));
                    let reuse = fast_unsteady_linalg::spd_reuse::options();
                    let stats = solved.spd_reuse;
                    engine_report = json!({
                        "engine": engine.name(),
                        "route": route.name(),
                        "rust_mode": args.rust_mode,
                        "backend": backend.name(),
                        "solver": if method == "jacobi-pcg" { method } else { solver_ran(backend) },
                        "solver_requested": backend.name(),
                        "solver_choice": reason,
                        "amg": amg_report(backend),
                        "gpu_amg": gpu_amg_report(backend),
                        "cpu_jacobi": cpu_jacobi_report(solved.linear_solver),
                        "cells": cells,
                        "qualified_form": qualified_form,
                        "spd_reuse": {
                            "pattern_cache": reuse.pattern_cache,
                            "factor_skip": reuse.skip_equal,
                            "budget_bytes": reuse.budget_bytes,
                            "hits": stats.hits,
                            "misses": stats.misses,
                            "evictions": stats.evictions,
                            "oversize": stats.oversize,
                            "skipped_factorizations": stats.skipped_factorizations,
                            "peak_bytes": stats.peak_bytes,
                        },
                        "work": timing::work(&solved.solver_work, stats.skipped_factorizations),
                        "faer": faer_report(),
                        "linear_solver": solved.linear_solver,
                        // The cells whose volume residual ends a diffusion-wave step.
                        "volume_test": route.steps_diffusion_wave().then_some(
                            if solved
                                .unqualified_used
                                .contains(&fast_unsteady_2d::route::UNQUALIFIED_STRICT_VOLUME)
                            {
                                "all_cells"
                            } else {
                                "wet_cells"
                            }
                        ),
                        "mkl_threads": (backend.method() == LinearMethod::Mkl)
                            .then(|| fast_unsteady_2d::route::mkl_threads(engine, cells)),
                        "mkl_flush_subnormals": (backend.method() == LinearMethod::Mkl)
                            .then(fast_unsteady_linalg::mkl_flush_subnormals),
                        "ic_source": if caps.features.iter().any(|feature| feature.key == "ic.restart_file") {
                            "restart_file"
                        } else {
                            "computed"
                        },
                        "powf": powf_source,
                        "run_s": solved.run_s,
                        // The threads of the loops, fewer than asked for on a small mesh.
                        "threads": loop_threads,
                        "placeholder_reach": !matches!(
                            engine,
                            Engine2d::CoupledDiffusionWave
                                | Engine2d::CoupledSweElm
                                | Engine2d::CoupledFv1dDiffusionWave
                                | Engine2d::DirectCoupledDiffusionWave
                        ),
                    });
                    if let Some(hours) = truncated_hours {
                        engine_report["truncated_hours"] = json!(hours);
                    }
                    if let Some((config, stats)) = solved.substep {
                        engine_report["substep_steps"] = json!(stats.steps);
                        engine_report["marked_cell_fraction_mean"] =
                            json!(stats.marked_cell_fraction_mean);
                        engine_report["marked_cell_fraction_max"] =
                            json!(stats.marked_cell_fraction_max);
                        engine_report["dropped_clusters"] = json!(stats.dropped_clusters);
                        engine_report["fraction_mean"] = json!(stats.fraction_mean);
                        engine_report["fraction_max"] = json!(stats.fraction_max);
                        engine_report["widened_steps"] = json!(stats.widened_steps);
                        engine_report["full_mesh_fallbacks"] = json!(stats.full_fallbacks);
                        engine_report["substep_seconds"] = json!(stats.substep_seconds);
                        engine_report["substep_largest_count"] = json!(stats.largest_count);
                        engine_report["substep_full_fallbacks"] = json!(stats.full_fallbacks);
                        engine_report["substep_marked_cell_fraction_mean"] =
                            json!(stats.fraction_mean);
                        engine_report["substep_marked_cell_fraction_max"] =
                            json!(stats.fraction_max);
                        engine_report["substep_mass_closure_ft3"] = json!(stats.mass_closure_ft3);
                        engine_report["dw_local_substep"] = json!({
                            "tol_ft": config.tol_ft, "M": config.count, "m": config.count, "rings": config.rings,
                            "max_fraction": config.max_fraction, "estimator": config.estimator.name(),
                            "full_closure": config.full_closure,
                            "convergence": config.convergence.name(),
                            "coarse_steps": stats.coarse_steps,
                            "coarse_outer_iterations": stats.coarse_outer_iterations,
                            "coarse_outer_on_unrefined": stats.coarse_outer_on_unrefined,
                            "coarse_outer_on_refined": stats.coarse_outer_on_refined,
                            "coarse_inner_iterations": stats.coarse_inner_iterations,
                            "coarse_inner_on_unrefined": stats.coarse_inner_on_unrefined,
                            "coarse_inner_on_refined": stats.coarse_inner_on_refined,
                            "fine_substep_solves": stats.fine_substep_solves,
                            "fine_substep_solves_discarded": stats.fine_substep_solves_discarded,
                            "max_local_residual_ft": stats.max_local_residual_ft,
                            "mass_closure_ft3": stats.mass_closure_ft3,
                            "run_volume_error_ft3": stats.run_volume_error_ft3,
                            "run_volume_error_acft": stats.run_volume_error_acft,
                            "run_volume_error_percent": stats.run_volume_error_percent,
                            "unrefined_coarse_balance_error_ft3": stats.unrefined_coarse_balance_error_ft3,
                            "unrefined_coarse_balance_abs_ft3": stats.unrefined_coarse_balance_abs_ft3,
                            "dropped_clusters": stats.dropped_clusters,
                            "part_widened_retries": stats.part_widened_retries,
                            "part_widened_recovered": stats.part_widened_recovered,
                            "cut_guard": config.cut_guard.name(),
                            "cut_action": config.cut_action.name(),
                            "cut_hazard_accepted_parts": stats.cut_hazard_accepted_parts,
                            "cut_hazard_accepted_clusters": stats.cut_hazard_accepted_clusters,
                            "cut_hazard_counts": {
                                "cell_wet_dry": stats.cut_hazard_counts.cell_wet_dry,
                                "face_open_close": stats.cut_hazard_counts.face_open_close,
                                "opposing_start_head": stats.cut_hazard_counts.opposing_start_head,
                                "opposing_end_head": stats.cut_hazard_counts.opposing_end_head,
                            },
                            "dropped_clusters_by_reason": {
                                "budget": stats.dropped_clusters_by_reason.budget,
                                "unsafe_border": stats.dropped_clusters_by_reason.unsafe_border,
                                "failed_solve": stats.dropped_clusters_by_reason.failed_solve,
                                "front_at_cut": stats.dropped_clusters_by_reason.front_at_cut,
                                "closure": stats.dropped_clusters_by_reason.closure,
                            },
                            "substep_seconds": stats.substep_seconds,
                            "substep_forcing_seconds": stats.substep_forcing_seconds,
                            "substep_assembly_seconds": stats.substep_assembly_seconds,
                            "substep_solve_seconds": stats.substep_solve_seconds,
                            "substep_closure_copy_seconds": stats.substep_closure_copy_seconds,
                            "description": fast_unsteady_2d::dw_substep::DIFFERENCE,
                        });
                    }
                    if let Some(redone) = &redone_steps {
                        engine_report["converged_steps"] = json!({
                            "follow_ras_exactly": redone.follows_ras,
                            "steps_redone": redone.steps,
                            "pieces": redone.pieces,
                            "shortest_piece_s": redone.shortest_seconds,
                            "steps_not_converged": redone.unconverged,
                            "first_not_converged_h": redone.unconverged_hours,
                        });
                    }
                    if let Some(warmup) = &solved.warmup {
                        use fast_unsteady_2d::swe_elm::warmup_fork::Warmup;
                        engine_report["warmup_fork"] = match warmup {
                            Warmup::Built { key, steps } => {
                                json!({"role": "built", "key": key, "steps": steps})
                            }
                            Warmup::Forked { key, steps } => {
                                json!({"role": "forked", "key": key, "steps": steps})
                            }
                            Warmup::Own(reason) => json!({"role": "own", "reason": reason}),
                        };
                    }
                    if let Some(c) = cap_rows {
                        engine_report["same_mesh_cap_rows"] = json!({
                            "steps": c.steps,
                            "faces": c.faces,
                            "largest_height_ft": c.largest_height_ft,
                            "at": c.at.as_ref().map(|(connection, face, hour)| json!({
                                "connection": connection,
                                "face": face,
                                "step_start_hour": hour,
                            })),
                            "flat_largest_head_ft": c.flat_largest_head_ft,
                            "range_compared_with_hecras": crest_reads_compared,
                        });
                    }
                    solved_envelopes = solved.envelopes;
                    solved.tree
                }
                Route::Fd1d => {
                    let xs = match b.cross_sections() {
                        Ok(x) => x,
                        Err(e) => return fail(2, e),
                    };
                    xs_count = xs.len();
                    let stop_end = match stop_after_hours {
                        Some(hours) => {
                            match fast_unsteady_results::bench_window::capped_end_for_plan(
                                &b.summary.plan,
                                hours,
                            ) {
                                Ok(end) => Some(end),
                                Err(e) => return refused_at_solve(&libm, route, e),
                            }
                        }
                        None => None,
                    };
                    if args.placeholder {
                        if let Some(hours) = stop_after_hours {
                            truncated_hours = Some(hours);
                            caps.record_unqualified_feature_used(
                                fast_unsteady_results::bench_window::TRUNCATED_WINDOW_KEY,
                            );
                        }
                        let _results_phase = fast_unsteady_results::phases::enter(
                            fast_unsteady_results::phases::Phase::Results,
                        );
                        match placeholder_1d_through(&b.summary, &xs, stop_end) {
                            Ok(t) => t,
                            Err(e) => return fail(3, format!("refused: {e}")),
                        }
                    } else {
                        if let Some(session) = &progress_session {
                            session.enter_setup(plan_total_hours);
                        }
                        let mut model = match dispatch::read_fd_model(
                            &b,
                            args.ic_oracle.as_deref(),
                            args.dispatch_options(),
                        ) {
                            Ok(m) => m,
                            Err(r) => {
                                print(&json!({"schema": "fast-unsteady-solve/v1",
                                    "verdict": "refused", "output_written": false,
                                    "libm": libm, "refusals": [r]}));
                                return ExitCode::from(if r.invalid { 2 } else { 3 });
                            }
                        };
                        if let Some(cap_end) = stop_end {
                            if let Err(e) = model.cap_window(&b, cap_end) {
                                return refused_at_solve(&libm, route, e);
                            }
                            truncated_hours = stop_after_hours;
                            caps.record_unqualified_feature_used(
                                fast_unsteady_results::bench_window::TRUNCATED_WINDOW_KEY,
                            );
                        }
                        let t_load = t_solve.elapsed().as_secs_f64();
                        let t1 = Instant::now();
                        let session_phase = fast_unsteady_results::phases::enter(
                            fast_unsteady_results::phases::Phase::Session,
                        );
                        let mut engine = Engine::new(&model);
                        let out = match engine.run() {
                            Ok(o) => o,
                            Err(r) => {
                                drop(session_phase);
                                // The same typed entry a refusal carries (`feature`, `detail`,
                                // `planned_phase`), so a run-time stop such as `engine.abort`
                                // reads as a keyed receipt and not as a bare exit 3. `error` is
                                // kept for readers of the earlier shape.
                                let mut receipt = json!({"schema": "fast-unsteady-solve/v1",
                                    "verdict": "failed", "output_written": false,
                                    "libm": libm, "error": r, "refusals": [r]});
                                record_pool_balance(
                                    &mut receipt,
                                    per_segment_pool_balance
                                        || b.summary.ruleset
                                            == Some(
                                                fast_unsteady_bundle::ruleset::RuleSet::Hecras66,
                                            ),
                                );
                                record_lateral_weir_switches(&mut receipt, lateral_weir_switches);
                                record_direct_rule_switches(&mut receipt, &direct_rule_switches);
                                record_core_switches(&mut receipt, core_switches);
                                record_low_tailwater(&mut receipt, low_tailwater_lookup);
                                let extrapolations = engine.htab_extrapolations();
                                if let Some(warning) = htab_warning(&extrapolations) {
                                    receipt["engine_report"]["summary"]["htab_extrapolations"] =
                                        json!(extrapolations);
                                    receipt["warnings"] = json!([warning]);
                                    eprintln!("Warning: {warning}");
                                }
                                print(&receipt);
                                return ExitCode::from(3);
                            }
                        };
                        drop(session_phase);
                        let t_run = t1.elapsed().as_secs_f64();
                        (restart_files, restart_report, restart_written) =
                            restart_outputs(&model, &out, &b.summary);
                        solve_warnings.extend(
                            restart_files
                                .iter()
                                .filter(|(name, _)| name.ends_with(" 2400.rst"))
                                .map(|(name, _)| {
                                    format!(
                                        "restart file {name}: the midnight name form is an \
                                         assumption for HEC-RAS 7.0.2"
                                    )
                                }),
                        );
                        drop(engine);
                        solve_warnings.extend(htab_warning(&out.htab_extrapolations));
                        let v = report::values(&model, &out, t_run);
                        let solver_name = solver_of(model.linear_solver());
                        solve_threads = Some(actual_1d_threads(route, solver_name, xs_count));
                        solve_execution = Some(DeviceExecution::cpu());
                        engine_report = json!({"engine": "fd1d", "route": route.name(),
                            "solver": solver_name,
                            "solver_choice": if args.backend.is_some() { "--solver" } else { "default" },
                            "linear_solver": model.linear_solver(), "ic_source": model.ic.source,
                            "powf": powf_source,
                            "ic_flows_match_oracle": model.ic.flows_match_oracle,
                            "load_s": t_load, "run_s": t_run, "summary": out});
                        if let Some(hours) = truncated_hours {
                            engine_report["truncated_hours"] = json!(hours);
                        }
                        let _results_phase = fast_unsteady_results::phases::enter(
                            fast_unsteady_results::phases::Phase::Results,
                        );
                        match computed_1d_through(&b.summary, &xs, &v, stop_end) {
                            Ok(t) => t,
                            Err(e) => return fail(1, e),
                        }
                    }
                }
            };
            if let Err(e) = b.h5.verify_source() {
                return fail(1, e);
            }
            // The hydrographs linked solves take are complete here, before any file is written.
            if let Err(e) = fast_unsteady_2d::hydro::finish(&tree) {
                return fail(1, e);
            }
            if dw_restart_files {
                for (name, _) in &restart_files {
                    let path = fast_unsteady_bundle::restart_write::output_path(&out, name);
                    if path == out || path.symlink_metadata().is_ok() {
                        return fail(
                            1,
                            format!("restart output already exists: {}", path.display()),
                        );
                    }
                }
            }
            let execution = match two_d_execution {
                Some((method, target)) => (Some(method.to_owned()), target.name()),
                None => (
                    engine_report["solver"].as_str().map(str::to_owned),
                    ExecutionTarget::Host.name(),
                ),
            };
            // The native L2 allowance is for the total error. A lossy transform
            // cannot spend it again on top of the solve's existing error.
            if args.slim_quantize.is_some() {
                caps.record_unqualified_feature_used("output.slim_quantize");
            }
            // One record of the run for its receipt, its results and its batch.
            // The solver and tier of the permanent HDF record: the same solver the engine
            // report names and the same tier `accuracy_tier::annotate_with_cn_loss_mode`
            // puts in the receipt after the write, resolved here so the HDF carries them.
            let hdf_solver = if args.placeholder {
                "placeholder".to_owned()
            } else {
                engine_report["solver"]
                    .as_str()
                    .unwrap_or("placeholder")
                    .to_owned()
            };
            let hdf_tier = if args.placeholder
                || truncated_hours.is_some()
                || !applied_corrections.is_empty()
                // The receipt adds `steps.redone` to its tier inputs (see the write below),
                // which `tier_for_features` reports as unqualified; the HDF tier must agree.
                || redone_steps.as_ref().and_then(|r| r.summary()).is_some()
            {
                accuracy_tier::UNQUALIFIED
            } else {
                let supported: Vec<&str> = caps
                    .features
                    .iter()
                    .filter(|f| f.support == fast_unsteady_bundle::capability::Support::Supported)
                    .map(|f| f.key.as_str())
                    .collect();
                let unqualified_keys: &[&str] = &caps.unqualified_features_used;
                match (
                    engine_report["route"].as_str(),
                    engine_report["solver"].as_str(),
                ) {
                    (Some(route_name), Some(solver_name)) => accuracy_tier::tier_for_features(
                        route_name,
                        solver_name,
                        &accuracy_tier::platform(),
                        unqualified_keys,
                        &supported,
                    ),
                    _ => accuracy_tier::UNQUALIFIED,
                }
            };
            let mut run_provenance = RunProvenance::new(
                &request,
                execution,
                &caps.unqualified_features_used,
                &applied_switches,
            )
            .with_corrections(&applied_corrections)
            .with_solver_and_tier(&hdf_solver, hdf_tier)
            .with_sibling_execution_sidecar(b.summary.sibling_execution_sidecar.clone());
            run_provenance.member = writer.as_ref().and_then(|w| w.member).cloned();
            provenance::publish(&run_provenance);
            // Unqualified features that no line at the start told of: keys the caller gave, and
            // what only the run could show.
            let mut told_at_end: Vec<(String, String)> = Vec::new();
            if !run_provenance.unqualified_features_used.is_empty()
                && let Ok(plan) = run_with_warning::Plan::read(&b, args.dispatch_options().solver)
            {
                for key in &run_provenance.unqualified_features_used {
                    let told = args.run_with_warning.iter().any(|(k, _)| k == key);
                    if let Some(known) = run_with_warning::known(key, &plan)
                        && !told
                    {
                        told_at_end.push((key.clone(), known));
                    }
                }
            }
            let mut unqualified_report = json!({});
            record_run_with_warning(&mut unqualified_report, &args);
            let t_engine_end = t0.elapsed().as_secs_f64();
            let engine_s = t_solve.elapsed().as_secs_f64();
            // Taken on the solving thread, whose clock it is.
            let phases = fast_unsteady_2d::phases::take();
            let hdf = hdf.clone();
            // Taken on this thread, which holds the hand-off; the write may run on the ensemble writer.
            let linked_inflows = fast_unsteady_2d::hydro::linked_inflows();
            let campaign_collector = writer
                .as_ref()
                .and_then(|w| w.campaign_collector().cloned());
            let async_flusher = writer.as_ref().and_then(|w| w.async_flusher().cloned());
            let storm_index = writer.as_ref().map_or(0, |w| w.storm_index());
            let receipt_slot = writer.as_ref().map(|w| w.receipt.clone());
            let retained_bytes = writer.as_ref().map_or(0, |_| {
                restart_files.iter().fold(
                    ensemble::retained_bytes(&tree, &solved_envelopes),
                    |bytes, (_, data)| bytes.saturating_add(data.capacity()),
                )
            });
            let mesh_cache_stats = fast_unsteady_2d::mesh_cache::take_last_stats();
            let write = move || {
                if let Some(session) = &progress_session {
                    session.enter_write();
                }
                let (stage, prepared, prepare_s, preallocated_stage_path) = match staged {
                    Some((stage, t, s, p)) => (Some(stage), Some(t), s, p),
                    None => (None, None, 0.0, None),
                };
                let t_img = Instant::now();
                let t_write_all = Instant::now();
                let queue_s = (t0.elapsed().as_secs_f64() - t_engine_end).max(0.0);
                // Collect from the solver summaries before profile-specific transforms.
                // Failed per-storm publications are filtered before writing the pack.
                if let Some(collector) = &campaign_collector {
                    if solved_envelopes.is_empty() {
                        return fail(1, "campaign pack requires a 2D solve with peak envelopes");
                    }
                    let areas = solved_envelopes
                        .into_iter()
                        .map(|env| fast_unsteady_h5::campaign::AreaPeakRow {
                            area: env.area,
                            max_wse: env
                                .maximum_water_surface
                                .iter()
                                .map(|&v| v as f32)
                                .collect(),
                            max_days: env.maximum_days.to_vec(),
                            max_depth: env.maximum_depth.iter().map(|&v| v as f32).collect(),
                            max_speed: env.maximum_incident_speed.map(|values| values.to_vec()),
                        })
                        .collect();
                    let meta = fast_unsteady_h5::campaign::StormMeta {
                        storm_index: storm_index as i32,
                        plan: hdf.clone(),
                        rain_scale: args.rain_scale.unwrap_or(1.0),
                        exit_code: caps.omitted_outputs.exit_code() as i32,
                        wall_seconds: t0.elapsed().as_secs_f64(),
                        // The same lists that mark a result file.
                        corrections: (applied_corrections.iter())
                            .map(|&c| c.to_owned())
                            .chain(redone_steps.as_ref().and_then(|r| r.summary()))
                            .collect(),
                        unqualified_features: run_provenance.unqualified_features_used.clone(),
                    };
                    if let Err(e) = collector.record_storm(meta, areas) {
                        return fail(1, e);
                    }
                    if collector.pack_only {
                        let total_s = t0.elapsed().as_secs_f64();
                        let mut receipt = json!({
                            "schema": "fast-unsteady-solve/v1",
                            "verdict": "collected", "storm": storm_index,
                            "input": hdf, "output": collector.path,
                            "output_profile": args.output_profile.as_str(),
                            "producer": PRODUCER, "solution": "computed", "libm": libm,
                            "engine_report": engine_report,
                            "timings": timing::benchmark_report(&timing::BenchmarkTimings {
                                read_s: Some(open_s + phases.geometry_read),
                                setup_s: (!args.placeholder).then_some(
                                    admission_s.max(0.0) + phases.model_build + phases.session,
                                ),
                                solve_s: phases.loop_timed.then_some(phases.time_loop),
                                write_s: None,
                                total_s,
                            }),
                            "memory": memory::report(peak_device_bytes),
                            "threads": solve_threads,
                            "device": solve_device,
                            "execution_backend": solve_execution.as_ref().map(|e| e.execution_backend),
                            "device_note": solve_execution.as_ref().and_then(|e| e.device_note.as_deref()),
                            "gpu_delegation": solve_execution.as_ref().and_then(|e| e.gpu_delegation.as_ref()),
                            "truncated_hours": truncated_hours,
                            "omitted_outputs": caps.omitted_outputs,
                            "exit_code": caps.omitted_outputs.exit_code(),
                        });
                        run_provenance.record(&mut receipt);
                        if let Some(session) = progress_session.take() {
                            session.finish();
                        }
                        if let Some(slot) = receipt_slot {
                            *slot.lock().unwrap_or_else(|e| e.into_inner()) = receipt;
                        }
                        return completion_code(&caps.omitted_outputs);
                    }
                }
                // The plan's own objects, from the open bundle. Storms of one plan start from one
                // image; a storm's copy of it holds the same stored chunks.
                let mut image = match args.output_profile {
                    OutputProfile::EnvelopeOnly => {
                        let mut f = fast_unsteady_h5::File {
                            attrs: match fast_unsteady_h5::image::read_open_root_attributes(
                                &b.h5.file,
                            ) {
                                Ok(attrs) => attrs,
                                Err(e) => return fail(1, e),
                            },
                            ..fast_unsteady_h5::File::default()
                        };
                        if let Some(shared) = &args.shared_geometry {
                            f.external_links.push((
                                "Geometry".to_owned(),
                                shared.clone(),
                                "/Geometry".to_owned(),
                            ));
                        }
                        f
                    }
                    OutputProfile::FimSlim => {
                        let mut image = match prepared {
                            Some(i) => Arc::try_unwrap(i).unwrap_or_else(|i| i.as_ref().clone()),
                            None => return fail(1, "missing slim geometry template"),
                        };
                        // Refresh root attributes from this bundle's own plan HDF so a pooled
                        // geometry template always carries this plan's exact root metadata
                        // (including `Projection`, `File Type`, `File Version`, `Units System`).
                        image.attrs =
                            match fast_unsteady_h5::image::read_open_root_attributes(&b.h5.file) {
                                Ok(attrs) => attrs,
                                Err(e) => return fail(1, e),
                            };
                        image
                    }
                    OutputProfile::Full | OutputProfile::FimSlimFullGeom => {
                        let mut image = match prepared.map(Ok).unwrap_or_else(|| read_template(&b))
                        {
                            Ok(i) => Arc::try_unwrap(i).unwrap_or_else(|i| i.as_ref().clone()),
                            Err(e) => return fail(1, e),
                        };
                        // A compact result carries no plan objects, so it has no inflow table to fill.
                        if let Err(e) = linked_inflows.record(&mut image) {
                            return fail(1, e);
                        }
                        image
                    }
                };
                let image_s = prepare_s + t_img.elapsed().as_secs_f64();
                let equations = fast_unsteady_bundle::ruleset::TwoDEquations::from_plan_parameters(
                    &b.summary.plan_parameters,
                );
                let ruleset = b.summary.ruleset.map(|r| {
                    if b.summary.ruleset_requested {
                        format!("{} (named with --ruleset; unqualified)", r.label())
                    } else if r.qualified_2d(
                        equations,
                        fast_unsteady_linalg::mkl_version().map(|(v, _)| v),
                    ) {
                        r.label().to_owned()
                    } else {
                        format!("{} (unqualified)", r.label())
                    }
                });
                let mut tree = tree;
                // Standard Results/Unsteady identity on every route (standalone 2D trees
                // start from the prototype writer, which records none of it).
                tree.record_plan_identity(&b.summary);
                // Only corrections the executed route applied (none on the 1D routes).
                tree.record_corrections(&applied_corrections);
                let redone = redone_steps.as_ref().and_then(|redone| redone.summary());
                if let Some(summary) = &redone {
                    tree.record_redone_steps(summary);
                }
                // A switch that is on marks the result like any other unqualified feature.
                run_provenance.mark(&mut tree);
                let unqualified: Vec<&str> = run_provenance
                    .unqualified_features_used
                    .iter()
                    .map(String::as_str)
                    .collect();
                let mut corrections: Vec<_> =
                    applied_corrections.into_iter().map(str::to_owned).collect();
                corrections.extend(
                    unqualified
                        .iter()
                        .map(|key| format!("unqualified feature used: {key}")),
                );
                let (n_ds, n_groups) = (tree.datasets.len(), tree.groups.len());
                // The DSS series come from the tree in memory, before the HDF image takes it.
                let dss_run = args.dss_run(receipt_slot.is_some());
                let dss_plan = dss_out::plan(&b, &caps.omitted_outputs, dss_run);
                let dss_prepared = dss_out::prepare(&dss_plan, &b, &tree);
                // Series streamed during the solve hold no values in the tree; their stage places
                // them, or nothing is published.
                let streamed = std::mem::take(&mut tree.streamed);
                let streamed_rows: usize = streamed.iter().map(|s| s.rows).sum();
                let streamed_series = streamed.len();
                tree.apply(&mut image);
                let mut slim_stats = None;
                match args.output_profile {
                    OutputProfile::Full => {}
                    OutputProfile::EnvelopeOnly => {
                        let lvl = args.slim_deflate_level.unwrap_or(1);
                        fast_unsteady_h5::slim::optimize_envelope_storage(&mut image, lvl);
                    }
                    OutputProfile::FimSlim | OutputProfile::FimSlimFullGeom => {
                        let config = slim.as_ref().expect("slim profile");
                        let policy = &config.policy;
                        let stats = fast_unsteady_h5::slim::apply_fim_slim_with_beds(
                            &mut image,
                            policy,
                            config.beds.as_deref(),
                        );
                        slim_stats = Some(stats);
                    }
                }
                if let Err(e) = b.h5.verify_source() {
                    return fail(1, e);
                }
                let t_w = Instant::now();
                let local_stage_path = if let Some(p) = preallocated_stage_path {
                    Some(p)
                } else if let Some(ref sdir) = effective_stage_dir {
                    match fast_unsteady_h5::flush::allocate_stage_path(sdir, &out) {
                        Ok(p) => Some(p),
                        Err(e) => return fail(1, e),
                    }
                } else {
                    None
                };
                let write_target = local_stage_path.as_deref().unwrap_or(&out);
                let write_progress = progress_session
                    .as_ref()
                    .map(fast_unsteady_results::bench_window::ProgressSession::write_progress);
                let staging = match stage {
                    Some(stage) => stage
                        .finish_with_progress(&image, &streamed, write_progress.as_deref())
                        .map(Some),
                    None if !streamed.is_empty() => {
                        return fail(1, "streamed 2D series without an HDF stage");
                    }
                    None if args.in_place && local_stage_path.is_none() => {
                        fast_unsteady_h5::write_replace_with_progress(
                            &image,
                            write_target,
                            write_progress.as_deref(),
                        )
                        .map(|()| None)
                    }
                    None => fast_unsteady_h5::write_new_with_progress(
                        &image,
                        write_target,
                        write_progress.as_deref(),
                    )
                    .map(|()| None),
                };
                let staging = match staging {
                    Ok(metrics) => metrics,
                    Err(e) => return fail(1, e),
                };
                let write_s = t_w.elapsed().as_secs_f64();
                let pending_flush = local_stage_path.is_some() && async_flusher.is_some();
                let mut stage_flush_report = serde_json::Value::Null;
                if let Some(staged_file) = local_stage_path {
                    if let Some(flusher) = &async_flusher {
                        let bytes = match std::fs::metadata(&staged_file) {
                            Ok(meta) => meta.len(),
                            Err(e) => {
                                return fail(
                                    1,
                                    format!("staged result {}: {e}", staged_file.display()),
                                );
                            }
                        };
                        stage_flush_report = json!({
                            "mode": "async-background", "bytes": bytes, "staged_path": staged_file,
                        });
                        if let Err(e) = flusher.submit_storm(
                            storm_index,
                            staged_file,
                            out.clone(),
                            args.in_place,
                        ) {
                            return fail(1, e);
                        }
                    } else {
                        match fast_unsteady_h5::flush::flush_staged_file(
                            &staged_file,
                            &out,
                            args.in_place,
                        ) {
                            Ok(rep) => {
                                stage_flush_report = json!({
                                    "mode": "sync-16m",
                                    "method": rep.method,
                                    "bytes": rep.bytes,
                                    "flush_ms": rep.flush_ms,
                                    "throughput_mbs": rep.throughput_mbs,
                                });
                            }
                            Err(e) => return fail(1, e),
                        }
                    }
                }
                for (name, bytes) in &restart_files {
                    let path = fast_unsteady_bundle::restart_write::output_path(&out, name);
                    let write = if dw_restart_files {
                        std::fs::OpenOptions::new()
                            .write(true)
                            .create_new(true)
                            .open(&path)
                            .and_then(|mut file| std::io::Write::write_all(&mut file, bytes))
                    } else {
                        std::fs::write(&path, bytes)
                    };
                    if let Err(e) = write {
                        return fail(1, format!("{}: {e}", path.display()));
                    }
                }
                let supported_features: Vec<&str> = caps
                    .features
                    .iter()
                    .filter(|f| f.support == fast_unsteady_bundle::capability::Support::Supported)
                    .map(|f| f.key.as_str())
                    .chain(redone.is_some().then_some(accuracy_tier::REDONE_STEPS.0))
                    .collect();
                accuracy_tier::annotate_with_cn_loss_mode(
                    &mut engine_report,
                    &unqualified,
                    &supported_features,
                    &run_provenance.corrections,
                    cn_loss_mode.as_str(),
                );
                // A restart this run wrote is not an omitted output; one it refused, skipped or
                // withheld stays in the record and keeps exit code 4.
                drop_written_restarts(&mut caps.omitted_outputs, restart_written);
                // The results HDF is complete by now; a DSS record that is not written stays in
                // the record too.
                let dss = dss_out::write(&dss_plan, dss_prepared, &out);
                caps.omitted_outputs.settle_dss_output(&dss.missing);
                // For an async flush the finalizer publishes this sidecar only after
                // the storm HDF has reached its destination.
                let omitted_written = if caps.omitted_outputs.is_empty() || pending_flush {
                    None
                } else {
                    let record = serde_json::to_string_pretty(&caps.omitted_outputs).unwrap();
                    if let Err(e) = std::fs::write(&omitted_path, record + "\n") {
                        return fail(
                            1,
                            format!(
                                "the results were written to {} but the omitted-outputs record {} was not: {e}",
                                out.display(),
                                omitted_path.display()
                            ),
                        );
                    }
                    Some(omitted_path.display().to_string())
                };
                let write_io_s = prepare_s + t_write_all.elapsed().as_secs_f64();
                let total_s = t0.elapsed().as_secs_f64();
                if let Some(session) = progress_session.take() {
                    session.finish();
                }
                let benchmark_timings = timing::benchmark_report(&timing::BenchmarkTimings {
                    read_s: Some(open_s + phases.geometry_read),
                    setup_s: (!args.placeholder)
                        .then_some(admission_s.max(0.0) + phases.model_build + phases.session),
                    solve_s: phases.loop_timed.then_some(phases.time_loop),
                    write_s: Some(phases.result_tree + write_io_s),
                    total_s,
                });
                let mut receipt = json!({
                    "schema": "fast-unsteady-solve/v1",
                    "verdict": if pending_flush { "staged" } else { "written" },
                    "producer": PRODUCER,
                    "ruleset": b.summary.ruleset,
                    "ruleset_label": ruleset,
                    "ruleset_requested": b.summary.ruleset_requested,
                    "file_version": b.summary.file_version,
                    "mkl_runtime": fast_unsteady_linalg::mkl_version().map(|(_, text)| text),
                    "corrections": corrections,
                    "placeholder": args.placeholder,
                    "solution": if args.placeholder { PLACEHOLDER_SOLUTION } else { "computed" },
                    "libm": libm,
                    "engine_report": engine_report,
                    "restart_write": restart_report,
                    "dss_output": dss.report,
                    "total_s": total_s,
                    "timings": benchmark_timings,
                    "memory": memory::report(peak_device_bytes),
                    "threads": solve_threads,
                    "device": solve_device,
                    "execution_backend": solve_execution.as_ref().map(|e| e.execution_backend),
                    "device_note": solve_execution.as_ref().and_then(|e| e.device_note.as_deref()),
                    "gpu_delegation": solve_execution.as_ref().and_then(|e| e.gpu_delegation.as_ref()),
                    "truncated_hours": truncated_hours,
                    "timing": timing::report(&phases, total_s, &timing::Outside {
                        startup_s: opened_s - open_s,
                        bundle_open_s: open_s,
                        admission_s,
                        engine_s,
                        writer_handoff_s: queue_s,
                        read_image_s: image_s,
                        encode_write_s: write_s,
                    }),
                    "phases_s": {"bundle_open": open_s, "model_engine_tree": engine_s,
                        "read_image": image_s, "encode_write": write_s, "writer_handoff":queue_s},
                    "input": hdf,
                    "input_kind": b.summary.input_kind,
                    "output": out,
                    "output_profile": args.output_profile.as_str(),
                    "output_bytes": stage_flush_report["bytes"].as_u64()
                        .unwrap_or_else(|| std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0)),
                    "cross_sections": xs_count,
                    "results_groups": n_groups,
                    "results_datasets": n_ds,
                    "omitted_outputs": caps.omitted_outputs,
                    "omitted_outputs_file": omitted_written,
                    "exit_code": caps.omitted_outputs.exit_code(),
                    "capabilities": caps,
                });
                if let (Some(mut stats), Some(config)) = (slim_stats, &slim) {
                    let policy = &config.policy;
                    if let Some(metrics) = &staging {
                        stats.add_values(&metrics.slim_values);
                    }
                    let geom_mode = if args.output_profile == OutputProfile::FimSlimFullGeom {
                        "full-passthrough"
                    } else if args.shared_geometry.is_some() {
                        "external-link"
                    } else {
                        "minimal-embedded"
                    };
                    receipt["fim_slim"] = json!({
                        "streaming": streamed_series > 0,
                        "geometry_mode": geom_mode,
                        "shared_geometry": args.shared_geometry,
                        "time_chunk_steps": policy.time_chunk_steps,
                        "space_chunk_size": policy.space_chunk_size,
                        "deflate_level": policy.deflate_level,
                        "quantize_ft": policy.quantize_ft,
                        "canonicalized_dry_values": stats.canonicalized_dry_values,
                        "quantized_values": stats.quantized_values,
                        "quantize_max_abs_err": stats.quantize_max_abs_err,
                        "kept_series": stats.kept_series,
                        "dropped_series": stats.dropped_series,
                        "face_velocity_fallback_meshes": stats.face_velocity_fallback_meshes,
                        "rechunked_datasets": stats.rechunked_datasets,
                        "rechunked_summaries": stats.rechunked_summaries,
                    });
                }
                if let Some(sibling) = &b.summary.sibling_execution_sidecar {
                    receipt["sibling_execution_sidecar"] = json!(sibling);
                }
                if !stage_flush_report.is_null() {
                    receipt["stage_flush"] = stage_flush_report;
                }
                if let Some(mc) = mesh_cache_stats {
                    receipt["mesh_cache"] = json!({
                        "hit": mc.cache_hit,
                        "path": mc.cache_path,
                        "source_sha256": mc.source_sha256,
                        "cache_bytes": mc.cache_bytes,
                        "digest_ms": mc.digest_ms,
                        "load_ms": mc.load_ms,
                        "write_ms": mc.write_ms,
                    });
                }
                if let Some(m) = staging {
                    receipt["hdf_staging"] = json!({
                        "clone_method": m.clone_method,
                        "template_bytes":m.template_bytes,"row_bytes":m.row_bytes,"row_chunks":m.row_chunks,
                        "streamed_series":streamed_series,"streamed_rows":streamed_rows,
                        "template_s":m.template_time.as_secs_f64(),"compress_s":m.compress_time.as_secs_f64(),
                        "row_write_s":m.row_write_time.as_secs_f64(),"drain_s":m.drain_time.as_secs_f64()});
                }
                record_pool_balance(
                    &mut receipt,
                    per_segment_pool_balance
                        || b.summary.ruleset
                            == Some(fast_unsteady_bundle::ruleset::RuleSet::Hecras66),
                );
                record_lateral_weir_switches(&mut receipt, lateral_weir_switches);
                record_rule_switches(&mut receipt, rule_switches);
                record_direct_rule_switches(&mut receipt, &direct_rule_switches);
                record_core_switches(&mut receipt, core_switches);
                receipt["cn_rounding_native"] = json!(cn_rounding_native);
                receipt["cn_loss_mode"] = json!(cn_loss_mode.as_str());
                receipt["cn_loss_divides"] = json!(cn_loss_divides);
                receipt["courant_accept_native"] = json!(courant_accept_native);
                if truncated_hours.is_some() {
                    receipt["accuracy_tier"] = json!("unqualified");
                }
                record_low_tailwater(&mut receipt, low_tailwater_lookup);
                run_provenance.record(&mut receipt);
                for key in &unqualified {
                    eprintln!(
                        "Warning: unqualified feature used: {key}. Experimental results are for qualification only."
                    );
                }
                for (key, known) in &told_at_end {
                    eprintln!("{}", run_with_warning::warning(key, known));
                }
                if let Some(fields) = unqualified_report.as_object().filter(|o| !o.is_empty()) {
                    for (name, value) in fields {
                        receipt[name] = value.clone();
                    }
                }
                // Once per run: the lines at the start end with it too.
                if !told_at_end.is_empty() && unqualified_report["share_results"].is_null() {
                    eprintln!("{}", run_with_warning::invitation());
                }
                // Outputs written on an assumption no HEC-RAS run has confirmed: in the receipt and on
                // stderr, so nobody relies on them unknowingly.
                // The input warnings were printed before the run.
                if !solve_warnings.is_empty() || !input_warnings.is_empty() {
                    receipt["warnings"] =
                        json!([&input_warnings[..], &solve_warnings[..]].concat());
                    for warning in &solve_warnings {
                        eprintln!("Warning: {warning}");
                    }
                }
                // Every line HEC-RAS leaves out, also when this run applied it (ND-5).
                if !b.summary.unloaded_boundary_lines.is_empty() {
                    receipt["misnumbered_boundary_lines"] =
                        json!(b.summary.unloaded_boundary_lines);
                }
                if let Some(slot) = receipt_slot {
                    receipt["storm"] = json!(storm_index);
                    if pending_flush {
                        print(&receipt);
                    }
                    *slot.lock().unwrap_or_else(|e| e.into_inner()) = receipt;
                } else {
                    print(&receipt);
                }
                warn_omitted(&caps.omitted_outputs);
                completion_code(&caps.omitted_outputs)
            };
            match writer {
                Some(w) => w.submit(retained_bytes, write),
                None => write(),
            }
        }
        "time" => {
            let [hdf] = positional.as_slice() else {
                return fail(2, USAGE);
            };
            let powf_source = match libm::try_source() {
                Ok(source) => source,
                Err(e) => return fail(1, e),
            };
            let missing = missing_intel_libm(&powf_source, None);
            if require_intel_libm && !missing.is_empty() {
                return fail(3, format!("refused: {}", intel_libm_detail(&missing)));
            }
            let mut b = match Bundle::open_with_options(
                Path::new(hdf),
                args.x.as_deref(),
                args.open_options(),
            ) {
                Ok(b) => b,
                Err(e) => return bundle_error(e),
            };
            if args.corrections.bc_node_index {
                b.apply_every_boundary_line();
            }
            let route = match admit(&b, &mut args) {
                Ok((_, Some(route))) => route,
                Ok((caps, None)) => {
                    let keys: Vec<_> = caps.refusals().map(|f| f.key.as_str()).collect();
                    return fail(3, format!("refused: {keys:?}"));
                }
                Err(e) => return fail(1, e),
            };
            if let Some(code) = refuse_for_route("time", route, &args) {
                return code;
            }
            if let Err(e) = refuse_corrections(&b, route, &args) {
                return fail(3, format!("refused: {e}"));
            }
            if let Route::Fv1d { crossings } = route {
                let mut hydraulic = Vec::with_capacity(args.repeat.max(1));
                let mut with_output = Vec::with_capacity(args.repeat.max(1));
                let (mut solves, mut steps, mut backend) = (0, 0, "");
                for _ in 0..args.repeat.max(1) {
                    let start = Instant::now();
                    let (r, name) = match solve_fv(&b, &args, crossings, None) {
                        Ok(r) => r,
                        Err(e) => return fail(3, e),
                    };
                    hydraulic.push(r.hydraulic_time.as_secs_f64());
                    with_output.push(start.elapsed().as_secs_f64());
                    (solves, steps, backend) =
                        (r.solves, r.simulation_steps + r.warmup_steps, name);
                    std::hint::black_box(&r.tree);
                }
                hydraulic.sort_by(f64::total_cmp);
                with_output.sort_by(f64::total_cmp);
                print(&json!({
                    "schema": "fast-unsteady-time/v1",
                    "engine": "fv1d",
                    "solver": solver_of(backend),
                    "backend": backend,
                    "input": hdf,
                    "repeat": hydraulic.len(),
                    "run_s_min": hydraulic[0],
                    "run_s_median": hydraulic[hydraulic.len() / 2],
                    "run_s_max": hydraulic[hydraulic.len() - 1],
                    "through_results_tree_s_median": with_output[with_output.len() / 2],
                    "solves_per_run": solves,
                    "steps": steps,
                }));
                return ExitCode::SUCCESS;
            }
            if let Err(e) = select_fd_solver(args.backend.as_deref()) {
                return fail(2, e);
            }
            let t0 = Instant::now();
            let model = match dispatch::read_fd_model(
                &b,
                args.ic_oracle.as_deref(),
                args.dispatch_options(),
            ) {
                Ok(m) => m,
                Err(r) => return fail(3, r),
            };
            let load = t0.elapsed().as_secs_f64();
            let mut runs = Vec::with_capacity(args.repeat);
            let mut solves = 0;
            for _ in 0..args.repeat.max(1) {
                let t = Instant::now();
                let out = match Engine::new(&model).run() {
                    Ok(o) => o,
                    Err(r) => return fail(3, r),
                };
                runs.push(t.elapsed().as_secs_f64());
                solves = out.solves;
                std::hint::black_box(&out);
            }
            let mut sorted = runs.clone();
            sorted.sort_by(f64::total_cmp);
            // Computed initial profile alone (steady standard step; reads the small .b## text).
            let mut ic_runs = Vec::new();
            if model.steady.is_some() {
                for _ in 0..args.repeat.max(1) {
                    let t = Instant::now();
                    let r = model.computed_initial(&b);
                    ic_runs.push(t.elapsed().as_secs_f64());
                    std::hint::black_box(&r);
                }
            }
            ic_runs.sort_by(f64::total_cmp);
            print(&json!({
                "schema": "fast-unsteady-time/v1",
                "libm": libm_report(&powf_source, None),
                "ic_source": model.ic.source,
                "ic_s_median": ic_runs.get(ic_runs.len() / 2),
                "input": hdf,
                "load_s": load,
                "repeat": runs.len(),
                "run_s_min": sorted[0],
                "run_s_median": sorted[sorted.len() / 2],
                "run_s_max": sorted[sorted.len() - 1],
                "solves_per_run": solves,
                "steps": model.steps + model.params.warmup_steps as usize,
                "us_per_solve_median": sorted[sorted.len() / 2] * 1e6 / solves.max(1) as f64,
            }));
            ExitCode::SUCCESS
        }
        "describe" => {
            if !args.positional.is_empty() {
                return fail(2, USAGE);
            }
            print(&describe::report());
            ExitCode::SUCCESS
        }
        "early-check" => {
            let [plan] = args.positional.as_slice() else {
                return fail(2, USAGE);
            };
            match early_check::report(Path::new(plan), args.ruleset) {
                Ok((report, refused)) => {
                    print(&report);
                    ExitCode::from(if refused { 3 } else { 0 })
                }
                Err(e) => fail(2, e),
            }
        }
        "strip-results" => {
            let [input, output] = args.positional.as_slice() else {
                return fail(2, USAGE);
            };
            // Skipped unread: a dataset in them that the copier cannot decode (a filter pipeline it
            // does not support, as the Wine natives write for `DSS Time Series/Time`) does not
            // stop the command.
            let mut image = match fast_unsteady_h5::image::read_image_excluding(
                Path::new(input),
                RUN_PRODUCT_GROUPS,
            ) {
                Ok(i) => i,
                Err(e) => return fail(1, e),
            };
            for group in RUN_PRODUCT_GROUPS {
                fast_unsteady_h5::image::remove_subtree(&mut image, group);
            }
            if let Err(e) = fast_unsteady_h5::write_new(&image, Path::new(output)) {
                return fail(1, e);
            }
            print(&json!({
                "schema": "fast-unsteady-strip/v1",
                "input": input,
                "output": output,
                "top_level_groups": fast_unsteady_h5::image::top_level_groups(&image),
                "datasets": image.datasets.len(),
            }));
            ExitCode::SUCCESS
        }
        advise::PROBE => match probe {
            Some(probe) => take_steps(args, require_intel_libm, probe),
            None => fail(2, format!("{cmd} is started by advise --probe-steps")),
        },
        other => fail(2, format!("unknown command {other}\n\n{USAGE}")),
    }
}

/// A plan the capability report refuses: nothing was written.
fn refused_by(b: &Bundle, args: &Args, mut caps: CapabilityReport) -> ExitCode {
    print_hints(b, args, &mut caps);
    print(&json!({
        "schema": "fast-unsteady-solve/v1",
        "verdict": "refused",
        "output_written": false,
        "libm": null,
        "refusals": caps.refusals().collect::<Vec<_>>(),
    }));
    ExitCode::from(3)
}

/// The solver of a 2D plan, the one asked for or the build's own, and why; `None` in a build
/// without any.
fn two_d_backend(args: &Args, engine: Engine2d) -> Option<(Backend, &'static str)> {
    if let Some(name) = args.backend.as_deref() {
        let backend = Backend::parse(name).expect("--solver is validated");
        let reason = if args.auto_solver {
            "--solver auto: fewer than 8000 physical cells"
        } else {
            "--solver"
        };
        return Some((backend, reason));
    }
    let backend = Backend::default_for(engine)?;
    let reason = match (engine, backend) {
        (Engine2d::DiffusionWave, Backend::Mkl) => "default fallback: this build has no faer",
        (Engine2d::DiffusionWave, _) | (_, Backend::Mkl) => "default",
        _ => "default fallback: this build has no linked oneMKL",
    };
    Some((backend, reason))
}

/// The process of one probe of `advise`: the plan passes the checks of `solve`, takes the steps
/// that are asked for and leaves their record. There is no result here to write, whatever comes
/// of the steps: [`fast_unsteady_2d::route::probe`] returns none.
fn take_steps(mut args: Args, require_intel_libm: bool, probe: step_stats::Probe) -> ExitCode {
    use fast_unsteady_2d::route;
    let [hdf] = args.positional.as_slice() else {
        return fail(2, "a probe takes one plan HDF");
    };
    if args.out.is_some() || args.placeholder || args.ic_oracle.is_some() {
        return fail(
            2,
            "a probe has no result: no --out, --placeholder or --ic-oracle",
        );
    }
    let mut b = match Bundle::open_shared_with_options(
        Path::new(hdf),
        args.x.as_deref(),
        args.open_options(),
    ) {
        Ok(b) => b,
        Err(e) => return bundle_error(e),
    };
    if let Err(e) = apply_line_correction(&mut b, &args) {
        return fail(2, e);
    }
    let (caps, planned) = match admit(&b, &mut args) {
        Ok(assessed) => assessed,
        Err(e) => return fail(1, e),
    };
    let Some(planned) = planned else {
        return refused_by(&b, &args, caps);
    };
    warn_unqualified(&args);
    let Route::TwoD(engine) = planned else {
        let key = route::PROBE_ROUTE_KEY;
        let detail = format!("{key}: only the steps of a 2D plan can be probed");
        return refused_at_solve(&None, planned, detail);
    };
    if require_intel_libm {
        let source = match libm::try_source() {
            Ok(source) => source,
            Err(e) => return fail(1, e),
        };
        let two_d_pow = fast_unsteady_2d::libm_source();
        let missing = missing_intel_libm(&source, Some(&two_d_pow));
        if !missing.is_empty() {
            return intel_libm_refused(&libm_report(&source, Some(&two_d_pow)), &missing);
        }
    }
    let Some((backend, _)) = two_d_backend(&args, engine) else {
        return refused_at_solve(&None, planned, "no 2D solver".into());
    };
    let dw_opt_ins = admitted_dw_opt_ins(&caps.features);
    let switches = args.route_switches();
    match route::probe(
        &b,
        engine,
        backend,
        args.threads,
        dw_opt_ins,
        switches,
        probe,
    ) {
        Ok(ended) => {
            if let Err(e) = b.h5.verify_source() {
                return fail(1, e);
            }
            print(&json!({
                "schema": "fast-unsteady-probe/v1",
                "verdict": "probed",
                "output_written": false,
                "ended": ended,
                "engine": engine.name(),
                "solver": solver_ran(backend),
                "threads": args.threads,
            }));
            ExitCode::SUCCESS
        }
        Err(e) => refused_at_solve(&None, planned, e),
    }
}

/// The diffusion-wave rules `solve` hands to the route: those the report lists as supported. A rule
/// that is on by default is listed there and not under `unqualified_features_used`, so that list
/// must not decide.
fn admitted_dw_opt_ins(features: &[Feature]) -> DwOptIns {
    use fast_unsteady_2d::route::{UNQUALIFIED_ITERATION_CAP, UNQUALIFIED_PARTIAL_STRUCTURE_SEEDS};
    let admitted = |key: &str| {
        features
            .iter()
            .any(|f| f.key == key && f.support == Support::Supported)
    };
    DwOptIns {
        iteration_cap: admitted(UNQUALIFIED_ITERATION_CAP),
        partial_structure_seeds: admitted(UNQUALIFIED_PARTIAL_STRUCTURE_SEEDS),
    }
}

/// Records in a solve receipt which storage-area balance the run used: `true` is the
/// per-segment form, `false` the summed one. HEC-RAS 6.6 plans always use the per-segment form;
/// 7.0 plans use it with its switch only (static-confirmed, ungraded).
fn record_pool_balance(receipt: &mut serde_json::Value, per_segment: bool) {
    receipt["per_segment_pool_balance"] = json!(per_segment);
}

/// Records in a solve receipt which lateral-structure rules (static-confirmed, ungraded) were on.
fn record_lateral_weir_switches(receipt: &mut serde_json::Value, switches: LateralWeirSwitches) {
    receipt["lateral_headwater_crest_points"] = json!(switches.headwater_crest_points);
    receipt["lateral_text_stations"] = json!(switches.text_stations);
}

/// Records in a solve receipt which opt-in 2D rules were on (static-confirmed, ungraded).
fn record_rule_switches(receipt: &mut serde_json::Value, switches: RuleSwitches) {
    receipt["face_split_intel_powf"] = json!(switches.face_split_intel_powf);
    receipt["warmup_weight_intel_powf"] = json!(switches.warmup_weight_intel_powf);
    receipt["cap_warmup_step"] = json!(true);
    receipt["cap_warmup_step_requested"] = json!(switches.cap_warmup_step);
    receipt["zero_initial_weir_flow"] = json!(switches.zero_initial_weir_flow);
    receipt["same_mesh_culvert"] = json!(switches.same_mesh_culvert);
    receipt["same_mesh_weir_equation"] = json!(switches.same_mesh_weir_equation);
    receipt["same_mesh_user_gate"] = json!(switches.same_mesh_user_gate);
}

/// Records in a solve receipt whether each rule switch was on, by its field name.
fn record_direct_rule_switches(receipt: &mut serde_json::Value, switches: &[(&str, bool)]) {
    for &(name, on) in switches {
        receipt[name] = json!(on);
    }
}

/// Records in a solve receipt which of the default-off 1D rules were on.
fn record_core_switches(
    receipt: &mut serde_json::Value,
    switches: fast_unsteady_fd1d::CoreSwitches,
) {
    receipt["volume_error_term_order"] = json!(switches.volume_error_term_order);
    receipt["program_selects_friction"] = json!(switches.program_selects_friction);
    receipt["lateral_head_above_table"] = json!(switches.lateral_head_above_table);
    receipt["pilot_tie_first_row"] = json!(switches.pilot_tie_first_row);
    receipt["pump_switch_accepted_stage"] = json!(switches.pump_switch_accepted_stage);
    receipt["energy_junction_theta"] = json!(switches.energy_junction_theta);
    receipt["step_boundary_volumes"] = json!(switches.step_boundary_volumes);
    receipt["pilot_below_top_from_invert"] = json!(switches.pilot_below_top_from_invert);
}

/// Records in a solve receipt whether the rated-crossing lookup below the lowest submerged curve
/// was on: `true` is the assumption, `false` the default.
fn record_low_tailwater(receipt: &mut serde_json::Value, on: bool) {
    receipt["low_tailwater_lookup"] = json!(on);
}

/// Restart files a finite-difference run writes, and the report block for the solve receipt.
///
/// A plan that requests a restart it cannot write exactly keeps solving; the typed refusal is
/// reported and no file is written. The third value names the requested files this run wrote,
/// which the omitted-output record drops; a withheld or refused file stays in the record.
fn restart_outputs(
    model: &Model,
    out: &fast_unsteady_fd1d::engine::Output,
    summary: &fast_unsteady_bundle::BundleSummary,
) -> (Vec<(String, Vec<u8>)>, serde_json::Value, RestartWritten) {
    let Some(write) = model.restart_write.as_ref() else {
        return (
            Vec::new(),
            serde_json::Value::Null,
            RestartWritten::default(),
        );
    };
    let mut files = Vec::new();
    let mut written = Vec::new();
    let mut written_steps = Vec::new();
    let mut refusal = write.refusal.clone().or_else(|| out.restart_withheld());
    for checkpoint in out.restart_checkpoints() {
        let name = checkpoint.file_name(model, &summary.project_stem, &summary.plan_number);
        let bytes = checkpoint.encode(model, &summary.file_version);
        match (name, bytes) {
            (Ok(name), Ok(bytes)) => {
                written.push(json!({"file": name, "bytes": bytes.len(), "step": checkpoint.step}));
                written_steps.push(checkpoint.step);
                files.push((name, bytes));
            }
            (Err(e), _) | (_, Err(e)) => {
                refusal = Some(e);
                files.clear();
                written.clear();
                written_steps.clear();
                break;
            }
        }
    }
    (
        files,
        json!({
            "request": write.request,
            "steps": write.steps,
            "written": written,
            "refusal": refusal,
        }),
        write.outputs_for(&written_steps),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use libm::PowfSource;

    fn intel() -> PowfSource {
        PowfSource::IntelDll(r"C:\HEC\x64\libmmd.dll".into())
    }

    /// The oneMKL thread count is `--threads` unless the environment override gives a count.
    #[test]
    fn output_policy_rejects_lossy_plan_replacement_and_non_full_si() {
        for profile in ["fim-slim", "envelope-only"] {
            assert!(parse(&argv(&["p.hdf", "--in-place", "--output-profile", profile])).is_err());
        }
        assert!(
            parse(&argv(&[
                "p.hdf",
                "--in-place",
                "--output-profile",
                "fim-slim-full-geom"
            ]))
            .is_ok()
        );
        assert!(check_output_policy(false, false, true).is_err());
        assert!(check_output_policy(true, true, true).is_err());
        assert!(check_output_policy(true, false, true).is_ok());
        assert!(check_output_policy(false, true, false).is_ok());
    }

    #[test]
    fn only_default_or_auto_select_certified_pcg() {
        for name in ["mkl", "faer", "direct", "auto"] {
            let a = parse(&argv(&[
                "p.hdf",
                "--solver",
                name,
                "--linear-solver",
                "auto",
            ]))
            .unwrap();
            assert_eq!(a.route_switches().force_direct, name != "auto");
        }
        assert!(
            !parse(&argv(&["p.hdf"]))
                .unwrap()
                .route_switches()
                .force_direct
        );
        assert!(parse(&argv(&["p.hdf", "--solver", "auto", "--solver", "mkl"])).is_err());
    }

    #[test]
    fn help_is_scoped_to_the_requested_command() {
        assert!(
            !command_help("solve")
                .unwrap()
                .contains("fast-unsteady solve-ensemble")
        );
        assert!(
            command_help("solve-ensemble")
                .unwrap()
                .contains("--bundles")
        );
        assert!(command_help("unknown").is_none());
    }

    #[test]
    fn the_mkl_thread_request_follows_threads_or_the_override() {
        assert_eq!(mkl_thread_request(8, None), Ok(8));
        assert_eq!(mkl_thread_request(8, Some(String::new())), Ok(8));
        assert_eq!(mkl_thread_request(8, Some("2".into())), Ok(2));
        assert!(mkl_thread_request(8, Some("0".into())).is_err());
        assert!(mkl_thread_request(8, Some("many".into())).is_err());
    }

    /// A rule the report lists as supported is set in what `solve` hands to the route, whether or
    /// not it is marked as unqualified; a refused one or none leaves the default.
    #[test]
    fn a_supported_diffusion_wave_rule_is_what_solve_hands_on() {
        use fast_unsteady_2d::route::{
            UNQUALIFIED_ITERATION_CAP, UNQUALIFIED_PARTIAL_STRUCTURE_SEEDS,
        };
        let feature = |key: &str, support: Support| Feature {
            key: key.to_owned(),
            detail: String::new(),
            support,
        };
        let refused = Support::Refused {
            planned: "experimental".to_owned(),
        };
        assert_eq!(admitted_dw_opt_ins(&[]), DwOptIns::default());
        assert_eq!(
            admitted_dw_opt_ins(&[feature(UNQUALIFIED_ITERATION_CAP, refused)]),
            DwOptIns::default()
        );
        let cap = admitted_dw_opt_ins(&[feature(UNQUALIFIED_ITERATION_CAP, Support::Supported)]);
        assert!(cap.iteration_cap && !cap.partial_structure_seeds);
        let seeds = admitted_dw_opt_ins(&[feature(
            UNQUALIFIED_PARTIAL_STRUCTURE_SEEDS,
            Support::Supported,
        )]);
        assert!(!seeds.iteration_cap && seeds.partial_structure_seeds);
    }

    /// The parsed short-step opt-in reaches the switches `solve` hands to the route; without it,
    /// with no opt-in at all or with only the Courant one, the field stays false.
    #[test]
    fn a_parsed_short_step_opt_in_reaches_the_route_switches() {
        use fast_unsteady_2d::route::{UNQUALIFIED_ADAPTIVE, UNQUALIFIED_SHORT_STEP};
        let parsed = |words: &[&str]| {
            let words: Vec<String> = words.iter().map(|w| (*w).to_owned()).collect();
            parse(&words).unwrap().route_switches()
        };
        assert!(!parsed(&[]).allow_short_step);
        let courant = parsed(&["--allow-unqualified-feature", UNQUALIFIED_ADAPTIVE]);
        assert!(!courant.allow_short_step);
        let short = parsed(&["--allow-unqualified-feature", UNQUALIFIED_SHORT_STEP]);
        assert!(short.allow_short_step && !short.unverified_first_row);
        // The other switch parsed from the command line is carried through unchanged.
        let both = parsed(&[
            "--allow-unqualified-feature",
            UNQUALIFIED_SHORT_STEP,
            fast_unsteady_2d::route::UNVERIFIED_FIRST_ROW_FLAG,
        ]);
        assert!(both.allow_short_step && both.unverified_first_row);
    }

    /// A default admission through the qualified form appears in the solve report with its
    /// switch, rule set, form and evidence; any other plan reports `null`.
    #[test]
    fn qualified_form_provenance_appears_in_the_solve_report() {
        use fast_unsteady_2d::route::{QUALIFICATION_EVIDENCE, QUALIFIED_FORM, QualifiedAdmission};
        let report = qualified_form_report(Some(QualifiedAdmission {
            switch: "RAIN_COURANT",
            rule_set: "HEC-RAS 7.0",
            form: QUALIFIED_FORM,
            evidence: QUALIFICATION_EVIDENCE,
        }));
        assert_eq!(report["switch"], "route::admitted::RAIN_COURANT");
        assert_eq!(report["rule_set"], "HEC-RAS 7.0");
        assert_eq!(report["form"], QUALIFIED_FORM);
        assert!(
            report["evidence"]
                .as_str()
                .unwrap()
                .starts_with("Chippewa_2D p02, L2")
        );
        assert_eq!(qualified_form_report(None), serde_json::Value::Null);
    }

    /// A run-time stop that opens with a stable key reports under it; any other error keeps the
    /// generic key and its whole text.
    #[test]
    fn a_run_time_stop_reports_under_its_own_key() {
        const TAIL: &str = "Sayers Dam: the stop's own text";
        for key in fast_unsteady_2d::same_mesh::STOP_KEYS {
            let stop = format!("{key}: {TAIL}");
            let (found, detail) = solve_rejection("diffusion wave", &stop);
            assert_eq!(found, key);
            assert_eq!(detail, format!("diffusion wave: {TAIL}"));
        }
        for other in ["no 2D solver", "geometry.same_mesh_connection: Dam: x", ""] {
            let (found, detail) = solve_rejection("fv1d", other);
            assert_eq!(found, "route.solve_rejected");
            assert_eq!(detail, format!("fv1d: {other}"));
        }
    }

    #[test]
    fn two_d_pow_is_reported_on_2d_routes_only() {
        let one_d = libm_report(&PowfSource::Rust, None);
        assert!(one_d.get("two_d_pow").is_none(), "{one_d}");
        assert_eq!(one_d["unsteady_friction_powf"], "Rust");

        let rust = libm_report(&PowfSource::Rust, Some(&PowfSource::Rust));
        assert_eq!(rust["two_d_pow"], "Rust");

        let loaded = libm_report(&intel(), Some(&intel()));
        assert_eq!(
            loaded["two_d_pow"],
            json!({"IntelDll": r"C:\HEC\x64\libmmd.dll"})
        );
        assert_eq!(loaded["two_d_pow"], loaded["unsteady_friction_powf"]);
    }

    #[test]
    fn requirement_refuses_rust_and_accepts_intel() {
        assert!(missing_intel_libm(&intel(), None).is_empty());
        assert!(missing_intel_libm(&intel(), Some(&intel())).is_empty());
        assert_eq!(
            missing_intel_libm(&PowfSource::Rust, None),
            ["unsteady_friction_powf"]
        );
        assert_eq!(
            missing_intel_libm(&intel(), Some(&PowfSource::Rust)),
            ["two_d_pow"]
        );
        assert_eq!(
            missing_intel_libm(&PowfSource::Rust, Some(&PowfSource::Rust)),
            ["unsteady_friction_powf", "two_d_pow"]
        );
        let detail = intel_libm_detail(&["two_d_pow"]);
        assert!(
            detail.starts_with("--require-intel-libm: two_d_pow"),
            "{detail}"
        );
        assert!(detail.contains("FAST_UNSTEADY_INTEL_LIBM"), "{detail}");
    }

    #[test]
    fn rust_2d_pow_warns_on_windows_only() {
        let warning = rust_2d_pow_warning(true, Some(&PowfSource::Rust)).expect("warning");
        assert!(!warning.contains('\n'), "one line: {warning}");
        assert!(warning.contains("FAST_UNSTEADY_INTEL_LIBM"), "{warning}");
        assert_eq!(rust_2d_pow_warning(false, Some(&PowfSource::Rust)), None);
        assert_eq!(rust_2d_pow_warning(true, Some(&intel())), None);
        assert_eq!(rust_2d_pow_warning(true, None), None);
    }

    #[test]
    fn omitted_outputs_record_sits_beside_the_results_file() {
        let path = omitted_outputs_path(Path::new("runs/out/Proj.p03.hdf"));
        assert_eq!(
            path,
            Path::new("runs/out").join("Proj.p03.hdf.omitted_outputs.json")
        );
        assert_eq!(
            omitted_outputs_path(Path::new("candidate.hdf")),
            Path::new("candidate.hdf.omitted_outputs.json")
        );
    }

    #[test]
    fn completion_code_is_zero_without_omissions_and_four_with_them() {
        let none = OmittedOutputs::empty();
        assert!(completion_code(&none) == ExitCode::SUCCESS);
        let some = omitted_outputs::detect_from_text(
            Some((
                "P.b01",
                "  Write Restart File    =        F       T\n  Write DSS File        =        F\n",
            )),
            None,
        );
        assert!(!some.is_empty());
        assert!(completion_code(&some) == ExitCode::from(4));
        // Refusal (3) and the warning code are different codes.
        assert!(ExitCode::from(3) != ExitCode::from(omitted_outputs::WARNING_EXIT_CODE));
    }

    /// A plan whose restart the writer wrote reports no `restart_write` omission and exits 0; a
    /// plan whose restart the writer refused, skipped or withheld still reports it and exits 4.
    #[test]
    fn a_written_restart_is_not_an_omission_and_an_unwritten_one_still_is() {
        let timed = "  Write Restart File    =        T       F\n  Time to write IC      =      21.       0\n  Write DSS File        =        F\n";
        let record = || omitted_outputs::detect_from_text(Some(("P.b01", timed)), None);
        assert!(completion_code(&record()) == ExitCode::from(4));

        // The writer wrote the timed file.
        let mut written = record();
        drop_written_restarts(
            &mut written,
            RestartWritten {
                at_time: true,
                at_end: false,
            },
        );
        assert!(written.is_empty(), "{written:?}");
        assert!(completion_code(&written) == ExitCode::SUCCESS);
        assert!(written.warning_lines().is_empty());

        // Refused, skipped (placeholder, another route) or withheld at run time: nothing written.
        let mut refused = record();
        drop_written_restarts(&mut refused, RestartWritten::default());
        assert_eq!(refused, record());
        assert!(completion_code(&refused) == ExitCode::from(4));
        assert_eq!(refused.warning_lines().len(), 1);
        assert!(refused.warning_lines()[0].contains("restart_write/restart_file_at_time"));

        // An end file does not satisfy a timed request.
        let mut wrong = record();
        drop_written_restarts(
            &mut wrong,
            RestartWritten {
                at_time: false,
                at_end: true,
            },
        );
        assert!(completion_code(&wrong) == ExitCode::from(4));
    }

    #[test]
    fn solve_receipt_records_the_lateral_weir_switches() {
        let switches = LateralWeirSwitches {
            headwater_crest_points: true,
            text_stations: false,
        };
        let mut receipt = json!({"verdict": "written"});
        record_lateral_weir_switches(&mut receipt, switches);
        assert_eq!(receipt["lateral_headwater_crest_points"], json!(true));
        assert_eq!(receipt["lateral_text_stations"], json!(false));
    }

    #[test]
    fn solve_receipt_records_the_low_tailwater_lookup() {
        for on in [false, true] {
            let mut receipt = json!({"verdict": "written"});
            record_low_tailwater(&mut receipt, on);
            assert_eq!(receipt["low_tailwater_lookup"], json!(on));
            assert_eq!(receipt["verdict"], "written");
        }
    }

    #[test]
    fn solve_receipt_records_the_pool_balance_form() {
        for on in [false, true] {
            let mut receipt = json!({"verdict": "written"});
            record_pool_balance(&mut receipt, on);
            assert_eq!(receipt["per_segment_pool_balance"], json!(on));
            assert_eq!(receipt["verdict"], "written");
        }
    }

    #[test]
    fn solve_receipt_records_each_2d_rule_switch() {
        for on in [false, true] {
            let mut receipt = json!({"verdict": "written"});
            let switches = RuleSwitches {
                face_split_intel_powf: on,
                warmup_weight_intel_powf: !on,
                cap_warmup_step: on,
                zero_initial_weir_flow: !on,
                same_mesh_culvert: on,
                same_mesh_weir_equation: !on,
                same_mesh_user_gate: on,
            };
            record_rule_switches(&mut receipt, switches);
            assert_eq!(receipt["face_split_intel_powf"], json!(on));
            assert_eq!(receipt["warmup_weight_intel_powf"], json!(!on));
            assert_eq!(receipt["cap_warmup_step"], json!(true));
            assert_eq!(receipt["cap_warmup_step_requested"], json!(on));
            assert_eq!(receipt["zero_initial_weir_flow"], json!(!on));
            assert_eq!(receipt["same_mesh_culvert"], json!(on));
            assert_eq!(receipt["same_mesh_weir_equation"], json!(!on));
            assert_eq!(receipt["same_mesh_user_gate"], json!(on));
            assert_eq!(receipt["verdict"], "written");
        }
    }

    #[test]
    fn solve_receipt_records_each_direct_rule_switch() {
        let mut receipt = json!({"verdict": "written"});
        record_direct_rule_switches(
            &mut receipt,
            &[("first_rule", true), ("second_rule", false)],
        );
        assert_eq!(receipt["first_rule"], json!(true));
        assert_eq!(receipt["second_rule"], json!(false));
        assert_eq!(receipt["verdict"], "written");
    }

    #[test]
    fn require_flag_parses() {
        let args = parse(&["x.hdf".into(), "--require-intel-libm".into()]).unwrap();
        assert!(args.require_intel_libm);
        assert!(!parse(&["x.hdf".into()]).unwrap().require_intel_libm);
    }

    const FV: Route = Route::Fv1d { crossings: false };
    const FV_CROSSINGS: Route = Route::Fv1d { crossings: true };

    fn two_d() -> [Route; 5] {
        [
            Route::TwoD(Engine2d::DiffusionWave),
            Route::TwoD(Engine2d::SweElm),
            Route::TwoD(Engine2d::SweLia),
            Route::TwoD(Engine2d::CoupledDiffusionWave),
            Route::TwoD(Engine2d::DirectCoupledDiffusionWave),
        ]
    }

    /// The exit code for `command` on `route` with `flags`, as the command line parses them.
    fn route_code(command: &str, route: Route, flags: &[&str]) -> Option<ExitCode> {
        let mut line = vec!["plan.p01.tmp.hdf".to_owned()];
        line.extend(flags.iter().map(|flag| (*flag).to_owned()));
        let args = parse(&line).expect("a valid command line");
        refuse_for_route(command, route, &args)
    }

    #[test]
    fn placeholder_on_a_route_other_than_fd_1d_exits_2() {
        for route in [FV, FV_CROSSINGS].into_iter().chain(two_d()) {
            let code = route_code("solve", route, &["--placeholder"]);
            assert!(code == Some(ExitCode::from(2)), "{}", route.name());
        }
        let on_fd = route_code("solve", Route::Fd1d, &["--placeholder"]);
        assert!(on_fd.is_none());
    }

    #[test]
    fn ic_oracle_on_a_route_other_than_fd_1d_exits_2() {
        let flags = ["--ic-oracle", "native.p01.hdf"];
        for route in [FV, FV_CROSSINGS].into_iter().chain(two_d()) {
            let code = route_code("solve", route, &flags);
            assert!(code == Some(ExitCode::from(2)), "{}", route.name());
        }
        let on_fd = route_code("solve", Route::Fd1d, &flags);
        assert!(on_fd.is_none());
    }

    #[test]
    fn time_on_a_2d_plan_exits_2() {
        for route in two_d() {
            let code = route_code("time", route, &[]);
            assert!(code == Some(ExitCode::from(2)), "{}", route.name());
        }
        for route in [Route::Fd1d, FV, FV_CROSSINGS] {
            let code = route_code("time", route, &[]);
            assert!(code.is_none(), "{}", route.name());
        }
    }

    #[test]
    fn time_with_an_ic_oracle_on_an_fv_plan_exits_2() {
        let flags = ["--ic-oracle", "native.p01.hdf"];
        for route in [FV, FV_CROSSINGS] {
            let code = route_code("time", route, &flags);
            assert!(code == Some(ExitCode::from(2)), "{}", route.name());
        }
        let on_fd = route_code("time", Route::Fd1d, &flags);
        assert!(on_fd.is_none());
    }

    fn argv(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|s| (*s).to_owned()).collect()
    }

    /// `amg` and `gpu-amg` are solver choices of `--solver` only; the deprecated aliases keep
    /// accepting mkl and faer and say where the new names go.
    #[test]
    fn the_amg_solvers_are_accepted_by_solver_only() {
        for name in ["amg", "gpu-amg"] {
            let a = parse(&argv(&["x.hdf", "--solver", name])).unwrap();
            assert_eq!(a.backend.as_deref(), Some(name));
            assert!(a.vram_flag.is_none());
            for alias in ["--backend", "--fv-backend"] {
                let e = parse(&argv(&["x.hdf", alias, name]))
                    .err()
                    .unwrap_or_else(|| panic!("{alias} {name} must be refused"));
                assert!(e.contains(&format!("use --solver {name}")), "{e}");
            }
        }
        for alias in ["--backend", "--fv-backend"] {
            for name in ["mkl", "faer"] {
                assert!(parse(&argv(&["x.hdf", alias, name])).is_ok());
            }
        }
        assert!(parse(&argv(&["x.hdf", "--solver", "pardiso"])).is_err());
        assert!(parse(&argv(&["x.hdf", "--solver"])).is_err());
    }

    /// A `--solver` value that names an AMG solver and the VRAM-resident path is recorded for the
    /// typed refusal in `run`, in an AMG family. A value naming only that path is an unsupported
    /// solver, as it was before the AMG solvers existed.
    #[test]
    fn a_solver_value_naming_an_amg_solver_and_the_vram_path_is_recorded() {
        for (value, family) in [
            ("gpu-amg-vram", solver_env::Family::GpuAmg),
            ("GPU-AMG-Resident", solver_env::Family::GpuAmg),
            ("amg-vram", solver_env::Family::CpuAmg),
        ] {
            let a = parse(&argv(&["x.hdf", "--solver", value])).unwrap();
            assert_eq!(a.vram_flag.as_deref(), Some(value));
            assert!(a.backend.is_none(), "{value}");
            assert_eq!(a.solver_family(), family, "{value}");
            let refusal = solver_env::check(a.solver_family(), a.vram_flag.as_deref(), &|_| None)
                .err()
                .expect("refused");
            assert_eq!(refusal.key, solver_env::VRAM_RESIDENT_UNAVAILABLE);
        }
        for value in ["vram", "gpu-vram-resident", "Resident"] {
            let e = parse(&argv(&["x.hdf", "--solver", value]))
                .err()
                .unwrap_or_else(|| panic!("{value} must be an unsupported solver"));
            assert!(e.contains("unsupported solver"), "{e}");
        }
        for alias in ["--backend", "--fv-backend"] {
            assert!(parse(&argv(&["x.hdf", alias, "gpu-amg-vram"])).is_err());
        }
    }

    /// With its opt-in, in either flag order, the exact `gpu-amg-vram` value becomes the
    /// backend in its own family; without the opt-in it stays the recorded refusal above,
    /// and no other vram-naming value is promoted.
    #[test]
    fn gpu_amg_vram_with_its_opt_in_becomes_the_backend() {
        let key = fast_unsteady_2d::route::UNQUALIFIED_GPU_DW_VRAM;
        for parts in [
            &[
                "x.hdf",
                "--solver",
                "gpu-amg-vram",
                "--allow-unqualified-feature",
                key,
            ][..],
            &[
                "x.hdf",
                "--allow-unqualified-feature",
                key,
                "--solver",
                "gpu-amg-vram",
            ][..],
        ] {
            let a = parse(&argv(parts)).unwrap();
            assert_eq!(a.backend.as_deref(), Some("gpu-amg-vram"), "{parts:?}");
            assert!(a.vram_flag.is_none(), "{parts:?}");
            assert_eq!(a.solver_family(), solver_env::Family::GpuAmgVram);
            assert_eq!(
                a.dispatch_options().solver,
                dispatch::SolverChoice::GpuAmgVram
            );
            assert!(
                solver_env::check(a.solver_family(), a.vram_flag.as_deref(), &|_| None).is_ok(),
                "{parts:?}"
            );
        }
        let a = parse(&argv(&[
            "x.hdf",
            "--solver",
            "amg-vram",
            "--allow-unqualified-feature",
            key,
        ]))
        .unwrap();
        assert_eq!(a.vram_flag.as_deref(), Some("amg-vram"));
        assert!(a.backend.is_none());
    }

    /// The default path is main's, environment included: with no `--solver` (or with mkl or
    /// faer), a set `FAST_UNSTEADY_GPU_DW_VRAM` is not a refusal and nothing is read from the
    /// environment by the solver settings.
    #[test]
    fn the_default_solver_with_the_vram_variable_set_is_not_refused() {
        for parts in [
            &["x.hdf"][..],
            &["x.hdf", "--solver", "mkl"][..],
            &["x.hdf", "--solver", "faer"][..],
        ] {
            let a = parse(&argv(parts)).unwrap();
            assert_eq!(a.solver_family(), solver_env::Family::Direct, "{parts:?}");
            let vram_set = |name: &str| -> Option<String> {
                (name == solver_env::VRAM_RESIDENT_ENV).then(|| "1".to_owned())
            };
            assert!(
                solver_env::check(a.solver_family(), a.vram_flag.as_deref(), &vram_set).is_ok(),
                "{parts:?}"
            );
        }
        let a = parse(&argv(&["x.hdf", "--solver", "gpu-amg"])).unwrap();
        let vram_set = |name: &str| -> Option<String> {
            (name == solver_env::VRAM_RESIDENT_ENV).then(|| "1".to_owned())
        };
        let refusal = solver_env::check(a.solver_family(), a.vram_flag.as_deref(), &vram_set)
            .err()
            .expect("an AMG run with the variable set is refused");
        assert_eq!(refusal.key, solver_env::VRAM_RESIDENT_UNAVAILABLE);
    }

    #[test]
    fn two_solver_flags_are_refused_in_either_order() {
        for pair in [
            ["--solver", "mkl", "--solver", "amg"],
            ["--solver", "amg", "--backend", "mkl"],
            ["--solver", "gpu-amg", "--solver", "gpu-amg-vram"],
            ["--solver", "gpu-amg-vram", "--solver", "gpu-amg"],
        ] {
            let mut parts = vec!["x.hdf"];
            parts.extend(pair);
            assert!(parse(&argv(&parts)).is_err(), "{pair:?}");
        }
    }

    #[test]
    fn the_solver_family_follows_the_flag() {
        let family = |parts: &[&str]| parse(&argv(parts)).unwrap().solver_family();
        assert_eq!(family(&["x.hdf"]), solver_env::Family::Direct);
        assert_eq!(
            family(&["x.hdf", "--solver", "mkl"]),
            solver_env::Family::Direct
        );
        assert_eq!(
            family(&["x.hdf", "--solver", "faer"]),
            solver_env::Family::Direct
        );
        assert_eq!(
            family(&["x.hdf", "--solver", "amg"]),
            solver_env::Family::CpuAmg
        );
        assert_eq!(
            family(&["x.hdf", "--solver", "gpu-amg"]),
            solver_env::Family::GpuAmg
        );
    }

    #[test]
    fn expected_total_hours_uses_courant_cap_for_courant_and_step_alignment_for_fixed() {
        let plan = fast_unsteady_bundle::PlanInfo {
            plan_name: "Channel".into(),
            plan_short_id: "CHANNEL".into(),
            plan_title: "Channel".into(),
            project_title: "Channel".into(),
            project_filename: "Channel.prj".into(),
            geometry_filename: "Channel.g01".into(),
            flow_filename: "Channel.u01".into(),
            simulation_start: "01Jan2020 00:00:00".into(),
            simulation_end: "01Jan2020 02:00:00".into(),
            computation_interval: "30SEC".into(),
            output_interval: "10MIN".into(),
        };
        assert_eq!(expected_total_hours(&plan, None, false), Some(2.0));
        assert_eq!(expected_total_hours(&plan, None, true), Some(2.0));
        // 0.01 h = 36 s: fixed-step (30 s base) aligns up to 60 s; Courant caps to 36 s.
        let fixed = expected_total_hours(&plan, Some(0.01), false).unwrap();
        let courant = expected_total_hours(&plan, Some(0.01), true).unwrap();
        assert!((fixed - 60.0 / 3600.0).abs() < 1e-12, "fixed={fixed}");
        assert!((courant - 36.0 / 3600.0).abs() < 1e-12, "courant={courant}");
    }

    #[test]
    fn stop_after_hours_flag_parses_positive_finite_and_rejects_invalid_values() {
        assert_eq!(parse(&argv(&["x.hdf"])).unwrap().stop_after_hours, None);
        assert_eq!(
            parse(&argv(&["x.hdf", "--stop-after-hours", "0.5"]))
                .unwrap()
                .stop_after_hours,
            Some(0.5)
        );
        assert_eq!(
            parse(&argv(&["x.hdf", "--stop-after-hours", "2"]))
                .unwrap()
                .stop_after_hours,
            Some(2.0)
        );
        for bad in ["0", "-1", "-0.001", "NaN", "inf", "-inf", "abc", ""] {
            assert!(
                parse(&argv(&["x.hdf", "--stop-after-hours", bad])).is_err(),
                "expected rejection for {bad:?}"
            );
        }
        assert!(parse(&argv(&["x.hdf", "--stop-after-hours"])).is_err());
        assert!(
            parse(&argv(&[
                "x.hdf",
                "--stop-after-hours",
                "1",
                "--stop-after-hours",
                "2"
            ]))
            .is_err()
        );
    }

    #[test]
    fn thread_and_device_helpers_match_cpu_vs_resident_gpu_semantics() {
        assert_eq!(gpu_device_metrics(Backend::Faer), (None, None));
        assert_eq!(gpu_device_metrics(Backend::Mkl), (None, None));
        assert_eq!(gpu_device_metrics(Backend::Amg), (None, None));
        assert_eq!(gpu_device_metrics(Backend::GpuAmg), (None, None));
        assert_eq!(actual_1d_threads(Route::Fd1d, "native-skyline", 10), 1);
        assert_eq!(actual_1d_threads(Route::Fd1d, "faer", 10), 1);
        assert_eq!(
            actual_1d_threads(Route::Fv1d { crossings: false }, "faer", 10),
            1
        );
        assert!(
            actual_2d_threads(Engine2d::DiffusionWave, Backend::Faer, Some(100), 1)
                .is_some_and(|n| n >= 1)
        );
        assert_eq!(
            actual_2d_threads(Engine2d::CoupledDiffusionWave, Backend::Faer, Some(4000), 1),
            Some(1)
        );
        assert_eq!(
            actual_2d_threads(Engine2d::DiffusionWave, Backend::GpuAmgVram, Some(100), 1),
            None
        );
    }

    #[test]
    fn classify_gpu_execution_distinguishes_cpu_delegated_hybrid_and_gpu() {
        for backend in [Backend::Mkl, Backend::Faer, Backend::Amg] {
            assert_eq!(
                classify_gpu_execution(backend, 0, 0, 0, 4096),
                DeviceExecution::cpu(),
                "{backend:?}"
            );
        }
        assert_eq!(
            classify_gpu_execution(Backend::GpuAmgVram, 0, 0, 0, 4096),
            DeviceExecution::gpu()
        );

        // Hybrid GPU ran all solves on GPU.
        let all_gpu = classify_gpu_execution(Backend::GpuAmg, 120, 0, 0, 4096);
        assert_eq!(all_gpu.execution_backend, "hybrid");
        assert!(all_gpu.device_note.is_none());
        assert!(all_gpu.gpu_delegation.is_none());

        // Hybrid GPU ran some solves on GPU and delegated smaller subgrids to CPU.
        let mixed = classify_gpu_execution(Backend::GpuAmg, 100, 15, 1024, 4096);
        assert_eq!(mixed.execution_backend, "hybrid");
        let note = mixed.device_note.as_deref().expect("mixed note");
        assert!(
            note.contains("100")
                && note.contains("15")
                && note.contains("1024")
                && note.contains("4096"),
            "{note}"
        );
        assert_eq!(
            mixed.gpu_delegation,
            Some(GpuDelegation {
                reason: "partial_below_min_n",
                gpu_solves: 100,
                cpu_delegated_solves: 15,
                min_n: 4096,
                max_delegated_n: Some(1024),
            })
        );

        // Hybrid GPU delegated 100% of solves to CPU because every system was below min_n.
        let delegated = classify_gpu_execution(Backend::GpuAmg, 0, 240, 4026, 4096);
        assert_eq!(delegated.execution_backend, "cpu_delegated");
        let note = delegated.device_note.as_deref().expect("delegated note");
        assert!(
            note.contains("CPU AMG")
                && note.contains("240")
                && note.contains("4026")
                && note.contains("min_n=4096"),
            "{note}"
        );
        assert_eq!(
            delegated.gpu_delegation,
            Some(GpuDelegation {
                reason: "below_min_n",
                gpu_solves: 0,
                cpu_delegated_solves: 240,
                min_n: 4096,
                max_delegated_n: Some(4026),
            })
        );

        // Hybrid GPU with zero linear solves at all (e.g. completely dry plan).
        let empty = classify_gpu_execution(Backend::GpuAmg, 0, 0, 0, 4096);
        assert_eq!(empty.execution_backend, "cpu_delegated");
        assert!(empty.device_note.as_deref().unwrap().contains("min_n=4096"));
        assert_eq!(
            empty.gpu_delegation,
            Some(GpuDelegation {
                reason: "no_linear_solves",
                gpu_solves: 0,
                cpu_delegated_solves: 0,
                min_n: 4096,
                max_delegated_n: None,
            })
        );
    }

    /// With no `--solver` a run takes the direct solver the build defaults to (faer on the standalone
    /// diffusion wave, oneMKL elsewhere, or the one that is built), never AMG and never GPU. The parsed arguments name no
    /// backend, the settings family is the direct one, and the dispatcher sees the default choice,
    /// which names no backend. Only a `--solver` value naming `amg` or `gpu-amg` changes that.
    #[test]
    fn no_solver_flag_keeps_the_direct_default_and_never_an_amg_solver() {
        let a = parse(&argv(&["x.hdf"])).unwrap();
        assert!(a.backend.is_none());
        assert_eq!(a.solver_family(), solver_env::Family::Direct);
        assert_eq!(a.dispatch_options().solver, dispatch::SolverChoice::Default);
        assert_eq!(dispatch::SolverChoice::Default.backend(), None);
        for name in ["amg", "gpu-amg"] {
            let named = parse(&argv(&["x.hdf", "--solver", name])).unwrap();
            assert_ne!(
                named.dispatch_options().solver,
                dispatch::SolverChoice::Default
            );
        }
    }

    /// A setting refusal is exit 3 for every command that reads the settings.
    #[test]
    fn a_setting_refusal_exits_3() {
        let refusal = solver_env::SettingRefusal {
            key: solver_env::SETTING_INVALID,
            detail: "FAST_UNSTEADY_AMG_TOL=\"x\" cannot be used".into(),
        };
        for cmd in ["solve", "capabilities", "time"] {
            assert!(setting_refused(cmd, &refusal) == ExitCode::from(3), "{cmd}");
        }
    }

    #[test]
    fn the_amg_report_is_present_for_the_amg_solvers_only() {
        assert!(amg_report(Backend::Mkl).is_null());
        assert!(amg_report(Backend::Faer).is_null());
        let report = amg_report(Backend::Amg);
        assert!(report["tolerance"].as_f64().is_some_and(|t| t > 0.0));
        assert!(report["max_iters"].as_u64().is_some_and(|n| n >= 1));
        assert!(report["threads"].is_u64());
        assert_eq!(report["role"], "the solver that ran");
        assert_eq!(solver_ran(Backend::Amg), "amg");
        assert_eq!(solver_ran(Backend::Mkl), "mkl");
        assert_eq!(solver_ran(Backend::Faer), "faer");
    }

    #[cfg(not(feature = "gpu-amg"))]
    #[test]
    fn there_is_no_gpu_report_without_the_feature() {
        assert!(gpu_amg_report(Backend::GpuAmg).is_null());
    }

    #[cfg(feature = "gpu-amg")]
    mod gpu {
        use super::*;
        use fast_unsteady_gpu_dw_cuda::GpuAmgStats;

        /// The report carries the acceptance rule the plugin applies, so a reader sees the
        /// tolerance a solve was accepted at and not only the one that was asked for.
        #[test]
        fn the_report_states_the_acceptance_factor_and_the_absent_vram_path() {
            let r = gpu_amg_report(Backend::GpuAmg);
            assert_eq!(r["acceptance_factor_squared"], 1.05);
            let ratio = r["effective_relative_tolerance"].as_f64().unwrap()
                / r["tolerance"].as_f64().unwrap();
            assert!((ratio - 1.05f64.sqrt()).abs() < 1e-12, "{ratio}");
            assert_eq!(r["vram_resident_path"], "absent");
            assert_eq!(r["gpu_solves"], 0);
            assert_eq!(r["execution_backend"], "cpu_delegated");
            assert!(
                matches!(
                    r["delegated_to_cpu_reason"].as_str(),
                    Some("no_linear_solves" | "below_min_n")
                ),
                "{r}"
            );
            assert!(
                r["device_note"]
                    .as_str()
                    .is_some_and(|n| n.contains("min_n="))
            );
            assert!(
                r["plugin"].is_null(),
                "no plugin is named before one is loaded"
            );
            assert!(gpu_amg_report(Backend::Amg).is_null());
            assert!(gpu_amg_report(Backend::Mkl).is_null());
        }

        /// No GPU solve in this process: the run is a CPU AMG result and is named as one.
        #[test]
        fn a_gpu_amg_request_with_no_gpu_solve_is_reported_as_amg() {
            assert_eq!(fast_unsteady_gpu_dw_cuda::stats().solves, 0);
            assert_eq!(solver_ran(Backend::GpuAmg), "amg");
            assert_eq!(Backend::GpuAmg.name(), "gpu-amg");
        }

        #[test]
        fn the_note_names_a_run_that_was_not_all_gpu() {
            let none = GpuAmgStats {
                cpu_delegated_solves: 12,
                ..Default::default()
            };
            let note = gpu_amg_notice(&none, 4096).expect("a note");
            assert!(note.contains("no GPU solve"), "{note}");
            assert!(note.contains("12") && note.contains("4096"), "{note}");
            assert!(note.contains("CPU AMG result"), "{note}");
            let some = GpuAmgStats {
                solves: 5,
                cpu_delegated_solves: 3,
                ..Default::default()
            };
            let note = gpu_amg_notice(&some, 4096).expect("a note");
            assert!(
                note.contains("5 GPU solves") && note.contains("3 solves"),
                "{note}"
            );
            let all = GpuAmgStats {
                solves: 5,
                ..Default::default()
            };
            assert!(gpu_amg_notice(&all, 4096).is_none());
        }

        #[test]
        fn the_cycle_names_cover_every_mode() {
            use fast_unsteady_gpu_dw_cuda::loader::{
                CYCLE_ADAPTIVE, CYCLE_KTOP2_FCG1, CYCLE_V_PCG,
            };
            assert_eq!(cycle_name(CYCLE_ADAPTIVE), "adaptive");
            assert_eq!(cycle_name(CYCLE_V_PCG), "v-pcg");
            assert_eq!(cycle_name(CYCLE_KTOP2_FCG1), "k-top2-fcg4");
            assert_eq!(cycle_name(99), "unknown");
        }
    }
}
