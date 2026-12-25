//! `fast-unsteady`: command-line driver.
//!
//! Exit codes: 0 success; 1 I/O or runtime error; 2 invalid input (a command-line usage error,
//! a value an environment switch does not accept, or an invalid or incomplete bundle); 3 refused
//! (an unsupported plan feature; nothing was written); 4 completed with omitted outputs (the plan
//! requests outputs the engine does not produce; see `fast_unsteady_bundle::omitted_outputs`).

// The engine-report `json!` object is large enough to need a higher recursion limit.
#![recursion_limit = "256"]

mod accuracy_tier;
mod dag;
mod dispatch;
mod ensemble;
mod opt_in_hints;
mod solver_env;

use dispatch::Route;
use fast_unsteady_2d::RuleSwitches;
use fast_unsteady_2d::dw::DwOptIns;
use fast_unsteady_2d::route::admission::{Gate, GateSet};
use fast_unsteady_2d::route::{Backend, Engine as Engine2d};
use fast_unsteady_bundle::capability::{
    self, Admissions, CENTERLINE_GATE_KEY, CapabilityReport, Forms, GATE_AND_CULVERT_KEY,
    POOL_NETWORK_KEY, REACH_PUMP_KEY,
};
use fast_unsteady_bundle::omitted_outputs::{self, OmittedOutputs, RestartWritten};
use fast_unsteady_bundle::{Bundle, BundleError};
use fast_unsteady_fd1d::{LateralWeirSwitches, engine::Engine, libm, model::Model, report};
use fast_unsteady_fv1d::plan::PlanResult;
use fast_unsteady_results::{PLACEHOLDER_SOLUTION, PRODUCER, computed_1d, placeholder_1d};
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
            "rule_set": "HEC-RAS 7.0",
            "form": a.form,
            "evidence": a.evidence,
        })
    })
}

const USAGE: &str = "\
ras-commander-fast-unsteady (1D finite difference, 1D finite volume, 2D diffusion wave and
SWE-ELM, and 1D finite difference coupled to 2D diffusion wave)

USAGE:
  fast-unsteady inspect <PLAN_HDF> [--x XNN]
      Open the pre-solve bundle (<project>.p##.tmp.hdf, or a completed <project>.p##.hdf),
      validate it, identify the .b## and .x## sidecars and print a JSON report.
  fast-unsteady capabilities <PLAN_HDF> [--x XNN] [--allow-unqualified-ruleset] [--solver mkl|faer|amg|gpu-amg|gpu-amg-vram]
        [--allow-unqualified-feature KEY]... [--no-opt-in-hints]
      Classify every plan feature as supported or refused (JSON). Exit 3 when refused. Exit 4
      when the plan is supported but requests outputs the engine does not produce (a restart or
      initial-conditions file, a DSS output file, Write Detailed, Computation Level Output,
      additional HDF output variables, the unsteady encroachment analysis); the report's
      omitted_outputs record lists them (docs/omitted-outputs.md).
      --solver names the FV 1D backend a later solve will use, so a plan that backend rejects
      (a stage hydrograph on faer) is refused here as it is by solve.
      The report names the HEC-RAS rule set (ruleset): 7.0 for HEC-RAS 7.0.x bundles, 6.6
      for HEC-RAS 6.6 bundles. The 6.6 rule set covers 2D-only plans and is not yet
      qualified: it is refused unless --allow-unqualified-ruleset is given, and solve then
      records HEC-RAS 6.6 (unqualified) in the report and in Results/Unsteady.
      Gridded rainfall and Courant stepping are supported by default on HEC-RAS 7.0 2D-only
      diffusion-wave plans with one 2D area, no storage areas and no structures other than
      connections inside the area with one prescribed sluice gate group and overflow through
      the mesh. Such a gated connection runs by default without rain or Courant stepping too.
      --allow-unqualified-feature KEY admits one unqualified 2D-only feature for a
      qualification run: event.2d_rainfall, plan.2d_adaptive_time_step,
      geometry.same_mesh_experimental (same-mesh SA/2D routing outside the default form) or
      plan.breach.
      On a finite-difference 1D plan, plan.breach admits breaches of inline structures (piping or
      overtopping) and of lateral weirs into a storage area (overtopping), and
      structure.inline_gate_centerline admits inline gates with opening-centerline head.
      plan.weir_submergence_decay_exponent admits a non-default 1D-2D weir submergence decay
      exponent on a 2D-only diffusion-wave plan whose SA/2D connections all route overflow
      through mesh faces (Use 2D for Overflow) or join a storage area to a 2D area by the
      level-pool coupling; crest and breach submergence factors are raised to the exponent.
      With geometry.same_mesh_experimental, the Geometry/Connections names and polylines of the
      admitted connections are accepted, and an area precipitation record may run beside them.
      geometry.same_mesh_crest_above_last_knot also reads a stepped same-mesh crest face above
      its last table knot (area grows by the face width, wetted perimeter held) instead of
      stopping the run there; it is unqualified.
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
      drag on the bridge faces) inside one fixed-step 2D-only diffusion-wave or SWE-ELM area,
      marked unqualified (docs/2d-bridges.md).
      --allow-unqualified-feature geometry.2d_ic_points raises cells to initial-condition point
      levels on 2D-only diffusion wave and refuses a level below the area's starting level.
      Opt-in hints: when the plan is refused, capabilities assesses it again with the opt-in
      keys not already given and names, for each refusal one of them admits, the key that does
      (the refused feature's opt_in_keys and the report's opt_in block: keys, flags, the verdict
      with them and the refusals no key admits), with one stderr hint line each. The verdict and
      exit code stay those of the flags given; the keys run unqualified. --no-opt-in-hints skips
      the extra assessments.
  fast-unsteady solve <PLAN_HDF> --out <RESULT_HDF> [--ic-oracle <NATIVE_HDF>] [--solver mkl|faer|amg|gpu-amg|gpu-amg-vram] [--threads N] [--x XNN]
        [--rust-mode strict] [--spd-cache-mb N] [--allow-unqualified-ruleset] [--require-intel-libm]
        [--allow-unqualified-feature event.2d_rainfall|plan.2d_adaptive_time_step|plan.2d_adaptive_time_step.short_step|geometry.same_mesh_experimental|geometry.2d_bridges|plan.breach|geometry.pool_network|geometry.lateral_gate_and_culvert|geometry.reach_pump|structure.inline_gate_centerline|native_iteration_cap|dw.native_partial_structure_seeds|structure.bridge_curve_memory|ic.2d_startup_mode|plan.weir_submergence_decay_exponent|bc.2d_precipitation_hydrograph|geometry.same_mesh_crest_above_last_knot|solver.gpu_dw_vram|solver.multirate_screening]...
        [--screening-ratio M] [--screening-macro-dt SECONDS]
        [--correct-face-courant-record] [--correct-bc-withdrawal-volume] [--experimental-first-row-rule]
      Refuse unsupported features before writing anything; otherwise run the engine the
      plan content selects (FD 1D, FV 1D, 2D DW, 2D SWE-ELM, or FD 1D + 2D DW) and write a
      native-layout Results tree. --solver picks the sparse linear solver for FV 1D, 2D, and
      FD 1D plans that select the PARDISO solver: mkl (the default; oneMKL PARDISO, the L1
      proof solver) or faer (opt-in; not bitwise on SWE-ELM and some FV plans, see the
      README). A build without linked oneMKL falls back to faer and says so. --backend and
      --fv-backend are deprecated aliases of --solver. engine_report.solver records the
      solver that ran and engine_report.solver_choice why. engine_report.accuracy_tier is
      the tier the qualification table records for this route, solver and platform (L1, L2,
      or unqualified; unqualified also when an unqualified feature was used), with
      engine_report.accuracy_tier_evidence citing the evidence by SHA-256. --rust-mode strict
      is the default (turbo is not in this build).
      --solver amg and --solver gpu-amg are opt-in and experimental: 2D diffusion wave and
      coupled diffusion wave only, accuracy L2 at most, never the default. Every other route,
      SWE-ELM and 1D included, is refused (solver.amg_route_unqualified; exit 3, nothing
      written). amg is the CPU algebraic multigrid solver. gpu-amg is a CUDA hybrid: systems of
      at least min_n unknowns (default 4096) are solved on the GPU by a plugin loaded at run
      time (libfast_unsteady_gpu_agmg; FAST_UNSTEADY_GPU_AMG_LIB names it), smaller systems by
      the CPU AMG solver. A GPU failure, a solve that misses the tolerance included, ends the
      run; nothing falls back. gpu-amg needs a build with the gpu-amg feature and is otherwise
      refused (route.backend_unavailable). Settings come from FAST_UNSTEADY_AMG_{TOL,MAX_ITERS,
      THREADS,PAR_MIN_N,SMOOTHER,V_FP32,CHEB_DEGREE,CHEB_RATIO} and FAST_UNSTEADY_GPU_AMG_{TOL,MAX_ITERS,
      MIN_N,DEVICE,CYCLE,FP64,V_FP32,PRECISION,FREEZE_STEPS,MAX_VRAM_MB,HOST_THREADS} plus FAST_UNSTEADY_GPU_POD_K
      and FAST_UNSTEADY_GPU_VRAM_ACTIVE; a value that cannot be used is refused (solver.setting_invalid) and never
      replaced by a default. The GPU solver accepts a solve when its squared residual is within
      1.05 times the squared tolerance, a residual up to 1.0247 times the tolerance. The
      VRAM-resident diffusion-wave path is experimental and unqualified: it runs only as
      --solver gpu-amg-vram together with --allow-unqualified-feature solver.gpu_dw_vram, on a
      standalone fixed-step or Courant-stepping 7.0 diffusion-wave plan, and is otherwise refused
      (solver.vram_resident_unavailable): with --solver amg or gpu-amg,
      FAST_UNSTEADY_GPU_DW_VRAM set to anything but 0, false or off stays such a refusal, and
      the variable alone never selects it (0, false or off disables even the explicit solver).
      The VRAM-resident SWE-ELM / SWE-LIA engine is experimental too: --solver gpu-amg-vram
      together with --allow-unqualified-feature solver.gpu_swe (or FAST_UNSTEADY_GPU_SWE=1) steps a
      standalone single-area SWE plan on the device; a plan with Coriolis, wind, a structure
      connection, a breach, reference lines, calibration regions or additional face outputs is
      refused, and neither opt-in admits the other engine's VRAM path.
      Without an AMG solver none of these variables is read. engine_report.solver names the
      solver that ran (gpu-amg with no GPU solve reports amg), solver_requested the one asked
      for, and the amg and gpu_amg blocks the settings in force and the solve counts.
      Benchmark switches, off by default, 2D diffusion wave only: FAST_UNSTEADY_STOP_AFTER_HOURS
      ends the simulation after that many hours (a whole number of output intervals); such a run
      records truncated_hours and is unqualified, and other engines of a 2D plan are refused.
      FAST_UNSTEADY_PROGRESS=1 prints steps, simulated hours and ms per step to stderr about
      once a minute.
      --spd-cache-mb sets the per-thread byte budget of the SPD pattern cache (0: off).
      --ic-oracle applies to FD 1D only. --threads N gives SWE-ELM plans N workers for their
      face loops, and standalone 2D diffusion-wave plans N threads for their face, cell and
      row loops (default 1); the result is bitwise the one-thread result. Other routes run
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
      the Results/Unsteady attribute Fast Unsteady Corrections record it.
      --correct-face-courant-record (ND-1): the 2D summary Maximum Face Courant keeps each
      face's largest Courant number (native compares it with the stored time of maximum).
      --correct-bc-withdrawal-volume (ND-2): the 2D volume accounting books the water a
      flow-hydrograph line withdraws (negative flow) as outflow (native books it nowhere).
      --experimental-first-row-rule: apply the diffusion-wave rule for the first output row of a
      flow-hydrograph line (docs/known-gaps.md) also to a 2D area without a connection that has
      warmup steps or a zero ramp. No HEC-RAS result covers those cases, so the run is marked
      unqualified.
      --require-intel-libm (or FAST_UNSTEADY_REQUIRE_INTEL_LIBM=1) refuses, exit 3 with
      nothing written, unless the Intel libm named by FAST_UNSTEADY_INTEL_LIBM is loaded for
      every power function the route uses. libm in the report records the selection.
      A plan that requests outputs the engine does not produce still solves. The results are
      written, <RESULT_HDF>.omitted_outputs.json records each omission (schema
      fast-unsteady-omitted-outputs/v1), stderr carries one warning line per omission, and the
      exit code is 4 instead of 0, for every omitted output including the DSS file. Parity
      covers the results HDF only (docs/omitted-outputs.md).
      --output-profile full (default) or envelope-only (2D diffusion wave only). Compact
      HDF contains only summary extrema and times in days, without a plan or time series.
      --rain-scale X (opt-in, experimental, unqualified) multiplies every rain depth and rate
      the 2D plan reads by X (finite, positive): one storm of a multi-storm ensemble on the same
      mesh. Without it the rain is read unchanged, bit for bit.
  fast-unsteady solve-ensemble <PLAN_HDF> --rain-scales X1,X2,... --out-dir <DIR>
        [--ensemble-mode concurrent|sequential] [--gpu-devices auto|N1,N2,...]
        [--cpu-workers W] [--cpu-threads-per-worker T] [--cpu-pin auto|ccd|none] [solve flags...]
  fast-unsteady solve-ensemble --bundles <PLAN_HDF1>,<PLAN_HDF2>,... [--rain-scales X1,X2,...] --out-dir <DIR> [...]
  fast-unsteady solve-ensemble --manifest <FILE.json> --out-dir <DIR> [...]
      Opt-in, experimental: run one solve per rain scale (each as solve --rain-scale Xk --out
      <DIR>/storm-k.hdf with the remaining solve flags), or one solve per plan of --bundles or
      of the manifest (a JSON list of plan HDFs, or {\"storms\": [{\"plan\": P, \"rain_scale\": X}]},
      paths relative to the manifest; rain_scale optional): several hyetographs, such as the
      AEPs of a design-storm set, on one mesh. Those plans must have identical Geometry groups,
      compared byte for byte before any storm starts (exit 2 otherwise) apart from the
      DDMMMYYYY HH:MM:SS times at which HEC-RAS compiled the geometry and read its terrain and
      layers (Geometry Time, Data Date, Property Tables Last Computed, the File Date and Date
      Last Modified of terrain, land cover and infiltration); their storms share one
      read of the mesh and its tables, and each keeps its own plan's rain and boundary forcing.
      concurrent (the default) advances all
      storms at once in one process, each in its own thread and, with --solver gpu-amg-vram, its
      own VRAM-resident session and CUDA stream; sequential runs them one after another. The
      storms read the plan once and share its mesh and tables in host memory. Prints a JSON
      summary (wall time, storms per hour, per-storm exit and wall time). Exit 0 when every storm
      exits 0 or 4, else 1.
      CPU options bound simultaneous solves to W (default one per storm). T sets --threads
      (default 1) and parallel faer threads unless --faer-threads sets a smaller count.
      auto spreads workers across Linux L3 caches, using T distinct physical cores each,
      or runs unpinned if unavailable. ccd requires this placement. none skips binding.
      --gpu-devices (with --solver gpu-amg-vram) names the CUDA devices storms are spread over;
      auto, the default of concurrent mode, takes every visible one (CUDA_VISIBLE_DEVICES
      applies). A storm goes to the device with the fewest storms that has room for it, and waits
      while it fits on none. With FAST_UNSTEADY_GPU_AMG_DEVICE set all storms use that device.
  fast-unsteady solve-dag --graph <FILE.toml|FILE.json> --out-dir <DIR>
        [--dag-mode wave|stream|sequential] [--jobs N] [--rain-scales X1,X2,...]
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
      --solver gpu-amg-vram). --check validates the graph and prints it without solving.
      A graph with a cycle, an unknown line, or hydrographs that do not fit the downstream window
      is refused before any solve starts (exit 3; dag.cycle_unsupported names the cycle's edges).
      When a solve fails, the solves downstream of it do not run or stop without a result. Prints
      a JSON summary. Exit 0 when every solve exits 0 or 4, else 1.
  fast-unsteady solve <PLAN_HDF> --out <RESULT_HDF> --placeholder [--x XNN]
      As P0: write a schema-only placeholder (every hydraulic value NaN, marked).
  fast-unsteady time <PLAN_HDF> [--ic-oracle <NATIVE_HDF>] [--solver mkl|faer] [--repeat N] [--x XNN]
        [--require-intel-libm]
      Load once, run the engine N times (default 20) and print wall-time statistics (JSON).
  fast-unsteady strip-results <PLAN_HDF> <OUT_TMP_HDF>
      Copy a plan HDF without the groups a native run writes (Results, Computation Block, DSS
      Time Series, Unsteady Time Series; skipped unread, so a dataset in them that the copy cannot
      decode does not stop the command). Derives a pre-solve-shaped HDF from a
      completed native run, for testing.
";

/// The top-level groups a native run writes into the plan HDF and `strip-results` drops: the result
/// tree and the run's own copies of its inputs and compute bookkeeping. The engine reads none of
/// them from the plan HDF, so `strip-results` skips them unread instead of decoding them. A dataset
/// in them that the copier cannot decode (a filter pipeline it does not support, as the Wine
/// natives write for `DSS Time Series/Time`) therefore no longer stops the command.
const RUN_PRODUCT_GROUPS: &[&str] = &[
    "Results",
    "Computation Block",
    "DSS Time Series",
    "Unsteady Time Series",
];

fn fail(code: u8, msg: impl std::fmt::Display) -> ExitCode {
    eprintln!("fast-unsteady: {msg}");
    ExitCode::from(code)
}

fn bundle_error(e: BundleError) -> ExitCode {
    if let BundleError::Invalid(checks) = &e {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({"verdict": "invalid", "validation": checks}))
                .unwrap()
        );
    }
    fail(2, e)
}

struct Args {
    positional: Vec<String>,
    x: Option<String>,
    out: Option<PathBuf>,
    placeholder: bool,
    ic_oracle: Option<PathBuf>,
    backend: Option<String>,
    /// A `--solver` value that names an AMG solver and the VRAM-resident path; refused before the
    /// model is read.
    vram_flag: Option<String>,
    repeat: usize,
    threads: usize,
    faer_threads: Option<usize>,
    rust_mode: String,
    spd_cache_mb: Option<usize>,
    allow_unqualified_ruleset: bool,
    allow_unqualified: Vec<String>,
    /// `--no-opt-in-hints`: `capabilities` skips the extra assessments that name the opt-in keys
    /// admitting its refusals.
    no_opt_in_hints: bool,
    corrections: fast_unsteady_2d::corrections::Corrections,
    switches: fast_unsteady_2d::route::Switches,
    require_intel_libm: bool,
    screening_ratio: Option<usize>,
    screening_macro_dt: Option<f64>,
    /// `--rain-scale`: the opt-in storm multiplier on the 2D rain.
    rain_scale: Option<f64>,
}

impl Args {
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
            allow_unqualified_ruleset: self.allow_unqualified_ruleset || ruleset,
            allow_unqualified_rain: has(fast_unsteady_2d::route::UNQUALIFIED_RAIN),
            allow_unqualified_adaptive: has(fast_unsteady_2d::route::UNQUALIFIED_ADAPTIVE),
            allow_unqualified_breach: has(fast_unsteady_2d::route::UNQUALIFIED_BREACH),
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
            allow_unqualified_bridge_curve_memory: has(dispatch::BRIDGE_CURVE_MEMORY_KEY),
            allow_unqualified_gpu_dw_vram: has(fast_unsteady_2d::route::UNQUALIFIED_GPU_DW_VRAM),
            allow_unqualified_gpu_swe: has(fast_unsteady_2d::route::UNQUALIFIED_GPU_SWE)
                || fast_unsteady_2d::route::gpu_swe_env(),
        }
    }

    /// The switches a 2D solve runs with, including the explicit admission opt-ins.
    #[cfg(test)]
    fn route_switches(&self) -> fast_unsteady_2d::route::Switches {
        self.route_switches_with(None)
    }

    /// [`Self::route_switches`] with an explicit opt-in multirate screening configuration.
    fn route_switches_with(
        &self,
        screening_multirate: Option<fast_unsteady_2d::multirate::ScreeningConfig>,
    ) -> fast_unsteady_2d::route::Switches {
        let options = self.dispatch_options();
        fast_unsteady_2d::route::Switches {
            allow_short_step: options.allow_unqualified_short_step,
            allow_swe_rain: options.allow_unqualified_rain,
            swe_gates: options.gates,
            allow_swe_area_rain: options.admissions.precipitation_hydrograph,
            allow_swe_breach: options.allow_unqualified_breach,
            allow_swe_crest_extension: options.allow_unqualified_crest_extension,
            gpu_swe: options.allow_unqualified_gpu_swe,
            screening_multirate,
            ..self.switches
        }
    }

    fn allows_multirate_screening(&self) -> bool {
        self.allow_unqualified
            .iter()
            .any(|k| k == fast_unsteady_2d::route::UNQUALIFIED_MULTIRATE_SCREENING)
    }
}

fn parse(args: &[String]) -> Result<Args, String> {
    let mut a = Args {
        positional: Vec::new(),
        x: None,
        out: None,
        placeholder: false,
        ic_oracle: None,
        backend: None,
        vram_flag: None,
        repeat: 20,
        threads: 1,
        faer_threads: None,
        rust_mode: "strict".into(),
        spd_cache_mb: None,
        allow_unqualified_ruleset: false,
        allow_unqualified: Vec::new(),
        no_opt_in_hints: false,
        corrections: Default::default(),
        switches: Default::default(),
        require_intel_libm: false,
        screening_ratio: None,
        screening_macro_dt: None,
        rain_scale: None,
    };
    let mut it = args.iter();
    while let Some(s) = it.next() {
        match s.as_str() {
            "--x" => a.x = Some(it.next().ok_or("--x needs a value")?.clone()),
            "--out" => a.out = Some(it.next().ok_or("--out needs a value")?.into()),
            "--placeholder" => a.placeholder = true,
            "--allow-unqualified-ruleset" => a.allow_unqualified_ruleset = true,
            "--no-opt-in-hints" => a.no_opt_in_hints = true,
            fast_unsteady_2d::corrections::CORRECT_FACE_COURANT_RECORD => {
                a.corrections.face_courant_record = true
            }
            fast_unsteady_2d::corrections::CORRECT_BC_WITHDRAWAL_VOLUME => {
                a.corrections.bc_withdrawal_volume = true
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
            "--require-intel-libm" => a.require_intel_libm = true,
            "--ic-oracle" => {
                a.ic_oracle = Some(it.next().ok_or("--ic-oracle needs a value")?.into())
            }
            flag @ ("--solver" | "--backend" | "--fv-backend") => {
                let backend = it
                    .next()
                    .ok_or(format!("{flag} needs mkl, faer, amg or gpu-amg"))?;
                if a.backend.is_some() || a.vram_flag.is_some() {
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
                    "faer" | "mkl" => {}
                    // The AMG solvers are opt-in and experimental: only the flag that names
                    // them as a solver choice accepts them, never the deprecated aliases.
                    "amg" | "gpu-amg" if flag == "--solver" => {}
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
            "--screening-ratio" => {
                let m: usize = it
                    .next()
                    .ok_or("--screening-ratio needs an integer >= 1")?
                    .parse()
                    .map_err(|_| "--screening-ratio needs an integer >= 1")?;
                if m == 0 {
                    return Err("--screening-ratio must be at least 1".into());
                }
                a.screening_ratio = Some(m);
            }
            "--screening-macro-dt" => {
                let dt: f64 = it
                    .next()
                    .ok_or("--screening-macro-dt needs a positive number of seconds")?
                    .parse()
                    .map_err(|_| "--screening-macro-dt needs a finite positive number")?;
                if !dt.is_finite() || dt <= 0.0 {
                    return Err("--screening-macro-dt must be finite and positive".into());
                }
                a.screening_macro_dt = Some(dt);
            }
            "--output-profile" => {
                a.switches.envelope_only = match it.next().map(String::as_str) {
                    Some("full") => false,
                    Some("envelope-only") => true,
                    _ => return Err("--output-profile must be full or envelope-only".into()),
                };
            }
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
    // The one VRAM-resident request that runs: the exact solver value with an opt-in of the
    // diffusion-wave or the SWE engine (the SWE one also by its environment switch), in either
    // flag order. It becomes the backend; every other such value stays a recorded request for
    // `run` to refuse before the model is read. The dispatcher refuses a SWE plan without the
    // SWE opt-in.
    if a.vram_flag.as_deref() == Some("gpu-amg-vram")
        && (a.allow_unqualified.iter().any(|key| {
            key == fast_unsteady_2d::route::UNQUALIFIED_GPU_DW_VRAM
                || key == fast_unsteady_2d::route::UNQUALIFIED_GPU_SWE
        }) || fast_unsteady_2d::route::gpu_swe_env())
    {
        a.backend = a.vram_flag.take();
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
            "analyses_simplicial": simplicial,
            "analyses_supernodal": supernodal,
        })
    }
    #[cfg(not(feature = "faer"))]
    serde_json::Value::Null
}

fn print(v: &serde_json::Value) {
    println!("{}", serde_json::to_string_pretty(v).unwrap());
}

/// The record file written beside `--out`: `<out file name>.omitted_outputs.json`.
fn omitted_outputs_path(out: &Path) -> PathBuf {
    let mut name = out.file_name().unwrap_or_default().to_os_string();
    name.push(omitted_outputs::SIDECAR_SUFFIX);
    out.with_file_name(name)
}

/// The exit code of a run that finished: success, or the warning code when any output was
/// omitted (the DSS file included).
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

/// The `--allow-unqualified-feature` keys (and `--allow-unqualified-ruleset`) that would admit
/// the refusals of `caps`, found by assessing the plan again as `capabilities` does
/// ([`opt_in_hints`]). The caller's own opt-ins stay on in every assessment.
fn capability_hints(
    b: &Bundle,
    args: &Args,
    caps: &CapabilityReport,
) -> Result<Option<opt_in_hints::Hints>, String> {
    let candidates: Vec<&str> = dispatch::UNQUALIFIED_FEATURE_KEYS
        .iter()
        .copied()
        .filter(|key| !args.allow_unqualified.iter().any(|k| k == key))
        .collect();
    opt_in_hints::find(
        &hint_probe(caps),
        &candidates,
        !args.allow_unqualified_ruleset,
        |keys, ruleset| {
            let options = args.dispatch_options_with(keys, ruleset);
            let (mut caps, route) = dispatch::assess(b, options)?;
            plan_restart(b, route, &mut caps, args.ic_oracle.as_deref(), options);
            Ok(hint_probe(&caps))
        },
    )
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
    backend: Option<&str>,
    crossings: bool,
) -> Result<(PlanResult, &'static str), String> {
    let solve = if crossings {
        fast_unsteady_fv1d::plan::solve_crossings
    } else {
        fast_unsteady_fv1d::plan::solve
    };
    // oneMKL PARDISO is the default whenever it is linked; faer is the opt-in.
    let default = if cfg!(feature = "mkl-link") {
        "mkl"
    } else {
        "faer"
    };
    let _ = (b, solve);
    match backend.unwrap_or(default) {
        #[cfg(feature = "faer")]
        "faer" => solve(b, &mut fast_unsteady_fv1d::DefaultSolver::default())
            .map(|r| (r, "faer-sparse-llt")),
        #[cfg(feature = "mkl-link")]
        "mkl" => {
            solve(b, &mut fast_unsteady_fv1d::native_parity_solver()).map(|r| (r, "mkl-pardiso"))
        }
        name => Err(format!("FV backend {name} is unavailable in this build")),
    }
}

/// The refusal key and detail of an engine error at solve time. A stop that opens with one of
/// the stable keys in `STOP_KEYS` reports under it; every other error is `route.solve_rejected`.
fn solve_rejection<'a>(route: &str, detail: &'a str) -> (&'a str, String) {
    match detail.split_once(": ") {
        Some((key, rest)) if fast_unsteady_2d::same_mesh::STOP_KEYS.contains(&key) => {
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

/// A solver setting that cannot be used, or a request for the VRAM-resident path: refused before
/// the model is read, exit 3, nothing written. `solve` and `capabilities` print the typed entry
/// in their usual report shape; `time` follows its other refusals (a line on stderr).
fn setting_refused(cmd: &str, refusal: &solver_env::SettingRefusal) -> ExitCode {
    let entry = json!({
        "key": refusal.key,
        "detail": refusal.detail,
        "support": "refused",
        "planned": "unknown",
    });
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
        "solve" => print(&json!({
            "schema": "fast-unsteady-solve/v1",
            "verdict": "refused",
            "output_written": false,
            "libm": null,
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
    #[cfg(feature = "gpu-amg")]
    if backend == Backend::GpuAmg && fast_unsteady_gpu_dw_cuda::stats().solves == 0 {
        return "amg";
    }
    backend.name()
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
        } else if backend == Backend::GpuAmgVram {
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
    if backend != Backend::GpuAmg && backend != Backend::GpuAmgVram {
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
    json!({
        "gpu_solves": s.solves,
        "cpu_delegated_solves": s.cpu_delegated_solves,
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
        "precision": if o.rtz_q16 && o.v_fp32 {
            "rtz-q16-v32"
        } else if o.rtz_q16 {
            "rtz-q16"
        } else if o.v_fp32 {
            "v-fp32"
        } else if o.use_fp64_smoothers {
            "fp64"
        } else {
            "mp-safe-f32"
        },
        "freeze_steps": o.freeze_steps,
        "pod_k": o.pod_k,
        "vram_active": o.vram_active,
        "device_id": o.device_id,
        "max_vram_mb": o.max_vram_mb,
        "cpu_delegate_tolerance": o.tol.min(cpu.tol),
        "cpu_delegate_max_iters": o.max_iters.max(cpu.max_iters),
        "plugin": plugin,
        "plugin_bytes": plugin_bytes,
        "vram_resident_path": if backend == Backend::GpuAmgVram { "resident" } else { "absent" },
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
            "cert_accept": {
                "norm_only": s.vram_dw.cert_accept_norm_only,
                "cert_only": s.vram_dw.cert_accept_cert_only,
                "both": s.vram_dw.cert_accept_both,
                "none": s.vram_dw.cert_accept_none,
            },
            "cert_sliver_cells": s.vram_dw.cert_sliver_cells,
            "rebuilds": {
                "wet": s.vram_dw.rebuilds_wet,
                "dt": s.vram_dw.rebuilds_dt,
                "iters": s.vram_dw.rebuilds_iters,
            },
        },
        "vram_swe": swe.map(|swe| json!({
            "steps": swe.steps,
            "sweeps": swe.sweeps,
            "pressure_solves": swe.pressure_solves,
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

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.first().map(String::as_str) == Some("solve-ensemble") {
        return ensemble::run(
            &argv[1..],
            run_with_writer,
            ExitCode::from(omitted_outputs::WARNING_EXIT_CODE),
        );
    }
    if argv.first().map(String::as_str) == Some("solve-dag") {
        return dag::run(
            &argv[1..],
            run,
            ExitCode::from(omitted_outputs::WARNING_EXIT_CODE),
        );
    }
    // Profiling aid: FAST_UNSTEADY_PROFILE_REPEAT=N repeats a `solve` N times in one process
    // (the output is removed between runs) so a sampling profiler sees enough samples.
    let repeat: usize = std::env::var("FAST_UNSTEADY_PROFILE_REPEAT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    if repeat > 1 && argv.first().map(String::as_str) == Some("solve") {
        let out = argv
            .iter()
            .position(|a| a == "--out")
            .and_then(|i| argv.get(i + 1))
            .map(PathBuf::from);
        for _ in 1..repeat {
            let result = run(&argv);
            if result != ExitCode::SUCCESS
                && result != ExitCode::from(omitted_outputs::WARNING_EXIT_CODE)
            {
                return result;
            }
            if let Some(o) = &out {
                let _ = std::fs::remove_file(o);
                let _ = std::fs::remove_file(omitted_outputs_path(o));
            }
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
    run_with_writer(argv, None)
}

fn run_with_writer(argv: &[String], writer: Option<ensemble::Writer<'_>>) -> ExitCode {
    let Some(cmd) = argv.first() else {
        return fail(2, USAGE);
    };
    if cmd == "--help" || cmd == "-h" || cmd == "help" {
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let args = match parse(&argv[1..]) {
        Ok(a) => a,
        Err(e) => return fail(2, format!("{e}\n\n{USAGE}")),
    };
    if args.switches.envelope_only && (cmd != "solve" || args.placeholder) {
        return fail(
            2,
            "envelope-only requires a computed 2D diffusion-wave solve",
        );
    }
    // oneMKL fixes its threading layer at its first call (the capability report reads the runtime
    // version), so the thread count of a 2D MKL solve (`route::mkl_threads`) is asked for here.
    if matches!(cmd.as_str(), "solve" | "time")
        && args.backend.as_deref().is_none_or(|b| b == "mkl")
    {
        match mkl_thread_request(args.threads, std::env::var(MKL_THREADS_ENV).ok()) {
            Ok(threads) => fast_unsteady_linalg::request_mkl_threads(threads),
            Err(e) => return fail(2, e),
        }
    }
    // The AMG settings in the environment are read strictly, and a request for the VRAM-resident
    // path is refused, before the model is opened. The validated settings are installed in the
    // solver crates, so the values a run reports are the values its solver used.
    if matches!(cmd.as_str(), "capabilities" | "solve" | "time") {
        match solver_env::check(
            args.solver_family(),
            args.vram_flag.as_deref(),
            &solver_env::process_env,
        ) {
            Ok(settings) => settings.install(),
            Err(refusal) => return setting_refused(cmd, &refusal),
        }
    }
    // The opt-in storm multiplier holds for the rest of this command, on this thread only, so
    // concurrent ensemble storms each read their own rain.
    let _rain_scale = match args.rain_scale {
        Some(x) => match fast_unsteady_2d::precipitation::RainScale::set(x) {
            Ok(guard) => {
                eprintln!("fast-unsteady: note: opt-in storm rain scale {x} (unqualified)");
                Some(guard)
            }
            Err(e) => return fail(2, e),
        },
        None => None,
    };
    let screening_multirate = match fast_unsteady_2d::multirate::screening_config_from_env(
        args.screening_ratio,
        args.screening_macro_dt,
    ) {
        Ok(cfg) => cfg,
        Err(e) => return fail(2, e),
    };
    if screening_multirate.is_some()
        && !args.allows_multirate_screening()
        && matches!(cmd.as_str(), "capabilities" | "solve" | "time")
    {
        return setting_refused(
            cmd,
            &solver_env::SettingRefusal {
                key: fast_unsteady_2d::route::UNQUALIFIED_MULTIRATE_SCREENING,
                detail: format!(
                    "multirate screening requires explicit opt-in --allow-unqualified-feature {}; \
                     nothing was run and default regulatory-parity mode was not altered",
                    fast_unsteady_2d::route::UNQUALIFIED_MULTIRATE_SCREENING
                ),
            },
        );
    }
    if let Some(cfg) = screening_multirate {
        eprintln!(
            "fast-unsteady: WARNING: multirate stepping is on (ratio={}, macro_dt={:?}, \
             buffer_rings={}). It is an experiment and not for project use: slow cells may take \
             longer steps than the plan asks for, so the results can differ from those of the plan \
             as it is. See EXPERIMENTAL-MULTIRATE.md.",
            cfg.ratio, cfg.macro_dt_seconds, cfg.buffer_rings
        );
    }
    let require_intel_libm = match libm::intel_required_by_env() {
        Ok(by_env) => args.require_intel_libm || by_env,
        Err(e) => return fail(2, e),
    };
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
    }
    match cmd.as_str() {
        "inspect" | "capabilities" => {
            let [hdf] = args.positional.as_slice() else {
                return fail(2, USAGE);
            };
            let b = match Bundle::open(Path::new(hdf), args.x.as_deref()) {
                Ok(b) => b,
                Err(e) => return bundle_error(e),
            };
            let (mut caps, route) = match dispatch::assess(&b, args.dispatch_options()) {
                Ok(c) => c,
                Err(e) => return fail(1, e),
            };
            let options = args.dispatch_options();
            let restart = plan_restart(&b, route, &mut caps, args.ic_oracle.as_deref(), options);
            if cmd == "inspect" {
                let mut report = json!({"schema": "fast-unsteady-inspect/v1", "bundle": b.summary, "capabilities": caps});
                if !restart.is_null() {
                    report["restart_write"] = restart;
                }
                print(&report);
                ExitCode::SUCCESS
            } else {
                let mut report = serde_json::to_value(&caps).unwrap();
                if !restart.is_null() {
                    report["restart_write"] = restart;
                }
                if !caps.is_supported() && !args.no_opt_in_hints {
                    match capability_hints(&b, &args, &caps) {
                        Ok(Some(hints)) => {
                            opt_in_hints::annotate(&mut report, &hints);
                            for line in opt_in_hints::lines(&hints) {
                                eprintln!("{line}");
                            }
                        }
                        Ok(None) => {}
                        // The verdict stands; only the hint is missing.
                        Err(e) => eprintln!("fast-unsteady: hint: opt-in probe failed: {e}"),
                    }
                }
                print(&report);
                if caps.is_supported() {
                    warn_omitted(&caps.omitted_outputs);
                    completion_code(&caps.omitted_outputs)
                } else {
                    ExitCode::from(3)
                }
            }
        }
        "solve" => {
            let [hdf] = args.positional.as_slice() else {
                return fail(2, USAGE);
            };
            let Some(out) = args.out.clone() else {
                return fail(2, "solve needs --out");
            };
            if out.exists() {
                return fail(1, format!("refusing to overwrite {}", out.display()));
            }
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
            let t_open = Instant::now();
            let b = match Bundle::open_shared(Path::new(hdf), args.x.as_deref()) {
                Ok(b) => b,
                Err(e) => return bundle_error(e),
            };
            let open_s = t_open.elapsed().as_secs_f64();
            // The variable's default depends on the plan. Courant controls that cannot be read are
            // reported by the assessment below, on the plans that use them.
            let courant_accept_native =
                fast_unsteady_2d::route::courant_accept_native(&b).unwrap_or(courant_accept_native);
            // Refusal happens here, before anything is read for writing or written.
            let (mut caps, route) = match dispatch::assess(&b, args.dispatch_options()) {
                Ok(c) => c,
                Err(e) => return fail(1, e),
            };
            let Some(route) = route else {
                print(&json!({
                    "schema": "fast-unsteady-solve/v1",
                    "verdict": "refused",
                    "output_written": false,
                    "libm": null,
                    "refusals": caps.refusals().collect::<Vec<_>>(),
                }));
                return ExitCode::from(3);
            };
            if args.switches.envelope_only && !matches!(route, Route::TwoD(_)) {
                return fail(2, "envelope-only requires a 2D diffusion-wave plan");
            }
            // A plan with omitted outputs still solves; its record goes beside the results.
            let omitted_path = omitted_outputs_path(&out);
            if !caps.omitted_outputs.is_empty() && omitted_path.exists() {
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
            if matches!(route, Route::TwoD(_)) && ghosts_do_not_seed {
                eprintln!(
                    "fast-unsteady: note: {} is on: a ghost with an imposed stage does not \
                     seed the diffusion-wave local re-solve grid (an assumption, not yet \
                     confirmed by a solve)",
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
            let t0 = Instant::now();
            let libm = powf_source
                .as_ref()
                .map(|source| libm_report(source, two_d_pow.as_ref()));
            let mut engine_report = serde_json::Value::Null;
            let mut applied_corrections = Vec::new();
            let mut solve_warnings: Vec<String> = Vec::new();
            // The assumption switches the executed route read.
            let mut applied_switches: Vec<&'static str> = Vec::new();
            // The benchmark stop time, when it cut the run short.
            let mut truncated_hours: Option<f64> = None;
            let mut xs_count = b.summary.cross_sections as usize;
            let mut restart_report = serde_json::Value::Null;
            let mut restart_files: Vec<(String, Vec<u8>)> = Vec::new();
            let mut restart_written = RestartWritten::default();
            let mut dw_restart_files = false;
            let mut staged = None;
            fn read_template(b: &Bundle) -> fast_unsteady_h5::Result<Arc<fast_unsteady_h5::File>> {
                b.shared("h5.image", || {
                    fast_unsteady_h5::image::read_open_image_passthrough(&b.h5.file, &["Results"])
                })
            }
            let tree = match route {
                Route::Fv1d { crossings } => {
                    let (result, backend) = match solve_fv(&b, args.backend.as_deref(), crossings) {
                        Ok(r) => r,
                        Err(e) => return refused_at_solve(&libm, route, e),
                    };
                    engine_report = json!({
                        "engine": "fv1d",
                        "route": route.name(),
                        "rust_mode": args.rust_mode,
                        "solver": solver_of(backend),
                        "solver_choice": if args.backend.is_some() { "--solver" } else { "default" },
                        "backend": backend,
                        "ic_source": "computed",
                        "powf": powf_source,
                        "run_s": result.hydraulic_time.as_secs_f64(),
                        "simulation_steps": result.simulation_steps,
                        "warmup_steps": result.warmup_steps,
                        "solves": result.solves,
                    });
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
                    let (backend, reason) = match args.backend.as_deref() {
                        Some(name) => (
                            Backend::parse(name).expect("--solver is validated"),
                            "--solver",
                        ),
                        None if Backend::Mkl.available() => (Backend::Mkl, "default"),
                        None if Backend::Faer.available() => (
                            Backend::Faer,
                            "default fallback: this build has no linked oneMKL",
                        ),
                        None => return refused_at_solve(&libm, route, "no 2D solver".into()),
                    };
                    let dw_opt_ins = recorded_dw_opt_ins(&caps.unqualified_features_used);
                    if args.switches.unverified_first_row {
                        caps.unqualified_features_used
                            .push(fast_unsteady_2d::route::UNVERIFIED_FIRST_ROW_KEY);
                    }
                    // Small plans and compact profiles keep the synchronous path.
                    if !args.switches.envelope_only && cells.is_some_and(|n| n >= 50_000) {
                        let start = Instant::now();
                        let template = match read_template(&b) {
                            Ok(t) => t,
                            Err(e) => return fail(1, e),
                        };
                        let stage =
                            match fast_unsteady_h5::stage::Stage::start(template.clone(), &out) {
                                Ok(s) => s,
                                Err(e) => return fail(1, e),
                            };
                        staged = Some((stage, template, start.elapsed().as_secs_f64()));
                    }
                    let run = || {
                        fast_unsteady_2d::route::solve_with(
                            &b,
                            engine,
                            backend,
                            args.threads,
                            args.corrections,
                            dw_opt_ins,
                            args.route_switches_with(screening_multirate),
                        )
                    };
                    let solved = match if let Some((stage, _, _)) = &staged {
                        stage.during(run)
                    } else {
                        run()
                    } {
                        Ok(s) => s,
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
                    solve_warnings = solved.warnings.clone();
                    // A wet first precipitation ordinate is not read, as in HEC-RAS 7.0.2; the
                    // results do not change, so this is a warning only.
                    solve_warnings
                        .extend(fast_unsteady_bundle::precipitation_hydrograph::warnings(&b));
                    applied_switches = solved.assumption_switches.clone();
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
                    let omitted_before = caps.omitted_outputs.entries.len();
                    caps.omitted_outputs.entries.retain(|entry| {
                        entry.family != omitted_outputs::FAMILY_REFERENCE_OUTPUT
                            || !fast_unsteady_results::twod::wrote_reference_output(
                                &solved.tree,
                                entry.output,
                            )
                    });
                    if caps.omitted_outputs.entries.len() != omitted_before {
                        caps.unqualified_features_used.push("output.2d_reference");
                    }
                    omitted_outputs::clear_written_additional_outputs(
                        &mut caps.omitted_outputs,
                        |name| {
                            fast_unsteady_results::twod::wrote_additional_output(&solved.tree, name)
                        },
                    );
                    let cap_rows = solved.same_mesh_cap_rows.as_ref();
                    if let Some(warning) = cap_rows.and_then(|c| c.warning()) {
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
                    let reuse = fast_unsteady_linalg::spd_reuse::options();
                    let stats = fast_unsteady_linalg::spd_reuse::cache_stats();
                    engine_report = json!({
                        "engine": engine.name(),
                        "route": route.name(),
                        "rust_mode": args.rust_mode,
                        "backend": backend.name(),
                        "solver": solver_ran(backend),
                        "solver_requested": backend.name(),
                        "solver_choice": reason,
                        "amg": amg_report(backend),
                        "gpu_amg": gpu_amg_report(backend),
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
                        "faer": faer_report(),
                        "linear_solver": solved.linear_solver,
                        "mkl_threads": (backend == Backend::Mkl)
                            .then(|| fast_unsteady_2d::route::mkl_threads(engine, cells)),
                        "mkl_flush_subnormals": (backend == Backend::Mkl)
                            .then(fast_unsteady_linalg::mkl_flush_subnormals),
                        "ic_source": if caps.features.iter().any(|feature| feature.key == "ic.restart_file") {
                            "restart_file"
                        } else {
                            "computed"
                        },
                        "powf": powf_source,
                        "run_s": solved.run_s,
                        "threads": if matches!(
                            engine,
                            Engine2d::DiffusionWave
                                | Engine2d::SweElm
                                | Engine2d::SweLia
                                | Engine2d::CoupledSweElm
                        ) {
                            args.threads
                        } else {
                            1
                        },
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
                    if let Some(mr) = &solved.multirate_stats {
                        // Ratio 1 is the default solver, which does not measure these.
                        let measured = mr.ratio > 1;
                        engine_report["screening_multirate"] = json!({
                            "ratio": mr.ratio,
                            "total_cells": mr.total_cells,
                            "macro_steps": mr.macro_steps,
                            "multirate_split_steps": mr.multirate_split_steps,
                            "coarse_only_steps": mr.coarse_only_steps,
                            "fine_fallback_steps": mr.fine_fallback_steps,
                            "total_fine_substeps": mr.total_fine_substeps,
                            "mean_active_fraction": mr.mean_active_fraction(),
                            "max_active_fraction": mr.max_active_fraction(),
                            "max_active_cells": mr.max_active_cells,
                            "fine_symbolic_rebuilds": mr.fine_symbolic_rebuilds,
                            "fine_symbolic_reuses": mr.fine_symbolic_reuses,
                            "positivity_caps_applied": mr.positivity_caps_applied,
                            "sum_absorbed_cells": mr.sum_absorbed_cells,
                            "interface_fallback_steps": mr.interface_fallback_steps,
                            "interface_retries": mr.interface_retries,
                            "late_interface_retries": mr.late_interface_retries,
                            "unsolved_macro_steps": mr.unsolved_macro_steps,
                            "halved_steps": mr.halved_steps,
                            "first_unsolved": mr.first_unsolved,
                            "worst_residual_ft": measured.then_some(mr.worst_residual.depth_ft),
                            "worst_residual_ft3": measured.then_some(mr.worst_residual.volume_ft3),
                            "max_volume_error_ft3": measured.then_some(mr.max_volume_error_ft3),
                            "net_volume_error_ft3": measured.then_some(mr.net_volume_error_ft3),
                            "factored_rows": measured.then_some(mr.factored_rows),
                            "dropped_rows": measured.then_some(mr.dropped_rows),
                            "back_solved_rows": measured.then_some(mr.back_solved_rows),
                        });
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
                            "range_compared_with_hecras": false,
                        });
                    }
                    solved.tree
                }
                Route::Fd1d => {
                    let xs = match b.cross_sections() {
                        Ok(x) => x,
                        Err(e) => return fail(2, e),
                    };
                    xs_count = xs.len();
                    if args.placeholder {
                        match placeholder_1d(&b.summary, &xs) {
                            Ok(t) => t,
                            Err(e) => return fail(3, format!("refused: {e}")),
                        }
                    } else {
                        let model = match dispatch::read_fd_model(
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
                        let t_load = t0.elapsed().as_secs_f64();
                        let t1 = Instant::now();
                        let out = match Engine::new(&model).run() {
                            Ok(o) => o,
                            Err(r) => {
                                // The same typed entry a refusal carries (`feature`, `detail`,
                                // `planned_phase`), so a run-time stop such as `engine.abort`
                                // reads as a keyed receipt and not as a bare exit 3. `error` is
                                // kept for readers of the earlier shape.
                                let mut receipt = json!({"schema": "fast-unsteady-solve/v1",
                                    "verdict": "failed", "output_written": false,
                                    "libm": libm, "error": r, "refusals": [r]});
                                record_pool_balance(&mut receipt, per_segment_pool_balance);
                                record_lateral_weir_switches(&mut receipt, lateral_weir_switches);
                                record_direct_rule_switches(&mut receipt, &direct_rule_switches);
                                record_core_switches(&mut receipt, core_switches);
                                record_low_tailwater(&mut receipt, low_tailwater_lookup);
                                print(&receipt);
                                return ExitCode::from(3);
                            }
                        };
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
                        let v = report::values(&model, &out, t_run);
                        engine_report = json!({"engine": "fd1d", "route": route.name(),
                            "solver": solver_of(model.linear_solver()),
                            "solver_choice": if args.backend.is_some() { "--solver" } else { "default" },
                            "linear_solver": model.linear_solver(), "ic_source": model.ic.source,
                            "powf": powf_source,
                            "ic_flows_match_oracle": model.ic.flows_match_oracle,
                            "load_s": t_load, "run_s": t_run, "summary": out});
                        match computed_1d(&b.summary, &xs, &v) {
                            Ok(t) => t,
                            Err(e) => return fail(1, e),
                        }
                    }
                }
            };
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
            let t_engine_end = t0.elapsed().as_secs_f64();
            let hdf = hdf.clone();
            // Taken on this thread, which holds the hand-off; the write may run on the ensemble writer.
            let linked_inflows = fast_unsteady_2d::hydro::linked_inflows();
            let write = move || {
                let (stage, prepared, prepare_s) = match staged {
                    Some((stage, t, s)) => (Some(stage), Some(t), s),
                    None => (None, None, 0.0),
                };
                let t_img = Instant::now();
                let queue_s = (t0.elapsed().as_secs_f64() - t_engine_end).max(0.0);
                // The plan's own objects, from the open bundle. Storms of one plan start from one
                // image; a storm's copy of it holds the same stored chunks.
                let mut image = if args.switches.envelope_only {
                    fast_unsteady_h5::File::default()
                } else {
                    let mut image = match prepared.map(Ok).unwrap_or_else(|| read_template(&b)) {
                        Ok(i) => Arc::try_unwrap(i).unwrap_or_else(|i| i.as_ref().clone()),
                        Err(e) => return fail(1, e),
                    };
                    // A compact result carries no plan objects, so it has no inflow table to fill.
                    if let Err(e) = linked_inflows.record(&mut image) {
                        return fail(1, e);
                    }
                    image
                };
                let image_s = prepare_s + t_img.elapsed().as_secs_f64();
                let equations = fast_unsteady_bundle::ruleset::TwoDEquations::from_plan_parameters(
                    &b.summary.plan_parameters,
                );
                let ruleset = b.summary.ruleset.map(|r| {
                    if r.qualified_2d(
                        equations,
                        fast_unsteady_linalg::mkl_version().map(|(v, _)| v),
                    ) {
                        r.label().to_owned()
                    } else {
                        format!("{} (unqualified)", r.label())
                    }
                });
                let mut tree = tree;
                // Only corrections the executed route applied (none on the 1D routes).
                tree.record_corrections(&applied_corrections);
                // A switch that is on marks the result like any other unqualified feature.
                let mut unqualified = caps.unqualified_features_used.clone();
                unqualified.extend(applied_switches.iter().copied());
                tree.record_unqualified_features(&unqualified);
                let mut corrections: Vec<_> =
                    applied_corrections.into_iter().map(str::to_owned).collect();
                corrections.extend(
                    unqualified
                        .iter()
                        .map(|key| format!("unqualified feature used: {key}")),
                );
                let (n_ds, n_groups) = (tree.datasets.len(), tree.groups.len());
                tree.apply(&mut image);
                let t_w = Instant::now();
                let staging = match stage {
                    Some(stage) => stage.finish(&image).map(Some),
                    None => fast_unsteady_h5::write_new(&image, &out).map(|()| None),
                };
                let staging = match staging {
                    Ok(metrics) => metrics,
                    Err(e) => return fail(1, e),
                };
                let write_s = t_w.elapsed().as_secs_f64();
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
                    .collect();
                accuracy_tier::annotate(&mut engine_report, &unqualified, &supported_features);
                // A restart this run wrote is not an omitted output; one it refused, skipped or
                // withheld stays in the record and keeps exit code 4.
                drop_written_restarts(&mut caps.omitted_outputs, restart_written);
                let omitted_written = if caps.omitted_outputs.is_empty() {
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
                let mut receipt = json!({
                    "schema": "fast-unsteady-solve/v1",
                    "verdict": "written",
                    "producer": PRODUCER,
                    "ruleset": b.summary.ruleset,
                    "ruleset_label": ruleset,
                    "mkl_runtime": fast_unsteady_linalg::mkl_version().map(|(_, text)| text),
                    "corrections": corrections,
                    "placeholder": args.placeholder,
                    "solution": if args.placeholder { PLACEHOLDER_SOLUTION } else { "computed" },
                    "libm": libm,
                    "engine_report": engine_report,
                    "restart_write": restart_report,
                    "total_s": t0.elapsed().as_secs_f64(),
                    "phases_s": {"bundle_open": open_s, "model_engine_tree": t_engine_end,
                        "read_image": image_s, "encode_write": write_s, "writer_handoff":queue_s},
                    "input": hdf,
                    "input_kind": b.summary.input_kind,
                    "output": out,
                    "output_profile": if args.switches.envelope_only {"envelope-only"} else {"full"},
                    "output_bytes": std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0),
                    "cross_sections": xs_count,
                    "results_groups": n_groups,
                    "results_datasets": n_ds,
                    "omitted_outputs": caps.omitted_outputs,
                    "omitted_outputs_file": omitted_written,
                    "exit_code": caps.omitted_outputs.exit_code(),
                    "capabilities": caps,
                });
                if let Some(m) = staging {
                    receipt["hdf_staging"] = json!({
                        "template_bytes":m.template_bytes,"row_bytes":m.row_bytes,"row_chunks":m.rows,
                        "template_s":m.template_time.as_secs_f64(),"compress_s":m.compress_time.as_secs_f64(),
                        "row_write_s":m.row_write_time.as_secs_f64(),"drain_s":m.drain_time.as_secs_f64()});
                }
                record_pool_balance(&mut receipt, per_segment_pool_balance);
                record_lateral_weir_switches(&mut receipt, lateral_weir_switches);
                record_rule_switches(&mut receipt, rule_switches);
                record_direct_rule_switches(&mut receipt, &direct_rule_switches);
                record_core_switches(&mut receipt, core_switches);
                receipt["cn_rounding_native"] = json!(cn_rounding_native);
                receipt["courant_accept_native"] = json!(courant_accept_native);
                if !applied_switches.is_empty() {
                    receipt["assumption_switches"] = json!(applied_switches);
                }
                if let Some(hours) = truncated_hours {
                    receipt["truncated_hours"] = json!(hours);
                    receipt["accuracy_tier"] = json!("unqualified");
                }
                record_low_tailwater(&mut receipt, low_tailwater_lookup);
                if !caps.unqualified_features_used.is_empty() {
                    receipt["unqualified_features_used"] = json!(caps.unqualified_features_used);
                    for key in &caps.unqualified_features_used {
                        eprintln!(
                            "Warning: unqualified feature used: {key}. Experimental results are for qualification only."
                        );
                    }
                }
                // Outputs written on an assumption no HEC-RAS run has confirmed: in the receipt and on
                // stderr, so nobody relies on them unknowingly.
                if !solve_warnings.is_empty() {
                    receipt["warnings"] = json!(solve_warnings);
                    for warning in &solve_warnings {
                        eprintln!("Warning: {warning}");
                    }
                }
                print(&receipt);
                warn_omitted(&caps.omitted_outputs);
                completion_code(&caps.omitted_outputs)
            };
            match writer {
                Some(w) => w.submit(write),
                None => write(),
            }
        }
        "time" => {
            let [hdf] = args.positional.as_slice() else {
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
            let b = match Bundle::open(Path::new(hdf), args.x.as_deref()) {
                Ok(b) => b,
                Err(e) => return bundle_error(e),
            };
            let route = match dispatch::assess(&b, args.dispatch_options()) {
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
            if let Route::Fv1d { crossings } = route {
                let mut hydraulic = Vec::with_capacity(args.repeat.max(1));
                let mut with_output = Vec::with_capacity(args.repeat.max(1));
                let (mut solves, mut steps, mut backend) = (0, 0, "");
                for _ in 0..args.repeat.max(1) {
                    let start = Instant::now();
                    let (r, name) = match solve_fv(&b, args.backend.as_deref(), crossings) {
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
        "strip-results" => {
            let [input, output] = args.positional.as_slice() else {
                return fail(2, USAGE);
            };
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
        other => fail(2, format!("unknown command {other}\n\n{USAGE}")),
    }
}

/// The diffusion-wave opt-ins `solve` hands to the route: only the rules the report recorded as
/// used.
fn recorded_dw_opt_ins(used: &[&str]) -> DwOptIns {
    use fast_unsteady_2d::route::{UNQUALIFIED_ITERATION_CAP, UNQUALIFIED_PARTIAL_STRUCTURE_SEEDS};
    DwOptIns {
        iteration_cap: used.contains(&UNQUALIFIED_ITERATION_CAP),
        partial_structure_seeds: used.contains(&UNQUALIFIED_PARTIAL_STRUCTURE_SEEDS),
    }
}

/// Records in a solve receipt which storage-area balance the run used: `true` is the
/// per-segment form (static-confirmed, ungraded), `false` the default.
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
    receipt["cap_warmup_step"] = json!(switches.cap_warmup_step);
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
    fn the_mkl_thread_request_follows_threads_or_the_override() {
        assert_eq!(mkl_thread_request(8, None), Ok(8));
        assert_eq!(mkl_thread_request(8, Some(String::new())), Ok(8));
        assert_eq!(mkl_thread_request(8, Some("2".into())), Ok(2));
        assert!(mkl_thread_request(8, Some("0".into())).is_err());
        assert!(mkl_thread_request(8, Some("many".into())).is_err());
    }

    /// An opt-in the report recorded as used is set in what `solve` hands to the route; with
    /// none recorded the route gets the default.
    #[test]
    fn a_recorded_diffusion_wave_opt_in_is_what_solve_hands_on() {
        use fast_unsteady_2d::route::{
            UNQUALIFIED_ITERATION_CAP, UNQUALIFIED_PARTIAL_STRUCTURE_SEEDS,
        };
        assert_eq!(recorded_dw_opt_ins(&[]), DwOptIns::default());
        let cap = recorded_dw_opt_ins(&[UNQUALIFIED_ITERATION_CAP]);
        assert!(cap.iteration_cap && !cap.partial_structure_seeds);
        let seeds = recorded_dw_opt_ins(&[UNQUALIFIED_PARTIAL_STRUCTURE_SEEDS]);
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
            assert_eq!(receipt["cap_warmup_step"], json!(on));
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

    /// With no `--solver` a run is what it was before the AMG solvers existed: the direct solver the
    /// build defaults to (oneMKL, else faer), never AMG and never GPU. The parsed arguments name no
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

    #[test]
    fn multirate_screening_is_strictly_opt_in() {
        let plain = parse(&["solve".into()]).unwrap();
        assert!(plain.screening_ratio.is_none());
        assert!(plain.screening_macro_dt.is_none());
        assert!(!plain.allows_multirate_screening());

        let with_ratio = parse(&["--screening-ratio".into(), "4".into()]).unwrap();
        assert_eq!(with_ratio.screening_ratio, Some(4));
        assert!(!with_ratio.allows_multirate_screening());

        let opted_in = parse(&[
            "--allow-unqualified-feature".into(),
            "solver.multirate_screening".into(),
            "--screening-ratio".into(),
            "8".into(),
            "--screening-macro-dt".into(),
            "120".into(),
        ])
        .unwrap();
        assert!(opted_in.allows_multirate_screening());
        assert_eq!(opted_in.screening_ratio, Some(8));
        assert_eq!(opted_in.screening_macro_dt, Some(120.0));
        assert!(parse(&["--screening-ratio".into(), "0".into()]).is_err());
        assert!(parse(&["--screening-macro-dt".into(), "-5".into()]).is_err());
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
