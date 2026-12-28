//! Standalone, explicitly opted-in Mode 2 runs. No path here writes a Mode 1 result.
use super::{Args, ExitCode, Path, fail, json, print};
use fast_unsteady_swe_mode2::{
    LtsConfig, Mode2Error, Mode2Provenance, PhysicsMode, UnqualifiedMode2Token, hecras,
    lts_gpu::{LtsLibrary, LtsOnCuda},
    lts_real::{LtsOnCpu, LtsSpec, driven_run},
    native_drive, output,
};

pub(super) fn solve(args: &Args, flags: &[String]) -> ExitCode {
    let [input] = args.positional.as_slice() else {
        return fail(
            2,
            "swe-sx needs one plan with saved initial conditions and output times",
        );
    };
    let Some(out) = args.out.as_deref() else {
        return fail(2, "swe-sx requires --out pointing to a new file");
    };
    // Restrict the research driver to controls it actually implements.
    let mut it = flags.iter();
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--physics"
            | "--allow-unqualified-feature"
            | "--out"
            | "--threads"
            | "--solver"
            | "--rain-scale"
            | "--mode2-sidecar" => {
                it.next();
            }
            s if s == input => {}
            _ => return fail(2, format!("swe-sx does not support {flag}")),
        }
    }
    let gpu = match args.backend.as_deref().or(args.vram_flag.as_deref()) {
        None => false,
        Some("gpu-amg-vram") => true,
        Some(other) => {
            return fail(
                2,
                format!(
                    "swe-sx does not use {other}. Omit --solver for CPU or use --solver gpu-amg-vram for CUDA LTS."
                ),
            );
        }
    };
    match drive(args, Path::new(input), out, gpu) {
        Ok(receipt) => {
            print(&receipt);
            ExitCode::SUCCESS
        }
        Err(e) => {
            print(
                &json!({"verdict":"refused","physics":"swe-sx","output_written":false,
                          "regulatory_parity_qualified":false,"detail":e.to_string()}),
            );
            fail(e.exit_code() as u8, e)
        }
    }
}

fn drive(
    args: &Args,
    input: &Path,
    out: &Path,
    gpu: bool,
) -> Result<serde_json::Value, Mode2Error> {
    let token = UnqualifiedMode2Token::from_allowed_features(
        PhysicsMode::SweSx,
        args.allow_unqualified.iter().map(String::as_str),
    )?;
    if out
        .try_exists()
        .map_err(|e| Mode2Error::Input(e.to_string()))?
    {
        return Err(Mode2Error::Input(format!(
            "refusing to overwrite {}",
            out.display()
        )));
    }
    let loaded = hecras::load(input)?;
    let rows = loaded.rows(None)?;
    if rows.times.len() < 2
        || rows
            .times
            .windows(2)
            .any(|w| !w[0].is_finite() || !w[1].is_finite() || w[1] <= w[0])
    {
        return Err(Mode2Error::Input(
            "swe-sx requires increasing saved output times".into(),
        ));
    }
    let native = native_drive::read(input, args.mode2_sidecar.as_deref(), &loaded, 0)?;
    let mut cfg = LtsConfig::new(loaded.mesh.gravity);
    cfg.threads = args.threads;
    cfg.eddy = native_drive::plan_eddy(input)?;
    cfg.l_max = 5;
    cfg.f_cfl = 0.7;
    let spec = LtsSpec {
        row0: 0,
        row1: rows.times.len() - 1,
        stop_after_s: 0.0,
        rain: vec![args.rain_scale.unwrap_or(1.)],
        extra: vec![],
        budget_s: 0.0,
        log: 0,
        profile: false,
        timed: false,
        keep_every: 0,
        breach_at: vec![],
    };
    let run = if gpu {
        let on = LtsOnCuda {
            lib: LtsLibrary::load()?,
            device: 0,
        };
        driven_run(&on, &loaded, &rows, &native, None, &spec, cfg)?
    } else {
        driven_run(&LtsOnCpu, &loaded, &rows, &native, None, &spec, cfg)?
    };
    let engine = if gpu { "cuda-lts" } else { "cpu-lts" };
    let provenance = Mode2Provenance::new(&token, engine);
    let state = run
        .states
        .first()
        .ok_or_else(|| Mode2Error::Input("no final Mode 2 state".into()))?;
    loaded.verify_source()?;
    output::write_results_with_root_attrs(
        out,
        &native.driven.mesh,
        state,
        &provenance,
        &loaded.root_attrs,
    )?;
    Ok(
        json!({"physics":"swe-sx", "execution_target":engine, "output_written":true, "out":out,
              "provenance":provenance.receipt(),"regulatory_parity_qualified":false,
              "l_max":5,"f_cfl":0.7,"run":run.report}),
    )
}
