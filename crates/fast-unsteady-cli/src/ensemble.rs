//! `solve-ensemble`: an opt-in multi-storm driver. One `solve` per rain scale on the same plan,
//! all at once in one process (`concurrent`, the default) or one after another (`sequential`).
//!
//! Each concurrent storm runs the ordinary `solve` command on its own thread with its own
//! `--rain-scale`; with `--solver gpu-amg-vram` every storm owns a VRAM-resident session and
//! CUDA stream on the shared device, so their kernels and host phases overlap. A storm's result
//! is the result of the same `solve` run alone: storms share only process-wide read-only
//! settings, and no storm reads another's state. Concurrent GPU storms replay the
//! preconditioner cycle without CUDA-graph capture, which cannot run beside another session's
//! hierarchy rebuild. The counters the GPU solver keeps per process (the `gpu_amg` report
//! block) are summed over the storms that ran at once.

use serde_json::json;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

/// Stack of each storm thread: the solve runs as it does on the main thread.
const STORM_STACK_BYTES: usize = 64 << 20;

/// The largest ensemble one command runs.
pub const MAX_STORMS: usize = 64;

#[derive(Debug, PartialEq)]
pub struct Request {
    pub plan: String,
    pub scales: Vec<f64>,
    pub out_dir: PathBuf,
    pub concurrent: bool,
    /// The flags passed on to every `solve`.
    pub rest: Vec<String>,
}

/// Parses `<PLAN_HDF> --rain-scales X1,X2,... --out-dir DIR [--ensemble-mode M] [solve flags]`.
pub fn parse(args: &[String]) -> Result<Request, String> {
    let mut plan = None;
    let mut scales = None;
    let mut out_dir = None;
    let mut concurrent = true;
    let mut rest = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--rain-scales" => {
                let list = it
                    .next()
                    .ok_or("--rain-scales needs a comma-separated list")?;
                let parsed = list
                    .split(',')
                    .map(|v| {
                        v.trim()
                            .parse::<f64>()
                            .ok()
                            .filter(|x| x.is_finite() && *x > 0.0)
                            .ok_or_else(|| {
                                format!("--rain-scales: {v} is not a finite positive number")
                            })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                if parsed.is_empty() || parsed.len() > MAX_STORMS {
                    return Err(format!("--rain-scales needs 1 to {MAX_STORMS} storms"));
                }
                scales = Some(parsed);
            }
            "--out-dir" => {
                out_dir = Some(PathBuf::from(it.next().ok_or("--out-dir needs a value")?))
            }
            "--ensemble-mode" => {
                concurrent = match it.next().map(String::as_str) {
                    Some("concurrent") => true,
                    Some("sequential") => false,
                    _ => return Err("--ensemble-mode must be concurrent or sequential".into()),
                }
            }
            "--out" | "--rain-scale" => {
                return Err(format!(
                    "{a} is set per storm by solve-ensemble; use --out-dir and --rain-scales"
                ));
            }
            flag if flag.starts_with("--") => {
                rest.push(flag.to_owned());
                // A value follows every solve flag that takes one; pass it on unchanged.
                if takes_value(flag) {
                    rest.push(
                        it.next()
                            .ok_or_else(|| format!("{flag} needs a value"))?
                            .clone(),
                    );
                }
            }
            p if plan.is_none() => plan = Some(p.to_owned()),
            p => return Err(format!("solve-ensemble takes one plan, got another: {p}")),
        }
    }
    Ok(Request {
        plan: plan.ok_or("solve-ensemble needs <PLAN_HDF>")?,
        scales: scales.ok_or("solve-ensemble needs --rain-scales")?,
        out_dir: out_dir.ok_or("solve-ensemble needs --out-dir")?,
        concurrent,
        rest,
    })
}

/// The `solve` flags that take a value.
fn takes_value(flag: &str) -> bool {
    matches!(
        flag,
        "--x"
            | "--ic-oracle"
            | "--backend"
            | "--fv-backend"
            | "--solver"
            | "--threads"
            | "--faer-threads"
            | "--rust-mode"
            | "--spd-cache-mb"
            | "--allow-unqualified-feature"
            | "--screening-ratio"
            | "--screening-macro-dt"
            | "--repeat"
    )
}

impl Request {
    /// The `solve` command line of storm `k`.
    pub fn storm_argv(&self, k: usize) -> Vec<String> {
        let out = self.out_dir.join(format!("storm-{k}.hdf"));
        let mut argv = vec![
            "solve".to_owned(),
            self.plan.clone(),
            "--out".to_owned(),
            out.to_string_lossy().into_owned(),
            "--rain-scale".to_owned(),
            format!("{:?}", self.scales[k]),
        ];
        argv.extend(self.rest.iter().cloned());
        argv
    }
}

/// The device memory of the static arrays concurrent GPU storms shared, or null when none did.
fn shared_static() -> serde_json::Value {
    #[cfg(feature = "gpu-amg")]
    if fast_unsteady_gpu_dw_cuda::concurrent_sessions()
        && let Ok(lib) = fast_unsteady_gpu_dw_cuda::AgmgLibrary::global()
        && let Some((resident, saved)) = lib.dw_shared_peak()
    {
        return json!({"resident_bytes": resident, "saved_bytes": saved});
    }
    serde_json::Value::Null
}

/// Runs the ensemble with `solve` as the per-storm command and prints the JSON summary.
pub fn run(args: &[String], solve: fn(&[String]) -> ExitCode, warning: ExitCode) -> ExitCode {
    let req = match parse(args) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("fast-unsteady: {e}");
            return ExitCode::from(2);
        }
    };
    if let Err(e) = std::fs::create_dir_all(&req.out_dir) {
        eprintln!(
            "fast-unsteady: cannot create {}: {e}",
            req.out_dir.display()
        );
        return ExitCode::from(1);
    }
    let storms = req.scales.len();
    // Concurrent GPU sessions replay the preconditioner without CUDA-graph capture: one
    // session's capture would forbid another's legacy-stream copies (see
    // `fast_unsteady_gpu_dw_cuda::set_concurrent_sessions`).
    #[cfg(feature = "gpu-amg")]
    if req.concurrent && storms > 1 {
        fast_unsteady_gpu_dw_cuda::set_concurrent_sessions(true);
    }
    let started = Instant::now();
    let one = |k: usize| {
        let t = Instant::now();
        let code = solve(&req.storm_argv(k));
        (code, t.elapsed().as_secs_f64())
    };
    let results: Vec<(ExitCode, f64)> = if req.concurrent {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..storms)
                .map(|k| {
                    std::thread::Builder::new()
                        .name(format!("storm-{k}"))
                        .stack_size(STORM_STACK_BYTES)
                        .spawn_scoped(scope, move || one(k))
                        .expect("spawn a storm thread")
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or((ExitCode::from(101), f64::NAN)))
                .collect()
        })
    } else {
        (0..storms).map(one).collect()
    };
    let wall = started.elapsed().as_secs_f64();
    let ok = |c: &ExitCode| *c == ExitCode::SUCCESS || *c == warning;
    let all_ok = results.iter().all(|(c, _)| ok(c));
    let per_storm: Vec<_> = results
        .iter()
        .enumerate()
        .map(|(k, (code, secs))| {
            json!({
                "storm": k,
                "rain_scale": req.scales[k],
                "out": req.storm_argv(k)[3],
                "ok": ok(code),
                "exit": format!("{code:?}"),
                "wall_seconds": secs,
            })
        })
        .collect();
    println!(
        "{}",
        json!({
            "solve_ensemble": {
                "mode": if req.concurrent { "concurrent" } else { "sequential" },
                "storms": storms,
                "wall_seconds": wall,
                "storms_per_hour": storms as f64 * 3600.0 / wall,
                "all_ok": all_ok,
                "gpu_graph_capture": !(req.concurrent && storms > 1),
                "gpu_shared_static": shared_static(),
                "per_storm": per_storm,
                "unqualified": true,
            }
        })
    );
    if all_ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| (*x).to_owned()).collect()
    }

    #[test]
    fn parses_storms_and_passes_solve_flags_on() {
        let r = parse(&s(&[
            "plan.tmp.hdf",
            "--rain-scales",
            "0.5,1,2",
            "--solver",
            "gpu-amg-vram",
            "--out-dir",
            "ens",
            "--allow-unqualified-feature",
            "solver.gpu_dw_vram",
            "--ensemble-mode",
            "sequential",
        ]))
        .unwrap();
        assert_eq!(r.scales, vec![0.5, 1.0, 2.0]);
        assert!(!r.concurrent);
        assert_eq!(
            r.storm_argv(2),
            s(&[
                "solve",
                "plan.tmp.hdf",
                "--out",
                &PathBuf::from("ens").join("storm-2.hdf").to_string_lossy(),
                "--rain-scale",
                "2.0",
                "--solver",
                "gpu-amg-vram",
                "--allow-unqualified-feature",
                "solver.gpu_dw_vram",
            ])
        );
    }

    #[test]
    fn refuses_bad_requests() {
        assert!(parse(&s(&["p", "--out-dir", "d"])).is_err());
        assert!(parse(&s(&["p", "--rain-scales", "1,-2", "--out-dir", "d"])).is_err());
        assert!(parse(&s(&["p", "--rain-scales", "1,nan", "--out-dir", "d"])).is_err());
        assert!(
            parse(&s(&[
                "p",
                "--rain-scales",
                "1",
                "--out-dir",
                "d",
                "--out",
                "x"
            ]))
            .is_err()
        );
        assert!(parse(&s(&["p", "q", "--rain-scales", "1", "--out-dir", "d"])).is_err());
        assert!(
            parse(&s(&[
                "p",
                "--rain-scales",
                "1",
                "--out-dir",
                "d",
                "--ensemble-mode",
                "x"
            ]))
            .is_err()
        );
    }
}
