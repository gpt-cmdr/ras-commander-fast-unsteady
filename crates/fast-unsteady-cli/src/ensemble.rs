//! `solve-ensemble`: an opt-in multi-storm driver. One `solve` per rain scale on the same plan,
//! all at once in one process (`concurrent`, the default) or one after another (`sequential`).
//!
//! Each concurrent storm runs the ordinary `solve` command on its own thread with its own
//! `--rain-scale`; with `--solver gpu-amg-vram` every storm owns a VRAM-resident session and
//! CUDA stream, so their kernels and host phases overlap. A storm's result is the result of the
//! same `solve` run alone: storms share process-wide read-only settings and one read-only copy of
//! the plan (the open HDF, the mesh, the property tables, the rain and loss inputs; see
//! `fast_unsteady_bundle::pool`), and no storm reads another's state. Concurrent GPU storms
//! replay the preconditioner cycle without CUDA-graph capture, which cannot run beside another
//! session's hierarchy rebuild. The counters the GPU solver keeps per process (the `gpu_amg`
//! report block) are summed over the storms that ran at once.
//!
//! Concurrent storms spread over every visible CUDA device, or over those of `--gpu-devices`. The
//! plugin chooses a storm's device when the storm creates its session, and a storm that fits on
//! no device waits there until another storm ends (`fast_unsteady_gpu_dw_cuda::devices`). The
//! storms of all devices share the one host copy of the plan.

use fast_unsteady_bundle::pool::Pool;
#[cfg(feature = "gpu-amg")]
use fast_unsteady_gpu_dw_cuda::SessionDevices;
use serde_json::json;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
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
    /// The value of `--gpu-devices`.
    pub gpu_devices: Option<String>,
    /// The flags passed on to every `solve`.
    pub rest: Vec<String>,
}

/// Parses `<PLAN_HDF> --rain-scales X1,X2,... --out-dir DIR [--ensemble-mode M]
/// [--gpu-devices LIST] [solve flags]`.
pub fn parse(args: &[String]) -> Result<Request, String> {
    let mut plan = None;
    let mut scales = None;
    let mut out_dir = None;
    let mut concurrent = true;
    let mut gpu_devices = None;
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
            "--gpu-devices" => {
                gpu_devices = Some(it.next().ok_or("--gpu-devices needs a value")?.clone());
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
        gpu_devices,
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

    /// Whether storms run beside each other.
    fn at_once(&self) -> bool {
        self.concurrent && self.scales.len() > 1
    }

    /// The devices of the storms' sessions. `solver_device` is the value of
    /// `FAST_UNSTEADY_GPU_AMG_DEVICE`, the device of a `solve`.
    #[cfg(feature = "gpu-amg")]
    fn session_devices(&self, solver_device: Option<&str>) -> Result<SessionDevices, String> {
        let Some(list) = &self.gpu_devices else {
            return Ok(if self.at_once() && solver_device.is_none() {
                SessionDevices::Visible
            } else {
                SessionDevices::Configured
            });
        };
        let solver = self.rest.iter().skip_while(|a| *a != "--solver").nth(1);
        if solver.map(String::as_str) != Some("gpu-amg-vram") {
            return Err("--gpu-devices needs --solver gpu-amg-vram".into());
        }
        if solver_device.is_some() {
            return Err(
                "--gpu-devices and FAST_UNSTEADY_GPU_AMG_DEVICE both choose the device; \
                 unset the variable"
                    .into(),
            );
        }
        SessionDevices::parse(list).map_err(|e| format!("--gpu-devices: {e}"))
    }
}

/// Tells the GPU engine where the storms' sessions run and whether they run at once.
#[cfg(feature = "gpu-amg")]
fn prepare_gpu(req: &Request) -> Result<(), String> {
    let solver_device = std::env::var("FAST_UNSTEADY_GPU_AMG_DEVICE").ok();
    let devices = req.session_devices(solver_device.as_deref())?;
    fast_unsteady_gpu_dw_cuda::set_session_devices(devices);
    // Concurrent GPU sessions replay the preconditioner without CUDA-graph capture: one
    // session's capture would forbid another's legacy-stream copies (see
    // `fast_unsteady_gpu_dw_cuda::set_concurrent_sessions`).
    if req.at_once() {
        fast_unsteady_gpu_dw_cuda::set_concurrent_sessions(true);
    }
    Ok(())
}

#[cfg(not(feature = "gpu-amg"))]
fn prepare_gpu(req: &Request) -> Result<(), String> {
    match req.gpu_devices {
        Some(_) => Err("--gpu-devices needs a build with the GPU solver".into()),
        None => Ok(()),
    }
}

/// The device of the calling storm's session, when it had one.
fn storm_device() -> Option<i32> {
    #[cfg(feature = "gpu-amg")]
    let device = fast_unsteady_gpu_dw_cuda::last_session_device();
    #[cfg(not(feature = "gpu-amg"))]
    let device = None;
    device
}

/// What each device did for the storms. Empty when no storm was placed on a device.
fn device_reports() -> Vec<serde_json::Value> {
    #[cfg(feature = "gpu-amg")]
    let reports = fast_unsteady_gpu_dw_cuda::session_device_reports()
        .iter()
        .map(|d| {
            json!({
                "device": d.device,
                "name": d.name,
                "storms": d.stats.sessions,
                "storms_at_once": d.stats.live_peak,
                "shared_static": {
                    "resident_bytes": d.stats.shared_peak_bytes,
                    "saved_bytes": d.stats.saved_peak_bytes,
                },
            })
        })
        .collect();
    #[cfg(not(feature = "gpu-amg"))]
    let reports = Vec::new();
    reports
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

/// How one storm's `solve` ended.
struct StormRun {
    code: ExitCode,
    seconds: f64,
    gpu_device: Option<i32>,
}

/// Runs storms `0..storms`, each on a thread of its own that has entered `pool`, all at once or
/// one after another. A storm that panics exits 101; the others are not disturbed.
///
/// A storm never runs on another storm's thread: values a solve keeps per thread (its rain
/// scale, the model its route was chosen with) must not reach the next storm.
fn run_storms(
    storms: usize,
    concurrent: bool,
    pool: &Arc<Pool>,
    one: impl Fn(usize) -> StormRun + Sync,
) -> Vec<StormRun> {
    let one = &one;
    std::thread::scope(|scope| {
        let spawn = |k: usize| {
            std::thread::Builder::new()
                .name(format!("storm-{k}"))
                .stack_size(STORM_STACK_BYTES)
                .spawn_scoped(scope, move || {
                    let _pooled = pool.enter();
                    one(k)
                })
                .expect("spawn a storm thread")
        };
        let join = |handle: std::thread::ScopedJoinHandle<'_, StormRun>| {
            handle.join().unwrap_or(StormRun {
                code: ExitCode::from(101),
                seconds: f64::NAN,
                gpu_device: None,
            })
        };
        if concurrent {
            let handles: Vec<_> = (0..storms).map(spawn).collect();
            handles.into_iter().map(join).collect()
        } else {
            (0..storms).map(|k| join(spawn(k))).collect()
        }
    })
}

/// Runs the ensemble with `solve` as the per-storm command and prints the JSON summary.
pub fn run(args: &[String], solve: fn(&[String]) -> ExitCode, warning: ExitCode) -> ExitCode {
    let req = match parse(args).and_then(|r| prepare_gpu(&r).map(|()| r)) {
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
    let pool = Pool::new();
    let started = Instant::now();
    let one = |k: usize| {
        let t = Instant::now();
        let code = solve(&req.storm_argv(k));
        StormRun {
            code,
            seconds: t.elapsed().as_secs_f64(),
            gpu_device: storm_device(),
        }
    };
    let results = run_storms(storms, req.concurrent, &pool, one);
    let wall = started.elapsed().as_secs_f64();
    let ok = |c: &ExitCode| *c == ExitCode::SUCCESS || *c == warning;
    let all_ok = results.iter().all(|r| ok(&r.code));
    let per_storm: Vec<_> = results
        .iter()
        .enumerate()
        .map(|(k, r)| {
            json!({
                "storm": k,
                "rain_scale": req.scales[k],
                "out": req.storm_argv(k)[3],
                "ok": ok(&r.code),
                "exit": format!("{:?}", r.code),
                "wall_seconds": r.seconds,
                "gpu_device": r.gpu_device,
            })
        })
        .collect();
    let host = pool.stats();
    println!(
        "{}",
        json!({
            "solve_ensemble": {
                "mode": if req.concurrent { "concurrent" } else { "sequential" },
                "storms": storms,
                "wall_seconds": wall,
                "storms_per_hour": storms as f64 * 3600.0 / wall,
                "all_ok": all_ok,
                "gpu_graph_capture": !req.at_once(),
                "gpu_shared_static": shared_static(),
                "gpu_devices": device_reports(),
                "host_shared": {
                    "plans_opened": host.bundles_opened,
                    "plans_reused": host.bundles_reused,
                    "values_built": host.values_built,
                    "values_reused": host.values_reused,
                },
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

    /// Storms that run at once take every visible device unless a list or the solver's own
    /// device variable says otherwise.
    #[cfg(feature = "gpu-amg")]
    #[test]
    fn the_devices_come_from_the_flag_the_variable_or_what_is_visible() {
        let devices = |extra: &[&str], solver_device: Option<&str>| {
            let mut args = s(&["p", "--out-dir", "d"]);
            args.extend(s(extra));
            parse(&args).unwrap().session_devices(solver_device)
        };
        let two = ["--rain-scales", "1,2", "--solver", "gpu-amg-vram"];
        let with = |more: &[&'static str]| [&two[..], more].concat();
        assert_eq!(devices(&two, None), Ok(SessionDevices::Visible));
        assert_eq!(devices(&two, Some("1")), Ok(SessionDevices::Configured));
        assert_eq!(
            devices(&with(&["--ensemble-mode", "sequential"]), None),
            Ok(SessionDevices::Configured)
        );
        assert_eq!(
            devices(&["--rain-scales", "1"], None),
            Ok(SessionDevices::Configured)
        );
        assert_eq!(
            devices(&with(&["--gpu-devices", "1,0"]), None),
            Ok(SessionDevices::Listed(vec![1, 0]))
        );
        assert_eq!(
            devices(&with(&["--gpu-devices", "auto"]), None),
            Ok(SessionDevices::Visible)
        );
        assert!(devices(&with(&["--gpu-devices", "0,0"]), None).is_err());
        assert!(devices(&with(&["--gpu-devices", "0"]), Some("0")).is_err());
        let cpu = ["--rain-scales", "1,2", "--gpu-devices", "0"];
        assert!(devices(&cpu, None).is_err());
        assert!(devices(&[&cpu[..], &["--solver", "gpu-amg"]].concat(), None).is_err());
    }

    /// `--gpu-devices` belongs to the ensemble and is not handed to `solve`.
    #[test]
    fn the_device_list_is_not_a_solve_flag() {
        let r = parse(&s(&[
            "p",
            "--rain-scales",
            "1",
            "--out-dir",
            "d",
            "--gpu-devices",
            "0,1",
        ]))
        .unwrap();
        assert_eq!(r.gpu_devices.as_deref(), Some("0,1"));
        assert!(r.rest.is_empty());
        assert!(
            parse(&s(&[
                "p",
                "--rain-scales",
                "1",
                "--out-dir",
                "d",
                "--gpu-devices"
            ]))
            .is_err()
        );
    }

    /// Every storm gets a fresh thread inside the pool in both modes, and a panic costs only its
    /// own storm.
    #[test]
    fn storms_run_on_threads_of_their_own_inside_the_pool() {
        use fast_unsteady_bundle::Bundle;
        thread_local! {
            static USED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }
        for concurrent in [true, false] {
            let pool = Pool::new();
            let results = run_storms(4, concurrent, &pool, |k| {
                assert!(!USED.replace(true), "a storm ran on another storm's thread");
                assert!(Bundle::open_shared("no-such-plan.hdf".as_ref(), None).is_err());
                assert!(k != 2, "storm 2 fails");
                StormRun {
                    code: ExitCode::SUCCESS,
                    seconds: k as f64,
                    gpu_device: None,
                }
            });
            let codes: Vec<_> = results.iter().map(|r| r.code).collect();
            let (good, failed) = (ExitCode::SUCCESS, ExitCode::from(101));
            assert_eq!(codes, [good, good, failed, good]);
            assert_eq!(results[3].seconds, 3.0);
            let stats = pool.stats();
            assert_eq!((stats.bundles_opened, stats.bundles_reused), (1, 3));
        }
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
