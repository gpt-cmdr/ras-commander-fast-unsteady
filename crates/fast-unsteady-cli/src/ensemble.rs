//! `solve-ensemble`: an opt-in multi-storm driver. One `solve` per rain scale on the same plan
//! (`--rain-scales`), or one per plan of several plans over one mesh, each with its own
//! hyetograph (`--bundles`, `--manifest`), all at once in one process (`concurrent`, the
//! default) or one after another (`sequential`).
//!
//! Plans of a multi-plan ensemble must have identical `Geometry` groups (compared byte for byte
//! before any storm starts, apart from the times at which HEC-RAS compiled the geometry; the
//! ensemble refuses otherwise). Their storms share one read of the
//! mesh and its property and loss tables ([`Pool::sharing_geometry`]); everything else a plan
//! holds, its rain and boundary forcing included, stays with that plan's storms.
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

mod cpu;
use fast_unsteady_bundle::{Bundle, pool::Pool};
#[cfg(feature = "gpu-amg")]
use fast_unsteady_gpu_dw_cuda::SessionDevices;
use serde_json::json;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

/// Stack of each storm thread: the solve runs as it does on the main thread.
pub(crate) const STORM_STACK_BYTES: usize = 64 << 20;

/// The largest ensemble one command runs.
pub const MAX_STORMS: usize = 64;

#[derive(Debug, PartialEq)]
pub struct Request {
    /// The plan of each storm.
    pub plans: Vec<String>,
    /// The rain scale of each storm; a storm without one solves its plan's rain as read.
    pub scales: Vec<Option<f64>>,
    pub out_dir: PathBuf,
    pub concurrent: bool,
    /// The value of `--gpu-devices`.
    pub gpu_devices: Option<String>,
    pub(crate) cpu: Option<cpu::Packing>,
    /// The flags passed on to every `solve`.
    pub rest: Vec<String>,
}

/// A finite positive rain scale.
pub(crate) fn rain_scale(v: &str, what: &str) -> Result<f64, String> {
    v.trim()
        .parse::<f64>()
        .ok()
        .filter(|x| x.is_finite() && *x > 0.0)
        .ok_or_else(|| format!("{what}: {v} is not a finite positive number"))
}

/// The storms of a `--manifest` file: a JSON list of plan paths, or
/// `{"storms": [{"plan": PATH, "rain_scale": X}, ...]}` (`rain_scale` optional). Relative paths
/// are taken from the manifest's directory.
fn read_manifest(path: &Path) -> Result<(Vec<String>, Vec<Option<f64>>), String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("--manifest: cannot read {}: {e}", path.display()))?;
    let value: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("--manifest {}: {e}", path.display()))?;
    let bad = |what: &str| format!("--manifest {}: {what}", path.display());
    let entries = match &value {
        serde_json::Value::Array(list) => list.clone(),
        serde_json::Value::Object(map) => match map.get("storms") {
            Some(serde_json::Value::Array(list)) if map.len() == 1 => list.clone(),
            _ => return Err(bad("an object needs one key, \"storms\", a list")),
        },
        _ => return Err(bad("expected a list of plans or {\"storms\": [...]}")),
    };
    let dir = path.parent().unwrap_or(Path::new(""));
    let resolve = |p: &str| dir.join(p).to_string_lossy().into_owned();
    let mut plans = Vec::new();
    let mut scales = Vec::new();
    for (k, entry) in entries.iter().enumerate() {
        let (plan, scale) = match entry {
            serde_json::Value::String(p) => (p.as_str(), None),
            serde_json::Value::Object(storm) => {
                if let Some(key) = storm.keys().find(|k| *k != "plan" && *k != "rain_scale") {
                    return Err(bad(&format!("storm {k}: unknown key {key:?}")));
                }
                let plan = storm
                    .get("plan")
                    .and_then(serde_json::Value::as_str)
                    .ok_or_else(|| bad(&format!("storm {k} needs \"plan\", a path")))?;
                let scale = match storm.get("rain_scale") {
                    None => None,
                    Some(x) => Some(
                        x.as_f64()
                            .filter(|x| x.is_finite() && *x > 0.0)
                            .ok_or_else(|| {
                                bad(&format!(
                                    "storm {k}: rain_scale is not a finite positive number"
                                ))
                            })?,
                    ),
                };
                (plan, scale)
            }
            _ => return Err(bad(&format!("storm {k} is neither a path nor an object"))),
        };
        if plan.is_empty() {
            return Err(bad(&format!("storm {k} has an empty plan path")));
        }
        plans.push(resolve(plan));
        scales.push(scale);
    }
    Ok((plans, scales))
}

/// Parses `<PLAN_HDF> --rain-scales X1,X2,...` or `--bundles P1,P2,... [--rain-scales ...]` or
/// `--manifest FILE`, then `--out-dir DIR [--ensemble-mode M] [--gpu-devices LIST]
/// [solve flags]`.
pub fn parse(args: &[String]) -> Result<Request, String> {
    let mut plan = None;
    let mut bundles: Option<Vec<String>> = None;
    let mut manifest = None;
    let mut scales: Option<Vec<f64>> = None;
    let mut out_dir = None;
    let mut concurrent = true;
    let mut gpu_devices = None;
    let mut cpu = cpu::Options::default();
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
                    .map(|v| rain_scale(v, "--rain-scales"))
                    .collect::<Result<Vec<_>, _>>()?;
                if parsed.is_empty() || parsed.len() > MAX_STORMS {
                    return Err(format!("--rain-scales needs 1 to {MAX_STORMS} storms"));
                }
                scales = Some(parsed);
            }
            "--bundles" => {
                let list = it
                    .next()
                    .ok_or("--bundles needs a comma-separated list of plan HDFs")?;
                let parsed: Vec<String> = list.split(',').map(|p| p.trim().to_owned()).collect();
                if parsed.iter().any(String::is_empty) {
                    return Err("--bundles: an empty plan path".into());
                }
                bundles = Some(parsed);
            }
            "--manifest" => {
                manifest = Some(PathBuf::from(it.next().ok_or("--manifest needs a file")?));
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
            "--cpu-workers" | "--cpu-threads-per-worker" => {
                let value = it
                    .next()
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| format!("{a} needs a positive integer"))?;
                if a == "--cpu-workers" {
                    cpu.workers = Some(value)
                } else {
                    cpu.threads = Some(value)
                }
            }
            "--cpu-pin" => cpu.pin = Some(it.next().ok_or("--cpu-pin needs a mode")?.clone()),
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
    let (plans, scales) = match (plan, bundles, manifest) {
        (Some(plan), None, None) => {
            let scales = scales.ok_or("solve-ensemble needs --rain-scales")?;
            (
                vec![plan; scales.len()],
                scales.into_iter().map(Some).collect(),
            )
        }
        (None, Some(plans), None) => {
            let scales = match scales {
                None => vec![None; plans.len()],
                Some(s) if s.len() == plans.len() => s.into_iter().map(Some).collect(),
                Some(s) => {
                    return Err(format!(
                        "--rain-scales has {} values for {} --bundles",
                        s.len(),
                        plans.len()
                    ));
                }
            };
            (plans, scales)
        }
        (None, None, Some(path)) => {
            if scales.is_some() {
                return Err("--rain-scales does not go with --manifest; \
                            give each storm's rain_scale in the manifest"
                    .into());
            }
            read_manifest(&path)?
        }
        (None, None, None) => {
            return Err("solve-ensemble needs <PLAN_HDF>, --bundles or --manifest".into());
        }
        _ => return Err("give one of <PLAN_HDF>, --bundles and --manifest".into()),
    };
    if plans.is_empty() || plans.len() > MAX_STORMS {
        return Err(format!("solve-ensemble needs 1 to {MAX_STORMS} storms"));
    }
    let cpu = cpu.finish(plans.len(), concurrent, gpu_devices.is_some(), &mut rest)?;
    Ok(Request {
        cpu,
        plans,
        scales,
        out_dir: out_dir.ok_or("solve-ensemble needs --out-dir")?,
        concurrent,
        gpu_devices,
        rest,
    })
}

/// The `solve` flags that take a value.
pub(crate) fn takes_value(flag: &str) -> bool {
    matches!(
        flag,
        "--x"
            | "--ic-oracle"
            | "--backend"
            | "--fv-backend"
            | "--solver"
            | "--output-profile"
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
            self.plans[k].clone(),
            "--out".to_owned(),
            out.to_string_lossy().into_owned(),
        ];
        if let Some(scale) = self.scales[k] {
            argv.extend(["--rain-scale".to_owned(), format!("{scale:?}")]);
        }
        argv.extend(self.rest.iter().cloned());
        argv
    }

    /// The number of storms.
    pub fn storms(&self) -> usize {
        self.plans.len()
    }

    /// Whether the storms solve more than one plan.
    fn several_plans(&self) -> bool {
        self.plans.iter().any(|p| *p != self.plans[0])
    }

    /// The `--x` value passed on to every `solve`.
    fn geometry_token(&self) -> Option<&str> {
        let at = self.rest.iter().position(|a| a == "--x")?;
        self.rest.get(at + 1).map(String::as_str)
    }

    /// Whether storms run beside each other.
    fn at_once(&self) -> bool {
        self.concurrent && self.storms() > 1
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
pub(crate) fn prepare_gpu(req: &Request) -> Result<(), String> {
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
pub(crate) fn prepare_gpu(req: &Request) -> Result<(), String> {
    match req.gpu_devices {
        Some(_) => Err("--gpu-devices needs a build with the GPU solver".into()),
        None => Ok(()),
    }
}

/// The device of the calling storm's session, when it had one.
pub(crate) fn storm_device() -> Option<i32> {
    #[cfg(feature = "gpu-amg")]
    let device = fast_unsteady_gpu_dw_cuda::last_session_device();
    #[cfg(not(feature = "gpu-amg"))]
    let device = None;
    device
}

/// What each device did for the storms. Empty when no storm was placed on a device.
pub(crate) fn device_reports() -> Vec<serde_json::Value> {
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
pub(crate) fn shared_static() -> serde_json::Value {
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

impl StormRun {
    fn panicked() -> Self {
        Self {
            code: ExitCode::from(101),
            seconds: f64::NAN,
            gpu_device: None,
        }
    }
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
            handle.join().unwrap_or_else(|_| StormRun::panicked())
        };
        if concurrent {
            let handles: Vec<_> = (0..storms).map(spawn).collect();
            handles.into_iter().map(join).collect()
        } else {
            (0..storms).map(|k| join(spawn(k))).collect()
        }
    })
}

/// Opens every plan of a multi-plan ensemble in `pool` (which shares geometry) and refuses
/// plans whose `Geometry` group differs from the first plan's, before any storm starts.
fn check_one_mesh(req: &Request, pool: &Arc<Pool>) -> Result<(), String> {
    let _entered = pool.enter();
    let mut opened: Vec<(&str, Arc<Bundle>)> = Vec::new();
    for plan in &req.plans {
        if opened.iter().any(|(p, _)| *p == plan.as_str()) {
            continue;
        }
        let bundle = Bundle::open_shared(Path::new(plan), req.geometry_token())
            .map_err(|e| format!("{plan}: {e}"))?;
        opened.push((plan, bundle));
    }
    let (first, mesh) = &opened[0];
    for (plan, bundle) in &opened[1..] {
        if !bundle.shares_geometry_with(mesh) {
            let why = match mesh.h5.mesh_difference(&bundle.h5, "Geometry") {
                Ok(Some(d)) => d,
                Ok(None) => "not shared".to_owned(),
                Err(e) => e,
            };
            return Err(format!(
                "{plan} is not on the mesh of {first} ({why}); \
                 the plans of one ensemble must have identical Geometry groups"
            ));
        }
    }
    Ok(())
}

type WriteJob = Box<dyn FnOnce() -> ExitCode + Send>;
type Pending = (usize, Instant, WriteJob);

/// Finalizers share the HDF codec pool. The bounded queue applies backpressure
/// after GPU sessions have dropped, independently of the live row sinks.
pub struct Writer<'a> {
    queue: &'a std::sync::mpsc::SyncSender<Pending>,
    storm: usize,
    started: Instant,
}

impl Writer<'_> {
    pub fn submit(&self, write: impl FnOnce() -> ExitCode + Send + 'static) -> ExitCode {
        match self.queue.send((self.storm, self.started, Box::new(write))) {
            Ok(()) => ExitCode::SUCCESS, // provisional until the writer joins
            Err(_) => ExitCode::FAILURE,
        }
    }
}

type Jobs = Arc<std::sync::Mutex<std::sync::mpsc::Receiver<Pending>>>;
fn write_results(queue: Jobs) -> Vec<(usize, ExitCode, f64)> {
    // Release the receiver lock before encoding, also on a writer panic.
    std::iter::from_fn(|| queue.lock().unwrap().recv().ok())
        .map(|(k, start, write)| {
            let code = std::panic::catch_unwind(std::panic::AssertUnwindSafe(write))
                .unwrap_or(ExitCode::from(101));
            (k, code, start.elapsed().as_secs_f64())
        })
        .collect()
}

/// Runs the ensemble with `solve` as the per-storm command and prints the JSON summary.
pub fn run(
    args: &[String],
    solve: fn(&[String], Option<Writer<'_>>) -> ExitCode,
    warning: ExitCode,
) -> ExitCode {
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
    let storms = req.storms();
    let pool = if req.several_plans() {
        Pool::sharing_geometry()
    } else {
        Pool::new()
    };
    let started = Instant::now();
    if req.several_plans()
        && let Err(e) = check_one_mesh(&req, &pool)
    {
        eprintln!("fast-unsteady: {e}");
        return ExitCode::from(2);
    }
    // No extra compressor pool per storm. Cap simultaneous final images
    // even on large hosts, where each may contain gigabytes of series.
    // CPU workers (`cpu`) write their own files on their own cores.
    let workers = if req.cpu.is_some() {
        0
    } else if req.concurrent {
        fast_unsteady_h5::writer_count().min(storms)
    } else {
        1
    };
    let (queue, jobs) = std::sync::mpsc::sync_channel(workers.max(1));
    let jobs = Arc::new(std::sync::Mutex::new(jobs));
    let writers: Vec<_> = (0..workers)
        .map(|i| {
            let jobs = jobs.clone();
            std::thread::Builder::new()
                .name(format!("ensemble-writer-{i}"))
                .stack_size(STORM_STACK_BYTES)
                .spawn(move || write_results(jobs))
                .expect("spawn ensemble writer")
        })
        .collect();
    drop(jobs);
    let one = |k: usize| {
        let t = Instant::now();
        let code = solve(
            &req.storm_argv(k),
            req.cpu.is_none().then_some(Writer {
                queue: &queue,
                storm: k,
                started: t,
            }),
        );
        StormRun {
            code,
            seconds: t.elapsed().as_secs_f64(),
            gpu_device: storm_device(),
        }
    };
    let runs = match &req.cpu {
        Some(cpu) => cpu.run(storms, &pool, one),
        None => Ok(run_storms(storms, req.concurrent, &pool, one)),
    };
    drop(queue);
    let writes: Vec<_> = writers
        .into_iter()
        .flat_map(|w| w.join().expect("join ensemble writer"))
        .collect();
    let mut results = match runs {
        Ok(results) => results,
        Err(error) => {
            eprintln!("fast-unsteady: CPU packing: {error}");
            return ExitCode::FAILURE;
        }
    };
    for (k, code, seconds) in writes {
        results[k].code = code;
        results[k].seconds = seconds;
    }
    let wall = started.elapsed().as_secs_f64();
    let ok = |c: &ExitCode| *c == ExitCode::SUCCESS || *c == warning;
    let all_ok = results.iter().all(|r| ok(&r.code));
    let per_storm: Vec<_> = results
        .iter()
        .enumerate()
        .map(|(k, r)| {
            json!({
                "storm": k,
                "plan": req.plans[k],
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
                "cpu_packing": req.cpu,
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
                    "meshes": if req.several_plans() { json!(host.geometries) } else { json!(1) },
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
    fn the_writer_drains_and_attributes_failures_to_the_right_storm() {
        let (queue, jobs) = std::sync::mpsc::sync_channel(1);
        let worker =
            std::thread::spawn(move || write_results(Arc::new(std::sync::Mutex::new(jobs))));
        for k in [2, 0, 1] {
            let writer = Writer {
                queue: &queue,
                storm: k,
                started: Instant::now(),
            };
            assert_eq!(
                writer.submit(move || match k {
                    2 => ExitCode::FAILURE,
                    0 => panic!("encoder failed"),
                    _ => ExitCode::from(4),
                }),
                ExitCode::SUCCESS
            );
        }
        drop(queue);
        let done: Vec<_> = worker
            .join()
            .unwrap()
            .into_iter()
            .map(|(k, rc, _)| (k, rc))
            .collect();
        assert_eq!(
            done,
            [
                (2, ExitCode::FAILURE),
                (0, ExitCode::from(101)),
                (1, ExitCode::from(4))
            ]
        );
    }

    #[test]
    fn envelope_profile_is_passed_to_each_storm() {
        let r = parse(&s(&[
            "plan",
            "--out-dir",
            "out",
            "--rain-scales",
            "1,2",
            "--output-profile",
            "envelope-only",
        ]))
        .unwrap();
        for k in 0..2 {
            let argv = r.storm_argv(k);
            assert!(
                super::super::parse(&argv[1..])
                    .unwrap()
                    .switches
                    .envelope_only
            );
        }
        assert!(super::super::parse(&s(&["--output-profile", "bad"])).is_err());
        assert!(
            !super::super::parse(&s(&["--output-profile", "full"]))
                .unwrap()
                .switches
                .envelope_only
        );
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
        assert_eq!(r.scales, vec![Some(0.5), Some(1.0), Some(2.0)]);
        assert_eq!(r.plans, vec!["plan.tmp.hdf"; 3]);
        assert!(!r.several_plans());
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

    /// `--bundles` gives one storm per plan; each solves its own rain unless `--rain-scales`
    /// gives one scale per plan.
    #[test]
    fn bundles_give_one_storm_per_plan() {
        let r = parse(&s(&[
            "--bundles",
            "a.p01.tmp.hdf,b.p02.tmp.hdf",
            "--out-dir",
            "ens",
            "--x",
            "x01",
        ]))
        .unwrap();
        assert_eq!(r.plans, ["a.p01.tmp.hdf", "b.p02.tmp.hdf"]);
        assert_eq!(r.scales, [None, None]);
        assert!(r.several_plans());
        assert_eq!(r.geometry_token(), Some("x01"));
        let out = PathBuf::from("ens").join("storm-1.hdf");
        assert_eq!(
            r.storm_argv(1),
            s(&[
                "solve",
                "b.p02.tmp.hdf",
                "--out",
                &out.to_string_lossy(),
                "--x",
                "x01"
            ])
        );
        let scaled = parse(&s(&[
            "--bundles",
            "a.p01.tmp.hdf,b.p02.tmp.hdf",
            "--rain-scales",
            "1,0.5",
            "--out-dir",
            "ens",
        ]))
        .unwrap();
        assert_eq!(scaled.scales, [Some(1.0), Some(0.5)]);
        assert_eq!(scaled.storm_argv(1)[4..], s(&["--rain-scale", "0.5"]));
        let wrong_count = ["--bundles", "a,b", "--rain-scales", "1", "--out-dir", "d"];
        assert!(parse(&s(&wrong_count)).is_err());
        assert!(parse(&s(&["p", "--bundles", "a,b", "--out-dir", "d"])).is_err());
        assert!(parse(&s(&["--bundles", "a,,b", "--out-dir", "d"])).is_err());
        assert!(parse(&s(&["--out-dir", "d"])).is_err());
        let too_many = vec!["a"; MAX_STORMS + 1].join(",");
        assert!(parse(&s(&["--bundles", &too_many, "--out-dir", "d"])).is_err());
    }

    /// A manifest lists plans, as paths or as storms with an optional rain scale, relative to
    /// the manifest's directory.
    #[test]
    fn a_manifest_lists_the_storms() {
        let dir = std::env::temp_dir().join(format!("fu-ensemble-manifest-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let write = |name: &str, text: &str| {
            let path = dir.join(name);
            std::fs::write(&path, text).unwrap();
            path.to_string_lossy().into_owned()
        };
        let parse_with = |manifest: &str, extra: &[&str]| {
            let mut args = s(&["--manifest", manifest, "--out-dir", "d"]);
            args.extend(s(extra));
            parse(&args)
        };
        let list = write("list.json", r#"["a.p01.tmp.hdf", "b.p02.tmp.hdf"]"#);
        let r = parse_with(&list, &[]).unwrap();
        let at = |p: &str| dir.join(p).to_string_lossy().into_owned();
        assert_eq!(r.plans, [at("a.p01.tmp.hdf"), at("b.p02.tmp.hdf")]);
        assert_eq!(r.scales, [None, None]);
        let storms = write(
            "storms.json",
            r#"{"storms": [{"plan": "a.p01.tmp.hdf", "rain_scale": 2}, {"plan": "b.p02.tmp.hdf"}]}"#,
        );
        let r = parse_with(&storms, &[]).unwrap();
        assert_eq!(r.scales, [Some(2.0), None]);
        assert!(parse_with(&storms, &["--rain-scales", "1,1"]).is_err());
        for bad in [
            r#"{"storms": [{"plan": "a", "rain_scale": -1}]}"#,
            r#"{"storms": [{"plan": "a", "scale": 1}]}"#,
            r#"{"storms": [{"rain_scale": 1}]}"#,
            r#"{"storms": [], "x": 1}"#,
            "[]",
            r#"[""]"#,
            "[1]",
            r#""a""#,
            "not json",
        ] {
            let path = write("bad.json", bad);
            assert!(parse_with(&path, &[]).is_err(), "{bad}");
        }
        assert!(parse_with(&at("missing.json"), &[]).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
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
