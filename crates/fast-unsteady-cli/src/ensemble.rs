//! `solve-ensemble`: an opt-in multi-storm driver. One `solve` per rain scale on the same plan
//! (`--rain-scales`), or one per plan of several plans over one mesh, each with its own
//! hyetograph (`--bundles`, `--manifest`), all at once in one process (`concurrent`, the
//! default) or one after another (`sequential`).
//!
//! Plans must agree on mesh topology, terrain, structures and face hydraulics. Compiled
//! Manning's n and loss parameters may vary. Only plans with identical geometry also share
//! those inputs and derived uploads ([`Pool::sharing_geometry`]).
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

mod checkpoint;
mod members;
pub(crate) use members::Member;
pub(crate) mod cpu;
use crate::provenance::{self, RunProvenance};
use crate::solver_env::SettingRefusal;
use fast_unsteady_2d::{step_stats, volume_balance};
use fast_unsteady_bundle::{Bundle, OpenOptions, pool::Pool};
#[cfg(feature = "gpu-amg")]
use fast_unsteady_gpu_dw_cuda::SessionDevices;
use fast_unsteady_h5::campaign::{AreaPeakRow, CampaignPack, StormMeta};
use fast_unsteady_h5::flush::{AsyncFlusher, allocate_stage_path, flush_staged_file};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use checkpoint::Checkpoints;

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
    /// Present only for a single plan with a boundary manifest.
    pub(crate) members: Option<Vec<Member>>,
    pub out_dir: PathBuf,
    pub concurrent: bool,
    /// Prefer storms of similar intensity together on the shared mesh.
    /// Default on for VRAM-resident runs, off otherwise.
    pub cluster_storms: bool,
    pub(crate) cpu_fork: bool,
    /// The value of `--gpu-devices`.
    pub gpu_devices: Option<String>,
    pub(crate) cpu: Option<cpu::Packing>,
    /// Optional single-file multi-storm campaign pack (`--campaign-pack` / `--envelope-pack`).
    pub campaign_pack: Option<PathBuf>,
    /// Completed storms between two checkpoints of a pack-only ensemble; 0 writes none.
    pub campaign_checkpoint: usize,
    /// Optional override for the async writer thread pool (`--writer-threads N`).
    pub writer_threads: Option<usize>,
    /// Optional local NVMe staging directory for async 16 MiB contiguous flush (`--stage-dir`).
    pub stage_dir: Option<PathBuf>,
    /// The flags passed on to every `solve`.
    pub rest: Vec<String>,
    #[cfg(feature = "gpu-amg")]
    pub(crate) warmup_fork: bool,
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
/// `[<PLAN_HDF>] --manifest FILE`, then `--out-dir DIR [--ensemble-mode M] [--gpu-devices LIST]
/// [solve flags]`.
pub fn parse(args: &[String]) -> Result<Request, String> {
    let mut plan = None;
    let mut bundles: Option<Vec<String>> = None;
    let mut manifest = None;
    let mut scales: Option<Vec<f64>> = None;
    let mut out_dir = None;
    let mut concurrent = true;
    let mut cluster_storms = None;
    let mut fork_request = None;
    let mut gpu_devices = None;
    let mut campaign_pack = None;
    let mut campaign_checkpoint = None;
    let mut writer_threads = None;
    let mut stage_dir = None;
    let mut cpu = cpu::Options::default();
    let mut rest = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--warmup-fork" | "--no-warmup-fork" => {
                if fork_request.replace(a == "--warmup-fork").is_some() {
                    return Err("choose one warm-up fork setting".into());
                }
            }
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
                if manifest.is_some() {
                    return Err("give --manifest only once".into());
                }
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
            "--cpu-workers" | "--cpu-threads-per-worker" | "--cpu-pin" => {
                let mut value = || {
                    it.next()
                        .cloned()
                        .ok_or_else(|| format!("{a} needs a value"))
                };
                cpu.take(a, &mut value)?;
            }
            "--cluster-storms" | "--no-cluster-storms" => {
                if cluster_storms.replace(a == "--cluster-storms").is_some() {
                    return Err("choose one storm clustering setting".into());
                }
            }
            "--gpu-devices" => {
                gpu_devices = Some(it.next().ok_or("--gpu-devices needs a value")?.clone());
            }
            "--campaign-pack" | "--envelope-pack" => {
                campaign_pack = Some(PathBuf::from(
                    it.next().ok_or(format!("{a} needs a file path"))?,
                ));
            }
            "--campaign-checkpoint" => {
                let storms = it.next().and_then(|v| v.parse::<usize>().ok());
                campaign_checkpoint =
                    Some(storms.ok_or("--campaign-checkpoint needs a number of storms, or 0")?);
            }
            "--writer-threads" => {
                let n: usize = it
                    .next()
                    .ok_or("--writer-threads needs a positive integer")?
                    .parse()
                    .map_err(|_| "--writer-threads needs a positive integer")?;
                if n == 0 || n > 16 {
                    return Err("--writer-threads must be between 1 and 16".into());
                }
                writer_threads = Some(n);
            }
            "--stage-dir" => {
                let dir = it
                    .next()
                    .ok_or("--stage-dir needs a local staging directory path")?;
                if dir.trim().is_empty() {
                    return Err("--stage-dir path must not be empty".into());
                }
                stage_dir = Some(PathBuf::from(dir));
                // Also forward to each storm's `solve` so it writes locally before async flush.
                rest.push("--stage-dir".to_owned());
                rest.push(dir.clone());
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
    let mut members = None;
    let (plans, scales) = match (plan, bundles, manifest) {
        (Some(plan), None, Some(path)) => {
            if scales.is_some() {
                return Err("--rain-scales does not go with --manifest".into());
            }
            if rest.iter().any(|s| s == "--correct-bc-node-index") {
                return Err("--correct-bc-node-index needs an unshared plan and cannot be used with a boundary manifest".into());
            }
            let list = members::read(&path)?;
            let n = list.len();
            members = Some(list);
            (vec![plan; n], vec![None; n])
        }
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
        _ => return Err("--bundles cannot be combined with <PLAN_HDF> or --manifest".into()),
    };
    if plans.is_empty() || plans.len() > MAX_STORMS {
        return Err(format!("solve-ensemble needs 1 to {MAX_STORMS} storms"));
    }
    // The pool verifies the common mesh before starting any solve. Both forks
    // compare the complete warm-up manifest before adopting a snapshot.
    let resident = rest.windows(2).any(|a| a == ["--solver", "gpu-amg-vram"]);
    let enabled = fork_request.unwrap_or(true);
    let gpu_eligible = cfg!(feature = "gpu-amg")
        && rest
            .windows(2)
            .any(|a| a == ["--allow-unqualified-feature", "solver.gpu_swe"]);
    if resident && fork_request == Some(true) && !gpu_eligible {
        return Err("--warmup-fork on the GPU needs a GPU build and solver.gpu_swe".into());
    }
    #[cfg(feature = "gpu-amg")]
    let warmup_fork = resident && enabled && gpu_eligible;
    let cpu_fork = enabled && !resident;
    let cluster_storms = cluster_storms.unwrap_or(resident);
    let cpu = cpu.finish(plans.len(), concurrent, gpu_devices.is_some(), &mut rest)?;
    // When `--campaign-pack` is requested with no explicit `--output-profile`, default each
    // storm to `envelope-only` so the pack writes one contiguous `[N_storms, N_cells]` matrix
    // without emitting N redundant full plan HDFs.
    if campaign_pack.is_some() && !rest.iter().any(|flag| flag == "--output-profile") {
        rest.push("--output-profile".to_owned());
        rest.push("envelope-only".to_owned());
    }
    Ok(Request {
        cpu,
        plans,
        scales,
        members,
        out_dir: out_dir.ok_or("solve-ensemble needs --out-dir")?,
        concurrent,
        cluster_storms,
        cpu_fork,
        gpu_devices,
        #[cfg(feature = "gpu-amg")]
        warmup_fork,
        campaign_pack,
        campaign_checkpoint: campaign_checkpoint.unwrap_or(1),
        writer_threads,
        stage_dir,
        rest,
    })
}

/// The `solve` flags that take a value.
pub(crate) fn takes_value(flag: &str) -> bool {
    crate::VALUE_FLAGS.contains(&flag)
}

/// Preferred maximum intensity ratio within a wave, subject to feeding every device.
pub const HOMOGENEITY_RATIO: f64 = 1.5;

impl Request {
    fn cluster_width(&self) -> usize {
        #[cfg(feature = "gpu-amg")]
        if self.flag_value("--solver") == Some("gpu-amg-vram") {
            let configured = std::env::var("FAST_UNSTEADY_GPU_AMG_DEVICE").ok();
            return match self.session_devices(configured.as_deref()) {
                Ok(SessionDevices::Listed(ids)) => ids.len(),
                Ok(SessionDevices::Visible) => fast_unsteady_gpu_dw_cuda::AgmgLibrary::global()
                    .ok()
                    .and_then(|lib| lib.dw_device_count())
                    .and_then(|n| usize::try_from(n).ok())
                    .unwrap_or(1)
                    .max(1),
                _ => 1,
            };
        }
        1
    }

    /// The mesh is shared regardless of path. Order by intensity, retaining the
    /// input order for ties. Avoid stranding a short final wave on multiple GPUs.
    fn cluster_waves(&self, width: usize) -> Vec<Vec<usize>> {
        let mut order: Vec<_> = (0..self.storms()).collect();
        let peak = |k: usize| self.scales[k].unwrap_or(1.0);
        order.sort_by(|&a, &b| peak(a).total_cmp(&peak(b)));
        let mut waves: Vec<Vec<usize>> = Vec::new();
        for (pos, k) in order.into_iter().enumerate() {
            if let Some(wave) = waves.last_mut()
                && (wave.len() < width
                    || self.storms() - pos < width
                    || peak(k) <= peak(wave[0]) * HOMOGENEITY_RATIO)
            {
                wave.push(k);
            } else {
                waves.push(vec![k]);
            }
        }
        waves
    }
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
        if self.cpu_fork {
            argv.push("--warmup-fork".into());
        }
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

    fn open_options(&self) -> OpenOptions {
        OpenOptions {
            allow_sibling_execution_sidecar: self.rest.iter().any(|f| f == "--x-from-sibling-plan"),
        }
    }

    fn flag_value(&self, flag: &str) -> Option<&str> {
        let at = self.rest.iter().position(|a| a == flag)?;
        self.rest.get(at + 1).map(String::as_str)
    }

    /// True when `--campaign-pack` replaces per-storm HDF writes (`envelope-only` profile).
    fn pack_only(&self) -> bool {
        self.campaign_pack.is_some() && self.flag_value("--output-profile") == Some("envelope-only")
    }

    /// Whether storms run beside each other.
    fn at_once(&self) -> bool {
        self.concurrent && self.storms() > 1
    }

    /// How many storms run beside each other at most.
    fn lanes(&self) -> usize {
        match &self.cpu {
            Some(cpu) => cpu.lanes().min(self.storms()),
            None if self.concurrent => self.storms(),
            None => 1,
        }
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

/// The refusal of a diagnostic file named in the environment when `solves` run at once: each opens
/// it for itself, and their rows would run into each other.
pub(crate) fn shared_file(solves: usize) -> Option<SettingRefusal> {
    let rows = matches!(volume_balance::request(), volume_balance::Request::Rows(_));
    let steps = std::env::var_os(step_stats::STEP_STATS_ENV).is_some_and(|v| !v.is_empty());
    let (key, name) = match (rows, steps) {
        (true, _) => (
            volume_balance::VOLUME_BALANCE_KEY,
            volume_balance::VOLUME_BALANCE_ENV,
        ),
        (false, true) => (step_stats::STEP_STATS_KEY, step_stats::STEP_STATS_ENV),
        (false, false) => return None,
    };
    (solves > 1).then(|| SettingRefusal {
        key,
        detail: format!(
            "{name} names one file, and {solves} solves at once would write their rows into each \
             other; run one solve at a time (sequential mode, or one worker or job)"
        ),
    })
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
    /// What the solve recorded of itself, when it had results.
    provenance: Option<RunProvenance>,
}

impl StormRun {
    fn panicked() -> Self {
        Self {
            code: ExitCode::from(101),
            seconds: f64::NAN,
            gpu_device: None,
            provenance: None,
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

/// Validate the output policy and compare all readable plans on a shared mesh.
fn preflight(req: &Request, pool: &Arc<Pool>) -> Result<(), String> {
    use fast_unsteady_bundle::units::UnitSystem;
    let full = req
        .flag_value("--output-profile")
        .is_none_or(|p| p == "full");
    let in_place = req.rest.iter().any(|flag| flag == "--in-place");
    let pack = req.campaign_pack.is_some();
    crate::check_output_policy(full, in_place, pack, false)?;
    if in_place {
        return Err("solve-ensemble assigns its own outputs and cannot use --in-place".into());
    }
    if !req.several_plans() && full && !pack {
        return Ok(());
    }
    let _entered = pool.enter();
    let mut opened: Vec<(&str, Arc<Bundle>)> = Vec::new();
    for plan in &req.plans {
        if opened.iter().any(|(p, _)| *p == plan.as_str()) {
            continue;
        }
        let bundle = match Bundle::open_shared_with_options(
            Path::new(plan),
            req.geometry_token(),
            req.open_options(),
        ) {
            Ok(bundle) => bundle,
            // A missing or malformed bundle fails its own solve. The other storms
            // can still produce a useful pack, as long as their meshes agree.
            Err(_) if pack || !req.several_plans() => continue,
            Err(e) => return Err(format!("{plan}: {e}")),
        };
        let si = UnitSystem::of(&bundle.summary.units_system) == Some(UnitSystem::Si);
        crate::check_output_policy(full, in_place, pack, si)?;
        opened.push((plan, bundle));
    }
    let Some((first, mesh)) = opened.first() else {
        return Ok(());
    };
    for (plan, bundle) in &opened[1..] {
        if !bundle.shares_topology_with(mesh) {
            let why = match mesh.h5.topology_difference(&bundle.h5, "Geometry") {
                Ok(Some(d)) => d,
                Ok(None) => "unit system or solver ruleset differs".to_owned(),
                Err(e) => e,
            };
            return Err(format!(
                "{plan} is not on the mesh of {first} ({why}); \
                 the plans of one ensemble must have identical topology and terrain"
            ));
        }
    }
    Ok(())
}

type WriteJob = Box<dyn FnOnce() -> ExitCode + Send>;
type Pending = (usize, Instant, WriteJob, WriterPermit);

/// A permit counts the retained byte estimate until the writer *finishes*
/// (including a panic or disconnect). Admit one oversized result in isolation.
#[derive(Default)]
struct Usage {
    bytes: usize,
    peak: usize,
}
struct WriterBudget {
    limit: usize,
    usage: Mutex<Usage>,
    changed: Condvar,
}
struct WriterPermit {
    budget: Arc<WriterBudget>,
    bytes: usize,
}
impl WriterBudget {
    fn new(limit: usize) -> Arc<Self> {
        Arc::new(Self {
            limit,
            usage: Mutex::default(),
            changed: Condvar::new(),
        })
    }
    fn reserve(self: &Arc<Self>, bytes: usize) -> WriterPermit {
        let bytes = bytes.max(1);
        let mut usage = self.usage.lock().unwrap_or_else(|e| e.into_inner());
        while usage.bytes > 0 && bytes > self.limit.saturating_sub(usage.bytes) {
            usage = self.changed.wait(usage).unwrap_or_else(|e| e.into_inner());
        }
        usage.bytes += bytes;
        usage.peak = usage.peak.max(usage.bytes);
        WriterPermit {
            budget: self.clone(),
            bytes,
        }
    }
    fn peak(&self) -> usize {
        self.usage.lock().unwrap_or_else(|e| e.into_inner()).peak
    }
}
impl Drop for WriterPermit {
    fn drop(&mut self) {
        let mut usage = self.budget.usage.lock().unwrap_or_else(|e| e.into_inner());
        usage.bytes -= self.bytes;
        self.budget.changed.notify_all();
    }
}

/// Payloads retained by a completed solve. The template's shared chunks and
/// streamed rows already on disk do not need a per-writer reservation.
pub fn retained_bytes(
    tree: &fast_unsteady_results::ResultsTree,
    envelopes: &[fast_unsteady_2d::route::AreaEnvelope],
) -> usize {
    let data = tree
        .datasets
        .iter()
        .map(|d| d.data.capacity().saturating_add(size_of_val(d)));
    let peaks = envelopes.iter().map(|env| {
        let n = env.maximum_water_surface.len();
        n.saturating_mul(if env.maximum_incident_speed.is_some() {
            24
        } else {
            20
        })
    });
    data.chain(peaks).fold(0usize, usize::saturating_add)
}

pub type Receipt = Arc<Mutex<serde_json::Value>>;

/// Shared collector for `--campaign-pack`: storms push their in-memory peak envelopes here.
#[derive(Clone)]
pub struct CampaignCollector {
    pub pack: Arc<Mutex<CampaignPack>>,
    /// When true, storms skip writing per-storm `.hdf` files and only populate the pack.
    pub pack_only: bool,
    pub path: PathBuf,
    /// The checkpoints of a pack-only ensemble.
    checkpoints: Option<Arc<Checkpoints>>,
}

impl CampaignCollector {
    pub fn record_storm(&self, meta: StormMeta, areas: Vec<AreaPeakRow>) -> Result<(), String> {
        let plan = PathBuf::from(&meta.plan);
        (self.pack.lock().unwrap_or_else(|e| e.into_inner()))
            .push_storm(meta, areas)
            .map_err(|e| e.to_string())?;
        if let Some(checkpoints) = &self.checkpoints {
            checkpoints.storm_joined(&self.pack, &plan);
        }
        Ok(())
    }
}

/// Finalizers share the HDF codec pool. The bounded queue applies backpressure
/// after GPU sessions have dropped, independently of the live row sinks.
pub struct Writer<'a> {
    queue: Option<&'a std::sync::mpsc::SyncSender<Pending>>,
    budget: &'a Arc<WriterBudget>,
    pub receipt: Receipt,
    pub(crate) member: Option<&'a Member>,
    storm: usize,
    started: Instant,
    collector: Option<CampaignCollector>,
    flusher: Option<Arc<AsyncFlusher>>,
}

impl Writer<'_> {
    pub fn storm_index(&self) -> usize {
        self.storm
    }

    pub fn campaign_collector(&self) -> Option<&CampaignCollector> {
        self.collector.as_ref()
    }

    pub fn campaign_path(&self) -> Option<&Path> {
        self.collector.as_ref().map(|c| c.path.as_path())
    }

    pub fn async_flusher(&self) -> Option<&Arc<AsyncFlusher>> {
        self.flusher.as_ref()
    }

    pub fn submit(
        &self,
        bytes: usize,
        write: impl FnOnce() -> ExitCode + Send + 'static,
    ) -> ExitCode {
        let Some(queue) = self.queue else {
            return write();
        };
        let permit = self.budget.reserve(bytes);
        match queue.send((self.storm, self.started, Box::new(write), permit)) {
            Ok(()) => ExitCode::SUCCESS, // provisional until the writer joins
            Err(_) => ExitCode::FAILURE,
        }
    }
}

type Jobs = Arc<std::sync::Mutex<std::sync::mpsc::Receiver<Pending>>>;
fn write_results(queue: Jobs) -> Vec<(usize, ExitCode, f64)> {
    // Release the receiver lock before encoding, also on a writer panic.
    std::iter::from_fn(|| queue.lock().unwrap().recv().ok())
        .map(|(k, start, write, _permit)| {
            // Batch context is thread-local. An async encoder must not emit another
            // top-level document unless the caller requested NDJSON events.
            let (code, _) = provenance::collect(|| {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(write))
                    .unwrap_or(ExitCode::from(101))
            });
            (k, code, start.elapsed().as_secs_f64())
        })
        .collect()
}

fn mark_failed(receipt: &mut serde_json::Value, run: &mut StormRun, error: String) {
    run.code = ExitCode::FAILURE;
    receipt["verdict"] = json!("failed");
    receipt["exit_code"] = json!(1);
    receipt["error"] = json!(error);
}

/// An omitted-output record belongs beside a published file only.
fn finalize_flush(
    receipt: &mut serde_json::Value,
    report: &fast_unsteady_h5::flush::FlushReport,
) -> Result<(), String> {
    if receipt["verdict"] != "staged" {
        return Err(format!(
            "{} was flushed but its staged receipt is missing",
            report.destination.display()
        ));
    }
    receipt["output_bytes"] = json!(report.bytes);
    receipt["stage_flush"]["method"] = json!(report.method);
    receipt["stage_flush"]["flush_ms"] = json!(report.flush_ms);
    receipt["stage_flush"]["throughput_mbs"] = json!(report.throughput_mbs);
    if receipt["omitted_outputs"]["entries"]
        .as_array()
        .is_some_and(|v| !v.is_empty())
    {
        use std::io::Write;
        let path = crate::omitted_outputs_path(&report.destination);
        let record = serde_json::to_string_pretty(&receipt["omitted_outputs"]).unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .and_then(|mut f| writeln!(f, "{record}"))
            .map_err(|e| {
                format!(
                    "published {}, but writing {} failed: {e}",
                    report.destination.display(),
                    path.display()
                )
            })?;
        receipt["omitted_outputs_file"] = json!(path);
    }
    receipt["verdict"] = json!("written");
    Ok(())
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
    if let Some(refusal) =
        crate::batch_physics_refusal(&req.rest).or_else(|| shared_file(req.lanes()))
    {
        return crate::setting_refused("solve-ensemble", &refusal);
    }
    let storms = req.storms();
    let pool = if req.several_plans() {
        Pool::sharing_geometry()
    } else {
        Pool::new()
    };
    let started = Instant::now();
    if let Err(e) = preflight(&req, &pool) {
        eprintln!("fast-unsteady: {e}");
        return ExitCode::from(2);
    }
    if let Some(cache_dir) = req.flag_value("--mesh-cache") {
        fast_unsteady_2d::mesh_cache::set_cache_dir(Some(PathBuf::from(cache_dir)));
    }
    let constants = if let Some(members) = &req.members {
        let _entered = pool.enter();
        let prepared = Bundle::open_shared_with_options(
            Path::new(&req.plans[0]),
            req.geometry_token(),
            req.open_options(),
        )
        .map_err(|e| e.to_string())
        .and_then(|bundle| members::prepare(&bundle, members));
        match prepared {
            Ok(values) => values,
            Err(e) => {
                eprintln!("fast-unsteady: {e}");
                return ExitCode::from(2);
            }
        }
    } else {
        Vec::new()
    };
    if let Err(e) = std::fs::create_dir_all(&req.out_dir) {
        eprintln!(
            "fast-unsteady: cannot create {}: {e}",
            req.out_dir.display()
        );
        return ExitCode::from(1);
    }
    if let Some(pack_path) = &req.campaign_pack {
        if pack_path.exists() {
            eprintln!(
                "fast-unsteady: refusing to overwrite {}",
                pack_path.display()
            );
            return ExitCode::from(1);
        }
        // An earlier run of the same pack may have been killed and left its storms there.
        let checkpoint = checkpoint::path_beside(pack_path);
        if req.pack_only() && req.campaign_checkpoint > 0 && checkpoint.exists() {
            eprintln!(
                "fast-unsteady: refusing to overwrite {}, the completed storms of an earlier run; \
                 move or remove it",
                checkpoint.display()
            );
            return ExitCode::from(1);
        }
        if let Some(parent) = pack_path.parent()
            && !parent.as_os_str().is_empty()
            && let Err(e) = std::fs::create_dir_all(parent)
        {
            eprintln!("fast-unsteady: cannot create {}: {e}", parent.display());
            return ExitCode::from(1);
        }
    }
    let deflate_level = req
        .flag_value("--slim-deflate-level")
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(1);
    let quantize_ft = req
        .flag_value("--slim-quantize")
        .and_then(|v| v.parse::<f32>().ok());
    let effective_stage_dir = req.stage_dir.clone().or_else(|| {
        std::env::var_os("FAST_UNSTEADY_STAGE_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    });
    let collector = req.campaign_pack.as_ref().map(|path| CampaignCollector {
        path: path.clone(),
        pack: Arc::new(Mutex::new(
            CampaignPack::new(fast_unsteady_results::PRODUCER)
                .with_deflate_level(deflate_level)
                .with_quantize_ft(quantize_ft),
        )),
        pack_only: req.pack_only(),
        checkpoints: (req.pack_only() && req.campaign_checkpoint > 0).then(|| {
            Arc::new(Checkpoints::new(
                path,
                req.campaign_checkpoint,
                effective_stage_dir.clone(),
                req.geometry_token().map(str::to_owned),
                req.open_options(),
                req.flag_value("--shared-geometry").map(str::to_owned),
            ))
        }),
    });
    // No extra compressor pool per storm. Cap simultaneous final images
    // even on large hosts, where each may contain gigabytes of series.
    // At most one eighth of host RAM, capped at 1 GiB. The byte limit also
    // covers the jobs being encoded, independently of the queue slot count.
    let host_gib = crate::advise::local_memory_gib().unwrap_or(4.0);
    let budget = WriterBudget::new(((host_gib * (1 << 27) as f64) as usize).min(1 << 30));
    let receipts: Vec<Receipt> = (0..storms).map(|_| Receipt::default()).collect();
    let workers = if let Some(n) = req.writer_threads {
        n.min(storms)
    } else if req.cpu.is_some() {
        0
    } else if req.concurrent {
        fast_unsteady_h5::writer_count().min(storms)
    } else {
        1
    };
    let flusher = effective_stage_dir
        .as_ref()
        .map(|_| Arc::new(AsyncFlusher::new(2, (workers * 2).max(4))));
    let queue_depth = workers.max(1);
    let (queue, jobs) = std::sync::mpsc::sync_channel(queue_depth);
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
    #[cfg(feature = "gpu-amg")]
    let fork = req
        .warmup_fork
        .then(fast_unsteady_2d::swe_elm::step::GpuWarmup::default);
    let one = |k: usize| {
        let t = Instant::now();
        let (code, provenance) = provenance::collect(|| {
            let run = || {
                solve(
                    &req.storm_argv(k),
                    Some(Writer {
                        queue: (workers > 0).then_some(&queue),
                        budget: &budget,
                        receipt: receipts[k].clone(),
                        member: req.members.as_ref().map(|ms| &ms[k]),
                        storm: k,
                        started: t,
                        collector: collector.clone(),
                        flusher: flusher.clone(),
                    }),
                )
            };
            let run = || match constants.get(k) {
                Some(values) => values.during(run),
                None => run(),
            };
            #[cfg(feature = "gpu-amg")]
            if let Some(fork) = &fork {
                fork.run(run)
            } else {
                run()
            }
            #[cfg(not(feature = "gpu-amg"))]
            run()
        });
        StormRun {
            code,
            seconds: t.elapsed().as_secs_f64(),
            gpu_device: storm_device(),
            provenance,
        }
    };
    let waves = if req.cluster_storms && req.concurrent {
        req.cluster_waves(req.cluster_width())
    } else {
        vec![(0..storms).collect()]
    };
    let runs = (|| {
        let mut placed: Vec<Option<StormRun>> = Vec::new();
        placed.resize_with(storms, || None);
        for wave in &waves {
            let run = |at: usize| one(wave[at]);
            let wave_runs = match &req.cpu {
                Some(cpu) => cpu.run(wave.len(), &pool, run)?,
                None => run_storms(wave.len(), req.concurrent, &pool, run),
            };
            for (&k, run) in wave.iter().zip(wave_runs) {
                placed[k] = Some(run);
            }
        }
        Ok::<Vec<_>, String>(
            placed
                .into_iter()
                .map(|run| run.expect("storm ran in a wave"))
                .collect(),
        )
    })();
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
    let ok = |c: &ExitCode| *c == ExitCode::SUCCESS || *c == warning;
    let mut receipts: Vec<_> = receipts
        .into_iter()
        .map(|slot| slot.lock().unwrap_or_else(|e| e.into_inner()).take())
        .collect();
    let mut stage_flush_report = serde_json::Value::Null;
    let mut pool_error = false;
    if let Some(flusher) = flusher {
        // The storm and writer threads have all joined, releasing their Arc clones.
        let flusher = Arc::try_unwrap(flusher).unwrap_or_else(|_| unreachable!("writers joined"));
        let mut reports = Vec::new();
        let mut failures = Vec::new();
        for outcome in flusher.finish_all() {
            let Some(k) = outcome.storm else {
                eprintln!(
                    "fast-unsteady: unassigned flush outcome: {:?}",
                    outcome.result
                );
                pool_error = true;
                continue;
            };
            let outcome = match outcome.result {
                Ok(report) => {
                    let result = finalize_flush(&mut receipts[k], &report);
                    reports.push(report);
                    result
                }
                Err(e) => Err(e.to_string()),
            };
            if let Err(error) = outcome {
                eprintln!("fast-unsteady: storm {k}: {error}");
                failures.push(k);
                mark_failed(&mut receipts[k], &mut results[k], error);
            }
        }
        for (k, receipt) in receipts.iter_mut().enumerate() {
            if receipt["verdict"] == "staged" {
                let error = format!(
                    "missing flush outcome for storm {k}, check {}",
                    receipt["stage_flush"]["staged_path"]
                );
                eprintln!("fast-unsteady: {error}");
                failures.push(k);
                mark_failed(receipt, &mut results[k], error);
            }
        }
        failures.sort_unstable();
        stage_flush_report = json!({
            "stage_dir": effective_stage_dir,
            "files_flushed": reports.len(),
            "failed_storms": failures,
            "total_bytes": reports.iter().map(|r| r.bytes).sum::<u64>(),
            "sum_flush_ms": reports.iter().map(|r| r.flush_ms).sum::<f64>(),
            "max_flush_ms": reports.iter().map(|r| r.flush_ms).fold(0.0f64, f64::max),
        });
    }
    let failed: Vec<_> = (0..storms).filter(|&k| !ok(&results[k].code)).collect();
    let mut all_ok = !pool_error && failed.is_empty();
    let mut campaign_pack_report = serde_json::Value::Null;
    if let (Some(pack_path), Some(collector)) = (&req.campaign_pack, &collector)
        && let Some(first) = results.iter().position(|r| ok(&r.code))
    {
        let t_pack = Instant::now();
        let write_res = (|| -> fast_unsteady_h5::Result<_> {
            let mut pack = collector.pack.lock().unwrap_or_else(|e| e.into_inner());
            pack.retain_storms(|meta| ok(&results[meta.storm_index as usize].code));
            let _entered = pool.enter();
            checkpoint::describe(
                &mut pack,
                Path::new(&req.plans[first]),
                req.geometry_token(),
                req.open_options(),
                req.flag_value("--shared-geometry"),
            )?;
            if let Some(ref sdir) = effective_stage_dir {
                let staged_pack = allocate_stage_path(sdir, pack_path)?;
                let stats = pack.write_to(&staged_pack)?;
                if collector.pack_only && crate::NDJSON.load(std::sync::atomic::Ordering::Relaxed) {
                    for receipt in &mut receipts {
                        if receipt["verdict"] == "collected" {
                            receipt["verdict"] = json!("staged");
                            receipt["output_bytes"] = json!(stats.output_bytes);
                            receipt["stage_flush"] =
                                json!({"staged_path": staged_pack, "bytes":stats.output_bytes});
                            crate::print(receipt);
                        }
                    }
                }
                let report = flush_staged_file(&staged_pack, pack_path, false)?;
                if collector.pack_only {
                    for receipt in &mut receipts {
                        if !receipt.is_null() {
                            receipt["stage_flush"] = json!({
                                "mode": "campaign", "bytes": report.bytes,
                                "method": report.method, "flush_ms": report.flush_ms,
                            });
                        }
                    }
                }
                Ok(stats)
            } else {
                pack.write_to(pack_path)
            }
        })();
        match write_res {
            Ok(stats) => {
                if let Some(checkpoints) = &collector.checkpoints {
                    checkpoints.superseded();
                }
                if collector.pack_only {
                    for receipt in &mut receipts {
                        if matches!(receipt["verdict"].as_str(), Some("collected" | "staged")) {
                            receipt["verdict"] = json!("written");
                            receipt["output_bytes"] = json!(stats.output_bytes);
                        }
                    }
                }
                campaign_pack_report = json!({
                    "failed_storms": failed,
                    "storm_indices": (0..storms).filter(|k| !failed.contains(k)).collect::<Vec<_>>(),
                    "path": pack_path,
                    "storms": stats.storms,
                    "output_bytes": stats.output_bytes,
                    "write_seconds": t_pack.elapsed().as_secs_f64(),
                    "geometry_mode": stats.geometry_mode,
                    "areas": stats.areas.iter().map(|(a, n)| json!({"area": a, "cells": n})).collect::<Vec<_>>(),
                });
            }
            Err(e) => {
                eprintln!("fast-unsteady: campaign pack {}: {e}", pack_path.display());
                if collector.pack_only {
                    for (receipt, run) in receipts.iter_mut().zip(&mut results) {
                        if ok(&run.code) {
                            mark_failed(receipt, run, e.to_string());
                        }
                    }
                }
                campaign_pack_report =
                    json!({"path": pack_path, "error": e.to_string(), "storms": 0});
                all_ok = false;
            }
        }
    }
    if let Some(checkpoints) = collector.as_ref().and_then(|c| c.checkpoints.as_ref())
        && campaign_pack_report.is_object()
    {
        campaign_pack_report["checkpoints"] = checkpoints.report();
    }
    // Existing bundle/manifest clients correlate top-level solve documents by
    // output path. Emit the final receipts in input order, after publication.
    let emit_receipts = crate::NDJSON.load(std::sync::atomic::Ordering::Relaxed)
        || args.iter().any(|a| a == "--bundles" || a == "--manifest");
    if emit_receipts {
        for receipt in &receipts {
            if !receipt.is_null() {
                crate::print(receipt);
            }
        }
    }
    let wall = started.elapsed().as_secs_f64();
    let per_storm: Vec<_> = results
        .iter()
        .enumerate()
        .map(|(k, r)| {
            let mut entry = json!({
                "storm": k,
                "plan": req.plans[k],
                "out": if req.pack_only() { json!(req.campaign_pack) } else { json!(req.storm_argv(k)[3]) },
                "verdict": receipts[k]["verdict"].as_str().unwrap_or(if r.code == ExitCode::from(3) { "refused" } else { "failed" }),
                "output_bytes": receipts[k]["output_bytes"],
                "stage_flush": receipts[k]["stage_flush"],
                "error": receipts[k]["error"],
                "ok": ok(&r.code),
                "exit": format!("{:?}", r.code),
                "exit_code": provenance::exit_number(r.code),
                "wall_seconds": r.seconds,
                "gpu_device": r.gpu_device,
            });
            if let Some(members) = &req.members {
                entry["member"] = json!(members[k]);
            }
            provenance::record_in_batch(&mut entry, r.provenance.as_ref(), req.scales[k]);
            entry
        })
        .collect();
    let host = pool.stats();
    println!(
        "{}",
        json!({
            "solve_ensemble": {
                "mode": if req.concurrent { "concurrent" } else { "sequential" },
                "cluster_storms": req.cluster_storms,
                "storm_clusters": waves,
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
                    "meshes": if req.several_plans() { json!(host.topologies) } else { json!(1) },
                },
                "writer_threads": workers,
                "writer_budget_bytes": budget.limit,
                "peak_queued_bytes": budget.peak(),
                "stage_flush": stage_flush_report,
                "campaign_pack": campaign_pack_report,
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
    fn cluster_storms_partitions_a_heterogeneous_atlas14_ladder() {
        // 2-yr through 500-yr style ladder on one plan: no wave mixes storms whose
        // peaks differ by more than HOMOGENEITY_RATIO, and every storm runs once.
        let req = parse(&s(&[
            "plan.hdf",
            "--rain-scales",
            "0.4,0.55,0.8,1.0,1.6,2.4,3.6,5.4",
            "--out-dir",
            "out",
            "--cluster-storms",
        ]))
        .unwrap();
        assert!(req.cluster_storms);
        let waves = req.cluster_waves(1);
        assert!(waves.len() > 1, "the ladder must split: {waves:?}");
        let mut seen: Vec<usize> = waves.iter().flatten().copied().collect();
        seen.sort_unstable();
        assert_eq!(seen, (0..req.storms()).collect::<Vec<_>>());
        for wave in &waves {
            let peaks: Vec<f64> = wave.iter().map(|&k| req.scales[k].unwrap()).collect();
            let (lo, hi) = (
                peaks.iter().copied().fold(f64::INFINITY, f64::min),
                peaks.iter().copied().fold(0.0, f64::max),
            );
            assert!(hi <= lo * HOMOGENEITY_RATIO, "mixed wave {peaks:?}");
        }
        // Clustering never rewrites a storm: its command line is the unclustered one.
        let plain = parse(&s(&[
            "plan.hdf",
            "--rain-scales",
            "0.4,0.55,0.8,1.0,1.6,2.4,3.6,5.4",
            "--out-dir",
            "out",
        ]))
        .unwrap();
        for k in 0..req.storms() {
            assert_eq!(req.storm_argv(k), plain.storm_argv(k), "storm {k}");
        }
    }

    #[test]
    fn cluster_storms_keeps_homogeneous_storms_and_plans_together() {
        let one_wave = parse(&s(&[
            "plan.hdf",
            "--rain-scales",
            "1.0,1.1,1.2,1.4",
            "--out-dir",
            "out",
            "--cluster-storms",
        ]))
        .unwrap();
        assert_eq!(one_wave.cluster_waves(1).len(), 1);
        // Plan paths do not split the common mesh into separate waves.
        let two_plans = parse(&s(&[
            "--bundles",
            "a.hdf,b.hdf",
            "--rain-scales",
            "1.0,1.0",
            "--out-dir",
            "out",
            "--cluster-storms",
        ]))
        .unwrap();
        assert_eq!(two_plans.cluster_waves(1), [vec![0, 1]]);
    }

    #[test]
    fn clustering_defaults_to_resident_only_and_fills_devices() {
        let base = s(&[
            "--bundles",
            "a,b,c,d,e",
            "--out-dir",
            "out",
            "--rain-scales",
            "1,2,4,8,16",
        ]);
        let mut gpu = base.clone();
        gpu.extend(s(&["--solver", "gpu-amg-vram"]));
        assert!(!parse(&base).unwrap().cluster_storms);
        let req = parse(&gpu).unwrap();
        assert!(req.cluster_storms);
        assert_eq!(req.cluster_waves(2), [vec![0, 1], vec![2, 3, 4]]);
        assert!(
            parse(&[base.clone(), s(&["--cluster-storms"])].concat())
                .unwrap()
                .cluster_storms
        );
        assert!(
            !parse(&[gpu, s(&["--no-cluster-storms"])].concat())
                .unwrap()
                .cluster_storms
        );
        assert!(parse(&base).unwrap().cpu_fork);
        assert!(
            !parse(&[base, s(&["--no-warmup-fork"])].concat())
                .unwrap()
                .cpu_fork
        );
    }

    #[test]
    fn gpu_fork_uses_the_checked_mesh_and_consumes_its_flag() {
        let args = |plans| {
            s(&[
                "--bundles",
                plans,
                "--warmup-fork",
                "--solver",
                "gpu-amg-vram",
                "--allow-unqualified-feature",
                "solver.gpu_swe",
                "--out-dir",
                "out",
            ])
        };
        let request = parse(&args("a,b"));
        #[cfg(feature = "gpu-amg")]
        {
            let request = request.unwrap();
            assert!(request.warmup_fork);
            assert!(!request.storm_argv(0).iter().any(|v| v == "--warmup-fork"));
        }
        #[cfg(not(feature = "gpu-amg"))]
        assert!(request.is_err());
    }

    #[test]
    fn the_writer_drains_and_attributes_failures_to_the_right_storm() {
        let (queue, jobs) = std::sync::mpsc::sync_channel(1);
        let worker =
            std::thread::spawn(move || write_results(Arc::new(std::sync::Mutex::new(jobs))));
        let budget = WriterBudget::new(32);
        for k in [2, 0, 1] {
            let writer = Writer {
                member: None,
                queue: Some(&queue),
                budget: &budget,
                receipt: Receipt::default(),
                storm: k,
                started: Instant::now(),
                collector: None,
                flusher: None,
            };
            assert_eq!(
                writer.submit(24, move || {
                    assert!(crate::provenance::in_batch());
                    match k {
                        2 => ExitCode::FAILURE,
                        0 => panic!("encoder failed"),
                        _ => ExitCode::from(4),
                    }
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
    fn writer_budget_admits_an_oversized_result_only_in_isolation() {
        let budget = WriterBudget::new(100);
        let permit = budget.reserve(80);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let budget = &budget;
            scope.spawn(move || tx.send(budget.reserve(120)).unwrap());
            assert!(
                rx.recv_timeout(std::time::Duration::from_millis(30))
                    .is_err()
            );
            drop(permit);
            drop(rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap());
        });
        assert_eq!(budget.peak(), 120);
        assert_eq!(budget.usage.lock().unwrap().bytes, 0);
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
        let slim = parse(&s(&[
            "plan",
            "--out-dir",
            "out",
            "--rain-scales",
            "1,2",
            "--output-profile",
            "fim-slim",
            "--shared-geometry",
            "geom.hdf",
            "--slim-deflate-level",
            "1",
            "--extra-series",
            "Face Cumulative Volume",
            "--writer-threads",
            "4",
        ]))
        .unwrap();
        assert_eq!(slim.writer_threads, Some(4));
        let parsed = super::super::parse(&slim.storm_argv(0)[1..]).unwrap();
        assert_eq!(parsed.output_profile, super::super::OutputProfile::FimSlim);
        assert_eq!(parsed.shared_geometry.as_deref(), Some("geom.hdf"));
        assert_eq!(parsed.slim_deflate_level, Some(1));
        assert_eq!(parsed.extra_series, vec!["Face Cumulative Volume"]);

        let pack = parse(&s(&[
            "plan",
            "--out-dir",
            "out",
            "--rain-scales",
            "1,2",
            "--campaign-pack",
            "out/pack.h5",
        ]))
        .unwrap();
        assert_eq!(pack.campaign_pack, Some(PathBuf::from("out/pack.h5")));
        assert!(pack.pack_only());
        assert!(
            super::super::parse(&pack.storm_argv(0)[1..])
                .unwrap()
                .switches
                .envelope_only
        );
    }

    #[test]
    fn the_warm_up_fork_defaults_on_and_can_be_disabled() {
        let base = ["plan", "--out-dir", "out", "--rain-scales", "1,2"];
        for (flags, on) in [
            (&["--warmup-fork"][..], true),
            (&[][..], true),
            (&["--no-warmup-fork"][..], false),
        ] {
            let r = parse(&s(&[&base[..], flags].concat())).unwrap();
            for k in 0..2 {
                let argv = r.storm_argv(k);
                let switches = super::super::parse(&argv[1..]).unwrap().switches;
                assert_eq!(switches.warmup_fork, on);
            }
        }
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
                    provenance: None,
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
                "x01",
                "--warmup-fork"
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
        assert_eq!(
            scaled.storm_argv(1)[4..],
            s(&["--rain-scale", "0.5", "--warmup-fork"])
        );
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
        let members = write(
            "members.json",
            r#"{"members":[{"id":"a","flows":{"In":1}},{"id":"b"}]}"#,
        );
        let members_req = parse_with(&members, &["p"]).unwrap();
        assert_eq!(members_req.plans, ["p", "p"]);
        assert_eq!(members_req.scales, [None, None]);
        assert!(parse_with(&members, &[]).is_err());
        assert!(parse_with(&storms, &["p"]).is_err());
        for flags in [
            &["p", "--bundles", "q"][..],
            &["p", "--rain-scales", "1,2"],
            &["p", "--manifest", &members],
            &["p", "--correct-bc-node-index"],
        ] {
            assert!(parse_with(&members, flags).is_err());
        }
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
