//! `solve-dag`: an opt-in driver for watersheds of linked 2D plans.
//!
//! A graph file ([`graph::Graph`]) names the plans and the lines through which they feed each
//! other. Every plan is solved by the ordinary `solve` command on a thread of its own, once per
//! storm; the flow of an upstream line reaches the inflow line of the downstream solve in memory
//! ([`fast_unsteady_2d::hydro`]). HEC-RAS and a file-based chain take that flow through a DSS
//! file or an edited plan HDF instead; the downstream `Results` are the same bits.
//!
//! The whole graph is checked before anything is solved: its shape, every line it names, and
//! that each upstream hydrograph covers the downstream window on one time grid.
//!
//! A solve is started when the hydrographs it takes are complete (`wave`) or when their first
//! rows exist (`stream`), so branches of a tree and storms run beside each other. A streaming
//! solve starts after its upstream solves hold everything they need, their device memory
//! included, and an upstream solve never waits for a reader, so neither the job limit nor a full
//! device can block the graph.

mod graph;

use crate::ensemble::{self, cpu, cpu::Packing};
use crate::provenance::{self, RunProvenance};
use crate::withdrawn;
use fast_unsteady_2d::hydro::{
    self, BoundaryEntry, Clock, Handoff, HandoffAborted, HydroChannel, InflowSeries, LineKind,
    Location, Member,
};
use fast_unsteady_bundle::pool::Pool;
use fast_unsteady_bundle::{Bundle, OpenOptions};
use graph::{Edge, EdgeName, Graph, Refusal, Storm};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Instant;

pub(crate) const SCHEMA: &str = "fast-unsteady-dag/v1";
/// The refusal key of a node that is not a 2D-only plan.
const NOT_2D: &str = "dag.node_not_2d";
const UNKNOWN_OUTFLOW: &str = "dag.unknown_outflow_line";
const UNKNOWN_INFLOW: &str = "dag.unknown_inflow_line";
const AMBIGUOUS: &str = "dag.ambiguous_line";
const DUPLICATE_TARGET: &str = graph::DUPLICATE_TARGET;

/// The most solves (nodes times storms) one command runs.
const MAX_SOLVES: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Wave,
    Stream,
    Sequential,
}

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Self::Wave => "wave",
            Self::Stream => "stream",
            Self::Sequential => "sequential",
        }
    }
}

#[derive(Debug)]
struct Request {
    graph: PathBuf,
    out_dir: PathBuf,
    mode: Mode,
    jobs: Option<usize>,
    /// The value of `--rain-scales`.
    scales: Option<Vec<f64>>,
    gpu_devices: Option<String>,
    /// `--cpu-workers` and its companions: the lanes the solves run on.
    cpu: Option<Packing>,
    check: bool,
    /// The flags passed on to every `solve`.
    rest: Vec<String>,
}

fn parse(args: &[String]) -> Result<Request, String> {
    let mut graph = None;
    let mut out_dir = None;
    let mut mode = Mode::Wave;
    let mut jobs = None;
    let mut scales = None;
    let mut gpu_devices = None;
    let mut cpu = cpu::Options::default();
    let mut check = false;
    let mut rest = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = || {
            it.next()
                .cloned()
                .ok_or_else(|| format!("{a} needs a value"))
        };
        if cpu.take(a, &mut value)? {
            continue;
        }
        match a.as_str() {
            "--graph" => graph = Some(PathBuf::from(value()?)),
            "--out-dir" => out_dir = Some(PathBuf::from(value()?)),
            "--dag-mode" => {
                mode = match value()?.as_str() {
                    "wave" => Mode::Wave,
                    "stream" => Mode::Stream,
                    "sequential" => Mode::Sequential,
                    other => {
                        return Err(format!(
                            "--dag-mode must be wave, stream or sequential, not {other}"
                        ));
                    }
                }
            }
            "--jobs" => {
                let v = value()?;
                jobs =
                    Some(v.parse().ok().filter(|&n: &usize| n >= 1).ok_or_else(|| {
                        format!("--jobs needs an integer of at least 1, got {v}")
                    })?);
            }
            "--rain-scales" => {
                scales = Some(
                    value()?
                        .split(',')
                        .map(|v| ensemble::rain_scale(v, "--rain-scales"))
                        .collect::<Result<Vec<_>, _>>()?,
                );
            }
            "--gpu-devices" => gpu_devices = Some(value()?),
            "--check" => check = true,
            "--out" | "--x" | "--rain-scale" => {
                return Err(format!(
                    "{a} is set per solve by solve-dag; use --out-dir, a node's x, or storms"
                ));
            }
            "--placeholder" | "--repeat" | "--ic-oracle" => {
                return Err(format!("{a} does not go with solve-dag"));
            }
            // The hand-offs are checked row by row against the hydrographs of each result, and a
            // result records the inflows it was given; a compact result has neither.
            "--output-profile" => {
                let profile = value()?;
                if profile != "full" {
                    return Err(format!(
                        "--output-profile {profile} does not go with solve-dag, which needs the \
                         hydrographs of every result"
                    ));
                }
                rest.extend([a.clone(), profile]);
            }
            flag if flag.starts_with("--") => {
                rest.push(flag.to_owned());
                if ensemble::takes_value(flag) {
                    rest.push(value()?);
                }
            }
            other => {
                return Err(format!(
                    "solve-dag takes its plans from --graph, got {other}"
                ));
            }
        }
    }
    if mode == Mode::Sequential && jobs.is_some_and(|n| n > 1) {
        return Err("--dag-mode sequential runs one solve at a time; drop --jobs".into());
    }
    if cpu.is_set() && cpu.workers.is_none() {
        return Err("solve-dag needs --cpu-workers with the other CPU worker options".into());
    }
    let on_gpu = gpu_devices.is_some();
    let cpu = cpu.finish(MAX_SOLVES, mode != Mode::Sequential, on_gpu, &mut rest)?;
    if cpu.is_some() && jobs.is_some() {
        return Err("--cpu-workers sets how many solves run at once; drop --jobs".into());
    }
    Ok(Request {
        graph: graph.ok_or("solve-dag needs --graph")?,
        out_dir: out_dir.ok_or("solve-dag needs --out-dir")?,
        mode,
        jobs,
        scales,
        gpu_devices,
        cpu,
        check,
        rest,
    })
}

impl Request {
    /// The value of the last `flag` passed on to `solve`.
    fn solve_flag(&self, flag: &str) -> Option<&str> {
        let at = self.rest.iter().rposition(|a| a == flag)?;
        self.rest.get(at + 1).map(String::as_str)
    }

    fn on_vram(&self) -> bool {
        self.solve_flag("--solver") == Some("gpu-amg-vram")
    }

    /// How many solves may run at once.
    fn jobs(&self, solves: usize) -> usize {
        if self.mode == Mode::Sequential {
            return 1;
        }
        if let Some(cpu) = &self.cpu {
            return cpu.lanes().clamp(1, solves.max(1));
        }
        let default = if self.on_vram() {
            solves
        } else {
            let threads = self.solve_flag("--threads").and_then(|n| n.parse().ok());
            let cpus = std::thread::available_parallelism().map_or(1, usize::from);
            cpus / threads.unwrap_or(1).max(1)
        };
        self.jobs.unwrap_or(default).clamp(1, solves.max(1))
    }

    /// The storms to run: those of `--rain-scales`, else the graph's, else the plans as they are.
    fn storms(&self, graph: &Graph) -> Result<Vec<Storm>, String> {
        let numbered = |k: usize, rain_scale| Storm {
            name: format!("storm-{k}"),
            rain_scale,
        };
        match &self.scales {
            Some(_) if !graph.storms.is_empty() => {
                Err("the graph lists its storms; drop --rain-scales".into())
            }
            Some(scales) => Ok(scales
                .iter()
                .enumerate()
                .map(|(k, &x)| numbered(k, Some(x)))
                .collect()),
            None if graph.storms.is_empty() => Ok(vec![numbered(0, None)]),
            None => Ok(graph.storms.clone()),
        }
    }
}

/// One solve: a node under a storm.
struct Task {
    node: String,
    storm: Storm,
    plan: PathBuf,
    out: PathBuf,
    argv: Vec<String>,
    handoff: Arc<Handoff>,
    /// The bundles of the node, shared by its storms.
    pool: usize,
}

/// One hydrograph handed from a solve to another.
struct Link {
    edge: EdgeName,
    storm: String,
    scale: f64,
    time_shift_seconds: i64,
    transfer: graph::TransferMode,
    kind: graph::FromKind,
    channel: Arc<HydroChannel>,
}

/// A checked graph, ready to run. The tasks are in flow order.
struct Prepared {
    order: Vec<String>,
    storms: Vec<Storm>,
    tasks: Vec<Task>,
    links: Vec<Link>,
    pools: Vec<Arc<Pool>>,
}

enum Stop {
    /// A usage or input error (exit 2).
    Invalid(String),
    /// A graph that is understood and not supported (exit 3).
    Refused(Vec<Refusal>),
}

impl From<String> for Stop {
    fn from(e: String) -> Self {
        Self::Invalid(e)
    }
}

/// What the graph needs to know about an open plan.
struct Plan {
    path: PathBuf,
    boundaries: Vec<BoundaryEntry>,
    reference_lines: Vec<(String, String)>,
    clock: Clock,
    window: (i64, i64),
}

impl Plan {
    fn read(path: &Path, bundle: &Bundle) -> Result<Self, String> {
        Ok(Self {
            path: path.to_owned(),
            boundaries: hydro::boundary_entries(bundle)?,
            reference_lines: hydro::reference_lines(bundle)?,
            clock: Clock::of_output(bundle)?,
            window: hydro::window(bundle)?,
        })
    }

    /// The outflow line of `edge`.
    fn outflow(&self, edge: &Edge) -> Result<Location, Refusal> {
        let kind = edge.kind();
        let lines: Vec<(&str, &str)> = match kind {
            LineKind::Boundary => self
                .boundaries
                .iter()
                .map(|b| (b.line.as_str(), b.area.as_str()))
                .collect(),
            LineKind::Reference => self
                .reference_lines
                .iter()
                .map(|(line, area)| (line.as_str(), area.as_str()))
                .collect(),
        };
        let what = match kind {
            LineKind::Boundary => "boundary-condition line",
            LineKind::Reference => "reference line",
        };
        let area = self.pick(
            edge,
            (UNKNOWN_OUTFLOW, what),
            &lines,
            (&edge.line, edge.from_area.as_deref()),
        )?;
        Ok(Location {
            kind,
            area,
            line: edge.line.clone(),
        })
    }

    /// The 2D area of the inflow line of `edge`.
    fn inflow_area(&self, edge: &Edge) -> Result<String, Refusal> {
        let lines: Vec<(&str, &str)> = self
            .boundaries
            .iter()
            .filter(|b| b.flow_hydrograph)
            .map(|b| (b.line.as_str(), b.area.as_str()))
            .collect();
        self.pick(
            edge,
            (UNKNOWN_INFLOW, "flow-hydrograph line"),
            &lines,
            (&edge.to_line, edge.to_area.as_deref()),
        )
    }

    /// The area of the one line of `lines` with the name (and area) asked for.
    fn pick(
        &self,
        edge: &Edge,
        (key, what): (&str, &str),
        lines: &[(&str, &str)],
        (name, area): (&str, Option<&str>),
    ) -> Result<String, Refusal> {
        let found: Vec<&str> = lines
            .iter()
            .filter(|(line, of)| *line == name && area.is_none_or(|a| a == *of))
            .map(|(_, of)| *of)
            .collect();
        let plan = self.path.display();
        match found.as_slice() {
            [one] => Ok((*one).to_owned()),
            [] => Err(Refusal::new(
                key,
                format!(
                    "{plan} has no {what} {name:?}{}; it has {:?}",
                    area.map_or(String::new(), |a| format!(" in {a:?}")),
                    lines.iter().map(|(line, _)| *line).collect::<Vec<_>>()
                ),
                vec![edge.name()],
            )),
            several => Err(Refusal::new(
                AMBIGUOUS,
                format!(
                    "{plan} has a {what} {name:?} in each of {several:?}; name one with from_area \
                     or to_area"
                ),
                vec![edge.name()],
            )),
        }
    }
}

/// The plans of every node and storm, opened and read, with the pools that keep them open.
type Plans = (BTreeMap<(String, usize), Arc<Plan>>, Vec<Arc<Pool>>);

fn open_plans(
    graph: &Graph,
    dir: &Path,
    order: &[String],
    storms: &[Storm],
    open_options: OpenOptions,
) -> Result<Plans, Stop> {
    let mut plans = BTreeMap::new();
    let mut pools = Vec::new();
    let mut refusals = Vec::new();
    for name in order {
        let node = &graph.nodes[name];
        let paths: Vec<PathBuf> = storms
            .iter()
            .map(|storm| {
                let own = node.plans.get(&storm.name).or(node.plan.as_ref());
                dir.join(own.expect("the graph gives every storm a plan"))
            })
            .collect();
        let pool = if paths.iter().any(|p| *p != paths[0]) {
            Pool::sharing_geometry()
        } else {
            Pool::new()
        };
        let _entered = pool.enter();
        let mut read: BTreeMap<&Path, Arc<Plan>> = BTreeMap::new();
        for (storm, path) in paths.iter().enumerate() {
            let plan = match read.get(path.as_path()) {
                Some(plan) => plan.clone(),
                None => {
                    let wrong = |e: String| format!("node {name:?}: {}: {e}", path.display());
                    let bundle =
                        Bundle::open_shared_with_options(path, node.x.as_deref(), open_options)
                            .map_err(|e| wrong(e.to_string()))?;
                    if bundle.summary.cross_sections != 0 {
                        refusals.push(Refusal::new(
                            NOT_2D,
                            format!(
                                "node {name:?}: {} has 1D cross sections; solve-dag links 2D-only \
                                 plans",
                                path.display()
                            ),
                            Vec::new(),
                        ));
                    }
                    let plan = Plan::read(path, &bundle).map_err(wrong)?;
                    bundle.h5.verify_source().map_err(wrong)?;
                    Arc::new(plan)
                }
            };
            read.insert(path, plan.clone());
            plans.insert((name.clone(), storm), plan);
        }
        pools.push(pool.clone());
    }
    if refusals.is_empty() {
        Ok((plans, pools))
    } else {
        Err(Stop::Refused(refusals))
    }
}

/// Reads and checks the graph and every plan it names, and lays out the solves.
fn prepare(req: &Request) -> Result<Prepared, Stop> {
    let graph = Graph::read(&req.graph)?;
    // `main` refuses the withdrawn mode on the command line; a node can still ask for it.
    let asked: Vec<String> = graph
        .nodes
        .iter()
        .filter(|(_, node)| node.allow.iter().any(|key| key == withdrawn::MULTIRATE_KEY))
        .map(|(name, _)| format!("the key {} of node {name:?}", withdrawn::MULTIRATE_KEY))
        .collect();
    if let Some(refusal) = withdrawn::multirate_refusal(&asked) {
        let refusal = Refusal::new(refusal.key, refusal.detail, Vec::new());
        return Err(Stop::Refused(vec![refusal]));
    }
    let storms = req.storms(&graph)?;
    let order: Vec<String> = graph
        .order()
        .map_err(Stop::Refused)?
        .into_iter()
        .map(str::to_owned)
        .collect();
    let targets = graph.targets().map_err(Stop::Refused)?;
    let solves = order.len() * storms.len();
    if solves > MAX_SOLVES {
        return Err(Stop::Invalid(format!(
            "{} nodes and {} storms make {solves} solves; the limit is {MAX_SOLVES}",
            order.len(),
            storms.len()
        )));
    }
    let dir = req.graph.parent().unwrap_or(Path::new(""));
    let open_options = OpenOptions {
        allow_sibling_execution_sidecar: req.rest.iter().any(|f| f == "--x-from-sibling-plan"),
    };
    let (plans, pools) = open_plans(&graph, dir, &order, &storms, open_options)?;

    let mut refusals: Vec<Refusal> = Vec::new();
    let mut refuse = |refusal: Refusal| {
        if !refusals.contains(&refusal) {
            refusals.push(refusal);
        }
    };
    let mut channels: BTreeMap<(String, usize, Location), Arc<HydroChannel>> = BTreeMap::new();
    let mut inflows: BTreeMap<(String, usize), Vec<Arc<InflowSeries>>> = BTreeMap::new();
    let mut links = Vec::new();
    for storm in 0..storms.len() {
        // Edges may name the same line with and without its area.
        let mut fed: BTreeSet<(&str, String, &str)> = BTreeSet::new();
        for edges in &targets {
            let to = edges[0];
            let target = &plans[&(to.to.clone(), storm)];
            let names = || edges.iter().map(|e| e.name()).collect::<Vec<_>>();
            let area = match target.inflow_area(to) {
                Ok(area) => area,
                Err(refusal) => {
                    refuse(refusal);
                    continue;
                }
            };
            if !fed.insert((&to.to, area.clone(), &to.to_line)) {
                refuse(Refusal::new(
                    DUPLICATE_TARGET,
                    format!(
                        "the edges that feed {:?} of node {:?} must all give to_area, or none",
                        to.to_line, to.to
                    ),
                    names(),
                ));
                continue;
            }
            let mut members = Vec::new();
            for edge in edges {
                let source = &plans[&(edge.from.clone(), storm)];
                let location = match source.outflow(edge) {
                    Ok(location) => location,
                    Err(refusal) => {
                        refuse(refusal);
                        continue;
                    }
                };
                let channel = channels
                    .entry((edge.from.clone(), storm, location.clone()))
                    .or_insert_with(|| HydroChannel::new(location, source.clock))
                    .clone();
                links.push(Link {
                    edge: edge.name(),
                    storm: storms[storm].name.clone(),
                    scale: edge.scale,
                    time_shift_seconds: edge.time_shift_seconds,
                    transfer: edge.transfer,
                    kind: edge.from_kind,
                    channel: channel.clone(),
                });
                members.push(Member {
                    channel,
                    scale: edge.scale,
                    shift_seconds: edge.time_shift_seconds,
                });
            }
            if members.len() < edges.len() {
                continue;
            }
            match InflowSeries::new(&area, &to.to_line, target.window, members, to.transfer()) {
                Ok(series) => inflows
                    .entry((to.to.clone(), storm))
                    .or_default()
                    .push(series),
                Err(e) => refuse(Refusal::new(e.key, e.detail, names())),
            }
        }
    }
    if !refusals.is_empty() {
        return Err(Stop::Refused(refusals));
    }

    let mut tasks = Vec::with_capacity(solves);
    for (pool, name) in order.iter().enumerate() {
        let node = &graph.nodes[name];
        for (k, storm) in storms.iter().enumerate() {
            let plan = plans[&(name.clone(), k)].path.clone();
            let out = req.out_dir.join(name).join(format!("{}.hdf", storm.name));
            let mut argv = vec![
                "solve".to_owned(),
                plan.to_string_lossy().into_owned(),
                "--out".to_owned(),
                out.to_string_lossy().into_owned(),
            ];
            if let Some(scale) = storm.rain_scale {
                argv.extend(["--rain-scale".to_owned(), format!("{scale:?}")]);
            }
            if let Some(x) = &node.x {
                argv.extend(["--x".to_owned(), x.clone()]);
            }
            for key in &node.allow {
                argv.extend(["--allow-unqualified-feature".to_owned(), key.clone()]);
            }
            argv.extend(req.rest.iter().cloned());
            let handoff = Handoff {
                inflows: inflows.remove(&(name.clone(), k)).unwrap_or_default(),
                outflows: channels
                    .iter()
                    .filter(|((from, storm, _), _)| from == name && *storm == k)
                    .map(|(_, channel)| channel.clone())
                    .collect(),
            };
            tasks.push(Task {
                node: name.clone(),
                storm: storm.clone(),
                plan,
                out,
                argv,
                handoff: Arc::new(handoff),
                pool,
            });
        }
    }
    Ok(Prepared {
        order,
        storms,
        tasks,
        links,
        pools,
    })
}

/// How a solve ended.
enum Outcome {
    Ran(ExitCode),
    /// An upstream solve ended without the hydrograph this one takes: it did not start, or
    /// stopped before writing anything.
    Upstream {
        started: bool,
        reason: String,
    },
    Panicked,
    /// The solve's threads could not be made or bound.
    Lane(String),
}

/// Where the solves run.
#[derive(Clone, Copy)]
enum Lanes<'a> {
    /// This many at once, on threads the machine schedules.
    Jobs(usize),
    /// One on each lane of a packing, with CPUs and a Rayon pool of its own.
    Packed(&'a Packing),
}

impl Lanes<'_> {
    fn jobs(self) -> usize {
        match self {
            Self::Jobs(jobs) => jobs,
            Self::Packed(packing) => packing.lanes(),
        }
    }
}

struct TaskRun {
    outcome: Outcome,
    /// Seconds from the start of the first solve.
    began: f64,
    ended: f64,
    gpu_device: Option<i32>,
    /// What the solve recorded of itself, when it had results.
    provenance: Option<RunProvenance>,
}

/// The job slots. Of the solves that are ready, the one furthest upstream goes first.
struct Slots {
    /// The free slots, and the solves that wait for one.
    state: Mutex<(BTreeSet<usize>, BTreeSet<usize>)>,
    changed: Condvar,
}

impl Slots {
    fn new(jobs: usize) -> Self {
        Self {
            state: Mutex::new(((0..jobs).collect(), BTreeSet::new())),
            changed: Condvar::new(),
        }
    }

    /// Runs `work` in a slot, whose number it is given.
    fn run<T>(&self, task: usize, work: impl FnOnce(usize) -> T) -> T {
        let lock = || self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let mut state = lock();
        state.1.insert(task);
        while state.0.is_empty() || state.1.first() != Some(&task) {
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        let slot = state.0.pop_first().expect("a slot is free");
        state.1.remove(&task);
        drop(state);
        self.changed.notify_all();
        let done = work(slot);
        lock().0.insert(slot);
        self.changed.notify_all();
        done
    }
}

/// Runs every task, each on a thread of its own.
fn run_tasks(
    tasks: &[Task],
    pools: Vec<Arc<Pool>>,
    stream: bool,
    lanes: Lanes<'_>,
    solve: &(impl Fn(&[String]) -> ExitCode + Sync),
    good: &(impl Fn(ExitCode) -> bool + Sync),
) -> Vec<TaskRun> {
    let started = Instant::now();
    let slots = Slots::new(lanes.jobs());
    // The storms of a node share the fill-reducing ordering of its mesh.
    #[cfg(feature = "faer")]
    let orderings: Vec<Arc<fast_unsteady_linalg::faer_spd::SharedOrdering>> =
        pools.iter().map(|_| Arc::default()).collect();
    // A node's plan is dropped when its last storm is done.
    let users: Vec<AtomicUsize> = (0..pools.len())
        .map(|pool| AtomicUsize::new(tasks.iter().filter(|t| t.pool == pool).count()))
        .collect();
    let pools: Vec<_> = pools.into_iter().map(|p| Mutex::new(Some(p))).collect();
    let pool_of = |task: &Task| {
        pools[task.pool]
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    };
    let one = |k: usize, task: &Task| -> TaskRun {
        let elapsed = || started.elapsed().as_secs_f64();
        let upstream = task
            .handoff
            .inflows
            .iter()
            .flat_map(|series| series.members())
            .try_for_each(|member| {
                if stream {
                    member.channel.wait_row(0).map(drop)
                } else {
                    member.channel.wait_closed()
                }
            });
        if let Err(reason) = upstream {
            let at = elapsed();
            let outcome = Outcome::Upstream {
                started: false,
                reason,
            };
            return TaskRun {
                outcome,
                began: at,
                ended: at,
                gpu_device: None,
                provenance: None,
            };
        }
        slots.run(k, |slot| {
            let began = elapsed();
            let pool = pool_of(task).clone().expect("the pool outlives its solves");
            let work = || {
                let _pooled = pool.enter();
                let _linked = task.handoff.enter();
                let (code, provenance) = provenance::collect(|| solve(&task.argv));
                (code, ensemble::storm_device(), provenance)
            };
            let ended = match lanes {
                Lanes::Jobs(_) => Ok(catch_unwind(AssertUnwindSafe(work))),
                Lanes::Packed(packing) => {
                    let name = format!("{}-{}", task.node, task.storm.name);
                    #[cfg(feature = "faer")]
                    let work = || orderings[task.pool].install(work);
                    packing.on_lane(slot, &name, work)
                }
            };
            let (mut gpu_device, mut provenance) = (None, None);
            let outcome = match ended {
                Err(lane) => Outcome::Lane(lane),
                Ok(Ok((code, device, run))) => {
                    (gpu_device, provenance) = (device, run);
                    Outcome::Ran(code)
                }
                Ok(Err(payload)) => match payload.downcast::<HandoffAborted>() {
                    Ok(aborted) => Outcome::Upstream {
                        started: true,
                        reason: aborted.0,
                    },
                    Err(_) => Outcome::Panicked,
                },
            };
            TaskRun {
                outcome,
                began,
                ended: elapsed(),
                gpu_device,
                provenance,
            }
        })
    };
    let one = &one;
    std::thread::scope(|scope| {
        let handles: Vec<_> = tasks
            .iter()
            .enumerate()
            .map(|(k, task)| {
                let (users, pool_of) = (&users, &pool_of);
                std::thread::Builder::new()
                    .name(format!("{}-{}", task.node, task.storm.name))
                    .stack_size(ensemble::STORM_STACK_BYTES)
                    .spawn_scoped(scope, move || {
                        let run = one(k, task);
                        // No solve waits for one that is over.
                        let why = match &run.outcome {
                            Outcome::Ran(code) if good(*code) => "handed on no hydrograph".into(),
                            Outcome::Ran(_) => "failed".into(),
                            Outcome::Panicked => "panicked".into(),
                            Outcome::Lane(reason) => format!("did not run: {reason}"),
                            Outcome::Upstream { reason, .. } => format!("did not run: {reason}"),
                        };
                        task.handoff
                            .fail(&format!("{} {}", describe(task), why.as_str()));
                        if users[task.pool].fetch_sub(1, Ordering::AcqRel) == 1 {
                            pool_of(task).take();
                        }
                        run
                    })
                    .expect("spawn a solve thread")
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a solve thread catches its panics"))
            .collect()
    })
}

fn describe(task: &Task) -> String {
    format!("node {:?}, {}", task.node, task.storm.name)
}

/// The report of the graph's hydrographs. `since` is the start of the run, when there was one.
fn link_reports(links: &[Link], since: Option<Instant>) -> Vec<serde_json::Value> {
    links
        .iter()
        .map(|link| {
            let clock = link.channel.clock();
            let mut report = json!({
                "from": link.edge.from,
                "line": link.edge.line,
                "from_kind": link.kind,
                "from_area": link.channel.source().area,
                "to": link.edge.to,
                "to_line": link.edge.to_line,
                "storm": link.storm,
                "scale": link.scale,
                "time_shift_seconds": link.time_shift_seconds,
                "transfer": link.transfer,
                "interval_seconds": clock.interval,
                "rows": clock.rows,
            });
            if let Some(since) = since {
                let at = |t: Option<Instant>| t.map(|t| (t - since).as_secs_f64());
                let [first, closed] = link.channel.instants();
                report["rows_handed_on"] = json!(link.channel.recorded());
                report["checked"] = json!(link.channel.closed() == Some(Ok(())));
                report["first_row_seconds"] = json!(at(first));
                report["complete_seconds"] = json!(at(closed));
            }
            report
        })
        .collect()
}

fn invalid(e: &str) -> ExitCode {
    eprintln!("fast-unsteady: {e}");
    ExitCode::from(2)
}

/// Runs the graph with `solve` as the command of every node and prints the JSON summary.
pub fn run(args: &[String], solve: fn(&[String]) -> ExitCode, warning: ExitCode) -> ExitCode {
    let req = match parse(args) {
        Ok(req) => req,
        Err(e) => return invalid(&e),
    };
    if let Some(refusal) = crate::batch_physics_refusal(&req.rest) {
        return crate::setting_refused("solve-dag", &refusal);
    }
    let prepared = match prepare(&req) {
        Ok(prepared) => prepared,
        Err(Stop::Invalid(e)) => return invalid(&e),
        Err(Stop::Refused(refusals)) => {
            for refusal in &refusals {
                eprintln!("fast-unsteady: {}: {}", refusal.key, refusal.detail);
            }
            crate::print(&json!({
                "schema": SCHEMA,
                "verdict": "refused",
                "output_written": false,
                "refusals": refusals,
            }));
            return ExitCode::from(3);
        }
    };
    let Prepared {
        order,
        storms,
        tasks,
        links,
        pools,
    } = prepared;
    let jobs = req.jobs(tasks.len());
    if let Some(refusal) = ensemble::shared_file(jobs) {
        return crate::setting_refused("solve-dag", &refusal);
    }
    if req.check {
        let solves: Vec<_> = tasks
            .iter()
            .map(|t| json!({"node": t.node, "storm": t.storm.name, "plan": t.plan, "out": t.out}))
            .collect();
        crate::print(&json!({
            "schema": SCHEMA,
            "verdict": "accepted",
            "output_written": false,
            "mode": req.mode.name(),
            "jobs": jobs,
            "order": order,
            "solves": solves,
            "hand_offs": link_reports(&links, None),
        }));
        return ExitCode::SUCCESS;
    }
    let devices = ensemble::Request {
        #[cfg(feature = "gpu-amg")]
        warmup_fork: false,
        cpu: None,
        plans: vec![String::new(); tasks.len()],
        scales: vec![None; tasks.len()],
        members: None,
        out_dir: PathBuf::new(),
        concurrent: jobs > 1,
        cluster_storms: false,
        cpu_fork: false,
        gpu_devices: req.gpu_devices.clone(),
        campaign_pack: None,
        campaign_checkpoint: 0,
        writer_threads: None,
        stage_dir: None,
        rest: req.rest.clone(),
    };
    if let Err(e) = ensemble::prepare_gpu(&devices) {
        return invalid(&e);
    }
    for task in &tasks {
        let dir = task.out.parent().expect("a result has a directory");
        let ready = if task.out.exists() {
            Err(format!("refusing to overwrite {}", task.out.display()))
        } else {
            std::fs::create_dir_all(dir)
                .map_err(|e| format!("cannot create {}: {e}", dir.display()))
        };
        if let Err(e) = ready {
            eprintln!("fast-unsteady: {e}");
            return ExitCode::from(1);
        }
    }
    let good = |code: ExitCode| code == ExitCode::SUCCESS || code == warning;
    let started = Instant::now();
    let stream = req.mode == Mode::Stream;
    let lanes = req.cpu.as_ref().map_or(Lanes::Jobs(jobs), Lanes::Packed);
    let runs = run_tasks(&tasks, pools, stream, lanes, &solve, &good);
    let wall = started.elapsed().as_secs_f64();
    // A streaming solve can end before its upstream solve has checked the last rows.
    let sound = |task: &Task, run: &TaskRun| {
        matches!(run.outcome, Outcome::Ran(code) if good(code))
            && task
                .handoff
                .inflows
                .iter()
                .flat_map(|series| series.members())
                .all(|member| member.channel.closed() == Some(Ok(())))
    };
    let all_ok = tasks.iter().zip(&runs).all(|(t, r)| sound(t, r));
    let per_solve: Vec<_> = tasks
        .iter()
        .zip(&runs)
        .map(|(task, run)| {
            let (status, detail) = match &run.outcome {
                Outcome::Ran(_) if sound(task, run) => ("solved", None),
                Outcome::Ran(code) if good(*code) => (
                    "upstream_failed",
                    Some("an upstream solve failed after this one took its flow".to_owned()),
                ),
                Outcome::Ran(code) => ("failed", Some(format!("{code:?}"))),
                Outcome::Panicked => ("panicked", None),
                Outcome::Lane(reason) => ("failed", Some(reason.clone())),
                Outcome::Upstream { started, reason } => (
                    if *started { "stopped" } else { "skipped" },
                    Some(reason.clone()),
                ),
            };
            let (waits, waited) = task
                .handoff
                .inflows
                .iter()
                .map(|series| series.waited())
                .fold((0, 0.0), |sum, (n, s)| (sum.0 + n, sum.1 + s));
            let exit_code = match run.outcome {
                Outcome::Ran(code) => provenance::exit_number(code),
                Outcome::Panicked => Some(101),
                Outcome::Lane(_) | Outcome::Upstream { .. } => None,
            };
            let mut entry = json!({
                "node": task.node,
                "storm": task.storm.name,
                "plan": task.plan,
                "out": task.out,
                "status": status,
                "detail": detail,
                "ok": sound(task, run),
                "exit_code": exit_code,
                "start_seconds": run.began,
                "end_seconds": run.ended,
                "wall_seconds": run.ended - run.began,
                "inflow_waits": waits,
                "inflow_wait_seconds": waited,
                "gpu_device": run.gpu_device,
            });
            let asked = task.storm.rain_scale;
            provenance::record_in_batch(&mut entry, run.provenance.as_ref(), asked);
            entry
        })
        .collect();
    println!(
        "{}",
        json!({
            "solve_dag": {
                "schema": SCHEMA,
                "mode": req.mode.name(),
                "jobs": jobs,
                "cpu_packing": req.cpu,
                "order": order,
                "storms": storms.iter().map(|s| &s.name).collect::<Vec<_>>(),
                "solves": tasks.len(),
                "wall_seconds": wall,
                "solve_seconds": runs.iter().map(|r| r.ended - r.began).sum::<f64>(),
                "all_ok": all_ok,
                "gpu_shared_static": ensemble::shared_static(),
                "gpu_devices": ensemble::device_reports(),
                "per_solve": per_solve,
                "hand_offs": link_reports(&links, Some(started)),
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
    fn parses_the_graph_and_passes_solve_flags_on() {
        let r = parse(&s(&[
            "--graph",
            "basin.toml",
            "--out-dir",
            "out",
            "--dag-mode",
            "stream",
            "--jobs",
            "3",
            "--rain-scales",
            "1,2",
            "--solver",
            "faer",
            "--threads",
            "4",
            "--gpu-devices",
            "0",
        ]))
        .unwrap();
        assert_eq!((r.mode, r.jobs(8), r.check), (Mode::Stream, 3, false));
        assert_eq!(r.rest, s(&["--solver", "faer", "--threads", "4"]));
        assert_eq!(r.gpu_devices.as_deref(), Some("0"));
        assert_eq!(r.scales, Some(vec![1.0, 2.0]));
        assert!(!r.on_vram());
        let given = ["--graph", "g", "--out-dir", "o"];
        let with = |more: &[&str]| parse(&s(&[&given[..], more].concat()));
        assert_eq!(with(&[]).unwrap().mode, Mode::Wave);
        assert_eq!(with(&["--solver", "gpu-amg-vram"]).unwrap().jobs(6), 6);
        assert_eq!(with(&["--dag-mode", "sequential"]).unwrap().jobs(6), 1);
        let full = ["--output-profile", "full"];
        assert_eq!(with(&full).unwrap().rest, s(&full));
        for bad in [
            &["--dag-mode", "x"][..],
            &["--jobs", "0"],
            &["--jobs"],
            &["--out", "f"],
            &["--x", "x01"],
            &["--rain-scale", "2"],
            &["--rain-scales", "0"],
            &["--placeholder"],
            &["--output-profile", "envelope-only"],
            &["plan.hdf"],
            &["--dag-mode", "sequential", "--jobs", "2"],
        ] {
            assert!(with(bad).is_err(), "{bad:?}");
        }
        assert!(parse(&s(&["--graph", "g"])).is_err());
        assert!(parse(&s(&["--out-dir", "o"])).is_err());
    }

    /// A task that takes the flows of `from` and hands on one line.
    fn task(node: &str, pool: usize, from: &[&Task]) -> Task {
        let clock = Clock {
            start: 0,
            interval: 60,
            rows: 3,
        };
        let source = Location {
            kind: LineKind::Boundary,
            area: "Mesh".into(),
            line: "Out".into(),
        };
        let members: Vec<Member> = from
            .iter()
            .map(|up| Member {
                channel: up.handoff.outflows[0].clone(),
                scale: 1.0,
                shift_seconds: 0,
            })
            .collect();
        let inflows = if members.is_empty() {
            Vec::new()
        } else {
            let transfer = hydro::Transfer::ExactF32Dss;
            vec![InflowSeries::new("Mesh", "In", (0, 120), members, transfer).unwrap()]
        };
        Task {
            node: node.into(),
            storm: Storm {
                name: "s".into(),
                rain_scale: None,
            },
            plan: PathBuf::new(),
            out: PathBuf::new(),
            argv: vec![node.into()],
            handoff: Arc::new(Handoff {
                inflows,
                outflows: vec![HydroChannel::new(source, clock)],
            }),
            pool,
        }
    }

    fn run_all(tasks: &[Task], stream: bool, jobs: usize, fails: &str) -> (Vec<TaskRun>, String) {
        let pools = (0..tasks.len()).map(|_| Pool::new()).collect();
        let log = Mutex::new(String::new());
        let solve = |argv: &[String]| {
            let node = argv[0].as_str();
            log.lock().unwrap().push_str(node);
            let task = tasks.iter().find(|t| t.node == node).unwrap();
            for row in 0..3 {
                for member in task.handoff.inflows.iter().flat_map(|s| s.members()) {
                    if let Err(reason) = member.channel.wait_row(row) {
                        std::panic::resume_unwind(Box::new(HandoffAborted(reason)));
                    }
                }
                if row == 2 && node == fails {
                    return ExitCode::from(3);
                }
                task.handoff.outflows[0].push([row as f32]).unwrap();
            }
            hydro_close(task);
            ExitCode::SUCCESS
        };
        let runs = run_tasks(tasks, pools, stream, Lanes::Jobs(jobs), &solve, &|c| {
            c == ExitCode::SUCCESS
        });
        (runs, log.into_inner().unwrap())
    }

    /// Closes the outflow of a pretended solve the way a real one does.
    fn hydro_close(task: &Task) {
        use fast_unsteady_h5::build::f32_dataset;
        let path = format!(
            "{}/Output/Output Blocks/{}/Unsteady Time Series/2D Flow Areas/Mesh/Boundary Conditions/Out",
            fast_unsteady_results::UNSTEADY,
            fast_unsteady_results::twod::DSS_HYDROGRAPH
        );
        let rows = [0.0, 0.0, 0.0, 1.0, 0.0, 2.0];
        let tree = fast_unsteady_results::ResultsTree {
            datasets: vec![f32_dataset(&path, &[3, 2], &rows, Vec::new())],
            ..Default::default()
        };
        let outflows = Arc::new(Handoff {
            inflows: Vec::new(),
            outflows: task.handoff.outflows.clone(),
        });
        let _entered = outflows.enter();
        hydro::finish(&tree).unwrap();
    }

    fn chain_and_branch() -> Vec<Task> {
        let a = task("a", 0, &[]);
        let b = task("b", 1, &[]);
        let c = task("c", 2, &[&a, &b]);
        let d = task("d", 3, &[&c]);
        vec![a, b, c, d]
    }

    /// Any job count finishes in both modes, one solve at a time included.
    #[test]
    fn a_tree_runs_in_flow_order() {
        for stream in [false, true] {
            for jobs in [1, 2, 4] {
                let tasks = chain_and_branch();
                let (runs, log) = run_all(&tasks, stream, jobs, "");
                assert!(
                    runs.iter()
                        .all(|r| matches!(r.outcome, Outcome::Ran(ExitCode::SUCCESS)))
                );
                let at = |node| log.find(node).unwrap();
                assert_eq!(log.len(), 4);
                assert!(at('c') > at('a').max(at('b')) && at('d') > at('c'), "{log}");
            }
        }
    }

    /// A failed solve takes the solves below it with it, and no others, and nothing hangs.
    #[test]
    fn a_failure_stops_what_is_downstream_of_it() {
        for stream in [false, true] {
            let tasks = chain_and_branch();
            let (runs, log) = run_all(&tasks, stream, 4, "a");
            assert!(matches!(runs[0].outcome, Outcome::Ran(c) if c == ExitCode::from(3)));
            assert!(matches!(runs[1].outcome, Outcome::Ran(ExitCode::SUCCESS)));
            for run in &runs[2..] {
                let Outcome::Upstream { started, reason } = &run.outcome else {
                    panic!("ran below a failed solve");
                };
                assert!(stream || !started);
                assert!(reason.contains("node \"a\", s failed"), "{reason}");
            }
            assert!(stream || log.len() == 2, "{log}");
        }
    }

    #[test]
    fn storms_come_from_one_place() {
        let plain = Graph::from_toml("[nodes.a]\nplan = \"p\"").unwrap();
        let listed =
            Graph::from_toml("[[storms]]\nname = \"big\"\n[nodes.a]\nplan = \"p\"").unwrap();
        let request = |more: &[&str]| {
            parse(&s(&[&["--graph", "g", "--out-dir", "o"][..], more].concat())).unwrap()
        };
        let names = |r: &Request, g: &Graph| -> Vec<(String, Option<f64>)> {
            let storms = r.storms(g).unwrap();
            storms.into_iter().map(|s| (s.name, s.rain_scale)).collect()
        };
        let bare = request(&[]);
        assert_eq!(names(&bare, &plain), [("storm-0".into(), None)]);
        assert_eq!(names(&bare, &listed), [("big".into(), None)]);
        let scaled = request(&["--rain-scales", "1,2.5"]);
        assert_eq!(names(&scaled, &plain)[1], ("storm-1".into(), Some(2.5)));
        assert!(scaled.storms(&listed).is_err());
    }
}
