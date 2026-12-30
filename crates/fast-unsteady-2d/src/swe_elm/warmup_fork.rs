//! Exact warm-up prefix reuse for ensembles (disable with `--no-warmup-fork`).
//!
//! The initial-condition warm-up of a fixed-step SWE-ELM area samples its boundaries at model
//! start only and takes no rain and no wind, so storms that differ only later take identical
//! warm-up steps. In a [`fast_unsteady_bundle::pool::Pool`] the first such storm takes them and
//! keeps a [`Snapshot`] of everything the last one leaves behind; the others start from it.
//!
//! Which storms may share one is decided by a [`Manifest`]: a byte record of all the warm-up
//! reads. A fork needs the whole record to be equal, byte for byte, not only its digest, and
//! the snapshot must stand at exactly this run's transition step. The record is default-deny:
//! it holds the complete `Plan Data` and `Event Conditions` groups, except for
//!
//! * plan and flow titles, short identifiers and file names ([`LABELS`]);
//! * `Boundary Conditions`, replaced by each line as the solver parsed it with its ordinate at
//!   model start, the only one the warm-up reads;
//! * `Meteorology`, which the warm-up does not read (`preconditions` refuses rain in it).
//!
//! The exact geometry identity guards the ensemble-wide GPU prefix as well as the CPU
//! snapshot. A common mesh alone does not imply the same roughness or loss tables.
//!
//! Every form whose warm-up carries more state than the snapshot, or whose solver may answer
//! from its own history, takes its own warm-up ([`Warmup::Own`] names the reason).

use super::step::{SweElm, WarmState};
use crate::boundary::{BoundaryFace, BoundaryKind, BoundaryLine, Hydrograph};
use crate::checkpoint::{Writer, digest};
use crate::model::Model;
use fast_unsteady_bundle::Bundle;
use fast_unsteady_results::twod::AreaIteration;

/// Changes when the record or the snapshot changes meaning.
const SCHEMA: &[u8] = b"fast-unsteady-warmup-fork/v2";

/// Attributes of `Plan Data/Plan Information` that name the plan and set nothing in the solve.
const LABELS: [&str; 8] = [
    "Project Filename",
    "Project Title",
    "Plan Title",
    "Plan Name",
    "Plan Filename",
    "Plan ShortID",
    "Flow Title",
    "Flow Filename",
];

/// How a run under the switch came by its warmed-up state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Warmup {
    /// It took the warm-up steps, and other storms may fork from the state.
    Built { key: String, steps: usize },
    /// It started from the state another storm built.
    Forked { key: String, steps: usize },
    /// It took its own warm-up, for this reason.
    Own(&'static str),
}

/// The clock and controls of the warm-up.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Transition {
    /// Warm-up steps taken before the first event step: the fork stands after the last one.
    pub steps: usize,
    pub step_seconds: f64,
    pub ramp_hours: f64,
    pub stage_tolerance: f64,
    pub volume_tolerance: f64,
    pub maximum_sweeps: usize,
}

/// Everything the warm-up reads, as bytes.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Manifest {
    record: Vec<u8>,
    steps: usize,
}

impl Manifest {
    /// The record of this run, or why it cannot share a warm-up. `engine` is as built, before
    /// its first step.
    pub(crate) fn of(
        bundle: &Bundle,
        model: &Model,
        engine: &SweElm<'_>,
        transition: Transition,
        device: bool,
    ) -> Result<Result<Self, &'static str>, String> {
        if let Some(reason) = refusal(bundle, model, engine, transition, device)? {
            return Ok(Err(reason));
        }
        let mut out = Writer::default();
        out.bytes(SCHEMA);
        out.u64(bundle.geometry_id());
        transition.write(&mut out);
        // Process-wide settings and the parsed controls. `Debug` prints a float's shortest exact
        // form, so equal text is equal bits.
        out.bytes(
            format!(
                "{:?}",
                (
                    (model.ruleset, model.rules, model.corrections),
                    (model.additional, &model.areas, model.plan_warmup_count),
                    (engine.solver_names(), solver_options()),
                    fast_unsteady_linalg::spd_reuse::options(),
                )
            )
            .as_bytes(),
        );
        write_lines(&model.boundaries[0], &mut out);
        for root in ["Plan Data", "Event Conditions"] {
            bundle.h5.canonical(root, &left_out, &mut out.0)?;
        }
        out.bytes(&engine.warm_state().encode());
        Ok(Ok(Self {
            record: out.0,
            steps: transition.steps,
        }))
    }

    pub(crate) fn key(&self) -> String {
        format!("{:032x}", digest(&self.record))
    }
}

impl Transition {
    fn write(self, out: &mut Writer) {
        let Self {
            steps,
            step_seconds,
            ramp_hours,
            stage_tolerance,
            volume_tolerance,
            maximum_sweeps,
        } = self;
        out.u64(steps as u64);
        out.f64(step_seconds);
        out.f64(ramp_hours);
        out.f64(stage_tolerance);
        out.f64(volume_tolerance);
        out.u64(maximum_sweeps as u64);
    }
}

/// The objects and attributes of the plan HDF the record leaves out (see the module docs).
fn left_out(path: &str, attribute: Option<&str>) -> bool {
    match attribute {
        Some(name) => path == "Plan Data/Plan Information" && LABELS.contains(&name),
        None => matches!(
            path,
            "Event Conditions/Unsteady/Boundary Conditions" | "Event Conditions/Meteorology"
        ),
    }
}

/// What the warm-up reads of each boundary line. The destructuring is exhaustive, so a new field
/// has to be placed here.
fn write_lines(lines: &[BoundaryLine], out: &mut Writer) {
    let at_start = |series: &Hydrograph| series.at(0.0);
    out.u64(lines.len() as u64);
    for BoundaryLine { name, kind, faces } in lines {
        out.bytes(name.as_bytes());
        match kind {
            BoundaryKind::Flow {
                series,
                energy_slope,
            } => {
                out.u64(1);
                out.f64(at_start(series));
                out.f64(*energy_slope);
            }
            BoundaryKind::Stage {
                series,
                use_initial_stage,
            } => {
                out.u64(2);
                out.f64(at_start(series));
                out.u64(u64::from(*use_initial_stage));
            }
            BoundaryKind::NormalDepth { energy_slope } => {
                out.u64(3);
                out.f64(*energy_slope);
            }
        }
        out.u64(faces.len() as u64);
        for &BoundaryFace { index, fraction } in faces {
            out.u64(index as u64);
            out.f64(fraction);
        }
    }
}

#[cfg(feature = "faer")]
fn solver_options() -> &'static fast_unsteady_linalg::faer_spd::FaerOptions {
    fast_unsteady_linalg::faer_spd::options()
}

#[cfg(not(feature = "faer"))]
fn solver_options() {}

/// Why a faer factorization may depend on the ones before it under these options.
#[cfg(feature = "faer")]
fn solver_history(o: &fast_unsteady_linalg::faer_spd::FaerOptions) -> Option<&'static str> {
    use fast_unsteady_linalg::faer_spd::CompSplitMode;
    (o.reuse.enabled
        || o.woodbury.max_rank > 0
        || o.tile_ic_delta > 0.0
        || o.strip_diag
        || o.comp_split == CompSplitMode::All)
        .then_some("the faer options let a solve depend on earlier factorizations")
}

#[cfg(feature = "faer")]
fn engine_history(engine: &SweElm<'_>) -> Option<&'static str> {
    let faer = engine.solver_names().contains(&"faer-sparse-cholesky");
    faer.then(|| solver_history(solver_options())).flatten()
}

#[cfg(not(feature = "faer"))]
fn engine_history(_: &SweElm<'_>) -> Option<&'static str> {
    None
}

fn refusal(
    bundle: &Bundle,
    model: &Model,
    engine: &SweElm<'_>,
    transition: Transition,
    device: bool,
) -> Result<Option<&'static str>, String> {
    if let Some(reason) = engine_history(engine) {
        return Ok(Some(reason));
    }
    let probing = crate::step_stats::first_warmup_step(transition.steps, usize::MAX) != 1;
    let forms = [
        (!bundle.is_shared(), "the storm shares no plan with others"),
        (transition.steps == 0, "the plan has no warm-up"),
        (device, "the VRAM-resident engine keeps its own state"),
        (
            model.prior.is_some(),
            "the run starts from a prior water surface",
        ),
        (
            model.connection_warmup_steps != 0
                || model.pool_connection.is_some()
                || !model.same_mesh_links.is_empty()
                || model.mesh_link_count() != 0
                || !model.bridges.is_empty(),
            "the warm-up carries connection or bridge state",
        ),
        (
            model.calibration.is_some(),
            "calibration regions keep warm-up state",
        ),
        (probing, "a probe run skips warm-up steps"),
    ];
    Ok(forms.iter().find(|(on, _)| *on).map(|&(_, reason)| reason))
}

/// The state after the last warm-up step.
pub(crate) struct Snapshot {
    manifest: Manifest,
    /// Warm-up steps actually taken, counted as they were.
    completed: usize,
    diagnostic: AreaIteration,
    state: WarmState,
    /// Digest of `state` when it was taken.
    checksum: u128,
}

impl Snapshot {
    fn take(
        manifest: Manifest,
        completed: usize,
        diagnostic: AreaIteration,
        engine: &SweElm<'_>,
    ) -> Self {
        let state = engine.warm_state();
        Self {
            manifest,
            completed,
            diagnostic,
            checksum: digest(&state.encode()),
            state,
        }
    }

    /// Put `engine` after the last warm-up step of its own run, described by `manifest`.
    fn adopt(&self, manifest: &Manifest, engine: &mut SweElm<'_>) -> Result<AreaIteration, String> {
        if self.manifest != *manifest {
            return Err("the snapshot belongs to another warm-up".into());
        }
        if self.completed != manifest.steps {
            return Err(format!(
                "the snapshot stands after warm-up step {}, the run needs step {}",
                self.completed, manifest.steps
            ));
        }
        if digest(&self.state.encode()) != self.checksum {
            return Err("the snapshot changed since it was taken".into());
        }
        engine.adopt_warm_state(&self.state)?;
        Ok(self.diagnostic)
    }
}

/// Bring `engine` through the warm-up `manifest` describes: from the pool's snapshot, or with
/// `step(engine, k)` for each `k` in `1..=steps`, leaving a snapshot. A storm that asks while
/// another builds it waits.
pub(crate) fn warm_up<'a>(
    bundle: &Bundle,
    manifest: Manifest,
    engine: &mut SweElm<'a>,
    mut step: impl FnMut(&mut SweElm<'a>, usize) -> Result<AreaIteration, String>,
) -> Result<(AreaIteration, Warmup), String> {
    let (key, steps) = (manifest.key(), manifest.steps);
    let (mut offered, mut built) = (Some(manifest), false);
    let snapshot = bundle.shared_geometry(&format!("warmup-fork {key}"), || {
        built = true;
        let manifest = offered.take().expect("the builder runs at most once");
        let mut diagnostic = AreaIteration::default();
        let mut completed = 0;
        for k in 1..=steps {
            diagnostic = step(engine, k)?;
            completed += 1;
        }
        Ok::<_, String>(Snapshot::take(manifest, completed, diagnostic, engine))
    })?;
    if built {
        return Ok((snapshot.diagnostic, Warmup::Built { key, steps }));
    }
    let manifest = offered.expect("the builder did not run");
    let diagnostic = snapshot
        .adopt(&manifest, engine)
        .map_err(|e| format!("{}: {e}", crate::route::WARMUP_FORK))?;
    Ok((diagnostic, Warmup::Forked { key, steps }))
}

#[cfg(all(test, feature = "faer"))]
mod tests;
