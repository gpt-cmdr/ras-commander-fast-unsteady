//! Restart output of the finite-difference engine: which main steps write a file, the table sizes
//! of the geometry, and the accepted state captured at those steps.
//!
//! The qualified form is a single reach between an inflow hydrograph and a downstream stage
//! hydrograph with no crossings, storage, pumps or lateral structures. Every other plan that
//! requests a restart keeps solving and reports a typed refusal for the file.

use crate::Refusal;
use crate::engine::Output;
use crate::model::{ExternalBc, Model};
use fast_unsteady_bundle::Bundle;
use fast_unsteady_bundle::restart_write::{
    self as native, Fd1dCounts, Fd1dRestart, Fd1dSection, RELEASE_PREFIX, RestartWritten, Timing,
    WriteRefusal, WriteRequest,
};
use fast_unsteady_results::time;
use serde::Serialize;

const STATION_INFO: &str = "Geometry/Cross Sections/Station Elevation Info";
const MANNING_INFO: &str = "Geometry/Cross Sections/Manning's n Info";

/// Largest distance (seconds) between a written time and the computation grid. The compiled
/// boundary file carries the time as decimal hours with six digits.
const GRID_TOLERANCE_S: f64 = 0.01;

/// What the plan asks for and what this run can write.
#[derive(Debug, Clone, Serialize)]
pub struct RestartWrite {
    pub request: Option<WriteRequest>,
    /// Main steps whose end state is written; empty when refused.
    pub steps: Vec<usize>,
    pub refusal: Option<WriteRefusal>,
    /// The step of the fixed date-time write, when requested and writable.
    #[serde(skip)]
    timed_step: Option<usize>,
    /// The last step of the window, when the end write is requested and writable.
    #[serde(skip)]
    end_step: Option<usize>,
    #[serde(skip)]
    layout: Option<Layout>,
    /// The run started from a restart file.
    #[serde(skip)]
    restart_start: bool,
    /// A midnight write is named `2400` (`restart.write_time_name`).
    #[serde(skip)]
    midnight_2400: bool,
}

/// The file-name form this run uses.
type FileName = fn(&str, &str, &str) -> Result<String, WriteRefusal>;

fn name_form(midnight_2400: bool) -> FileName {
    if midnight_2400 {
        native::file_name_midnight_2400
    } else {
        native::file_name
    }
}

impl Model {
    /// Plans the restart write again with the midnight `2400` name admitted. Without this call a
    /// write at midnight is refused as `restart.write_time_name`.
    pub fn admit_midnight_restart_name(&mut self, b: &Bundle) {
        let Some(restart_start) = self.restart_write.as_ref().map(|w| w.restart_start) else {
            return;
        };
        self.restart_write = plan(b, self, restart_start, true);
    }

    /// Re-plans any restart write after [`Model::cap_window`] shortened `self.steps`.
    pub(crate) fn replan_restart_write(&mut self, b: &Bundle) {
        let Some((restart_start, midnight_2400)) = self
            .restart_write
            .as_ref()
            .map(|w| (w.restart_start, w.midnight_2400))
        else {
            return;
        };
        self.restart_write = plan(b, self, restart_start, midnight_2400);
    }
}

#[derive(Debug, Clone, Copy)]
struct Layout {
    counts: Fd1dCounts,
    date: [i32; 3],
    clock_start: f64,
    step_seconds: i64,
}

/// The accepted state at the end of one main step.
#[derive(Debug, Clone)]
pub struct Checkpoint {
    pub step: usize,
    pub elapsed_hours: f64,
    pub following_hours: f64,
    pub clock_hours: f64,
    pub stage: Vec<f64>,
    pub flow: Vec<f32>,
    pub stage_aux: Vec<f32>,
    pub flow_aux: Vec<f32>,
    pub volumes: [f64; 5],
}

/// The plan's restart request and the steps it can be written at, or `None` without a request.
pub(crate) fn plan(
    b: &Bundle,
    m: &Model,
    restart_start: bool,
    midnight_2400: bool,
) -> Option<RestartWrite> {
    let request = match WriteRequest::read(b) {
        Ok(None) => return None,
        Ok(Some(request)) => request,
        Err(refusal) => {
            return Some(RestartWrite {
                request: None,
                steps: Vec::new(),
                refusal: Some(refusal),
                timed_step: None,
                end_step: None,
                layout: None,
                restart_start,
                midnight_2400,
            });
        }
    };
    let write = match evaluate(b, m, &request, restart_start, midnight_2400) {
        Ok((steps, layout)) => {
            let timed_step = request.fixed_hours.map(|hours| {
                // `evaluate` validated that the time is a whole number of steps.
                (hours * 3600.0 / layout.step_seconds as f64).round() as usize
            });
            let end_step = request.at_end.then_some(m.steps);
            RestartWrite {
                request: Some(request),
                steps,
                refusal: None,
                timed_step,
                end_step,
                layout: Some(layout),
                restart_start,
                midnight_2400,
            }
        }
        Err(refusal) => RestartWrite {
            request: Some(request),
            steps: Vec::new(),
            refusal: Some(refusal),
            timed_step: None,
            end_step: None,
            layout: None,
            restart_start,
            midnight_2400,
        },
    };
    Some(write)
}

/// A Modified Puls plan may not ask for a restart file: the write plan is built before routing is
/// attached, and what the file should hold for a routed section is unobserved.
pub(crate) fn refuse_routed(write: Option<&RestartWrite>) -> Result<(), Refusal> {
    match write {
        None => Ok(()),
        Some(_) => Err(Refusal::unsupported(
            "restart.write_modified_puls",
            "Modified Puls: a restart-file write from a routed reach is unobserved",
            "P2",
        )),
    }
}

fn evaluate(
    b: &Bundle,
    m: &Model,
    request: &WriteRequest,
    restart_start: bool,
    midnight_2400: bool,
) -> Result<(Vec<usize>, Layout), WriteRefusal> {
    let s = &b.summary;
    if !s.file_version.starts_with(RELEASE_PREFIX) {
        return Err(WriteRefusal::new(
            "restart.write_version",
            format!(
                "{} is not a qualified HEC-RAS 7.0.2 release",
                s.file_version
            ),
        ));
    }
    if s.units_system != "US Customary" {
        return Err(WriteRefusal::new(
            "restart.write_units",
            format!("units system {:?}", s.units_system),
        ));
    }
    if restart_start {
        return Err(WriteRefusal::new(
            "restart.write_after_restart",
            "the timing record of a run that started from a restart file is unobserved",
        ));
    }
    if m.net.reaches.len() != 1 || m.net.mesh_end() {
        return Err(WriteRefusal::new(
            "restart.write_network",
            "only a single reach without a 2D connection is qualified",
        ));
    }
    if !m.bridges.is_empty()
        || !m.inline_overflows.is_empty()
        || !m.storage.is_empty()
        || !m.storage_weirs.is_empty()
        || m.pump.is_some()
        || m.lateral_weirs().next().is_some()
        || !m.mesh_laterals.is_empty()
        || m.lateral_rules.is_some()
    {
        return Err(WriteRefusal::new(
            "restart.write_structures",
            "crossing, storage, pump and lateral-structure state is not written",
        ));
    }
    if !matches!(
        (m.bc_up.as_slice(), m.bc_down.as_slice()),
        (
            [Some(ExternalBc::Flow(_))],
            [Some(ExternalBc::StageHydrograph(_))]
        )
    ) {
        return Err(WriteRefusal::new(
            "restart.write_boundary",
            "only an inflow hydrograph upstream and a stage hydrograph downstream are qualified",
        ));
    }
    if m.params.warmup_steps > 0 {
        return Err(WriteRefusal::new(
            "restart.write_warmup",
            "the timing and volume accounting of a computed-start warm-up are unobserved",
        ));
    }
    // Critical-boundary time slicing is not refused here: most plans enable it and never slice.
    // The engine withholds a checkpoint once a step has actually been sliced (`Output`).
    let comp = time::parse_interval(&s.plan.computation_interval).map_err(|e| {
        WriteRefusal::new("restart.write_time", format!("computation interval: {e}"))
    })?;
    let mut steps = Vec::new();
    if let Some(hours) = request.fixed_hours {
        let seconds = hours * 3600.0;
        let step = (seconds / comp as f64).round();
        if (seconds - step * comp as f64).abs() > GRID_TOLERANCE_S {
            return Err(WriteRefusal::new(
                "restart.write_time_unaligned",
                format!("{hours} h is not a whole number of {comp} s computation steps"),
            ));
        }
        if step < 1.0 || step > m.steps as f64 {
            return Err(WriteRefusal::new(
                "restart.write_time_range",
                format!("{hours} h is outside steps 1..={} of the window", m.steps),
            ));
        }
        steps.push(step as usize);
    }
    if request.at_end {
        if m.steps == 0 {
            return Err(WriteRefusal::new(
                "restart.write_time_range",
                "the window has no computation step",
            ));
        }
        steps.push(m.steps);
    }
    steps.sort_unstable();
    steps.dedup();
    for &step in &steps {
        let at = m.sim_start + step as i64 * comp;
        name_form(midnight_2400)("", "", &time::stamp(at))?;
    }

    let rows = |path: &str| -> Result<(usize, usize), WriteRefusal> {
        let (shape, values) =
            b.h5.i32_array(path)
                .map_err(|e| WriteRefusal::new("restart.write_layout", format!("{path}: {e}")))?;
        match shape[..] {
            [n, 2] if values.len() as u64 == 2 * n => Ok((
                n as usize,
                values.chunks(2).map(|row| row[1].max(0) as usize).sum(),
            )),
            _ => Err(WriteRefusal::new(
                "restart.write_layout",
                format!("{path} has shape {shape:?}"),
            )),
        }
    };
    let (sections, station_points) = rows(STATION_INFO)?;
    let (manning_rows, manning_segments) = rows(MANNING_INFO)?;
    if sections != m.net.nodes || manning_rows != sections {
        return Err(WriteRefusal::new(
            "restart.write_layout",
            "the cross-section tables do not match the network nodes",
        ));
    }
    let (date, clock_start) = window_start(m.sim_start);
    Ok((
        steps,
        Layout {
            counts: Fd1dCounts {
                sections,
                station_points,
                manning_segments,
            },
            date,
            clock_start,
            step_seconds: comp,
        },
    ))
}

/// Start date and clock hour in HEC's window notation, where midnight is hour 24 of the day
/// before.
fn window_start(t: time::Instant) -> ([i32; 3], f64) {
    let (day, seconds) = if t.rem_euclid(86400) == 0 {
        (t.div_euclid(86400) - 1, 86400)
    } else {
        (t.div_euclid(86400), t.rem_euclid(86400))
    };
    let (year, month, day) = time::civil_from_days(day);
    (
        [year as i32, month as i32, day as i32],
        seconds as f64 / 3600.0,
    )
}

/// Lateral-inflow volume of one step in float32 acre-feet, and whether it is determinate.
///
/// The native restart accumulates this float32 increment in double precision. It is not the
/// seconds form `(Q dt) / 43560` of the boundary volumes: on TN01 (three flat hydrographs, 724
/// cfs, 15 s) the native increment is 0.24931131 acre-feet, one float32 spacing above that form.
/// The hours form `((Q dt_h) 3600) / 43560` reproduces it, and so do the other operation orders
/// listed here, which a flat hydrograph cannot tell apart. The value is determinate only when
/// every such order gives the same bits; the restart is withheld otherwise.
pub(crate) fn lateral_step_volume(
    flows: &[f32],
    total: f64,
    segments: &[f32],
    dt_s: f32,
    dt_h: f64,
) -> (f32, bool) {
    const SECONDS: f32 = 3600.0;
    const SQUARE_FEET: f32 = 43560.0;
    let mut segment_sum = 0.0f32;
    for &q in segments {
        segment_sum += q;
    }
    let steps = [dt_h as f32, dt_s / SECONDS];
    let forms = |q: f32, d: f32| {
        [
            ((q * d) * SECONDS) / SQUARE_FEET,
            (q * (d * SECONDS)) / SQUARE_FEET,
            (q * d) * (SECONDS / SQUARE_FEET),
            ((q * SECONDS) * d) / SQUARE_FEET,
        ]
    };
    let mut lead: Option<f32> = None;
    let mut determinate = true;
    let mut seen = |value: f32| {
        if let Some(first) = lead {
            determinate &= first.to_bits() == value.to_bits();
        } else {
            lead = Some(value);
        }
    };
    for d in steps {
        for q in [total as f32, segment_sum] {
            forms(q, d).into_iter().for_each(&mut seen);
        }
        // Per-hydrograph products summed in float32 (the order that also reproduces TN01).
        let mut sum = 0.0f32;
        for &q in flows {
            sum += ((q * SECONDS) * d) / SQUARE_FEET;
        }
        seen(sum);
    }
    (lead.unwrap_or(0.0), determinate)
}

/// The native clock hour: the step in double hours is added to a running hour that wraps at 24.
pub(crate) fn advance_clock(clock: f64, step_hours: f64) -> f64 {
    let next = clock + step_hours;
    if next >= 24.0 { next - 24.0 } else { next }
}

impl RestartWrite {
    pub(crate) fn active(&self) -> Option<(&[usize], f64)> {
        let layout = self.layout.as_ref()?;
        Some((&self.steps, layout.clock_start))
    }

    /// The requested files that a restart written at each of `written_steps` satisfies. One
    /// file serves both requests when the fixed time is the last step.
    pub fn outputs_for(&self, written_steps: &[usize]) -> RestartWritten {
        let written = |step: Option<usize>| step.is_some_and(|s| written_steps.contains(&s));
        RestartWritten {
            at_time: written(self.timed_step),
            at_end: written(self.end_step),
        }
    }

    /// The files this plan will write when the run is not withheld at run time: nothing when
    /// the plan has no request or the writer refuses it.
    pub fn planned_outputs(&self) -> RestartWritten {
        if self.refusal.is_some() {
            RestartWritten::default()
        } else {
            self.outputs_for(&self.steps)
        }
    }
}

impl Checkpoint {
    /// Serializes this checkpoint for `m`.
    pub fn encode(&self, m: &Model, release: &str) -> Result<Vec<u8>, WriteRefusal> {
        let write = m.restart_write.as_ref().and_then(|w| w.layout.as_ref());
        let layout = write.ok_or_else(|| {
            WriteRefusal::new("restart.write_layout", "the model has no restart layout")
        })?;
        let sections =
            m.xs.iter()
                .enumerate()
                .map(|(i, [river, reach, station, _])| Fd1dSection {
                    river,
                    reach,
                    station,
                    stage: self.stage[i],
                    flow: self.flow[i],
                    stage_aux: self.stage_aux[i],
                    flow_aux: self.flow_aux[i],
                })
                .collect();
        native::encode_fd1d(&Fd1dRestart {
            release,
            counts: layout.counts,
            theta: m.params.theta,
            timing: Timing {
                elapsed_hours: self.elapsed_hours,
                following_hours: self.following_hours,
                clock_hours: self.clock_hours,
                date: layout.date,
            },
            volumes: self.volumes,
            sections,
        })
    }

    /// The native file name of this checkpoint.
    pub fn file_name(&self, m: &Model, project: &str, plan: &str) -> Result<String, WriteRefusal> {
        let write = m.restart_write.as_ref();
        let layout = write.and_then(|w| w.layout.as_ref()).ok_or_else(|| {
            WriteRefusal::new("restart.write_layout", "the model has no restart layout")
        })?;
        let at = m.sim_start + self.step as i64 * layout.step_seconds;
        name_form(write.is_some_and(|w| w.midnight_2400))(project, plan, &time::stamp(at))
    }
}

impl Output {
    /// The restart checkpoints captured during the run.
    pub fn restart_checkpoints(&self) -> &[Checkpoint] {
        &self.restart_checkpoints
    }

    /// The refusal for requested steps that were not captured.
    ///
    /// Either the run sliced a main step (critical-boundary time slicing) at or before the
    /// write, whose native timing counters are unobserved, or the lateral-inflow volume
    /// depended on the order of float32 operations that the qualified plans do not determine.
    pub fn restart_withheld(&self) -> Option<WriteRefusal> {
        let &(step, key) = self.restart_withheld.first()?;
        let detail = if key == "restart.write_time_slicing" {
            format!(
                "main step {} was solved as several slices before the write at step {step}; the \
                 timing counters of a sliced run are unobserved",
                self.restart_sliced.unwrap_or(0)
            )
        } else {
            format!(
                "the lateral-inflow volume at step {step} depends on the order of float32 \
                 operations, which the qualified plans do not determine"
            )
        };
        Some(WriteRefusal::new(key, detail))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const STEP_S: f32 = 15.0;

    fn dt_h() -> f64 {
        f64::from(STEP_S) / 3600.0
    }

    /// TN01: three flat hydrographs (200, 380 and 144 cfs) over 10 080 steps of 15 s. The
    /// native restart holds 2513.0580353736877 acre-feet, the double-precision sum of one
    /// float32 increment per step.
    #[test]
    fn tn01_lateral_volume_matches_the_native_restart() {
        let (volume, determinate) =
            lateral_step_volume(&[200.0, 380.0, 144.0], 724.0, &[724.0], STEP_S, dt_h());
        assert!(determinate);
        assert_eq!(f64::from(volume), 0.24931131303310394);
        let mut accumulated = 0.0f64;
        for _ in 0..10_080 {
            accumulated += f64::from(volume);
        }
        assert_eq!(accumulated, 2513.0580353736877);
    }

    /// Flows whose float32 operation orders disagree are refused, not guessed.
    #[test]
    fn order_dependent_lateral_volumes_are_indeterminate() {
        for flow in [0.5f32, 50.0, 100.1, 12.345] {
            let (_, determinate) =
                lateral_step_volume(&[flow], f64::from(flow), &[flow], STEP_S, dt_h());
            assert!(!determinate, "{flow} cfs");
        }
    }

    #[test]
    fn no_lateral_inflow_adds_no_volume() {
        assert_eq!(
            lateral_step_volume(&[], 0.0, &[0.0; 4], STEP_S, dt_h()),
            (0.0, true)
        );
    }

    fn write(
        refusal: Option<WriteRefusal>,
        steps: &[usize],
        timed_step: Option<usize>,
        end_step: Option<usize>,
    ) -> RestartWrite {
        RestartWrite {
            request: Some(WriteRequest {
                fixed_hours: timed_step.map(|s| s as f64 * 15.0 / 3600.0),
                at_end: end_step.is_some(),
            }),
            steps: steps.to_vec(),
            refusal,
            timed_step,
            end_step,
            layout: None,
            restart_start: false,
            midnight_2400: false,
        }
    }

    /// Only the admitted form names a write at midnight.
    #[test]
    fn the_midnight_name_needs_its_admission() {
        let midnight = "16AUG1998 00:00:00";
        assert_eq!(
            name_form(false)("P", "01", midnight).unwrap_err().key,
            "restart.write_time_name"
        );
        assert_eq!(
            name_form(true)("P", "01", midnight).unwrap(),
            "P.p01.15AUG1998 2400.rst"
        );
    }

    /// The omitted-output record drops what the writer wrote and keeps the rest.
    #[test]
    fn written_steps_map_to_the_requested_files() {
        let both = write(None, &[5040, 10080], Some(5040), Some(10080));
        assert_eq!(
            both.planned_outputs(),
            RestartWritten {
                at_time: true,
                at_end: true
            }
        );
        // Only the timed checkpoint survived (the end write was withheld at run time).
        assert_eq!(
            both.outputs_for(&[5040]),
            RestartWritten {
                at_time: true,
                at_end: false
            }
        );
        assert_eq!(both.outputs_for(&[]), RestartWritten::default());
        // A fixed time at the last step is one file for both requests.
        let same = write(None, &[10080], Some(10080), Some(10080));
        assert_eq!(
            same.outputs_for(&[10080]),
            RestartWritten {
                at_time: true,
                at_end: true
            }
        );
    }

    /// Modified Puls refuses any restart request, whether or not the writer could serve it.
    #[test]
    fn a_routed_plan_may_not_ask_for_a_restart_file() {
        assert!(refuse_routed(None).is_ok());
        let writable = write(None, &[10080], None, Some(10080));
        let unwritable = write(
            Some(WriteRefusal::new("restart.write_structures", "bridge")),
            &[],
            None,
            None,
        );
        for request in [&writable, &unwritable] {
            let refusal = refuse_routed(Some(request)).unwrap_err();
            assert_eq!(refusal.feature, "restart.write_modified_puls");
            assert!(!refusal.invalid);
        }
    }

    #[test]
    fn a_refused_plan_plans_no_files() {
        let refused = write(
            Some(WriteRefusal::new("restart.write_structures", "bridge")),
            &[],
            None,
            None,
        );
        assert_eq!(refused.planned_outputs(), RestartWritten::default());
    }

    #[test]
    fn clock_wraps_at_24_hours() {
        assert!((advance_clock(23.9, 0.2) - 0.1).abs() < 1e-12);
        assert_eq!(advance_clock(1.0, 0.5), 1.5);
    }
}
