//! Opt-in slab checkpoints for the Courant-stepped 2D diffusion wave: a byte-exact restart
//! harness. Everything here is off unless its environment variables are set, and a run a
//! checkpoint alters (a slab, or a state injected mid-run) is not qualified.
//!
//! A slab is a time span whose ends are multiples of the largest ladder step, so no adaptive
//! trajectory steps across them. A slab is the ordinary time loop's step
//! ([`Model::courant_step`]) started from a saved state, so a slab run gives the same bits as
//! the run it continues, and the state file it writes at its end is the one the full run dumps
//! at that hour.

use super::adaptive_run::{ClockStep, clock_step};
use super::{AreaRun, Model};
use crate::adaptive::NativeStepController;
use crate::bench_window::Progress;
use crate::checkpoint::{Reader, Writer};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

const MAGIC: u64 = u64::from_le_bytes(*b"FUPINT01");

fn var(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

fn number<T: std::str::FromStr>(name: &str) -> Result<Option<T>, String> {
    var(name)
        .map(|text| {
            text.trim()
                .parse()
                .map_err(|_| format!("{name}: invalid value {text:?}"))
        })
        .transpose()
}

/// Start from the saved state in this file instead of the initial condition.
pub const STATE_IN_ENV: &str = "FAST_UNSTEADY_STATE_IN";
/// Write the end state of the slab here and stop without result files.
pub const STATE_OUT_ENV: &str = "FAST_UNSTEADY_STATE_OUT";
/// Simulated hour the state of [`STATE_IN_ENV`] must be at (a check).
pub const SLAB_START_ENV: &str = "FAST_UNSTEADY_SLAB_START_HOURS";
/// Simulated hour the slab ends at; the window end when unset. Unlike
/// `FAST_UNSTEADY_STOP_AFTER_HOURS` it leaves the window, and so every step length, unchanged.
pub const SLAB_END_ENV: &str = "FAST_UNSTEADY_SLAB_END_HOURS";
/// Directory the full run writes its state into at [`DUMP_HOURS_ENV`].
pub const DUMP_DIR_ENV: &str = "FAST_UNSTEADY_STATE_DUMP_DIR";
/// Comma-separated simulated hours.
pub const DUMP_HOURS_ENV: &str = "FAST_UNSTEADY_STATE_DUMP_HOURS";
/// `hour=file` pairs, comma-separated: the full run replaces its state with the file's when it
/// reaches the hour (rebuilds a slab-wise trajectory with its ordinary result files).
pub const INJECT_ENV: &str = "FAST_UNSTEADY_STATE_INJECT";

#[derive(Debug, Clone)]
pub(crate) struct Slab {
    pub state_in: Option<PathBuf>,
    pub state_out: PathBuf,
    pub start_hours: Option<f64>,
    pub end_hours: Option<f64>,
}

/// The checkpoint hooks of one run.
#[derive(Debug, Clone, Default)]
pub(crate) struct Checkpoints {
    pub dump: Option<(PathBuf, Vec<f64>)>,
    pub inject: Vec<(f64, PathBuf)>,
    pub slab: Option<Slab>,
}

fn hours_list(name: &str, text: &str) -> Result<Vec<f64>, String> {
    text.split(',')
        .map(|item| {
            item.trim()
                .parse::<f64>()
                .ok()
                .filter(|h| h.is_finite() && *h >= 0.0)
                .ok_or_else(|| format!("{name}: invalid hour {item:?}"))
        })
        .collect()
}

impl Checkpoints {
    pub(crate) fn from_env() -> Result<Self, String> {
        let dump = match var(DUMP_DIR_ENV) {
            Some(directory) => {
                let hours = var(DUMP_HOURS_ENV)
                    .ok_or_else(|| format!("{DUMP_DIR_ENV} needs {DUMP_HOURS_ENV}"))?;
                Some((
                    PathBuf::from(directory),
                    hours_list(DUMP_HOURS_ENV, &hours)?,
                ))
            }
            None => None,
        };
        let inject = match var(INJECT_ENV) {
            Some(text) => text
                .split(',')
                .map(|pair| {
                    let (hour, file) = pair
                        .split_once('=')
                        .ok_or_else(|| format!("{INJECT_ENV}: expected hour=file, got {pair:?}"))?;
                    Ok((hours_list(INJECT_ENV, hour)?[0], PathBuf::from(file.trim())))
                })
                .collect::<Result<Vec<_>, String>>()?,
            None => Vec::new(),
        };
        let slab = var(STATE_OUT_ENV)
            .map(|out| {
                Ok::<_, String>(Slab {
                    state_in: var(STATE_IN_ENV).map(PathBuf::from),
                    state_out: PathBuf::from(out),
                    start_hours: number(SLAB_START_ENV)?,
                    end_hours: number(SLAB_END_ENV)?,
                })
            })
            .transpose()?;
        if slab.is_none()
            && [STATE_IN_ENV, SLAB_START_ENV, SLAB_END_ENV]
                .iter()
                .any(|n| var(n).is_some())
        {
            return Err(format!("a slab run needs {STATE_OUT_ENV}"));
        }
        Ok(Self { dump, inject, slab })
    }

    /// Whether any hook is set (a state dump included).
    #[cfg(any(feature = "faer", feature = "mkl-link"))]
    pub(crate) fn is_active(&self) -> bool {
        self.dump.is_some() || self.alters_results()
    }

    /// Whether a hook changes the trajectory or replaces the run. A state dump does neither.
    #[cfg(any(feature = "faer", feature = "mkl-link"))]
    pub(crate) fn alters_results(&self) -> bool {
        !self.inject.is_empty() || self.slab.is_some()
    }
}

/// The state a step hands the next one.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Snapshot {
    pub ticks: i64,
    hours_bits: u64,
    level: i64,
    low_steps: u64,
    /// Per area: stages of the physical cells, then everything else as saved bytes.
    areas: Vec<(Vec<f64>, Vec<u8>)>,
}

impl Snapshot {
    pub(crate) fn hours(&self) -> f64 {
        f64::from_bits(self.hours_bits)
    }

    pub(super) fn capture(
        runs: &[AreaRun<'_>],
        clock: &NativeStepController,
        ticks: i64,
        hours: f64,
    ) -> Result<Self, String> {
        let areas = runs
            .iter()
            .map(|run| {
                if run.bridges.is_some() || !run.same_mesh.is_empty() || run.restart.is_some() {
                    return Err(
                        "slab checkpoints do not carry bridge, connection or restart state"
                            .to_string(),
                    );
                }
                let mut rest = Writer::default();
                rest.f64s(&run.state.discharge);
                rest.f64(run.last_step_seconds);
                run.forcing.save(&mut rest);
                if let Some(loss) = &run.loss {
                    loss.save(&mut rest);
                }
                if let Some(rain) = &run.rain {
                    rain.state.save(&mut rest);
                    rest.f64s(&rain.total);
                }
                Ok((run.state.stage.clone(), rest.0))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let (level, low_steps) = clock.save_state();
        Ok(Self {
            ticks,
            hours_bits: hours.to_bits(),
            level: i64::from(level),
            low_steps: u64::from(low_steps),
            areas,
        })
    }

    pub(super) fn restore(
        &self,
        runs: &mut [AreaRun<'_>],
        clock: &mut NativeStepController,
    ) -> Result<(), String> {
        if self.areas.len() != runs.len() {
            return Err("state file area count differs".into());
        }
        for (run, (stage, rest)) in runs.iter_mut().zip(&self.areas) {
            if stage.len() != run.state.stage.len() {
                return Err("state file cell count differs".into());
            }
            run.state.stage.copy_from_slice(stage);
            let mut input = Reader::new(rest);
            input.f64s_into(&mut run.state.discharge)?;
            run.last_step_seconds = input.f64()?;
            run.forcing.load(&mut input)?;
            if let Some(loss) = &mut run.loss {
                loss.load(&mut input)?;
            }
            if let Some(rain) = &mut run.rain {
                rain.state.load(&mut input)?;
                input.f64s_into(&mut rain.total)?;
            }
            input.finish()?;
        }
        clock.restore_state(self.level as i32, self.low_steps as u32);
        Ok(())
    }

    pub(crate) fn encode(&self) -> Vec<u8> {
        let mut out = Writer::default();
        out.u64(MAGIC);
        out.i64(self.ticks);
        out.u64(self.hours_bits);
        out.i64(self.level);
        out.u64(self.low_steps);
        out.u64(self.areas.len() as u64);
        for (stage, rest) in &self.areas {
            out.u64(stage.len() as u64);
            out.f64s(stage);
            out.u64(rest.len() as u64);
            out.0.extend_from_slice(rest);
        }
        out.0
    }

    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, String> {
        let mut input = Reader::new(bytes);
        if input.u64()? != MAGIC {
            return Err("not a slab state file".into());
        }
        let ticks = input.i64()?;
        let hours_bits = input.u64()?;
        let level = input.i64()?;
        let low_steps = input.u64()?;
        let count = input.u64()?;
        let mut areas = Vec::new();
        for _ in 0..count {
            let cells = input.u64()? as usize;
            if cells > bytes.len() / 8 {
                return Err("corrupt state file".into());
            }
            let mut stage = vec![0.0; cells];
            input.f64s_into(&mut stage)?;
            let len = input.u64()? as usize;
            areas.push((stage, input.bytes(len)?.to_vec()));
        }
        input.finish()?;
        Ok(Self {
            ticks,
            hours_bits,
            level,
            low_steps,
            areas,
        })
    }

    pub(crate) fn read(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::decode(&bytes).map_err(|e| format!("{}: {e}", path.display()))
    }
}

/// Write through a temporary name, so a reader never sees a partial file.
pub(crate) fn publish(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut temporary = path.as_os_str().to_owned();
    temporary.push(".tmp");
    let temporary = PathBuf::from(temporary);
    fs::write(&temporary, bytes)
        .and_then(|()| fs::rename(&temporary, path))
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// The slab march: the Courant ladder and everything a march needs besides the area runs.
pub(super) struct March<'m, 'r, 'a> {
    pub model: &'m Model,
    pub runs: &'r mut Vec<AreaRun<'a>>,
    pub clock: &'r mut NativeStepController,
    pub courant_scale: f64,
    /// Ticks of the base output instants.
    pub base_ticks: &'r [i64],
    pub end_ticks: i64,
    pub span: i64,
}

/// Stages at the base output instants a march passed: (tick, stages of every area).
type Samples = Vec<(i64, Vec<f64>)>;

impl March<'_, '_, '_> {
    /// The ordinary step from `start` to tick `stop`.
    fn advance(
        &mut self,
        start: &Snapshot,
        stop: i64,
    ) -> Result<(Snapshot, Samples, usize), String> {
        start.restore(self.runs, self.clock)?;
        let mut ticks = start.ticks;
        let mut hours = start.hours();
        let mut face_courant: Vec<_> = self
            .runs
            .iter()
            .map(|run| {
                let faces = run.geometry.mesh.faces.len();
                (vec![0.0_f32; faces], vec![0.0_f32; faces])
            })
            .collect();
        let mut area_courant = vec![(0.0_f32, 0_i32); self.runs.len()];
        let mut samples = Samples::new();
        let mut steps = 0;
        let mut progress = Progress::start(self.span)?;
        while ticks < stop {
            let target = *self
                .base_ticks
                .iter()
                .find(|&&tick| tick > ticks)
                .ok_or("slab march ran past the window")?;
            let step: ClockStep =
                clock_step(self.clock, ticks, hours, target, self.end_ticks, self.span);
            if step.end > target || step.end > stop {
                return Err(format!(
                    "a Courant step crosses a slab or output boundary at tick {}",
                    target.min(stop)
                ));
            }
            self.model.courant_step(
                self.runs,
                self.clock,
                &step,
                hours,
                self.courant_scale,
                &mut face_courant,
                &mut area_courant,
                None,
            )?;
            ticks = step.end;
            hours = step.end_hours;
            steps += 1;
            progress.step(hours, step.seconds)?;
            // The window end is always a base instant.
            if self.base_ticks.contains(&ticks) {
                samples.push((
                    ticks,
                    self.runs
                        .iter()
                        .flat_map(|run| run.state.stage.iter().copied())
                        .collect(),
                ));
            }
        }
        progress.finish()?;
        for run in self.runs.iter_mut() {
            run.output.iterations.clear();
        }
        let state = Snapshot::capture(self.runs, self.clock, ticks, hours)?;
        Ok((state, samples, steps))
    }

    /// Tick of a slab boundary; it must be a multiple of the largest ladder step.
    fn boundary(&self, hours: f64) -> Result<i64, String> {
        let seconds = (hours * 3600.0).round() as i64;
        let tick = self
            .clock
            .ticks(seconds)
            .ok_or_else(|| format!("slab boundary {hours} h is off the Courant step grid"))?;
        if tick > self.end_ticks || tick % self.clock.largest_ticks() != 0 && tick != self.end_ticks
        {
            return Err(format!(
                "slab boundary {hours} h is not a multiple of the largest Courant step or is \
                 past the window"
            ));
        }
        Ok(tick)
    }

    /// One slab from a file to a file.
    pub(super) fn slab(&mut self, slab: &Slab, initial: Snapshot) -> Result<(), String> {
        let started = Instant::now();
        let start = match &slab.state_in {
            Some(path) => Snapshot::read(path)?,
            None => initial,
        };
        if let Some(hours) = slab.start_hours
            && self.boundary(hours)? != start.ticks
        {
            return Err(format!("the input state is not at hour {hours}"));
        }
        let stop = match slab.end_hours {
            Some(hours) => self.boundary(hours)?,
            None => self.end_ticks,
        };
        if stop <= start.ticks {
            return Err("the slab ends before it starts".into());
        }
        let (state, samples, steps) = self.advance(&start, stop)?;
        crate::bench_window::enter_write_phase();
        publish(&slab.state_out, &state.encode())?;
        let mut rows = slab.state_out.as_os_str().to_owned();
        rows.push(".rows");
        publish(Path::new(&rows), &encode_samples(&samples))?;
        // Stdout is the caller's: the command line prints its receipt there.
        eprintln!(
            "slab hours={:.6}..{:.6} steps={steps} seconds={:.3}",
            start.hours(),
            state.hours(),
            started.elapsed().as_secs_f64()
        );
        Ok(())
    }
}

pub(crate) fn encode_samples(samples: &[(i64, Vec<f64>)]) -> Vec<u8> {
    let mut out = Writer::default();
    out.u64(samples.len() as u64);
    for (tick, stage) in samples {
        out.i64(*tick);
        out.f64s(stage);
    }
    out.0
}
