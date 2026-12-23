//! Full VRAM-resident 2D diffusion-wave drivers for standalone single-area DW plans
//! (fixed step, and Courant stepping driven by the device maximum face Courant number).
//!
//! Experimental and unqualified: it runs only when the caller explicitly selects the
//! VRAM-resident backend (`--solver gpu-amg-vram` with the `solver.gpu_dw_vram` opt-in; see
//! `route::UNQUALIFIED_GPU_DW_VRAM`). The hybrid `gpu-amg` path never selects it, and
//! `FAST_UNSTEADY_GPU_DW_VRAM=0` (or `false`/`off`) disables it even then.

use super::adaptive_run::{
    AdaptiveSchedule, FixedSource, HYDROGRAPH_SNAP_SECONDS, check_region_rows, clock_step,
    fixed_source, instants_in_step, push_adaptive_row, push_profile_row, short_step_check,
    writes_start_row,
};
use super::regions::{CalibrationRegions, RegionRun};
use super::{AreaOutput, CourantOutput, Model, Output, StepCourant, VolumeTally};
use crate::adaptive::NativeStepController;
use crate::assumed_rules::AssumedRules;
use crate::bench_window::Progress;
use crate::boundary::{BoundaryKind, BoundaryLine};
use crate::cell_beds::CellBeds;
use crate::dw::{Step, dw_iteration_record};
use crate::forcing::{
    FaceForcing, FlowFace, distribute_flow, limited_withdrawal, other_face_inflow, sampled_flow,
    sampled_stage,
};
use crate::geometry::FlowArea;
use crate::infiltration::{CurveNumberArrays, InfiltrationLoss, LossState};
use crate::mesh::Mesh;
use crate::precipitation::{GriddedRain, RainState};
use crate::restart_output::{CheckpointClock, DayClock};
use crate::same_mesh_breach::BreachState;
use crate::same_mesh_link::SameMeshLink;
use crate::start_row::{FlowRow, StartFlows, StartRow};
use fast_unsteady_bundle::restart::DwRestart;
use fast_unsteady_bundle::ruleset::RuleSet;
use fast_unsteady_gpu_dw_cuda::{
    CudaDwFluxBc, CudaDwNormalDepthBc, CudaDwStageBc, CudaDwStepOutput, DryStepMode,
    DwVramCurveNumber, DwVramMeshInput, DwVramStepInput, GpuAmgOptions, GpuVramDwSession,
    VelocityEnvelopeMode, options as gpu_amg_options, record_velocity_envelope_mode,
    vram_dw_available, vram_dw_env_enabled, vram_dw_stats,
};
use fast_unsteady_results::time::axis;
use fast_unsteady_results::twod::{AreaComputation, AreaIteration, Extremum, MeshLinkSample};
use std::sync::Arc;

/// Gridded interpolation runs on the host. Keep the ordered source sum there
/// too unless explicitly requested. A host override wins over a device opt-in.
fn gridded_device_requested(vram: Option<&str>, host: Option<&str>) -> bool {
    vram == Some("1") && host != Some("1")
}

/// Share CPU rain workers across storms without oversubscribing each session.
fn rain_workers() -> Option<&'static rayon::ThreadPool> {
    static POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let count = std::env::var(fast_unsteady_h5::IO_THREADS_ENV)
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|n| *n > 0)
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from));
        if count < 2 {
            return None;
        }
        rayon::ThreadPoolBuilder::new()
            .num_threads(count)
            .build()
            .ok()
    })
    .as_ref()
}

/// Uniform rainfall evaluated on the device: the host keeps the step's scalar rate and the
/// running gross depth, and reads the loss state back for base output rows.
struct DeviceRain {
    state: RainState,
    /// Gross rain depth so far, ft, the same in every cell.
    total_depth: f64,
}

impl DeviceRain {
    /// The gross rain rate (ft/s) of the step, as the host source path evaluates it per cell.
    fn rate(
        &mut self,
        rain: &GriddedRain,
        begin_hours: f64,
        end_hours: f64,
        step_seconds: f64,
    ) -> Result<f64, String> {
        let rate = rain.uniform_step_rate(&mut self.state, begin_hours, end_hours, step_seconds)?;
        if !rate.is_finite() || rate < 0.0 {
            return Err("rainfall requires finite nonnegative rates in ft/s".into());
        }
        Ok(rate)
    }

    /// Bring the host's gross rain depths and curve-number state up to the device's last
    /// accepted step, for a base output row.
    fn sync(
        &self,
        session: &mut VramSession,
        loss: Option<&mut LossState<'_>>,
        rain_total_depth: &mut [f64],
        area_name: &str,
    ) -> Result<(), String> {
        rain_total_depth.fill(self.total_depth);
        Self::sync_loss(session, loss, rain_total_depth.len(), area_name)
    }

    fn sync_loss(
        session: &mut VramSession,
        loss: Option<&mut LossState<'_>>,
        n: usize,
        area_name: &str,
    ) -> Result<(), String> {
        let Some(loss) = loss else {
            return Ok(());
        };
        let [
            mut rainfall,
            mut infiltrated,
            mut excess,
            mut dry_seconds,
            mut excess_total,
        ] = std::array::from_fn(|_| vec![0.0; n]);
        session
            .read_cn_state(
                &mut rainfall,
                &mut infiltrated,
                &mut excess,
                &mut dry_seconds,
                &mut excess_total,
            )
            .map_err(|e| format!("{area_name:?} infiltration readback: {e}"))?;
        loss.set_accepted_curve_number(
            &rainfall,
            &infiltrated,
            &excess,
            &dry_seconds,
            &excess_total,
        )
    }
}

/// Calibration-region accounting of a resident run: the perimeter values come off the device
/// every step and the volume-evaluation stage at each write; the tally is the host's.
struct VramRegions<'a> {
    run: RegionRun<'a>,
    flows: Vec<f64>,
    volume_stage: Vec<f64>,
}

impl<'a> VramRegions<'a> {
    /// Start at the session's current stage (after any warm-up), as the host tally does.
    fn start(
        calibration: &'a CalibrationRegions,
        session: &mut VramSession,
        cells: usize,
    ) -> Result<Self, String> {
        let run = RegionRun::detached(calibration);
        let faces = run.perimeter_faces();
        session
            .set_region_faces(&faces)
            .map_err(|e| format!("calibration-region setup: {e}"))?;
        Ok(Self {
            run,
            flows: vec![0.0; faces.len()],
            volume_stage: vec![0.0; cells],
        })
    }

    /// Book the last accepted device step of `hours`.
    fn step(&mut self, session: &mut VramSession, hours: f64) -> Result<(), String> {
        session
            .read_region_flows(&mut self.flows)
            .map_err(|e| format!("calibration-region flows: {e}"))?;
        self.run.book_perimeter(hours, &self.flows);
        Ok(())
    }

    /// Write one row of block `slot`; `stage` must be the device's current accepted stage.
    fn write(
        &mut self,
        session: &mut VramSession,
        slot: usize,
        hours: f64,
        area: &FlowArea,
        stage: &[f64],
    ) -> Result<(), String> {
        session
            .read_volume_stage(&mut self.volume_stage)
            .map_err(|e| format!("calibration-region storage readback: {e}"))?;
        self.run
            .write_area(slot, hours, area, stage, &self.volume_stage);
        Ok(())
    }
}

/// 2D Hilbert curve index on a `2^order_bits x 2^order_bits` grid.
fn hilbert_xy2d(order_bits: u32, mut x: u32, mut y: u32) -> u64 {
    let mut d = 0u64;
    let mask = (1u32 << order_bits) - 1;
    let mut s = 1u32 << (order_bits - 1);
    while s > 0 {
        let rx = u32::from((x & s) != 0);
        let ry = u32::from((y & s) != 0);
        d += u64::from(s) * u64::from(s) * u64::from((3 * rx) ^ ry);
        if ry == 0 {
            if rx == 1 {
                x = mask - x;
                y = mask - y;
            }
            std::mem::swap(&mut x, &mut y);
        }
        s >>= 1;
    }
    d
}

/// Whether `FAST_UNSTEADY_GPU_HILBERT` enables startup 2D Hilbert reordering (opt-in; default off).
fn hilbert_env_enabled() -> bool {
    match std::env::var("FAST_UNSTEADY_GPU_HILBERT") {
        Ok(v) => {
            let s = v.trim();
            !(s.is_empty()
                || s == "0"
                || s.eq_ignore_ascii_case("false")
                || s.eq_ignore_ascii_case("off")
                || s.eq_ignore_ascii_case("no"))
        }
        Err(_) => false,
    }
}

/// Bijective cell and face permutation mapping native mesh IDs into 2D Hilbert spatial order
/// for GPU cache locality and `int16` delta-column CSR compression.
struct HilbertOrder {
    /// `cell_perm[orig_cell] = dev_cell` (length `n`).
    cell_perm: Vec<usize>,
    /// `cell_inv[dev_cell] = orig_cell` (length `n`).
    cell_inv: Vec<usize>,
    /// `face_perm[orig_face] = dev_face` (length `nf`).
    face_perm: Vec<usize>,
    /// `face_inv[dev_face] = orig_face` (length `nf`).
    face_inv: Vec<usize>,
}

impl HilbertOrder {
    fn from_mesh(mesh: &crate::mesh::Mesh) -> Self {
        let n = mesh.physical_cell_count;
        let nf = mesh.faces.len();
        let mut xmin = f64::INFINITY;
        let mut xmax = f64::NEG_INFINITY;
        let mut ymin = f64::INFINITY;
        let mut ymax = f64::NEG_INFINITY;
        for cell in &mesh.cells[..n] {
            let [x, y] = cell.center;
            if x.is_finite() && y.is_finite() {
                xmin = xmin.min(x);
                xmax = xmax.max(x);
                ymin = ymin.min(y);
                ymax = ymax.max(y);
            }
        }
        let span = (xmax - xmin).max(ymax - ymin);
        let scale = if span.is_finite() && span > 0.0 {
            65535.0 / span
        } else {
            0.0
        };
        let mut cell_keys: Vec<(u64, usize)> = (0..n)
            .map(|c| {
                let [x, y] = mesh.cells[c].center;
                let ix = if scale > 0.0 && x.is_finite() {
                    ((x - xmin) * scale).clamp(0.0, 65535.0) as u32
                } else {
                    0
                };
                let iy = if scale > 0.0 && y.is_finite() {
                    ((y - ymin) * scale).clamp(0.0, 65535.0) as u32
                } else {
                    0
                };
                (hilbert_xy2d(16, ix, iy), c)
            })
            .collect();
        cell_keys.sort_unstable();
        let mut cell_inv = Vec::with_capacity(n);
        let mut cell_perm = vec![0usize; n];
        for (dev_c, &(_, orig_c)) in cell_keys.iter().enumerate() {
            cell_inv.push(orig_c);
            cell_perm[orig_c] = dev_c;
        }

        let mut face_keys: Vec<(usize, usize, usize)> = (0..nf)
            .map(|f| {
                let [a, b] = mesh.faces[f].cells;
                let ka = if a < n { cell_perm[a] } else { usize::MAX };
                let kb = if b < n { cell_perm[b] } else { usize::MAX };
                (ka.min(kb), ka.max(kb), f)
            })
            .collect();
        face_keys.sort_unstable();
        let mut face_inv = Vec::with_capacity(nf);
        let mut face_perm = vec![0usize; nf];
        for (dev_f, &(_, _, orig_f)) in face_keys.iter().enumerate() {
            face_inv.push(orig_f);
            face_perm[orig_f] = dev_f;
        }

        Self {
            cell_perm,
            cell_inv,
            face_perm,
            face_inv,
        }
    }
}

/// Transparent wrapper over [`GpuVramDwSession`] applying an optional 2D Hilbert permutation
/// on startup and boundary I/O so device indices are spatially coalesced while host numbering
/// remains unchanged.
pub(crate) struct VramSession {
    inner: GpuVramDwSession,
    hilbert: Option<Arc<HilbertOrder>>,
    stage_bc_buf: Vec<CudaDwStageBc>,
    flux_bc_buf: Vec<CudaDwFluxBc>,
    nd_bc_buf: Vec<CudaDwNormalDepthBc>,
    source_buf: Vec<f64>,
    cell_tmp: Vec<f64>,
    face_tmp: Vec<f64>,
    /// Physical (device) cell count.
    cells: usize,
    /// Face count.
    faces: usize,
    /// Whether the per-step device water-surface envelope is running.
    envelope: bool,
    /// Whether the per-step device face-velocity envelope is running.
    velocity_envelope: bool,
}

impl VramSession {
    fn step(&mut self, input: &DwVramStepInput<'_>) -> Result<CudaDwStepOutput, String> {
        let mut out = if let Some(h) = &self.hilbert {
            self.stage_bc_buf.clear();
            self.stage_bc_buf
                .extend(input.stage_faces.iter().map(|bc| CudaDwStageBc {
                    face: h.face_perm[bc.face as usize] as i32,
                    ..*bc
                }));
            self.flux_bc_buf.clear();
            self.flux_bc_buf
                .extend(input.flux_faces.iter().map(|bc| CudaDwFluxBc {
                    face: h.face_perm[bc.face as usize] as i32,
                    ..*bc
                }));
            self.nd_bc_buf.clear();
            self.nd_bc_buf.extend(
                input
                    .normal_depth_faces
                    .iter()
                    .map(|bc| CudaDwNormalDepthBc {
                        face: h.face_perm[bc.face as usize] as i32,
                        ..*bc
                    }),
            );
            let src_slice = if let Some(src) = input.source_rates {
                self.source_buf.resize(src.len(), 0.0);
                for (dev_c, &orig_c) in h.cell_inv.iter().enumerate() {
                    self.source_buf[dev_c] = src[orig_c];
                }
                Some(self.source_buf.as_slice())
            } else {
                None
            };
            let mapped = DwVramStepInput {
                dt: input.dt,
                theta: input.theta,
                stage_tolerance: input.stage_tolerance,
                volume_tolerance: input.volume_tolerance,
                max_iterations: input.max_iterations,
                stage_faces: &self.stage_bc_buf,
                flux_faces: &self.flux_bc_buf,
                normal_depth_faces: &self.nd_bc_buf,
                source_rates: src_slice,
                uniform_rain_rate: input.uniform_rain_rate,
            };
            self.inner.step(&mapped).map_err(|e| e.to_string())?
        } else {
            self.inner.step(input).map_err(|e| e.to_string())?
        };
        if let Some(h) = &self.hilbert {
            if out.max_res_cell >= 0 {
                out.max_res_cell = h.cell_inv[out.max_res_cell as usize] as i32;
            }
            if out.max_corr_cell >= 0 {
                out.max_corr_cell = h.cell_inv[out.max_corr_cell as usize] as i32;
            }
            if out.max_courant_face >= 0 {
                out.max_courant_face = h.face_inv[out.max_courant_face as usize] as i32;
            }
        }
        Ok(out)
    }

    fn read_state(
        &mut self,
        out_stage: Option<&mut [f64]>,
        out_discharge: Option<&mut [f64]>,
    ) -> Result<(), String> {
        let Some(h) = &self.hilbert else {
            return self
                .inner
                .read_state(out_stage, out_discharge)
                .map_err(|e| e.to_string());
        };
        if out_stage.is_some() {
            self.cell_tmp.resize(h.cell_inv.len(), 0.0);
        }
        if out_discharge.is_some() {
            self.face_tmp.resize(h.face_inv.len(), 0.0);
        }
        self.inner
            .read_state(
                out_stage.as_ref().map(|_| self.cell_tmp.as_mut_slice()),
                out_discharge.as_ref().map(|_| self.face_tmp.as_mut_slice()),
            )
            .map_err(|e| e.to_string())?;
        if let Some(stage) = out_stage {
            for (dev_c, &orig_c) in h.cell_inv.iter().enumerate() {
                stage[orig_c] = self.cell_tmp[dev_c];
            }
        }
        if let Some(discharge) = out_discharge {
            for (dev_f, &orig_f) in h.face_inv.iter().enumerate() {
                discharge[orig_f] = self.face_tmp[dev_f];
            }
        }
        Ok(())
    }

    fn read_prev_stage(&mut self, out_stage: &mut [f64]) -> Result<(), String> {
        let Some(h) = &self.hilbert else {
            return self
                .inner
                .read_prev_stage(out_stage)
                .map_err(|e| e.to_string());
        };
        self.cell_tmp.resize(h.cell_inv.len(), 0.0);
        self.inner
            .read_prev_stage(&mut self.cell_tmp)
            .map_err(|e| e.to_string())?;
        for (dev_c, &orig_c) in h.cell_inv.iter().enumerate() {
            out_stage[orig_c] = self.cell_tmp[dev_c];
        }
        Ok(())
    }

    fn read_cn_state(
        &mut self,
        rainfall: &mut [f64],
        infiltrated: &mut [f64],
        excess: &mut [f64],
        dry_seconds: &mut [f64],
        excess_total: &mut [f64],
    ) -> Result<(), String> {
        let Some(h) = &self.hilbert else {
            return self
                .inner
                .read_cn_state(rainfall, infiltrated, excess, dry_seconds, excess_total)
                .map_err(|e| e.to_string());
        };
        let n = h.cell_inv.len();
        let [mut r, mut inf, mut ex, mut dry, mut ext] = std::array::from_fn(|_| vec![0.0; n]);
        self.inner
            .read_cn_state(&mut r, &mut inf, &mut ex, &mut dry, &mut ext)
            .map_err(|e| e.to_string())?;
        for (dev_c, &orig_c) in h.cell_inv.iter().enumerate() {
            rainfall[orig_c] = r[dev_c];
            infiltrated[orig_c] = inf[dev_c];
            excess[orig_c] = ex[dev_c];
            dry_seconds[orig_c] = dry[dev_c];
            excess_total[orig_c] = ext[dev_c];
        }
        Ok(())
    }

    fn set_region_faces(&mut self, faces: &[i32]) -> Result<(), String> {
        if let Some(h) = &self.hilbert {
            let mapped: Vec<i32> = faces
                .iter()
                .map(|&f| h.face_perm[f as usize] as i32)
                .collect();
            self.inner
                .set_region_faces(&mapped)
                .map_err(|e| e.to_string())
        } else {
            self.inner
                .set_region_faces(faces)
                .map_err(|e| e.to_string())
        }
    }

    fn read_region_flows(&mut self, out: &mut [f64]) -> Result<(), String> {
        self.inner.read_region_flows(out).map_err(|e| e.to_string())
    }

    /// Whether the plugin carries the iteration cap and the connection watch.
    fn has_connections(&self) -> bool {
        self.inner.has_connections()
    }

    fn set_iteration_cap(&mut self, on: bool) -> Result<(), String> {
        self.inner.set_iteration_cap(on).map_err(|e| e.to_string())
    }

    /// Register the cells and faces (host numbering) the device gathers after every step.
    /// Values come back in registration order, so only the indices are permuted.
    fn set_watch(&mut self, cells: &[usize], faces: &[usize]) -> Result<(), String> {
        let h = self.hilbert.as_ref();
        let cells: Vec<i32> = cells
            .iter()
            .map(|&c| h.map_or(c, |h| h.cell_perm[c]) as i32)
            .collect();
        let faces: Vec<i32> = faces
            .iter()
            .map(|&f| h.map_or(f, |h| h.face_perm[f]) as i32)
            .collect();
        self.inner
            .set_watch(&cells, &faces)
            .map_err(|e| e.to_string())
    }

    fn read_watch(
        &mut self,
        stage: &mut [f64],
        start_stage: &mut [f64],
        discharge: &mut [f64],
    ) -> Result<(), String> {
        self.inner
            .read_watch(stage, start_stage, discharge)
            .map_err(|e| e.to_string())
    }

    fn read_volume_stage(&mut self, out_stage: &mut [f64]) -> Result<(), String> {
        let Some(h) = &self.hilbert else {
            return self
                .inner
                .read_volume_stage(out_stage)
                .map_err(|e| e.to_string());
        };
        self.cell_tmp.resize(h.cell_inv.len(), 0.0);
        self.inner
            .read_volume_stage(&mut self.cell_tmp)
            .map_err(|e| e.to_string())?;
        for (dev_c, &orig_c) in h.cell_inv.iter().enumerate() {
            out_stage[orig_c] = self.cell_tmp[dev_c];
        }
        Ok(())
    }

    /// Start the per-step device water-surface envelope from the current stage at elapsed
    /// `seconds` (the time-zero summary snapshot), when the run writes a summary. The host
    /// samples the summary only where it reads the state back; the device envelope folds in
    /// every accepted step, as the host drivers' per-step summary does. A plugin without the
    /// envelope exports keeps the readback-sampled envelope.
    fn start_envelope(&mut self, summary: bool, seconds: f64) -> Result<(), String> {
        self.envelope = false;
        self.velocity_envelope = false;
        if !summary {
            return Ok(());
        }
        if self.inner.has_envelope() {
            self.inner
                .envelope_start(summary_days(seconds))
                .map_err(|e| e.to_string())?;
            self.envelope = true;
        } else {
            eprintln!(
                "[gpu-amg-vram] the loaded CUDA plugin has no water-surface envelope export: \
                 summary maxima and minima are sampled only at output readbacks"
            );
        }
        if self.inner.has_velocity_envelope() {
            self.inner
                .velocity_envelope_start(summary_days(seconds))
                .map_err(|e| e.to_string())?;
            self.velocity_envelope = true;
            record_velocity_envelope_mode(VelocityEnvelopeMode::Device);
        } else {
            eprintln!(
                "[gpu-amg-vram] the loaded CUDA plugin has no face-velocity envelope export: \
                 summary face-velocity maxima and minima are sampled only at output readbacks"
            );
            record_velocity_envelope_mode(VelocityEnvelopeMode::Readback);
        }
        Ok(())
    }

    /// Fold the step just accepted (ending at elapsed `seconds`) into the device envelopes:
    /// its stage, and its face velocities (`solved`: the step's iteration record names a
    /// correction cell, the condition for a Minimum Face Velocity record). No readback; a
    /// no-op for an envelope that is off.
    fn update_envelope(&mut self, seconds: f64, solved: bool) -> Result<(), String> {
        if self.envelope {
            self.inner
                .envelope_update(summary_days(seconds))
                .map_err(|e| e.to_string())?;
        }
        if self.velocity_envelope {
            self.inner
                .velocity_envelope_update(summary_days(seconds), solved)
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Read the device face-velocity envelope back in host face order: maxima and minima
    /// (binary32 widened) with their days. `None` when that envelope is off.
    fn read_velocity_envelope(&mut self) -> Result<Option<VelocityEnvelope>, String> {
        if !self.velocity_envelope {
            return Ok(None);
        }
        let nf = self.faces;
        let mut maximum = vec![0.0_f32; nf];
        let mut maximum_days = vec![0.0_f32; nf];
        let mut minimum = vec![0.0_f32; nf];
        let mut minimum_days = vec![0.0_f32; nf];
        let mut started = vec![0_u8; nf];
        self.inner
            .read_velocity_envelope(
                &mut maximum,
                &mut maximum_days,
                &mut minimum,
                &mut minimum_days,
                &mut started,
            )
            .map_err(|e| e.to_string())?;
        let face_of = |dev_f: usize| self.hilbert.as_ref().map_or(dev_f, |h| h.face_inv[dev_f]);
        let mut envelope = VelocityEnvelope {
            maximum: vec![Extremum::default(); nf],
            minimum: vec![Extremum::default(); nf],
        };
        for dev_f in 0..nf {
            let face = face_of(dev_f);
            envelope.maximum[face] = Extremum {
                value: f64::from(maximum[dev_f]),
                days: maximum_days[dev_f],
            };
            envelope.minimum[face] = Extremum {
                value: f64::from(minimum[dev_f]),
                days: minimum_days[dev_f],
            };
        }
        Ok(Some(envelope))
    }

    /// Read the device envelopes back and merge them into the summary's water-surface and
    /// face-velocity extremes.
    fn merge_envelope(&mut self, output: &mut AreaOutput) -> Result<(), String> {
        if let Some(velocity) = self.read_velocity_envelope()?
            && let Some(summary) = output.summary.as_mut()
        {
            merge_velocity_envelope(
                &mut summary.maximum_velocity,
                &mut summary.minimum_velocity,
                &velocity,
            );
        }
        let Some(summary) = output.summary.as_mut().filter(|_| self.envelope) else {
            return Ok(());
        };
        let n = self.cells;
        let mut maximum = vec![0.0; n];
        let mut maximum_days = vec![0.0_f32; n];
        let mut minimum = vec![0.0; n];
        let mut minimum_days = vec![0.0_f32; n];
        self.inner
            .read_envelope(
                &mut maximum,
                &mut maximum_days,
                &mut minimum,
                &mut minimum_days,
            )
            .map_err(|e| e.to_string())?;
        if let Some(h) = &self.hilbert {
            for values in [&mut maximum, &mut minimum] {
                let device = values.clone();
                for (dev_c, &orig_c) in h.cell_inv.iter().enumerate() {
                    values[orig_c] = device[dev_c];
                }
            }
            for days in [&mut maximum_days, &mut minimum_days] {
                let device = days.clone();
                for (dev_c, &orig_c) in h.cell_inv.iter().enumerate() {
                    days[orig_c] = device[dev_c];
                }
            }
        }
        merge_stage_envelope(
            &mut summary.maximum_stage,
            &mut summary.minimum_stage,
            &maximum,
            &maximum_days,
            &minimum,
            &minimum_days,
        );
        Ok(())
    }
}

/// Elapsed days in binary32, as the summary records them.
fn summary_days(seconds: f64) -> f32 {
    ((seconds / 3600.0) as f32) / 24.0
}

/// Merge a per-step water-surface envelope (`maximum`/`minimum` with the day each was first
/// reached, one entry per physical cell) into the summary extremes sampled at readbacks. The
/// envelope covers every accepted step, the summary the time-zero state and a subset of those
/// steps, so their union is the per-step summary: the larger maximum (smaller minimum) wins and a
/// tie keeps the earlier day. An envelope minimum of `f64::MAX` was never reached by a step.
fn merge_stage_envelope(
    maximum_stage: &mut [Extremum],
    minimum_stage: &mut [Extremum],
    maximum: &[f64],
    maximum_days: &[f32],
    minimum: &[f64],
    minimum_days: &[f32],
) {
    for (cell, host) in maximum_stage.iter_mut().enumerate().take(maximum.len()) {
        let (value, days) = (maximum[cell], maximum_days[cell]);
        if value > host.value || (value == host.value && days < host.days) {
            *host = Extremum { value, days };
        }
    }
    for (cell, host) in minimum_stage.iter_mut().enumerate().take(minimum.len()) {
        let (value, days) = (minimum[cell], minimum_days[cell]);
        if value < f64::MAX && (value < host.value || (value == host.value && days < host.days)) {
            *host = Extremum { value, days };
        }
    }
}

/// A per-step face-velocity envelope in host face order.
struct VelocityEnvelope {
    maximum: Vec<Extremum>,
    minimum: Vec<Extremum>,
}

/// The untouched Minimum Face Velocity record (binary32 `3.4e38`, as the summary fills it).
fn untouched_minimum_velocity() -> f64 {
    f64::from(3.4e38_f32)
}

/// Fold one non-initial step's output velocity of a face into its summary records, as the
/// host drivers do every step: the first nonzero velocity only starts the Maximum Face
/// Velocity record, a later one of larger magnitude replaces it; a step whose iteration
/// record names a correction cell (`solved`) records a smaller-magnitude Minimum.
fn fold_face_velocity(
    value: f64,
    days: f32,
    solved: bool,
    started: &mut bool,
    maximum: &mut Extremum,
    minimum: &mut Extremum,
) {
    if value != 0.0 {
        if *started {
            if value.abs() > maximum.value.abs() {
                *maximum = Extremum { value, days };
            }
        } else {
            *started = true;
        }
    }
    if solved && value.abs() < minimum.value.abs() {
        *minimum = Extremum { value, days };
    }
}

/// Merge a per-step face-velocity envelope into the summary face-velocity records sampled at
/// readbacks. The envelope folds every accepted step and the sampled records a subset of them,
/// so their union is the per-step summary: the larger-magnitude maximum (smaller-magnitude
/// minimum) wins and a tie keeps the earlier day. An envelope maximum of zero was never
/// recorded; an envelope minimum still at the fill value was never reached.
fn merge_velocity_envelope(
    maximum_velocity: &mut [Extremum],
    minimum_velocity: &mut [Extremum],
    envelope: &VelocityEnvelope,
) {
    for (host, device) in maximum_velocity.iter_mut().zip(&envelope.maximum) {
        let (d, h) = (device.value.abs(), host.value.abs());
        if device.value != 0.0 && (d > h || (d == h && device.days < host.days)) {
            *host = *device;
        }
    }
    let untouched = untouched_minimum_velocity();
    for (host, device) in minimum_velocity.iter_mut().zip(&envelope.minimum) {
        let (d, h) = (device.value.abs(), host.value.abs());
        if d < untouched && (d < h || (d == h && device.days < host.days)) {
            *host = *device;
        }
    }
}

/// The opt-in per-step face-velocity check (`FAST_UNSTEADY_GPU_VRAM_ENVELOPE_CHECK=1`): it
/// reads the device state back after every accepted step into its own buffers, rebuilds that
/// step's host forcing on its own forcing, and folds the host output velocities per step, as
/// the host drivers' summary does. At the end it grades the readback-sampled summary records
/// (before the device envelope merge) and the merged records against that per-step result.
/// Diagnostic only: the run's own state, forcing and records are untouched, so the stepping
/// is the same as without it.
struct VelocityEnvelopeCheck<'a> {
    forcing: FaceForcing<'a>,
    state: Step,
    prev_stage: Vec<f64>,
    started: Vec<bool>,
    maximum: Vec<Extremum>,
    minimum: Vec<Extremum>,
    steps: u64,
}

/// Whether `FAST_UNSTEADY_GPU_VRAM_ENVELOPE_CHECK` asks for the per-step face-velocity check.
fn velocity_envelope_check_enabled() -> bool {
    std::env::var("FAST_UNSTEADY_GPU_VRAM_ENVELOPE_CHECK")
        .is_ok_and(|value| matches!(value.trim(), "1" | "true" | "on"))
}

impl<'a> VelocityEnvelopeCheck<'a> {
    /// Start the check from the time-zero state, when it is asked for and the run writes a
    /// summary.
    fn start(
        area: &'a FlowArea,
        bc: &'a [BoundaryLine],
        state: &Step,
        theta: f64,
        summary: bool,
    ) -> Result<Option<Self>, String> {
        if !summary || !velocity_envelope_check_enabled() {
            return Ok(None);
        }
        let mut forcing = FaceForcing::new(area, bc)?.with_theta(theta);
        forcing.update(&state.stage, 0.0, 1.0)?;
        let faces = area.mesh.faces.len();
        eprintln!(
            "[gpu-amg-vram] face-velocity envelope check: host per-step readback of {faces} faces"
        );
        Ok(Some(Self {
            forcing,
            state: Step {
                stage: state.stage.clone(),
                discharge: state.discharge.clone(),
                iterations: 0,
                maximum_volume_residual: 0.0,
            },
            prev_stage: vec![0.0; area.mesh.physical_cell_count],
            started: vec![false; faces],
            maximum: vec![Extremum::default(); faces],
            minimum: vec![
                Extremum {
                    value: untouched_minimum_velocity(),
                    days: 0.0,
                };
                faces
            ],
            steps: 0,
        }))
    }

    /// Fold the step just accepted (ending at elapsed `seconds`) from a device readback.
    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        session: &mut VramSession,
        line_stages_before: &[Option<f32>],
        face_stages_before: &[f32],
        seconds: f64,
        step_seconds: f64,
        implicit_seconds: f64,
        prev_discharge_for_withdrawal: Option<&[f64]>,
        solved: bool,
        area_name: &str,
    ) -> Result<(), String> {
        session
            .read_state(Some(&mut self.state.stage), Some(&mut self.state.discharge))
            .map_err(|e| format!("{area_name:?} envelope-check readback at t={seconds} s: {e}"))?;
        replay_last_step_forcing(
            session,
            &mut self.forcing,
            &mut self.prev_stage,
            line_stages_before,
            face_stages_before,
            seconds,
            step_seconds,
            implicit_seconds,
            prev_discharge_for_withdrawal,
            area_name,
        )?;
        let days = summary_days(seconds);
        for face in 0..self.started.len() {
            let velocity = self.forcing.output_velocity(
                face,
                self.state.discharge[face],
                &self.state.stage,
                false,
            );
            fold_face_velocity(
                f64::from(velocity),
                days,
                solved,
                &mut self.started[face],
                &mut self.maximum[face],
                &mut self.minimum[face],
            );
        }
        self.steps += 1;
        Ok(())
    }

    /// Grade summary face-velocity records against the host per-step result: the faces whose
    /// record differs in value or day, and the largest value difference.
    fn grade(&self, maximum: &[Extremum], minimum: &[Extremum]) -> String {
        let grade = |reference: &[Extremum], record: &[Extremum]| {
            let mut differ = 0_usize;
            let mut largest = 0.0_f64;
            for (expected, got) in reference.iter().zip(record) {
                if expected.value != got.value || expected.days != got.days {
                    differ += 1;
                }
                let gap = (expected.value - got.value).abs();
                if gap.is_finite() && gap > largest {
                    largest = gap;
                }
            }
            format!("{differ} faces differ, max |diff| {largest:.6e} ft/s")
        };
        format!(
            "maximum: {}; minimum: {}",
            grade(&self.maximum, maximum),
            grade(&self.minimum, minimum)
        )
    }
}

/// Merge the device envelopes into the summary, grading the face-velocity records before and
/// after the merge when the per-step check runs.
fn merge_envelopes_checked(
    session: &mut VramSession,
    check: Option<&VelocityEnvelopeCheck<'_>>,
    output: &mut AreaOutput,
) -> Result<(), String> {
    let before = match (check, output.summary.as_ref()) {
        (Some(check), Some(summary)) => {
            Some(check.grade(&summary.maximum_velocity, &summary.minimum_velocity))
        }
        _ => None,
    };
    session.merge_envelope(output)?;
    if let (Some(check), Some(before), Some(summary)) = (check, before, output.summary.as_ref()) {
        let after = check.grade(&summary.maximum_velocity, &summary.minimum_velocity);
        eprintln!(
            "[gpu-amg-vram] face-velocity envelope check over {} steps ({} faces, mode {}): \
             readback-sampled vs host per-step: {before}",
            check.steps,
            check.started.len(),
            vram_dw_stats().face_velocity_envelope,
        );
        eprintln!(
            "[gpu-amg-vram] face-velocity envelope check: merged summary vs host per-step: {after}"
        );
    }
    Ok(())
}

/// The same-mesh connections of a resident run, in the form the resident driver admits: every
/// connection without an outlet (no gate, culvert or weir equation), so its overflow crosses the
/// connection's own faces through their crest tables and the device solves it with the rest of
/// the mesh. The connection cells and faces are watched on the device: every step gathers their
/// accepted and step-start stages and face discharges (a few hundred bytes), and the host keeps
/// those entries of full-size state vectors, so the host connection code (the crest-read check
/// and the connection rows) runs unchanged on them. Every other entry of the vectors is stale
/// and is never read by that code.
struct VramConnections<'a> {
    links: Vec<&'a SameMeshLink>,
    beds: CellBeds,
    cells: Vec<usize>,
    faces: Vec<usize>,
    stage: Vec<f64>,
    start: Vec<f64>,
    discharge: Vec<f64>,
    buffers: [Vec<f64>; 3],
    /// Rows of every connection at the start and after each accepted step.
    rows: Vec<Vec<MeshLinkSample>>,
}

impl<'a> VramConnections<'a> {
    /// The connections of `links` in `area`, starting from `state`.
    fn new(links: Vec<&'a SameMeshLink>, area: &FlowArea, state: &Step) -> Self {
        let (cells, faces) = watched_entries(
            &area.mesh,
            links.iter().map(|link| {
                let layout = &link.layout;
                (
                    &layout.headwater_cells[..],
                    &layout.tailwater_cells[..],
                    &layout.faces[..],
                )
            }),
        );
        let buffers = [
            vec![0.0; cells.len()],
            vec![0.0; cells.len()],
            vec![0.0; faces.len()],
        ];
        Self {
            links,
            beds: CellBeds::of(&area.mesh),
            cells,
            faces,
            stage: state.stage.clone(),
            start: state.stage.clone(),
            discharge: state.discharge.clone(),
            buffers,
            rows: Vec::new(),
        }
    }

    fn register(&self, session: &mut VramSession) -> Result<(), String> {
        session
            .set_watch(&self.cells, &self.faces)
            .map_err(|e| format!("same-mesh connection watch: {e}"))
    }

    /// Take the watched values of the last device step (or of the registration).
    fn refresh(&mut self, session: &mut VramSession) -> Result<(), String> {
        let [stage, start, discharge] = &mut self.buffers;
        session
            .read_watch(stage, start, discharge)
            .map_err(|e| format!("same-mesh connection watch: {e}"))?;
        scatter_watched(
            &self.cells,
            &self.faces,
            &self.buffers,
            [&mut self.stage, &mut self.start, &mut self.discharge],
        );
        Ok(())
    }

    /// Before a step that starts at the last accepted stage: stop where the host stops
    /// (`SameMeshLink::check_crest_reads`). `hour` is the step's sample time.
    fn check_reads(&self, area: &FlowArea, hour: f32) -> Result<(), String> {
        for link in &self.links {
            let water = (area, &self.beds);
            link.check_crest_reads(water, &self.stage, hour, &BreachState::default())?;
        }
        Ok(())
    }

    /// The connection rows at the last accepted state, as the host driver takes them after each
    /// step: a connection without a gate reports the stage its last step started from.
    fn record(&mut self, area: &FlowArea, hour: f32) -> Result<(), String> {
        let rows = self
            .links
            .iter()
            .map(|link| {
                let report = if link.reports_step_start() {
                    &self.start
                } else {
                    &self.stage
                };
                link.result_sample(
                    (area, &self.beds),
                    &self.stage,
                    &self.stage,
                    report,
                    &self.discharge,
                    hour,
                    &[],
                    // The resident driver takes no breached connection.
                    &BreachState::default(),
                    &|_| f64::NAN,
                )
            })
            .collect::<Result<Vec<_>, String>>()?;
        self.rows.push(rows);
        Ok(())
    }
}

/// The physical cells and faces a connection's host code reads, sorted and without repeats:
/// per connection (headwater cells, tailwater cells, faces), the listed cells and both cells of
/// each face. Ghost cells are never read by the connection code and are left out.
fn watched_entries<'s>(
    mesh: &Mesh,
    connections: impl Iterator<Item = (&'s [usize], &'s [usize], &'s [usize])> + Clone,
) -> (Vec<usize>, Vec<usize>) {
    let n = mesh.physical_cell_count;
    let mut cells: Vec<usize> = connections
        .clone()
        .flat_map(|(headwater, tailwater, faces)| {
            headwater
                .iter()
                .chain(tailwater)
                .copied()
                .chain(faces.iter().flat_map(|&f| mesh.faces[f].cells))
        })
        .filter(|&cell| cell < n)
        .collect();
    cells.sort_unstable();
    cells.dedup();
    let mut faces: Vec<usize> = connections
        .flat_map(|(_, _, faces)| faces.iter().copied())
        .collect();
    faces.sort_unstable();
    faces.dedup();
    (cells, faces)
}

/// Write the watched values (`values`: accepted stage and step-start stage per watched cell,
/// discharge per watched face) into their entries of the full-size host vectors `into`
/// (stage, start stage, discharge); every other entry keeps its value.
fn scatter_watched(
    cells: &[usize],
    faces: &[usize],
    values: &[Vec<f64>; 3],
    into: [&mut Vec<f64>; 3],
) {
    let [stage, start, discharge] = into;
    for (k, &cell) in cells.iter().enumerate() {
        stage[cell] = values[0][k];
        start[cell] = values[1][k];
    }
    for (k, &face) in faces.iter().enumerate() {
        discharge[face] = values[2][k];
    }
}

/// The arrays a session uploads that depend on the mesh and its tables alone, in device order
/// (the layout the CUDA engine's mesh descriptor names).
///
/// Sessions of one area that are created at the same time read one copy of them, and the copy
/// goes when the last of those sessions is up: the device, and the plugin, keep what they need.
pub(crate) struct StaticUpload {
    hilbert: Option<Arc<HilbertOrder>>,
    upper_row_ptr: Vec<i32>,
    upper_col_idx: Vec<i32>,
    face_upper_slot: Vec<i32>,
    face_inv_dist: Vec<f64>,
    face_output_inv_dist: Vec<f64>,
    grad_row_ptr: Vec<i32>,
    grad_nbr_face: Vec<i32>,
    grad_weight: Vec<f64>,
    cell_min_elev: Vec<f32>,
    cell_surface_area: Vec<f32>,
    face_cell_a: Vec<i32>,
    face_cell_b: Vec<i32>,
    face_length: Vec<f32>,
    face_min_elev: Vec<f32>,
    cell_face_offsets: Vec<u32>,
    cell_face_entries: Vec<u32>,
    cell_htab_offsets: Vec<u32>,
    cell_htab_elev: Vec<f32>,
    cell_htab_vol: Vec<f32>,
    face_htab_offsets: Vec<u32>,
    face_htab_elev: Vec<f32>,
    face_htab_area: Vec<f32>,
    face_htab_perim: Vec<f32>,
    face_htab_manning_n: Vec<f32>,
    face_is_boundary: Vec<u8>,
    face_boundary_sign: Vec<i8>,
    face_type: Vec<u8>,
}

impl StaticUpload {
    /// The area's upload arrays: the copy another session is being created from, or a new one.
    fn of(area: &FlowArea) -> Result<Arc<Self>, String> {
        let mut slot = area
            .derived()
            .upload
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(upload) = slot.upgrade() {
            return Ok(upload);
        }
        let upload = Arc::new(build_static_upload(area)?);
        *slot = Arc::downgrade(&upload);
        Ok(upload)
    }
}

fn build_static_upload(area: &FlowArea) -> Result<StaticUpload, String> {
    let mesh = &area.mesh;
    let n = mesh.physical_cell_count;
    let nf = mesh.faces.len();

    let hilbert =
        (hilbert_env_enabled() && n >= 256).then(|| Arc::new(HilbertOrder::from_mesh(mesh)));
    let cell_to_dev = |c: usize| -> usize {
        if c < n {
            hilbert.as_ref().map_or(c, |h| h.cell_perm[c])
        } else {
            c
        }
    };
    let dev_to_cell =
        |dev_c: usize| -> usize { hilbert.as_ref().map_or(dev_c, |h| h.cell_inv[dev_c]) };
    let face_to_dev = |f: usize| -> usize { hilbert.as_ref().map_or(f, |h| h.face_perm[f]) };
    let dev_to_face =
        |dev_f: usize| -> usize { hilbert.as_ref().map_or(dev_f, |h| h.face_inv[dev_f]) };

    let mut upper_row_ptr = Vec::with_capacity(n + 1);
    let mut upper_col_idx = Vec::with_capacity(n + nf);
    let mut face_upper_slot = vec![-1i32; nf];
    let mut columns: Vec<(usize, usize)> = Vec::new();
    let mut off_total = 0usize;
    let mut off_in_i16 = 0usize;
    upper_row_ptr.push(0i32);
    for dev_c in 0..n {
        let orig_c = dev_to_cell(dev_c);
        upper_col_idx.push(dev_c as i32);
        columns.clear();
        for entry in mesh.cell_faces(orig_c) {
            let [a, b] = mesh.faces[entry.face].cells;
            let orig_other = if a == orig_c { b } else { a };
            if orig_other < n {
                let dev_other = cell_to_dev(orig_other);
                if dev_other > dev_c {
                    columns.push((dev_other, face_to_dev(entry.face)));
                }
            }
        }
        columns.sort_unstable();
        for &(dev_other, dev_f) in &columns {
            if upper_col_idx.last() != Some(&(dev_other as i32)) {
                upper_col_idx.push(dev_other as i32);
                off_total += 1;
                if dev_other - dev_c <= 32767 {
                    off_in_i16 += 1;
                }
            }
            face_upper_slot[dev_f] = (upper_col_idx.len() - 1) as i32;
        }
        upper_row_ptr.push(upper_col_idx.len() as i32);
    }
    if hilbert.is_some() && off_total > 0 {
        let pct = 100.0 * (off_in_i16 as f64) / (off_total as f64);
        eprintln!(
            "[gpu-amg-vram] hilbert reorder: {off_in_i16}/{off_total} ({pct:.2}%) upper edges fit int16 delta_col"
        );
    }

    let gradients = area.gradients()?;
    let mut face_inv_dist = Vec::with_capacity(nf);
    let mut face_output_inv_dist = Vec::with_capacity(nf);
    let mut grad_row_ptr = Vec::with_capacity(nf + 1);
    let mut grad_nbr_face = Vec::with_capacity(nf * 4);
    let mut grad_weight = Vec::with_capacity(nf * 4);
    grad_row_ptr.push(0i32);
    for dev_f in 0..nf {
        let face = dev_to_face(dev_f);
        let g = &gradients[face];
        face_inv_dist.push(g.inverse_distance);
        face_output_inv_dist.push(g.output_inverse_distance);
        for (nbr, w) in gradients.tangent(face) {
            grad_nbr_face.push(face_to_dev(nbr) as i32);
            grad_weight.push(w);
        }
        grad_row_ptr.push(grad_nbr_face.len() as i32);
    }

    let cell_min_elev: Vec<f32> = (0..n)
        .map(|dev_c| mesh.cells[dev_to_cell(dev_c)].minimum_elevation)
        .collect();
    let cell_surface_area: Vec<f32> = (0..n)
        .map(|dev_c| mesh.cells[dev_to_cell(dev_c)].surface_area)
        .collect();
    let face_cell_a: Vec<i32> = (0..nf)
        .map(|dev_f| cell_to_dev(mesh.faces[dev_to_face(dev_f)].cells[0]) as i32)
        .collect();
    let face_cell_b: Vec<i32> = (0..nf)
        .map(|dev_f| cell_to_dev(mesh.faces[dev_to_face(dev_f)].cells[1]) as i32)
        .collect();
    let face_length: Vec<f32> = (0..nf)
        .map(|dev_f| mesh.faces[dev_to_face(dev_f)].length)
        .collect();
    let face_min_elev: Vec<f32> = (0..nf)
        .map(|dev_f| mesh.faces[dev_to_face(dev_f)].minimum_elevation)
        .collect();
    // Packed cell-face adjacency: the face index in the low 31 bits, the high bit set for a
    // -1 orientation.
    let mut cell_face_offsets: Vec<u32> = Vec::with_capacity(n + 1);
    let mut cell_face_entries: Vec<u32> = Vec::new();
    cell_face_offsets.push(0);
    for dev_c in 0..n {
        let orig_c = dev_to_cell(dev_c);
        for entry in mesh.cell_faces(orig_c) {
            let dev_f = face_to_dev(entry.face);
            if dev_f >= (1usize << 31) {
                return Err(format!(
                    "face index {dev_f} exceeds the packed 31-bit limit"
                ));
            }
            let sign = match entry.orientation {
                1 => 0u32,
                -1 => 1u32 << 31,
                other => return Err(format!("invalid face orientation {other}")),
            };
            cell_face_entries.push(dev_f as u32 | sign);
        }
        cell_face_offsets.push(
            u32::try_from(cell_face_entries.len())
                .map_err(|_| "cell-face offset exceeds u32".to_owned())?,
        );
    }
    let mut cell_htab_offsets: Vec<u32> = Vec::with_capacity(n + 1);
    let mut cell_htab_elev: Vec<f32> = Vec::new();
    let mut cell_htab_vol: Vec<f32> = Vec::new();
    cell_htab_offsets.push(0);
    for dev_c in 0..n {
        for &[elevation, volume] in area.tables.cell_volume.curve(dev_to_cell(dev_c)) {
            cell_htab_elev.push(elevation);
            cell_htab_vol.push(volume);
        }
        cell_htab_offsets.push(
            u32::try_from(cell_htab_elev.len())
                .map_err(|_| "cell table offset exceeds u32".to_owned())?,
        );
    }
    let mut face_htab_offsets: Vec<u32> = Vec::with_capacity(nf + 1);
    let mut face_htab_elev: Vec<f32> = Vec::new();
    let mut face_htab_area: Vec<f32> = Vec::new();
    let mut face_htab_perim: Vec<f32> = Vec::new();
    let mut face_htab_manning_n: Vec<f32> = Vec::new();
    face_htab_offsets.push(0);
    for dev_f in 0..nf {
        for &[elevation, flow_area, perimeter, manning_n] in
            area.tables.face_area.curve(dev_to_face(dev_f))
        {
            face_htab_elev.push(elevation);
            face_htab_area.push(flow_area);
            face_htab_perim.push(perimeter);
            face_htab_manning_n.push(manning_n);
        }
        face_htab_offsets.push(
            u32::try_from(face_htab_elev.len())
                .map_err(|_| "face table offset exceeds u32".to_owned())?,
        );
    }
    let mut face_is_boundary = vec![0u8; nf];
    let mut face_boundary_sign = vec![0i8; nf];
    let mut face_type = vec![0u8; nf];
    for dev_f in 0..nf {
        if let Some((_, sign)) = mesh.boundary_cell(dev_to_face(dev_f)) {
            face_is_boundary[dev_f] = 1;
            face_boundary_sign[dev_f] = sign as i8;
            face_type[dev_f] = 1;
        }
    }

    Ok(StaticUpload {
        hilbert,
        upper_row_ptr,
        upper_col_idx,
        face_upper_slot,
        face_inv_dist,
        face_output_inv_dist,
        grad_row_ptr,
        grad_nbr_face,
        grad_weight,
        cell_min_elev,
        cell_surface_area,
        face_cell_a,
        face_cell_b,
        face_length,
        face_min_elev,
        cell_face_offsets,
        cell_face_entries,
        cell_htab_offsets,
        cell_htab_elev,
        cell_htab_vol,
        face_htab_offsets,
        face_htab_elev,
        face_htab_area,
        face_htab_perim,
        face_htab_manning_n,
        face_is_boundary,
        face_boundary_sign,
        face_type,
    })
}

/// Build a VRAM-resident 2D DW CUDA session from a [`FlowArea`] and initial physical cell stages.
pub(crate) fn build_vram_session(
    area: &FlowArea,
    initial_stage: &[f64],
    curve_number: Option<&CurveNumberArrays>,
    opts: GpuAmgOptions,
) -> Result<VramSession, String> {
    let n = area.mesh.physical_cell_count;
    let nf = area.mesh.faces.len();
    let fixed = StaticUpload::of(area)?;
    let hilbert = fixed.hilbert.clone();
    let dev_to_cell =
        |dev_c: usize| -> usize { hilbert.as_ref().map_or(dev_c, |h| h.cell_inv[dev_c]) };
    let initial_stage_dev: Vec<f64> = (0..n)
        .map(|dev_c| initial_stage[dev_to_cell(dev_c)])
        .collect();

    let cn_perm = curve_number.map(|c| {
        let retention: Vec<f64> = (0..n).map(|dc| c.retention[dev_to_cell(dc)]).collect();
        let abstraction: Vec<f64> = (0..n).map(|dc| c.abstraction[dev_to_cell(dc)]).collect();
        let minimum_rate: Vec<f64> = (0..n).map(|dc| c.minimum_rate[dev_to_cell(dc)]).collect();
        let pervious: Vec<f64> = (0..n).map(|dc| c.pervious[dev_to_cell(dc)]).collect();
        (
            retention,
            abstraction,
            minimum_rate,
            pervious,
            c.reset_seconds,
            c.native_rounding,
        )
    });

    let input = DwVramMeshInput {
        num_cells: n,
        num_faces: nf,
        cell_min_elev: &fixed.cell_min_elev,
        cell_surface_area: &fixed.cell_surface_area,
        initial_stage: &initial_stage_dev,
        upper_row_ptr: &fixed.upper_row_ptr,
        upper_col_idx: &fixed.upper_col_idx,
        face_cell_a: &fixed.face_cell_a,
        face_cell_b: &fixed.face_cell_b,
        face_length: &fixed.face_length,
        face_min_elev: &fixed.face_min_elev,
        face_inv_dist: &fixed.face_inv_dist,
        face_output_inv_dist: &fixed.face_output_inv_dist,
        face_upper_slot: &fixed.face_upper_slot,
        face_is_boundary: &fixed.face_is_boundary,
        face_boundary_sign: &fixed.face_boundary_sign,
        face_type: &fixed.face_type,
        cell_face_offsets: &fixed.cell_face_offsets,
        cell_face_entries: &fixed.cell_face_entries,
        grad_row_ptr: &fixed.grad_row_ptr,
        grad_nbr_face: &fixed.grad_nbr_face,
        grad_weight: &fixed.grad_weight,
        cell_htab_offsets: &fixed.cell_htab_offsets,
        cell_htab_elev: &fixed.cell_htab_elev,
        cell_htab_vol: &fixed.cell_htab_vol,
        face_htab_offsets: &fixed.face_htab_offsets,
        face_htab_elev: &fixed.face_htab_elev,
        face_htab_area: &fixed.face_htab_area,
        face_htab_perim: &fixed.face_htab_perim,
        face_htab_manning_n: &fixed.face_htab_manning_n,
        curve_number: cn_perm.as_ref().map(|c| DwVramCurveNumber {
            retention: &c.0,
            abstraction: &c.1,
            minimum_rate: &c.2,
            pervious: &c.3,
            reset_seconds: c.4,
            native_rounding: c.5,
        }),
    };

    let mut inner = GpuVramDwSession::new(&input, opts).map_err(|e| e.to_string())?;
    // The dry-step rule of the host DW engine (`FAST_UNSTEADY_DW_SKIP_DRY_STEP`, on by
    // default): a step that starts dry and unfed is left unsolved on the device too.
    let skip_dry = crate::dw::dry_step_skip_from_env()?;
    if inner
        .set_dry_step_skip(skip_dry)
        .map_err(|e| e.to_string())?
        == DryStepMode::Unsupported
    {
        eprintln!(
            "[gpu-amg-vram] the loaded CUDA plugin has no dry-step export: a dry, unfed step \
             is solved on the device (the host engine leaves it unsolved)"
        );
    }
    Ok(VramSession {
        inner,
        hilbert,
        stage_bc_buf: Vec::new(),
        flux_bc_buf: Vec::new(),
        nd_bc_buf: Vec::new(),
        source_buf: Vec::new(),
        cell_tmp: Vec::new(),
        face_tmp: Vec::new(),
        cells: n,
        faces: nf,
        envelope: false,
        velocity_envelope: false,
    })
}

/// Evaluate compact per-step boundary face forcing on CPU (tiny O(num_bc_faces) work) for upload
/// into [`GpuVramDwSession::step`]. `flow_face_stages` tracks the per-face stored stages of
/// imposed-flow lines exactly as the host forcing does, for output-row replays.
#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_step_bcs(
    area: &FlowArea,
    boundaries: &[BoundaryLine],
    flow_stages: &mut [Option<f32>],
    flow_face_stages: &mut [f32],
    cell_stage: &[f64],
    time_seconds: f64,
    warmup_ramp: Option<f32>,
    stage_out: &mut Vec<CudaDwStageBc>,
    flux_out: &mut Vec<CudaDwFluxBc>,
    nd_out: &mut Vec<CudaDwNormalDepthBc>,
) -> Result<(), String> {
    stage_out.clear();
    flux_out.clear();
    nd_out.clear();
    let mesh = &area.mesh;
    for (line_idx, bc) in boundaries.iter().enumerate() {
        match &bc.kind {
            BoundaryKind::Flow {
                series,
                energy_slope,
            } => {
                let scaled = sampled_flow(series, time_seconds, 1.0, warmup_ramp);
                let next_stage = distribute_flow(
                    area,
                    bc,
                    scaled,
                    *energy_slope,
                    flow_stages[line_idx],
                    cell_stage,
                    |face: FlowFace| {
                        let invert = f64::from(mesh.faces[face.face].minimum_elevation);
                        if let Some(stage) = face.stage {
                            flow_face_stages[face.face] = stage;
                        }
                        flux_out.push(CudaDwFluxBc {
                            face: face.face as i32,
                            _pad0: 0,
                            discharge: face.discharge,
                            // The stored stage, as the host forcing tests it.
                            face_stage: Some(f64::from(flow_face_stages[face.face]))
                                .filter(|elevation| *elevation > invert)
                                .unwrap_or(f64::NAN),
                            face_area: face.area,
                        });
                    },
                )?;
                flow_stages[line_idx] = next_stage;
            }
            BoundaryKind::Stage {
                series,
                use_initial_stage,
            } => {
                let elevation =
                    sampled_stage(series, time_seconds, *use_initial_stage, warmup_ramp);
                for face in &bc.faces {
                    stage_out.push(CudaDwStageBc {
                        face: face.index as i32,
                        _pad0: 0,
                        elevation,
                        override_conductance: -1.0,
                    });
                }
            }
            BoundaryKind::NormalDepth { energy_slope } => {
                for face in &bc.faces {
                    nd_out.push(CudaDwNormalDepthBc {
                        face: face.index as i32,
                        _pad0: 0,
                        energy_slope: *energy_slope,
                    });
                }
            }
        }
    }
    Ok(())
}

/// Whether any imposed-flow boundary line withdraws water (negative sampled flow) at this instant.
fn has_withdrawing_flow(
    boundaries: &[BoundaryLine],
    time_seconds: f64,
    warmup_ramp: Option<f32>,
) -> bool {
    boundaries.iter().any(|bc| match &bc.kind {
        BoundaryKind::Flow { series, .. } => {
            sampled_flow(series, time_seconds, 1.0, warmup_ramp) < 0.0
        }
        _ => false,
    })
}

/// Cap withdrawing flow-boundary faces in `flux_out` by each boundary cell's available volume
/// plus inflow through its other faces, matching `FaceForcing::limit_withdrawals`.
#[allow(clippy::too_many_arguments)]
fn apply_withdrawal_limits(
    area: &FlowArea,
    boundaries: &[BoundaryLine],
    time_seconds: f64,
    warmup_ramp: Option<f32>,
    step_seconds: f64,
    cell_stage: &[f64],
    prev_discharge: &[f64],
    flux_out: &mut [CudaDwFluxBc],
) {
    let mesh = &area.mesh;
    let mut cursor = 0_usize;
    for bc in boundaries {
        let BoundaryKind::Flow { series, .. } = &bc.kind else {
            continue;
        };
        let count = bc.faces.len();
        let withdrawing = sampled_flow(series, time_seconds, 1.0, warmup_ramp) < 0.0;
        if withdrawing {
            for item in &mut flux_out[cursor..cursor + count] {
                let face = item.face as usize;
                let Some((cell, sign)) = mesh.boundary_cell(face) else {
                    continue;
                };
                let sign_f = f64::from(sign);
                let wanted = sign_f * item.discharge;
                if wanted <= 0.0 {
                    continue;
                }
                let volume = crate::htab::cell_storage(
                    area.tables.cell_volume.curve(cell),
                    f64::from(mesh.cells[cell].surface_area),
                    cell_stage[cell],
                )
                .0;
                let inflow = other_face_inflow(mesh, cell, face, prev_discharge);
                let allowed = limited_withdrawal(wanted, volume / step_seconds, inflow);
                if allowed != wanted {
                    item.discharge = sign_f * allowed;
                }
            }
        }
        cursor += count;
    }
}

/// Rebuild on the host the boundary forcing of the last accepted device step: restore the
/// flow-stage state from before that step's boundary evaluation, then run the same update
/// the host driver runs at the step's start stage (read back from the device) and its end
/// time. Output rows then report boundary flows from the step's own forcing, exactly as
/// the host driver does, instead of from a forcing refreshed at the read-back stage.
#[allow(clippy::too_many_arguments)]
fn replay_last_step_forcing(
    session: &mut VramSession,
    forcing: &mut FaceForcing<'_>,
    prev_stage: &mut [f64],
    line_stages_before: &[Option<f32>],
    face_stages_before: &[f32],
    time_seconds: f64,
    step_seconds: f64,
    implicit_seconds: f64,
    prev_discharge_for_withdrawal: Option<&[f64]>,
    area_name: &str,
) -> Result<(), String> {
    replay_step_forcing_with_ramp(
        session,
        forcing,
        prev_stage,
        line_stages_before,
        face_stages_before,
        time_seconds,
        None,
        step_seconds,
        implicit_seconds,
        prev_discharge_for_withdrawal,
        area_name,
    )
}

/// [`replay_last_step_forcing`] for a step taken under the warm-up ramp `warmup_ramp`.
#[allow(clippy::too_many_arguments)]
fn replay_step_forcing_with_ramp(
    session: &mut VramSession,
    forcing: &mut FaceForcing<'_>,
    prev_stage: &mut [f64],
    line_stages_before: &[Option<f32>],
    face_stages_before: &[f32],
    time_seconds: f64,
    warmup_ramp: Option<f32>,
    step_seconds: f64,
    implicit_seconds: f64,
    prev_discharge_for_withdrawal: Option<&[f64]>,
    area_name: &str,
) -> Result<(), String> {
    session
        .read_prev_stage(prev_stage)
        .map_err(|e| format!("{area_name:?} prev-stage readback at t={time_seconds} s: {e}"))?;
    forcing.sync_flow_stage_state(line_stages_before, face_stages_before);
    forcing.update_with_ramp(
        prev_stage,
        time_seconds,
        1.0,
        warmup_ramp,
        implicit_seconds,
        &[],
    )?;
    if let Some(prev_q) = prev_discharge_for_withdrawal {
        forcing.limit_withdrawals(prev_q, step_seconds);
    }
    forcing.accept_flow_stages();
    Ok(())
}

/// One compact hierarchy/Krylov telemetry line at the end of a VRAM-resident run.
fn print_vram_hierarchy_summary() {
    let s = vram_dw_stats();
    eprintln!(
        "[gpu-amg-vram] levels={} coarsest_n={} op_complexity={:.3} krylov_iters median={} p95={} max={} setup_refresh_s={:.3} solve_s={:.3} readbacks={} steps={} solves={} outer={} krylov_total={}",
        s.num_levels,
        s.coarsest_n,
        s.operator_complexity,
        s.krylov_iters_median,
        s.krylov_iters_p95,
        s.krylov_iters_max,
        s.gpu_refresh_s,
        s.gpu_solve_s,
        s.readbacks,
        s.vram_dw_steps,
        s.newton_solves,
        s.outer_iterations,
        s.krylov_iters_total,
    );
    if !s.cert_mode.is_empty() {
        eprintln!(
            "[gpu-amg-vram] cert_mode={} a12 norm_only={} cert_only={} both={} none={} sliver_cells={} rebuilds wet={} dt={} iters={}",
            s.cert_mode,
            s.cert_accept_norm_only,
            s.cert_accept_cert_only,
            s.cert_accept_both,
            s.cert_accept_none,
            s.cert_sliver_cells,
            s.rebuilds_wet,
            s.rebuilds_dt,
            s.rebuilds_iters,
        );
    }
}

fn iteration_from_vram(out: &CudaDwStepOutput) -> AreaIteration {
    dw_iteration_record(
        out.iterations.max(0) as usize,
        out.outer_iterations.saturating_sub(1).max(0) as usize,
        (out.max_res_depth, out.max_res_cell),
        (out.max_correction, out.max_corr_cell),
        out.converged != 0,
        100.0,
    )
}

impl Model {
    /// Select the same rain path for both clocks. Hilbert order must use
    /// the host tally because it permutes the serial sum of cell sources.
    fn rain_session(
        &self,
        area: &FlowArea,
        initial_stage: &[f64],
        opts: GpuAmgOptions,
    ) -> Result<(VramSession, Option<DeviceRain>, bool), String> {
        let (uniform, cn) = self.device_rain().unzip();
        let mut cn = cn.flatten();
        let mut grid = uniform.is_none()
            && self.precipitation.is_some()
            && !hilbert_env_enabled()
            && gridded_device_requested(
                std::env::var("FAST_UNSTEADY_GPU_VRAM_RAIN").ok().as_deref(),
                std::env::var("FAST_UNSTEADY_GPU_HOST_RAIN").ok().as_deref(),
            )
            && fast_unsteady_gpu_dw_cuda::AgmgLibrary::global()
                .is_ok_and(|lib| lib.has_gridded_rain());
        if grid && let Some(loss) = &self.infiltration[0] {
            cn = loss.curve_number_arrays();
            grid = cn.is_some();
        }
        let session = build_vram_session(area, initial_stage, cn.as_ref(), opts)?;
        if grid {
            eprintln!(
                "[gpu-amg-vram] gridded rainfall on the device (curve number = {})",
                cn.is_some()
            );
        }
        Ok((session, uniform, grid))
    }

    /// The uniform device path takes a scalar rate and optional curve-number parameters.
    fn device_rain(&self) -> Option<(DeviceRain, Option<CurveNumberArrays>)> {
        let rain = self
            .precipitation
            .as_ref()
            .filter(|rain| rain.is_uniform())?;
        let curve_number = match self.infiltration[0].as_ref() {
            Some(loss) => Some(loss.curve_number_arrays()?),
            None => None,
        };
        eprintln!(
            "[gpu-amg-vram] uniform rainfall{} on the device",
            if curve_number.is_some() {
                " and curve-number loss"
            } else {
                ""
            }
        );
        Some((
            DeviceRain {
                state: rain.uniform_state(),
                total_depth: 0.0,
            },
            curve_number,
        ))
    }

    /// The physical-cell stage a resident run starts from: the saved stage of a restart, else
    /// the host start (`Model::starting_stage`, a prior water surface included).
    fn vram_initial_stage(&self) -> Result<Vec<f64>, String> {
        match &self.restart {
            Some(saved) => {
                let cells = self.geometry.areas[0].mesh.physical_cell_count;
                saved
                    .stage
                    .get(..cells)
                    .map(<[f64]>::to_vec)
                    .ok_or_else(|| "the restart state is shorter than the mesh".into())
            }
            None => self.starting_stage(0),
        }
    }

    /// Whether the run starts as its starting state stands, without the area warm-up: a restart
    /// or a prior water surface (the host `start_area_with_initial_fd_stage`).
    fn skips_area_warmup(&self) -> bool {
        self.restart.is_some() || self.prior.is_some()
    }

    /// The first reason this plan cannot step on the resident device path (`courant`: the
    /// Courant driver, else the fixed-step driver), or `None` when the plan form and the build
    /// qualify. A plugin without an entry point the plan needs is checked once the session
    /// exists.
    pub(crate) fn vram_disqualifier(&self, courant: bool) -> Option<String> {
        let rules_ok = if courant {
            courant_vram_rules_supported(self.rules)
        } else {
            fixed_step_vram_rules_supported(self.rules)
        };
        let checks: [(bool, &str); 19] = [
            (
                self.internal_lines.iter().any(|lines| !lines.is_empty()),
                "an internal boundary-condition line",
            ),
            (self.geometry.areas.len() != 1, "more than one 2D area"),
            (self.evapotranspiration.is_some(), "evapotranspiration"),
            (self.pool_connection.is_some(), "a storage-area connection"),
            (!self.mesh_links.is_empty(), "a two-mesh (2D to 2D) link"),
            (
                courant && !self.same_mesh_links.is_empty(),
                "a same-mesh connection on the Courant clock",
            ),
            (
                !courant && !self.vram_same_mesh_form(),
                "a same-mesh connection with a gate, culvert or weir equation, or an area \
                 warm-up ahead of the combined connection warm-up",
            ),
            (!self.bridges.is_empty(), "a bridge"),
            (
                self.restart
                    .as_ref()
                    .is_some_and(|saved| saved.loss.is_some()),
                "a restart start that carries an infiltration loss state",
            ),
            (self.additional.any(), "additional 2D output variables"),
            (
                self.reference_locations
                    .iter()
                    .any(|locations| !locations.is_empty()),
                "reference line or point output",
            ),
            (
                courant != self.native_courant.is_some(),
                "the plan's time-step control is not this driver's",
            ),
            (
                self.ruleset != RuleSet::Hecras70,
                "a rule set other than 7.0",
            ),
            (
                self.corrections.face_courant_record || self.corrections.bc_withdrawal_volume,
                "a native-defect correction",
            ),
            (
                !rules_ok,
                "an assumed rule that changes the device arithmetic (only the Courant ladder \
                 switches are honoured, and on a fixed step they act nowhere)",
            ),
            (
                courant && self.areas[0].step.native_iteration_cap,
                "the native iteration cap on the Courant clock",
            ),
            (
                self.areas[0].step.native_partial_structure_seeds,
                "local-grid structure seeds",
            ),
            (
                !vram_dw_env_enabled(),
                "FAST_UNSTEADY_GPU_DW_VRAM is set to an off value",
            ),
            (
                !vram_dw_available(),
                "the loaded CUDA plugin has no resident entry points",
            ),
        ];
        checks
            .into_iter()
            .find(|(fails, _)| *fails)
            .map(|(_, reason)| reason.to_owned())
    }

    /// Whether the same-mesh connections (if any) are in the form the fixed-step resident driver
    /// runs: in the single area, none with an outlet (gate, culvert, weir equation) or a breach,
    /// and no area warm-up ahead of the combined connection warm-up (that start records its
    /// starting state mid-warm-up, which the resident driver does not read back).
    fn vram_same_mesh_form(&self) -> bool {
        self.same_mesh_links.is_empty()
            || (self.same_mesh_links.iter().all(|link| {
                link.layout.area == 0 && !link.has_outlets() && link.breach_identity().is_none()
            }) && !(self.areas[0].warm_seconds > 0 && self.connection_warmup_steps > 0))
    }

    /// Attempt to run a standalone single-area fixed-step 2D DW plan 100% in GPU VRAM.
    ///
    /// Returns `Ok(None)` when the plan or the build does not qualify: anything but one
    /// fixed-step 7.0 diffusion-wave area (other connections, gated or culverted same-mesh
    /// connections, structures, bridges, a restart start, additional or reference outputs, a
    /// Courant clock, local-grid structure seeds, a native-defect correction or an assumed
    /// rule), `FAST_UNSTEADY_GPU_DW_VRAM` set to an off value, or a plugin without the resident
    /// entry points (and, for same-mesh connections or the iteration cap, without the
    /// connection entry points). The caller (the explicit VRAM-resident backend) refuses then;
    /// nothing falls back to the hybrid path.
    ///
    /// Same-mesh connections without outlets run on the device with the rest of the mesh:
    /// their overflow crosses the connection faces through the crest tables the reader
    /// installed, so no host coupling enters the solve. The host keeps only what it reports:
    /// the connection cells and faces are watched every step ([`VramConnections`]), and the
    /// start runs the combined connection warm-up, rain included, as the host driver does.
    pub(crate) fn try_run_fixed_step_vram(
        &self,
        hydrograph_seconds: i64,
        envelope_only: bool,
    ) -> Result<Option<Output>, String> {
        if let Some(reason) = self.vram_disqualifier(false) {
            return Err(vram_unavailable(&reason));
        }
        if self.base_step_seconds <= 0
            || hydrograph_seconds <= 0
            || hydrograph_seconds % self.base_step_seconds != 0
        {
            return Err("DSS hydrograph interval must fall on the computation grid".into());
        }

        let area = &self.geometry.areas[0];
        let mesh = &area.mesh;
        // The backend was explicitly selected, so the hybrid solver's small-system cutoff
        // (`min_n`) does not apply: every qualifying mesh steps on the device.
        let opts = *gpu_amg_options();

        let setup = &self.areas[0];
        let bc = &self.boundaries[0];
        let initial_stage = self.vram_initial_stage()?;
        let restarted = self.restart.is_some();

        let (mut session, mut device_rain, gridded) =
            self.rain_session(area, &initial_stage, opts)?;
        let same_mesh = !self.same_mesh_links.is_empty();
        let iteration_cap = setup.step.native_iteration_cap;
        if (same_mesh || iteration_cap) && !session.has_connections() {
            eprintln!(
                "[gpu-amg-vram] the loaded CUDA plugin has no internal-connection entry points \
                 (iteration cap, connection watch)"
            );
            return Ok(None);
        }
        if iteration_cap {
            session.set_iteration_cap(true)?;
        }

        let base = self.base_step_seconds;
        // A restart window may end between output intervals; the tail advances to the end
        // (the host fixed-step driver).
        let duration = self.end - self.start;
        let base_end = if restarted {
            if duration < 0 || duration % base != 0 {
                return Err("restart window must end on a fixed computation step".into());
            }
            self.end - duration % self.output_seconds
        } else {
            self.end
        };
        let times = axis(self.start, base_end, self.output_seconds)?;
        let tail = (base_end < self.end).then_some(self.end);
        let hydrograph_due = |time: i64| time % hydrograph_seconds == 0;

        let mut forcing = FaceForcing::new(area, bc)?.with_theta(setup.step.theta);
        let mut flow_stages: Vec<Option<f32>> = vec![None; bc.len()];
        // Per-face stored stages of imposed-flow lines, as the host forcing holds them,
        // plus the snapshots from before the last modeled step for output-row replays.
        let mut flow_face_stages: Vec<f32> =
            mesh.faces.iter().map(|f| f.minimum_elevation).collect();
        let mut last_line_stages_before: Vec<Option<f32>> = vec![None; bc.len()];
        let mut last_face_stages_before: Vec<f32> = flow_face_stages.clone();
        let mut prev_stage_buf = vec![0.0; mesh.physical_cell_count];
        let mut stage_bcs: Vec<CudaDwStageBc> = Vec::new();
        let mut flux_bcs: Vec<CudaDwFluxBc> = Vec::new();
        let mut nd_bcs: Vec<CudaDwNormalDepthBc> = Vec::new();
        let mut sources = vec![0.0; mesh.physical_cell_count];
        let mut loss = self.infiltration[0].as_deref().map(InfiltrationLoss::state);
        // The device checkpoints carry no loss trailer (`super::checkpoint_of`), so a restart
        // write beside a loss layer stays on the host solver.
        if loss.is_some() && !self.restart_targets.is_empty() {
            return Err(format!(
                "{:?} restart.write_2d_scope: the VRAM-resident backend does not write the \
                 infiltration loss state of a restart file; use a host solver",
                area.name
            ));
        }
        let mut rain_state = self.precipitation.as_ref().map(|rain| rain.state(0));
        let mut rain_step_depth = vec![0.0; mesh.physical_cell_count];
        let mut rain_total_depth = vec![0.0; mesh.physical_cell_count];
        let start_row = RowStart::of(self, setup.warm_seconds, same_mesh);

        let mut state = Step {
            stage: initial_stage,
            discharge: vec![0.0; mesh.faces.len()],
            iterations: 0,
            maximum_volume_residual: 0.0,
        };
        // Watched from before the warm-up, so its last step leaves its start stage behind.
        let mut connections = if same_mesh {
            let links = VramConnections::new(self.same_mesh_links.iter().collect(), area, &state);
            links.register(&mut session)?;
            Some(links)
        } else {
            None
        };
        let mut output =
            AreaOutput::new(mesh, bc, if envelope_only { 0 } else { times.len() }, true);
        output.envelope_only = envelope_only;
        let mut velocity_envelope_started = vec![false; mesh.faces.len()];
        let mut volume = VolumeTally {
            rain_area: self.precipitation.as_ref().map(|_| {
                mesh.cells[..mesh.physical_cell_count]
                    .iter()
                    .map(|cell| f64::from(cell.surface_area))
                    .sum()
            }),
            ..VolumeTally::default()
        };
        let mut last_diag = AreaIteration::default();

        // Warmup steps (100% in VRAM, zero readback during warmup).
        // Two step series, as on the hybrid path: `last_step_seconds` is the step just
        // taken (the warm-up step at event time zero, as the native computations record
        // shows), while `accepted_step_seconds` is the modeled step the fixed-step
        // `Time Step` series records, modeled from event time zero on (see
        // `modeled_step_seconds`). Feeding the warm-up duration into that series made
        // the fixed-step writer reject the run for a variable time step.
        let mut accepted_step_seconds = modeled_step_seconds(setup.warm_step_seconds, base);
        let step_hours = (setup.warm_step_seconds / 3600.0) as f32;
        let warm_steps = (setup.warm_seconds as f64 / 3600.0 / f64::from(step_hours)) as usize;
        let ramp_hours = (setup.warm_seconds as f64 * setup.ramp_fraction / 3600.0) as f32;
        let mut last_step_seconds = setup.step.seconds;
        // Same-mesh connections follow the area warm-up with the plan's combined warm-up
        // (`Model::connection_warmup_steps`), as the host start does; the ramp weight runs on
        // across both. A restart or a prior water surface skips the area warm-up, as on the
        // host.
        let area_steps = if self.skips_area_warmup() {
            0
        } else {
            warm_steps
        };
        let connection_steps = if same_mesh {
            self.connection_warmup_steps
        } else {
            0
        };
        let warm_steps = area_steps + connection_steps;
        let mut last_weight = 1.0_f32;
        let mut warm_withdrew = false;

        for step in 1..=warm_steps {
            last_step_seconds = setup.warm_step_seconds;
            let weight = if ramp_hours > 0.0 {
                let elapsed_hours = step as f64 * setup.warm_step_seconds / 3600.0;
                ((elapsed_hours / f64::from(ramp_hours)) as f32).min(1.0)
            } else {
                1.0
            };
            last_weight = weight;
            if let Some(links) = &connections {
                links.check_reads(area, 0.0)?;
            }
            // An area-wide rain record also falls through the connection warm-up, at its first
            // period's rate; with a loss layer the warm-up takes no rain (as on the host).
            let warm_rain = self
                .precipitation
                .as_ref()
                .and_then(GriddedRain::warmup_rate)
                .filter(|_| step > area_steps && loss.is_none());
            if let Some(rate) = warm_rain {
                for (source, cell) in sources.iter_mut().zip(&mesh.cells) {
                    *source = rate * f64::from(cell.surface_area);
                }
            }
            last_line_stages_before.clone_from(&flow_stages);
            last_face_stages_before.clone_from(&flow_face_stages);
            collect_step_bcs(
                area,
                bc,
                &mut flow_stages,
                &mut flow_face_stages,
                &state.stage,
                0.0,
                Some(weight),
                &mut stage_bcs,
                &mut flux_bcs,
                &mut nd_bcs,
            )?;
            warm_withdrew = has_withdrawing_flow(bc, 0.0, Some(weight));
            if warm_withdrew {
                apply_withdrawal_limits(
                    area,
                    bc,
                    0.0,
                    Some(weight),
                    setup.warm_step_seconds,
                    &state.stage,
                    &state.discharge,
                    &mut flux_bcs,
                );
            }
            let step_in = DwVramStepInput {
                dt: setup.warm_step_seconds,
                theta: setup.step.theta,
                stage_tolerance: setup.step.stage_tolerance,
                volume_tolerance: setup.step.volume_tolerance,
                max_iterations: setup.step.max_iterations,
                stage_faces: &stage_bcs,
                flux_faces: &flux_bcs,
                normal_depth_faces: &nd_bcs,
                source_rates: warm_rain.is_some().then_some(sources.as_slice()),
                uniform_rain_rate: None,
            };
            let step_out = session
                .step(&step_in)
                .map_err(|e| format!("{:?} warmup step {step}: {e}", area.name))?;
            last_diag = iteration_from_vram(&step_out);
            if let Some(rate) = warm_rain {
                // The warm-up depth joins the cumulative rain total, not the volume tally.
                let depth = rate * setup.warm_step_seconds;
                match device_rain.as_mut() {
                    Some(device) => device.total_depth += depth,
                    None => rain_total_depth
                        .iter_mut()
                        .for_each(|total| *total += depth),
                }
                sources.fill(0.0);
            }
            if let Some(links) = &mut connections {
                links.refresh(&mut session)?;
            }
        }

        if warm_steps > 0 {
            session
                .read_state(Some(&mut state.stage), Some(&mut state.discharge))
                .map_err(|e| format!("{:?} post-warmup readback: {e}", area.name))?;
        }
        if same_mesh && warm_steps > 0 && !warm_withdrew {
            // The host forcing after the combined warm-up is the last warm step's own: rebuild
            // it at that step's start stage and ramp weight.
            replay_step_forcing_with_ramp(
                &mut session,
                &mut forcing,
                &mut prev_stage_buf,
                &last_line_stages_before,
                &last_face_stages_before,
                0.0,
                Some(last_weight),
                setup.warm_step_seconds,
                setup.step.theta * setup.warm_step_seconds,
                None,
                &area.name,
            )?;
        } else {
            forcing.update(&state.stage, 0.0, 1.0)?;
        }
        output.iterations.push(last_diag);
        volume.initial_storage = storage_of(area, &state.stage);
        record_summary_snapshot(
            area,
            &forcing,
            &state,
            last_diag,
            &mut output,
            &mut velocity_envelope_started,
            0.0,
            restarted,
        );
        session.start_envelope(output.summary.is_some(), 0.0)?;
        let mut velocity_check = VelocityEnvelopeCheck::start(
            area,
            bc,
            &state,
            setup.step.theta,
            output.summary.is_some(),
        )?;
        if let Some(links) = &mut connections {
            links.refresh(&mut session)?;
            links.record(area, 0.0)?;
        }

        let mut regions = match &self.calibration {
            Some(calibration) => Some(VramRegions::start(
                calibration,
                &mut session,
                mesh.physical_cell_count,
            )?),
            None => None,
        };

        // The host's `AreaRun::boundary_flows_at_start`: a combined connection warm-up leaves
        // the boundary flows on the faces when the first row is written.
        let boundary_flows_at_start = same_mesh && connection_steps > 0;
        let unstepped_first_row = super::first_row_at_cell_stages(
            true,
            boundary_flows_at_start,
            warm_steps > 0,
            same_mesh,
            self.plan_warmup_count == 0 && setup.warm_seconds == 0,
        );
        let mut progress = Progress::start(self.end - self.start)?;
        let mut time: i64 = 0;
        // The fixed-step rain interpolation clock in hours, as on the hybrid path.
        let mut rain_hours = 0.0_f64;
        // The hour of the day a restart file records (`restart_output::DayClock`).
        let mut day_clock = DayClock::new(self.start);
        let mut step_seconds = Vec::with_capacity(times.len());
        let mut computation_times = vec![self.start];
        let mut state_fresh_at_time: i64 = 0;
        let mut prev_discharge_for_withdrawal: Vec<f64> = Vec::new();
        let mut last_step_withdrew = false;

        for output_time in times.iter().copied().chain(tail) {
            let base_output = output_time <= base_end;
            let target = output_time - self.start;
            while time < target {
                let step = base.min(target - time);
                let next = time + step;

                let mut uniform_rate = None;
                let has_sources = if let (Some(rain), Some(device)) =
                    (&self.precipitation, device_rain.as_mut())
                {
                    uniform_rate = Some(device.rate(
                        rain,
                        rain_hours,
                        rain_hours + step as f64 / 3600.0,
                        step as f64,
                    )?);
                    false
                } else if let Some(rain) = &self.precipitation {
                    let state = rain_state.as_mut().ok_or("rain state missing")?;
                    rain.step_rates(
                        0,
                        state,
                        rain_hours,
                        rain_hours + step as f64 / 3600.0,
                        step as f64,
                        &mut sources,
                    )?;
                    let span = step as f64 / 3600.0 * 3600.0;
                    for (depth, &rate) in rain_step_depth.iter_mut().zip(&sources) {
                        *depth = rate * span;
                    }
                    if !gridded {
                        if let Some(l) = &mut loss {
                            l.route_trial_in(rain_workers(), step as f64, &mut sources)?;
                        }
                        for (rate, cell) in sources.iter_mut().zip(&mesh.cells) {
                            if !rate.is_finite() || *rate < 0.0 {
                                return Err(
                                    "rainfall requires finite nonnegative rates in ft/s".into()
                                );
                            }
                            *rate *= f64::from(cell.surface_area);
                        }
                    }
                    true
                } else {
                    false
                };

                let withdrawing = has_withdrawing_flow(bc, next as f64, None);
                if withdrawing {
                    if state_fresh_at_time != time {
                        session
                            .read_state(Some(&mut state.stage), Some(&mut state.discharge))
                            .map_err(|e| {
                                format!("{:?} withdrawal readback at t={time} s: {e}", area.name)
                            })?;
                        state_fresh_at_time = time;
                    }
                    prev_discharge_for_withdrawal.clone_from(&state.discharge);
                }
                last_line_stages_before.clone_from(&flow_stages);
                last_face_stages_before.clone_from(&flow_face_stages);
                collect_step_bcs(
                    area,
                    bc,
                    &mut flow_stages,
                    &mut flow_face_stages,
                    &state.stage,
                    next as f64,
                    None,
                    &mut stage_bcs,
                    &mut flux_bcs,
                    &mut nd_bcs,
                )?;
                if withdrawing {
                    apply_withdrawal_limits(
                        area,
                        bc,
                        next as f64,
                        None,
                        step as f64,
                        &state.stage,
                        &state.discharge,
                        &mut flux_bcs,
                    );
                }
                last_step_withdrew = withdrawing;

                let step_in = DwVramStepInput {
                    dt: step as f64,
                    theta: setup.step.theta,
                    stage_tolerance: setup.step.stage_tolerance,
                    volume_tolerance: setup.step.volume_tolerance,
                    max_iterations: setup.step.max_iterations,
                    stage_faces: &stage_bcs,
                    flux_faces: &flux_bcs,
                    normal_depth_faces: &nd_bcs,
                    source_rates: has_sources.then_some(sources.as_slice()),
                    uniform_rain_rate: uniform_rate,
                };
                if let Some(links) = &connections {
                    links.check_reads(area, (next as f64 / 3600.0) as f32)?;
                }
                let step_out = if gridded {
                    session
                        .inner
                        .step_gridded(&step_in)
                        .map_err(|e| e.to_string())
                } else {
                    session.step(&step_in)
                }
                .map_err(|e| format!("{:?} at t={next} s: {e}", area.name))?;

                if let (Some(device), Some(rate)) = (device_rain.as_mut(), uniform_rate) {
                    device.total_depth += rate * (step as f64 / 3600.0 * 3600.0);
                    volume.source_volume += step_out.source_vol;
                } else if !gridded && let Some(l) = &mut loss {
                    l.accept_trial();
                }
                if has_sources {
                    for (total, depth) in rain_total_depth.iter_mut().zip(&rain_step_depth) {
                        *total += depth;
                    }
                    volume.source_volume += if gridded {
                        step_out.source_vol
                    } else {
                        sources.iter().sum::<f64>() * step as f64
                    };
                }
                // Stage and normal-depth boundary volumes of this step, accumulated on the
                // device at every accepted step (theta-weighted, as the host tally books).
                volume.flux_in += step_out.boundary_vol_in;
                volume.flux_out += step_out.boundary_vol_out;
                // Tally prescribed Flow BC inflow volume directly on CPU (O(num_flow_lines),
                // zero readback), from the prescribed ordinate as the host tally does. A
                // withdrawing line (negative ordinate) is booked nowhere, as native does.
                for line in bc {
                    if let BoundaryKind::Flow { series, .. } = &line.kind {
                        let sampled = series.at(next as f64);
                        if sampled < 0.0 {
                            continue;
                        }
                        volume.flux_in += sampled * step as f64;
                    }
                }

                last_diag = iteration_from_vram(&step_out);
                output.iterations.push(last_diag);
                if let Some(summary) = &mut output.summary
                    && let Ok(cell) = usize::try_from(last_diag.correction.1)
                {
                    summary.last_iteration[cell] += 1;
                    if last_diag.status < 0 {
                        summary.cumulative_iteration[cell] += 1;
                    }
                }

                time = next;
                let solved = last_diag.correction.1 >= 0;
                session.update_envelope(time as f64, solved)?;
                if let Some(check) = &mut velocity_check {
                    check.step(
                        &mut session,
                        &last_line_stages_before,
                        &last_face_stages_before,
                        time as f64,
                        step as f64,
                        setup.step.theta * step as f64,
                        last_step_withdrew.then_some(prev_discharge_for_withdrawal.as_slice()),
                        solved,
                        &area.name,
                    )?;
                }
                if let Some(links) = &mut connections {
                    links.refresh(&mut session)?;
                    links.record(area, (time as f64 / 3600.0) as f32)?;
                }
                rain_hours += step as f64 / 3600.0;
                day_clock.advance(step as f64 / 3600.0);
                last_step_seconds = step as f64;
                accepted_step_seconds = step as f64;
                computation_times.push(self.start + time);
                progress.step(time as f64 / 3600.0, step as f64);
                if let Some(regions) = &mut regions {
                    regions.step(&mut session, step as f64 / 3600.0)?;
                }

                let need_first_main = output.iterations.len() == 2;
                let need_hydro = time < target && hydrograph_due(time);
                if need_first_main || need_hydro {
                    session
                        .read_state(Some(&mut state.stage), Some(&mut state.discharge))
                        .map_err(|e| format!("{:?} readback at t={time} s: {e}", area.name))?;
                    state_fresh_at_time = time;
                    replay_last_step_forcing(
                        &mut session,
                        &mut forcing,
                        &mut prev_stage_buf,
                        &last_line_stages_before,
                        &last_face_stages_before,
                        time as f64,
                        last_step_seconds,
                        setup.step.theta * last_step_seconds,
                        last_step_withdrew.then_some(prev_discharge_for_withdrawal.as_slice()),
                        &area.name,
                    )?;
                    if need_first_main {
                        record_summary_snapshot(
                            area,
                            &forcing,
                            &state,
                            last_diag,
                            &mut output,
                            &mut velocity_envelope_started,
                            time as f64,
                            restarted,
                        );
                    }
                    if need_hydro {
                        record_output_row(
                            area,
                            &forcing,
                            &state,
                            loss.as_ref(),
                            self.precipitation
                                .as_ref()
                                .map(|_| rain_total_depth.as_slice()),
                            self.precipitation_group,
                            start_row,
                            false,
                            boundary_flows_at_start,
                            last_step_seconds,
                            &mut output,
                            false,
                            true,
                        )?;
                        crate::hydro::publish(&area.name, &output, None)?;
                        if let Some(regions) = &mut regions {
                            regions.write(&mut session, 1, rain_hours, area, &state.stage)?;
                        }
                    }
                }
                // A restart write: the state read back at the save, under the forcing its step
                // left, with the host's clock words (a fixed-step file records the base step after
                // the save, at the window's end as well). The fresh-state marker is left alone so
                // the output-interval readback below still records its summary snapshot.
                if self
                    .restart_targets
                    .iter()
                    .any(|target| target.elapsed_seconds == time)
                {
                    if state_fresh_at_time != time {
                        session
                            .read_state(Some(&mut state.stage), Some(&mut state.discharge))
                            .map_err(|e| {
                                format!("{:?} restart readback at t={time} s: {e}", area.name)
                            })?;
                        replay_last_step_forcing(
                            &mut session,
                            &mut forcing,
                            &mut prev_stage_buf,
                            &last_line_stages_before,
                            &last_face_stages_before,
                            time as f64,
                            last_step_seconds,
                            setup.step.theta * last_step_seconds,
                            last_step_withdrew.then_some(prev_discharge_for_withdrawal.as_slice()),
                            &area.name,
                        )?;
                    }
                    output.restart_checkpoints.push(super::checkpoint_of(
                        mesh,
                        &forcing,
                        &state,
                        CheckpointClock {
                            elapsed_hours: rain_hours,
                            following_hours: rain_hours + base as f64 / 3600.0,
                            clock_hours: day_clock.hours(),
                        },
                    ));
                }
            }

            // Output interval reached: read back from VRAM once (unless already fresh at this time).
            if state_fresh_at_time != time {
                session
                    .read_state(Some(&mut state.stage), Some(&mut state.discharge))
                    .map_err(|e| format!("{:?} readback at t={time} s: {e}", area.name))?;
                state_fresh_at_time = time;
                if time > 0 {
                    replay_last_step_forcing(
                        &mut session,
                        &mut forcing,
                        &mut prev_stage_buf,
                        &last_line_stages_before,
                        &last_face_stages_before,
                        time as f64,
                        last_step_seconds,
                        setup.step.theta * last_step_seconds,
                        last_step_withdrew.then_some(prev_discharge_for_withdrawal.as_slice()),
                        &area.name,
                    )?;
                    record_summary_snapshot(
                        area,
                        &forcing,
                        &state,
                        last_diag,
                        &mut output,
                        &mut velocity_envelope_started,
                        time as f64,
                        restarted,
                    );
                }
            }
            if !envelope_only && gridded {
                DeviceRain::sync_loss(
                    &mut session,
                    loss.as_mut(),
                    mesh.physical_cell_count,
                    &area.name,
                )?;
            } else if !envelope_only && let Some(device) = &device_rain {
                device.sync(
                    &mut session,
                    loss.as_mut(),
                    &mut rain_total_depth,
                    &area.name,
                )?;
            }
            record_output_row(
                area,
                &forcing,
                &state,
                loss.as_ref(),
                self.precipitation
                    .as_ref()
                    .map(|_| rain_total_depth.as_slice()),
                self.precipitation_group,
                start_row,
                unstepped_first_row && time == 0,
                boundary_flows_at_start,
                last_step_seconds,
                &mut output,
                base_output,
                hydrograph_due(time),
            )?;
            crate::hydro::publish(&area.name, &output, None)?;
            if !base_output {
                break;
            }
            if let Some(regions) = &mut regions {
                regions.write(&mut session, 0, rain_hours, area, &state.stage)?;
                if hydrograph_due(time) {
                    regions.write(&mut session, 1, rain_hours, area, &state.stage)?;
                }
            }
            step_seconds.push(accepted_step_seconds as f32);
        }

        progress.finish();
        merge_envelopes_checked(&mut session, velocity_check.as_ref(), &mut output)?;
        print_vram_hierarchy_summary();
        let end_storage = storage_of(area, &state.stage);
        output.volume_accounting = volume.finish(end_storage);
        output.split_volume = [
            volume.flux_in,
            volume.flux_out,
            volume.internal_inflow,
            volume.internal_outflow,
        ]
        .map(|v| (v / VolumeTally::FT3_PER_ACRE_FOOT) as f32);
        output.external_volume = [
            volume.initial_storage,
            end_storage,
            volume.flux_in,
            volume.flux_out,
        ];

        Ok(Some(Output {
            times,
            computation_times,
            step_seconds,
            storage_connection: Vec::new(),
            mesh_links: Vec::new(),
            mesh_link_steps: Vec::new(),
            same_mesh_steps: connections.map(|links| links.rows).unwrap_or_default(),
            pool_results: None,
            areas: vec![output],
            calibration_regions: regions.map(|regions| regions.run.finish()),
        }))
    }

    /// Attempt to run a standalone single-area Courant-stepping 2D DW plan in GPU VRAM.
    ///
    /// The step ladder, output-row schedules and rain/loss stepping follow the host
    /// Courant driver (`run_native_courant`) for one area; the ladder is driven by the
    /// device per-step maximum face Courant number. State is read back only where a
    /// record needs it (output, hydrograph and adaptive rows, plus the first modeled
    /// step), as the fixed-step driver does: the readback replays the last step's
    /// boundary forcing on the host, volume accounting books the device boundary
    /// volumes plus the prescribed flow ordinates, and the per-face Courant envelope is
    /// sampled at those readbacks (the step's own maximum face is still recorded from the
    /// device scalar every step; the water-surface and face-velocity envelopes are folded on
    /// the device every step). Returns `Ok(None)` for
    /// the same non-qualifying forms as
    /// [`Self::try_run_fixed_step_vram`], with a Courant clock required instead of refused.
    // The `ensure_fresh` macro's freshness assignment is not read before the next
    // device step overwrites it at some record sites; that is the intended state flow.
    #[allow(unused_assignments)]
    pub(crate) fn try_run_courant_vram(
        &self,
        hydrograph_seconds: i64,
        profile_interval: i64,
        allow_short_step: bool,
        envelope_only: bool,
    ) -> Result<Option<CourantOutput>, String> {
        if let Some(reason) = self.vram_disqualifier(true) {
            return Err(vram_unavailable(&reason));
        }
        let settings = self
            .native_courant
            .ok_or("the plan does not select Courant stepping")?;
        self.courant_connection_refusal_without_same_mesh()?;
        let accept_native = crate::adaptive::courant_accept_native_from_env()?;
        let mut clock = NativeStepController::with_ladder(
            settings,
            self.base_step_seconds,
            self.output_seconds,
            self.rules,
            accept_native,
        )?;
        let span = self.end - self.start;
        let end_ticks = clock
            .ticks(span)
            .ok_or("the simulation window is off the Courant step grid")?;
        // Restart writes, at ticks on the largest step, as the host Courant driver takes them.
        let restart_ticks = self
            .restart_targets
            .iter()
            .map(|target| clock.ticks(target.elapsed_seconds))
            .collect::<Option<Vec<_>>>()
            .ok_or("a restart write time is off the Courant step grid")?;
        let mut day_clock = DayClock::new(self.start);
        if hydrograph_seconds <= 0 || span % hydrograph_seconds != 0 {
            return Err("the hydrograph interval must divide the simulation window".into());
        }
        if profile_interval <= 0 || span % profile_interval != 0 {
            return Err(
                "the instantaneous profile interval must divide the simulation window".into(),
            );
        }
        let times = axis(self.start, self.end, self.output_seconds)?;
        let base_ticks = times
            .iter()
            .map(|&t| clock.ticks(t - self.start))
            .collect::<Option<Vec<_>>>()
            .ok_or("base output instants are off the Courant step grid")?;
        let instants: Vec<i64> = (0..=span / hydrograph_seconds)
            .map(|k| k * hydrograph_seconds)
            .collect();
        let profile_instants: Vec<i64> = (0..=span / profile_interval)
            .map(|k| k * profile_interval)
            .collect();
        let mut hydrograph_rows = AdaptiveSchedule::new(hydrograph_seconds);
        let mut profile_rows = AdaptiveSchedule::new(profile_interval);

        let area = &self.geometry.areas[0];
        let mesh = &area.mesh;
        let opts = *gpu_amg_options();
        let setup = &self.areas[0];
        let bc = &self.boundaries[0];
        let initial_stage = self.vram_initial_stage()?;
        let restarted = self.restart.is_some();
        let (mut session, mut device_rain, gridded) =
            self.rain_session(area, &initial_stage, opts)?;

        let mut forcing = FaceForcing::new(area, bc)?.with_theta(setup.step.theta);
        let mut flow_stages: Vec<Option<f32>> = vec![None; bc.len()];
        let mut flow_face_stages: Vec<f32> =
            mesh.faces.iter().map(|f| f.minimum_elevation).collect();
        let mut stage_bcs: Vec<CudaDwStageBc> = Vec::new();
        let mut flux_bcs: Vec<CudaDwFluxBc> = Vec::new();
        let mut nd_bcs: Vec<CudaDwNormalDepthBc> = Vec::new();
        let mut sources = vec![0.0; mesh.physical_cell_count];
        let mut loss = self.infiltration[0].as_deref().map(InfiltrationLoss::state);
        // The device checkpoints carry no loss trailer (`super::checkpoint_of`), so a restart
        // write beside a loss layer stays on the host solver.
        if loss.is_some() && !self.restart_targets.is_empty() {
            return Err(format!(
                "{:?} restart.write_2d_scope: the VRAM-resident backend does not write the \
                 infiltration loss state of a restart file; use a host solver",
                area.name
            ));
        }
        let mut rain_state = self.precipitation.as_ref().map(|rain| rain.state(0));
        let mut rain_step_depth = vec![0.0; mesh.physical_cell_count];
        let mut rain_total_depth = vec![0.0; mesh.physical_cell_count];
        let start_row = RowStart::of(self, setup.warm_seconds, false);
        let mut state = Step {
            stage: initial_stage,
            discharge: vec![0.0; mesh.faces.len()],
            iterations: 0,
            maximum_volume_residual: 0.0,
        };
        let mut output =
            AreaOutput::new(mesh, bc, if envelope_only { 0 } else { times.len() }, true);
        output.envelope_only = envelope_only;
        let mut velocity_envelope_started = vec![false; mesh.faces.len()];
        let mut volume = VolumeTally {
            rain_area: self.precipitation.as_ref().map(|_| {
                mesh.cells[..mesh.physical_cell_count]
                    .iter()
                    .map(|cell| f64::from(cell.surface_area))
                    .sum()
            }),
            ..VolumeTally::default()
        };
        let mut last_diag = AreaIteration::default();
        let mut last_step_seconds = setup.step.seconds;
        // Deferred-readback state, as the fixed-step driver holds it: snapshots of the
        // flow-stage state from before the last device step (for its forcing replay),
        // whether the host state matches the device, and the last step's end time.
        let mut last_line_stages_before: Vec<Option<f32>> = vec![None; bc.len()];
        let mut last_face_stages_before: Vec<f32> = flow_face_stages.clone();
        let mut prev_stage_buf = vec![0.0; mesh.physical_cell_count];
        let has_flow_bc = bc
            .iter()
            .any(|line| matches!(line.kind, BoundaryKind::Flow { .. }));
        let mut state_fresh = true;
        let mut last_step_end_seconds = 0.0_f64;
        let mut prev_discharge_for_withdrawal: Vec<f64> = Vec::new();
        let mut last_step_withdrew = false;

        // Warm-up on the capped warm step, with host forcing kept in step (read back
        // every warm-up step, as the host driver holds the state).
        let warm_step = setup.warm_step_seconds.min(clock.next_seconds());
        // A restart or a prior water surface starts as it is, without the area warm-up (the
        // host start).
        let warm_steps = if self.skips_area_warmup() {
            0
        } else {
            super::area_warmup_steps(setup.warm_seconds, warm_step)
        };
        let ramp_hours = (setup.warm_seconds as f64 * setup.ramp_fraction / 3600.0) as f32;
        forcing.update(&state.stage, 0.0, 1.0)?;
        // Under FAST_UNSTEADY_GPU_VRAM_ACTIVE the per-step host forcing update in
        // this warm-up loop is skipped: `collect_step_bcs` below recomputes every
        // descriptor the device step consumes from the boundary series and the
        // read-back stage, never from `forcing`. One update at the final weight
        // after the loop restores the host forcing state the records read.
        let mut last_weight = 1.0_f32;
        for step in 1..=warm_steps {
            last_step_seconds = warm_step;
            let weight = if ramp_hours > 0.0 {
                let elapsed_hours = step as f64 * warm_step / 3600.0;
                ((elapsed_hours / f64::from(ramp_hours)) as f32).min(1.0)
            } else {
                1.0
            };
            last_weight = weight;
            if !opts.vram_active {
                forcing.update_with_ramp(
                    &state.stage,
                    0.0,
                    1.0,
                    Some(weight),
                    setup.step.theta * warm_step,
                    &[],
                )?;
                forcing.limit_withdrawals(&state.discharge, warm_step);
            }
            collect_step_bcs(
                area,
                bc,
                &mut flow_stages,
                &mut flow_face_stages,
                &state.stage,
                0.0,
                Some(weight),
                &mut stage_bcs,
                &mut flux_bcs,
                &mut nd_bcs,
            )?;
            if has_withdrawing_flow(bc, 0.0, Some(weight)) {
                apply_withdrawal_limits(
                    area,
                    bc,
                    0.0,
                    Some(weight),
                    setup.warm_step_seconds,
                    &state.stage,
                    &state.discharge,
                    &mut flux_bcs,
                );
            }
            let step_in = DwVramStepInput {
                dt: warm_step,
                theta: setup.step.theta,
                stage_tolerance: setup.step.stage_tolerance,
                volume_tolerance: setup.step.volume_tolerance,
                max_iterations: setup.step.max_iterations,
                stage_faces: &stage_bcs,
                flux_faces: &flux_bcs,
                normal_depth_faces: &nd_bcs,
                source_rates: None,
                uniform_rain_rate: None,
            };
            let step_out = session
                .step(&step_in)
                .map_err(|e| format!("{:?} warmup step {step}: {e}", area.name))?;
            session
                .read_state(Some(&mut state.stage), Some(&mut state.discharge))
                .map_err(|e| format!("{:?} warmup readback {step}: {e}", area.name))?;
            forcing.accept_flow_stages();
            last_diag = iteration_from_vram(&step_out);
        }
        if opts.vram_active && warm_steps > 0 {
            forcing.update_with_ramp(
                &state.stage,
                0.0,
                1.0,
                Some(last_weight),
                setup.step.theta * warm_step,
                &[],
            )?;
            forcing.limit_withdrawals(&state.discharge, warm_step);
            forcing.accept_flow_stages();
        }
        output.iterations.push(last_diag);
        volume.initial_storage = storage_of(area, &state.stage);
        record_summary_snapshot(
            area,
            &forcing,
            &state,
            last_diag,
            &mut output,
            &mut velocity_envelope_started,
            0.0,
            restarted,
        );
        session.start_envelope(output.summary.is_some(), 0.0)?;
        let mut velocity_check = VelocityEnvelopeCheck::start(
            area,
            bc,
            &state,
            setup.step.theta,
            output.summary.is_some(),
        )?;

        let mut out = CourantOutput {
            base_times: Vec::with_capacity(times.len()),
            base_rows: Vec::with_capacity(times.len()),
            base_steps: Vec::with_capacity(times.len()),
            computation_seconds: vec![0.0],
            computation_days: vec![self.start_day()],
            courant: vec![(0.0, 0, -1)],
            hydrograph_times: Vec::with_capacity(instants.len()),
            hydrograph_rows: Vec::with_capacity(instants.len()),
            adaptive_rows: Vec::new(),
            adaptive_seconds: Vec::new(),
            adaptive_days: Vec::new(),
            adaptive_steps: Vec::new(),
            profile_seconds: Vec::new(),
            profile_days: Vec::new(),
            profile_steps: Vec::new(),
            short_steps: 0,
            face_courant: vec![(vec![0.0; mesh.faces.len()], vec![0.0; mesh.faces.len()])],
            areas: Vec::new(),
            calibration_regions: None,
            multirate_stats: None,
            same_mesh_steps: Vec::new(),
        };
        // Slot 0 is the Base Output block and slot 1 the DSS Adaptive Hydrograph Output
        // block, as on the host Courant driver.
        let mut regions = match &self.calibration {
            Some(calibration) => Some(VramRegions::start(
                calibration,
                &mut session,
                mesh.physical_cell_count,
            )?),
            None => None,
        };
        let mut area_courant: (f32, i32) = (0.0, 0);
        let mut ticks: i64 = 0;
        let mut hours = 0.0_f64;
        let mut row = 0_usize;
        let mut accepted_step = clock.next_seconds() as f32;
        let mut next_instant = 0_usize;
        let mut next_profile = 0_usize;
        let mut adaptive_written = vec![true];
        let mut recorded_at: i64 = 0;
        // With the switch off: the time (seconds) and computation row of the last recorded
        // adaptive row, and the step just taken (hours; none before the first step).
        let mut last_adaptive = (0.0_f64, 0_usize);
        let mut taken_hours: Option<f64> = None;

        let unstepped_first_row = super::first_row_at_cell_stages(
            true,
            false,
            warm_steps > 0,
            false,
            self.plan_warmup_count == 0 && setup.warm_seconds == 0,
        );
        record_adaptive_vram(
            area,
            &forcing,
            &state,
            loss.as_ref(),
            self.precipitation
                .as_ref()
                .map(|_| rain_total_depth.as_slice()),
            self.precipitation_group,
            start_row,
            unstepped_first_row,
            last_step_seconds,
            &mut output,
            area_courant,
        )?;
        copy_adaptive_to_fixed_vram(&mut output, 0);
        crate::hydro::publish(&area.name, &output, None)?;
        if let Some(regions) = &mut regions {
            // Only the adaptive block here: the Base Output row at time zero comes from the loop.
            regions.write(&mut session, 1, 0.0, area, &state.stage)?;
        }
        let start_day = self.start_day();
        push_adaptive_row(&mut out, 0, 0.0, start_day, clock.next_seconds() as f32);
        push_profile_row(&mut out, 0.0, start_day, clock.next_seconds() as f32);
        out.hydrograph_times.push(self.start);
        out.hydrograph_rows.push(0);
        next_instant += 1;
        next_profile += 1;

        // Read the device state back and rebuild the last step's host forcing, then
        // sample the host envelopes (per-face Courant record and summary snapshot) at
        // this state, as the per-step driver did at every step. A no-op when fresh.
        macro_rules! ensure_fresh {
            () => {
                if !state_fresh {
                    session
                        .read_state(Some(&mut state.stage), Some(&mut state.discharge))
                        .map_err(|e| {
                            format!(
                                "{:?} readback at t={last_step_end_seconds} s: {e}",
                                area.name
                            )
                        })?;
                    replay_last_step_forcing(
                        &mut session,
                        &mut forcing,
                        &mut prev_stage_buf,
                        &last_line_stages_before,
                        &last_face_stages_before,
                        last_step_end_seconds,
                        last_step_seconds,
                        setup.step.theta * last_step_seconds,
                        last_step_withdrew.then_some(prev_discharge_for_withdrawal.as_slice()),
                        &area.name,
                    )?;
                    {
                        let day = ((last_step_end_seconds / 3600.0) as f32) / 24.0;
                        let (values, days) = &mut out.face_courant[0];
                        let corrections = self.corrections;
                        forcing.visit_face_courants(
                            last_step_seconds,
                            &state.discharge,
                            self.rules.courant_velocity.then_some(&state.stage[..]),
                            1.0,
                            |face, courant| {
                                crate::corrections::update_face_courant(
                                    &mut values[face],
                                    &mut days[face],
                                    courant as f32,
                                    day,
                                    corrections,
                                );
                            },
                        );
                    }
                    record_summary_snapshot(
                        area,
                        &forcing,
                        &state,
                        last_diag,
                        &mut output,
                        &mut velocity_envelope_started,
                        last_step_end_seconds,
                        restarted,
                    );
                    state_fresh = true;
                }
            };
        }

        let mut progress = Progress::start(span)?;
        for (&output_time, &target) in times.iter().zip(&base_ticks) {
            while ticks < target {
                if accept_native && let Err(stop) = short_step_check(hours, clock.next_seconds()) {
                    if !allow_short_step {
                        return Err(stop);
                    }
                    out.short_steps += 1;
                }
                let predicted = clock.predicted_hours();
                let step = clock_step(&clock, ticks, hours, target, end_ticks, span);
                let next = step.end;
                if next > target {
                    return Err("a Courant step crosses a base-output instant".into());
                }
                let next_hours = step.end_hours;
                let step_seconds = step.seconds;
                let t0 = hours * 3600.0;
                let t1 = next_hours * 3600.0;
                let (inside, on_end) = instants_in_step(&clock, &instants, &mut next_instant, next);
                let (profile_inside, profile_on_end) =
                    instants_in_step(&clock, &profile_instants, &mut next_profile, next);
                if accept_native {
                    let needs_start = inside.iter().any(|&instant| {
                        let at = instant as f64;
                        at - t0 <= HYDROGRAPH_SNAP_SECONDS || t1 - at > HYDROGRAPH_SNAP_SECONDS
                    });
                    if needs_start && recorded_at != ticks {
                        ensure_fresh!();
                        record_adaptive_vram(
                            area,
                            &forcing,
                            &state,
                            loss.as_ref(),
                            self.precipitation
                                .as_ref()
                                .map(|_| rain_total_depth.as_slice()),
                            self.precipitation_group,
                            start_row,
                            false,
                            last_step_seconds,
                            &mut output,
                            area_courant,
                        )?;
                        adaptive_written.push(false);
                        recorded_at = ticks;
                    }
                } else {
                    let writes_start = |instant: &i64| {
                        writes_start_row(*instant as f64, t0, t1, taken_hours, predicted)
                    };
                    if inside.iter().any(writes_start) {
                        ensure_fresh!();
                        record_adaptive_vram(
                            area,
                            &forcing,
                            &state,
                            loss.as_ref(),
                            self.precipitation
                                .as_ref()
                                .map(|_| rain_total_depth.as_slice()),
                            self.precipitation_group,
                            start_row,
                            false,
                            last_step_seconds,
                            &mut output,
                            area_courant,
                        )?;
                        if let Some(regions) = &mut regions {
                            regions.write(&mut session, 1, hours, area, &state.stage)?;
                        }
                        push_adaptive_row(&mut out, row, t0, hours / 24.0, accepted_step);
                        last_adaptive = (t0, row);
                    }
                    if profile_inside.iter().any(writes_start) {
                        push_profile_row(&mut out, t0, hours / 24.0, accepted_step);
                    }
                }
                let (lower, lower_row) = if accept_native {
                    (t0, row)
                } else {
                    last_adaptive
                };

                let mut uniform_rate = None;
                let has_sources = if let (Some(rain), Some(device)) =
                    (&self.precipitation, device_rain.as_mut())
                {
                    uniform_rate = Some(device.rate(rain, hours, next_hours, step_seconds)?);
                    false
                } else if let Some(rain) = &self.precipitation {
                    let rain_state = rain_state.as_mut().ok_or("rain state missing")?;
                    rain.step_rates(0, rain_state, hours, next_hours, step_seconds, &mut sources)?;
                    let span_seconds = (next_hours - hours) * 3600.0;
                    for (depth, &rate) in rain_step_depth.iter_mut().zip(&sources) {
                        *depth = rate * span_seconds;
                    }
                    if !gridded {
                        if let Some(l) = &mut loss {
                            l.route_trial_in(rain_workers(), step_seconds, &mut sources)?;
                        }
                        for (rate, cell) in sources.iter_mut().zip(&mesh.cells) {
                            if !rate.is_finite() || *rate < 0.0 {
                                return Err("rainfall requires finite nonnegative rates".into());
                            }
                            *rate *= f64::from(cell.surface_area);
                        }
                    }
                    true
                } else {
                    false
                };

                // No host forcing update or state readback for this step: the
                // boundary descriptors are evaluated from the last read-back stage
                // (the stage and normal-depth descriptors do not use it; an imposed
                // flow is distributed at it, as the fixed-step driver does between
                // output intervals), and the host forcing of the step is rebuilt by
                // replay when a record next needs it.
                let withdrawing = has_withdrawing_flow(bc, t1, None);
                if withdrawing {
                    if !state_fresh {
                        session
                            .read_state(Some(&mut state.stage), Some(&mut state.discharge))
                            .map_err(|e| {
                                format!("{:?} withdrawal readback at t={t0} s: {e}", area.name)
                            })?;
                    }
                    prev_discharge_for_withdrawal.clone_from(&state.discharge);
                }
                last_line_stages_before.clone_from(&flow_stages);
                if has_flow_bc {
                    last_face_stages_before.clone_from(&flow_face_stages);
                }
                collect_step_bcs(
                    area,
                    bc,
                    &mut flow_stages,
                    &mut flow_face_stages,
                    &state.stage,
                    t1,
                    None,
                    &mut stage_bcs,
                    &mut flux_bcs,
                    &mut nd_bcs,
                )?;
                if withdrawing {
                    apply_withdrawal_limits(
                        area,
                        bc,
                        t1,
                        None,
                        step_seconds,
                        &state.stage,
                        &state.discharge,
                        &mut flux_bcs,
                    );
                }
                last_step_withdrew = withdrawing;
                let step_in = DwVramStepInput {
                    dt: step_seconds,
                    theta: setup.step.theta,
                    stage_tolerance: setup.step.stage_tolerance,
                    volume_tolerance: setup.step.volume_tolerance,
                    max_iterations: setup.step.max_iterations,
                    stage_faces: &stage_bcs,
                    flux_faces: &flux_bcs,
                    normal_depth_faces: &nd_bcs,
                    source_rates: has_sources.then_some(sources.as_slice()),
                    uniform_rain_rate: uniform_rate,
                };
                let step_out = if gridded {
                    session
                        .inner
                        .step_gridded(&step_in)
                        .map_err(|e| e.to_string())
                } else {
                    session.step(&step_in)
                }
                .map_err(|e| format!("{:?} at t={t1} s: {e}", area.name))?;
                state_fresh = false;
                last_step_end_seconds = t1;
                // A step whose iteration record names a correction cell (see
                // `iteration_from_vram`) can set a Minimum Face Velocity record.
                let solved = step_out.max_corr_cell >= 0;
                session.update_envelope(t1, solved)?;
                if let Some(check) = &mut velocity_check {
                    check.step(
                        &mut session,
                        &last_line_stages_before,
                        &last_face_stages_before,
                        t1,
                        step_seconds,
                        setup.step.theta * step_seconds,
                        withdrawing.then_some(prev_discharge_for_withdrawal.as_slice()),
                        solved,
                        &area.name,
                    )?;
                }

                // The ladder and the reported step Courant take the device maximum;
                // that face's Courant record is updated from the device scalar now,
                // the full per-face record is sampled at readbacks (`ensure_fresh`).
                let day = (next_hours as f32) / 24.0;
                let device_face = step_out.max_courant_face;
                let device_value = step_out.max_courant as f32;
                if device_face >= 0 {
                    let face = device_face as usize;
                    let (values, days) = &mut out.face_courant[0];
                    crate::corrections::update_face_courant(
                        &mut values[face],
                        &mut days[face],
                        device_value,
                        day,
                        self.corrections,
                    );
                }
                area_courant = (device_value, device_face.max(0));
                let step_courant: StepCourant = if device_face >= 0 {
                    (device_value, 1, device_face)
                } else {
                    (0.0, 0, -1)
                };
                clock.accept(next, f64::from(step_courant.0));
                // Volume accounting from the device tally, as the fixed-step driver
                // books it: theta-weighted stage / normal-depth boundary volumes
                // from the device, imposed-flow inflow from its prescribed ordinate
                // (a withdrawing line is booked nowhere), plus the source volume.
                volume.flux_in += step_out.boundary_vol_in;
                volume.flux_out += step_out.boundary_vol_out;
                for line in bc {
                    if let BoundaryKind::Flow { series, .. } = &line.kind {
                        let sampled = series.at(t1);
                        if sampled >= 0.0 {
                            volume.flux_in += sampled * step_seconds;
                        }
                    }
                }
                if has_sources {
                    volume.source_volume += if gridded {
                        step_out.source_vol
                    } else {
                        sources.iter().sum::<f64>() * step_seconds
                    };
                    for (total, depth) in rain_total_depth.iter_mut().zip(&rain_step_depth) {
                        *total += depth;
                    }
                }
                if let (Some(device), Some(rate)) = (device_rain.as_mut(), uniform_rate) {
                    device.total_depth += rate * ((next_hours - hours) * 3600.0);
                    volume.source_volume += step_out.source_vol;
                } else if !gridded && let Some(l) = &mut loss {
                    l.accept_trial();
                }
                if let Some(regions) = &mut regions {
                    regions.step(&mut session, step.hours)?;
                }
                last_diag = iteration_from_vram(&step_out);
                output.iterations.push(last_diag);
                if let Some(summary) = &mut output.summary
                    && let Ok(cell) = usize::try_from(last_diag.correction.1)
                {
                    summary.last_iteration[cell] += 1;
                    if last_diag.status < 0 {
                        summary.cumulative_iteration[cell] += 1;
                    }
                }
                ticks = next;
                hours = next_hours;
                accepted_step = step_seconds as f32;
                last_step_seconds = step_seconds;
                // The first modeled step seeds the summary envelopes (the snapshot
                // inside `ensure_fresh` keys on this being the second record), so it
                // is read back even when no row is due yet.
                if output.iterations.len() == 2 {
                    ensure_fresh!();
                }
                taken_hours = Some(step.hours);
                row += 1;
                progress.step(hours, step_seconds);
                day_clock.advance(step.hours);
                if restart_ticks.contains(&ticks) {
                    // A Courant file records the step the ladder takes next; the window's last
                    // file records none (the host Courant driver's checkpoint).
                    ensure_fresh!();
                    let following_hours = if ticks == end_ticks {
                        hours
                    } else {
                        hours + clock.next_hours()
                    };
                    output.restart_checkpoints.push(super::checkpoint_of(
                        mesh,
                        &forcing,
                        &state,
                        CheckpointClock {
                            elapsed_hours: hours,
                            following_hours,
                            clock_hours: day_clock.hours(),
                        },
                    ));
                }
                out.computation_seconds.push(t1);
                out.computation_days.push(hours / 24.0);
                out.courant.push(step_courant);

                if accept_native {
                    let writes_row = hydrograph_rows.writes_row(hours, step.hours, predicted);
                    if writes_row || !inside.is_empty() || on_end.is_some() {
                        ensure_fresh!();
                        record_adaptive_vram(
                            area,
                            &forcing,
                            &state,
                            loss.as_ref(),
                            self.precipitation
                                .as_ref()
                                .map(|_| rain_total_depth.as_slice()),
                            self.precipitation_group,
                            start_row,
                            false,
                            last_step_seconds,
                            &mut output,
                            area_courant,
                        )?;
                        adaptive_written.push(writes_row);
                        recorded_at = ticks;
                        if writes_row {
                            if let Some(regions) = &mut regions {
                                regions.write(&mut session, 1, hours, area, &state.stage)?;
                            }
                            push_adaptive_row(&mut out, row, t1, hours / 24.0, step_seconds as f32);
                        }
                    }
                    if profile_rows.writes_row(hours, step.hours, predicted) {
                        push_profile_row(&mut out, t1, hours / 24.0, step_seconds as f32);
                    }
                } else {
                    if !inside.is_empty() || on_end.is_some() {
                        ensure_fresh!();
                        record_adaptive_vram(
                            area,
                            &forcing,
                            &state,
                            loss.as_ref(),
                            self.precipitation
                                .as_ref()
                                .map(|_| rain_total_depth.as_slice()),
                            self.precipitation_group,
                            start_row,
                            false,
                            last_step_seconds,
                            &mut output,
                            area_courant,
                        )?;
                        if let Some(regions) = &mut regions {
                            regions.write(&mut session, 1, hours, area, &state.stage)?;
                        }
                        push_adaptive_row(&mut out, row, t1, hours / 24.0, step_seconds as f32);
                        last_adaptive = (t1, row);
                    }
                    if !profile_inside.is_empty() || profile_on_end.is_some() {
                        push_profile_row(&mut out, t1, hours / 24.0, step_seconds as f32);
                    }
                }
                for &instant in &inside {
                    let source_row = match fixed_source(instant as f64, lower, t1) {
                        FixedSource::Lower => {
                            copy_adaptive_to_fixed_vram(&mut output, 1);
                            lower_row
                        }
                        FixedSource::End => {
                            copy_adaptive_to_fixed_vram(&mut output, 0);
                            row
                        }
                        FixedSource::Between(weight) => {
                            interpolate_adaptive_to_fixed_vram(&mut output, weight);
                            if weight < 0.5 { lower_row } else { row }
                        }
                    };
                    out.hydrograph_times.push(self.start + instant);
                    out.hydrograph_rows.push(source_row);
                }
                if let Some(instant) = on_end {
                    copy_adaptive_to_fixed_vram(&mut output, 0);
                    out.hydrograph_times.push(self.start + instant);
                    out.hydrograph_rows.push(row);
                }
                crate::hydro::publish(&area.name, &output, None)?;
            }
            ensure_fresh!();
            if !envelope_only && gridded {
                DeviceRain::sync_loss(
                    &mut session,
                    loss.as_mut(),
                    mesh.physical_cell_count,
                    &area.name,
                )?;
            } else if !envelope_only && let Some(device) = &device_rain {
                device.sync(
                    &mut session,
                    loss.as_mut(),
                    &mut rain_total_depth,
                    &area.name,
                )?;
            }
            record_output_row(
                area,
                &forcing,
                &state,
                loss.as_ref(),
                self.precipitation
                    .as_ref()
                    .map(|_| rain_total_depth.as_slice()),
                self.precipitation_group,
                start_row,
                unstepped_first_row && row == 0,
                false,
                last_step_seconds,
                &mut output,
                true,
                false,
            )?;
            if let Some(last) = output.computations.last_mut() {
                last.courant = Some(area_courant);
            }
            if let Some(regions) = &mut regions {
                regions.write(&mut session, 0, hours, area, &state.stage)?;
            }
            out.base_times.push(output_time);
            out.base_rows.push(row);
            out.base_steps.push(accepted_step);
        }
        if adaptive_written.contains(&false) {
            keep_written_adaptive_vram(&mut output, &adaptive_written)?;
        }
        output.volume_accounting = volume.finish(storage_of(area, &state.stage));
        progress.finish();
        merge_envelopes_checked(&mut session, velocity_check.as_ref(), &mut output)?;
        out.calibration_regions = regions.map(|regions| regions.run.finish());
        if let Some(regions) = &out.calibration_regions {
            check_region_rows(regions, [out.base_times.len(), out.adaptive_days.len()])?;
        }
        print_vram_hierarchy_summary();
        out.areas = vec![output];
        Ok(Some(out))
    }
}

/// Record the current state as a DSS Adaptive Hydrograph Output row (the Courant driver's
/// counterpart of the host adaptive driver's row move).
#[allow(clippy::too_many_arguments)]
fn record_adaptive_vram(
    area: &FlowArea,
    forcing: &FaceForcing<'_>,
    state: &Step,
    loss: Option<&crate::infiltration::LossState<'_>>,
    rain_total: Option<&[f64]>,
    precipitation: bool,
    start_row: RowStart<'_>,
    unstepped: bool,
    last_step_seconds: f64,
    output: &mut AreaOutput,
    courant: (f32, i32),
) -> Result<(), String> {
    record_output_row(
        area,
        forcing,
        state,
        loss,
        rain_total,
        precipitation,
        start_row,
        unstepped,
        false,
        last_step_seconds,
        output,
        false,
        true,
    )?;
    let mut computation = output
        .hydrograph_computations
        .pop()
        .expect("record pushed a hydrograph row");
    computation.courant = Some(courant);
    output.adaptive_computations.push(computation);
    for line in &mut output.boundaries {
        let faces = line.face_ids.len();
        let total = line
            .hydrograph
            .total
            .pop()
            .expect("record pushed a boundary row");
        let at = line.hydrograph.stages.len() - faces;
        let stages = line.hydrograph.stages.split_off(at);
        let flows = line.hydrograph.flows.split_off(at);
        line.adaptive.total.push(total);
        line.adaptive.stages.extend(stages);
        line.adaptive.flows.extend(flows);
    }
    Ok(())
}

fn copy_adaptive_to_fixed_vram(output: &mut AreaOutput, back: usize) {
    let rows = output.adaptive_computations.len();
    assert!(rows > back, "an adaptive row precedes the fixed row");
    let computation = output.adaptive_computations[rows - 1 - back];
    output.hydrograph_computations.push(computation);
    for line in &mut output.boundaries {
        let faces = line.face_ids.len();
        let total = line.adaptive.total[line.adaptive.total.len() - 1 - back];
        let end = line.adaptive.stages.len() - back * faces;
        let at = end - faces;
        line.hydrograph.total.push(total);
        line.hydrograph
            .stages
            .extend_from_slice(&line.adaptive.stages[at..end]);
        line.hydrograph
            .flows
            .extend_from_slice(&line.adaptive.flows[at..end]);
    }
}

fn interpolate_adaptive_to_fixed_vram(output: &mut AreaOutput, weight: f64) {
    let lerp = |lo: f32, hi: f32| ((1.0 - weight) * f64::from(lo) + weight * f64::from(hi)) as f32;
    let rows = output.adaptive_computations.len();
    let computation: AreaComputation =
        output.adaptive_computations[if weight < 0.5 { rows - 2 } else { rows - 1 }];
    output.hydrograph_computations.push(computation);
    for line in &mut output.boundaries {
        let faces = line.face_ids.len();
        let rows = line.adaptive.total.len();
        let [lo, hi] = [line.adaptive.total[rows - 2], line.adaptive.total[rows - 1]];
        line.hydrograph
            .total
            .push([lerp(lo[0], hi[0]), lerp(lo[1], hi[1])]);
        let at = line.adaptive.stages.len() - faces;
        let between = |series: &[f32]| -> Vec<f32> {
            (0..faces)
                .map(|f| lerp(series[at - faces + f], series[at + f]))
                .collect()
        };
        let stages = between(&line.adaptive.stages);
        let flows = between(&line.adaptive.flows);
        line.hydrograph.stages.extend(stages);
        line.hydrograph.flows.extend(flows);
    }
}

fn keep_written_adaptive_vram(output: &mut AreaOutput, written: &[bool]) -> Result<(), String> {
    const MISMATCH: &str = "adaptive states and their row flags differ in count";
    if output.adaptive_computations.len() != written.len() {
        return Err(MISMATCH.into());
    }
    let mut flags = written.iter();
    output
        .adaptive_computations
        .retain(|_| flags.next().copied().unwrap_or(true));
    for line in &mut output.boundaries {
        let faces = line.face_ids.len();
        let samples = &mut line.adaptive;
        if samples.total.len() != written.len()
            || samples.stages.len() != written.len() * faces
            || samples.flows.len() != written.len() * faces
        {
            return Err(MISMATCH.into());
        }
        let mut flags = written.iter();
        samples
            .total
            .retain(|_| flags.next().copied().unwrap_or(true));
        for series in [&mut samples.stages, &mut samples.flows] {
            *series = series
                .chunks(faces.max(1))
                .zip(written)
                .filter(|(_, written)| **written)
                .flat_map(|(row, _)| row.iter().copied())
                .collect();
        }
    }
    Ok(())
}

fn storage_of(area: &FlowArea, stage: &[f64]) -> f64 {
    stage
        .iter()
        .enumerate()
        .map(|(cell, &z)| {
            crate::htab::cell_storage(
                area.tables.cell_volume.curve(cell),
                f64::from(area.mesh.cells[cell].surface_area),
                z,
            )
            .0
        })
        .sum()
}

#[allow(clippy::too_many_arguments)]
fn record_summary_snapshot(
    area: &FlowArea,
    forcing: &FaceForcing<'_>,
    state: &Step,
    diagnostic: AreaIteration,
    output: &mut AreaOutput,
    velocity_envelope_started: &mut [bool],
    elapsed_seconds: f64,
    restarted: bool,
) {
    let initial = elapsed_seconds == 0.0;
    let starting = usize::from(!initial);
    let Some(summary) = &mut output.summary else {
        return;
    };
    let mesh = &area.mesh;
    // A restart start records no starting state (the host `record_summary_seconds`).
    if !restarted && summary.starting_stage[starting].is_empty() {
        let stages = &mut summary.starting_stage[starting];
        stages.extend(state.stage.iter().map(|&z| z as f32));
        stages.resize(mesh.cells.len(), 0.0);
        let velocities = &mut summary.starting_velocity[starting];
        velocities.reserve(mesh.faces.len());
        for (face, geom) in mesh.faces.iter().enumerate() {
            velocities.push(forcing.output_velocity(
                face,
                state.discharge[face],
                &state.stage,
                initial,
            ));
            if let Some((cell, _)) = mesh.boundary_cell(face) {
                let [a, b] = geom.cells;
                let ghost = if a == cell { b } else { a };
                stages[ghost] = forcing.ghost_stage_at_face(face, state.stage[cell]) as f32;
            }
        }
    }
    let first_main_step = output.iterations.len() == 2;
    let days = ((elapsed_seconds / 3600.0) as f32) / 24.0;
    if initial {
        summary.minimum_velocity.fill(Extremum {
            value: f64::from(3.4e38_f32),
            days,
        });
    }
    for (cell, &stage) in state.stage.iter().enumerate() {
        let value = f64::from(stage as f32);
        if initial || value > summary.maximum_stage[cell].value {
            summary.maximum_stage[cell] = Extremum { value, days };
        }
        if !initial && (first_main_step || value < summary.minimum_stage[cell].value) {
            summary.minimum_stage[cell] = Extremum { value, days };
        }
    }
    if initial {
        return;
    }
    let solved = diagnostic.correction.1 >= 0;
    for (face, started) in velocity_envelope_started
        .iter_mut()
        .enumerate()
        .take(mesh.faces.len())
    {
        let velocity = forcing.output_velocity(face, state.discharge[face], &state.stage, false);
        fold_face_velocity(
            f64::from(velocity),
            days,
            solved,
            started,
            &mut summary.maximum_velocity[face],
            &mut summary.minimum_velocity[face],
        );
    }
}

/// How the first output row of a resident run starts: the start-row rule, the prior water
/// surface of a `Prior WS` start (it sets the first row's ghost cells and imposed-flow faces),
/// and the saved state of a restart start (the first row reports it as the file holds it).
#[derive(Clone, Copy)]
struct RowStart<'a> {
    rule: StartRow,
    prior: Option<&'a super::PriorState>,
    saved: Option<&'a DwRestart>,
}

impl<'a> RowStart<'a> {
    /// The start of area 0 of `model` (`warm_seconds` its area warm-up, `connections` whether a
    /// connection takes the combined warm-up), as the host `start_area` sets it.
    fn of(model: &'a Model, warm_seconds: i64, connections: bool) -> Self {
        let prior = model.prior.as_ref();
        Self {
            saved: model.restart.as_ref(),
            rule: if prior.is_some() {
                StartRow::prior_start()
            } else {
                StartRow::of_run(
                    model.plan_warmup_count,
                    warm_seconds,
                    connections,
                    model.unverified_first_row,
                )
            },
            prior,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn record_output_row(
    area: &FlowArea,
    forcing: &FaceForcing<'_>,
    state: &Step,
    loss: Option<&crate::infiltration::LossState<'_>>,
    rain_total: Option<&[f64]>,
    precipitation: bool,
    start: RowStart<'_>,
    unstepped: bool,
    boundary_flows_at_start: bool,
    last_step_seconds: f64,
    output: &mut AreaOutput,
    base: bool,
    dss: bool,
) -> Result<(), String> {
    let RowStart {
        rule: start_row,
        prior,
        saved,
    } = start;
    let mesh = &area.mesh;
    let first = output.water_surface.len();
    let initial = output.computations.is_empty();
    let emit = base && !output.envelope_only;
    // The first row of a restart start reports the saved state (the host `AreaRun::record`).
    let saved = saved.filter(|_| initial);
    let flow_row = if initial {
        start_row.first_row()
    } else {
        FlowRow::Later
    };
    // Without a joint warmup that leaves the full hydrograph value on the faces, the first
    // row splits the unramped start value itself (as on the hybrid path).
    let unramped = if initial && start_row.flows == StartFlows::Unramped {
        let mut faces = state.discharge.clone();
        forcing
            .unramped_start_flows(&state.stage, &mut faces)
            .map_err(|e| format!("first output row: {e}"))?;
        Some(faces)
    } else {
        None
    };
    let discharge = unramped.as_deref().unwrap_or(&state.discharge);
    for (index, line) in output.boundaries.iter_mut().enumerate() {
        // A combined connection warm-up leaves the boundary flows on the faces at the start
        // (`AreaRun::boundary_flows_at_start` on the host).
        let (mut stage, mut samples) = if saved.is_some() {
            forcing.restart_boundary_output(
                index,
                &state.stage,
                &state.discharge,
                precipitation,
                flow_row,
            )
        } else {
            forcing.boundary_output(
                index,
                &state.stage,
                discharge,
                initial && !boundary_flows_at_start,
                precipitation,
                flow_row,
            )
        };
        if precipitation
            && forcing.is_normal_depth_line(index)
            && crate::forcing::line_stage_rests_on_assumption(&samples, precipitation)
        {
            output.assumed_line_stage_rows[index] += 1;
        }
        if initial
            && unstepped
            && let Some(lowest) =
                forcing.unstepped_flow_line_stages(index, &state.stage, &mut samples)
        {
            stage = lowest;
        }
        // A prior-water-surface start reports its imposed-flow faces at their inverts raised to
        // the area's initial elevation (the host `AreaRun::record`).
        if initial
            && let Some(prior) = prior
            && let Some(lowest) = forcing.flow_line_stages_at(index, &mut samples, |face| {
                prior.first_row_flow_face(mesh, face)
            })
        {
            stage = lowest;
        }
        let flow = crate::forcing::line_total(samples.iter().map(|row| row[1]));
        for block in [
            base.then_some(&mut line.base),
            dss.then_some(&mut line.hydrograph),
        ]
        .into_iter()
        .flatten()
        {
            block.total.push([stage, flow]);
            block.stages.extend(samples.iter().map(|row| row[0]));
            block.flows.extend(samples.iter().map(|row| row[1]));
        }
    }
    if emit {
        output.water_surface.extend(
            saved
                .map_or(&state.stage, |saved| &saved.stage)
                .iter()
                .map(|&z| z as f32),
        );
        output.water_surface.resize(first + mesh.cells.len(), 0.0);
        if let Some(total) = rain_total {
            output
                .cumulative_precipitation_inches
                .extend(total.iter().map(|&depth| depth as f32 * 12.0));
            output
                .cumulative_precipitation_inches
                .resize(first + mesh.cells.len(), 0.0);
        }
        if let Some(loss) = loss {
            output
                .cumulative_infiltration_inches
                .extend(loss.cumulative_infiltration_inches());
            output
                .cumulative_infiltration_inches
                .resize(first + mesh.cells.len(), 0.0);
            output
                .cumulative_excess_inches
                .extend(loss.cumulative_excess_ft().map(|d| (12.0 * d) as f32));
            output
                .cumulative_excess_inches
                .resize(first + mesh.cells.len(), 0.0);
            if let Some(percolation) = loss.cumulative_percolation_inches() {
                output.cumulative_percolation_inches.extend(percolation);
                output
                    .cumulative_percolation_inches
                    .resize(first + mesh.cells.len(), 0.0);
            }
        }
    }
    let mut maximum_velocity = (0.0_f32, -1);
    for (face, f) in mesh.faces.iter().enumerate() {
        // A restart's first row keeps the saved ghost cells.
        if emit
            && saved.is_none()
            && let Some((cell, _)) = mesh.boundary_cell(face)
        {
            let ghost = if f.cells[0] == cell {
                f.cells[1]
            } else {
                f.cells[0]
            };
            // The first row of a prior-water-surface start reports the prior value, raised to
            // the face invert.
            output.water_surface[first + ghost] = match prior {
                Some(prior) if initial => prior.first_row_ghost(mesh, ghost, face),
                _ => forcing.ghost_stage_at_face(face, state.stage[cell]) as f32,
            };
        }
        // A restart's first row reports a zero velocity on every face, negative where the
        // saved velocity is positive (the host record).
        let velocity = match saved {
            Some(saved) if saved.face_velocity[face] > 0.0 => -0.0,
            Some(_) => 0.0,
            None => forcing.output_velocity(face, state.discharge[face], &state.stage, initial),
        };
        if emit {
            output.face_velocity.push(velocity);
        }
        if maximum_velocity.1 < 0 || velocity.abs() > maximum_velocity.0 {
            maximum_velocity = (velocity.abs(), face as i32);
        }
    }
    let mut vol = 0.0;
    let mut maximum = (f64::NEG_INFINITY, -1);
    let mut minimum = (f64::INFINITY, -1);
    for (cell, &stage) in state.stage.iter().enumerate() {
        let geom = &mesh.cells[cell];
        if stage > f64::from(geom.minimum_elevation) {
            if stage > maximum.0 {
                maximum = (stage, cell as i32);
            }
            if stage < minimum.0 {
                minimum = (stage, cell as i32);
            }
            vol += crate::htab::cell_storage(
                area.tables.cell_volume.curve(cell),
                f64::from(geom.surface_area),
                stage,
            )
            .0;
        }
    }
    if maximum.1 < 0 {
        let lowest = state.stage.iter().copied().reduce(f64::min).unwrap_or(0.0);
        maximum.0 = lowest;
        minimum.0 = lowest;
    }
    let computation = AreaComputation {
        step_seconds: last_step_seconds as f32,
        volume_acre_feet: mesh.reported_acre_feet(vol),
        maximum_velocity,
        maximum_stage: (maximum.0 as f32, maximum.1),
        minimum_stage: (minimum.0 as f32, minimum.1),
        courant: None,
    };
    if base {
        output.computations.push(computation);
        if emit {
            output.stage_row(&area.name);
        }
    }
    if dss {
        output.hydrograph_computations.push(computation);
    }
    Ok(())
}

/// Whether the VRAM-resident Courant loop runs under these assumption switches. The ladder
/// edge rules act only in the host step controller, which this loop shares with the host
/// driver; every other rule changes arithmetic the device engine does not carry.
fn courant_vram_rules_supported(rules: AssumedRules) -> bool {
    AssumedRules {
        ladder_edges: false,
        ..rules
    }
    .on()
    .is_empty()
}

/// Whether the fixed-step resident loop runs under these assumption switches. The three Courant
/// switches (face velocity, step from hours, ladder edges) act only on the Courant clock, so on
/// a fixed step they change nothing, on the host or on the device; the two rain switches change
/// arithmetic the device engine does not carry.
fn fixed_step_vram_rules_supported(rules: AssumedRules) -> bool {
    AssumedRules {
        courant_velocity: false,
        step_from_hours: false,
        ladder_edges: false,
        ..rules
    }
    .on()
    .is_empty()
}

/// One 2D area of a multi-area or storage-connected fixed-step run whose volume solve steps on
/// its own resident device session.
///
/// The host loop keeps every rule around the solve: the boundary forcing, the two-mesh link
/// and storage-area connection flows (evaluated once per step from the step-start stages, as
/// on the host), the withdrawal limit, the volume tally, the warm-ups and every writer. Each
/// step hands the device the host's prepared boundary faces ([`FaceForcing::device_boundary_faces`])
/// and its cell sources, and reads the accepted stage and face flows back, so the next
/// connection evaluation and the output rows see the device state. The device builds the
/// interior face terms and solves the step as on the single-area resident path.
pub(crate) struct DeviceArea {
    session: VramSession,
    stage_bcs: Vec<CudaDwStageBc>,
    flux_bcs: Vec<CudaDwFluxBc>,
    diagnostics: AreaIteration,
}

impl DeviceArea {
    /// Start a session at `stage` (the area's starting stage, before any warm-up).
    pub(crate) fn new(
        area: &FlowArea,
        stage: &[f64],
        controls: &crate::dw::StepControls,
    ) -> Result<Self, String> {
        let mut session = build_vram_session(area, stage, None, *gpu_amg_options())
            .map_err(|e| format!("{:?} device session: {e}", area.name))?;
        if controls.native_iteration_cap {
            if !session.has_connections() {
                return Err(vram_unavailable(
                    "the loaded CUDA plugin has no iteration-cap entry point",
                ));
            }
            session.set_iteration_cap(true)?;
        }
        Ok(Self {
            session,
            stage_bcs: Vec::new(),
            flux_bcs: Vec::new(),
            diagnostics: AreaIteration::default(),
        })
    }

    /// The iteration record of the last device step (the host engine's `diagnostics`).
    pub(crate) fn diagnostics(&self) -> AreaIteration {
        self.diagnostics
    }

    /// Solve one step under the prepared `forcing` with cell `sources` (ft³/s) and read the
    /// accepted state back.
    pub(crate) fn step(
        &mut self,
        forcing: &FaceForcing<'_>,
        sources: &[f64],
        controls: crate::dw::StepControls,
    ) -> Result<Step, String> {
        forcing.device_boundary_faces(&mut self.stage_bcs, &mut self.flux_bcs)?;
        let fed = sources.iter().any(|&rate| rate != 0.0);
        let input = DwVramStepInput {
            dt: controls.seconds,
            theta: controls.theta,
            stage_tolerance: controls.stage_tolerance,
            volume_tolerance: controls.volume_tolerance,
            max_iterations: controls.max_iterations,
            stage_faces: &self.stage_bcs,
            flux_faces: &self.flux_bcs,
            normal_depth_faces: &[],
            source_rates: fed.then_some(sources),
            uniform_rain_rate: None,
        };
        let out = self.session.step(&input)?;
        self.diagnostics = iteration_from_vram(&out);
        let mut state = Step {
            stage: vec![0.0; self.session.cells],
            discharge: vec![0.0; self.session.faces],
            iterations: out.iterations.max(0) as usize,
            maximum_volume_residual: out.max_vol_res,
        };
        self.session
            .read_state(Some(&mut state.stage), Some(&mut state.discharge))?;
        Ok(state)
    }
}

impl Model {
    /// Whether the plan has more than one 2D area, a two-mesh link or a storage-area
    /// connection: the forms the device-area host loop runs instead of the single-area
    /// resident driver.
    pub(crate) fn has_area_connections(&self) -> bool {
        self.geometry.areas.len() > 1
            || self.pool_connection.is_some()
            || !self.mesh_links.is_empty()
    }

    /// The first reason this plan cannot run its 2D areas on device sessions inside the host
    /// multi-area loop ([`DeviceArea`]), or `None` when it qualifies: a fixed-step 7.0
    /// diffusion-wave plan with more than one area, a two-mesh link or a storage-area
    /// connection, and none of the forms that loop's device step does not carry.
    pub(crate) fn device_areas_disqualifier(&self) -> Option<String> {
        let checks: [(bool, &str); 16] = [
            (
                self.internal_lines.iter().any(|lines| !lines.is_empty()),
                "an internal boundary-condition line",
            ),
            (
                !self.has_area_connections(),
                "a single 2D area without connections (the single-area resident driver's form)",
            ),
            (
                self.native_courant.is_some(),
                "Courant time-step control with more than one area or a connection",
            ),
            (
                !self.same_mesh_links.is_empty(),
                "a same-mesh connection beside a two-mesh link or a storage-area connection",
            ),
            (!self.bridges.is_empty() || self.bridge_trial, "a bridge"),
            (
                self.precipitation.is_some() || self.infiltration.iter().any(Option::is_some),
                "rainfall or an infiltration layer with more than one area or a connection",
            ),
            (self.calibration.is_some(), "calibration-region output"),
            (self.additional.any(), "additional 2D output variables"),
            (
                self.reference_locations
                    .iter()
                    .any(|locations| !locations.is_empty()),
                "reference line or point output",
            ),
            (
                self.ruleset != RuleSet::Hecras70,
                "a rule set other than 7.0",
            ),
            (
                self.corrections.face_courant_record || self.corrections.bc_withdrawal_volume,
                "a native-defect correction",
            ),
            (
                !fixed_step_vram_rules_supported(self.rules),
                "an assumed rule that changes the device arithmetic",
            ),
            (
                self.areas
                    .iter()
                    .any(|setup| setup.step.native_partial_structure_seeds),
                "local-grid structure seeds",
            ),
            (
                self.restart
                    .as_ref()
                    .is_some_and(|saved| saved.loss.is_some()),
                "a restart start that carries an infiltration loss state",
            ),
            (
                !vram_dw_env_enabled(),
                "FAST_UNSTEADY_GPU_DW_VRAM is set to an off value",
            ),
            (
                !vram_dw_available(),
                "the loaded CUDA plugin has no resident entry points",
            ),
        ];
        checks
            .into_iter()
            .find(|(fails, _)| *fails)
            .map(|(_, reason)| reason.to_owned())
    }

    /// Run a fixed-step plan with more than one 2D area, a two-mesh link or a storage-area
    /// connection on the host multi-area loop, each area's volume solve on its own device
    /// session ([`DeviceArea`]). Refused with `solver.vram_resident_unavailable` when the plan
    /// does not qualify ([`Self::device_areas_disqualifier`]).
    pub(crate) fn try_run_fixed_step_device_areas(
        &self,
        make_solver: fn() -> Box<dyn fast_unsteady_linalg::LinearSolver>,
        hydrograph_seconds: i64,
        threads: usize,
    ) -> Result<Output, String> {
        if let Some(reason) = self.device_areas_disqualifier() {
            return Err(vram_unavailable(&reason));
        }
        self.device_areas
            .store(true, std::sync::atomic::Ordering::Relaxed);
        let output =
            self.run_fixed_step_outputs_with_threads(make_solver, hydrograph_seconds, threads);
        self.device_areas
            .store(false, std::sync::atomic::Ordering::Relaxed);
        output
    }
}

/// The refusal text of a plan the resident path does not run, naming the reason.
fn vram_unavailable(reason: &str) -> String {
    format!(
        "solver.vram_resident_unavailable: the plan does not qualify for the VRAM-resident \
         diffusion-wave path: {reason}"
    )
}

/// The step duration the fixed-step `Time Step` series records at event time zero.
///
/// Warm-up steps run on their own shorter step, and the per-area computations record at
/// time zero keeps that step (as the native record does), but the fixed-step series is
/// the modeled (accepted) step from event time zero on, as the hybrid driver records it.
/// Feeding the warm-up duration into that series made the fixed-step writer reject the
/// run for a variable time step.
fn modeled_step_seconds(_warm_step_seconds: f64, base_step_seconds: i64) -> f64 {
    base_step_seconds as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boundary::{BoundaryFace, Hydrograph};
    use crate::forcing::tests::two_cell_area;

    #[test]
    fn gridded_rain_defaults_to_host_and_respects_host_override() {
        assert!(!gridded_device_requested(None, None));
        assert!(!gridded_device_requested(None, Some("0")));
        assert!(!gridded_device_requested(Some("0"), None));
        assert!(!gridded_device_requested(Some("invalid"), None));
        assert!(!gridded_device_requested(Some("1"), Some("1")));
    }

    #[test]
    fn gridded_rain_device_path_requires_explicit_opt_in() {
        assert!(gridded_device_requested(Some("1"), None));
        assert!(gridded_device_requested(Some("1"), Some("0")));
    }

    /// The device watches the physical cells and faces a connection reads, each once: the
    /// listed headwater and tailwater cells and both cells of each connection face, ghost
    /// cells left out, across connections that share cells and faces.
    #[test]
    fn connection_watch_lists_each_physical_cell_and_face_once() {
        let area = two_cell_area();
        // Faces: 0 = cells [0, 2 (ghost)], 1 = [1, 3 (ghost)], 2 = [0, 1].
        let first = (&[0][..], &[1][..], &[2, 0][..]);
        let second = (&[1][..], &[][..], &[2][..]);
        let (cells, faces) = watched_entries(&area.mesh, [first, second].into_iter());
        assert_eq!(cells, vec![0, 1]);
        assert_eq!(faces, vec![0, 2]);
        let (cells, faces) = watched_entries(&area.mesh, std::iter::empty());
        assert!(cells.is_empty() && faces.is_empty());
    }

    /// A watch read writes only the watched entries of the full-size host vectors: the
    /// connection code reads those, and every other entry keeps its last value.
    #[test]
    fn a_watch_read_updates_only_the_watched_entries() {
        let mut stage = vec![1.0, 2.0, 3.0, 4.0];
        let mut start = vec![1.5, 2.5, 3.5, 4.5];
        let mut discharge = vec![10.0, 20.0, 30.0];
        let values = [vec![11.0, 13.0], vec![11.5, 13.5], vec![-7.0]];
        scatter_watched(
            &[0, 2],
            &[1],
            &values,
            [&mut stage, &mut start, &mut discharge],
        );
        assert_eq!(stage, vec![11.0, 2.0, 13.0, 4.0]);
        assert_eq!(start, vec![11.5, 2.5, 13.5, 4.5]);
        assert_eq!(discharge, vec![10.0, -7.0, 30.0]);
    }

    /// The summary keeps the per-step extremes when the host samples the state only at sparse
    /// readbacks: merging the device per-step envelope (seeded at time zero, minimum empty) into
    /// the readback-sampled summary reproduces the summary a per-step record builds, days
    /// included, while the readback samples alone miss a peak and a trough between readbacks.
    #[test]
    fn the_device_envelope_restores_extremes_between_readbacks() {
        // Stage per step (step 0 is the time-zero state) for four cells.
        let trajectories: [[f64; 6]; 4] = [
            [100.0, 100.5, 101.25, 100.75, 100.25, 100.0], // peak between readbacks
            [50.0, 50.0, 50.0, 50.0, 50.0, 50.0],          // ties keep the earliest day
            [10.0, 9.5, 9.0, 9.25, 9.75, 10.5],            // trough between readbacks
            [20.0, 20.0, 21.0, 21.0, 20.5, 21.0],          // repeated maximum
        ];
        let readback = |step: usize| step == 0 || step == 1 || step == 5;
        let days = |step: usize| summary_days(step as f64 * 600.0);
        // The host summary rule (`record_summary_snapshot`): time zero seeds the maximum, the
        // first modeled step seeds the minimum, and strict comparisons keep the earliest day.
        let fold = |max: &mut Extremum, min: &mut Extremum, step: usize, value: f64| {
            let d = days(step);
            if step == 0 || value > max.value {
                *max = Extremum { value, days: d };
            }
            if step != 0 && (step == 1 || value < min.value) {
                *min = Extremum { value, days: d };
            }
        };
        let cells = trajectories.len();
        let mut per_step = (
            vec![Extremum::default(); cells],
            vec![Extremum::default(); cells],
        );
        let mut sampled = per_step.clone();
        let mut device = (
            vec![0.0; cells],
            vec![0.0_f32; cells],
            vec![f64::MAX; cells],
            vec![0.0_f32; cells],
        );
        for (cell, stages) in trajectories.iter().enumerate() {
            device.0[cell] = stages[0];
            device.1[cell] = days(0);
            device.3[cell] = days(0);
            for (step, &value) in stages.iter().enumerate() {
                fold(&mut per_step.0[cell], &mut per_step.1[cell], step, value);
                if readback(step) {
                    fold(&mut sampled.0[cell], &mut sampled.1[cell], step, value);
                }
                // The device update kernel, every accepted step.
                if step > 0 {
                    if value > device.0[cell] {
                        device.0[cell] = value;
                        device.1[cell] = days(step);
                    }
                    if value < device.2[cell] {
                        device.2[cell] = value;
                        device.3[cell] = days(step);
                    }
                }
            }
        }
        assert!(
            sampled.0[0].value < per_step.0[0].value,
            "the readbacks miss the peak"
        );
        assert!(
            sampled.1[2].value > per_step.1[2].value,
            "the readbacks miss the trough"
        );

        let (mut maximum, mut minimum) = sampled;
        merge_stage_envelope(
            &mut maximum,
            &mut minimum,
            &device.0,
            &device.1,
            &device.2,
            &device.3,
        );
        let merged = maximum.iter().zip(&minimum);
        let expected = per_step.0.iter().zip(&per_step.1);
        for (cell, ((max, min), (want_max, want_min))) in merged.zip(expected).enumerate() {
            for (got, want) in [(max, want_max), (min, want_min)] {
                assert_eq!(got.value, want.value, "cell {cell}");
                assert_eq!(got.days, want.days, "cell {cell}");
            }
        }

        // An envelope no step reached leaves the summary alone.
        let mut untouched = vec![Extremum {
            value: 7.0,
            days: 0.5,
        }];
        merge_stage_envelope(
            &mut untouched.clone(),
            &mut untouched,
            &[7.0],
            &[0.75],
            &[f64::MAX],
            &[0.0],
        );
        assert_eq!((untouched[0].value, untouched[0].days), (7.0, 0.5));
    }

    /// The face-velocity summary keeps the per-step records when the host samples the state
    /// only at sparse readbacks: merging the device per-step envelope (which folds every step
    /// by the host rule, `fold_face_velocity`) into the readback-sampled records reproduces the
    /// records a per-step fold builds, days included: the first nonzero velocity only starts
    /// the maximum, magnitude ties keep the earliest day, and a step that leaves no correction
    /// cell (a dry step) sets no minimum.
    #[test]
    fn the_device_velocity_envelope_restores_per_step_records() {
        // Output velocity per step (step 0 is the time-zero state, never folded) for five faces.
        let trajectories: [[f64; 6]; 5] = [
            [0.0, 0.5, 2.0, -3.0, 1.0, 0.25], // peak between readbacks, negative
            [0.0, 0.0, 0.0, 1.5, 1.5, 1.5],   // starts between readbacks
            [0.0, -1.0, 1.0, -1.0, 2.0, -2.0], // magnitude ties keep the earliest day
            [0.0; 6],                         // never moves
            [0.0, 2.0, 0.1, 0.5, 1.0, 3.0],   // unsolved trough, solved trough between readbacks
        ];
        let solved = [false, true, false, true, true, true];
        let readback = |step: usize| step == 0 || step == 1 || step == 5;
        let days = |step: usize| summary_days(step as f64 * 600.0);
        let faces = trajectories.len();
        let filled = Extremum {
            value: untouched_minimum_velocity(),
            days: days(0),
        };
        let fresh = || {
            (
                vec![false; faces],
                vec![Extremum::default(); faces],
                vec![filled; faces],
            )
        };
        let (mut per_step, mut sampled, mut device) = (fresh(), fresh(), fresh());
        for (face, velocities) in trajectories.iter().enumerate() {
            for (step, &value) in velocities.iter().enumerate().skip(1) {
                for (record, folds) in [
                    (&mut per_step, true),
                    (&mut sampled, readback(step)),
                    (&mut device, true),
                ] {
                    if folds {
                        fold_face_velocity(
                            value,
                            days(step),
                            solved[step],
                            &mut record.0[face],
                            &mut record.1[face],
                            &mut record.2[face],
                        );
                    }
                }
            }
        }
        assert_ne!(
            sampled.1[0].value, per_step.1[0].value,
            "the readbacks miss the peak"
        );
        assert_ne!(
            sampled.1[1].value, per_step.1[1].value,
            "the readbacks miss the late start"
        );
        assert_ne!(
            sampled.2[4].value, per_step.2[4].value,
            "the readbacks miss the trough"
        );
        assert_eq!(per_step.2[4].value, 0.5, "an unsolved step sets no minimum");
        assert_eq!(
            (per_step.1[2].value, per_step.1[2].days),
            (2.0, days(4)),
            "a magnitude tie keeps the earliest day"
        );

        let envelope = VelocityEnvelope {
            maximum: device.1,
            minimum: device.2,
        };
        let (_, mut maximum, mut minimum) = sampled;
        merge_velocity_envelope(&mut maximum, &mut minimum, &envelope);
        for face in 0..faces {
            for (got, want) in [
                (maximum[face], per_step.1[face]),
                (minimum[face], per_step.2[face]),
            ] {
                assert_eq!(got.value, want.value, "face {face}");
                assert_eq!(got.days, want.days, "face {face}");
            }
        }

        // An envelope no step reached leaves the records alone.
        let mut maximum = vec![Extremum {
            value: -4.0,
            days: 0.5,
        }];
        let mut minimum = maximum.clone();
        let untouched = VelocityEnvelope {
            maximum: vec![Extremum {
                value: 0.0,
                days: 0.0,
            }],
            minimum: vec![filled],
        };
        merge_velocity_envelope(&mut maximum, &mut minimum, &untouched);
        assert_eq!((maximum[0].value, maximum[0].days), (-4.0, 0.5));
        assert_eq!((minimum[0].value, minimum[0].days), (-4.0, 0.5));
    }

    #[test]
    fn the_courant_loop_accepts_only_the_ladder_edge_rule() {
        let ladder = AssumedRules {
            ladder_edges: true,
            ..AssumedRules::default()
        };
        assert!(courant_vram_rules_supported(AssumedRules::default()));
        assert!(courant_vram_rules_supported(ladder));
        assert!(!courant_vram_rules_supported(AssumedRules {
            rain_last: true,
            ..ladder
        }));
    }

    /// A fixed-step plan ignores the Courant switches, so a run environment that sets them for
    /// its Courant plans still steps a fixed-step plan on the device; the rain switches change
    /// arithmetic the device does not carry and still refuse.
    #[test]
    fn the_fixed_step_loop_ignores_only_the_courant_switches() {
        let courant = AssumedRules {
            courant_velocity: true,
            step_from_hours: true,
            ladder_edges: true,
            ..AssumedRules::default()
        };
        assert!(fixed_step_vram_rules_supported(AssumedRules::default()));
        assert!(fixed_step_vram_rules_supported(courant));
        for rain in [
            AssumedRules {
                rain_last: true,
                ..courant
            },
            AssumedRules {
                rain_sum_order: true,
                ..AssumedRules::default()
            },
        ] {
            assert!(!fixed_step_vram_rules_supported(rain));
        }
        assert!(vram_unavailable("a bridge").ends_with(": a bridge"));
        assert!(vram_unavailable("x").starts_with("solver.vram_resident_unavailable: "));
    }

    /// Chippewa DW warms up on a 36 s step and models on a 120 s step: the fixed-step
    /// series at event time zero must record 120 s, never the 36 s warm-up step (the
    /// computations record keeps 36 s there, as native does).
    #[test]
    fn event_start_records_the_modeled_step_not_the_warmup_step() {
        assert_eq!(modeled_step_seconds(36.0, 120), 120.0);
        assert_eq!(modeled_step_seconds(120.0, 120), 120.0);
        assert_eq!(modeled_step_seconds(0.0, 60), 60.0);
    }

    /// An output row written long after a step must report that step's boundary forcing:
    /// restoring the flow-stage snapshot taken before the step and replaying its update at
    /// the step-start stage rebuilds the same boundary output the step itself produced,
    /// even after later updates moved the forcing state on.
    #[test]
    fn synced_replay_rebuilds_the_steps_boundary_output() {
        let area = two_cell_area();
        let bc = [BoundaryLine {
            name: "Inflow".into(),
            kind: BoundaryKind::Flow {
                series: Hydrograph::from_points(vec![0.0, 3600.0], vec![50.0, 80.0]),
                energy_slope: 0.001,
            },
            faces: [0, 1]
                .map(|index| BoundaryFace {
                    index,
                    fraction: 1.0,
                })
                .to_vec(),
        }];
        let mut forcing = FaceForcing::new(&area, &bc).unwrap();
        let stage = [101.0, 100.6];
        let discharge = [-25.0, -25.0, 0.0];
        let line_before = [None];
        let face_before: Vec<f32> = area
            .mesh
            .faces
            .iter()
            .map(|f| f.minimum_elevation)
            .collect();

        forcing
            .update_with_ramp(&stage, 120.0, 1.0, None, 120.0, &[])
            .unwrap();
        forcing.accept_flow_stages();
        let want = forcing.boundary_output(0, &stage, &discharge, false, false, FlowRow::Later);

        // Later steps move the flow-stage state on.
        forcing
            .update_with_ramp(&[102.0, 101.0], 240.0, 1.0, None, 120.0, &[])
            .unwrap();
        forcing.accept_flow_stages();

        forcing.sync_flow_stage_state(&line_before, &face_before);
        forcing
            .update_with_ramp(&stage, 120.0, 1.0, None, 120.0, &[])
            .unwrap();
        forcing.accept_flow_stages();
        let got = forcing.boundary_output(0, &stage, &discharge, false, false, FlowRow::Later);
        assert_eq!(got, want);
    }

    /// The first row of a prior-water-surface start reports the ghost cells at their prior value
    /// raised to the face invert and the imposed-flow faces at their inverts raised to the
    /// area's initial elevation, as the host `AreaRun::record` does; later rows do not.
    #[test]
    fn a_prior_start_sets_the_first_rows_ghost_cells_and_flow_faces() {
        let area = two_cell_area();
        let bc = [BoundaryLine {
            name: "Inflow".into(),
            kind: BoundaryKind::Flow {
                series: Hydrograph::from_points(vec![0.0, 3600.0], vec![50.0, 80.0]),
                energy_slope: 0.001,
            },
            faces: [0, 1]
                .map(|index| BoundaryFace {
                    index,
                    fraction: 1.0,
                })
                .to_vec(),
        }];
        let mut forcing = FaceForcing::new(&area, &bc).unwrap();
        let state = Step {
            stage: vec![101.0, 101.2],
            discharge: vec![0.0; 3],
            iterations: 0,
            maximum_volume_residual: 0.0,
        };
        forcing.update(&state.stage, 0.0, 1.0).unwrap();
        // Ghost cell 2 sits behind face 0 (invert 100.0), ghost cell 3 behind face 1 (100.5).
        let prior = crate::model::PriorState {
            water_surface: vec![101.0, 101.2, 99.0, 101.7],
            face_velocity: vec![0.0; 3],
            initial_elevation: Some(100.8),
        };
        let start = RowStart {
            rule: StartRow::prior_start(),
            prior: Some(&prior),
            saved: None,
        };
        let mut output = AreaOutput::new(&area.mesh, &bc, 2, false);
        for _ in 0..2 {
            record_output_row(
                &area,
                &forcing,
                &state,
                None,
                None,
                false,
                start,
                false,
                false,
                120.0,
                &mut output,
                true,
                false,
            )
            .unwrap();
        }
        let cells = area.mesh.cells.len();
        assert_eq!(output.water_surface[2..4], [100.0, 101.7]);
        assert_eq!(output.boundaries[0].base.total[0][0], 100.8);
        let later = [
            forcing.ghost_stage_at_face(0, 101.0) as f32,
            forcing.ghost_stage_at_face(1, 101.2) as f32,
        ];
        assert_eq!(output.water_surface[cells + 2..cells + 4], later);
        assert_ne!(output.boundaries[0].base.total[1][0], 100.8);
    }

    /// A prior-water-surface start and a restart start without a loss state now run on the
    /// resident path; a second area (a multi-area plan such as BaldEagle p18) is still refused,
    /// and the refusal names it. Only the build checks (switch and plugin) may remain.
    #[test]
    fn the_resident_path_names_the_form_it_refuses() {
        let build_only = |reason: Option<String>| {
            reason.is_none_or(|reason| {
                reason.contains("plugin") || reason.contains("FAST_UNSTEADY_GPU_DW_VRAM")
            })
        };
        let mut model = crate::model::tests::flow_model(0, 0);
        assert!(build_only(model.vram_disqualifier(false)));
        model.prior = Some(crate::model::PriorState {
            water_surface: vec![101.0, 101.2, 100.0, 100.5],
            face_velocity: vec![0.0; 3],
            initial_elevation: None,
        });
        assert!(build_only(model.vram_disqualifier(false)));
        // The prior water surface is binary32, widened.
        assert_eq!(
            model.vram_initial_stage().unwrap(),
            [101.0, f64::from(101.2_f32)]
        );
        assert!(model.skips_area_warmup());
        model.prior = None;
        model.restart = Some(DwRestart {
            stage: vec![100.5, 100.75, 100.0, 100.5],
            face_velocity: vec![0.0; 3],
            next_step_seconds: None,
            loss: None,
        });
        assert!(build_only(model.vram_disqualifier(false)));
        assert_eq!(model.vram_initial_stage().unwrap(), [100.5, 100.75]);
        assert!(model.skips_area_warmup());
        model.restart = None;
        model.geometry.areas.push(two_cell_area());
        let reason = model.vram_disqualifier(false).unwrap();
        assert_eq!(reason, "more than one 2D area");
        assert!(vram_unavailable(&reason).ends_with("path: more than one 2D area"));
    }

    /// The first row of a restart start reports the saved stage, ghost cells included, and a
    /// zero velocity on every face, negative where the saved velocity is positive (the host
    /// `AreaRun::record`); later rows report the run's own state.
    #[test]
    fn a_restart_start_reports_the_saved_state_on_its_first_row() {
        let area = two_cell_area();
        let bc: [BoundaryLine; 0] = [];
        let mut forcing = FaceForcing::new(&area, &bc).unwrap();
        let state = Step {
            stage: vec![101.0, 101.2],
            discharge: vec![0.0; 3],
            iterations: 0,
            maximum_volume_residual: 0.0,
        };
        forcing.update(&state.stage, 0.0, 1.0).unwrap();
        let saved = DwRestart {
            stage: vec![101.0, 101.2, 100.25, 100.75],
            face_velocity: vec![0.4, -0.3, 0.0],
            next_step_seconds: None,
            loss: None,
        };
        let start = RowStart {
            rule: StartRow::of_run(0, 0, false, false),
            prior: None,
            saved: Some(&saved),
        };
        let mut output = AreaOutput::new(&area.mesh, &bc, 2, false);
        for _ in 0..2 {
            record_output_row(
                &area,
                &forcing,
                &state,
                None,
                None,
                false,
                start,
                false,
                false,
                120.0,
                &mut output,
                true,
                false,
            )
            .unwrap();
        }
        let cells = area.mesh.cells.len();
        assert_eq!(
            output.water_surface[..cells],
            [101.0, 101.2, 100.25, 100.75]
        );
        let signs: Vec<bool> = output.face_velocity[..3]
            .iter()
            .map(|v| v.is_sign_negative())
            .collect();
        assert_eq!(output.face_velocity[..3], [0.0, 0.0, 0.0]);
        assert_eq!(signs, [true, false, false]);
        let ghosts = [
            forcing.ghost_stage_at_face(0, 101.0) as f32,
            forcing.ghost_stage_at_face(1, 101.2) as f32,
        ];
        assert_eq!(output.water_surface[cells + 2..cells + 4], ghosts);
    }

    /// The device takes a flow face's stored stage, as the host does: a face that has carried
    /// water keeps its perched drop once it is dry.
    #[test]
    fn a_dry_flow_face_hands_the_device_its_stored_stage() {
        let area = two_cell_area();
        let bc = crate::forcing::tests::receding_inflow();
        let mut face_stages: Vec<f32> = area
            .mesh
            .faces
            .iter()
            .map(|f| f.minimum_elevation)
            .collect();
        let mut line_stages = vec![None];
        let mut face_1_stage = |time: f64, face_stages: &mut [f32]| {
            let (mut stage_out, mut flux_out, mut nd_out) = (Vec::new(), Vec::new(), Vec::new());
            collect_step_bcs(
                &area,
                &bc,
                &mut line_stages,
                face_stages,
                &[100.0, 100.2],
                time,
                None,
                &mut stage_out,
                &mut flux_out,
                &mut nd_out,
            )
            .unwrap();
            let flux = flux_out.iter().find(|flux| flux.face == 1).unwrap();
            (flux.face_stage, flux.face_area)
        };
        let mut never_wet = face_stages.clone();
        assert!(face_1_stage(3600.0, &mut never_wet).0.is_nan());
        let (wet, wet_area) = face_1_stage(0.0, &mut face_stages);
        assert!(wet > 100.5 && wet_area > 0.0);
        assert_eq!(face_1_stage(3600.0, &mut face_stages), (wet, 0.0));
    }

    /// The `FAST_UNSTEADY_GPU_VRAM_ACTIVE` warm-up skip in `try_run_courant_vram`
    /// rests on this: the descriptors a device step consumes come from the
    /// boundary series and the read-back stage alone, so moving the host
    /// `FaceForcing` state between two collections changes nothing collected.
    #[test]
    fn collected_step_bcs_do_not_depend_on_host_forcing_state() {
        let area = two_cell_area();
        let bc = [BoundaryLine {
            name: "Inflow".into(),
            kind: BoundaryKind::Flow {
                series: Hydrograph::from_points(vec![0.0, 3600.0], vec![50.0, 80.0]),
                energy_slope: 0.001,
            },
            faces: [0, 1]
                .map(|index| BoundaryFace {
                    index,
                    fraction: 1.0,
                })
                .to_vec(),
        }];
        let stage = [101.0, 100.6];
        let face_stages0: Vec<f32> = area
            .mesh
            .faces
            .iter()
            .map(|f| f.minimum_elevation)
            .collect();
        let collect = |flow_stages: &mut [Option<f32>], flow_face_stages: &mut [f32]| {
            let (mut stage_out, mut flux_out, mut nd_out) = (Vec::new(), Vec::new(), Vec::new());
            collect_step_bcs(
                &area,
                &bc,
                flow_stages,
                flow_face_stages,
                &stage,
                120.0,
                Some(0.5),
                &mut stage_out,
                &mut flux_out,
                &mut nd_out,
            )
            .unwrap();
            (stage_out, flux_out, nd_out)
        };
        let (mut flow_stages, mut flow_face_stages) = (vec![None], face_stages0.clone());
        let first = collect(&mut flow_stages, &mut flow_face_stages);
        let first_state = (flow_stages.clone(), flow_face_stages.clone());

        // Move an unrelated host forcing state on, then collect again from the
        // same flow-stage state the first collection started from.
        let mut forcing = FaceForcing::new(&area, &bc).unwrap();
        forcing
            .update_with_ramp(&[103.0, 102.0], 600.0, 1.0, Some(0.25), 120.0, &[])
            .unwrap();
        forcing.accept_flow_stages();
        let (mut flow_stages, mut flow_face_stages) = (vec![None], face_stages0);
        let second = collect(&mut flow_stages, &mut flow_face_stages);

        assert_eq!((flow_stages, flow_face_stages), first_state);
        assert_eq!(first.0.len(), second.0.len());
        for (a, b) in first.0.iter().zip(&second.0) {
            assert_eq!(a.face, b.face);
            assert_eq!(a.elevation.to_bits(), b.elevation.to_bits());
            assert_eq!(
                a.override_conductance.to_bits(),
                b.override_conductance.to_bits()
            );
        }
        assert_eq!(first.1.len(), second.1.len());
        for (a, b) in first.1.iter().zip(&second.1) {
            assert_eq!(a.face, b.face);
            assert_eq!(a.discharge.to_bits(), b.discharge.to_bits());
            assert_eq!(a.face_stage.to_bits(), b.face_stage.to_bits());
            assert_eq!(a.face_area.to_bits(), b.face_area.to_bits());
        }
        assert_eq!(first.2.len(), second.2.len());
        for (a, b) in first.2.iter().zip(&second.2) {
            assert_eq!(a.face, b.face);
            assert_eq!(a.energy_slope.to_bits(), b.energy_slope.to_bits());
        }
    }

    #[test]
    fn hilbert_xy2d_is_a_continuous_bijection_on_16x16() {
        let side = 16u32;
        let mut pts = vec![(0u32, 0u32); (side * side) as usize];
        let mut seen = vec![false; (side * side) as usize];
        for y in 0..side {
            for x in 0..side {
                let d = hilbert_xy2d(4, x, y) as usize;
                assert!(d < seen.len());
                assert!(!seen[d], "duplicate hilbert index {d}");
                seen[d] = true;
                pts[d] = (x, y);
            }
        }
        assert!(seen.iter().all(|&s| s));
        for w in pts.windows(2) {
            let dist = w[0].0.abs_diff(w[1].0) + w[0].1.abs_diff(w[1].1);
            assert_eq!(dist, 1, "non-adjacent step {:?} -> {:?}", w[0], w[1]);
        }
    }
}
