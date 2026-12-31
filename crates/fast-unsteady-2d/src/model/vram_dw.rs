//! Full VRAM-resident 2D diffusion-wave drivers for standalone single-area DW plans
//! (fixed step, and Courant stepping driven by the device maximum face Courant number).
//!
//! Experimental and unqualified: it runs only when the caller explicitly selects the
//! VRAM-resident backend (`--solver gpu-amg-vram` with the `solver.gpu_dw_vram` opt-in; see
//! `route::UNQUALIFIED_GPU_DW_VRAM`). The hybrid `gpu-amg` path never selects it, and
//! `FAST_UNSTEADY_GPU_DW_VRAM=0` (or `false`/`off`) disables it even then.

mod structures;

use self::structures::{VramConnections, step_error};
use super::adaptive_run::{
    AdaptiveSchedule, BaseClock, FixedSource, HYDROGRAPH_SNAP_SECONDS, check_region_rows,
    clock_step, fixed_source, instants_in_step, output_instants, push_adaptive_row,
    push_profile_row, short_step_check, writes_start_row,
};
use super::regions::{CalibrationRegions, RegionRun};
use super::vram_rows::{RowRules, RowState, RowStep, RowStream};
use super::{AreaOutput, AreaSummary, CourantOutput, Model, Output, StepCourant, VolumeTally};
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
use crate::pieces::Pieces;
use crate::precipitation::{GriddedRain, RainState};
use crate::reference_output::{self, Resample};
use crate::restart_output::{CheckpointClock, DayClock};
use crate::same_mesh_breach::BreachState;
use crate::start_row::{FlowRow, StartFlows, StartRow};
use crate::volume_balance::VolumeBalance;
use fast_unsteady_bundle::restart::DwRestart;
use fast_unsteady_gpu_dw_cuda::{
    CudaDwFluxBc, CudaDwNormalDepthBc, CudaDwStageBc, CudaDwStepOutput, CudaDwTransfer,
    DryStepMode, DwLinkEvaluation, DwSections, DwSnapshotLayout, DwVramCurveNumber,
    DwVramMeshInput, DwVramStepInput, GpuAmgOptions, GpuVramDwSession, IoRing,
    VelocityEnvelopeMode, async_io_enabled, options as gpu_amg_options, record_async_session,
    record_velocity_envelope_mode, vram_dw_available, vram_dw_env_enabled, vram_dw_stats,
};
use fast_unsteady_results::time::axis;
use fast_unsteady_results::twod::{AreaComputation, AreaIteration, Extremum};
use std::sync::Arc;

/// Gridded interpolation runs on the host. Keep the ordered source sum there
/// too unless explicitly requested. A host override wins over a device opt-in.
fn gridded_device_requested(vram: bool, host: bool) -> bool {
    vram && !host
}

/// Share the host's workers across storms without oversubscribing each session.
fn host_workers() -> Option<&'static Arc<rayon::ThreadPool>> {
    static POOL: std::sync::OnceLock<Option<Arc<rayon::ThreadPool>>> = std::sync::OnceLock::new();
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
            .map(Arc::new)
    })
    .as_ref()
}

fn rain_workers() -> Option<&'static rayon::ThreadPool> {
    host_workers().map(|pool| &**pool)
}

/// Smallest mesh, in faces, whose host forcing a resident driver rebuilds on the workers.
const THREADED_FORCING_FACES: usize = 65_536;

/// The host forcing of a resident driver: it feeds the output rows and the boundary faces, and the
/// device evaluates the interior terms.
fn resident_forcing<'a>(
    area: &'a FlowArea,
    boundaries: &'a [BoundaryLine],
    theta: f64,
) -> Result<FaceForcing<'a>, String> {
    let mut forcing = FaceForcing::new(area, boundaries)?.with_theta(theta);
    forcing.leave_interior_terms();
    if area.mesh.faces.len() >= THREADED_FORCING_FACES {
        forcing.set_workers(host_workers().cloned());
    }
    Ok(forcing)
}

/// The gross depth each cell takes in a step of `seconds` at its rate in `rates`, ft.
pub(super) fn step_depths(
    workers: Option<&rayon::ThreadPool>,
    rates: &[f64],
    seconds: f64,
    depths: &mut [f64],
) {
    crate::par::each_mut(workers, crate::par::Cost::Memory, depths, |cell, depth| {
        *depth = rates[cell] * seconds;
    });
}

/// Add the depths of an accepted step to the running totals.
fn add_depths(workers: Option<&rayon::ThreadPool>, depths: &[f64], totals: &mut [f64]) {
    crate::par::each_mut(workers, crate::par::Cost::Memory, totals, |cell, total| {
        *total += depths[cell];
    });
}

/// Turn rates in ft/s into cell volumes per second, refusing a negative or undefined one.
fn volume_rates(
    workers: Option<&rayon::ThreadPool>,
    mesh: &crate::mesh::Mesh,
    rates: &mut [f64],
) -> Result<(), String> {
    let refused = std::sync::atomic::AtomicBool::new(false);
    crate::par::each_mut(workers, crate::par::Cost::Memory, rates, |cell, rate| {
        if !rate.is_finite() || *rate < 0.0 {
            refused.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        *rate *= f64::from(mesh.cells[cell].surface_area);
    });
    if refused.into_inner() {
        return Err("rainfall requires finite nonnegative rates in ft/s".into());
    }
    Ok(())
}

/// Uniform rainfall evaluated on the device: the host keeps the step's scalar rate and the
/// running gross depth, and reads the loss state back for base output rows.
struct DeviceRain {
    state: RainState,
    /// Gross rain depth so far, ft, the same in every cell.
    total_depth: f64,
}

/// What a step changes on the host before it is accepted, besides the stages of the flow lines.
struct BeforeStep {
    device_rain: Option<RainState>,
    rain: Option<RainState>,
    breaches: Option<Vec<BreachState>>,
}

impl BeforeStep {
    fn of(
        device_rain: &Option<DeviceRain>,
        rain: &Option<RainState>,
        connections: Option<&VramConnections<'_>>,
    ) -> Self {
        Self {
            device_rain: device_rain.as_ref().map(|device| device.state.clone()),
            rain: rain.clone(),
            breaches: connections.map(VramConnections::breaches),
        }
    }

    fn restore(
        self,
        device_rain: &mut Option<DeviceRain>,
        rain: &mut Option<RainState>,
        connections: Option<&mut VramConnections<'_>>,
    ) {
        if let Some((device, state)) = device_rain.as_mut().zip(self.device_rain) {
            device.state = state;
        }
        *rain = self.rain;
        if let Some((links, breaches)) = connections.zip(self.breaches) {
            links.set_breaches(breaches);
        }
    }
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

    /// Rain at `rate` (ft/s) for one combined warm-up step of `seconds`, as the host
    /// `AreaRun::warm_rain`: the depth joins the cumulative rain, not the volume tally. Returns
    /// the rate the device rain takes, else fills `sources` (ft³/s) behind the host loss layer.
    fn warm_step(
        device: Option<&mut Self>,
        loss: Option<&mut LossState<'_>>,
        rate: f64,
        seconds: f64,
        mesh: &crate::mesh::Mesh,
        total_depth: &mut [f64],
        sources: &mut [f64],
    ) -> Result<Option<f64>, String> {
        let depth = rate * seconds;
        if let Some(device) = device {
            device.total_depth += depth;
            return Ok(Some(rate));
        }
        total_depth.iter_mut().for_each(|total| *total += depth);
        sources.fill(rate);
        if let Some(loss) = loss {
            loss.route_trial_in(rain_workers(), seconds, sources)?;
            loss.accept_trial();
        }
        for (source, cell) in sources.iter_mut().zip(&mesh.cells) {
            *source *= f64::from(cell.surface_area);
        }
        Ok(None)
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

    fn sync_loss_rates(
        session: &mut VramSession,
        loss: Option<&mut LossState<'_>>,
        n: usize,
        area_name: &str,
    ) -> Result<(), String> {
        let Some(loss) = loss else {
            return Ok(());
        };
        let mut rate = vec![0.0; n];
        let mut excess_rate = vec![0.0; n];
        session
            .read_cn_rates(&mut rate, &mut excess_rate)
            .map_err(|e| format!("{area_name:?} infiltration rate readback: {e}"))?;
        loss.set_accepted_curve_number_rates(&rate, &excess_rate)
    }

    fn upload_cn_restart(
        session: &mut VramSession,
        saved: &fast_unsteady_bundle::restart::CurveNumberRestart,
        area_name: &str,
    ) -> Result<(), String> {
        let excess_total: Vec<f64> = saved.excess_total().collect();
        let excess_rate: Vec<f64> = saved.excess_rate().collect();
        session
            .set_cn_state(
                &saved.rainfall,
                &saved.infiltrated,
                &saved.excess,
                &saved.dry_seconds,
                &excess_total,
                &saved.infiltration_rate,
                &excess_rate,
            )
            .map_err(|e| format!("{area_name:?} infiltration restart upload: {e}"))
    }
}

/// Calibration-region accounting of a resident run: the perimeter values come off the device
/// every step and the volume-evaluation stage at each write; the tally is the host's.
struct VramRegions<'a> {
    run: RegionRun<'a>,
    flows: Vec<f64>,
    volume_stage: Vec<f64>,
    /// Whether a model step has been booked. Until then the volumes are those of the written stage.
    stepped: bool,
}

impl<'a> VramRegions<'a> {
    /// Register the perimeter faces: from here on every device step evaluates their flows.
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
            stepped: false,
        })
    }

    /// Take the perimeter rates of the last connection warm-up step for the first row, as the host
    /// tally does (`RegionRun::new`); the totals still start at model start.
    fn take_warmup_rates(&mut self, session: &mut VramSession) -> Result<(), String> {
        self.book(session, 0.0, None)
    }

    /// Book the last accepted device step of `hours`, with the gate flows it applied.
    fn step(
        &mut self,
        session: &mut VramSession,
        hours: f64,
        connections: Option<&VramConnections<'_>>,
    ) -> Result<(), String> {
        self.stepped = true;
        self.book(session, hours, connections)
    }

    fn book(
        &mut self,
        session: &mut VramSession,
        hours: f64,
        connections: Option<&VramConnections<'_>>,
    ) -> Result<(), String> {
        session
            .read_region_flows(&mut self.flows)
            .map_err(|e| format!("calibration-region flows: {e}"))?;
        let gates = connections.map_or_else(Vec::new, VramConnections::applied_gates);
        self.run.book_perimeter(hours, &self.flows, &gates);
        Ok(())
    }

    /// Write one row of block `slot`; `stage` must be the device's current accepted stage.
    fn write(
        &mut self,
        session: &mut VramSession,
        slot: usize,
        hours: f64,
        area: &FlowArea,
        beds: &CellBeds,
        stage: &[f64],
    ) -> Result<(), String> {
        if self.stepped {
            session
                .read_volume_stage(&mut self.volume_stage)
                .map_err(|e| format!("calibration-region storage readback: {e}"))?;
        } else {
            self.volume_stage.copy_from_slice(stage);
        }
        self.run
            .write_area(slot, hours, area, beds, stage, &self.volume_stage);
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
    fast_unsteady_linalg::settings::switch("FAST_UNSTEADY_GPU_HILBERT", false)
}

/// Bijective cell and face permutation mapping native mesh IDs into 2D Hilbert spatial order
/// for GPU cache locality and `int16` delta-column CSR compression.
pub(super) struct HilbertOrder {
    /// `cell_perm[orig_cell] = dev_cell` (length `n`).
    cell_perm: Vec<usize>,
    /// `cell_inv[dev_cell] = orig_cell` (length `n`).
    cell_inv: Vec<usize>,
    /// `face_perm[orig_face] = dev_face` (length `nf`).
    face_perm: Vec<usize>,
    /// `face_inv[dev_face] = orig_face` (length `nf`).
    face_inv: Vec<usize>,
}

fn sort_keys<T: Ord + Send>(keys: &mut [T]) {
    use rayon::slice::ParallelSliceMut;
    match host_workers() {
        Some(pool) if keys.len() >= THREADED_FORCING_FACES => {
            pool.install(|| keys.par_sort_unstable());
        }
        _ => keys.sort_unstable(),
    }
}

impl HilbertOrder {
    /// `host[orig_cell]` from values in device order.
    pub(super) fn cells_to_host(&self, device: &[f64], host: &mut [f64]) {
        for (&value, &cell) in device.iter().zip(&self.cell_inv) {
            host[cell] = value;
        }
    }

    /// `host[orig_face]` from values in device order.
    pub(super) fn faces_to_host(&self, device: &[f64], host: &mut [f64]) {
        for (&value, &face) in device.iter().zip(&self.face_inv) {
            host[face] = value;
        }
    }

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
        // Every key is unique, so the order does not depend on the sort.
        sort_keys(&mut cell_keys);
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
        sort_keys(&mut face_keys);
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
    /// See [`Self::keep_unbalanced`].
    unbalanced: bool,
}

impl VramSession {
    /// A ring for asynchronous output rows, when the plugin has them and they are not switched off
    /// (`FAST_UNSTEADY_GPU_IO=sync`). Without room for one the run stays synchronous.
    fn output_ring(&mut self) -> Option<IoRing> {
        if !async_io_enabled() || !self.inner.has_io() {
            return None;
        }
        self.inner
            .io_ring()
            .inspect_err(|reason| eprintln!("[gpu-io] output stays synchronous: {reason}"))
            .ok()
    }

    /// Queue a copy of the last accepted step into `ring`.
    pub(super) fn snapshot(&mut self, ring: &IoRing) -> Result<u64, String> {
        self.inner.snapshot(ring).map_err(|e| e.to_string())
    }

    pub(super) fn snapshot_layout(&self) -> DwSnapshotLayout {
        self.inner.snapshot_layout()
    }

    pub(super) fn hilbert_order(&self) -> Option<Arc<HilbertOrder>> {
        self.hilbert.clone()
    }

    /// Whether every accepted step enters the summary extremes on the device.
    fn keeps_extremes(&self) -> bool {
        self.envelope && self.velocity_envelope
    }

    /// Keep what each later step changes, so that [`Self::undo_step`] can take it back.
    fn keep_start(&mut self) -> Result<(), String> {
        if !self.inner.can_undo() {
            return Err(vram_unavailable(&format!(
                "the loaded CUDA plugin cannot take a step back to redo it in smaller pieces; \
                 use the plugin of this release or {}",
                crate::route::FOLLOW_RAS_EXACTLY_FLAG
            )));
        }
        self.inner.keep_start().map_err(|e| e.to_string())
    }

    /// Take the session back to the start of its last step, before its envelope update.
    fn undo_step(&mut self) -> Result<(), String> {
        self.inner.undo_step().map_err(|e| e.to_string())
    }

    /// Take later steps that run out of solves short of their volume balance as HEC-RAS takes them
    /// (the iteration cap), and do not refuse them. Their record says that they did not converge.
    /// Needs [`Self::keep_start`].
    fn keep_unbalanced(&mut self, on: bool) {
        self.unbalanced = on && self.has_connections();
    }

    /// `take` a step on the device, under the rule of [`Self::keep_unbalanced`].
    fn take<E: std::fmt::Display>(
        inner: &mut GpuVramDwSession,
        unbalanced: bool,
        mut take: impl FnMut(&mut GpuVramDwSession) -> Result<CudaDwStepOutput, E>,
    ) -> Result<CudaDwStepOutput, String> {
        let first = take(inner).map_err(|e| e.to_string());
        if !unbalanced || !matches!(&first, Err(e) if crate::dw::ran_out_of_solves(e)) {
            return first;
        }
        inner.undo_step().map_err(|e| e.to_string())?;
        inner.set_iteration_cap(true).map_err(|e| e.to_string())?;
        let second = take(inner).map_err(|e| e.to_string());
        inner.set_iteration_cap(false).map_err(|e| e.to_string())?;
        // HEC-RAS reports a step that ends where it began as converged, whatever its volumes.
        second.map(|out| CudaDwStepOutput {
            converged: 0,
            ..out
        })
    }

    /// Take one step. `gridded`: the sources are gross rain rates. `links`: the most structure
    /// flows an evaluation gives, and the evaluation itself in host numbering.
    fn step(
        &mut self,
        input: &DwVramStepInput<'_>,
        gridded: bool,
        links: Option<(usize, &mut DwLinkEvaluation<'_>)>,
    ) -> Result<CudaDwStepOutput, String> {
        let order = self.hilbert.clone();
        let mut mapped_links = links.map(|(capacity, evaluate)| {
            let map = move |phase: i32, iteration: i32, stages: &[f64], out: &mut Vec<_>| {
                let moving = evaluate(phase, iteration, stages, out)?;
                if let Some(h) = &order {
                    for flow in out.iter_mut() {
                        map_transfer(h, flow);
                    }
                }
                Ok(moving)
            };
            (capacity, map)
        });
        let (inner, unbalanced) = (&mut self.inner, self.unbalanced);
        let mut take = |input: &DwVramStepInput<'_>| {
            Self::take(inner, unbalanced, |inner| match &mut mapped_links {
                Some((capacity, map)) => inner.step_linked(input, gridded, *capacity, map),
                None if gridded => inner.step_gridded(input),
                None => inner.step(input),
            })
        };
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
            take(&mapped)?
        } else {
            take(input)?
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

    fn has_outer_stage(&self) -> bool {
        self.inner.has_outer_stage()
    }

    fn read_outer_stage(&mut self, out_stage: &mut [f64]) -> Result<(), String> {
        let Some(h) = &self.hilbert else {
            return self
                .inner
                .read_outer_stage(out_stage)
                .map_err(|e| e.to_string());
        };
        self.cell_tmp.resize(h.cell_inv.len(), 0.0);
        self.inner
            .read_outer_stage(&mut self.cell_tmp)
            .map_err(|e| e.to_string())?;
        for (dev_c, &orig_c) in h.cell_inv.iter().enumerate() {
            out_stage[orig_c] = self.cell_tmp[dev_c];
        }
        Ok(())
    }

    fn has_curve_number(&self) -> bool {
        self.inner.has_curve_number()
    }

    #[allow(clippy::too_many_arguments)]
    fn set_cn_state(
        &mut self,
        rainfall: &[f64],
        infiltrated: &[f64],
        excess: &[f64],
        dry_seconds: &[f64],
        excess_total: &[f64],
        rate: &[f64],
        excess_rate: &[f64],
    ) -> Result<(), String> {
        let Some(h) = &self.hilbert else {
            return self
                .inner
                .set_cn_state(
                    rainfall,
                    infiltrated,
                    excess,
                    dry_seconds,
                    excess_total,
                    rate,
                    excess_rate,
                )
                .map_err(|e| e.to_string());
        };
        let permute =
            |src: &[f64]| -> Vec<f64> { h.cell_inv.iter().map(|&orig_c| src[orig_c]).collect() };
        self.inner
            .set_cn_state(
                &permute(rainfall),
                &permute(infiltrated),
                &permute(excess),
                &permute(dry_seconds),
                &permute(excess_total),
                &permute(rate),
                &permute(excess_rate),
            )
            .map_err(|e| e.to_string())
    }

    fn read_cn_rates(&mut self, rate: &mut [f64], excess_rate: &mut [f64]) -> Result<(), String> {
        let Some(h) = &self.hilbert else {
            return self
                .inner
                .read_cn_rates(rate, excess_rate)
                .map_err(|e| e.to_string());
        };
        let n = h.cell_inv.len();
        let mut r = vec![0.0; n];
        let mut er = vec![0.0; n];
        self.inner
            .read_cn_rates(&mut r, &mut er)
            .map_err(|e| e.to_string())?;
        for (dev_c, &orig_c) in h.cell_inv.iter().enumerate() {
            rate[orig_c] = r[dev_c];
            excess_rate[orig_c] = er[dev_c];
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

    /// Choose the step-start active grid on the device as the host engine does, from the wet
    /// cells, these structure cells and these boundary-condition cells (host numbering).
    fn set_active_seeds(
        &mut self,
        structures: Vec<usize>,
        boundaries: Vec<usize>,
    ) -> Result<(), String> {
        let h = self.hilbert.as_ref();
        let [structures, boundaries] = [structures, boundaries].map(|mut cells| {
            cells.sort_unstable();
            cells.dedup();
            cells
                .into_iter()
                .map(|c| h.map_or(c, |h| h.cell_perm[c]) as i32)
                .collect::<Vec<_>>()
        });
        if !self
            .inner
            .set_active_seeds(&structures, &boundaries)
            .map_err(|e| e.to_string())?
        {
            eprintln!(
                "[gpu-amg-vram] the loaded CUDA plugin has no active-grid export: local grids \
                 are bounded by the whole mesh (the host bounds them by the step's active grid)"
            );
        }
        Ok(())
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

    /// Read these faces another way and lower these beds from the next step on (host
    /// numbering).
    fn set_sections(&mut self, sections: &DwSections) -> Result<(), String> {
        let mapped;
        let sections = match &self.hilbert {
            None => sections,
            Some(h) => {
                let mut device = sections.clone();
                for face in &mut device.faces {
                    *face = h.face_perm[*face as usize] as i32;
                }
                for (cell, ..) in &mut device.cells {
                    *cell = h.cell_perm[*cell as usize] as i32;
                }
                mapped = device;
                &mapped
            }
        };
        (self.inner.set_sections(sections)).map_err(|e| format!("same-mesh sections: {e}"))
    }

    /// The flow areas (host face, area) the last step's velocities are reported over.
    fn set_face_areas(&mut self, areas: &[(usize, f64)]) -> Result<(), String> {
        let h = self.hilbert.as_ref();
        let (faces, areas): (Vec<i32>, Vec<f64>) = areas
            .iter()
            .map(|&(face, area)| (h.map_or(face, |h| h.face_perm[face]) as i32, area))
            .unzip();
        (self.inner.set_face_areas(&faces, &areas)).map_err(|e| format!("weir face areas: {e}"))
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

/// Give a structure flow the device's cell and face numbers.
fn map_transfer(h: &HilbertOrder, flow: &mut CudaDwTransfer) {
    for cell in [&mut flow.cell_a, &mut flow.cell_b] {
        *cell = h.cell_perm[*cell as usize] as i32;
    }
    if flow.face >= 0 {
        flow.face = h.face_perm[flow.face as usize] as i32;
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
    fast_unsteady_linalg::settings::switch("FAST_UNSTEADY_GPU_VRAM_ENVELOPE_CHECK", false)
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
        links: Option<&VramConnections<'_>>,
    ) -> Result<Option<Self>, String> {
        if !summary || !velocity_envelope_check_enabled() {
            return Ok(None);
        }
        let mut forcing = FaceForcing::new(area, bc)?.with_theta(theta);
        if let Some(links) = links {
            links.omit_pressure_faces(&mut forcing);
        }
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
        links: Option<&VramConnections<'_>>,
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
            links,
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
    /// The cells' beds before a connection crest lowered any; `None` where none did.
    cell_own_bed: Option<Vec<f32>>,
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

/// Four independent pieces of work, at once when the caller is on a pool.
fn join4<A: Send, B: Send, C: Send, D: Send>(
    a: impl FnOnce() -> A + Send,
    b: impl FnOnce() -> B + Send,
    c: impl FnOnce() -> C + Send,
    d: impl FnOnce() -> D + Send,
) -> (A, B, C, D) {
    if rayon::current_thread_index().is_none() {
        return (a(), b(), c(), d());
    }
    let ((a, b), (c, d)) = rayon::join(|| rayon::join(a, b), || rayon::join(c, d));
    (a, b, c, d)
}

/// The upload arrays of an area.
///
/// The sections below are independent of one another once the device order stands, so each is built
/// as a serial loop on a worker of its own.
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

    let upper_rows = || {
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
        (upper_row_ptr, upper_col_idx, face_upper_slot)
    };

    let gradient_rows = || -> Result<_, String> {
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
        Ok((
            face_inv_dist,
            face_output_inv_dist,
            grad_row_ptr,
            grad_nbr_face,
            grad_weight,
        ))
    };

    let cell_arrays = || {
        let cell_min_elev: Vec<f32> = (0..n)
            .map(|dev_c| mesh.cells[dev_to_cell(dev_c)].minimum_elevation)
            .collect();
        let cell_own_bed = (!mesh.own_beds.is_empty()).then(|| {
            let mut own = cell_min_elev.clone();
            for &(cell, bed) in &mesh.own_beds {
                own[cell_to_dev(cell)] = bed;
            }
            own
        });
        let cell_surface_area: Vec<f32> = (0..n)
            .map(|dev_c| mesh.cells[dev_to_cell(dev_c)].surface_area)
            .collect();
        (cell_min_elev, cell_own_bed, cell_surface_area)
    };
    let face_arrays = || {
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
        (face_cell_a, face_cell_b, face_length, face_min_elev)
    };
    let boundary_arrays = || {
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
        (face_is_boundary, face_boundary_sign, face_type)
    };
    // Packed cell-face adjacency: the face index in the low 31 bits, the high bit set for a
    // -1 orientation.
    let cell_faces = || -> Result<_, String> {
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
        Ok((cell_face_offsets, cell_face_entries))
    };
    let cell_tables = || -> Result<_, String> {
        let mut cell_htab_offsets: Vec<u32> = Vec::with_capacity(n + 1);
        let entries = area.tables.cell_volume.values.as_slice().len();
        let mut cell_htab_elev = Vec::with_capacity(entries);
        let mut cell_htab_vol = Vec::with_capacity(entries);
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
        Ok((cell_htab_offsets, cell_htab_elev, cell_htab_vol))
    };
    let face_tables = || -> Result<_, String> {
        let mut face_htab_offsets: Vec<u32> = Vec::with_capacity(nf + 1);
        let entries = area.tables.face_area.values.as_slice().len();
        let mut face_htab_elev = Vec::with_capacity(entries);
        let mut face_htab_area = Vec::with_capacity(entries);
        let mut face_htab_perim = Vec::with_capacity(entries);
        let mut face_htab_manning_n = Vec::with_capacity(entries);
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
        Ok((
            face_htab_offsets,
            face_htab_elev,
            face_htab_area,
            face_htab_perim,
            face_htab_manning_n,
        ))
    };

    let both = || {
        join4(
            || join4(upper_rows, gradient_rows, cell_faces, face_tables),
            cell_tables,
            || (cell_arrays(), boundary_arrays()),
            face_arrays,
        )
    };
    let (rows, cell_tables, (cell_arrays, boundary_arrays), face_arrays) = match host_workers() {
        Some(pool) if nf >= THREADED_FORCING_FACES => pool.install(both),
        _ => both(),
    };
    let (
        (upper_row_ptr, upper_col_idx, face_upper_slot),
        gradient_rows,
        cell_face_rows,
        face_tables,
    ) = rows;
    let (face_inv_dist, face_output_inv_dist, grad_row_ptr, grad_nbr_face, grad_weight) =
        gradient_rows?;
    let (cell_min_elev, cell_own_bed, cell_surface_area) = cell_arrays;
    let (cell_face_offsets, cell_face_entries) = cell_face_rows?;
    let (cell_htab_offsets, cell_htab_elev, cell_htab_vol) = cell_tables?;
    let (face_htab_offsets, face_htab_elev, face_htab_area, face_htab_perim, face_htab_manning_n) =
        face_tables?;
    let (face_cell_a, face_cell_b, face_length, face_min_elev) = face_arrays;
    let (face_is_boundary, face_boundary_sign, face_type) = boundary_arrays;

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
        cell_own_bed,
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

/// The certified stop a same-mesh breach session needs: `schur-collatz` when a link
/// carries a breach and the user named no certified-stop form of their own.
///
/// Root cause of the p03 1-cell L2 miss (0.0129 ft, cell 17721, one cell-time, both
/// breach plans): the cut face of an open breach couples a lowered, near-dry cell to
/// wet neighbours, where the default certified estimate is not a bound on the true
/// stage error (see `docs/gpu-dw-vram.md`: at a sliver or dry cell coupled to a wet
/// one the true error can be many times the estimate), so the device accepted a
/// stage the host solvers (oneMKL/faer, and `--solver gpu-amg`) solve past. The
/// Schur-Collatz barrier is the documented sound stop for exactly those rows.
fn breach_cert_mode(links: &[crate::same_mesh_link::SameMeshLink]) -> Option<&'static str> {
    let breached = links.iter().any(|link| link.breach_identity().is_some());
    let user_set = std::env::var_os("FAST_UNSTEADY_GPU_DW_CERT_MODE")
        .is_some_and(|v| !v.is_empty())
        || std::env::var_os("FAST_UNSTEADY_GPU_AMG_CERT_STRICT").is_some_and(|v| !v.is_empty());
    (breached && !user_set).then_some("schur-collatz")
}

/// The AMG residual tolerance a same-mesh link session needs: the host
/// solvers (faer/oneMKL) solve each system directly, so a session carrying
/// a same-mesh link solves its device systems to near machine precision by
/// default (`1e-13` relative residual). At the default `1e-9` the p03
/// plans' cell 17721 — whose stage alternates by about 2 ft between 30 s
/// steps in HEC-RAS itself — lands one step out of phase in one output row
/// (0.0109 ft). At `1e-13` both p03 plans grade 0.00995 ft over
/// every cell and row. The trigger is the link, not
/// an active breach: p03d carries the link with its breach inactive and
/// missed identically until tightened. A user-named tolerance stands.
fn same_mesh_tol_for(linked: bool, user_set: bool) -> Option<f64> {
    (linked && !user_set).then_some(1e-13)
}

fn same_mesh_tol_mode(links: &[crate::same_mesh_link::SameMeshLink]) -> Option<f64> {
    let user_set = std::env::var_os("FAST_UNSTEADY_GPU_AMG_TOL").is_some_and(|v| !v.is_empty());
    same_mesh_tol_for(!links.is_empty(), user_set)
}

/// Tighten `opts` for a same-mesh link session; a no-op without a link or
/// with a user-named tolerance.
fn select_breach_tol(opts: &mut GpuAmgOptions, links: &[crate::same_mesh_link::SameMeshLink]) {
    if let Some(tol) = same_mesh_tol_mode(links) {
        opts.tol = tol;
        eprintln!("[gpu-amg-vram] same-mesh link: AMG tolerance {tol:.0e}");
    }
}

/// Build a VRAM-resident 2D DW CUDA session from a [`FlowArea`] and initial physical cell stages.
pub(crate) fn build_vram_session(
    area: &FlowArea,
    initial_stage: &[f64],
    curve_number: Option<&CurveNumberArrays>,
    opts: GpuAmgOptions,
    breach_cert: bool,
) -> Result<VramSession, String> {
    let n = area.mesh.physical_cell_count;
    let nf = area.mesh.faces.len();
    let fixed = StaticUpload::of(area)?;
    let hilbert = fixed.hilbert.clone();
    // Most sessions use the mesh order. Borrow the five cell arrays there
    // instead of allocating another 40 bytes per cell during the upload.
    fn ordered<'a>(
        values: &'a [f64],
        n: usize,
        order: Option<&HilbertOrder>,
    ) -> std::borrow::Cow<'a, [f64]> {
        match order {
            Some(h) => (0..n)
                .map(|i| values[h.cell_inv[i]])
                .collect::<Vec<_>>()
                .into(),
            None => (&values[..n]).into(),
        }
    }
    let initial_stage_dev = ordered(initial_stage, n, hilbert.as_deref());
    let cn_perm = curve_number.map(|c| {
        (
            ordered(&c.retention, n, hilbert.as_deref()),
            ordered(&c.abstraction, n, hilbert.as_deref()),
            ordered(&c.minimum_rate, n, hilbert.as_deref()),
            ordered(&c.pervious, n, hilbert.as_deref()),
            c.reset_seconds,
            c.native_rounding,
        )
    });
    let input = DwVramMeshInput {
        num_cells: n,
        num_faces: nf,
        cell_min_elev: &fixed.cell_min_elev,
        cell_own_bed: fixed.cell_own_bed.as_deref(),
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

    let mut inner =
        GpuVramDwSession::with_breach_stop(&input, opts, breach_cert).map_err(|e| e.to_string())?;
    // The device has copied the tables. Release this session's shared upload
    // before allocating further host scratch (another concurrent upload can still own it).
    drop(fixed);
    drop(initial_stage_dev);
    drop(cn_perm);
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
        unbalanced: false,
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
    beds: &CellBeds,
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
                    beds.stored_stage(cell, cell_stage[cell]),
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

/// The water the withdrawing flow lines take out of the area in a device step, ft³: the limited
/// face flows the device imposes, as the host tally books them.
fn withdrawn_volume(
    area: &FlowArea,
    boundaries: &[BoundaryLine],
    time_seconds: f64,
    step_seconds: f64,
    flux: &[CudaDwFluxBc],
) -> f64 {
    let mut rows = flux.iter();
    let mut withdrawn = 0.0;
    for bc in boundaries {
        let BoundaryKind::Flow { series, .. } = &bc.kind else {
            continue;
        };
        let taken: f64 = (rows.by_ref().take(bc.faces.len()))
            .filter_map(|item| {
                let (_, sign) = area.mesh.boundary_cell(item.face as usize)?;
                Some(f64::from(sign) * item.discharge)
            })
            .sum();
        if sampled_flow(series, time_seconds, 1.0, None) < 0.0 {
            withdrawn += taken.abs() * step_seconds;
        }
    }
    withdrawn
}

/// The opt-in [`VolumeBalance`] of a device run. The cells are summed on the device; a plugin
/// without that export has its stages read back and summed here.
struct DeviceBalance {
    balance: VolumeBalance,
    on_device: bool,
    stage: Vec<f64>,
}

impl DeviceBalance {
    fn start(
        session: &mut VramSession,
        area: &FlowArea,
        storage: f64,
    ) -> Result<Option<Self>, String> {
        let Some(balance) = VolumeBalance::start(&area.name, || storage)? else {
            return Ok(None);
        };
        Ok(Some(Self {
            balance,
            on_device: (session.inner.start_volume_audit()).map_err(|e| e.to_string())?,
            stage: Vec::new(),
        }))
    }

    /// Enter the step the device accepted last; see [`VolumeBalance::step`].
    fn step(
        &mut self,
        session: &mut VramSession,
        area: &FlowArea,
        beds: &CellBeds,
        end_seconds: f64,
        net_in: f64,
    ) -> Result<(), String> {
        let storage = if self.on_device {
            let audit = (session.inner.read_volume_audit())
                .map_err(|e| format!("{:?} volume balance: {e}", area.name))?
                .ok_or("the plugin lost its volume audit")?;
            self.balance
                .device_faces(audit.cumulative_error, audit.worst_error);
            audit.storage
        } else {
            self.stage.resize(area.mesh.physical_cell_count, 0.0);
            session
                .read_state(Some(&mut self.stage), None)
                .map_err(|e| format!("{:?} volume balance: {e}", area.name))?;
            storage_of(area, beds, &self.stage)
        };
        self.balance.step(end_seconds, storage, net_in)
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
    links: Option<&VramConnections<'_>>,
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
        links,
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
    links: Option<&VramConnections<'_>>,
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
    rebuild_step_forcing(
        links,
        forcing,
        prev_stage,
        line_stages_before,
        face_stages_before,
        time_seconds,
        warmup_ramp,
        step_seconds,
        implicit_seconds,
        prev_discharge_for_withdrawal,
    )
}

/// The boundary forcing of a step that started at `prev_stage`, as its solve saw it.
#[allow(clippy::too_many_arguments)]
pub(super) fn rebuild_step_forcing(
    links: Option<&VramConnections<'_>>,
    forcing: &mut FaceForcing<'_>,
    prev_stage: &[f64],
    line_stages_before: &[Option<f32>],
    face_stages_before: &[f32],
    time_seconds: f64,
    warmup_ramp: Option<f32>,
    step_seconds: f64,
    implicit_seconds: f64,
    prev_discharge_for_withdrawal: Option<&[f64]>,
) -> Result<(), String> {
    forcing.sync_flow_stage_state(line_stages_before, face_stages_before);
    if let Some(links) = links {
        links.set_step_sections(forcing);
    }
    forcing.update_with_ramp(
        prev_stage,
        time_seconds,
        1.0,
        warmup_ramp,
        implicit_seconds,
        &[],
    )?;
    if let Some(prev_q) = prev_discharge_for_withdrawal {
        forcing.limit_withdrawals(prev_q, step_seconds, &[]);
    }
    if let Some(links) = links {
        links.set_step_flows(forcing);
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
    if s.cert_mode == "enclosure" {
        eprintln!(
            "[gpu-amg-vram] enclosure shown={} not_shown={} extra_iters={}",
            s.enclosure_shown, s.enclosure_not_shown, s.enclosure_extra_iters,
        );
    }
}

/// `cells` is the area's physical cell count: the record holds the solved grid's share of it.
fn iteration_from_vram(out: &CudaDwStepOutput, cells: usize) -> AreaIteration {
    if out.active_cells < 0 {
        // An empty local grid ended the step (HEC-RAS 6.6).
        crate::step_stats::device(out.iterations, out.total_krylov_iters, out.solve_ms);
        return crate::dw::empty_grid_record(
            out.iterations.max(0) as usize,
            out.outer_iterations.saturating_sub(1).max(0) as usize,
        );
    }
    let percent_active = match out.active_cells {
        1.. => (100.0 * (f64::from(out.active_cells) / cells as f64)) as f32,
        _ => 100.0,
    };
    crate::step_stats::device(out.iterations, out.total_krylov_iters, out.solve_ms);
    dw_iteration_record(
        out.iterations.max(0) as usize,
        out.outer_iterations.saturating_sub(1).max(0) as usize,
        (out.max_res_depth, out.max_res_cell),
        (out.max_correction, out.max_corr_cell),
        out.converged != 0,
        percent_active,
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
        let saved_cn = self.restart.as_ref().and_then(|r| r.loss.as_ref());
        let writes_cn = !self.restart_targets.is_empty() && self.infiltration[0].is_some();
        let lib = fast_unsteady_gpu_dw_cuda::AgmgLibrary::global().ok();
        let cn_plugin_ready = (!saved_cn.is_some()
            || lib.is_some_and(fast_unsteady_gpu_dw_cuda::AgmgLibrary::has_cn_set_state))
            && (!writes_cn
                || lib.is_some_and(fast_unsteady_gpu_dw_cuda::AgmgLibrary::has_cn_rates));

        // A step over a bed that a breach has just lowered adds a term to the cell sources
        // (`CellBeds::missing_water`), so the host makes the sources of such a run.
        let breached = (self.same_mesh_links.iter()).any(|link| link.breach_identity().is_some());
        let (uniform, cn) = if !breached && (cn_plugin_ready || self.infiltration[0].is_none()) {
            self.device_rain().unzip()
        } else {
            (None, None)
        };
        let mut cn = cn.flatten();
        let mut grid = !breached
            && uniform.is_none()
            && self.precipitation.is_some()
            && !hilbert_env_enabled()
            && gridded_device_requested(
                fast_unsteady_linalg::settings::switch("FAST_UNSTEADY_GPU_VRAM_RAIN", false),
                fast_unsteady_linalg::settings::switch("FAST_UNSTEADY_GPU_HOST_RAIN", false),
            )
            && lib.is_some_and(fast_unsteady_gpu_dw_cuda::AgmgLibrary::has_gridded_rain);
        if grid && let Some(loss) = &self.infiltration[0] {
            if cn_plugin_ready {
                cn = loss.curve_number_arrays();
                grid = cn.is_some();
            } else {
                grid = false;
            }
        }
        let breach_cert = breach_cert_mode(&self.same_mesh_links).is_some();
        let mut session = build_vram_session(area, initial_stage, cn.as_ref(), opts, breach_cert)?;
        if self.redo_halvings > 0 {
            session.keep_start()?;
        }
        if session.has_curve_number()
            && let Some(saved_loss) = saved_cn
        {
            DeviceRain::upload_cn_restart(&mut session, saved_loss, &area.name)?;
        }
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
        self.resident_form_refusal(courant)
            .or_else(|| self.resident_build_refusal())
    }

    /// Why `solve` refuses this plan on the resident backend for its form, whichever device path
    /// it takes and whatever the build, the environment and the card are. `capabilities` asks the
    /// same question of the model it routed (`route::planned_resident_refusal`).
    pub(crate) fn resident_plan_refusal(&self) -> Option<String> {
        if self.needs_device_areas() {
            self.device_areas_form_refusal()
        } else {
            self.resident_form_refusal(self.native_courant.is_some())
        }
        .map(|reason| resident_refusal_text(&reason))
    }

    /// What of this run no device path takes: a switch, or a build or card without the engine.
    fn resident_build_refusal(&self) -> Option<String> {
        first_failing([
            (
                self.strict_volume || crate::dw::strict_volume_from_env() != Ok(false),
                "FAST_UNSTEADY_STRICT_VOLUME",
            ),
            (
                !vram_dw_env_enabled(),
                "FAST_UNSTEADY_GPU_DW_VRAM is set to an off value",
            ),
            (
                !vram_dw_available(),
                "the loaded CUDA plugin has no resident entry points",
            ),
        ])
    }

    /// Whether a flow line takes water out of a mesh that gets rain.
    fn withdraws_under_rain(&self) -> bool {
        self.precipitation.is_some()
            && self.boundaries.iter().flatten().any(|line| {
                matches!(&line.kind, BoundaryKind::Flow { series, .. }
                    if series.has_negative_ordinate())
            })
    }

    fn resident_form_refusal(&self, courant: bool) -> Option<String> {
        let rules_ok = if courant {
            courant_vram_rules_supported(self.rules)
        } else {
            fixed_step_vram_rules_supported(self.rules)
        };
        first_failing([
            (
                self.internal_lines.iter().any(|lines| !lines.is_empty()),
                "an internal boundary-condition line",
            ),
            (self.geometry.areas.len() != 1, "more than one 2D area"),
            (self.evapotranspiration.is_some(), "evapotranspiration"),
            (
                // The device limits a withdrawal by the stored water and the inflow of the step
                // before ([`FaceForcing::limit_withdrawals`] also counts the rain of the step).
                self.withdraws_under_rain(),
                "a flow line that withdraws water under rain",
            ),
            (self.pool_connection.is_some(), "a storage-area connection"),
            (!self.mesh_links.is_empty(), "a two-mesh (2D to 2D) link"),
            (!self.bridges.is_empty(), "a bridge"),
            (
                courant != self.native_courant.is_some(),
                "the plan's time-step control is not this driver's",
            ),
            (
                self.corrections.face_courant_record,
                "the face Courant record correction",
            ),
            (
                // The device's largest Courant number takes in the faces of a weir equation, which
                // HEC-RAS leaves out (`FaceForcing::weir_faces`): the steps would be cut too soon.
                courant && (self.same_mesh_links.iter()).any(|link| link.has_equation_overflow()),
                "overflow by the weir equation under Courant stepping",
            ),
            (
                !rules_ok,
                "an assumed rule that changes the device arithmetic (only the Courant ladder \
                 switches are honoured, and on a fixed step they act nowhere)",
            ),
            (
                self.areas[0].step.native_partial_structure_seeds,
                "local-grid structure seeds",
            ),
        ])
    }

    /// Give the device the step rules of the plan's same-mesh connections and the iteration cap,
    /// or refuse a plugin without the entry points they need.
    fn set_connection_rules(&self, session: &mut VramSession) -> Result<(), String> {
        let iteration_cap = self.areas[0].step.native_iteration_cap;
        if VramConnections::need_structures(&self.same_mesh_links)
            && !session.inner.has_structures()
        {
            return Err(vram_unavailable(
                "a same-mesh connection with a gate, culvert, weir equation or breach needs the \
                 structure entry points, which the loaded CUDA plugin does not have",
            ));
        }
        if (iteration_cap || !self.same_mesh_links.is_empty()) && !session.has_connections() {
            return Err(vram_unavailable(
                "same-mesh connections and the iteration cap need the internal-connection entry \
                 points, which the loaded CUDA plugin does not have",
            ));
        }
        if iteration_cap {
            session.set_iteration_cap(true)?;
        }
        // The rule acts only on a step whose structure flows still move (`DiffusionWave::step`).
        let outlets = self.same_mesh_links.iter().any(|link| link.has_outlets());
        if self.ruleset == fast_unsteady_bundle::ruleset::RuleSet::Hecras66
            && outlets
            && !session
                .inner
                .set_empty_grid_rule(true)
                .map_err(|e| format!("HEC-RAS 6.6 empty-grid rule: {e}"))?
        {
            return Err(vram_unavailable(
                "a HEC-RAS 6.6 plan with a gate, culvert or weir equation inside the mesh needs \
                 fu_gpu_dw_set_empty_grid_rule, which the loaded CUDA plugin does not have",
            ));
        }
        Ok(())
    }

    /// Seed the step-start active grid with the cells beside gates, culverts and weir equations
    /// and those of the boundary-condition lines, as the host engine seeds them.
    fn seed_active_grid(&self, session: &mut VramSession) -> Result<(), String> {
        let mesh = &self.geometry.areas[0].mesh;
        let structures = self
            .same_mesh_links
            .iter()
            .flat_map(crate::same_mesh_link::SameMeshLink::active_grid_seeds)
            .collect();
        let boundaries = self.boundaries[0]
            .iter()
            .flat_map(|line| line.faces.iter())
            .filter_map(|face| mesh.boundary_cell(face.index).map(|(cell, _)| cell))
            .collect();
        session.set_active_seeds(structures, boundaries)
    }

    /// The same-mesh connections of a resident run that starts from `state`: their cells and
    /// faces watched on the device, and the faces a weir equation prescribes left out of the
    /// pressure gradients of `forcing`.
    fn watch_connections(
        &self,
        session: &mut VramSession,
        forcing: &mut FaceForcing<'_>,
        state: &Step,
    ) -> Result<VramConnections<'_>, String> {
        let links = VramConnections::new(
            self.same_mesh_links.iter().collect(),
            &self.geometry.areas[0],
            self.gate_flow_tolerance,
            state,
        );
        links.register(session)?;
        links.omit_pressure_faces(forcing);
        Ok(links)
    }

    /// Attempt to run a standalone single-area fixed-step 2D DW plan 100% in GPU VRAM.
    ///
    /// Returns `Ok(None)` when the plan or the build does not qualify: anything but one
    /// fixed-step 7.0 diffusion-wave area (two-mesh and storage-area connections, bridges, a
    /// restart start with a loss state, additional or reference outputs, a Courant clock,
    /// local-grid structure seeds, the face Courant record correction or an assumed rule),
    /// `FAST_UNSTEADY_GPU_DW_VRAM` set to an off value, or a plugin without the resident entry
    /// points (and, for same-mesh connections or the iteration cap, without the connection entry
    /// points). The caller (the explicit VRAM-resident backend) refuses then; nothing falls back
    /// to the hybrid path.
    ///
    /// Same-mesh connections run on the device with the rest of the mesh ([`structures`]): an
    /// overflow through crest tables crosses the connection faces in the solve itself, gates,
    /// culverts, weir equations and the pipe of a breach are evaluated on the host from the few
    /// watched cells they read, and an open breach changes the sections the device reads. The
    /// start runs the combined connection warm-up, rain included, as the host driver does.
    pub(crate) fn try_run_fixed_step_vram(
        &self,
        hydrograph_seconds: i64,
        envelope_only: bool,
    ) -> Result<Option<Output>, String> {
        // The scope holds the thread that records the rows.
        std::thread::scope(|scope| self.fixed_step_vram(scope, hydrograph_seconds, envelope_only))
    }

    fn fixed_step_vram<'scope, 'env: 'scope>(
        &'env self,
        scope: &'scope std::thread::Scope<'scope, 'env>,
        hydrograph_seconds: i64,
        envelope_only: bool,
    ) -> Result<Option<Output>, String> {
        if let Some(reason) = self.vram_disqualifier(false) {
            return Err(vram_unavailable(&reason));
        }
        if hydrograph_seconds <= 0 || !self.base_step.divides(hydrograph_seconds) {
            return Err("DSS hydrograph interval must fall on the computation grid".into());
        }

        let area = &self.geometry.areas[0];
        let mesh = &area.mesh;
        // The backend was explicitly selected, so the hybrid solver's small-system cutoff
        // (`min_n`) does not apply: every qualifying mesh steps on the device.
        let mut opts = *gpu_amg_options();

        let setup = &self.areas[0];
        let bc = &self.boundaries[0];
        let initial_stage = self.vram_initial_stage()?;
        let restarted = self.restart.is_some();

        select_breach_tol(&mut opts, &self.same_mesh_links);
        let (mut session, mut device_rain, gridded) =
            self.rain_session(area, &initial_stage, opts)?;
        if self.additional.cell_water_surface_error && !session.has_outer_stage() {
            return Err(vram_unavailable(
                "Cell Water Surface Error needs fu_gpu_dw_read_outer_stage, which the loaded \
                 CUDA plugin does not have",
            ));
        }
        let same_mesh = !self.same_mesh_links.is_empty();
        self.set_connection_rules(&mut session)?;
        self.seed_active_grid(&mut session)?;

        // The loop counts in ticks of the computation interval's clock, as the host driver does.
        let clock = self.base_step;
        let base = clock.ticks();
        // A window may end between output intervals; the tail advances to the end (the host
        // fixed-step driver).
        let duration = self.end - self.start;
        let whole_window = duration >= 0 && clock.divides(duration);
        if restarted && !whole_window {
            return Err("restart window must end on a fixed computation step".into());
        }
        let base_end = if whole_window {
            super::last_base_row(self.start, self.end, self.output_seconds)
        } else {
            self.end
        };
        let times = axis(self.start, base_end, self.output_seconds)?;
        let tail = (base_end < self.end).then_some(self.end);
        let hydrograph_due = |time: i64| time % clock.ticks_in(hydrograph_seconds) == 0;

        let mut forcing = resident_forcing(area, bc, setup.warm_theta)?;
        let mut flow_stages: Vec<Option<f32>> = vec![None; bc.len()];
        // Per-face stored stages of imposed-flow lines, as the host forcing holds them,
        // plus the snapshots from before the last modeled step for output-row replays.
        let mut flow_face_stages: Vec<f32> =
            mesh.faces.iter().map(|f| f.minimum_elevation).collect();
        let mut last_line_stages_before: Vec<Option<f32>> = vec![None; bc.len()];
        let mut last_face_stages_before: Vec<f32> = flow_face_stages.clone();
        let mut prev_stage_buf = vec![0.0; mesh.physical_cell_count];
        let mut outer_stage_buf = if self.additional.cell_water_surface_error {
            vec![0.0; mesh.physical_cell_count]
        } else {
            Vec::new()
        };
        let mut stage_bcs: Vec<CudaDwStageBc> = Vec::new();
        let mut flux_bcs: Vec<CudaDwFluxBc> = Vec::new();
        let mut nd_bcs: Vec<CudaDwNormalDepthBc> = Vec::new();
        let mut sources = vec![0.0; mesh.physical_cell_count];
        let mut loss = self.infiltration[0].as_deref().map(InfiltrationLoss::state);
        if let (Some(l), Some(saved_loss)) = (
            loss.as_mut(),
            self.restart.as_ref().and_then(|r| r.loss.as_ref()),
        ) {
            l.restore_curve_number(saved_loss)?;
        }
        let mut rain_state = self.precipitation.as_ref().map(|rain| rain.state(0));
        let mut rain_step_depth = vec![0.0; mesh.physical_cell_count];
        let mut rain_total_depth = vec![0.0; mesh.physical_cell_count];
        let start_row = RowStart::of(
            self,
            setup.warm_seconds,
            self.connection_warmup_steps > 0 || same_mesh,
        );
        let reference = self.reference_locations.first().filter(|l| !l.is_empty());

        let mut state = Step {
            stage: initial_stage,
            discharge: vec![0.0; mesh.faces.len()],
            iterations: 0,
            maximum_volume_residual: 0.0,
        };
        // Watched from before the warm-up, so its last step leaves its start stage behind.
        let mut connections = if same_mesh {
            Some(self.watch_connections(&mut session, &mut forcing, &state)?)
        } else {
            None
        };
        // The mesh's own beds: those of a run without connections. A breach lowers others.
        let own_beds = CellBeds::of(mesh);
        macro_rules! beds {
            () => {
                connections.as_ref().map_or(&own_beds, |links| links.beds())
            };
        }
        let mut output =
            AreaOutput::new(mesh, bc, if envelope_only { 0 } else { times.len() }, true);
        output.envelope_only = envelope_only;
        output.reference = reference.map(|l| {
            reference_output::Samples::new(
                l,
                mesh,
                self.reference_start(self.initial_elevations[0]),
            )
        });
        let mut velocity_envelope_started = vec![false; mesh.faces.len()];
        let mut volume = VolumeTally {
            rain_area: self.precipitation.as_ref().map(|_| {
                mesh.cells[..mesh.physical_cell_count]
                    .iter()
                    .map(|cell| f64::from(cell.surface_area))
                    .sum()
            }),
            book_withdrawals: self.corrections.bc_withdrawal_volume,
            ..VolumeTally::default()
        };
        let mut last_diag = crate::dw::starting_record();

        // Warmup steps (100% in VRAM, zero readback during warmup).
        // Two step series, as on the hybrid path: `last_step_seconds` is the step just
        // taken (the warm-up step at event time zero, as the native computations record
        // shows), while `accepted_step_seconds` is the modeled step the fixed-step
        // `Time Step` series records, modeled from event time zero on (see
        // `modeled_step_seconds`). Feeding the warm-up duration into that series made
        // the fixed-step writer reject the run for a variable time step.
        let mut accepted_step_seconds =
            modeled_step_seconds(setup.warm_step_seconds, self.base_step.seconds());
        let step_hours = (setup.warm_step_seconds / 3600.0) as f32;
        let warm_steps = (setup.warm_seconds as f64 / 3600.0 / f64::from(step_hours)) as usize;
        let ramp_hours = (setup.warm_seconds as f64 * setup.ramp_fraction / 3600.0) as f32;
        let mut last_step_seconds = setup.step.seconds;
        // The plan's combined warm-up steps (`Model::connection_warmup_steps`) follow the area
        // warm-up, with a same-mesh connection or without one, as the host start does; the ramp
        // weight runs on across both. A restart or a prior water surface skips the area warm-up, as on the
        // host.
        let area_steps = if self.skips_area_warmup() {
            0
        } else {
            warm_steps
        };
        let connection_steps = self.connection_warmup_steps;
        let warm_steps = area_steps + connection_steps;
        let mut regions = match &self.calibration {
            Some(calibration) => Some(VramRegions::start(
                calibration,
                &mut session,
                mesh.physical_cell_count,
            )?),
            None => None,
        };
        forcing.update(&state.stage, 0.0, 1.0)?;
        forcing.copy_flow_stage_state(&mut flow_stages, &mut flow_face_stages);
        let mut last_weight = 1.0_f32;
        let mut warm_withdrew = false;
        let mut warm_discharge: Vec<f64> = Vec::new();

        for step in crate::step_stats::first_warmup_step(area_steps, state.stage.len())..=warm_steps
        {
            last_step_seconds = setup.warm_step_seconds;
            let weight = if ramp_hours > 0.0 {
                let elapsed_hours = step as f64 * setup.warm_step_seconds / 3600.0;
                ((elapsed_hours / f64::from(ramp_hours)) as f32).min(1.0)
            } else {
                1.0
            };
            last_weight = weight;
            if let Some(links) = &mut connections {
                // The combined warm-up brings the structures in as the host start does.
                links.fraction = if step > area_steps {
                    super::warmup_outflow_fraction(warm_steps - step, connection_steps)
                } else {
                    1.0
                };
                links.begin_step(&mut session, 0.0, setup.warm_step_seconds)?;
            }
            // An area-wide rain record also falls through the combined warm-up, at its first
            // period's rate, onto the loss layer (as on the host).
            let warm_rain = self
                .precipitation
                .as_ref()
                .and_then(GriddedRain::warmup_rate)
                .filter(|_| step > area_steps);
            let warm_rate = warm_rain
                .map(|rate| {
                    DeviceRain::warm_step(
                        device_rain.as_mut(),
                        loss.as_mut(),
                        rate,
                        setup.warm_step_seconds,
                        mesh,
                        &mut rain_total_depth,
                        &mut sources,
                    )
                })
                .transpose()?
                .flatten();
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
                // The limit reads the state the step starts from.
                if step > 1 {
                    session
                        .read_state(Some(&mut state.stage), Some(&mut state.discharge))
                        .map_err(|e| format!("{:?} warm-up readback: {e}", area.name))?;
                }
                warm_discharge.clone_from(&state.discharge);
                apply_withdrawal_limits(
                    area,
                    bc,
                    0.0,
                    Some(weight),
                    setup.warm_step_seconds,
                    beds!(),
                    &state.stage,
                    &state.discharge,
                    &mut flux_bcs,
                );
            }
            let step_in = DwVramStepInput {
                dt: setup.warm_step_seconds,
                theta: setup.warm_theta,
                stage_tolerance: setup.step.stage_tolerance,
                volume_tolerance: setup.step.volume_tolerance,
                max_iterations: setup.step.max_iterations,
                stage_faces: &stage_bcs,
                flux_faces: &flux_bcs,
                normal_depth_faces: &nd_bcs,
                source_rates: (warm_rain.is_some() && warm_rate.is_none())
                    .then_some(sources.as_slice()),
                uniform_rain_rate: warm_rate,
            };
            let step_out = match &mut connections {
                Some(links) => links.step(&mut session, &step_in, false, 0.0),
                None => session.step(&step_in, false, None),
            }
            .map_err(|e| step_error(&area.name, &format!("warmup step {step}"), e))?;
            last_diag = iteration_from_vram(&step_out, mesh.physical_cell_count);
            if let Some(links) = &mut connections {
                links.finish_step(&mut session, 0.0)?;
            }
            // An area warm-up ahead of the combined one leaves its own two starting states: the
            // end of the area warm-up and the first combined step (the host `start_area`).
            if area_steps > 0
                && connection_steps > 0
                && (area_steps..=area_steps + 1).contains(&step)
                && let Some(summary) = &mut output.summary
            {
                session
                    .read_state(Some(&mut state.stage), Some(&mut state.discharge))
                    .map_err(|e| format!("{:?} warm-up readback: {e}", area.name))?;
                replay_step_forcing_with_ramp(
                    &mut session,
                    connections.as_ref(),
                    &mut forcing,
                    &mut prev_stage_buf,
                    &last_line_stages_before,
                    &last_face_stages_before,
                    0.0,
                    Some(weight),
                    setup.warm_step_seconds,
                    setup.warm_theta * setup.warm_step_seconds,
                    warm_withdrew.then_some(warm_discharge.as_slice()),
                    &area.name,
                )?;
                let index = step - area_steps;
                record_starting_state(area, &forcing, &state, summary, index, true);
            }
        }
        if let Some(links) = &mut connections {
            links.fraction = 1.0;
        }
        if connection_steps > 0
            && let Some(regions) = &mut regions
        {
            regions.take_warmup_rates(&mut session)?;
        }

        if warm_steps > 0 {
            session
                .read_state(Some(&mut state.stage), Some(&mut state.discharge))
                .map_err(|e| format!("{:?} post-warmup readback: {e}", area.name))?;
        }
        if (same_mesh || connection_steps > 0) && warm_steps > 0 {
            // The host forcing after the combined warm-up is the last warm step's own: rebuild
            // it at that step's start stage and ramp weight.
            replay_step_forcing_with_ramp(
                &mut session,
                connections.as_ref(),
                &mut forcing,
                &mut prev_stage_buf,
                &last_line_stages_before,
                &last_face_stages_before,
                0.0,
                Some(last_weight),
                setup.warm_step_seconds,
                setup.warm_theta * setup.warm_step_seconds,
                warm_withdrew.then_some(warm_discharge.as_slice()),
                &area.name,
            )?;
        } else {
            forcing.update(&state.stage, 0.0, 1.0)?;
        }
        if self.unramped_area_flow {
            forcing.prepare_unramped_area_flow();
        }
        output.iterations.push(last_diag);
        volume.initial_storage = storage_of(area, beds!(), &state.stage);
        let mut balance = DeviceBalance::start(&mut session, area, volume.initial_storage)?;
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
            connections.as_ref(),
        )?;
        if let Some(links) = &mut connections {
            links.refresh(&mut session)?;
            links.record(0.0, warm_steps > 0)?;
        }

        // The host's `AreaRun::boundary_flows_at_start`: a combined warm-up leaves the boundary
        // flows on the faces when the first row is written.
        let boundary_flows_at_start = connection_steps > 0;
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
        // Once the first step has set the records it alone sets, the device keeps the extremes.
        // A compact run then needs no state, and a full run writes its rows beside the solver
        // where they need nothing but the state and the step's forcing.
        let resident_rows = async_io_enabled()
            && session.keeps_extremes()
            && regions.is_none()
            && velocity_check.is_none()
            && self.restart_targets.is_empty()
            && !crate::hydro::linked();
        let compact = envelope_only && resident_rows;
        if compact {
            record_async_session();
        }
        let mut ring = (resident_rows
            && !envelope_only
            && loss.is_none()
            && connections.is_none()
            && reference.is_none()
            && !self.additional.any()
            && clock.ticks_in(duration) > base
            && !(1..=clock.steps_in(duration) + 1).any(|k| {
                let end = (k * base).min(clock.ticks_in(duration));
                has_withdrawing_flow(bc, clock.at(end), None)
            }))
        .then(|| session.output_ring())
        .flatten();
        let mut rows: Option<RowStream<'scope, 'env>> = None;
        let mut memo = RowMemo::default();

        for output_time in times.iter().copied().chain(tail) {
            let base_output = output_time <= base_end;
            let target = clock.ticks_in(output_time - self.start);
            while time < target {
                forcing.set_theta(setup.step.theta);
                let step = base.min(target - time);
                let next = time + step;
                let (time_s, next_s) = (clock.at(time), clock.at(next));
                if output.iterations.len() == 2
                    && let Some(ring) = ring.take()
                {
                    // The writer continues the rows; the counters and extremes stay here.
                    let mut recorded =
                        std::mem::replace(&mut output, AreaOutput::new(mesh, &[], 0, false));
                    output.iterations = std::mem::take(&mut recorded.iterations);
                    output.summary = recorded.summary.take();
                    output.redone = std::mem::take(&mut recorded.redone);
                    let idle = Step {
                        stage: Vec::new(),
                        discharge: Vec::new(),
                        iterations: 0,
                        maximum_volume_residual: 0.0,
                    };
                    let recording = RowState {
                        output: recorded,
                        forcing: std::mem::replace(
                            &mut forcing,
                            resident_forcing(area, bc, setup.step.theta)?,
                        ),
                        state: std::mem::replace(&mut state, idle),
                    };
                    let rules = RowRules {
                        start: start_row,
                        boundary_flows_at_start,
                    };
                    rows = Some(RowStream::start(
                        scope, self, &session, ring, recording, rules,
                    ));
                }

                session.keep_unbalanced(self.redo_halvings > 0);
                let mut pieces = Pieces::new(self.redo_halvings);
                loop {
                    let span = pieces.span(time_s, next_s, clock.at(step));
                    let start = pieces
                        .may_split()
                        .then(|| BeforeStep::of(&device_rain, &rain_state, connections.as_ref()));
                    let mut uniform_rate = None;
                    let has_sources = if let (Some(rain), Some(device)) =
                        (&self.precipitation, device_rain.as_mut())
                    {
                        uniform_rate = Some(device.rate(
                            rain,
                            rain_hours,
                            rain_hours + span.seconds / 3600.0,
                            span.seconds,
                        )?);
                        false
                    } else if let Some(rain) = &self.precipitation {
                        let state = rain_state.as_mut().ok_or("rain state missing")?;
                        rain.step_rates_in(
                            rain_workers(),
                            0,
                            state,
                            rain_hours,
                            rain_hours + span.seconds / 3600.0,
                            span.seconds,
                            &mut sources,
                        )?;
                        let seconds = span.seconds / 3600.0 * 3600.0;
                        step_depths(rain_workers(), &sources, seconds, &mut rain_step_depth);
                        if !gridded {
                            if let Some(l) = &mut loss {
                                l.route_trial_in(rain_workers(), span.seconds, &mut sources)?;
                            }
                            volume_rates(rain_workers(), mesh, &mut sources)?;
                        }
                        true
                    } else {
                        false
                    };

                    let withdrawing = has_withdrawing_flow(bc, span.end, None);
                    if withdrawing {
                        if state_fresh_at_time != time {
                            session
                                .read_state(Some(&mut state.stage), Some(&mut state.discharge))
                                .map_err(|e| {
                                    format!(
                                        "{:?} withdrawal readback at t={} s: {e}",
                                        area.name, span.start
                                    )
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
                        span.end,
                        None,
                        &mut stage_bcs,
                        &mut flux_bcs,
                        &mut nd_bcs,
                    )?;
                    if withdrawing {
                        apply_withdrawal_limits(
                            area,
                            bc,
                            span.end,
                            None,
                            span.seconds,
                            beds!(),
                            &state.stage,
                            &state.discharge,
                            &mut flux_bcs,
                        );
                    }
                    last_step_withdrew = withdrawing;

                    let step_in = DwVramStepInput {
                        dt: span.seconds,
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
                    let step_out = match &mut connections {
                        Some(links) => {
                            links.begin_step(&mut session, span.end, span.seconds)?;
                            links.step(&mut session, &step_in, gridded, span.end)
                        }
                        None => session.step(&step_in, gridded, None),
                    }
                    .map_err(|e| step_error(&area.name, &format!("at t={} s", span.end), e))?;
                    let converged = pieces.settles(step_out.converged != 0);
                    if let Some(start) = start.filter(|_| !converged) {
                        pieces.split();
                        session.undo_step()?;
                        flow_stages.clone_from(&last_line_stages_before);
                        flow_face_stages.clone_from(&last_face_stages_before);
                        start.restore(&mut device_rain, &mut rain_state, connections.as_mut());
                        continue;
                    }
                    if let Some(links) = &mut connections {
                        links.finish_step(&mut session, span.end)?;
                    }

                    if let (Some(device), Some(rate)) = (device_rain.as_mut(), uniform_rate) {
                        device.total_depth += rate * (span.seconds / 3600.0 * 3600.0);
                        volume.source_volume += step_out.source_vol;
                    } else if !gridded && let Some(l) = &mut loss {
                        l.accept_trial();
                    }
                    if has_sources {
                        add_depths(rain_workers(), &rain_step_depth, &mut rain_total_depth);
                        volume.source_volume += if gridded {
                            step_out.source_vol
                        } else {
                            sources.iter().sum::<f64>() * span.seconds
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
                            let sampled = series.at(span.end);
                            if sampled < 0.0 {
                                continue;
                            }
                            volume.flux_in += sampled * span.seconds;
                        }
                    }
                    if withdrawing {
                        let taken = withdrawn_volume(area, bc, span.end, span.seconds, &flux_bcs);
                        volume.book_withdrawal(taken);
                    }
                    if let Some(balance) = &mut balance {
                        balance.step(&mut session, area, beds!(), span.end, volume.net_in())?;
                    }

                    last_diag = iteration_from_vram(&step_out, mesh.physical_cell_count);
                    pieces.record(&mut output, last_diag);
                    if let Some(summary) = &mut output.summary
                        && let Ok(cell) = usize::try_from(last_diag.correction.1)
                    {
                        summary.last_iteration[cell] += 1;
                        if last_diag.status < 0 {
                            summary.cumulative_iteration[cell] += 1;
                        }
                    }

                    let solved = last_diag.correction.1 >= 0;
                    session.update_envelope(span.end, solved)?;
                    if let Some(check) = &mut velocity_check {
                        check.step(
                            &mut session,
                            connections.as_ref(),
                            &last_line_stages_before,
                            &last_face_stages_before,
                            span.end,
                            span.seconds,
                            setup.step.theta * span.seconds,
                            last_step_withdrew.then_some(prev_discharge_for_withdrawal.as_slice()),
                            solved,
                            &area.name,
                        )?;
                    }
                    rain_hours += span.seconds / 3600.0;
                    last_step_seconds = span.seconds;
                    if let Some(regions) = &mut regions {
                        regions.step(&mut session, span.seconds / 3600.0, connections.as_ref())?;
                    }

                    let finished = pieces.accept(converged);
                    if finished {
                        time = next;
                        if let Some(links) = &mut connections {
                            links.record((clock.at(time) / 3600.0) as f32, true)?;
                        }
                        day_clock.advance(clock.at(step) / 3600.0);
                        accepted_step_seconds = clock.at(step);
                        computation_times.push(clock.instant(self.start, time));
                        progress.step(clock.at(time) / 3600.0, clock.at(step))?;
                        pieces.finish(&mut output, clock.at(step), clock.at(time) / 3600.0);
                    }
                    let need_first_main = output.ends_first_step();
                    let need_hydro = finished && time < target && hydrograph_due(time) && !compact;
                    if let Some(rows) = &mut rows {
                        if need_hydro {
                            if let Some(device) = &device_rain {
                                rain_total_depth.fill(device.total_depth);
                            }
                            rows.queue(
                                &mut session,
                                RowStep {
                                    line_stages: &last_line_stages_before,
                                    face_stages: &last_face_stages_before,
                                    time: clock.at(time),
                                    seconds: last_step_seconds,
                                    courant: None,
                                    withdrawal: None,
                                    rain_total: self
                                        .precipitation
                                        .as_ref()
                                        .map(|_| rain_total_depth.as_slice()),
                                },
                                false,
                                true,
                            )?;
                        }
                    } else if need_first_main || need_hydro {
                        session
                            .read_state(Some(&mut state.stage), Some(&mut state.discharge))
                            .map_err(|e| {
                                format!("{:?} readback at t={} s: {e}", area.name, span.end)
                            })?;
                        state_fresh_at_time = time;
                        replay_last_step_forcing(
                            &mut session,
                            connections.as_ref(),
                            &mut forcing,
                            &mut prev_stage_buf,
                            &last_line_stages_before,
                            &last_face_stages_before,
                            span.end,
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
                                span.end,
                                restarted,
                            );
                        }
                        if need_hydro {
                            record_output_row(
                                area,
                                beds!(),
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
                                reference,
                                self.additional,
                                None,
                                &mut output,
                                false,
                                true,
                                &mut memo,
                            )?;
                            crate::hydro::publish(&area.name, &output, reference)?;
                            if let Some(regions) = &mut regions {
                                regions.write(
                                    &mut session,
                                    1,
                                    rain_hours,
                                    area,
                                    beds!(),
                                    &state.stage,
                                )?;
                            }
                        }
                    }
                    if !finished {
                        // The state on the host is that of no computation time.
                        state_fresh_at_time = i64::MIN;
                        continue;
                    }
                    // A restart write: the state read back at the save, under the forcing its step
                    // left, with the host's clock words (a fixed-step file records the base step after
                    // the save, at the window's end as well). The fresh-state marker is left alone so
                    // the output-interval readback below still records its summary snapshot.
                    if self
                        .restart_targets
                        .iter()
                        .any(|target| clock.ticks_in(target.elapsed_seconds) == time)
                    {
                        if state_fresh_at_time != time {
                            session
                                .read_state(Some(&mut state.stage), Some(&mut state.discharge))
                                .map_err(|e| {
                                    format!(
                                        "{:?} restart readback at t={} s: {e}",
                                        area.name, span.end
                                    )
                                })?;
                            replay_last_step_forcing(
                                &mut session,
                                connections.as_ref(),
                                &mut forcing,
                                &mut prev_stage_buf,
                                &last_line_stages_before,
                                &last_face_stages_before,
                                clock.at(time),
                                last_step_seconds,
                                setup.step.theta * last_step_seconds,
                                last_step_withdrew
                                    .then_some(prev_discharge_for_withdrawal.as_slice()),
                                &area.name,
                            )?;
                        }
                        if session.has_curve_number() && loss.is_some() {
                            DeviceRain::sync_loss(
                                &mut session,
                                loss.as_mut(),
                                mesh.physical_cell_count,
                                &area.name,
                            )?;
                            DeviceRain::sync_loss_rates(
                                &mut session,
                                loss.as_mut(),
                                mesh.physical_cell_count,
                                &area.name,
                            )?;
                        }
                        output.restart_checkpoints.push(vram_checkpoint_of(
                            area,
                            &forcing,
                            &state,
                            &prev_stage_buf,
                            loss.as_ref(),
                            CheckpointClock {
                                elapsed_hours: rain_hours,
                                following_hours: rain_hours + clock.at(base) / 3600.0,
                                clock_hours: day_clock.hours(),
                            },
                        ));
                    }
                    break;
                }
            }

            // Output interval reached.
            let time_s = clock.at(time);
            if compact && time > 0 {
                if !base_output {
                    break;
                }
                step_seconds.push(accepted_step_seconds as f32);
                continue;
            }
            if let Some(rows) = &mut rows {
                if let Some(device) = &device_rain {
                    rain_total_depth.fill(device.total_depth);
                }
                rows.queue(
                    &mut session,
                    RowStep {
                        line_stages: &last_line_stages_before,
                        face_stages: &last_face_stages_before,
                        time: clock.at(time),
                        seconds: last_step_seconds,
                        courant: None,
                        withdrawal: None,
                        rain_total: self
                            .precipitation
                            .as_ref()
                            .map(|_| rain_total_depth.as_slice()),
                    },
                    base_output,
                    hydrograph_due(time),
                )?;
                if !base_output {
                    break;
                }
                step_seconds.push(accepted_step_seconds as f32);
                continue;
            }
            // Read back from VRAM once (unless already fresh at this time).
            if state_fresh_at_time != time {
                session
                    .read_state(Some(&mut state.stage), Some(&mut state.discharge))
                    .map_err(|e| format!("{:?} readback at t={time_s} s: {e}", area.name))?;
                state_fresh_at_time = time;
                if time > 0 {
                    replay_last_step_forcing(
                        &mut session,
                        connections.as_ref(),
                        &mut forcing,
                        &mut prev_stage_buf,
                        &last_line_stages_before,
                        &last_face_stages_before,
                        clock.at(time),
                        last_step_seconds,
                        setup.step.theta * last_step_seconds,
                        last_step_withdrew.then_some(prev_discharge_for_withdrawal.as_slice()),
                        &area.name,
                    )?;
                    if samples_summary(&output, &session, velocity_check.is_some()) {
                        record_summary_snapshot(
                            area,
                            &forcing,
                            &state,
                            last_diag,
                            &mut output,
                            &mut velocity_envelope_started,
                            clock.at(time),
                            restarted,
                        );
                    }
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
            let outer_stage = if time > 0
                && base_output
                && !envelope_only
                && self.additional.cell_water_surface_error
            {
                session
                    .read_outer_stage(&mut outer_stage_buf)
                    .map_err(|e| {
                        format!("{:?} outer-stage readback at t={time_s} s: {e}", area.name)
                    })?;
                Some(outer_stage_buf.as_slice())
            } else {
                None
            };
            record_output_row(
                area,
                beds!(),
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
                reference,
                self.additional,
                outer_stage,
                &mut output,
                base_output,
                hydrograph_due(time),
                &mut memo,
            )?;
            crate::hydro::publish(&area.name, &output, reference)?;
            if !base_output {
                break;
            }
            if let Some(regions) = &mut regions {
                regions.write(&mut session, 0, rain_hours, area, beds!(), &state.stage)?;
                if hydrograph_due(time) {
                    regions.write(&mut session, 1, rain_hours, area, beds!(), &state.stage)?;
                }
            }
            step_seconds.push(accepted_step_seconds as f32);
        }

        progress.finish()?;
        if let Some(rows) = rows {
            let mut recorded = rows.finish()?;
            recorded.output.iterations = std::mem::take(&mut output.iterations);
            recorded.output.summary = output.summary.take();
            recorded.output.redone = std::mem::take(&mut output.redone);
            output = recorded.output;
            state = recorded.state;
        }
        merge_envelopes_checked(&mut session, velocity_check.as_ref(), &mut output)?;
        print_vram_hierarchy_summary();
        // A compact run ends without the final state, and its result holds no volumes.
        let end_storage = if compact {
            f64::NAN
        } else {
            storage_of(area, beds!(), &state.stage)
        };
        if let Some(balance) = &balance {
            balance.balance.report(volume.withdrawn);
        }
        output.volume_accounting = volume.finish(end_storage);
        output.unbalanced = volume.unbalanced(end_storage);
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
            warmup: None,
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
    pub(crate) fn try_run_courant_vram(
        &self,
        hydrograph_seconds: i64,
        profile_interval: i64,
        allow_short_step: bool,
        envelope_only: bool,
    ) -> Result<Option<CourantOutput>, String> {
        std::thread::scope(|scope| {
            self.courant_vram(
                scope,
                hydrograph_seconds,
                profile_interval,
                allow_short_step,
                envelope_only,
                async_io_enabled(),
            )
        })
    }

    // The `ensure_fresh` macro's freshness assignment is not read before the next
    // device step overwrites it at some record sites; that is the intended state flow.
    #[allow(unused_assignments)]
    fn courant_vram<'scope, 'env: 'scope>(
        &'env self,
        scope: &'scope std::thread::Scope<'scope, 'env>,
        hydrograph_seconds: i64,
        profile_interval: i64,
        allow_short_step: bool,
        envelope_only: bool,
        stream: bool,
    ) -> Result<Option<CourantOutput>, String> {
        if let Some(reason) = self.vram_disqualifier(true) {
            return Err(vram_unavailable(&reason));
        }
        let settings = self
            .native_courant
            .ok_or("the plan does not select Courant stepping")?;
        self.courant_connection_refusal()?;
        let same_mesh = !self.same_mesh_links.is_empty();
        let accept_native = crate::adaptive::courant_accept_native(same_mesh)?;
        let courant_scale = super::adaptive_run::courant_scale(self.ruleset);
        let mut clock = NativeStepController::with_ladder(
            settings,
            self.base_step_seconds(),
            self.output_seconds,
            self.rules,
            accept_native,
        )?;
        let span = self.end - self.start;
        let base_clock = BaseClock::of(&clock, self.start, self.end, self.output_seconds)?;
        let end_ticks = base_clock.end_ticks;
        // Restart writes, at ticks on the largest step, as the host Courant driver takes them.
        let restart_ticks = self
            .restart_targets
            .iter()
            .map(|target| clock.ticks(target.elapsed_seconds))
            .collect::<Option<Vec<_>>>()
            .ok_or("a restart write time is off the Courant step grid")?;
        let mut day_clock = DayClock::new(self.start);
        let instants = output_instants(span, hydrograph_seconds, profile_interval)?;
        let times = &base_clock.times;
        let mut hydrograph_rows = AdaptiveSchedule::new(hydrograph_seconds);
        let mut profile_rows = AdaptiveSchedule::new(profile_interval);

        let area = &self.geometry.areas[0];
        let mesh = &area.mesh;
        let mut opts = *gpu_amg_options();
        let setup = &self.areas[0];
        let bc = &self.boundaries[0];
        let initial_stage = self.vram_initial_stage()?;
        let restarted = self.restart.is_some();
        select_breach_tol(&mut opts, &self.same_mesh_links);
        let (mut session, mut device_rain, gridded) =
            self.rain_session(area, &initial_stage, opts)?;
        if self.additional.cell_water_surface_error && !session.has_outer_stage() {
            return Err(vram_unavailable(
                "Cell Water Surface Error needs fu_gpu_dw_read_outer_stage, which the loaded \
                 CUDA plugin does not have",
            ));
        }
        self.set_connection_rules(&mut session)?;
        if same_mesh {
            self.seed_active_grid(&mut session)?;
        }

        let mut forcing = resident_forcing(area, bc, setup.warm_theta)?;
        let mut flow_stages: Vec<Option<f32>> = vec![None; bc.len()];
        let mut flow_face_stages: Vec<f32> =
            mesh.faces.iter().map(|f| f.minimum_elevation).collect();
        let mut stage_bcs: Vec<CudaDwStageBc> = Vec::new();
        let mut flux_bcs: Vec<CudaDwFluxBc> = Vec::new();
        let mut nd_bcs: Vec<CudaDwNormalDepthBc> = Vec::new();
        let mut sources = vec![0.0; mesh.physical_cell_count];
        let mut loss = self.infiltration[0].as_deref().map(InfiltrationLoss::state);
        if let (Some(l), Some(saved_loss)) = (
            loss.as_mut(),
            self.restart.as_ref().and_then(|r| r.loss.as_ref()),
        ) {
            l.restore_curve_number(saved_loss)?;
        }
        let mut rain_state = self.precipitation.as_ref().map(|rain| rain.state(0));
        let mut rain_step_depth = vec![0.0; mesh.physical_cell_count];
        let mut rain_total_depth = vec![0.0; mesh.physical_cell_count];
        let start_row = RowStart::of(self, setup.warm_seconds, self.connection_warmup_steps > 0);
        let reference = self.reference_locations.first().filter(|l| !l.is_empty());
        let mut state = Step {
            stage: initial_stage,
            discharge: vec![0.0; mesh.faces.len()],
            iterations: 0,
            maximum_volume_residual: 0.0,
        };
        // Watched from before the warm-up, so its last step leaves its start stage behind.
        let mut connections = if same_mesh {
            Some(self.watch_connections(&mut session, &mut forcing, &state)?)
        } else {
            None
        };
        // The mesh's own beds: those of a run without connections. A breach lowers others.
        let own_beds = CellBeds::of(mesh);
        macro_rules! beds {
            () => {
                connections.as_ref().map_or(&own_beds, |links| links.beds())
            };
        }
        let mut output =
            AreaOutput::new(mesh, bc, if envelope_only { 0 } else { times.len() }, true);
        output.envelope_only = envelope_only;
        output.reference = reference.map(|l| {
            reference_output::Samples::new(
                l,
                mesh,
                self.reference_start(self.initial_elevations[0]),
            )
        });
        let mut velocity_envelope_started = vec![false; mesh.faces.len()];
        let mut volume = VolumeTally {
            rain_area: self.precipitation.as_ref().map(|_| {
                mesh.cells[..mesh.physical_cell_count]
                    .iter()
                    .map(|cell| f64::from(cell.surface_area))
                    .sum()
            }),
            book_withdrawals: self.corrections.bc_withdrawal_volume,
            ..VolumeTally::default()
        };
        let mut last_diag = crate::dw::starting_record();
        let mut last_step_seconds = setup.step.seconds;
        // Deferred-readback state, as the fixed-step driver holds it: snapshots of the
        // flow-stage state from before the last device step (for its forcing replay),
        // whether the host state matches the device, and the last step's end time.
        let mut last_line_stages_before: Vec<Option<f32>> = vec![None; bc.len()];
        let mut last_face_stages_before: Vec<f32> = flow_face_stages.clone();
        let mut prev_stage_buf = vec![0.0; mesh.physical_cell_count];
        let mut outer_stage_buf = if self.additional.cell_water_surface_error {
            vec![0.0; mesh.physical_cell_count]
        } else {
            Vec::new()
        };
        let has_flow_bc = bc
            .iter()
            .any(|line| matches!(line.kind, BoundaryKind::Flow { .. }));
        let mut state_fresh = true;
        let mut last_step_end_seconds = 0.0_f64;
        let mut prev_discharge_for_withdrawal: Vec<f64> = Vec::new();
        let mut last_step_withdrew = false;

        // Warm-up on the capped warm step. The state stays on the device and the host forcing is
        // brought up to date after the loop, unless a line withdraws: its limit needs the state
        // before every step.
        let resident_warmup = async_io_enabled() && !has_withdrawing_flow(bc, 0.0, Some(1.0));
        // With same-mesh connections the forcing the first row reads is the last warm step's own,
        // over the sections that step read: it is always replayed.
        let replay_warmup = same_mesh || resident_warmup && !opts.vram_active;
        let warm_step = setup.warm_step_seconds.min(clock.next_seconds());
        // A restart or a prior water surface starts as it is, without the area warm-up (the
        // host start).
        let area_steps = if self.skips_area_warmup() {
            0
        } else {
            super::area_warmup_steps(setup.warm_seconds, warm_step)
        };
        // The plan's combined warm-up steps follow, as on a fixed step.
        let connection_steps = self.connection_warmup_steps;
        let warm_steps = area_steps + connection_steps;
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
        let ramp_hours = (setup.warm_seconds as f64 * setup.ramp_fraction / 3600.0) as f32;
        forcing.update(&state.stage, 0.0, 1.0)?;
        forcing.copy_flow_stage_state(&mut flow_stages, &mut flow_face_stages);
        // Under FAST_UNSTEADY_GPU_VRAM_ACTIVE the per-step host forcing update in
        // this warm-up loop is skipped: `collect_step_bcs` below recomputes every
        // descriptor the device step consumes from the boundary series and the
        // read-back stage, never from `forcing`. One update at the final weight
        // after the loop restores the host forcing state the records read.
        let mut last_weight = 1.0_f32;
        let mut warm_withdrew = false;
        for step in crate::step_stats::first_warmup_step(area_steps, state.stage.len())..=warm_steps
        {
            last_step_seconds = warm_step;
            let weight = if ramp_hours > 0.0 {
                let elapsed_hours = step as f64 * warm_step / 3600.0;
                ((elapsed_hours / f64::from(ramp_hours)) as f32).min(1.0)
            } else {
                1.0
            };
            last_weight = weight;
            if let Some(links) = &mut connections {
                // The combined warm-up brings the structures in as the host start does.
                links.fraction = if step > area_steps {
                    super::warmup_outflow_fraction(warm_steps - step, connection_steps)
                } else {
                    1.0
                };
                links.begin_step(&mut session, 0.0, warm_step)?;
            }
            if replay_warmup || resident_warmup {
                last_line_stages_before.clone_from(&flow_stages);
                last_face_stages_before.clone_from(&flow_face_stages);
            }
            if !resident_warmup && !replay_warmup && !opts.vram_active {
                forcing.update_with_ramp(
                    &state.stage,
                    0.0,
                    1.0,
                    Some(weight),
                    setup.warm_theta * warm_step,
                    &[],
                )?;
                forcing.limit_withdrawals(&state.discharge, warm_step, &[]);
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
            warm_withdrew = has_withdrawing_flow(bc, 0.0, Some(weight));
            if warm_withdrew {
                prev_discharge_for_withdrawal.clone_from(&state.discharge);
                apply_withdrawal_limits(
                    area,
                    bc,
                    0.0,
                    Some(weight),
                    warm_step,
                    beds!(),
                    &state.stage,
                    &state.discharge,
                    &mut flux_bcs,
                );
            }
            let warm_rain = self
                .precipitation
                .as_ref()
                .and_then(GriddedRain::warmup_rate)
                .filter(|_| step > area_steps);
            let warm_rate = warm_rain
                .map(|rate| {
                    DeviceRain::warm_step(
                        device_rain.as_mut(),
                        loss.as_mut(),
                        rate,
                        warm_step,
                        mesh,
                        &mut rain_total_depth,
                        &mut sources,
                    )
                })
                .transpose()?
                .flatten();
            let step_in = DwVramStepInput {
                dt: warm_step,
                theta: setup.warm_theta,
                stage_tolerance: setup.step.stage_tolerance,
                volume_tolerance: setup.step.volume_tolerance,
                max_iterations: setup.step.max_iterations,
                stage_faces: &stage_bcs,
                flux_faces: &flux_bcs,
                normal_depth_faces: &nd_bcs,
                source_rates: (warm_rain.is_some() && warm_rate.is_none())
                    .then_some(sources.as_slice()),
                uniform_rain_rate: warm_rate,
            };
            let step_out = match &mut connections {
                Some(links) => links.step(&mut session, &step_in, false, 0.0),
                None => session.step(&step_in, false, None),
            }
            .map_err(|e| step_error(&area.name, &format!("warmup step {step}"), e))?;
            if let Some(links) = &mut connections {
                links.finish_step(&mut session, 0.0)?;
            }
            // An area warm-up ahead of the combined one leaves its own two starting states: the
            // end of the area warm-up and the first combined step (the host `start_area`).
            let starting_state = area_steps > 0
                && connection_steps > 0
                && (area_steps..=area_steps + 1).contains(&step);
            if !resident_warmup || starting_state {
                session
                    .read_state(Some(&mut state.stage), Some(&mut state.discharge))
                    .map_err(|e| format!("{:?} warmup readback {step}: {e}", area.name))?;
            }
            if !replay_warmup {
                forcing.accept_flow_stages();
            }
            last_diag = iteration_from_vram(&step_out, mesh.physical_cell_count);
            if starting_state && let Some(summary) = &mut output.summary {
                if replay_warmup || resident_warmup {
                    replay_step_forcing_with_ramp(
                        &mut session,
                        connections.as_ref(),
                        &mut forcing,
                        &mut prev_stage_buf,
                        &last_line_stages_before,
                        &last_face_stages_before,
                        0.0,
                        Some(weight),
                        warm_step,
                        setup.warm_theta * warm_step,
                        warm_withdrew.then_some(prev_discharge_for_withdrawal.as_slice()),
                        &area.name,
                    )?;
                }
                record_starting_state(area, &forcing, &state, summary, step - area_steps, true);
            }
        }
        if let Some(links) = &mut connections {
            links.fraction = 1.0;
        }
        if connection_steps > 0
            && let Some(regions) = &mut regions
        {
            regions.take_warmup_rates(&mut session)?;
        }
        if resident_warmup && warm_steps > 0 {
            session
                .read_state(Some(&mut state.stage), Some(&mut state.discharge))
                .map_err(|e| format!("{:?} post-warmup readback: {e}", area.name))?;
        }
        if replay_warmup && warm_steps > 0 {
            replay_step_forcing_with_ramp(
                &mut session,
                connections.as_ref(),
                &mut forcing,
                &mut prev_stage_buf,
                &last_line_stages_before,
                &last_face_stages_before,
                0.0,
                Some(last_weight),
                warm_step,
                setup.warm_theta * warm_step,
                warm_withdrew.then_some(prev_discharge_for_withdrawal.as_slice()),
                &area.name,
            )?;
        } else if opts.vram_active && warm_steps > 0 {
            forcing.update_with_ramp(
                &state.stage,
                0.0,
                1.0,
                Some(last_weight),
                setup.warm_theta * warm_step,
                &[],
            )?;
            forcing.limit_withdrawals(&state.discharge, warm_step, &[]);
            forcing.accept_flow_stages();
        }
        if self.unramped_area_flow {
            forcing.prepare_unramped_area_flow();
        }
        output.iterations.push(last_diag);
        volume.initial_storage = storage_of(area, beds!(), &state.stage);
        let mut balance = DeviceBalance::start(&mut session, area, volume.initial_storage)?;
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
            connections.as_ref(),
        )?;
        if let Some(links) = &mut connections {
            links.refresh(&mut session)?;
            links.record(0.0, warm_steps > 0)?;
        }

        let mut out = CourantOutput {
            base_times: Vec::with_capacity(times.len()),
            base_rows: Vec::with_capacity(times.len()),
            base_steps: Vec::with_capacity(times.len()),
            computation_seconds: vec![0.0],
            computation_days: vec![self.start_day()],
            courant: vec![(0.0, 0, -1)],
            hydrograph_times: Vec::with_capacity(instants.hydrograph.len()),
            hydrograph_rows: Vec::with_capacity(instants.hydrograph.len()),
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
            same_mesh_steps: Vec::new(),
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
        let mut memo = RowMemo {
            next: Some(0),
            ..RowMemo::default()
        };

        let boundary_flows_at_start = connection_steps > 0;
        let unstepped_first_row = super::first_row_at_cell_stages(
            true,
            boundary_flows_at_start,
            warm_steps > 0,
            same_mesh,
            self.plan_warmup_count == 0 && setup.warm_seconds == 0,
        );
        record_adaptive_vram(
            area,
            beds!(),
            &forcing,
            &state,
            loss.as_ref(),
            self.precipitation
                .as_ref()
                .map(|_| rain_total_depth.as_slice()),
            self.precipitation_group,
            start_row,
            unstepped_first_row,
            boundary_flows_at_start,
            last_step_seconds,
            reference,
            &mut output,
            area_courant,
            &mut memo,
        )?;
        copy_adaptive_to_fixed_vram(&mut output, 0)?;
        crate::hydro::publish(&area.name, &output, reference)?;
        if let Some(regions) = &mut regions {
            // Only the adaptive block here: the Base Output row at time zero comes from the loop.
            regions.write(&mut session, 1, 0.0, area, beds!(), &state.stage)?;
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
                        connections.as_ref(),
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
                        forcing.update_face_courants(
                            last_step_seconds,
                            &state.discharge,
                            self.rules.courant_velocity.then_some(&state.stage[..]),
                            courant_scale,
                            values,
                            days,
                            |value, at, courant| {
                                crate::corrections::update_face_courant(
                                    value,
                                    at,
                                    courant as f32,
                                    day,
                                    corrections,
                                );
                            },
                        );
                    }
                    if samples_summary(&output, &session, velocity_check.is_some()) {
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
                    }
                    state_fresh = true;
                }
            };
        }

        // Once the first step has set the records it alone sets, the device keeps the extremes and
        // a compact run needs no state.
        let compact = envelope_only
            && async_io_enabled()
            && session.keeps_extremes()
            && regions.is_none()
            && velocity_check.is_none()
            && restart_ticks.is_empty()
            && !instants.has_row_past_window()
            && !crate::hydro::linked();
        if compact {
            record_async_session();
        }
        // Adaptive hydrograph interpolation needs its bracketing rows immediately.
        // Only the dense base rows move to the writer, after row zero has attached
        // the caller's HDF sink. Keep sampling face Courants on the solver thread.
        let mut ring = (stream
            && !envelope_only
            && times.len() > 1
            && session.keeps_extremes()
            && regions.is_none()
            && velocity_check.is_none()
            && restart_ticks.is_empty()
            && !crate::hydro::linked()
            && loss.is_none()
            && connections.is_none()
            && reference.is_none()
            && !self.additional.any())
        .then(|| session.output_ring())
        .flatten();
        let mut rows: Option<RowStream<'scope, 'env>> = None;
        let mut progress = Progress::start(span)?;
        for (output_time, target) in base_clock.targets() {
            while ticks < target {
                forcing.set_theta(setup.step.theta);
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
                let (inside, on_end) = if compact {
                    (Vec::new(), None)
                } else {
                    instants_in_step(&clock, &instants.hydrograph, &mut next_instant, next)
                };
                let (profile_inside, profile_on_end) =
                    instants_in_step(&clock, &instants.profile, &mut next_profile, next);
                if accept_native {
                    let needs_start = inside.iter().any(|&instant| {
                        let at = instant as f64;
                        at - t0 <= HYDROGRAPH_SNAP_SECONDS || t1 - at > HYDROGRAPH_SNAP_SECONDS
                    });
                    if needs_start && recorded_at != ticks {
                        ensure_fresh!();
                        record_adaptive_vram(
                            area,
                            beds!(),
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
                            reference,
                            &mut output,
                            area_courant,
                            &mut memo,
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
                            beds!(),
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
                            reference,
                            &mut output,
                            area_courant,
                            &mut memo,
                        )?;
                        if let Some(regions) = &mut regions {
                            regions.write(&mut session, 1, hours, area, beds!(), &state.stage)?;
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

                session.keep_unbalanced(self.redo_halvings > 0);
                let mut pieces = Pieces::new(self.redo_halvings);
                let start_hours = hours;
                let step_courant = loop {
                    let span = pieces.span(start_hours, step.end_hours, step.seconds);
                    let (next_hours, step_seconds) = (span.end, span.seconds);
                    let (t0, t1) = (hours * 3600.0, next_hours * 3600.0);
                    let start = pieces
                        .may_split()
                        .then(|| BeforeStep::of(&device_rain, &rain_state, connections.as_ref()));
                    let mut uniform_rate = None;
                    let has_sources = if let (Some(rain), Some(device)) =
                        (&self.precipitation, device_rain.as_mut())
                    {
                        uniform_rate = Some(device.rate(rain, hours, next_hours, step_seconds)?);
                        false
                    } else if let Some(rain) = &self.precipitation {
                        let rain_state = rain_state.as_mut().ok_or("rain state missing")?;
                        rain.step_rates_in(
                            rain_workers(),
                            0,
                            rain_state,
                            hours,
                            next_hours,
                            step_seconds,
                            &mut sources,
                        )?;
                        let depth_seconds = (next_hours - hours) * 3600.0;
                        step_depths(
                            rain_workers(),
                            &sources,
                            depth_seconds,
                            &mut rain_step_depth,
                        );
                        if !gridded {
                            if let Some(l) = &mut loss {
                                l.route_trial_in(rain_workers(), step_seconds, &mut sources)?;
                            }
                            volume_rates(rain_workers(), mesh, &mut sources)?;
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
                            beds!(),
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
                    let step_out = match &mut connections {
                        Some(links) => {
                            links.begin_step(&mut session, t1, step_seconds)?;
                            links.step(&mut session, &step_in, gridded, t1)
                        }
                        None if gridded => {
                            let unbalanced = session.unbalanced;
                            VramSession::take(&mut session.inner, unbalanced, |inner| {
                                inner.step_gridded(&step_in)
                            })
                        }
                        None => session.step(&step_in, false, None),
                    }
                    .map_err(|e| step_error(&area.name, &format!("at t={t1} s"), e))?;
                    let converged = pieces.settles(step_out.converged != 0);
                    if let Some(start) = start.filter(|_| !converged) {
                        pieces.split();
                        session.undo_step()?;
                        flow_stages.clone_from(&last_line_stages_before);
                        if has_flow_bc {
                            flow_face_stages.clone_from(&last_face_stages_before);
                        }
                        start.restore(&mut device_rain, &mut rain_state, connections.as_mut());
                        continue;
                    }
                    if let Some(links) = &mut connections {
                        links.finish_step(&mut session, t1)?;
                    }
                    state_fresh = false;
                    last_step_end_seconds = t1;
                    // A step whose iteration record names a correction cell (see
                    // `iteration_from_vram`) can set a Minimum Face Velocity record.
                    let solved = step_out.max_corr_cell >= 0;
                    session.update_envelope(t1, solved)?;
                    if let Some(check) = &mut velocity_check {
                        check.step(
                            &mut session,
                            connections.as_ref(),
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
                    // The device reports the unscaled number; the rule set's scale is a power of two,
                    // so the scaled value is the one the host driver takes.
                    let device_value = (step_out.max_courant * courant_scale) as f32;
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
                    // The ladder and the row take it over the whole step.
                    let whole = device_value * pieces.count() as f32;
                    area_courant = (whole, device_face.max(0));
                    let step_courant: StepCourant = if device_face >= 0 {
                        (whole, 1, device_face)
                    } else {
                        (0.0, 0, -1)
                    };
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
                    if withdrawing {
                        volume.book_withdrawal(withdrawn_volume(
                            area,
                            bc,
                            t1,
                            step_seconds,
                            &flux_bcs,
                        ));
                    }
                    if has_sources {
                        volume.source_volume += if gridded {
                            step_out.source_vol
                        } else {
                            sources.iter().sum::<f64>() * step_seconds
                        };
                        add_depths(rain_workers(), &rain_step_depth, &mut rain_total_depth);
                    }
                    if let (Some(device), Some(rate)) = (device_rain.as_mut(), uniform_rate) {
                        device.total_depth += rate * ((next_hours - hours) * 3600.0);
                        volume.source_volume += step_out.source_vol;
                    } else if !gridded && let Some(l) = &mut loss {
                        l.accept_trial();
                    }
                    if let Some(balance) = &mut balance {
                        balance.step(&mut session, area, beds!(), t1, volume.net_in())?;
                    }
                    if let Some(regions) = &mut regions {
                        regions.step(
                            &mut session,
                            step.hours * span.share,
                            connections.as_ref(),
                        )?;
                    }
                    last_diag = iteration_from_vram(&step_out, mesh.physical_cell_count);
                    pieces.record(&mut output, last_diag);
                    if let Some(summary) = &mut output.summary
                        && let Ok(cell) = usize::try_from(last_diag.correction.1)
                    {
                        summary.last_iteration[cell] += 1;
                        if last_diag.status < 0 {
                            summary.cumulative_iteration[cell] += 1;
                        }
                    }
                    hours = next_hours;
                    last_step_seconds = step_seconds;
                    // The first modeled step seeds the summary envelopes (the snapshot
                    // inside `ensure_fresh` keys on this being the second record), so it
                    // is read back even when no row is due yet.
                    if output.ends_first_step() {
                        ensure_fresh!();
                    }
                    if pieces.accept(converged) {
                        break step_courant;
                    }
                };
                clock.accept(next, f64::from(step_courant.0));
                pieces.finish(&mut output, step_seconds, hours);
                ticks = next;
                accepted_step = step_seconds as f32;
                taken_hours = Some(step.hours);
                row += 1;
                memo.next = Some(row);
                progress.step(hours, step_seconds)?;
                day_clock.advance(step.hours);
                if restart_ticks.contains(&ticks) {
                    // A Courant file records the step the ladder takes next; the window's last
                    // file records none (the host Courant driver's checkpoint).
                    ensure_fresh!();
                    if session.has_curve_number() && loss.is_some() {
                        DeviceRain::sync_loss(
                            &mut session,
                            loss.as_mut(),
                            mesh.physical_cell_count,
                            &area.name,
                        )?;
                        DeviceRain::sync_loss_rates(
                            &mut session,
                            loss.as_mut(),
                            mesh.physical_cell_count,
                            &area.name,
                        )?;
                    }
                    let following_hours = if ticks == end_ticks {
                        hours
                    } else {
                        hours + clock.next_hours()
                    };
                    output.restart_checkpoints.push(vram_checkpoint_of(
                        area,
                        &forcing,
                        &state,
                        &prev_stage_buf,
                        loss.as_ref(),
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
                if let Some(links) = &mut connections {
                    links.record((t1 / 3600.0) as f32, true)?;
                }

                if accept_native {
                    let writes_row =
                        !compact && hydrograph_rows.writes_row(hours, step.hours, predicted);
                    if writes_row || !inside.is_empty() || on_end.is_some() {
                        ensure_fresh!();
                        record_adaptive_vram(
                            area,
                            beds!(),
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
                            reference,
                            &mut output,
                            area_courant,
                            &mut memo,
                        )?;
                        adaptive_written.push(writes_row);
                        recorded_at = ticks;
                        if writes_row {
                            if let Some(regions) = &mut regions {
                                regions.write(
                                    &mut session,
                                    1,
                                    hours,
                                    area,
                                    beds!(),
                                    &state.stage,
                                )?;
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
                            beds!(),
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
                            reference,
                            &mut output,
                            area_courant,
                            &mut memo,
                        )?;
                        if let Some(regions) = &mut regions {
                            regions.write(&mut session, 1, hours, area, beds!(), &state.stage)?;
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
                            copy_adaptive_to_fixed_vram(&mut output, 1)?;
                            lower_row
                        }
                        FixedSource::End => {
                            copy_adaptive_to_fixed_vram(&mut output, 0)?;
                            row
                        }
                        FixedSource::Between(weight) => {
                            interpolate_adaptive_to_fixed_vram(&mut output, weight)?;
                            if weight < 0.5 { lower_row } else { row }
                        }
                    };
                    out.hydrograph_times.push(self.start + instant);
                    out.hydrograph_rows.push(source_row);
                }
                if let Some(instant) = on_end {
                    copy_adaptive_to_fixed_vram(&mut output, 0)?;
                    out.hydrograph_times.push(self.start + instant);
                    out.hydrograph_rows.push(row);
                }
                crate::hydro::publish(&area.name, &output, reference)?;
            }
            let Some(output_time) = output_time else {
                break;
            };
            if compact && row > 0 {
                out.base_times.push(output_time);
                out.base_rows.push(row);
                out.base_steps.push(accepted_step);
                continue;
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
            let outer_stage =
                if row > 0 && !envelope_only && self.additional.cell_water_surface_error {
                    session
                        .read_outer_stage(&mut outer_stage_buf)
                        .map_err(|e| {
                            format!("{:?} outer-stage readback at row {row}: {e}", area.name)
                        })?;
                    Some(outer_stage_buf.as_slice())
                } else {
                    None
                };
            if row > 0
                && let Some(ring) = ring.take()
            {
                let mut base = AreaOutput::new(mesh, bc, 0, false);
                // Both paths need to know that the next record is not the initial row.
                base.computations.push(output.computations[0]);
                swap_base_rows(&mut output, &mut base);
                let recording = RowState {
                    output: base,
                    forcing: resident_forcing(area, bc, setup.step.theta)?,
                    state: Step {
                        stage: vec![0.0; mesh.physical_cell_count],
                        discharge: vec![0.0; mesh.faces.len()],
                        iterations: 0,
                        maximum_volume_residual: 0.0,
                    },
                };
                let rules = RowRules {
                    start: start_row,
                    boundary_flows_at_start,
                };
                rows = Some(RowStream::start(
                    scope, self, &session, ring, recording, rules,
                ));
            }
            if let Some(rows) = &mut rows {
                rows.queue(
                    &mut session,
                    RowStep {
                        line_stages: &last_line_stages_before,
                        face_stages: &last_face_stages_before,
                        time: last_step_end_seconds,
                        seconds: last_step_seconds,
                        rain_total: self
                            .precipitation
                            .as_ref()
                            .map(|_| rain_total_depth.as_slice()),
                        courant: Some(area_courant),
                        withdrawal: last_step_withdrew
                            .then_some(prev_discharge_for_withdrawal.as_slice()),
                    },
                    true,
                    false,
                )?;
            } else {
                record_output_row(
                    area,
                    beds!(),
                    &forcing,
                    &state,
                    loss.as_ref(),
                    self.precipitation
                        .as_ref()
                        .map(|_| rain_total_depth.as_slice()),
                    self.precipitation_group,
                    start_row,
                    unstepped_first_row && row == 0,
                    boundary_flows_at_start,
                    last_step_seconds,
                    reference,
                    self.additional,
                    outer_stage,
                    &mut output,
                    true,
                    false,
                    &mut memo,
                )?;
                if let Some(last) = output.computations.last_mut() {
                    last.courant = Some(area_courant);
                }
            }
            if let Some(regions) = &mut regions {
                regions.write(&mut session, 0, hours, area, beds!(), &state.stage)?;
            }
            out.base_times.push(output_time);
            out.base_rows.push(row);
            out.base_steps.push(accepted_step);
        }
        if let Some(rows) = rows {
            let mut recorded = rows.finish()?.output;
            swap_base_rows(&mut output, &mut recorded);
            for (total, written) in output
                .assumed_line_stage_rows
                .iter_mut()
                .zip(recorded.assumed_line_stage_rows)
            {
                *total += written;
            }
        }
        if adaptive_written.contains(&false) {
            keep_written_adaptive_vram(&mut output, &adaptive_written)?;
        }
        instants.push_row_past_window(&mut out, self.start, |weight| {
            interpolate_adaptive_to_fixed_vram(&mut output, weight)
        })?;
        if let Some(balance) = &balance {
            balance.balance.report(volume.withdrawn);
        }
        // A compact run ends without the final state, and its result holds no volumes.
        if !compact {
            let end = storage_of(area, beds!(), &state.stage);
            output.volume_accounting = volume.finish(end);
            output.unbalanced = volume.unbalanced(end);
        }
        progress.finish()?;
        merge_envelopes_checked(&mut session, velocity_check.as_ref(), &mut output)?;
        out.calibration_regions = regions.map(|regions| regions.run.finish());
        if let Some(regions) = &out.calibration_regions {
            check_region_rows(regions, [out.base_times.len(), out.adaptive_days.len()])?;
        }
        print_vram_hierarchy_summary();
        out.same_mesh_steps = connections.map(|links| links.rows).unwrap_or_default();
        out.areas = vec![output];
        Ok(Some(out))
    }
}

/// Transfer ownership of the base series and their staging cursor. The solver
/// retains the adaptive and interpolated hydrographs and all step diagnostics.
fn swap_base_rows(left: &mut AreaOutput, right: &mut AreaOutput) {
    use std::mem::swap;
    for series in super::BaseSeries::ALL {
        swap(left.values_mut(series), right.values_mut(series));
    }
    swap(&mut left.sink, &mut right.sink);
    swap(&mut left.streamed, &mut right.streamed);
    swap(&mut left.in_memory, &mut right.in_memory);
    swap(&mut left.computations, &mut right.computations);
    for (a, b) in left.boundaries.iter_mut().zip(&mut right.boundaries) {
        swap(&mut a.base, &mut b.base);
    }
}

/// Record the current state as a DSS Adaptive Hydrograph Output row (the Courant driver's
/// counterpart of the host adaptive driver's row move).
#[allow(clippy::too_many_arguments)]
fn record_adaptive_vram(
    area: &FlowArea,
    beds: &CellBeds,
    forcing: &FaceForcing<'_>,
    state: &Step,
    loss: Option<&crate::infiltration::LossState<'_>>,
    rain_total: Option<&[f64]>,
    precipitation: bool,
    start_row: RowStart<'_>,
    unstepped: bool,
    boundary_flows_at_start: bool,
    last_step_seconds: f64,
    reference: Option<&reference_output::Locations>,
    output: &mut AreaOutput,
    courant: (f32, i32),
    memo: &mut RowMemo,
) -> Result<(), String> {
    record_output_row(
        area,
        beds,
        forcing,
        state,
        loss,
        rain_total,
        precipitation,
        start_row,
        unstepped,
        boundary_flows_at_start,
        last_step_seconds,
        reference,
        crate::additional_outputs::AdditionalOutputs::default(),
        None,
        output,
        false,
        true,
        memo,
    )?;
    if let Some(samples) = &mut output.reference {
        samples.resample(Resample::Move)?;
    }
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

fn copy_adaptive_to_fixed_vram(output: &mut AreaOutput, back: usize) -> Result<(), String> {
    let rows = output.adaptive_computations.len();
    assert!(rows > back, "an adaptive row precedes the fixed row");
    let computation = output.adaptive_computations[rows - 1 - back];
    output.hydrograph_computations.push(computation);
    if let Some(samples) = &mut output.reference {
        samples.resample(Resample::Copy(back))?;
    }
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
    Ok(())
}

fn interpolate_adaptive_to_fixed_vram(output: &mut AreaOutput, weight: f64) -> Result<(), String> {
    let lerp = |lo: f32, hi: f32| ((1.0 - weight) * f64::from(lo) + weight * f64::from(hi)) as f32;
    let rows = output.adaptive_computations.len();
    let computation: AreaComputation =
        output.adaptive_computations[if weight < 0.5 { rows - 2 } else { rows - 1 }];
    output.hydrograph_computations.push(computation);
    if let Some(samples) = &mut output.reference {
        samples.resample(Resample::Between(weight))?;
    }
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
    Ok(())
}

fn keep_written_adaptive_vram(output: &mut AreaOutput, written: &[bool]) -> Result<(), String> {
    const MISMATCH: &str = "adaptive states and their row flags differ in count";
    if output.adaptive_computations.len() != written.len() {
        return Err(MISMATCH.into());
    }
    if let Some(samples) = &mut output.reference {
        samples.resample(Resample::Keep(written))?;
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

/// The water the cells hold at `stage`, over the beds as a breach has left them.
fn storage_of(area: &FlowArea, beds: &CellBeds, stage: &[f64]) -> f64 {
    stage
        .iter()
        .enumerate()
        .map(|(cell, &z)| {
            crate::htab::cell_storage(
                area.tables.cell_volume.curve(cell),
                f64::from(area.mesh.cells[cell].surface_area),
                beds.stored_stage(cell, z),
            )
            .0
        })
        .sum()
}

/// Record `state` as starting state `index` of the summary (the host `record_starting_state`).
fn record_starting_state(
    area: &FlowArea,
    forcing: &FaceForcing<'_>,
    state: &Step,
    summary: &mut AreaSummary,
    index: usize,
    initial: bool,
) {
    let mesh = &area.mesh;
    let stages = &mut summary.starting_stage[index];
    stages.extend(state.stage.iter().map(|&z| z as f32));
    stages.resize(mesh.cells.len(), 0.0);
    let velocities = &mut summary.starting_velocity[index];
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

/// Whether a readback still samples the summary extremes on the host. The first main step sets the
/// records it alone sets; after it the device folds every step's values in, this one's too.
fn samples_summary(output: &AreaOutput, session: &VramSession, checked: bool) -> bool {
    output.ends_first_step() || checked || !session.keeps_extremes()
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
    let first_main_step = output.ends_first_step();
    let Some(summary) = &mut output.summary else {
        return;
    };
    let mesh = &area.mesh;
    // A restart start records no starting state (the host `record_summary_seconds`).
    if !restarted && summary.starting_stage[starting].is_empty() {
        record_starting_state(area, forcing, state, summary, starting, initial);
    }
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
pub(super) struct RowStart<'a> {
    initial_faces: crate::forcing::InitialFaces,
    rule: StartRow,
    prior: Option<&'a super::PriorState>,
    saved: Option<&'a DwRestart>,
    /// `Model::gravity`, for the requested `Face Shear Stress` rows.
    gravity: f32,
}

impl<'a> RowStart<'a> {
    /// The start of area 0 of `model` (`warm_seconds` its area warm-up, `connections` whether a
    /// connection takes the combined warm-up), as the host `start_area` sets it.
    fn of(model: &'a Model, warm_seconds: i64, connections: bool) -> Self {
        let prior = model.prior.as_ref();
        Self {
            initial_faces: model.initial_faces(0),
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
            gravity: model.gravity,
        }
    }
}

/// Build a 2D DW restart checkpoint on the VRAM path, attaching the SCS curve-number soil-state
/// trailer whenever a curve-number loss state is active (matching CPU `AreaRun::checkpoint`).
fn vram_checkpoint_of(
    area: &FlowArea,
    forcing: &FaceForcing<'_>,
    state: &Step,
    prev_stage: &[f64],
    loss: Option<&crate::infiltration::LossState<'_>>,
    clock: CheckpointClock,
) -> crate::restart_output::Checkpoint {
    let mesh = &area.mesh;
    let mut checkpoint = super::checkpoint_of(mesh, forcing, state, clock);
    checkpoint.state.loss = loss.and_then(|loss| {
        let start = if prev_stage.len() >= mesh.physical_cell_count {
            prev_stage
        } else {
            &state.stage
        };
        let cells = &mesh.cells[..mesh.physical_cell_count];
        let surface_area: Vec<f64> = cells.iter().map(|c| f64::from(c.surface_area)).collect();
        let average_depth: Vec<f64> = surface_area
            .iter()
            .enumerate()
            .map(|(cell, &area_ft2)| {
                crate::htab::cell_storage(
                    area.tables.cell_volume.curve(cell),
                    area_ft2,
                    start[cell],
                )
                .0 / area_ft2
            })
            .collect();
        loss.curve_number_restart(&average_depth, &surface_area)
    });
    checkpoint
}

/// The face velocities and cell volumes of the last row. A Courant run records a hydrograph and a
/// base row of one accepted step; the second takes them from here.
#[derive(Default)]
pub(super) struct RowMemo {
    /// The step the next row is of; `None` evaluates every row.
    next: Option<usize>,
    key: Option<RowKey>,
    velocity: Vec<f64>,
    volume: Vec<f64>,
}

#[derive(Clone, Copy, PartialEq)]
struct RowKey {
    row: Option<usize>,
    initial: bool,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn record_output_row(
    area: &FlowArea,
    beds: &CellBeds,
    forcing: &FaceForcing<'_>,
    state: &Step,
    loss: Option<&crate::infiltration::LossState<'_>>,
    rain_total: Option<&[f64]>,
    precipitation: bool,
    start: RowStart<'_>,
    unstepped: bool,
    boundary_flows_at_start: bool,
    last_step_seconds: f64,
    reference: Option<&reference_output::Locations>,
    additional: crate::additional_outputs::AdditionalOutputs,
    outer_stage: Option<&[f64]>,
    output: &mut AreaOutput,
    base: bool,
    dss: bool,
    memo: &mut RowMemo,
) -> Result<(), String> {
    let RowStart {
        initial_faces,
        rule: start_row,
        prior,
        saved,
        gravity,
    } = start;
    let mesh = &area.mesh;
    let first = output.water_surface.len();
    let initial = output.computations.is_empty();
    let emit = base && !output.envelope_only;
    // The first row of a restart start reports the saved state (the host `AreaRun::record`).
    let saved = saved.filter(|_| initial);
    if let Some((locations, samples)) = reference.zip(output.reference.as_mut()) {
        samples.record(
            locations,
            reference_output::AcceptedRow {
                area,
                forcing,
                state,
                initial,
            },
            base,
            dss,
        );
    }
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
    let unapplied = if initial && unstepped && prior.is_none() && saved.is_none() {
        forcing.unapplied_stage_faces()
    } else {
        Vec::new()
    };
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
                forcing.unstepped_line_stages(index, &state.stage, initial_faces, &mut samples)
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
        if additional.cell_water_surface_error {
            let err_start = output.cell_water_surface_error.len();
            if !initial
                && saved.is_none()
                && let Some(outer) = outer_stage.filter(|r| r.len() >= mesh.physical_cell_count)
            {
                let bed_levels = beds.levels();
                output.cell_water_surface_error.extend(
                    state.stage[..mesh.physical_cell_count]
                        .iter()
                        .zip(outer)
                        .enumerate()
                        .map(|(c, (&z, &r))| (z - r.max(bed_levels[c])) as f32),
                );
            }
            output
                .cell_water_surface_error
                .resize(err_start + mesh.cells.len(), 0.0);
        }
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
    let known = RowKey {
        row: memo.next,
        initial,
    };
    if memo.next.is_none() || memo.key != Some(known) {
        let workers = forcing.workers();
        let light = crate::par::Cost::Light;
        memo.key = Some(known);
        // A restart's first row reports a zero velocity on every face, negative where the
        // saved velocity is positive (the host record).
        memo.velocity = crate::par::collect(workers, light, mesh.faces.len(), |face| match saved {
            Some(saved) if saved.face_velocity[face] > 0.0 => -0.0,
            Some(_) => 0.0,
            None => {
                forcing.output_velocity_exact(face, state.discharge[face], &state.stage, initial)
            }
        });
        // The volumes add up in cell order below, whatever thread evaluated them.
        memo.volume = crate::par::collect(workers, light, state.stage.len(), |cell| {
            let stage = state.stage[cell];
            if !beds.wet(cell, stage) {
                return 0.0;
            }
            crate::htab::cell_storage(
                area.tables.cell_volume.curve(cell),
                f64::from(mesh.cells[cell].surface_area),
                beds.stored_stage(cell, stage),
            )
            .0
        });
    }
    let mut maximum_velocity = (0.0_f32, -1);
    // The velocities `Face Shear Stress` is taken at, and the velocities and flow areas the
    // `Cell Velocity` fit weighs (the host `AreaRun::record`).
    let mut shear_velocity = Vec::new();
    let mut cell_velocity_input: (Vec<f64>, Vec<f64>) = Default::default();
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
                // A stage line that is not applied yet (`FaceForcing::unapplied_stage_faces`).
                _ if unapplied.binary_search(&face).is_ok() => {
                    (state.stage[cell] as f32).max(f.minimum_elevation)
                }
                _ => forcing.ghost_stage_at_face(face, state.stage[cell]) as f32,
            };
        }
        let exact = memo.velocity[face];
        let velocity = exact as f32;
        if emit {
            output.face_velocity.push(velocity);
            if additional.cell_velocity || additional.face_flow {
                let flow = forcing.output_flow(
                    face,
                    state.discharge[face],
                    &state.stage,
                    initial,
                    velocity,
                );
                if additional.cell_velocity {
                    // The fit weighs each face by the area its flow and velocity imply.
                    let area = if exact == 0.0 {
                        0.0
                    } else {
                        (f64::from(flow) / exact).abs()
                    };
                    cell_velocity_input.0.push(exact);
                    cell_velocity_input.1.push(area);
                }
                if additional.face_flow {
                    output.face_flow.push(flow);
                }
            }
            if additional.face_water_surface {
                let starting = if !initial {
                    None
                } else if unapplied.binary_search(&face).is_ok() {
                    crate::forcing::starting_perimeter_section(area, face, &state.stage)
                } else {
                    forcing.starting_section(face, &state.stage)
                };
                output.face_water_surface.push(match starting {
                    Some((stage, _, _)) => stage as f32,
                    None => forcing.output_face_stage(face),
                });
            }
            if additional.summary_face_shear {
                shear_velocity.push(exact);
            }
            if additional.face_courant {
                let courant = if initial {
                    0.0_f32
                } else {
                    (exact.abs() * last_step_seconds * forcing.inverse_distance(face)) as f32
                };
                output.face_courant.push(courant);
            }
        }
        if maximum_velocity.1 < 0 || velocity.abs() > maximum_velocity.0 {
            maximum_velocity = (velocity.abs(), face as i32);
        }
    }
    if emit && additional.summary_face_shear {
        let shear = forcing.shear_stresses(
            &shear_velocity,
            gravity,
            initial.then_some(state.stage.as_slice()),
        );
        output.face_shear_stress.extend(shear);
    }
    if emit && additional.cell_velocity {
        crate::cell_velocity::append_cell_velocities(
            mesh,
            &cell_velocity_input.0,
            &cell_velocity_input.1,
            &mut output.cell_velocity_x,
            &mut output.cell_velocity_y,
        );
    }
    let mut vol = 0.0;
    let mut maximum = (f64::NEG_INFINITY, -1);
    let mut minimum = (f64::INFINITY, -1);
    for (cell, &stage) in state.stage.iter().enumerate() {
        if beds.wet(cell, stage) {
            if stage > maximum.0 {
                maximum = (stage, cell as i32);
            }
            if stage < minimum.0 {
                minimum = (stage, cell as i32);
            }
            vol += memo.volume[cell];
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
            output.stream_row(&area.name)?;
        }
    }
    if dss {
        output.hydrograph_computations.push(computation);
    }
    if memo.next.is_none() {
        *memo = RowMemo::default();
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

/// One 2D area of a host-managed run whose volume solve steps on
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
    bridge_active: bool,
    /// The buffers of a state the run no longer needs, for the next one.
    spare: Option<Step>,
    session: VramSession,
    stage_bcs: Vec<CudaDwStageBc>,
    flux_bcs: Vec<CudaDwFluxBc>,
    outer_stage: Vec<f64>,
    diagnostics: AreaIteration,
}

impl DeviceArea {
    /// Start a session at `stage` (the area's starting stage, before any warm-up).
    pub(crate) fn new(
        area: &FlowArea,
        stage: &[f64],
        controls: &crate::dw::StepControls,
        redo: bool,
    ) -> Result<Self, String> {
        let mut session = build_vram_session(area, stage, None, *gpu_amg_options(), false)
            .map_err(|e| format!("{:?} device session: {e}", area.name))?;
        if redo {
            session.keep_start()?;
        }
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
            bridge_active: false,
            spare: None,
            stage_bcs: Vec::new(),
            flux_bcs: Vec::new(),
            outer_stage: Vec::new(),
            diagnostics: crate::dw::starting_record(),
        })
    }

    /// Read the last accepted step's outer-iteration reference stage from the device, or `None`
    /// when the loaded plugin lacks `fu_gpu_dw_read_outer_stage`.
    pub(crate) fn outer_reference(&mut self) -> Result<Option<&[f64]>, String> {
        if !self.session.has_outer_stage() {
            return Ok(None);
        }
        self.outer_stage.resize(self.session.cells, 0.0);
        self.session.read_outer_stage(&mut self.outer_stage)?;
        Ok(Some(&self.outer_stage))
    }

    /// AreaRun validates that bridge faces are unique interior faces. As for
    /// boundary faces, the session indexes them in device order.
    pub(crate) fn set_bridges(&mut self, drag: &[(usize, f64)]) -> Result<(), String> {
        if self.bridge_active || !drag.is_empty() {
            let order = self.session.hilbert.as_ref();
            self.session
                .inner
                .set_bridges(
                    drag.iter()
                        .map(|&(f, k)| (order.map_or(f, |p| p.face_perm[f]), k)),
                )
                .map_err(|e| e.to_string())?;
            self.bridge_active = !drag.is_empty();
        }
        Ok(())
    }

    /// The iteration record of the last device step (the host engine's `diagnostics`).
    pub(crate) fn diagnostics(&self) -> AreaIteration {
        self.diagnostics
    }

    /// See [`VramSession::keep_unbalanced`].
    pub(crate) fn keep_unbalanced(&mut self, on: bool) {
        self.session.keep_unbalanced(on);
    }

    /// Forget the last step.
    pub(crate) fn undo_step(&mut self) -> Result<(), String> {
        self.session.undo_step()
    }

    /// Take back a state that a later step replaced.
    pub(crate) fn recycle(&mut self, state: Step) {
        self.spare = Some(state);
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
        let out = self.session.step(&input, false, None)?;
        self.diagnostics = iteration_from_vram(&out, self.session.cells);
        let (cells, faces) = (self.session.cells, self.session.faces);
        let spare = self.spare.take();
        let (stage, discharge) = spare
            .filter(|state| state.stage.len() == cells && state.discharge.len() == faces)
            .map_or_else(
                || (vec![0.0; cells], vec![0.0; faces]),
                |state| (state.stage, state.discharge),
            );
        let mut state = Step {
            stage,
            discharge,
            iterations: out.iterations.max(0) as usize,
            maximum_volume_residual: out.max_vol_res,
        };
        self.session
            .read_state(Some(&mut state.stage), Some(&mut state.discharge))?;
        Ok(state)
    }
}

impl Model {
    /// Keep the fast, output-only readback path for plain plans. Features requiring
    /// accepted stages or host accounting at each step use the same area sessions
    /// as inter-area links. No plan state is advanced during selection.
    pub(crate) fn needs_device_areas(&self) -> bool {
        self.geometry.areas.len() > 1
            || self.bridge_trial
            || !self.bridges.is_empty()
            || self.pool_connection.is_some()
            || !self.mesh_links.is_empty()
            || self.internal_lines.iter().any(|lines| !lines.is_empty())
            || self.evapotranspiration.is_some()
            || self.corrections.face_courant_record
            // The resident drivers do both as well; only same-mesh plans, which no other device
            // path steps, take them there.
            || (self.same_mesh_links.is_empty()
                && (self.additional.needs_host_dw()
                    || (self.native_courant.is_some()
                        && self.areas.iter().any(|a| a.step.native_iteration_cap))))
            || self.rules.rain_sum_order
    }

    /// Host clocks take back a device step only right after it ([`DeviceArea::undo_step`]). A
    /// change in bed elevation or a connection retry needs a different interface.
    pub(crate) fn device_areas_disqualifier(&self) -> Option<String> {
        self.device_areas_form_refusal()
            .or_else(|| self.resident_build_refusal())
    }

    fn device_areas_form_refusal(&self) -> Option<String> {
        first_failing([
            (
                !self.same_mesh_links.is_empty(),
                "a same-mesh connection with host-managed area steps",
            ),
            (self.rules.rain_last, "rain after boundary terms"),
            (
                // The device limits a withdrawal by the stored water and the inflow of the step
                // before ([`FaceForcing::limit_withdrawals`] also counts the rain of the step).
                self.withdraws_under_rain(),
                "a flow line that withdraws water under rain",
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
        ])
    }

    /// This model belongs to one solve. Set the flag before starting any areas,
    /// including their warm-up. Both clocks then use AreaRun::advance.
    pub(crate) fn prepare_device_areas(&mut self) -> Result<(), String> {
        if let Some(reason) = self.device_areas_disqualifier() {
            return Err(vram_unavailable(&reason));
        }
        *self.device_areas.get_mut() = true;
        Ok(())
    }
}

/// The refusal text of a plan the resident path does not run, naming the reason.
fn vram_unavailable(reason: &str) -> String {
    format!(
        "{}: {}",
        crate::route::VRAM_RESIDENT_UNAVAILABLE,
        resident_refusal_text(reason)
    )
}

fn resident_refusal_text(reason: &str) -> String {
    format!("the plan does not qualify for the VRAM-resident diffusion-wave path: {reason}")
}

fn first_failing<const N: usize>(checks: [(bool, &str); N]) -> Option<String> {
    checks
        .into_iter()
        .find(|(fails, _)| *fails)
        .map(|(_, reason)| reason.to_owned())
}

/// The step duration the fixed-step `Time Step` series records at event time zero.
///
/// Warm-up steps run on their own shorter step, and the per-area computations record at
/// time zero keeps that step (as the native record does), but the fixed-step series is
/// the modeled (accepted) step from event time zero on, as the hybrid driver records it.
/// Feeding the warm-up duration into that series made the fixed-step writer reject the
/// run for a variable time step.
fn modeled_step_seconds(_warm_step_seconds: f64, base_step_seconds: f64) -> f64 {
    base_step_seconds
}

#[cfg(test)]
mod golden;

#[cfg(test)]
mod tests {
    #[test]
    fn a_breach_session_selects_the_schur_collatz_stop() {
        // No links, no breach: the default certified stop stands.
        assert_eq!(super::breach_cert_mode(&[]), None);
    }

    #[test]
    fn a_breach_session_tightens_the_amg_tolerance() {
        // No links: the default tolerance stands.
        assert_eq!(super::same_mesh_tol_mode(&[]), None);
        // Any same-mesh link (breach active or not, as in p03d) without a
        // user-named tolerance solves to 1e-13; a user-named tolerance and
        // a link-free session keep theirs.
        assert_eq!(super::same_mesh_tol_for(true, false), Some(1e-13));
        assert_eq!(super::same_mesh_tol_for(true, true), None);
        assert_eq!(super::same_mesh_tol_for(false, false), None);
    }

    use super::*;
    use crate::boundary::{BoundaryFace, Hydrograph};
    use crate::forcing::tests::two_cell_area;
    use fast_unsteady_bundle::ruleset::RuleSet;

    #[test]
    #[ignore = "requires a CUDA device and the resident DW plugin"]
    fn vram_courant_rows_match_synchronous_output() {
        compare_courant_rows(false);
    }

    #[test]
    #[ignore = "requires a CUDA device and the resident DW plugin"]
    fn vram_courant_streams_redone_steps_bit_for_bit() {
        compare_courant_rows(true);
    }

    fn compare_courant_rows(redo: bool) {
        let mut model = crate::model::tests::flow_model(0, 0);
        model.end = 24;
        model.output_seconds = 4;
        model.native_courant = Some(crate::adaptive::NativeCourantControls {
            minimum: 0.0,
            maximum: 1e6,
            count_to_double: 1000,
            max_doublings: 0,
            max_halvings: 0,
        });
        if redo {
            // Make the inflow fail its first iteration. The Courant clock stays
            // fixed, so only the convergence check can subdivide a step.
            model.redo_halvings = crate::pieces::REDO_HALVINGS;
            let step = &mut model.areas[0].step;
            step.max_iterations = 1;
            step.native_iteration_cap = true;
            step.stage_tolerance = 1e-13;
            step.volume_tolerance = 1e-13;
        }
        let run = |stream| {
            std::thread::scope(|scope| model.courant_vram(scope, 3, 4, false, false, stream))
                .unwrap()
                .unwrap()
        };
        let sync = run(false);
        let before = fast_unsteady_gpu_dw_cuda::gpu_io_stats().rows;
        let streamed = run(true);
        assert!(fast_unsteady_gpu_dw_cuda::gpu_io_stats().rows >= before + 6);
        assert_eq!(sync.face_courant, streamed.face_courant);
        assert_eq!(sync.base_rows, streamed.base_rows);
        let (a, b) = (&sync.areas[0], &streamed.areas[0]);
        if redo {
            assert!(a.redone.steps > 0, "{:?}", a.redone);
            assert!(a.redone.pieces > a.redone.steps);
            assert!(a.redone.shortest_seconds < model.areas[0].step.seconds);
        }
        assert_eq!(a.redone, b.redone);
        // Compare the actual bits of every series destined for the base HDF
        // group, including signed zeros and any NaN payloads.
        assert!(!a.water_surface.is_empty() && !a.face_velocity.is_empty());
        for series in crate::model::BaseSeries::ALL {
            let bits = |area: &AreaOutput| {
                area.values(series)
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>()
            };
            assert_eq!(bits(a), bits(b), "{series:?}");
        }
        // Debug also includes the hydrograph and adaptive rows, iterations and summaries.
        assert_eq!(format!("{:?}", sync.areas), format!("{:?}", streamed.areas));
    }

    #[cfg(feature = "faer")]
    #[test]
    #[ignore = "requires a CUDA device and the resident DW plugin"]
    fn vram_stage_face_uses_the_starting_section() {
        let mut model = crate::model::tests::flow_model(0, 0);
        model.end = 2;
        model.initial_elevations[0] = Some(101.0);
        model.boundaries[0][0].kind = BoundaryKind::Stage {
            series: Hydrograph::from_points(vec![0.0, 1.0], vec![100.8; 2]),
            use_initial_stage: true,
        };
        model.additional.face_water_surface = true;
        let cpu = model
            .run_fixed_step_outputs(crate::dw::faer_solver, 1)
            .unwrap();
        let gpu = model.try_run_fixed_step_vram(1, false).unwrap().unwrap();
        let row = &cpu.areas[0].face_water_surface[..2];
        assert_ne!(row[0], 101.0);
        assert_eq!(row, &gpu.areas[0].face_water_surface[..2]);
    }

    fn internal_line_model() -> Model {
        use crate::boundary::{InternalCell, InternalLine};
        let mut model = crate::model::tests::flow_model(0, 0);
        model.boundaries[0].clear();
        model.end = 4;
        model.internal_lines = vec![vec![InternalLine {
            name: "Inside".into(),
            series: Hydrograph::from_points(vec![0.0, 1.0], vec![4.0, 4.0]),
            cells: vec![
                InternalCell {
                    cell: 0,
                    fraction: 0.25,
                },
                InternalCell {
                    cell: 1,
                    fraction: 0.75,
                },
            ],
        }]];
        model
    }

    #[test]
    fn only_plans_needing_host_state_select_device_areas() {
        let mut model = crate::model::tests::flow_model(0, 0);
        assert!(!model.needs_device_areas());
        model.bridge_trial = true;
        assert!(model.needs_device_areas());
        model.bridge_trial = false;
        model.additional.face_flow = true;
        assert!(model.needs_device_areas());
        model.additional.face_flow = false;
        // Cell Water Surface Error and Face Courant stay on the fast output-only VRAM path.
        model.additional.cell_water_surface_error = true;
        model.additional.face_courant = true;
        assert!(!model.needs_device_areas());
        model.additional = Default::default();
        model.rules.rain_sum_order = true;
        assert!(model.needs_device_areas());
        model.rules.rain_last = true;
        assert_eq!(
            model.device_areas_disqualifier().as_deref(),
            Some("rain after boundary terms")
        );
        model.rules = Default::default();
        model.corrections.face_courant_record = true;
        assert!(model.needs_device_areas());
        model.corrections = Default::default();
        model.evapotranspiration =
            Some(crate::evapotranspiration::Evapotranspiration::from_inches_per_hour(0.5));
        assert!(model.needs_device_areas());
        assert!(internal_line_model().needs_device_areas());
    }

    /// The plan form of stock BaldEagle p06: a same-mesh connection on the Courant clock with
    /// every additional output and the native iteration cap.
    fn same_mesh_courant_model(gated: bool) -> Model {
        let mut model = crate::model::tests::flow_model(0, 0);
        model.same_mesh_links =
            vec![crate::same_mesh_link::crest_stop_tests::link(110.0, false, gated).0];
        model.end = 40;
        model.output_seconds = 10;
        model.base_step = 2.into();
        model.areas[0].step.seconds = 2.0;
        model.areas[0].step.native_iteration_cap = true;
        model.gate_flow_tolerance = Some(crate::gate_coupling::FlowTolerance {
            relative: 0.001,
            minimum: 0.0,
        });
        model.connection_warmup_steps = 3;
        model.plan_warmup_count = 3;
        model.native_courant = Some(crate::adaptive::NativeCourantControls {
            minimum: 0.02,
            maximum: 0.2,
            count_to_double: 2,
            max_doublings: 2,
            max_halvings: 2,
        });
        model.additional = crate::additional_outputs::AdditionalOutputs {
            face_flow: true,
            face_water_surface: true,
            face_eddy_viscosity: true,
            summary_face_shear: true,
            cell_velocity: true,
            cell_water_surface_error: true,
            face_courant: true,
        };
        model
    }

    /// Only the resident drivers step a same-mesh connection on the device, so nothing they do
    /// themselves may send such a plan to host-managed area steps, which refuse it.
    #[test]
    fn a_same_mesh_plan_stays_on_the_resident_drivers() {
        let mut model = same_mesh_courant_model(true);
        for ruleset in [RuleSet::Hecras70, RuleSet::Hecras66] {
            model.ruleset = ruleset;
            assert!(!model.needs_device_areas());
            assert_eq!(model.resident_form_refusal(true), None);
            assert_eq!(model.resident_plan_refusal(), None);
        }
        // The device's largest Courant number takes in the faces of a weir equation.
        let weir = vec![crate::same_mesh_link::crest_stop_tests::weir_link().0];
        let links = std::mem::replace(&mut model.same_mesh_links, weir);
        assert_eq!(
            model.resident_plan_refusal().unwrap(),
            resident_refusal_text("overflow by the weir equation under Courant stepping")
        );
        model.same_mesh_links = links;
        // Without the connection the same outputs keep the host-managed route.
        let links = std::mem::take(&mut model.same_mesh_links);
        assert!(model.needs_device_areas());
        model.same_mesh_links = links;
        // What a same-mesh plan still cannot have is refused by name.
        model.bridge_trial = true;
        assert_eq!(
            model.resident_plan_refusal().unwrap(),
            resident_refusal_text("a same-mesh connection with host-managed area steps")
        );
        model.bridge_trial = false;
        model.corrections.face_courant_record = true;
        assert!(model.resident_plan_refusal().is_some());
        model.corrections = Default::default();
        model.areas[0].step.native_partial_structure_seeds = true;
        assert_eq!(
            model.resident_plan_refusal().unwrap(),
            resident_refusal_text("local-grid structure seeds")
        );
        model.areas[0].step.native_partial_structure_seeds = false;
        model.rules.rain_last = true;
        assert!(
            model
                .resident_plan_refusal()
                .unwrap()
                .contains("an assumed rule that changes the device arithmetic")
        );
    }

    /// The device reports an empty local grid (HEC-RAS 6.6) as -1 active cells, and the record is
    /// the host's: status 7, no residual or correction cell, no active cell.
    #[test]
    fn an_empty_local_grid_is_recorded_as_the_host_records_it() {
        let mut out = CudaDwStepOutput {
            converged: 1,
            iterations: 4,
            outer_iterations: 3,
            active_cells: -1,
            max_res_depth: 0.003,
            max_res_cell: 7,
            max_correction: 0.002,
            max_corr_cell: 9,
            ..Default::default()
        };
        let record = iteration_from_vram(&out, 200);
        assert_eq!((record.outer, record.status), (2, 7));
        assert_eq!(record.percent_active, 0.0);
        assert_eq!((record.residual, record.correction), ((0.0, -1), (0.0, -1)));
        out.active_cells = 50;
        let record = iteration_from_vram(&out, 200);
        assert_eq!(record.percent_active, 25.0);
        assert_eq!(record.correction.1, 9);
    }

    /// The host samples the flow lines once before the first step, so that step starts from a
    /// line-stage guess and stored face stages; the resident drivers take both over.
    #[test]
    fn the_first_step_starts_from_the_sampled_flow_lines() {
        let model = crate::model::tests::flow_model(0, 0);
        let (area, bc) = (&model.geometry.areas[0], &model.boundaries[0]);
        let mut forcing = FaceForcing::new(area, bc).unwrap();
        let mut lines = vec![None; bc.len()];
        let mut faces: Vec<f32> = area
            .mesh
            .faces
            .iter()
            .map(|f| f.minimum_elevation)
            .collect();
        let dry = faces.clone();
        forcing.copy_flow_stage_state(&mut lines, &mut faces);
        assert_eq!((&lines, &faces), (&vec![None; bc.len()], &dry));
        forcing.update(&[101.0, 101.2], 0.0, 1.0).unwrap();
        forcing.copy_flow_stage_state(&mut lines, &mut faces);
        assert!(lines.iter().all(Option::is_some));
        assert_ne!(faces, dry);
    }

    /// The starting record of a run without a warm-up: the whole area active, nothing solved.
    #[test]
    fn a_run_starts_from_the_native_starting_record() {
        let record = crate::dw::starting_record();
        assert_eq!((record.inner, record.outer, record.status), (0, 0, 0));
        assert_eq!(record.percent_active, 100.0);
    }

    /// The resident Courant driver against the CPU on a same-mesh crest with every additional
    /// output, under both rule sets, with and without the combined warm-up. The two flat cells
    /// drown a gate at once, which stops a run, so the gate flows are left to the engine test 1g.
    #[cfg(feature = "faer")]
    #[test]
    #[ignore = "requires a CUDA device and the resident DW plugin"]
    fn vram_same_mesh_courant_matches_faer() {
        let mut model = same_mesh_courant_model(false);
        for (ruleset, warmup) in [
            (RuleSet::Hecras70, 3),
            (RuleSet::Hecras70, 0),
            (RuleSet::Hecras66, 3),
        ] {
            model.ruleset = ruleset;
            model.connection_warmup_steps = warmup;
            model.plan_warmup_count = warmup;
            let cpu = model
                .run_native_courant(crate::dw::faer_solver, 10, 10, false)
                .unwrap();
            let gpu = model
                .try_run_courant_vram(10, 10, false, false)
                .unwrap()
                .expect("the resident Courant driver ran");
            let (a, b) = (&cpu.areas[0], &gpu.areas[0]);
            assert_eq!(cpu.same_mesh_steps.len(), gpu.same_mesh_steps.len());
            assert!(cpu.same_mesh_steps.len() > 4);
            for (name, limit, left, right) in [
                ("water surface", 1e-4, &a.water_surface, &b.water_surface),
                ("face velocity", 1e-3, &a.face_velocity, &b.face_velocity),
                ("face flow", 5e-2, &a.face_flow, &b.face_flow),
                (
                    "face water surface",
                    1e-4,
                    &a.face_water_surface,
                    &b.face_water_surface,
                ),
                (
                    "face shear stress",
                    1e-4,
                    &a.face_shear_stress,
                    &b.face_shear_stress,
                ),
                (
                    "cell velocity x",
                    1e-3,
                    &a.cell_velocity_x,
                    &b.cell_velocity_x,
                ),
                (
                    "cell velocity y",
                    1e-3,
                    &a.cell_velocity_y,
                    &b.cell_velocity_y,
                ),
            ] {
                assert!(!left.is_empty(), "{name}");
                assert_eq!(left.len(), right.len(), "{name}");
                for (i, (u, v)) in left.iter().zip(right).enumerate() {
                    assert!((u - v).abs() <= limit, "{ruleset:?} {name} {i}: {u} vs {v}");
                }
            }
            assert_eq!(
                a.iterations[0].percent_active,
                b.iterations[0].percent_active
            );
        }
    }

    #[cfg(feature = "faer")]
    #[test]
    #[ignore = "requires a CUDA device and the resident DW plugin"]
    fn vram_internal_line_sources_and_face_outputs_match_faer() {
        let mut model = internal_line_model();
        model.additional.face_flow = true;
        let host = model
            .run_fixed_step_outputs(crate::dw::faer_solver, 1)
            .unwrap();
        let before = vram_dw_stats().vram_dw_steps;
        model.prepare_device_areas().unwrap();
        let gpu = model
            .run_fixed_step_outputs(crate::dw::amg_solver, 1)
            .unwrap();
        assert!(vram_dw_stats().vram_dw_steps >= before + 4);
        let (a, b) = (&host.areas[0], &gpu.areas[0]);
        assert_eq!(a.boundaries[0].base.flows, b.boundaries[0].base.flows);
        assert!(b.boundaries[0].base.flows.ends_with(&[1.0, 3.0]));
        for (left, right) in [
            (&a.water_surface, &b.water_surface),
            (&a.face_flow, &b.face_flow),
        ] {
            assert!(!left.is_empty());
            assert_eq!(left.len(), right.len());
            for (u, v) in left.iter().zip(right) {
                assert!((u - v).abs() < 1e-4, "{u} vs {v}");
            }
        }
    }

    #[cfg(feature = "faer")]
    #[test]
    #[ignore = "requires a CUDA device and bridge export"]
    fn vram_bridge_drag_changes_and_clears_like_faer() {
        let area = two_cell_area();
        let mut stage = vec![101.0, 100.7];
        let controls = crate::dw::StepControls {
            seconds: 0.5,
            theta: 1.0,
            stage_tolerance: 1e-6,
            volume_tolerance: 1e-6,
            max_iterations: 30,
            native_iteration_cap: false,
            native_partial_structure_seeds: false,
        };
        let mut host = crate::dw::DiffusionWave::new(&area, crate::dw::faer_solver()).unwrap();
        let mut device = DeviceArea::new(&area, &stage, &controls, false).unwrap();
        let mut forcing = FaceForcing::new(&area, &[]).unwrap();
        for drag in [&[(2, 2.0)][..], &[(2, 1.5)], &[]] {
            forcing
                .update_with_ramp(&stage, 0.5, 1.0, None, 0.5, drag)
                .unwrap();
            let (terms, prepared) = forcing.prepared_terms();
            let cpu = host
                .step_weighted(&stage, terms, &[0.0; 2], controls, Some(prepared), None)
                .unwrap();
            device.set_bridges(drag).unwrap();
            let gpu = device.step(&forcing, &[0.0; 2], controls).unwrap();
            assert!((cpu.discharge[2] - gpu.discharge[2]).abs() < 1e-4);
            for (a, b) in cpu.stage.iter().zip(&gpu.stage) {
                assert!((a - b).abs() < 1e-5);
            }
            stage = cpu.stage;
        }
    }

    #[test]
    fn gridded_rain_defaults_to_host_and_respects_host_override() {
        assert!(!gridded_device_requested(false, false));
        assert!(!gridded_device_requested(false, true));
        assert!(!gridded_device_requested(true, true));
    }

    #[test]
    fn gridded_rain_device_path_requires_explicit_opt_in() {
        assert!(gridded_device_requested(true, false));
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
        assert_eq!(modeled_step_seconds(36.0, 120.0), 120.0);
        assert_eq!(modeled_step_seconds(120.0, 120.0), 120.0);
        assert_eq!(modeled_step_seconds(0.0, 60.0), 60.0);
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

    /// A withdrawing line books on the device path what the host tally books: the limited face
    /// flows as outflow with the ND-2 correction, and outside the accounting without it.
    #[test]
    fn a_withdrawal_is_booked_as_the_host_books_it() {
        let area = two_cell_area();
        let (seconds, time) = (60.0, 3600.0);
        // The first cell holds 100 ft³ and the second one 10 ft³; the line asks for 12 ft³/s.
        let stage = [101.0, 100.6];
        for book in [false, true] {
            for asked in [-0.5_f32, -12.0] {
                let bc = [BoundaryLine {
                    name: "Outflow".into(),
                    kind: BoundaryKind::Flow {
                        series: Hydrograph::from_points(vec![0.0, 1.0], vec![asked, asked]),
                        energy_slope: 0.001,
                    },
                    faces: [0, 1]
                        .map(|index| BoundaryFace {
                            index,
                            fraction: 1.0,
                        })
                        .to_vec(),
                }];
                let state = || Step {
                    stage: stage.to_vec(),
                    discharge: vec![0.0; 3],
                    iterations: 1,
                    maximum_volume_residual: 0.0,
                };
                let (still, mut taken) = (state(), state());
                let mut forcing = FaceForcing::new(&area, &bc).unwrap();
                forcing
                    .update_with_ramp(&stage, time, 1.0, None, seconds, &[])
                    .unwrap();
                forcing.limit_withdrawals(&still.discharge, seconds, &[]);
                let mut flux = Vec::new();
                forcing
                    .device_boundary_faces(&mut Vec::new(), &mut flux)
                    .unwrap();
                for item in &flux {
                    taken.discharge[item.face as usize] = item.discharge;
                }
                let new = || VolumeTally {
                    book_withdrawals: book,
                    ..VolumeTally::default()
                };
                let (mut host, mut device) = (new(), new());
                let controls = crate::dw::StepControls {
                    seconds,
                    theta: 1.0,
                    stage_tolerance: 0.01,
                    volume_tolerance: 0.01,
                    max_iterations: 10,
                    native_iteration_cap: false,
                    native_partial_structure_seeds: false,
                };
                host.accept(&forcing, &still, &taken, &[0.0; 2], time, controls);
                device.book_withdrawal(withdrawn_volume(&area, &bc, time, seconds, &flux));
                let books = |tally: &VolumeTally| [tally.flux_in, tally.flux_out, tally.withdrawn];
                assert_eq!(books(&device), books(&host), "{asked} cfs, booked: {book}");
                let volume = host.flux_out + host.withdrawn;
                let wanted = seconds * f64::from(-asked);
                assert!(volume > 0.0 && volume < wanted + 1e-3, "{volume} {wanted}");
                assert_eq!(host.withdrawn == 0.0, book);
                assert_eq!(host.net_in(), -volume);
                // Without the correction the reported error is minus the volume (ND-2); the
                // balance sees none.
                let reported = f64::from(host.finish(-volume).error) * 43560.0;
                let missing = if book { 0.0 } else { -volume };
                assert!((reported - missing).abs() < 1e-3, "{reported} {missing}");
            }
        }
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
            initial_faces: crate::forcing::InitialFaces::State,
            rule: StartRow::prior_start(),
            prior: Some(&prior),
            saved: None,
            gravity: 32.174,
        };
        let mut output = AreaOutput::new(&area.mesh, &bc, 2, false);
        for _ in 0..2 {
            record_output_row(
                &area,
                &CellBeds::of(&area.mesh),
                &forcing,
                &state,
                None,
                None,
                false,
                start,
                false,
                false,
                120.0,
                None,
                crate::additional_outputs::AdditionalOutputs::default(),
                None,
                &mut output,
                true,
                false,
                &mut RowMemo::default(),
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
        // Reference locations, Cell Water Surface Error, Face Courant, and CN restarts are all
        // admitted on the resident VRAM path.
        model.reference_locations = vec![reference_output::Locations::synthetic(
            "Centerline Ref",
            &[(2, 1.0)],
            &[0],
        )];
        model.additional.cell_water_surface_error = true;
        model.additional.face_courant = true;
        assert!(build_only(model.vram_disqualifier(false)));
        model.reference_locations.clear();
        model.additional = Default::default();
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
            initial_faces: crate::forcing::InitialFaces::State,
            rule: StartRow::of_run(0, 0, false, false),
            prior: None,
            saved: Some(&saved),
            gravity: 32.174,
        };
        let mut output = AreaOutput::new(&area.mesh, &bc, 2, false);
        for _ in 0..2 {
            record_output_row(
                &area,
                &CellBeds::of(&area.mesh),
                &forcing,
                &state,
                None,
                None,
                false,
                start,
                false,
                false,
                120.0,
                None,
                crate::additional_outputs::AdditionalOutputs::default(),
                None,
                &mut output,
                true,
                false,
                &mut RowMemo::default(),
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

    #[cfg(feature = "faer")]
    #[test]
    #[ignore = "requires a CUDA device and the resident DW plugin"]
    fn vram_dw_reference_lines_and_wse_error_courant_match_cpu() {
        let mut model = crate::model::tests::flow_model(0, 0);
        model.end = 6;
        model.reference_locations = vec![reference_output::Locations::synthetic(
            "Centerline Gage",
            &[(2, 1.0)],
            &[0, 1],
        )];
        model.additional.cell_water_surface_error = true;
        model.additional.face_courant = true;
        let cpu = model
            .run_fixed_step_outputs(crate::dw::faer_solver, 1)
            .unwrap();
        let gpu = model
            .try_run_fixed_step_vram(1, false)
            .unwrap()
            .expect("VRAM resident fixed-step driver ran");
        let (a, b) = (&cpu.areas[0], &gpu.areas[0]);
        let (ra, rb) = (a.reference.as_ref().unwrap(), b.reference.as_ref().unwrap());
        assert_eq!(ra.line_base(0).len(), rb.line_base(0).len());
        assert!(ra.line_base(0).iter().any(|row| row[0].abs() > 0.0));
        let (mut max_q, mut max_z) = (0.0f32, 0.0f32);
        for (x, y) in ra.line_base(0).iter().zip(rb.line_base(0)) {
            max_q = max_q.max((x[0] - y[0]).abs());
            max_z = max_z.max((x[1] - y[1]).abs());
            // Face 2 connects two cells at nearly equal stage (`dQ/d(dZ) ~ 1200 cfs/ft`), so a
            // sub-ULP (`~1.5e-6 ft`) CPU direct-LU vs GPU Krylov stage difference shifts `Q` by
            // `~1.9e-3 cfs` (< 3e-5 of the 80 cfs inflow) while WSE matches to `< 1e-5 ft`.
            assert!((x[0] - y[0]).abs() < 5e-3, "ref line flow {x:?} vs {y:?}");
            assert!((x[1] - y[1]).abs() < 1e-4, "ref line stage {x:?} vs {y:?}");
        }
        let (mut max_pz, mut max_pv) = (0.0f32, 0.0f32);
        for p in 0..2 {
            for (x, y) in ra.point_base(p).iter().zip(rb.point_base(p)) {
                max_pz = max_pz.max((x[0] - y[0]).abs());
                max_pv = max_pv.max((x[1] - y[1]).abs());
                assert!(
                    (x[0] - y[0]).abs() < 1e-4,
                    "ref point {p} stage {x:?} vs {y:?}"
                );
                assert!(
                    (x[1] - y[1]).abs() < 5e-3,
                    "ref point {p} vel {x:?} vs {y:?}"
                );
            }
        }
        assert_eq!(
            a.cell_water_surface_error.len(),
            b.cell_water_surface_error.len()
        );
        let mut max_err = 0.0f32;
        for (x, y) in a
            .cell_water_surface_error
            .iter()
            .zip(&b.cell_water_surface_error)
        {
            max_err = max_err.max((x - y).abs());
            assert!((x - y).abs() < 1e-4, "wse error {x} vs {y}");
        }
        assert_eq!(a.face_courant.len(), b.face_courant.len());
        assert!(b.face_courant.iter().any(|&v| v > 0.0));
        let mut max_cfl = 0.0f32;
        for (x, y) in a.face_courant.iter().zip(&b.face_courant) {
            max_cfl = max_cfl.max((x - y).abs());
            assert!((x - y).abs() < 1e-3, "face courant {x} vs {y}");
        }
        eprintln!(
            "vram_dw_ref_wse_cfl max diffs: q={max_q:.3e} z={max_z:.3e} pz={max_pz:.3e} pv={max_pv:.3e} wse_err={max_err:.3e} cfl={max_cfl:.3e}"
        );
    }

    #[cfg(feature = "faer")]
    #[test]
    #[ignore = "requires a CUDA device and the resident DW plugin with CN restart exports"]
    fn vram_dw_cn_restart_round_trip_matches_cpu() {
        let mut model = crate::model::tests::area_rain_and_curve_number_model();
        let mid = 3 * 1800;
        model.restart_targets = vec![crate::restart_output::Target {
            elapsed_seconds: mid,
            name: "test.rst".into(),
            outputs: fast_unsteady_bundle::omitted_outputs::RestartWritten {
                at_time: true,
                at_end: false,
            },
        }];
        let cpu = model
            .run_fixed_step_outputs(crate::dw::faer_solver, model.output_seconds)
            .unwrap();
        let gpu = model
            .try_run_fixed_step_vram(model.output_seconds, false)
            .unwrap()
            .expect("VRAM CN run succeeded");
        let cpu_cp = &cpu.areas[0].restart_checkpoints[0];
        let gpu_cp = gpu
            .areas
            .into_iter()
            .next()
            .unwrap()
            .restart_checkpoints
            .into_iter()
            .next()
            .unwrap();
        let cpu_loss = cpu_cp.state.loss.as_ref().expect("CPU CN trailer");
        let gpu_loss = gpu_cp.state.loss.as_ref().expect("GPU CN trailer");
        for (name, a, b) in [
            ("rainfall", &cpu_loss.rainfall, &gpu_loss.rainfall),
            ("infiltrated", &cpu_loss.infiltrated, &gpu_loss.infiltrated),
            ("excess", &cpu_loss.excess, &gpu_loss.excess),
            ("dry_seconds", &cpu_loss.dry_seconds, &gpu_loss.dry_seconds),
            (
                "infiltration_rate",
                &cpu_loss.infiltration_rate,
                &gpu_loss.infiltration_rate,
            ),
        ] {
            for (x, y) in a.iter().zip(b) {
                assert!((x - y).abs() < 1e-5, "CN restart {name}: {x} vs {y}");
            }
        }
        for (a, b) in cpu_loss.surface.iter().zip(&gpu_loss.surface) {
            for (x, y) in a.iter().zip(b) {
                assert!((x - y).abs() < 1e-5, "CN restart surface: {x} vs {y}");
            }
        }
        // Now resume from the GPU CN restart checkpoint on both CPU and GPU VRAM.
        let mut resumed = crate::model::tests::area_rain_and_curve_number_model();
        resumed.restart = Some(gpu_cp.state);
        let cpu_res = resumed
            .run_fixed_step_outputs(crate::dw::faer_solver, resumed.output_seconds)
            .unwrap();
        let gpu_res = resumed
            .try_run_fixed_step_vram(resumed.output_seconds, false)
            .unwrap()
            .expect("VRAM CN resumed run succeeded");
        for (x, y) in cpu_res.areas[0]
            .water_surface
            .iter()
            .zip(&gpu_res.areas[0].water_surface)
        {
            assert!((x - y).abs() < 1e-4, "resumed stage {x} vs {y}");
        }
        for (x, y) in cpu_res.areas[0]
            .cumulative_infiltration_inches
            .iter()
            .zip(&gpu_res.areas[0].cumulative_infiltration_inches)
        {
            assert!((x - y).abs() < 1e-4, "resumed infiltration {x} vs {y}");
        }
        for (x, y) in cpu_res.areas[0]
            .cumulative_excess_inches
            .iter()
            .zip(&gpu_res.areas[0].cumulative_excess_inches)
        {
            assert!((x - y).abs() < 1e-4, "resumed excess {x} vs {y}");
        }
    }

    #[cfg(feature = "faer")]
    #[test]
    #[ignore = "requires a CUDA device and the resident DW plugin"]
    fn vram_dw_reference_line_hydro_handoff_publishes_all_rows() {
        use crate::hydro::{Clock, Handoff, HydroChannel, LineKind, Location};
        let mut model = crate::model::tests::flow_model(0, 0);
        model.end = 4;
        model.reference_locations = vec![reference_output::Locations::synthetic(
            "Outlet Ref",
            &[(2, 1.0)],
            &[],
        )];
        let area_name = model.geometry.areas[0].name.clone();
        let channel = HydroChannel::new(
            Location {
                kind: LineKind::Reference,
                area: area_name,
                line: "Outlet Ref".into(),
            },
            Clock {
                start: model.start,
                interval: 1,
                rows: 5,
            },
        );
        let handoff = Arc::new(Handoff {
            inflows: Vec::new(),
            outflows: vec![channel.clone()],
        });
        let _entered = handoff.enter();
        let gpu = model
            .try_run_fixed_step_vram(1, false)
            .unwrap()
            .expect("VRAM ref handoff run");
        let expected: Vec<f32> = gpu.areas[0]
            .reference
            .as_ref()
            .unwrap()
            .line_hydrograph(0)
            .iter()
            .map(|r| r[0])
            .collect();
        assert_eq!(channel.recorded(), 5);
        assert_eq!(channel.flows(), expected);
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
