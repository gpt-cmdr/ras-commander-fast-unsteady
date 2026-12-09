//! Fixed-pattern diffusion-wave correction solve with frozen face properties.
//!
//! The caller supplies stages and the face conductances and source rates for a time step.
//! The cell solve follows the documented volume balance and piecewise storage law.

use crate::dw_active::{ActiveCache, ActiveDomain};
use crate::dw_partial::{CurrentGrid, PartialGrid, PartialStep};
use crate::geometry::FlowArea;
use crate::htab::{cell_storage_hinted, cell_storage_hinted_zero_subinvert};
use crate::mesh::Mesh;
use fast_unsteady_linalg::{CsrMatrix, CsrPattern, LinearSolver};
use fast_unsteady_results::twod::AreaIteration;
use rayon::ThreadPool;
use rayon::prelude::*;
use std::collections::VecDeque;
use std::sync::Arc;

#[cfg(test)]
mod strict_volume_tests;

pub(crate) const RESIDUAL_AREA_FRACTION: f64 = 0.1;
const DW_PAR_THRESHOLD: usize = 4096;
const DW_PAR_GRAIN: usize = 2048;

/// Parse the `FAST_UNSTEADY_STRICT_VOLUME` environment variable value.
/// Strictly enabled only when set to `"1"` (default OFF = bit-identical HEC-RAS 7.0.2 parity).
#[inline]
pub(crate) fn parse_strict_volume_env(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

/// Returns `true` when `FAST_UNSTEADY_STRICT_VOLUME=1` is set in the environment.
///
/// Opt-in strict volume-conservation mode (`T3 + T7`), explicitly outside HEC-RAS 7.0.2 parity:
/// - Dry cells (`stage <= minimum_elevation`) are included in the volume-residual convergence
///   check so a draining cell with a nonzero balance cannot trigger early exit.
/// - Sub-invert cell-storage Newton tangents use `slope = 0.0` (exact left derivative) with a
///   positive diagonal safeguard only for isolated completely-dry disconnected components.
/// - Applies to the CPU full-grid and partial-grid DW solvers; the GPU VRAM-resident path is
///   tracked as a separate follow-up.
pub fn strict_volume_env_enabled() -> bool {
    parse_strict_volume_env(std::env::var("FAST_UNSTEADY_STRICT_VOLUME").ok().as_deref())
}

/// Face term in the outward direction of native connectivity column zero.
#[derive(Debug, Clone, Copy, Default)]
pub enum FaceTerm {
    #[default]
    Closed,
    /// Water exchanges between the two physical cells.
    Interior { conductance: f64 },
    /// A prescribed stage in the external ghost cell.
    Stage { conductance: f64, elevation: f64 },
    /// Signed flow in the stored face-normal direction.
    Flux { discharge: f64 },
}

#[derive(Clone, Copy)]
pub(crate) struct FacePressure {
    pub factor: f64,
    pub inverse_distance: f64,
}

impl FacePressure {
    pub(crate) fn cut_discharge(self, stage_a: f64, stage_b: f64) -> f64 {
        self.factor * (stage_a * self.inverse_distance - stage_b * self.inverse_distance)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct PreparedFaces<'a> {
    pub weights: &'a [f64],
    pub outer_stage_weights: &'a [f64],
    pub pressure: &'a [FacePressure],
}

#[derive(Clone, Copy)]
pub(crate) struct StageFace {
    pub index: usize,
    pub cell: usize,
    pub elevation: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct StepControls {
    pub seconds: f64,
    pub theta: f64,
    pub stage_tolerance: f64,
    pub volume_tolerance: f64,
    pub max_iterations: usize,
}

#[derive(Debug)]
pub struct Step {
    pub stage: Vec<f64>,
    pub discharge: Vec<f64>,
    pub iterations: usize,
    pub maximum_volume_residual: f64,
}

/// Exact bit-keyed per-cell memo of `cell_storage` plus cached HTAB segment hint (`u8`).
/// The initial key `u64::MAX` is a NaN payload for which `cell_storage` returns `(0.0, 0.0)`.
type StorageMemo = (u64, f64, f64, u8);
const EMPTY_STORAGE_MEMO: StorageMemo = (u64::MAX, 0.0, 0.0, 0);

#[inline]
fn memo_storage_entry(
    entry: &mut StorageMemo,
    area: &FlowArea,
    cell: usize,
    stage: f64,
    strict_volume: bool,
) -> (f64, f64) {
    let bits = stage.to_bits();
    if entry.0 == bits {
        return (entry.1, entry.2);
    }
    let mut hint = entry.3;
    let curve = area.tables.cell_volume.curve(cell);
    let surface_area = f64::from(area.mesh.cells[cell].surface_area);
    let (volume, surface) = if strict_volume {
        cell_storage_hinted_zero_subinvert(curve, surface_area, stage, &mut hint)
    } else {
        cell_storage_hinted(curve, surface_area, stage, &mut hint)
    };
    *entry = (bits, volume, surface, hint);
    (volume, surface)
}

#[inline]
fn memo_storage(
    memo: &mut [StorageMemo],
    area: &FlowArea,
    cell: usize,
    stage: f64,
    strict_volume: bool,
) -> (f64, f64) {
    memo_storage_entry(&mut memo[cell], area, cell, stage, strict_volume)
}

/// Precomputed strictly-lower symmetric off-diagonal CSR index built lazily when multi-threaded
/// DW workers are enabled. Each row `i` lists its lower neighbors (`j < i`) in strictly increasing
/// column order with direct slot index into upper-triangular `matrix.values`, enabling a 100%
/// atomic-free parallel symmetric `pressure_product` that reproduces the exact native 1-thread
/// summation order bit-for-bit across any thread count!
struct LowerOffDiagIndex {
    row_ptr: Vec<u32>,
    col_idx: Vec<u32>,
    val_slot: Vec<u32>,
}

impl LowerOffDiagIndex {
    fn from_upper(pattern: &CsrPattern) -> Option<Self> {
        let n = pattern.n;
        if n > u32::MAX as usize || pattern.nnz() > u32::MAX as usize {
            return None;
        }
        let mut deg = vec![0u32; n];
        for i in 0..n {
            let s = pattern.row_ptr[i] + 1;
            let e = pattern.row_ptr[i + 1];
            for &j in &pattern.col_idx[s..e] {
                deg[j] += 1;
            }
        }
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut acc = 0usize;
        row_ptr.push(0u32);
        for &d in &deg {
            acc = acc.checked_add(d as usize)?;
            row_ptr.push(u32::try_from(acc).ok()?);
        }
        let mut col_idx = vec![0u32; acc];
        let mut val_slot = vec![0u32; acc];
        let mut cursor = row_ptr[..n].to_vec();
        // Ascending row sweep inserts lower entries (i < j) into row j in strictly increasing
        // order of i, matching the exact scatter order of serial `pressure_product`.
        for i in 0..n {
            let s = pattern.row_ptr[i] + 1;
            let e = pattern.row_ptr[i + 1];
            for k in s..e {
                let j = pattern.col_idx[k];
                let pos_j = cursor[j] as usize;
                col_idx[pos_j] = i as u32;
                val_slot[pos_j] = k as u32;
                cursor[j] += 1;
            }
        }
        Some(Self {
            row_ptr,
            col_idx,
            val_slot,
        })
    }
}

/// Split `values` into disjoint per-row-chunk mutable slices along CSR `row_ptr` boundaries.
fn split_csr_values<'v>(
    values: &'v mut [f64],
    row_ptr: &[usize],
    n: usize,
    grain: usize,
) -> Vec<(usize, usize, usize, &'v mut [f64])> {
    let mut out = Vec::with_capacity(n.div_ceil(grain));
    let mut rest = values;
    let mut row_start = 0;
    let mut base_slot = 0;
    while row_start < n {
        let row_end = (row_start + grain).min(n);
        let end_slot = row_ptr[row_end];
        let (head, tail) = rest.split_at_mut(end_slot - base_slot);
        out.push((row_start, row_end, base_slot, head));
        rest = tail;
        row_start = row_end;
        base_slot = end_slot;
    }
    out
}

#[inline]
fn merge_max_cell(a: (f64, i32), b: (f64, i32)) -> (f64, i32) {
    if b.1 < 0 {
        a
    } else if a.1 < 0 || b.0 > a.0 || (b.0 == a.0 && b.1 < a.1) {
        b
    } else {
        a
    }
}

/// Reusable BFS scratch for safeguarding completely dry disconnected components under
/// `FAST_UNSTEADY_STRICT_VOLUME=1`. Remains empty (zero allocation) in default 7.0.2 parity mode.
#[derive(Default)]
struct DryComponentGuard {
    state: Vec<u8>,
    touched: Vec<usize>,
    queue: VecDeque<usize>,
    component: Vec<usize>,
}

/// Persistent per-step scratch buffers reused across all steps of [`DiffusionWave`],
/// eliminating ~120 MB/step heap allocation churn at $N = 1\text{M}$ cells.
struct DwWorkspace {
    target: Vec<f64>,
    base_target: Vec<f64>,
    conductance_sum: Vec<f64>,
    face_weights: Vec<f64>,
    stage_faces: Vec<StageFace>,
    pressure_diag: Vec<f64>,
    target_with_stage: Vec<f64>,
    stage: Vec<f64>,
    rhs: Vec<f64>,
    delta: Vec<f64>,
    pressure: Vec<f64>,
    residual_area: Vec<f64>,
    outer_stage: Vec<f64>,
    prior_storage_memo: Vec<StorageMemo>,
    storage_memo: Vec<StorageMemo>,
    dry_guard: DryComponentGuard,
}

impl DwWorkspace {
    fn new(cells: usize, faces: usize) -> Self {
        Self {
            target: vec![0.0; cells],
            base_target: vec![0.0; cells],
            conductance_sum: vec![0.0; cells],
            face_weights: vec![0.0; faces],
            stage_faces: Vec::new(),
            pressure_diag: vec![0.0; cells],
            target_with_stage: vec![0.0; cells],
            stage: vec![0.0; cells],
            rhs: vec![0.0; cells],
            delta: vec![0.0; cells],
            pressure: vec![0.0; cells],
            residual_area: vec![0.0; cells],
            outer_stage: vec![0.0; cells],
            prior_storage_memo: vec![EMPTY_STORAGE_MEMO; cells],
            storage_memo: vec![EMPTY_STORAGE_MEMO; cells],
            dry_guard: DryComponentGuard::default(),
        }
    }
}

pub struct DiffusionWave<'a> {
    area: &'a FlowArea,
    solver: Box<dyn LinearSolver>,
    matrix: CsrMatrix,
    face_slots: Vec<Option<usize>>,
    diagnostics: AreaIteration,
    outer_reference: Vec<f64>,
    active_boundaries: Vec<usize>,
    active_cache: ActiveCache,
    work: DwWorkspace,
    workers: Option<Arc<ThreadPool>>,
    lower_off_diag: Option<LowerOffDiagIndex>,
    strict_volume: bool,
}

impl<'a> DiffusionWave<'a> {
    /// Build upper-triangle CSR in native physical cell order. Each interior face contributes
    /// one symmetric coupling. Its symbolic analysis is shared by all iterations and steps.
    pub fn new(area: &'a FlowArea, mut solver: Box<dyn LinearSolver>) -> Result<Self, String> {
        let mesh = &area.mesh;
        let n = mesh.physical_cell_count;
        let mut row_ptr = vec![0];
        let mut col_idx = Vec::with_capacity(n + mesh.faces.len());
        let mut face_slots = vec![None; mesh.faces.len()];
        let mut columns = Vec::new();
        for cell in 0..n {
            col_idx.push(cell);
            columns.clear();
            for entry in mesh.cell_faces(cell) {
                let [a, b] = mesh.faces[entry.face].cells;
                let other = if a == cell { b } else { a };
                if other > cell && other < n {
                    columns.push((other, entry.face));
                }
            }
            columns.sort_unstable();
            for &(other, face) in &columns {
                if col_idx.last() != Some(&other) {
                    col_idx.push(other);
                }
                face_slots[face] = Some(col_idx.len() - 1);
            }
            row_ptr.push(col_idx.len());
        }
        let pattern = CsrPattern {
            n,
            row_ptr,
            col_idx,
        };
        solver.analyze(&pattern).map_err(|e| e.to_string())?;
        let matrix = CsrMatrix {
            values: vec![0.0; pattern.nnz()],
            pattern,
        };
        Ok(Self {
            area,
            solver,
            matrix,
            face_slots,
            diagnostics: AreaIteration::default(),
            outer_reference: vec![0.0; n],
            active_boundaries: Vec::new(),
            active_cache: ActiveCache::default(),
            work: DwWorkspace::new(n, mesh.faces.len()),
            workers: None,
            lower_off_diag: None,
            strict_volume: strict_volume_env_enabled(),
        })
    }

    /// Enable or disable opt-in strict volume conservation (`T3 + T7`), explicitly outside
    /// HEC-RAS 7.0.2 parity. Defaults to `FAST_UNSTEADY_STRICT_VOLUME=1` (OFF when unset).
    pub fn set_strict_volume(&mut self, enabled: bool) {
        if self.strict_volume != enabled {
            self.strict_volume = enabled;
            self.work.storage_memo.fill(EMPTY_STORAGE_MEMO);
        }
    }

    /// Whether opt-in strict volume conservation (`T3 + T7`) is active on this solver.
    pub fn strict_volume(&self) -> bool {
        self.strict_volume
    }

    /// Attach or clear a Rayon worker pool for multi-threaded 2D DW assembly, symmetric pressure
    /// products, and residual scans. `None` keeps the exact single-threaded parity baseline.
    pub fn set_workers(&mut self, workers: Option<Arc<ThreadPool>>) {
        if workers.is_some() && self.lower_off_diag.is_none() {
            self.lower_off_diag = LowerOffDiagIndex::from_upper(&self.matrix.pattern);
        }
        self.workers = workers;
    }

    #[inline]
    fn parallel_pool(&self, len: usize) -> Option<&ThreadPool> {
        let pool = self.workers.as_deref()?;
        if len >= DW_PAR_THRESHOLD || crate::par::is_forced_parallel() {
            Some(pool)
        } else {
            None
        }
    }

    /// The full-mesh symbolic pattern, including rows of inactive cells.
    pub fn pattern(&self) -> &CsrPattern {
        &self.matrix.pattern
    }

    pub(crate) fn set_active_boundary_cells(&mut self, cells: Vec<usize>) {
        self.active_boundaries = cells;
    }

    pub(crate) fn diagnostics(&self) -> AreaIteration {
        self.diagnostics
    }

    pub(crate) fn outer_reference(&self) -> &[f64] {
        &self.outer_reference
    }

    /// Advance the volume balance. Source rates are positive into each physical cell. The
    /// output stage includes only physical cells. Discharge has one value per native face.
    pub fn step(
        &mut self,
        previous_stage: &[f64],
        face_terms: &[FaceTerm],
        source_rates: &[f64],
        controls: StepControls,
    ) -> Result<Step, String> {
        self.step_weighted(previous_stage, face_terms, source_rates, controls, None)
    }

    pub(crate) fn step_weighted(
        &mut self,
        previous_stage: &[f64],
        face_terms: &[FaceTerm],
        source_rates: &[f64],
        controls: StepControls,
        prepared: Option<PreparedFaces<'_>>,
    ) -> Result<Step, String> {
        let _p = crate::prof::phase("dw.step");
        let mesh = &self.area.mesh;
        let n = mesh.physical_cell_count;
        if previous_stage.len() != n
            || source_rates.len() != n
            || face_terms.len() != mesh.faces.len()
        {
            return Err("DW step input dimensions disagree with mesh".into());
        }
        if !(controls.seconds.is_finite()
            && controls.seconds > 0.0
            && (0.5..=1.0).contains(&controls.theta)
            && controls.stage_tolerance.is_finite()
            && controls.stage_tolerance > 0.0
            && controls.volume_tolerance.is_finite()
            && controls.volume_tolerance > 0.0
            && controls.max_iterations > 0)
        {
            return Err("invalid DW time-step or convergence controls".into());
        }
        let par_pool = self.workers.as_deref().filter(|_| {
            n >= DW_PAR_THRESHOLD || crate::par::is_forced_parallel()
        });
        if let Some(pool) = par_pool {
            let bad = pool.install(|| {
                previous_stage
                    .par_chunks(DW_PAR_GRAIN)
                    .zip(source_rates.par_chunks(DW_PAR_GRAIN))
                    .enumerate()
                    .map(|(chunk_idx, (z_ch, r_ch))| {
                        let base = chunk_idx * DW_PAR_GRAIN;
                        for (off, (&stage, &rate)) in z_ch.iter().zip(r_ch).enumerate() {
                            let i = base + off;
                            if !stage.is_finite()
                                || stage < f64::from(mesh.cells[i].minimum_elevation)
                                || !rate.is_finite()
                            {
                                return Some(i);
                            }
                        }
                        None
                    })
                    .reduce(
                        || None,
                        |a, b| match (a, b) {
                            (Some(x), Some(y)) => Some(x.min(y)),
                            (x, y) => x.or(y),
                        },
                    )
            });
            if let Some(i) = bad {
                return Err(format!("cell {i}: invalid initial stage or source rate"));
            }
        } else {
            for (i, (&stage, &rate)) in previous_stage.iter().zip(source_rates).enumerate() {
                if !stage.is_finite()
                    || stage < f64::from(mesh.cells[i].minimum_elevation)
                    || !rate.is_finite()
                {
                    return Err(format!("cell {i}: invalid initial stage or source rate"));
                }
            }
        }
        let p_assemble = crate::prof::phase("dw.assemble");
        let area = self.area;
        let dt = controls.seconds;
        let implicit = controls.theta * dt;
        let explicit = (1.0 - controls.theta) * dt;
        let work = &mut self.work;
        if let Some(pool) = par_pool {
            // 1. Parallel cell initial storage + source target (disjoint StorageMemo chunks).
            pool.install(|| {
                work.target
                    .par_chunks_mut(DW_PAR_GRAIN)
                    .zip(work.base_target.par_chunks_mut(DW_PAR_GRAIN))
                    .zip(work.prior_storage_memo.par_chunks_mut(DW_PAR_GRAIN))
                    .enumerate()
                    .for_each(|(chunk_idx, ((t_ch, bt_ch), m_ch))| {
                        let base = chunk_idx * DW_PAR_GRAIN;
                        for (off, ((t_slot, bt_slot), memo_entry)) in
                            t_ch.iter_mut().zip(bt_ch).zip(m_ch).enumerate()
                        {
                            let i = base + off;
                            let val =
                                memo_storage_entry(memo_entry, area, i, previous_stage[i], false).0
                                    + dt * source_rates[i];
                            *t_slot = val;
                            *bt_slot = val;
                        }
                    });
            });

            // 2. Parallel face validation + face_weights fill; collect boundary Stage/Flux terms
            //    per fixed chunk and merge in exact ascending face order.
            work.stage_faces.clear();
            let face_slots = &self.face_slots;
            type FaceChunkResult = Result<(Vec<StageFace>, Vec<(usize, f64)>), (usize, String)>;
            let face_chunks: Vec<FaceChunkResult> =
                pool.install(|| {
                    work.face_weights
                        .par_chunks_mut(DW_PAR_GRAIN)
                        .enumerate()
                        .map(|(chunk_idx, fw_ch)| {
                            let base = chunk_idx * DW_PAR_GRAIN;
                            let mut local_stages = Vec::new();
                            let mut local_deltas = Vec::new();
                            for (off, fw_slot) in fw_ch.iter_mut().enumerate() {
                                let index = base + off;
                                match face_terms[index] {
                                    FaceTerm::Closed => *fw_slot = 0.0,
                                    FaceTerm::Interior { conductance }
                                        if valid_conductance(conductance)
                                            && face_slots[index].is_some() =>
                                    {
                                        *fw_slot = prepared.map_or_else(
                                            || implicit * conductance,
                                            |p| p.weights[index],
                                        );
                                    }
                                    FaceTerm::Stage {
                                        conductance,
                                        elevation,
                                    } if valid_conductance(conductance) && elevation.is_finite() => {
                                        let Some((cell, _)) = mesh.boundary_cell(index) else {
                                            return Err((
                                                index,
                                                format!(
                                                    "face {index}: stage requires an external face"
                                                ),
                                            ));
                                        };
                                        *fw_slot = prepared.map_or_else(
                                            || implicit * conductance,
                                            |p| p.weights[index],
                                        );
                                        if explicit != 0.0 {
                                            local_deltas.push((
                                                cell,
                                                -(explicit
                                                    * conductance
                                                    * (previous_stage[cell] - elevation)),
                                            ));
                                        }
                                        local_stages.push(StageFace {
                                            index,
                                            cell,
                                            elevation,
                                        });
                                    }
                                    FaceTerm::Flux { discharge } if discharge.is_finite() => {
                                        let Some((cell, sign)) = mesh.boundary_cell(index) else {
                                            return Err((
                                                index,
                                                format!(
                                                    "face {index}: discharge requires an external face"
                                                ),
                                            ));
                                        };
                                        *fw_slot = 0.0;
                                        local_deltas.push((
                                            cell,
                                            -(dt * f64::from(sign) * discharge),
                                        ));
                                    }
                                    _ => {
                                        return Err((
                                            index,
                                            format!("face {index}: invalid DW face term"),
                                        ));
                                    }
                                }
                            }
                            Ok((local_stages, local_deltas))
                        })
                        .collect()
                });
            let mut first_err: Option<(usize, String)> = None;
            for res in &face_chunks {
                if let Err((idx, msg)) = res
                    && first_err.as_ref().is_none_or(|(best, _)| *idx < *best)
                {
                    first_err = Some((*idx, msg.clone()));
                }
            }
            if let Some((_, msg)) = first_err {
                return Err(msg);
            }
            let mut bc_deltas: Vec<(usize, f64)> = Vec::new();
            for res in face_chunks {
                let (local_stages, local_deltas) = res.unwrap();
                work.stage_faces.extend(local_stages);
                bc_deltas.extend(local_deltas);
            }

            // 3. Parallel cell-row assembly of upper CSR off-diagonals, conductance_sum, and
            //    (when explicit != 0.0) interior explicit target terms — 100% atomic-free.
            let row_ptr = &self.matrix.pattern.row_ptr;
            let val_chunks = split_csr_values(&mut self.matrix.values, row_ptr, n, DW_PAR_GRAIN);
            let face_weights = &work.face_weights;
            let cond_chunks: Vec<&mut [f64]> =
                work.conductance_sum.chunks_mut(DW_PAR_GRAIN).collect();
            let target_chunks: Vec<&mut [f64]> = work.target.chunks_mut(DW_PAR_GRAIN).collect();
            pool.install(|| {
                val_chunks
                    .into_par_iter()
                    .zip(cond_chunks.into_par_iter())
                    .zip(target_chunks.into_par_iter())
                    .for_each(|(((row_start, row_end, base_slot, val_ch), cond_ch), tgt_ch)| {
                        val_ch.fill(0.0);
                        for (local, cell) in (row_start..row_end).enumerate() {
                            let mut csum = 0.0;
                            let mut tgt = tgt_ch[local];
                            for entry in mesh.cell_faces(cell) {
                                if let FaceTerm::Interior { conductance } = face_terms[entry.face] {
                                    let fw = face_weights[entry.face];
                                    csum += fw;
                                    let [a, b] = mesh.faces[entry.face].cells;
                                    let other = if a == cell { b } else { a };
                                    if other > cell && other < n {
                                        let slot = face_slots[entry.face].unwrap();
                                        val_ch[slot - base_slot] -= fw;
                                    }
                                    if explicit != 0.0 {
                                        let vol = explicit
                                            * conductance
                                            * (previous_stage[a] - previous_stage[b]);
                                        if a == cell {
                                            tgt -= vol;
                                        } else {
                                            tgt += vol;
                                        }
                                    }
                                }
                            }
                            cond_ch[local] = csum;
                            if explicit != 0.0 {
                                tgt_ch[local] = tgt;
                            }
                        }
                    });
            });
            for (cell, delta) in bc_deltas {
                work.target[cell] += delta;
            }
        } else {
            for (i, slot) in work.target.iter_mut().enumerate() {
                *slot = memo_storage(
                    &mut work.prior_storage_memo,
                    area,
                    i,
                    previous_stage[i],
                    false,
                )
                .0 + dt * source_rates[i];
            }
            work.base_target.copy_from_slice(&work.target);
            work.face_weights.fill(0.0);
            work.stage_faces.clear();
            self.matrix.values.fill(0.0);
            for (index, (&term, face)) in face_terms.iter().zip(&mesh.faces).enumerate() {
                let [a, b] = face.cells;
                match term {
                    FaceTerm::Closed => {}
                    FaceTerm::Interior { conductance }
                        if valid_conductance(conductance) && self.face_slots[index].is_some() =>
                    {
                        let coeff =
                            prepared.map_or_else(|| implicit * conductance, |p| p.weights[index]);
                        self.matrix.values[self.face_slots[index].unwrap()] -= coeff;
                        work.face_weights[index] = coeff;
                        let volume =
                            explicit * conductance * (previous_stage[a] - previous_stage[b]);
                        work.target[a] -= volume;
                        work.target[b] += volume;
                    }
                    FaceTerm::Stage {
                        conductance,
                        elevation,
                    } if valid_conductance(conductance) && elevation.is_finite() => {
                        let (cell, _) = mesh.boundary_cell(index).ok_or_else(|| {
                            format!("face {index}: stage requires an external face")
                        })?;
                        work.face_weights[index] =
                            prepared.map_or_else(|| implicit * conductance, |p| p.weights[index]);
                        work.target[cell] -=
                            explicit * conductance * (previous_stage[cell] - elevation);
                        work.stage_faces.push(StageFace {
                            index,
                            cell,
                            elevation,
                        });
                    }
                    FaceTerm::Flux { discharge } if discharge.is_finite() => {
                        let (cell, sign) = mesh.boundary_cell(index).ok_or_else(|| {
                            format!("face {index}: discharge requires an external face")
                        })?;
                        work.target[cell] -= dt * f64::from(sign) * discharge;
                    }
                    _ => return Err(format!("face {index}: invalid DW face term")),
                }
            }

            for (cell, sum) in work.conductance_sum.iter_mut().enumerate() {
                *sum = mesh
                    .cell_faces(cell)
                    .iter()
                    .filter(|entry| matches!(face_terms[entry.face], FaceTerm::Interior { .. }))
                    .map(|entry| work.face_weights[entry.face])
                    .sum();
            }
        }
        drop(p_assemble);
        work.stage.copy_from_slice(previous_stage);
        work.outer_stage.copy_from_slice(previous_stage);
        let mut outer_iterations = 1;
        let mut inner_iterations = 0;
        let mut iterations = 0;
        let mut correction;
        let p_select = crate::prof::phase("dw.active_select");
        let mut active = ActiveDomain::select_cached(
            &mut self.active_cache,
            mesh,
            previous_stage,
            &self.active_boundaries,
            &self.matrix.pattern,
            self.solver.name(),
        );
        drop(p_select);
        let lower_off_diag = self.lower_off_diag.as_ref();
        let strict_volume = self.strict_volume;
        let mut accepted_before_correction = None;
        loop {
            let p_rows = crate::prof::phase("dw.rows");
            work.pressure_diag.copy_from_slice(&work.conductance_sum);
            work.target_with_stage.copy_from_slice(&work.target);
            for &StageFace {
                index,
                cell,
                elevation,
            } in &work.stage_faces
            {
                let weight = if outer_iterations > 1 {
                    prepared.map_or(work.face_weights[index], |p| p.outer_stage_weights[index])
                } else {
                    work.face_weights[index]
                };
                work.pressure_diag[cell] += weight;
                work.target_with_stage[cell] += weight * elevation;
            }
            if let Some(pool) = par_pool {
                let row_ptr = &self.matrix.pattern.row_ptr;
                let val_chunks =
                    split_csr_values(&mut self.matrix.values, row_ptr, n, DW_PAR_GRAIN);
                let memo_chunks: Vec<&mut [StorageMemo]> =
                    work.storage_memo.chunks_mut(DW_PAR_GRAIN).collect();
                let rhs_chunks: Vec<&mut [f64]> = work.rhs.chunks_mut(DW_PAR_GRAIN).collect();
                let ra_chunks: Vec<&mut [f64]> =
                    work.residual_area.chunks_mut(DW_PAR_GRAIN).collect();
                let stage_ref = &work.stage;
                let tgt_ref = &work.target_with_stage;
                let pdiag_ref = &work.pressure_diag;
                pool.install(|| {
                    val_chunks
                        .into_par_iter()
                        .zip(memo_chunks.into_par_iter())
                        .zip(rhs_chunks.into_par_iter())
                        .zip(ra_chunks.into_par_iter())
                        .for_each(|((((row_start, row_end, base_slot, val_ch), m_ch), rhs_ch), ra_ch)| {
                            for (local, i) in (row_start..row_end).enumerate() {
                                let (volume, surface) = memo_storage_entry(
                                    &mut m_ch[local],
                                    area,
                                    i,
                                    stage_ref[i],
                                    strict_volume,
                                );
                                rhs_ch[local] = tgt_ref[i] - volume;
                                let mut d = surface + pdiag_ref[i];
                                let cell_area = f64::from(mesh.cells[i].surface_area);
                                if d == 0.0 {
                                    d = if strict_volume && cell_area == 0.0 {
                                        1.0
                                    } else {
                                        cell_area
                                    };
                                }
                                val_ch[row_ptr[i] - base_slot] = d;
                                ra_ch[local] = surface.max(RESIDUAL_AREA_FRACTION * cell_area);
                            }
                        });
                });
            } else {
                let diagonal = &self.matrix.pattern.row_ptr[..n];
                for (i, &z) in work.stage.iter().enumerate() {
                    let (volume, surface) =
                        memo_storage(&mut work.storage_memo, area, i, z, strict_volume);
                    work.rhs[i] = work.target_with_stage[i] - volume;
                    self.matrix.values[diagonal[i]] = surface + work.pressure_diag[i];
                    let cell_area = f64::from(mesh.cells[i].surface_area);
                    work.residual_area[i] = surface.max(RESIDUAL_AREA_FRACTION * cell_area);
                    // A zero-area, isolated dry cell has a zero residual. Keep its row positive.
                    if self.matrix.values[diagonal[i]] == 0.0 {
                        self.matrix.values[diagonal[i]] = if strict_volume && cell_area == 0.0 {
                            1.0
                        } else {
                            cell_area
                        };
                    }
                }
            }
            if strict_volume {
                guard_disconnected_dry_components(
                    mesh,
                    &mut self.matrix,
                    &work.face_weights,
                    &work.conductance_sum,
                    &mut work.dry_guard,
                );
            }
            drop(p_rows);
            let p_product = crate::prof::phase("dw.pressure_product");
            if let (Some(pool), Some(lower_idx)) = (par_pool, lower_off_diag) {
                pressure_product_parallel(
                    pool,
                    &self.matrix,
                    lower_idx,
                    &work.pressure_diag,
                    &work.stage,
                    &mut work.pressure,
                    &mut work.rhs,
                );
            } else {
                pressure_product(
                    &self.matrix,
                    &work.pressure_diag,
                    &work.stage,
                    &mut work.pressure,
                );
                for (b, p) in work.rhs.iter_mut().zip(&work.pressure) {
                    *b -= p;
                }
            }
            drop(p_product);
            let p_scan = crate::prof::phase("dw.residual_scan");
            let (maximum_volume_residual, residual_depth);
            if let Some(pool) = par_pool {
                let rhs_ref = &work.rhs;
                let stage_ref = &work.stage;
                let outer_ref = &work.outer_stage;
                let ra_ref = &work.residual_area;
                let (max_vol, res_d, corr) = pool.install(|| {
                    (0..n.div_ceil(DW_PAR_GRAIN))
                        .into_par_iter()
                        .map(|chunk_idx| {
                            let lo = chunk_idx * DW_PAR_GRAIN;
                            let hi = (lo + DW_PAR_GRAIN).min(n);
                            let mut mv = 0.0f64;
                            let mut rd = (0.0f64, -1i32);
                            let mut co = (0.0f64, -1i32);
                            for i in lo..hi {
                                let abs_r = rhs_ref[i].abs();
                                if abs_r > mv {
                                    mv = abs_r;
                                }
                                let current = stage_ref[i];
                                if current > f64::from(mesh.cells[i].minimum_elevation) {
                                    update_maximum(&mut rd, abs_r / ra_ref[i], i);
                                    update_maximum(&mut co, (current - outer_ref[i]).abs(), i);
                                } else if strict_volume {
                                    update_maximum(&mut rd, abs_r / ra_ref[i], i);
                                }
                            }
                            (mv, rd, co)
                        })
                        .reduce(
                            || (0.0f64, (0.0f64, -1i32), (0.0f64, -1i32)),
                            |(mv1, rd1, co1), (mv2, rd2, co2)| {
                                (
                                    mv1.max(mv2),
                                    merge_max_cell(rd1, rd2),
                                    merge_max_cell(co1, co2),
                                )
                            },
                        )
                });
                maximum_volume_residual = max_vol;
                residual_depth = res_d;
                correction = corr;
            } else {
                maximum_volume_residual = work.rhs.iter().map(|x| x.abs()).fold(0.0, f64::max);
                let mut rd = (0.0, -1);
                correction = (0.0, -1);
                for (i, (&current, &outer)) in work.stage.iter().zip(&work.outer_stage).enumerate()
                {
                    if current > f64::from(mesh.cells[i].minimum_elevation) {
                        update_maximum(&mut rd, work.rhs[i].abs() / work.residual_area[i], i);
                        update_maximum(&mut correction, (current - outer).abs(), i);
                    } else if strict_volume {
                        update_maximum(&mut rd, work.rhs[i].abs() / work.residual_area[i], i);
                    }
                }
                residual_depth = rd;
            }
            // Native tests the residual evaluated before each solve. When the
            // unconditional first solve of an outer iteration starts within tolerance,
            // the inner loop ends after that solve without a new residual test.
            drop(p_scan);
            let accepted_before = accepted_before_correction.take();
            let reported_residual = accepted_before.unwrap_or(residual_depth);
            // The first native correction is unconditional for a nonzero balance.
            // It can wet a dry cell even when the wet-cell residual is zero.
            if (!strict_volume && accepted_before.is_some())
                || ((inner_iterations > 0 || maximum_volume_residual == 0.0)
                    && residual_depth.0 < controls.volume_tolerance)
            {
                if correction.0 < controls.stage_tolerance
                    || outer_iterations == controls.max_iterations
                {
                    let final_stage = work.stage.clone();
                    self.outer_reference.copy_from_slice(&work.outer_stage);
                    self.diagnostics = dw_iteration_record(
                        iterations,
                        outer_iterations - 1,
                        reported_residual,
                        correction,
                        correction.0 < controls.stage_tolerance,
                        // A step that needs no solve reports the full domain.
                        active
                            .as_ref()
                            .filter(|_| iterations > 0)
                            .map_or(100.0, |grid| grid.percent(n)),
                    );
                    self.active_cache.park(active.take());
                    return Ok(self.finish_step(
                        final_stage,
                        face_terms,
                        iterations,
                        maximum_volume_residual,
                    ));
                }
                // Native evaluates a local grid at the start of every later outer iteration.
                let p_partial = crate::prof::phase("dw.partial");
                if controls.theta == 1.0
                    && let Some(prepared) = prepared
                    && let Some(grid) = PartialGrid::select(
                        mesh,
                        &work.stage,
                        &work.outer_stage,
                        previous_stage,
                        outer_iterations == 1,
                        controls.stage_tolerance,
                        &CurrentGrid {
                            cells: active.as_ref().map(ActiveDomain::grid_cells),
                        },
                    )
                    && let Some(partial) = grid.try_correction(
                        PartialStep {
                            mesh,
                            face_slots: &self.face_slots,
                            full: &self.matrix,
                            stage_faces: &work.stage_faces,
                            prepared,
                            base_target: &work.base_target,
                            face_terms,
                            controls,
                            strict_volume,
                        },
                        &work.stage,
                        |i, z| memo_storage(&mut work.storage_memo, area, i, z, strict_volume),
                        self.solver.name(),
                    )?
                {
                    self.outer_reference.copy_from_slice(&partial.reference);
                    self.diagnostics = dw_iteration_record(
                        iterations + partial.solves,
                        outer_iterations + partial.solves - 1,
                        partial.residual,
                        partial.correction,
                        true,
                        grid.active_percent(),
                    );
                    self.active_cache.park(active.take());
                    return Ok(self.finish_step(
                        partial.stage,
                        face_terms,
                        iterations + 1,
                        partial.maximum_volume_residual,
                    ));
                }
                drop(p_partial);
                work.outer_stage.copy_from_slice(&work.stage);
                outer_iterations += 1;
                inner_iterations = 0;
                continue;
            }
            if inner_iterations == controls.max_iterations {
                break;
            }
            // The unconditional first solve can start with a residual already in
            // tolerance. Native retains that accepted check in its diagnostics.
            if !strict_volume
                && inner_iterations == 0
                && residual_depth.0 < controls.volume_tolerance
            {
                accepted_before_correction = Some(residual_depth);
            }
            let p_solve = crate::prof::phase("dw.solve");
            let solved_active = if let Some(grid) = active.as_mut() {
                grid.solve(&self.matrix, &work.rhs, &mut work.delta)?
            } else {
                false
            };
            if !solved_active {
                self.active_cache.park(active.take());
                self.solver
                    .factor_solve(&self.matrix, &work.rhs, &mut work.delta)
                    .map_err(|e| e.to_string())?;
            }
            drop(p_solve);
            if let Some(pool) = par_pool {
                let bad = pool.install(|| {
                    work.stage
                        .par_chunks_mut(DW_PAR_GRAIN)
                        .zip(work.delta.par_chunks(DW_PAR_GRAIN))
                        .enumerate()
                        .map(|(chunk_idx, (z_ch, dz_ch))| {
                            let base = chunk_idx * DW_PAR_GRAIN;
                            for (off, (z, &dz)) in z_ch.iter_mut().zip(dz_ch).enumerate() {
                                if !dz.is_finite() {
                                    return Some(base + off);
                                }
                                *z += dz;
                            }
                            None
                        })
                        .reduce(
                            || None,
                            |a, b| match (a, b) {
                                (Some(x), Some(y)) => Some(x.min(y)),
                                (x, y) => x.or(y),
                            },
                        )
                });
                if let Some(i) = bad {
                    return Err(format!("cell {i}: non-finite DW stage correction"));
                }
            } else {
                for (i, (z, &dz)) in work.stage.iter_mut().zip(&work.delta).enumerate() {
                    if !dz.is_finite() {
                        return Err(format!("cell {i}: non-finite DW stage correction"));
                    }
                    *z += dz;
                }
            }
            inner_iterations += 1;
            iterations += 1;
        }
        let (cell, &residual) = work
            .rhs
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
            .unwrap();
        Err(format!(
            "DW volume balance did not converge: cell {cell}, residual {residual} ft^3, stage {} ft, invert {} ft, max correction {} ft",
            work.stage[cell], mesh.cells[cell].minimum_elevation, correction.0,
        ))
    }
    fn finish_step(
        &self,
        mut stage: Vec<f64>,
        terms: &[FaceTerm],
        iterations: usize,
        maximum_volume_residual: f64,
    ) -> Step {
        let _p = crate::prof::phase("dw.finish");
        let mesh = &self.area.mesh;
        // Every face reports its discharge at the accepted stage, including the faces a local
        // grid cut: native evaluates them again after the local correction (BaldEagle p18
        // BaldEagleCr at 34.83 h).
        let discharge: Vec<f64> = if let Some(pool) = self.parallel_pool(terms.len()) {
            pool.install(|| {
                terms
                    .par_iter()
                    .with_min_len(DW_PAR_GRAIN)
                    .enumerate()
                    .map(|(face, term)| {
                        let [a, b] = mesh.faces[face].cells;
                        match *term {
                            FaceTerm::Closed => 0.0,
                            FaceTerm::Interior { conductance } => conductance * (stage[a] - stage[b]),
                            FaceTerm::Stage {
                                conductance,
                                elevation,
                            } => {
                                let (cell, sign) = mesh.boundary_cell(face).unwrap();
                                let flow = conductance * (stage[cell] - elevation);
                                flow * f64::from(sign)
                            }
                            FaceTerm::Flux { discharge } => discharge,
                        }
                    })
                    .collect()
            })
        } else {
            terms
                .iter()
                .enumerate()
                .map(|(face, term)| {
                    let [a, b] = mesh.faces[face].cells;
                    match *term {
                        FaceTerm::Closed => 0.0,
                        FaceTerm::Interior { conductance } => conductance * (stage[a] - stage[b]),
                        FaceTerm::Stage {
                            conductance,
                            elevation,
                        } => {
                            let (cell, sign) = mesh.boundary_cell(face).unwrap();
                            let flow = conductance * (stage[cell] - elevation);
                            flow * f64::from(sign)
                        }
                        FaceTerm::Flux { discharge } => discharge,
                    }
                })
                .collect()
        };
        let stage_len = stage.len();
        if let Some(pool) = self.parallel_pool(stage_len) {
            pool.install(|| {
                stage
                    .par_chunks_mut(DW_PAR_GRAIN)
                    .zip(mesh.cells[..stage_len].par_chunks(DW_PAR_GRAIN))
                    .for_each(|(z_ch, c_ch)| {
                        for (z, cell) in z_ch.iter_mut().zip(c_ch) {
                            *z = z.max(f64::from(cell.minimum_elevation));
                        }
                    });
            });
        } else {
            for (stage, cell) in stage.iter_mut().zip(&mesh.cells) {
                *stage = stage.max(f64::from(cell.minimum_elevation));
            }
        }
        Step {
            stage,
            discharge,
            iterations,
            maximum_volume_residual,
        }
    }
}

/// Ensure every connected component of positive-weight interior faces has at least one anchored
/// cell (`surface > 0` or a positive stage-BC weight) so the SPD system stays nonsingular when
/// `FAST_UNSTEADY_STRICT_VOLUME=1` uses zero sub-invert storage tangents (`slope = 0.0`).
///
/// Dry cells connected to any wet cell or stage boundary receive zero safeguard, preserving the
/// exact `T7` monotone Newton tangent. Only completely dry disconnected components receive a
/// positive diagonal safeguard (`surface_area`, or `1.0` if zero), yielding `dz = 0` when `rhs = 0`.
fn guard_disconnected_dry_components(
    mesh: &Mesh,
    matrix: &mut CsrMatrix,
    face_weights: &[f64],
    conductance_sum: &[f64],
    guard: &mut DryComponentGuard,
) {
    let n = mesh.physical_cell_count;
    let row_ptr = &matrix.pattern.row_ptr;
    let Some(start_cell) = (0..n)
        .find(|&i| conductance_sum[i] > 0.0 && matrix.values[row_ptr[i]] <= conductance_sum[i])
    else {
        return;
    };
    if guard.state.len() < n {
        guard.state.resize(n, 0);
    }
    // state: 0 = unvisited, 1 = in current BFS, 2 = resolved (anchored or already guarded).
    for seed in start_cell..n {
        if guard.state[seed] != 0
            || conductance_sum[seed] <= 0.0
            || matrix.values[row_ptr[seed]] > conductance_sum[seed]
        {
            continue;
        }
        guard.queue.clear();
        guard.component.clear();
        guard.state[seed] = 1;
        guard.touched.push(seed);
        guard.queue.push_back(seed);
        guard.component.push(seed);
        let mut anchored = false;
        'bfs: while let Some(cell) = guard.queue.pop_front() {
            for entry in mesh.cell_faces(cell) {
                if face_weights[entry.face] <= 0.0 {
                    continue;
                }
                let [a, b] = mesh.faces[entry.face].cells;
                let other = if a == cell { b } else { a };
                if other >= n {
                    continue;
                }
                if guard.state[other] == 2 || matrix.values[row_ptr[other]] > conductance_sum[other]
                {
                    anchored = true;
                    break 'bfs;
                }
                if guard.state[other] == 0 {
                    guard.state[other] = 1;
                    guard.touched.push(other);
                    guard.queue.push_back(other);
                    guard.component.push(other);
                }
            }
        }
        if !anchored {
            for &c in &guard.component {
                let area = f64::from(mesh.cells[c].surface_area);
                matrix.values[row_ptr[c]] += if area > 0.0 { area } else { 1.0 };
            }
        }
        for &c in &guard.component {
            guard.state[c] = 2;
        }
    }
    for c in guard.touched.drain(..) {
        guard.state[c] = 0;
    }
}

/// Atomic-free parallel symmetric pressure product fused with `rhs[i] -= pressure[i]`.
///
/// Reproduces the exact native 1-thread `pressure_product` summation order per row:
/// 1. Upper-triangle row product in groups of four plus reversed tail,
/// 2. Reflected strictly-lower triangle entries gathered in strictly increasing column order.
///
/// Guarantees 100% bitwise-identical outputs across 1, 2, 4, 8, ... threads!
fn pressure_product_parallel(
    pool: &ThreadPool,
    matrix: &CsrMatrix,
    lower: &LowerOffDiagIndex,
    diagonal: &[f64],
    stage: &[f64],
    out: &mut [f64],
    rhs: &mut [f64],
) {
    let pattern = &matrix.pattern;
    let values = &matrix.values;
    let l_row_ptr = &lower.row_ptr;
    let l_col_idx = &lower.col_idx;
    let l_val_slot = &lower.val_slot;
    pool.install(|| {
        out.par_chunks_mut(DW_PAR_GRAIN)
            .zip(rhs.par_chunks_mut(DW_PAR_GRAIN))
            .enumerate()
            .for_each(|(chunk_idx, (out_ch, rhs_ch))| {
                let base = chunk_idx * DW_PAR_GRAIN;
                for (off, (o_slot, r_slot)) in out_ch.iter_mut().zip(rhs_ch).enumerate() {
                    let row = base + off;
                    let start = pattern.row_ptr[row];
                    let end = pattern.row_ptr[row + 1];
                    let product = |index| {
                        let coefficient = if index == start {
                            diagonal[row]
                        } else {
                            values[index]
                        };
                        coefficient * stage[pattern.col_idx[index]]
                    };
                    let tail = start + (end - start) / 4 * 4;
                    let mut sum = 0.0;
                    for i in (start..tail).step_by(4) {
                        sum += (product(i) + product(i + 2)) + (product(i + 1) + product(i + 3));
                    }
                    for i in (tail..end).rev() {
                        sum += product(i);
                    }
                    let ls = l_row_ptr[row] as usize;
                    let le = l_row_ptr[row + 1] as usize;
                    for k in ls..le {
                        sum += values[l_val_slot[k] as usize] * stage[l_col_idx[k] as usize];
                    }
                    *o_slot = sum;
                    *r_slot -= sum;
                }
            });
    });
}

// Keep the native groups of four and the reversed tail. Scatter the reflected
// triangle only after completing all stored row products.
pub(crate) fn pressure_product(
    matrix: &CsrMatrix,
    diagonal: &[f64],
    stage: &[f64],
    out: &mut [f64],
) {
    let pattern = &matrix.pattern;
    for (row, value) in out.iter_mut().enumerate() {
        let start = pattern.row_ptr[row];
        let end = pattern.row_ptr[row + 1];
        let product = |index| {
            let coefficient = if index == start {
                diagonal[row]
            } else {
                matrix.values[index]
            };
            coefficient * stage[pattern.col_idx[index]]
        };
        let tail = start + (end - start) / 4 * 4;
        let mut sum = 0.0;
        for i in (start..tail).step_by(4) {
            sum += (product(i) + product(i + 2)) + (product(i + 1) + product(i + 3));
        }
        for i in (tail..end).rev() {
            sum += product(i);
        }
        *value = sum;
    }
    for (row, &z) in stage.iter().enumerate() {
        for index in pattern.row_ptr[row] + 1..pattern.row_ptr[row + 1] {
            out[pattern.col_idx[index]] += matrix.values[index] * z;
        }
    }
}
pub(crate) fn update_maximum(maximum: &mut (f64, i32), value: f64, cell: usize) {
    if maximum.1 < 0 || value > maximum.0 {
        *maximum = (value, cell as i32);
    }
}

pub(crate) fn iteration_record(
    solves: usize,
    outer: usize,
    residual: (f64, i32),
    correction: (f64, i32),
    converged: bool,
    percent_active: f32,
) -> AreaIteration {
    let total = solves.saturating_sub(1);
    AreaIteration {
        inner: total.saturating_sub(outer) as i32,
        outer: outer as i32,
        residual: (residual.0 as f32, residual.1),
        correction: (correction.0 as f32, correction.1),
        trimmed_correction: None,
        // Shared with SWE-ELM. DW's zero-correction status 7 is applied by
        // `dw_iteration_record`, so SWE keeps its qualified rule.
        status: if converged {
            i32::from(correction.1 >= 0)
        } else {
            -1
        },
        sampled_status: None,
        percent_active,
    }
}

/// DW iteration record. Native stops the outer loop on an exactly zero correction
/// and reports status 7 for it, whichever solve produced the accepted stage.
pub(crate) fn dw_iteration_record(
    solves: usize,
    outer: usize,
    residual: (f64, i32),
    correction: (f64, i32),
    converged: bool,
    percent_active: f32,
) -> AreaIteration {
    let mut record = iteration_record(
        solves,
        outer,
        residual,
        correction,
        converged,
        percent_active,
    );
    if converged && correction.1 >= 0 && correction.0 == 0.0 {
        record.status = 7;
    }
    record
}

fn valid_conductance(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

/// Default sparse SPD backend.
#[cfg(feature = "faer")]
pub fn faer_solver() -> Box<dyn LinearSolver> {
    Box::new(fast_unsteady_linalg::faer_spd::FaerSpdSolver::default())
}

/// Pure-Rust $O(N)$ double-pairwise aggregation AMG-FCG backend (`--solver amg`).
pub fn amg_solver() -> Box<dyn LinearSolver> {
    Box::new(fast_unsteady_linalg::amg::AmgSpdSolver::default())
}

/// Zero-dependency MIT CUDA multi-level AGMG-FCG backend (`--solver gpu-amg`).
#[cfg(feature = "gpu-cuda")]
pub fn gpu_amg_solver() -> Box<dyn LinearSolver> {
    Box::new(fast_unsteady_gpu_dw_cuda::GpuAmgSpdSolver::default())
}

/// The native-style one-core MKL backend with a fixed symbolic pattern.
#[cfg(feature = "mkl")]
pub fn mkl_solver() -> Box<dyn LinearSolver> {
    Box::new(fast_unsteady_linalg::pardiso::PardisoSolver::native_spd(
        false,
    ))
}

#[cfg(all(test, feature = "faer"))]
mod tests {
    use super::*;
    use crate::htab::{FaceMemo, HydraulicTables, Tables};
    use crate::mesh::{Cell, Face, Mesh, OrientedFace};

    /// Build a synthetic `nx x ny` rectangular 2D flow area with sloping terrain, an incised
    /// central channel, nonlinear subgrid cell-volume curves (narrow bottom + wide overbank),
    /// and ghost cells on the west (inflow) and east (outflow) boundaries.
    fn synthetic_flow_area(nx: usize, ny: usize, dx: f64) -> (FlowArea, Vec<usize>, Vec<usize>) {
        let phys = nx * ny;
        // Ghost cells: `ny` on the west boundary (indices phys..phys+ny), `ny` on east.
        let total_cells = phys + 2 * ny;
        let area_cell = (dx * dx) as f32;

        // Corner face-points on an `(nx + 1) x (ny + 1)` lattice.
        let mut face_points = Vec::with_capacity((nx + 1) * (ny + 1));
        for y in 0..=ny {
            for x in 0..=nx {
                face_points.push([x as f64 * dx, y as f64 * dx]);
            }
        }
        let pt = |x: usize, y: usize| y * (nx + 1) + x;

        let mut min_elev = vec![0.0f32; total_cells];
        for y in 0..ny {
            let cy = (y as f64 + 0.5) / ny as f64;
            for x in 0..nx {
                let cx = (x as f64 + 0.5) / nx as f64;
                // Gentle slope from west (104 ft) to east (100 ft) + incised central channel.
                let slope = 104.0 - 4.0 * cx;
                let bank = if (cy - 0.5).abs() < 0.15 { 0.0 } else { 3.0 };
                min_elev[y * nx + x] = (slope + bank) as f32;
            }
        }
        for y in 0..ny {
            min_elev[phys + y] = min_elev[y * nx];
            min_elev[phys + ny + y] = min_elev[y * nx + (nx - 1)];
        }

        let mut faces = Vec::new();
        let mut cell_face_lists: Vec<Vec<OrientedFace>> = vec![Vec::new(); total_cells];
        let mut push_face = |c0: usize, c1: usize, p0: usize, p1: usize, normal: [f32; 2]| {
            let idx = faces.len();
            let z = min_elev[c0].max(min_elev[c1]);
            faces.push(Face {
                cells: [c0, c1],
                points: [p0, p1],
                unit_normal: normal,
                length: dx as f32,
                minimum_elevation: z,
            });
            cell_face_lists[c0].push(OrientedFace {
                face: idx,
                orientation: 1,
            });
            cell_face_lists[c1].push(OrientedFace {
                face: idx,
                orientation: -1,
            });
            idx
        };

        // Interior x-faces and y-faces.
        for y in 0..ny {
            for x in 0..(nx - 1) {
                let a = y * nx + x;
                let b = a + 1;
                push_face(a, b, pt(x + 1, y), pt(x + 1, y + 1), [1.0, 0.0]);
            }
        }
        for y in 0..(ny - 1) {
            for x in 0..nx {
                let a = y * nx + x;
                let b = a + nx;
                push_face(a, b, pt(x, y + 1), pt(x + 1, y + 1), [0.0, 1.0]);
            }
        }
        // West and east external boundary faces.
        let mut west_faces = Vec::with_capacity(ny);
        let mut east_faces = Vec::with_capacity(ny);
        for y in 0..ny {
            let cell_w = y * nx;
            let ghost_w = phys + y;
            west_faces.push(push_face(
                cell_w,
                ghost_w,
                pt(0, y),
                pt(0, y + 1),
                [-1.0, 0.0],
            ));
            let cell_e = y * nx + (nx - 1);
            let ghost_e = phys + ny + y;
            east_faces.push(push_face(
                cell_e,
                ghost_e,
                pt(nx, y),
                pt(nx, y + 1),
                [1.0, 0.0],
            ));
        }

        let mut flat_cell_faces = Vec::new();
        let mut cells = Vec::with_capacity(total_cells);
        for (i, list) in cell_face_lists.into_iter().enumerate() {
            let start = flat_cell_faces.len();
            flat_cell_faces.extend(list);
            let end = flat_cell_faces.len();
            let center = if i < phys {
                let x = i % nx;
                let y = i / nx;
                [(x as f64 + 0.5) * dx, (y as f64 + 0.5) * dx]
            } else if i < phys + ny {
                let y = i - phys;
                [-0.5 * dx, (y as f64 + 0.5) * dx]
            } else {
                let y = i - (phys + ny);
                [(nx as f64 + 0.5) * dx, (y as f64 + 0.5) * dx]
            };
            cells.push(Cell {
                center,
                minimum_elevation: min_elev[i],
                surface_area: area_cell,
                faces: start..end,
            });
        }

        // Nonlinear piecewise-linear subgrid cell-volume curves (4 breakpoints: narrow trough -> full cell).
        let mut vol_ranges = Vec::with_capacity(total_cells);
        let mut vol_values = Vec::with_capacity(phys * 4);
        for (i, &z0) in min_elev.iter().enumerate() {
            let start = vol_values.len();
            if i < phys {
                let a = area_cell;
                vol_values.push([z0, 0.0]);
                vol_values.push([z0 + 0.5, 0.15 * a * 0.5]);
                vol_values.push([z0 + 2.0, 0.15 * a * 0.5 + 0.55 * a * 1.5]);
                vol_values.push([z0 + 10.0, 0.15 * a * 0.5 + 0.55 * a * 1.5 + a * 8.0]);
            }
            vol_ranges.push(start..vol_values.len());
        }

        let face_count = faces.len();
        let mesh = Mesh::with_edge_vectors(cells, faces, face_points, phys, flat_cell_faces);
        let tables = HydraulicTables {
            cell_volume: Tables {
                ranges: vol_ranges,
                values: vol_values,
            },
            face_area: Tables {
                ranges: vec![0..0; face_count],
                values: Vec::new(),
            },
            face_memo: FaceMemo::new(face_count),
        };
        (
            FlowArea {
                name: "Synthetic2D".into(),
                mesh,
                tables,
            },
            west_faces,
            east_faces,
        )
    }

    #[test]
    fn dw_amg_matches_faer_across_wetting_drying_and_partial_grids() {
        // 30x30 = 900 physical cells (> 256 coarsest cutoff => exercises multi-level AMG-FCG),
        // wetting front across initially dry upland + incised channel + stage/flux BCs +
        // ActiveDomain + PartialGrid (< 30% active subgrid).
        let (nx, ny) = (30, 30);
        let dx = 50.0;
        let (area, west_faces, east_faces) = synthetic_flow_area(nx, ny, dx);
        let n = area.mesh.physical_cell_count;
        let face_count = area.mesh.faces.len();

        let mut dw_faer = DiffusionWave::new(&area, faer_solver()).unwrap();
        let mut dw_amg = DiffusionWave::new(&area, amg_solver()).unwrap();
        // Register west channel inlet boundary cells so the 5-hop ActiveDomain stays < 30%.
        let boundary_cells: Vec<usize> = (13..17).map(|y| y * nx).collect();
        dw_faer.set_active_boundary_cells(boundary_cells.clone());
        dw_amg.set_active_boundary_cells(boundary_cells);

        // Start completely dry except a shallow pond at the west channel inlet.
        let mut stage_faer: Vec<f64> = (0..n)
            .map(|i| f64::from(area.mesh.cells[i].minimum_elevation))
            .collect();
        for y in 13..17 {
            let c = y * nx;
            stage_faer[c] += 2.5;
        }
        let mut stage_amg = stage_faer.clone();

        let controls = StepControls {
            seconds: 15.0,
            theta: 1.0,
            stage_tolerance: 0.005,
            volume_tolerance: 0.005,
            max_iterations: 20,
        };
        let mut max_wse_diff = 0.0f64;
        let mut saw_partial = false;
        let mut saw_full = false;

        for step_idx in 0..12 {
            let build_terms = |stage: &[f64]| {
                let mut terms = vec![FaceTerm::Closed; face_count];
                let mut weights = vec![0.0; face_count];
                let mut outer_stage_weights = vec![0.0; face_count];
                let mut pressure = vec![
                    FacePressure {
                        factor: 0.0,
                        inverse_distance: 1.0 / dx,
                    };
                    face_count
                ];
                for (fi, face) in area.mesh.faces.iter().enumerate() {
                    let [a, b] = face.cells;
                    if a < n && b < n {
                        let depth_a = (stage[a] - f64::from(face.minimum_elevation)).max(0.0);
                        let depth_b = (stage[b] - f64::from(face.minimum_elevation)).max(0.0);
                        let h = 0.5 * (depth_a + depth_b);
                        if h > 1e-4 {
                            let k = 80.0 * h.powf(5.0 / 3.0) + 1e-3;
                            terms[fi] = FaceTerm::Interior { conductance: k };
                            weights[fi] = controls.theta * controls.seconds * k;
                            pressure[fi].factor = k * dx;
                        }
                    }
                }
                let inflow_q = 400.0 + 150.0 * (step_idx as f64);
                for &fi in &west_faces[13..17] {
                    terms[fi] = FaceTerm::Flux {
                        discharge: -inflow_q,
                    };
                }
                for &fi in &east_faces[13..17] {
                    let cell = area.mesh.faces[fi].cells[0];
                    let elev = f64::from(area.mesh.cells[cell].minimum_elevation) + 0.5;
                    let k = 250.0;
                    terms[fi] = FaceTerm::Stage {
                        conductance: k,
                        elevation: elev,
                    };
                    weights[fi] = controls.theta * controls.seconds * k;
                    outer_stage_weights[fi] = weights[fi];
                }
                (terms, weights, outer_stage_weights, pressure)
            };

            let mut sources = vec![0.0; n];
            // Later steps add a remote rainfall patch to force full-mesh multi-level AMG solves
            // as well as partial-grid outer corrections!
            if step_idx >= 5 {
                for y in 2..6 {
                    for x in 22..26 {
                        sources[y * nx + x] = 80.0;
                    }
                }
            }

            let (terms_f, w_f, ow_f, p_f) = build_terms(&stage_faer);
            let prep_f = PreparedFaces {
                weights: &w_f,
                outer_stage_weights: &ow_f,
                pressure: &p_f,
            };
            let res_f = dw_faer
                .step_weighted(&stage_faer, &terms_f, &sources, controls, Some(prep_f))
                .unwrap();

            let (terms_a, w_a, ow_a, p_a) = build_terms(&stage_amg);
            let prep_a = PreparedFaces {
                weights: &w_a,
                outer_stage_weights: &ow_a,
                pressure: &p_a,
            };
            let res_a = dw_amg
                .step_weighted(&stage_amg, &terms_a, &sources, controls, Some(prep_a))
                .unwrap();

            if dw_amg.diagnostics().percent_active < 99.9 {
                saw_partial = true;
            } else {
                saw_full = true;
            }
            for (&zf, &za) in res_f.stage.iter().zip(&res_a.stage) {
                max_wse_diff = max_wse_diff.max((zf - za).abs());
            }
            stage_faer = res_f.stage;
            stage_amg = res_a.stage;
        }

        let wet_cells = stage_amg
            .iter()
            .enumerate()
            .filter(|&(i, &z)| z > f64::from(area.mesh.cells[i].minimum_elevation) + 1e-4)
            .count();
        assert!(
            wet_cells > 30,
            "expected wetting front expansion, got {wet_cells} wet cells"
        );
        assert!(saw_partial, "expected partial/active subgrid solve to be exercised");
        assert!(saw_full, "expected full-mesh multi-level AMG solve to be exercised");
        eprintln!(
            "2D DW AMG vs faer (30x30, 12 steps, {wet_cells} wet cells): max |WSE_amg - WSE_faer| = {max_wse_diff:.3e} ft"
        );
        assert!(
            max_wse_diff < 1e-5,
            "2D DW WSE parity diff {max_wse_diff:.3e} ft >= 1e-5 ft (L2 gate 0.01 ft)"
        );
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn dw_gpu_amg_matches_faer_end_to_end() {
        let (nx, ny) = (30, 30);
        let dx = 50.0;
        let (area, west_faces, east_faces) = synthetic_flow_area(nx, ny, dx);
        let n = area.mesh.physical_cell_count;
        let face_count = area.mesh.faces.len();

        let gpu_live = fast_unsteady_gpu_dw_cuda::probe_device().is_ok();
        let gpu_solver: Box<dyn LinearSolver> = if gpu_live {
            // Force live GPU execution even on the 900-cell test grid when a CUDA plugin is present.
            Box::new(fast_unsteady_gpu_dw_cuda::GpuAmgSpdSolver::with_options(
                fast_unsteady_gpu_dw_cuda::GpuAmgOptions {
                    min_n: 0,
                    tol: 1e-9,
                    ..fast_unsteady_gpu_dw_cuda::GpuAmgOptions::default()
                },
            ))
        } else {
            // On CPU-only hosts, exercises GpuAmgSpdSolver's automatic small-grid CPU delegation.
            gpu_amg_solver()
        };

        let mut dw_faer = DiffusionWave::new(&area, faer_solver()).unwrap();
        let mut dw_gpu = DiffusionWave::new(&area, gpu_solver).unwrap();
        let boundary_cells: Vec<usize> = (13..17).map(|y| y * nx).collect();
        dw_faer.set_active_boundary_cells(boundary_cells.clone());
        dw_gpu.set_active_boundary_cells(boundary_cells);

        let mut stage_faer: Vec<f64> = (0..n)
            .map(|i| f64::from(area.mesh.cells[i].minimum_elevation))
            .collect();
        for y in 13..17 {
            stage_faer[y * nx] += 2.5;
        }
        let mut stage_gpu = stage_faer.clone();

        let controls = StepControls {
            seconds: 15.0,
            theta: 1.0,
            stage_tolerance: 0.005,
            volume_tolerance: 0.005,
            max_iterations: 20,
        };
        let mut max_wse_diff = 0.0f64;

        for step_idx in 0..8 {
            let build_terms = |stage: &[f64]| {
                let mut terms = vec![FaceTerm::Closed; face_count];
                let mut weights = vec![0.0; face_count];
                let mut outer_stage_weights = vec![0.0; face_count];
                let mut pressure = vec![
                    FacePressure {
                        factor: 0.0,
                        inverse_distance: 1.0 / dx,
                    };
                    face_count
                ];
                for (fi, face) in area.mesh.faces.iter().enumerate() {
                    let [a, b] = face.cells;
                    if a < n && b < n {
                        let depth_a = (stage[a] - f64::from(face.minimum_elevation)).max(0.0);
                        let depth_b = (stage[b] - f64::from(face.minimum_elevation)).max(0.0);
                        let h = 0.5 * (depth_a + depth_b);
                        if h > 1e-4 {
                            let k = 80.0 * h.powf(5.0 / 3.0) + 1e-3;
                            terms[fi] = FaceTerm::Interior { conductance: k };
                            weights[fi] = controls.theta * controls.seconds * k;
                            pressure[fi].factor = k * dx;
                        }
                    }
                }
                let inflow_q = 400.0 + 150.0 * (step_idx as f64);
                for &fi in &west_faces[13..17] {
                    terms[fi] = FaceTerm::Flux {
                        discharge: -inflow_q,
                    };
                }
                for &fi in &east_faces[13..17] {
                    let cell = area.mesh.faces[fi].cells[0];
                    let elev = f64::from(area.mesh.cells[cell].minimum_elevation) + 0.5;
                    let k = 250.0;
                    terms[fi] = FaceTerm::Stage {
                        conductance: k,
                        elevation: elev,
                    };
                    weights[fi] = controls.theta * controls.seconds * k;
                    outer_stage_weights[fi] = weights[fi];
                }
                (terms, weights, outer_stage_weights, pressure)
            };

            let mut sources = vec![0.0; n];
            if step_idx >= 4 {
                for y in 2..6 {
                    for x in 22..26 {
                        sources[y * nx + x] = 80.0;
                    }
                }
            }

            let (terms_f, w_f, ow_f, p_f) = build_terms(&stage_faer);
            let res_f = dw_faer
                .step_weighted(
                    &stage_faer,
                    &terms_f,
                    &sources,
                    controls,
                    Some(PreparedFaces {
                        weights: &w_f,
                        outer_stage_weights: &ow_f,
                        pressure: &p_f,
                    }),
                )
                .unwrap();

            let (terms_g, w_g, ow_g, p_g) = build_terms(&stage_gpu);
            let res_g = dw_gpu
                .step_weighted(
                    &stage_gpu,
                    &terms_g,
                    &sources,
                    controls,
                    Some(PreparedFaces {
                        weights: &w_g,
                        outer_stage_weights: &ow_g,
                        pressure: &p_g,
                    }),
                )
                .unwrap();

            for (&zf, &zg) in res_f.stage.iter().zip(&res_g.stage) {
                max_wse_diff = max_wse_diff.max((zf - zg).abs());
            }
            stage_faer = res_f.stage;
            stage_gpu = res_g.stage;
        }

        eprintln!(
            "2D DW gpu-amg (live_gpu={gpu_live}) vs faer: max |WSE_gpu - WSE_faer| = {max_wse_diff:.3e} ft"
        );
        assert!(
            max_wse_diff < 1e-5,
            "2D DW GPU-AMG WSE parity diff {max_wse_diff:.3e} ft >= 1e-5 ft"
        );
    }

    #[test]
    fn dw_parallel_threads_determinism_and_parity() {
        // 65x65 = 4225 physical cells (> DW_PAR_THRESHOLD = 4096) so parallel DW paths run natively
        // without relying on force_parallel.
        let (nx, ny) = (65, 65);
        let dx = 50.0;
        let (area, west_faces, east_faces) = synthetic_flow_area(nx, ny, dx);
        let n = area.mesh.physical_cell_count;
        let face_count = area.mesh.faces.len();

        let make_initial_stage = || -> Vec<f64> {
            (0..n)
                .map(|i| {
                    let x = i % nx;
                    let y = i / nx;
                    let base = f64::from(area.mesh.cells[i].minimum_elevation);
                    if x < 45 {
                        base + 1.8 + 0.3 * ((x as f64) * 0.11).sin() + 0.2 * ((y as f64) * 0.09).cos()
                    } else {
                        base
                    }
                })
                .collect()
        };

        let run_case = |workers: Option<Arc<ThreadPool>>, theta: f64| -> (Vec<f64>, Vec<f64>) {
            let mut dw = DiffusionWave::new(&area, faer_solver()).unwrap();
            dw.set_workers(workers);
            let mut stage = make_initial_stage();
            let controls = StepControls {
                seconds: 20.0,
                theta,
                stage_tolerance: 0.002,
                volume_tolerance: 0.002,
                max_iterations: 20,
            };
            let mut last_discharge = Vec::new();
            for step_idx in 0..4 {
                let mut terms = vec![FaceTerm::Closed; face_count];
                let mut weights = vec![0.0; face_count];
                let mut outer_stage_weights = vec![0.0; face_count];
                let mut pressure = vec![
                    FacePressure {
                        factor: 0.0,
                        inverse_distance: 1.0 / dx,
                    };
                    face_count
                ];
                for (fi, face) in area.mesh.faces.iter().enumerate() {
                    let [a, b] = face.cells;
                    if a < n && b < n {
                        let da = (stage[a] - f64::from(face.minimum_elevation)).max(0.0);
                        let db = (stage[b] - f64::from(face.minimum_elevation)).max(0.0);
                        let h = 0.5 * (da + db);
                        if h > 1e-4 {
                            let k = 75.0 * h.powf(5.0 / 3.0) + 1e-3;
                            terms[fi] = FaceTerm::Interior { conductance: k };
                            weights[fi] = controls.theta * controls.seconds * k;
                            pressure[fi].factor = k * dx;
                        }
                    }
                }
                for &fi in &west_faces[20..45] {
                    terms[fi] = FaceTerm::Flux {
                        discharge: -(350.0 + 100.0 * step_idx as f64),
                    };
                }
                for &fi in &east_faces[20..45] {
                    let cell = area.mesh.faces[fi].cells[0];
                    let elev = f64::from(area.mesh.cells[cell].minimum_elevation) + 0.6;
                    let k = 220.0;
                    terms[fi] = FaceTerm::Stage {
                        conductance: k,
                        elevation: elev,
                    };
                    weights[fi] = controls.theta * controls.seconds * k;
                    outer_stage_weights[fi] = weights[fi];
                }
                let mut sources = vec![0.0; n];
                sources[10 * nx + 15] = 45.0;
                let res = dw
                    .step_weighted(
                        &stage,
                        &terms,
                        &sources,
                        controls,
                        Some(PreparedFaces {
                            weights: &weights,
                            outer_stage_weights: &outer_stage_weights,
                            pressure: &pressure,
                        }),
                    )
                    .unwrap();
                stage = res.stage;
                last_discharge = res.discharge;
            }
            (stage, last_discharge)
        };

        let pool1 = crate::model::worker_pool(1).unwrap();
        assert!(pool1.is_none());
        let pool4 = crate::model::worker_pool(4).unwrap();
        let pool8 = crate::model::worker_pool(8).unwrap();

        for &theta in &[1.0_f64, 0.6_f64] {
            let (s_none, q_none) = run_case(None, theta);
            let (s_1t, q_1t) = run_case(pool1.clone(), theta);
            let (s_4t, q_4t) = run_case(pool4.clone(), theta);
            let (s_8t, q_8t) = run_case(pool8.clone(), theta);

            // 1. threads = 1 is exact bitwise identical to workers = None.
            assert_eq!(
                s_1t.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                s_none.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "theta={theta}: threads=1 must be bitwise identical to workers=None"
            );
            assert_eq!(
                q_1t.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                q_none.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "theta={theta}: threads=1 discharge must be bitwise identical to workers=None"
            );

            // 2. threads = 4 and threads = 8 are exact bitwise identical to each other.
            assert_eq!(
                s_4t.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                s_8t.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "theta={theta}: threads=4 and threads=8 stage must be bitwise identical"
            );
            assert_eq!(
                q_4t.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                q_8t.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "theta={theta}: threads=4 and threads=8 discharge must be bitwise identical"
            );

            // 3. threads = 8 agrees with threads = 1 to < 1e-13 ft.
            let max_diff = s_8t
                .iter()
                .zip(&s_1t)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(
                max_diff < 1e-13,
                "theta={theta}: max|stage_8t - stage_1t| = {max_diff:.3e} ft >= 1e-13 ft"
            );
        }

        // 4. Verify FaceForcing parallel update (Loop 1 + Loop 3) is 100% bitwise identical
        //    across workers = None, threads = 4, and threads = 8.
        let area_forcing = {
            let phys = nx * ny;
            let total_cells = phys + 2 * ny + 2 * nx;
            let area_cell = (dx * dx) as f32;
            let face_len = dx as f32;
            let mut face_points = Vec::with_capacity((nx + 1) * (ny + 1));
            for y in 0..=ny {
                for x in 0..=nx {
                    face_points.push([x as f64 * dx, y as f64 * dx]);
                }
            }
            let pt = |x: usize, y: usize| y * (nx + 1) + x;
            let mut min_elev = vec![0.0f32; total_cells];
            for y in 0..ny {
                let cy = (y as f64 + 0.5) / ny as f64;
                for x in 0..nx {
                    let cx = (x as f64 + 0.5) / nx as f64;
                    let slope = 104.0 - 4.0 * cx;
                    let bank = if (cy - 0.5).abs() < 0.15 { 0.0 } else { 3.0 };
                    min_elev[y * nx + x] = (slope + bank) as f32;
                }
            }
            let ghost_w = |y: usize| phys + y;
            let ghost_e = |y: usize| phys + ny + y;
            let ghost_s = |x: usize| phys + 2 * ny + x;
            let ghost_n = |x: usize| phys + 2 * ny + nx + x;
            for y in 0..ny {
                min_elev[ghost_w(y)] = min_elev[y * nx];
                min_elev[ghost_e(y)] = min_elev[y * nx + (nx - 1)];
            }
            for x in 0..nx {
                min_elev[ghost_s(x)] = min_elev[x];
                min_elev[ghost_n(x)] = min_elev[(ny - 1) * nx + x];
            }
            let mut faces = Vec::new();
            let mut cell_face_lists: Vec<Vec<OrientedFace>> = vec![Vec::new(); total_cells];
            let mut push_f = |c0: usize, c1: usize, p0: usize, p1: usize, normal: [f32; 2]| {
                let idx = faces.len();
                let z = min_elev[c0].max(min_elev[c1]);
                faces.push(Face {
                    cells: [c0, c1],
                    points: [p0, p1],
                    unit_normal: normal,
                    length: face_len,
                    minimum_elevation: z,
                });
                cell_face_lists[c0].push(OrientedFace { face: idx, orientation: 1 });
                cell_face_lists[c1].push(OrientedFace { face: idx, orientation: -1 });
                idx
            };
            // Store per-cell CCW faces [south, east, north, west] by creating all h/v faces first.
            let mut h_face = vec![0usize; (ny + 1) * nx];
            let mut v_face = vec![0usize; ny * (nx + 1)];
            for y in 0..=ny {
                for x in 0..nx {
                    let idx = if y == 0 {
                        push_f(x, ghost_s(x), pt(x, 0), pt(x + 1, 0), [0.0, -1.0])
                    } else if y == ny {
                        push_f((ny - 1) * nx + x, ghost_n(x), pt(x + 1, ny), pt(x, ny), [0.0, 1.0])
                    } else {
                        push_f((y - 1) * nx + x, y * nx + x, pt(x + 1, y), pt(x, y), [0.0, 1.0])
                    };
                    h_face[y * nx + x] = idx;
                }
            }
            for y in 0..ny {
                for x in 0..=nx {
                    let idx = if x == 0 {
                        push_f(y * nx, ghost_w(y), pt(0, y + 1), pt(0, y), [-1.0, 0.0])
                    } else if x == nx {
                        push_f(y * nx + (nx - 1), ghost_e(y), pt(nx, y), pt(nx, y + 1), [1.0, 0.0])
                    } else {
                        push_f(y * nx + (x - 1), y * nx + x, pt(x, y), pt(x, y + 1), [1.0, 0.0])
                    };
                    v_face[y * (nx + 1) + x] = idx;
                }
            }
            // Order each physical cell's ring strictly CCW: [south, east, north, west].
            for y in 0..ny {
                for x in 0..nx {
                    let c = y * nx + x;
                    let s_f = h_face[y * nx + x];
                    let e_f = v_face[y * (nx + 1) + (x + 1)];
                    let n_f = h_face[(y + 1) * nx + x];
                    let w_f = v_face[y * (nx + 1) + x];
                    cell_face_lists[c] = vec![
                        OrientedFace { face: s_f, orientation: if y == 0 { 1 } else { -1 } },
                        OrientedFace { face: e_f, orientation: 1 },
                        OrientedFace { face: n_f, orientation: 1 },
                        OrientedFace { face: w_f, orientation: if x == 0 { 1 } else { -1 } },
                    ];
                }
            }
            let mut flat_cell_faces = Vec::new();
            let mut cells = Vec::with_capacity(total_cells);
            for (i, list) in cell_face_lists.into_iter().enumerate() {
                let start = flat_cell_faces.len();
                flat_cell_faces.extend(list);
                let end = flat_cell_faces.len();
                let center = if i < phys {
                    [((i % nx) as f64 + 0.5) * dx, ((i / nx) as f64 + 0.5) * dx]
                } else {
                    [0.0, 0.0]
                };
                cells.push(Cell::new(center, min_elev[i], area_cell, start..end));
            }
            let mut fa_ranges = Vec::with_capacity(faces.len());
            let mut fa_values = Vec::with_capacity(faces.len() * 4);
            for f in &faces {
                let start = fa_values.len();
                let z0 = f.minimum_elevation;
                fa_values.push([z0, 0.0, 0.0, 0.035]);
                fa_values.push([z0 + 1.0, face_len * 0.7, face_len + 2.0, 0.035]);
                fa_values.push([z0 + 4.0, face_len * 3.7, face_len + 8.0, 0.04]);
                fa_values.push([z0 + 12.0, face_len * 11.7, face_len + 24.0, 0.045]);
                fa_ranges.push(start..fa_values.len());
            }
            let mesh = Mesh::with_edge_vectors(cells, faces, face_points, phys, flat_cell_faces);
            let tables = HydraulicTables::from_parts(
                Tables::from_parts(vec![0..0; total_cells], Vec::new()),
                Tables::from_parts(fa_ranges, fa_values),
            );
            FlowArea { name: "ForcingTest".into(), mesh, tables }
        };
        let stage0 = make_initial_stage();
        let eval_forcing = |workers: Option<Arc<ThreadPool>>| -> Vec<u64> {
            let mut f = crate::forcing::FaceForcing::new(&area_forcing, &[]).unwrap();
            f.set_workers(workers);
            let terms = f.update(&stage0, 0.0, 1.0).unwrap();
            terms
                .iter()
                .map(|t| match *t {
                    FaceTerm::Closed => 0u64,
                    FaceTerm::Interior { conductance } => conductance.to_bits(),
                    FaceTerm::Stage { conductance, .. } => conductance.to_bits(),
                    FaceTerm::Flux { discharge } => discharge.to_bits(),
                })
                .collect()
        };
        let f_none = eval_forcing(None);
        let f_4t = eval_forcing(pool4);
        let f_8t = eval_forcing(pool8);
        assert_eq!(f_4t, f_none, "FaceForcing 4t must be bitwise identical to 1t");
        assert_eq!(f_8t, f_none, "FaceForcing 8t must be bitwise identical to 1t");
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn dw_vram_session_matches_cpu_702_dw_when_plugin_available() {
        let (nx, ny) = (16, 16);
        let dx = 50.0;
        let phys = nx * ny;
        let total_cells = phys + 2 * ny + 2 * nx;
        let area_cell = (dx * dx) as f32;
        let flen = dx as f32;

        let mut face_points = Vec::with_capacity((nx + 1) * (ny + 1));
        for y in 0..=ny {
            for x in 0..=nx {
                face_points.push([x as f64 * dx, y as f64 * dx]);
            }
        }
        let pt = |x: usize, y: usize| y * (nx + 1) + x;
        let mut min_elev = vec![0.0f32; total_cells];
        for y in 0..ny {
            let cy = (y as f64 + 0.5) / ny as f64;
            for x in 0..nx {
                let cx = (x as f64 + 0.5) / nx as f64;
                let bank = if (cy - 0.5).abs() < 0.2 { 0.0 } else { 3.0 };
                min_elev[y * nx + x] = (104.0 - 4.0 * cx + bank) as f32;
            }
        }
        let ghost_w = |y: usize| phys + y;
        let ghost_e = |y: usize| phys + ny + y;
        let ghost_s = |x: usize| phys + 2 * ny + x;
        let ghost_n = |x: usize| phys + 2 * ny + nx + x;
        for y in 0..ny {
            min_elev[ghost_w(y)] = min_elev[y * nx];
            min_elev[ghost_e(y)] = min_elev[y * nx + (nx - 1)];
        }
        for x in 0..nx {
            min_elev[ghost_s(x)] = min_elev[x];
            min_elev[ghost_n(x)] = min_elev[(ny - 1) * nx + x];
        }
        let mut faces = Vec::new();
        let mut cell_face_lists: Vec<Vec<OrientedFace>> = vec![Vec::new(); total_cells];
        let mut push_f = |c0: usize, c1: usize, p0: usize, p1: usize, normal: [f32; 2]| {
            let idx = faces.len();
            let z = min_elev[c0].max(min_elev[c1]);
            faces.push(Face {
                cells: [c0, c1],
                points: [p0, p1],
                unit_normal: normal,
                length: flen,
                minimum_elevation: z,
            });
            cell_face_lists[c0].push(OrientedFace { face: idx, orientation: 1 });
            cell_face_lists[c1].push(OrientedFace { face: idx, orientation: -1 });
            idx
        };
        let mut h_face = vec![0usize; (ny + 1) * nx];
        let mut v_face = vec![0usize; ny * (nx + 1)];
        for y in 0..=ny {
            for x in 0..nx {
                h_face[y * nx + x] = if y == 0 {
                    push_f(x, ghost_s(x), pt(x, 0), pt(x + 1, 0), [0.0, -1.0])
                } else if y == ny {
                    push_f((ny - 1) * nx + x, ghost_n(x), pt(x + 1, ny), pt(x, ny), [0.0, 1.0])
                } else {
                    push_f((y - 1) * nx + x, y * nx + x, pt(x + 1, y), pt(x, y), [0.0, 1.0])
                };
            }
        }
        for y in 0..ny {
            for x in 0..=nx {
                v_face[y * (nx + 1) + x] = if x == 0 {
                    push_f(y * nx, ghost_w(y), pt(0, y + 1), pt(0, y), [-1.0, 0.0])
                } else if x == nx {
                    push_f(y * nx + (nx - 1), ghost_e(y), pt(nx, y), pt(nx, y + 1), [1.0, 0.0])
                } else {
                    push_f(y * nx + (x - 1), y * nx + x, pt(x, y), pt(x, y + 1), [1.0, 0.0])
                };
            }
        }
        for y in 0..ny {
            for x in 0..nx {
                let c = y * nx + x;
                cell_face_lists[c] = vec![
                    OrientedFace { face: h_face[y * nx + x], orientation: if y == 0 { 1 } else { -1 } },
                    OrientedFace { face: v_face[y * (nx + 1) + (x + 1)], orientation: 1 },
                    OrientedFace { face: h_face[(y + 1) * nx + x], orientation: 1 },
                    OrientedFace { face: v_face[y * (nx + 1) + x], orientation: if x == 0 { 1 } else { -1 } },
                ];
            }
        }
        let mut flat_cell_faces = Vec::new();
        let mut cells = Vec::with_capacity(total_cells);
        for (i, list) in cell_face_lists.into_iter().enumerate() {
            let start = flat_cell_faces.len();
            flat_cell_faces.extend(list);
            let end = flat_cell_faces.len();
            let center = if i < phys {
                [((i % nx) as f64 + 0.5) * dx, ((i / nx) as f64 + 0.5) * dx]
            } else {
                [0.0, 0.0]
            };
            cells.push(Cell::new(center, min_elev[i], area_cell, start..end));
        }

        let mut vol_ranges = Vec::with_capacity(total_cells);
        let mut vol_values = Vec::with_capacity(phys * 4);
        for (i, &z0) in min_elev.iter().enumerate() {
            let start = vol_values.len();
            if i < phys {
                vol_values.push([z0, 0.0]);
                vol_values.push([z0 + 0.5, 0.15 * area_cell * 0.5]);
                vol_values.push([z0 + 2.0, 0.15 * area_cell * 0.5 + 0.55 * area_cell * 1.5]);
                vol_values.push([z0 + 10.0, 0.15 * area_cell * 0.5 + 0.55 * area_cell * 1.5 + area_cell * 8.0]);
            }
            vol_ranges.push(start..vol_values.len());
        }
        let nf = faces.len();
        let mut fa_ranges = Vec::with_capacity(nf);
        let mut fa_values = Vec::with_capacity(nf * 4);
        for f in &faces {
            let start = fa_values.len();
            let z0 = f.minimum_elevation;
            fa_values.push([z0, 0.0, 0.0, 0.035]);
            fa_values.push([z0 + 1.0, flen * 0.7, flen + 2.0, 0.035]);
            fa_values.push([z0 + 4.0, flen * 3.7, flen + 8.0, 0.04]);
            fa_values.push([z0 + 12.0, flen * 11.7, flen + 24.0, 0.045]);
            fa_ranges.push(start..fa_values.len());
        }
        let mesh = Mesh::with_edge_vectors(cells, faces, face_points, phys, flat_cell_faces);
        let tables = HydraulicTables::from_parts(
            Tables::from_parts(vol_ranges, vol_values),
            Tables::from_parts(fa_ranges, fa_values),
        );
        let area = FlowArea {
            name: "VramDwTest".into(),
            mesh,
            tables,
        };

        let mut stage_cpu: Vec<f64> = (0..phys)
            .map(|i| f64::from(area.mesh.cells[i].minimum_elevation))
            .collect();
        for y in 6..10 {
            stage_cpu[y * nx] += 2.5;
        }

        let opts = fast_unsteady_gpu_dw_cuda::GpuAmgOptions {
            min_n: 0,
            tol: 1e-11,
            ..fast_unsteady_gpu_dw_cuda::GpuAmgOptions::default()
        };
        let mut session = match crate::model::vram_dw::build_vram_session(&area, &stage_cpu, opts) {
            Ok(s) => s,
            Err(msg) => {
                assert!(
                    msg.contains("fast_unsteady_gpu_agmg")
                        || msg.contains("CUDA")
                        || msg.contains("fu_gpu_dw"),
                    "unexpected VRAM DW init error on CPU-only host: {msg}"
                );
                return;
            }
        };

        let mut forcing = crate::forcing::FaceForcing::new(&area, &[]).unwrap();
        let mut dw_cpu = DiffusionWave::new(&area, faer_solver()).unwrap();
        let controls = StepControls {
            seconds: 15.0,
            theta: 1.0,
            stage_tolerance: 0.005,
            volume_tolerance: 0.005,
            max_iterations: 20,
        };
        let zero_sources = vec![0.0; phys];
        let mut stage_gpu = vec![0.0; phys];
        let mut q_gpu = vec![0.0; nf];
        let mut max_wse_diff = 0.0f64;

        for _step in 0..6 {
            forcing
                .update_with_ramp(&stage_cpu, 0.0, 1.0, None, controls.theta * controls.seconds)
                .unwrap();
            let (terms, prep) = forcing.prepared_terms();
            let res_cpu = dw_cpu
                .step_weighted(&stage_cpu, terms, &zero_sources, controls, Some(prep))
                .unwrap();
            stage_cpu = res_cpu.stage;

            let vram_in = fast_unsteady_gpu_dw_cuda::DwVramStepInput {
                dt: controls.seconds,
                theta: controls.theta,
                stage_tolerance: controls.stage_tolerance,
                volume_tolerance: controls.volume_tolerance,
                max_iterations: controls.max_iterations,
                stage_faces: &[],
                flux_faces: &[],
                normal_depth_faces: &[],
                source_rates: None,
            };
            session.step(&vram_in).unwrap();
            session
                .read_state(Some(&mut stage_gpu), Some(&mut q_gpu))
                .unwrap();

            for (&zc, &zg) in stage_cpu.iter().zip(&stage_gpu) {
                max_wse_diff = max_wse_diff.max((zc - zg).abs());
            }
        }
        assert!(
            max_wse_diff < 1e-5,
            "Rust->CUDA VRAM DW WSE diff {max_wse_diff:.3e} ft >= 1e-5 ft"
        );
    }
}
