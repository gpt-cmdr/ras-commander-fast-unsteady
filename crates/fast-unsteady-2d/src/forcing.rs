//! Face properties and external boundary terms for the DW volume solve.

mod blocks;

use crate::boundary::{BoundaryKind, BoundaryLine, Hydrograph};
use crate::cell_beds::CellBeds;
use crate::dw::{FacePressure, FaceTerm, PreparedFaces, Step};
use crate::dw_gradient::FaceGradients;
use crate::geometry::FlowArea;
use crate::htab::{FaceHydraulics, face_section, face_section_hinted};
use crate::par::{run_length, run_parts};
use crate::start_row::FlowRow;

/// How the boundary faces were initialized before any time step or stage-line flood.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum InitialFaces {
    State,
    Pool(f32),
    Dry,
}

impl InitialFaces {
    /// An initial pool also floors the mesh ghost stage, even when a stage
    /// hydrograph starts lower (Chippewa_2D p02, 6.6 and 7.0.2).
    pub(crate) fn ghost(self, stage: f32, unstepped: bool) -> f32 {
        match self {
            Self::Pool(level) if unstepped => stage.max(level),
            _ => stage,
        }
    }
}

use crate::structure_velocity::connection_velocity;
use blocks::FaceBlocks;
use rayon::ThreadPool;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

// Convert each roughness table knot from SI to the engine's English hydraulic units.
pub(crate) const MANNING_ENGLISH_SCALE: f64 = 0.6729843849755062; // 0.3048^(1/3)
const GRADIENT_ROOT_FLOOR: f64 = 1e-6;
const MINIMUM_FACE_RADIUS_FT: f64 = 1e-6;
/// The least flow area behind the velocity of a face that withdraws water, ft². HEC-RAS 7.0.2
/// takes the rain of a step out of a cell that was dry at its start and reports the flow over
/// this area (0.5787 cfs as 5.787e19 ft/s on derived Chippewa_2D p02), so the Courant clock halves
/// its step.
const MINIMUM_WITHDRAWAL_AREA: f64 = 1e-20;
const MINIMUM_NORMAL_SLOPE: f64 = 1e-10;

/// The FD end-section stage applied to the faces of an internal reach connection.
#[derive(Clone, Copy)]
pub(crate) struct MappedStage<'a> {
    pub faces: &'a [usize],
    pub elevation_ft: f32,
}

/// The FD reach-end flow delivered through the faces of a reach drained into the area: positive
/// into the area. Each face takes the share of its conveyance at the reach-end water surface
/// (or its cell's, when higher), so faces above the river take none.
#[derive(Clone, Copy)]
pub(crate) struct MappedFlow<'a> {
    pub faces: &'a [usize],
    pub flow_cfs: f64,
    pub elevation_ft: f64,
    /// With slices, each face takes its share of the end section's conveyance at the reach-end
    /// water surface over the face's station range, not its share of the face conveyance.
    pub slices: Option<&'a crate::xs_slices::XsSlices>,
}

/// Mesh-indexed scratch is allocated once. Only these entries are valid
/// during a refinement trial. A cut contributes a normal to the stencil,
/// but its conductance is never used in the compact solve.
#[derive(Default)]
struct PatchFaces {
    cells: Vec<usize>,
    faces: Vec<usize>,
    boundary: Vec<u32>,
    lines: Vec<usize>,
    // Every selected line is atomic, so one representative cell suffices.
    lines_at: HashMap<usize, Vec<usize>>,
}

/// Parts have disjoint solved cells and faces. The next trial can still
/// reseed a neighboring cut normal and will clear the variable-length lists.
/// Save only that transient state until the interval balance passes.
#[derive(Default)]
pub(crate) struct AcceptedForcing {
    normals: Vec<(usize, f64)>,
    lines: Vec<usize>,
    withdrawals: Vec<Withdrawal>,
    normal_depth: Vec<(usize, f64)>,
}

/// Output at a refinement interface uses the gradient from the solve
/// that supplied the discharge. Only cuts also need a saved section stage.
struct RetainedFace {
    cut_stage: Option<f64>,
    gradient_root: f64,
}

pub struct FaceForcing<'a> {
    area: &'a FlowArea,
    boundaries: &'a [BoundaryLine],
    /// Empty for native steps. A compact refinement samples only whole selected lines.
    patch: Option<PatchFaces>,
    retained_faces: BTreeMap<usize, RetainedFace>,
    mapped_stage: Option<MappedStage<'a>>,
    mapped_flow: Option<MappedFlow<'a>>,
    /// Shared by every model over the same area ([`FlowArea::gradients`]).
    gradients: &'a FaceGradients,
    normal_gradient: Vec<f64>,
    prescribed_structure_faces: Vec<bool>,
    terms: Vec<FaceTerm>,
    implicit_face_weights: Vec<f64>,
    corrected_stage_weights: Vec<f64>,
    pressure: Vec<FacePressure>,
    flow_area: Vec<f64>,
    previous_stage: Vec<f64>,
    theta: f64,
    flow_stages: Vec<Option<f32>>,
    next_flow_stages: Vec<Option<f32>>,
    flow_face_stages: Vec<f32>,
    next_flow_face_stages: Vec<f32>,
    /// Distinguishes a zero hydrograph from a dry face on a flowing line.
    still_inflow_faces: Vec<bool>,
    connection_velocities: Vec<(usize, f32)>,
    normal_depth_flows: Vec<(usize, f64)>,
    /// Only until the first hydraulic update, for the initial boundary and mesh reports.
    unramped_area_flow: bool,
    /// Per face, the position of its first entry in `connection_velocities` (perf/2d-analysis:
    /// replaces a linear search per face and step; `NO_SLOT` when absent).
    connection_slot: Vec<u32>,
    /// Per face, the position of its first entry in `normal_depth_flows`.
    normal_depth_slot: Vec<u32>,
    /// Flow-boundary faces that withdraw water this step (negative line flow), in line and
    /// face order. The DW solve limits each by the volume of its cell.
    withdrawals: Vec<Withdrawal>,
    /// Storage-connection faces that take water out of the mesh this step, with the flow the
    /// connection asked for in the stored face-normal direction, before the volume limit.
    connection_requests: Vec<(usize, f64)>,
    /// Per boundary line, whether its flow this step is a withdrawal.
    withdrawing: Vec<bool>,
    /// Book and report the water a step moved through each boundary face (correction ND-4), not
    /// what native books: a mean of two prescribed flows, and the outflow asked for.
    moved_volumes: bool,
    workers: Option<Arc<ThreadPool>>,
    /// The connection faces whose crest an open breach has cut, with the tables the next step
    /// reads instead of the area's own. Empty without an open breach inside the mesh.
    cut_faces: Vec<CutFace>,
    /// The beds a breach or a connection crest has lowered, and the interior faces of their
    /// cells; `None` while none is.
    lowered: Option<(Arc<CellBeds>, Vec<usize>)>,
    /// A device solves the steps and evaluates the interior face terms itself
    /// ([`Self::leave_interior_terms`]).
    device_terms: bool,
    /// Per face, whether the weir equation of a same-mesh connection carries its flow; empty
    /// without such a face. The Courant number of HEC-RAS 7.0.2 leaves them out: `Maximum Face
    /// Courant` is 0 on every overtopped face of two derived models (BaldEagle p05, Chippewa_2D
    /// p02, one core), and with them in the first step of the second is halved six minutes too
    /// soon.
    weir_faces: Vec<bool>,
    blocks: FaceBlocks,
}

/// An interior face read through the table of a crest that a breach has cut. Its invert is the
/// elevation of the first row.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CutFace {
    pub face: usize,
    /// Rows (elevation, area, wetted perimeter, Manning's n), as the area's face tables.
    pub curve: Vec<[f32; 4]>,
}

impl CutFace {
    pub(crate) fn invert(&self) -> f64 {
        f64::from(self.curve[0][0])
    }

    fn section(&self, area: &FlowArea, stage: f64) -> (FaceHydraulics, f64) {
        let length = f64::from(area.mesh.faces[self.face].length);
        face_section(&self.curve, length, stage, MANNING_ENGLISH_SCALE)
    }
}

/// The flow area of an interior face at `stage`, read as a step with these beds and cut crests
/// reads it: `FaceForcing::output_face_area` of a face no structure prescribes.
#[cfg(feature = "gpu-amg")]
pub(crate) fn interior_face_area(
    area: &FlowArea,
    beds: &CellBeds,
    cuts: &[CutFace],
    face: usize,
    stage: &[f64],
) -> f64 {
    let cells = area.mesh.faces[face].cells;
    let at = |invert| beds.interior_face_stage(cells, cells.map(|cell| stage[cell]), invert);
    match cuts.iter().rev().find(|cut| cut.face == face) {
        Some(cut) => conveyance_of(cut.section(area, at(cut.invert())), 2.0 / 3.0).0,
        None => {
            let invert = f64::from(area.mesh.faces[face].minimum_elevation);
            section_with_exponent(area, face, at(invert), 2.0 / 3.0).0
        }
    }
}

const NO_SLOT: u32 = u32::MAX;

/// A flow-boundary face that withdraws water from its cell this step.
#[derive(Debug, Clone, Copy)]
struct Withdrawal {
    face: usize,
    cell: usize,
    /// Outward sign of the stored face normal.
    sign: i32,
    /// The requested flow in the stored face-normal direction, before the volume limit.
    requested: f64,
}

impl Withdrawal {
    fn limit(&self, volume_rate: f64) -> VolumeLimit {
        let sign = f64::from(self.sign);
        VolumeLimit {
            face: self.face,
            cell: self.cell,
            sign,
            wanted: sign * self.requested,
            volume_rate,
        }
    }
}

/// A withdrawal through a storage connection or a flow line and what its cell can give: the solve
/// sets the flow again at the stages that enter each later outer iteration.
///
/// On derived BaldEagle p02 HEC-RAS 7.0.2 takes two to four outer iterations, all on the cell at
/// the toe of the spillway, as soon as water from the next cell reaches the cell it empties. With
/// the inflow of the previous step only, that water stays in the cell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct VolumeLimit {
    pub face: usize,
    pub cell: usize,
    /// Outward sign of the stored face normal.
    pub sign: f64,
    /// The outflow the connection or line asks for.
    pub wanted: f64,
    /// The cell's start-of-step volume per second, with the rain of the step under a flow line.
    pub volume_rate: f64,
}

impl VolumeLimit {
    /// The flow in the stored face-normal direction, with the inflow at `stage`.
    pub(crate) fn discharge(
        &self,
        mesh: &crate::mesh::Mesh,
        terms: &[FaceTerm],
        stage: impl Fn(usize) -> f64,
    ) -> f64 {
        let inflow = face_inflow(mesh, self.cell, self.face, |face| {
            crate::dw::face_discharge_at(mesh, &stage, face, terms[face])
        });
        self.sign * limited_withdrawal(self.wanted, self.volume_rate, inflow)
    }
}

/// Inflow into `cell` through its faces other than `skip`, summing the inflows only, from
/// face flows stored in the face-normal direction.
pub(crate) fn other_face_inflow(
    mesh: &crate::mesh::Mesh,
    cell: usize,
    skip: usize,
    discharge: &[f64],
) -> f64 {
    face_inflow(mesh, cell, skip, |face| discharge[face])
}

fn face_inflow(
    mesh: &crate::mesh::Mesh,
    cell: usize,
    skip: usize,
    discharge: impl Fn(usize) -> f64,
) -> f64 {
    let mut inflow = 0.0;
    for entry in mesh.cell_faces(cell) {
        let face = entry.face;
        if face == skip {
            continue;
        }
        let into = match mesh.boundary_cell(face) {
            Some((_, outward)) => -f64::from(outward) * discharge(face),
            None if mesh.faces[face].cells[1] == cell => discharge(face),
            None => -discharge(face),
        };
        if into > 0.0 {
            inflow += into;
        }
    }
    inflow
}

/// Native withdrawal limit (rule R2), all in double: the requested rate, capped by the
/// cell's volume per second plus the inflow through its other faces; nothing from a dry cell.
/// Rain on the cell in this step counts as volume (`volume_rate`), so a cell that is dry at the
/// start gives what falls on it.
pub(crate) fn limited_withdrawal(requested: f64, volume_rate: f64, inflow: f64) -> f64 {
    if volume_rate <= 0.0 {
        return 0.0;
    }
    requested.min((volume_rate + inflow).max(0.0))
}

impl<'a> FaceForcing<'a> {
    pub fn new(area: &'a FlowArea, boundaries: &'a [BoundaryLine]) -> Result<Self, String> {
        let mesh = &area.mesh;
        let n = mesh.faces.len();
        let gradients = area.gradients()?;
        let pressure = gradients
            .iter()
            .map(|g| FacePressure {
                factor: 0.0,
                inverse_distance: g.inverse_distance,
            })
            .collect();
        let flow_face_stages: Vec<_> = mesh.faces.iter().map(|f| f.minimum_elevation).collect();
        let mut forcing = Self {
            area,
            boundaries,
            patch: None,
            retained_faces: BTreeMap::new(),
            mapped_stage: None,
            mapped_flow: None,
            gradients,
            normal_gradient: vec![0.0; n],
            prescribed_structure_faces: Vec::new(),
            terms: vec![FaceTerm::Closed; n],
            implicit_face_weights: vec![0.0; n],
            corrected_stage_weights: vec![0.0; n],
            pressure,
            flow_area: vec![0.0; n],
            theta: 1.0,
            previous_stage: vec![0.0; mesh.physical_cell_count],
            flow_stages: vec![None; boundaries.len()],
            next_flow_stages: vec![None; boundaries.len()],
            next_flow_face_stages: flow_face_stages.clone(),
            still_inflow_faces: vec![false; n],
            flow_face_stages,
            connection_velocities: Vec::new(),
            normal_depth_flows: Vec::new(),
            unramped_area_flow: false,
            connection_slot: vec![NO_SLOT; n],
            normal_depth_slot: vec![NO_SLOT; n],
            withdrawals: Vec::new(),
            connection_requests: Vec::new(),
            withdrawing: vec![false; boundaries.len()],
            moved_volumes: false,
            workers: None,
            cut_faces: Vec::new(),
            lowered: None,
            device_terms: false,
            weir_faces: Vec::new(),
            blocks: FaceBlocks::new(mesh),
        };
        if !mesh.own_beds.is_empty() {
            forcing.set_beds(&Arc::new(CellBeds::of(mesh)));
        }
        Ok(forcing)
    }

    /// Leave the conveyance, pressure factor and matrix weight of the interior faces out of every
    /// update: a device evaluates them for its own solve. The host keeps what its outputs read, the
    /// flow area and normal gradient of every face and whether an interior face conveys water (a
    /// conductance of one or zero), and evaluates the boundary faces in full.
    #[cfg(feature = "gpu-amg")]
    pub(crate) fn leave_interior_terms(&mut self) {
        self.device_terms = true;
        self.blocks.reset();
    }

    /// Book and report the discharges of the accepted step (correction ND-4).
    pub(crate) fn set_moved_volumes(&mut self, on: bool) {
        self.moved_volumes = on;
    }

    /// Read these cell beds from the next update on.
    pub(crate) fn set_beds(&mut self, beds: &Arc<CellBeds>) {
        if let Some((read, _)) = &self.lowered
            && Arc::ptr_eq(read, beds)
        {
            return;
        }
        let mesh = &self.area.mesh;
        let mut faces: Vec<usize> = beds
            .lowered()
            .flat_map(|cell| mesh.cell_faces(cell).iter().map(|entry| entry.face))
            .filter(|&face| mesh.boundary_cell(face).is_none())
            .collect();
        faces.sort_unstable();
        faces.dedup();
        if self.lowered.is_some() || !faces.is_empty() {
            self.blocks.reset();
        }
        self.lowered = (!faces.is_empty()).then(|| (Arc::clone(beds), faces));
    }

    /// The bed-limited water surface of an interior face.
    fn interior_stage(&self, face: usize, stage: &[f64], invert: f64) -> f64 {
        let cells = self.area.mesh.faces[face].cells;
        self.stage_between(cells, cells.map(|cell| stage[cell]), invert)
    }

    /// The bed-limited water surface between two physical cells at the given stages.
    fn stage_between(&self, cells: [usize; 2], stage: [f64; 2], invert: f64) -> f64 {
        let mesh = &self.area.mesh;
        match &self.lowered {
            Some((beds, _)) => beds.interior_face_stage(cells, stage, invert),
            None => interior_face_stage(
                stage,
                cells.map(|cell| f64::from(mesh.cells[cell].minimum_elevation)),
                invert,
            ),
        }
    }

    /// Read these interior faces through the tables of a breached crest from the next update on.
    pub(crate) fn set_cut_faces(&mut self, faces: Vec<CutFace>) {
        debug_assert!(
            faces
                .iter()
                .all(|cut| self.area.mesh.boundary_cell(cut.face).is_none())
        );
        if !(self.cut_faces.is_empty() && faces.is_empty()) {
            self.blocks.reset();
        }
        self.cut_faces = faces;
    }

    fn cut_face(&self, face: usize) -> Option<&CutFace> {
        self.cut_faces.iter().find(|cut| cut.face == face)
    }

    fn section(&self, face: usize, stage: f64) -> (f64, f64, f64) {
        section_with_exponent(self.area, face, stage, 2.0 / 3.0)
    }

    /// Exclude prescribed overflow faces before building the neighboring pressure gradients.
    pub(crate) fn omit_structure_pressure_faces(&mut self, faces: impl Iterator<Item = usize>) {
        let mut faces = faces.peekable();
        if faces.peek().is_none() {
            return;
        }
        self.prescribed_structure_faces
            .resize(self.terms.len(), false);
        self.blocks.reset();
        for face in faces {
            self.prescribed_structure_faces[face] = true;
        }
    }

    pub(crate) fn set_workers(&mut self, workers: Option<Arc<ThreadPool>>) {
        self.workers = workers;
    }

    pub(crate) fn workers(&self) -> Option<&ThreadPool> {
        self.workers.as_deref()
    }

    pub(crate) fn set_mapped_stage(
        &mut self,
        stage: Option<MappedStage<'a>>,
    ) -> Result<(), String> {
        if let Some(stage) = stage {
            let mesh = &self.area.mesh;
            if !stage.elevation_ft.is_finite()
                || stage.faces.is_empty()
                || stage
                    .faces
                    .iter()
                    .any(|&face| face >= mesh.faces.len() || mesh.boundary_cell(face).is_none())
                || self.boundaries.iter().any(|line| {
                    line.faces
                        .iter()
                        .any(|face| stage.faces.contains(&face.index))
                })
            {
                return Err("invalid mapped stage faces or elevation".into());
            }
        }
        self.mapped_stage = stage;
        Ok(())
    }

    /// Deliver (or, with `None`, stop delivering) a reach-end flow through mapped faces.
    pub(crate) fn set_mapped_flow(&mut self, flow: Option<MappedFlow<'a>>) -> Result<(), String> {
        if let Some(flow) = flow {
            let mesh = &self.area.mesh;
            if !flow.flow_cfs.is_finite()
                || !flow.elevation_ft.is_finite()
                || flow.faces.is_empty()
                || flow
                    .faces
                    .iter()
                    .any(|&face| face >= mesh.faces.len() || mesh.boundary_cell(face).is_none())
                || self.boundaries.iter().any(|line| {
                    line.faces
                        .iter()
                        .any(|face| flow.faces.contains(&face.index))
                })
            {
                return Err("invalid mapped flow faces or discharge".into());
            }
        }
        self.mapped_flow = flow;
        Ok(())
    }

    /// The conveyance-weighted water surface of the wet cells behind `faces`, each face weighed
    /// by its conveyance at its cell's stage; `None` when every cell is at or below its face.
    #[allow(clippy::unnecessary_lazy_evaluations)]
    pub(crate) fn interface_stage(&self, faces: &[usize], stage: &[f64]) -> Option<f64> {
        let mesh = &self.area.mesh;
        let mut weighted = 0.0;
        let mut total = 0.0;
        for &face in faces {
            let (cell, _) = mesh.boundary_cell(face)?;
            let z = stage[cell];
            if z <= f64::from(mesh.faces[face].minimum_elevation) {
                continue;
            }
            let (_, conveyance, _) = self.section(face, z);
            weighted += conveyance * z;
            total += conveyance;
        }
        (total > 0.0).then(|| weighted / total)
    }

    fn apply_stage_face(&mut self, face: usize, cell_stage: &[f64], elevation: f64) {
        let (cell, sign) = self.area.mesh.boundary_cell(face).unwrap();
        let (area, conveyance, radius) = self.section(face, elevation);
        let mut conductance = 0.0;
        if radius > MINIMUM_FACE_RADIUS_FT {
            self.normal_gradient[face] =
                f64::from(sign) * self.gradients[face].normal(cell_stage[cell], elevation);
            conductance = conveyance;
        }
        self.terms[face] = FaceTerm::Stage {
            conductance,
            elevation,
        };
        self.flow_area[face] = area;
    }

    pub fn update(
        &mut self,
        stage: &[f64],
        time_seconds: f64,
        flow_multiplier: f64,
    ) -> Result<&[FaceTerm], String> {
        self.update_with_ramp(stage, time_seconds, flow_multiplier, None, 1.0, &[])?;
        self.accept_flow_stages();
        Ok(&self.terms)
    }

    pub(crate) fn accept_flow_stages(&mut self) {
        if let Some(patch) = &self.patch {
            for &i in &patch.lines {
                self.flow_stages[i] = self.next_flow_stages[i];
            }
            for &f in &patch.boundary {
                self.flow_face_stages[f as usize] = self.next_flow_face_stages[f as usize];
            }
            return;
        }
        self.flow_stages.copy_from_slice(&self.next_flow_stages);
        // Only a flow line stores a face stage.
        for &face in &self.blocks.boundary {
            self.flow_face_stages[face as usize] = self.next_flow_face_stages[face as usize];
        }
    }

    pub(crate) fn refinement_trial(&self) -> Result<Self, String> {
        let mut trial = Self::new(self.area, self.boundaries)?;
        let mut patch = PatchFaces::default();
        for (i, line) in self.boundaries.iter().enumerate() {
            if let Some(face) = line.faces.first() {
                let (cell, _) = self.area.mesh.boundary_cell(face.index).unwrap();
                patch.lines_at.entry(cell).or_default().push(i);
            }
        }
        trial.patch = Some(patch);
        trial.set_theta(1.0);
        trial.set_workers(self.workers.clone());
        Ok(trial)
    }

    pub(crate) fn prepare_refinement(&mut self, coarse: &Self, cells: &[usize], inside: &[bool]) {
        let patch = self.patch.as_mut().unwrap();
        patch.cells.clear();
        patch.cells.extend_from_slice(cells);
        patch.faces.clear();
        patch.boundary.clear();
        patch.lines.clear();
        let mesh = &self.area.mesh;
        for &i in cells {
            if let Some(lines) = patch.lines_at.get(&i) {
                patch.lines.extend_from_slice(lines);
            }
            for entry in mesh.cell_faces(i) {
                let f = entry.face;
                let [a, b] = mesh.faces[f].cells;
                if mesh.boundary_cell(f).is_some() {
                    patch.boundary.push(f as u32);
                    self.flow_face_stages[f] = coarse.flow_face_stages[f];
                    self.still_inflow_faces[f] = false;
                } else if i != a && inside[a] {
                    continue;
                } else if !inside[a] || !inside[b] {
                    // The exterior end of a cut stays at the coarse input stage.
                    let outside = if inside[a] { b } else { a };
                    self.previous_stage[outside] = coarse.previous_stage[outside];
                }
                // A cut's tangential fit can reach beyond the incident faces.
                // Seed the complete stencil once per attempt. Each piece
                // recomputes the patch normals before evaluating any fit.
                for (nf, _) in self.gradients.tangent(f) {
                    self.normal_gradient[nf] = coarse.normal_gradient[nf];
                }
                patch.faces.push(f);
            }
        }
        patch.lines.sort_unstable();
        for &i in &patch.lines {
            self.flow_stages[i] = coarse.flow_stages[i];
        }
    }

    pub(crate) fn save_part(&self, accepted: &mut AcceptedForcing) {
        accepted.normals.extend(
            self.refinement_faces()
                .iter()
                .map(|&f| (f, self.normal_gradient[f])),
        );
        accepted.lines.extend_from_slice(self.refinement_lines());
        accepted.withdrawals.extend_from_slice(&self.withdrawals);
        accepted
            .normal_depth
            .extend_from_slice(&self.normal_depth_flows);
    }

    /// Restore the union for commit only. The next solve prepares fresh lists.
    pub(crate) fn restore_parts(&mut self, accepted: AcceptedForcing) {
        let patch = self.patch.as_mut().unwrap();
        patch.faces.clear();
        for (f, normal) in accepted.normals {
            patch.faces.push(f);
            self.normal_gradient[f] = normal;
        }
        patch.lines = accepted.lines;
        patch.lines.sort_unstable();
        self.withdrawals = accepted.withdrawals;
        for &(face, _) in &self.normal_depth_flows {
            self.normal_depth_slot[face] = NO_SLOT;
        }
        self.normal_depth_flows = accepted.normal_depth;
        for (slot, &(face, _)) in self.normal_depth_flows.iter().enumerate() {
            self.normal_depth_slot[face] = slot as u32;
        }
    }

    pub(crate) fn refinement_lines(&self) -> &[usize] {
        &self.patch.as_ref().unwrap().lines
    }

    pub(crate) fn refinement_faces(&self) -> &[usize] {
        &self.patch.as_ref().unwrap().faces
    }

    /// Merge only solved faces. Keep the coarse terms and pending line
    /// memory outside the patch, including the two sides of each cut.
    pub(crate) fn commit_refinement(&mut self, fine: &Self, cells: &[usize], inside: &[bool]) {
        let mesh = &self.area.mesh;
        let is_cut = |face: usize| {
            let [a, b] = mesh.faces[face].cells;
            mesh.boundary_cell(face).is_none() && (!inside[a] || !inside[b])
        };
        // Capture both sides before mixing coarse cut normals and fine
        // solved normals. Only faces whose stencil crosses the cut need it.
        for &face in fine.refinement_faces() {
            self.blocks.touch(face);
            let retained = if is_cut(face) {
                // A drying closed perimeter face on the exterior side reports
                // the coarse velocity. Save its fit before installing fine normals.
                let [a, b] = mesh.faces[face].cells;
                let outside = if inside[a] { b } else { a };
                for entry in mesh.cell_faces(outside) {
                    let f = entry.face;
                    if mesh.boundary_cell(f).is_some()
                        && matches!(self.terms[f], FaceTerm::Closed)
                        && self
                            .gradients
                            .tangent(f)
                            .any(|(neighbor, _)| neighbor == face)
                    {
                        self.retained_faces.insert(
                            f,
                            RetainedFace {
                                cut_stage: None,
                                gradient_root: self
                                    .gradients
                                    .gradient_root(&self.normal_gradient, f),
                            },
                        );
                    }
                }
                RetainedFace {
                    cut_stage: Some(self.output_face_stage_exact(face)),
                    gradient_root: self.gradients.gradient_root(&self.normal_gradient, face),
                }
            } else if fine
                .gradients
                .tangent(face)
                .any(|(neighbor, _)| is_cut(neighbor))
            {
                RetainedFace {
                    cut_stage: None,
                    gradient_root: fine.gradients.gradient_root(&fine.normal_gradient, face),
                }
            } else {
                continue;
            };
            self.retained_faces.insert(face, retained);
        }
        for &cell in cells {
            for entry in mesh.cell_faces(cell) {
                let f = entry.face;
                let [a, b] = mesh.faces[f].cells;
                if mesh.boundary_cell(f).is_none() && (a != cell || !inside[b]) {
                    continue;
                }
                self.terms[f] = fine.terms[f];
                self.flow_area[f] = fine.flow_area[f];
                self.normal_gradient[f] = fine.normal_gradient[f];
                self.implicit_face_weights[f] = fine.implicit_face_weights[f];
                self.corrected_stage_weights[f] = fine.corrected_stage_weights[f];
                self.pressure[f] = fine.pressure[f];
                self.still_inflow_faces[f] = fine.still_inflow_faces[f];
                self.next_flow_face_stages[f] = fine.next_flow_face_stages[f];
                if let Some(flow) = fine.normal_depth_flow(f) {
                    self.normal_depth_flows[self.normal_depth_slot[f] as usize].1 = flow;
                }
            }
            self.previous_stage[cell] = fine.previous_stage[cell];
        }
        self.withdrawals.retain(|w| !inside[w.cell]);
        self.withdrawals.extend_from_slice(&fine.withdrawals);
        for &i in fine.refinement_lines() {
            self.next_flow_stages[i] = fine.next_flow_stages[i];
            self.withdrawing[i] = fine.withdrawing[i];
        }
    }

    /// Take the flow-line stage memory of `other`.
    #[cfg(test)]
    pub(crate) fn sync_stages_of(&mut self, other: &Self) {
        self.flow_stages.copy_from_slice(&other.flow_stages);
        self.flow_face_stages
            .copy_from_slice(&other.flow_face_stages);
        self.next_flow_face_stages
            .copy_from_slice(&other.flow_face_stages);
    }

    /// Write the flow-line stage memory the next step reads (a slab checkpoint).
    pub(crate) fn save(&self, out: &mut crate::checkpoint::Writer) {
        out.u64(self.flow_stages.len() as u64);
        for stage in &self.flow_stages {
            out.u64(stage.map_or(u64::MAX, |z| u64::from(z.to_bits())));
        }
        out.f32s(&self.flow_face_stages);
    }

    pub(crate) fn load(&mut self, input: &mut crate::checkpoint::Reader) -> Result<(), String> {
        if input.u64()? != self.flow_stages.len() as u64 {
            return Err("state file boundary line count differs".into());
        }
        for stage in &mut self.flow_stages {
            let bits = input.u64()?;
            *stage = (bits != u64::MAX).then(|| f32::from_bits(bits as u32));
        }
        input.f32s_into(&mut self.flow_face_stages)?;
        (self.next_flow_face_stages).copy_from_slice(&self.flow_face_stages);
        Ok(())
    }

    /// Restore the flow-line stage state (per-line Manning stage guesses and per-face stored
    /// stages) to a snapshot taken before a step, so a later [`Self::update_with_ramp`] at
    /// that step's start stage rebuilds the forcing that step saw. The VRAM-resident driver
    /// replays the last step's update this way when it writes an output row.
    #[cfg(feature = "gpu-amg")]
    pub(crate) fn sync_flow_stage_state(
        &mut self,
        line_stages: &[Option<f32>],
        face_stages: &[f32],
    ) {
        self.flow_stages.copy_from_slice(line_stages);
        self.flow_face_stages.copy_from_slice(face_stages);
        self.next_flow_face_stages.copy_from_slice(face_stages);
    }

    /// Copy the accepted flow-line stage state out, for the VRAM-resident driver's own memory. The
    /// host samples the flow lines once at the start of a run, so its first step already has a
    /// line-stage guess and stored face stages.
    #[cfg(feature = "gpu-amg")]
    pub(crate) fn copy_flow_stage_state(
        &self,
        line_stages: &mut [Option<f32>],
        face_stages: &mut [f32],
    ) {
        line_stages.copy_from_slice(&self.flow_stages);
        face_stages.copy_from_slice(&self.flow_face_stages);
    }

    /// The boundary faces of the prepared step as the resident device engine takes them: every
    /// stage face with its elevation (the device builds its conductance, as on the single-area
    /// device path), and every face this forcing set to a prescribed flow (flow lines after the
    /// withdrawal limit, normal-depth lines evaluated at the step-start stage, and the flows of
    /// two-mesh links and storage-area connections) with its flow area. A flow-line face whose
    /// stored stage gave it a normal gradient passes that stage, so the device rebuilds the
    /// same gradient. An interior face with a prescribed flow has no device form.
    #[cfg(feature = "gpu-amg")]
    pub(crate) fn device_boundary_faces(
        &self,
        stage_out: &mut Vec<fast_unsteady_gpu_dw_cuda::CudaDwStageBc>,
        flux_out: &mut Vec<fast_unsteady_gpu_dw_cuda::CudaDwFluxBc>,
    ) -> Result<(), String> {
        stage_out.clear();
        flux_out.clear();
        let mesh = &self.area.mesh;
        for (face, term) in self.terms.iter().enumerate() {
            let boundary = mesh.boundary_cell(face).is_some();
            match *term {
                FaceTerm::Stage { elevation, .. } if boundary => {
                    stage_out.push(fast_unsteady_gpu_dw_cuda::CudaDwStageBc {
                        face: face as i32,
                        _pad0: 0,
                        elevation,
                        override_conductance: -1.0,
                    });
                }
                FaceTerm::Flux { discharge } if boundary => {
                    let face_stage = if self.normal_gradient[face] != 0.0 {
                        f64::from(self.next_flow_face_stages[face])
                    } else {
                        f64::NAN
                    };
                    flux_out.push(fast_unsteady_gpu_dw_cuda::CudaDwFluxBc {
                        face: face as i32,
                        _pad0: 0,
                        discharge,
                        face_stage,
                        face_area: self.flow_area[face],
                    });
                }
                FaceTerm::Closed | FaceTerm::Interior { .. } => {}
                FaceTerm::Stage { .. } | FaceTerm::Flux { .. } => {
                    return Err(format!(
                        "face {face}: an interior face with a prescribed stage or flow has no \
                         resident device form"
                    ));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn update_with_ramp(
        &mut self,
        stage: &[f64],
        time_seconds: f64,
        flow_multiplier: f64,
        warmup_ramp: Option<f32>,
        implicit_seconds: f64,
        bridge_drag: &[(usize, f64)],
    ) -> Result<&[FaceTerm], String> {
        let _p = crate::prof::phase("dw.forcing");
        let mesh = &self.area.mesh;
        if stage.len() != mesh.physical_cell_count
            || !time_seconds.is_finite()
            || !flow_multiplier.is_finite()
            || flow_multiplier < 0.0
        {
            return Err("invalid DW forcing state".into());
        }
        // A breach reads some faces through other tables and beds.
        if !self.cut_faces.is_empty() || self.lowered.is_some() {
            self.blocks.reset();
        }
        self.retained_faces.clear();
        if let Some(patch) = &self.patch {
            for &i in &patch.cells {
                self.previous_stage[i] = stage[i];
            }
        } else {
            self.blocks.begin(stage, &mut self.previous_stage);
        }
        for &(face, _) in &self.connection_velocities {
            self.connection_slot[face] = NO_SLOT;
        }
        for &(face, _) in &self.normal_depth_flows {
            self.normal_depth_slot[face] = NO_SLOT;
        }
        self.connection_velocities.clear();
        self.normal_depth_flows.clear();
        self.unramped_area_flow = false;
        self.withdrawals.clear();
        self.connection_requests.clear();
        if let Some(patch) = &self.patch {
            for &i in &patch.lines {
                self.withdrawing[i] = false;
            }
        } else {
            self.withdrawing.fill(false);
        }
        let area = self.area;
        let gradients = &self.gradients;
        let prescribed_faces = &self.prescribed_structure_faces;
        let device_terms = self.device_terms;
        let initialize_face =
            |i: usize, term: &mut FaceTerm, wetted: &mut f64, normal: &mut f64| {
                let face = &mesh.faces[i];
                let [a, b] = face.cells;
                *normal = 0.0;
                if mesh.boundary_cell(i).is_some()
                    || prescribed_faces.get(i).copied().unwrap_or(false)
                {
                    *term = FaceTerm::Closed;
                    *wetted = 0.0;
                } else {
                    let face_stage = interior_face_stage(
                        [stage[a], stage[b]],
                        face.cells
                            .map(|cell| f64::from(mesh.cells[cell].minimum_elevation)),
                        f64::from(face.minimum_elevation),
                    );
                    let section = table_section(area, i, face_stage);
                    let (section_area, conductance, radius) = if device_terms {
                        let (h, radius) = section;
                        let conveys = h.area > 0.0 && radius > 0.0 && h.manning_n > 0.0;
                        (h.area, f64::from(u8::from(conveys)), radius)
                    } else {
                        conveyance_of(section, 2.0 / 3.0)
                    };
                    *wetted = section_area;
                    if radius > MINIMUM_FACE_RADIUS_FT {
                        *normal = gradients[i].normal(stage[a], stage[b]);
                        *term = FaceTerm::Interior { conductance };
                    } else {
                        *term = FaceTerm::Closed;
                    }
                }
            };
        if let Some(patch) = &self.patch {
            for &f in &patch.faces {
                self.corrected_stage_weights[f] = 0.0;
                initialize_face(
                    f,
                    &mut self.terms[f],
                    &mut self.flow_area[f],
                    &mut self.normal_gradient[f],
                );
            }
        } else {
            // Closed boundary faces in the skipped blocks, then every face of the others.
            for &face in &self.blocks.boundary {
                let face = face as usize;
                if self.blocks.skipped(face) {
                    self.terms[face] = FaceTerm::Closed;
                    (self.flow_area[face], self.normal_gradient[face]) = (0.0, 0.0);
                    self.corrected_stage_weights[face] = 0.0;
                }
            }
            self.blocks.for_each_updated(
                self.workers.as_deref(),
                (
                    &mut self.terms,
                    &mut self.flow_area,
                    &mut self.normal_gradient,
                    &mut self.corrected_stage_weights,
                ),
                |block, (terms, wetted, normals, corrected), _| {
                    corrected.fill(0.0);
                    for (offset, ((term, area), normal)) in terms
                        .iter_mut()
                        .zip(wetted.iter_mut())
                        .zip(normals.iter_mut())
                        .enumerate()
                    {
                        initialize_face(block * blocks::FACES + offset, term, area, normal);
                    }
                },
            );
        }
        // The faces an open breach changes, again: those of a lowered cell at the stage its bed
        // gives, and then those the breach has cut, from the cut crest's table.
        let cut_faces = self.cut_faces.iter().map(|cut| (cut.face, Some(cut)));
        let beside = self.lowered.iter().flat_map(|(_, faces)| faces);
        for (i, cut) in beside.map(|&face| (face, None)).chain(cut_faces) {
            if self.prescribed_structure_faces.get(i) == Some(&true) {
                continue;
            }
            let [a, b] = mesh.faces[i].cells;
            let section = match cut {
                Some(cut) => {
                    let face_stage = self.interior_stage(i, stage, cut.invert());
                    conveyance_of(cut.section(self.area, face_stage), 2.0 / 3.0)
                }
                None => {
                    let invert = f64::from(mesh.faces[i].minimum_elevation);
                    self.section(i, self.interior_stage(i, stage, invert))
                }
            };
            let (section_area, conductance, radius) = section;
            self.flow_area[i] = section_area;
            (self.normal_gradient[i], self.terms[i]) = if radius > MINIMUM_FACE_RADIUS_FT {
                (
                    self.gradients[i].normal(stage[a], stage[b]),
                    FaceTerm::Interior { conductance },
                )
            } else {
                (0.0, FaceTerm::Closed)
            };
        }
        let boundary = self
            .patch
            .as_ref()
            .map_or(&self.blocks.boundary, |p| &p.boundary);
        for &face in boundary {
            self.next_flow_face_stages[face as usize] = self.flow_face_stages[face as usize];
        }
        let line_count = self
            .patch
            .as_ref()
            .map_or(self.boundaries.len(), |p| p.lines.len());
        for position in 0..line_count {
            let line_index = self.patch.as_ref().map_or(position, |p| p.lines[position]);
            self.next_flow_stages[line_index] = self.flow_stages[line_index];
            let bc = &self.boundaries[line_index];
            match &bc.kind {
                BoundaryKind::Flow {
                    series,
                    energy_slope,
                } => {
                    let scaled = sampled_flow(series, time_seconds, flow_multiplier, warmup_ramp);
                    let withdrawing = scaled < 0.0;
                    self.withdrawing[line_index] = withdrawing;
                    self.next_flow_stages[line_index] = distribute_flow(
                        self.area,
                        bc,
                        scaled,
                        *energy_slope,
                        self.flow_stages[line_index],
                        stage,
                        |FlowFace {
                             face,
                             discharge,
                             area,
                             stage: face_stage,
                             ..
                         }| {
                            self.terms[face] = FaceTerm::Flux { discharge };
                            self.flow_area[face] = area;
                            self.still_inflow_faces[face] = scaled == 0.0;
                            if withdrawing {
                                let (cell, sign) = mesh.boundary_cell(face).unwrap();
                                self.withdrawals.push(Withdrawal {
                                    face,
                                    cell,
                                    sign,
                                    requested: discharge,
                                });
                            }
                            let invert = f64::from(mesh.faces[face].minimum_elevation);
                            if let Some(face_stage) = face_stage {
                                self.next_flow_face_stages[face] = face_stage;
                            }
                            if scaled > 0.0 && f64::from(self.next_flow_face_stages[face]) > invert
                            {
                                // Native's ghost cell holds max(cell stage, face invert). A flow
                                // face that carries water into a cell below its invert keeps that
                                // drop as its normal gradient, which enters the tangential
                                // gradient of the neighbouring faces (BaldEagle p18 inflow).
                                // Native tests the stored stage while the line carries positive
                                // inflow, so a face that has carried water keeps its drop while
                                // the line recedes (BaldEagle p06 inflow recession), and clears
                                // that gradient once the line flow returns to zero.
                                let [a, b] = mesh.faces[face].cells;
                                let cell_stage =
                                    stage[if a < mesh.physical_cell_count { a } else { b }];
                                let ghost = cell_stage.max(invert);
                                let [za, zb] = if a < mesh.physical_cell_count {
                                    [cell_stage, ghost]
                                } else {
                                    [ghost, cell_stage]
                                };
                                self.normal_gradient[face] = self.gradients[face].normal(za, zb);
                            }
                        },
                    )?;
                }
                BoundaryKind::Stage {
                    series,
                    use_initial_stage,
                } => {
                    let elevation =
                        sampled_stage(series, time_seconds, *use_initial_stage, warmup_ramp);
                    for face in &bc.faces {
                        self.apply_stage_face(face.index, stage, elevation);
                    }
                }
                BoundaryKind::NormalDepth { energy_slope } => {
                    for face in &bc.faces {
                        let (cell, sign) = mesh.boundary_cell(face.index).unwrap();
                        let (area, conveyance, radius) = self.section(face.index, stage[cell]);
                        // The native normal-depth boundary uses the full hydraulic face.
                        let root = energy_slope.sqrt();
                        let discharge = if *energy_slope > MINIMUM_NORMAL_SLOPE {
                            f64::from(sign) * (conveyance * energy_slope / root)
                        } else {
                            0.0
                        };
                        let report_flow = if radius > MINIMUM_FACE_RADIUS_FT
                            && *energy_slope >= MINIMUM_NORMAL_SLOPE
                        {
                            f64::from(sign) * (conveyance * (energy_slope / root))
                        } else {
                            0.0
                        };
                        self.terms[face.index] = FaceTerm::Flux { discharge };
                        self.flow_area[face.index] = area;
                        if self.normal_depth_slot[face.index] == NO_SLOT {
                            self.normal_depth_slot[face.index] =
                                self.normal_depth_flows.len() as u32;
                        }
                        self.normal_depth_flows.push((face.index, report_flow));
                    }
                }
            }
        }
        if let Some(mapped) = self.mapped_stage {
            for &face in mapped.faces {
                self.apply_stage_face(face, stage, f64::from(mapped.elevation_ft));
            }
        }
        if let Some(mapped) = self.mapped_flow {
            // The area warm-up ramps the reach-end flow as it ramps a flow boundary line.
            let flow = match warmup_ramp {
                Some(weight) => f64::from(mapped.flow_cfs as f32 * weight),
                None => mapped.flow_cfs * flow_multiplier,
            };
            let shares: Vec<(usize, i32, f64, f64)> = mapped
                .faces
                .iter()
                .map(|&face| {
                    let (cell, sign) = mesh.boundary_cell(face).unwrap();
                    let (area, conveyance, _) =
                        self.section(face, stage[cell].max(mapped.elevation_ft));
                    (face, sign, area, conveyance.max(0.0))
                })
                .collect();
            let section = mapped
                .slices
                .filter(|slices| slices.faces() == shares.len())
                .and_then(|slices| slices.weights(mapped.elevation_ft));
            let total: f64 = shares.iter().map(|share| share.3).sum();
            let count = shares.len() as f64;
            for (j, (face, sign, area, conveyance)) in shares.into_iter().enumerate() {
                let share = if let Some(section) = &section {
                    section[j]
                } else if total > 0.0 {
                    conveyance / total
                } else {
                    1.0 / count
                };
                // Positive flow enters the area: against the face's outward normal.
                let discharge = -f64::from(sign) * (flow * share);
                self.terms[face] = FaceTerm::Flux { discharge };
                self.flow_area[face] = area;
                if flow < 0.0 {
                    let (cell, _) = mesh.boundary_cell(face).unwrap();
                    self.withdrawals.push(Withdrawal {
                        face,
                        cell,
                        sign,
                        requested: discharge,
                    });
                }
            }
        }

        // DW conveyance is inversely proportional to the effective Manning roughness.
        for &(face, roughness_factor) in bridge_drag {
            if let FaceTerm::Interior { conductance } = &mut self.terms[face] {
                *conductance /= roughness_factor;
            }
        }
        // Only a boundary face takes a prescribed stage.
        for &face in self
            .patch
            .as_ref()
            .map_or(&self.blocks.boundary, |p| &p.boundary)
        {
            let face = face as usize;
            if let FaceTerm::Stage {
                conductance,
                elevation,
            } = self.terms[face]
                && conductance > 0.0
            {
                let (h, radius) = table_section(self.area, face, elevation);
                // The later outer iterations multiply by area before dividing by roughness.
                self.corrected_stage_weights[face] =
                    (crate::native_pow::pow(radius, 2.0 / 3.0) * h.area) / h.manning_n;
            }
        }
        // Each face writes only its own entries and reads the finished normal gradients.
        let gradients = &self.gradients;
        let normal_gradient = &self.normal_gradient;
        let finish_face = |face: usize,
                           term: &mut FaceTerm,
                           pressure: &mut FacePressure,
                           implicit_weight: &mut f64,
                           corrected_weight: &mut f64| {
            if device_terms && matches!(term, FaceTerm::Interior { .. }) {
                return;
            }
            pressure.factor = 0.0;
            *implicit_weight = 0.0;
            match term {
                FaceTerm::Interior { conductance } | FaceTerm::Stage { conductance, .. }
                    if *conductance > 0.0 =>
                {
                    let geometry = &gradients[face];
                    let root = gradients
                        .gradient_root(normal_gradient, face)
                        .max(GRADIENT_ROOT_FLOOR);
                    let gradient_factor = 1.0 / root;
                    *implicit_weight = (*conductance * implicit_seconds)
                        * gradient_factor
                        * geometry.inverse_distance;
                    *corrected_weight = (*corrected_weight * implicit_seconds)
                        * gradient_factor
                        * geometry.inverse_distance;
                    pressure.factor = *conductance * gradient_factor;
                    *conductance = pressure.factor * geometry.inverse_distance;
                }
                _ => {}
            }
        };
        if let Some(patch) = &self.patch {
            for &f in &patch.faces {
                finish_face(
                    f,
                    &mut self.terms[f],
                    &mut self.pressure[f],
                    &mut self.implicit_face_weights[f],
                    &mut self.corrected_stage_weights[f],
                );
            }
            return Ok(&self.terms);
        }
        for &face in &self.blocks.boundary {
            let face = face as usize;
            if self.blocks.skipped(face) {
                finish_face(
                    face,
                    &mut self.terms[face],
                    &mut self.pressure[face],
                    &mut self.implicit_face_weights[face],
                    &mut self.corrected_stage_weights[face],
                );
            }
        }
        self.blocks.for_each_updated(
            self.workers.as_deref(),
            (
                &mut self.terms,
                &mut self.pressure,
                &mut self.implicit_face_weights,
                &mut self.corrected_stage_weights,
            ),
            |block, (terms, pressure, implicit, corrected), closed| {
                *closed = true;
                for (offset, (((term, pressure), implicit), corrected)) in terms
                    .iter_mut()
                    .zip(pressure.iter_mut())
                    .zip(implicit.iter_mut())
                    .zip(corrected.iter_mut())
                    .enumerate()
                {
                    let face = block * blocks::FACES + offset;
                    finish_face(face, term, pressure, implicit, corrected);
                    *closed &=
                        matches!(term, FaceTerm::Closed) || mesh.boundary_cell(face).is_some();
                }
            },
        );
        Ok(&self.terms)
    }

    pub(crate) fn prepared_terms(&self) -> (&[FaceTerm], PreparedFaces<'_>) {
        (
            &self.terms,
            PreparedFaces {
                weights: &self.implicit_face_weights,
                outer_stage_weights: &self.corrected_stage_weights,
                pressure: &self.pressure,
            },
        )
    }

    /// Native volume limit on flow-boundary withdrawals (rule R2). Each withdrawing face is
    /// capped at its cell's start-of-step volume per second plus the inflow into the cell
    /// through its other faces in the previous accepted step (`discharge`) and the water the step
    /// itself puts on the cell (`sources`, ft³/s, the rain a loss layer leaves; empty for none).
    /// A face whose cell is dry and gets no rain takes nothing. The limited double replaces the
    /// face term; the request is kept for the boundary report.
    ///
    /// On derived Chippewa_2D p02 with rain, HEC-RAS 7.0.2 empties a cell of its stored 0.445 cfs
    /// and of the 0.579 cfs of rain in the same step. The limits returned let the solve count the
    /// inflow again at each outer iteration, as for a storage connection.
    pub(crate) fn limit_withdrawals(
        &mut self,
        discharge: &[f64],
        seconds: f64,
        sources: &[f64],
    ) -> Vec<VolumeLimit> {
        let mut limits = Vec::new();
        for i in 0..self.withdrawals.len() {
            let w = self.withdrawals[i];
            let source = sources.get(w.cell).copied().unwrap_or(0.0);
            if let Some(volume_rate) = self.limit_withdrawal(w, discharge, seconds, source) {
                limits.push(w.limit(volume_rate));
            }
        }
        limits
    }

    /// The same limit on the water a storage area takes back through its connection: the
    /// connection still reports, and its storage area still receives, the flow of the crest
    /// law. `faces` are the connection faces of this step's `add_connection_flow` calls. The
    /// limits returned let the solve count the inflow again at each outer iteration.
    pub(crate) fn limit_connection_withdrawals(
        &mut self,
        faces: &[(usize, f64)],
        discharge: &[f64],
        seconds: f64,
    ) -> Vec<VolumeLimit> {
        let mut limits: Vec<VolumeLimit> = Vec::new();
        for &(face, _) in faces {
            let FaceTerm::Flux { discharge: request } = self.terms[face] else {
                continue;
            };
            if limits.iter().any(|limit| limit.face == face) {
                continue;
            }
            let (cell, sign) = self.area.mesh.boundary_cell(face).unwrap();
            let withdrawal = Withdrawal {
                face,
                cell,
                sign,
                requested: request,
            };
            if let Some(volume_rate) = self.limit_withdrawal(withdrawal, discharge, seconds, 0.0) {
                self.connection_requests.push((face, request));
                limits.push(withdrawal.limit(volume_rate));
            }
        }
        limits
    }

    /// Cap one withdrawal. The cell's start-of-step volume per second with `source`, or `None`
    /// when the flow takes nothing out of the cell.
    fn limit_withdrawal(
        &mut self,
        w: Withdrawal,
        discharge: &[f64],
        seconds: f64,
        source: f64,
    ) -> Option<f64> {
        let area = self.area;
        let mesh = &area.mesh;
        let sign = f64::from(w.sign);
        let wanted = sign * w.requested;
        if wanted <= 0.0 {
            return None;
        }
        let stage = self.previous_stage[w.cell];
        let volume = crate::htab::cell_storage(
            area.tables.cell_volume.curve(w.cell),
            f64::from(mesh.cells[w.cell].surface_area),
            self.lowered
                .as_ref()
                .map_or(stage, |(beds, _)| beds.stored_stage(w.cell, stage)),
        )
        .0;
        let inflow = other_face_inflow(mesh, w.cell, w.face, discharge);
        let volume_rate = volume / seconds + source;
        let allowed = limited_withdrawal(wanted, volume_rate, inflow);
        if allowed != wanted {
            self.terms[w.face] = FaceTerm::Flux {
                discharge: sign * allowed,
            };
        }
        Some(volume_rate)
    }

    pub(crate) fn add_connection_flow(&mut self, face: usize, inflow_cfs: f64) {
        let (cell, sign) = self.area.mesh.boundary_cell(face).unwrap();
        let previous = match self.terms[face] {
            FaceTerm::Flux { discharge } => discharge,
            _ => 0.0,
        };
        self.terms[face] = FaceTerm::Flux {
            discharge: previous - f64::from(sign) * inflow_cfs,
        };
        self.flow_area[face] = self.section(face, self.previous_stage[cell]).0;
    }

    /// Add an explicit transfer across an interior face, positive from its first cell to its
    /// second. Native reports no velocity on such a face (same-mesh gate openings).
    pub(crate) fn add_interior_transfer(&mut self, face: usize, discharge: f64) {
        let previous = match self.terms[face] {
            FaceTerm::Flux { discharge } => discharge,
            _ => 0.0,
        };
        self.terms[face] = FaceTerm::Flux {
            discharge: previous + discharge,
        };
        self.blocks.touch(face);
        self.flow_area[face] = 0.0;
    }

    /// The signed section maps mesh discharge to headwater-to-tailwater output velocity.
    /// Physical areas, fluxes and Courant numbers keep the mesh convention.
    pub(crate) fn record_interior_weir_area(&mut self, face: usize, area: f64) {
        self.blocks.touch(face);
        self.flow_area[face] = area;
        self.weir_faces.resize(self.flow_area.len(), false);
        self.weir_faces[face] = true;
    }

    fn is_weir_face(&self, face: usize) -> bool {
        self.weir_faces.get(face) == Some(&true)
    }

    pub(crate) fn record_connection_velocities(
        &mut self,
        faces: impl IntoIterator<Item = usize>,
        discharge: &[f64],
        connection_areas: &[(usize, f32)],
    ) {
        let mut minimum_energy = 3.4e38_f32;
        for face in faces {
            // A limited withdrawal reports the velocity of the flow the crest law asked for.
            let discharge = self
                .connection_requests
                .iter()
                .find_map(|&(requested, flow)| (requested == face).then_some(flow))
                .unwrap_or(discharge[face]) as f32;
            if self.connection_slot[face] == NO_SLOT {
                self.connection_slot[face] = self.connection_velocities.len() as u32;
            }
            if discharge == 0.0 {
                self.connection_velocities.push((face, 0.0));
                continue;
            }
            let (cell, _) = self.area.mesh.boundary_cell(face).unwrap();
            let connection_area = connection_areas
                .iter()
                .find_map(|&(index, area)| (index == face).then_some(area));
            let velocity = connection_velocity(
                self.area,
                face,
                discharge,
                connection_area,
                self.previous_stage[cell] as f32,
                &mut minimum_energy,
            );
            self.connection_velocities.push((face, velocity));
        }
    }

    /// Report zero velocity on these connection faces, replacing any recorded value.
    pub(crate) fn zero_connection_velocities(&mut self, faces: impl IntoIterator<Item = usize>) {
        for face in faces {
            match self
                .connection_velocities
                .iter_mut()
                .find(|(f, _)| *f == face)
            {
                Some((_, velocity)) => *velocity = 0.0,
                None => self.connection_velocities.push((face, 0.0)),
            }
        }
    }

    /// The flow area these terms belong to.
    pub(crate) fn area(&self) -> &'a FlowArea {
        self.area
    }

    pub fn ghost_stage_at_face(&self, face: usize, physical_stage: f64) -> f64 {
        let elevation = match self.terms[face] {
            FaceTerm::Stage { elevation, .. } => elevation,
            _ => physical_stage,
        };
        elevation.max(f64::from(self.area.mesh.faces[face].minimum_elevation))
    }

    /// The faces of the stage-hydrograph lines that do not use their initial stage
    /// (`Use Initial Stage` False), ascending.
    ///
    /// On the first output row of a run that has taken no step, HEC-RAS 7.0.2 has not applied
    /// these lines yet: each face, and its ghost cell in the mesh water surface, reports the
    /// starting stage of its cell raised to the face invert, and the line the lowest of them. A
    /// reference plan holds this on all 102 faces of its three such lines (up to 63 ft below the
    /// hydrograph). Lines that use the initial stage report the hydrograph there, on
    /// diffusion-wave and SWE-ELM plans.
    pub(crate) fn unapplied_stage_faces(&self) -> Vec<usize> {
        let unapplied = |line: &&BoundaryLine| {
            matches!(
                line.kind,
                BoundaryKind::Stage {
                    use_initial_stage: false,
                    ..
                }
            )
        };
        let lines = self.boundaries.iter().filter(unapplied);
        let mut faces: Vec<usize> = lines
            .flat_map(|line| &line.faces)
            .map(|f| f.index)
            .collect();
        faces.sort_unstable();
        faces
    }

    pub fn velocity(&self, face: usize, discharge: f64) -> f64 {
        let area = self.flow_area[face].abs();
        if area > 0.0 { discharge / area } else { 0.0 }
    }

    pub(crate) fn output_velocity(
        &self,
        face: usize,
        discharge: f64,
        stage: &[f64],
        initial: bool,
    ) -> f32 {
        self.output_velocity_exact(face, discharge, stage, initial) as f32
    }

    /// The face velocity before the binary32 store: the binary64 quotient where the solver
    /// reports one, and the binary32 value (widened) where the report is formed in binary32.
    pub(crate) fn output_velocity_exact(
        &self,
        face: usize,
        discharge: f64,
        stage: &[f64],
        initial: bool,
    ) -> f64 {
        if let Some(&slot) = self.connection_slot.get(face)
            && slot != NO_SLOT
        {
            return f64::from(self.connection_velocities[slot as usize].1);
        }
        let area = self.flow_area[face];
        match self.terms[face] {
            FaceTerm::Stage { elevation, .. } if area > 0.0 && !initial => {
                // Main-run stage BC output divides rounded discharge by rounded area.
                let (cell, sign) = self.area.mesh.boundary_cell(face).unwrap();
                let discharge =
                    f64::from(sign) * self.stage_line_discharge(face, cell, stage[cell], elevation);
                f64::from(discharge as f32 / area as f32)
            }
            FaceTerm::Flux { .. } => match self.normal_depth_flow(face) {
                Some(flow) => f64::from(flow as f32 / area.max(1e-10) as f32),
                // A zero hydrograph has no velocity direction. Retain the sign of a dry
                // share on a flowing line (BaldEagle p18), and the signed solver flux.
                None if !initial && discharge == 0.0 && self.still_inflow_faces[face] => 0.0,
                None if discharge == 0.0 => f64::from(discharge as f32),
                None => self.velocity(face, discharge),
            },
            // Before the first sweep, even a wet interior face reports positive zero.
            FaceTerm::Interior { .. } if self.unramped_area_flow && discharge == 0.0 => 0.0,
            FaceTerm::Interior { .. } if area < 0.0 => discharge / area,
            FaceTerm::Interior { conductance } if conductance > 0.0 && discharge == 0.0 => -0.0,
            // The starting state reports a still closed face as +0; later rows keep the sign
            // (BaldEagle p18 Dam faces at the start, Upper face 630 at row 262).
            FaceTerm::Closed if initial => {
                f64::from(self.closed_boundary_velocity(face, stage) + 0.0)
            }
            FaceTerm::Closed => f64::from(self.closed_boundary_velocity(face, stage)),
            _ => self.velocity(face, discharge),
        }
    }

    /// The face flow area the solver holds for this face (a connection or crest table where the
    /// solver installed one), ft^2.
    pub(crate) fn output_face_area(&self, face: usize) -> f64 {
        self.flow_area[face].abs()
    }

    /// The `Face Flow` value of a face, cfs: the discharge the solver stored, reported through
    /// the same table the face velocity uses. A connection face carries the link flow the coupling
    /// booked on it (its face velocity is that flow over a structure-specific area), other faces
    /// the interior discharge, and boundary faces their boundary flow. On the starting row a
    /// stage-boundary face carries its flow at the section [`Self::starting_section`] gives.
    pub(crate) fn output_flow(
        &self,
        face: usize,
        discharge: f64,
        stage: &[f64],
        initial: bool,
        velocity: f32,
    ) -> f32 {
        if let Some(&slot) = self.connection_slot.get(face)
            && slot != NO_SLOT
        {
            // The link flow the coupling booked on this face; the face velocity of a connection
            // face is that flow over a structure-specific area, not over the table area.
            return discharge as f32;
        }
        match self.terms[face] {
            FaceTerm::Stage { elevation, .. } if self.flow_area[face] > 0.0 && !initial => {
                let (cell, sign) = self.area.mesh.boundary_cell(face).unwrap();
                (f64::from(sign) * self.stage_line_discharge(face, cell, stage[cell], elevation))
                    as f32
            }
            FaceTerm::Stage { elevation, .. } if initial && discharge != 0.0 => {
                self.starting_stage_flow(face, discharge, stage, elevation) as f32
            }
            FaceTerm::Flux { .. } => match self.normal_depth_flow(face) {
                Some(flow) => flow as f32,
                // A prescribed zero flow is written as +0, whichever way the face points:
                // adding +0 turns -0 into +0 and changes nothing else. Static-confirmed, ungraded.
                None => (discharge + 0.0) as f32,
            },
            FaceTerm::Interior { .. } if self.unramped_area_flow && discharge == 0.0 => 0.0,
            FaceTerm::Interior { conductance } if conductance > 0.0 && discharge == 0.0 => -0.0,
            FaceTerm::Closed => velocity * self.flow_area[face] as f32,
            _ => discharge as f32,
        }
    }

    /// The `Face Flow` of a stage-boundary face on the starting row. HEC-RAS 7.0.2 keeps the
    /// water-surface gradient of the boundary flow and takes the conveyance at the face's
    /// starting `Face Water Surface`, so the boundary flow (its own `Flow per Face`) is scaled by
    /// the ratio of the two conveyances. (SWE-ELM keeps the velocity and scales by the area.)
    fn starting_stage_flow(
        &self,
        face: usize,
        discharge: f64,
        stage: &[f64],
        elevation: f64,
    ) -> f64 {
        let (_, line, _) = self.section(face, elevation);
        match self.starting_section(face, stage) {
            Some((start, _, _)) if line > 0.0 => discharge * (self.section(face, start).1 / line),
            _ => discharge,
        }
    }

    /// The additional outputs' section of a perimeter face on the starting row: its stage, section
    /// and hydraulic radius. A stage-boundary face stands between its cell and the line
    /// ([`starting_stage_face`]), any other at its own cell ([`starting_perimeter_section`]).
    pub(crate) fn starting_section(
        &self,
        face: usize,
        stage: &[f64],
    ) -> Option<(f64, FaceHydraulics, f64)> {
        match self.terms[face] {
            FaceTerm::Stage { elevation, .. } => {
                let (cell, _) = self.area.mesh.boundary_cell(face)?;
                let start = starting_stage_face(self.area, face, stage[cell], elevation);
                let (section, radius) = table_section(self.area, face, start);
                Some((start, section, radius))
            }
            _ => starting_perimeter_section(self.area, face, stage),
        }
    }

    /// The `Face Water Surface` value of a face, ft: the stage the face area was taken at when
    /// the solver last updated its terms (`previous_stage` is the stage that update received). A
    /// stage boundary reports its elevation, a flow boundary its stored face stage floored at the
    /// face invert, and a normal-depth, closed or connection face the stage of its own cell at the
    /// start of the last step floored at the face invert. HEC-RAS 7.0.2 results of plan p18v
    /// (areas BaldEagleCr and Upper) agree with it; it is an assumption for p06. An interior face
    /// reports the bed-limited stage of its two cells.
    pub(crate) fn output_face_stage(&self, face: usize) -> f32 {
        self.output_face_stage_exact(face) as f32
    }

    /// Reference lines weight the section elevations before rounding the aggregate.
    pub(crate) fn output_face_stage_exact(&self, face: usize) -> f64 {
        self.section_stage(face, self.retained_faces.get(&face))
    }

    fn section_stage(&self, face: usize, retained: Option<&RetainedFace>) -> f64 {
        let mesh = &self.area.mesh;
        let geometry = &mesh.faces[face];
        let invert = f64::from(geometry.minimum_elevation);
        let boundary = mesh.boundary_cell(face);
        if let (Some(&slot), Some((cell, _))) = (self.connection_slot.get(face), boundary)
            && slot != NO_SLOT
        {
            return self.previous_stage[cell].max(invert);
        }
        match (self.terms[face], boundary) {
            (FaceTerm::Stage { elevation, .. }, _) => elevation.max(invert),
            (FaceTerm::Flux { .. }, Some((cell, _))) => {
                if self.normal_depth_flow(face).is_some() {
                    self.previous_stage[cell].max(invert)
                } else {
                    f64::from(self.flow_face_stages[face].max(geometry.minimum_elevation))
                }
            }
            (_, Some((cell, _))) => self.previous_stage[cell].max(invert),
            (_, None) => {
                if let Some(stage) = retained.and_then(|entry| entry.cut_stage) {
                    return stage;
                }
                let invert = self.cut_face(face).map_or(invert, CutFace::invert);
                self.interior_stage(face, &self.previous_stage, invert)
            }
        }
    }

    fn output_gradient_root(&self, face: usize, retained: Option<&RetainedFace>) -> f64 {
        retained.map_or_else(
            || self.gradients.gradient_root(&self.normal_gradient, face),
            |entry| entry.gradient_root,
        )
    }

    /// `Face Shear Stress` of every face, lb/ft², from the solver's own friction terms of the
    /// step: the face section at the `Face Water Surface` stage, its conveyance factor
    /// R^(2/3) / n' and the friction speed (that factor times the root of the face's water-surface
    /// gradient magnitude, floored as the solver floors it), with `velocity` the reported face
    /// velocity. A face whose section is dry, or has no roughness, has no shear. `starting` is the
    /// cell stage on the starting row, where a perimeter face takes
    /// [`Self::starting_section`].
    pub(crate) fn shear_stresses(
        &self,
        velocity: &[f64],
        gravity: f32,
        starting: Option<&[f64]>,
    ) -> Vec<f32> {
        (0..self.area.mesh.faces.len())
            .map(|face| {
                let retained = self.retained_faces.get(&face);
                let (h, radius) = starting
                    .and_then(|stage| self.starting_section(face, stage))
                    .map_or_else(
                        || {
                            let stage = self.section_stage(face, retained);
                            match self.cut_face(face) {
                                Some(cut) => cut.section(self.area, stage),
                                None => table_section(self.area, face, stage),
                            }
                        },
                        |(_, section, radius)| (section, radius),
                    );
                if h.area <= 0.0 || radius <= MINIMUM_FACE_RADIUS_FT || h.manning_n <= 0.0 {
                    return 0.0;
                }
                let conveyance = crate::native_pow::pow(radius, 2.0 / 3.0) / h.manning_n;
                let root = self.output_gradient_root(face, retained);
                let speed = conveyance * root.max(GRADIENT_ROOT_FLOOR);
                crate::additional_outputs::face_shear(
                    gravity,
                    radius,
                    conveyance,
                    speed,
                    velocity[face],
                )
            })
            .collect()
    }

    fn normal_depth_flow(&self, face: usize) -> Option<f64> {
        match self.normal_depth_slot.get(face) {
            Some(&slot) if slot != NO_SLOT => Some(self.normal_depth_flows[slot as usize].1),
            _ => None,
        }
    }

    pub(crate) fn with_theta(mut self, theta: f64) -> Self {
        self.theta = theta;
        self
    }

    /// The weighting factor of the step to come: the warm-up steps have their own.
    pub(crate) fn set_theta(&mut self, theta: f64) {
        self.theta = theta;
    }

    // The matrix uses the same imposed ordinate and pressure factor on both sides of
    // the step. Weight the two cell heads against that ordinate, even for a static line.
    fn stage_line_discharge(&self, face: usize, cell: usize, stage: f64, elevation: f64) -> f64 {
        let pressure = self.pressure[face];
        let inverse_distance = self.gradients[face].output_inverse_distance;
        pressure.factor
            * crate::dw::stage_difference(
                self.theta,
                self.previous_stage[cell] * inverse_distance,
                stage * inverse_distance,
                elevation * inverse_distance,
            )
    }

    /// Call `add` with each outward boundary volume of a step, ft³. Returns the withdrawn volume
    /// left out because `book_withdrawals` is off.
    pub(crate) fn visit_boundary_volume(
        &self,
        previous: &Step,
        current: &Step,
        sample_time: f64,
        step: crate::dw::StepControls,
        book_withdrawals: bool,
        mut add: impl FnMut(f64),
    ) -> f64 {
        let crate::dw::StepControls { seconds, theta, .. } = step;
        let mut unbooked = 0.0;
        for (line, &withdrawing) in self.boundaries.iter().zip(&self.withdrawing) {
            if let BoundaryKind::Flow { series, .. } = &line.kind {
                if withdrawing {
                    // Native (ND-2) books a withdrawal step nowhere: a 292k-cell watershed
                    // 0-6 h run reports an error of minus the withdrawn volume. The correction books the
                    // volume-limited flows actually taken as outflow.
                    let mut taken = 0.0;
                    for entry in &line.faces {
                        let (_, direction) = self.area.mesh.boundary_cell(entry.index).unwrap();
                        taken += f64::from(direction) * current.discharge[entry.index];
                    }
                    if book_withdrawals {
                        add(taken.abs() * seconds);
                    } else {
                        unbooked += taken.abs() * seconds;
                    }
                } else if self.moved_volumes {
                    // The faces' shares add up to the ordinate only to float32 rounding.
                    for entry in &line.faces {
                        let (_, direction) = self.area.mesh.boundary_cell(entry.index).unwrap();
                        add(f64::from(direction) * current.discharge[entry.index] * seconds);
                    }
                } else {
                    // Accounting uses the prescribed ordinate before splitting it among faces.
                    add(-series.at(sample_time) * seconds);
                }
                continue;
            }
            for entry in &line.faces {
                let face = entry.index;
                let (cell, direction) = self.area.mesh.boundary_cell(face).unwrap();
                let sign = f64::from(direction);
                let weighted = match self.terms[face] {
                    _ if self.moved_volumes => sign * current.discharge[face],
                    // Already weighted with this step's conductance. The previous
                    // discharge belongs to a different section and boundary stage.
                    FaceTerm::Stage { elevation, .. } => {
                        self.stage_line_discharge(face, cell, current.stage[cell], elevation)
                    }
                    _ => {
                        theta * (sign * current.discharge[face])
                            + (1.0 - theta) * sign * previous.discharge[face]
                    }
                };
                add(weighted * seconds);
            }
        }
        unbooked
    }

    /// A restart records the prescribed hydraulic split with the boundary-cell bed elevations.
    pub(crate) fn restart_boundary_output(
        &self,
        line_index: usize,
        stage: &[f64],
        discharge: &[f64],
        precipitation: bool,
        flow_row: FlowRow,
    ) -> (f32, Vec<[f32; 2]>) {
        let line = &self.boundaries[line_index];
        if !matches!(line.kind, BoundaryKind::Flow { .. }) {
            return self.boundary_output(
                line_index,
                stage,
                discharge,
                true,
                precipitation,
                flow_row,
            );
        }
        let mesh = &self.area.mesh;
        let samples: Vec<_> = line
            .faces
            .iter()
            .map(|entry| {
                let (cell, sign) = mesh.boundary_cell(entry.index).unwrap();
                let FaceTerm::Flux { discharge } = self.terms[entry.index] else {
                    unreachable!("flow hydrograph must prepare a flux at each face");
                };
                let inward = -discharge * f64::from(sign);
                [
                    mesh.cells[cell].minimum_elevation,
                    if inward == 0.0 { 0.0 } else { inward as f32 },
                ]
            })
            .collect();
        let line_stage = samples
            .iter()
            .map(|row| row[0])
            .fold(f32::INFINITY, f32::min);
        (line_stage, samples)
    }

    /// At time zero an unramped area has not discharged through its normal-depth outlets,
    /// even with water above the face invert (Chippewa_2D p02, 7.0.2). Only clear the
    /// reported flows. The first step computes its own boundary terms and reports.
    pub(crate) fn prepare_unramped_area_flow(&mut self) {
        self.unramped_area_flow = true;
        for (_, flow) in &mut self.normal_depth_flows {
            *flow = 0.0;
        }
    }

    /// On a skipped dry step after an IC ramp, the faces keep the ramp's velocity
    /// signs (Chippewa_2D p02, 6.6 and 7.0.2). The next update sets them afresh.
    pub(crate) fn retain_ramp_velocity_signs(&mut self) {
        self.still_inflow_faces.fill(false);
    }

    /// Whether boundary line `line_index` is a normal-depth line.
    pub(crate) fn is_normal_depth_line(&self, line_index: usize) -> bool {
        matches!(
            self.boundaries[line_index].kind,
            BoundaryKind::NormalDepth { .. }
        )
    }

    /// Write into `discharge` the faces of every imposed-flow line whose hydrograph starts
    /// away from zero: that start value, unramped, split over the line at `stage` as a step
    /// splits it. The forcing state does not change. Faces of other lines keep their value.
    pub(crate) fn unramped_start_flows(
        &self,
        stage: &[f64],
        discharge: &mut [f64],
    ) -> Result<(), String> {
        for (line_index, bc) in self.boundaries.iter().enumerate() {
            let BoundaryKind::Flow {
                series,
                energy_slope,
            } = &bc.kind
            else {
                continue;
            };
            let flow = sampled_flow(series, 0.0, 1.0, None);
            if flow == 0.0 || (flow < 0.0 && !self.unramped_area_flow) {
                continue;
            }
            let previous = self.flow_stages[line_index];
            distribute_flow(
                self.area,
                bc,
                flow,
                *energy_slope,
                previous,
                stage,
                |face| discharge[face.face] = face.discharge,
            )?;
        }
        Ok(())
    }

    /// First-row stages of imposed-flow, normal-depth and unapplied stage lines in an area that has taken no
    /// step: each face at its initial cell stage, before stage-line flooding (written into
    /// `samples`), and the line at its lowest face stage (returned). `None`, leaving `samples`
    /// alone, for any other line kind. Normal-depth faces report the pool level floored
    /// at their inverts, with no discharge.
    ///
    /// A stage line that does not use its initial stage is not applied yet either: its faces
    /// report the cell stage raised to the face invert ([`Self::unapplied_stage_faces`]).
    ///
    /// HEC-RAS 7.0.2 BaldEagle p06 (no warm-up steps) holds Upstream Inflow row 0 this way, and so
    /// does a rain-on-grid plan with no warm-up steps and no ramp whose inflow line starts dry
    /// (its faces report their dry cells' stages, below the face inverts). The same rule on
    /// another plan without warm-up steps is an assumption. Chippewa_2D (7.0.2, no ramp)
    /// reports the authored pool at these faces even when a stage boundary has already raised
    /// the physical cells above that level. The cell bed still sets the lower bound.
    pub(crate) fn unstepped_line_stages(
        &self,
        line_index: usize,
        stage: &[f64],
        initial: InitialFaces,
        samples: &mut [[f32; 2]],
    ) -> Option<f32> {
        let mesh = &self.area.mesh;
        // An initially dry normal-depth line has no applied flow yet. An initial stage
        // elsewhere may already have flooded its cells (a 1.13M-cell estuary plan).
        if self.is_normal_depth_line(line_index) {
            let level = match initial {
                InitialFaces::Dry => f32::NEG_INFINITY,
                InitialFaces::Pool(level) if self.unramped_area_flow => level,
                _ => return None,
            };
            for (row, entry) in samples.iter_mut().zip(&self.boundaries[line_index].faces) {
                *row = [level.max(mesh.faces[entry.index].minimum_elevation), 0.0];
            }
            return Some(lowest_stage(samples));
        }
        let line = &self.boundaries[line_index];
        if let BoundaryKind::Stage {
            use_initial_stage: false,
            ..
        } = line.kind
        {
            for (row, entry) in samples.iter_mut().zip(&line.faces) {
                let (cell, _) = mesh.boundary_cell(entry.index).unwrap();
                row[0] = (stage[cell] as f32).max(mesh.faces[entry.index].minimum_elevation);
            }
            return Some(lowest_stage(samples));
        }
        self.flow_line_stages_at(line_index, samples, |face| {
            let (cell, _) = mesh.boundary_cell(face).unwrap();
            match initial {
                InitialFaces::Pool(level) => level.max(mesh.cells[cell].minimum_elevation),
                // An initially dry cell has not yet received the stage-line flood on
                // this row, even when its first reported water surface already has.
                InitialFaces::Dry => mesh.cells[cell].minimum_elevation,
                InitialFaces::State => stage[cell] as f32,
            }
        })
    }

    /// The stages of a flow-hydrograph line on the first output row of a prior-water-surface
    /// start: each face at `face_stage` of its index (written into `samples`), and the line at
    /// its lowest face stage (returned). Only the unramped area rain start also uses
    /// this rule for a prescribed withdrawal.
    pub(crate) fn flow_line_stages_at(
        &self,
        line_index: usize,
        samples: &mut [[f32; 2]],
        face_stage: impl Fn(usize) -> f32,
    ) -> Option<f32> {
        let line = &self.boundaries[line_index];
        if !matches!(&line.kind, BoundaryKind::Flow { .. })
            || (self.withdrawing[line_index] && !self.unramped_area_flow)
        {
            return None;
        }
        for (row, entry) in samples.iter_mut().zip(&line.faces) {
            row[0] = face_stage(entry.index);
        }
        Some(lowest_stage(samples))
    }

    /// The `initial` flag reports stage-driven lines from the state's own face discharge;
    /// `flow_row` sets how imposed-flow lines report this row.
    /// `precipitation` is native's per-area flag: the plan holds a `Precipitation` group. It
    /// selects the normal-depth line stage gate ([`normal_depth_line_stage`]).
    pub(crate) fn boundary_output(
        &self,
        line_index: usize,
        stage: &[f64],
        discharge: &[f64],
        initial: bool,
        precipitation: bool,
        flow_row: FlowRow,
    ) -> (f32, Vec<[f32; 2]>) {
        let line = &self.boundaries[line_index];
        let mesh = &self.area.mesh;
        let flow_report = |outward: f64| {
            let flow = match flow_row {
                FlowRow::Zero => 0.0,
                FlowRow::Start {
                    dry_face_positive: true,
                } if outward == 0.0
                    && !(self.unramped_area_flow && self.withdrawing[line_index]) =>
                {
                    0.0
                }
                _ if outward == 0.0 => -0.0,
                _ => -outward,
            };
            flow as f32
        };
        // A withdrawal reports the volume-limited flow only when the requested line total is
        // negative; otherwise it reports the request.
        let requested = |face: usize| {
            self.withdrawals
                .iter()
                .find(|w| w.face == face)
                .map(|w| w.requested * f64::from(w.sign))
        };
        let limited = self.withdrawing[line_index]
            && line_total(
                line.faces
                    .iter()
                    .filter_map(|entry| requested(entry.index).map(flow_report)),
            ) < 0.0;
        // A line with zero flow reports each face's ghost stage: the start-of-step cell stage
        // floored at the face invert. The stored per-face stage stays as it is for the drop of a
        // face that has carried water (HEC-RAS 7.0.2, Cummins2D peak burst: 11 zero-flow lines).
        // The row after warm-up steps follows the last of them (a 138,005-cell plan, 100
        // connection warm-up steps on a line that starts at zero).
        let zero_flow = matches!(
            flow_row,
            FlowRow::Later
                | FlowRow::DryStep
                | FlowRow::Start {
                    dry_face_positive: false
                }
        ) && !self.withdrawing[line_index]
            && line.faces.iter().all(|entry| {
                matches!(self.terms[entry.index], FaceTerm::Flux { discharge } if discharge == 0.0)
            });
        let samples: Vec<_> = line
            .faces
            .iter()
            .map(|entry| {
                let face = entry.index;
                let (cell, sign) = mesh.boundary_cell(face).unwrap();
                let outward = discharge[face] * f64::from(sign);
                match self.terms[face] {
                    FaceTerm::Stage { elevation, .. } => {
                        let native = !initial && !self.moved_volumes;
                        let flow = if native && self.flow_area[face] > 0.0 {
                            self.stage_line_discharge(face, cell, stage[cell], elevation)
                        } else {
                            outward
                        };
                        [
                            elevation as f32,
                            if flow == 0.0 { 0.0 } else { flow as f32 },
                        ]
                    }
                    FaceTerm::Flux { .. } if matches!(&line.kind, BoundaryKind::Flow { .. }) => {
                        let flow = match requested(face) {
                            None if zero_flow && flow_row == FlowRow::DryStep && outward == 0.0 => {
                                0.0
                            }
                            Some(requested) if !limited && !self.moved_volumes => {
                                flow_report(requested)
                            }
                            _ => flow_report(outward),
                        };
                        // The stored per-face stage is floored at the face invert.
                        let invert = mesh.faces[face].minimum_elevation;
                        let elevation = if zero_flow {
                            self.previous_stage[cell] as f32
                        } else {
                            self.flow_face_stages[face]
                        };
                        [elevation.max(invert), flow]
                    }
                    FaceTerm::Flux { .. }
                        if matches!(&line.kind, BoundaryKind::NormalDepth { .. }) =>
                    {
                        // The outflow uses the section from the start of the step.
                        let invert = mesh.faces[face].minimum_elevation;
                        let asked = self.normal_depth_flow(face).unwrap() * f64::from(sign);
                        let elevation = if asked == 0.0 {
                            invert
                        } else {
                            (self.previous_stage[cell] as f32).max(invert)
                        };
                        let flow = if self.moved_volumes && !initial {
                            outward
                        } else {
                            asked
                        };
                        [elevation, flow as f32]
                    }
                    _ => [stage[cell] as f32, outward as f32],
                }
            })
            .collect();
        let stage = match &line.kind {
            BoundaryKind::Stage { .. } => samples[0][0],
            BoundaryKind::Flow { .. } => flow_line_stage(&samples),
            BoundaryKind::NormalDepth { .. } => normal_depth_line_stage(&samples, precipitation),
        };
        (stage, samples)
    }

    fn closed_boundary_velocity(&self, face: usize, stage: &[f64]) -> f32 {
        self.closed_boundary_velocity_f64(face, stage) as f32
    }

    fn closed_boundary_velocity_f64(&self, face: usize, stage: &[f64]) -> f64 {
        let Some((cell, sign)) = self.area.mesh.boundary_cell(face) else {
            return 0.0;
        };
        let invert = f64::from(self.area.mesh.faces[face].minimum_elevation);
        let previous = self.previous_stage[cell];
        if previous <= invert {
            return 0.0;
        }
        let (area, conveyance, radius) = self.section(face, previous);
        if area <= 0.0 || radius <= MINIMUM_FACE_RADIUS_FT {
            return 0.0;
        }
        // The solved ghost follows the physical stage with a floor at the face invert.
        // A face can carry a small diagnostic velocity on the step it dries.
        let current = stage[cell];
        let ghost = current.max(invert);
        let difference = if sign > 0 {
            ghost - current
        } else {
            current - ghost
        };
        let geometry = &self.gradients[face];
        let root = self
            .output_gradient_root(face, self.retained_faces.get(&face))
            .max(GRADIENT_ROOT_FLOOR);
        let flow = -(conveyance / root) * geometry.inverse_distance * difference;
        flow / area
    }

    /// The face velocity of [`crate::assumed_rules::COURANT_VELOCITY_ENV`] for a step that
    /// ended at `stage`. It differs from [`Self::velocity`] on perimeter faces only: a closed
    /// face carries a velocity while its cell drains below the face invert, a normal-depth
    /// face uses its normal-depth flow, and another imposed flow uses the binary32 velocity.
    fn courant_velocity(&self, face: usize, discharge: f64, stage: Option<&[f64]>) -> f64 {
        if self.is_weir_face(face) {
            return 0.0;
        }
        let Some(stage) = stage else {
            return self.velocity(face, discharge);
        };
        if self.area.mesh.boundary_cell(face).is_none() || self.connection_slot[face] != NO_SLOT {
            return self.velocity(face, discharge);
        }
        match self.terms[face] {
            FaceTerm::Closed => self.closed_boundary_velocity_f64(face, stage),
            FaceTerm::Flux { .. } => match self.normal_depth_flow(face) {
                Some(flow) => flow / self.flow_area[face].max(1e-10),
                None => f64::from(self.velocity(face, discharge) as f32),
            },
            _ => self.velocity(face, discharge),
        }
    }

    /// Inverse projected distance between hydraulic cell centers, 1/ft (`1 / dx_f`).
    pub(crate) fn inverse_distance(&self, face: usize) -> f64 {
        self.gradients[face].inverse_distance
    }

    /// The largest face Courant number of a step and its face (`None` when every face is dry).
    pub fn maximum_courant_face(&self, seconds: f64, discharge: &[f64]) -> (f64, Option<usize>) {
        self.visit_face_courants(seconds, discharge, None, 1.0, |_, _| {})
    }

    /// Visit every face Courant number (|velocity| x step x inverse spacing, times `scale`)
    /// and return the largest with its face (`None` when every face is dry). `stage`, the
    /// stage the step ended at, is given when
    /// [`crate::assumed_rules::COURANT_VELOCITY_ENV`] is on.
    pub fn visit_face_courants(
        &self,
        seconds: f64,
        discharge: &[f64],
        stage: Option<&[f64]>,
        scale: f64,
        mut visit: impl FnMut(usize, f64),
    ) -> (f64, Option<usize>) {
        let _p = crate::prof::phase("model.courant");
        let mut best = (0.0, None);
        for (i, &q) in discharge.iter().enumerate() {
            let velocity = self.courant_velocity(i, q, stage);
            let courant = velocity.abs() * seconds * self.gradients[i].inverse_distance * scale;
            visit(i, courant);
            if courant > best.0 {
                best = (courant, Some(i));
            }
        }
        best
    }

    /// [`Self::visit_face_courants`] with a visit that updates only the face's own entries of
    /// `values` and `days`, so the faces run in parallel on the worker pool. Each part keeps
    /// its first largest number and the parts join in face order, which is the serial result.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub(crate) fn update_face_courants(
        &self,
        seconds: f64,
        discharge: &[f64],
        stage: Option<&[f64]>,
        scale: f64,
        values: &mut [f32],
        days: &mut [f32],
        update: impl Fn(&mut f32, &mut f32, f64) + Sync,
    ) -> (f64, Option<usize>) {
        let Some(pool) = crate::par::pool_for(
            self.workers(),
            discharge.len(),
            crate::par::Cost::DiffusionStep,
        ) else {
            return self.visit_face_courants(seconds, discharge, stage, scale, |face, courant| {
                update(&mut values[face], &mut days[face], courant);
            });
        };
        let _p = crate::prof::phase("model.courant");
        let run = run_length(pool, discharge.len());
        let mut best = vec![(0.0, None); discharge.len().div_ceil(run)];
        let parts = values[..discharge.len()]
            .chunks_mut(run)
            .zip(days[..discharge.len()].chunks_mut(run))
            .zip(best.iter_mut())
            .enumerate();
        run_parts(pool, parts, |(part, ((values, days), best))| {
            let first = part * run;
            for (offset, (value, day)) in values.iter_mut().zip(days).enumerate() {
                let i = first + offset;
                let q = discharge[i];
                let velocity = self.courant_velocity(i, q, stage);
                let courant = velocity.abs() * seconds * self.gradients[i].inverse_distance * scale;
                update(value, day, courant);
                if courant > best.0 {
                    *best = (courant, Some(i));
                }
            }
        });
        best.into_iter().fold(
            (0.0, None),
            |total, part| {
                if part.0 > total.0 { part } else { total }
            },
        )
    }

    pub fn maximum_courant(&self, seconds: f64, discharge: &[f64]) -> f64 {
        discharge
            .iter()
            .enumerate()
            .map(|(i, &q)| self.velocity(i, q).abs() * seconds * self.gradients[i].inverse_distance)
            .fold(0.0, f64::max)
    }
}

pub(crate) fn sampled_flow(
    series: &Hydrograph,
    seconds: f64,
    multiplier: f64,
    warmup_ramp: Option<f32>,
) -> f64 {
    let flow = series.at(seconds);
    match warmup_ramp {
        Some(weight) => f64::from(flow as f32 * weight),
        None => flow * multiplier,
    }
}

pub(crate) fn sampled_stage(
    series: &Hydrograph,
    seconds: f64,
    use_initial_stage: bool,
    warmup_ramp: Option<f32>,
) -> f64 {
    let elevation = series.at(seconds);
    if let (Some(weight), true) = (warmup_ramp, use_initial_stage) {
        let initial = series.at(0.0) as f32;
        f64::from((1.0 - weight) * initial + weight * elevation as f32)
    } else {
        elevation
    }
}

/// Line flow of a boundary: the float32 sum of the per-face flows in line order, from +0.
pub(crate) fn line_total(flows: impl IntoIterator<Item = f32>) -> f32 {
    flows.into_iter().fold(0.0_f32, |total, flow| total + flow)
}

/// Native line stage of a flow-hydrograph boundary from its per-face `[stage, flow]` rows.
/// With a line flow above 1e-4 the stage is the flow-weighted mean above the lowest per-face
/// stage; otherwise it is that lowest stage.
pub(crate) fn flow_line_stage(samples: &[[f32; 2]]) -> f32 {
    let lowest = samples
        .iter()
        .map(|row| row[0])
        .fold(f32::INFINITY, f32::min);
    let flow = line_total(samples.iter().map(|row| row[1]));
    if flow > 1e-4_f32 {
        let mut weighted = 0.0_f64;
        for &[stage, discharge] in samples {
            weighted += f64::from((stage - lowest) * discharge);
        }
        lowest + (weighted / f64::from(flow)) as f32
    } else {
        lowest
    }
}

/// The lowest face stage of a line's `[stage, flow]` rows.
fn lowest_stage(samples: &[[f32; 2]]) -> f32 {
    samples
        .iter()
        .map(|row| row[0])
        .fold(f32::INFINITY, f32::min)
}

/// Native line stage of a normal-depth boundary from its per-face `[stage, flow]` rows, in the
/// order native writes the per-face columns (HEC-RAS 7.0.2).
///
/// The default is the float32 minimum of the per-face stages, dry faces included. The
/// flow-weighted mean (float64 sums in face order, rounded once to float32) replaces it when the
/// sum of absolute face flows is above 1e-5 cfs and the gate is true. Without precipitation the
/// gate is always true. With precipitation it is [`last_face_gate`] of the LAST face in the
/// list, whatever its stage relative to the other faces.
pub(crate) fn normal_depth_line_stage(samples: &[[f32; 2]], precipitation: bool) -> f32 {
    let lowest = samples
        .iter()
        .map(|row| row[0])
        .fold(f32::INFINITY, f32::min);
    let flow = samples.iter().map(|v| f64::from(v[1].abs())).sum::<f64>();
    let gate = !precipitation
        || samples
            .last()
            .is_some_and(|&[stage, discharge]| last_face_gate(lowest, stage, discharge));
    if gate && flow > f64::from(1e-5_f32) {
        let weighted = samples
            .iter()
            .map(|&[stage, discharge]| f64::from(stage) * f64::from(discharge.abs()))
            .sum::<f64>();
        (weighted / flow) as f32
    } else {
        lowest
    }
}

/// Native's stage-band test of a normal-depth line's last face in an area with precipitation:
/// the higher the face stands above the line's lowest stage, the larger the absolute face flow
/// it needs. Each band edge is a float32 sum `lowest + edge`, compared inclusively with the face
/// stage in float64; each flow threshold is compared in float64 (float32 constants widened).
///
/// Only the 10 ft edge has been seen in a native (the BaldEagleDamBrk p03 fixture with its gate
/// group removed and its breach off, where the last face carries no flow). The 0.01, 0.1, 1 and
/// 5 cfs thresholds, and with them the 20, 30 and 50 ft edges, are assumptions not yet confirmed
/// by a HEC-RAS run.
fn last_face_gate(lowest: f32, stage: f32, discharge: f32) -> bool {
    let stage = f64::from(stage);
    let flow = f64::from(discharge.abs());
    let within = |edge: f32| stage <= f64::from(lowest + edge);
    if within(10.0) {
        true
    } else if within(20.0) {
        flow >= f64::from(0.01_f32)
    } else if within(30.0) {
        flow >= f64::from(0.1_f32)
    } else if within(50.0) {
        flow >= 1.0
    } else {
        flow >= 5.0
    }
}

/// Whether the written line stage of this row rests on the part of [`last_face_gate`] that no
/// HEC-RAS run has confirmed. That is the case with precipitation, a flowing line (summed
/// absolute face flow above 1e-5 cfs) and a last face more than 10 ft above the lowest stage that
/// carries flow: a flow threshold, picked by the 20, 30 and 50 ft bands, then chooses between the
/// lowest stage and a flow-weighted mean that differs from it. A dry last face above 10 ft is not
/// counted, because every threshold leaves the gate false there.
pub(crate) fn line_stage_rests_on_assumption(samples: &[[f32; 2]], precipitation: bool) -> bool {
    let Some(&[last_stage, last_flow]) = samples.last() else {
        return false;
    };
    let lowest = samples
        .iter()
        .map(|row| row[0])
        .fold(f32::INFINITY, f32::min);
    let flow = samples.iter().map(|v| f64::from(v[1].abs())).sum::<f64>();
    if !precipitation
        || flow <= f64::from(1e-5_f32)
        || f64::from(last_stage) <= f64::from(lowest + 10.0)
        || last_flow == 0.0
    {
        return false;
    }
    let weighted = samples
        .iter()
        .map(|&[stage, discharge]| f64::from(stage) * f64::from(discharge.abs()))
        .sum::<f64>();
    (weighted / flow) as f32 != lowest
}

/// The additional outputs' section of a perimeter face on the starting row: HEC-RAS 7.0.2 reports
/// `Face Water Surface` at the stage of the face's own cell floored at the face invert, and takes
/// `Face Shear Stress` from that section. Graded on flow boundaries and closed faces; a
/// normal-depth face takes the same rule by assumption, and a stage-boundary face has
/// [`starting_stage_face`]. Returns the stage and its section and hydraulic radius; `None` for an
/// interior face.
pub(crate) fn starting_perimeter_section(
    area: &FlowArea,
    face: usize,
    stage: &[f64],
) -> Option<(f64, FaceHydraulics, f64)> {
    let (cell, _) = area.mesh.boundary_cell(face)?;
    let stage = stage[cell].max(f64::from(area.mesh.faces[face].minimum_elevation));
    let (section, radius) = table_section(area, face, stage);
    Some((stage, section, radius))
}

/// The starting-row `Face Water Surface` of a stage-boundary face, from the stage of its cell and
/// of the boundary line (floored at the face invert, as the ghost cell holds it).
///
/// Where the cell stands above the line, the face takes the bed-limited stage of an interior face
/// ([`face_stage_over_step`]) with two differences: the bed step is the cell's highest table
/// elevation less the face invert, and a ghost cell on the face's second side counts as low as
/// the line stage mirrored about the cell stage. Otherwise it takes the line stage. Three HEC-RAS
/// 7.0.2 references of Chippewa_2D p02 (two diffusion wave, one SWE-ELM) hold it on all their
/// perimeter faces to float32 rounding. The rule set 6.6 friction section is the same formula. A
/// ghost cell on the first side, and a line above its cell, are not in those references.
pub(crate) fn starting_stage_face(
    area: &FlowArea,
    face: usize,
    cell_stage: f64,
    line_stage: f64,
) -> f64 {
    let geometry = &area.mesh.faces[face];
    let invert = f64::from(geometry.minimum_elevation);
    let ghost = line_stage.max(invert);
    let Some((cell, _)) = area.mesh.boundary_cell(face) else {
        return ghost;
    };
    if cell_stage <= ghost {
        return ghost;
    }
    let lower = if geometry.cells[0] == cell {
        ghost - (cell_stage - ghost)
    } else {
        ghost
    };
    let bed = f64::from(area.mesh.cells[cell].minimum_elevation);
    let top = area.tables.cell_volume.curve(cell).last();
    let step = top.map_or(0.0, |row| f64::from(row[0]) - invert);
    face_stage_over_step([cell_stage, lower], bed, step, invert)
}

pub(crate) fn table_section(area: &FlowArea, face: usize, stage: f64) -> (FaceHydraulics, f64) {
    let geom = &area.mesh.faces[face];
    let curve = area.tables.face_area.curve(face);
    let length = f64::from(geom.length);
    if crate::tuning::switches().face_memo && !stage.is_nan() {
        area.tables.face_memo.get_or(face, stage, |bracket| {
            face_section_hinted(curve, length, stage, MANNING_ENGLISH_SCALE, bracket)
        })
    } else {
        face_section(curve, length, stage, MANNING_ENGLISH_SCALE)
    }
}

fn section_with_exponent(
    area: &FlowArea,
    face: usize,
    stage: f64,
    exponent: f64,
) -> (f64, f64, f64) {
    conveyance_of(table_section(area, face, stage), exponent)
}

/// Area, conveyance and hydraulic radius of a face section.
fn conveyance_of((h, radius): (FaceHydraulics, f64), exponent: f64) -> (f64, f64, f64) {
    let conveyance = if h.area <= 0.0 || radius <= 0.0 || h.manning_n <= 0.0 {
        0.0
    } else {
        (crate::native_pow::pow(radius, exponent) / h.manning_n) * h.area
    };
    (h.area, conveyance, radius)
}

/// One face of a flow-hydrograph line after the split.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FlowFace {
    pub face: usize,
    /// Signed flow in the stored face-normal direction.
    pub discharge: f64,
    /// Face area at the evaluation elevation, zero where the split sets no velocity.
    pub area: f64,
    /// The elevation the face conveyance was evaluated at.
    pub elevation: f64,
    /// The per-face stage to store, or `None` to keep the stored one.
    pub stage: Option<f32>,
}

/// The square root of the energy slope, from the loaded library's `powf` when `library_powf`.
fn root_of_slope(slope: f32, library_powf: bool) -> f32 {
    if library_powf {
        crate::native_pow::half_power32(slope)
    } else {
        slope.sqrt()
    }
}

/// Split a signed line hydrograph over its faces (native rules R1-R4).
///
/// * Positive flow: a Manning stage from the flow, retained as the next first guess. Each face
///   weighs `fraction * K` at that stage.
/// * Negative flow (withdrawal): no stage search and no change to the saved stage. Each face
///   weighs `fraction * K` at the start-of-step water surface of its own cell. The per-face
///   stage reports the face invert.
/// * Zero flow: every face carries zero; the saved and per-face stages are left untouched.
/// * An energy slope of zero has no Manning stage: a positive flow is split equally, as below,
///   and the saved stage stays (HEC-RAS 7.0.2, USGS Millstone p08 on SWE-ELM: 487 cfs over 17
///   faces, 28.647 cfs each, the faces reporting their inverts).
/// * A weight total of zero or less splits the flow equally, `float32(1/N)`, over all N faces
///   of the line and sets no per-face velocity or stage.
pub(crate) fn distribute_flow(
    area: &FlowArea,
    line: &BoundaryLine,
    flow: f64,
    slope: f64,
    previous: Option<f32>,
    cell_stage: &[f64],
    mut set_face: impl FnMut(FlowFace),
) -> Result<Option<f32>, String> {
    let mesh = &area.mesh;
    let bottom = line
        .faces
        .iter()
        .map(|f| f64::from(mesh.faces[f.index].minimum_elevation))
        .fold(f64::INFINITY, f64::min);
    let section =
        |face, stage| section_with_exponent(area, face, stage, f64::from(2.0_f32 / 3.0_f32));
    if flow == 0.0 {
        for face in &line.faces {
            let (_, sign) = mesh.boundary_cell(face.index).unwrap();
            set_face(FlowFace {
                face: face.index,
                discharge: -f64::from(sign) * f64::from(0.0_f32),
                area: section(face.index, bottom).0,
                elevation: bottom,
                stage: None,
            });
        }
        return Ok(previous);
    }
    let (line_stage, next) = if flow > 0.0 && slope == 0.0 {
        // No face has a section at the lowest invert, so the weights below are all zero.
        (Some(bottom), previous)
    } else if flow > 0.0 {
        let library_powf = crate::rule_switches::switches().face_split_intel_powf;
        let root = root_of_slope(slope as f32, library_powf);
        let target = f64::from(flow.abs() as f32 / root);
        let capacity = |z| {
            line.faces
                .iter()
                .map(|f| f.fraction * section(f.index, z).1)
                .sum::<f64>()
        };
        let stage = flow_stage(bottom, previous, target, capacity)
            .ok_or_else(|| format!("BC line {:?}: no Manning stage for {flow} cfs", line.name))?;
        (Some(f64::from(stage)), Some(stage))
    } else {
        (None, previous)
    };
    let mut evaluated = Vec::with_capacity(line.faces.len());
    let mut total = 0.0;
    for face in &line.faces {
        let (cell, sign) = mesh.boundary_cell(face.index).unwrap();
        let elevation = match line_stage {
            Some(stage) => stage,
            None => *cell_stage.get(cell).ok_or_else(|| {
                format!(
                    "BC line {:?}: a withdrawal needs the boundary cell stages",
                    line.name
                )
            })?,
        };
        let (face_area, conveyance, _) = section(face.index, elevation);
        let weight = face.fraction * conveyance;
        total += weight;
        evaluated.push((face.index, sign, elevation, face_area, weight));
    }
    let equal = if total > 0.0 {
        None
    } else {
        Some((1.0 / line.faces.len() as f64) as f32)
    };
    for (face, sign, elevation, face_area, weight) in evaluated {
        let share = equal.unwrap_or_else(|| (weight / total).clamp(0.0, 1.0) as f32);
        let discharge = -f64::from(sign) * f64::from(flow as f32 * share);
        let invert = mesh.faces[face].minimum_elevation;
        let stage = match line_stage {
            _ if equal.is_some() && flow > 0.0 => None,
            Some(stage) => (stage > f64::from(invert)).then_some(stage as f32),
            None => Some(invert),
        };
        // The fraction weights the discharge split. Velocity uses the full face area.
        set_face(FlowFace {
            face,
            discharge,
            area: match equal {
                _ if flow < 0.0 => face_area.max(MINIMUM_WITHDRAWAL_AREA),
                Some(_) => 0.0,
                None => face_area,
            },
            elevation,
            stage,
        });
    }
    Ok(next)
}

fn flow_stage(
    bottom: f64,
    previous: Option<f32>,
    target: f64,
    capacity: impl Fn(f64) -> f64,
) -> Option<f32> {
    let tolerance = f64::from((target * f64::from(0.001_f32)) as f32);
    let increment = f64::from(0.005_f32 * 0.99_f32);
    let mut low = (bottom as f32, 0.0_f32);
    let mut high = None;
    let mut stage = bottom + 1.0;

    if let Some(saved) = previous.filter(|&z| f64::from(z) > bottom) {
        let have = capacity(f64::from(saved));
        if (have - target).abs() <= tolerance {
            return Some(saved);
        }
        if have > target {
            high = Some((saved, have as f32));
        } else {
            low = (saved, have as f32);
            stage = f64::from(saved) + increment;
        }
    }

    for attempt in 1..=101 {
        if high.is_some() {
            break;
        }
        let have = capacity(stage);
        if (have - target).abs() <= tolerance {
            return Some(stage as f32);
        }
        if have > target {
            high = Some((stage as f32, have as f32));
        } else {
            low = (stage as f32, have as f32);
        }
        if let Some(high) = high {
            if high.0 - low.0 <= 0.005 {
                return Some((high.0 + low.0) * 0.5);
            }
            break;
        }
        let depth = (stage - bottom) as f32;
        stage = if attempt < 8 && have >= 0.5 * target {
            let factor = if attempt < 4 { 1.01_f32 } else { 1.10_f32 };
            bottom + (target / have) * f64::from(factor) * f64::from(depth)
        } else {
            bottom + f64::from(2.0 * (depth + 1.0))
        };
    }

    let mut high = high?;
    let interpolate = |low: (f32, f32), high: (f32, f32)| {
        if high.1 == low.1 {
            (high.0 + low.0) * 0.5
        } else {
            low.0 + (low.1 - target as f32) * (low.0 - high.0) / (high.1 - low.1)
        }
    };
    stage = f64::from(interpolate(low, high));
    let mut below = 0;
    let mut above = 0;
    for attempt in 1..=101 {
        let have = capacity(stage);
        if (have - target).abs() <= tolerance {
            return Some(stage as f32);
        }
        if have > target {
            high = (stage as f32, have as f32);
            above += 1;
            below = 0;
        } else {
            low = (stage as f32, have as f32);
            below += 1;
            above = 0;
        }
        if high.0 - low.0 <= 0.005 {
            return Some(interpolate(low, high));
        }
        stage = f64::from(if above > 8 {
            0.1 * high.0 + 0.9 * low.0
        } else if below > 8 {
            0.9 * high.0 + 0.1 * low.0
        } else if above > 4 {
            0.3 * high.0 + 0.7 * low.0
        } else if below > 4 {
            0.7 * high.0 + 0.3 * low.0
        } else if attempt % 2 == 0 {
            interpolate(low, high)
        } else {
            (high.0 + low.0) * 0.5
        });
    }
    None
}

/// Diffusion-wave face water surface. Equal stages give the stage itself: native then takes
/// the lower-invert cell as the upper one, which leaves no bed step (BaldEagle p18 flat pool).
pub(crate) fn interior_face_stage(stage: [f64; 2], invert: [f64; 2], face_invert: f64) -> f64 {
    if stage[0] == stage[1] {
        return stage[0];
    }
    bed_limited_face_stage(stage, invert, face_invert)
}

/// SWE-ELM face water surface: equal stages take the first cell as the upper one (the rule
/// SWE Chippewa p02 and BaldEagle p19 were qualified with).
pub(crate) fn swe_interior_face_stage(stage: [f64; 2], invert: [f64; 2], face_invert: f64) -> f64 {
    bed_limited_face_stage(stage, invert, face_invert)
}

fn bed_limited_face_stage(stage: [f64; 2], invert: [f64; 2], face_invert: f64) -> f64 {
    let [high, low] = if stage[0] >= stage[1] { [0, 1] } else { [1, 0] };
    face_stage_over_step(
        [stage[high], stage[low]],
        invert[high],
        invert[high] - invert[low],
        face_invert,
    )
}

/// The face water surface from the `[upper, lower]` cell stages, the bed of the upper cell and
/// the drop from it to the lower cell's bed.
pub(crate) fn face_stage_over_step(
    [upper, lower]: [f64; 2],
    bed: f64,
    bed_difference: f64,
    face_invert: f64,
) -> f64 {
    let depth = upper - bed;
    let transition = bed_difference + bed_difference;
    if bed_difference <= 0.0 || upper <= face_invert || depth >= transition {
        return upper;
    }
    let base = face_invert.max(lower);
    let base_depth = base - bed;
    let limited = base + (depth * depth - base_depth * base_depth) / transition;
    let interpolated = if depth > bed_difference {
        ((transition - depth) * limited + (depth - bed_difference) * upper) / bed_difference
    } else {
        limited
    };
    upper.min(interpolated)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::boundary::BoundaryFace;
    use crate::htab::{FaceMemo, HydraulicTables, Tables};
    use crate::mesh::{Cell, Face, Mesh, OrientedFace};

    #[test]
    fn prescribed_structure_flow_is_added_after_pressure_preparation() {
        let area = two_cell_area();
        let mut forcing = FaceForcing::new(&area, &[]).unwrap();
        let stage = [104.0, 103.0];
        forcing.update(&stage, 0.0, 1.0).unwrap();
        assert_ne!(forcing.normal_gradient[2], 0.0);

        forcing.omit_structure_pressure_faces(std::iter::once(2));
        forcing.update(&stage, 0.0, 1.0).unwrap();
        assert_eq!(forcing.normal_gradient[2], 0.0);
        assert_eq!(forcing.prepared_terms().1.pressure[2].factor, 0.0);
        assert!(matches!(forcing.terms[2], FaceTerm::Closed));

        forcing.add_interior_transfer(2, 1.5);
        assert!(matches!(
            forcing.terms[2],
            FaceTerm::Flux { discharge: 1.5 }
        ));
    }

    /// The faces of a weir equation keep their flow in the output and have no Courant number, as in
    /// HEC-RAS 7.0.2.
    #[test]
    fn a_weir_equation_face_has_no_courant_number() {
        let area = two_cell_area();
        let mut forcing = FaceForcing::new(&area, &[]).unwrap();
        let stage = [104.0, 103.0];
        forcing.update(&stage, 0.0, 1.0).unwrap();
        let discharge = [0.0, 0.0, 50.0];
        let largest = |forcing: &FaceForcing<'_>, stage| {
            forcing.visit_face_courants(30.0, &discharge, stage, 1.0, |_, _| {})
        };
        assert_eq!(largest(&forcing, None).1, Some(2));
        forcing.record_interior_weir_area(2, 4.0);
        for stage in [None, Some(&stage[..])] {
            assert_eq!(largest(&forcing, stage).0, 0.0);
        }
        assert_eq!(forcing.output_flow(2, 50.0, &stage, false, 1.0), 50.0);
    }

    /// A row of `n` cells whose beds and faces fall one foot in five cells.
    fn sloping_area(n: usize) -> FlowArea {
        let mut mesh = crate::dw_partial::tests::strip_of(n);
        let bed = |i: usize| 100.0 - 0.2 * i.min(n - 1) as f32;
        for (i, cell) in mesh.cells.iter_mut().enumerate() {
            cell.minimum_elevation = bed(i);
        }
        for (i, face) in mesh.faces.iter_mut().enumerate() {
            face.minimum_elevation = bed(i);
        }
        let faces = mesh.faces.len();
        let tables = HydraulicTables {
            cell_volume: Arc::new(Tables::from_owned(
                (0..n + 2)
                    .map(|i| if i < n { 2 * i..2 * i + 2 } else { 0..0 })
                    .collect(),
                (0..n)
                    .flat_map(|i| [[bed(i), 0.0], [bed(i) + 1.0, 1.0]])
                    .collect(),
            )),
            face_area: Arc::new(Tables::from_owned(
                (0..faces).map(|i| 2 * i..2 * i + 2).collect(),
                (0..faces)
                    .flat_map(|i| [[bed(i), 0.0, 0.0, 0.04], [bed(i) + 1.0, 1.0, 1.5, 0.04]])
                    .collect(),
            )),
            face_memo: FaceMemo::new(faces),
        };
        FlowArea::new("slope".into(), mesh, tables)
    }

    #[test]
    fn substep_drying_perimeter_uses_each_sides_gradient_at_a_cut() {
        let mut area = sloping_area(2);
        area.edit().0.faces[1].unit_normal = [0.8, 0.6];
        let inside = [true, false];
        let mut coarse = FaceForcing::new(&area, &[]).unwrap();
        coarse.update(&[101.0, 102.0], 30.0, 1.0).unwrap();
        let mut fine = coarse.refinement_trial().unwrap();
        fine.prepare_refinement(&coarse, &[0], &inside);
        let last = [101.75, 102.0];
        fine.update(&last, 30.0, 1.0).unwrap();
        let mut fresh = FaceForcing::new(&area, &[]).unwrap();
        fresh.update(&last, 30.0, 1.0).unwrap();
        let ended = [99.9, 99.7];
        let reported = |forcing: &FaceForcing<'_>, face| {
            let mut courant = 0.0;
            forcing.visit_face_courants(30.0, &[0.0; 3], Some(&ended), 1.0, |i, value| {
                if i == face {
                    courant = value;
                }
            });
            assert!(courant > 0.0);
            (
                forcing.output_velocity(face, 0.0, &ended, false).to_bits(),
                courant.to_bits(),
            )
        };
        let exterior = reported(&coarse, 2);
        let interior = reported(&fresh, 0);
        assert_ne!(reported(&coarse, 0), interior);
        assert_ne!(reported(&fresh, 2), exterior);
        coarse.commit_refinement(&fine, &[0], &inside);
        assert!(coarse.retained_faces.contains_key(&2));
        assert_eq!(reported(&coarse, 2), exterior);
        assert_eq!(reported(&coarse, 0), interior);
        coarse.update(&last, 60.0, 1.0).unwrap();
        assert_eq!(reported(&coarse, 2), reported(&fresh, 2));
    }

    #[test]
    fn substep_cut_retains_shear_when_a_neighbor_normal_changes() {
        let mut area = sloping_area(4);
        // A skew face contributes to the tangential fit of both cuts.
        area.edit().0.faces[2].unit_normal = [0.8, 0.6];
        let mut coarse = FaceForcing::new(&area, &[]).unwrap();
        let inside = [false, true, true, false];
        coarse
            .update(&[101.0, 102.0, 101.5, 100.75], 30.0, 1.0)
            .unwrap();
        let mut fine = coarse.refinement_trial().unwrap();
        fine.prepare_refinement(&coarse, &[1, 2], &inside);
        fine.update(&[101.0, 102.75, 102.5, 100.75], 30.0, 1.0)
            .unwrap();
        let velocity = [1.0; 5];
        let before = coarse.shear_stresses(&velocity, 32.2, None);
        let solved = fine.shear_stresses(&velocity, 32.2, None)[2];
        let fine_root = fine.gradients.gradient_root(&fine.normal_gradient, 2);
        let cuts = [1, 3];
        let roots = cuts.map(|f| coarse.gradients.gradient_root(&coarse.normal_gradient, f));
        assert_ne!(coarse.normal_gradient[2], fine.normal_gradient[2]);
        coarse.commit_refinement(&fine, &[1, 2], &inside);
        assert_eq!(coarse.normal_gradient[2], fine.normal_gradient[2]);
        let after = coarse.shear_stresses(&velocity, 32.2, None);
        for (f, root) in cuts.into_iter().zip(roots) {
            assert_ne!(
                root,
                coarse.gradients.gradient_root(&coarse.normal_gradient, f)
            );
            assert!(before[f] > 0.0);
            assert_eq!(after[f].to_bits(), before[f].to_bits());
        }
        // The solved face used the fine normals on both cuts. Its section
        // stage still comes from the fine cell history after the merge.
        assert_ne!(
            fine_root,
            coarse.gradients.gradient_root(&coarse.normal_gradient, 2)
        );
        assert_eq!(
            coarse.output_face_stage_exact(2),
            fine.output_face_stage_exact(2)
        );
        assert!(solved > 0.0);
        assert_eq!(after[2].to_bits(), solved.to_bits());

        coarse
            .update(&[101.0, 102.0, 101.5, 100.75], 60.0, 1.0)
            .unwrap();
        assert_eq!(coarse.shear_stresses(&velocity, 32.2, None), before);
    }

    #[test]
    fn substep_cut_keeps_its_section_stage_until_the_next_update() {
        let area = sloping_area(4);
        let mut coarse = FaceForcing::new(&area, &[]).unwrap();
        let start = [101.0, 102.0, 101.5, 100.75];
        let last = [101.0, 102.75, 102.5, 100.75];
        let inside = [false, true, true, false];
        coarse.update(&start, 30.0, 1.0).unwrap();
        let mut fine = coarse.refinement_trial().unwrap();
        fine.prepare_refinement(&coarse, &[1, 2], &inside);
        fine.update(&last, 30.0, 1.0).unwrap();
        let velocity = [1.0; 5];
        let shear = coarse.shear_stresses(&velocity, 32.2, None);
        let stages = [1, 2, 3].map(|f| coarse.output_face_stage_exact(f));
        let areas = [1, 2, 3].map(|f| coarse.output_face_area(f));
        coarse.commit_refinement(&fine, &[1, 2], &inside);
        // The selected cell is on opposite sides of the two cuts.
        let after = coarse.shear_stresses(&velocity, 32.2, None);
        for f in [1, 3] {
            assert_ne!(stages[f - 1], fine.output_face_stage_exact(f));
            assert_eq!(coarse.output_face_stage_exact(f), stages[f - 1]);
            assert_eq!(coarse.output_face_area(f), areas[f - 1]);
            assert_eq!(after[f], shear[f]);
        }
        assert_ne!(coarse.output_face_stage_exact(2), stages[1]);
        assert_eq!(
            coarse.output_face_stage_exact(2),
            fine.output_face_stage_exact(2)
        );
        assert_eq!(coarse.output_face_area(2), fine.output_face_area(2));
        coarse.update(&last, 60.0, 1.0).unwrap();
        for f in [1, 3] {
            assert_eq!(
                coarse.output_face_stage_exact(f),
                fine.output_face_stage_exact(f)
            );
        }
    }

    /// Everything a step reads from an update, exactly.
    fn written(forcing: &FaceForcing<'_>) -> String {
        format!(
            "{:?} {:?} {:?} {:?} {:?} {:?} {:?}",
            forcing.terms,
            forcing.flow_area,
            forcing.normal_gradient,
            forcing.implicit_face_weights,
            forcing.corrected_stage_weights,
            forcing
                .pressure
                .iter()
                .map(|p| (p.factor, p.inverse_distance))
                .collect::<Vec<_>>(),
            forcing.next_flow_face_stages,
        )
    }

    /// Without the interior terms, an update gives the outputs and the device what a full one does.
    #[cfg(feature = "gpu-amg")]
    #[test]
    fn interior_terms_left_to_the_device_change_no_output() {
        const N: usize = 40;
        let area = sloping_area(N);
        let line = |name: &str, kind, index| BoundaryLine {
            name: name.into(),
            kind,
            faces: vec![BoundaryFace {
                index,
                fraction: 1.0,
            }],
        };
        let lines = [
            line(
                "In",
                BoundaryKind::Stage {
                    series: Hydrograph::from_points(vec![0.0, 1.0], vec![100.5, 101.0]),
                    use_initial_stage: false,
                },
                0,
            ),
            line("Out", BoundaryKind::NormalDepth { energy_slope: 0.01 }, N),
        ];
        let mut full = FaceForcing::new(&area, &lines).unwrap();
        let mut left = FaceForcing::new(&area, &lines).unwrap();
        left.leave_interior_terms();
        let mut wet = 0;
        for step in 0..60 {
            let bed = |cell: usize| f64::from(area.mesh.cells[cell].minimum_elevation);
            let stage: Vec<f64> = (0..N)
                .map(|cell| bed(cell) + (0.03 * step as f64 - 0.05 * cell as f64).max(0.0))
                .collect();
            let discharge: Vec<f64> = (0..=N).map(|face| ((face + step) % 3) as f64).collect();
            let time = 30.0 * step as f64;
            let mut seen = Vec::new();
            for forcing in [&mut full, &mut left] {
                forcing
                    .update_with_ramp(&stage, time, 1.0, None, 30.0, &[])
                    .unwrap();
                let (mut stages, mut fluxes) = (Vec::new(), Vec::new());
                forcing
                    .device_boundary_faces(&mut stages, &mut fluxes)
                    .unwrap();
                let faces: Vec<_> = (0..=N)
                    .map(|face| {
                        (
                            forcing.output_velocity_exact(face, discharge[face], &stage, false),
                            forcing.courant_velocity(face, discharge[face], Some(&stage)),
                            forcing.output_face_stage_exact(face),
                            forcing.output_flow(face, discharge[face], &stage, false, 1.5),
                        )
                    })
                    .collect();
                let lines: Vec<_> = (0..2)
                    .map(|i| {
                        let row = FlowRow::Later;
                        forcing.boundary_output(i, &stage, &discharge, false, false, row)
                    })
                    .collect();
                let velocity = vec![1.0; N + 1];
                let shear = forcing.shear_stresses(&velocity, 32.2, None);
                seen.push(format!(
                    "{stages:?} {fluxes:?} {faces:?} {lines:?} {shear:?}"
                ));
                forcing.accept_flow_stages();
            }
            assert_eq!(seen[0], seen[1], "step {step}");
            let terms = full.terms.iter().zip(&left.terms);
            for (full, left) in terms {
                assert_eq!(
                    std::mem::discriminant(full),
                    std::mem::discriminant(left),
                    "step {step}"
                );
                wet += usize::from(matches!(full, FaceTerm::Interior { .. }));
            }
        }
        assert!(wet > 100, "the front has to wet interior faces: {wet}");
    }

    /// An update that skips the closed blocks writes what an update of every face writes.
    #[test]
    fn skipping_closed_faces_changes_nothing() {
        const N: usize = 40;
        let area = sloping_area(N);
        let line = |name: &str, kind, index| BoundaryLine {
            name: name.into(),
            kind,
            faces: vec![BoundaryFace {
                index,
                fraction: 1.0,
            }],
        };
        let lines = [
            line(
                "In",
                BoundaryKind::Flow {
                    series: Hydrograph::from_points(vec![0.0, 1.0], vec![2.0, 0.0]),
                    energy_slope: 0.001,
                },
                0,
            ),
            line("Out", BoundaryKind::NormalDepth { energy_slope: 0.01 }, N),
        ];
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .build()
                .unwrap(),
        );
        for workers in [None, Some(pool)] {
            let mut kept = FaceForcing::new(&area, &lines).unwrap();
            kept.set_workers(workers);
            let beds: Vec<f64> = (area.mesh.cells[..N].iter())
                .map(|cell| f64::from(cell.minimum_elevation))
                .collect();
            let unbroken = Arc::new(CellBeds::of(&area.mesh));
            let mut stage = beds.clone();
            let (mut seed, mut skipped, mut updated) = (7_u64, 0, 0);
            let mut random = |n: usize| {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (seed >> 33) as usize % n
            };
            for step in 0..200 {
                // A front that moves, a cell that dries, or nothing.
                match random(4) {
                    0 => {}
                    1 => {
                        let cell = random(N);
                        stage[cell] = beds[cell];
                    }
                    _ => {
                        let cell = random(1 + step / 5).min(N - 1);
                        stage[cell] = beds[cell] + 0.01 * random(150) as f64;
                    }
                }
                let time = 30.0 * step as f64;
                // Every step of a run sets the beds and the cut faces.
                kept.set_beds(&unbroken);
                kept.set_cut_faces(Vec::new());
                kept.update_with_ramp(&stage, time, 1.0, None, 30.0, &[])
                    .unwrap();
                let mut fresh = FaceForcing::new(&area, &lines).unwrap();
                fresh.sync_stages_of(&kept);
                fresh
                    .update_with_ramp(&stage, time, 1.0, None, 30.0, &[])
                    .unwrap();
                assert_eq!(written(&kept), written(&fresh), "step {step}");
                skipped += kept.blocks.skip.iter().filter(|&&skip| skip).count();
                updated += kept.blocks.skip.iter().filter(|&&skip| !skip).count();
                kept.accept_flow_stages();
                if step % 17 == 0 {
                    // A transfer lasts one step.
                    kept.add_interior_transfer(1 + random(N - 1), 1.5);
                }
            }
            assert!(
                skipped > 100 && updated > 100,
                "{skipped} skipped, {updated} updated"
            );
        }
    }

    /// Two physical cells (0, 1) with one flow-boundary face each (faces 0 and 1, ghosts 2
    /// and 3) and an interior face 2 between them. Face inverts 100 and 100.5 ft.
    pub(crate) fn two_cell_area() -> FlowArea {
        let cell = |center: [f64; 2], minimum_elevation, faces| Cell {
            center,
            minimum_elevation,
            surface_area: 100.0,
            faces,
        };
        let face = |cells, points, minimum_elevation| Face {
            cells,
            points,
            unit_normal: if cells == [0, 1] {
                [0.0, 1.0]
            } else {
                [-1.0, 0.0]
            },
            length: 10.0,
            minimum_elevation,
        };
        let oriented = |face, orientation| OrientedFace { face, orientation };
        let mesh = Mesh::with_edge_vectors(
            vec![
                cell([5.0, 5.0], 100.0, 0..2),
                cell([5.0, 15.0], 100.5, 2..4),
                cell([-5.0, 5.0], 100.0, 4..4),
                cell([-5.0, 15.0], 100.5, 4..4),
            ],
            vec![
                face([0, 2], [3, 0], 100.0),
                face([1, 3], [4, 3], 100.5),
                face([0, 1], [2, 3], 100.5),
            ],
            vec![
                [0.0, 0.0],
                [10.0, 0.0],
                [10.0, 10.0],
                [0.0, 10.0],
                [0.0, 20.0],
            ],
            2,
            vec![
                oriented(0, 1),
                oriented(2, 1),
                oriented(1, 1),
                oriented(2, -1),
            ],
        );
        let knots = |z: f32| {
            vec![
                [z, 0.0, 0.0, 0.04],
                [z + 1.0, 10.0, 12.0, 0.04],
                [z + 2.0, 20.0, 14.0, 0.05],
            ]
        };
        let face_values: Vec<_> = [100.0, 100.5, 100.5].into_iter().flat_map(knots).collect();
        let tables = HydraulicTables {
            cell_volume: Arc::new(Tables::from_owned(
                vec![0..3, 3..6, 6..6, 6..6],
                vec![
                    [100.0, 0.0],
                    [101.0, 100.0],
                    [102.0, 200.0],
                    [100.5, 0.0],
                    [101.5, 100.0],
                    [102.5, 200.0],
                ],
            )),
            face_area: Arc::new(Tables::from_owned(vec![0..3, 3..6, 6..9], face_values)),
            face_memo: FaceMemo::new(3),
        };
        FlowArea::new("test".into(), mesh, tables)
    }

    /// Inflow line over both boundary faces of [`two_cell_area`]: 50 cfs falling to 0.5 cfs at
    /// one hour, which wets face 1 (invert 100.5 ft) and then only face 0 (invert 100 ft).
    pub(crate) fn receding_inflow() -> [BoundaryLine; 1] {
        [BoundaryLine {
            name: "Inflow".into(),
            kind: BoundaryKind::Flow {
                series: Hydrograph::from_points(vec![0.0, 1.0], vec![50.0, 0.5]),
                energy_slope: 0.001,
            },
            faces: [0, 1]
                .map(|index| BoundaryFace {
                    index,
                    fraction: 1.0,
                })
                .to_vec(),
        }]
    }

    #[test]
    fn a_perched_flow_face_keeps_its_gradient_once_it_is_dry() {
        let area = two_cell_area();
        let bc = receding_inflow();
        // Cell 1 stands below its flow face's invert.
        let stage = [100.0, 100.2];
        let mut forcing = FaceForcing::new(&area, &bc).unwrap();
        forcing.update(&stage, 0.0, 1.0).unwrap();
        let wet = forcing.normal_gradient[1];
        assert_ne!(wet, 0.0);
        assert!(forcing.flow_area[1] > 0.0);
        forcing.accept_flow_stages();

        forcing.update(&stage, 3600.0, 1.0).unwrap();
        assert_eq!(forcing.flow_area[1], 0.0);
        assert_eq!(forcing.normal_gradient[1], wet);

        // A face that never carried water has no drop.
        let mut fresh = FaceForcing::new(&area, &bc).unwrap();
        fresh.update(&stage, 3600.0, 1.0).unwrap();
        assert_eq!(fresh.normal_gradient[1], 0.0);
    }

    #[test]
    fn a_stage_face_starts_between_its_cell_and_its_line() {
        // Face 0: invert 100, cell bed 100, cell top 102, so a bed step of 2 ft that acts below a
        // depth of 4 ft. Its ghost cell is on the second side.
        let area = two_cell_area();
        let start = |cell, line| starting_stage_face(&area, 0, cell, line);
        // The mirrored line stage is 100.6 ft: 100.6 + (1.0^2 - 0.6^2) / 4.
        assert!((start(101.0, 100.8) - 100.76).abs() < 1e-9);
        // Deep water, a line at or above the cell and a dry face have no bed step.
        assert_eq!(start(104.5, 104.0), 104.5);
        assert_eq!(start(101.0, 101.0), 101.0);
        assert_eq!(start(101.0, 101.5), 101.5);
        // A line below the invert counts at the invert, where its ghost cell stands.
        assert_eq!(start(100.0, 90.0), 100.0);
        // With the ghost cell on the first side the line stage itself is the lower one.
        let mut turned = two_cell_area();
        turned.edit().0.faces[0].cells = [2, 0];
        let first_side = starting_stage_face(&turned, 0, 101.0, 100.8);
        assert!((first_side - (100.8 + (1.0 - 0.64) / 4.0)).abs() < 1e-9);
    }

    #[test]
    fn the_first_rows_face_flow_takes_the_conveyance_of_the_starting_section() {
        let area = two_cell_area();
        let stage_line = |level| {
            [BoundaryLine {
                name: "Outflow".into(),
                kind: BoundaryKind::Stage {
                    series: Hydrograph::from_points(vec![0.0, 1.0], vec![level; 2]),
                    use_initial_stage: true,
                },
                faces: vec![BoundaryFace {
                    index: 0,
                    fraction: 1.0,
                }],
            }]
        };
        let lines = stage_line(100.8);
        let mut forcing = FaceForcing::new(&area, &lines).unwrap();
        let stage = [101.0, 101.0];
        forcing.update(&stage, 0.0, 1.0).unwrap();
        let flow = |forcing: &FaceForcing<'_>, discharge, initial| {
            forcing.output_flow(0, discharge, &stage, initial, 1.0)
        };
        let start = starting_stage_face(&area, 0, stage[0], f64::from(100.8_f32));
        let ratio = forcing.section(0, start).1 / forcing.section(0, f64::from(100.8_f32)).1;
        assert!(ratio > 0.0 && (ratio - 1.0).abs() > 0.01, "{ratio}");
        assert_eq!(flow(&forcing, 50.0, true), (50.0 * ratio) as f32);
        assert_eq!(flow(&forcing, -50.0, true), (-50.0 * ratio) as f32);
        // The stage, section and shear of the row come from the same place.
        assert_eq!(forcing.starting_section(0, &stage).unwrap().0, start);
        // `Flow per Face` keeps the boundary flow, and so does a face that carries none.
        let mut discharge = [0.0; 3];
        discharge[0] = 50.0;
        let (_, samples) =
            forcing.boundary_output(0, &stage, &discharge, true, false, FlowRow::Later);
        assert_eq!(samples[0][1].abs(), 50.0);
        assert_eq!(flow(&forcing, 0.0, true), 0.0);
        // A line level with its cell changes nothing.
        let level = stage_line(101.0);
        let mut still = FaceForcing::new(&area, &level).unwrap();
        still.update(&stage, 0.0, 1.0).unwrap();
        assert_eq!(flow(&still, 50.0, true), 50.0);
    }

    #[test]
    fn a_perched_flow_face_clears_its_gradient_when_line_flow_returns_to_zero() {
        let area = two_cell_area();
        let mut bc = receding_inflow();
        let BoundaryKind::Flow { series, .. } = &mut bc[0].kind else {
            unreachable!()
        };
        *series = Hydrograph::from_points(vec![0.0, 1.0, 2.0], vec![50.0, 0.5, 0.0]);
        // Cell 1 stands below its flow face's invert.
        let stage = [100.0, 100.2];
        let mut forcing = FaceForcing::new(&area, &bc).unwrap();
        forcing.update(&stage, 0.0, 1.0).unwrap();
        let wet = forcing.normal_gradient[1];
        assert_ne!(wet, 0.0);
        forcing.accept_flow_stages();

        // While the line still carries positive flow, the dry perched face keeps its drop.
        forcing.update(&stage, 3600.0, 1.0).unwrap();
        assert_eq!(forcing.normal_gradient[1], wet);
        forcing.accept_flow_stages();
        let saved = forcing.flow_face_stages.clone();

        // Once the line returns to zero flow, the drop clears while the stored stage remains.
        forcing.update(&stage, 7200.0, 1.0).unwrap();
        assert_eq!(forcing.normal_gradient[1], 0.0);
        assert_eq!(forcing.flow_face_stages, saved);
        forcing.accept_flow_stages();

        // If positive flow resumes below the perched face invert, the stored stage restores it.
        forcing.update(&stage, 3600.0, 1.0).unwrap();
        assert_eq!(forcing.normal_gradient[1], wet);
    }

    #[test]
    fn a_shared_area_holds_one_mesh_until_one_user_edits_it() {
        let first = two_cell_area();
        let mut second = first.share();
        assert!(Arc::ptr_eq(&first.mesh, &second.mesh));
        assert!(Arc::ptr_eq(
            &first.tables.cell_volume,
            &second.tables.cell_volume
        ));
        assert!(Arc::ptr_eq(
            &first.tables.face_area,
            &second.tables.face_area
        ));
        // One set of gradient stencils serves both.
        assert!(std::ptr::eq(
            first.gradients().unwrap(),
            second.gradients().unwrap()
        ));
        // An edit copies what it changes, drops the derived values and leaves the other area.
        let (mesh, tables) = second.edit();
        mesh.faces[2].minimum_elevation = 101.0;
        tables.values.push([0.0; 4]);
        assert_eq!(first.mesh.faces[2].minimum_elevation, 100.5);
        assert_eq!(first.tables.face_area.values.len(), 9);
        assert_eq!(second.mesh.faces[2].minimum_elevation, 101.0);
        assert_eq!(second.tables.face_area.values.len(), 10);
        assert!(Arc::ptr_eq(
            &first.tables.cell_volume,
            &second.tables.cell_volume
        ));
        assert!(!std::ptr::eq(
            first.gradients().unwrap(),
            second.gradients().unwrap()
        ));
        // A sole owner edits in place.
        let mut alone = two_cell_area();
        let before = Arc::as_ptr(&alone.mesh);
        alone.edit().0.faces[2].minimum_elevation = 101.0;
        assert_eq!(Arc::as_ptr(&alone.mesh), before);
    }

    #[test]
    fn a_drying_cell_keeps_a_closed_face_velocity_under_its_switch() {
        let area = two_cell_area();
        let mut forcing = FaceForcing::new(&area, &[]).unwrap();
        forcing.update(&[101.0, 101.5], 0.0, 1.0).unwrap();
        // The step ends with cell 0 below the invert of its closed face 0.
        let ended = [99.9, 101.5];
        let discharge = [0.0; 3];
        let courant = |stage: Option<&[f64]>| {
            let mut faces = [0.0; 3];
            forcing.visit_face_courants(30.0, &discharge, stage, 1.0, |face, value| {
                faces[face] = value;
            });
            faces
        };
        assert_eq!(courant(None), [0.0; 3]);
        let with = courant(Some(&ended));
        assert!(with[0] > 0.0, "{with:?}");
        assert_eq!(with[1..], [0.0, 0.0]);
    }

    #[test]
    fn initial_stage_seeds_behind_a_high_boundary_but_respects_interior_sills() {
        let mut area = two_cell_area();
        let mesh = area.edit().0;
        mesh.faces[0].minimum_elevation = 102.0;
        mesh.faces[2].minimum_elevation = 101.5;
        let line = BoundaryLine {
            name: "Coast".into(),
            faces: vec![BoundaryFace {
                index: 0,
                fraction: 1.0,
            }],
            kind: BoundaryKind::Stage {
                series: Hydrograph::from_points(vec![0.0, 1.0], vec![101.0, 103.0]),
                use_initial_stage: true,
            },
        };
        let lines = [line];
        assert_eq!(crate::boundary::initial_stage(mesh, &lines), [101.0, 100.5]);
        mesh.faces[2].minimum_elevation = 100.5;
        assert_eq!(crate::boundary::initial_stage(mesh, &lines), [101.0, 101.0]);
    }

    #[test]
    fn stage_flow_and_volume_use_one_weighted_gradient() {
        let area = two_cell_area();
        for (start, imposed, end) in [
            (101.0, 102.0, 102.5),
            (102.0, 101.0, 100.5),
            (101.0, 101.0, 101.5),
        ] {
            let lines = [BoundaryLine {
                name: "Stage".into(),
                faces: vec![BoundaryFace {
                    index: 0,
                    fraction: 1.0,
                }],
                kind: BoundaryKind::Stage {
                    series: Hydrograph::from_points(
                        vec![0.0, 1.0],
                        vec![start as f32, imposed as f32],
                    ),
                    use_initial_stage: true,
                },
            }];
            for theta in [0.6, 1.0] {
                let mut forcing = FaceForcing::new(&area, &lines).unwrap().with_theta(theta);
                let state = |z| Step {
                    stage: vec![z, 101.0],
                    discharge: vec![12345.0; 3],
                    iterations: 1,
                    maximum_volume_residual: 0.0,
                };
                let previous = state(start);
                let current = state(end);
                let seconds = 30.0;
                forcing
                    .update_with_ramp(&previous.stage, 3600.0, 1.0, None, theta * seconds, &[])
                    .unwrap();
                let FaceTerm::Stage {
                    conductance,
                    elevation,
                } = forcing.terms[0]
                else {
                    panic!()
                };
                assert_eq!(elevation, imposed);
                assert!(conductance > 0.0);
                let expected =
                    conductance * (theta * (end - imposed) + (1.0 - theta) * (start - imposed));
                let (_, samples) = forcing.boundary_output(
                    0,
                    &current.stage,
                    &current.discharge,
                    false,
                    false,
                    FlowRow::Later,
                );
                assert_eq!(samples[0], [imposed as f32, expected as f32]);
                let velocity =
                    forcing.output_velocity(0, current.discharge[0], &current.stage, false);
                assert_eq!(velocity, expected as f32 / forcing.flow_area[0] as f32);
                assert_eq!(
                    forcing.output_flow(0, current.discharge[0], &current.stage, false, velocity),
                    expected as f32
                );
                let controls = crate::dw::StepControls {
                    seconds,
                    theta,
                    stage_tolerance: 0.01,
                    volume_tolerance: 0.01,
                    max_iterations: 10,
                    native_iteration_cap: false,
                    native_partial_structure_seeds: false,
                };
                let mut volumes = Vec::new();
                forcing.visit_boundary_volume(&previous, &current, 3600.0, controls, false, |v| {
                    volumes.push(v)
                });
                assert_eq!(volumes.len(), 1);
                // Output projects the centroid displacement before subtracting
                // the heads, so allow roundoff relative to the transported volume.
                let volume = seconds * expected;
                assert!(
                    (volumes[0] - volume).abs() < 1e-12 * volume.abs(),
                    "{} vs {volume}",
                    volumes[0]
                );
            }
        }
    }

    #[test]
    fn mapped_stage_is_inert_until_set_and_clears_on_request() {
        let area = two_cell_area();
        let mut forcing = FaceForcing::new(&area, &[]).unwrap();
        let stage = [101.0, 101.5];
        assert!(matches!(
            forcing.update(&stage, 0.0, 1.0).unwrap()[0],
            FaceTerm::Closed
        ));
        assert!(
            forcing
                .set_mapped_stage(Some(MappedStage {
                    faces: &[2],
                    elevation_ft: 101.5,
                }))
                .is_err()
        );
        forcing
            .set_mapped_stage(Some(MappedStage {
                faces: &[0],
                elevation_ft: 101.5,
            }))
            .unwrap();
        assert!(matches!(forcing.update(&stage, 0.0, 1.0).unwrap()[0],
            FaceTerm::Stage { elevation: 101.5, conductance } if conductance > 0.0));
        assert_eq!(forcing.ghost_stage_at_face(0, stage[0]), 101.5);
        assert!(forcing.boundaries.is_empty());
        forcing.set_mapped_stage(None).unwrap();
        assert!(matches!(
            forcing.update(&stage, 0.0, 1.0).unwrap()[0],
            FaceTerm::Closed
        ));
    }

    /// A device-stepped area takes the host's prepared boundary faces: a stage face by its
    /// elevation, a normal-depth face and a connection face as the host's explicit flows with
    /// their flow areas (no stored stage), and nothing for the closed and interior faces.
    #[cfg(feature = "gpu-amg")]
    #[test]
    fn device_boundary_faces_carry_the_prepared_host_terms() {
        let area = two_cell_area();
        let mut outflow = line([1.0, 0.0]);
        outflow.faces.truncate(1);
        let lines = [outflow];
        let mut forcing = FaceForcing::new(&area, &lines).unwrap();
        forcing
            .set_mapped_stage(Some(MappedStage {
                faces: &[1],
                elevation_ft: 101.75,
            }))
            .unwrap();
        let stage = [101.0, 101.5];
        forcing.update(&stage, 0.0, 1.0).unwrap();
        let (mut stages, mut fluxes) = (Vec::new(), Vec::new());
        forcing
            .device_boundary_faces(&mut stages, &mut fluxes)
            .unwrap();
        assert_eq!(stages.len(), 1);
        assert_eq!((stages[0].face, stages[0].elevation), (1, 101.75));
        assert_eq!(stages[0].override_conductance, -1.0);
        let FaceTerm::Flux { discharge } = forcing.terms[0] else {
            panic!("normal-depth face without a flux");
        };
        assert_eq!(fluxes.len(), 1);
        assert_eq!((fluxes[0].face, fluxes[0].discharge), (0, discharge));
        assert_eq!(fluxes[0].face_area, forcing.flow_area[0]);
        assert!(fluxes[0].face_stage.is_nan());

        // A connection flow into the area replaces the closed stage face's flux entry.
        forcing.set_mapped_stage(None).unwrap();
        forcing.update(&stage, 0.0, 1.0).unwrap();
        forcing.add_connection_flow(1, 3.0);
        forcing
            .device_boundary_faces(&mut stages, &mut fluxes)
            .unwrap();
        assert!(stages.is_empty());
        let (_, sign) = area.mesh.boundary_cell(1).unwrap();
        let connection = fluxes.iter().find(|bc| bc.face == 1).unwrap();
        assert_eq!(connection.discharge, -f64::from(sign) * 3.0);
        assert!(connection.face_area > 0.0);

        // An interior face with a prescribed flow has no device form.
        forcing.add_interior_transfer(2, 1.0);
        assert!(
            forcing
                .device_boundary_faces(&mut stages, &mut fluxes)
                .is_err()
        );
    }

    fn line(fractions: [f64; 2]) -> BoundaryLine {
        BoundaryLine {
            name: "Inflow".into(),
            kind: BoundaryKind::NormalDepth {
                energy_slope: 0.001,
            },
            faces: vec![
                BoundaryFace {
                    index: 0,
                    fraction: fractions[0],
                },
                BoundaryFace {
                    index: 1,
                    fraction: fractions[1],
                },
            ],
        }
    }

    fn split(
        area: &FlowArea,
        line: &BoundaryLine,
        flow: f64,
        previous: Option<f32>,
        cell_stage: &[f64],
    ) -> (Option<f32>, Vec<FlowFace>) {
        let mut faces = Vec::new();
        let next = distribute_flow(area, line, flow, 0.001, previous, cell_stage, |face| {
            faces.push(face)
        })
        .unwrap();
        (next, faces)
    }

    fn conveyance(area: &FlowArea, face: usize, stage: f64) -> f64 {
        section_with_exponent(area, face, stage, f64::from(2.0_f32 / 3.0_f32)).1
    }

    #[test]
    fn an_unstepped_flow_line_reports_the_cell_stages() {
        // Each face at its cell stage, the line at the lowest; the flows are left as they are.
        let area = two_cell_area();
        let mut flow_line = line([1.0, 0.5]);
        flow_line.kind = BoundaryKind::Flow {
            series: Hydrograph::from_points(vec![0.0, 1.0], vec![3.0, 3.0]),
            energy_slope: 0.001,
        };
        let flow_lines = [flow_line];
        let forcing = FaceForcing::new(&area, &flow_lines).unwrap();
        let mut samples = vec![[0.0_f32, 7.0], [0.0, -0.0]];
        let lowest =
            forcing.unstepped_line_stages(0, &[101.5, 101.0], InitialFaces::State, &mut samples);
        assert_eq!(lowest, Some(101.0));
        assert_eq!(samples, [[101.5, 7.0], [101.0, 0.0]]);
        assert!(samples[1][1].is_sign_negative());
        // Another line kind keeps its samples.
        let normal_lines = [line([1.0, 1.0])];
        let normal = FaceForcing::new(&area, &normal_lines).unwrap();
        assert_eq!(
            normal.unstepped_line_stages(0, &[101.5, 101.0], InitialFaces::State, &mut samples),
            None
        );
        assert_eq!(samples[0], [101.5, 7.0]);
    }

    /// Three stage lines with `Use Initial Stage` False (HEC-RAS 7.0.2): the first row of a
    /// run without a step has the cell stages, raised to the face inverts, not the hydrograph.
    #[test]
    fn an_unapplied_stage_line_reports_the_cell_stages() {
        let area = two_cell_area();
        let beds = [0, 1].map(|i| area.mesh.faces[i].minimum_elevation);
        let stage_line = |use_initial_stage| {
            let mut line = line([1.0, 0.5]);
            line.kind = BoundaryKind::Stage {
                series: Hydrograph::from_points(vec![0.0, 1.0], vec![140.0, 140.0]),
                use_initial_stage,
            };
            [line]
        };
        let lines = stage_line(false);
        let forcing = FaceForcing::new(&area, &lines).unwrap();
        assert_eq!(forcing.unapplied_stage_faces(), [0, 1]);
        let start = [f64::from(beds[0]) + 1.5, f64::from(beds[1]) - 0.25];
        let mut samples = [[140.0_f32, 0.0]; 2];
        let line = forcing.unstepped_line_stages(0, &start, InitialFaces::State, &mut samples);
        assert_eq!(samples.map(|row| row[0]), [beds[0] + 1.5, beds[1]]);
        assert_eq!(line, Some((beds[0] + 1.5).min(beds[1])));
        // A line that uses its initial stage reports the hydrograph.
        let lines = stage_line(true);
        let forcing = FaceForcing::new(&area, &lines).unwrap();
        assert!(forcing.unapplied_stage_faces().is_empty());
        let mut samples = [[140.0_f32, 0.0]; 2];
        let line = forcing.unstepped_line_stages(0, &start, InitialFaces::State, &mut samples);
        assert_eq!((line, samples), (None, [[140.0, 0.0]; 2]));
    }

    #[test]
    fn a_stage_seed_does_not_start_normal_depth_discharge_on_row_zero() {
        let area = two_cell_area();
        let lines = [line([1.0, 1.0])];
        let forcing = FaceForcing::new(&area, &lines).unwrap();
        let mut samples = [[101.5, 75.0]; 2];
        let lowest = forcing.unstepped_line_stages(0, &[101.5; 2], InitialFaces::Dry, &mut samples);
        let beds = [0, 1].map(|i| area.mesh.faces[i].minimum_elevation);
        assert_eq!(lowest, Some(beds[0].min(beds[1])));
        assert_eq!(samples, beds.map(|z| [z, 0.0]));
    }

    #[test]
    fn unstepped_flow_stages_precede_flooding_from_other_lines() {
        let area = two_cell_area();
        let lines = [flow_line(0.0, 0.0)];
        let forcing = FaceForcing::new(&area, &lines).unwrap();
        let mut samples = [[0.0; 2]; 2];
        let stage = [101.5, 101.5];
        let lowest =
            forcing.unstepped_line_stages(0, &stage, InitialFaces::Pool(100.25), &mut samples);
        assert_eq!(lowest, Some(100.25));
        assert_eq!(samples, [[100.25, 0.0], [100.5, 0.0]]);
        let lowest = forcing.unstepped_line_stages(0, &stage, InitialFaces::Dry, &mut samples);
        let beds = [0, 1].map(|i| area.mesh.cells[i].minimum_elevation);
        assert_eq!(lowest, Some(beds[0].min(beds[1])));
        assert_eq!(samples, beds.map(|z| [z, 0.0]));
    }

    #[test]
    fn withdrawal_weighs_each_face_at_its_own_cell_stage() {
        let area = two_cell_area();
        let line = line([1.0, 0.5]);
        let stage = [101.5, 101.0];
        let (next, faces) = split(&area, &line, -3.0, Some(101.25), &stage);
        // No stage search and no change to the saved stage.
        assert_eq!(next, Some(101.25));
        let weights = [
            conveyance(&area, 0, 101.5),
            0.5 * conveyance(&area, 1, 101.0),
        ];
        assert!(weights.iter().all(|&w| w > 0.0));
        let total = weights[0] + weights[1];
        for (face, weight) in faces.iter().zip(weights) {
            let share = (weight / total).clamp(0.0, 1.0) as f32;
            // Both faces point out of their cells, so the stored discharge is the outflow.
            assert_eq!(face.discharge, -f64::from(-3.0_f32 * share));
            assert!(face.discharge > 0.0);
            assert_eq!(face.elevation, stage[face.face]);
            assert!(face.area > 0.0);
            // A withdrawal reports the face invert as its per-face stage.
            assert_eq!(
                face.stage,
                Some(area.mesh.faces[face.face].minimum_elevation)
            );
        }
    }

    /// HEC-RAS 7.0.2, USGS Millstone p08 (SWE-ELM, `EG Slope For Distributing Flow` 0).
    #[test]
    fn a_zero_energy_slope_splits_an_inflow_equally_and_keeps_the_saved_stage() {
        let area = two_cell_area();
        let line = line([1.0, 0.25]);
        let mut faces = Vec::new();
        for previous in [None, Some(101.5)] {
            faces.clear();
            let next = distribute_flow(&area, &line, 487.0, 0.0, previous, &[103.0, 103.0], |f| {
                faces.push(f);
            })
            .unwrap();
            assert_eq!(next, previous);
            assert_eq!(faces.len(), 2);
            for face in &faces {
                assert_eq!(face.discharge.abs(), 243.5);
                assert_eq!((face.area, face.stage), (0.0, None));
            }
        }
    }

    #[test]
    fn no_conveyance_splits_equally_for_either_sign() {
        let area = two_cell_area();
        let line = line([1.0, 0.25]);
        // Both cells are dry at their inverts: every face conveyance is zero.
        let dry = [100.0, 100.5];
        let (next, faces) = split(&area, &line, -2.0e-5, None, &dry);
        assert_eq!(next, None);
        let half = (1.0_f64 / 2.0) as f32;
        for face in &faces {
            assert_eq!(face.discharge, -f64::from(-2.0e-5_f32 * half));
            // The least area HEC-RAS divides a withdrawal by.
            assert_eq!(face.area, MINIMUM_WITHDRAWAL_AREA);
            assert_eq!(
                face.stage,
                Some(area.mesh.faces[face.face].minimum_elevation)
            );
        }
        // A tiny positive flow settles on the line bottom, where every conveyance is zero:
        // the same equal split, with no per-face velocity or stage.
        let (next, faces) = split(&area, &line, 1.0e-30, None, &dry);
        assert_eq!(next, Some(100.0));
        for face in &faces {
            assert_eq!(face.discharge, -f64::from(1.0e-30_f32 * half));
            assert_eq!(face.area, 0.0);
            assert_eq!(face.stage, None);
        }
    }

    #[test]
    fn zero_flow_keeps_the_saved_and_per_face_stages() {
        let area = two_cell_area();
        let line = line([1.0, 1.0]);
        let (next, faces) = split(&area, &line, 0.0, Some(101.5), &[101.5, 101.0]);
        assert_eq!(next, Some(101.5));
        for face in faces {
            assert_eq!(face.discharge, 0.0);
            assert!(face.discharge.is_sign_negative());
            assert_eq!(face.stage, None);
        }
    }

    #[test]
    fn positive_flow_uses_the_manning_stage() {
        let area = two_cell_area();
        let line = line([1.0, 1.0]);
        let (next, faces) = split(&area, &line, 50.0, None, &[]);
        let stage = f64::from(next.unwrap());
        assert!(stage > 100.5);
        let weights = [conveyance(&area, 0, stage), conveyance(&area, 1, stage)];
        let total = weights[0] + weights[1];
        for (face, weight) in faces.iter().zip(weights) {
            let share = (weight / total).clamp(0.0, 1.0) as f32;
            assert_eq!(face.discharge, -f64::from(50.0_f32 * share));
            assert_eq!(face.elevation, stage);
            assert_eq!(face.stage, Some(stage as f32));
        }
    }

    #[test]
    fn the_library_square_root_is_sqrt_without_the_library() {
        for slope in [0.001_f32, 0.0005, 0.5] {
            assert_eq!(root_of_slope(slope, false), slope.sqrt());
            if crate::libm_source() == fast_unsteady_fd1d::libm::PowfSource::Rust {
                assert_eq!(root_of_slope(slope, true), slope.sqrt());
            }
        }
    }

    #[test]
    fn a_withdrawal_needs_cell_stages() {
        let area = two_cell_area();
        let error =
            distribute_flow(&area, &line([1.0, 1.0]), -1.0, 0.001, None, &[], |_| {}).unwrap_err();
        assert!(error.contains("boundary cell stages"), "{error}");
    }

    #[test]
    fn withdrawal_limit_follows_the_cell_volume() {
        // Unlimited: the request is returned bit for bit.
        let requested = f64::from(1.5072548e-5_f32);
        assert_eq!(limited_withdrawal(requested, 2.3e-5, 0.0), requested);
        // Limited by the start-of-step volume per second plus the other-face inflow.
        assert_eq!(limited_withdrawal(1.0e-4, 8.0e-6, 2.0e-7), 8.0e-6 + 2.0e-7);
        // A dry cell gives nothing, even with inflow through its other faces.
        assert_eq!(limited_withdrawal(1.0e-4, 0.0, 1.1e-14), 0.0);
    }

    /// HEC-RAS 7.0.2, derived Chippewa_2D p02 whose flow line withdraws water under rain.
    #[test]
    fn a_flow_line_takes_the_rain_of_the_step_out_of_a_dry_cell() {
        let area = two_cell_area();
        let bed = |cell: usize| f64::from(area.mesh.cells[cell].minimum_elevation);
        let dry = [bed(0), bed(1)];
        let line = BoundaryLine {
            kind: BoundaryKind::Flow {
                series: crate::boundary::Hydrograph::from_points(vec![0.0, 1.0], vec![-4.0; 2]),
                energy_slope: 0.001,
            },
            ..line([1.0, 1.0])
        };
        let lines = [line];
        let mut forcing = FaceForcing::new(&area, &lines).unwrap();
        let mut take = |rain: &[f64]| {
            forcing.update(&dry, 0.0, 1.0).unwrap();
            let limits = forcing.limit_withdrawals(&[0.0; 3], 10.0, rain);
            let flow = |face: usize| match forcing.terms[face] {
                FaceTerm::Flux { discharge } => discharge,
                _ => panic!("a flow line imposes a flux"),
            };
            let flows = [flow(0), flow(1)];
            let velocity = [0, 1].map(|face| forcing.velocity(face, flows[face]));
            (flows, velocity, limits)
        };
        // Without rain a dry mesh gives nothing and has no Courant number.
        let (flows, velocity, _) = take(&[0.0; 2]);
        assert_eq!((flows, velocity), ([0.0; 2], [0.0; 2]));
        // The line asks 2 cfs of each cell: cell 0 gives its 0.5 cfs of rain, cell 1 all 2 cfs.
        let (flows, velocity, limits) = take(&[0.5, 3.0]);
        assert_eq!(flows, [0.5, 2.0]);
        assert_eq!(velocity, flows.map(|flow| flow / 1e-20));
        // The solve may set each flow again, up to what the line asks for.
        let known: Vec<_> = limits.iter().map(|l| (l.wanted, l.volume_rate)).collect();
        assert_eq!(known, [(2.0, 0.5), (2.0, 3.0)]);
    }

    #[test]
    fn a_storage_connection_takes_back_no_more_than_the_cell_holds() {
        let area = two_cell_area();
        let stage = [101.5, 101.0];
        let volume = crate::htab::cell_storage(
            area.tables.cell_volume.curve(0),
            f64::from(area.mesh.cells[0].surface_area),
            stage[0],
        )
        .0;
        assert!(volume > 0.0);
        let mut forcing = FaceForcing::new(&area, &[]).unwrap();
        // Face 0 points out of cell 0; face 2 brings 0.5 cfs into it from cell 1.
        let previous = [0.0, 0.0, -0.5];
        let mut take = |inflow: f64| {
            forcing.update(&stage, 0.0, 1.0).unwrap();
            forcing.add_connection_flow(0, inflow);
            let limits = forcing.limit_connection_withdrawals(&[(0, inflow)], &previous, 10.0);
            let FaceTerm::Flux { discharge } = forcing.terms[0] else {
                panic!("a connection face carries a flux");
            };
            (discharge, forcing.connection_requests.clone(), limits)
        };
        // Flowing in, the connection moves what its law asks for, and nothing is limited.
        assert_eq!(take(3.0), (-3.0, vec![], vec![]));
        // Within the limit it does too; the solve still watches the cell.
        let (flow, requests, limits) = take(-0.25);
        assert_eq!((flow, requests), (0.25, vec![(0, 0.25)]));
        assert_eq!((limits[0].wanted, limits.len()), (0.25, 1));
        // Beyond it, the cell gives what it holds and receives; the request is kept to report.
        let (flow, requests, limits) = take(-1.0e6);
        assert_eq!((flow, requests), (volume / 10.0 + 0.5, vec![(0, 1.0e6)]));
        // At other stages the inflow is counted again: 2 cfs per foot from cell 1 to cell 0,
        // and nothing once the water runs the other way.
        let terms = [
            FaceTerm::Flux { discharge: flow },
            FaceTerm::Closed,
            FaceTerm::Interior { conductance: 2.0 },
        ];
        let at = |stage: [f64; 2]| limits[0].discharge(&area.mesh, &terms, |cell| stage[cell]);
        assert_eq!(at([100.0, 101.0]), volume / 10.0 + 2.0);
        assert_eq!(at([101.5, 101.0]), volume / 10.0);
    }

    #[test]
    fn other_face_inflow_counts_only_inflows() {
        let area = two_cell_area();
        let mesh = &area.mesh;
        // Face 2 is stored from cell 0 to cell 1: a positive flow leaves cell 0.
        let mut discharge = vec![0.0, 0.0, 3.0];
        assert_eq!(other_face_inflow(mesh, 0, 0, &discharge), 0.0);
        assert_eq!(other_face_inflow(mesh, 1, 1, &discharge), 3.0);
        discharge[2] = -2.0;
        assert_eq!(other_face_inflow(mesh, 0, 0, &discharge), 2.0);
        assert_eq!(other_face_inflow(mesh, 1, 1, &discharge), 0.0);
        // A boundary face of the cell flowing in (negative outward discharge) counts too.
        discharge[1] = -0.5;
        assert_eq!(other_face_inflow(mesh, 1, 2, &discharge), 0.5);
    }

    #[test]
    fn line_flow_and_stage_follow_the_native_writer() {
        // The line flow sums from +0, so a line of -0 faces reports +0.
        assert!(line_total([-0.0_f32, -0.0]).is_sign_positive());
        // At or below 1e-4 cfs the line stage is the lowest per-face stage.
        let low = [[1406.5_f32, 5.0e-5], [1374.25, 5.0e-5]];
        assert_eq!(flow_line_stage(&low), 1374.25);
        // Above it, the flow-weighted mean above that stage.
        let rows = [[101.0_f32, 2.0], [100.0, 0.0], [102.0, 6.0]];
        let weighted = (f64::from((101.0_f32 - 100.0) * 2.0)
            + f64::from((100.0_f32 - 100.0) * 0.0)
            + f64::from((102.0_f32 - 100.0) * 6.0))
            / f64::from(8.0_f32);
        assert_eq!(flow_line_stage(&rows), 100.0 + weighted as f32);
    }

    fn flow_line(start: f32, later: f32) -> BoundaryLine {
        BoundaryLine {
            name: "Inflow".into(),
            kind: BoundaryKind::Flow {
                series: Hydrograph::from_points(vec![0.0, 1.0], vec![start, later]),
                energy_slope: 0.001,
            },
            faces: line([1.0, 1.0]).faces,
        }
    }

    fn face_flux(forcing: &FaceForcing<'_>, face: usize) -> f64 {
        match forcing.terms[face] {
            FaceTerm::Flux { discharge } => discharge,
            _ => panic!("face {face} is not a flux face"),
        }
    }

    #[test]
    fn the_unramped_start_value_splits_without_touching_the_forcing_state() {
        let area = two_cell_area();
        let lines = [flow_line(50.0, 80.0)];
        let mut forcing = FaceForcing::new(&area, &lines).unwrap();
        let stage = [101.0, 101.5];
        // A step an hour in carries the 80 cfs ordinate.
        forcing.update(&stage, 3600.0, 1.0).unwrap();
        let later = [face_flux(&forcing, 0), face_flux(&forcing, 1)];
        let mut faces = vec![0.0; 3];
        forcing.unramped_start_flows(&stage, &mut faces).unwrap();
        // Each boundary face is stored out of its cell, so an inflow is negative.
        let total = -(faces[0] + faces[1]);
        assert!((total - 50.0).abs() < 1e-3, "{total}");
        assert_eq!(faces[2], 0.0);
        assert_eq!(later, [face_flux(&forcing, 0), face_flux(&forcing, 1)]);
    }

    /// Faces of a line with zero flow report the start-of-step cell stage floored at the face
    /// invert; a line that carries water keeps the stored stages.
    #[test]
    fn a_zero_flow_line_reports_the_start_of_step_cell_stages() {
        let area = two_cell_area();
        let (start, end) = ([103.25, 100.25], [104.0, 101.75]);
        let report = |flow: f32, row| {
            let lines = [flow_line(flow, flow)];
            let mut forcing = FaceForcing::new(&area, &lines).unwrap();
            forcing.update(&start, 3600.0, 1.0).unwrap();
            let discharge = [0, 1].map(|face| face_flux(&forcing, face));
            let discharge = [discharge[0], discharge[1], 0.0];
            let (line, faces) = forcing.boundary_output(0, &end, &discharge, false, false, row);
            let stored = [0, 1].map(|face| forcing.flow_face_stages[face]);
            (
                line,
                faces.iter().map(|row| row[0]).collect::<Vec<_>>(),
                stored,
            )
        };
        // The second cell starts below its face invert of 100.5 ft.
        let (line, faces, stored) = report(0.0, FlowRow::Later);
        assert_eq!((line, faces), (100.5, vec![103.25, 100.5]));
        // The stage the drop of the normal gradient reads is not touched.
        assert_eq!(stored, [100.0, 100.5]);
        // So does the first row when warm-up steps came before it, and only then.
        let start = |dry_face_positive| FlowRow::Start { dry_face_positive };
        assert_eq!(report(0.0, start(false)).1, [103.25, 100.5]);
        assert_eq!(report(0.0, start(true)).1, [100.0, 100.5]);
        assert_eq!(report(0.0, FlowRow::Zero).1, [100.0, 100.5]);
        let (_, faces, stored) = report(5.0, FlowRow::Later);
        assert_eq!(faces, stored);
        assert_ne!(faces, [103.25, 100.5]);
    }

    #[test]
    fn returning_to_zero_reports_the_current_step_start_after_positive_flow() {
        let area = two_cell_area();
        let mut line = flow_line(0.0, 0.0);
        let BoundaryKind::Flow { series, .. } = &mut line.kind else {
            unreachable!()
        };
        *series = Hydrograph::from_points(vec![0.0, 1.0, 2.0], vec![0.0, 50.0, 0.0]);
        let lines = [line];
        let mut forcing = FaceForcing::new(&area, &lines).unwrap();
        forcing.update(&[100.0, 100.5], 0.0, 1.0).unwrap();
        forcing.update(&[101.0, 101.5], 3600.0, 1.0).unwrap();
        assert_ne!(face_flux(&forcing, 0), 0.0);
        let saved = forcing.flow_face_stages.clone();
        forcing.update(&[103.25, 100.25], 7200.0, 1.0).unwrap();
        assert_eq!(face_flux(&forcing, 0), 0.0);
        let (_, samples) =
            forcing.boundary_output(0, &[104.0, 101.75], &[0.0; 3], false, false, FlowRow::Later);
        assert_eq!([samples[0][0], samples[1][0]], [103.25, 100.5]);
        assert_eq!(forcing.flow_face_stages, saved);
    }

    #[test]
    fn zero_line_velocity_is_still_even_when_the_signed_flux_is_negative_zero() {
        let area = two_cell_area();
        let lines = [flow_line(0.0, 50.0)];
        let mut forcing = FaceForcing::new(&area, &lines).unwrap();
        let stage = [100.0, 100.5];
        forcing.update(&stage, 0.0, 1.0).unwrap();
        let discharge = [face_flux(&forcing, 0), face_flux(&forcing, 1), 0.0];
        for (face, &q) in discharge[..2].iter().enumerate() {
            assert_eq!(q.to_bits(), (-0.0_f64).to_bits());
            assert_eq!(forcing.output_velocity(face, q, &stage, false).to_bits(), 0);
        }
        for (row, bits) in [
            (FlowRow::DryStep, 0),
            (FlowRow::Later, (-0.0_f32).to_bits()),
        ] {
            let (_, samples) = forcing.boundary_output(0, &stage, &discharge, false, false, row);
            assert!(samples.iter().all(|s| s[1].to_bits() == bits));
            assert_eq!(line_total(samples.iter().map(|s| s[1])).to_bits(), 0);
        }
        forcing.retain_ramp_velocity_signs();
        assert_eq!(
            forcing
                .output_velocity(0, discharge[0], &stage, false)
                .to_bits(),
            (-0.0_f32).to_bits()
        );
        forcing.update(&stage, 3600.0, 1.0).unwrap();
        assert_eq!(
            forcing.output_velocity(1, -0.0, &stage, false).to_bits(),
            (-0.0_f32).to_bits()
        );
    }

    #[test]
    fn the_first_row_writes_the_zero_signs_of_its_start_row() {
        let area = two_cell_area();
        let lines = [flow_line(50.0, 80.0)];
        let mut forcing = FaceForcing::new(&area, &lines).unwrap();
        let stage = [101.0, 101.5];
        forcing.update(&stage, 0.0, 1.0).unwrap();
        // Face 0 carries the inflow and face 1 nothing.
        let discharge = [-50.0, 0.0, 0.0];
        let bits = |row| {
            let (_, samples) = forcing.boundary_output(0, &stage, &discharge, false, false, row);
            samples.iter().map(|s| s[1].to_bits()).collect::<Vec<_>>()
        };
        let minus_zero = (-0.0_f32).to_bits();
        let later = bits(FlowRow::Later);
        assert_eq!(f32::from_bits(later[0]).abs(), 50.0);
        assert_eq!(later[1], minus_zero);
        assert_eq!(bits(FlowRow::Zero), [0, 0]);
        let counted = bits(FlowRow::Start {
            dry_face_positive: false,
        });
        assert_eq!(counted, later);
        let uncounted = bits(FlowRow::Start {
            dry_face_positive: true,
        });
        assert_eq!(uncounted, [later[0], 0]);
    }
}

#[cfg(test)]
mod line_stage_gate_tests {
    use super::*;

    /// The flow-weighted mean of the rows: float64 sums in face order, rounded once.
    fn weighted(rows: &[[f32; 2]]) -> f32 {
        let flow: f64 = rows.iter().map(|r| f64::from(r[1].abs())).sum();
        let sum: f64 = rows
            .iter()
            .map(|&[stage, q]| f64::from(stage) * f64::from(q.abs()))
            .sum();
        (sum / flow) as f32
    }

    /// Without precipitation the gate is always true: a flowing line writes the weighted mean
    /// even when its last face is dry and far above the others (N1).
    #[test]
    fn without_precipitation_a_flowing_line_writes_the_weighted_mean() {
        let rows = [[540.0, 300.0], [541.5, -200.0], [607.0, 0.0]];
        assert_eq!(normal_depth_line_stage(&rows, false), weighted(&rows));
        assert_ne!(weighted(&rows), 540.0);
    }

    /// With precipitation a dry last face more than 50 ft above the lowest stage keeps the line
    /// on the lowest stage at any line flow (the normal-depth face of the p03 fixture, to
    /// 19,190.7 cfs).
    #[test]
    fn with_precipitation_a_high_dry_last_face_keeps_the_lowest_stage() {
        let rows = [[540.0, 19_000.0], [541.5, 190.7], [607.0, 0.0]];
        assert_eq!(normal_depth_line_stage(&rows, true), 540.0);
        assert_eq!(normal_depth_line_stage(&rows, false), weighted(&rows));
    }

    /// At or below 1e-5 cfs of summed absolute face flow the line writes its lowest stage, with
    /// or without precipitation.
    #[test]
    fn a_line_without_flow_writes_the_lowest_stage() {
        let below = [[541.0, 4e-6], [540.0, 0.0], [540.5, -4e-6]];
        let at = [[541.0, 1e-5], [540.0, 0.0]];
        for precipitation in [false, true] {
            assert_eq!(normal_depth_line_stage(&below, precipitation), 540.0);
            assert_eq!(normal_depth_line_stage(&at, precipitation), 540.0);
        }
    }

    /// Each band edge above the lowest stage is inclusive, and the face just above it needs the
    /// next band's flow (absolute, inclusive). Lowest stage 540 ft: edges at 550, 560, 570 and
    /// 590 ft.
    #[test]
    fn each_stage_band_edge_and_its_flow_threshold() {
        let gate = |stage: f32, flow: f32| last_face_gate(540.0, stage, flow);
        assert!(gate(540.0, 0.0) && gate(550.0, 0.0));
        let bands = [(550.0, 0.01), (560.0, 0.1), (570.0, 1.0), (590.0, 5.0)];
        for (edge, threshold) in bands {
            let above = f32::next_up(edge);
            assert!(!gate(above, 0.0), "{above}");
            assert!(gate(above, threshold), "{above} {threshold}");
            assert!(gate(above, -threshold), "{above} {threshold}");
            let less = f32::next_down(threshold);
            assert!(!gate(above, less), "{above} {threshold}");
        }
        for (edge, threshold) in [(560.0, 0.01), (570.0, 0.1), (590.0, 1.0)] {
            assert!(gate(edge, threshold), "{edge} {threshold}");
        }
    }

    /// The band edge is the float32 sum `lowest + 10`, compared inclusively.
    #[test]
    fn the_ten_foot_edge_is_inclusive_on_the_float32_sum() {
        let last: f32 = 560.20654;
        let lowest = last - 10.0;
        assert_eq!(lowest + 10.0, last);
        assert!(last_face_gate(lowest, last, 0.0));
        assert!(!last_face_gate(f32::next_down(lowest), last, 0.0));
    }

    /// The `DSNormalDepth` line of the p03 fixture, rows 327, 328, 418 and 419 (the same float32
    /// values in shortest form): the last face is dry at 560.20654 ft, so the line is weighted
    /// exactly while its lowest stage is within 10 ft of it.
    #[test]
    fn fixture_normal_depth_switch_rows() {
        let last: f32 = 560.20654;
        for (lowest, expected) in [
            (550.2015, false),
            (550.2663, true),
            (550.2125, true),
            (550.1878, false),
        ] {
            assert_eq!(last_face_gate(lowest, last, 0.0), expected, "{lowest}");
        }
    }

    /// The gate reads the last face in the list, not the highest one.
    #[test]
    fn the_gate_reads_the_last_face_not_the_highest() {
        let line = normal_depth_line_stage;
        let high_first = [[600.0, 0.0], [540.0, 1000.0], [541.0, 500.0]];
        let high_last = [[541.0, 500.0], [540.0, 1000.0], [600.0, 0.0]];
        assert_eq!(line(&high_first, true), weighted(&high_first));
        assert_ne!(weighted(&high_first), 540.0);
        assert_eq!(line(&high_last, true), 540.0);
        assert_eq!(line(&high_last, false), weighted(&high_last));
    }

    /// A row rests on an unconfirmed flow threshold only with rain, a flowing line, and a last
    /// face more than 10 ft above the lowest stage that carries flow, when the weighted mean
    /// differs from the lowest stage.
    #[test]
    fn rows_that_rest_on_an_unconfirmed_threshold() {
        let rests = line_stage_rests_on_assumption;
        // A last face 15 ft up carrying 0.5 cfs: the 0.01 cfs threshold decides the row.
        let wet_high = [[540.0, 300.0], [541.5, 200.0], [555.0, 0.5]];
        assert!(rests(&wet_high, true));
        assert_eq!(
            normal_depth_line_stage(&wet_high, true),
            weighted(&wet_high)
        );
        assert!(!rests(&wet_high, false));
        // A dry last face above 10 ft keeps the lowest stage under any threshold.
        assert!(!rests(&[[540.0, 300.0], [607.0, 0.0]], true));
        assert!(!rests(&[[540.0, 300.0], [607.0, -0.0]], true));
        // Within 10 ft the edge decides, whatever the last face carries.
        assert!(!rests(&[[540.0, 300.0], [550.0, 5.0]], true));
        // A line without flow writes the lowest stage whatever the gate.
        assert!(!rests(&[[540.0, 4e-6], [555.0, 4e-6]], true));
        // The weighted mean rounds to the lowest stage: the gate does not change the row.
        assert!(!rests(&[[540.0, 1.0e9], [555.0, 1.0e-3]], true));
        assert!(!rests(&[], true));
    }
}
