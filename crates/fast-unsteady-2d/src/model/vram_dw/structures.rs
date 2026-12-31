//! The same-mesh connections of a resident run.
//!
//! The device solves the mesh, the host evaluates the structures: gates, culverts, pipes of a
//! breach and weir equations go through the host driver's own [`StructureFlux`], at the stages of
//! the few cells it reads, at the start of a step and entering every later outer iteration. The
//! device holds the flows with their tangents through that iteration, as the host solver does.
//! An overflow through crest tables needs no such exchange, and a run without an outlet makes
//! none: it takes the plain device step.
//!
//! An open breach moves no water through a transfer either. It cuts the crest tables of the faces
//! under it and lowers the beds beside them, and the device reads those sections from the next
//! step on ([`DwSections`]).
//!
//! The host keeps full-size state vectors in which only the watched entries are filled, so the
//! connection code runs unchanged on them. Every other entry is NaN: a read that the watch list
//! misses shows in the results at once.

use super::super::regions::{GateFlow, applied_gates};
use super::VramSession;
use crate::cell_beds::CellBeds;
use crate::dw::{InteriorFlux, Step, Transfer, TransferMode};
use crate::forcing::{CutFace, FaceForcing, interior_face_area};
use crate::gate_coupling::FlowTolerance;
use crate::geometry::FlowArea;
use crate::mesh::Mesh;
use crate::same_mesh::STOP_KEYS;
use crate::same_mesh_breach::BreachState;
use crate::same_mesh_link::{SameMeshLink, StructureFlux};
use crate::same_mesh_weir::WeirWater;
use fast_unsteady_gpu_dw_cuda::{
    CudaDwStepOutput, CudaDwTransfer, DW_LINK_LOCAL, DW_LINK_RESUME, DW_LINK_START, DW_SECTION_CUT,
    DW_SECTION_OWN, DW_SECTION_PRESCRIBED, DwSections, DwVramStepInput,
};
use fast_unsteady_results::twod::MeshLinkSample;
use std::collections::BTreeMap;
use std::sync::Arc;

pub(in crate::model) struct VramConnections<'a> {
    area: &'a FlowArea,
    links: Vec<&'a SameMeshLink>,
    breaches: Vec<BreachState>,
    /// The plan's 1D-2D flow tolerances (`Model::gate_flow_tolerance`).
    tolerance: Option<FlowTolerance>,
    /// The most transfers one evaluation gives; 0 without an outlet.
    capacity: usize,
    /// The part of each transfer the next step moves (`StructureFlux::fraction`).
    pub(super) fraction: f32,
    /// The beds after the last step.
    beds: Arc<CellBeds>,
    /// The beds and the cut crests the last step read, and the sections the device holds.
    step_beds: Arc<CellBeds>,
    step_cuts: Vec<CutFace>,
    sections: DwSections,
    /// The stage of the last step's last structure evaluation; NaN before any.
    gate_stage: Vec<f64>,
    /// The transfers the last step took.
    gate_applied: Vec<Transfer>,
    /// The weir-equation flows the last step started with, by face, from its first cell to its
    /// second.
    start_replaced: Vec<(usize, f64)>,
    /// The flow areas the last step's velocities at weir-equation faces are reported over.
    weir_areas: Vec<(usize, f64)>,
    cells: Vec<usize>,
    faces: Vec<usize>,
    stage: Vec<f64>,
    start: Vec<f64>,
    /// The stage the last structure evaluation took the face points of a weir-equation crest from.
    points: Vec<f64>,
    discharge: Vec<f64>,
    buffers: [Vec<f64>; 3],
    /// Rows of every connection at the start and after each accepted step.
    pub(super) rows: Vec<Vec<MeshLinkSample>>,
}

impl<'a> VramConnections<'a> {
    /// The connections of `links` in `area`, starting from `state`.
    pub(super) fn new(
        links: Vec<&'a SameMeshLink>,
        area: &'a FlowArea,
        tolerance: Option<FlowTolerance>,
        state: &Step,
    ) -> Self {
        let (cells, faces) = watched_entries(
            &area.mesh,
            links
                .iter()
                .map(|link| (link.read_cells(), &link.layout.faces[..])),
        );
        let buffers = [
            vec![0.0; cells.len()],
            vec![0.0; cells.len()],
            vec![0.0; faces.len()],
        ];
        let mut stage = vec![f64::NAN; state.stage.len()];
        for &cell in &cells {
            stage[cell] = state.stage[cell];
        }
        let mut discharge = vec![f64::NAN; state.discharge.len()];
        for &face in &faces {
            discharge[face] = state.discharge[face];
        }
        let beds = Arc::new(CellBeds::of(&area.mesh));
        Self {
            area,
            breaches: links.iter().map(|_| BreachState::default()).collect(),
            capacity: links.iter().map(|link| link.most_transfers()).sum(),
            links,
            tolerance,
            fraction: 1.0,
            step_beds: Arc::clone(&beds),
            beds,
            step_cuts: Vec::new(),
            sections: DwSections::default(),
            gate_stage: vec![f64::NAN; stage.len()],
            gate_applied: Vec::new(),
            start_replaced: Vec::new(),
            weir_areas: Vec::new(),
            cells,
            faces,
            start: stage.clone(),
            points: stage.clone(),
            stage,
            discharge,
            buffers,
            rows: Vec::new(),
        }
    }

    /// Whether a connection of `links` needs the plugin's structure entry points.
    pub(super) fn need_structures(links: &[SameMeshLink]) -> bool {
        links
            .iter()
            .any(|link| link.has_outlets() || link.breach_identity().is_some())
    }

    pub(super) fn register(&self, session: &mut VramSession) -> Result<(), String> {
        session
            .set_watch(&self.cells, &self.faces)
            .map_err(|e| format!("same-mesh connection watch: {e}"))
    }

    pub(super) fn breaches(&self) -> Vec<BreachState> {
        self.breaches.clone()
    }

    /// Take back the breaches of before a step that is not accepted; [`Self::finish_step`] had
    /// not seen it.
    pub(super) fn set_breaches(&mut self, breaches: Vec<BreachState>) {
        self.breaches = breaches;
    }

    /// The beds as the last step left them.
    pub(super) fn beds(&self) -> &CellBeds {
        &self.beds
    }

    /// The faces whose flow a weir equation prescribes, left out of the pressure gradients.
    pub(super) fn omit_pressure_faces(&self, forcing: &mut FaceForcing<'_>) {
        forcing.omit_structure_pressure_faces(
            self.links
                .iter()
                .flat_map(|link| link.equation_pressure_faces()),
        );
    }

    /// Start the step of `seconds` that ends at `sample_time` from the last accepted stage: grow
    /// the breaches, stop where the host stops, and hand the device the sections the step reads.
    pub(super) fn begin_step(
        &mut self,
        session: &mut VramSession,
        sample_time: f64,
        seconds: f64,
    ) -> Result<(), String> {
        let hour = (sample_time / 3600.0) as f32;
        // A warm-up step ends at time zero, where no breach starts.
        let span = [(sample_time - seconds).max(0.0), sample_time];
        self.step_beds = Arc::clone(&self.beds);
        let water = (self.area, &*self.step_beds);
        for (link, breach) in self.links.iter().zip(&mut self.breaches) {
            link.begin_breach_step(breach, water, &self.stage, span)?;
            link.check_crest_reads(water, &self.stage, hour, breach)?;
            link.check_gate_state(&self.stage, hour)?;
        }
        self.step_cuts.clear();
        let cut = self.breaches.iter().flat_map(BreachState::cut_faces);
        self.step_cuts.extend(cut.cloned());
        let sections = self.device_sections();
        if sections != self.sections {
            session.set_sections(&sections)?;
            self.sections = sections;
        }
        Ok(())
    }

    /// The faces the next step reads through other sections than their own, as the host forcing
    /// takes them: those of a cell a breach lowered at the beds as they stand (the ordinary face
    /// kernel covers the cells a crest lowered at the start), those a breach has cut
    /// through the cut crest, and none for a face whose flow a weir equation prescribes.
    fn device_sections(&self) -> DwSections {
        let mesh = &self.area.mesh;
        let mut listed: BTreeMap<usize, (u8, &[[f32; 4]])> = self
            .step_beds
            .dropped()
            .flat_map(|cell| mesh.cell_faces(cell).iter().map(|entry| entry.face))
            .filter(|&face| mesh.boundary_cell(face).is_none())
            .map(|face| (face, (DW_SECTION_OWN, &[][..])))
            .collect();
        for cut in &self.step_cuts {
            listed.insert(cut.face, (DW_SECTION_CUT, &cut.curve));
        }
        for face in self.links.iter().flat_map(|l| l.equation_pressure_faces()) {
            listed.insert(face, (DW_SECTION_PRESCRIBED, &[]));
        }
        let mut sections = DwSections::default();
        for (face, (kind, rows)) in listed {
            sections.faces.push(face as i32);
            sections.kinds.push(kind);
            sections.rows.extend_from_slice(rows);
            sections.row_ends.push(sections.rows.len() as u32);
        }
        sections.cells = (self.step_beds.dropped())
            .map(|cell| {
                let bed = self.step_beds.levels()[cell] as f32;
                (cell as i32, bed, self.step_beds.table_stage(cell, 0.0))
            })
            .collect();
        sections
    }

    /// Take the step [`Self::begin_step`] started, with the structure flows of the outlets.
    pub(super) fn step(
        &mut self,
        session: &mut VramSession,
        input: &DwVramStepInput<'_>,
        gridded: bool,
        sample_time: f64,
    ) -> Result<CudaDwStepOutput, String> {
        let mut sources = Vec::new();
        for (cell, rate) in (self.step_beds).missing_water(self.area, &self.stage, input.dt) {
            if sources.is_empty() {
                let none = || vec![0.0; self.area.mesh.physical_cell_count];
                sources = input.source_rates.map_or_else(none, <[f64]>::to_vec);
            }
            sources[cell] += rate;
        }
        let with_sources;
        let input = if sources.is_empty() {
            input
        } else {
            with_sources = DwVramStepInput {
                source_rates: Some(&sources),
                ..*input
            };
            &with_sources
        };
        if self.capacity == 0 {
            return session.step(input, gridded, None);
        }
        let mesh = &self.area.mesh;
        let flux = StructureFlux {
            links: &self.links,
            breaches: &self.breaches,
            area: self.area,
            beds: &self.step_beds,
            start: &self.stage,
            before: &self.start,
            hour: (sample_time / 3600.0) as f32,
            last: Default::default(),
            tolerance: self.tolerance,
            applied: Default::default(),
            entered: Default::default(),
            last_read_start: Default::default(),
            fraction: self.fraction,
        };
        let (cells, gate_stage) = (&self.cells, &mut self.gate_stage);
        let start_replaced = &mut self.start_replaced;
        // The transfers the full mesh holds and the stages it evaluated them at, those a local
        // grid holds, and the host's own reason for a stop.
        let (mut held, mut held_stage): (Vec<Transfer>, Vec<f64>) = (Vec::new(), Vec::new());
        let mut local: Vec<Transfer> = Vec::new();
        let mut stop = None;
        let mut evaluate = |phase: i32, iteration: usize, stages: &[f64]| {
            let resumed = phase == DW_LINK_RESUME;
            let read = if resumed { &held_stage[..] } else { stages };
            for (&cell, &stage) in cells.iter().zip(read) {
                gate_stage[cell] = stage;
            }
            if resumed {
                flux.applied(&held);
                return Ok((device_transfers(mesh, &held, gate_stage), false));
            }
            let mut fresh = flux.transfers(gate_stage)?;
            let moving = match phase {
                DW_LINK_START => {
                    start_replaced.clear();
                    start_replaced.extend(
                        fresh
                            .iter()
                            .filter(|t| matches!(t.mode, TransferMode::ReplaceFace))
                            .map(|t| (t.face, t.sign * t.discharge)),
                    );
                    false
                }
                DW_LINK_LOCAL => flux.relax(&mut fresh, &local, iteration)?,
                _ => flux.relax(&mut fresh, &held, iteration)?,
            };
            flux.applied(&fresh);
            let out = device_transfers(mesh, &fresh, gate_stage);
            local.clone_from(&fresh);
            if phase != DW_LINK_LOCAL {
                held = fresh;
                held_stage.clear();
                held_stage.extend_from_slice(stages);
            }
            Ok((out, moving))
        };
        let mut answer = |phase: i32, iteration: i32, stages: &[f64], out: &mut Vec<_>| {
            let iteration = usize::try_from(iteration).unwrap_or(0);
            let (flows, moving) = evaluate(phase, iteration, stages)
                .inspect_err(|error: &String| stop = Some(error.clone()))?;
            out.extend(flows);
            Ok(moving)
        };
        let result = session.step(input, gridded, Some((self.capacity, &mut answer)));
        self.gate_applied = flux.applied.take();
        self.points.clear();
        self.points.extend_from_slice(flux.last_face_point_stage());
        // A stop of the structures reports under its own words, not as a device error.
        result.map_err(|error| stop.unwrap_or(error))
    }

    /// After the step that ended at `sample_time`: take its watched values, stop where the host
    /// stops, and lower the beds its breach has cut. The step's face velocities can be read from
    /// here on.
    pub(super) fn finish_step(
        &mut self,
        session: &mut VramSession,
        sample_time: f64,
    ) -> Result<(), String> {
        self.refresh(session)?;
        let hour = (sample_time / 3600.0) as f32;
        self.weir_areas.clear();
        let water = WeirWater {
            stage: &self.gate_stage,
            start: &self.points,
            beds: &self.step_beds,
        };
        for link in &self.links {
            self.weir_areas
                .extend(link.overflow_velocity_sections(water));
        }
        if !self.weir_areas.is_empty() {
            session.set_face_areas(&self.weir_areas)?;
        }
        for (group, (link, breach)) in self.links.iter().zip(&self.breaches).enumerate() {
            let (beds, stage) = (&self.step_beds, &self.stage);
            link.check_gate_state(stage, hour)?;
            link.check_breach(breach, beds, stage)?;
            link.check_outlet_source(&self.gate_applied, group, beds, stage, hour)?;
        }
        let cut = self.breaches.iter().flat_map(BreachState::new_cut);
        // The device does not say which cells its last local grid held: all of them count as solved.
        let after = (self.beds).after_step(&self.area.mesh, cut, &self.stage, None);
        if let Some(lowered) = after {
            self.beds = Arc::new(lowered);
        }
        Ok(())
    }

    /// Take the watched values of the last device step (or of the registration).
    pub(super) fn refresh(&mut self, session: &mut VramSession) -> Result<(), String> {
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

    /// Give `forcing` the crests and beds the last step read, before its update is replayed.
    pub(super) fn set_step_sections(&self, forcing: &mut FaceForcing<'_>) {
        forcing.set_cut_faces(self.step_cuts.clone());
        forcing.set_beds(&self.step_beds);
    }

    /// Give a replayed update the weir-equation flows of the last step and the areas their
    /// velocities are reported over.
    pub(super) fn set_step_flows(&self, forcing: &mut FaceForcing<'_>) {
        for &(face, discharge) in &self.start_replaced {
            forcing.add_interior_transfer(face, discharge);
        }
        for &(face, area) in &self.weir_areas {
            forcing.record_interior_weir_area(face, area);
        }
    }

    /// The flow area the last step used at a connection face (`FaceForcing::output_face_area`).
    fn step_face_area(&self, face: usize) -> f64 {
        if let Some(&(_, area)) = self.weir_areas.iter().rev().find(|(f, _)| *f == face) {
            return area.abs();
        }
        let mut prescribed = self.links.iter().flat_map(|l| l.equation_pressure_faces());
        if prescribed.any(|f| f == face) {
            return 0.0;
        }
        interior_face_area(
            self.area,
            &self.step_beds,
            &self.step_cuts,
            face,
            &self.start,
        )
    }

    /// The gate flows the last accepted step applied, for the calibration regions.
    pub(super) fn applied_gates(&self) -> Vec<GateFlow> {
        applied_gates(
            self.links.iter().copied(),
            &self.gate_applied,
            &self.area.mesh,
            [&self.stage, &self.gate_stage],
        )
    }

    /// The connection rows at the last accepted state, as the host driver takes them after each
    /// step (`AreaRun::same_mesh_samples`). `stepped` is false before any step.
    pub(super) fn record(&mut self, hour: f32, stepped: bool) -> Result<(), String> {
        // The outlets read the stage of the last evaluation; no other connection reads it.
        let used = if stepped && self.capacity > 0 {
            &self.gate_stage
        } else {
            &self.stage
        };
        let rows = self
            .links
            .iter()
            .zip(&self.breaches)
            .enumerate()
            .map(|(group, (link, breach))| {
                let taken: Vec<Transfer> = self
                    .gate_applied
                    .iter()
                    .filter(|t| t.group == group)
                    .copied()
                    .collect();
                // A connection without a gate reports the stage its last step started from,
                // unless that step moved water through a breach pipe.
                let report = if link.reports_step_start() && !breach.piping() {
                    &self.start
                } else if link.reports_last_evaluation() {
                    used
                } else {
                    &self.stage
                };
                link.result_sample(
                    (self.area, &self.beds),
                    [used, &self.points],
                    &self.stage,
                    report,
                    &self.discharge,
                    hour,
                    &taken,
                    breach,
                    &|face| self.step_face_area(face),
                )
            })
            .collect::<Result<Vec<_>, String>>()?;
        self.rows.push(rows);
        Ok(())
    }
}

/// Name the area and the time in a stop of a step, as the host driver does: a stop that carries
/// its own stable key reports under it, unwrapped.
pub(super) fn step_error(area: &str, when: &str, error: String) -> String {
    if STOP_KEYS.iter().any(|key| error.starts_with(key)) {
        error
    } else {
        format!("{area:?} {when}: {error}")
    }
}

/// The transfers as the device holds them: the flow from the first of its two cells to the second
/// ([`Transfer::cells`]), with its slope in either cell's stage about the stages of the evaluation.
/// Only the upstream cell has a slope, as in the host's matrix.
fn device_transfers(mesh: &Mesh, transfers: &[Transfer], stage: &[f64]) -> Vec<CudaDwTransfer> {
    transfers
        .iter()
        .map(|t| {
            let [a, b] = t.cells(mesh);
            let face = match t.mode {
                TransferMode::ReplaceFace => t.face as i32,
                TransferMode::AddBetweenCells { .. } => -1,
            };
            let [slope_a, slope_b] = if t.cell == a {
                [t.slope, 0.0]
            } else {
                [0.0, -t.slope]
            };
            CudaDwTransfer {
                cell_a: a as i32,
                cell_b: b as i32,
                face,
                _pad: 0,
                flow: t.sign * t.discharge,
                slope_a,
                slope_b,
                entry_a: stage[a],
                entry_b: stage[b],
            }
        })
        .collect()
}

/// The physical cells and faces a connection's host code reads, sorted and without repeats:
/// per connection the listed cells and faces, and both cells of each face. Ghost cells are never
/// read by the connection code and are left out.
fn watched_entries<'s>(
    mesh: &Mesh,
    connections: impl Iterator<Item = (Vec<usize>, &'s [usize])>,
) -> (Vec<usize>, Vec<usize>) {
    let (mut cells, mut faces) = (Vec::new(), Vec::new());
    for (read, crossed) in connections {
        cells.extend(read);
        cells.extend(crossed.iter().flat_map(|&face| mesh.faces[face].cells));
        faces.extend_from_slice(crossed);
    }
    cells.retain(|&cell| cell < mesh.physical_cell_count);
    for list in [&mut cells, &mut faces] {
        list.sort_unstable();
        list.dedup();
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forcing::tests::two_cell_area;

    /// The device watches the physical cells and faces a connection reads, each once: the cells
    /// the connection lists and both cells of each connection face, ghost cells left out, across
    /// connections that share cells and faces.
    #[test]
    fn connection_watch_lists_each_physical_cell_and_face_once() {
        let area = two_cell_area();
        // Faces: 0 = cells [0, 2 (ghost)], 1 = [1, 3 (ghost)], 2 = [0, 1].
        let first = (vec![0, 1], &[2, 0][..]);
        let second = (vec![1], &[2][..]);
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

    /// Whichever cell is upstream, the device flow runs from the transfer's first cell to its second
    /// and follows the host's tangent. A culvert's two cells need not be those of its face.
    #[test]
    fn a_transfer_keeps_its_flow_and_tangents_on_the_device() {
        let area = two_cell_area();
        let entry = [102.0, 101.0, 100.5];
        for side in [0, 1] {
            for (mode, cells) in [
                (TransferMode::ReplaceFace, [0, 1]),
                (TransferMode::AddBetweenCells { cells: [2, 1] }, [2, 1]),
            ] {
                let (cell, sign) = (cells[side], [1.0, -1.0][side]);
                let host = Transfer {
                    face: 2,
                    cell,
                    sign,
                    toward: 1.0,
                    group: 0,
                    discharge: 40.0,
                    slope: 7.0,
                    mode,
                    evaluated: 40.0,
                    open_area: 0.0,
                    submergence: 0.0,
                };
                let device = device_transfers(&area.mesh, &[host], &entry)[0];
                assert_eq!([device.cell_a, device.cell_b], cells.map(|c| c as i32));
                let replaced = if mode == TransferMode::ReplaceFace {
                    2
                } else {
                    -1
                };
                assert_eq!(device.face, replaced);
                for stage in [entry, [102.5, 100.25, 101.0]] {
                    let flow = 40.0 + 7.0 * (stage[cell] - entry[cell]);
                    let taken = device.flow
                        + device.slope_a * (stage[cells[0]] - device.entry_a)
                        + device.slope_b * (stage[cells[1]] - device.entry_b);
                    assert_eq!(taken, sign * flow);
                }
            }
        }
    }

    /// A stop with a key of its own reads the same on every backend.
    #[test]
    fn a_keyed_stop_is_not_wrapped() {
        let keyed = format!("{}: gate", STOP_KEYS[0]);
        assert_eq!(step_error("Area", "at t=60 s", keyed.clone()), keyed);
        assert_eq!(
            step_error("Area", "at t=60 s", "no solve".into()),
            "\"Area\" at t=60 s: no solve"
        );
    }
}
