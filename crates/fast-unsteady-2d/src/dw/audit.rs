//! Opt-in, observe-only volume ledger for the diffusion-wave step.
//!
//! Set `FAST_UNSTEADY_VOLUME_AUDIT=1` (or call [`DiffusionWave::set_volume_audit`]) to print one
//! `volume-audit` line to stderr per accepted step. It reads the step after it is accepted and
//! changes nothing in it. When off, the only cost is one `Option` test per step.
//!
//! With `r_i = b_i - V_i(η_i) - (Tη)_i` at the accepted stage `η` (before the bed clamp),
//! summing the rows of the solved system gives (Wave 1 T3.1)
//!
//! ```text
//! ΔV - Δt·BC = -Σ r_i
//! ```
//!
//! where `Δt·BC` is the net volume the solved system let in (sources, prescribed discharges and
//! stage faces with the weights in the matrix). The acceptance test does not look at dry cells,
//! so the ledger splits `Σ|r_i|` into wet and dry parts. It bounds volume, not stage.
//!
//! Full-mesh steps use the solver's own residual vector. A step that ends on a partial grid has
//! no full-mesh residual, so the ledger evaluates `r` itself from the same system.
//!
//! [`DiffusionWave::set_volume_audit`]: super::DiffusionWave::set_volume_audit

use super::{FaceTerm, RESIDUAL_AREA_FRACTION, StageFace, StepControls};
use crate::geometry::FlowArea;
use crate::htab::cell_storage;
use std::sync::OnceLock;

/// Volume ledger of one accepted step. Volumes are in the model's cubic units and positive
/// boundary volume is into the domain.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct VolumeAudit {
    /// Count of audited steps of this engine, warm-up included.
    pub step: u64,
    /// The step ended on a partial grid, so the residual was evaluated by the ledger.
    pub partial_grid: bool,
    pub solves: usize,
    /// Change of stored volume.
    pub delta_volume: f64,
    /// `Δt·BC` as the solved system saw it.
    pub boundary_volume: f64,
    /// `Δt·BC` from the reported face discharges. It differs from `boundary_volume` where a later
    /// outer iteration solves with a stage-face weight other than `θ·Δt` times the conductance.
    pub reported_boundary_volume: f64,
    pub sum_residual: f64,
    pub abs_residual_wet: f64,
    pub abs_residual_dry: f64,
    pub max_abs_residual_dry: f64,
    pub max_residual_dry_cell: Option<usize>,
    /// Dry cells that would fail the wet-cell volume test.
    pub dry_cells_over_tolerance: usize,
    /// Wet cells that fail it at the accepted stage.
    pub wet_cells_over_tolerance: usize,
    /// Largest wet-cell residual depth at the accepted stage.
    pub residual_depth: f64,
    /// The residual depth written to the iteration records. Native reports the value tested
    /// before the last correction when that test already passed, so it can lag `residual_depth`.
    pub reported_residual_depth: f64,
    pub cumulative_defect: f64,
    pub cumulative_reported_defect: f64,
}

impl VolumeAudit {
    /// `ΔV - Δt·BC` of the solved system; equals `-sum_residual` up to rounding.
    pub fn defect(&self) -> f64 {
        self.delta_volume - self.boundary_volume
    }

    /// `ΔV - Δt·BC` using the reported discharges.
    pub fn reported_defect(&self) -> f64 {
        self.delta_volume - self.reported_boundary_volume
    }

    /// `Σ|r_i|`, the bound on `|defect()|` (Wave 1 T3.8).
    pub fn abs_residual(&self) -> f64 {
        self.abs_residual_wet + self.abs_residual_dry
    }

    fn line(&self, area: &str) -> String {
        format!(
            "volume-audit area={area:?} step={} grid={} solves={} dV={:.6e} bc={:.6e} \
             defect={:.6e} sum_r={:.6e} reported_defect={:.6e} cum_defect={:.6e} \
             cum_reported_defect={:.6e} abs_r_wet={:.6e} abs_r_dry={:.6e} max_abs_r_dry={:.6e} \
             max_dry_cell={} dry_over_tol={} wet_over_tol={} res_depth={:.6e} \
             reported_res_depth={:.6e}{}",
            self.step,
            if self.partial_grid { "partial" } else { "full" },
            self.solves,
            self.delta_volume,
            self.boundary_volume,
            self.defect(),
            self.sum_residual,
            self.reported_defect(),
            self.cumulative_defect,
            self.cumulative_reported_defect,
            self.abs_residual_wet,
            self.abs_residual_dry,
            self.max_abs_residual_dry,
            self.max_residual_dry_cell.map_or(-1, |cell| cell as i64),
            self.dry_cells_over_tolerance,
            self.wet_cells_over_tolerance,
            self.residual_depth,
            self.reported_residual_depth,
            if self.dry_cells_over_tolerance > 0 {
                " DRY-RESIDUAL-OVER-WET-TOLERANCE"
            } else {
                ""
            },
        )
    }
}

/// `FAST_UNSTEADY_VOLUME_AUDIT=1`, read once.
pub(crate) fn env_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED
        .get_or_init(|| std::env::var("FAST_UNSTEADY_VOLUME_AUDIT").is_ok_and(|v| v.trim() == "1"))
}

/// The accepted step's linear system, borrowed from the engine.
pub(super) struct StepSystem<'a> {
    pub area: &'a FlowArea,
    pub previous_stage: &'a [f64],
    pub source_rates: &'a [f64],
    pub face_terms: &'a [FaceTerm],
    /// Matrix weight of each interior face.
    pub face_weights: &'a [f64],
    /// Matrix weight of each stage face in the accepted outer iteration.
    pub stage_weights: &'a [f64],
    pub stage_faces: &'a [StageFace],
    /// Right-hand side without the stage-face terms.
    pub target: &'a [f64],
    pub controls: StepControls,
}

impl StepSystem<'_> {
    fn residual(&self, stage: &[f64]) -> Vec<f64> {
        let mesh = &self.area.mesh;
        let mut residual: Vec<f64> = (0..stage.len())
            .map(|i| self.target[i] - self.volume(i, stage[i]).0)
            .collect();
        for (face, term) in self.face_terms.iter().enumerate() {
            if let FaceTerm::Interior { .. } = term {
                let [a, b] = mesh.faces[face].cells;
                let flow = self.face_weights[face] * (stage[a] - stage[b]);
                residual[a] -= flow;
                residual[b] += flow;
            }
        }
        for sf in self.stage_faces {
            residual[sf.cell] -= self.stage_weights[sf.index] * (stage[sf.cell] - sf.elevation);
        }
        residual
    }

    fn volume(&self, cell: usize, stage: f64) -> (f64, f64) {
        cell_storage(
            self.area.tables.cell_volume.curve(cell),
            f64::from(self.area.mesh.cells[cell].surface_area),
            stage,
        )
    }
}

/// Running totals of one engine.
#[derive(Default)]
pub(super) struct Auditor {
    steps: u64,
    cumulative_defect: f64,
    cumulative_reported_defect: f64,
    pub(super) last: Option<VolumeAudit>,
}

impl Auditor {
    /// Record an accepted step. `stage` is the accepted stage before the bed clamp, `residual`
    /// the solver's residual at it (or `None` after a partial grid), and `discharge` the reported
    /// face discharges.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record(
        &mut self,
        system: &StepSystem<'_>,
        stage: &[f64],
        residual: Option<&[f64]>,
        discharge: &[f64],
        solves: usize,
        reported_residual_depth: f64,
    ) {
        let mesh = &system.area.mesh;
        let dt = system.controls.seconds;
        let theta = system.controls.theta;
        let explicit = (1.0 - theta) * dt;
        let evaluated;
        let r = match residual {
            Some(r) => r,
            None => {
                evaluated = system.residual(stage);
                &evaluated
            }
        };
        let mut audit = VolumeAudit {
            partial_grid: residual.is_none(),
            solves,
            reported_residual_depth,
            ..VolumeAudit::default()
        };
        for (i, (&z, &residual)) in stage.iter().zip(r).enumerate() {
            let (volume, surface) = system.volume(i, z);
            audit.delta_volume += volume - system.volume(i, system.previous_stage[i]).0;
            let source = dt * system.source_rates[i];
            audit.boundary_volume += source;
            audit.reported_boundary_volume += source;
            audit.sum_residual += residual;
            let cell = &mesh.cells[i];
            let area = surface.max(RESIDUAL_AREA_FRACTION * f64::from(cell.surface_area));
            let depth = residual.abs() / area;
            let over = depth >= system.controls.volume_tolerance;
            if z > f64::from(cell.minimum_elevation) {
                audit.abs_residual_wet += residual.abs();
                audit.residual_depth = audit.residual_depth.max(depth);
                audit.wet_cells_over_tolerance += usize::from(over);
            } else {
                audit.abs_residual_dry += residual.abs();
                if residual.abs() > audit.max_abs_residual_dry {
                    audit.max_abs_residual_dry = residual.abs();
                    audit.max_residual_dry_cell = Some(i);
                }
                audit.dry_cells_over_tolerance += usize::from(over);
            }
        }
        for (face, term) in system.face_terms.iter().enumerate() {
            if let FaceTerm::Flux { discharge } = *term
                && let Some((_, sign)) = mesh.boundary_cell(face)
            {
                let outflow = dt * f64::from(sign) * discharge;
                audit.boundary_volume -= outflow;
                audit.reported_boundary_volume -= outflow;
            }
        }
        for sf in system.stage_faces {
            let FaceTerm::Stage { conductance, .. } = system.face_terms[sf.index] else {
                continue;
            };
            let old = explicit * conductance * (system.previous_stage[sf.cell] - sf.elevation);
            audit.boundary_volume -=
                system.stage_weights[sf.index] * (stage[sf.cell] - sf.elevation) + old;
            if let Some((_, sign)) = mesh.boundary_cell(sf.index) {
                audit.reported_boundary_volume -=
                    theta * dt * f64::from(sign) * discharge[sf.index] + old;
            }
        }
        self.steps += 1;
        self.cumulative_defect += audit.defect();
        self.cumulative_reported_defect += audit.reported_defect();
        audit.step = self.steps;
        audit.cumulative_defect = self.cumulative_defect;
        audit.cumulative_reported_defect = self.cumulative_reported_defect;
        eprintln!("{}", audit.line(&system.area.name));
        self.last = Some(audit);
    }
}

#[cfg(all(test, feature = "faer"))]
mod tests {
    use super::super::tests::synthetic_flow_area;
    use super::super::{DiffusionWave, FacePressure, PreparedFaces, Step, faer_solver};
    use super::*;
    use crate::htab::{FaceMemo, HydraulicTables, Tables};
    use crate::mesh::{Cell, Face, Mesh, OrientedFace};

    const CELL_AREA: f64 = 1e4;

    /// Two square cells joined by one face, with `V = A·max(z - bed, 0)`.
    fn two_cell_area(beds: [f32; 2]) -> FlowArea {
        let cells = beds
            .iter()
            .enumerate()
            .map(|(i, &bed)| Cell {
                center: [50.0 + 100.0 * i as f64, 50.0],
                minimum_elevation: bed,
                surface_area: CELL_AREA as f32,
                faces: i..i + 1,
            })
            .collect();
        let faces = vec![Face {
            cells: [0, 1],
            points: [0, 1],
            unit_normal: [1.0, 0.0],
            length: 100.0,
            minimum_elevation: beds[0].max(beds[1]),
        }];
        let oriented = [1, -1]
            .map(|orientation| OrientedFace {
                face: 0,
                orientation,
            })
            .to_vec();
        let mesh = Mesh::with_edge_vectors(
            cells,
            faces,
            vec![[100.0, 0.0], [100.0, 100.0]],
            2,
            oriented,
        );
        let tables = HydraulicTables {
            cell_volume: Tables {
                ranges: vec![0..2, 2..4],
                values: beds
                    .iter()
                    .flat_map(|&bed| [[bed, 0.0], [bed + 100.0, 100.0 * CELL_AREA as f32]])
                    .collect(),
            },
            face_area: Tables {
                ranges: std::iter::once(0..0).collect(),
                values: Vec::new(),
            },
            face_memo: FaceMemo::new(1),
        };
        FlowArea {
            name: "TwoCell".into(),
            mesh,
            tables,
        }
    }

    fn two_cell_step(beds: [f32; 2], stage: [f64; 2], weight: f64) -> (Step, VolumeAudit, f32) {
        let area = two_cell_area(beds);
        let mut dw = DiffusionWave::new(&area, faer_solver()).unwrap();
        dw.set_volume_audit(true);
        let controls = StepControls {
            seconds: 1.0,
            theta: 1.0,
            stage_tolerance: 0.01,
            volume_tolerance: 0.01,
            max_iterations: 20,
        };
        let terms = [FaceTerm::Interior {
            conductance: weight,
        }];
        let step = dw.step(&stage, &terms, &[0.0; 2], controls).unwrap();
        let audit = *dw.volume_audit().unwrap();
        (step, audit, dw.diagnostics().residual.0)
    }

    fn stored(step: &Step, beds: [f32; 2]) -> f64 {
        step.stage
            .iter()
            .zip(beds)
            .map(|(&z, bed)| CELL_AREA * (z - f64::from(bed)).max(0.0))
            .sum()
    }

    /// The upper cell drains below its bed, is skipped by the volume and stage tests while it
    /// still holds a residual, and the accepted step has more water than it started with. The
    /// expected volumes come from an independent two-cell Python replica of this loop.
    #[test]
    fn two_cell_dry_residual_creates_the_volume_the_ledger_reports() {
        let beds = [10.0, 0.0];
        // (θ·Δt·C, volume created by the Python replica in ft³)
        for (weight, replica) in [(100.0, 0.0), (1000.0, 1026.654), (3000.0, 375.518)] {
            let (step, audit, _) = two_cell_step(beds, [10.5, 1.0], weight);
            let created = stored(&step, beds) - 15_000.0;
            assert!(
                (created - replica).abs() < 1e-3,
                "w={weight}: created {created} ft^3, replica {replica}"
            );
            // Closed domain: ΔV - Δt·BC = ΔV = -Σr, on the solver's own residual.
            assert!(!audit.partial_grid);
            assert_eq!(audit.boundary_volume, 0.0);
            assert!((audit.defect() - created).abs() < 1e-8);
            assert!((audit.defect() + audit.sum_residual).abs() < 1e-8);
            assert!(audit.defect().abs() <= audit.abs_residual() + 1e-8);
            assert_eq!(audit.wet_cells_over_tolerance, 0);
            if replica > 0.0 {
                assert_eq!(step.stage[0], 10.0, "upper cell reported at its bed");
                assert_eq!(audit.dry_cells_over_tolerance, 1);
                assert_eq!(audit.max_residual_dry_cell, Some(0));
                assert!((audit.abs_residual_dry - replica).abs() < 1e-3);
                assert!(audit.abs_residual_wet < 1e-8);
            } else {
                assert_eq!(audit.dry_cells_over_tolerance, 0);
            }
        }
    }

    /// The iteration record keeps the residual native tested before an unconditional first
    /// correction. The ledger reports it next to the residual of the accepted stage.
    #[test]
    fn reported_residual_depth_keeps_the_native_pre_correction_value() {
        let (step, audit, record) = two_cell_step([0.0, 0.0], [1.0, 1.0 + 1e-6], 1000.0);
        assert_eq!(step.iterations, 1);
        // |r| = w·1e-6 ft³ over 1e4 ft².
        assert!((audit.reported_residual_depth - 1e-7).abs() < 1e-12);
        assert_eq!(record, audit.reported_residual_depth as f32);
        assert!(audit.residual_depth < 1e-12);
    }

    /// With stage and discharge boundaries, sources, both θ and partial grids: the ledger leaves
    /// every result bit unchanged and its identity closes. Stage faces get a different weight on
    /// later outer iterations, so the matrix and reported ledgers have to be told apart.
    #[test]
    fn ledger_is_observe_only_and_closes_with_boundaries_and_partial_grids() {
        let (nx, ny) = (30, 30);
        let dx = 50.0;
        let (area, west_faces, east_faces) = synthetic_flow_area(nx, ny, dx);
        let n = area.mesh.physical_cell_count;
        let face_count = area.mesh.faces.len();
        let (mut saw_full, mut saw_partial) = (false, false);
        for theta in [1.0, 0.6] {
            let controls = StepControls {
                seconds: 15.0,
                theta,
                stage_tolerance: 0.005,
                volume_tolerance: 0.005,
                max_iterations: 20,
            };
            let mut plain = DiffusionWave::new(&area, faer_solver()).unwrap();
            let mut audited = DiffusionWave::new(&area, faer_solver()).unwrap();
            plain.set_volume_audit(false);
            audited.set_volume_audit(true);
            let boundary_cells: Vec<usize> = (13..17).map(|y| y * nx).collect();
            plain.set_active_boundary_cells(boundary_cells.clone());
            audited.set_active_boundary_cells(boundary_cells);
            let mut stage: Vec<f64> = (0..n)
                .map(|i| f64::from(area.mesh.cells[i].minimum_elevation))
                .collect();
            for y in 13..17 {
                stage[y * nx] += 2.5;
            }
            for step_idx in 0..12 {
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
                        let invert = f64::from(face.minimum_elevation);
                        let h = 0.5 * ((stage[a] - invert).max(0.0) + (stage[b] - invert).max(0.0));
                        if h > 1e-4 {
                            let k = 80.0 * h.powf(5.0 / 3.0) + 1e-3;
                            terms[fi] = FaceTerm::Interior { conductance: k };
                            weights[fi] = theta * controls.seconds * k;
                            pressure[fi].factor = k * dx;
                        }
                    }
                }
                for &fi in &west_faces[13..17] {
                    terms[fi] = FaceTerm::Flux {
                        discharge: -(400.0 + 150.0 * step_idx as f64),
                    };
                }
                for &fi in &east_faces[13..17] {
                    let cell = area.mesh.faces[fi].cells[0];
                    let elevation = f64::from(area.mesh.cells[cell].minimum_elevation) + 0.5;
                    terms[fi] = FaceTerm::Stage {
                        conductance: 250.0,
                        elevation,
                    };
                    weights[fi] = theta * controls.seconds * 250.0;
                    outer_stage_weights[fi] = 0.9 * weights[fi];
                }
                let mut sources = vec![0.0; n];
                if step_idx >= 5 {
                    for y in 2..6 {
                        for x in 22..26 {
                            sources[y * nx + x] = 80.0;
                        }
                    }
                }
                let prepared = PreparedFaces {
                    weights: &weights,
                    outer_stage_weights: &outer_stage_weights,
                    pressure: &pressure,
                };
                let a = plain
                    .step_weighted(&stage, &terms, &sources, controls, Some(prepared))
                    .unwrap();
                let b = audited
                    .step_weighted(&stage, &terms, &sources, controls, Some(prepared))
                    .unwrap();
                let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&a.stage), bits(&b.stage));
                assert_eq!(bits(&a.discharge), bits(&b.discharge));
                assert_eq!(a.iterations, b.iterations);
                assert_eq!(
                    a.maximum_volume_residual.to_bits(),
                    b.maximum_volume_residual.to_bits()
                );
                let (da, db) = (plain.diagnostics(), audited.diagnostics());
                assert_eq!(da.residual, db.residual);
                assert_eq!(da.correction, db.correction);
                assert!(plain.volume_audit().is_none());

                let audit = *audited.volume_audit().unwrap();
                saw_full |= !audit.partial_grid;
                saw_partial |= audit.partial_grid;
                let scale = audit.delta_volume.abs() + audit.boundary_volume.abs() + 1.0;
                assert!(
                    (audit.defect() + audit.sum_residual).abs() < 1e-8 * scale,
                    "theta={theta} step={step_idx}: defect {} sum_r {}",
                    audit.defect(),
                    audit.sum_residual
                );
                assert!(audit.defect().abs() <= audit.abs_residual() + 1e-8 * scale);
                stage = b.stage;
            }
        }
        assert!(saw_full, "no full-mesh exit exercised");
        assert!(saw_partial, "no partial-grid exit exercised");
    }
}
