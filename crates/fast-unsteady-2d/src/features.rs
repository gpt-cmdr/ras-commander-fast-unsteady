//! Static features of a 2D plan: what its mesh and settings say about the cost of a solve before
//! any hydraulic step is taken (`fast-unsteady advise`).

use crate::adaptive::NativeCourantControls;
use crate::geometry::Geometry;
use crate::mesh::Mesh;
use crate::storm::Storm;
use fast_unsteady_bundle::Bundle;
use fast_unsteady_bundle::hdf::Value;
use fast_unsteady_linalg::CsrPattern;
use fast_unsteady_results::time::{StepInterval, parse_interval};

/// The distribution of the cell plan areas, ft².
#[derive(Debug, Clone)]
pub struct CellAreas {
    pub minimum: f64,
    pub p01: f64,
    pub median: f64,
    pub p99: f64,
    pub maximum: f64,
}

impl CellAreas {
    /// `None` without cells.
    fn of(mut areas: Vec<f64>) -> Option<Self> {
        areas.sort_unstable_by(f64::total_cmp);
        let last = areas.len().checked_sub(1)?;
        let at = |q: f64| areas[(q * last as f64).round() as usize];
        Some(Self {
            minimum: areas[0],
            p01: at(0.01),
            median: at(0.5),
            p99: at(0.99),
            maximum: areas[last],
        })
    }

    pub fn contrast(&self) -> f64 {
        self.maximum / self.minimum
    }

    pub fn contrast_p99_p01(&self) -> f64 {
        self.p99 / self.p01
    }
}

/// One 2D flow area.
#[derive(Debug, Clone)]
pub struct AreaFeatures {
    pub name: String,
    pub equation: String,
    pub theta: Option<f64>,
    pub cells: usize,
    pub faces: usize,
    /// Pairs of cells that share a face: the off-diagonal entries of the upper triangle.
    pub couplings: usize,
    pub cell_area_ft2: Option<CellAreas>,
    /// The pressure matrix pattern of the area (upper triangle by rows).
    pub pattern: CsrPattern,
}

/// The static features of a plan.
#[derive(Debug, Clone)]
pub struct PlanFeatures {
    pub areas: Vec<AreaFeatures>,
    pub window_seconds: i64,
    pub base_step_seconds: f64,
    /// Courant-controlled stepping: the step count is then an estimate at the base step.
    pub courant_stepping: bool,
    /// The shortest step the plan's Courant control may take; the base step without one.
    pub shortest_step_seconds: f64,
    /// Steps of the window at the base step.
    pub steps_at_base: u64,
    /// Steps before the window: the initial-condition warm-up at its stored step (the base step
    /// without one) and that of the connections. Each costs what a step of the window does.
    pub warmup_steps: u64,
    /// Rows of the base output, the first included.
    pub output_rows: u64,
    /// The rain and inflow of the window, or why they could not be read.
    pub storm: Result<Option<Storm>, String>,
}

impl PlanFeatures {
    /// Read the features of the 2D areas of `bundle`. No qualification rule applies: a plan
    /// `solve` refuses still has features.
    pub fn read(bundle: &Bundle) -> Result<Self, String> {
        let geometry = Geometry::from_bundle(bundle)?;
        let parameters = &bundle.summary.plan_parameters;
        let names = match parameters.get("2D Names") {
            Some(Value::Texts(names)) => names.as_slice(),
            _ => &[],
        };
        let areas = geometry
            .areas
            .iter()
            .map(|area| {
                let mesh = &area.mesh;
                let slot = names.iter().position(|name| *name == area.name);
                let equation = match (parameters.get("2D Equation Set"), slot) {
                    (Some(Value::Texts(sets)), Some(i)) => sets.get(i).cloned(),
                    _ => None,
                };
                let theta = match (parameters.get("2D Theta"), slot) {
                    (Some(Value::Floats(thetas)), Some(i)) => thetas.get(i).copied(),
                    _ => None,
                };
                let n = mesh.physical_cell_count;
                let (pattern, _) = pressure_pattern(mesh);
                let sizes = CellAreas::of(
                    mesh.cells[..n]
                        .iter()
                        .map(|cell| f64::from(cell.surface_area))
                        .collect(),
                );
                AreaFeatures {
                    name: area.name.clone(),
                    equation: equation.unwrap_or_else(|| "unknown".into()),
                    theta,
                    cells: n,
                    faces: mesh.faces.len(),
                    couplings: pattern.nnz() - n,
                    cell_area_ft2: sizes,
                    pattern,
                }
            })
            .collect();
        let (start, end) = crate::hydro::window(bundle)?;
        let window_seconds = end - start;
        let plan = &bundle.summary.plan;
        let base_step = StepInterval::parse(&plan.computation_interval)?;
        let base_step_seconds = base_step.seconds();
        let output_seconds = parse_interval(&plan.output_interval)?;
        if window_seconds <= 0 || base_step.ticks() <= 0 || output_seconds <= 0 {
            return Err("the plan has no positive window, computation and output interval".into());
        }
        let warm_step_seconds = match parameters.get("1D-2D Warmup Time Step (hours)") {
            Some(Value::Float(hours)) if *hours > 0.0 => hours * 3600.0,
            _ => base_step_seconds,
        };
        let warm_hours = match parameters.get("2D Initial Conditions Ramp Up Time (hrs)") {
            Some(Value::Floats(hours)) => hours.iter().copied().fold(0.0, f64::max),
            _ => 0.0,
        };
        let warm_seconds = (warm_hours * 3600.0).round() as i64;
        let courant = NativeCourantControls::read(&bundle.h5)?;
        let halvings = courant.as_ref().map_or(0, |c| c.max_halvings.min(30));
        Ok(Self {
            storm: Storm::read(bundle, &geometry, window_seconds, base_step_seconds),
            areas,
            window_seconds,
            base_step_seconds,
            courant_stepping: courant.is_some(),
            shortest_step_seconds: base_step_seconds / f64::from(1_u32 << halvings),
            steps_at_base: (base_step.ticks_in(window_seconds) as u64)
                .div_ceil(base_step.ticks() as u64),
            warmup_steps: crate::model::area_warmup_steps(warm_seconds, warm_step_seconds) as u64
                + combined_warmup_steps(
                    &structure_types(bundle)?,
                    bundle.summary.cross_sections > 0 || !computed_start(bundle)?,
                    crate::model::combined_warmup_count(bundle)?,
                ),
            output_rows: (window_seconds / output_seconds) as u64 + 1,
        })
    }

    pub fn cells(&self) -> usize {
        self.areas.iter().map(|area| area.cells).sum()
    }

    pub fn faces(&self) -> usize {
        self.areas.iter().map(|area| area.faces).sum()
    }
}

fn structure_types(bundle: &Bundle) -> Result<Vec<String>, String> {
    const STRUCTURES: &str = "Geometry/Structures/Attributes";
    if !bundle.h5.exists(STRUCTURES)? {
        return Ok(Vec::new());
    }
    let rows = bundle.h5.compound_strings(STRUCTURES, &["Type"])?;
    Ok(rows.into_iter().flatten().collect())
}

fn computed_start(bundle: &Bundle) -> Result<bool, String> {
    let conditions = bundle
        .h5
        .attrs("Event Conditions/Unsteady/Initial Conditions")?;
    Ok(conditions.get("Startup Mode").and_then(Value::as_text) == Some("Computed"))
}

/// The steps of the plan's combined warm-up, which a solve takes for connections in or between
/// its areas, and without one unless the plan has a reach or another start (`skipped`).
fn combined_warmup_steps(structures: &[String], skipped: bool, count: Option<usize>) -> u64 {
    let connected = structures.iter().any(|kind| kind == "Connection");
    count
        .filter(|_| connected || !skipped)
        .map_or(0, |steps| steps as u64)
}

/// The upper triangle by rows of the pressure matrix of `mesh` in native cell order, the diagonal
/// first in each row, and the entry each face couples through.
pub(crate) fn pressure_pattern(mesh: &Mesh) -> (CsrPattern, Vec<Option<usize>>) {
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
    (pattern, face_slots)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn connections_and_plain_areas_take_the_combined_warmup() {
        let kinds = |kinds: &[&str]| kinds.iter().map(|k| (*k).to_owned()).collect::<Vec<_>>();
        let steps = |k: &[&str], skipped, count| combined_warmup_steps(&kinds(k), skipped, count);
        assert_eq!(steps(&["Lateral", "Connection"], true, Some(100)), 100);
        assert_eq!(steps(&["Lateral"], true, Some(100)), 0);
        assert_eq!(steps(&[], false, Some(100)), 100);
        assert_eq!(steps(&["Connection"], false, None), 0);
    }

    #[test]
    fn area_quantiles_and_contrast() {
        let areas = CellAreas::of((1..=101).rev().map(f64::from).collect()).unwrap();
        assert_eq!(
            (areas.minimum, areas.p01, areas.median, areas.p99),
            (1.0, 2.0, 51.0, 100.0)
        );
        assert_eq!(areas.contrast(), 101.0);
        assert_eq!(areas.contrast_p99_p01(), 50.0);
        assert!(CellAreas::of(Vec::new()).is_none());
    }
}
