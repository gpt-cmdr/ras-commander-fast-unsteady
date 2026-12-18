//! `Cell Velocity - Velocity X` and `- Velocity Y`: the cell velocity vector HEC-RAS 7.0.2 reports
//! for a 2D cell, as a weighted least-squares fit of the face normal velocities.
//!
//! The rule is a hypothesis until a native confirms it; the p06 native reproduces it
//! for all but 3 to 12 cells per row. For each cell, in the stored face order, with the face unit
//! normal `n`, the face velocity `V`, the face flow area `A` and the cell plan area `P`:
//!
//! ```text
//! w   = max(A / P, 0.001)
//! Sxx = sum w nx^2   Sxy = sum w nx ny   Syy = sum w ny^2
//! Bx  = sum w nx V   By  = sum w ny V
//! det = max(Sxx Syy - Sxy^2, 1e-20)
//! X   = (Syy Bx - Sxy By) / det          Y = (Sxx By - Sxy Bx) / det
//! ```
//!
//! Everything is binary64; only the stored value is binary32. Dry faces, and faces whose wetted
//! area is under 0.1% of the plan area, keep the floor weight with their own (usually zero)
//! velocity, so a cell of all-floor faces reduces to the unweighted fit.
//!
//! The writer is dormant: it runs only while [`crate::additional_outputs::WRITE_ADDITIONAL_OUTPUTS`]
//! is on, and never for the cases listed in [`Refusal`], where the rule has not been read.

use crate::forcing::table_section;
use crate::geometry::FlowArea;
use crate::mesh::Mesh;

/// Smallest face weight (fraction of the cell plan area).
pub const WEIGHT_FLOOR: f64 = 0.001;
/// Smallest determinant of the 2x2 normal equations.
pub const DETERMINANT_FLOOR: f64 = 1e-20;

/// Why Cell Velocity stays an omitted output for a plan: the rule has not been read for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    /// An SI project: the output copy takes a second, unread branch (factor 0.3048).
    SiUnits,
    /// A `CELL_VELOCITY_PEROT` / `PEROT` keyword changes a solver control the output path may or
    /// may not read; no native has shown the output ignores it.
    PerotKeyword,
    /// A `CELL_VELOCITY_PEROT_UH` / `PEROT_UH` keyword (same reason).
    PerotUhKeyword,
    /// A `CELL_VELOCITY_WLS` / `WLS` keyword (same reason).
    WlsKeyword,
    /// SWE-ELM: the rule was read for the diffusion-wave solver type only.
    SweElm,
}

impl Refusal {
    pub fn reason(self) -> &'static str {
        match self {
            Self::SiUnits => {
                "Cell Velocity is not written for SI projects: the output copy has an unread SI branch"
            }
            Self::PerotKeyword => {
                "Cell Velocity is not written when the plan carries a CELL_VELOCITY_PEROT keyword: no native shows the output ignores it"
            }
            Self::PerotUhKeyword => {
                "Cell Velocity is not written when the plan carries a PEROT_UH keyword: no native shows the output ignores it"
            }
            Self::WlsKeyword => {
                "Cell Velocity is not written when the plan carries a WLS keyword: no native shows the output ignores it"
            }
            Self::SweElm => {
                "Cell Velocity is not written for SWE-ELM: the rule was read for the diffusion-wave solver type"
            }
        }
    }
}

/// Words of a plan or sidecar text, split at anything that is not a letter, digit or underscore.
fn words(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter(|w| !w.is_empty())
}

/// The reason Cell Velocity must stay omitted for this plan, or `None` when the rule applies.
/// `texts` are the plan text and sidecars that could carry a velocity keyword.
pub fn refusal<S: AsRef<str>>(units_system: &str, equation: &str, texts: &[S]) -> Option<Refusal> {
    if units_system != "US Customary" {
        return Some(Refusal::SiUnits);
    }
    if equation != "Diffusion Wave" {
        return Some(Refusal::SweElm);
    }
    for text in texts {
        for word in words(text.as_ref()) {
            let kind = match word.to_ascii_uppercase().as_str() {
                "CELL_VELOCITY_PEROT" | "PEROT" => Refusal::PerotKeyword,
                "CELL_VELOCITY_PEROT_UH" | "PEROT_UH" => Refusal::PerotUhKeyword,
                "CELL_VELOCITY_WLS" | "WLS" => Refusal::WlsKeyword,
                _ => continue,
            };
            return Some(kind);
        }
    }
    None
}

/// One cell of the fit: `(unit normal, face velocity, face flow area)` per face in stored order,
/// and the cell plan area. Returns `[X, Y]` in binary64.
pub fn cell_velocity(
    faces: impl IntoIterator<Item = ([f64; 2], f64, f64)>,
    plan_area: f64,
) -> [f64; 2] {
    let scale = 1.0 / plan_area;
    let (mut sxx, mut sxy, mut syy, mut bx, mut by) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for ([nx, ny], velocity, area) in faces {
        let weight = (area * scale).max(WEIGHT_FLOOR);
        sxx += weight * nx * nx;
        sxy += weight * nx * ny;
        syy += weight * ny * ny;
        bx += weight * nx * velocity;
        by += weight * ny * velocity;
    }
    let determinant = (sxx * syy - sxy * sxy).max(DETERMINANT_FLOOR);
    let inverse = 1.0 / determinant;
    [
        (syy * bx - sxy * by) * inverse,
        (sxx * by - sxy * bx) * inverse,
    ]
}

/// The face flow area of the solver's own table at `stage`, in ft^2 (the area the face velocity
/// is taken against; a crest table replaces the geometry table where the solver installs one).
pub fn wetted_face_area(area: &FlowArea, face: usize, stage: f64) -> f64 {
    table_section(area, face, stage).0.area
}

/// Cell velocities of every cell of `mesh` from per-face velocities and flow areas, appended to
/// `x` and `y` as binary32 (all cells, ghost cells and cells with fewer than three faces zero).
pub fn append_cell_velocities(
    mesh: &Mesh,
    face_velocity: &[f64],
    face_area: &[f64],
    x: &mut Vec<f32>,
    y: &mut Vec<f32>,
) {
    for cell in 0..mesh.cells.len() {
        let [vx, vy] = if cell < mesh.physical_cell_count && mesh.cell_faces(cell).len() >= 3 {
            cell_velocity_of(mesh, cell, face_velocity, face_area)
        } else {
            [0.0, 0.0]
        };
        x.push(vx as f32);
        y.push(vy as f32);
    }
}

/// The binary64 `[X, Y]` of one physical cell.
pub fn cell_velocity_of(
    mesh: &Mesh,
    cell: usize,
    face_velocity: &[f64],
    face_area: &[f64],
) -> [f64; 2] {
    cell_velocity(
        mesh.cell_faces(cell).iter().map(|entry| {
            (
                mesh.faces[entry.face].solver_normal(),
                face_velocity[entry.face],
                face_area[entry.face],
            )
        }),
        f64::from(mesh.cells[cell].surface_area),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const SQUARE: [[f64; 2]; 4] = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]];

    fn square(velocity: [f64; 4], area: [f64; 4]) -> [f64; 2] {
        cell_velocity((0..4).map(|i| (SQUARE[i], velocity[i], area[i])), 62_500.0)
    }

    #[test]
    fn a_uniform_flow_is_recovered_at_equal_weights() {
        // Face velocity is the normal component: u = 2, v = -1 gives 2, -1, -2, 1.
        let [x, y] = square([2.0, -1.0, -2.0, 1.0], [10.0; 4]);
        assert!(
            (x - 2.0).abs() < 1e-12 && (y + 1.0).abs() < 1e-12,
            "{x} {y}"
        );
    }

    #[test]
    fn dry_faces_keep_the_floor_weight_so_the_fit_is_unweighted() {
        let weighted = square([2.0, -1.0, -2.0, 1.0], [0.0; 4]);
        assert!((weighted[0] - 2.0).abs() < 1e-12 && (weighted[1] + 1.0).abs() < 1e-12);
    }

    #[test]
    fn a_wetted_face_outweighs_dry_faces() {
        // Only the east face is wet: 75 ft^2 over a 62,500 ft^2 cell is 0.0012, above the floor.
        // Worked example: X = 0.400587 * 1.2 / 2.2 for two floor faces on the x axis.
        let [x, _] = cell_velocity(
            [
                ([1.0, 0.0], -0.400587, 75.0),
                ([-1.0, 0.0], 0.0, 0.0),
                ([0.0, 1.0], 0.0, 0.0),
                ([0.0, -1.0], 0.0, 0.0),
            ],
            62_500.0,
        );
        let expected = 0.400587 * 1.2 / 2.2;
        assert!((x + expected).abs() < 1e-9, "{x} vs {}", -expected);
    }

    #[test]
    fn a_degenerate_cell_is_floored_not_divided_by_zero() {
        let [x, y] = cell_velocity([([1.0, 0.0], 1.0, 0.0)], 62_500.0);
        assert!(x.is_finite() && y.is_finite());
    }

    #[test]
    fn refusals_are_typed() {
        let none: [&str; 0] = [];
        assert_eq!(refusal("US Customary", "Diffusion Wave", &none), None);
        assert_eq!(
            refusal("SI Units", "Diffusion Wave", &none),
            Some(Refusal::SiUnits)
        );
        assert_eq!(
            refusal("US Customary", "SWE-ELM", &none),
            Some(Refusal::SweElm)
        );
        for (text, kind) in [
            ("Run HTab= 1\nCELL_VELOCITY_PEROT=1", Refusal::PerotKeyword),
            ("cell_velocity_perot_uh = -1", Refusal::PerotUhKeyword),
            ("x\nWLS=1", Refusal::WlsKeyword),
        ] {
            assert_eq!(
                refusal("US Customary", "Diffusion Wave", &[text]),
                Some(kind),
                "{text}"
            );
        }
        // A word that merely contains a keyword is not a keyword.
        assert_eq!(
            refusal("US Customary", "Diffusion Wave", &["SHOWLS=1 PEROTS"]),
            None
        );
    }
}
