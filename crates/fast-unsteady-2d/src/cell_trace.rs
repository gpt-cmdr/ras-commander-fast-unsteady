//! Diagnostic, off by default: a per-step trace of chosen cells.
//!
//! `FAST_UNSTEADY_TRACE_CELLS` lists physical cell indices, separated by commas or colons. After
//! every step of every area, each listed cell of that area prints one `[trace]` line to stderr:
//! the step end time and length, the iteration count, the cell's stage at the step start and
//! end, and for each of its faces the neighbor, the neighbor's end stage, the face term and the
//! signed discharge out of the cell. The trace never changes a result.

use crate::dw::{FaceTerm, Step};
use crate::mesh::Mesh;
use std::sync::OnceLock;

/// Environment variable naming the traced cells.
pub const TRACE_CELLS_ENV: &str = "FAST_UNSTEADY_TRACE_CELLS";

fn traced() -> &'static [usize] {
    static CELLS: OnceLock<Vec<usize>> = OnceLock::new();
    CELLS.get_or_init(|| {
        std::env::var(TRACE_CELLS_ENV)
            .ok()
            .map(|list| parse(&list))
            .unwrap_or_default()
    })
}

fn parse(list: &str) -> Vec<usize> {
    list.split([',', ':'])
        .filter_map(|item| item.trim().parse().ok())
        .collect()
}

/// One `[trace]` line per traced cell of `name` for an accepted step.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record(
    name: &str,
    mesh: &Mesh,
    end_time: f64,
    seconds: f64,
    start: &[f64],
    terms: &[FaceTerm],
    sources: &[f64],
    step: &Step,
) {
    let cells = traced();
    if cells.is_empty() {
        return;
    }
    for &cell in cells {
        if cell >= mesh.physical_cell_count || cell >= start.len() {
            continue;
        }
        let mut line = format!(
            "[trace] area={name} t={end_time} dt={seconds} cell={cell} it={} z0={:.6} z1={:.6} zmin={} src={:.6e}",
            step.iterations,
            start[cell],
            step.stage[cell],
            mesh.cells[cell].minimum_elevation,
            sources.get(cell).copied().unwrap_or(0.0),
        );
        for oriented in mesh.cell_faces(cell) {
            let face = oriented.face;
            let [a, b] = mesh.faces[face].cells;
            let other = if a == cell { b } else { a };
            let other_stage = step.stage.get(other).copied().unwrap_or(f64::NAN);
            let out = f64::from(oriented.orientation) * step.discharge[face];
            let term = match terms[face] {
                FaceTerm::Closed => "closed".to_string(),
                FaceTerm::Interior { conductance } => format!("G={conductance:.6e}"),
                FaceTerm::Stage {
                    conductance,
                    elevation,
                } => format!("Gs={conductance:.6e}@{elevation:.4}"),
                FaceTerm::Flux { discharge } => format!("F={discharge:.6e}"),
            };
            line.push_str(&format!(
                " | f={face} n={other} zn={other_stage:.6} {term} qout={out:.6e}"
            ));
        }
        eprintln!("{line}");
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn parse_keeps_valid_indices() {
        assert_eq!(super::parse("759438, 792679,x,,3"), vec![759438, 792679, 3]);
        assert_eq!(super::parse("1:2,3"), vec![1, 2, 3]);
    }
}
