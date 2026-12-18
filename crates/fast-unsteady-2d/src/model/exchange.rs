//! Lateral exchanges on the perimeter of a 2D mesh.

mod iterations;

pub(crate) use iterations::CouplingIterations;

use crate::boundary::BoundaryLine;
use crate::mesh::Mesh;
use std::collections::{BTreeMap, BTreeSet};

/// Maps each perimeter face-point pair to its mesh face and receiving cell.
pub(crate) struct LateralExchangeMap {
    edges: BTreeMap<[usize; 2], (usize, usize)>,
    external: BTreeSet<usize>,
}

impl LateralExchangeMap {
    pub(crate) fn new(mesh: &Mesh, external_lines: &[BoundaryLine]) -> Self {
        let external = external_lines
            .iter()
            .flat_map(|line| line.faces.iter())
            .map(|face| face.index)
            .collect();
        let mut edges = BTreeMap::new();
        for (index, face) in mesh.faces.iter().enumerate() {
            if let Some((cell, _)) = mesh.boundary_cell(index) {
                let mut points = face.points;
                points.sort_unstable();
                edges.insert(points, (index, cell));
            }
        }
        Self { edges, external }
    }

    pub(crate) fn edges(&self) -> &BTreeMap<[usize; 2], (usize, usize)> {
        &self.edges
    }

    pub(crate) fn receivers(
        &self,
        name: &str,
        points: impl IntoIterator<Item = [usize; 2]>,
    ) -> Result<Vec<(usize, usize)>, String> {
        points
            .into_iter()
            .map(|mut pair| {
                pair.sort_unstable();
                let &(face, cell) = self.edges.get(&pair).ok_or_else(|| {
                    format!("{name}: face-point pair {pair:?} is not on the mesh perimeter")
                })?;
                if self.external.contains(&face) {
                    return Err(format!(
                        "{name}: lateral face overlaps an external boundary"
                    ));
                }
                Ok((face, cell))
            })
            .collect()
    }
}

/// Sample physical cell stages in crest-piece order. A dry cell supplies no tailwater
/// head, but its face is still available to receive flow.
pub(crate) fn sample_tailwater(
    mesh: &Mesh,
    receivers: &[Vec<(usize, usize)>],
    stages: &[f64],
    tailwater: &mut [Vec<Option<f32>>],
) {
    for (tailwater, link) in tailwater.iter_mut().zip(receivers) {
        for (tail, &(_, cell)) in tailwater.iter_mut().zip(link) {
            let elevation = stages[cell];
            let invert = f64::from(mesh.cells[cell].minimum_elevation);
            *tail = (elevation > invert).then_some(elevation as f32);
        }
    }
}

/// Sum piece discharges by first encounter of a receiving face. The solver receives
/// the same signed discharge as the river exchange, positive into the mesh.
pub(crate) fn face_transfers(
    receivers: &[Vec<(usize, usize)>],
    flows: &[Vec<f32>],
    totals: &mut Vec<(usize, f32)>,
    transfers: &mut Vec<(usize, f64)>,
) {
    totals.clear();
    for (flows, link) in flows.iter().zip(receivers) {
        for (&flow, &(face, _)) in flows.iter().zip(link) {
            if flow == 0.0 {
                continue;
            }
            match totals.iter_mut().find(|entry| entry.0 == face) {
                Some(entry) => entry.1 += flow,
                None => totals.push((face, flow)),
            }
        }
    }
    transfers.clear();
    transfers.extend(totals.iter().map(|&(face, flow)| (face, f64::from(flow))));
}

/// Total signed discharge for a structure's volume balance. Sum consecutive pieces
/// on each tailwater interval first, then sum those intervals in station order.
pub(crate) fn structure_transfer(
    points: impl IntoIterator<Item = [usize; 2]>,
    flows: &[f32],
) -> f32 {
    let mut total = 0.0f32;
    let mut interval = 0.0f32;
    let mut previous = None;
    for (pair, &flow) in points.into_iter().zip(flows) {
        if previous.is_some_and(|previous| previous != pair) {
            total += interval;
            interval = 0.0;
        }
        previous = Some(pair);
        interval += flow;
    }
    total + interval
}

#[cfg(test)]
mod tests {
    use super::{face_transfers, sample_tailwater, structure_transfer};
    use crate::mesh::{Cell, Mesh};

    #[test]
    fn face_and_structure_transfers_preserve_signed_exchange() {
        let receivers = [vec![(8, 0), (8, 0), (4, 1)], vec![(8, 0), (5, 2)]];
        let flows = [vec![3.0, 1.0, -2.0], vec![-1.0, 0.0]];
        let mut totals = Vec::new();
        let mut transfers = Vec::new();
        face_transfers(&receivers, &flows, &mut totals, &mut transfers);
        assert_eq!(transfers, [(8, 3.0), (4, -2.0)]);
        let river_loss = structure_transfer([[0, 1], [0, 1], [1, 2]], &flows[0])
            + structure_transfer([[0, 1], [2, 3]], &flows[1]);
        assert_eq!(
            transfers.iter().map(|&(_, flow)| flow).sum::<f64>(),
            f64::from(river_loss)
        );
    }

    #[test]
    fn dry_tailwater_does_not_remove_lateral_inflow() {
        let mesh = Mesh::with_edge_vectors(
            vec![Cell {
                center: [0.0, 0.0],
                minimum_elevation: 100.0,
                surface_area: 1.0,
                faces: 0..0,
            }],
            Vec::new(),
            Vec::new(),
            1,
            Vec::new(),
        );
        let receivers = [vec![(5, 0)]];
        let mut tail = [vec![Some(101.0)]];
        sample_tailwater(&mesh, &receivers, &[100.0], &mut tail);
        assert_eq!(tail, [vec![None]]);
        let mut totals = Vec::new();
        let mut transfers = Vec::new();
        face_transfers(&receivers, &[vec![2.0]], &mut totals, &mut transfers);
        assert_eq!(transfers, [(5, 2.0)]);
        sample_tailwater(&mesh, &receivers, &[100.125], &mut tail);
        assert_eq!(tail, [vec![Some(100.125)]]);
    }
}
