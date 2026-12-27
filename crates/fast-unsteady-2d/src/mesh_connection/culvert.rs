//! Culvert groups of a two-mesh SA/2D connection.
//!
//! Each barrel sits at its own station and moves water from the head-water perimeter cell to the
//! tail-water perimeter cell of the face intervals that hold it, beside the crest. As the crest
//! and the gates of a two-mesh connection, it is evaluated once per step from the stages the step
//! starts from. The barrel hydraulics are the 1D engine's culvert, one barrel at a time.

use super::ConnectionSide;
use crate::geometry::Geometry;
use crate::same_mesh_culvert::{group_row, reference};
use fast_unsteady_bundle::Bundle;
use fast_unsteady_fd1d::ConnectionCulvertGroup;

/// One barrel: the face intervals of the two sides that hold its station.
#[derive(Debug, Clone, PartialEq)]
struct Barrel {
    station: f32,
    intervals: [usize; 2],
}

/// Every culvert group of one connection with its barrels.
#[derive(Debug, Clone)]
pub struct Culverts {
    groups: Vec<(ConnectionCulvertGroup, Vec<Barrel>)>,
    /// The station `Structure Variables` refers its stages to.
    pub(super) reference_station: f32,
}

/// What the culverts of one connection move in a step.
#[derive(Debug, Clone, Default)]
pub(crate) struct CulvertFlows {
    /// Per barrel: station, face interval of either side and flow.
    pub(super) barrels: Vec<(f32, [usize; 2], f32)>,
    /// Per group: `[flow, stage HW, stage TW, velocity HW, velocity TW]`.
    pub(super) rows: Vec<[f32; 5]>,
}

impl CulvertFlows {
    pub(super) fn total(&self) -> f32 {
        self.rows.iter().fold(0.0, |sum, row| sum + row[0])
    }
}

impl Culverts {
    /// The groups of `structure`. A barrel below either of its cells is refused, as inside one
    /// mesh.
    pub(super) fn read(
        bundle: &Bundle,
        geometry: &Geometry,
        name: &str,
        structure: usize,
        sides: [&ConnectionSide; 2],
        gravity: f32,
    ) -> Result<Self, String> {
        if bundle.summary.units_system != "US Customary" {
            return Err(format!(
                "{name}: culvert routing requires US customary units"
            ));
        }
        let read = ConnectionCulvertGroup::read_all(&bundle.h5, structure, gravity)
            .map_err(|error| format!("{name}: {}", error.detail))?;
        let mut groups = Vec::with_capacity(read.len());
        for group in read {
            let inverts = group.inverts();
            let mut barrels = Vec::with_capacity(group.stations.len());
            for &station in &group.stations {
                let inside = sides.iter().all(|side| {
                    side.stations[0] <= station && station <= side.stations[side.stations.len() - 1]
                });
                if !inside {
                    return Err(format!(
                        "{name}: culvert group {:?} has a barrel at station {station} outside the \
                         connection",
                        group.name
                    ));
                }
                let intervals = sides.map(|side| side.interval(station));
                let below = (0..2).any(|k| {
                    let cell = sides[k].cells[intervals[k]];
                    let bed = geometry.areas[sides[k].area].mesh.cells[cell].minimum_elevation;
                    bed > inverts[k]
                });
                if below {
                    return Err(format!(
                        "{name}: culvert group {:?} lies below its cells",
                        group.name
                    ));
                }
                barrels.push(Barrel { station, intervals });
            }
            groups.push((group, barrels));
        }
        let (_, reference_station) = reference(groups.iter().map(|(group, _)| group));
        Ok(Self {
            groups,
            reference_station,
        })
    }

    /// The group names and, per group, the head-water and tail-water cell of each barrel.
    pub(super) fn output_groups(
        &self,
        sides: [&ConnectionSide; 2],
    ) -> Vec<(String, [Vec<i32>; 2])> {
        self.groups
            .iter()
            .map(|(group, barrels)| {
                let cells = |k: usize| {
                    barrels
                        .iter()
                        .map(|barrel| sides[k].cells[barrel.intervals[k]] as i32)
                        .collect()
                };
                (group.name.clone(), [cells(0), cells(1)])
            })
            .collect()
    }

    /// The flows at the stages of the perimeter cells of either side, in interval order.
    pub(super) fn flows(&self, name: &str, cells: [&[f64]; 2]) -> Result<CulvertFlows, String> {
        let mut result = CulvertFlows::default();
        for (group, barrels) in &self.groups {
            let mut flows = Vec::with_capacity(barrels.len());
            for barrel in barrels {
                let levels = [0, 1].map(|k| cells[k][barrel.intervals[k]] as f32);
                let flow = group
                    .evaluate(levels)
                    .map_err(|error| format!("{name}: {error}"))?;
                if flow.discharge < 0.0 {
                    return Err(format!(
                        "{name}: reverse flow through a two-mesh culvert is not qualified"
                    ));
                }
                result
                    .barrels
                    .push((barrel.station, barrel.intervals, flow.discharge));
                flows.push((flow.discharge, flow));
            }
            let levels = [0, 1].map(|k| cells[k][barrels[0].intervals[k]] as f32);
            result.rows.push(group_row(&flows, levels));
        }
        Ok(result)
    }
}
