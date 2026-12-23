//! Culvert groups of a same-mesh SA/2D connection.
//!
//! Each barrel sits at its own station along the connection and moves water between the
//! headwater and tailwater cells of the face interval that holds that station, beside the
//! connection's overflow (through the mesh faces or the weir equation). The barrel hydraulics are
//! the 1D engine's culvert (`fast_unsteady_fd1d::ConnectionCulvertGroup`), one barrel at a time.

use crate::dw::{Transfer, TransferMode};
use crate::geometry::FlowArea;
use crate::same_mesh_layout::SameMeshLayout;
use crate::same_mesh_weir::EquationOverflow;
use fast_unsteady_bundle::Bundle;
use fast_unsteady_fd1d::{ConnectionCulvertGroup, LevelCulvertFlow};

/// One barrel: the interval face that holds its station and the cells either side.
#[derive(Debug)]
struct Placed {
    face: usize,
    cells: [usize; 2],
    first_cell_is_headwater: bool,
}

/// One culvert group and where its barrels sit.
#[derive(Debug)]
struct PlacedGroup {
    group: ConnectionCulvertGroup,
    barrels: Vec<Placed>,
}

/// Every culvert group of one connection.
#[derive(Debug)]
pub(crate) struct Culvert {
    groups: Vec<PlacedGroup>,
    start_overflow: Option<EquationOverflow>,
    pub(crate) reference_station: f32,
    /// The group [`Self::reference_station`] belongs to, in group order.
    pub(crate) reference_group: usize,
}

impl Culvert {
    pub(crate) fn read(
        bundle: &Bundle,
        area: &FlowArea,
        layout: &SameMeshLayout,
        gravity: f32,
    ) -> Result<Self, String> {
        if bundle.summary.units_system != "US Customary" {
            return Err(format!(
                "{}: culvert routing requires US customary units",
                layout.name
            ));
        }
        let read = ConnectionCulvertGroup::read_all(&bundle.h5, layout.structure, gravity)
            .map_err(|error| format!("{}: {}", layout.name, error.detail))?;
        let (first, last) = (
            layout.stations[0],
            layout.stations[layout.stations.len() - 1],
        );
        let mut groups = Vec::with_capacity(read.len());
        for group in read {
            // Each end of the barrel sits on its own cell: the headwater invert on the headwater
            // cell, the tailwater invert on the tailwater cell.
            let inverts = group.inverts();
            let mut barrels = Vec::with_capacity(group.stations.len());
            for &station in &group.stations {
                if !(first..=last).contains(&station) {
                    return Err(format!(
                        "{}: culvert group {:?} has a barrel at station {station} outside the \
                         connection",
                        layout.name, group.name
                    ));
                }
                let index = layout.interval(station);
                let face = layout.faces[index];
                let cells = [layout.headwater_cells[index], layout.tailwater_cells[index]];
                if cells
                    .iter()
                    .zip(inverts)
                    .any(|(&cell, invert)| area.mesh.cells[cell].minimum_elevation > invert)
                {
                    return Err(format!(
                        "{}: culvert group {:?} lies below its cells",
                        layout.name, group.name
                    ));
                }
                barrels.push(Placed {
                    face,
                    cells,
                    first_cell_is_headwater: area.mesh.faces[face].cells[0] == cells[0],
                });
            }
            groups.push(PlacedGroup { group, barrels });
        }
        // The middle of the barrel stations of the group with the lowest invert (the first on a
        // tie): through derived BaldEagle Sayers Dam (HEC-RAS 7.0.2) 5115 ft for a 5100 and
        // 5130 ft pair at 592 ft, and 5400 ft for a one-barrel box at 594.9 ft below that pair at
        // 615.2 ft. One barrel gives its own station.
        let lowest = |placed: &PlacedGroup| {
            placed
                .group
                .inverts()
                .into_iter()
                .fold(f32::INFINITY, f32::min)
        };
        let reference_group = (1..groups.len()).fold(0, |best, k| {
            if lowest(&groups[k]) < lowest(&groups[best]) {
                k
            } else {
                best
            }
        });
        let (low, high) = groups[reference_group]
            .group
            .stations
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &s| {
                (lo.min(s), hi.max(s))
            });
        let reference_station = 0.5 * (low + high);
        Ok(Self {
            groups,
            start_overflow: EquationOverflow::read_culvert_start(bundle, area, layout),
            reference_station,
            reference_group,
        })
    }

    /// The group names and, per group, the headwater and tailwater cell of each barrel.
    pub(crate) fn output_groups(&self) -> Vec<(String, [Vec<i32>; 2])> {
        self.groups
            .iter()
            .map(|placed| {
                let side = |k: usize| placed.barrels.iter().map(|b| b.cells[k] as i32).collect();
                (placed.group.name.clone(), [side(0), side(1)])
            })
            .collect()
    }

    /// The number of transfers [`Self::transfers`] gives: one per barrel.
    pub(crate) fn barrel_count(&self) -> usize {
        self.groups.iter().map(|g| g.barrels.len()).sum()
    }

    pub(crate) fn start_overflow(&self, hour: f32, stage: &[f64]) -> Option<f32> {
        self.start_overflow
            .as_ref()?
            .culvert_start_flow(hour, stage)
    }

    fn evaluate(
        group: &ConnectionCulvertGroup,
        barrel: &Placed,
        stage: &[f64],
    ) -> Result<LevelCulvertFlow, String> {
        group
            .evaluate(barrel.cells.map(|cell| stage[cell] as f32))
            .map_err(|error| error.to_string())
    }

    /// One transfer per barrel, group by group, in barrel-table order.
    pub(crate) fn transfers(&self, stage: &[f64]) -> Result<Vec<Transfer>, String> {
        let mut out = Vec::with_capacity(self.barrel_count());
        for placed in &self.groups {
            for barrel in &placed.barrels {
                let flow = Self::evaluate(&placed.group, barrel, stage)?;
                let reverse = flow.discharge < 0.0;
                let [upstream_slope, downstream_slope] = if reverse {
                    [-flow.slopes[1], -flow.slopes[0]]
                } else {
                    flow.slopes
                };
                out.push(Transfer {
                    face: barrel.face,
                    cell: barrel.cells[usize::from(reverse)],
                    sign: if barrel.first_cell_is_headwater != reverse {
                        1.0
                    } else {
                        -1.0
                    },
                    toward: if barrel.first_cell_is_headwater {
                        1.0
                    } else {
                        -1.0
                    },
                    group: 0,
                    discharge: f64::from(flow.discharge.abs()),
                    slope: f64::from(upstream_slope),
                    mode: TransferMode::AddBetweenCells {
                        downstream_slope: f64::from(downstream_slope),
                    },
                    evaluated: flow.discharge,
                    open_area: 0.0,
                    submergence: 0.0,
                });
            }
        }
        Ok(out)
    }

    /// Per group: `[flow, stage HW, stage TW, velocity HW, velocity TW]`. The flow is the sum of
    /// the barrel flows the step took (`taken`, one per barrel; the evaluation at `stage` before
    /// any step), the stages those of the first barrel's cells and the velocities the group flow
    /// over one barrel's flow area.
    pub(crate) fn sample(
        &self,
        stage: &[f64],
        taken: &[Transfer],
    ) -> Result<Vec<[f32; 5]>, String> {
        let mut k = 0;
        let mut out = Vec::with_capacity(self.groups.len());
        for placed in &self.groups {
            let mut discharge = 0.0_f32;
            let mut evaluated = 0.0_f32;
            let mut areas = [0.0_f32; 2];
            let mut flowing = [0_u16; 2];
            let mut single = [0.0_f32; 2];
            for barrel in &placed.barrels {
                let flow = Self::evaluate(&placed.group, barrel, stage)?;
                let q = taken
                    .get(k)
                    .map_or(flow.discharge, Transfer::headwater_flow);
                k += 1;
                discharge += q;
                evaluated += flow.discharge;
                for (side, &v) in flow.velocity.iter().enumerate() {
                    if v != 0.0 {
                        areas[side] += flow.discharge / v;
                        flowing[side] += 1;
                    }
                }
                single = flow.velocity;
            }
            let velocity = if placed.barrels.len() == 1 {
                // One barrel: its own velocities, scaled to the flow the step took.
                single.map(|v| {
                    if evaluated != 0.0 {
                        v * (discharge / evaluated)
                    } else {
                        v
                    }
                })
            } else {
                // Several barrels: the group flow over the flow area of one barrel, the mean of
                // the flowing barrels' areas (derived BaldEagle Sayers Dam, two 6 ft pipes:
                // HEC-RAS 7.0.2 reports 60.36 ft/s for 1706.6 cfs, twice the barrel velocity).
                std::array::from_fn(|side| {
                    if areas[side] != 0.0 {
                        discharge / (areas[side] / f32::from(flowing[side]))
                    } else {
                        0.0
                    }
                })
            };
            let levels = placed.barrels[0].cells.map(|cell| stage[cell] as f32);
            out.push([discharge, levels[0], levels[1], velocity[0], velocity[1]]);
        }
        Ok(out)
    }
}
