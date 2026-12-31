//! Culvert groups of a same-mesh SA/2D connection.
//!
//! Each barrel sits at its own station along the connection and moves water between the
//! headwater and tailwater cells its openings stand in, beside the connection's overflow (through
//! the mesh faces or the weir equation). The geometry lists those cells with the width of the
//! opening inside each. An opening over one cell has that cell's stage. An opening over several
//! has the mean stage of the cells that stand above the invert, weighted by those widths, or the
//! invert while none does, and its flow is shared among the same cells by the same widths.
//!
//! Derived BaldEagle Sayers Dam (HEC-RAS 7.0.2, one core): a 5 ft pipe stands over two headwater
//! cells, 0.2117 ft over the pool and the rest over a cell that is still dry when the pool passes
//! the invert. The reported headwater is the invert up to that minute, the pool stage for the next
//! four, and then the mean of the two cells to 1e-5 ft. The barrel hydraulics are the 1D engine's
//! culvert (`fast_unsteady_fd1d::ConnectionCulvertGroup`), one barrel at a time.

use crate::dw::{Transfer, TransferMode};
use crate::gate_coupling::structure_flow;
use crate::geometry::FlowArea;
use crate::same_mesh_layout::SameMeshLayout;
use crate::same_mesh_weir::dw::{EquationOverflow, WeirWater};
use fast_unsteady_bundle::{Bundle, ruleset::RuleSet};
use fast_unsteady_fd1d::{ConnectionCulvertGroup, LevelCulvertFlow};

/// One end of a barrel: the cells its opening stands in, each with the opening width inside it.
#[derive(Debug)]
struct Opening {
    cells: Vec<(usize, f32)>,
    invert: f32,
}

impl Opening {
    /// The stage at the opening.
    fn stage(&self, stage: &[f64]) -> f32 {
        if let [(cell, _)] = self.cells[..] {
            return stage[cell] as f32;
        }
        let [mut width, mut sum] = [0.0_f32; 2];
        for &(cell, part) in &self.cells {
            let level = stage[cell] as f32;
            if level > self.invert {
                width += part;
                sum += part * level;
            }
        }
        if width > 0.0 {
            sum / width
        } else {
            self.invert
        }
    }

    /// The share of the barrel's flow each cell gives or takes, in the order of `cells`. They add
    /// up to 1.
    fn shares(&self, stage: &[f64]) -> Vec<f64> {
        let part = |&(cell, part): &(usize, f32)| {
            if stage[cell] as f32 > self.invert {
                f64::from(part)
            } else {
                0.0
            }
        };
        let mut shares: Vec<f64> = self.cells.iter().map(part).collect();
        if shares.iter().all(|&share| share == 0.0) {
            shares = self.cells.iter().map(|&(_, w)| f64::from(w)).collect();
        }
        let total: f64 = shares.iter().sum();
        shares.iter().map(|share| share / total).collect()
    }
}

/// One barrel: the interval face that holds its station, the cells either side of that face, and
/// its headwater and tailwater opening.
#[derive(Debug)]
struct Placed {
    interval: usize,
    face: usize,
    cells: [usize; 2],
    openings: [Opening; 2],
    first_cell_is_headwater: bool,
}

impl Placed {
    /// The 6.6 segment takes the last evaluation at the barrel station, once even
    /// for an opening over several cells. The group still reports the relaxed flow.
    fn report_segment(&self, rules: RuleSet, flow: &LevelCulvertFlow, segments: &mut [f32]) {
        if rules == RuleSet::Hecras66 {
            segments[self.interval] += flow.discharge;
        }
    }

    /// The number of transfers of the barrel: one per pair of a headwater and a tailwater cell.
    fn transfer_count(&self) -> usize {
        self.openings.iter().map(|end| end.cells.len()).product()
    }

    /// The barrel's flow as transfers between its cells, for each headwater cell every tailwater
    /// cell.
    ///
    /// The flow is held through an outer iteration: HEC-RAS 7.0.2 gives its matrix no culvert
    /// slope. With the barrel's own slopes the last correction of an iteration is 0.6 to 0.99
    /// of the native one over whole stage ranges of a derived BaldEagle dam, and a barrel
    /// changes from full to partly full flow one step late. Without them the median ratio is
    /// 1.000 on every range and the change comes on the native step.
    fn transfers(&self, flow: &LevelCulvertFlow, stage: &[f64]) -> Vec<Transfer> {
        let reverse = flow.discharge < 0.0;
        let sign = |positive: bool| if positive { 1.0 } else { -1.0 };
        let [heads, tails] = self.openings.each_ref().map(|end| end.shares(stage));
        let mut out = Vec::with_capacity(self.transfer_count());
        for (&(head, _), head_share) in self.openings[0].cells.iter().zip(heads) {
            for (&(tail, _), tail_share) in self.openings[1].cells.iter().zip(&tails) {
                let discharge = f64::from(flow.discharge) * (head_share * tail_share);
                out.push(Transfer {
                    face: self.face,
                    cell: if reverse { tail } else { head },
                    sign: sign(self.first_cell_is_headwater != reverse),
                    toward: sign(self.first_cell_is_headwater),
                    group: 0,
                    discharge: discharge.abs(),
                    slope: 0.0,
                    mode: TransferMode::AddBetweenCells {
                        cells: if self.first_cell_is_headwater {
                            [head, tail]
                        } else {
                            [tail, head]
                        },
                    },
                    evaluated: discharge as f32,
                    open_area: 0.0,
                    submergence: 0.0,
                });
            }
        }
        out
    }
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
    pub(crate) rules: RuleSet,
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
            // Each end of the barrel sits on its own cells: the headwater invert on the headwater
            // cells, the tailwater invert on the tailwater cells.
            let inverts = group.inverts();
            let mut barrels = Vec::with_capacity(group.stations.len());
            for (&station, tables) in group.stations.iter().zip(&group.openings) {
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
                let sides = [&layout.headwater_cells, &layout.tailwater_cells];
                let openings: [Opening; 2] = std::array::from_fn(|side| Opening {
                    // A geometry without the table: the whole opening in the interval's cell.
                    cells: if tables[side].is_empty() {
                        vec![(cells[side], 1.0)]
                    } else {
                        tables[side].clone()
                    },
                    invert: inverts[side],
                });
                for (opening, side) in openings.iter().zip(sides) {
                    if opening.cells.iter().any(|(cell, _)| !side.contains(cell)) {
                        return Err(format!(
                            "{}: culvert group {:?} opens into a cell that is not beside the \
                             connection",
                            layout.name, group.name
                        ));
                    }
                    if opening
                        .cells
                        .iter()
                        .any(|&(cell, _)| area.mesh.cells[cell].minimum_elevation > opening.invert)
                    {
                        return Err(format!(
                            "{}: culvert group {:?} lies below its cells",
                            layout.name, group.name
                        ));
                    }
                }
                barrels.push(Placed {
                    interval: index,
                    face,
                    cells,
                    openings,
                    first_cell_is_headwater: area.mesh.faces[face].cells[0] == cells[0],
                });
            }
            groups.push(PlacedGroup { group, barrels });
        }
        // The middle of the barrel stations of the group with the lowest invert (the first on a
        // tie): through derived BaldEagle Sayers Dam (HEC-RAS 7.0.2) 5115 ft for a 5100 and
        // 5130 ft pair at 592 ft, and 5400 ft for a one-barrel box at 594.9 ft below that pair at
        // 615.2 ft. One barrel gives its own station.
        let (reference_group, reference_station) =
            reference(groups.iter().map(|placed| &placed.group));
        Ok(Self {
            rules: bundle.summary.ruleset.unwrap_or(RuleSet::Hecras70),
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

    /// The number of transfers [`Self::transfers`] gives.
    pub(crate) fn transfer_count(&self) -> usize {
        let barrels = self.groups.iter().flat_map(|group| &group.barrels);
        barrels.map(Placed::transfer_count).sum()
    }

    /// The cells whose stages the culvert reads.
    #[cfg(feature = "gpu-amg")]
    pub(crate) fn cells(&self) -> impl Iterator<Item = usize> + '_ {
        let barrels = self.groups.iter().flat_map(|group| &group.barrels);
        barrels
            .flat_map(|barrel| &barrel.openings)
            .flat_map(|end| end.cells.iter().map(|&(cell, _)| cell))
            .chain(self.start_overflow.iter().flat_map(EquationOverflow::cells))
    }

    pub(crate) fn start_overflow(&self, hour: f32, water: WeirWater) -> Option<f32> {
        self.start_overflow
            .as_ref()?
            .culvert_start_flow(hour, water)
    }

    fn evaluate(
        group: &ConnectionCulvertGroup,
        barrel: &Placed,
        stage: &[f64],
    ) -> Result<LevelCulvertFlow, String> {
        group
            .evaluate(barrel.openings.each_ref().map(|end| end.stage(stage)))
            .map_err(|error| error.to_string())
    }

    /// The transfers of each barrel, group by group, in barrel-table order.
    pub(crate) fn transfers(&self, stage: &[f64]) -> Result<Vec<Transfer>, String> {
        let mut out = Vec::with_capacity(self.transfer_count());
        for placed in &self.groups {
            for barrel in &placed.barrels {
                out.extend(barrel.transfers(&Self::evaluate(&placed.group, barrel, stage)?, stage));
            }
        }
        Ok(out)
    }

    /// Per group: `[flow, stage HW, stage TW, velocity HW, velocity TW]`. The flow is the sum of
    /// the barrel flows the step took (`taken`, as [`Self::transfers`] orders them; the evaluation
    /// at `stage` before any step), the stages those of the first barrel's openings and the
    /// velocities the group flow over one barrel's flow area.
    pub(crate) fn sample(
        &self,
        stage: &[f64],
        taken: &[Transfer],
        segment_flows: &mut [f32],
    ) -> Result<Vec<[f32; 5]>, String> {
        let mut k = 0;
        let mut out = Vec::with_capacity(self.groups.len());
        for placed in &self.groups {
            let mut barrels = Vec::with_capacity(placed.barrels.len());
            for barrel in &placed.barrels {
                let flow = Self::evaluate(&placed.group, barrel, stage)?;
                let parts = k..k + barrel.transfer_count();
                k = parts.end;
                let q = taken.get(parts).map_or(flow.discharge, structure_flow);
                barrel.report_segment(self.rules, &flow, segment_flows);
                barrels.push((q, flow));
            }
            let levels = placed.barrels[0]
                .openings
                .each_ref()
                .map(|end| end.stage(stage));
            out.push(group_row(&barrels, levels));
        }
        Ok(out)
    }
}

/// One group's `[flow, stage HW, stage TW, velocity HW, velocity TW]` from each barrel's flow the
/// step took and its evaluation.
pub(crate) fn group_row(barrels: &[(f32, LevelCulvertFlow)], levels: [f32; 2]) -> [f32; 5] {
    let mut discharge = 0.0_f32;
    let mut evaluated = 0.0_f32;
    let mut areas = [0.0_f32; 2];
    let mut flowing = [0_u16; 2];
    let mut single = [0.0_f32; 2];
    for (q, flow) in barrels {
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
    let velocity = if barrels.len() == 1 {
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
    [discharge, levels[0], levels[1], velocity[0], velocity[1]]
}

/// The group a connection refers its stages to, and its station: the middle of the barrel
/// stations of the group with the lowest invert, the first on a tie.
pub(crate) fn reference<'a>(
    groups: impl Iterator<Item = &'a ConnectionCulvertGroup>,
) -> (usize, f32) {
    let lowest =
        |group: &ConnectionCulvertGroup| group.inverts().into_iter().fold(f32::INFINITY, f32::min);
    let mut best: Option<(usize, &ConnectionCulvertGroup)> = None;
    for (k, group) in groups.enumerate() {
        if best.is_none_or(|(_, held)| lowest(group) < lowest(held)) {
            best = Some((k, group));
        }
    }
    best.map_or((0, f32::NAN), |(k, group)| {
        let (low, high) = group
            .stations
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &s| {
                (lo.min(s), hi.max(s))
            });
        (k, 0.5 * (low + high))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn barrel(heads: &[(usize, f32)], tails: &[(usize, f32)]) -> Placed {
        let end = |cells: &[(usize, f32)], invert| Opening {
            cells: cells.to_vec(),
            invert,
        };
        Placed {
            interval: 0,
            face: 7,
            cells: [3, 4],
            openings: [end(heads, 615.6), end(tails, 602.7)],
            first_cell_is_headwater: true,
        }
    }

    #[test]
    fn only_66_adds_each_barrels_signed_evaluation_to_its_own_segment() {
        let mut pipe = barrel(&[(3, 2.0), (5, 3.0)], &[(4, 5.0)]);
        for rules in [RuleSet::Hecras66, RuleSet::Hecras70] {
            let mut segments = [10.0, 25.0, 0.0];
            for (interval, discharge) in [(0, 2.0), (0, 4.0), (1, -3.0)] {
                pipe.interval = interval;
                let flow = LevelCulvertFlow {
                    discharge,
                    ..LevelCulvertFlow::default()
                };
                pipe.report_segment(rules, &flow, &mut segments);
            }
            let expected = match rules {
                RuleSet::Hecras66 => [16.0, 22.0, 0.0],
                RuleSet::Hecras70 => [10.0, 25.0, 0.0],
            };
            assert_eq!(segments, expected);
        }
    }

    /// The barrel law has slopes, the solver's matrix does not take them, whichever way the
    /// barrel runs.
    #[test]
    fn a_barrel_flow_is_held_without_a_slope() {
        let barrel = barrel(&[(3, 5.0)], &[(4, 5.0)]);
        for (discharge, cell, sign) in [(12.5, 3, 1.0), (-12.5, 4, -1.0)] {
            let flow = LevelCulvertFlow {
                discharge,
                slopes: [2.0, -1.5],
                ..LevelCulvertFlow::default()
            };
            let [transfer] = barrel.transfers(&flow, &[0.0; 5])[..] else {
                panic!("one transfer")
            };
            assert_eq!((transfer.face, transfer.cell), (7, cell));
            assert_eq!((transfer.sign, transfer.discharge), (sign, 12.5));
            assert_eq!(transfer.slope, 0.0);
            assert_eq!(transfer.headwater_flow(), discharge);
        }
    }

    /// The projecting pipe of derived BaldEagle Sayers Dam at four minutes of HEC-RAS 7.0.2: the
    /// stages of the pool cell and the toe cell, and the reported headwater.
    #[test]
    fn an_opening_over_two_cells_takes_the_mean_of_those_above_its_invert() {
        let barrel = barrel(&[(0, 0.211_688), (1, 4.788_312)], &[(2, 5.0)]);
        for (pool, toe, headwater, shares) in [
            (615.5755, 615.482_73, 615.6, [0.042_337_6, 0.957_662_4]),
            (615.6037, 615.498_17, 615.6037, [1.0, 0.0]),
            (615.688_3, 615.591_5, 615.688_3, [1.0, 0.0]),
            (
                615.716_49,
                615.645_69,
                615.648_7,
                [0.042_337_6, 0.957_662_4],
            ),
        ] {
            let stage = [pool, toe, 602.531_4];
            assert!((barrel.openings[0].stage(&stage) - headwater).abs() < 7e-5);
            // One cell under the tailwater end: its stage, also below the invert.
            assert_eq!(barrel.openings[1].stage(&stage), 602.531_4);
            let flow = LevelCulvertFlow {
                discharge: 2.0,
                ..LevelCulvertFlow::default()
            };
            let transfers = barrel.transfers(&flow, &stage);
            assert_eq!(transfers.len(), barrel.transfer_count());
            for ((transfer, share), cell) in transfers.iter().zip(shares).zip([0, 1]) {
                assert_eq!(transfer.cell, cell);
                assert!((transfer.discharge - 2.0 * share).abs() < 1e-6);
                assert_eq!(
                    transfer.mode,
                    TransferMode::AddBetweenCells { cells: [cell, 2] }
                );
            }
            assert!((structure_flow(&transfers) - 2.0).abs() < 1e-6);
        }
    }
}
