//! Native-layout finite-difference, mesh and lateral-weir results on the shared clock.

use super::{LateralCoupledModel, LateralCoupledOutput};
use crate::mesh::Mesh;
use fast_unsteady_bundle::Bundle;
use fast_unsteady_fd1d::{
    lateral_mesh::{LateralMesh, MeshPipe},
    model::CrossingNode,
    report,
};
use fast_unsteady_h5::build::{
    attr_f32, attr_i32, attr_str, f32_dataset, i32_dataset, string_dataset,
};
use fast_unsteady_results::{
    BASE_TS, BreachStart, CrossingKind, LateralWeirSeries, LateralWeirValues, ResultsTree,
    UNSTEADY, computed_1d_through, time::Instant,
};
use std::collections::BTreeMap;

#[derive(Debug)]
pub(in crate::model) struct LateralOutputMap {
    cells: Vec<usize>,
    segment_cells: Vec<usize>,
    headwater_stations: Vec<f32>,
    headwater_sections: Vec<usize>,
    /// The receiving face and cell of the tailwater interval that holds the culvert barrels.
    pub(in crate::model) culvert_outlet: Option<(usize, usize)>,
    /// For each gate opening, the receiving face and cell of every tailwater interval its span
    /// crosses, with the width of the span inside it.
    pub(in crate::model) gate_outlets: Vec<Vec<(usize, usize, f32)>>,
    /// The receiving face and cell of the tailwater interval that holds the breach station: the
    /// whole flow of a breach that is still a pipe enters there.
    pub(in crate::model) breach_outlet: Option<(usize, usize)>,
}

impl LateralOutputMap {
    pub(in crate::model) fn new(
        weir: &LateralMesh,
        edges: &BTreeMap<[usize; 2], (usize, usize)>,
    ) -> Result<Self, String> {
        let cells: Vec<_> = weir
            .tailwater_points
            .windows(2)
            .map(|pair| {
                let mut key = [pair[0], pair[1]];
                key.sort_unstable();
                edges
                    .get(&key)
                    .map(|&(_, cell)| cell)
                    .ok_or_else(|| format!("{}: missing output face for {key:?}", weir.name))
            })
            .collect::<Result<_, _>>()?;
        let segment_cells = weir.stations[..weir.stations.len() - 1]
            .iter()
            .map(|&station| {
                let i = weir.tailwater_stations.partition_point(|&s| s <= station) - 1;
                cells[i]
            })
            .collect();
        let (headwater_sections, headwater_stations) =
            weir.output_headwater.iter().copied().unzip();
        // A culvert or gate opening discharges through the receiving face of the tailwater
        // interval holding its station, into that face's cell.
        let outlet = |station: f32, what: &str| {
            let i = weir
                .tailwater_stations
                .partition_point(|&s| s <= station)
                .clamp(1, weir.tailwater_stations.len() - 1)
                - 1;
            let mut key = [weir.tailwater_points[i], weir.tailwater_points[i + 1]];
            key.sort_unstable();
            edges
                .get(&key)
                .copied()
                .ok_or_else(|| format!("{}: missing {what} outlet face {key:?}", weir.name))
        };
        let culvert_outlet = weir
            .culvert_station()
            .map(|station| outlet(station, "culvert"))
            .transpose()?;
        let breach_outlet = weir
            .breach_station()
            .map(|station| outlet(station, "breach"))
            .transpose()?;
        // A gate opening is cut at the tailwater face points its span crosses; each piece
        // discharges into the cell behind its own interval.
        let gate_outlets = weir
            .gate_spans()
            .into_iter()
            .map(|[start, end]| {
                let mut cuts = vec![start];
                cuts.extend(
                    weir.tailwater_stations
                        .iter()
                        .copied()
                        .filter(|&s| start < s && s < end),
                );
                cuts.push(end);
                cuts.windows(2)
                    .map(|piece| {
                        let (face, cell) = outlet(0.5 * (piece[0] + piece[1]), "gate")?;
                        Ok((face, cell, piece[1] - piece[0]))
                    })
                    .collect::<Result<Vec<_>, String>>()
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            cells,
            segment_cells,
            headwater_stations,
            headwater_sections,
            culvert_outlet,
            gate_outlets,
            breach_outlet,
        })
    }
}

#[derive(Debug, Default)]
pub(in crate::model) struct LateralSeries {
    common: [LateralWeirSeries; 3],
    tailwater: [Vec<f32>; 3],
    cells: [Vec<f32>; 3],
}

fn at_station(
    points: &[f32],
    values: &[f32],
    station: f32,
    interpolate: impl FnOnce(f32, f32, f32) -> f32,
) -> f32 {
    let upper = points.partition_point(|&point| point < station);
    if upper == 0 {
        return values[0];
    }
    if upper == points.len() {
        return values[upper - 1];
    }
    let correction = interpolate(
        points[upper] - station,
        points[upper - 1] - points[upper],
        values[upper] - values[upper - 1],
    );
    values[upper] + correction
}

/// One step of a lateral gate group: each opening's flow (cfs, positive into the area) and the
/// group's reported row.
pub(in crate::model) type GateRow<'a> = (&'a [f32], [f32; 6]);

/// The receiving face and cell of each crest piece of one lateral, in piece order.
pub(in crate::model) type Link = [(usize, usize)];

/// What crosses one lateral in a step: the flow of each crest piece, then the culvert, the gate
/// openings and the breach pipe.
pub(in crate::model) type Transfers<'a> =
    (&'a [f32], Option<[f32; 5]>, Option<GateRow<'a>>, MeshPipe);

impl LateralSeries {
    pub(in crate::model) fn record(
        &mut self,
        map: &LateralOutputMap,
        weir: &LateralMesh,
        [section_stage, section_flow]: [&[f32]; 2],
        (mesh, stages, link): (&Mesh, &[f64], &Link),
        (flow, culvert, gate, pipe): Transfers<'_>,
        cadence: [bool; 3],
    ) {
        // `stages` is the start-of-step mesh state, except after a 1D-2D coupling retry: native
        // then reports the tailwater state it checked after the accepted sweep.
        let stage_of = |cell: usize| stages[cell];
        let headwater: Vec<_> = map
            .headwater_sections
            .iter()
            .map(|&i| section_stage[i])
            .collect();
        let head_at = |station| {
            at_station(
                &map.headwater_stations,
                &headwater,
                station,
                |offset, span, rise| (offset * rise) / span,
            )
        };
        let hydraulic_head = |piece: &fast_unsteady_fd1d::lateral_mesh::LateralPiece| {
            let [up, down] = piece.headwater_ends.map(|i| section_stage[i]);
            piece.headwater_weights.map(|w| up + w * (down - up))
        };
        let cells: Vec<_> = map.cells.iter().map(|&i| stage_of(i) as f32).collect();
        let wet = |i: usize| {
            let cell = map.cells[i];
            stage_of(cell) > f64::from(mesh.cells[cell].minimum_elevation)
        };
        let mut tailwater = vec![cells[0]];
        for (i, pair) in cells.windows(2).enumerate() {
            let stage = if wet(i) && wet(i + 1) {
                0.5 * (pair[0] + pair[1])
            } else {
                pair[0].min(pair[1])
            };
            tailwater.push(stage);
        }
        tailwater.push(*cells.last().unwrap());
        let tail_at = |station| {
            at_station(
                &weir.tailwater_stations,
                &tailwater,
                station,
                |offset, span, rise| (offset / span) * rise,
            )
        };
        let mut segment_flows = vec![0.0; weir.stations.len()];
        let mut wet_start = f32::INFINITY;
        let mut wet_end = f32::NEG_INFINITY;
        let mut max_depth = 0.0_f32;
        let mut wetted_width = 0.0;
        let mut wetted_area = 0.0;
        let mut submergence = 0.0_f32;
        let [mut breach_flow, mut breach_area] = [0.0_f32; 2];
        let mut coefficient = weir.coefficient;
        for ((piece, &transfer), &(_, cell)) in weir.pieces.iter().zip(flow).zip(link) {
            segment_flows[piece.segment] += transfer;
            if transfer == 0.0 {
                continue;
            }
            coefficient = piece.coefficient;
            if piece.breach {
                breach_flow += transfer;
            }
            let area_before = wetted_area;
            let elevation = stage_of(cell);
            let invert = f64::from(mesh.cells[cell].minimum_elevation);
            let tail = (elevation > invert).then_some(elevation as f32);
            let (_, _, ratio) = weir.hydraulics(piece, section_stage, tail);
            submergence = submergence.max(ratio);
            if transfer > 0.0 {
                // The reported variables accumulate over each wetted midpoint half, using the
                // stage minus the chord crest at each half end.
                let native = weir.weir_calls(piece, section_stage, tail);
                for call in native.calls {
                    let span = call.end - call.start;
                    let [left, right] = call.head;
                    max_depth = max_depth.max(left.max(right));
                    wetted_width += span;
                    wetted_area += (0.5 * span) * (left + right);
                }
                if piece.breach {
                    breach_area += wetted_area - area_before;
                }
                for [start, end] in native.reported {
                    if wet_start.is_infinite() {
                        wet_start = start;
                    }
                    wet_end = end;
                }
                continue;
            }
            let [lo, hi] = piece.station;
            let stage = if transfer > 0.0 {
                hydraulic_head(piece)
            } else {
                piece.station.map(tail_at)
            };
            let [left, right] = [stage[0] - piece.crest[0], stage[1] - piece.crest[1]];
            if left <= 0.0 && right <= 0.0 {
                continue;
            }
            let crossing = |a, b| lo + (hi - lo) * a / (a - b);
            let start = if left < 0.0 {
                crossing(left, right)
            } else {
                lo
            };
            let end = if right < 0.0 {
                crossing(left, right)
            } else {
                hi
            };
            wet_start = wet_start.min(start);
            wet_end = wet_end.max(end);
            max_depth = max_depth.max(left).max(right);
            wetted_width += end - start;
            wetted_area += 0.5 * (left.max(0.0) + right.max(0.0)) * (end - start);
            if piece.breach {
                breach_area += wetted_area - area_before;
            }
        }
        let weir_total = segment_flows.iter().fold(0.0, |q, flow| q + flow);
        // HEC-RAS books the culvert flow in the segment holding its barrels.
        if let (Some(values), Some(segment)) = (culvert, weir.culvert_segment()) {
            segment_flows[segment] += values[0];
        }
        // Each gate opening's flow likewise, in the segment holding the opening.
        if let Some((flows, _)) = gate {
            for (segment, &q) in weir.gate_segments().into_iter().zip(flows) {
                segment_flows[segment] += q;
            }
        }
        // The flow of a breach that is still a pipe is part of the total only.
        if let Some(segment) = weir.breach_segment() {
            segment_flows[segment] += pipe.flow;
        }
        let total = segment_flows.iter().fold(0.0, |q, flow| q + flow);
        let mut variables = [f32::NAN; 9];
        variables[0] = weir_total;
        let lowest_crest = weir
            .pieces
            .iter()
            .flat_map(|piece| piece.crest)
            .fold(f32::INFINITY, f32::min);
        if weir
            .stations
            .iter()
            .any(|&station| head_at(station) > lowest_crest)
        {
            variables[4] = 0.0;
        }
        if wetted_width > 0.0 {
            variables[1..].copy_from_slice(&[
                wet_start,
                wet_end,
                wetted_width,
                max_depth,
                wetted_area / wetted_width,
                wetted_area,
                coefficient,
                submergence,
            ]);
        }
        if weir.breach_station().is_some() && wetted_width > 0.0 {
            let tails: Vec<_> = link
                .iter()
                .map(|&(_, cell)| {
                    let wet = stage_of(cell) > f64::from(mesh.cells[cell].minimum_elevation);
                    wet.then_some(stage_of(cell) as f32)
                })
                .collect();
            if let Some((depth, ratio)) = weir.open_breach_report(section_stage, &tails) {
                [variables[4], variables[8]] = [depth, ratio];
            }
        }
        let reference = weir.report_station;
        let reference_cell = weir
            .tailwater_stations
            .partition_point(|&station| station <= reference)
            .saturating_sub(1)
            .min(cells.len() - 1);
        let us = weir.headwater_sections[0];
        let ds = *weir.headwater_sections.last().unwrap();
        let left = head_at(weir.stations[0]);
        let right = head_at(*weir.stations.last().unwrap());
        let structure = [
            total,
            weir_total,
            0.5 * (left + right),
            cells[reference_cell],
            section_flow[us],
            section_flow[ds],
            left,
            right,
        ];
        let breach = weir.breach_station().map(|station| {
            let mut row = [f32::NAN; 10];
            [row[0], row[1]] = [head_at(station), tail_at(station)];
            if let Some(opening) = weir.breach_opening() {
                [row[2], row[3]] = [opening.width, opening.bottom];
                let (flow, area) = if let Some(top) = opening.top {
                    row[9] = top;
                    (pipe.flow, pipe.area)
                } else {
                    [row[4], row[5]] = [opening.left_slope, opening.right_slope];
                    (breach_flow, breach_area)
                };
                let velocity = if area > 0.0 { flow / area } else { 0.0 };
                row[6..9].copy_from_slice(&[flow, velocity, area]);
            }
            row
        });
        for (index, due) in cadence.into_iter().enumerate() {
            if due {
                let series = &mut self.common[index];
                if let Some(row) = &breach {
                    let columns = if weir.is_piping_breach() { 10 } else { 9 };
                    series.breach.extend_from_slice(&row[..columns]);
                }
                series.segment_flow.extend_from_slice(&segment_flows);
                series
                    .headwater
                    .extend(weir.stations.iter().map(|&station| head_at(station)));
                series.structure.push(structure);
                series.weir.push(variables);
                if let Some(values) = culvert {
                    series.culvert.push(values);
                }
                if let Some((_, values)) = gate {
                    series.gates.push(values);
                    series.gate_total.push(values[0]);
                }
                self.tailwater[index].extend(weir.stations.iter().map(|&station| tail_at(station)));
                self.cells[index].extend_from_slice(&cells);
            }
        }
    }
}

impl LateralCoupledModel {
    /// Build the coupled development result tree with river, mesh and lateral-weir outputs.
    pub fn fixed_step_result_tree(
        &self,
        bundle: &Bundle,
        output: &LateralCoupledOutput,
        wall_seconds: f64,
    ) -> Result<ResultsTree, String> {
        self.fixed_step_result_tree_through(bundle, output, wall_seconds, None)
    }

    /// [`Self::fixed_step_result_tree`] capped at `truncated_end` when `--stop-after-hours`
    /// shortened the window.
    pub fn fixed_step_result_tree_through(
        &self,
        bundle: &Bundle,
        output: &LateralCoupledOutput,
        wall_seconds: f64,
        truncated_end: Option<Instant>,
    ) -> Result<ResultsTree, String> {
        let _phase = crate::phases::enter(crate::phases::Phase::Results);
        let mut river = report::values(&self.river, &output.river, wall_seconds);
        let compiled_nodes = self.area_count() != 1 || self.river.pool_count() != 0;
        if compiled_nodes {
            // The compiled node labels replace the reach's Node Info below, so the crossings'
            // provisional labels go first; their schematic numbers count the interleaved pools
            // and areas that the reach's own list lacks.
            let first = river.storage.len()
                + river.storage_connections.len()
                + usize::from(river.pump.is_some());
            for crossing in &mut river.crossings {
                crossing.schematic_node = first;
            }
            for weir in river
                .lateral_weir
                .iter_mut()
                .chain(&mut river.additional_lateral_weirs)
            {
                weir.schematic_node = first;
            }
        }
        let mut tree = computed_1d_through(&bundle.summary, &self.river.xs, &river, truncated_end)?;
        let laterals = LateralOutputs {
            xs: &self.river.xs,
            weirs: &self.river.mesh_laterals,
            geometry: &self.mesh.geometry,
            maps: &self.lateral_maps,
            series: &output.lateral_series,
            breach_starts: &output.breach_starts,
        };
        // One area without pools keeps the qualified labelling; with several areas or pools
        // the labels come from the compiled node attributes.
        if !compiled_nodes {
            laterals.write_schematic_nodes(bundle, &mut tree, &self.river.crossing_nodes())?;
        } else {
            let nodes = crate::model::direct::schematic_nodes(bundle)?;
            let path = format!("{UNSTEADY}/Geometry Info/Node Info");
            tree.datasets.retain(|dataset| dataset.name != path);
            tree.datasets
                .push(string_dataset(&path, 132, &nodes, false));
            crate::model::direct::write_pool_laterals(bundle, &river, &mut tree)?;
        }
        let mesh = self.mesh.fixed_step_result_tree(bundle, &output.mesh)?;
        append_mesh_outputs(&mut tree, mesh);
        // The areas' accounting in float32, summed in area order.
        let mesh_volume = output
            .mesh
            .areas
            .iter()
            .map(|area| area.volume_accounting)
            .reduce(|mut total, next| {
                total.volume_start += next.volume_start;
                total.volume_end += next.volume_end;
                total.flux_in += next.flux_in;
                total.flux_out += next.flux_out;
                total
            })
            .ok_or("coupled result without a 2D area")?;
        let internal = (output.internal_inflow_ft3 / 43_560.0) as f32;
        let start = river.volume.volume_start + mesh_volume.volume_start;
        let end = river.volume.volume_end + mesh_volume.volume_end;
        let inflow = river.volume.flux_in + (mesh_volume.flux_in - internal);
        let internal_out = (output.internal_outflow_ft3 / 43_560.0) as f32;
        let outflow = river.volume.flux_out + (mesh_volume.flux_out - internal_out);
        let mesh_contributes = [
            mesh_volume.volume_start,
            mesh_volume.volume_end,
            mesh_volume.flux_in,
            mesh_volume.flux_out,
        ]
        .into_iter()
        .any(|amount| amount != 0.0)
            || output.internal_inflow_ft3 != 0.0;
        let (error, percent) = if mesh_contributes {
            // Native forms the system balance in float64; the 1D-2D exchange cancels.
            fast_unsteady_fd1d::report::coupled_volume_error(&output.river, output.area_volumes)
        } else {
            // With no 2D volume or flux, preserve the FD balance computed before rounding.
            (river.volume.error, river.volume.error_percent)
        };
        let summary = format!("{UNSTEADY}/Summary/Volume Accounting");
        tree.groups.retain(|(name, _)| name != &summary);
        tree.groups.push((
            summary,
            vec![
                attr_f32("Error", error),
                attr_f32("Error Percent", percent),
                attr_f32("Total Boundary Flux of Water In", inflow),
                attr_f32("Total Boundary Flux of Water Out", outflow),
                attr_f32("Volume Starting", start),
                attr_f32("Volume Ending", end),
                attr_str("Vol Accounting in", "Acre Feet"),
            ],
        ));
        let blocks = lateral_result_blocks();
        debug_assert_eq!(blocks[0], BASE_TS);
        match &output.mesh.calibration_regions {
            Some(regions) => {
                crate::model::regions::add_region_series(&mut tree, &blocks[..2], regions)?
            }
            None => super::calibration::write_dry_regions(
                self,
                bundle,
                output,
                &blocks[..2],
                &mut tree,
            )?,
        }
        laterals.write_series(&mut tree);
        fast_unsteady_results::twod::add_compute_messages(&mut tree);
        Ok(tree)
    }
}

pub(in crate::model) struct LateralOutputs<'a> {
    pub xs: &'a [[String; 4]],
    pub weirs: &'a [LateralMesh],
    pub geometry: &'a crate::geometry::Geometry,
    pub maps: &'a [LateralOutputMap],
    pub series: &'a [LateralSeries],
    /// When each lateral's breach started; empty on a route without breaches.
    pub breach_starts: &'a [Option<BreachStart>],
}

impl LateralOutputs<'_> {
    pub(in crate::model) fn write_series(&self, tree: &mut ResultsTree) {
        let blocks = lateral_result_blocks();
        for (id, ((weir, map), series)) in self
            .weirs
            .iter()
            .zip(self.maps)
            .zip(self.series)
            .enumerate()
        {
            let last = weir.stations.len() - 1;
            let stations: Vec<_> = weir
                .stations
                .iter()
                .enumerate()
                .map(|(k, &station)| {
                    let i = if k == last {
                        map.headwater_stations
                            .partition_point(|&point| point < station)
                    } else {
                        map.headwater_stations
                            .partition_point(|&point| point <= station)
                            - 1
                    };
                    self.xs[map.headwater_sections[i]][2].clone()
                })
                .collect();
            LateralWeirValues {
                name: &weir.name,
                after_node: weir.node,
                schematic_node: weir.node,
                stations: &weir.stations,
                river_stations: &stations,
                tailwater_stations: None,
                gate_names: weir.gate_name().into_iter().collect(),
                culvert_name: weir.culvert_name(),
                report_station: weir.report_station,
                cadences: &series.common,
                rules: None,
                breach_station: weir.breach_station(),
                piping_breach: weir.is_piping_breach(),
                breach_start: self.breach_starts.get(id).cloned().flatten(),
            }
            .write(tree, &blocks);
            let face_points: Vec<_> = weir.tailwater_points.iter().map(|&i| i as i32).collect();
            let segment_cells: Vec<_> = map
                .segment_cells
                .iter()
                .map(|cell| format!("{cell:>10}"))
                .collect();
            for (index, block) in blocks.iter().enumerate() {
                let root = format!("{block}/Lateral Structures/{}", weir.name);
                let geometry = format!("{root}/Geometric Info");
                let segments = format!("{root}/HW TW Segments");
                tree.groups.push((
                    root.clone(),
                    vec![attr_i32("Node Pointer", weir.node as i32 + 1)],
                ));
                let points = [face_points.len() as u64];
                tree.datasets.push(i32_dataset(
                    &format!("{geometry}/Tailwater Face Points"),
                    &points,
                    &face_points,
                    Vec::new(),
                ));
                tree.datasets.push(f32_dataset(
                    &format!("{geometry}/Tailwater Face Points Stations"),
                    &points,
                    &weir.tailwater_stations,
                    Vec::new(),
                ));
                if let (Some(name), Some((_, cell))) = (weir.culvert_name(), map.culvert_outlet) {
                    tree.datasets.push(i32_dataset(
                        &format!("{geometry}/Gates and Culverts/{name}/Culvert CL Cell TW"),
                        &[1],
                        &[cell as i32],
                        Vec::new(),
                    ));
                }
                let mut cell_labels = string_dataset(
                    &format!("{segments}/Tailwater Cells"),
                    10,
                    &segment_cells,
                    false,
                );
                cell_labels.attrs.push(attr_str(
                    "Tailwater Cells",
                    "Tailwater Cell for given segment",
                ));
                tree.datasets.push(cell_labels);
                let rows = series.common[index].structure.len() as u64;
                tree.datasets.push(f32_dataset(
                    &format!("{root}/HW TW Cells/Water Surface TW Cells"),
                    &[rows, map.cells.len() as u64],
                    &series.cells[index],
                    vec![attr_str("Units", "ft")],
                ));
                let path = format!("{segments}/Water Surface TW");
                let stage = tree
                    .datasets
                    .iter_mut()
                    .find(|dataset| dataset.name == path)
                    .unwrap();
                *stage = f32_dataset(
                    &path,
                    &[rows, weir.stations.len() as u64],
                    &series.tailwater[index],
                    std::mem::take(&mut stage.attrs),
                );
            }
        }
    }

    pub(in crate::model) fn write_schematic_nodes(
        &self,
        bundle: &Bundle,
        tree: &mut ResultsTree,
        crossings: &[CrossingNode],
    ) -> Result<(), String> {
        let group = "Geometry/GeomPreprocess/NODE2ICS";
        let (_, xs_nodes) = bundle.h5.i32_array(&format!("{group}/ICS2NODE"))?;
        let (_, node_sections) = bundle.h5.i32_array(&format!("{group}/NODE2ICS"))?;
        let count = node_sections.len();
        if xs_nodes.len() < self.xs.len() {
            return Err("coupled schematic is missing cross-section nodes".into());
        }
        let mut nodes = vec![String::new(); count];
        for ([river, reach, station, _], node) in self.xs.iter().zip(xs_nodes) {
            let index = usize::try_from(node - 1)
                .ok()
                .filter(|&i| i < count)
                .ok_or("cross section points outside the coupled schematic")?;
            nodes[index] = format!("{river} {reach} {station} XS");
        }
        for weir in self.weirs {
            let label = nodes
                .get_mut(weir.node)
                .filter(|value| value.is_empty())
                .ok_or("lateral structure overlaps the coupled schematic")?;
            *label = format!("{} LS", weir.name);
        }
        label_crossings(&mut nodes, crossings)?;
        let empty: Vec<_> = nodes.iter_mut().filter(|s| s.is_empty()).collect();
        if empty.len() != self.geometry.areas.len() {
            return Err("coupled schematic has unexpected unbound nodes".into());
        }
        for (label, area) in empty.into_iter().zip(&self.geometry.areas) {
            *label = format!("{} 2D", area.name);
        }
        let path = format!("{UNSTEADY}/Geometry Info/Node Info");
        tree.datasets.retain(|dataset| dataset.name != path);
        tree.datasets
            .push(string_dataset(&path, 132, &nodes, false));
        Ok(())
    }
}

fn lateral_result_blocks() -> [String; 3] {
    ["Base Output", "DSS Hydrograph Output", "DSS Profile Output"]
        .map(|block| format!("{UNSTEADY}/Output/Output Blocks/{block}/Unsteady Time Series"))
}

pub(in crate::model) fn append_mesh_outputs(tree: &mut ResultsTree, mesh: ResultsTree) {
    let mesh_path = |name: &str| {
        [
            "/2D Flow Areas",
            "/2D Global",
            "/Geometry Info/2D Area(s)",
            "/Volume Accounting 2D",
        ]
        .iter()
        .any(|part| name.contains(part))
    };
    tree.groups
        .extend(mesh.groups.into_iter().filter(|(name, _)| mesh_path(name)));
    tree.datasets.extend(
        mesh.datasets
            .into_iter()
            .filter(|dataset| mesh_path(&dataset.name)),
    );
    tree.streamed.extend(
        mesh.streamed
            .into_iter()
            .filter(|streamed| mesh_path(&streamed.path)),
    );
}

/// The faces in link order and their wetted crest-call areas for DW velocity reporting.
pub(in crate::model) fn wetted_weir_faces(
    weir: &LateralMesh,
    receivers: &[(usize, usize)],
    section_stages: &[f32],
    tailwater: &[Option<f32>],
) -> (Vec<usize>, Vec<(usize, f32)>) {
    let mut faces = Vec::new();
    let mut spans = Vec::<(usize, [f32; 2])>::new();
    let mut total = 0.0f32;
    for ((piece, &(face, _)), &tail) in weir.pieces.iter().zip(receivers).zip(tailwater) {
        if !faces.contains(&face) {
            faces.push(face);
        }
        for call in weir.weir_calls(piece, section_stages, tail).calls {
            let before = total;
            total += (0.5 * (call.end - call.start)) * (call.head[0] + call.head[1]);
            match spans.iter_mut().find(|entry| entry.0 == face) {
                Some(entry) => entry.1[1] = total,
                None => spans.push((face, [before, total])),
            }
        }
    }
    let wetted = spans
        .into_iter()
        .map(|(face, [before, after])| (face, after - before))
        .collect();
    (faces, wetted)
}

/// Names the rated river crossings in the coupled node table, as the standalone writer does:
/// `"{river} {reach} {station} BR"` (or `CV`) at the crossing's schematic node.
fn label_crossings(nodes: &mut [String], crossings: &[CrossingNode]) -> Result<(), String> {
    for crossing in crossings {
        let suffix = match crossing.kind {
            CrossingKind::Bridge => "BR",
            CrossingKind::Culvert => "CV",
            CrossingKind::MultipleOpening => "MO",
        };
        let label = nodes
            .get_mut(crossing.node)
            .filter(|value| value.is_empty())
            .ok_or("river crossing overlaps the coupled schematic")?;
        *label = format!("{} {suffix}", crossing.label);
    }
    Ok(())
}

#[cfg(test)]
mod crossing_labels {
    use super::{CrossingKind, CrossingNode, label_crossings};

    fn bridge(node: usize, label: &str) -> CrossingNode {
        CrossingNode {
            node,
            label: label.into(),
            kind: CrossingKind::Bridge,
        }
    }

    #[test]
    fn a_bridge_is_named_at_its_schematic_node() {
        let mut nodes = vec![String::new(); 6];
        nodes[0] = "Bald Eagle Cr. Lock Haven 36800 XS".into();
        let crossings = [
            bridge(2, "Bald Eagle Cr. Lock Haven 36737"),
            bridge(4, "Bald Eagle Cr. Lock Haven 23906"),
        ];
        label_crossings(&mut nodes, &crossings).unwrap();
        assert_eq!(nodes[2], "Bald Eagle Cr. Lock Haven 36737 BR");
        assert_eq!(nodes[4], "Bald Eagle Cr. Lock Haven 23906 BR");
        // Nothing else is touched: the 2D area label is still to be written by the caller.
        assert_eq!(
            nodes.iter().filter(|label| label.is_empty()).count(),
            3,
            "{nodes:?}"
        );
    }

    #[test]
    fn a_culvert_takes_the_cv_suffix() {
        let mut nodes = vec![String::new(); 2];
        let culvert = CrossingNode {
            node: 1,
            label: "River Reach 12".into(),
            kind: CrossingKind::Culvert,
        };
        label_crossings(&mut nodes, &[culvert]).unwrap();
        assert_eq!(nodes[1], "River Reach 12 CV");
    }

    #[test]
    fn a_crossing_may_not_overlap_a_named_node_or_leave_the_table() {
        let mut nodes = vec![String::new(); 3];
        nodes[1] = "X LS".into();
        assert!(label_crossings(&mut nodes, &[bridge(1, "B")]).is_err());
        assert!(label_crossings(&mut nodes, &[bridge(3, "B")]).is_err());
        let mut twice = vec![String::new(); 3];
        assert!(label_crossings(&mut twice, &[bridge(0, "A"), bridge(0, "B")]).is_err());
    }

    /// The coupled writer must name a bridge exactly as the standalone writer does.
    #[test]
    fn the_label_matches_the_standalone_writer() {
        use fast_unsteady_results::{CrossingSeries, ResultsTree, write_crossings};
        let block = [0.0f32; 3];
        let series = [CrossingSeries {
            schematic_node: 1,
            label: "Bald Eagle Cr. Lock Haven 36737",
            kind: CrossingKind::Bridge,
            blocks: [&block, &block, &block],
        }];
        let mut tree = ResultsTree::default();
        let nodes = vec!["Reach XS 1".to_owned(), "Reach XS 2".to_owned()];
        write_crossings(&mut tree, nodes, &series).unwrap();
        let mut coupled = vec![String::new(); 3];
        coupled[0] = "Reach XS 1".into();
        coupled[2] = "Reach XS 2".into();
        label_crossings(
            &mut coupled,
            &[bridge(1, "Bald Eagle Cr. Lock Haven 36737")],
        )
        .unwrap();
        assert_eq!(coupled[1], "Bald Eagle Cr. Lock Haven 36737 BR");
        let path = format!(
            "{}/Geometry Info/Node Info",
            fast_unsteady_results::UNSTEADY
        );
        let table = tree.datasets.iter().find(|d| d.name == path).unwrap();
        let rows: Vec<_> = table
            .data
            .chunks(132)
            .map(|row| {
                String::from_utf8_lossy(row)
                    .trim_end_matches('\0')
                    .to_owned()
            })
            .collect();
        assert_eq!(
            rows[1], coupled[1],
            "the standalone writer names the node differently"
        );
    }
}

#[cfg(test)]
mod mesh_outputs {
    use super::append_mesh_outputs;
    use fast_unsteady_h5::build::{f32_dataset, f32_streamed_dataset};
    use fast_unsteady_h5::stage::Streamed;
    use fast_unsteady_results::{BASE_TS, ResultsTree};

    /// A streamed 2D series keeps its `Streamed` entry when the mesh tree is appended, beside
    /// its valueless dataset; the mesh tree's 1D series, streamed or not, are dropped.
    #[test]
    fn streamed_mesh_series_survive_beside_their_datasets() {
        let area = format!("{BASE_TS}/2D Flow Areas/A");
        let (ws, flow) = (format!("{area}/Water Surface"), format!("{area}/Face Flow"));
        let river = format!("{BASE_TS}/Cross Sections/Flow");
        let streamed = |path: &str, generation| Streamed {
            path: path.into(),
            generation,
            rows: 2,
            width: 60_000,
        };
        let mut tree = ResultsTree::default();
        let mesh = ResultsTree {
            groups: vec![
                (area.clone(), Vec::new()),
                (format!("{BASE_TS}/Cross Sections"), Vec::new()),
            ],
            datasets: vec![
                f32_streamed_dataset(&ws, &[2, 60_000], Vec::new()),
                f32_dataset(&river, &[1], &[2.0], Vec::new()),
                f32_streamed_dataset(&flow, &[2, 60_000], Vec::new()),
            ],
            hard_links: Vec::new(),
            streamed: vec![streamed(&river, 1), streamed(&ws, 2), streamed(&flow, 3)],
        };
        append_mesh_outputs(&mut tree, mesh);
        assert_eq!(tree.streamed, [streamed(&ws, 2), streamed(&flow, 3)]);
        let names: Vec<_> = tree.datasets.iter().map(|d| d.name.as_str()).collect();
        assert_eq!(names, [ws.as_str(), flow.as_str()]);
        assert!(tree.datasets.iter().all(|d| d.data.is_empty()));
        let groups: Vec<_> = tree.groups.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(groups, [area.as_str()]);
    }
}
