//! Native-layout finite-difference, mesh and lateral-weir results on the shared clock.

use super::{LateralCoupledModel, LateralCoupledOutput};
use crate::model::AreaRun;
use fast_unsteady_bundle::Bundle;
use fast_unsteady_fd1d::{lateral_mesh::LateralMesh, report};
use fast_unsteady_h5::build::{
    attr_f32, attr_i32, attr_str, f32_dataset, i32_dataset, string_dataset,
};
use fast_unsteady_results::{
    BASE_TS, LateralWeirSeries, LateralWeirValues, ResultsTree, UNSTEADY, computed_1d,
};
use std::collections::BTreeMap;

#[derive(Debug)]
pub(super) struct LateralOutputMap {
    cells: Vec<usize>,
    segment_cells: Vec<usize>,
    hydraulic_cells: Vec<usize>,
    headwater_stations: Vec<f32>,
    headwater_sections: Vec<usize>,
}

impl LateralOutputMap {
    pub(super) fn new(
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
        let hydraulic_cells = weir
            .pieces
            .iter()
            .map(|piece| {
                let mut key = piece.tailwater_points;
                key.sort_unstable();
                edges[&key].1
            })
            .collect();
        let (headwater_sections, headwater_stations) =
            weir.output_headwater.iter().copied().unzip();
        Ok(Self {
            cells,
            segment_cells,
            hydraulic_cells,
            headwater_stations,
            headwater_sections,
        })
    }
}

#[derive(Debug, Default)]
pub(super) struct LateralSeries {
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

impl LateralSeries {
    pub(super) fn record(
        &mut self,
        map: &LateralOutputMap,
        weir: &LateralMesh,
        [section_stage, section_flow]: [&[f32]; 2],
        (area, stages): (&AreaRun<'_>, &[f64]),
        flow: &[f32],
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
            stage_of(cell) > f64::from(area.geometry.mesh.cells[cell].minimum_elevation)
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
        for ((piece, &transfer), &cell) in weir.pieces.iter().zip(flow).zip(&map.hydraulic_cells) {
            segment_flows[piece.segment] += transfer;
            if transfer == 0.0 {
                continue;
            }
            let elevation = stage_of(cell);
            let invert = f64::from(area.geometry.mesh.cells[cell].minimum_elevation);
            let tail = (elevation > invert).then_some(elevation as f32);
            let (_, _, ratio) = weir.hydraulics(piece, section_stage, tail);
            submergence = submergence.max(ratio);
            if transfer > 0.0 {
                // Native accumulates the reported variables in the native routine, one call per wetted
                // midpoint half, using the passed stage minus the chord crest at each call end.
                let native = weir.weir_calls(piece, section_stage, tail);
                for call in native.calls {
                    let span = call.end - call.start;
                    let [left, right] = call.head;
                    max_depth = max_depth.max(left.max(right));
                    wetted_width += span;
                    wetted_area += (0.5 * span) * (left + right);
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
        }
        let total = segment_flows.iter().fold(0.0, |q, flow| q + flow);
        let mut variables = [f32::NAN; 9];
        variables[0] = total;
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
                weir.coefficient,
                submergence,
            ]);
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
            total,
            0.5 * (left + right),
            cells[reference_cell],
            section_flow[us],
            section_flow[ds],
            left,
            right,
        ];
        for (index, due) in cadence.into_iter().enumerate() {
            if due {
                let series = &mut self.common[index];
                series.segment_flow.extend_from_slice(&segment_flows);
                series
                    .headwater
                    .extend(weir.stations.iter().map(|&station| head_at(station)));
                series.structure.push(structure);
                series.weir.push(variables);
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
        let river = report::values(&self.river, &output.river, wall_seconds);
        let mut tree = computed_1d(&bundle.summary, &self.river.xs, &river)?;
        self.write_schematic_nodes(bundle, &mut tree)?;
        let mesh = self.mesh.fixed_step_result_tree(bundle, &output.mesh)?;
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
        let mesh_volume = output.mesh.areas[0].volume_accounting;
        let internal = (output.internal_inflow_ft3 / 43_560.0) as f32;
        let start = river.volume.volume_start + mesh_volume.volume_start;
        let end = river.volume.volume_end + mesh_volume.volume_end;
        let inflow = river.volume.flux_in + (mesh_volume.flux_in - internal);
        let outflow = river.volume.flux_out + mesh_volume.flux_out;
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
        let blocks = ["Base Output", "DSS Hydrograph Output", "DSS Profile Output"]
            .map(|block| format!("{UNSTEADY}/Output/Output Blocks/{block}/Unsteady Time Series"));
        debug_assert_eq!(blocks[0], BASE_TS);
        let hydrograph_stride = (self.hydrograph_seconds / self.mesh.base_step_seconds) as usize;
        super::calibration::write_dry_regions(
            &bundle.h5,
            &bundle.summary.boundary_sidecar.path,
            &self.mesh.geometry.areas[0],
            mesh_volume,
            [
                output.mesh.times.len(),
                output
                    .mesh
                    .computation_times
                    .len()
                    .div_ceil(hydrograph_stride),
            ],
            &blocks[..2],
            &mut tree,
        )?;
        for ((weir, map), series) in self
            .river
            .mesh_laterals
            .iter()
            .zip(&self.lateral_maps)
            .zip(&output.lateral_series)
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
                    self.river.xs[map.headwater_sections[i]][2].clone()
                })
                .collect();
            LateralWeirValues {
                name: &weir.name,
                after_node: weir.node,
                schematic_node: weir.node,
                stations: &weir.stations,
                river_stations: &stations,
                tailwater_stations: None,
                gate_names: Vec::new(),
                culvert_name: None,
                report_station: weir.report_station,
                cadences: &series.common,
                rules: None,
            }
            .write(&mut tree, &blocks);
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
        Ok(tree)
    }

    fn write_schematic_nodes(&self, bundle: &Bundle, tree: &mut ResultsTree) -> Result<(), String> {
        let group = "Geometry/GeomPreprocess/NODE2ICS";
        let (_, xs_nodes) = bundle.h5.i32_array(&format!("{group}/ICS2NODE"))?;
        let (_, node_sections) = bundle.h5.i32_array(&format!("{group}/NODE2ICS"))?;
        let count = node_sections.len();
        if xs_nodes.len() < self.river.xs.len() {
            return Err("coupled schematic is missing cross-section nodes".into());
        }
        let mut nodes = vec![String::new(); count];
        for ([river, reach, station, _], node) in self.river.xs.iter().zip(xs_nodes) {
            let index = usize::try_from(node - 1)
                .ok()
                .filter(|&i| i < count)
                .ok_or("cross section points outside the coupled schematic")?;
            nodes[index] = format!("{river} {reach} {station} XS");
        }
        for weir in &self.river.mesh_laterals {
            let label = nodes
                .get_mut(weir.node)
                .filter(|value| value.is_empty())
                .ok_or("lateral structure overlaps the coupled schematic")?;
            *label = format!("{} LS", weir.name);
        }
        let empty: Vec<_> = nodes.iter_mut().filter(|s| s.is_empty()).collect();
        if empty.len() != self.mesh.geometry.areas.len() {
            return Err("coupled schematic has unexpected unbound nodes".into());
        }
        for (label, area) in empty.into_iter().zip(&self.mesh.geometry.areas) {
            *label = format!("{} 2D", area.name);
        }
        let path = format!("{UNSTEADY}/Geometry Info/Node Info");
        tree.datasets.retain(|dataset| dataset.name != path);
        tree.datasets
            .push(string_dataset(&path, 132, &nodes, false));
        Ok(())
    }
}
