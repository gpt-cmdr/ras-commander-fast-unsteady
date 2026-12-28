//! Time series for a standard lateral weir and its headwater segments.

use crate::{ResultsTree, variable_unit};
use fast_unsteady_h5::build::*;

#[derive(Debug, Clone, Default)]
pub struct LateralWeirSeries {
    pub segment_flow: Vec<f32>,
    pub headwater: Vec<f32>,
    pub structure: Vec<[f32; 8]>,
    pub weir: Vec<[f32; 9]>,
    /// The flow of a diversion rating curve; empty without one.
    pub rating: Vec<f32>,
    pub gates: Vec<[f32; 6]>,
    pub gate_total: Vec<f32>,
    pub culvert: Vec<[f32; 5]>,
    /// The `Breaching Variables` rows of a weir with a breach, one after the other: nine columns,
    /// and a tenth with the pipe top for a piping breach.
    pub breach: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct LateralWeirValues<'a> {
    pub name: &'a str,
    pub after_node: usize,
    pub schematic_node: usize,
    pub stations: &'a [f32],
    pub river_stations: &'a [String],
    pub tailwater_stations: Option<&'a [String]>,
    pub gate_names: Vec<&'a str>,
    pub culvert_name: Option<&'a str>,
    pub report_station: f32,
    pub cadences: &'a [LateralWeirSeries; 3],
    pub rules: Option<crate::RuleSeries<'a>>,
    /// Centerline station of the weir's breach.
    pub breach_station: Option<f32>,
    /// The breach starts as a pipe, so its rows carry the pipe top.
    pub piping_breach: bool,
    pub breach_start: Option<crate::BreachStart>,
}

impl LateralWeirValues<'_> {
    /// Append the common lateral-weir result groups for the three output cadences.
    pub fn write(&self, tree: &mut ResultsTree, groups: &[String; 3]) {
        let n = self.stations.len() as u64;
        for (series, root) in self.cadences.iter().zip(groups) {
            let root = format!("{root}/Lateral Structures/{}", self.name);
            let seg = format!("{root}/HW TW Segments");
            let rows = series.structure.len() as u64;
            let width = [rows, n];
            tree.datasets.push(f32_dataset(
                &format!("{seg}/Flow"),
                &width,
                &series.segment_flow,
                vec![
                    attr_str("Flow", "Flow Across the given Segment for the Time Step"),
                    attr_str("Units", "cfs"),
                ],
            ));
            tree.datasets.push(f32_dataset(
                &format!("{seg}/HW TW Station"),
                &[n],
                self.stations,
                vec![attr_str(
                    "HW TW Station",
                    "Starting/Ending station for given segment",
                )],
            ));
            tree.datasets.push(string_dataset(
                &format!("{seg}/Headwater River Stations"),
                8,
                self.river_stations,
                false,
            ));
            tree.datasets.push(f32_dataset(
                &format!("{seg}/Water Surface HW"),
                &width,
                &series.headwater,
                vec![
                    attr_str("Units", "ft"),
                    attr_str(
                        "Water Surface HW",
                        "WSEL on HW side for given Station Location and Time Step",
                    ),
                ],
            ));
            if let Some(stations) = self.tailwater_stations {
                tree.datasets.push(string_dataset(
                    &format!("{seg}/Tailwater River Stations"),
                    8,
                    stations,
                    false,
                ));
            }
            let tailwater: Vec<f32> = series
                .structure
                .iter()
                .flat_map(|row| std::iter::repeat_n(row[3], n as usize))
                .collect();
            tree.datasets.push(f32_dataset(
                &format!("{seg}/Water Surface TW"),
                &width,
                &tailwater,
                vec![
                    attr_str("Units", "ft"),
                    attr_str(
                        "Water Surface TW",
                        "WSEL on TW side for given Station Location and Time Step",
                    ),
                ],
            ));
            let mut variables = vec![
                ("Total Flow", "cfs"),
                ("Weir Flow", "cfs"),
                ("Stage HW", "ft"),
                ("Stage TW", "ft"),
                ("Flow HW US", "cfs"),
                ("Flow HW DS", "cfs"),
                ("Stage HW US", "ft"),
                ("Stage HW DS", "ft"),
            ];
            let combined;
            let values = if self.culvert_name.is_some() {
                variables.insert(4, ("Total Culvert Flow", "cfs"));
                combined = series
                    .structure
                    .iter()
                    .zip(&series.culvert)
                    .flat_map(|(row, culvert)| {
                        [
                            row[0], row[1], row[2], row[3], culvert[0], row[4], row[5], row[6],
                            row[7],
                        ]
                    })
                    .collect::<Vec<_>>();
                &combined
            } else if self.gate_names.is_empty() && series.rating.is_empty() {
                series.structure.as_flattened()
            } else {
                let (name, inserted) = if self.gate_names.is_empty() {
                    ("Rating Curve Flow", &series.rating)
                } else {
                    ("Total Gate Flow", &series.gate_total)
                };
                variables.insert(4, (name, "cfs"));
                combined = series
                    .structure
                    .iter()
                    .zip(inserted)
                    .flat_map(|(row, &gate)| {
                        [
                            row[0], row[1], row[2], row[3], gate, row[4], row[5], row[6], row[7],
                        ]
                    })
                    .collect::<Vec<_>>();
                &combined
            };
            tree.datasets.push(f32_dataset(
                &format!("{root}/Structure Variables"),
                &[rows, variables.len() as u64],
                values,
                vec![
                    attr_f32("Starting Weir Sta", self.stations[0]),
                    variable_unit(&variables),
                    attr_f32("Weir Sta for WS HW", self.report_station),
                    attr_f32("Weir Sta for WS TW", self.report_station),
                ],
            ));
            if let Some(station) = self.breach_station {
                let mut variables = vec![
                    ("Stage HW", "ft"),
                    ("Stage TW", "ft"),
                    ("Bottom-Width", "ft"),
                    ("Bottom-Elevation", "ft"),
                    ("Left Side Slope", "feet/feet"),
                    ("Right Side Slope", "feet/feet"),
                    ("Breach Flow", "cfs"),
                    ("Breach Velocity", "ft/s"),
                    ("Breach Flow Area", "ft^2"),
                ];
                if self.piping_breach {
                    variables.push(("Top-Elevation", "ft"));
                }
                let mut attrs = vec![
                    attr_f32("Centerline Breach", station),
                    variable_unit(&variables),
                ];
                attrs.extend(self.breach_start.iter().flat_map(|start| start.attrs()));
                tree.datasets.push(f32_dataset(
                    &format!("{root}/Breaching Variables"),
                    &[rows, variables.len() as u64],
                    &series.breach,
                    attrs,
                ));
            }
            if let Some(name) = self.culvert_name {
                tree.datasets.push(f32_dataset(
                    &format!("{root}/Culvert Groups/{name}"),
                    &[rows, 5],
                    series.culvert.as_flattened(),
                    vec![variable_unit(&[
                        ("Culvert Flow", "cfs"),
                        ("Stage HW", "ft"),
                        ("Stage TW", "ft"),
                        ("Velocity HW", "ft/s"),
                        ("Velocity TW", "ft/s"),
                    ])],
                ));
            }
            for (i, name) in self.gate_names.iter().enumerate() {
                let samples: Vec<_> = series
                    .gates
                    .iter()
                    .skip(i)
                    .step_by(self.gate_names.len())
                    .flat_map(|row| row.iter().copied())
                    .collect();
                tree.datasets.push(f32_dataset(
                    &format!("{root}/Gate Groups/{name}"),
                    &[rows, 6],
                    &samples,
                    vec![variable_unit(&[
                        ("Gate Flow", "cfs"),
                        ("Gate Opening", "ft"),
                        ("Stage HW", "ft"),
                        ("Stage TW", "ft"),
                        ("Gate Area", "ft^2"),
                        ("Gate Submergence", ""),
                    ])],
                ));
            }
            tree.datasets.push(f32_dataset(
                &format!("{root}/Weir Variables"),
                &[rows, 9],
                series.weir.as_flattened(),
                vec![variable_unit(&[
                    ("Weir Flow", "cfs"),
                    ("Weir Sta US", "ft"),
                    ("Weir Sta DS", "ft"),
                    ("Weir Top Width", "ft"),
                    ("Weir Max Depth", "ft"),
                    ("Weir Avg Depth", "ft"),
                    ("Weir Flow Area", "ft^2"),
                    ("Weir Coef", ""),
                    ("Weir Submergence", ""),
                ])],
            ));
        }
    }
}
