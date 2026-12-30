//! The project DSS records of a solve, taken from its results tree in memory.
//!
//! HEC-RAS 7.0.2 fills the plan's DSS file from the rows of `DSS Hydrograph Output`. The names,
//! units and values here are those of native DSS files compared with the results HDF of the same
//! run (`docs/dss-output.md`). A family without such a comparison is reported in
//! [`DssRecords::unsupported`] and not guessed.

use crate::twod::DSS_HYDROGRAPH;
use crate::{ResultsTree, UNSTEADY, time};
use fast_unsteady_bundle::dss_request::{
    A_BOUNDARY_LINE, A_CONNECTION, A_REFERENCE_LINE, A_REFERENCE_POINT, A_STORAGE_AREA,
    area_location,
};
use fast_unsteady_bundle::hdf::trim_fixed;
use fast_unsteady_h5::{Attr, Dataset, H5Type, Values};
use std::collections::{BTreeMap, BTreeSet};

/// HEC-DSS's missing value. Native stores it where the results HDF holds NaN (the breach
/// columns before the breach).
pub const DSS_MISSING: f32 = -f32::MAX;

/// Longest unit text of a native record: `feet/feet` is stored as `feet/fee`.
const UNIT_BYTES: usize = 8;

/// One regular time series.
#[derive(Debug, Clone, PartialEq)]
pub struct DssRecord {
    /// A part.
    pub kind: &'static str,
    /// B part.
    pub location: String,
    /// C part.
    pub parameter: String,
    pub units: String,
    /// One value per output row, instantaneous.
    pub values: Vec<f32>,
}

/// The records of one solve.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DssRecords {
    /// Time of the first row, seconds since 1970-01-01.
    pub start: time::Instant,
    pub rows: usize,
    pub records: Vec<DssRecord>,
    /// Series of the block that have no known native record, one line each.
    pub unsupported: Vec<String>,
}

/// A structure column, its B-part suffix and its C part.
type Column = (&'static str, &'static str, &'static str);

const STRUCTURE_COLUMNS: [Column; 6] = [
    ("Total Flow", "", "FLOW-TOTAL"),
    ("Weir Flow", "", "FLOW-WEIR"),
    ("Stage HW", "", "STAGE-HW"),
    ("Stage TW", "", "STAGE-TW"),
    ("Total Gate Flow", " GATE TOTAL", "FLOW-GATE"),
    ("Total Culvert Flow", " CULVERT TOTAL", "FLOW-CULVERT"),
];
/// `Gate Area` and `Gate Submergence` have no native record.
const GATE_COLUMNS: [Column; 4] = [
    ("Gate Flow", "", "FLOW-GATE"),
    ("Gate Opening", "", "Gate Opening"),
    ("Stage HW", "", "Stage HW"),
    ("Stage TW", "", "Stage TW"),
];
const CULVERT_COLUMNS: [Column; 1] = [("Culvert Flow", "", "FLOW-CULVERT")];
const BREACH_COLUMNS: [Column; 10] = [
    ("Stage HW", "", "Breach Stage HW"),
    ("Stage TW", "", "Breach Stage TW"),
    ("Bottom-Width", "", "Breach Bottom-Width"),
    ("Bottom-Elevation", "", "Breach Bottom-Elevation"),
    ("Left Side Slope", "", "Breach Left Side Slope"),
    ("Right Side Slope", "", "Breach Right Side Slope"),
    ("Breach Flow", "", "Breach Flow"),
    ("Breach Velocity", "", "Breach Velocity"),
    ("Breach Flow Area", "", "Breach Breach Flow Area"),
    ("Top-Elevation", "", "Breach Top-Elevation"),
];

/// The values of a string attribute, padding removed.
fn texts(attrs: &[Attr], name: &str) -> Vec<String> {
    attrs
        .iter()
        .find(|attr| attr.name == name)
        .and_then(|attr| match (&attr.dtype, &attr.values) {
            // A space-padded text is an encoded type.
            (kind @ (H5Type::Str { .. } | H5Type::Encoded { .. }), Values::Bytes(bytes)) => Some(
                bytes
                    .chunks(kind.size().max(1) as usize)
                    .map(trim_fixed)
                    .collect(),
            ),
            _ => None,
        })
        .unwrap_or_default()
}

fn text(attrs: &[Attr], name: &str) -> String {
    texts(attrs, name).into_iter().next().unwrap_or_default()
}

/// The int32 values of an attribute; `None` when it is absent.
fn ints(attrs: &[Attr], name: &str) -> Option<Vec<i32>> {
    let attr = attrs.iter().find(|attr| attr.name == name)?;
    match &attr.values {
        Values::Bytes(bytes) => Some(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| i32::from_le_bytes(b))
                .collect(),
        ),
        _ => None,
    }
}

/// A `rows x width` float32 dataset.
struct Table<'a> {
    path: &'a str,
    attrs: &'a [Attr],
    width: usize,
    cells: &'a [[u8; 4]],
}

impl<'a> Table<'a> {
    fn new(dataset: &'a Dataset, rows: usize) -> Result<Self, String> {
        let shape = dataset.shape.as_deref().unwrap_or_default();
        let cells = dataset.data.as_chunks::<4>().0;
        match *shape {
            [n, width]
                if n as usize == rows
                    && dataset.dtype == H5Type::Float { size: 4 }
                    && cells.len() == rows * width as usize =>
            {
                Ok(Self {
                    path: &dataset.name,
                    attrs: &dataset.attrs,
                    width: width as usize,
                    cells,
                })
            }
            _ => Err(format!(
                "{}: not {rows} rows of float32 values ({shape:?})",
                dataset.name
            )),
        }
    }

    fn row(&self, row: usize) -> impl Iterator<Item = f32> + 'a {
        self.cells[row * self.width..(row + 1) * self.width]
            .iter()
            .map(|&b| f32::from_le_bytes(b))
    }

    /// Column `column` as DSS values.
    fn column(&self, column: usize) -> Result<Vec<f32>, String> {
        if column >= self.width {
            return Err(format!("{}: no column {column}", self.path));
        }
        let values = self.cells.iter().skip(column).step_by(self.width);
        Ok(values.map(|&b| stored(f32::from_le_bytes(b))).collect())
    }
}

fn stored(value: f32) -> f32 {
    if value.is_nan() { DSS_MISSING } else { value }
}

/// The datasets of the `DSS Hydrograph Output` block by path below its time series group.
struct Block<'a> {
    datasets: BTreeMap<&'a str, &'a Dataset>,
    /// The paths in the order the solve added them.
    paths: Vec<&'a str>,
    rows: usize,
}

impl<'a> Block<'a> {
    fn table(&self, path: &str) -> Result<Table<'a>, String> {
        let dataset = self
            .datasets
            .get(path)
            .ok_or_else(|| format!("no {path} in {DSS_HYDROGRAPH}"))?;
        Table::new(dataset, self.rows)
    }
}

/// The position, in the face list of a 2D area's boundary line, of the face with the lowest
/// minimum elevation; the first of equals.
pub type LowestFace<'a> = dyn Fn(&str, &[i32]) -> Result<usize, String> + 'a;

/// The records of `tree`, whose hydrograph rows are `interval` seconds apart.
/// `Ok(None)` when the tree has no `DSS Hydrograph Output` rows.
pub fn extract(
    tree: &ResultsTree,
    interval: i64,
    lowest_face: &LowestFace<'_>,
) -> Result<Option<DssRecords>, String> {
    let output = format!("{UNSTEADY}/Output/Output Blocks");
    let root = format!("{output}/{DSS_HYDROGRAPH}/Unsteady Time Series/");
    let datasets: Vec<(&str, &Dataset)> = tree
        .datasets
        .iter()
        .filter_map(|dataset| Some((dataset.name.strip_prefix(&root)?, dataset)))
        .collect();
    let paths = datasets.iter().map(|&(path, _)| path).collect();
    let datasets: BTreeMap<&str, &Dataset> = datasets.into_iter().collect();
    let Some(stamps) = datasets.get("Time Date Stamp") else {
        return Ok(None);
    };
    let width = stamps.dtype.size() as usize;
    let times = stamps
        .data
        .chunks_exact(width)
        .map(|stamp| time::parse_datetime(&trim_fixed(stamp)))
        .collect::<Result<Vec<_>, _>>()?;
    let Some(&start) = times.first() else {
        return Ok(None);
    };
    if let Some((row, _)) = (0..).zip(&times).find(|&(i, &t)| t != start + i * interval) {
        return Err(format!(
            "{DSS_HYDROGRAPH} row {row} is off the {interval} s output interval"
        ));
    }
    let block = Block {
        datasets,
        paths,
        rows: times.len(),
    };
    let mut out = DssRecords {
        start,
        rows: times.len(),
        ..DssRecords::default()
    };
    boundary_lines(&block, lowest_face, &mut out)?;
    storage_areas(&block, &mut out)?;
    connections(&block, &same_mesh_names(tree, &output), &mut out)?;
    reference_locations(&block, &mut out)?;
    let mut others = BTreeSet::new();
    for path in &block.paths {
        match path.split('/').collect::<Vec<_>>()[..] {
            ["2D Bridges", name, ..] => others.insert(format!("2D bridge {name:?}")),
            [
                group @ ("Cross Sections" | "Lateral Structures" | "Inline Structures"
                | "Pumping Stations" | "Pipe Networks"),
                ..,
            ] => others.insert(format!("the series of `{group}`")),
            _ => false,
        };
    }
    out.unsupported.extend(others);
    let mut seen = BTreeSet::new();
    for record in &out.records {
        // DSS pathnames do not distinguish case.
        let key = format!("/{}/{}/{}/", record.kind, record.location, record.parameter);
        if !seen.insert(key.to_ascii_uppercase()) {
            return Err(format!("two series have the DSS pathname {key}"));
        }
    }
    Ok(Some(out))
}

/// The stage HEC-RAS 7.0.2 stores for a boundary line. It is not the `Stage` column of the
/// results HDF.
///
/// - A flow-hydrograph line (`weights`): the flow-weighted mean of the stages of its cells, or
///   the lowest of them when the line carries no flow.
/// - Every other line: the stage at the face with the lowest minimum elevation.
fn line_stage(stages: &[f32], weights: Option<&[f32]>, lowest: usize) -> f32 {
    let Some(flows) = weights else {
        return stages[lowest];
    };
    let (mut sum, mut total) = (0.0, 0.0);
    for (&stage, &flow) in stages.iter().zip(flows) {
        let weight = f64::from(flow).abs();
        sum += weight * f64::from(stage);
        total += weight;
    }
    if total > 0.0 {
        (sum / total) as f32
    } else {
        stages.iter().copied().fold(f32::INFINITY, f32::min)
    }
}

fn boundary_lines(
    block: &Block<'_>,
    lowest_face: &LowestFace<'_>,
    out: &mut DssRecords,
) -> Result<(), String> {
    for path in &block.paths {
        let dataset = block.datasets[path];
        let Some((area, name)) = path
            .strip_prefix("2D Flow Areas/")
            .and_then(|rest| rest.split_once("/Boundary Conditions/"))
        else {
            continue;
        };
        // The per-face series of a line have no `Columns`.
        if texts(&dataset.attrs, "Columns") != ["Stage", "Flow"] {
            continue;
        }
        let faces_path = format!("{path} - Flow per Face");
        if !block.datasets.contains_key(faces_path.as_str()) {
            out.unsupported.push(format!(
                "internal 2D boundary line {name:?}: the native form of its records is not known"
            ));
            continue;
        }
        let total = block.table(path)?;
        let stages = block.table(&format!("{path} - Stage per Face"))?;
        let flows = block.table(&faces_path)?;
        if stages.width != flows.width || stages.width == 0 {
            return Err(format!("{path}: stages and flows of different faces"));
        }
        // Only a flow-hydrograph line names the cells its flow enters.
        let by_flow = flows.attrs.iter().any(|attr| attr.name == "Cells");
        let lowest = if by_flow {
            0
        } else {
            let faces = ints(flows.attrs, "Faces").unwrap_or_default();
            let lowest = lowest_face(area, &faces)?;
            if faces.len() != stages.width || lowest >= stages.width {
                return Err(format!("{path}: inconsistent face list"));
            }
            lowest
        };
        let stage = (0..block.rows)
            .map(|row| {
                let stages: Vec<f32> = stages.row(row).collect();
                let flows: Vec<f32> = flows.row(row).collect();
                stored(line_stage(&stages, by_flow.then_some(&flows[..]), lowest))
            })
            .collect();
        for (parameter, values) in [("FLOW", total.column(1)?), ("STAGE", stage)] {
            out.records.push(DssRecord {
                kind: A_BOUNDARY_LINE,
                location: area_location(area, name),
                parameter: parameter.to_owned(),
                units: text(
                    total.attrs,
                    if parameter == "FLOW" { "Flow" } else { "Stage" },
                ),
                values,
            });
        }
    }
    Ok(())
}

fn storage_areas(block: &Block<'_>, out: &mut DssRecords) -> Result<(), String> {
    const STAGES: &str = "Storage Areas/Water Surface";
    if !block.datasets.contains_key(STAGES) {
        return Ok(());
    }
    let stages = block.table(STAGES)?;
    let flows = block.table("Storage Areas/Flow")?;
    let mut pools = Vec::new();
    for path in &block.paths {
        if let Some(name) = path
            .strip_prefix("Storage Areas/")
            .and_then(|rest| rest.strip_suffix("/Storage Area Variables"))
        {
            pools.push((name, block.table(path)?));
        }
    }
    if pools.len() != stages.width || flows.width != stages.width {
        return Err(format!("{STAGES}: {} storage areas", pools.len()));
    }
    // The columns carry no names; the pools were added in column order.
    for (column, (name, own)) in pools.into_iter().enumerate() {
        let inflow = flows.column(column)?;
        if own.column(1)? != inflow {
            return Err(format!("{STAGES}: column {column} is not {name:?}"));
        }
        for (parameter, values, units) in [
            ("STAGE", stages.column(column)?, text(stages.attrs, "Stage")),
            ("NET INFLOW", inflow, text(flows.attrs, "Flow")),
        ] {
            out.records.push(DssRecord {
                kind: A_STORAGE_AREA,
                location: name.to_owned(),
                parameter: parameter.to_owned(),
                units,
                values,
            });
        }
    }
    Ok(())
}

/// The connection name of every same-mesh group, which the block calls `<area> <name>`. The
/// base block links that group to `2D Flow Areas/<area>/2D Hyd Conn/<name>`.
fn same_mesh_names<'a>(tree: &'a ResultsTree, output: &str) -> BTreeMap<&'a str, &'a str> {
    let base = format!("{output}/Base Output/Unsteady Time Series/");
    let name = |alias: &'a str, target: &'a str| {
        let alias = alias
            .strip_prefix(&base)?
            .strip_prefix("SA 2D Area Conn/")?;
        let target = target.strip_prefix(&base)?.strip_prefix("2D Flow Areas/")?;
        Some((alias, target.split_once("/2D Hyd Conn/")?.1))
    };
    // A file read back can name either path as the link.
    tree.hard_links
        .iter()
        .filter_map(|(a, b)| name(a, b).or_else(|| name(b, a)))
        .collect()
}

fn connections(
    block: &Block<'_>,
    same_mesh: &BTreeMap<&str, &str>,
    out: &mut DssRecords,
) -> Result<(), String> {
    for path in &block.paths {
        let Some((group, member)) = path
            .strip_prefix("SA 2D Area Conn/")
            .and_then(|rest| rest.split_once('/'))
        else {
            continue;
        };
        let name = same_mesh.get(group).copied().unwrap_or(group);
        let (location, columns) = match member.split_once('/') {
            None if member == "Structure Variables" => (name.to_owned(), &STRUCTURE_COLUMNS[..]),
            None if member == "Breaching Variables" => (name.to_owned(), &BREACH_COLUMNS[..]),
            Some(("Gate Groups", gate)) => (format!("{name} {gate}"), &GATE_COLUMNS[..]),
            Some(("Culvert Groups", culvert)) => {
                (format!("{name} {culvert}"), &CULVERT_COLUMNS[..])
            }
            _ => continue,
        };
        let table = block.table(path)?;
        let labels = texts(table.attrs, "Variable_Unit");
        for &(label, suffix, parameter) in columns {
            let Some(column) = labels.iter().step_by(2).position(|l| l == label) else {
                continue;
            };
            let mut units = labels.get(2 * column + 1).cloned().unwrap_or_default();
            units.truncate(UNIT_BYTES);
            out.records.push(DssRecord {
                kind: A_CONNECTION,
                location: format!("{location}{suffix}"),
                parameter: parameter.to_owned(),
                units,
                values: table.column(column)?,
            });
        }
    }
    Ok(())
}

fn reference_locations(block: &Block<'_>, out: &mut DssRecords) -> Result<(), String> {
    for (group, kind, variables) in [
        (
            "Reference Lines",
            A_REFERENCE_LINE,
            &[
                ("Flow", "FLOW"),
                ("Water Surface", "STAGE"),
                ("Velocity", "VEL"),
            ][..],
        ),
        // HEC-RAS 7.0.2 stores neither the velocity nor the direction of a point.
        (
            "Reference Points",
            A_REFERENCE_POINT,
            &[("Water Surface", "STAGE")][..],
        ),
    ] {
        let Some(names) = block.datasets.get(format!("{group}/Name").as_str()) else {
            continue;
        };
        let names: Vec<String> = names
            .data
            .chunks_exact(names.dtype.size() as usize)
            .map(trim_fixed)
            .collect();
        for &(variable, parameter) in variables {
            let table = block.table(&format!("{group}/{variable}"))?;
            if table.width != names.len() {
                return Err(format!("{}: {} names", table.path, names.len()));
            }
            for (column, name) in names.iter().enumerate() {
                let (name, area) = name
                    .rsplit_once('|')
                    .ok_or_else(|| format!("{group}: {name:?} names no 2D area"))?;
                out.records.push(DssRecord {
                    kind,
                    location: area_location(area, name),
                    parameter: parameter.to_owned(),
                    units: text(table.attrs, "Units"),
                    values: table.column(column)?,
                });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::twod::{BoundarySamples, BoundarySeries, add_boundary_lines};
    use crate::variable_unit;
    use fast_unsteady_h5::build::{
        attr_i32_array, attr_str, f32_dataset, space_string_dataset, string_dataset,
    };

    const INTERVAL: i64 = 300;

    fn path(name: &str) -> String {
        format!("{UNSTEADY}/Output/Output Blocks/{DSS_HYDROGRAPH}/Unsteady Time Series/{name}")
    }

    /// A block with the time axis of `rows` rows.
    fn tree(rows: usize) -> ResultsTree {
        let mut tree = ResultsTree::default();
        let start = time::parse_datetime("31DEC1999 24:00:00").unwrap();
        let stamps: Vec<_> = (0..rows as i64)
            .map(|row| time::stamp(start + row * INTERVAL))
            .collect();
        tree.datasets
            .push(string_dataset(&path("Time Date Stamp"), 19, &stamps, true));
        tree
    }

    fn table(tree: &mut ResultsTree, name: &str, width: usize, values: &[f32], attrs: Vec<Attr>) {
        let shape = [(values.len() / width) as u64, width as u64];
        tree.datasets
            .push(f32_dataset(&path(name), &shape, values, attrs));
    }

    fn records(tree: &ResultsTree) -> DssRecords {
        let lowest = |_: &str, faces: &[i32]| Ok(faces.iter().position(|&f| f == 7).unwrap());
        extract(tree, INTERVAL, &lowest).unwrap().unwrap()
    }

    fn values<'a>(records: &'a DssRecords, path: &str) -> &'a [f32] {
        let found = records
            .records
            .iter()
            .find(|r| format!("/{}/{}/{}/{}", r.kind, r.location, r.parameter, r.units) == path);
        &found
            .unwrap_or_else(|| panic!("no {path} in {records:#?}"))
            .values
    }

    fn line(name: &str, cells: Option<Vec<i32>>, per_cell: bool) -> BoundarySeries {
        let samples = || BoundarySamples {
            total: vec![[1.0, 10.0], [2.0, 40.0]],
            stages: vec![1.0, 2.0, 3.0, 5.0],
            flows: vec![0.0, 0.0, -10.0, 30.0],
        };
        BoundarySeries {
            name: name.into(),
            face_ids: vec![9, 7],
            stage_ids: vec![9, 7],
            flow_cell_ids: cells,
            per_cell,
            base: samples(),
            hydrograph: samples(),
            adaptive: BoundarySamples::default(),
        }
    }

    #[test]
    fn a_flow_line_has_the_weighted_stage_and_another_line_that_of_its_lowest_face() {
        let mut tree = tree(2);
        let lines = [
            line("Up - 1", Some(vec![1, 2]), false),
            line("Down", None, false),
        ];
        add_boundary_lines(&mut tree, "Area", &lines).unwrap();
        let found = records(&tree);
        assert_eq!((found.records.len(), found.rows), (4, 2));
        assert_eq!(found.start, 10_957 * 86_400);
        assert_eq!(
            values(&found, "/BCLINE/Area: Up - 1/FLOW/cfs"),
            [10.0, 40.0]
        );
        // No flow: the lowest stage. Then (10 * 3 + 30 * 5) / 40, by magnitude.
        assert_eq!(values(&found, "/BCLINE/Area: Up - 1/STAGE/ft"), [1.0, 4.5]);
        assert_eq!(values(&found, "/BCLINE/Area: Down/FLOW/cfs"), [10.0, 40.0]);
        assert_eq!(values(&found, "/BCLINE/Area: Down/STAGE/ft"), [2.0, 5.0]);
        assert!(found.unsupported.is_empty());
    }

    #[test]
    fn an_internal_line_is_reported_and_not_written() {
        let mut tree = tree(2);
        let internal = line("Inside", Some(vec![1, 2]), true);
        add_boundary_lines(&mut tree, "Area", &[internal]).unwrap();
        let found = records(&tree);
        assert!(found.records.is_empty());
        assert_eq!(found.unsupported.len(), 1, "{found:?}");
        assert!(found.unsupported[0].contains("Inside"));
    }

    #[test]
    fn storage_areas_keep_their_columns_whatever_their_names() {
        let mut tree = tree(2);
        let ft = || vec![attr_str("Stage", "ft")];
        let cfs = || vec![attr_str("Flow", "cfs")];
        table(
            &mut tree,
            "Storage Areas/Water Surface",
            2,
            &[1.0, 2.0, 3.0, 4.0],
            ft(),
        );
        table(
            &mut tree,
            "Storage Areas/Flow",
            2,
            &[5.0, 6.0, 7.0, 8.0],
            cfs(),
        );
        // The stage of the variables is one iteration older than the accepted one.
        for (name, own) in [("Z", [1.1, 5.0, 3.1, 7.0]), ("A", [2.1, 6.0, 4.1, 8.0])] {
            let variables = format!("Storage Areas/{name}/Storage Area Variables");
            table(&mut tree, &variables, 2, &own, Vec::new());
        }
        let found = records(&tree);
        assert_eq!(found.records.len(), 4);
        assert_eq!(values(&found, "/STORAGE AREA/Z/STAGE/ft"), [1.0, 3.0]);
        assert_eq!(values(&found, "/STORAGE AREA/Z/NET INFLOW/cfs"), [5.0, 7.0]);
        assert_eq!(values(&found, "/STORAGE AREA/A/STAGE/ft"), [2.0, 4.0]);
        assert_eq!(values(&found, "/STORAGE AREA/A/NET INFLOW/cfs"), [6.0, 8.0]);
    }

    #[test]
    fn a_connection_has_its_structure_gate_and_breach_records() {
        let mut tree = tree(1);
        let base = format!("{UNSTEADY}/Output/Output Blocks/Base Output/Unsteady Time Series");
        tree.hard_links.push((
            format!("{base}/SA 2D Area Conn/Area Dam"),
            format!("{base}/2D Flow Areas/Area/2D Hyd Conn/Dam"),
        ));
        let units = |rows: &[(&str, &str)]| vec![variable_unit(rows)];
        table(
            &mut tree,
            "SA 2D Area Conn/Area Dam/Structure Variables",
            3,
            &[1.0, 2.0, 3.0],
            units(&[
                ("Total Flow", "cfs"),
                ("Stage HW", "ft"),
                ("Total Gate Flow", "cfs"),
            ]),
        );
        table(
            &mut tree,
            "SA 2D Area Conn/Area Dam/Gate Groups/Gate #1",
            3,
            &[4.0, 5.0, 6.0],
            units(&[
                ("Gate Flow", "cfs"),
                ("Gate Opening", "ft"),
                ("Gate Area", "ft^2"),
            ]),
        );
        table(
            &mut tree,
            "SA 2D Area Conn/Area Dam/Breaching Variables",
            3,
            &[7.0, f32::NAN, f32::NAN],
            units(&[
                ("Stage HW", "ft"),
                ("Left Side Slope", "feet/feet"),
                ("Breach Flow Area", "ft^2"),
            ]),
        );
        let found = records(&tree);
        assert_eq!(found.records.len(), 8, "{found:#?}");
        for (path, value) in [
            ("/SA CONNECTION/Dam/FLOW-TOTAL/cfs", 1.0),
            ("/SA CONNECTION/Dam/STAGE-HW/ft", 2.0),
            ("/SA CONNECTION/Dam GATE TOTAL/FLOW-GATE/cfs", 3.0),
            ("/SA CONNECTION/Dam Gate #1/FLOW-GATE/cfs", 4.0),
            ("/SA CONNECTION/Dam Gate #1/Gate Opening/ft", 5.0),
            ("/SA CONNECTION/Dam/Breach Stage HW/ft", 7.0),
            (
                "/SA CONNECTION/Dam/Breach Left Side Slope/feet/fee",
                DSS_MISSING,
            ),
            (
                "/SA CONNECTION/Dam/Breach Breach Flow Area/ft^2",
                DSS_MISSING,
            ),
        ] {
            assert_eq!(values(&found, path), [value], "{path}");
        }
    }

    #[test]
    fn reference_lines_have_three_records_and_points_one() {
        let mut tree = tree(1);
        for (group, variables) in [
            (
                "Reference Lines",
                &["Flow", "Water Surface", "Velocity", "Area"][..],
            ),
            ("Reference Points", &["Water Surface", "Velocity"][..]),
        ] {
            let names = ["one|Area".to_owned(), "two | b|Area".to_owned()];
            let name = path(&format!("{group}/Name"));
            tree.datasets
                .push(space_string_dataset(&name, 14, &names, true));
            for (at, variable) in variables.iter().enumerate() {
                let values = [at as f32, 10.0 + at as f32];
                let units = vec![
                    attr_i32_array("2D Areas", &[0, 0]),
                    attr_str("Units", "unit"),
                ];
                table(&mut tree, &format!("{group}/{variable}"), 2, &values, units);
            }
        }
        let found = records(&tree);
        assert_eq!(found.records.len(), 8, "{found:#?}");
        assert_eq!(
            values(&found, "/REFERENCE LINES/Area: one/FLOW/unit"),
            [0.0]
        );
        assert_eq!(
            values(&found, "/REFERENCE LINES/Area: two | b/STAGE/unit"),
            [11.0]
        );
        assert_eq!(values(&found, "/REFERENCE LINES/Area: one/VEL/unit"), [2.0]);
        assert_eq!(
            values(&found, "/REFERENCE POINTS/Area: two | b/STAGE/unit"),
            [10.0]
        );
    }

    #[test]
    fn series_without_a_known_record_are_named_once() {
        let mut tree = tree(1);
        for name in [
            "Cross Sections/Flow",
            "Cross Sections/Water Surface",
            "2D Bridges/Area Bridge/Face Flow",
        ] {
            table(&mut tree, name, 1, &[0.0], Vec::new());
        }
        let found = records(&tree);
        assert!(found.records.is_empty());
        assert_eq!(
            found.unsupported,
            [
                "2D bridge \"Area Bridge\"",
                "the series of `Cross Sections`"
            ]
        );
    }

    #[test]
    fn rows_off_the_interval_and_colliding_names_are_errors() {
        let lowest = |_: &str, _: &[i32]| Ok(0);
        let error = extract(&tree(3), 60, &lowest).unwrap_err();
        assert!(error.contains("row 1 is off"), "{error}");
        assert_eq!(
            extract(&ResultsTree::default(), INTERVAL, &lowest),
            Ok(None)
        );

        let mut tree = tree(2);
        let lines = [line("Down", None, false), line("DOWN", None, false)];
        add_boundary_lines(&mut tree, "Area", &lines).unwrap();
        let error = extract(&tree, INTERVAL, &lowest).unwrap_err();
        assert!(error.contains("two series"), "{error}");
    }
}
