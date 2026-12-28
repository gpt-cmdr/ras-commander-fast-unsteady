//! 2D reference series. Columns use the same geometry identities in every output block.

use super::{DSS_ADAPTIVE_HYDROGRAPH, DSS_HYDROGRAPH};
use crate::{BASE_TS, ResultsTree, UNSTEADY};
use fast_unsteady_bundle::omitted_outputs::{REFERENCE_LINES_OUTPUT, REFERENCE_POINTS_OUTPUT};
use fast_unsteady_h5::Attr;
use fast_unsteady_h5::build::{
    attr_i32, attr_i32_array, attr_str, f32_dataset, space_string_dataset,
};
use std::collections::BTreeSet;

/// The columns of a reference line sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineColumn {
    Flow,
    WaterSurface,
    Velocity,
    WaterSurfaceMax,
    WaterSurfaceMin,
    Area,
    DepthHydraulic,
    DepthMax,
    DepthUnit,
    FrictionSlope,
    FaceUnit,
    TopWidth,
    VelocityMax,
    VelocityUnit,
    VolumeCumulative,
}

pub const LINE_COLUMNS: usize = LINE_VARIABLES.len();

/// The column, dataset name, `Method` and `Units` of a line variable.
type LineVariable = (
    LineColumn,
    &'static str,
    Option<&'static str>,
    Option<&'static str>,
);

/// The datasets HEC-RAS 7.0.2 writes for the lines. The stage extremes carry no attribute in the
/// global group.
const LINE_VARIABLES: [LineVariable; 15] = [
    (LineColumn::Flow, "Flow", None, Some("cfs")),
    (LineColumn::WaterSurface, "Water Surface", None, Some("ft")),
    (
        LineColumn::Velocity,
        "Velocity",
        Some("Average Velocity"),
        Some("ft/s"),
    ),
    (LineColumn::WaterSurfaceMax, "Water Surface Max", None, None),
    (LineColumn::WaterSurfaceMin, "Water Surface Min", None, None),
    (LineColumn::Area, "Area", Some("Area"), Some("ft^2")),
    (
        LineColumn::DepthHydraulic,
        "Depth Hydraulic",
        Some("Hydraulic Depth"),
        Some("ft"),
    ),
    (LineColumn::DepthMax, "Depth Max", None, Some("ft")),
    (
        LineColumn::DepthUnit,
        "Depth Unit",
        Some("Unit Depth"),
        Some("ft"),
    ),
    (
        LineColumn::FrictionSlope,
        "Friction Slope",
        Some("Slope Instantaneous"),
        Some("ft/ft"),
    ),
    (
        LineColumn::FaceUnit,
        "RFace Unit",
        Some("Unit Face"),
        Some("None"),
    ),
    (
        LineColumn::TopWidth,
        "Top Width",
        Some("Top Width"),
        Some("ft"),
    ),
    (
        LineColumn::VelocityMax,
        "Velocity Max",
        Some("Max Velocity"),
        Some("ft/s"),
    ),
    (
        LineColumn::VelocityUnit,
        "Velocity Unit",
        Some("Unit Velocity"),
        Some("ft/s"),
    ),
    (
        LineColumn::VolumeCumulative,
        "Volume Cumulative",
        None,
        Some("acre-ft"),
    ),
];

/// How many of [`LINE_VARIABLES`], from the first, the group of each 2D area repeats.
const AREA_LINE_VARIABLES: usize = 5;

pub struct ReferenceLineSeries<'a> {
    pub name: &'a str,
    pub area: &'a str,
    pub area_index: i32,
    pub faces: Vec<i32>,
    /// The [`LineColumn`] values by output row.
    pub samples: &'a [[f32; LINE_COLUMNS]],
}

pub struct ReferencePointSeries<'a> {
    pub name: &'a str,
    pub area: &'a str,
    pub area_index: i32,
    pub cell: i32,
    /// Water surface, speed and direction by output row.
    pub samples: &'a [[f32; 3]],
}

pub fn wrote_reference_output(tree: &ResultsTree, output: &str) -> bool {
    let group = match output {
        REFERENCE_LINES_OUTPUT => "Reference Lines",
        REFERENCE_POINTS_OUTPUT => "Reference Points",
        _ => return false,
    };
    // Only clear an omission when the series cover every live hydrograph clock.
    let has = |name: &str| tree.datasets.iter().any(|dataset| dataset.name == name);
    let complete = |block: &str| {
        let root = format!("{block}/{group}");
        has(&format!("{root}/Name"))
            && has(&format!("{root}/Water Surface"))
            && (output != REFERENCE_LINES_OUTPUT
                || LINE_VARIABLES
                    .iter()
                    .all(|(_, name, ..)| has(&format!("{root}/{name}"))))
    };
    complete(BASE_TS)
        && [DSS_HYDROGRAPH, DSS_ADAPTIVE_HYDROGRAPH]
            .iter()
            .all(|name| {
                let block = format!("{UNSTEADY}/Output/Output Blocks/{name}/Unsteady Time Series");
                !has(&format!("{block}/Time")) || complete(&block)
            })
}

/// Write one global or per-area line group under a time series block.
pub fn add_reference_lines(
    tree: &mut ResultsTree,
    block: &str,
    area: Option<&str>,
    rows: usize,
    lines: &[ReferenceLineSeries<'_>],
) -> Result<(), String> {
    let lines: Vec<_> = lines
        .iter()
        .filter(|line| area.is_none_or(|area| area == line.area))
        .collect();
    if lines.is_empty() {
        return Ok(());
    }
    let root = location_group(block, area, "Reference Lines");
    if lines.iter().any(|line| {
        line.area_index < 0 || line.faces.is_empty() || line.faces.iter().any(|&id| id < 0)
    }) {
        return Err(format!(
            "{root}: missing or invalid reference face assignment"
        ));
    }
    let names: Vec<_> = lines
        .iter()
        .map(|line| column_name(line.name, line.area, area.is_none()))
        .collect();
    let mut name_attrs = Vec::new();
    let areas: Vec<_> = lines.iter().map(|line| line.area_index).collect();
    if area.is_none() {
        for line in &lines {
            name_attrs.push(attr_i32_array(&format!("{}|Faces", line.name), &line.faces));
        }
    }
    let count = area.map_or(LINE_COLUMNS, |_| AREA_LINE_VARIABLES);
    let variables = LINE_VARIABLES[..count]
        .iter()
        .map(|&(column, name, method, units)| {
            let mut attrs = Vec::new();
            if area.is_none() && column == LineColumn::Flow {
                attrs.push(attr_i32_array("2D Areas", &areas));
            }
            if let Some(method) = method {
                attrs.push(attr_str("Method", method));
            }
            if let Some(units) = units.or(area.map(|_| "ft")) {
                attrs.push(attr_str("Units", units));
            }
            (name, column as usize, attrs)
        })
        .collect();
    write(
        tree,
        &root,
        rows,
        &names,
        name_attrs,
        lines.iter().map(|line| line.samples).collect(),
        variables,
    )
}

/// Write one global or per-area point group under a time series block.
pub fn add_reference_points(
    tree: &mut ResultsTree,
    block: &str,
    area: Option<&str>,
    rows: usize,
    points: &[ReferencePointSeries<'_>],
) -> Result<(), String> {
    let points: Vec<_> = points
        .iter()
        .filter(|point| area.is_none_or(|area| area == point.area))
        .collect();
    if points.is_empty() {
        return Ok(());
    }
    let root = location_group(block, area, "Reference Points");
    let names: Vec<_> = points
        .iter()
        .map(|point| column_name(point.name, point.area, area.is_none()))
        .collect();
    let cells: Vec<_> = points.iter().map(|point| point.cell).collect();
    let areas: Vec<_> = points.iter().map(|point| point.area_index).collect();
    let mut name_attrs = Vec::new();
    if area.is_none() {
        // Points of two areas may share a name; an attribute can be written once.
        let mut named = BTreeSet::new();
        for point in points.iter().filter(|point| named.insert(point.name)) {
            name_attrs.push(attr_i32(&format!("{}|Cell", point.name), point.cell));
        }
    }
    let variables = if area.is_none() {
        &[
            ("Water Surface", "ft"),
            ("Velocity", "ft/s"),
            ("Direction", "deg"),
        ][..]
    } else {
        &[("Water Surface", "ft")][..]
    };
    write(
        tree,
        &root,
        rows,
        &names,
        name_attrs,
        points.iter().map(|point| point.samples).collect(),
        variables
            .iter()
            .enumerate()
            .map(|(column, &(name, units))| {
                let mut attrs = vec![attr_i32_array("Cells", &cells)];
                if area.is_none() {
                    attrs.push(attr_i32_array("2D Areas", &areas));
                }
                attrs.push(attr_str("Units", units));
                (name, column, attrs)
            })
            .collect(),
    )
}

fn location_group(block: &str, area: Option<&str>, group: &str) -> String {
    match area {
        Some(area) => format!("{block}/2D Flow Areas/{area}/{group}"),
        None => format!("{block}/{group}"),
    }
}

fn column_name(name: &str, area: &str, global: bool) -> String {
    if global {
        format!("{name}|{area}")
    } else {
        name.to_owned()
    }
}

fn write<const N: usize>(
    tree: &mut ResultsTree,
    root: &str,
    rows: usize,
    names: &[String],
    name_attrs: Vec<Attr>,
    columns: Vec<&[[f32; N]]>,
    variables: Vec<(&str, usize, Vec<Attr>)>,
) -> Result<(), String> {
    if columns.iter().any(|column| column.len() != rows)
        || names.iter().collect::<BTreeSet<_>>().len() != names.len()
    {
        return Err(format!(
            "{root}: inconsistent reference identities or time rows"
        ));
    }
    let width: u32 = names
        .iter()
        .map(String::len)
        .max()
        .unwrap_or(1)
        .max(1)
        .try_into()
        .map_err(|_| format!("{root}: reference name is too long"))?;
    let mut name_axis = space_string_dataset(&format!("{root}/Name"), width, names, true);
    name_axis.attrs.extend(name_attrs);
    tree.datasets.push(name_axis);
    for (name, index, attrs) in variables {
        let values = (0..rows)
            .flat_map(|row| columns.iter().map(move |column| column[row][index]))
            .collect::<Vec<_>>();
        tree.datasets.push(f32_dataset(
            &format!("{root}/{name}"),
            &[rows as u64, names.len() as u64],
            &values,
            attrs,
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sample with this flow and water surface.
    const fn row(flow: f32, stage: f32) -> [f32; LINE_COLUMNS] {
        let mut row = [0.0; LINE_COLUMNS];
        row[LineColumn::Flow as usize] = flow;
        row[LineColumn::WaterSurface as usize] = stage;
        row
    }

    fn dataset<'a>(tree: &'a ResultsTree, name: &str) -> &'a fast_unsteady_h5::Dataset {
        tree.datasets
            .iter()
            .find(|dataset| dataset.name == name)
            .unwrap_or_else(|| panic!("no {name}"))
    }

    #[test]
    fn adaptive_line_rows_keep_global_order_and_filter_area_columns() {
        let mut tree = ResultsTree::default();
        let block = format!(
            "{UNSTEADY}/Output/Output Blocks/{DSS_ADAPTIVE_HYDROGRAPH}/Unsteady Time Series"
        );
        let lines = [
            ReferenceLineSeries {
                name: "B",
                area: "East",
                area_index: 1,
                faces: vec![9, 2],
                samples: &[row(1., 20.), row(2., 21.)],
            },
            ReferenceLineSeries {
                name: "A",
                area: "West",
                area_index: 0,
                faces: vec![7],
                samples: &[row(-3., 30.), row(-4., 31.)],
            },
        ];
        assert!(add_reference_lines(&mut tree, &block, None, 3, &lines).is_err());
        assert!(tree.datasets.is_empty());
        add_reference_lines(&mut tree, BASE_TS, None, 2, &lines).unwrap();
        tree.datasets.push(f32_dataset(
            &format!("{block}/Time"),
            &[2],
            &[0., 1.],
            vec![],
        ));
        assert!(!wrote_reference_output(&tree, REFERENCE_LINES_OUTPUT));
        add_reference_lines(&mut tree, &block, None, 2, &lines).unwrap();
        assert!(wrote_reference_output(&tree, REFERENCE_LINES_OUTPUT));
        let bytes = |values: &[f32]| {
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        };
        let global = format!("{block}/Reference Lines");
        assert_eq!(
            dataset(&tree, &format!("{global}/Flow")).data,
            bytes(&[1., -3., 2., -4.])
        );
        assert_eq!(
            dataset(&tree, &format!("{global}/Water Surface")).data,
            bytes(&[20., 30., 21., 31.])
        );
        let before = tree.datasets.len();
        add_reference_lines(&mut tree, &block, Some("West"), 2, &lines).unwrap();
        // The name and the five series native repeats per area.
        assert_eq!(tree.datasets.len(), before + 6);
        let west = format!("{block}/2D Flow Areas/West/Reference Lines");
        assert!(dataset(&tree, &format!("{west}/Name")).attrs.is_empty());
        assert_eq!(
            dataset(&tree, &format!("{west}/Flow")).data,
            bytes(&[-3., -4.])
        );
        assert_eq!(
            dataset(&tree, &format!("{west}/Water Surface")).data,
            bytes(&[30., 31.])
        );
        // The extremes carry their units only in the area group.
        for (root, units) in [(&global, 0), (&west, 1)] {
            let extreme = dataset(&tree, &format!("{root}/Water Surface Max"));
            assert_eq!(extreme.attrs.len(), units);
        }
        // A line output that lacks one native series does not clear the omission.
        tree.datasets
            .retain(|dataset| dataset.name != format!("{global}/Top Width"));
        assert!(!wrote_reference_output(&tree, REFERENCE_LINES_OUTPUT));
    }

    #[test]
    fn reference_blocks_store_time_rows_and_feature_columns() {
        let mut tree = ResultsTree::default();
        add_reference_lines(
            &mut tree,
            BASE_TS,
            None,
            2,
            &[ReferenceLineSeries {
                name: "Line",
                area: "Area",
                area_index: 0,
                faces: vec![2, 5],
                samples: &[row(4.0, 9.0), row(-6.0, 10.0)],
            }],
        )
        .unwrap();
        add_reference_points(
            &mut tree,
            BASE_TS,
            None,
            2,
            &[ReferencePointSeries {
                name: "Point",
                area: "Area",
                area_index: 0,
                cell: 7,
                samples: &[[8.0, 0.0, 0.0], [9.0, 1.0, 90.0]],
            }],
        )
        .unwrap();
        let names = &tree.datasets[0];
        assert!(names.name.ends_with("/Reference Lines/Name"));
        assert!(names.attrs.iter().any(|attr| attr.name == "Line|Faces"));
        // Native space-padded fixed-width ASCII: exact width of "Line|Area" (9), no NUL byte.
        assert_eq!(names.dtype.size(), 9);
        assert_eq!(names.data, b"Line|Area");
        let flow = &tree.datasets[1];
        assert_eq!(flow.shape.as_deref(), Some(&[2, 1][..]));
        assert!(flow.attrs.iter().any(|attr| attr.name == "2D Areas"));
        // The layout of HEC-RAS 7.0.2: a name as wide as the longest, the cell of each point as
        // an attribute of the names, and the variable's method beside its units.
        let points = format!("{BASE_TS}/Reference Points");
        let point_names = dataset(&tree, &format!("{points}/Name"));
        assert_eq!(point_names.data, b"Point|Area");
        let cell = &point_names.attrs[0];
        assert_eq!((cell.name.as_str(), &cell.shape), ("Point|Cell", &None));
        let stage = dataset(&tree, &format!("{points}/Water Surface"));
        assert_eq!(stage.shape.as_deref(), Some(&[2, 1][..]));
        assert!(stage.attrs.iter().any(|attr| attr.name == "Cells"));
        let lines = format!("{BASE_TS}/Reference Lines/");
        let written: Vec<_> = tree
            .datasets
            .iter()
            .filter_map(|dataset| dataset.name.strip_prefix(&lines))
            .collect();
        assert_eq!(written.len(), 1 + LINE_COLUMNS);
        let width = dataset(&tree, &format!("{lines}Top Width"));
        let attrs: Vec<_> = width.attrs.iter().map(|attr| attr.name.as_str()).collect();
        assert_eq!(attrs, ["Method", "Units"]);
    }

    #[test]
    fn reference_names_are_space_padded_to_exact_max_width() {
        let mut tree = ResultsTree::default();
        add_reference_lines(
            &mut tree,
            BASE_TS,
            Some("Area"),
            1,
            &[
                ReferenceLineSeries {
                    name: "Short",
                    area: "Area",
                    area_index: 0,
                    faces: vec![1],
                    samples: &[row(1.0, 2.0)],
                },
                ReferenceLineSeries {
                    name: "LongerName",
                    area: "Area",
                    area_index: 0,
                    faces: vec![2],
                    samples: &[row(3.0, 4.0)],
                },
            ],
        )
        .unwrap();
        let names = &tree.datasets[0];
        assert_eq!(names.dtype.size(), 10);
        assert_eq!(names.data, b"Short     LongerName");
        if let fast_unsteady_h5::H5Type::Encoded { message, width } = &names.dtype {
            assert_eq!(*width, 10);
            assert_eq!(message[0], 3 | (1 << 4));
            assert_eq!(message[1], 2); // H5T_STR_SPACEPAD
        } else {
            panic!(
                "expected space-padded H5Type::Encoded, got {:?}",
                names.dtype
            );
        }
    }
}
