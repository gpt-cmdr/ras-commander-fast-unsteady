//! 2D reference series. Columns use the same geometry identities in every output block.

use crate::{BASE_TS, ResultsTree};
use fast_unsteady_bundle::omitted_outputs::{REFERENCE_LINES_OUTPUT, REFERENCE_POINTS_OUTPUT};
use fast_unsteady_h5::Attr;
use fast_unsteady_h5::build::{attr_i32_array, attr_str, f32_dataset, string_dataset};
use std::collections::BTreeSet;

pub struct ReferenceLineSeries<'a> {
    pub name: &'a str,
    pub area: &'a str,
    pub area_index: i32,
    pub faces: Vec<i32>,
    /// Flow and water surface by output row.
    pub samples: &'a [[f32; 2]],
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
    let name = format!("{BASE_TS}/{group}/Name");
    tree.datasets.iter().any(|dataset| dataset.name == name)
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
    let names: Vec<_> = lines
        .iter()
        .map(|line| column_name(line.name, line.area, area.is_none()))
        .collect();
    let mut name_attrs = Vec::new();
    let mut flow_attrs = Vec::new();
    if area.is_none() {
        flow_attrs.push(attr_i32_array(
            "2D Areas",
            &lines.iter().map(|line| line.area_index).collect::<Vec<_>>(),
        ));
        for line in &lines {
            name_attrs.push(attr_i32_array(&format!("{}|Faces", line.name), &line.faces));
        }
    }
    write(
        tree,
        &root,
        rows,
        &names,
        name_attrs,
        lines.iter().map(|line| line.samples).collect(),
        vec![
            ("Flow", "cfs", flow_attrs),
            ("Water Surface", "ft", Vec::new()),
        ],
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
        Vec::new(),
        points.iter().map(|point| point.samples).collect(),
        variables
            .iter()
            .map(|&(name, units)| {
                let mut attrs = vec![attr_i32_array("Cells", &cells)];
                if area.is_none() {
                    attrs.push(attr_i32_array("2D Areas", &areas));
                }
                (name, units, attrs)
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
    variables: Vec<(&str, &str, Vec<Attr>)>,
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
        .try_into()
        .map_err(|_| format!("{root}: reference name is too long"))?;
    let mut name_axis = string_dataset(&format!("{root}/Name"), width + 1, names, true);
    name_axis.attrs.extend(name_attrs);
    tree.datasets.push(name_axis);
    for (index, (name, units, mut attrs)) in variables.into_iter().enumerate() {
        let values = (0..rows)
            .flat_map(|row| columns.iter().map(move |column| column[row][index]))
            .collect::<Vec<_>>();
        attrs.push(attr_str("Units", units));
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
                samples: &[[4.0, 9.0], [-6.0, 10.0]],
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
        let flow = &tree.datasets[1];
        assert_eq!(flow.shape.as_deref(), Some(&[2, 1][..]));
        assert!(flow.attrs.iter().any(|attr| attr.name == "2D Areas"));
        let stage = &tree.datasets[4];
        assert!(stage.name.ends_with("/Reference Points/Water Surface"));
        assert_eq!(stage.shape.as_deref(), Some(&[2, 1][..]));
        assert!(stage.attrs.iter().any(|attr| attr.name == "Cells"));
    }
}
