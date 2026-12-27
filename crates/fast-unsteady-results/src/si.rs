//! The results of an SI plan, in SI units.
//!
//! HEC-RAS computes an SI plan in US Customary units and converts what it writes
//! ([`fast_unsteady_bundle::units`]); the engines do the same. Every writer in this crate labels
//! its values with a US Customary unit string, so one pass over a finished tree converts it:
//! [`to_si`] multiplies each float dataset and float attribute by the factor of the unit its
//! writer attached and rewrites the unit strings and the unit-bearing attribute names to the
//! ones HEC-RAS 7.0 writes for an SI plan. Rows streamed to the HDF stage during the solve are
//! not in the tree; [`streamed_row_factor`] gives the stage their factor.
//!
//! The pass is strict. A float dataset without a unit, a unit string or a float attribute it
//! does not know is an error, so a writer added later cannot put US Customary values into an SI
//! result unnoticed.

use crate::{ResultsTree, UNSTEADY};
use fast_unsteady_bundle::units::Quantity;
use fast_unsteady_h5::build::attr_str_array;
use fast_unsteady_h5::{Attr, Dataset, H5Type, Values};

/// The quantity a US Customary unit string measures and the string HEC-RAS writes in its place
/// for an SI plan (`None`: the same string). `None` for a string this module does not know.
fn unit(us: &str) -> Option<(Quantity, Option<&'static str>)> {
    Some(match us {
        "ft" | "Feet" => (Quantity::Length, Some("m")),
        "ft/s" => (Quantity::Length, Some("m/s")),
        "cfs" => (Quantity::Volume, Some("m^3/s")),
        "ft^2" => (Quantity::Area, Some("m^2")),
        "in" => (Quantity::Depth, Some("mm")),
        "in/hr" => (Quantity::Depth, Some("mm/hr")),
        "acre-ft" | "Acre Feet" => (Quantity::AccountedVolume, Some("1000 m^3")),
        "days"
        | "s"
        | "Seconds"
        | "hours"
        | "Iterations"
        | "vel*dt/length"
        | "Percent by number of cells"
        | "%" => (Quantity::Same, None),
        _ => return None,
    })
}

/// The factor each value of a row of the streamed base series at `path` is multiplied by, in
/// binary32, for an SI plan; `None` for a series with no conversion (face shear stress), which
/// the stage refuses.
pub fn streamed_row_factor(path: &str) -> Option<f32> {
    let quantity = match path.rsplit('/').next()? {
        "Water Surface" | "Face Water Surface" | "Face Velocity" => Quantity::Length,
        "Face Flow" => Quantity::Volume,
        "Cell Cumulative Precipitation Depth"
        | "Cell Cumulative Infiltration Depth"
        | "Cell Cumulative Excess Depth"
        | "Cell Cumulative Percolation Depth"
        | "Cell Cumulative Evapotranspiration Depth" => Quantity::Depth,
        _ => return None,
    };
    Some(quantity.si_factor_f32())
}

fn text_values(attr: &Attr) -> Option<Vec<String>> {
    let (H5Type::Str { len }, Values::Bytes(bytes)) = (&attr.dtype, &attr.values) else {
        return None;
    };
    let width = (*len as usize).max(1);
    Some(
        bytes
            .chunks(width)
            .map(|chunk| {
                let end = chunk.iter().position(|&b| b == 0).unwrap_or(chunk.len());
                String::from_utf8_lossy(&chunk[..end]).into_owned()
            })
            .collect(),
    )
}

fn is_float(dtype: &H5Type) -> bool {
    matches!(dtype, H5Type::Float { .. })
}

fn find<'a>(attrs: &'a [Attr], name: &str) -> Option<&'a Attr> {
    attrs.iter().find(|attr| attr.name == name)
}

/// A text attribute with new values: a scalar exactly as long as its text, an array as wide as
/// it was unless a value needs more.
fn retext(attr: &mut Attr, values: &[String]) {
    match &attr.shape {
        None => *attr = Attr::text(&attr.name, &values[0]),
        Some(shape) => {
            let H5Type::Str { len } = attr.dtype else {
                return;
            };
            let width = values
                .iter()
                .map(|value| value.len() as u32)
                .fold(len, u32::max);
            let texts: Vec<&str> = values.iter().map(String::as_str).collect();
            *attr = attr_str_array(&attr.name, width, shape, &texts);
        }
    }
}

/// Convert the little-endian floats of `bytes`, the quantity of value `index` being
/// `quantity(index)`.
fn convert(bytes: &mut [u8], size: u8, quantity: impl Fn(usize) -> Quantity) {
    match size {
        4 => {
            for (index, chunk) in bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                *chunk = quantity(index)
                    .to_si_f32(f32::from_le_bytes(*chunk))
                    .to_le_bytes();
            }
        }
        _ => {
            for (index, chunk) in bytes.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                *chunk = quantity(index)
                    .to_si(f64::from_le_bytes(*chunk))
                    .to_le_bytes();
            }
        }
    }
}

fn convert_attr(attr: &mut Attr, quantity: Quantity) {
    if let (H5Type::Float { size }, Values::Bytes(bytes)) = (&attr.dtype, &mut attr.values) {
        convert(bytes, *size, |_| quantity);
    }
}

/// How the values of a dataset take their units.
enum Layout {
    All(Quantity),
    /// One quantity per first-axis index.
    Rows(Vec<Quantity>),
    /// One quantity per last-axis index.
    Columns(Vec<Quantity>),
}

/// The SI text of a list of unit strings and their quantities; an error names the unknown one.
fn units_of(what: &str, texts: &[String]) -> Result<(Vec<Quantity>, Vec<String>), String> {
    let mut quantities = Vec::with_capacity(texts.len());
    let mut si = Vec::with_capacity(texts.len());
    for text in texts {
        let (quantity, replacement) =
            unit(text).ok_or_else(|| format!("{what}: no SI conversion for the unit {text:?}"))?;
        quantities.push(quantity);
        si.push(replacement.map_or_else(|| text.clone(), str::to_owned));
    }
    Ok((quantities, si))
}

/// Float attributes of a dataset that hold a value of the dataset, and those that hold a time.
const VALUE_ATTRS: &[&str] = &[
    "Maximum Value of Data Set",
    "Minimum Value of Data Set",
    "Max Value",
    "Min Value",
];
const TIME_ATTRS: &[&str] = &["Max Time", "Min Time"];

fn dataset_to_si(dataset: &mut Dataset) -> Result<(), String> {
    let name = dataset.name.clone();
    let leaf = name.rsplit('/').next().unwrap_or(&name).to_owned();
    let float = match dataset.dtype {
        H5Type::Float { size } => Some(size),
        _ => None,
    };
    let shape = dataset.shape.clone().unwrap_or_default();
    let rewrite = |attrs: &mut Vec<Attr>, attr: &str| -> Result<Option<Vec<Quantity>>, String> {
        let Some(found) = attrs.iter_mut().find(|a| a.name == attr) else {
            return Ok(None);
        };
        let Some(texts) = text_values(found) else {
            return Ok(None);
        };
        let (quantities, si) = units_of(&format!("{name} @{attr}"), &texts)?;
        if si != texts {
            retext(found, &si);
        }
        Ok(Some(quantities))
    };

    let per_row = rewrite(&mut dataset.attrs, "Units per row")?;
    let units = rewrite(&mut dataset.attrs, "Units")?;
    let mut layout = match (per_row, units) {
        (Some(rows), _) => Some(Layout::Rows(rows)),
        (None, Some(units))
            if units.len() == 1
                && find(&dataset.attrs, "Units").is_some_and(|a| a.shape.is_none()) =>
        {
            Some(Layout::All(units[0]))
        }
        (None, Some(units)) => Some(Layout::Rows(units)),
        (None, None) => None,
    };
    // A table whose columns are named, each name an attribute holding its unit.
    if layout.is_none()
        && let Some(columns) = find(&dataset.attrs, "Columns").and_then(text_values)
    {
        let mut quantities = Vec::with_capacity(columns.len());
        for column in &columns {
            let quantity = rewrite(&mut dataset.attrs, column)?
                .filter(|q| q.len() == 1)
                .ok_or_else(|| format!("{name}: column {column:?} has no unit attribute"))?;
            quantities.push(quantity[0]);
        }
        layout = Some(Layout::Columns(quantities));
    }
    // A table with a `Variable_Unit` list of (variable, unit) pairs, one per column.
    if layout.is_none()
        && let Some(found) = dataset.attrs.iter_mut().find(|a| a.name == "Variable_Unit")
        && let Some(texts) = text_values(found)
    {
        let pairs: Vec<String> = texts.chunks(2).map(|pair| pair[1].clone()).collect();
        let (quantities, si) = units_of(&format!("{name} @Variable_Unit"), &pairs)?;
        let rewritten: Vec<String> = texts
            .chunks(2)
            .zip(&si)
            .flat_map(|(pair, unit)| [pair[0].clone(), unit.clone()])
            .collect();
        if rewritten != texts {
            retext(found, &rewritten);
        }
        layout = Some(Layout::Columns(quantities));
    }
    // A series whose unit is the attribute of its own name (`Time`, `2D Iteration Error`).
    if layout.is_none()
        && let Some(units) = rewrite(&mut dataset.attrs, &leaf)?
        && units.len() == 1
    {
        layout = Some(Layout::All(units[0]));
    }

    // The computation block's time axis is written bare: days since the start.
    if layout.is_none() && leaf == "Time" {
        layout = Some(Layout::All(Quantity::Same));
    }

    let Some(size) = float else {
        // Counts, indexes and text; any unit string they carry is rewritten above.
        return refuse_float_attrs(&name, &dataset.attrs, &[]);
    };
    let layout = layout.ok_or_else(|| format!("{name}: a float dataset without a unit"))?;
    if dataset.raw_chunks.is_some() {
        return Err(format!(
            "{name}: stored chunks cannot be converted to SI units"
        ));
    }
    let count = dataset.data.len() / usize::from(size);
    let value_quantity = match &layout {
        Layout::All(quantity) => {
            let quantity = *quantity;
            convert(&mut dataset.data, size, |_| quantity);
            Some(quantity)
        }
        Layout::Rows(rows) => {
            if shape.first().copied() != Some(rows.len() as u64) {
                return Err(format!(
                    "{name}: {} row units for the shape {shape:?}",
                    rows.len()
                ));
            }
            let width = (count / rows.len().max(1)).max(1);
            convert(&mut dataset.data, size, |index| {
                rows[(index / width).min(rows.len() - 1)]
            });
            rows.first().copied()
        }
        Layout::Columns(columns) => {
            if shape.last().copied() != Some(columns.len() as u64) {
                return Err(format!(
                    "{name}: {} column units for the shape {shape:?}",
                    columns.len()
                ));
            }
            convert(&mut dataset.data, size, |index| {
                columns[index % columns.len()]
            });
            None
        }
    };
    for attr in dataset.attrs.iter_mut().filter(|a| is_float(&a.dtype)) {
        if TIME_ATTRS.contains(&attr.name.as_str()) {
            continue;
        }
        if VALUE_ATTRS.contains(&attr.name.as_str()) {
            let quantity = value_quantity
                .ok_or_else(|| format!("{name} @{}: a value of a table of columns", attr.name))?;
            convert_attr(attr, quantity);
            continue;
        }
        return Err(format!(
            "{name} @{}: a float attribute without a unit",
            attr.name
        ));
    }
    Ok(())
}

fn refuse_float_attrs(name: &str, attrs: &[Attr], known: &[&str]) -> Result<(), String> {
    match attrs
        .iter()
        .find(|attr| is_float(&attr.dtype) && !known.contains(&attr.name.as_str()))
    {
        Some(attr) => Err(format!(
            "{name} @{}: a float attribute without a unit",
            attr.name
        )),
        None => Ok(()),
    }
}

/// Volumes of the accounting groups, in the unit `Vol Accounting in` names.
const ACCOUNTED: &[&str] = &[
    "Error",
    "Total Boundary Flux of Water In",
    "Total Boundary Flux of Water Out",
    "Volume Starting",
    "Volume Ending",
    "Cum Inflow",
    "Cum Outflow",
    "Vol Starting",
    "Vol Ending",
    "Diversions",
    "Groundwater",
    "Flow DS Out",
    "Flow US In",
    "Hydro Lat",
    "Hydro SA",
    "Reach Final 1D",
    "Reach Start 1D",
    "SA Final",
    "SA Starting",
];

fn group_to_si(path: &str, attrs: &mut [Attr]) -> Result<(), String> {
    let accounting = format!("{UNSTEADY}/Summary/Volume Accounting");
    if path == accounting || path.starts_with(&format!("{accounting}/")) {
        for attr in attrs.iter_mut() {
            if attr.name == "Vol Accounting in" {
                let texts = text_values(attr).unwrap_or_default();
                let (_, si) = units_of(&format!("{path} @Vol Accounting in"), &texts)?;
                retext(attr, &si);
                continue;
            }
            if !is_float(&attr.dtype) {
                continue;
            }
            if attr.name == "Error Percent" {
                continue;
            }
            if let Some(stem) = attr.name.strip_suffix(" (acre feet)") {
                attr.name = format!("{stem} (1000 m^3)");
                convert_attr(attr, Quantity::AccountedVolume);
            } else if let Some(stem) = attr.name.strip_suffix(" (inches)") {
                attr.name = format!("{stem} (mm)");
                convert_attr(attr, Quantity::Depth);
            } else if ACCOUNTED.contains(&attr.name.as_str()) {
                convert_attr(attr, Quantity::AccountedVolume);
            } else {
                return Err(format!(
                    "{path} @{}: a float attribute without a unit",
                    attr.name
                ));
            }
        }
        return Ok(());
    }
    if path == format!("{UNSTEADY}/Summary") {
        for attr in attrs.iter_mut().filter(|a| is_float(&a.dtype)) {
            match attr.name.as_str() {
                "Maximum WSEL Error" => convert_attr(attr, Quantity::Length),
                // Days since the start; NaN when the run finished.
                "Time Solution Went Unstable" => {}
                _ => {
                    return Err(format!(
                        "{path} @{}: a float attribute without a unit",
                        attr.name
                    ));
                }
            }
        }
        return Ok(());
    }
    refuse_float_attrs(path, attrs, &[])
}

/// Convert a finished results tree of an SI plan from the US Customary units it was computed
/// and labelled in to SI units, as HEC-RAS 7.0 writes them. On an error the tree is partly
/// converted and must not be written.
pub fn to_si(tree: &mut ResultsTree) -> Result<(), String> {
    for (path, attrs) in &mut tree.groups {
        group_to_si(path, attrs)?;
    }
    for dataset in &mut tree.datasets {
        dataset_to_si(dataset)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use fast_unsteady_h5::build::{attr_f32, attr_str, f32_dataset};

    fn floats(dataset: &Dataset) -> Vec<f32> {
        dataset
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    fn attr_text(attrs: &[Attr], name: &str) -> Vec<String> {
        text_values(find(attrs, name).unwrap()).unwrap()
    }

    fn attr_float(attrs: &[Attr], name: &str) -> f32 {
        let Values::Bytes(bytes) = &find(attrs, name).unwrap().values else {
            unreachable!()
        };
        f32::from_le_bytes(bytes[..4].try_into().unwrap())
    }

    const METRE: f32 = 0.3048;

    #[test]
    fn a_series_takes_the_factor_of_its_unit_and_the_si_string() {
        let mut tree = ResultsTree::default();
        tree.datasets.push(f32_dataset(
            "Results/Unsteady/x/Water Surface",
            &[2, 2],
            &[100.0, 200.0, 300.0, 400.0],
            vec![
                attr_str("Units", "ft"),
                attr_f32("Maximum Value of Data Set", 400.0),
            ],
        ));
        to_si(&mut tree).unwrap();
        let dataset = &tree.datasets[0];
        assert_eq!(
            floats(dataset),
            [100.0 * METRE, 200.0 * METRE, 300.0 * METRE, 400.0 * METRE]
        );
        assert_eq!(attr_text(&dataset.attrs, "Units"), ["m"]);
        assert_eq!(
            attr_float(&dataset.attrs, "Maximum Value of Data Set"),
            400.0 * METRE
        );
    }

    #[test]
    fn a_summary_converts_its_value_row_and_keeps_its_time_row() {
        let mut tree = ResultsTree::default();
        tree.datasets.push(f32_dataset(
            "Results/Unsteady/x/Maximum Water Surface",
            &[2, 2],
            &[10.0, 20.0, 0.25, 0.5],
            vec![
                attr_str_array("Units", 16, &[2], &["ft", "days"]),
                attr_f32("Max Value", 20.0),
                attr_f32("Max Time", 0.5),
            ],
        ));
        tree.datasets.push(f32_dataset(
            "Results/Unsteady/x/Maximum Face Velocity",
            &[2, 1],
            &[3.0, 0.75],
            vec![
                attr_str("Units", "ft/s"),
                attr_str_array("Units per row", 16, &[2], &["ft/s", "days"]),
            ],
        ));
        to_si(&mut tree).unwrap();
        assert_eq!(
            floats(&tree.datasets[0]),
            [10.0 * METRE, 20.0 * METRE, 0.25, 0.5]
        );
        assert_eq!(attr_text(&tree.datasets[0].attrs, "Units"), ["m", "days"]);
        assert_eq!(
            attr_float(&tree.datasets[0].attrs, "Max Value"),
            20.0 * METRE
        );
        assert_eq!(attr_float(&tree.datasets[0].attrs, "Max Time"), 0.5);
        assert_eq!(floats(&tree.datasets[1]), [3.0 * METRE, 0.75]);
        assert_eq!(attr_text(&tree.datasets[1].attrs, "Units"), ["m/s"]);
        assert_eq!(
            attr_text(&tree.datasets[1].attrs, "Units per row"),
            ["m/s", "days"]
        );
    }

    #[test]
    fn a_boundary_table_converts_each_named_column() {
        let mut tree = ResultsTree::default();
        tree.datasets.push(f32_dataset(
            "Results/Unsteady/x/Boundary Conditions/Upstream",
            &[1, 2],
            &[10.0, 1000.0],
            vec![
                attr_str_array("Columns", 16, &[2], &["Stage", "Flow"]),
                attr_str("Flow", "cfs"),
                attr_str("Stage", "ft"),
            ],
        ));
        to_si(&mut tree).unwrap();
        let dataset = &tree.datasets[0];
        assert_eq!(
            floats(dataset),
            [10.0 * METRE, Quantity::Volume.to_si_f32(1000.0)]
        );
        assert_eq!(attr_text(&dataset.attrs, "Flow"), ["m^3/s"]);
        assert_eq!(attr_text(&dataset.attrs, "Stage"), ["m"]);
    }

    #[test]
    fn volume_accounting_takes_the_native_si_names() {
        let mut tree = ResultsTree::default();
        tree.groups.push((
            format!("{UNSTEADY}/Summary/Volume Accounting"),
            vec![
                attr_f32("Error Percent", 0.5),
                attr_f32("Volume Ending", 1.0),
                attr_f32("Precipitation Excess (acre feet)", 1.0),
                attr_f32("Precipitation Excess (inches)", 1.0),
                attr_str("Vol Accounting in", "Acre Feet"),
            ],
        ));
        to_si(&mut tree).unwrap();
        let attrs = &tree.groups[0].1;
        let thousand_cubic_metres = Quantity::AccountedVolume.to_si_f32(1.0);
        assert!((thousand_cubic_metres - 1.233_481_8).abs() < 1e-6);
        assert_eq!(attr_float(attrs, "Error Percent"), 0.5);
        assert_eq!(attr_float(attrs, "Volume Ending"), thousand_cubic_metres);
        assert_eq!(
            attr_float(attrs, "Precipitation Excess (1000 m^3)"),
            thousand_cubic_metres
        );
        assert_eq!(attr_float(attrs, "Precipitation Excess (mm)"), 25.4);
        assert_eq!(attr_text(attrs, "Vol Accounting in"), ["1000 m^3"]);
    }

    #[test]
    fn what_has_no_unit_is_refused() {
        let unlabelled = |attrs| {
            let mut tree = ResultsTree::default();
            tree.datasets.push(f32_dataset(
                "Results/Unsteady/x/Mystery",
                &[1],
                &[1.0],
                attrs,
            ));
            to_si(&mut tree).unwrap_err()
        };
        assert!(unlabelled(vec![]).contains("without a unit"));
        assert!(unlabelled(vec![attr_str("Units", "lb/ft^2")]).contains("lb/ft^2"));
        assert!(
            unlabelled(vec![attr_str("Units", "ft"), attr_f32("Roughness", 0.03)])
                .contains("@Roughness")
        );
        let mut tree = ResultsTree::default();
        tree.groups
            .push(("Results/Unsteady/x".into(), vec![attr_f32("Depth", 1.0)]));
        assert!(to_si(&mut tree).unwrap_err().contains("@Depth"));
    }

    #[test]
    fn streamed_rows_take_the_factor_of_their_series() {
        let factor = |leaf: &str| streamed_row_factor(&format!("Results/a/b/{leaf}"));
        assert_eq!(factor("Water Surface"), Some(METRE));
        assert_eq!(factor("Face Velocity"), Some(METRE));
        assert_eq!(factor("Face Flow"), Some(Quantity::Volume.si_factor_f32()));
        assert_eq!(factor("Cell Cumulative Excess Depth"), Some(25.4));
        assert_eq!(factor("Face Shear Stress"), None);
    }
}
