//! Joining the Base Output rows of the combined warm-up steps to the rows of a run
//! (`HDF Write Warmup = True`).

use crate::{BASE_TS, ResultsTree, time};
use fast_unsteady_h5::build::{attr_f32, attr_i32_array};
use fast_unsteady_h5::writer::{Dataset, Values};
use std::collections::HashMap;

/// The days of `rows` warm-up rows, `seconds` apart and ending one step before time zero.
/// HEC-RAS 7.0.2 adds the step to a clock that starts at `-rows * step` hours, so the values are
/// not the multiples of the step (BaldEagleDamBrk p18 and Chippewa_2D p02, bitwise).
pub fn warmup_days(rows: usize, seconds: i64) -> Vec<f64> {
    time::fixed_step_days(
        rows,
        seconds as f64,
        -(rows as f64) * (seconds as f64 / 3600.0),
    )
}

/// Put the `rows` rows that `warm` holds of each Base Output time series in front of the rows of
/// `tree`. Every row series of `tree` needs its counterpart, so a series the warm-up recorder
/// does not know is an error and never a short dataset. The chunk shape stays that of the run
/// without warm-up rows, as in the native file.
pub fn prepend_base_rows(
    tree: &mut ResultsTree,
    warm: ResultsTree,
    rows: usize,
) -> Result<(), String> {
    let slim = fast_unsteady_h5::stage::is_slim();
    if (!slim && !tree.streamed.is_empty()) || tree.streamed.len() != warm.streamed.len() {
        return Err("warm-up and main series use incompatible HDF stages".into());
    }
    let root = format!("{BASE_TS}/");
    let length = |tree: &ResultsTree| {
        let path = format!("{root}Time");
        tree.datasets
            .iter()
            .find(|d| d.name == path)
            .and_then(|d| d.shape.as_deref()?.first().copied())
    };
    let main = length(tree).ok_or("no Base Output time axis")?;
    let extra = length(&warm).ok_or("no warm-up time axis")?;
    if extra != rows as u64 || rows == 0 {
        return Err(format!("{extra} warm-up output rows, {rows} expected"));
    }
    // The slim recorder already sent both spans in time order. Merge only their shapes
    // and attributes. Stage::finish checks every row against the resulting combined count.
    for series in &mut tree.streamed {
        if series.rows != main as usize
            || !warm.streamed.iter().any(|w| {
                w.path == series.path
                    && w.generation == series.generation
                    && w.width == series.width
                    && w.rows == rows
            })
        {
            return Err(format!("{}: inconsistent staged warm-up rows", series.path));
        }
        series.rows += rows;
    }
    let mut warm: HashMap<String, Dataset> = warm
        .datasets
        .into_iter()
        .map(|d| (d.name.clone(), d))
        .collect();
    for dataset in tree
        .datasets
        .iter_mut()
        .filter(|d| d.name.starts_with(&root) && !is_static(&d.name))
    {
        let head = warm
            .remove(&dataset.name)
            .ok_or_else(|| format!("{}: no warm-up rows", dataset.name))?;
        let shape_only = slim
            && dataset
                .name
                .starts_with(fast_unsteady_h5::slim::FIM_SLIM_SERIES_ROOT)
            && dataset.data.is_empty()
            && head.data.is_empty();
        join(dataset, head, main, extra, shape_only)?;
    }
    Ok(())
}

/// Whether a Base Output dataset holds geometry or names, not rows.
fn is_static(name: &str) -> bool {
    name.contains("/Geometric Info/")
        || [
            "/Name",
            "/HW TW Station",
            "/Headwater Cells",
            "/Tailwater Cells",
        ]
        .iter()
        .any(|leaf| name.ends_with(leaf))
}

fn join(
    dataset: &mut Dataset,
    head: Dataset,
    main: u64,
    extra: u64,
    shape_only: bool,
) -> Result<(), String> {
    let name = &dataset.name;
    let (Some(shape), Some(front)) = (dataset.shape.as_mut(), head.shape.as_ref()) else {
        return Err(format!("{name}: a scalar in the Base Output time series"));
    };
    if shape.first() != Some(&main)
        || front.first() != Some(&extra)
        || shape[1..] != front[1..]
        || dataset.dtype != head.dtype
    {
        return Err(format!(
            "{name}: warm-up rows {front:?} do not fit the series {shape:?}"
        ));
    }
    let (rows, front_rows) = (dataset.data.len() as u64, head.data.len() as u64);
    let width = shape[1..].iter().product::<u64>();
    if dataset.raw_chunks.is_some()
        || rows * extra != front_rows * main
        || (rows == 0 && width != 0 && !shape_only)
    {
        return Err(format!("{name}: the series is not held as plain rows"));
    }
    shape[0] += extra;
    if let Some(limit) = dataset.max_shape.as_mut()
        && limit[0] != u64::MAX
    {
        limit[0] += extra;
    }
    let mut data = head.data;
    data.extend_from_slice(&dataset.data);
    dataset.data = data;
    for attr in &mut dataset.attrs {
        let pick: fn(f32, f32) -> f32 = match attr.name.as_str() {
            "Number of actual Time Steps" => {
                *attr = attr_i32_array(&attr.name.clone(), &[(main + extra) as i32]);
                continue;
            }
            "Maximum Value of Data Set" => f32::max,
            "Minimum Value of Data Set" => f32::min,
            _ => continue,
        };
        let front = head.attrs.iter().find(|a| a.name == attr.name);
        if let (Some(a), Some(b)) = (scalar(&attr.values), front.and_then(|a| scalar(&a.values)))
            && !a.is_nan()
            && !b.is_nan()
        {
            *attr = attr_f32(&attr.name.clone(), pick(a, b));
        }
    }
    Ok(())
}

fn scalar(values: &Values) -> Option<f32> {
    match values {
        Values::Bytes(bytes) => Some(f32::from_le_bytes(bytes.as_slice().try_into().ok()?)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fast_unsteady_h5::build::{f32_dataset, f64_dataset};

    fn tree(first: f64, rows: u64, values: &[f32]) -> ResultsTree {
        let days: Vec<f64> = (0..rows).map(|k| first + k as f64).collect();
        let maximum = values.iter().copied().fold(f32::MIN, f32::max);
        ResultsTree {
            datasets: vec![
                f64_dataset(
                    &format!("{BASE_TS}/Time"),
                    &[rows],
                    &days,
                    vec![attr_i32_array(
                        "Number of actual Time Steps",
                        &[rows as i32],
                    )],
                ),
                f32_dataset(
                    &format!("{BASE_TS}/2D Flow Areas/A/Water Surface"),
                    &[rows, 2],
                    values,
                    vec![attr_f32("Maximum Value of Data Set", maximum)],
                ),
            ],
            ..ResultsTree::default()
        }
    }

    #[test]
    fn warm_up_rows_go_in_front_of_every_series() {
        let mut main = tree(0.0, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        prepend_base_rows(&mut main, tree(-2.0, 2, &[-1.0, 9.0, 0.5, 0.25]), 2).unwrap();
        let [time, stage] = &main.datasets[..] else {
            panic!("two datasets")
        };
        assert_eq!(time.shape.as_deref(), Some(&[5][..]));
        let days: Vec<u8> = [-2.0_f64, -1.0, 0.0, 1.0, 2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(time.data, days);
        let count = attr_i32_array("Number of actual Time Steps", &[5]);
        assert_eq!(scalar(&time.attrs[0].values), scalar(&count.values));
        assert_eq!(stage.shape.as_deref(), Some(&[5, 2][..]));
        let stages: Vec<u8> = [-1.0_f32, 9.0, 0.5, 0.25, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(stage.data, stages);
        assert_eq!(scalar(&stage.attrs[0].values), Some(9.0));
    }

    #[test]
    fn a_series_without_warm_up_rows_is_an_error() {
        let mut warm = tree(-2.0, 2, &[0.0; 4]);
        warm.datasets.truncate(1);
        let error = prepend_base_rows(&mut tree(0.0, 3, &[0.0; 6]), warm, 2).unwrap_err();
        assert!(error.contains("Water Surface: no warm-up rows"), "{error}");
        let warm = tree(-2.0, 2, &[0.0; 4]);
        assert!(prepend_base_rows(&mut tree(0.0, 3, &[0.0; 6]), warm, 3).is_err());
    }

    /// The first values of the native BaldEagleDamBrk p18 axis (20 steps of 20 s).
    #[test]
    fn the_days_follow_the_native_clock() {
        let days = warmup_days(20, 20);
        assert_eq!(days.len(), 20);
        assert_eq!(days[0].to_bits(), 0xBF72_F684_BDA1_2F69);
        assert_eq!(days[1].to_bits(), 0xBF72_03CA_E759_203D);
        assert_eq!(days[2].to_bits(), 0xBF71_1111_1111_1112);
    }
}
