//! Time axes and Courant records of a native 7.0.2 Courant-stepping run.

use super::{
    AreaSeries, DSS_ADAPTIVE_HYDROGRAPH, DSS_HYDROGRAPH, DSS_PROFILE, prototype_with_days,
};
use crate::{ResultsTree, UNSTEADY, time};
use fast_unsteady_h5::build::{
    attr_f32, attr_i32, attr_i32_array, attr_str, attr_str_array, f32_dataset, f64_dataset,
    i32_dataset, string_dataset,
};

const COMPUTATION: &str = "Results/Unsteady/Output/Output Blocks/Computation Block";

/// The clocks of a Courant-stepping run. Seconds are elapsed from `start`; days are the values
/// native writes.
pub struct CourantAxes<'a> {
    pub start: time::Instant,
    pub base_times: &'a [time::Instant],
    pub base_days: &'a [f64],
    pub base_steps: &'a [f32],
    pub computation_seconds: &'a [f64],
    pub computation_days: &'a [f64],
    pub hydrograph_times: &'a [time::Instant],
    pub adaptive_seconds: &'a [f64],
    pub adaptive_days: &'a [f64],
    pub adaptive_steps: &'a [f32],
    pub profile_seconds: &'a [f64],
    pub profile_days: &'a [f64],
    pub profile_steps: &'a [f32],
}

/// Courant number of a computation row: value, 1-based area pointer (0: none), face (-1: none).
pub type RowCourant = (f32, i32, i32);

fn elapsed_ms(seconds: f64) -> i64 {
    (seconds * 1000.0).round() as i64
}

/// Base series, computation clock and the three DSS blocks of a Courant-stepping run.
pub fn courant_step_series(
    axes: &CourantAxes<'_>,
    areas: &[AreaSeries<'_>],
) -> Result<ResultsTree, String> {
    let mut tree = prototype_with_days(axes.base_times, axes.base_days, axes.base_steps, areas)?;
    let rows = axes.computation_days.len();
    if rows == 0 || axes.computation_seconds.len() != rows {
        return Err("inconsistent Courant computation clock".into());
    }
    tree.datasets.push(f64_dataset(
        &format!("{COMPUTATION}/Global/Time"),
        &[rows as u64],
        axes.computation_days,
        Vec::new(),
    ));
    let stamps: Vec<_> = axes
        .computation_seconds
        .iter()
        .map(|&s| time::stamp_ms_at(axes.start, elapsed_ms(s)))
        .collect();
    tree.datasets.push(string_dataset(
        &format!("{COMPUTATION}/Global/Time Date Stamp (ms)"),
        22,
        &stamps,
        true,
    ));

    // Fixed hydrograph instants: elapsed seconds over 86400 (time zero +0), the step is 0, and
    // the "(ms)" stamp carries no milliseconds.
    let start = axes.start;
    let hydro_days: Vec<f64> = axes
        .hydrograph_times
        .iter()
        .map(|&t| (t - start) as f64 / 86400.0)
        .collect();
    let hydro_stamps: Vec<_> = axes
        .hydrograph_times
        .iter()
        .map(|&t| time::stamp(t))
        .collect();
    block_axes(
        &mut tree,
        DSS_HYDROGRAPH,
        &hydro_days,
        &vec![0.0; hydro_days.len()],
        &hydro_stamps,
        &hydro_stamps,
    );
    // The adaptive and profile blocks: stamps round the elapsed time to milliseconds.
    for (block, seconds, days, steps) in [
        (
            DSS_ADAPTIVE_HYDROGRAPH,
            axes.adaptive_seconds,
            axes.adaptive_days,
            axes.adaptive_steps,
        ),
        (
            DSS_PROFILE,
            axes.profile_seconds,
            axes.profile_days,
            axes.profile_steps,
        ),
    ] {
        let stamps: Vec<_> = seconds
            .iter()
            .map(|&s| time::stamp(start + elapsed_ms(s).div_euclid(1000)))
            .collect();
        let stamps_ms: Vec<_> = seconds
            .iter()
            .map(|&s| time::stamp_ms_at(start, elapsed_ms(s)))
            .collect();
        block_axes(&mut tree, block, days, steps, &stamps, &stamps_ms);
    }
    Ok(tree)
}

fn block_axes(
    tree: &mut ResultsTree,
    block: &str,
    days: &[f64],
    steps: &[f32],
    stamps: &[String],
    stamps_ms: &[String],
) {
    let root = format!("{UNSTEADY}/Output/Output Blocks/{block}");
    tree.group(
        &root,
        vec![attr_str_array("Output Block Name", 32, &[1], &[block])],
    );
    let series = format!("{root}/Unsteady Time Series");
    let shape = [days.len() as u64];
    tree.datasets.push(f64_dataset(
        &format!("{series}/Time"),
        &shape,
        days,
        vec![
            attr_i32_array("Number of actual Time Steps", &[days.len() as i32]),
            attr_str("Time", "days"),
        ],
    ));
    tree.datasets.push(f32_dataset(
        &format!("{series}/Time Step"),
        &shape,
        steps,
        vec![attr_str("Time Step", "Seconds")],
    ));
    tree.datasets.push(string_dataset(
        &format!("{series}/Time Date Stamp"),
        19,
        stamps,
        true,
    ));
    tree.datasets.push(string_dataset(
        &format!("{series}/Time Date Stamp (ms)"),
        22,
        stamps_ms,
        true,
    ));
}

/// `Summary Output/2D Flow Areas/<area>/Maximum Face Courant`: the per-face record (value, then
/// time in days) in the native attribute set.
pub fn add_face_courant_summary(
    tree: &mut ResultsTree,
    area: &str,
    values: &[f32],
    days: &[f32],
) -> Result<(), String> {
    if values.len() != days.len() {
        return Err(format!("{area}: inconsistent face Courant record"));
    }
    let data: Vec<f32> = values.iter().chain(days).copied().collect();
    let maximum = values.iter().copied().reduce(f32::max).unwrap_or(0.0);
    let minimum = values.iter().copied().reduce(f32::min).unwrap_or(0.0);
    tree.datasets.push(f32_dataset(
        &format!(
            "{UNSTEADY}/Output/Output Blocks/Base Output/Summary Output/2D Flow Areas/{area}/Maximum Face Courant"
        ),
        &[2, values.len() as u64],
        &data,
        vec![
            attr_str("Can Interpolate", "False"),
            attr_str("Can Plot", "True"),
            attr_str("Coverage", "Average"),
            attr_str("Location", "Faces"),
            attr_f32("Maximum Value of Data Set", maximum),
            attr_f32("Minimum Value of Data Set", minimum),
            attr_str("Name", "Face Courant Maximum"),
            attr_str("Orientation", "Scalar"),
            attr_i32("Row", 0),
            attr_str_array("Rows Variables", 16, &[2], &["Courant Face", "Time"]),
            attr_str("Units", "vel*dt/length"),
            attr_str_array("Units per row", 16, &[2], &["vel*dt/length", "days"]),
        ],
    ));
    Ok(())
}

/// The per-step Courant record, and per area the last step's value and face.
pub fn add_courant(tree: &mut ResultsTree, areas: &[(&str, (f32, i32))], rows: &[RowCourant]) {
    tree.datasets.push(f32_dataset(
        &format!("{COMPUTATION}/2D Global/2D Max Courant"),
        &[rows.len() as u64],
        &rows.iter().map(|r| r.0).collect::<Vec<_>>(),
        Vec::new(),
    ));
    tree.datasets.push(i32_dataset(
        &format!("{COMPUTATION}/2D Global/2D Max Courant Face"),
        &[rows.len() as u64, 2],
        &rows.iter().flat_map(|r| [r.1, r.2]).collect::<Vec<_>>(),
        vec![attr_str_array(
            "Variables",
            32,
            &[2],
            &["2D Area pointer", "Face #"],
        )],
    ));
    for (name, (value, face)) in areas {
        let root = format!("{COMPUTATION}/2D Flow Areas/{name}");
        tree.datasets.push(f32_dataset(
            &format!("{root}/Max Courant"),
            &[1],
            &[*value],
            vec![attr_str("Description", "Maximum Courant value")],
        ));
        tree.datasets.push(i32_dataset(
            &format!("{root}/Max Courant Face"),
            &[1],
            &[*face],
            vec![attr_str("Description", "Face of maximum Courant value")],
        ));
    }
}
