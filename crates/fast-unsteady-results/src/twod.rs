//! Native-layout WSE and face velocity output for 2D development runs.

use crate::{
    BASE_TS, COMPUTATION_GLOBAL, NOT_COMPUTED_ATTR, PRODUCER, PRODUCER_ATTR, ResultsTree, UNSTEADY,
    time,
};
use fast_unsteady_bundle::Bundle;
use fast_unsteady_h5::build::{
    attr_f32, attr_i32_array, attr_str, attr_str_array, f32_dataset, f64_dataset, i32_dataset,
    string_dataset,
};
use std::collections::BTreeSet;

mod boundary;
mod connection;
mod courant;
mod diagnostics;
mod mesh_link;
mod summary;
pub use boundary::{BoundarySamples, BoundarySeries, add_boundary_lines};
pub use connection::{PoolGeometry, PoolResult, PoolSample, PoolVolume, add_pool_connection};
pub use courant::{
    CourantAxes, RowCourant, add_courant, add_face_courant_summary, courant_step_series,
};
pub use diagnostics::{AreaIteration, AreaIterations, add_iterations, add_iterations_at};
pub use mesh_link::{MeshLinkGeometry, MeshLinkSample, add_area_volume_attributes, add_mesh_link};
pub use summary::{
    AreaSummary, Extremum, add_area_summary, add_coupled_run_summary, add_run_summary,
};

pub struct AreaSeries<'a> {
    pub name: &'a str,
    pub cell_count: usize,
    pub face_count: usize,
    pub water_surface: &'a [f32],
    pub face_velocity: &'a [f32],
}

pub const DSS_HYDROGRAPH: &str = "DSS Hydrograph Output";
/// The hydrograph block native adds under Courant stepping: accepted steps around each
/// hydrograph instant.
pub const DSS_ADAPTIVE_HYDROGRAPH: &str = "DSS Adaptive Hydrograph Output";
const DSS_PROFILE: &str = "DSS Profile Output";

#[derive(Debug, Clone, Copy)]
pub struct DssIntervals {
    pub hydrograph_seconds: i64,
    pub profile_seconds: i64,
}

impl DssIntervals {
    /// Read fixed-step DSS output intervals from the boundary sidecar.
    pub fn read(bundle: &Bundle, computation_seconds: i64) -> Result<Self, String> {
        let controls = std::fs::read(&bundle.summary.boundary_sidecar.path)
            .map_err(|e| format!("2D boundary sidecar: {e}"))?;
        let controls = String::from_utf8_lossy(&controls);
        let read_interval = |key| {
            let value = controls
                .lines()
                .filter_map(|line| line.split_once('='))
                .find_map(|(name, value)| (name.trim() == key).then_some(value))
                .ok_or_else(|| format!("2D boundary sidecar is missing {key}"))?;
            let interval = time::parse_interval(value)?;
            if computation_seconds <= 0 || interval % computation_seconds != 0 {
                return Err(format!("{key} is off the computation grid"));
            }
            Ok(interval)
        };
        Ok(Self {
            hydrograph_seconds: read_interval("Hydrograph Interval")?,
            profile_seconds: read_interval("Instantaneous Profile")?,
        })
    }
}

/// Computation diagnostics retained at a base-output instant.
#[derive(Debug, Clone, Copy)]
pub struct AreaComputation {
    pub step_seconds: f32,
    pub volume_acre_feet: f32,
    pub maximum_velocity: (f32, i32),
    pub maximum_stage: (f32, i32),
    pub minimum_stage: (f32, i32),
    /// Courant number of the step ending at this row and its face (Courant stepping only).
    pub courant: Option<(f32, i32)>,
}

/// Append the diagnostics available from the accepted 2D state.
pub fn add_base_computations(tree: &mut ResultsTree, area: &str, samples: &[AreaComputation]) {
    add_computations(tree, BASE_TS, area, samples);
}

/// Append the same diagnostics sampled at the DSS hydrograph interval.
pub fn add_dss_hydrograph_computations(
    tree: &mut ResultsTree,
    area: &str,
    samples: &[AreaComputation],
) {
    let root = format!("{UNSTEADY}/Output/Output Blocks/{DSS_HYDROGRAPH}/Unsteady Time Series");
    add_computations(tree, &root, area, samples);
}

fn add_computations(tree: &mut ResultsTree, series: &str, area: &str, samples: &[AreaComputation]) {
    let root = format!("{series}/2D Flow Areas/{area}/Computations");
    let shape = [samples.len() as u64, 1];
    let values =
        |select: fn(&AreaComputation) -> f32| samples.iter().map(select).collect::<Vec<_>>();
    let indices =
        |select: fn(&AreaComputation) -> i32| samples.iter().map(select).collect::<Vec<_>>();
    for (name, unit, description, pick) in [
        (
            "Time Step",
            "s",
            None,
            (|sample| sample.step_seconds) as fn(&AreaComputation) -> f32,
        ),
        (
            "Volume",
            "acre-ft",
            Some("Percentage of active (wet) cells"),
            |s| s.volume_acre_feet,
        ),
        (
            "Max Face Velocity",
            "ft/s",
            Some("Maximum face velocity for 2D area"),
            |s| s.maximum_velocity.0,
        ),
        (
            "Max Water Surface",
            "ft",
            Some("Maximum water surface elevation for 2D area"),
            |s| s.maximum_stage.0,
        ),
        (
            "Min Water Surface",
            "ft",
            Some("Minimum water surface elevation for 2D area"),
            |s| s.minimum_stage.0,
        ),
    ] {
        let mut attrs = vec![attr_str("Units", unit)];
        if let Some(description) = description {
            attrs.push(attr_str("Description", description));
        }
        tree.datasets.push(f32_dataset(
            &format!("{root}/{name}"),
            &shape,
            &values(pick),
            attrs,
        ));
    }
    for (name, description, pick) in [
        (
            "Max Face Velocity Face",
            "Face ID of maximum face velocity for 2D area",
            (|s| s.maximum_velocity.1) as fn(&AreaComputation) -> i32,
        ),
        (
            "Max Water Surface Cell",
            "Cell of minimum water surface elevation for 2D area",
            |s| s.maximum_stage.1,
        ),
        (
            "Min Water Surface Cell",
            "Cell of minimum water surface elevation for 2D area",
            |s| s.minimum_stage.1,
        ),
    ] {
        tree.datasets.push(i32_dataset(
            &format!("{root}/{name}"),
            &shape,
            &indices(pick),
            vec![attr_str("Description", description)],
        ));
    }
    if !samples.is_empty() && samples.iter().all(|s| s.courant.is_some()) {
        let courant: Vec<_> = samples.iter().filter_map(|s| s.courant).collect();
        tree.datasets.push(f32_dataset(
            &format!("{root}/Max Courant"),
            &shape,
            &courant.iter().map(|c| c.0).collect::<Vec<_>>(),
            vec![attr_str("Description", "Maximum Courant Values")],
        ));
        tree.datasets.push(i32_dataset(
            &format!("{root}/Max Courant Face"),
            &shape,
            &courant.iter().map(|c| c.1).collect::<Vec<_>>(),
            vec![attr_str(
                "Description",
                "Face Index of Maximum Courant Values",
            )],
        ));
    }
}

/// Append diagnostics to a named hydrograph block (`DSS Hydrograph Output` or
/// [`DSS_ADAPTIVE_HYDROGRAPH`]).
pub fn add_block_computations(
    tree: &mut ResultsTree,
    block: &str,
    area: &str,
    samples: &[AreaComputation],
) {
    let root = format!("{UNSTEADY}/Output/Output Blocks/{block}/Unsteady Time Series");
    add_computations(tree, &root, area, samples);
}

/// Produce the time axes and primary spatial series for a development comparison.
pub fn prototype_series(
    times: &[time::Instant],
    step_seconds: &[f32],
    areas: &[AreaSeries<'_>],
) -> Result<ResultsTree, String> {
    let start = *times.first().ok_or("missing 2D output times")?;
    let mut days: Vec<f64> = times.iter().map(|t| (t - start) as f64 / 86400.0).collect();
    days[0] = -0.0;
    prototype_with_days(times, &days, step_seconds, areas)
}

/// Add the native fixed-step computation and DSS time axes to a DW comparison file.
pub fn prototype_fixed_step_series(
    bundle: &Bundle,
    times: &[time::Instant],
    step_seconds: &[f32],
    areas: &[AreaSeries<'_>],
) -> Result<ResultsTree, String> {
    fixed_step_series(bundle, times, step_seconds, areas, -0.0)
}

pub fn fixed_step_series(
    bundle: &Bundle,
    times: &[time::Instant],
    step_seconds: &[f32],
    areas: &[AreaSeries<'_>],
    initial_day: f64,
) -> Result<ResultsTree, String> {
    let (&start, &end) = times
        .first()
        .zip(times.last())
        .ok_or("missing 2D output times")?;
    let step = time::parse_interval(&bundle.summary.plan.computation_interval)?;
    if step_seconds.iter().any(|seconds| *seconds != step as f32) {
        return Err("fixed-step 2D output received variable computation steps".into());
    }
    let comp_times = time::axis(start, end, step)?;
    let comp_days = time::fixed_step_days(comp_times.len(), step, initial_day);
    let days = times
        .iter()
        .map(|t| {
            let elapsed = t - start;
            if elapsed < 0 || elapsed % step != 0 {
                return Err(format!("2D output instant {t} is off the computation grid"));
            }
            comp_days
                .get((elapsed / step) as usize)
                .copied()
                .ok_or_else(|| format!("2D output instant {t} is beyond the computation window"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut tree = prototype_with_days(times, &days, step_seconds, areas)?;
    tree.datasets.push(f64_dataset(
        &format!("{COMPUTATION_GLOBAL}/Time"),
        &[comp_times.len() as u64],
        &comp_days,
        Vec::new(),
    ));
    let stamps = comp_times
        .iter()
        .map(|&t| time::stamp_ms(t))
        .collect::<Vec<_>>();
    tree.datasets.push(string_dataset(
        &format!("{COMPUTATION_GLOBAL}/Time Date Stamp (ms)"),
        22,
        &stamps,
        true,
    ));

    let intervals = DssIntervals::read(bundle, step)?;
    for (block, interval) in [
        (DSS_HYDROGRAPH, intervals.hydrograph_seconds),
        (DSS_PROFILE, intervals.profile_seconds),
    ] {
        let stride = usize::try_from(interval / step).map_err(|e| e.to_string())?;
        let block_times = comp_times
            .iter()
            .step_by(stride)
            .copied()
            .collect::<Vec<_>>();
        let block_days = comp_days
            .iter()
            .step_by(stride)
            .copied()
            .collect::<Vec<_>>();
        let root = format!("{UNSTEADY}/Output/Output Blocks/{block}");
        tree.group(
            &root,
            vec![attr_str_array("Output Block Name", 32, &[1], &[block])],
        );
        series_time_axes(
            &mut tree,
            &format!("{root}/Unsteady Time Series"),
            &block_times,
            &block_days,
            &vec![step as f32; block_times.len()],
        )?;
    }
    Ok(tree)
}

fn prototype_with_days(
    times: &[time::Instant],
    days: &[f64],
    step_seconds: &[f32],
    areas: &[AreaSeries<'_>],
) -> Result<ResultsTree, String> {
    if times.windows(2).any(|w| w[0] >= w[1]) || times.len() != step_seconds.len() {
        return Err("inconsistent 2D time axes".into());
    }
    let mut tree = ResultsTree::default();
    tree.group(
        UNSTEADY,
        vec![
            attr_str(PRODUCER_ATTR, PRODUCER),
            attr_str(
                NOT_COMPUTED_ATTR,
                "experimental 2D output: summaries, BC lines, diagnostics and volume accounting",
            ),
        ],
    );
    tree.group(
        &format!("{UNSTEADY}/Summary"),
        vec![attr_str(
            "Solution",
            "Experimental DW results for comparison",
        )],
    );
    series_time_axes(&mut tree, BASE_TS, times, days, step_seconds)?;
    let area_names = areas
        .iter()
        .map(|area| area.name.to_owned())
        .collect::<Vec<_>>();
    tree.datasets.push(string_dataset(
        &format!("{UNSTEADY}/Geometry Info/2D Area(s)"),
        64,
        &area_names,
        false,
    ));

    let mut names = BTreeSet::new();
    for area in areas {
        if area.name.is_empty() || area.name.contains('/') || !names.insert(area.name) {
            return Err(format!("invalid or duplicate 2D area name {:?}", area.name));
        }
        let root = format!("{BASE_TS}/2D Flow Areas/{}", area.name);
        if times.len().checked_mul(area.cell_count) != Some(area.water_surface.len())
            || times.len().checked_mul(area.face_count) != Some(area.face_velocity.len())
        {
            return Err(format!("{root}: incorrect 2D result array size"));
        }
        let mut stage_attrs = spatial_attrs("Water Surface", "Cells", "Scalar", "ft");
        let mut vel_attrs = spatial_attrs("Velocity", "Faces", "Normal", "ft/s");
        let finite_max = |v: &[f32]| v.iter().copied().filter(|x| x.is_finite()).reduce(f32::max);
        if let Some(value) = finite_max(area.water_surface) {
            stage_attrs.push(attr_f32("Maximum Value of Data Set", value));
        }
        if let Some(value) = finite_max(area.face_velocity) {
            vel_attrs.push(attr_f32("Maximum Value of Data Set", value));
        }
        tree.datasets.push(f32_dataset(
            &format!("{root}/Water Surface"),
            &[times.len() as u64, area.cell_count as u64],
            area.water_surface,
            stage_attrs,
        ));
        tree.datasets.push(f32_dataset(
            &format!("{root}/Face Velocity"),
            &[times.len() as u64, area.face_count as u64],
            area.face_velocity,
            vel_attrs,
        ));
    }
    Ok(tree)
}

fn series_time_axes(
    tree: &mut ResultsTree,
    root: &str,
    times: &[time::Instant],
    days: &[f64],
    step_seconds: &[f32],
) -> Result<(), String> {
    let row_count = i32::try_from(times.len()).map_err(|_| "too many 2D output rows")?;
    let shape = [row_count as u64];
    tree.datasets.push(f64_dataset(
        &format!("{root}/Time"),
        &shape,
        days,
        vec![
            attr_i32_array("Number of actual Time Steps", &[row_count]),
            attr_str("Time", "days"),
        ],
    ));
    tree.datasets.push(f32_dataset(
        &format!("{root}/Time Step"),
        &shape,
        step_seconds,
        vec![attr_str("Time Step", "Seconds")],
    ));
    let stamps: Vec<_> = times.iter().map(|&t| time::stamp(t)).collect();
    let stamps_ms: Vec<_> = times.iter().map(|&t| time::stamp_ms(t)).collect();
    tree.datasets.push(string_dataset(
        &format!("{root}/Time Date Stamp"),
        19,
        &stamps,
        true,
    ));
    tree.datasets.push(string_dataset(
        &format!("{root}/Time Date Stamp (ms)"),
        22,
        &stamps_ms,
        true,
    ));
    Ok(())
}

/// Append `Cell Cumulative Precipitation Depth` (inches, base-output rows by all cells, ghost
/// cells zero) in the native 7.0.2 attribute set.
pub fn add_cumulative_precipitation(
    tree: &mut ResultsTree,
    area: &str,
    rows: usize,
    cells: usize,
    depth_inches: &[f32],
) -> Result<(), String> {
    add_cumulative_depth(
        tree,
        area,
        rows,
        cells,
        depth_inches,
        "Cumulative Precipitation Depth",
        false,
    )
}

/// Write `Cell Cumulative Excess Depth` and `Cell Cumulative Infiltration Depth` (inches,
/// rows x all cells) for an area with curve-number infiltration. Nothing when both are empty.
pub fn add_cumulative_losses(
    tree: &mut ResultsTree,
    area: &str,
    rows: usize,
    cells: usize,
    infiltration_inches: &[f32],
    excess_inches: &[f32],
) -> Result<(), String> {
    if infiltration_inches.is_empty() && excess_inches.is_empty() {
        return Ok(());
    }
    for (name, values) in [
        ("Cumulative Excess Depth", excess_inches),
        ("Cumulative Infiltration Depth", infiltration_inches),
    ] {
        add_cumulative_depth(tree, area, rows, cells, values, name, true)?;
    }
    Ok(())
}

/// A per-cell cumulative depth series in inches. Native marks the loss series (not the
/// rainfall) `Can Interpolate = False`.
fn add_cumulative_depth(
    tree: &mut ResultsTree,
    area: &str,
    rows: usize,
    cells: usize,
    depth_inches: &[f32],
    name: &str,
    loss_series: bool,
) -> Result<(), String> {
    if rows.checked_mul(cells) != Some(depth_inches.len()) {
        return Err(format!("{area}: incorrect {name} size"));
    }
    let finite = || depth_inches.iter().copied().filter(|x| x.is_finite());
    let mut attrs = Vec::new();
    if loss_series {
        attrs.push(attr_str("Can Interpolate", "False"));
    }
    attrs.extend([
        attr_str("Can Plot", "True"),
        attr_str("Columns", "Cell"),
        attr_str("Coverage", "Average"),
        attr_str("Location", "Cell"),
    ]);
    if let Some(value) = finite().reduce(f32::max) {
        attrs.push(attr_f32("Maximum Value of Data Set", value));
    }
    if let Some(value) = finite().reduce(f32::min) {
        attrs.push(attr_f32("Minimum Value of Data Set", value));
    }
    attrs.extend([
        attr_str("Name", name),
        attr_str("Orientation", "Scalar"),
        attr_str("Rows", "Time"),
        attr_str("Units", "in"),
    ]);
    tree.datasets.push(f32_dataset(
        &format!("{BASE_TS}/2D Flow Areas/{area}/Cell {name}"),
        &[rows as u64, cells as u64],
        depth_inches,
        attrs,
    ));
    Ok(())
}

fn spatial_attrs(
    name: &str,
    location: &str,
    orientation: &str,
    units: &str,
) -> Vec<fast_unsteady_h5::Attr> {
    vec![
        attr_str("Can Interpolate", "True"),
        attr_str("Can Plot", "True"),
        attr_str("Columns", location),
        attr_str("Coverage", "Wet"),
        attr_str("Location", location),
        attr_str("Name", name),
        attr_str("Orientation", orientation),
        attr_str("Rows", "Times"),
        attr_str("Units", units),
    ]
}
