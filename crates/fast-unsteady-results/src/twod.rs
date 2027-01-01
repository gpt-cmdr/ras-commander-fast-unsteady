//! Native-layout WSE and face velocity output for 2D development runs.

use crate::{
    BASE_SUMMARY, BASE_TS, COMPUTATION_GLOBAL, NOT_COMPUTED_ATTR, PRODUCER, PRODUCER_ATTR,
    ResultsTree, UNSTEADY, time,
};
use fast_unsteady_bundle::Bundle;
use fast_unsteady_h5::build::{
    attr_f32, attr_i32, attr_i32_array, attr_str, attr_str_array, f32_dataset, f64_dataset,
    i32_dataset, string_dataset,
};
use std::collections::BTreeSet;

mod boundary;
mod bridge;
mod connection;
mod courant;
mod diagnostics;
mod mesh_link;
mod reference;
mod rows;
mod series;
mod summary;
mod warmup;
pub use boundary::{BoundarySamples, BoundarySeries, add_boundary_lines, boundary_dataset_names};
pub use bridge::{BRIDGE_VARIABLES, BridgeSample, BridgeSeries, add_2d_bridges};
pub use connection::{PoolGeometry, PoolResult, PoolSample, PoolVolume, add_pool_connection};
pub use courant::{
    CourantAxes, RowCourant, add_courant, add_face_courant_summary, courant_step_series,
};
pub use diagnostics::{AreaIteration, AreaIterations, add_iterations, add_iterations_at};
pub use mesh_link::{
    BreachRow, MeshLinkGeometry, MeshLinkSample, add_area_volume_attributes, add_mesh_link,
    add_same_mesh_connection,
};
pub use reference::{
    LINE_COLUMNS, LineColumn, ReferenceLineSeries, ReferencePointSeries, add_reference_lines,
    add_reference_points, wrote_reference_output,
};
pub use rows::BlockRows;
pub use series::{Extremes, SeriesValues, StreamedRows};
pub use summary::{
    AreaSummary, COMPUTE_MESSAGES_PATH, Extremum, add_area_summary, add_compute_messages,
    add_coupled_run_summary, add_independent_run_summary, add_restarted_area_summary,
    add_run_summary,
};

pub use warmup::{prepend_base_rows, warmup_days};

pub struct AreaSeries<'a> {
    pub name: &'a str,
    pub cell_count: usize,
    pub face_count: usize,
    pub water_surface: SeriesValues<'a>,
    pub face_velocity: SeriesValues<'a>,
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
    pub fn read(
        bundle: &Bundle,
        computation: impl Into<time::StepInterval>,
    ) -> Result<Self, String> {
        let computation = computation.into();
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
            if !computation.divides(interval) {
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
    let end = *times.last().ok_or("missing 2D output times")?;
    fixed_step_series_through(bundle, times, step_seconds, areas, initial_day, end)
}

/// Build a fixed-step series with computation and DSS samples through the requested end.
pub fn fixed_step_series_through(
    bundle: &Bundle,
    times: &[time::Instant],
    step_seconds: &[f32],
    areas: &[AreaSeries<'_>],
    initial_day: f64,
    computation_end: time::Instant,
) -> Result<ResultsTree, String> {
    let &start = times.first().ok_or("missing 2D output times")?;
    let step = time::StepInterval::parse(&bundle.summary.plan.computation_interval)?;
    if step_seconds
        .iter()
        .any(|seconds| *seconds != step.seconds() as f32)
    {
        return Err("fixed-step 2D output received variable computation steps".into());
    }
    let span = computation_end - start;
    if span < 0 || !step.divides(span) {
        return Err(format!(
            "window of {span} s is not a multiple of the {step} s interval"
        ));
    }
    let steps = 0..=step.steps_in(span);
    let comp_days = time::fixed_step_days(steps.clone().count(), step.seconds(), initial_day);
    let days = times
        .iter()
        .map(|t| {
            let elapsed = t - start;
            if elapsed < 0 || !step.divides(elapsed) {
                return Err(format!("2D output instant {t} is off the computation grid"));
            }
            comp_days
                .get(step.steps_in(elapsed) as usize)
                .copied()
                .ok_or_else(|| format!("2D output instant {t} is beyond the computation window"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut tree = prototype_with_days(times, &days, step_seconds, areas)?;
    tree.datasets.push(f64_dataset(
        &format!("{COMPUTATION_GLOBAL}/Time"),
        &[comp_days.len() as u64],
        &comp_days,
        Vec::new(),
    ));
    let stamps = steps
        .map(|k| step.stamp_ms(start, k * step.ticks()))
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
        let stride = usize::try_from(step.steps_in(interval)).map_err(|e| e.to_string())?;
        let block_times = (0..=span / interval)
            .map(|k| start + k * interval)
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
            &vec![step.seconds() as f32; block_times.len()],
        )?;
    }
    Ok(tree)
}

/// The Base Output series of the combined warm-up rows, on their own clock ([`warmup_days`]).
pub fn warmup_series(
    times: &[time::Instant],
    days: &[f64],
    step_seconds: &[f32],
    areas: &[AreaSeries<'_>],
) -> Result<ResultsTree, String> {
    prototype_with_days(times, days, step_seconds, areas)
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
        if !area.water_surface.has_shape(times.len(), area.cell_count)
            || !area.face_velocity.has_shape(times.len(), area.face_count)
        {
            return Err(format!("{root}: incorrect 2D result array size"));
        }
        let mut stage_attrs = spatial_attrs("Water Surface", "Cells", "Scalar", "ft");
        let mut vel_attrs = spatial_attrs("Velocity", "Faces", "Normal", "ft/s");
        if let Some(value) = area.water_surface.extremes().max {
            stage_attrs.push(attr_f32("Maximum Value of Data Set", value));
        }
        if let Some(value) = area.face_velocity.extremes().max {
            vel_attrs.push(attr_f32("Maximum Value of Data Set", value));
        }
        area.water_surface.push(
            &mut tree,
            format!("{root}/Water Surface"),
            times.len(),
            area.cell_count,
            stage_attrs,
        );
        area.face_velocity.push(
            &mut tree,
            format!("{root}/Face Velocity"),
            times.len(),
            area.face_count,
            vel_attrs,
        );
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
pub fn add_cumulative_precipitation<'a>(
    tree: &mut ResultsTree,
    area: &str,
    rows: usize,
    cells: usize,
    depth_inches: impl Into<SeriesValues<'a>>,
) -> Result<(), String> {
    add_cumulative_depth(
        tree,
        area,
        rows,
        cells,
        depth_inches.into(),
        "Cumulative Precipitation Depth",
        false,
    )
}

/// Write `Cell Cumulative Excess Depth` and `Cell Cumulative Infiltration Depth` (inches,
/// rows x all cells) for an area with curve-number infiltration. Nothing when both are empty.
pub fn add_cumulative_losses<'a>(
    tree: &mut ResultsTree,
    area: &str,
    rows: usize,
    cells: usize,
    infiltration_inches: impl Into<SeriesValues<'a>>,
    excess_inches: impl Into<SeriesValues<'a>>,
) -> Result<(), String> {
    let (infiltration_inches, excess_inches) = (infiltration_inches.into(), excess_inches.into());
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

/// Append base-output cumulative percolation depth in inches for deficit-and-constant.
pub fn add_cumulative_percolation<'a>(
    tree: &mut ResultsTree,
    area: &str,
    rows: usize,
    cells: usize,
    depth_inches: impl Into<SeriesValues<'a>>,
) -> Result<(), String> {
    add_cumulative_depth(
        tree,
        area,
        rows,
        cells,
        depth_inches.into(),
        "Cumulative Percolation Depth",
        true,
    )
}

/// Append base-output cumulative evapotranspiration depth in inches: the water taken from standing
/// water, not from the soil.
pub fn add_cumulative_evapotranspiration<'a>(
    tree: &mut ResultsTree,
    area: &str,
    rows: usize,
    cells: usize,
    depth_inches: impl Into<SeriesValues<'a>>,
) -> Result<(), String> {
    add_cumulative_depth(
        tree,
        area,
        rows,
        cells,
        depth_inches.into(),
        "Cumulative Evapotranspiration Depth",
        true,
    )
}

/// A per-cell cumulative depth series in inches. Native marks the loss series (not the
/// rainfall) `Can Interpolate = False`.
fn add_cumulative_depth(
    tree: &mut ResultsTree,
    area: &str,
    rows: usize,
    cells: usize,
    depth_inches: SeriesValues<'_>,
    name: &str,
    loss_series: bool,
) -> Result<(), String> {
    if !depth_inches.has_shape(rows, cells) {
        return Err(format!("{area}: incorrect {name} size"));
    }
    let extremes = depth_inches.extremes();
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
    if let Some(value) = extremes.max {
        attrs.push(attr_f32("Maximum Value of Data Set", value));
    }
    if let Some(value) = extremes.min {
        attrs.push(attr_f32("Minimum Value of Data Set", value));
    }
    attrs.extend([
        attr_str("Name", name),
        attr_str("Orientation", "Scalar"),
        attr_str("Rows", "Time"),
        attr_str("Units", "in"),
    ]);
    depth_inches.push(
        tree,
        format!("{BASE_TS}/2D Flow Areas/{area}/Cell {name}"),
        rows,
        cells,
        attrs,
    );
    Ok(())
}

/// Append the `Face Flow` series (cfs, base-output rows by faces) in the native 7.0.2
/// attribute set: dataset name `Face Flow`, attribute `Name` `Flow`, normal orientation, and a
/// NaN `Maximum Value of Data Set` (native does not compute it for this series).
pub fn add_face_flow<'a>(
    tree: &mut ResultsTree,
    area: &str,
    rows: usize,
    faces: usize,
    flow_cfs: impl Into<SeriesValues<'a>>,
) -> Result<(), String> {
    add_face_series(
        tree,
        area,
        "Face Flow",
        "Flow",
        "Normal",
        "cfs",
        rows,
        faces,
        flow_cfs.into(),
    )
}

/// Append the `Face Water Surface` series (ft, base-output rows by faces); attribute `Name`
/// `Face Water Surface`, scalar orientation, NaN `Maximum Value of Data Set`.
pub fn add_face_water_surface<'a>(
    tree: &mut ResultsTree,
    area: &str,
    rows: usize,
    faces: usize,
    stage_ft: impl Into<SeriesValues<'a>>,
) -> Result<(), String> {
    add_face_series(
        tree,
        area,
        "Face Water Surface",
        "Face Water Surface",
        "Scalar",
        "ft",
        rows,
        faces,
        stage_ft.into(),
    )
}

/// Append the `Face Shear Stress` series (lb/ft², base-output rows by faces); attribute `Name`
/// `Shear Stress`, normal orientation (signed with the face velocity), NaN
/// `Maximum Value of Data Set`, as HEC-RAS 7.0.2 writes it.
pub fn add_face_shear_stress<'a>(
    tree: &mut ResultsTree,
    area: &str,
    rows: usize,
    faces: usize,
    shear: impl Into<SeriesValues<'a>>,
) -> Result<(), String> {
    add_face_series(
        tree,
        area,
        "Face Shear Stress",
        "Shear Stress",
        "Normal",
        "lb/ft^2",
        rows,
        faces,
        shear.into(),
    )
}

/// Append the `Cell Water Surface Error` series (ft, base-output rows by all cells, ghost cells
/// zero) in the native HEC-RAS 7.0.2 attribute set: dataset name `Cell Water Surface Error`,
/// attribute `Name` `Water Surface Error`, scalar orientation, NaN `Maximum Value of Data Set`.
pub fn add_cell_water_surface_error<'a>(
    tree: &mut ResultsTree,
    area: &str,
    rows: usize,
    cells: usize,
    error_ft: impl Into<SeriesValues<'a>>,
) -> Result<(), String> {
    let values = error_ft.into();
    if !values.has_shape(rows, cells) {
        return Err(format!("{area}: incorrect Cell Water Surface Error size"));
    }
    let mut attrs = spatial_attrs("Water Surface Error", "Cells", "Scalar", "ft");
    attrs.push(attr_f32("Maximum Value of Data Set", f32::NAN));
    values.push(
        tree,
        format!("{BASE_TS}/2D Flow Areas/{area}/Cell Water Surface Error"),
        rows,
        cells,
        attrs,
    );
    Ok(())
}

/// Append the `Face Courant` series (dimensionless, base-output rows by faces) in the native
/// HEC-RAS 7.0.2 attribute set: dataset name `Face Courant`, attribute `Name` `Face Courant`,
/// normal orientation, NaN `Maximum Value of Data Set`, and no `Units` attribute.
pub fn add_face_courant<'a>(
    tree: &mut ResultsTree,
    area: &str,
    rows: usize,
    faces: usize,
    courant: impl Into<SeriesValues<'a>>,
) -> Result<(), String> {
    let values = courant.into();
    if !values.has_shape(rows, faces) {
        return Err(format!("{area}: incorrect Face Courant size"));
    }
    let attrs = vec![
        attr_str("Can Interpolate", "True"),
        attr_str("Can Plot", "True"),
        attr_str("Columns", "Faces"),
        attr_str("Coverage", "Wet"),
        attr_str("Location", "Faces"),
        attr_f32("Maximum Value of Data Set", f32::NAN),
        attr_str("Name", "Face Courant"),
        attr_str("Orientation", "Normal"),
        attr_str("Rows", "Times"),
    ];
    values.push(
        tree,
        format!("{BASE_TS}/2D Flow Areas/{area}/Face Courant"),
        rows,
        faces,
        attrs,
    );
    Ok(())
}

/// Whether `tree` answers the additional-output request `name` (any case) in every 2D area of the
/// base output block. A name without a writer is never written.
pub fn wrote_additional_output(tree: &ResultsTree, name: &str) -> bool {
    let wanted: &[&str] = match name.to_ascii_lowercase().as_str() {
        "face flow" => &["Face Flow"],
        "face water surface" => &["Face Water Surface"],
        "face shear stress" => &["Face Shear Stress"],
        "face eddy viscosity" => &[
            "Face Eddy Viscosity",
            "Cell Eddy Viscosity - Eddy Viscosity X",
            "Cell Eddy Viscosity - Eddy Viscosity Y",
        ],
        "cell velocity" => &["Cell Velocity - Velocity X", "Cell Velocity - Velocity Y"],
        "cell water surface error" => &["Cell Water Surface Error"],
        "face courant" => &["Face Courant"],
        _ => return false,
    };
    let prefix = format!("{BASE_TS}/2D Flow Areas/");
    let areas: Vec<&str> = tree
        .datasets
        .iter()
        .filter_map(|d| d.name.strip_prefix(&prefix)?.strip_suffix("/Water Surface"))
        .filter(|area| !area.contains('/'))
        .collect();
    let has = |path: String| tree.datasets.iter().any(|d| d.name == path);
    !areas.is_empty()
        && areas.iter().all(|area| {
            wanted
                .iter()
                .all(|dataset| has(format!("{prefix}{area}/{dataset}")))
        })
}

#[allow(clippy::too_many_arguments)]
fn add_face_series(
    tree: &mut ResultsTree,
    area: &str,
    dataset: &str,
    name: &str,
    orientation: &str,
    units: &str,
    rows: usize,
    faces: usize,
    values: SeriesValues<'_>,
) -> Result<(), String> {
    if !values.has_shape(rows, faces) {
        return Err(format!("{area}: incorrect {dataset} size"));
    }
    let mut attrs = spatial_attrs(name, "Faces", orientation, units);
    attrs.push(attr_f32("Maximum Value of Data Set", f32::NAN));
    values.push(
        tree,
        format!("{BASE_TS}/2D Flow Areas/{area}/{dataset}"),
        rows,
        faces,
        attrs,
    );
    Ok(())
}

/// Write the three eddy-viscosity series of a plan with turbulence off: `Face Eddy Viscosity` and
/// `Cell Eddy Viscosity - Eddy Viscosity X` / `- Y`, all zeros (ft^2/s). The caller must have
/// established that the plan's turbulence formulation is `None`; nonzero values are not modeled.
pub fn add_eddy_viscosity_zeros(
    tree: &mut ResultsTree,
    area: &str,
    rows: usize,
    cells: usize,
    faces: usize,
) -> Result<(), String> {
    let zeros = |width| {
        rows.checked_mul(width)
            .map(|n| vec![0.0; n])
            .ok_or_else(|| format!("{area}: eddy viscosity size overflows"))
    };
    let face = zeros(faces)?;
    let cell = zeros(cells)?;
    add_eddy_viscosity_series(
        tree,
        area,
        rows,
        cells,
        faces,
        [(&face).into(), (&cell).into(), (&cell).into()],
    )
}

/// The three zero fields may also be staged or dropped by a slim recorder.
pub fn add_eddy_viscosity_series(
    tree: &mut ResultsTree,
    area: &str,
    rows: usize,
    cells: usize,
    faces: usize,
    [face, x, y]: [SeriesValues<'_>; 3],
) -> Result<(), String> {
    if !face.has_shape(rows, faces) || !x.has_shape(rows, cells) || !y.has_shape(rows, cells) {
        return Err(format!("{area}: incorrect eddy viscosity size"));
    }
    let root = format!("{BASE_TS}/2D Flow Areas/{area}");
    let mut face_attrs = spatial_attrs("Eddy Viscosity", "Faces", "Scalar", "ft^2/s");
    face_attrs.push(attr_f32("Maximum Value of Data Set", f32::NAN));
    face.push(
        tree,
        format!("{root}/Face Eddy Viscosity"),
        rows,
        faces,
        face_attrs,
    );
    for (axis, index, values) in [("X", 1, x), ("Y", 2, y)] {
        let name = format!("Eddy Viscosity {axis}");
        let mut attrs = spatial_attrs(&name, "Cells", "Scalar", "ft^2/s");
        attrs.push(attr_str("Group", "Cell Eddy Viscosity"));
        attrs.push(attr_i32("Index", index));
        attrs.push(attr_f32("Maximum Value of Data Set", f32::NAN));
        values.push(
            tree,
            format!("{root}/Cell Eddy Viscosity - Eddy Viscosity {axis}"),
            rows,
            cells,
            attrs,
        );
    }
    Ok(())
}

/// Append `Cell Velocity - Velocity X` and `- Velocity Y` (ft/s, base-output rows by all cells)
/// in the native 7.0.2 attribute set.
pub fn add_cell_velocity<'a>(
    tree: &mut ResultsTree,
    area: &str,
    rows: usize,
    cells: usize,
    x: impl Into<SeriesValues<'a>>,
    y: impl Into<SeriesValues<'a>>,
) -> Result<(), String> {
    for (axis, index, values) in [("X", 1, x.into()), ("Y", 2, y.into())] {
        if !values.has_shape(rows, cells) {
            return Err(format!("{area}: incorrect Cell Velocity {axis} size"));
        }
        let name = format!("Velocity {axis}");
        let mut attrs = spatial_attrs(&name, "Cells", "Scalar", "ft/s");
        attrs.push(attr_str("Group", "Cell Velocity"));
        attrs.push(attr_i32("Index", index));
        attrs.push(attr_f32("Maximum Value of Data Set", f32::NAN));
        values.push(
            tree,
            format!("{BASE_TS}/2D Flow Areas/{area}/Cell Velocity - {name}"),
            rows,
            cells,
            attrs,
        );
    }
    Ok(())
}

/// Write the summary `Maximum Face Shear Stress` (2 x faces) as HEC-RAS 7.0.2 does: zeros for
/// every face, whatever the flow. This reproduces the native file and is not a usable maximum.
pub fn add_summary_maximum_face_shear_zeros(
    tree: &mut ResultsTree,
    area: &str,
    faces: usize,
) -> Result<(), String> {
    tree.datasets.push(f32_dataset(
        &format!("{BASE_SUMMARY}/2D Flow Areas/{area}/Maximum Face Shear Stress"),
        &[2, faces as u64],
        &vec![0.0; 2 * faces],
        vec![
            attr_f32("Max Time", 0.0),
            attr_f32("Max Value", 0.0),
            attr_f32("Min Time", 0.0),
            attr_f32("Min Value", 0.0),
            attr_str_array("Rows Variables", 16, &[2], &["Shear Stress", "Time"]),
            attr_str_array("Units", 16, &[2], &["PSF", "days"]),
        ],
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

#[cfg(test)]
mod face_series_tests {
    use super::*;

    fn text(dataset: &fast_unsteady_h5::Dataset, name: &str) -> Option<String> {
        use fast_unsteady_h5::writer::Values;
        dataset
            .attrs
            .iter()
            .find(|a| a.name == name)
            .and_then(|a| match &a.values {
                Values::Bytes(b) => String::from_utf8(b.clone()).ok(),
                _ => None,
            })
    }

    #[test]
    fn face_flow_carries_the_native_attribute_set() {
        let mut tree = ResultsTree::default();
        add_face_flow(&mut tree, "Area", 2, 3, &[0.0, 1.0, -2.0, 3.0, 4.0, 5.0]).unwrap();
        let [dataset] = &tree.datasets[..] else {
            panic!("expected one dataset")
        };
        assert!(dataset.name.ends_with("/2D Flow Areas/Area/Face Flow"));
        assert_eq!(dataset.shape.as_deref(), Some(&[2, 3][..]));
        assert_eq!(text(dataset, "Name").as_deref(), Some("Flow"));
        assert_eq!(text(dataset, "Orientation").as_deref(), Some("Normal"));
        assert_eq!(text(dataset, "Units").as_deref(), Some("cfs"));
        assert_eq!(text(dataset, "Location").as_deref(), Some("Faces"));
        assert!(
            dataset
                .attrs
                .iter()
                .any(|a| a.name == "Maximum Value of Data Set")
        );
    }

    #[test]
    fn face_water_surface_is_a_scalar_in_feet() {
        let mut tree = ResultsTree::default();
        add_face_water_surface(&mut tree, "Area", 1, 2, &[10.0, 11.0]).unwrap();
        let dataset = &tree.datasets[0];
        assert!(dataset.name.ends_with("/Area/Face Water Surface"));
        assert_eq!(text(dataset, "Orientation").as_deref(), Some("Scalar"));
        assert_eq!(text(dataset, "Units").as_deref(), Some("ft"));
    }

    #[test]
    fn cumulative_percolation_uses_base_output_cells_and_inches() {
        let mut tree = ResultsTree::default();
        add_cumulative_percolation(&mut tree, "Area", 2, 2, &[0.0, 0.0, 0.25, 0.0]).unwrap();
        let [dataset] = &tree.datasets[..] else {
            panic!("expected one dataset")
        };
        assert_eq!(
            dataset.name,
            format!("{BASE_TS}/2D Flow Areas/Area/Cell Cumulative Percolation Depth")
        );
        assert_eq!(dataset.shape.as_deref(), Some(&[2, 2][..]));
        assert_eq!(text(dataset, "Can Interpolate").as_deref(), Some("False"));
        assert_eq!(text(dataset, "Units").as_deref(), Some("in"));
    }

    #[test]
    fn eddy_viscosity_is_three_zero_datasets_with_the_native_names() {
        let mut tree = ResultsTree::default();
        add_eddy_viscosity_zeros(&mut tree, "Area", 2, 3, 4).unwrap();
        let names: Vec<_> = tree.datasets.iter().map(|d| d.name.as_str()).collect();
        assert_eq!(names.len(), 3);
        assert!(names[0].ends_with("/Area/Face Eddy Viscosity"));
        assert!(names[1].ends_with("/Area/Cell Eddy Viscosity - Eddy Viscosity X"));
        assert!(names[2].ends_with("/Area/Cell Eddy Viscosity - Eddy Viscosity Y"));
        assert_eq!(tree.datasets[0].shape.as_deref(), Some(&[2, 4][..]));
        assert_eq!(tree.datasets[1].shape.as_deref(), Some(&[2, 3][..]));
        assert!(tree.datasets.iter().all(|d| d.data.iter().all(|&b| b == 0)));
        assert_eq!(
            text(&tree.datasets[0], "Name").as_deref(),
            Some("Eddy Viscosity")
        );
        assert_eq!(
            text(&tree.datasets[2], "Group").as_deref(),
            Some("Cell Eddy Viscosity")
        );
        assert_eq!(text(&tree.datasets[2], "Units").as_deref(), Some("ft^2/s"));
    }

    #[test]
    fn summary_maximum_face_shear_is_two_rows_of_zeros() {
        let mut tree = ResultsTree::default();
        add_summary_maximum_face_shear_zeros(&mut tree, "Area", 5).unwrap();
        let dataset = &tree.datasets[0];
        assert!(
            dataset
                .name
                .ends_with("/Summary Output/2D Flow Areas/Area/Maximum Face Shear Stress")
        );
        assert_eq!(dataset.shape.as_deref(), Some(&[2, 5][..]));
        assert!(dataset.data.iter().all(|&b| b == 0));
        let required = [
            "Max Time",
            "Max Value",
            "Min Time",
            "Min Value",
            "Rows Variables",
            "Units",
        ];
        for name in required {
            assert!(dataset.attrs.iter().any(|a| a.name == name), "{name}");
        }
    }

    #[test]
    fn cell_velocity_is_an_x_and_a_y_dataset_with_the_native_names() {
        let mut tree = ResultsTree::default();
        add_cell_velocity(&mut tree, "Area", 2, 3, &[1.0; 6], &[2.0; 6]).unwrap();
        let [x, y] = &tree.datasets[..] else {
            panic!("expected two datasets")
        };
        assert!(x.name.ends_with("/Area/Cell Velocity - Velocity X"));
        assert!(y.name.ends_with("/Area/Cell Velocity - Velocity Y"));
        assert_eq!(text(x, "Name").as_deref(), Some("Velocity X"));
        assert_eq!(text(y, "Group").as_deref(), Some("Cell Velocity"));
        assert_eq!(text(y, "Units").as_deref(), Some("ft/s"));
        assert_eq!(x.shape.as_deref(), Some(&[2, 3][..]));
        assert!(add_cell_velocity(&mut tree, "Area", 2, 3, &[1.0; 5], &[2.0; 6]).is_err());
    }

    #[test]
    fn a_wrong_size_is_an_error_not_a_short_dataset() {
        let mut tree = ResultsTree::default();
        assert!(add_face_flow(&mut tree, "Area", 2, 3, &[0.0; 5]).is_err());
        assert!(add_cell_water_surface_error(&mut tree, "Area", 2, 3, &[0.0; 5]).is_err());
        assert!(add_face_courant(&mut tree, "Area", 2, 3, &[0.0; 5]).is_err());
        assert!(tree.datasets.is_empty());
    }

    #[test]
    fn cell_water_surface_error_and_face_courant_carry_native_attributes() {
        let mut tree = ResultsTree::default();
        // Need Water Surface dataset so wrote_additional_output recognizes the area.
        tree.datasets.push(f32_dataset(
            &format!("{BASE_TS}/2D Flow Areas/Area/Water Surface"),
            &[2, 3],
            &[10.0; 6],
            Vec::new(),
        ));
        add_cell_water_surface_error(&mut tree, "Area", 2, 3, &[0.0, 0.0, 0.0, -0.01, 0.02, 0.0])
            .unwrap();
        add_face_courant(&mut tree, "Area", 2, 4, &[0.0; 8]).unwrap();
        let err_ds = &tree.datasets[1];
        let cfl_ds = &tree.datasets[2];
        assert_eq!(
            err_ds.name,
            format!("{BASE_TS}/2D Flow Areas/Area/Cell Water Surface Error")
        );
        assert_eq!(err_ds.shape.as_deref(), Some(&[2, 3][..]));
        assert_eq!(text(err_ds, "Name").as_deref(), Some("Water Surface Error"));
        assert_eq!(text(err_ds, "Location").as_deref(), Some("Cells"));
        assert_eq!(text(err_ds, "Columns").as_deref(), Some("Cells"));
        assert_eq!(text(err_ds, "Orientation").as_deref(), Some("Scalar"));
        assert_eq!(text(err_ds, "Units").as_deref(), Some("ft"));
        assert!(
            err_ds
                .attrs
                .iter()
                .any(|a| a.name == "Maximum Value of Data Set")
        );

        assert_eq!(
            cfl_ds.name,
            format!("{BASE_TS}/2D Flow Areas/Area/Face Courant")
        );
        assert_eq!(cfl_ds.shape.as_deref(), Some(&[2, 4][..]));
        assert_eq!(text(cfl_ds, "Name").as_deref(), Some("Face Courant"));
        assert_eq!(text(cfl_ds, "Location").as_deref(), Some("Faces"));
        assert_eq!(text(cfl_ds, "Columns").as_deref(), Some("Faces"));
        assert_eq!(text(cfl_ds, "Orientation").as_deref(), Some("Normal"));
        assert!(text(cfl_ds, "Units").is_none());
        assert!(
            cfl_ds
                .attrs
                .iter()
                .any(|a| a.name == "Maximum Value of Data Set")
        );
        assert!(wrote_additional_output(&tree, "Cell Water Surface Error"));
        assert!(wrote_additional_output(&tree, "face courant"));
        assert!(!wrote_additional_output(&tree, "Face Flow"));
    }
}
