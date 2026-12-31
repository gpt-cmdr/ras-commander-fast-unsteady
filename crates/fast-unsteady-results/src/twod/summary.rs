//! End-of-run fields and spatial envelopes for a 2D flow area.

use super::{PoolVolume, ResultsTree};
use crate::{BASE_SUMMARY, PRODUCER, PRODUCER_ATTR, UNSTEADY, VolumeAccounting};
use fast_unsteady_h5::build::{
    attr_f32, attr_i32, attr_str, attr_str_array, f32_dataset, i32_dataset, string_dataset,
};
use fast_unsteady_h5::{Attr, Values};

/// Path of the compute-messages text dataset read by HEC-RAS and downstream QA probes.
pub const COMPUTE_MESSAGES_PATH: &str = "Results/Summary/Compute Messages (text)";

fn read_f32_attr(attrs: &[Attr], name: &str) -> Option<f32> {
    let attr = attrs.iter().find(|a| a.name == name)?;
    let Values::Bytes(bytes) = &attr.values else {
        return None;
    };
    let arr: [u8; 4] = bytes.as_slice().try_into().ok()?;
    Some(f32::from_le_bytes(arr))
}

fn format_accounting_f32(value: f32) -> String {
    if !value.is_finite() {
        return format!("{value}");
    }
    let clean = if value == 0.0 { 0.0 } else { value };
    if clean == 0.0 {
        "0.0000".to_owned()
    } else {
        format!("{clean}")
    }
}

/// Emit or update `Results/Summary/Compute Messages (text)` on 2D and coupled result trees.
///
/// Reads the final `Error` and `Error Percent` attributes from
/// `Results/Unsteady/Summary/Volume Accounting` so the logged percentage always matches the
/// HDF volume accounting group verbatim. Emits explicit `Fast Unsteady Producer` provenance
/// alongside standard completion lines (`Finished Unsteady Flow Simulation`, `Complete Process`).
pub fn add_compute_messages(tree: &mut ResultsTree) {
    let va_path = format!("{UNSTEADY}/Summary/Volume Accounting");
    let (error_af, error_pct) = tree
        .groups
        .iter()
        .rev()
        .find(|(path, _)| path == &va_path)
        .map(|(_, attrs)| {
            (
                read_f32_attr(attrs, "Error").unwrap_or(0.0),
                read_f32_attr(attrs, "Error Percent").unwrap_or(0.0),
            )
        })
        .unwrap_or((0.0, 0.0));

    let err_str = format_accounting_f32(error_af);
    let pct_str = format_accounting_f32(error_pct);

    if !tree
        .groups
        .iter()
        .any(|(path, _)| path == "Results/Summary")
    {
        tree.group("Results/Summary", Vec::new());
    }

    let existing = tree
        .datasets
        .iter()
        .position(|d| d.name == COMPUTE_MESSAGES_PATH)
        .map(|idx| {
            let ds = tree.datasets.remove(idx);
            let end = ds
                .data
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(ds.data.len());
            String::from_utf8_lossy(&ds.data[..end]).into_owned()
        });

    let msg = match existing {
        Some(mut text) => {
            if !text.is_empty() && !text.ends_with('\n') {
                text.push_str("\r\n");
            }
            if !text.contains(PRODUCER_ATTR) {
                text.push_str(&format!("{PRODUCER_ATTR}: {PRODUCER}\r\n"));
            }
            text.push_str(&format!(
                "Overall Volume Accounting Error in Acre Feet: {err_str}\r\n\
                 Overall Volume Accounting Error as percentage: {pct_str}\r\n\
                 Finished Unsteady Flow Simulation\r\n\
                 Complete Process\r\n"
            ));
            text
        }
        None => format!(
            "{PRODUCER_ATTR}: {PRODUCER}\r\n\
             2D Unsteady Flow Simulation (fast-unsteady)\r\n\
             Overall Volume Accounting Error in Acre Feet: {err_str}\r\n\
             Overall Volume Accounting Error as percentage: {pct_str}\r\n\
             Finished Unsteady Flow Simulation\r\n\
             Complete Process\r\n"
        ),
    };
    tree.datasets.push(string_dataset(
        COMPUTE_MESSAGES_PATH,
        msg.len().max(1) as u32,
        std::slice::from_ref(&msg),
        true,
    ));
}

/// Append the completed-run summary and native volume accounting attributes.
pub fn add_run_summary(tree: &mut ResultsTree, cores: i32, areas: &[(&str, VolumeAccounting)]) {
    add_coupled_run_summary(tree, cores, areas, None, 0.0);
}

pub fn add_coupled_run_summary(
    tree: &mut ResultsTree,
    cores: i32,
    areas: &[(&str, VolumeAccounting)],
    pool: Option<&PoolVolume>,
    max_wsel_error: f32,
) {
    write_summary(tree, cores, areas, pool, max_wsel_error, None);
}

/// Independent areas have no exchange. Native writes the area balance at both
/// summary paths and links each line into the shared boundary group on every clock.
pub fn add_independent_run_summary(
    tree: &mut ResultsTree,
    cores: i32,
    areas: &[(&str, VolumeAccounting)],
    max_wsel_error: f32,
    acres: f64,
) {
    for (area, volume) in areas {
        super::add_area_volume_attributes(
            tree,
            area,
            volume,
            [volume.flux_in, volume.flux_out, 0.0, 0.0],
        );
    }
    // Alias parents with no datasets of their own must be explicit groups.
    let mut parents = std::collections::BTreeSet::new();
    for dataset in &tree.datasets {
        if let Some((series, rest)) = dataset.name.split_once("/2D Flow Areas/")
            && let Some((_, name)) = rest.split_once("/Boundary Conditions/")
        {
            let parent = format!("{series}/Boundary Conditions");
            tree.hard_links
                .push((format!("{parent}/{name}"), dataset.name.clone()));
            parents.insert(parent);
        }
    }
    for parent in parents {
        tree.group(&parent, vec![]);
    }
    let blocks = format!("{UNSTEADY}/Output/Output Blocks");
    tree.hard_links.push((
        format!("{blocks}/Computation Block/2D Global/2D Area(s)"),
        format!("{UNSTEADY}/Geometry Info/2D Area(s)"),
    ));
    tree.hard_links.push((
        format!("{blocks}/DSS Hydrograph Output/Summary Output"),
        BASE_SUMMARY.to_owned(),
    ));
    write_summary(tree, cores, areas, None, max_wsel_error, Some(acres));
}

fn write_summary(
    tree: &mut ResultsTree,
    cores: i32,
    areas: &[(&str, VolumeAccounting)],
    pool: Option<&PoolVolume>,
    max_wsel_error: f32,
    independent_acres: Option<f64>,
) {
    let summary = format!("{UNSTEADY}/Summary");
    tree.groups.retain(|(path, _)| path != &summary);
    tree.group(
        &summary,
        vec![
            attr_str("Computation Time DSS", "00:00:00"),
            attr_str("Computation Time Total", "00:00:00"),
            attr_f32("Maximum WSEL Error", max_wsel_error),
            attr_i32("Maximum number of cores", cores.max(1)),
            attr_str("Run Time Window", "not recorded"),
            attr_str("Solution", "Unsteady Finished Successfully"),
            attr_f32("Time Solution Went Unstable", f32::NAN),
            attr_str("Time Stamp Solution Went Unstable", "Not Applicable"),
        ],
    );
    let root = format!("{summary}/Volume Accounting");
    let units = || attr_str("Vol Accounting in", "Acre Feet");
    let root_2d = format!("{root}/Volume Accounting 2D");
    tree.group(&root_2d, vec![units()]);
    let mut total = VolumeAccounting::default();
    // Plan precipitation excess: acre-feet summed over areas; inches from the summed volume and
    // the summed physical cell area (each area's acres = acre-feet * 12 / inches).
    let mut precip: Option<(f32, f64)> = None;
    // Include dry meshes in the plan depth, even if none of their cells received rain.
    let mean_inches = independent_acres.filter(|&a| a > 0.0).and_then(|acres| {
        let sum = areas
            .iter()
            .filter_map(|(_, v)| v.precipitation_excess.map(|v| v[0]))
            .reduce(|a, b| a + b)?;
        Some((f64::from(sum) * 12.0 / acres) as f32)
    });
    // For a mesh without a record, 7.0.2 leaves the inches field at the preceding
    // value (the plan mean before the first mesh). Its actual rain volume is zero.
    let mut last_inches = mean_inches;
    for (area, volume) in areas {
        total.error += volume.error;
        total.flux_in += volume.flux_in;
        total.flux_out += volume.flux_out;
        total.volume_start += volume.volume_start;
        total.volume_end += volume.volume_end;
        let mut attrs = vec![
            attr_f32("Cum Inflow", volume.flux_in),
            attr_f32("Cum Outflow", volume.flux_out),
            attr_f32("Error", volume.error),
            attr_f32("Error Percent", volume.error_percent),
        ];
        if let Some([acre_feet, inches]) = volume.precipitation_excess {
            attrs.push(attr_f32("Precip Excess (acre feet)", acre_feet));
            attrs.push(attr_f32("Precip Excess (inches)", inches));
            let acres = if inches > 0.0 {
                f64::from(acre_feet) * 12.0 / f64::from(inches)
            } else {
                0.0
            };
            let (sum, area_acres) = precip.get_or_insert((0.0, 0.0));
            *sum += acre_feet;
            *area_acres += acres;
            if independent_acres.is_some() {
                last_inches = Some(inches);
            }
        } else if let Some(inches) = last_inches {
            attrs.push(attr_f32("Precip Excess (acre feet)", 0.0));
            attrs.push(attr_f32("Precip Excess (inches)", inches));
        }
        attrs.extend([
            attr_f32("Vol Starting", volume.volume_start),
            attr_f32("Vol Ending", volume.volume_end),
            units(),
        ]);
        tree.group(&format!("{root_2d}/{area}"), attrs);
    }
    let available = total.volume_start + total.flux_in;
    let mut percent = match areas {
        [(_, volume)] => volume.error_percent,
        _ if available > 0.0 => (total.error / available).abs() * 100.0,
        _ => 0.0,
    };
    let acre_feet = |ft3: f64| (ft3 / 43_560.0) as f32;
    if let Some(pool) = pool {
        // Native rounds each reservoir volume to acre-feet before the system balance.
        let storage_start = acre_feet(pool.storage_start);
        let storage_end = acre_feet(pool.storage_end);
        let start = f64::from(storage_start) * 43_560.0 + pool.mesh_start;
        let end = f64::from(storage_end) * 43_560.0 + pool.mesh_end;
        let inflow = pool.external_inflow + pool.boundary_inflow;
        let net_flux = inflow - pool.boundary_outflow;
        let error = (end - start) - net_flux;
        total.error = acre_feet(error);
        total.flux_in = acre_feet(inflow);
        total.flux_out = acre_feet(pool.boundary_outflow);
        // Open native rule: DW BaldEagle p19 (p4a) matches the sum of the rounded storage and
        // mesh parts; SWE-ELM p19 (p4b) matches one rounding of the unrounded system volume
        // and differs by one float32 step in the ending volume with the DW form.
        if pool.sum_rounded_parts {
            total.volume_start = storage_start + acre_feet(pool.mesh_start);
            total.volume_end = storage_end + acre_feet(pool.mesh_end);
        } else {
            total.volume_start = acre_feet(pool.storage_start + pool.mesh_start);
            total.volume_end = acre_feet(pool.storage_end + pool.mesh_end);
        }
        // Water the pool gave up counts with the inflow, as in the 1D and 1D-2D percents.
        // Without a breach this is an assumption: no HEC-RAS result covers it yet.
        let release = (f64::from(storage_start) - f64::from(storage_end)).max(0.0);
        let available = pool.mesh_start + inflow + release * 43_560.0;
        percent = if available > 0.0 {
            (100.0 * (error / available).abs()) as f32
        } else {
            0.0
        };
    }
    let mut root_attrs = vec![
        attr_f32("Error", total.error),
        attr_f32("Error Percent", percent),
    ];
    if let Some((acre_feet, acres)) = precip {
        let inches = if let Some(mean) = mean_inches {
            mean
        } else if acres > 0.0 {
            (f64::from(acre_feet) * 12.0 / acres) as f32
        } else {
            0.0
        };
        root_attrs.push(attr_f32("Precipitation Excess (acre feet)", acre_feet));
        root_attrs.push(attr_f32("Precipitation Excess (inches)", inches));
    }
    root_attrs.extend([
        attr_f32("Total Boundary Flux of Water In", total.flux_in),
        attr_f32("Total Boundary Flux of Water Out", total.flux_out),
        attr_f32("Volume Starting", total.volume_start),
        attr_f32("Volume Ending", total.volume_end),
        units(),
    ]);
    tree.group(&root, root_attrs);
    let mut one_d = vec![
        units(),
        attr_f32("Diversions", -0.0),
        attr_f32("Groundwater", -0.0),
    ];
    one_d.extend(
        [
            "Flow DS Out",
            "Flow US In",
            "Hydro Lat",
            "Hydro SA",
            "Precip Excess (acre feet)",
            "Reach Final 1D",
            "Reach Start 1D",
            "SA Final",
            "SA Starting",
        ]
        .into_iter()
        .map(|name| {
            let value = match (pool, name) {
                (Some(p), "Hydro SA") => p.external_inflow,
                (Some(p), "SA Final") => p.storage_end,
                (Some(p), "SA Starting") => p.storage_start,
                _ => 0.0,
            };
            attr_f32(name, acre_feet(value))
        }),
    );
    if precip.is_some() {
        // Native 7.0.2 adds the inches field to the 1D group of a rain plan (BaldEagle p06).
        one_d.push(attr_f32("Precip Excess (inches)", 0.0));
    }
    tree.group(&format!("{root}/Volume Accounting 1D"), one_d);
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Extremum {
    pub value: f64,
    pub days: f32,
}

#[derive(Debug)]
pub struct AreaSummary {
    pub maximum_stage: Vec<Extremum>,
    pub minimum_stage: Vec<Extremum>,
    pub maximum_velocity: Vec<Extremum>,
    pub minimum_velocity: Vec<Extremum>,
    pub maximum_error: Vec<Extremum>,
    pub last_iteration: Vec<i32>,
    pub cumulative_iteration: Vec<i32>,
    pub starting_stage: [Vec<f32>; 2],
    pub starting_velocity: [Vec<f32>; 2],
}

impl AreaSummary {
    pub fn new(cells: usize, faces: usize) -> Self {
        Self {
            maximum_stage: vec![Extremum::default(); cells],
            minimum_stage: vec![Extremum::default(); cells],
            maximum_velocity: vec![Extremum::default(); faces],
            minimum_velocity: vec![Extremum::default(); faces],
            maximum_error: vec![Extremum::default(); cells],
            last_iteration: vec![0; cells],
            cumulative_iteration: vec![0; cells],
            starting_stage: [Vec::new(), Vec::new()],
            starting_velocity: [Vec::new(), Vec::new()],
        }
    }
}

pub fn add_area_summary(
    tree: &mut ResultsTree,
    area: &str,
    summary: &AreaSummary,
) -> Result<(), String> {
    area_summary(tree, area, summary, true)
}

/// A native restart omits the warmup and first-step comparison datasets.
pub fn add_restarted_area_summary(
    tree: &mut ResultsTree,
    area: &str,
    summary: &AreaSummary,
) -> Result<(), String> {
    area_summary(tree, area, summary, false)
}

fn area_summary(
    tree: &mut ResultsTree,
    area: &str,
    summary: &AreaSummary,
    starting_differences: bool,
) -> Result<(), String> {
    let root = format!("{BASE_SUMMARY}/2D Flow Areas/{area}");
    let cells = summary.maximum_stage.len();
    let faces = summary.maximum_velocity.len();
    if summary.minimum_stage.len() != cells
        || summary.maximum_error.len() != cells
        || summary.last_iteration.len() != cells
        || summary.cumulative_iteration.len() != cells
        || summary.minimum_velocity.len() != faces
        || (starting_differences
            && (summary.starting_stage.iter().any(|row| row.len() != cells)
                || summary
                    .starting_velocity
                    .iter()
                    .any(|row| row.len() != faces)))
    {
        return Err(format!("{root}: inconsistent 2D summary widths"));
    }

    for (name, extremes, mut attrs) in [
        (
            "Maximum Water Surface",
            &summary.maximum_stage,
            water_surface_attrs(),
        ),
        (
            "Minimum Water Surface",
            &summary.minimum_stage,
            water_surface_attrs(),
        ),
        (
            "Maximum Face Velocity",
            &summary.maximum_velocity,
            velocity_attrs("Face Velocity Maximum", "Velocity"),
        ),
        (
            "Minimum Face Velocity",
            &summary.minimum_velocity,
            velocity_attrs("Face Velocity Minimum", "velocity"),
        ),
        (
            "Cell Maximum Water Surface Error",
            &summary.maximum_error,
            error_attrs(),
        ),
    ] {
        let values: Vec<_> = extremes
            .iter()
            .map(|v| v.value as f32)
            .chain(extremes.iter().map(|v| v.days))
            .collect();
        let value_max = extremes
            .iter()
            .map(|v| v.value as f32)
            .reduce(f32::max)
            .unwrap_or(0.0);
        let value_min = extremes
            .iter()
            .map(|v| v.value as f32)
            .filter(|&v| !name.contains("Water Surface") || v != 0.0)
            .reduce(f32::min)
            .unwrap_or(0.0);
        let time_max = extremes
            .iter()
            .map(|v| v.days)
            .reduce(f32::max)
            .unwrap_or(0.0);
        attrs.push(attr_f32("Max Time", time_max));
        if matches!(name, "Maximum Water Surface" | "Minimum Water Surface") {
            attrs.push(attr_f32("Max Value", value_max));
        } else {
            attrs.push(attr_f32("Maximum Value of Data Set", value_max));
            attrs.push(attr_f32(
                "Minimum Value of Data Set",
                if name == "Cell Maximum Water Surface Error" {
                    0.0
                } else {
                    value_min
                },
            ));
        }
        if name != "Cell Maximum Water Surface Error" {
            // Water surface envelopes skip the ghost cells (value 0) in both Min Value and
            // Min Time. A never-wet cell keeps its time-0 starting stage, so BaldEagle p18,
            // whose dry cells start the envelope at time 0, reports Min Time 0.
            let time_min = extremes
                .iter()
                .filter(|v| name.contains("Velocity") || v.value as f32 != 0.0)
                .map(|v| v.days)
                .reduce(f32::min)
                .unwrap_or(0.0);
            attrs.push(attr_f32("Min Time", time_min));
            attrs.push(attr_f32("Min Value", value_min));
        }
        tree.datasets.push(f32_dataset(
            &format!("{root}/{name}"),
            &[2, extremes.len() as u64],
            &values,
            attrs,
        ));
    }

    if starting_differences {
        for (name, snapshots, units) in [
            ("WSE", &summary.starting_stage, "ft"),
            ("Velocity", &summary.starting_velocity, "ft/s"),
        ] {
            let [first, second] = snapshots;
            let values: Vec<_> = first
                .iter()
                .chain(second)
                .copied()
                .chain(first.iter().zip(second).map(|(a, b)| b - a))
                .collect();
            tree.datasets.push(f32_dataset(
                &format!("{root}/Starting Differences {name}"),
                &[3, first.len() as u64],
                &values,
                vec![
                    attr_str("Row0", &format!("Prior Profile {name}")),
                    attr_str("Row1", &format!("First Time Step {name}")),
                    attr_str("Row2", "Difference"),
                    attr_str("Units", units),
                ],
            ));
        }
    }
    tree.datasets.push(i32_dataset(
        &format!("{root}/Cell Last Iteration"),
        &[cells as u64],
        &summary.last_iteration,
        vec![attr_str(
            "Cell",
            "Number of times given cell is last cell to converge or it went to max iterations",
        )],
    ));
    let cumulative: Vec<_> = summary
        .cumulative_iteration
        .iter()
        .map(|&n| n as f32)
        .collect();
    let mut attrs = summary_attrs(
        "Cumulative Max Iterations",
        "Cells",
        "Iterations",
        false,
        true,
    );
    attrs.extend([
        attr_str("Cell", "Number of times given cell went to max iterations"),
        attr_f32(
            "Maximum Value of Data Set",
            cumulative.iter().copied().reduce(f32::max).unwrap_or(0.0),
        ),
        attr_f32(
            "Minimum Value of Data Set",
            cumulative.iter().copied().reduce(f32::min).unwrap_or(0.0),
        ),
    ]);
    tree.datasets.push(f32_dataset(
        &format!("{root}/Cell Cumulative Iteration"),
        &[cells as u64],
        &cumulative,
        attrs,
    ));
    let mut lookup: Vec<_> = summary
        .cumulative_iteration
        .iter()
        .enumerate()
        .filter(|(_, count)| **count != 0)
        .map(|(cell, &count)| [cell as i32, count])
        .collect();
    lookup.sort_by_key(|&[cell, count]| (std::cmp::Reverse(count), cell));
    let count = lookup.len();
    if count == 0 {
        lookup.push([-1, -1]);
    }
    tree.datasets.push(i32_dataset(
        &format!("{root}/Cell Cumulative Iter Lookup"),
        &[count.max(1) as u64, 2],
        lookup.as_flattened(),
        vec![
            attr_str("Column 1", "Cell Number"),
            attr_str("Column 2", "Cumulative number of Max Iterations"),
            attr_i32(
                "Number of different Cells that went to Maximum Iterations",
                count as i32,
            ),
        ],
    ));
    Ok(())
}

fn water_surface_attrs() -> Vec<Attr> {
    vec![
        attr_str_array("Rows Variables", 16, &[2], &["WSEL", "Time"]),
        attr_str_array("Units", 16, &[2], &["ft", "days"]),
    ]
}

fn velocity_attrs(name: &str, velocity: &str) -> Vec<Attr> {
    let mut attrs = summary_attrs(name, "Faces", "ft/s", true, false);
    attrs.extend([
        attr_str_array("Rows Variables", 16, &[2], &[velocity, "Time"]),
        attr_str_array("Units per row", 16, &[2], &["ft/s", "days"]),
    ]);
    attrs
}

fn error_attrs() -> Vec<Attr> {
    let mut attrs = summary_attrs("Water Surface Error Maximum", "Cells", "ft", false, true);
    attrs.extend([
        attr_str_array("Row Variables", 16, &[2], &["WSEL Error", "Time"]),
        attr_str_array("Units per row", 16, &[2], &["ft", "days"]),
    ]);
    attrs
}

fn summary_attrs(
    name: &str,
    location: &str,
    units: &str,
    interpolate: bool,
    plot: bool,
) -> Vec<Attr> {
    vec![
        attr_str(
            "Can Interpolate",
            if interpolate { "True" } else { "False" },
        ),
        attr_str("Can Plot", if plot { "True" } else { "False" }),
        attr_str("Coverage", "Average"),
        attr_str("Location", location),
        attr_str("Name", name),
        attr_str("Orientation", "Scalar"),
        attr_i32("Row", 0),
        attr_str("Units", units),
    ]
}

#[cfg(test)]
mod pool_tests {
    use super::*;
    use fast_unsteady_h5::Values;

    #[test]
    fn pool_error_percent_counts_only_positive_storage_release() {
        let acre_foot = 43_560.0;
        for (storage_end, mesh_end, expected_percent) in [(2.0, 6.0, 50.0_f32), (5.0, 3.0, 100.0)] {
            let mut tree = ResultsTree::default();
            let pool = PoolVolume {
                storage_start: 4.0 * acre_foot,
                storage_end: storage_end * acre_foot,
                external_inflow: acre_foot,
                mesh_start: acre_foot,
                mesh_end: mesh_end * acre_foot,
                ..Default::default()
            };
            add_coupled_run_summary(&mut tree, 1, &[], Some(&pool), 0.0);
            let path = format!("{UNSTEADY}/Summary/Volume Accounting");
            let (_, attrs) = tree.groups.iter().find(|(name, _)| name == &path).unwrap();
            for (name, expected) in [("Error", 2.0), ("Error Percent", expected_percent)] {
                let attr = attrs.iter().find(|attr| attr.name == name).unwrap();
                let Values::Bytes(bytes) = &attr.values else {
                    panic!("{name} must store a float32");
                };
                assert_eq!(bytes.as_slice(), expected.to_le_bytes());
            }
        }
    }

    #[test]
    fn compute_messages_emit_provenance_volume_error_and_completion() {
        let mut tree = ResultsTree::default();
        let volume = VolumeAccounting {
            error: 0.0125,
            error_percent: 0.0004,
            flux_in: 100.0,
            flux_out: 90.0,
            volume_start: 10.0,
            volume_end: 20.0125,
            ..VolumeAccounting::default()
        };
        add_run_summary(&mut tree, 1, &[("Area", volume)]);
        add_compute_messages(&mut tree);
        assert!(
            tree.groups
                .iter()
                .any(|(path, _)| path == "Results/Summary")
        );
        let ds = tree
            .datasets
            .iter()
            .find(|d| d.name == COMPUTE_MESSAGES_PATH)
            .expect("Compute Messages dataset");
        let text = String::from_utf8(ds.data.clone()).unwrap();
        assert!(text.contains(&format!("{PRODUCER_ATTR}: {PRODUCER}")));
        assert!(text.contains("Overall Volume Accounting Error as percentage: 0.0004"));
        assert!(text.contains("Finished Unsteady Flow Simulation"));
        assert!(text.contains("Complete Process"));
        let lower = text.to_ascii_lowercase();
        for forbidden in ["unstable", "negative depth", "fatal error", "not converge"] {
            assert!(
                !lower.contains(forbidden),
                "unexpected {forbidden} in {text}"
            );
        }
    }

    #[test]
    fn compute_messages_append_to_coupled_1d_messages_without_duplicating() {
        let mut tree = ResultsTree::default();
        tree.group("Results/Summary", Vec::new());
        let initial = format!("{PRODUCER}\r\n1D Unsteady Finite Difference Numerical Solution\r\n");
        tree.datasets.push(string_dataset(
            COMPUTE_MESSAGES_PATH,
            initial.len() as u32,
            std::slice::from_ref(&initial),
            true,
        ));
        let volume = VolumeAccounting {
            error: -0.0,
            error_percent: -0.0,
            ..VolumeAccounting::default()
        };
        add_run_summary(&mut tree, 1, &[("Area", volume)]);
        add_compute_messages(&mut tree);
        let matches: Vec<_> = tree
            .datasets
            .iter()
            .filter(|d| d.name == COMPUTE_MESSAGES_PATH)
            .collect();
        assert_eq!(matches.len(), 1);
        let text = String::from_utf8(matches[0].data.clone()).unwrap();
        assert!(text.contains("1D Unsteady Finite Difference Numerical Solution"));
        assert!(text.contains(&format!("{PRODUCER_ATTR}: {PRODUCER}")));
        assert!(text.contains("Overall Volume Accounting Error as percentage: 0.0000"));
        assert!(text.contains("Finished Unsteady Flow Simulation"));
        assert!(text.contains("Complete Process"));
    }
}
