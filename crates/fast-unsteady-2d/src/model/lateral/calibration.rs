//! Result series for calibration regions in a dry coupled mesh.

use super::{LateralCoupledModel, LateralCoupledOutput};
use fast_unsteady_bundle::Bundle;
use fast_unsteady_h5::build::{attr_str, f32_dataset};
use fast_unsteady_results::ResultsTree;

const LAND_COVER: &str = "Geometry/Land Cover (Manning's n)";

pub(super) fn write_dry_regions(
    model: &LateralCoupledModel,
    bundle: &Bundle,
    output: &LateralCoupledOutput,
    blocks: &[String],
    tree: &mut ResultsTree,
) -> Result<(), String> {
    let attributes = format!("{LAND_COVER}/Attributes");
    if !bundle.h5.exists(&attributes)? {
        return Ok(());
    }
    let region_names = bundle.h5.compound_strings(&attributes, &["2D Area Name"])?;
    if region_names.is_empty() {
        return Ok(());
    }
    let area = &model.mesh.geometry.areas[0];
    let results = &output.mesh.areas[0];
    let volume = results.volume_accounting;
    if volume.flux_in != 0.0
        || volume.flux_out != 0.0
        || volume.volume_start != 0.0
        || volume.volume_end != 0.0
        || region_names.iter().any(|name| name[0] != area.name)
    {
        return Err("coupled calibration output requires a dry mesh in every region".into());
    }
    let membership = format!("{LAND_COVER}/Internal Cells");
    let regions = bundle.h5.compound_number(&membership, "Region ID")?;
    let cells = bundle.h5.compound_number(&membership, "Cell Index")?;
    let count = region_names.len();
    let mesh = &area.mesh;
    let mut minimum = vec![f32::INFINITY; count];
    for (region, cell) in regions.into_iter().zip(cells) {
        let region = index(region, count)?;
        let cell = index(cell, mesh.physical_cell_count)?;
        minimum[region] = minimum[region].min(mesh.cells[cell].minimum_elevation);
    }
    if minimum.iter().any(|stage| !stage.is_finite()) {
        return Err("dry calibration region has no physical cells".into());
    }
    let mut row_counts = [output.mesh.times.len(), 0];
    row_counts[1] = output
        .mesh
        .computation_times
        .len()
        .div_ceil((model.hydrograph_seconds / model.mesh.base_step_seconds) as usize);
    for (block, rows) in blocks.iter().zip(row_counts) {
        let root = format!("{block}/Calibration Regions");
        tree.groups
            .push((root.clone(), vec![attr_str("Vol Accounting in", "acre-ft")]));
        let width = [rows as u64, count as u64];
        let zero = vec![0.0_f32; rows * count];
        let negative_zero = vec![-0.0_f32; rows * count];
        let mut internal = zero.clone();
        internal[..count].fill(-0.0);
        let roughness = vec![1.0_f32; rows * count];
        let stage = minimum.repeat(rows);
        for (name, units, values) in [
            ("Flow Roughness Factor", "-", &roughness),
            ("Inflow - Perimeter", "cfs", &zero),
            ("Net Inflow - Internal", "cfs", &internal),
            ("Net Inflow - Perimeter", "cfs", &negative_zero),
            ("Outflow - Perimeter", "cfs", &zero),
            ("Volume", "acre-ft", &zero),
            ("Volume Error", "acre-ft", &zero),
            ("WSE Avg", "ft", &stage),
            ("WSE Max", "ft", &stage),
            ("WSE Min", "ft", &stage),
        ] {
            tree.datasets.push(f32_dataset(
                &format!("{root}/{name}"),
                &width,
                values,
                vec![attr_str("Units", units)],
            ));
        }
    }
    Ok(())
}

fn index(value: f64, count: usize) -> Result<usize, String> {
    if value >= 0.0 && value < count as f64 && value.fract() == 0.0 {
        Ok(value as usize)
    } else {
        Err(format!(
            "calibration membership index {value} is out of range"
        ))
    }
}
