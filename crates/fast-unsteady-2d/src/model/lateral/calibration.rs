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
    let sidecar =
        std::fs::read(&bundle.summary.boundary_sidecar.path).map_err(|e| e.to_string())?;
    let factor = dry_region_roughness_factor_bytes(&sidecar)?;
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
        let roughness = vec![factor; rows * count];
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

/// The `Flow Roughness Factor` written for every dry calibration region: `1.0`, which is exact
/// only while the plan's flow and seasonal roughness switches are both off. With a flow-roughness
/// table enabled, a dry region (`Q_out = 0`) takes `f(0)`, which need not be `1.0` (Full Momentum
/// episode 45 uses `f(0) = 4.0`), and a seasonal factor scales it again; neither is modelled, so an
/// enabled, absent, duplicated, or unreadable switch fails the output instead of writing `1.0`.
fn dry_region_roughness_factor_bytes(sidecar: &[u8]) -> Result<f32, String> {
    crate::model::roughness_switches_inactive_bytes(sidecar)
        .map_err(|e| format!("dry calibration region roughness factor: {e}"))?;
    Ok(1.0)
}

#[cfg(test)]
fn dry_region_roughness_factor(sidecar: &str) -> Result<f32, String> {
    dry_region_roughness_factor_bytes(sidecar.as_bytes())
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

#[cfg(test)]
mod tests {
    use super::{dry_region_roughness_factor, dry_region_roughness_factor_bytes};
    use fast_unsteady_bundle::sidecar::{
        FLOW_ROUGHNESS_KEY, ROUGHNESS_FLAG_TITLE, SEASONAL_ROUGHNESS_KEY,
    };

    fn sidecar(switches: &str) -> String {
        format!("HEC-RAS 7.0.2 October 2026\n{ROUGHNESS_FLAG_TITLE}\n{switches}\n")
    }

    #[test]
    fn dry_region_factor_is_one_only_with_switches_off() {
        assert_eq!(
            dry_region_roughness_factor(&sidecar("       F       F")),
            Ok(1.0)
        );
    }

    #[test]
    fn dry_region_factor_refuses_enabled_switches() {
        for (switches, key) in [
            ("       T       F", FLOW_ROUGHNESS_KEY),
            ("       F       T", SEASONAL_ROUGHNESS_KEY),
            ("       T       T", FLOW_ROUGHNESS_KEY),
        ] {
            let err = dry_region_roughness_factor(&sidecar(switches))
                .expect_err(&format!("{switches:?} must not write 1.0"));
            assert!(err.contains(key), "{switches:?}: {err}");
        }
    }

    #[test]
    fn dry_region_factor_refuses_duplicate_absent_and_non_ascii_switch_but_tolerates_unrelated_non_utf8()
     {
        let duplicate = format!(
            "{}{ROUGHNESS_FLAG_TITLE}\n       T       T\n",
            sidecar("       F       F")
        );
        assert!(dry_region_roughness_factor(&duplicate).is_err());
        assert!(dry_region_roughness_factor("HEC-RAS 7.0.2 October 2026\n").is_err());

        let mut ok_bytes = b"HEC-RAS 7.0.2 October 2026\nProject \xff\n".to_vec();
        ok_bytes
            .extend_from_slice(format!("{ROUGHNESS_FLAG_TITLE}\n       F       F\n").as_bytes());
        assert_eq!(dry_region_roughness_factor_bytes(&ok_bytes), Ok(1.0));

        let mut bad_bytes = b"HEC-RAS 7.0.2 October 2026\n".to_vec();
        bad_bytes.extend_from_slice(format!("{ROUGHNESS_FLAG_TITLE}\n       F       ").as_bytes());
        bad_bytes.push(0xff);
        bad_bytes.push(b'\n');
        assert!(dry_region_roughness_factor_bytes(&bad_bytes).is_err());
    }
}
