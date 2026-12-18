//! Tabulated discharge for connections between two level pools.

use crate::hdf::H5;

const GEOMETRY: &str = "Geometry/Structures/Attributes";
const IBC: &str = "Geometry/GeomPreprocess/IBC_CON/IBCTYP";

/// Two rated river crossings, two reach-to-pool laterals and two rated pool pairs.
/// The solver binds the corresponding native internal boundary and rating entries.
pub fn compound_river_storage_supported(h: &H5) -> Result<bool, String> {
    if h.shape(GEOMETRY)?.as_deref() != Some(&[6])
        || h.shape("Geometry/Storage Areas/Attributes")?.as_deref() != Some(&[4])
        || h.i32_array(IBC)?.1 != [9, 9, 5, 3, 3, 5]
    {
        return Ok(false);
    }
    let kinds = h.compound_strings(
        GEOMETRY,
        &["Type", "Mode", "US Type", "DS Type", "Weir Shape"],
    )?;
    let [
        culvert,
        lateral_culvert,
        lateral_weir,
        bridge,
        first_pool,
        second_pool,
    ] = kinds.as_slice()
    else {
        return Ok(false);
    };
    let lateral = ["Lateral", "Weir/Gate/Culverts", "XS", "SA", "Broad Crested"];
    let pool = [
        "Connection",
        "Weir/Gate/Culverts",
        "SA",
        "SA",
        "Broad Crested",
    ];
    Ok(culvert[0] == "Culvert"
        && culvert[2..4] == ["XS", "XS"]
        && bridge[0] == "Bridge"
        && bridge[2..4] == ["XS", "XS"]
        && lateral_culvert == &lateral
        && lateral_weir == &lateral
        && first_pool == &pool
        && second_pool == &pool
        && h.compound_number(GEOMETRY, "Culvert Groups")? == [1.0, 1.0, 0.0, 0.0, 1.0, 1.0]
        && h.compound_number(GEOMETRY, "Culverts Flap Gates")? == [0.0; 6]
        && h.compound_number(GEOMETRY, "Gate Groups")? == [0.0; 6]
        && h.compound_number(GEOMETRY, "Use RC Family")? == [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
        && h.compound_number(GEOMETRY, "Use 2D for Overflow")? == [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
        && h.compound_number(GEOMETRY, "Pilot Flow")?
            .iter()
            .all(|&v| v.is_nan() || v == 0.0))
}

/// A prescribed gated connection between two pools, alongside one inline structure.
/// The solver checks the control and dry-connection limits before writing results.
pub fn inline_with_gated_pair(h: &H5) -> Result<bool, String> {
    // Two authored structures can also be internal to a 2D mesh and have no 1D boundary table.
    if h.shape(GEOMETRY)?.as_deref() != Some(&[2]) || !h.exists(IBC)? {
        return Ok(false);
    }
    let types = h.i32_array(IBC)?.1;
    if types != [8, 2] {
        return Ok(false);
    }
    let kinds = h.compound_strings(
        GEOMETRY,
        &["Type", "Mode", "US Type", "DS Type", "Weir Shape"],
    )?;
    let [inline, connection] = kinds.as_slice() else {
        return Ok(false);
    };
    Ok(inline[0] == "Inline"
        && connection
            == &[
                "Connection",
                "Weir/Gate/Culverts",
                "SA",
                "SA",
                "Broad Crested",
            ]
        && h.compound_number(GEOMETRY, "Gate Groups")? == [1.0, 1.0]
        && h.compound_number(GEOMETRY, "Culvert Groups")? == [0.0, 0.0]
        && h.compound_number(GEOMETRY, "Use 2D for Overflow")? == [0.0, 0.0])
}

/// Identifies supported pool connections, optionally following a lateral link.
pub fn supported(h: &H5) -> Result<bool, String> {
    let Some(shape) = h.shape(GEOMETRY)? else {
        return Ok(false);
    };
    if shape.first().copied().unwrap_or(0) == 0 {
        return Ok(false);
    }
    let kinds = h.compound_strings(
        GEOMETRY,
        &["Type", "Mode", "US Type", "DS Type", "Weir Shape"],
    )?;
    let first = usize::from(kinds[0][0] == "Lateral");
    if first == kinds.len()
        || (first != 0 && !crate::lateral_weir::supported(h)?)
        || kinds[first..].iter().any(|k| {
            k[0] != "Connection"
                || k[1] != "Weir/Gate/Culverts"
                || k[2] != "SA"
                || k[3] != "SA"
                || k[4] != "Broad Crested"
        })
    {
        return Ok(false);
    }
    let culverts = h.compound_number(GEOMETRY, "Culvert Groups")?;
    let flap = h.compound_number(GEOMETRY, "Culverts Flap Gates")?;
    let gates = h.compound_number(GEOMETRY, "Gate Groups")?;
    let overflow_2d = h.compound_number(GEOMETRY, "Use 2D for Overflow")?;
    let family = h.compound_number(GEOMETRY, "Use RC Family")?;
    let pilot = h.compound_number(GEOMETRY, "Pilot Flow")?;
    let (_, ibc_types) = h.i32_array(IBC)?;
    let flap_connections = flap[first..].iter().filter(|&&v| v != 0.0).count();
    Ok(ibc_types.len() == kinds.len()
        && ibc_types.iter().filter(|&&kind| kind == 3).count() == first
        && ibc_types.iter().filter(|&&kind| kind == 8).count() == flap_connections
        && ibc_types.iter().filter(|&&kind| kind == 9).count()
            == kinds.len() - first - flap_connections
        && (first..kinds.len()).all(|i| {
            ((culverts[i] == 0.0 && flap[i] == 0.0)
                || (culverts[i] == 1.0 && matches!(flap[i], 0.0 | 1.0 | 2.0)))
                && gates[i] == 0.0
                && overflow_2d[i] == 0.0
                && family[i] == 1.0
                && (pilot[i].is_nan() || pilot[i] == 0.0)
        }))
}

#[cfg(test)]
mod tests {
    use super::{GEOMETRY, H5, inline_with_gated_pair};
    use fast_unsteady_h5::{File, build::i32_dataset, write_new};

    #[test]
    fn two_structures_without_1d_boundaries_are_not_a_gated_pool_pair() {
        // Only the existence and shape of the structure table are needed for this check.
        let file = File {
            group_attrs: ["Geometry", "Geometry/Structures"]
                .into_iter()
                .map(|path| (path.into(), Vec::new()))
                .collect(),
            datasets: vec![i32_dataset(GEOMETRY, &[2], &[0, 0], Vec::new())],
            ..Default::default()
        };
        let path = std::env::temp_dir().join(format!("fu-pool-pair-{}.hdf", std::process::id()));
        write_new(&file, &path).expect("write scratch HDF");
        let found = inline_with_gated_pair(&H5::open(&path).expect("open scratch HDF"));
        std::fs::remove_file(path).expect("remove scratch HDF");
        assert_eq!(found, Ok(false));
    }
}
