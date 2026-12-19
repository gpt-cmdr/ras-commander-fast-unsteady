//! FD-side binding of the storage-area pools of a lateral-coupled layout: a reach whose lateral
//! weirs reach one or more 2D flow areas and, beside them, storage-area pools.
//!
//! The compiled storage elements list the pools and the 2D areas together, in geometry order
//! (BaldEagle g06: 190, 193, 194, 195, 255, LockHaven); each pool has its own skyline row and
//! each area a zero row. A lateral's receiver (`NLSCON`) is the negated one-based element. No
//! reach end may attach to a storage element: the pools are reached only through 1D lateral
//! weirs, which the regular lateral-weir reader binds, and the areas only through the mesh
//! laterals.

use crate::Refusal;
use fast_unsteady_bundle::hdf::H5;

const STRUCTURES: &str = "Geometry/Structures/Attributes";
const AREAS: &str = "Geometry/2D Flow Areas/Attributes";
const POOLS: &str = "Geometry/Storage Areas/Attributes";
const STORAGE: &str = "Geometry/GeomPreprocess/Storage Areas";
const IBC: &str = "Geometry/GeomPreprocess/IBC_CON";
const KEY: &str = "network.mesh_coupling";

pub(super) struct CoupledPools {
    /// Each pool's skyline row, in `Geometry/Storage Areas` order.
    pub(super) pool_rows: Vec<i32>,
    /// Structure rows of the 1D lateral weirs into pools.
    pub(super) laterals: Vec<usize>,
}

/// The pools of a lateral-coupled bundle, or `None` when it has none. `rows` is the compiled
/// skyline row of each storage element (`IROWZSA`).
pub(super) fn read(hdf: &H5, rows: &[i32]) -> Result<Option<CoupledPools>, Refusal> {
    let pools = if hdf.exists(POOLS)? {
        hdf.compound_strings(POOLS, &["Name"])?
    } else {
        Vec::new()
    };
    if pools.is_empty() {
        return Ok(None);
    }
    let unsupported = |detail: &str| Refusal::unsupported(KEY, detail, "P4C");
    let areas = hdf.compound_strings(AREAS, &["Name"])?;
    let positive = rows.iter().filter(|&&row| row > 0).count();
    let zero = rows.iter().filter(|&&row| row == 0).count();
    if areas.is_empty()
        || rows.len() != pools.len() + areas.len()
        || positive != pools.len()
        || zero != areas.len()
    {
        return Err(unsupported(
            "storage elements do not give each pool a skyline row and each 2D area a zero row",
        ));
    }
    let (_, reach_counts) = hdf.i32_array(&format!("{STORAGE}/NSAC"))?;
    if reach_counts.len() != rows.len() || reach_counts.iter().any(|&count| count != 0) {
        return Err(unsupported(
            "a reach end attaches to a storage element in a lateral-coupled layout",
        ));
    }
    if !hdf.exists(STRUCTURES)? {
        return Err(unsupported("pools without lateral structures"));
    }
    let geometry = hdf.compound_strings(STRUCTURES, &["Type", "DS Type", "DS SA/2D"])?;
    let (_, kinds) = hdf.i32_array(&format!("{IBC}/IBCTYP"))?;
    let (_, receivers) = hdf.i32_array(&format!("{IBC}/NLSCON"))?;
    if kinds.len() != geometry.len() || receivers.len() != geometry.len() {
        return Err(Refusal::invalid(
            "inconsistent lateral-coupled structure arrays",
        ));
    }
    let mut elements: Vec<Option<usize>> = vec![None; pools.len()];
    let mut laterals = Vec::new();
    for (id, row) in geometry.iter().enumerate() {
        if row[0] != "Lateral" || row[1] != "SA" {
            continue;
        }
        let pool = pools
            .iter()
            .position(|pool| pool[0] == row[2])
            .ok_or_else(|| Refusal::invalid("unknown lateral storage receiver"))?;
        let element = receivers[id]
            .checked_neg()
            .and_then(|element| usize::try_from(element).ok())
            .and_then(|element| element.checked_sub(1))
            .filter(|&element| kinds[id] == 3 && rows.get(element).is_some_and(|&r| r > 0))
            .ok_or_else(|| Refusal::invalid("mismatched lateral storage receiver"))?;
        if elements[pool].is_some_and(|known| known != element) {
            return Err(Refusal::invalid(
                "laterals into one pool name different storage elements",
            ));
        }
        elements[pool] = Some(element);
        if !fast_unsteady_bundle::lateral_weir::supported_at(hdf, id)? {
            return Err(unsupported("unsupported 1D lateral weir to a storage area"));
        }
        laterals.push(id);
    }
    let Some(elements) = elements.into_iter().collect::<Option<Vec<_>>>() else {
        return Err(unsupported("a pool has no supported lateral connection"));
    };
    Ok(Some(CoupledPools {
        pool_rows: elements.into_iter().map(|element| rows[element]).collect(),
        laterals,
    }))
}
