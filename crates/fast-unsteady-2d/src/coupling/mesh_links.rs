//! Geometry-completed inputs for DW connections with two mesh sides.

use super::STRUCTURES;
use crate::geometry::{FlowArea, Geometry};
use fast_unsteady_bundle::hdf::H5;
use std::collections::BTreeSet;

const IBC: &str = "Geometry/GeomPreprocess/IBC_CON";

/// Validate 2D connections. Returns `true` when at least one connection exists and every
/// connection joins two different meshes; those route through the mesh link run.
pub(super) fn check(
    h: &H5,
    geometry: &Geometry,
    attributes: &[Vec<String>],
) -> Result<bool, String> {
    let mut links = attributes.iter().enumerate().filter(|(_, item)| {
        item[0] == "Connection"
            && item[1] == "Weir/Gate/Culverts"
            && item[2] == "2D"
            && item[4] == "2D"
    });
    let Some(first) = links.next() else {
        return Ok(false);
    };
    let path = format!("{STRUCTURES}/Default Weir Connectivity");
    if !h.exists(&path)? {
        return Err(format!(
            "{path}: requires the geometry-completed face-point map"
        ));
    }
    let tags = h.compound_strings(&path, &["HW/TW", "RS/FP"])?;
    let ids = h.compound_number(&path, "SID")?;
    let stations = h.compound_f32(&path, "Station")?;
    let node_ids = h.compound_number(&format!("{STRUCTURES}/Attributes"), "SNN ID")?;
    let mut nodes = Vec::new();
    if h.exists(&format!("{IBC}/IBCTYP"))? {
        let (type_shape, types) = h.i32_array(&format!("{IBC}/IBCTYP"))?;
        let (point_shape, pointers) = h.i32_array(&format!("{IBC}/snet_node_pt"))?;
        if type_shape.len() != 1 || type_shape != point_shape {
            return Err(format!("{IBC}: inconsistent boundary-node table lengths"));
        }
        nodes.extend(pointers.into_iter().zip(types));
    }

    let mut same_mesh = Vec::new();
    let mut two_mesh = Vec::new();
    for (id, item) in std::iter::once(first).chain(links) {
        let name = &item[7];
        let same_area = item[3] == item[5];
        let internal_nodes: Vec<_> = nodes
            .iter()
            .filter(|&&(node, _)| f64::from(node) == node_ids[id])
            .map(|&(_, kind)| kind)
            .collect();
        // Same-mesh structures have a schematic node but no IBC entry.
        if (same_area && !internal_nodes.is_empty()) || (!same_area && internal_nodes != [3]) {
            return Err(format!(
                "{name}: invalid IBC binding for the linked mesh areas"
            ));
        }
        let area = |side: &str| {
            geometry
                .areas
                .iter()
                .find(|area| area.name == side)
                .ok_or_else(|| format!("{name}: unknown mesh side {side:?}"))
        };
        let map = |side: &str, area: &FlowArea| -> Result<Vec<(usize, f32)>, String> {
            let rows = tags
                .iter()
                .zip(&ids)
                .zip(&stations)
                .filter(|&((tag, &sid), _)| sid == id as f64 && tag[0] == side)
                .map(|((tag, _), &station)| {
                    let point = tag[1]
                        .parse::<usize>()
                        .ok()
                        .filter(|&point| point < area.mesh.face_points.len())
                        .ok_or_else(|| format!("{name}: invalid {side} face-point {}", tag[1]))?;
                    Ok((point, station))
                })
                .collect::<Result<Vec<_>, String>>()?;
            check_edges(name, side, area, same_area, &rows)?;
            Ok(rows)
        };
        let headwater = map("HW", area(&item[3])?)?;
        let tailwater = map("TW", area(&item[5])?)?;
        if same_area {
            if headwater != tailwater {
                return Err(format!("{name}: same-mesh HW and TW face maps differ"));
            }
            same_mesh.push(format!("{name} ({} internal faces)", headwater.len() - 1));
        } else {
            two_mesh.push(format!(
                "{name} ({} HW and {} TW perimeter faces)",
                headwater.len() - 1,
                tailwater.len() - 1
            ));
        }
    }
    if !same_mesh.is_empty() {
        return Err(format!(
            "DW same-mesh connection routing is unsupported for {}",
            same_mesh.join(", ")
        ));
    }
    Ok(!two_mesh.is_empty())
}

fn check_edges(
    name: &str,
    side: &str,
    area: &FlowArea,
    same_area: bool,
    points: &[(usize, f32)],
) -> Result<(), String> {
    let edges: BTreeSet<_> = area
        .mesh
        .faces
        .iter()
        .enumerate()
        .filter(|&(index, _)| area.mesh.boundary_cell(index).is_none() == same_area)
        .map(|(_, face)| sorted_pair(face.points))
        .collect();
    if points.len() < 2
        || points.iter().any(|&(_, station)| !station.is_finite())
        || points.windows(2).any(|pair| {
            pair[1].1 < pair[0].1 || !edges.contains(&sorted_pair([pair[0].0, pair[1].0]))
        })
    {
        return Err(format!(
            "{name}: {side} requires an ordered native face-point map on {:?}",
            area.name
        ));
    }
    Ok(())
}

fn sorted_pair(mut pair: [usize; 2]) -> [usize; 2] {
    pair.sort_unstable();
    pair
}
