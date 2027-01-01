//! Startup restriction common to both rule sets. An internal flow boundary
//! occupies a physical cell even when its instantaneous discharge is zero.

use super::{AREAS, ATTRIBUTES, Bridge, MODE, ROOT, index};
use crate::{boundary, same_mesh, same_mesh_layout};
use fast_unsteady_bundle::{Bundle, hdf::H5};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
struct Owners {
    bridges: BTreeSet<String>,
    sources: BTreeSet<String>,
}

#[derive(Default)]
struct Decks(BTreeMap<(usize, usize), Owners>);

impl Decks {
    fn add(&mut self, area: usize, cell: usize, name: &str) {
        self.0
            .entry((area, cell))
            .or_default()
            .bridges
            .insert(name.into());
    }

    fn mark(&mut self, area: usize, cell: usize, source: impl FnOnce() -> String) {
        if let Some(owners) = self.0.get_mut(&(area, cell)) {
            owners.sources.insert(source());
        }
    }

    fn detail(self, areas: &[Vec<String>]) -> Option<String> {
        let mut rows = Vec::new();
        for ((area, cell), owners) in self.0 {
            if !owners.sources.is_empty() {
                let names = owners
                    .bridges
                    .iter()
                    .map(|s| format!("{s:?}"))
                    .collect::<Vec<_>>();
                let sources = owners.sources.into_iter().collect::<Vec<_>>();
                rows.push(format!(
                    "area {:?}, cell {cell}: {} — {}",
                    areas[area][0],
                    names.join(", "),
                    sources.join(", ")
                ));
            }
        }
        (!rows.is_empty()).then(|| {
            format!(
                "A 2D bridge deck cannot share a cell with an internal flow boundary. \
                 Conflicting 2DBR Cells (zero-based), bridges and sources:\n- {}",
                rows.join("\n- ")
            )
        })
    }

    fn resolved(bridges: &[Bridge]) -> Self {
        let mut decks = Self::default();
        for bridge in bridges {
            for member in &bridge.deck {
                decks.add(bridge.area, member.cell, &bridge.name);
            }
        }
        decks
    }

    // In preflight, a bad rating table or an unrelated layout failure must
    // not obscure the owners of an otherwise readable stored deck.
    fn stored(h: &H5, areas: &[Vec<String>]) -> Result<Self, String> {
        let path = "Geometry/Structures/2DBR Cells";
        let rows = h.compound_strings(ATTRIBUTES, &["Type", "Mode", "US SA/2D", "Connection"])?;
        let counts = h.compound_number(AREAS, "Cell Count")?;
        let ids = h.compound_number(path, "Structure ID")?;
        let meshes = h.compound_number(path, "Mesh ID")?;
        let cells = h.compound_number(path, "Cell Index")?;
        let mut decks = Self::default();
        for ((id, mesh), cell) in ids.into_iter().zip(meshes).zip(cells) {
            if let Some(row) = index(id, rows.len()).map(|i| &rows[i])
                && row[0] == "Connection"
                && row[1] == MODE
                && let Some(area) = index(mesh, areas.len())
                && areas[area][0] == row[2]
                && let Some(cell) = index(cell, counts[area] as usize)
            {
                decks.add(area, cell, &row[3]);
            }
        }
        Ok(decks)
    }
}

/// Check without constructing a hydraulic model. In older files the reader
/// derives the deck. Leave failures to derive it to the normal layout diagnostic.
pub(crate) fn precheck(
    bundle: &Bundle,
    conditions: &[[String; 3]],
) -> Result<Option<String>, String> {
    let connections = same_mesh::internal_flow_connections(&bundle.h5)?;
    if conditions.is_empty() && connections.is_empty() {
        return Ok(None);
    }
    let areas = bundle.h5.compound_strings(AREAS, &["Name"])?;
    let decks = if bundle.h5.exists("Geometry/Structures/2DBR Cells")? {
        Decks::stored(&bundle.h5, &areas)?
    } else {
        let Ok(bridges) = Bridge::read_all(bundle) else {
            return Ok(None);
        };
        Decks::resolved(&bridges)
    };
    collisions(bundle, decks, &areas, conditions, connections)
}

pub(crate) fn check(bundle: &Bundle, bridges: &[Bridge]) -> Result<Option<String>, String> {
    let areas = bundle.h5.compound_strings(AREAS, &["Name"])?;
    collisions(
        bundle,
        Decks::resolved(bridges),
        &areas,
        &boundary::internal_conditions(bundle)?,
        same_mesh::internal_flow_connections(&bundle.h5)?,
    )
}

fn collisions(
    bundle: &Bundle,
    mut decks: Decks,
    areas: &[Vec<String>],
    conditions: &[[String; 3]],
    connections: Vec<(usize, String, String)>,
) -> Result<Option<String>, String> {
    let area_id = |name: &str| areas.iter().position(|a| a[0] == name);
    boundary::internal_flow_cells(bundle, conditions, |area, cell, line| {
        if let Some(area) = area_id(area) {
            decks.mark(area, cell, || format!("internal flow line {line:?}"));
        }
    })?;

    if !connections.is_empty() {
        let bytes = std::fs::read(&bundle.summary.execution_sidecar.path)
            .map_err(|e| format!("execution sidecar: {e}"))?;
        let text = String::from_utf8_lossy(&bytes);
        let lines: Vec<_> = text.lines().collect();
        let mut links = BTreeMap::new();
        for (id, area, name) in connections {
            let Some(area) = area_id(&area) else {
                continue;
            };
            // An unreadable side list is rejected by the layout reader. Still
            // check independent endpoints and every other connection.
            if let Ok(cells) = same_mesh_layout::boundary_cells(&lines, &name) {
                for cell in cells {
                    decks.mark(area, cell, || format!("SA/2D connection {name:?}"));
                }
            }
            links.insert(id, (area, name));
        }
        endpoints(&bundle.h5, &links, &mut decks)?;
    }
    Ok(decks.detail(areas))
}

// In a same-mesh connection both ends resolve to the same area. A remote
// endpoint can lie outside *both* side lists, even when it is the inlet.
fn endpoints(
    h: &H5,
    links: &BTreeMap<usize, (usize, String)>,
    decks: &mut Decks,
) -> Result<(), String> {
    for (folder, kind, id_field) in [
        ("Gate Groups/Openings", "gate", "Opening ID"),
        ("Culvert Groups/Barrels", "culvert", "Barrel ID"),
    ] {
        let base = format!("{ROOT}/{folder}");
        let attrs = format!("{base}/Attributes");
        let mut owners = Vec::new();
        let mut names = Vec::new();
        if h.exists(&attrs)? {
            owners = h.compound_number(&attrs, "Structure ID")?;
            if h.has_compound_member(&attrs, "Name")? {
                names = h.compound_strings(&attrs, &["Name"])?;
            }
        }
        for side in ["Upstream", "Downstream"] {
            let path = format!("{base}/{side} Cells");
            if !h.exists(&path)? {
                continue;
            }
            let ids = h
                .has_compound_member(&path, "Structure ID")?
                .then(|| h.compound_number(&path, "Structure ID"))
                .transpose()?;
            let openings = h.compound_number(&path, id_field)?;
            let cells = h.compound_number(&path, "Cell Index")?;
            for (i, (opening, cell)) in openings.into_iter().zip(cells).enumerate() {
                let owner = index(opening, owners.len()).map(|k| owners[k]);
                let id = ids
                    .as_ref()
                    .map(|ids| ids[i])
                    .or(owner)
                    .ok_or_else(|| format!("{path}: missing structure for row {i}"))?;
                if let Some((area, connection)) =
                    index(id, usize::MAX).and_then(|id| links.get(&id))
                    && let Some(cell) = index(cell, usize::MAX)
                {
                    decks.mark(*area, cell, || {
                        let name = index(opening, names.len())
                            .filter(|_| owner == Some(id))
                            .map_or_else(
                                || format!("#{opening}"),
                                |k| format!("{:?}", names[k][0]),
                            );
                        format!("SA/2D connection {connection:?} {kind} {name} ({side})")
                    });
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_same_physical_cell_conflicts_and_all_owners_survive() {
        let areas = vec![vec!["West".into()], vec!["East".into()]];
        let mut decks = Decks::default();
        decks.add(0, 12, "Second");
        decks.add(0, 12, "First");
        decks.mark(1, 12, || "other area".into());
        decks.mark(0, 11, || "approach".into());
        assert!(decks.detail(&areas).is_none());

        let mut decks = Decks::default();
        decks.add(0, 12, "Second");
        decks.add(0, 12, "First");
        decks.add(0, 0, "First");
        for cell in [12, 0, 12] {
            decks.mark(0, cell, || "line".into());
        }
        decks.mark(0, 12, || "gate".into());
        let detail = decks.detail(&areas).unwrap();
        assert_eq!(
            detail.lines().skip(1).collect::<Vec<_>>(),
            [
                r#"- area "West", cell 0: "First" — line"#,
                r#"- area "West", cell 12: "First", "Second" — gate, line"#,
            ]
        );
    }
}
