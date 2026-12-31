//! Ordinary lateral-weir bundle classification.

use crate::hdf::H5;
use crate::ruleset::RuleSet;

const ATTR: &str = "Geometry/Structures/Attributes";

pub fn supported(h: &H5) -> Result<bool, String> {
    supported_first(h, false)
}

/// [`supported`], and also a first lateral that carries both gates and one culvert. The solver
/// admits that form only when the caller asks for it.
pub fn supported_gate_and_culvert(h: &H5) -> Result<bool, String> {
    supported_first(h, true)
}

fn supported_first(h: &H5, gate_and_culvert: bool) -> Result<bool, String> {
    if h.shape(ATTR)?.and_then(|s| s.first().copied()).unwrap_or(0) == 0 {
        return Ok(false);
    }
    let kinds = h.compound_strings(ATTR, &["Type", "Mode", "US Type", "DS Type", "Weir Shape"])?;
    let paired_inline = kinds.len() == 2 && kinds[1][0] == "Inline";
    if !paired_inline && kinds[1..].iter().any(|kind| kind[0] != "Connection") {
        return Ok(false);
    }
    let reference = StageReference::WaterSurface;
    supports_attributes(h, &kinds[0], 0, reference, paired_inline, gate_and_culvert)
}

pub fn supported_at(h: &H5, structure_id: usize) -> Result<bool, String> {
    if h.shape(ATTR)?.and_then(|s| s.first().copied()).unwrap_or(0) <= structure_id as u64 {
        return Ok(false);
    }
    let kinds = h.compound_strings(ATTR, &["Type", "Mode", "US Type", "DS Type", "Weir Shape"])?;
    let reference = StageReference::WaterSurface;
    supports_attributes(
        h,
        &kinds[structure_id],
        structure_id,
        reference,
        false,
        false,
    )
}

/// The routing mode of a storage-area connection that moves water in proportion to the storage
/// between its two pool levels.
pub const LINEAR_ROUTING: &str = "Linear Routing";

/// The structure rows of a storage-area network.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PoolNetwork {
    /// Lateral weirs into storage areas.
    pub laterals: Vec<usize>,
    /// Inline structures between two cross sections.
    pub inlines: Vec<usize>,
    /// Linear-routing connections between two storage areas.
    pub links: Vec<usize>,
    /// Weir and culvert connections between two storage areas, solved from their rating
    /// tables. Only the 6.6 rule set lists them here.
    pub rated: Vec<usize>,
}

/// The structure network of a plan under its rule set: [`network_66`] for HEC-RAS 6.6, and for
/// other releases [`pool_network`] when the caller opted in.
pub fn network(
    h: &H5,
    ruleset: Option<RuleSet>,
    opted_in: bool,
) -> Result<Option<PoolNetwork>, String> {
    if ruleset == Some(RuleSet::Hecras66) {
        network_66(h)
    } else if opted_in {
        pool_network(h)
    } else {
        Ok(None)
    }
}

/// The structures of a HEC-RAS 6.6 river plan that no dedicated form covers: rated crossings
/// (bridges, culverts and multiple openings), inline structures, lateral structures out of the
/// system or into storage areas or another reach, and connections between storage areas, in any
/// geometry order. `None` when a dedicated form covers the plan or a structure is outside the
/// layout.
pub fn network_66(h: &H5) -> Result<Option<PoolNetwork>, String> {
    use crate::storage_connection as pools;
    if h.shape(ATTR)?.and_then(|s| s.first().copied()).unwrap_or(0) == 0
        || supported(h)?
        || pools::supported(h)?
        || pools::compound_river_storage_supported(h)?
        || pools::inline_with_gated_pair(h)?
    {
        return Ok(None);
    }
    let kinds = h.compound_strings(ATTR, &["Type", "Mode", "US Type", "DS Type", "Weir Shape"])?;
    let gates = h.compound_number(ATTR, "Gate Groups")?;
    let mut found = PoolNetwork::default();
    for (id, kind) in kinds.iter().enumerate() {
        let river = kind[2] == "XS" && kind[3] == "XS";
        // 6.6 leaves the end types of some storage-area connections as `--`; the reader
        // resolves both end names against the storage areas.
        let pools = kind[2..4]
            .iter()
            .all(|end| matches!(end.as_str(), "SA" | "--"));
        match kind[0].as_str() {
            "Bridge" | "Culvert" | "Multiple Opening" if river => {}
            "Inline" if river => found.inlines.push(id),
            "Lateral"
                if supports_attributes(h, kind, id, StageReference::Either, false, false)? =>
            {
                found.laterals.push(id);
            }
            "Connection" if pools && kind[1] == LINEAR_ROUTING => found.links.push(id),
            "Connection" if pools && kind[1] == "Weir/Gate/Culverts" && gates[id] == 0.0 => {
                found.rated.push(id);
            }
            _ => return Ok(None),
        }
    }
    let river_only = found.laterals.is_empty() && found.links.is_empty() && found.rated.is_empty();
    Ok((!river_only).then_some(found))
}

/// Whether `net` actually couples storage areas or carries a tailwater-submergeable lateral weir
/// (`DS Type` other than `--`, e.g. `SA` or `XS`).
///
/// A HEC-RAS 6.6 river geometry with zero storage areas, zero storage-area connections and only
/// out-of-system (`DS Type = "--"`) lateral structures cannot form submerged lateral weirs or a
/// storage-area pool network; it still solves through [`network_66`], but should not carry the
/// `geometry.pool_network` submerged-weir warning.
pub fn has_submergeable_pool_network(h: &H5, net: &PoolNetwork) -> Result<bool, String> {
    if !net.links.is_empty() || !net.rated.is_empty() {
        return Ok(true);
    }
    let storage_areas = h
        .shape("Geometry/Storage Areas/Attributes")?
        .and_then(|s| s.first().copied())
        .unwrap_or(0);
    if storage_areas > 0 {
        return Ok(true);
    }
    if net.laterals.is_empty() {
        return Ok(false);
    }
    let ds_types = h.compound_strings(ATTR, &["DS Type"])?;
    Ok(net
        .laterals
        .iter()
        .any(|&id| ds_types.get(id).is_some_and(|row| row[0] != "--")))
}

/// Which values of `Use WS for Weir Reference` a form accepts on a lateral weir.
#[derive(Clone, Copy, PartialEq, Eq)]
enum StageReference {
    /// The water surface only.
    WaterSurface,
    /// The water surface or the energy grade line.
    Either,
}

/// Rated river crossings (`Bridge` rows) beside two or more lateral weirs into storage areas, in
/// any geometry order. Inline structures between cross sections and linear-routing connections
/// between storage areas may sit beside them; any other structure is outside the layout. The
/// solver admits the layout only when the caller asks for it.
pub fn pool_network(h: &H5) -> Result<Option<PoolNetwork>, String> {
    if h.shape(ATTR)?.and_then(|s| s.first().copied()).unwrap_or(0) == 0 {
        return Ok(None);
    }
    let kinds = h.compound_strings(ATTR, &["Type", "Mode", "US Type", "DS Type", "Weir Shape"])?;
    let mut crossings = 0;
    let mut found = PoolNetwork::default();
    for (id, kind) in kinds.iter().enumerate() {
        let between = |side: &str| kind[2] == side && kind[3] == side;
        match kind[0].as_str() {
            "Bridge" if between("XS") => crossings += 1,
            "Lateral" if kind[3] == "SA" && plain_weir(h, kind, id)? => found.laterals.push(id),
            "Inline" if between("XS") => found.inlines.push(id),
            "Connection" if between("SA") && kind[1] == LINEAR_ROUTING => found.links.push(id),
            _ => return Ok(None),
        }
    }
    Ok((crossings > 0 && found.laterals.len() >= 2).then_some(found))
}

/// A supported lateral that is a broad-crested weir with a fixed coefficient and nothing else.
fn plain_weir(h: &H5, kind: &[String], id: usize) -> Result<bool, String> {
    let reference = StageReference::WaterSurface;
    Ok(supports_attributes(h, kind, id, reference, false, false)?
        && h.compound_f32(ATTR, "Hagers Weir Coef")?[id].is_nan()
        && h.compound_number(ATTR, "Gate Groups")?[id] == 0.0
        && h.compound_number(ATTR, "Culvert Groups")?[id] == 0.0)
}

fn supports_attributes(
    h: &H5,
    k: &[String],
    structure_id: usize,
    reference: StageReference,
    paired_inline: bool,
    gate_and_culvert: bool,
) -> Result<bool, String> {
    if k[0] != "Lateral"
        || k[1] != "Weir/Gate/Culverts"
        || k[2] != "XS"
        || !matches!(k[3].as_str(), "--" | "SA" | "XS")
        || !matches!(k[4].as_str(), "Broad Crested" | "Sharp Crested" | "Ogee")
    {
        return Ok(false);
    }
    for field in [
        "Use 2D for Overflow",
        "Use Override HW Connectivity",
        "Use Override TW Connectivity",
    ] {
        if h.compound_number(ATTR, field)?[structure_id] != 0.0 {
            return Ok(false);
        }
    }
    let hager = h.compound_f32(ATTR, "Hagers Weir Coef")?[structure_id];
    let stage_ref = h.compound_number(ATTR, "Use WS for Weir Reference")?[structure_id];
    let standard = hager.is_nan() && k[4] == "Broad Crested";
    let gates = h.compound_number(ATTR, "Gate Groups")?[structure_id];
    let culverts = h.compound_number(ATTR, "Culvert Groups")?[structure_id];
    let flap = h.compound_number(ATTR, "Culverts Flap Gates")?[structure_id];
    let pool = k[3] == "SA" && standard;
    if paired_inline && !(standard && k[3] == "--" && gates == 0.0 && culverts == 0.0) {
        return Ok(false);
    }
    Ok(
        (standard || (matches!(k[3].as_str(), "--" | "SA") && hager.is_finite()))
            && (stage_ref == 1.0 || (reference == StageReference::Either && stage_ref == 0.0))
            && (gates == 0.0 || (gates > 0.0 && pool))
            && (culverts == 0.0
                || (culverts == 1.0
                    && (gates == 0.0 || gate_and_culvert)
                    && (0.0..=2.0).contains(&flap)
                    && pool)),
    )
}

#[cfg(test)]
mod tests {
    use super::{
        ATTR, PoolNetwork, has_submergeable_pool_network, network_66, pool_network, supported,
        supported_gate_and_culvert,
    };
    use crate::hdf::H5;
    use fast_unsteady_h5::build::{compound_type, contiguous};
    use fast_unsteady_h5::{File, H5Type, write_new};

    const TEXT: [(&str, u32); 5] = [
        ("Type", 16),
        ("Mode", 24),
        ("US Type", 8),
        ("DS Type", 8),
        ("Weir Shape", 16),
    ];
    const NUMBERS: [&str; 8] = [
        "Use 2D for Overflow",
        "Use Override HW Connectivity",
        "Use Override TW Connectivity",
        "Hagers Weir Coef",
        "Use WS for Weir Reference",
        "Gate Groups",
        "Culvert Groups",
        "Culverts Flap Gates",
    ];
    const BRIDGE: [&str; 5] = ["Bridge", "", "XS", "XS", ""];
    const TO_POOL: [&str; 5] = ["Lateral", "Weir/Gate/Culverts", "XS", "SA", "Broad Crested"];
    const TO_REACH: [&str; 5] = ["Lateral", "Weir/Gate/Culverts", "XS", "XS", "Broad Crested"];
    const OUT_OF_SYSTEM: [&str; 5] = ["Lateral", "Weir/Gate/Culverts", "XS", "--", "Broad Crested"];

    /// Writes the structure rows to a scratch HDF, every row with `gates` gate groups and
    /// `culverts` culvert groups, and returns what `read` finds there.
    fn with_hdf<T>(
        name: &str,
        rows: &[[&str; 5]],
        [gates, culverts]: [f32; 2],
        read: impl FnOnce(&H5) -> T,
    ) -> T {
        let mut fields: Vec<(&str, H5Type)> = TEXT
            .iter()
            .map(|&(field, len)| (field, H5Type::Str { len }))
            .collect();
        fields.extend(NUMBERS.map(|field| (field, H5Type::Float { size: 4 })));
        let mut data = Vec::new();
        for row in rows {
            for (&value, (_, len)) in row.iter().zip(TEXT) {
                let mut bytes = value.as_bytes().to_vec();
                bytes.resize(len as usize, 0);
                data.extend(bytes);
            }
            for field in NUMBERS {
                let value: f32 = match field {
                    "Hagers Weir Coef" => f32::NAN,
                    "Use WS for Weir Reference" => 1.0,
                    "Gate Groups" => gates,
                    "Culvert Groups" => culverts,
                    _ => 0.0,
                };
                data.extend(value.to_le_bytes());
            }
        }
        let mut file = File::default();
        for group in ["Geometry", "Geometry/Structures"] {
            file.group_attrs.push((group.into(), Vec::new()));
        }
        file.datasets.push(contiguous(
            ATTR,
            compound_type(&fields),
            &[rows.len() as u64],
            data,
        ));
        let path =
            std::env::temp_dir().join(format!("fu-pool-net-{}-{name}.hdf", std::process::id()));
        let _ = std::fs::remove_file(&path);
        write_new(&file, &path).expect("write scratch HDF");
        let found = read(&H5::open(&path).expect("open scratch HDF"));
        let _ = std::fs::remove_file(&path);
        found
    }

    const INLINE: [&str; 5] = ["Inline", "", "XS", "XS", "Ogee"];
    const LINK: [&str; 5] = ["Connection", "Linear Routing", "SA", "SA", ""];

    fn classify(name: &str, rows: &[[&str; 5]]) -> Option<PoolNetwork> {
        with_hdf(name, rows, [0.0; 2], |h| pool_network(h).expect("classify"))
    }

    #[test]
    fn crossings_beside_several_pool_laterals_are_a_network() {
        let rows = [TO_POOL, BRIDGE, BRIDGE, TO_POOL];
        let expected = PoolNetwork {
            laterals: vec![0, 3],
            ..PoolNetwork::default()
        };
        assert_eq!(classify("two", &rows), Some(expected));
    }

    #[test]
    fn inline_structures_and_linear_routing_links_join_the_network() {
        let rows = [TO_POOL, BRIDGE, INLINE, TO_POOL, LINK, LINK];
        let expected = PoolNetwork {
            laterals: vec![0, 3],
            inlines: vec![2],
            links: vec![4, 5],
            rated: Vec::new(),
        };
        assert_eq!(classify("links", &rows), Some(expected));
    }

    #[test]
    fn other_layouts_are_not_a_network() {
        for (name, rows) in [
            ("one-lateral", &[BRIDGE, TO_POOL][..]),
            ("no-crossing", &[TO_POOL, TO_POOL][..]),
            ("reach-lateral", &[BRIDGE, TO_POOL, TO_REACH][..]),
            (
                "weir-link",
                &[
                    BRIDGE,
                    TO_POOL,
                    TO_POOL,
                    ["Connection", "Weir/Gate/Culverts", "SA", "SA", ""],
                ][..],
            ),
            (
                "mesh-link",
                &[
                    BRIDGE,
                    TO_POOL,
                    TO_POOL,
                    ["Connection", "Linear Routing", "SA", "2D", ""],
                ][..],
            ),
        ] {
            assert_eq!(classify(name, rows), None, "{name}");
        }
    }

    #[test]
    fn network_laterals_are_plain_weirs() {
        for (name, groups) in [("net-gates", [1.0, 0.0]), ("net-culvert", [0.0, 1.0])] {
            let rows = [TO_POOL, BRIDGE, TO_POOL];
            let found = with_hdf(name, &rows, groups, |h| pool_network(h).expect("classify"));
            assert_eq!(found, None, "{name}");
        }
    }

    #[test]
    fn gates_and_a_culvert_together_need_the_opt_in() {
        for (name, groups, plain, opted) in [
            ("neither", [0.0, 0.0], true, true),
            ("gates", [1.0, 0.0], true, true),
            ("culvert", [0.0, 1.0], true, true),
            ("both", [1.0, 1.0], false, true),
            ("two-culverts", [1.0, 2.0], false, false),
        ] {
            let found = with_hdf(name, &[TO_POOL], groups, |h| {
                [supported(h), supported_gate_and_culvert(h)].map(Result::unwrap)
            });
            assert_eq!(found, [plain, opted], "{name}");
        }
    }

    #[test]
    fn out_of_system_laterals_without_storage_areas_are_not_a_submergeable_pool_network() {
        let rows = [BRIDGE, OUT_OF_SYSTEM, INLINE, OUT_OF_SYSTEM];
        let (net, submergeable) = with_hdf("oos-66", &rows, [0.0; 2], |h| {
            let net = network_66(h).unwrap().expect("6.6 river network");
            let sub = has_submergeable_pool_network(h, &net).unwrap();
            (net, sub)
        });
        assert_eq!(net.laterals, vec![1, 3]);
        assert_eq!(net.inlines, vec![2]);
        assert!(!submergeable);

        // A lateral discharging into a storage area or another reach IS submergeable.
        for (name, lateral) in [("sa-66", TO_POOL), ("xs-66", TO_REACH)] {
            let rows = [BRIDGE, OUT_OF_SYSTEM, lateral];
            let submergeable = with_hdf(name, &rows, [0.0; 2], |h| {
                let net = network_66(h).unwrap().expect("6.6 network");
                has_submergeable_pool_network(h, &net).unwrap()
            });
            assert!(submergeable, "{name}");
        }

        // A storage-area connection is also a pool network.
        let rows = [BRIDGE, LINK];
        let submergeable = with_hdf("link-66", &rows, [0.0; 2], |h| {
            let net = network_66(h).unwrap().expect("6.6 link network");
            has_submergeable_pool_network(h, &net).unwrap()
        });
        assert!(submergeable);
    }
}
