//! Ordinary lateral-weir bundle classification.

use crate::hdf::H5;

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
    supports_attributes(h, &kinds[0], 0, paired_inline, gate_and_culvert)
}

pub fn supported_at(h: &H5, structure_id: usize) -> Result<bool, String> {
    if h.shape(ATTR)?.and_then(|s| s.first().copied()).unwrap_or(0) <= structure_id as u64 {
        return Ok(false);
    }
    let kinds = h.compound_strings(ATTR, &["Type", "Mode", "US Type", "DS Type", "Weir Shape"])?;
    supports_attributes(h, &kinds[structure_id], structure_id, false, false)
}

/// Rated river crossings (`Bridge` rows) beside two or more lateral weirs into storage areas, in
/// any geometry order, with no other structure type. Returns the structure rows of the laterals.
/// The solver admits this layout only when the caller asks for it.
pub fn pool_network(h: &H5) -> Result<Option<Vec<usize>>, String> {
    if h.shape(ATTR)?.and_then(|s| s.first().copied()).unwrap_or(0) == 0 {
        return Ok(None);
    }
    let kinds = h.compound_strings(ATTR, &["Type", "Mode", "US Type", "DS Type", "Weir Shape"])?;
    let mut crossings = 0;
    let mut laterals = Vec::new();
    for (id, kind) in kinds.iter().enumerate() {
        match kind[0].as_str() {
            "Bridge" if kind[2] == "XS" && kind[3] == "XS" => crossings += 1,
            "Lateral" if kind[3] == "SA" && supports_attributes(h, kind, id, false, false)? => {
                laterals.push(id);
            }
            _ => return Ok(None),
        }
    }
    Ok((crossings > 0 && laterals.len() >= 2).then_some(laterals))
}

fn supports_attributes(
    h: &H5,
    k: &[String],
    structure_id: usize,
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
            && stage_ref == 1.0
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
    use super::{ATTR, pool_network, supported, supported_gate_and_culvert};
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

    fn classify(name: &str, rows: &[[&str; 5]]) -> Option<Vec<usize>> {
        with_hdf(name, rows, [0.0; 2], |h| pool_network(h).expect("classify"))
    }

    #[test]
    fn crossings_beside_several_pool_laterals_are_a_network() {
        let rows = [TO_POOL, BRIDGE, BRIDGE, TO_POOL];
        assert_eq!(classify("two", &rows), Some(vec![0, 3]));
    }

    #[test]
    fn other_layouts_are_not_a_network() {
        for (name, rows) in [
            ("one-lateral", &[BRIDGE, TO_POOL][..]),
            ("no-crossing", &[TO_POOL, TO_POOL][..]),
            ("reach-lateral", &[BRIDGE, TO_POOL, TO_REACH][..]),
            (
                "inline",
                &[BRIDGE, TO_POOL, TO_POOL, ["Inline", "", "XS", "XS", ""]][..],
            ),
        ] {
            assert_eq!(classify(name, rows), None, "{name}");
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
}
