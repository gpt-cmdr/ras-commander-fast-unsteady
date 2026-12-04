//! Ordinary lateral-weir bundle classification.

use crate::hdf::H5;

const ATTR: &str = "Geometry/Structures/Attributes";

pub fn supported(h: &H5) -> Result<bool, String> {
    if h.shape(ATTR)?.and_then(|s| s.first().copied()).unwrap_or(0) == 0 {
        return Ok(false);
    }
    let kinds = h.compound_strings(ATTR, &["Type", "Mode", "US Type", "DS Type", "Weir Shape"])?;
    let paired_inline = kinds.len() == 2 && kinds[1][0] == "Inline";
    if !paired_inline && kinds[1..].iter().any(|kind| kind[0] != "Connection") {
        return Ok(false);
    }
    supports_attributes(h, &kinds[0], 0, paired_inline)
}

pub fn supported_at(h: &H5, structure_id: usize) -> Result<bool, String> {
    if h.shape(ATTR)?.and_then(|s| s.first().copied()).unwrap_or(0) <= structure_id as u64 {
        return Ok(false);
    }
    let kinds = h.compound_strings(ATTR, &["Type", "Mode", "US Type", "DS Type", "Weir Shape"])?;
    supports_attributes(h, &kinds[structure_id], structure_id, false)
}

fn supports_attributes(
    h: &H5,
    k: &[String],
    structure_id: usize,
    paired_inline: bool,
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
                || (culverts == 1.0 && gates == 0.0 && (0.0..=2.0).contains(&flap) && pool)),
    )
}
