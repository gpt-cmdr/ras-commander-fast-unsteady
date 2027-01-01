//! Common compound tables for SA/2D connections across the synthetic channel.

use fast_unsteady_h5::build::{F32, I32, compound_type, contiguous};
use fast_unsteady_h5::{Dataset, H5Type};

pub const ROOT: &str = "Geometry/Structures";

pub enum Field<'a> {
    Text(&'a str),
    Int(i32),
    Float(f32),
}

pub fn table(name: &str, columns: &[&str], rows: &[Vec<Field>]) -> Dataset {
    const TEXT_WIDTH: u32 = 24; // Includes "Weir/Gate/Culverts".
    let mut types = Vec::new();
    for (column, field) in columns.iter().zip(&rows[0]) {
        types.push((
            *column,
            match field {
                Field::Text(_) => H5Type::Str { len: TEXT_WIDTH },
                Field::Int(_) => I32,
                Field::Float(_) => F32,
            },
        ));
    }
    let mut data = Vec::new();
    for field in rows.iter().flatten() {
        match field {
            Field::Text(text) => {
                data.extend(text.as_bytes());
                data.resize(data.len() + TEXT_WIDTH as usize - text.len(), 0);
            }
            Field::Int(value) => data.extend(value.to_le_bytes()),
            Field::Float(value) => data.extend(value.to_le_bytes()),
        }
    }
    let shape = [rows.len() as u64];
    contiguous(
        &format!("{ROOT}/{name}"),
        compound_type(&types),
        &shape,
        data,
    )
}

/// The row of the bridge in the structure table, with what HEC-RAS writes for a plain one.
pub fn attributes(name: &'static str, node: i32) -> Vec<(&'static str, Field<'static>)> {
    use Field::{Float, Int, Text};
    let mut row = vec![
        ("Type", Text("Connection")),
        ("Mode", Text("Bridge Opening")),
        ("Connection", Text(name)),
        ("US Type", Text("2D")),
        ("US SA/2D", Text("Mesh")),
        ("DS Type", Text("2D")),
        ("DS SA/2D", Text("Mesh")),
        ("Weir Shape", Text("Broad Crested")),
        ("SNN ID", Int(node)),
        ("Weir Width", Float(20.0)),
        ("Upstream Distance", Float(100.0)),
        ("Weir Max Submergence", Float(0.98)),
        ("Weir Coef", Float(2.6)),
        ("Linear Routing Positive Coef", Float(0.05)),
        ("Linear Routing Negative Coef", Float(0.05)),
    ];
    let texts = [
        "River", "Reach", "RS", "US River", "US Reach", "US RS", "DS River", "DS Reach",
    ];
    row.extend(
        texts
            .iter()
            .chain(&["DS RS", "Node Name"])
            .map(|&name| (name, Text(""))),
    );
    let counts = [
        "LW HW Position",
        "LW TW Position",
        "LW Span Multiple",
        "Use 2D for Overflow",
        "Use Velocity into 2D",
        "Use WS for Weir Reference",
        "Culvert Groups",
        "Culverts Flap Gates",
        "Gate Groups",
        "Use Override HW Connectivity",
        "Use Override TW Connectivity",
        "Use RC Family",
        "Use Override HTabIBCurves",
        "Default Centerline",
    ];
    row.extend(counts.map(|name| (name, Int(0))));
    let absent = [
        "Weir Min Elevation",
        "Weir Design EG Head",
        "Weir Design Spillway HT",
        "Weir US Slope",
        "Weir DS Slope",
        "Linear Routing Elevation",
        "LW HW Distance",
        "LW TW Distance",
        "Hagers Weir Coef",
        "Hagers Height",
        "Hagers Slope",
        "Hagers Angle",
        "Hagers Radius",
        "Pilot Flow",
    ];
    row.extend(absent.map(|name| (name, Float(f32::NAN))));
    row
}
