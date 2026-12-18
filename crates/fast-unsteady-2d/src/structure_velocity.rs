//! Critical-section velocity used to report free discharge entering a DW area.

use crate::geometry::FlowArea;
use crate::htab::face_hydraulics;
use crate::native_pow::pow32;

pub(crate) fn connection_velocity(
    area: &FlowArea,
    face: usize,
    discharge: f32,
    connection_area: Option<f32>,
    tailwater: f32,
    minimum_energy: &mut f32,
) -> f32 {
    const GRAVITY: f32 = 32.17405;
    const STAGE_SAMPLES: u32 = 100;
    const VELOCITY_LIMIT: f32 = 100.0;

    let flow = discharge.abs();
    let geometry = &area.mesh.faces[face];
    let curve = area.tables.face_area.curve(face);
    let [top, top_area, _, _] = curve[curve.len() - 1];
    let length = geometry.length;
    let invert = geometry.minimum_elevation;
    let unit_discharge = flow / length;
    let critical_depth = pow32(unit_discharge * unit_discharge / GRAVITY, 1.0 / 3.0);
    let rectangular_floor = flow / (critical_depth * length) / 3.0;
    let raw_velocity = connection_area
        .filter(|&wetted_area| wetted_area > 0.0)
        .map_or(f32::INFINITY, |wetted_area| flow / wetted_area);
    let depth = tailwater - invert;
    let froude = if depth > 0.0 {
        raw_velocity / pow32(depth * GRAVITY, 0.5)
    } else {
        1.0
    };
    if raw_velocity <= rectangular_floor && froude <= 0.7 {
        return raw_velocity.copysign(discharge);
    }

    let search_depth = (top - invert) + critical_depth;
    let mut critical_velocity = rectangular_floor;
    // The native energy minimum persists across all faces on this connection side.
    for sample in 1..=STAGE_SAMPLES {
        let stage = (sample as f32 * search_depth) / STAGE_SAMPLES as f32 + invert;
        let flow_area = if stage <= top {
            face_hydraulics(curve, f64::from(length), f64::from(stage)).area as f32
        } else {
            (stage - top) * length + top_area
        };
        let velocity = flow / flow_area;
        if velocity < VELOCITY_LIMIT {
            let energy = stage + velocity * velocity / (GRAVITY + GRAVITY);
            if energy <= *minimum_energy {
                *minimum_energy = energy;
                critical_velocity = velocity;
            }
        }
    }
    raw_velocity
        .min(critical_velocity.max(rectangular_floor))
        .copysign(discharge)
}
