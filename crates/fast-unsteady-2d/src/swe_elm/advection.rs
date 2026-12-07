//! Cell-local characteristic tracing for SWE-ELM.

use crate::mesh::Mesh;

const TRACE_EPSILON_SQUARED: f64 = 1e-12;
const EDGE_FRACTION_EPSILON: f64 = 1e-6;

/// The native face trace returns immediately below this Cartesian speed.
pub fn skips_trace([u, v]: [f64; 2]) -> bool {
    u * u + v * v < TRACE_EPSILON_SQUARED
}

#[derive(Clone, Copy, Debug)]
pub struct EdgeCrossing {
    /// Fraction from the first to the second endpoint in the supplied order.
    pub fraction: f64,
    /// Time to the intersection along the backward velocity, in seconds.
    pub seconds: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FacePoint {
    pub face: usize,
    /// Fraction from the first to the second face endpoint.
    pub fraction: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TracePoint {
    Face(FacePoint),
    Node(usize),
}

#[derive(Clone, Copy, Debug)]
pub struct NodeHost {
    pub cell: usize,
    /// False when the ray falls outside the traversable fan.
    pub continues: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceDeparture {
    pub cell: usize,
    /// Point where the last trace segment started.
    pub entry: TracePoint,
    /// Intersection at the far end of the last trace segment.
    pub exit: TracePoint,
    /// Fraction of the last trace segment needed to exhaust the timestep.
    pub travel_fraction: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraceError {
    MissingNodeSector { node: usize },
    TimeDidNotAdvance,
}

/// Blend Cartesian node velocities in native face endpoint order and reverse
/// the result for backward tracking.
pub fn backward_face_velocity(mesh: &Mesh, point: FacePoint, nodes: &[[f64; 2]]) -> [f64; 2] {
    let [a, b] = mesh.faces[point.face].points.map(|node| nodes[node]);
    let w = point.fraction;
    [
        -((1.0 - w) * a[0] + w * b[0]),
        -((1.0 - w) * a[1] + w * b[1]),
    ]
}

/// Follow characteristics through a structure-free mesh.
///
/// The field supplies the backward Cartesian velocity at each entry point.
/// A stationary start yields no departure. Entering a ghost terminates the
/// trace at the entry point. At a vertex, the node fan selects the host cell.
pub fn trace_from_face(
    mesh: &Mesh,
    entry: FacePoint,
    mut remaining: f64,
    mut backward_velocity: impl FnMut(TracePoint) -> [f64; 2],
    mut node_host: impl FnMut(usize, [f64; 2]) -> Option<NodeHost>,
) -> Result<Option<FaceDeparture>, TraceError> {
    let mut entry = TracePoint::Face(entry);
    loop {
        let velocity = backward_velocity(entry);
        if skips_trace(velocity) {
            return Ok(None);
        }
        let (cell, continues) = match entry {
            TracePoint::Face(point) => {
                let face = &mesh.faces[point.face];
                let projection = dot(mesh.face_solver_normal(point.face), velocity);
                let toward_right =
                    projection * projection.abs() > TRACE_EPSILON_SQUARED * dot(velocity, velocity);
                (face.cells[usize::from(toward_right)], true)
            }
            TracePoint::Node(node) => {
                let sector =
                    node_host(node, velocity).ok_or(TraceError::MissingNodeSector { node })?;
                (sector.cell, sector.continues)
            }
        };
        let crossing = if continues && mesh.is_physical_cell(cell) {
            first_crossing(mesh, cell, entry, velocity)
        } else {
            None
        };
        let Some((exit, seconds)) = crossing else {
            return Ok(Some(FaceDeparture {
                cell,
                entry,
                exit: entry,
                travel_fraction: 0.0,
            }));
        };
        if remaining < seconds {
            return Ok(Some(FaceDeparture {
                cell,
                entry,
                exit,
                travel_fraction: remaining / seconds,
            }));
        }
        let next = remaining - seconds;
        if next >= remaining {
            return Err(TraceError::TimeDidNotAdvance);
        }
        remaining = next;
        entry = exit;
    }
}

fn first_crossing(
    mesh: &Mesh,
    cell: usize,
    entry: TracePoint,
    velocity: [f64; 2],
) -> Option<(TracePoint, f64)> {
    let ring = mesh.cell_faces(cell);
    // The precomputed vectors hold the same subtraction (and negation), so they are the
    // same bits; `trace_edges` off recomputes them here as before.
    let precomputed = crate::tuning::switches().trace_edges;
    let edges = mesh.cell_edge_vectors(cell);
    let vector = |index: usize, oriented: &crate::mesh::OrientedFace| {
        if precomputed {
            edges[index]
        } else {
            mesh.oriented_edge_vector(oriented)
        }
    };

    // Form the launch position relative to the ring's first vertex using
    // oriented edge vectors. Rebase by subtracting each tested edge in order.
    let mut relative = [0.0, 0.0];
    for (index, edge) in ring.iter().enumerate() {
        let [dx, dy] = vector(index, edge);
        match entry {
            TracePoint::Face(point) if edge.face == point.face => {
                let w = oriented_fraction(point.fraction, edge.orientation);
                relative[0] += w * dx;
                relative[1] += w * dy;
                break;
            }
            TracePoint::Node(node)
                if mesh.faces[edge.face].points[usize::from(edge.orientation < 0)] == node =>
            {
                break;
            }
            _ => {}
        }
        relative[0] += dx;
        relative[1] += dy;
    }

    for (index, edge) in ring.iter().enumerate() {
        let edge_vector = vector(index, edge);
        match ray_crossing(relative, velocity, edge_vector) {
            RayCrossing::Edge(hit) => {
                return Some((
                    TracePoint::Face(FacePoint {
                        face: edge.face,
                        fraction: oriented_fraction(hit.fraction, edge.orientation),
                    }),
                    hit.seconds,
                ));
            }
            RayCrossing::Vertex(hit) | RayCrossing::Collinear(hit) => {
                let native_fraction = oriented_fraction(hit.fraction, edge.orientation);
                let node = mesh.faces[edge.face].points[usize::from(native_fraction > 0.5)];
                return Some((TracePoint::Node(node), hit.seconds));
            }
            RayCrossing::Miss => {}
        }
        relative[0] -= edge_vector[0];
        relative[1] -= edge_vector[1];
    }
    None
}

fn oriented_fraction(fraction: f64, orientation: i32) -> f64 {
    if orientation < 0 {
        1.0 - fraction
    } else {
        fraction
    }
}

/// Test the nonparallel ray and edge equations from AdvTrack. The caller
/// handles collinear motion, cell and node selection, and interpolation.
pub fn nonparallel_crossing(
    position: [f64; 2],
    velocity: [f64; 2],
    start: [f64; 2],
    end: [f64; 2],
) -> Option<EdgeCrossing> {
    let edge = [end[0] - start[0], end[1] - start[1]];
    let relative = [position[0] - start[0], position[1] - start[1]];
    match ray_crossing(relative, velocity, edge) {
        RayCrossing::Edge(hit) => Some(hit),
        RayCrossing::Vertex(hit) => Some(hit),
        RayCrossing::Collinear(_) | RayCrossing::Miss => None,
    }
}

enum RayCrossing {
    Miss,
    Edge(EdgeCrossing),
    Vertex(EdgeCrossing),
    Collinear(EdgeCrossing),
}

fn ray_crossing(relative: [f64; 2], velocity: [f64; 2], edge: [f64; 2]) -> RayCrossing {
    let speed_squared = dot(velocity, velocity);
    let length_squared = dot(edge, edge);
    let determinant = cross(velocity, edge);
    let travel_threshold = TRACE_EPSILON_SQUARED * length_squared;
    if determinant * determinant > (TRACE_EPSILON_SQUARED * speed_squared) * length_squared {
        let fraction = cross(velocity, relative) / determinant;
        if fraction <= -EDGE_FRACTION_EPSILON || fraction >= 1.0 + EDGE_FRACTION_EPSILON {
            return RayCrossing::Miss;
        }
        let seconds = cross(edge, relative) / determinant;
        if (seconds * seconds.abs()) * speed_squared <= travel_threshold {
            return RayCrossing::Miss;
        }
        let hit = EdgeCrossing { fraction, seconds };
        return if (EDGE_FRACTION_EPSILON..=1.0 - EDGE_FRACTION_EPSILON).contains(&fraction) {
            RayCrossing::Edge(hit)
        } else {
            RayCrossing::Vertex(hit)
        };
    }

    let projection = dot(edge, relative);
    if projection * projection < (0.999_999_999_999 * length_squared) * dot(relative, relative) {
        return RayCrossing::Miss;
    }
    let fraction = projection / length_squared;
    let time_per_fraction = dot(edge, velocity) / speed_squared;
    let (fraction, seconds) = if time_per_fraction > 0.0 {
        (1.0, (1.0 - fraction) * time_per_fraction)
    } else {
        (0.0, -(fraction * time_per_fraction))
    };
    if (seconds * seconds.abs()) * speed_squared > travel_threshold {
        RayCrossing::Collinear(EdgeCrossing { fraction, seconds })
    } else {
        RayCrossing::Miss
    }
}

fn dot([ax, ay]: [f64; 2], [bx, by]: [f64; 2]) -> f64 {
    ax * bx + ay * by
}

fn cross([ax, ay]: [f64; 2], [bx, by]: [f64; 2]) -> f64 {
    ax * by - ay * bx
}
