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

/// Compact 48-byte per-face geometry & corner-slot table for characteristic tracing and
/// departure sampling (eliminates random reads from `mesh.faces` and `DoubleC`).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct FaceTrace {
    pub(crate) normal: [f64; 2],
    pub(crate) cells: [u32; 2],
    pub(crate) points: [u32; 2],
    pub(crate) corner_slot: [[u32; 2]; 2],
}

/// Compact 24-byte directed cell edge for [`TraceCells`]: one contiguous slice per cell gives
/// `dx`, `dy`, `face`, `orientation`, and `start_node` without touching `mesh.cells`,
/// `mesh.cell_faces`, `mesh.cell_edge_vectors`, or `mesh.faces`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct TraceEdge {
    pub(crate) dx: f64,
    pub(crate) dy: f64,
    /// `(face << 1) | u32::from(orientation < 0)`.
    pub(crate) face_orient: u32,
    /// `mesh.faces[face].points[usize::from(orientation < 0)] as u32`.
    pub(crate) start_node: u32,
}

/// Flat CSR of directed edges for every physical cell, built once from `mesh.cell_edge_vectors`.
pub(crate) struct TraceCells {
    pub(crate) offsets: Vec<u32>,
    pub(crate) edges: Vec<TraceEdge>,
}

impl TraceCells {
    pub(crate) fn build(mesh: &Mesh) -> Option<Self> {
        let physical = mesh.physical_cell_count;
        if mesh.cell_edge_vectors.len() != mesh.cell_faces.len()
            || mesh.faces.len() >= (u32::MAX as usize) >> 1
            || mesh.face_points.len() >= u32::MAX as usize
            || mesh.cell_faces.len() >= u32::MAX as usize
        {
            return None;
        }
        let mut offsets = Vec::with_capacity(physical + 1);
        let total: usize = mesh.cells[..physical].iter().map(|c| c.faces.len()).sum();
        let mut edges = Vec::with_capacity(total);
        offsets.push(0);
        for cell in 0..physical {
            let ring = mesh.cell_faces(cell);
            let vecs = mesh.cell_edge_vectors(cell);
            for (edge, &[dx, dy]) in ring.iter().zip(vecs) {
                let neg = edge.orientation < 0;
                let face_orient = ((edge.face as u32) << 1) | u32::from(neg);
                let start_node = mesh.faces[edge.face].points[usize::from(neg)] as u32;
                edges.push(TraceEdge {
                    dx,
                    dy,
                    face_orient,
                    start_node,
                });
            }
            offsets.push(edges.len() as u32);
        }
        Some(Self { offsets, edges })
    }
}

/// Blend Cartesian node velocities in native face endpoint order and reverse
/// the result for backward tracking.
#[inline]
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
    remaining: f64,
    backward_velocity: impl FnMut(TracePoint) -> [f64; 2],
    node_host: impl FnMut(usize, [f64; 2]) -> Option<NodeHost>,
) -> Result<Option<FaceDeparture>, TraceError> {
    let precomputed = crate::tuning::switches().trace_edges;
    trace_from_face_with_normals(
        mesh,
        entry,
        remaining,
        precomputed,
        |face| mesh.swe_normal(&mesh.faces[face]),
        backward_velocity,
        node_host,
    )
}

/// [`trace_from_face`] reading precomputed face normals and a hoisted `precomputed_edges` flag.
/// Every floating-point operation matches [`trace_from_face`] bit for bit.
#[inline]
pub(crate) fn trace_from_face_with_normals(
    mesh: &Mesh,
    entry: FacePoint,
    mut remaining: f64,
    precomputed_edges: bool,
    mut face_normal: impl FnMut(usize) -> [f64; 2],
    mut backward_velocity: impl FnMut(TracePoint) -> [f64; 2],
    mut node_host: impl FnMut(usize, [f64; 2]) -> Option<NodeHost>,
) -> Result<Option<FaceDeparture>, TraceError> {
    let mut entry = TracePoint::Face(entry);
    loop {
        let velocity = backward_velocity(entry);
        let speed_squared = dot(velocity, velocity);
        if speed_squared < TRACE_EPSILON_SQUARED {
            return Ok(None);
        }
        let (cell, continues) = match entry {
            TracePoint::Face(point) => {
                let face = &mesh.faces[point.face];
                let projection = dot(face_normal(point.face), velocity);
                let toward_right =
                    projection * projection.abs() > TRACE_EPSILON_SQUARED * speed_squared;
                (face.cells[usize::from(toward_right)], true)
            }
            TracePoint::Node(node) => {
                let sector =
                    node_host(node, velocity).ok_or(TraceError::MissingNodeSector { node })?;
                (sector.cell, sector.continues)
            }
        };
        let crossing = if continues && mesh.is_physical_cell(cell) {
            first_crossing(
                mesh,
                cell,
                entry,
                velocity,
                speed_squared,
                precomputed_edges,
            )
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

/// [`trace_from_face`] reading compact [`TraceCells`] and [`FaceTrace`] tables instead of
/// chasing `mesh.cells`, `mesh.cell_faces`, `mesh.cell_edge_vectors`, `mesh.faces`, and
/// `DoubleC`. Every floating-point operation matches [`trace_from_face`] bit for bit.
#[inline]
pub(crate) fn trace_from_face_compact(
    physical_cell_count: usize,
    trace_cells: &TraceCells,
    face_trace: &[FaceTrace],
    nodes: &[[f64; 2]],
    entry: FacePoint,
    mut remaining: f64,
    mut node_host: impl FnMut(usize, [f64; 2]) -> Option<NodeHost>,
) -> Result<Option<FaceDeparture>, TraceError> {
    let mut entry = TracePoint::Face(entry);
    loop {
        let velocity = match entry {
            TracePoint::Face(point) => {
                let [a, b] = face_trace[point.face].points;
                let [va, vb] = [nodes[a as usize], nodes[b as usize]];
                let w = point.fraction;
                [
                    -((1.0 - w) * va[0] + w * vb[0]),
                    -((1.0 - w) * va[1] + w * vb[1]),
                ]
            }
            TracePoint::Node(node) => nodes[node].map(|value| -value),
        };
        let speed_squared = dot(velocity, velocity);
        if speed_squared < TRACE_EPSILON_SQUARED {
            return Ok(None);
        }
        let (cell, continues) = match entry {
            TracePoint::Face(point) => {
                let ft = &face_trace[point.face];
                let projection = dot(ft.normal, velocity);
                let toward_right =
                    projection * projection.abs() > TRACE_EPSILON_SQUARED * speed_squared;
                (ft.cells[usize::from(toward_right)] as usize, true)
            }
            TracePoint::Node(node) => {
                let sector =
                    node_host(node, velocity).ok_or(TraceError::MissingNodeSector { node })?;
                (sector.cell, sector.continues)
            }
        };
        let crossing = if continues && cell < physical_cell_count {
            first_crossing_compact(
                trace_cells,
                face_trace,
                cell,
                entry,
                velocity,
                speed_squared,
            )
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

#[inline]
fn first_crossing_compact(
    trace_cells: &TraceCells,
    face_trace: &[FaceTrace],
    cell: usize,
    entry: TracePoint,
    velocity: [f64; 2],
    speed_squared: f64,
) -> Option<(TracePoint, f64)> {
    let start = trace_cells.offsets[cell] as usize;
    let end = trace_cells.offsets[cell + 1] as usize;
    let ring = &trace_cells.edges[start..end];

    let mut relative = [0.0, 0.0];
    match entry {
        TracePoint::Face(point) => {
            let target_face = point.face as u32;
            for edge in ring {
                if (edge.face_orient >> 1) == target_face {
                    let w = if (edge.face_orient & 1) != 0 {
                        1.0 - point.fraction
                    } else {
                        point.fraction
                    };
                    relative[0] += w * edge.dx;
                    relative[1] += w * edge.dy;
                    break;
                }
                relative[0] += edge.dx;
                relative[1] += edge.dy;
            }
        }
        TracePoint::Node(node) => {
            let target_node = node as u32;
            for edge in ring {
                if edge.start_node == target_node {
                    break;
                }
                relative[0] += edge.dx;
                relative[1] += edge.dy;
            }
        }
    }
    for edge in ring {
        let edge_vector = [edge.dx, edge.dy];
        match ray_crossing_with_speed(relative, velocity, speed_squared, edge_vector) {
            RayCrossing::Edge(hit) => {
                let face = (edge.face_orient >> 1) as usize;
                let fraction = if (edge.face_orient & 1) != 0 {
                    1.0 - hit.fraction
                } else {
                    hit.fraction
                };
                return Some((TracePoint::Face(FacePoint { face, fraction }), hit.seconds));
            }
            RayCrossing::Vertex(hit) | RayCrossing::Collinear(hit) => {
                let face = (edge.face_orient >> 1) as usize;
                let native_fraction = if (edge.face_orient & 1) != 0 {
                    1.0 - hit.fraction
                } else {
                    hit.fraction
                };
                let node = face_trace[face].points[usize::from(native_fraction > 0.5)] as usize;
                return Some((TracePoint::Node(node), hit.seconds));
            }
            RayCrossing::Miss => {}
        }
        relative[0] -= edge_vector[0];
        relative[1] -= edge_vector[1];
    }
    None
}

fn first_crossing(
    mesh: &Mesh,
    cell: usize,
    entry: TracePoint,
    velocity: [f64; 2],
    speed_squared: f64,
    precomputed: bool,
) -> Option<(TracePoint, f64)> {
    let ring = mesh.cell_faces(cell);

    // Form the launch position relative to the ring's first vertex using
    // oriented edge vectors. Rebase by subtracting each tested edge in order.
    let mut relative = [0.0, 0.0];
    if precomputed {
        let edges = mesh.cell_edge_vectors(cell);
        for (edge, &[dx, dy]) in ring.iter().zip(edges) {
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
        for (edge, &edge_vector) in ring.iter().zip(edges) {
            match ray_crossing_with_speed(relative, velocity, speed_squared, edge_vector) {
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
        return None;
    }

    for edge in ring {
        let [dx, dy] = mesh.oriented_edge_vector(edge);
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

    for edge in ring {
        let edge_vector = mesh.oriented_edge_vector(edge);
        match ray_crossing_with_speed(relative, velocity, speed_squared, edge_vector) {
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

#[inline(always)]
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
    match ray_crossing_with_speed(relative, velocity, dot(velocity, velocity), edge) {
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

#[inline]
fn ray_crossing_with_speed(
    relative: [f64; 2],
    velocity: [f64; 2],
    speed_squared: f64,
    edge: [f64; 2],
) -> RayCrossing {
    let length_squared = dot(edge, edge);
    let determinant = cross(velocity, edge);
    let travel_threshold = TRACE_EPSILON_SQUARED * length_squared;
    if determinant * determinant > (TRACE_EPSILON_SQUARED * speed_squared) * length_squared {
        let cross_er = cross(edge, relative);
        // Any valid crossing has strictly positive `seconds = cross_er / determinant`
        // (since `travel_threshold >= 0.0`). Rejecting non-positive ratios before dividing
        // preserves NaN and signed-zero behavior bit for bit.
        if (determinant > 0.0 && cross_er <= 0.0) || (determinant < 0.0 && cross_er >= 0.0) {
            return RayCrossing::Miss;
        }
        let fraction = cross(velocity, relative) / determinant;
        if fraction <= -EDGE_FRACTION_EPSILON || fraction >= 1.0 + EDGE_FRACTION_EPSILON {
            return RayCrossing::Miss;
        }
        let seconds = cross_er / determinant;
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

#[inline(always)]
fn dot([ax, ay]: [f64; 2], [bx, by]: [f64; 2]) -> f64 {
    ax * bx + ay * by
}

#[inline(always)]
fn cross([ax, ay]: [f64; 2], [bx, by]: [f64; 2]) -> f64 {
    ax * by - ay * bx
}
