//! Side-specific face and node velocities for sampling a departure point.

use fast_unsteady_bundle::hdf::H5;

use super::advection::{
    FaceDeparture, FacePoint, NodeHost, TraceError, TracePoint, backward_face_velocity,
    trace_from_face,
};
use super::velocity::terminal_face_velocity;
use super::{face_velocity_components, ordered_row_product};
use crate::geometry::{AREAS, FlowArea, ranges, rows};
use crate::mesh::Mesh;

#[derive(Clone, Copy)]
struct FaceSector {
    face: usize,
    next_side: usize,
}

struct NodeFan {
    sectors: Vec<FaceSector>,
    cells: Vec<usize>,
    perimeter: bool,
}

type TangentTerms = [(usize, f64); 3];

/// The flat node-sector array, shared by the tasks of a threaded refresh that write the
/// disjoint ranges of distinct nodes.
#[derive(Clone, Copy)]
struct NodeSectors(*mut [f64; 2]);

// SAFETY: every task writes only the sector range of its own node (see `refresh_with`).
unsafe impl Send for NodeSectors {}
// SAFETY: as above.
unsafe impl Sync for NodeSectors {}

impl NodeSectors {
    /// Pointer to sector value `index`.
    ///
    /// # Safety
    /// `index` must lie inside the array this was made from.
    #[inline]
    unsafe fn at(self, index: usize) -> *mut [f64; 2] {
        // SAFETY: per the contract.
        unsafe { self.0.add(index) }
    }
}

struct DoubleC {
    normal: [f64; 2],
    legacy_swe: bool,
    side: [TangentTerms; 2],
    boundary_side: Option<usize>,
}

/// Geometry stencils for `PreprocessSV` on a structure-free mesh.
pub struct TerminalVelocityFit {
    faces: Vec<DoubleC>,
    fans: Vec<NodeFan>,
    inverse_length: Vec<f64>,
    /// Start of each node's sector vectors in [`TerminalVelocities`]' flat array (+ end).
    node_offsets: std::sync::Arc<[usize]>,
}

/// A Cartesian vector on each side of every face and in each node sector.
///
/// The node sectors are stored flat (perf/2d-analysis): node `i` owns
/// `node_values[node_offsets[i]..node_offsets[i + 1]]`, so a clone is two copies instead of
/// one allocation per node. Values and their arithmetic are unchanged.
#[derive(Clone)]
pub struct TerminalVelocities {
    face_midpoints: Vec<[[f64; 2]; 2]>,
    node_values: Vec<[f64; 2]>,
    node_offsets: std::sync::Arc<[usize]>,
}

impl TerminalVelocities {
    fn node(&self, node: usize) -> &[[f64; 2]] {
        &self.node_values[self.node_offsets[node]..self.node_offsets[node + 1]]
    }

    /// Copy `other` into this field's allocations; the node sectors only `with_nodes`.
    pub(crate) fn copy_from(&mut self, other: &Self, with_nodes: bool) {
        self.face_midpoints.clone_from(&other.face_midpoints);
        if with_nodes {
            self.node_values.clone_from(&other.node_values);
            self.node_offsets.clone_from(&other.node_offsets);
        }
    }

    /// The opening sweep uses the previous field once, averaged across sides.
    pub(crate) fn initial_friction_speed(&self, face: usize) -> f64 {
        let [left, right] = self.face_midpoints[face];
        let [u, v] = [0, 1].map(|i| (left[i] + right[i]) * 0.5);
        (u * u + v * v).sqrt()
    }

    /// Magnitude of the time- and side-averaged Cartesian face velocity.
    pub fn friction_speed(&self, current: &Self, face: usize) -> f64 {
        let [old_left, old_right] = self.face_midpoints[face];
        let [new_left, new_right] = current.face_midpoints[face];
        let [u, v] =
            [0, 1].map(|i| (((old_left[i] + old_right[i]) + new_left[i]) + new_right[i]) * 0.25);
        (u * u + v * v).sqrt()
    }
}

/// The terminal fit's stencils in the flat layout of the VRAM-resident SWE engine
/// (`FuGpuSweMeshDesc`).
#[cfg(feature = "gpu-amg")]
pub(crate) struct TerminalLayout {
    /// Per face, the three tangent terms of side 0 and then of side 1.
    pub tangent_face: Vec<i32>,
    pub tangent_coef: Vec<f64>,
    /// The physical side of a perimeter face, -1 on an interior face.
    pub boundary_side: Vec<i32>,
    /// Node fan sectors (`fan_ptr` has one more entry than there are nodes).
    pub fan_ptr: Vec<i32>,
    pub fan_face: Vec<i32>,
    pub fan_next_side: Vec<i32>,
    /// Node fan cells, which are also the node sector slots of the terminal fields.
    pub fan_cell_ptr: Vec<i32>,
    pub fan_cell: Vec<i32>,
    pub fan_perimeter: Vec<u8>,
}

/// The face and node fields refreshed by a native partial-grid sweep.
pub struct ActiveTerminalStencils<'a> {
    pub faces: &'a [usize],
    pub nodes: &'a [usize],
}

impl TerminalVelocityFit {
    pub fn read(h5: &H5, area: &FlowArea) -> Result<Self, String> {
        let mesh = &area.mesh;
        let normals: Vec<_> = mesh
            .faces
            .iter()
            .map(|face| mesh.swe_normal(face))
            .collect();
        let faces = mesh
            .faces
            .iter()
            .enumerate()
            .map(|(i, face)| {
                let boundary_side = mesh.boundary_cell(i).map(|(_, sign)| usize::from(sign < 0));
                let mut side = face
                    .cells
                    .map(|cell| tangent_terms(mesh, &normals, i, cell));
                if let Some(physical) = boundary_side {
                    side[1 - physical] = side[physical];
                }
                DoubleC {
                    normal: normals[i],
                    legacy_swe: mesh.legacy_swe,
                    side,
                    boundary_side,
                }
            })
            .collect();
        let fans = read_node_fans(h5, area)?;
        let inverse_length = mesh
            .faces
            .iter()
            .map(|face| 1.0 / f64::from(face.length))
            .collect();
        let mut node_offsets = Vec::with_capacity(fans.len() + 1);
        node_offsets.push(0);
        for fan in &fans {
            node_offsets.push(node_offsets.last().unwrap() + fan.cells.len());
        }
        Ok(Self {
            faces,
            fans,
            inverse_length,
            node_offsets: node_offsets.into(),
        })
    }

    /// The stencils for the VRAM-resident engine. `None` on the HEC-RAS 6.6 rules, whose tangent
    /// sum the device does not reproduce.
    #[cfg(feature = "gpu-amg")]
    pub(crate) fn device_layout(&self) -> Option<TerminalLayout> {
        if self.faces.iter().any(|face| face.legacy_swe) {
            return None;
        }
        let index = |value: usize| i32::try_from(value).ok();
        let mut layout = TerminalLayout {
            tangent_face: Vec::with_capacity(6 * self.faces.len()),
            tangent_coef: Vec::with_capacity(6 * self.faces.len()),
            boundary_side: Vec::with_capacity(self.faces.len()),
            fan_ptr: vec![0],
            fan_face: Vec::new(),
            fan_next_side: Vec::new(),
            fan_cell_ptr: vec![0],
            fan_cell: Vec::new(),
            fan_perimeter: Vec::with_capacity(self.fans.len()),
        };
        for face in &self.faces {
            for side in &face.side {
                for &(id, coefficient) in side {
                    layout.tangent_face.push(index(id)?);
                    layout.tangent_coef.push(coefficient);
                }
            }
            layout
                .boundary_side
                .push(face.boundary_side.map_or(Some(-1), index)?);
        }
        for fan in &self.fans {
            for sector in &fan.sectors {
                layout.fan_face.push(index(sector.face)?);
                layout.fan_next_side.push(index(sector.next_side)?);
            }
            layout.fan_ptr.push(index(layout.fan_face.len())?);
            for &cell in &fan.cells {
                layout.fan_cell.push(index(cell)?);
            }
            layout.fan_cell_ptr.push(index(layout.fan_cell.len())?);
            layout.fan_perimeter.push(u8::from(fan.perimeter));
        }
        Some(layout)
    }

    pub fn empty_fields(&self) -> TerminalVelocities {
        TerminalVelocities {
            face_midpoints: vec![[[0.0; 2]; 2]; self.faces.len()],
            node_values: vec![[0.0; 2]; *self.node_offsets.last().unwrap()],
            node_offsets: self.node_offsets.clone(),
        }
    }

    /// Follow a characteristic through the mesh using the current backtrack field.
    pub fn trace_departure(
        &self,
        mesh: &Mesh,
        point: FacePoint,
        seconds: f64,
        nodes: &[[f64; 2]],
    ) -> Result<Option<FaceDeparture>, TraceError> {
        trace_from_face(
            mesh,
            point,
            seconds,
            |point| match point {
                TracePoint::Face(point) => backward_face_velocity(mesh, point, nodes),
                TracePoint::Node(node) => nodes[node].map(|value| -value),
            },
            |node, velocity| self.node_trace_host(node, velocity),
        )
    }

    /// Refresh the face vectors and then the wet node sectors. A partial
    /// sweep leaves untouched face and node vectors available to the next step.
    pub fn refresh(
        &self,
        normal_velocity: &[f64],
        area: &[f64],
        fields: &mut TerminalVelocities,
        active: Option<ActiveTerminalStencils<'_>>,
    ) -> Result<(), String> {
        self.refresh_with(None, normal_velocity, area, fields, active, true)
    }

    /// `refresh` with a worker pool. Every face vector is set from its own face, and then
    /// every node from the finished face vectors. With `with_nodes` off only the face vectors
    /// are refreshed: for SWE-LIA, which never samples a node sector (no characteristic trace),
    /// the node sectors are never read.
    pub(crate) fn refresh_with(
        &self,
        workers: Option<&rayon::ThreadPool>,
        normal_velocity: &[f64],
        area: &[f64],
        fields: &mut TerminalVelocities,
        active: Option<ActiveTerminalStencils<'_>>,
        with_nodes: bool,
    ) -> Result<(), String> {
        if normal_velocity.len() != self.faces.len()
            || area.len() != self.faces.len()
            || fields.face_midpoints.len() != self.faces.len()
            || fields.node_offsets.len() != self.fans.len() + 1
        {
            return Err("terminal velocity fit needs the mesh's full face fields".into());
        }
        let cost = crate::par::Cost::Heavy;
        if let Some(active) = active {
            if active.faces.iter().any(|&id| id >= self.faces.len())
                || active.nodes.iter().any(|&id| id >= self.fans.len())
            {
                return Err("a partial interpolation stencil ID is outside the mesh".into());
            }
            let items = active.faces.len().max(active.nodes.len());
            // Distinct face and node IDs (a partial grid lists them ascending) own disjoint
            // midpoint entries and sector ranges.
            if crate::par::pool_for(workers, items, cost).is_some()
                && active.faces.windows(2).all(|pair| pair[0] < pair[1])
                && active.nodes.windows(2).all(|pair| pair[0] < pair[1])
            {
                let TerminalVelocities {
                    face_midpoints,
                    node_values,
                    node_offsets,
                } = fields;
                {
                    let out = crate::par::DisjointSlice::new(face_midpoints);
                    crate::par::for_each(workers, cost, active.faces, |&face| {
                        // SAFETY: the face IDs are distinct.
                        *unsafe { out.element(face) } =
                            self.faces[face].velocity(normal_velocity, face, area[face]);
                    });
                }
                if !with_nodes {
                    return Ok(());
                }
                let (midpoints, offsets) = (&*face_midpoints, &**node_offsets);
                let length = node_values.len();
                let values = NodeSectors(node_values.as_mut_ptr());
                crate::par::for_each(workers, cost, active.nodes, |&node| {
                    let (start, end) = (offsets[node], offsets[node + 1]);
                    assert!(
                        start <= end && end <= length,
                        "node sector offsets out of order"
                    );
                    // SAFETY: the node IDs are distinct, so this is the only task that touches
                    // the node's sector range, which lies inside `node_values`.
                    let sectors =
                        unsafe { std::slice::from_raw_parts_mut(values.at(start), end - start) };
                    self.fans[node].refresh(midpoints, area, &self.inverse_length, sectors);
                });
                return Ok(());
            }
            let nodes: &[usize] = if with_nodes { active.nodes } else { &[] };
            self.refresh_selected(
                normal_velocity,
                area,
                fields,
                active.faces.iter().copied(),
                nodes.iter().copied(),
            );
        } else if workers.is_some() {
            crate::par::each_mut(
                workers,
                crate::par::Cost::Heavy,
                &mut fields.face_midpoints,
                |face, midpoint| {
                    *midpoint = self.faces[face].velocity(normal_velocity, face, area[face]);
                },
            );
            if !with_nodes {
                return Ok(());
            }
            let TerminalVelocities {
                face_midpoints: midpoints,
                node_values,
                node_offsets,
            } = fields;
            let (midpoints, offsets) = (&*midpoints, &**node_offsets);
            let length = node_values.len();
            let values = NodeSectors(node_values.as_mut_ptr());
            crate::par::for_range(workers, cost, self.fans.len(), |node| {
                let (start, end) = (offsets[node], offsets[node + 1]);
                assert!(
                    start <= end && end <= length,
                    "node sector offsets out of order"
                );
                // SAFETY: each node index is visited once, and its sector range lies inside
                // `node_values` and is disjoint from every other node's.
                let sectors =
                    unsafe { std::slice::from_raw_parts_mut(values.at(start), end - start) };
                self.fans[node].refresh(midpoints, area, &self.inverse_length, sectors);
            });
        } else {
            self.refresh_selected(
                normal_velocity,
                area,
                fields,
                0..self.faces.len(),
                0..if with_nodes { self.fans.len() } else { 0 },
            );
        }
        Ok(())
    }

    fn refresh_selected(
        &self,
        normal_velocity: &[f64],
        area: &[f64],
        fields: &mut TerminalVelocities,
        faces: impl Iterator<Item = usize>,
        nodes: impl Iterator<Item = usize>,
    ) {
        for face in faces {
            fields.face_midpoints[face] =
                self.faces[face].velocity(normal_velocity, face, area[face]);
        }
        for node in nodes {
            let TerminalVelocities {
                face_midpoints,
                node_values,
                node_offsets,
            } = fields;
            self.fans[node].refresh(
                face_midpoints,
                area,
                &self.inverse_length,
                &mut node_values[node_offsets[node]..node_offsets[node + 1]],
            );
        }
    }

    /// Blend the two ends of the last trace segment, then project onto the
    /// target face's normal and tangent.
    pub fn departure_components(
        &self,
        mesh: &Mesh,
        fields: &TerminalVelocities,
        target: usize,
        departure: FaceDeparture,
    ) -> [f64; 2] {
        let sample = |point| match point {
            TracePoint::Face(point) => self.sample(mesh, fields, departure.cell, point),
            TracePoint::Node(node) => self
                .node_sample(fields, node, departure.cell)
                .unwrap_or_default(),
        };
        let entry = sample(departure.entry);
        let exit = sample(departure.exit);
        let w = departure.travel_fraction;
        let velocity = [0, 1].map(|i| (1.0 - w) * entry[i] + w * exit[i]);
        face_velocity_components(velocity, self.faces[target].normal)
    }

    /// The face's own velocity on its normal and tangent: `normal_velocity` with the tangent of
    /// the side-averaged midpoint vector in `fields`.
    pub fn local_components(
        &self,
        fields: &TerminalVelocities,
        face: usize,
        normal_velocity: f64,
    ) -> [f64; 2] {
        let [left, right] = fields.face_midpoints[face];
        let mean = [0, 1].map(|i| (left[i] + right[i]) * 0.5);
        let tangent = face_velocity_components(mean, self.faces[face].normal)[1];
        [normal_velocity, tangent]
    }

    /// Sample the cell side of a face point using the terminal fields.
    pub fn sample(
        &self,
        mesh: &Mesh,
        fields: &TerminalVelocities,
        cell: usize,
        point: FacePoint,
    ) -> [f64; 2] {
        let face = &mesh.faces[point.face];
        let side = usize::from(face.cells[0] != cell);
        let midpoint = fields.face_midpoints[point.face][side];
        let node = face.points[usize::from(point.fraction > 0.5)];
        terminal_face_velocity(
            point.fraction,
            midpoint,
            self.node_sample(fields, node, cell),
        )
    }

    fn node_sample(
        &self,
        fields: &TerminalVelocities,
        node: usize,
        cell: usize,
    ) -> Option<[f64; 2]> {
        let side = self.fans[node].cells.iter().position(|&id| id == cell)?;
        Some(fields.node(node)[side])
    }

    fn node_trace_host(&self, node: usize, [u, v]: [f64; 2]) -> Option<NodeHost> {
        let fan = &self.fans[node];
        let n = fan.sectors.len();
        let tolerance = 1e-12 * (u * u + v * v);
        let signed_projection = |i: usize| {
            let sector = fan.sectors[i];
            let [nx, ny] = self.faces[sector.face].normal;
            let projection = nx * u + ny * v;
            let signed_square = projection * projection.abs();
            if sector.next_side == 1 {
                signed_square
            } else {
                -signed_square
            }
        };
        // Interior fans wrap across the last and first rays. A perimeter
        // fan has an extra ghost cell at the start of its ordered cells.
        let offset = usize::from(fan.perimeter);
        let inside = (0..n.saturating_sub(offset)).rev().find(|&i| {
            signed_projection(i) <= tolerance && signed_projection((i + 1) % n) >= -tolerance
        });
        match inside {
            Some(i) => Some(NodeHost {
                cell: fan.cells[i + offset],
                continues: true,
            }),
            None => fan.cells.first().map(|&cell| NodeHost {
                cell,
                continues: false,
            }),
        }
    }
}

impl DoubleC {
    fn velocity(&self, normal_velocity: &[f64], face: usize, area: f64) -> [[f64; 2]; 2] {
        let [nx, ny] = self.normal;
        let vn = normal_velocity[face];
        let mut tangent = self.side.map(|row| {
            let term = |(face, coefficient): (usize, f64)| coefficient * normal_velocity[face];
            if self.legacy_swe {
                row.into_iter().fold(0.0, |sum, entry| sum + term(entry))
            } else {
                ordered_row_product(0, row.len(), |i| term(row[i]))
            }
        });
        if let Some(side) = self.boundary_side {
            tangent = [tangent[side]; 2];
        } else if area > 0.0 {
            tangent = [(tangent[0] + tangent[1]) * 0.5; 2];
        }
        tangent.map(|vt| [vn * nx - vt * ny, vn * ny + vt * nx])
    }
}

fn tangent_terms(mesh: &Mesh, normals: &[[f64; 2]], face: usize, cell: usize) -> TangentTerms {
    let ring = mesh.cell_faces(cell);
    let Some(i) = ring.iter().position(|edge| edge.face == face) else {
        return [(face, 0.0); 3];
    };
    if ring.len() < 3 {
        return [(face, 0.0); 3];
    }
    let ids = [
        face,
        ring[(i + ring.len() - 1) % ring.len()].face,
        ring[(i + 1) % ring.len()].face,
    ];
    let [[nx, ny], [px, py], [qx, qy]] = ids.map(|id| normals[id]);
    let xx = (nx * nx + px * px) + qx * qx;
    let xy = (nx * ny + px * py) + qx * qy;
    let yy = (ny * ny + py * py) + qy * qy;
    let determinant = xx * yy - xy * xy;
    if determinant.abs() < 1e-10 {
        return [(face, 0.0); 3];
    }
    let inverse = 1.0 / determinant;
    let x_weight = (-(nx * xy) - ny * yy) * inverse;
    let y_weight = (nx * xx + ny * xy) * inverse;
    // Native packs the side stencil after dropping negligible coefficients.
    let mut terms = ids.map(|id| {
        let coefficient = x_weight * normals[id][0] + y_weight * normals[id][1];
        (
            id,
            if coefficient.abs() > 1e-15 {
                coefficient
            } else {
                0.0
            },
        )
    });
    terms.sort_unstable_by_key(|&(id, _)| id);
    terms
}

impl NodeFan {
    fn refresh(
        &self,
        midpoint: &[[[f64; 2]; 2]],
        area: &[f64],
        inv: &[f64],
        values: &mut [[f64; 2]],
    ) {
        let n = self.sectors.len();
        if n <= usize::from(self.perimeter) {
            values.fill([0.0; 2]);
            return;
        }
        // Break positions, on the stack for ordinary fans (no heap allocation per node).
        let mut stack = [0usize; 32];
        let mut heap = Vec::new();
        let mut count = 0;
        for (i, sector) in self.sectors.iter().enumerate() {
            let end = self.perimeter && (i == 0 || i == n - 1);
            if end || area[sector.face] <= 0.0 {
                if count < stack.len() {
                    stack[count] = i;
                } else {
                    if heap.is_empty() {
                        heap.extend_from_slice(&stack);
                    }
                    heap.push(i);
                }
                count += 1;
            }
        }
        let breaks: &[usize] = if count <= stack.len() {
            &stack[..count]
        } else {
            &heap
        };
        if breaks.is_empty() {
            values.fill(self.average(midpoint, inv, 0, n, false));
            return;
        }

        for (i, &start) in breaks.iter().enumerate() {
            let end = match breaks.get(i + 1) {
                Some(&end) => end,
                None if self.perimeter => break,
                None => n + breaks[0],
            };
            let velocity = self.average(midpoint, inv, start, end, true);
            for j in start..end {
                let cell_slot = if self.perimeter { j + 1 } else { j % n };
                values[cell_slot] = velocity;
            }
        }
        if self.perimeter {
            values[0] = values[1];
            values[n] = values[n - 1];
        }
    }

    fn average(
        &self,
        midpoint: &[[[f64; 2]; 2]],
        inv: &[f64],
        start: usize,
        end: usize,
        bounded: bool,
    ) -> [f64; 2] {
        let n = self.sectors.len();
        let (mut sum, mut weight) = ([0.0; 2], 0.0);
        let mut next = start;
        if bounded {
            let entry = self.sectors[start % n];
            weight = inv[entry.face];
            sum = midpoint[entry.face][entry.next_side].map(|v| v * weight);
            next += 1;
        }
        for i in next..end + usize::from(bounded) {
            let item = self.sectors[i % n];
            let mid = midpoint[item.face];
            let velocity = if bounded && i == end {
                mid[1 - item.next_side]
            } else {
                [(mid[0][0] + mid[1][0]) * 0.5, (mid[0][1] + mid[1][1]) * 0.5]
            };
            let w = inv[item.face];
            weight += w;
            sum[0] += velocity[0] * w;
            sum[1] += velocity[1] * w;
        }
        [sum[0] / weight, sum[1] / weight]
    }
}

fn read_node_fans(h5: &H5, area: &FlowArea) -> Result<Vec<NodeFan>, String> {
    let mesh = &area.mesh;
    let count = mesh.face_points.len();
    let path = |field: &str| format!("{AREAS}/{}/FacePoints {field}", area.name);
    let faces = rows::<2, _>(
        h5.i32_array(&path("Face and Orientation Values"))?,
        "node faces",
    )?;
    let face_ranges = ranges(
        h5.i32_array(&path("Face and Orientation Info"))?,
        count,
        faces.len(),
        "node faces",
    )?;
    let (_, cells) = h5.i32_array(&path("Cell Index Values"))?;
    let cell_ranges = ranges(
        h5.i32_array(&path("Cell Info"))?,
        count,
        cells.len(),
        "node cells",
    )?;
    let (_, perimeter) = h5.i32_array(&path("Is Perimeter"))?;
    if perimeter.len() != count {
        return Err("invalid node perimeter flags".into());
    }
    face_ranges
        .into_iter()
        .zip(cell_ranges)
        .zip(perimeter)
        .enumerate()
        .map(|(node, ((fr, cr), flag))| {
            let perimeter = flag != 0;
            if cr.len() != fr.len() + usize::from(perimeter) {
                return Err(format!("node {node}: inconsistent cell sector count"));
            }
            let sectors = faces[fr]
                .iter()
                .map(|&[face, orientation]| {
                    let face = face as usize;
                    if !matches!(orientation, -1 | 1)
                        || !mesh
                            .faces
                            .get(face)
                            .is_some_and(|f| f.points.contains(&node))
                    {
                        return Err(format!("node {node}: invalid face {face}"));
                    }
                    Ok(FaceSector {
                        face,
                        next_side: usize::from(orientation > 0),
                    })
                })
                .collect::<Result<_, _>>()?;
            let cells: Vec<_> = cells[cr].iter().map(|&cell| cell as usize).collect();
            if cells.iter().any(|&cell| cell >= mesh.cells.len()) {
                return Err(format!("node {node}: invalid cell index"));
            }
            Ok(NodeFan {
                sectors,
                cells,
                perimeter,
            })
        })
        .collect()
}
