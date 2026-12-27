//! Side-specific face and node velocities for sampling a departure point.

use fast_unsteady_bundle::hdf::H5;

use super::advection::{
    FaceDeparture, FacePoint, FaceTrace, NodeHost, TraceCells, TraceError, TracePoint,
    backward_face_velocity, trace_from_face_compact, trace_from_face_with_normals,
};
use super::face_velocity_components;
use super::velocity::terminal_face_velocity;
use crate::geometry::{AREAS, FlowArea, ranges, rows};
use crate::mesh::Mesh;

const NO_SLOT: u32 = u32::MAX;

/// Flat CSR storage for all node fans (eliminates per-node heap `Vec`s and pointer chasing).
struct NodeFans {
    /// Start of each node's sectors in `sectors` (+ end).
    sector_offsets: Vec<u32>,
    /// Packed `(face << 1) | next_side` per sector.
    sectors: Vec<u32>,
    /// Start of each node's cells in `cells` and `TerminalVelocities::node_values` (+ end).
    cell_offsets: std::sync::Arc<[u32]>,
    /// Cell IDs of each node's sectors.
    cells: Vec<u32>,
    /// Nonzero for perimeter nodes.
    perimeter: Vec<u8>,
}

impl NodeFans {
    #[inline]
    fn len(&self) -> usize {
        self.perimeter.len()
    }

    #[inline]
    fn sector_slice(&self, node: usize) -> &[u32] {
        let start = self.sector_offsets[node] as usize;
        let end = self.sector_offsets[node + 1] as usize;
        &self.sectors[start..end]
    }

    #[inline]
    fn cell_slice(&self, node: usize) -> &[u32] {
        let start = self.cell_offsets[node] as usize;
        let end = self.cell_offsets[node + 1] as usize;
        &self.cells[start..end]
    }

    #[inline]
    fn refresh_node(
        &self,
        node: usize,
        midpoint: &[[[f64; 2]; 2]],
        area: &[f64],
        inv: &[f64],
        values: &mut [[f64; 2]],
    ) {
        let sectors = self.sector_slice(node);
        let n = sectors.len();
        let perimeter = self.perimeter[node] != 0;
        if n <= usize::from(perimeter) {
            values.fill([0.0; 2]);
            return;
        }
        // Break positions, on the stack for ordinary fans (no heap allocation per node).
        let mut stack = [0usize; 32];
        let mut heap = Vec::new();
        let mut count;
        if perimeter {
            stack[0] = 0;
            count = 1;
            for (i, &packed) in sectors.iter().enumerate().take(n - 1).skip(1) {
                let face = (packed >> 1) as usize;
                if area[face] <= 0.0 {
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
            if count < stack.len() {
                stack[count] = n - 1;
            } else {
                if heap.is_empty() {
                    heap.extend_from_slice(&stack);
                }
                heap.push(n - 1);
            }
            count += 1;
        } else {
            // Single-pass wet-interior fast path: accumulate `(sum0, sum1, weight)` while
            // checking for dry faces. If all faces are wet (common interior case), return
            // without a second pass over `sectors`; otherwise collect remaining dry breaks.
            let (mut sum0, mut sum1, mut weight) = (0.0, 0.0, 0.0);
            let mut dry_at = None;
            for (i, &packed) in sectors.iter().enumerate() {
                let face = (packed >> 1) as usize;
                if area[face] <= 0.0 {
                    dry_at = Some(i);
                    break;
                }
                let mid = midpoint[face];
                let v0 = (mid[0][0] + mid[1][0]) * 0.5;
                let v1 = (mid[0][1] + mid[1][1]) * 0.5;
                let w = inv[face];
                weight += w;
                sum0 += v0 * w;
                sum1 += v1 * w;
            }
            let Some(first_dry) = dry_at else {
                values.fill([sum0 / weight, sum1 / weight]);
                return;
            };
            stack[0] = first_dry;
            count = 1;
            for (i, &packed) in sectors.iter().enumerate().skip(first_dry + 1) {
                let face = (packed >> 1) as usize;
                if area[face] <= 0.0 {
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
        }
        let breaks: &[usize] = if count <= stack.len() {
            &stack[..count]
        } else {
            &heap
        };

        for (i, &start) in breaks.iter().enumerate() {
            let end = match breaks.get(i + 1) {
                Some(&end) => end,
                None if perimeter => break,
                None => n + breaks[0],
            };
            let velocity = average_bounded(sectors, midpoint, inv, start, end);
            if perimeter {
                values[start + 1..end + 1].fill(velocity);
            } else {
                for j in start..end {
                    let cell_slot = if j >= n { j - n } else { j };
                    values[cell_slot] = velocity;
                }
            }
        }
        if perimeter {
            values[0] = values[1];
            values[n] = values[n - 1];
        }
    }
}

#[inline]
fn average_bounded(
    sectors: &[u32],
    midpoint: &[[[f64; 2]; 2]],
    inv: &[f64],
    start: usize,
    end: usize,
) -> [f64; 2] {
    let n = sectors.len();
    let s0 = if start >= n { start - n } else { start };
    let packed0 = sectors[s0];
    let face0 = (packed0 >> 1) as usize;
    let next0 = (packed0 & 1) as usize;
    let mut weight = inv[face0];
    let m0 = midpoint[face0][next0];
    let (mut sum0, mut sum1) = (m0[0] * weight, m0[1] * weight);
    for i in start + 1..end {
        let idx = if i >= n { i - n } else { i };
        let face = (sectors[idx] >> 1) as usize;
        let mid = midpoint[face];
        let v0 = (mid[0][0] + mid[1][0]) * 0.5;
        let v1 = (mid[0][1] + mid[1][1]) * 0.5;
        let w = inv[face];
        weight += w;
        sum0 += v0 * w;
        sum1 += v1 * w;
    }
    let se = if end >= n { end - n } else { end };
    let packede = sectors[se];
    let facee = (packede >> 1) as usize;
    let preve = 1 - (packede & 1) as usize;
    let ve = midpoint[facee][preve];
    let we = inv[facee];
    weight += we;
    sum0 += ve[0] * we;
    sum1 += ve[1] * we;
    [sum0 / weight, sum1 / weight]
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
    side_faces: [[u32; 3]; 2],
    side_coefs: [[f64; 3]; 2],
    /// Physical side (`0` or `1`) on a perimeter face, `-1` on an interior face.
    boundary_side: i8,
}

/// Geometry stencils for `PreprocessSV` on a structure-free mesh.
pub struct TerminalVelocityFit {
    legacy_swe: bool,
    faces: Vec<DoubleC>,
    fans: NodeFans,
    inverse_length: Vec<f64>,
    /// Compact 48-byte per-face trace & corner-slot table (normal, cells, points, corner_slot).
    face_trace: Vec<FaceTrace>,
    /// Compact CSR of physical-cell directed edges for `first_crossing_compact`.
    trace_cells: Option<TraceCells>,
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
    node_offsets: std::sync::Arc<[u32]>,
}

impl TerminalVelocities {
    #[inline]
    fn node(&self, node: usize) -> &[[f64; 2]] {
        let start = self.node_offsets[node] as usize;
        let end = self.node_offsets[node + 1] as usize;
        &self.node_values[start..end]
    }

    /// Copy `other` into this field's allocations; the node sectors only `with_nodes`.
    pub(crate) fn copy_from(&mut self, other: &Self, with_nodes: bool) {
        self.face_midpoints.clone_from(&other.face_midpoints);
        if with_nodes {
            self.node_values.clone_from(&other.node_values);
            self.node_offsets.clone_from(&other.node_offsets);
        }
    }

    /// Parallelized `copy_from` on `workers` for large meshes.
    pub(crate) fn copy_from_par(
        &mut self,
        workers: Option<&rayon::ThreadPool>,
        other: &Self,
        with_nodes: bool,
    ) {
        if workers.is_none() {
            self.copy_from(other, with_nodes);
            return;
        }
        if self.face_midpoints.len() == other.face_midpoints.len() {
            let src = &other.face_midpoints;
            let dst = crate::par::DisjointSlice::new(&mut self.face_midpoints);
            crate::par::for_chunks(workers, crate::par::Cost::Memory, src.len(), |range| {
                // SAFETY: `for_chunks` yields disjoint ranges inside `0..len`.
                unsafe { dst.range_mut(range.clone()) }.copy_from_slice(&src[range]);
            });
        } else {
            self.face_midpoints.clone_from(&other.face_midpoints);
        }
        if with_nodes {
            if self.node_values.len() == other.node_values.len() {
                let src = &other.node_values;
                let dst = crate::par::DisjointSlice::new(&mut self.node_values);
                crate::par::for_chunks(workers, crate::par::Cost::Memory, src.len(), |range| {
                    // SAFETY: `for_chunks` yields disjoint ranges inside `0..len`.
                    unsafe { dst.range_mut(range.clone()) }.copy_from_slice(&src[range]);
                });
            } else {
                self.node_values.clone_from(&other.node_values);
            }
            self.node_offsets.clone_from(&other.node_offsets);
        }
    }

    /// Append every value with its exact bits.
    pub(super) fn encode(&self, out: &mut crate::checkpoint::Writer) {
        let Self {
            face_midpoints,
            node_values,
            node_offsets,
        } = self;
        out.f64s(face_midpoints.as_flattened().as_flattened());
        out.f64s(node_values.as_flattened());
        out.u64(node_offsets.len() as u64);
        for &offset in node_offsets.iter() {
            out.u64(offset as u64);
        }
    }

    /// Whether `other` holds as many faces and the same node layout.
    pub(super) fn same_layout(&self, other: &Self) -> bool {
        self.face_midpoints.len() == other.face_midpoints.len()
            && self.node_values.len() == other.node_values.len()
            && self.node_offsets == other.node_offsets
    }

    /// The opening sweep uses the previous field once, averaged across sides.
    #[inline]
    pub(crate) fn initial_friction_speed(&self, face: usize) -> f64 {
        let [left, right] = self.face_midpoints[face];
        let u = (left[0] + right[0]) * 0.5;
        let v = (left[1] + right[1]) * 0.5;
        (u * u + v * v).sqrt()
    }

    /// Magnitude of the time- and side-averaged Cartesian face velocity.
    #[inline]
    pub fn friction_speed(&self, current: &Self, face: usize) -> f64 {
        let [old_left, old_right] = self.face_midpoints[face];
        let [new_left, new_right] = current.face_midpoints[face];
        let u = (((old_left[0] + old_right[0]) + new_left[0]) + new_right[0]) * 0.25;
        let v = (((old_left[1] + old_right[1]) + new_left[1]) + new_right[1]) * 0.25;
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
        if mesh.faces.len() >= (u32::MAX as usize) >> 1 || mesh.cells.len() >= u32::MAX as usize {
            return Err("mesh exceeds 32-bit SWE terminal fit index capacity".into());
        }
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
                    side_faces: side.map(|row| row.map(|(id, _)| id as u32)),
                    side_coefs: side.map(|row| row.map(|(_, coef)| coef)),
                    boundary_side: boundary_side.map_or(-1, |s| s as i8),
                }
            })
            .collect();
        let fans = read_node_fans(h5, area)?;
        let inverse_length = mesh
            .faces
            .iter()
            .map(|face| 1.0 / f64::from(face.length))
            .collect();
        let mut face_trace = Vec::with_capacity(mesh.faces.len());
        for (i, face) in mesh.faces.iter().enumerate() {
            let mut corner_slot = [[NO_SLOT; 2]; 2];
            for (side, &cell) in face.cells.iter().enumerate() {
                let cell_u32 = cell as u32;
                for (end, &node) in face.points.iter().enumerate() {
                    let start = fans.cell_offsets[node] as usize;
                    let end_off = fans.cell_offsets[node + 1] as usize;
                    if let Some(pos) = fans.cells[start..end_off]
                        .iter()
                        .position(|&id| id == cell_u32)
                    {
                        corner_slot[side][end] = (start + pos) as u32;
                    }
                }
            }
            face_trace.push(FaceTrace {
                normal: normals[i],
                cells: [face.cells[0] as u32, face.cells[1] as u32],
                points: [face.points[0] as u32, face.points[1] as u32],
                corner_slot,
            });
        }
        let trace_cells = TraceCells::build(mesh);
        Ok(Self {
            legacy_swe: mesh.legacy_swe,
            faces,
            fans,
            inverse_length,
            face_trace,
            trace_cells,
        })
    }

    /// Precomputed SWE face normal (`mesh.swe_normal`).
    #[inline]
    pub(super) fn normal(&self, face: usize) -> [f64; 2] {
        self.face_trace[face].normal
    }

    /// Packed `(face << 1) | next_side` sectors incident to `node`.
    #[inline]
    pub(super) fn node_sectors(&self, node: usize) -> &[u32] {
        self.fans.sector_slice(node)
    }

    /// The stencils for the VRAM-resident engine. `None` on the HEC-RAS 6.6 rules, whose tangent
    /// sum the device does not reproduce.
    #[cfg(feature = "gpu-amg")]
    pub(crate) fn device_layout(&self) -> Option<TerminalLayout> {
        if self.legacy_swe {
            return None;
        }
        let index = |value: usize| i32::try_from(value).ok();
        let mut layout = TerminalLayout {
            tangent_face: Vec::with_capacity(6 * self.faces.len()),
            tangent_coef: Vec::with_capacity(6 * self.faces.len()),
            boundary_side: Vec::with_capacity(self.faces.len()),
            fan_ptr: self
                .fans
                .sector_offsets
                .iter()
                .map(|&v| i32::try_from(v).ok())
                .collect::<Option<Vec<_>>>()?,
            fan_face: Vec::with_capacity(self.fans.sectors.len()),
            fan_next_side: Vec::with_capacity(self.fans.sectors.len()),
            fan_cell_ptr: self
                .fans
                .cell_offsets
                .iter()
                .map(|&v| i32::try_from(v).ok())
                .collect::<Option<Vec<_>>>()?,
            fan_cell: self
                .fans
                .cells
                .iter()
                .map(|&v| i32::try_from(v).ok())
                .collect::<Option<Vec<_>>>()?,
            fan_perimeter: self.fans.perimeter.clone(),
        };
        for face in &self.faces {
            for s in 0..2 {
                for k in 0..3 {
                    layout
                        .tangent_face
                        .push(index(face.side_faces[s][k] as usize)?);
                    layout.tangent_coef.push(face.side_coefs[s][k]);
                }
            }
            layout.boundary_side.push(i32::from(face.boundary_side));
        }
        for &packed in &self.fans.sectors {
            layout.fan_face.push(index((packed >> 1) as usize)?);
            layout.fan_next_side.push(i32::from((packed & 1) as u8));
        }
        Some(layout)
    }

    pub fn empty_fields(&self) -> TerminalVelocities {
        TerminalVelocities {
            face_midpoints: vec![[[0.0; 2]; 2]; self.faces.len()],
            node_values: vec![[0.0; 2]; *self.fans.cell_offsets.last().unwrap() as usize],
            node_offsets: self.fans.cell_offsets.clone(),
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
        let precomputed = crate::tuning::switches().trace_edges;
        self.trace_departure_fast(mesh, point, seconds, nodes, precomputed)
    }

    /// [`Self::trace_departure`] with precomputed face normals and a hoisted `precomputed_edges`
    /// flag. Bitwise identical to [`Self::trace_departure`].
    #[inline]
    pub(super) fn trace_departure_fast(
        &self,
        mesh: &Mesh,
        point: FacePoint,
        seconds: f64,
        nodes: &[[f64; 2]],
        precomputed_edges: bool,
    ) -> Result<Option<FaceDeparture>, TraceError> {
        if precomputed_edges && let Some(trace_cells) = &self.trace_cells {
            return trace_from_face_compact(
                mesh.physical_cell_count,
                trace_cells,
                &self.face_trace,
                nodes,
                point,
                seconds,
                |node, velocity| self.node_trace_host(node, velocity),
            );
        }
        trace_from_face_with_normals(
            mesh,
            point,
            seconds,
            precomputed_edges,
            |face| self.face_trace[face].normal,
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
        if let Some(active) = active {
            if active.faces.iter().any(|&id| id >= self.faces.len())
                || active.nodes.iter().any(|&id| id >= self.fans.len())
            {
                return Err("a partial interpolation stencil ID is outside the mesh".into());
            }
            let ascending = active.faces.windows(2).all(|pair| pair[0] < pair[1])
                && active.nodes.windows(2).all(|pair| pair[0] < pair[1]);
            if ascending {
                self.refresh_ascending(
                    workers,
                    normal_velocity,
                    area,
                    fields,
                    Some(active),
                    with_nodes,
                );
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
            return Ok(());
        }
        self.refresh_ascending(workers, normal_velocity, area, fields, None, with_nodes);
        Ok(())
    }

    /// [`Self::refresh_with`] for a `PartialGrid`'s already validated, strictly ascending
    /// active face and node lists (or the full mesh when `active` is `None`).
    pub(crate) fn refresh_ascending(
        &self,
        workers: Option<&rayon::ThreadPool>,
        normal_velocity: &[f64],
        area: &[f64],
        fields: &mut TerminalVelocities,
        active: Option<ActiveTerminalStencils<'_>>,
        with_nodes: bool,
    ) {
        debug_assert_eq!(normal_velocity.len(), self.faces.len());
        debug_assert_eq!(area.len(), self.faces.len());
        debug_assert_eq!(fields.face_midpoints.len(), self.faces.len());
        debug_assert_eq!(fields.node_offsets.len(), self.fans.len() + 1);
        let legacy = self.legacy_swe;
        let cost = crate::par::Cost::Light;
        if let Some(active) = active {
            debug_assert!(active.faces.windows(2).all(|pair| pair[0] < pair[1]));
            debug_assert!(active.nodes.windows(2).all(|pair| pair[0] < pair[1]));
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
                        self.faces[face].velocity(legacy, normal_velocity, face, area[face]);
                });
            }
            if !with_nodes {
                return;
            }
            let (midpoints, offsets) = (&*face_midpoints, &**node_offsets);
            let length = node_values.len();
            let values = NodeSectors(node_values.as_mut_ptr());
            crate::par::for_each(workers, cost, active.nodes, |&node| {
                let (start, end) = (offsets[node] as usize, offsets[node + 1] as usize);
                debug_assert!(start <= end && end <= length);
                // SAFETY: the node IDs are distinct, so this is the only task that touches
                // the node's sector range, which lies inside `node_values`.
                let sectors =
                    unsafe { std::slice::from_raw_parts_mut(values.at(start), end - start) };
                self.fans
                    .refresh_node(node, midpoints, area, &self.inverse_length, sectors);
            });
        } else {
            crate::par::each_mut(
                workers,
                cost,
                &mut fields.face_midpoints,
                |face, midpoint| {
                    *midpoint =
                        self.faces[face].velocity(legacy, normal_velocity, face, area[face]);
                },
            );
            if !with_nodes {
                return;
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
                let (start, end) = (offsets[node] as usize, offsets[node + 1] as usize);
                debug_assert!(start <= end && end <= length);
                // SAFETY: each node index is visited once, and its sector range lies inside
                // `node_values` and is disjoint from every other node's.
                let sectors =
                    unsafe { std::slice::from_raw_parts_mut(values.at(start), end - start) };
                self.fans
                    .refresh_node(node, midpoints, area, &self.inverse_length, sectors);
            });
        }
    }

    fn refresh_selected(
        &self,
        normal_velocity: &[f64],
        area: &[f64],
        fields: &mut TerminalVelocities,
        faces: impl Iterator<Item = usize>,
        nodes: impl Iterator<Item = usize>,
    ) {
        let legacy = self.legacy_swe;
        for face in faces {
            fields.face_midpoints[face] =
                self.faces[face].velocity(legacy, normal_velocity, face, area[face]);
        }
        for node in nodes {
            let TerminalVelocities {
                face_midpoints,
                node_values,
                node_offsets,
            } = fields;
            let start = node_offsets[node] as usize;
            let end = node_offsets[node + 1] as usize;
            self.fans.refresh_node(
                node,
                face_midpoints,
                area,
                &self.inverse_length,
                &mut node_values[start..end],
            );
        }
    }

    /// Blend the two ends of the last trace segment, then project onto the
    /// target face's normal and tangent.
    #[inline]
    pub fn departure_components(
        &self,
        _mesh: &Mesh,
        fields: &TerminalVelocities,
        target: usize,
        departure: FaceDeparture,
    ) -> [f64; 2] {
        let sample = |point| match point {
            TracePoint::Face(point) => self.sample_compact(fields, departure.cell, point),
            TracePoint::Node(node) => self
                .node_sample(fields, node, departure.cell)
                .unwrap_or_default(),
        };
        let entry = sample(departure.entry);
        let w = departure.travel_fraction;
        let exit = if w == 0.0 && departure.exit == departure.entry {
            entry
        } else {
            sample(departure.exit)
        };
        let velocity = [
            (1.0 - w) * entry[0] + w * exit[0],
            (1.0 - w) * entry[1] + w * exit[1],
        ];
        face_velocity_components(velocity, self.face_trace[target].normal)
    }

    /// The face's own velocity on its normal and tangent: `normal_velocity` with the tangent of
    /// the side-averaged midpoint vector in `fields`.
    #[inline]
    pub fn local_components(
        &self,
        fields: &TerminalVelocities,
        face: usize,
        normal_velocity: f64,
    ) -> [f64; 2] {
        let [left, right] = fields.face_midpoints[face];
        let mean = [(left[0] + right[0]) * 0.5, (left[1] + right[1]) * 0.5];
        let tangent = face_velocity_components(mean, self.face_trace[face].normal)[1];
        [normal_velocity, tangent]
    }

    /// Sample the cell side of a face point using the terminal fields.
    #[inline]
    pub fn sample(
        &self,
        _mesh: &Mesh,
        fields: &TerminalVelocities,
        cell: usize,
        point: FacePoint,
    ) -> [f64; 2] {
        self.sample_compact(fields, cell, point)
    }

    #[inline]
    fn sample_compact(
        &self,
        fields: &TerminalVelocities,
        cell: usize,
        point: FacePoint,
    ) -> [f64; 2] {
        let ft = &self.face_trace[point.face];
        let cell_u32 = cell as u32;
        let side = usize::from(ft.cells[0] != cell_u32);
        let midpoint = fields.face_midpoints[point.face][side];
        // `terminal_face_velocity(0.5, midpoint, endpoint)` always returns `midpoint` regardless
        // of `endpoint` (Some or None), so skip the node fan lookup on face midpoints.
        if point.fraction == 0.5 {
            return midpoint;
        }
        let end = usize::from(point.fraction > 0.5);
        let endpoint = if ft.cells[side] == cell_u32 {
            let slot = ft.corner_slot[side][end];
            (slot != NO_SLOT).then(|| fields.node_values[slot as usize])
        } else {
            self.node_sample(fields, ft.points[end] as usize, cell)
        };
        terminal_face_velocity(point.fraction, midpoint, endpoint)
    }

    #[inline]
    fn node_sample(
        &self,
        fields: &TerminalVelocities,
        node: usize,
        cell: usize,
    ) -> Option<[f64; 2]> {
        let cell_u32 = cell as u32;
        let side = self
            .fans
            .cell_slice(node)
            .iter()
            .position(|&id| id == cell_u32)?;
        Some(fields.node(node)[side])
    }

    #[inline]
    fn node_trace_host(&self, node: usize, [u, v]: [f64; 2]) -> Option<NodeHost> {
        let sectors = self.fans.sector_slice(node);
        let cells = self.fans.cell_slice(node);
        let perimeter = self.fans.perimeter[node] != 0;
        let n = sectors.len();
        let tolerance = 1e-12 * (u * u + v * v);
        let signed_projection = |i: usize| {
            let packed = sectors[i];
            let face = (packed >> 1) as usize;
            let [nx, ny] = self.faces[face].normal;
            let projection = nx * u + ny * v;
            let signed_square = projection * projection.abs();
            if (packed & 1) == 1 {
                signed_square
            } else {
                -signed_square
            }
        };
        // Interior fans wrap across the last and first rays. A perimeter
        // fan has an extra ghost cell at the start of its ordered cells.
        let offset = usize::from(perimeter);
        let inside = (0..n.saturating_sub(offset)).rev().find(|&i| {
            let next = if i + 1 == n { 0 } else { i + 1 };
            signed_projection(i) <= tolerance && signed_projection(next) >= -tolerance
        });
        match inside {
            Some(i) => Some(NodeHost {
                cell: cells[i + offset] as usize,
                continues: true,
            }),
            None => cells.first().map(|&cell| NodeHost {
                cell: cell as usize,
                continues: false,
            }),
        }
    }
}

impl DoubleC {
    #[inline]
    fn side_tangent(&self, legacy_swe: bool, normal_velocity: &[f64], side: usize) -> f64 {
        let f = self.side_faces[side];
        let c = self.side_coefs[side];
        let t0 = c[0] * normal_velocity[f[0] as usize];
        let t1 = c[1] * normal_velocity[f[1] as usize];
        let t2 = c[2] * normal_velocity[f[2] as usize];
        if legacy_swe {
            ((0.0 + t0) + t1) + t2
        } else {
            // Matches `ordered_row_product(0, 3, ...)` (descending tail from 0.0).
            ((0.0 + t2) + t1) + t0
        }
    }

    #[inline]
    fn velocity(
        &self,
        legacy_swe: bool,
        normal_velocity: &[f64],
        face: usize,
        area: f64,
    ) -> [[f64; 2]; 2] {
        let [nx, ny] = self.normal;
        let vn = normal_velocity[face];
        let tangent = if self.boundary_side >= 0 {
            let t = self.side_tangent(legacy_swe, normal_velocity, self.boundary_side as usize);
            [t, t]
        } else {
            let t0 = self.side_tangent(legacy_swe, normal_velocity, 0);
            let t1 = self.side_tangent(legacy_swe, normal_velocity, 1);
            if area > 0.0 {
                let mean = (t0 + t1) * 0.5;
                [mean, mean]
            } else {
                [t0, t1]
            }
        };
        [
            [vn * nx - tangent[0] * ny, vn * ny + tangent[0] * nx],
            [vn * nx - tangent[1] * ny, vn * ny + tangent[1] * nx],
        ]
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

fn read_node_fans(h5: &H5, area: &FlowArea) -> Result<NodeFans, String> {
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
    let (_, perimeter_raw) = h5.i32_array(&path("Is Perimeter"))?;
    if perimeter_raw.len() != count {
        return Err("invalid node perimeter flags".into());
    }
    let mut sector_offsets = Vec::with_capacity(count + 1);
    let mut sectors = Vec::with_capacity(faces.len());
    let mut cell_offsets = Vec::with_capacity(count + 1);
    let mut flat_cells = Vec::with_capacity(cells.len());
    let mut perimeter = Vec::with_capacity(count);
    sector_offsets.push(0);
    cell_offsets.push(0);
    for (node, ((fr, cr), flag)) in face_ranges
        .into_iter()
        .zip(cell_ranges)
        .zip(perimeter_raw)
        .enumerate()
    {
        let is_perim = flag != 0;
        if cr.len() != fr.len() + usize::from(is_perim) {
            return Err(format!("node {node}: inconsistent cell sector count"));
        }
        for &[face, orientation] in &faces[fr] {
            let face = face as usize;
            if !matches!(orientation, -1 | 1)
                || !mesh
                    .faces
                    .get(face)
                    .is_some_and(|f| f.points.contains(&node))
            {
                return Err(format!("node {node}: invalid face {face}"));
            }
            let next_side = u32::from(orientation > 0);
            sectors.push(((face as u32) << 1) | next_side);
        }
        sector_offsets.push(u32::try_from(sectors.len()).map_err(|_| "node fan overflow")?);
        for &cell in &cells[cr] {
            let cell_idx = cell as usize;
            if cell_idx >= mesh.cells.len() {
                return Err(format!("node {node}: invalid cell index"));
            }
            flat_cells.push(cell_idx as u32);
        }
        cell_offsets.push(u32::try_from(flat_cells.len()).map_err(|_| "node fan overflow")?);
        perimeter.push(u8::from(is_perim));
    }
    Ok(NodeFans {
        sector_offsets,
        sectors,
        cell_offsets: cell_offsets.into(),
        cells: flat_cells,
        perimeter,
    })
}
