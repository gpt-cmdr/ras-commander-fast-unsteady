//! SWE-ELM velocity reconstruction at nodes and terminal face points.

use crate::geometry::{AREAS, FlowArea, ranges, rows};
use fast_unsteady_bundle::hdf::H5;

/// Fixed-grid stencils for the nodal velocity field used by the backtrack.
/// Stored flat in CSR layout (one contiguous array of faces and weights) to avoid
/// per-node heap allocations and pointer chasing.
pub struct NodeVelocityFit {
    face_count: usize,
    legacy_swe: bool,
    offsets: Vec<u32>,
    faces: Vec<u32>,
    weights: Vec<[f64; 2]>,
}

impl NodeVelocityFit {
    /// Build the inverse-length-weighted fit in native node-face order.
    pub fn read(h5: &H5, area: &FlowArea) -> Result<Self, String> {
        let mesh = &area.mesh;
        let path = format!("{AREAS}/{}/FacePoints Face and Orientation", area.name);
        let values = rows::<2, _>(h5.i32_array(&format!("{path} Values"))?, &path)?;
        let rings = ranges(
            h5.i32_array(&format!("{path} Info"))?,
            mesh.face_points.len(),
            values.len(),
            &path,
        )?;
        let mut seen = vec![[false; 2]; mesh.faces.len()];
        let geometry: Vec<_> = mesh
            .faces
            .iter()
            .map(|face| (mesh.swe_normal(face), 1.0 / f64::from(face.length)))
            .collect();

        let mut offsets = Vec::with_capacity(rings.len() + 1);
        let mut faces = Vec::with_capacity(values.len());
        let mut weights = Vec::with_capacity(values.len());
        let mut fit = Vec::new();
        offsets.push(0);
        for (node, ring) in rings.into_iter().enumerate() {
            fit.clear();
            let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
            for &[index, _] in &values[ring] {
                let index = index as usize;
                let side = mesh
                    .faces
                    .get(index)
                    .and_then(|face| face.points.iter().position(|&point| point == node))
                    .ok_or_else(|| format!("node {node}: invalid incident face {index}"))?;
                if std::mem::replace(&mut seen[index][side], true) {
                    return Err(format!("node {node}: duplicate incident face {index}"));
                }
                let ([nx, ny], weight) = geometry[index];
                let weighted_x = weight * nx;
                xx += weighted_x * nx;
                xy += weighted_x * ny;
                yy += (weight * ny) * ny;
                fit.push(index);
            }
            if fit.is_empty() {
                offsets.push(u32::try_from(faces.len()).map_err(|_| "node fit overflow")?);
                continue;
            }
            let determinant = xx * yy - xy * xy;
            if !determinant.is_finite() || determinant <= 0.0 {
                return Err(format!("node {node}: singular velocity fit"));
            }
            let inverse = 1.0 / determinant;
            let (xx, xy, yy) = (xx * inverse, xy * inverse, yy * inverse);
            fit.sort_unstable();
            for &face in &fit {
                let ([nx, ny], weight) = geometry[face];
                faces.push(u32::try_from(face).map_err(|_| "node fit face overflow")?);
                weights.push([(yy * nx - xy * ny) * weight, (xx * ny - xy * nx) * weight]);
            }
            offsets.push(u32::try_from(faces.len()).map_err(|_| "node fit overflow")?);
        }
        if seen.iter().any(|&ends| ends != [true, true]) {
            return Err(format!("{path}: an endpoint is missing its incident face"));
        }
        Ok(Self {
            face_count: mesh.faces.len(),
            legacy_swe: mesh.legacy_swe,
            offsets,
            faces,
            weights,
        })
    }

    /// The fit rows in the flat layout of the VRAM-resident engine: row offsets (one more than
    /// the nodes), faces and the two weights of each term. `None` on the HEC-RAS 6.6 rules, whose
    /// serial sum the device does not reproduce.
    #[cfg(feature = "gpu-amg")]
    pub(crate) fn device_layout(&self) -> Option<(Vec<i32>, Vec<i32>, Vec<f64>)> {
        if self.legacy_swe {
            return None;
        }
        let ptr = self
            .offsets
            .iter()
            .map(|&v| i32::try_from(v).ok())
            .collect::<Option<Vec<_>>>()?;
        let faces = self
            .faces
            .iter()
            .map(|&v| i32::try_from(v).ok())
            .collect::<Option<Vec<_>>>()?;
        let mut weights = Vec::with_capacity(2 * self.weights.len());
        for w in &self.weights {
            weights.extend_from_slice(w);
        }
        Some((ptr, faces, weights))
    }

    /// Predict both Cartesian components of `node` in one pass over its stencil,
    /// preserving the exact accumulation order of each component bit for bit.
    #[inline]
    fn predict_node(&self, node: usize, face_velocity: &impl Fn(usize) -> f64) -> [f64; 2] {
        let start = self.offsets[node] as usize;
        let end = self.offsets[node + 1] as usize;
        let faces = &self.faces[start..end];
        let weights = &self.weights[start..end];
        if self.legacy_swe {
            let (mut u, mut v) = (0.0, 0.0);
            for (&face, &w) in faces.iter().zip(weights) {
                let vn = face_velocity(face as usize);
                u += w[0] * vn;
                v += w[1] * vn;
            }
            return [u, v];
        }
        let len = faces.len();
        let tail = len - len % 4;
        let (mut dot0, mut dot1) = (0.0, 0.0);
        let mut i = 0;
        while i < tail {
            let v0 = face_velocity(faces[i] as usize);
            let v1 = face_velocity(faces[i + 1] as usize);
            let v2 = face_velocity(faces[i + 2] as usize);
            let v3 = face_velocity(faces[i + 3] as usize);
            let w0 = weights[i];
            let w1 = weights[i + 1];
            let w2 = weights[i + 2];
            let w3 = weights[i + 3];
            dot0 += (w0[0] * v0 + w2[0] * v2) + (w1[0] * v1 + w3[0] * v3);
            dot1 += (w0[1] * v0 + w2[1] * v2) + (w1[1] * v1 + w3[1] * v3);
            i += 4;
        }
        for i in (tail..len).rev() {
            let vn = face_velocity(faces[i] as usize);
            let w = weights[i];
            dot0 += w[0] * vn;
            dot1 += w[1] * vn;
        }
        [dot0, dot1]
    }

    /// Refresh Cartesian node velocities from the full-index normal field.
    /// On a partial sweep, untouched nodes retain their previous vectors.
    pub fn refresh(
        &self,
        face_velocity: &[f64],
        nodes: &mut [[f64; 2]],
        active: Option<&[usize]>,
    ) -> Result<(), String> {
        if face_velocity.len() != self.face_count {
            return Err("node fit needs the mesh's full face and node fields".into());
        }
        self.refresh_with(None, |face| face_velocity[face], nodes, active)
    }

    /// [`Self::refresh`] from a face velocity function (evaluated once per stencil term) on
    /// `workers`: every node is predicted alone from the face field, so the vectors are the
    /// serial ones bit for bit at any thread count.
    pub(crate) fn refresh_with(
        &self,
        workers: Option<&rayon::ThreadPool>,
        face_velocity: impl Fn(usize) -> f64 + Sync + Send,
        nodes: &mut [[f64; 2]],
        active: Option<&[usize]>,
    ) -> Result<(), String> {
        let node_count = self.offsets.len() - 1;
        if nodes.len() != node_count {
            return Err("node fit needs the mesh's full face and node fields".into());
        }
        let cost = crate::par::Cost::Light;
        if let Some(active) = active {
            if active.iter().any(|&node| node >= nodes.len()) {
                return Err("a partial node ID is outside the mesh".into());
            }
            if crate::par::pool_for(workers, active.len(), cost).is_some()
                && active.windows(2).all(|pair| pair[0] < pair[1])
            {
                let out = crate::par::DisjointSlice::new(nodes);
                crate::par::for_each(workers, cost, active, |&node| {
                    // SAFETY: the node IDs are distinct (strictly ascending).
                    *unsafe { out.element(node) } = self.predict_node(node, &face_velocity);
                });
            } else {
                for &node in active {
                    nodes[node] = self.predict_node(node, &face_velocity);
                }
            }
        } else {
            crate::par::each_mut(workers, cost, nodes, |node, value| {
                *value = self.predict_node(node, &face_velocity);
            });
        }
        Ok(())
    }

    /// [`Self::refresh_with`] for a `PartialGrid`'s already validated, strictly ascending
    /// active node list.
    pub(crate) fn refresh_ascending(
        &self,
        workers: Option<&rayon::ThreadPool>,
        face_velocity: impl Fn(usize) -> f64 + Sync + Send,
        nodes: &mut [[f64; 2]],
        active: Option<&[usize]>,
    ) {
        let node_count = self.offsets.len() - 1;
        debug_assert_eq!(nodes.len(), node_count);
        let cost = crate::par::Cost::Light;
        match active {
            Some(active) => {
                debug_assert!(active.iter().all(|&node| node < nodes.len()));
                debug_assert!(active.windows(2).all(|pair| pair[0] < pair[1]));
                let out = crate::par::DisjointSlice::new(nodes);
                crate::par::for_each(workers, cost, active, |&node| {
                    // SAFETY: `active` contains distinct in-bounds node IDs.
                    *unsafe { out.element(node) } = self.predict_node(node, &face_velocity);
                });
            }
            None => {
                crate::par::each_mut(workers, cost, nodes, |node, value| {
                    *value = self.predict_node(node, &face_velocity);
                });
            }
        }
    }
}

/// Interpolate a terminal face point using velocities on its host-cell side.
///
/// The endpoint value comes from the first node for fractions below one-half
/// and the second node for fractions above it. If the host cell is absent
/// from that node's stencil, use the face midpoint value.
#[inline]
pub fn terminal_face_velocity(
    fraction: f64,
    midpoint: [f64; 2],
    endpoint: Option<[f64; 2]>,
) -> [f64; 2] {
    let Some(endpoint) = endpoint else {
        return midpoint;
    };
    if fraction == 0.5 {
        return midpoint;
    }
    let (middle_weight, node_weight) = if fraction < 0.5 {
        (fraction, 0.5 - fraction)
    } else {
        (1.0 - fraction, fraction - 0.5)
    };
    [0, 1].map(|i| 2.0 * (middle_weight * midpoint[i] + node_weight * endpoint[i]))
}
