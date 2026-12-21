//! SWE-ELM velocity reconstruction at nodes and terminal face points.

use crate::geometry::{AREAS, FlowArea, ranges, rows};
use fast_unsteady_bundle::hdf::H5;

use super::ordered_row_product;

/// Fixed-grid stencils for the nodal velocity field used by the backtrack.
pub struct NodeVelocityFit {
    face_count: usize,
    legacy_swe: bool,
    rows: Vec<Vec<NodeTerm>>,
}

struct NodeTerm {
    face: usize,
    weights: [f64; 2],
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

        let mut stencils = Vec::with_capacity(rings.len());
        for (node, ring) in rings.into_iter().enumerate() {
            let mut fit = Vec::with_capacity(ring.len());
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
                stencils.push(Vec::new());
                continue;
            }
            let determinant = xx * yy - xy * xy;
            if !determinant.is_finite() || determinant <= 0.0 {
                return Err(format!("node {node}: singular velocity fit"));
            }
            let inverse = 1.0 / determinant;
            let (xx, xy, yy) = (xx * inverse, xy * inverse, yy * inverse);
            fit.sort_unstable();
            stencils.push(
                fit.into_iter()
                    .map(|face| {
                        let ([nx, ny], weight) = geometry[face];
                        NodeTerm {
                            face,
                            weights: [(yy * nx - xy * ny) * weight, (xx * ny - xy * nx) * weight],
                        }
                    })
                    .collect(),
            );
        }
        if seen.iter().any(|&ends| ends != [true, true]) {
            return Err(format!("{path}: an endpoint is missing its incident face"));
        }
        Ok(Self {
            face_count: mesh.faces.len(),
            legacy_swe: mesh.legacy_swe,
            rows: stencils,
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
        let mut ptr = Vec::with_capacity(self.rows.len() + 1);
        let mut faces = Vec::new();
        let mut weights = Vec::new();
        ptr.push(0);
        for row in &self.rows {
            for term in row {
                faces.push(i32::try_from(term.face).ok()?);
                weights.extend_from_slice(&term.weights);
            }
            ptr.push(i32::try_from(faces.len()).ok()?);
        }
        Some((ptr, faces, weights))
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
        if nodes.len() != self.rows.len() {
            return Err("node fit needs the mesh's full face and node fields".into());
        }
        let predict = |row: &[NodeTerm]| {
            [0, 1].map(|component| {
                let term = |i: usize| row[i].weights[component] * face_velocity(row[i].face);
                if self.legacy_swe {
                    (0..row.len()).fold(0.0, |sum, i| sum + term(i))
                } else {
                    ordered_row_product(0, row.len(), term)
                }
            })
        };
        let cost = crate::par::Cost::Heavy;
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
                    *unsafe { out.element(node) } = predict(&self.rows[node]);
                });
            } else {
                for &node in active {
                    nodes[node] = predict(&self.rows[node]);
                }
            }
        } else {
            crate::par::each_mut(workers, cost, nodes, |node, value| {
                *value = predict(&self.rows[node]);
            });
        }
        Ok(())
    }
}

/// Interpolate a terminal face point using velocities on its host-cell side.
///
/// The endpoint value comes from the first node for fractions below one-half
/// and the second node for fractions above it. If the host cell is absent
/// from that node's stencil, use the face midpoint value.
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
