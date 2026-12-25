//! Normal and tangential water-surface gradients for diffusion-wave conductance.

use crate::mesh::{Face, Mesh};

pub(crate) struct FaceGradient {
    pub(crate) inverse_distance: f64,
    pub(crate) output_inverse_distance: f64,
}

/// The gradient geometry of every face. The tangential fits are stored flat in face order:
/// the entries of face `f` are `tangent_start[f]..tangent_start[f + 1]`, neighbouring faces
/// ascending, so a sweep over the faces reads them in one contiguous run.
pub(crate) struct FaceGradients {
    faces: Vec<FaceGradient>,
    tangent_start: Vec<u32>,
    tangent_face: Vec<u32>,
    tangent_weight: Vec<f64>,
}

impl std::ops::Index<usize> for FaceGradients {
    type Output = FaceGradient;

    #[inline]
    fn index(&self, face: usize) -> &FaceGradient {
        &self.faces[face]
    }
}

impl FaceGradients {
    pub(crate) fn build(mesh: &Mesh) -> Result<Self, String> {
        let normals: Vec<_> = mesh.faces.iter().map(Face::solver_normal).collect();
        let centers = mesh.hydraulic_cell_centers()?;

        let mut faces = Vec::with_capacity(mesh.faces.len());
        for (i, &[nx, ny]) in normals.iter().enumerate() {
            let distance = mesh.projected_distance(i, &centers, [nx, ny])?;
            let [[ax, ay], [bx, by]] = mesh.hydraulic_face_centers(&mesh.faces[i], &centers);
            let [dx, dy] = [bx - ax, by - ay];
            faces.push(FaceGradient {
                inverse_distance: 1.0 / distance,
                // Boundary result gradients project the centroid displacement directly.
                output_inverse_distance: 1.0 / (dx * nx + dy * ny).abs(),
            });
        }
        // Each cell contributes a least-squares fit from the three consecutive faces
        // centered on the target face. The two cell contributions have equal weight.
        let mut tangents: Vec<Vec<(usize, f64)>> = vec![Vec::new(); mesh.faces.len()];
        for cell in 0..mesh.physical_cell_count {
            let cell_faces = mesh.cell_faces(cell);
            for (i, entry) in cell_faces.iter().enumerate() {
                let neighbors = [
                    cell_faces[(i + cell_faces.len() - 1) % cell_faces.len()].face,
                    entry.face,
                    cell_faces[(i + 1) % cell_faces.len()].face,
                ];
                let n = neighbors.map(|index| normals[index]);
                let [vx, vy] = normals[entry.face];
                let xx = (n[0][0] * n[0][0] + n[1][0] * n[1][0]) + n[2][0] * n[2][0];
                let xy = (n[0][0] * n[0][1] + n[1][0] * n[1][1]) + n[2][0] * n[2][1];
                let yy = (n[0][1] * n[0][1] + n[1][1] * n[1][1]) + n[2][1] * n[2][1];
                let determinant = xx * yy - xy * xy;
                if determinant.abs() < 1e-10 {
                    continue;
                }
                let inverse = 1.0 / determinant;
                let x_coef = (-vx * xy - yy * vy) * inverse;
                let y_coef = (xx * vx + xy * vy) * inverse;
                let tangent = &mut tangents[entry.face];
                for (neighbor, [nx, ny]) in neighbors.into_iter().zip(n) {
                    let coefficient = nx * x_coef + ny * y_coef;
                    if coefficient.abs() <= 1e-15 {
                        continue;
                    }
                    let weight = 0.5 * coefficient;
                    if let Some((_, total)) = tangent.iter_mut().find(|(face, _)| *face == neighbor)
                    {
                        *total += weight;
                    } else {
                        tangent.push((neighbor, weight));
                    }
                }
            }
        }
        let entries: usize = tangents.iter().map(Vec::len).sum();
        if u32::try_from(entries).is_err() || u32::try_from(mesh.faces.len()).is_err() {
            return Err("too many faces for the gradient tables".into());
        }
        let mut tangent_start = Vec::with_capacity(tangents.len() + 1);
        let mut tangent_face = Vec::with_capacity(entries);
        let mut tangent_weight = Vec::with_capacity(entries);
        tangent_start.push(0);
        for mut tangent in tangents {
            tangent.sort_unstable_by_key(|&(face, _)| face);
            for (face, weight) in tangent {
                tangent_face.push(face as u32);
                tangent_weight.push(weight);
            }
            tangent_start.push(tangent_face.len() as u32);
        }
        Ok(Self {
            faces,
            tangent_start,
            tangent_face,
            tangent_weight,
        })
    }

    pub(crate) fn iter(&self) -> std::slice::Iter<'_, FaceGradient> {
        self.faces.iter()
    }

    #[inline]
    fn tangent_range(&self, face: usize) -> std::ops::Range<usize> {
        self.tangent_start[face] as usize..self.tangent_start[face + 1] as usize
    }

    /// The tangential fit of `face`: (neighbouring face, weight), faces ascending.
    #[cfg(feature = "gpu-amg")]
    pub(crate) fn tangent(&self, face: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let range = self.tangent_range(face);
        self.tangent_face[range.clone()]
            .iter()
            .zip(&self.tangent_weight[range])
            .map(|(&neighbor, &weight)| (neighbor as usize, weight))
    }

    #[inline]
    pub(crate) fn gradient_root(&self, normal: &[f64], face: usize) -> f64 {
        let range = self.tangent_range(face);
        let neighbors = &self.tangent_face[range.clone()];
        let weights = &self.tangent_weight[range];
        let mut parallel = 0.0;
        let (neighbor_chunks, neighbor_tail) = neighbors.as_chunks::<4>();
        let (weight_chunks, weight_tail) = weights.as_chunks::<4>();
        let product = |neighbor: u32, weight: f64| weight * normal[neighbor as usize];
        for (n, w) in neighbor_chunks.iter().zip(weight_chunks) {
            parallel += (product(n[0], w[0]) + product(n[2], w[2]))
                + (product(n[1], w[1]) + product(n[3], w[3]));
        }
        for (&n, &w) in neighbor_tail.iter().zip(weight_tail).rev() {
            parallel += product(n, w);
        }
        let perpendicular = normal[face];
        (perpendicular * perpendicular + parallel * parallel)
            .sqrt()
            .sqrt()
    }
}

impl FaceGradient {
    pub(crate) fn normal(&self, stage_a: f64, stage_b: f64) -> f64 {
        (stage_b - stage_a) * self.inverse_distance
    }
}
