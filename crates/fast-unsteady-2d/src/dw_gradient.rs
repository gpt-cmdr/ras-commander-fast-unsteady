//! Normal and tangential water-surface gradients for diffusion-wave conductance.

use crate::mesh::Mesh;
use crate::par::{Cost, ordered_scan};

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

/// The tables of a run of consecutive faces.
struct Part {
    faces: Vec<FaceGradient>,
    /// Entries of each face in `neighbors` and `weights`.
    lengths: Vec<u16>,
    neighbors: Vec<u32>,
    weights: Vec<f64>,
}

impl Part {
    fn of(
        mesh: &Mesh,
        normals: &[[f64; 2]],
        centers: &[[f64; 2]],
        range: std::ops::Range<usize>,
    ) -> Result<Self, String> {
        let mut part = Self {
            faces: Vec::with_capacity(range.len()),
            lengths: Vec::with_capacity(range.len()),
            neighbors: Vec::with_capacity(range.len() * 5),
            weights: Vec::with_capacity(range.len() * 5),
        };
        let mut tangent: Vec<(usize, f64)> = Vec::new();
        for face in range {
            let [nx, ny] = normals[face];
            let distance = mesh.projected_distance(face, centers, [nx, ny])?;
            let [[ax, ay], [bx, by]] = mesh.hydraulic_face_centers(&mesh.faces[face], centers);
            let [dx, dy] = [bx - ax, by - ay];
            part.faces.push(FaceGradient {
                inverse_distance: 1.0 / distance,
                // Boundary result gradients project the centroid displacement directly.
                output_inverse_distance: 1.0 / (dx * nx + dy * ny).abs(),
            });
            tangent.clear();
            tangential_fit(mesh, normals, face, &mut tangent);
            tangent.sort_unstable_by_key(|&(face, _)| face);
            part.lengths
                .push(u16::try_from(tangent.len()).map_err(|_| "too many neighbouring faces")?);
            for &(neighbor, weight) in &tangent {
                part.neighbors.push(neighbor as u32);
                part.weights.push(weight);
            }
        }
        Ok(part)
    }
}

/// The tangential gradient of `face`: each of its cells contributes, in ascending order, a
/// least-squares fit from the three consecutive faces centered on it. The two contributions have
/// equal weight.
fn tangential_fit(mesh: &Mesh, normals: &[[f64; 2]], face: usize, tangent: &mut Vec<(usize, f64)>) {
    let [a, b] = mesh.faces[face].cells;
    let cells = [a.min(b), a.max(b)];
    let both = if a == b { &cells[..1] } else { &cells[..] };
    for &cell in both.iter().filter(|&&cell| cell < mesh.physical_cell_count) {
        let cell_faces = mesh.cell_faces(cell);
        for (i, entry) in cell_faces.iter().enumerate() {
            if entry.face != face {
                continue;
            }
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
            for (neighbor, [nx, ny]) in neighbors.into_iter().zip(n) {
                let coefficient = nx * x_coef + ny * y_coef;
                if coefficient.abs() <= 1e-15 {
                    continue;
                }
                let weight = 0.5 * coefficient;
                if let Some((_, total)) = tangent.iter_mut().find(|(face, _)| *face == neighbor) {
                    *total += weight;
                } else {
                    tangent.push((neighbor, weight));
                }
            }
        }
    }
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
        Self::build_on(fast_unsteady_h5::reader_pool().as_deref(), mesh)
    }

    /// Every face takes its own geometry and its own fits, so the tables do not depend on `pool`.
    fn build_on(pool: Option<&rayon::ThreadPool>, mesh: &Mesh) -> Result<Self, String> {
        let count = mesh.faces.len();
        let normals = crate::par::collect(pool, Cost::DiffusionStep, count, |face| {
            mesh.faces[face].solver_normal()
        });
        let centers = mesh.hydraulic_cell_centers()?;
        let parts = ordered_scan(
            pool,
            Cost::DiffusionStep,
            count,
            |range| Ok(vec![Part::of(mesh, &normals, &centers, range)?]),
            |a: Result<Vec<Part>, String>, b| {
                let mut a = a?;
                a.append(&mut b?);
                Ok(a)
            },
        )?;
        let entries: usize = parts.iter().map(|part| part.neighbors.len()).sum();
        if u32::try_from(entries).is_err() || u32::try_from(count).is_err() {
            return Err("too many faces for the gradient tables".into());
        }
        let mut tables = Self {
            faces: Vec::with_capacity(count),
            tangent_start: Vec::with_capacity(count + 1),
            tangent_face: Vec::with_capacity(entries),
            tangent_weight: Vec::with_capacity(entries),
        };
        tables.tangent_start.push(0);
        for part in parts {
            tables.faces.extend(part.faces);
            let mut end = tables.tangent_face.len() as u32;
            tables
                .tangent_start
                .extend(part.lengths.iter().map(|&length| {
                    end += u32::from(length);
                    end
                }));
            tables.tangent_face.extend(part.neighbors);
            tables.tangent_weight.extend(part.weights);
        }
        Ok(tables)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tables_do_not_depend_on_the_threads() {
        let mut mesh = crate::dw_partial::tests::strip_of(20_000);
        for (index, face) in mesh.faces.iter_mut().enumerate() {
            let (y, x) = (0.4 * (index as f32 * 0.7).sin()).sin_cos();
            face.unit_normal = [x, y];
        }
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build();
        let pool = pool.unwrap();
        let serial = FaceGradients::build_on(None, &mesh).unwrap();
        let parallel = FaceGradients::build_on(Some(&pool), &mesh).unwrap();
        assert!(serial.tangent_face.len() > mesh.faces.len());
        let bits = |tables: &FaceGradients| {
            let faces = tables
                .faces
                .iter()
                .map(|f| [f.inverse_distance, f.output_inverse_distance].map(f64::to_bits));
            let weights = tables.tangent_weight.iter().map(|w| w.to_bits());
            (faces.collect::<Vec<_>>(), weights.collect::<Vec<_>>())
        };
        assert_eq!(bits(&serial), bits(&parallel));
        assert_eq!(serial.tangent_start, parallel.tangent_start);
        assert_eq!(serial.tangent_face, parallel.tangent_face);
    }
}
