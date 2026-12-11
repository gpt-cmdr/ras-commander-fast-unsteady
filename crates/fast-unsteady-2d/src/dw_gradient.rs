//! Normal and tangential water-surface gradients for diffusion-wave conductance.

use crate::mesh::Mesh;
use crate::tuning::FloatingPointMode;

/// Error-free product `a * b = p + err` via Dekker/Veltkamp splitting.
///
/// Uses only standard IEEE-754 `+`, `-`, `*` (zero hardware FMA instructions),
/// keeping the release binary compliant with the zero-FMA portability check
/// while delivering 106-bit intermediate product accuracy.
#[inline]
fn two_prod_no_fma(a: f64, b: f64) -> (f64, f64) {
    const SPLIT: f64 = 134_217_729.0; // 2^27 + 1
    let p = a * b;
    let ca = SPLIT * a;
    let ah = ca - (ca - a);
    let al = a - ah;
    let cb = SPLIT * b;
    let bh = cb - (cb - b);
    let bl = b - bh;
    let err = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    (p, err)
}

/// 2x2 symmetric normal-equation determinant `xx * yy - xy * xy`.
///
/// In [`FloatingPointMode::WellBalanced`], uses Dekker/Veltkamp error-free
/// splitting (`two_prod_no_fma`) so nearly collinear face normals do not suffer
/// catastrophic cancellation and no hardware FMA instructions are emitted.
#[inline]
pub(crate) fn determinant_2x2(xx: f64, xy: f64, yy: f64, mode: FloatingPointMode) -> f64 {
    match mode {
        FloatingPointMode::LegacyParity => xx * yy - xy * xy,
        FloatingPointMode::WellBalanced => {
            let (ab_hi, ab_lo) = two_prod_no_fma(xx, yy);
            let (cd_hi, cd_lo) = two_prod_no_fma(xy, xy);
            (ab_hi - cd_hi) + (ab_lo - cd_lo)
        }
    }
}

pub(crate) struct FaceGradient {
    pub(crate) inverse_distance: f64,
    pub(crate) output_inverse_distance: f64,
    tangent: Vec<(usize, f64)>,
}

impl FaceGradient {
    #[allow(dead_code)]
    pub(crate) fn build(mesh: &Mesh) -> Result<Vec<Self>, String> {
        Self::build_with_mode(mesh, FloatingPointMode::LegacyParity)
    }

    pub(crate) fn build_with_mode(
        mesh: &Mesh,
        mode: FloatingPointMode,
    ) -> Result<Vec<Self>, String> {
        let normals = &mesh.face_solver_normals;
        let centers = mesh.hydraulic_cell_centers()?;

        let mut gradients = Vec::with_capacity(mesh.faces.len());
        for (i, &[nx, ny]) in normals.iter().enumerate() {
            let distance = mesh.projected_distance(i, &centers, [nx, ny])?;
            let [[ax, ay], [bx, by]] = mesh.hydraulic_face_centers(&mesh.faces[i], &centers);
            let [dx, dy] = [bx - ax, by - ay];
            gradients.push(Self {
                inverse_distance: 1.0 / distance,
                // Boundary result gradients project the centroid displacement directly.
                output_inverse_distance: 1.0 / (dx * nx + dy * ny).abs(),
                tangent: Vec::with_capacity(5),
            });
        }
        // Each cell contributes a least-squares fit from the three consecutive faces
        // centered on the target face. The two cell contributions have equal weight.
        for cell in 0..mesh.physical_cell_count {
            let faces = mesh.cell_faces(cell);
            for (i, entry) in faces.iter().enumerate() {
                let neighbors = [
                    faces[(i + faces.len() - 1) % faces.len()].face,
                    entry.face,
                    faces[(i + 1) % faces.len()].face,
                ];
                let n = neighbors.map(|index| normals[index]);
                let [vx, vy] = normals[entry.face];
                let xx = (n[0][0] * n[0][0] + n[1][0] * n[1][0]) + n[2][0] * n[2][0];
                let xy = (n[0][0] * n[0][1] + n[1][0] * n[1][1]) + n[2][0] * n[2][1];
                let yy = (n[0][1] * n[0][1] + n[1][1] * n[1][1]) + n[2][1] * n[2][1];
                let determinant = determinant_2x2(xx, xy, yy, mode);
                if determinant.abs() < 1e-10 {
                    continue;
                }
                let inverse = 1.0 / determinant;
                let x_coef = (-vx * xy - yy * vy) * inverse;
                let y_coef = (xx * vx + xy * vy) * inverse;
                let tangent = &mut gradients[entry.face].tangent;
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
        for gradient in &mut gradients {
            gradient.tangent.sort_unstable_by_key(|&(face, _)| face);
        }
        Ok(gradients)
    }

    pub(crate) fn normal(&self, stage_a: f64, stage_b: f64) -> f64 {
        (stage_b - stage_a) * self.inverse_distance
    }

    pub(crate) fn gradient_root(&self, normal: &[f64], face: usize) -> f64 {
        let mut parallel = 0.0;
        let (entries, tail) = self.tangent.as_chunks::<4>();
        let product = |(neighbor, weight): (usize, f64)| weight * normal[neighbor];
        for chunk in entries {
            parallel +=
                (product(chunk[0]) + product(chunk[2])) + (product(chunk[1]) + product(chunk[3]));
        }
        for &entry in tail.iter().rev() {
            parallel += product(entry);
        }
        let perpendicular = normal[face];
        (perpendicular * perpendicular + parallel * parallel)
            .sqrt()
            .sqrt()
    }
}
