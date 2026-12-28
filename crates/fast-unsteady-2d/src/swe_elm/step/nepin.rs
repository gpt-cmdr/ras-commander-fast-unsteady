//! Opt-in scalar elimination of cells whose outer corrections oscillate.
use super::{FlowArea, MINIMUM_RADIUS, SweepFace, interior_face_hydraulics};

#[derive(Clone, Copy, Default)]
pub(super) struct History {
    last: f64,
    pub(super) flagged: bool,
}

impl History {
    pub(super) fn observe(&mut self, c: f64) {
        self.flagged |= c * self.last < 0.0 && c.abs() > 0.5 * self.last.abs() && c.abs() > 5e-4;
        self.last = c;
    }
}

pub(super) fn change(old: f64, new: f64, bed: f64, count_emptied: bool) -> Option<f64> {
    if new > bed {
        Some((new - old).abs())
    } else if count_emptied && old > bed {
        Some(old - bed)
    } else {
        None
    }
}

pub(super) struct Local<'a> {
    pub area: &'a FlowArea,
    pub previous: &'a [f64],
    pub carry: &'a [f64],
    pub seconds: f64,
    pub gravity_step: f64,
    pub faces: &'a [usize],
    pub terms: &'a [SweepFace],
}

impl Local<'_> {
    pub fn correct(&self, cell: usize, stage: &mut [f64], target: f64, known: &[f64]) {
        let mesh = &self.area.mesh;
        // Undo the frozen interior transport. Preserve rain, old volume and
        // frozen partial-grid flux. Leave perimeter cells to the global solve.
        let mut source = target;
        for entry in mesh.cell_faces(cell) {
            if mesh.boundary_cell(entry.face).is_some() {
                return;
            }
            if self.faces.binary_search(&entry.face).is_ok() {
                source += f64::from(entry.orientation) * known[entry.face];
            }
        }
        let residual = |eta: f64| {
            let mut r = crate::htab::cell_storage_hinted(
                self.area.tables.cell_volume.curve(cell),
                f64::from(self.area.mesh.cells[cell].surface_area),
                eta,
                &mut 0,
            )
            .0 - source;
            for entry in mesh.cell_faces(cell) {
                let face = entry.face;
                let Ok(idx) = self.faces.binary_search(&face) else {
                    continue;
                };
                let m = self.terms[idx].momentum;
                let pair = mesh.faces[face].cells;
                let old = pair.map(|c| self.previous[c]);
                let new = pair.map(|c| if c == cell { eta } else { stage[c] });
                let (_, section, radius) = interior_face_hydraulics(self.area, face, old, new, 0.5);
                if radius <= MINIMUM_RADIUS {
                    continue;
                }
                let power = crate::native_pow::pow(radius, 4.0 / 3.0);
                let drag = section.manning_n * section.manning_n * self.gravity_step;
                let force =
                    power * (m.b - self.gravity_step * (new[1] - new[0]) * m.inverse_distance);
                let b = power + 0.5 * drag * self.carry[face].abs();
                let u = 2.0 * force / (b + (b * b + 2.0 * drag * force.abs()).sqrt());
                r += self.seconds * f64::from(entry.orientation) * section.area * u;
            }
            r
        };
        if let Some(root) = bracketed(stage[cell], residual) {
            stage[cell] = root;
        }
    }
}

// Geometric search, then Illinois regula falsi. A failed bracket or
// nonfinite trial leaves the global pressure correction intact.
fn bracketed(x: f64, f: impl Fn(f64) -> f64) -> Option<f64> {
    let (mut a, mut fa) = (x, f(x));
    if !fa.is_finite() {
        return None;
    }
    if fa == 0.0 {
        return Some(x);
    }
    let mut step = 1e-3_f64.copysign(-fa);
    let (mut b, mut fb) = loop {
        let b = x + step;
        let fb = f(b);
        if !fb.is_finite() {
            return None;
        }
        if fb == 0.0 {
            return Some(b);
        }
        if fb.is_sign_positive() != fa.is_sign_positive() {
            break (b, fb);
        }
        if step.abs() >= 1e3 {
            return None;
        }
        (a, fa) = (b, fb);
        step *= 2.0;
    };
    if a > b {
        std::mem::swap(&mut a, &mut b);
        std::mem::swap(&mut fa, &mut fb);
    }
    let mut side = 0;
    for _ in 0..200 {
        let c = b - fb * (b - a) / (fb - fa);
        let c = if c > a && c < b { c } else { a.midpoint(b) };
        let fc = f(c);
        if !fc.is_finite() {
            return None;
        }
        if fc == 0.0 || b - a < 1e-14 * c.abs().max(1.0) {
            return Some(c);
        }
        if fc > 0.0 {
            (b, fb) = (c, fc);
            if side == 1 {
                fa *= 0.5;
            }
            side = 1;
        } else {
            (a, fa) = (c, fc);
            if side == -1 {
                fb *= 0.5;
            }
            side = -1;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn oscillation_and_emptying() {
        let mut h = History::default();
        for c in [0.01, -0.005, 0.0004] {
            h.observe(c);
            assert!(!h.flagged);
        }
        h.observe(-0.001);
        h.observe(0.0);
        assert!(h.flagged);
        assert_eq!(change(3.0, 1.0, 2.0, false), None);
        assert_eq!(change(3.0, 1.0, 2.0, true), Some(1.0));
        assert_eq!(change(1.0, 0.0, 2.0, true), None);
    }
    #[test]
    fn local_root_is_safeguarded() {
        for start in [0.0, 10.0] {
            assert!(
                (bracketed(start, |x| x.abs() * x - 2.0).unwrap() - 2.0_f64.sqrt()).abs() < 1e-12
            );
        }
        assert_eq!(bracketed(1.0, |_| 1.0), None);
        assert_eq!(bracketed(1.0, |_| f64::NAN), None);
    }
}
