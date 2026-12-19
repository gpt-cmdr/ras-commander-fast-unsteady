//! Cross section minor loss, a head loss `K V^2/2g`.
//!
//! The steady initial profile applies a section's loss over the reach from the section to the
//! next section downstream, with the section's own velocity head. The unsteady momentum equation
//! adds it to the friction slope of the segment that ends at the section, with the section's own
//! velocity, as it places the contraction/expansion loss. Graded against HEC-RAS 7.0.2: bitwise
//! on three derived 1D fixtures (one and two loss sections, two coefficients).

use crate::steady::Hyd;

/// Minor loss slope over a segment of length `length` from the coefficient `k` and velocity `v`
/// of the node that ends it, with its derivatives scaled by the upstream and downstream
/// velocities (`v dS/dv`): zero upstream, twice the slope downstream.
#[inline]
pub(crate) fn slope(k: f32, v: f32, g: f32, length: f32) -> (f32, f32, f32) {
    let s = (k * (v.abs() * v)) / ((g + g) * length);
    (s, 0.0, 2.0 * s)
}

/// The steady minor loss head between the section `up` that carries the coefficient `k` and the
/// next section downstream: `k` times the section's velocity head.
pub(crate) fn steady_head(k: f32, up: &Hyd) -> f32 {
    k * up.vh
}

#[cfg(test)]
mod tests {
    use super::slope;

    #[test]
    fn the_slope_is_the_velocity_head_over_the_length_and_signed_with_the_flow() {
        let (s, d1, d2) = slope(0.3, 2.0, 32.174, 100.0);
        let expected = 0.3 * 4.0 / (2.0 * 32.174 * 100.0);
        assert!((s - expected).abs() < 1e-9, "{s} {expected}");
        assert_eq!((d1, d2), (0.0, 2.0 * s));
        assert_eq!(slope(0.3, -2.0, 32.174, 100.0).0, -s);
        assert_eq!(slope(0.0, 2.0, 32.174, 100.0).0, 0.0);
    }
}
