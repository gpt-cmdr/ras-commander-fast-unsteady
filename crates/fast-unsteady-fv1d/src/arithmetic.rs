//! Arithmetic used by the linked oneMKL FV paths.

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum Arithmetic {
    #[default]
    Scalar,
    #[cfg(feature = "mkl-link")]
    Native,
}

impl Arithmetic {
    pub(crate) fn for_linked_mkl(use_native_arithmetic: bool, solver: &str) -> Self {
        #[cfg(feature = "mkl-link")]
        if use_native_arithmetic && solver == "mkl-pardiso" {
            fast_unsteady_linalg::mkl_sequential_layer();
            return Self::Native;
        }
        let _ = (use_native_arithmetic, solver);
        Self::Scalar
    }

    pub(crate) fn is_native(self) -> bool {
        self != Self::Scalar
    }

    pub(crate) fn conveyance(self, area: f64, radius: f64, exponent: f64, roughness: f64) -> f64 {
        #[cfg(feature = "mkl-link")]
        if self == Self::Native {
            let mut power = 0.0;
            let mut ratio = 0.0;
            // SAFETY: Both calls take one input element and a distinct writable output.
            unsafe {
                vdPowx(1, &radius, exponent, &mut power);
                vdDiv(1, &power, &roughness, &mut ratio);
            }
            return area * ratio;
        }
        area * (radius.powf(exponent) / roughness)
    }

    pub(crate) fn velocities(self, discharge: &[f64], area: &[f64], velocity: &mut [f64]) {
        assert_eq!(discharge.len(), area.len());
        assert_eq!(area.len(), velocity.len());
        #[cfg(feature = "mkl-link")]
        if self == Self::Native {
            let n = i32::try_from(discharge.len()).expect("Q1D face count exceeds MKL index range");
            // SAFETY: All three slices contain exactly n elements and velocity is distinct.
            unsafe { vdDiv(n, discharge.as_ptr(), area.as_ptr(), velocity.as_mut_ptr()) };
            return;
        }
        for ((velocity, &q), &area) in velocity.iter_mut().zip(discharge).zip(area) {
            *velocity = q / area;
        }
    }
}

#[cfg(feature = "mkl-link")]
#[link(name = "mkl_rt")]
unsafe extern "C" {
    fn vdPowx(n: i32, input: *const f64, exponent: f64, output: *mut f64);
    fn vdDiv(n: i32, numerator: *const f64, denominator: *const f64, output: *mut f64);
}

#[cfg(test)]
mod tests {
    use super::Arithmetic;

    #[test]
    #[should_panic]
    fn velocity_rejects_a_short_destination_before_dispatch() {
        Arithmetic::Scalar.velocities(&[1.0], &[2.0], &mut []);
    }

    #[test]
    #[should_panic]
    fn velocity_rejects_a_short_denominator_before_dispatch() {
        Arithmetic::Scalar.velocities(&[1.0], &[], &mut [0.0]);
    }
}
