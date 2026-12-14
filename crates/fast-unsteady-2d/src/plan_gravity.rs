//! Twice the plan's gravity, for the structure laws that read it from the plan.

use fast_unsteady_bundle::hdf::H5;

const PLAN_PARAMETERS: &str = "Plan Data/Plan Parameters";

/// 2g (ft/s^2) for a plan that stores no `Gravity` attribute: 2 x 32.174 (assumption: no plan
/// without the attribute has been compared).
pub(crate) const DEFAULT_TWO_G: f32 = 64.348;

/// Twice the plan's `Gravity` attribute (`Plan Data/Plan Parameters`), in float32. The attribute is
/// stored as a float32, and doubling it only moves the exponent, so the result is exact in float32
/// and in float64. A plan without the attribute gets `DEFAULT_TWO_G`.
pub(crate) fn plan_two_g(h: &H5) -> Result<f32, String> {
    if !h.exists(PLAN_PARAMETERS)? {
        return two_g_of(None);
    }
    let attrs = h.attrs(PLAN_PARAMETERS)?;
    two_g_of(attrs.get("Gravity").and_then(|value| value.as_f64()))
}

/// 2g from the plan's gravity value: missing gives `DEFAULT_TWO_G`; a value that is not a positive
/// finite number is an error, not a guess.
pub(crate) fn two_g_of(gravity: Option<f64>) -> Result<f32, String> {
    let Some(gravity) = gravity else {
        return Ok(DEFAULT_TWO_G);
    };
    let gravity = gravity as f32;
    if gravity.is_finite() && gravity > 0.0 {
        Ok(2.0 * gravity)
    } else {
        let message = format!("the plan's Gravity is not a positive number: {gravity}");
        Err(message)
    }
}

#[cfg(test)]
mod tests {
    use super::{DEFAULT_TWO_G, two_g_of};

    #[test]
    fn two_g_is_twice_the_plan_gravity_in_float32() {
        // p06 stores 32.174 and the other BaldEagle plans 32.17405 (float32 attributes).
        assert_eq!(two_g_of(Some(32.174)), Ok(64.348));
        assert_eq!(two_g_of(Some(32.17405)), Ok(64.3481));
        let stored = f64::from(32.17405_f32);
        assert_eq!(two_g_of(Some(stored)), Ok(64.3481));
        // No attribute: the default.
        assert_eq!(two_g_of(None), Ok(DEFAULT_TWO_G));
        assert_eq!(DEFAULT_TWO_G, 2.0 * 32.174);
        // A value that is not a positive finite number is an error.
        for bad in [0.0, -32.174, f64::NAN, f64::INFINITY] {
            let err = two_g_of(Some(bad)).unwrap_err();
            let ok = err.starts_with("the plan's Gravity is not a positive number");
            assert!(ok, "{err}");
        }
    }
}
