//! SWE-ELM face momentum edge cases.

use fast_unsteady_2d::swe_elm::pressure::FrozenFaceMomentum;

#[test]
fn level_dry_face_retains_the_departure_zero_sign() {
    let momentum = FrozenFaceMomentum {
        b: -0.0,
        inverse_distance: 0.01,
        gamma: 0.0,
    };
    let velocity = momentum.velocity([555.09375, 555.09375], 32.17405 * 20.0);
    assert_eq!(velocity.to_bits(), (-0.0_f64).to_bits());
}
