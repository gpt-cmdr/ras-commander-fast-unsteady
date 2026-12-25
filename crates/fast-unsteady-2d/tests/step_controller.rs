//! A caller outside the crate can read the settings and the largest step of a step controller.

use fast_unsteady_2d::adaptive::{NativeCourantControls, NativeStepController};

fn limits(controller: &NativeStepController) -> (f64, f64) {
    (
        controller.settings().maximum,
        controller.max_ladder_ticks() as f64 * controller.tick_seconds(),
    )
}

#[test]
fn a_caller_outside_the_crate_can_inspect_a_controller() {
    let controls = NativeCourantControls {
        minimum: 0.45,
        maximum: 1.0,
        count_to_double: 5,
        max_doublings: 2,
        max_halvings: 3,
    };
    let controller = NativeStepController::new(controls, 30, 600).unwrap();
    // 30 s, doubled twice.
    assert_eq!(limits(&controller), (1.0, 120.0));
}
