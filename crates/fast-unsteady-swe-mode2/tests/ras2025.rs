//! The explicit scheme of HEC-RAS 2025 against that program's own numbers on a small made-up mesh,
//! then rest, volume, the opt-in and the refusals.

#[allow(dead_code)]
#[path = "common/ras2025_case.rs"]
mod case;

use case::{
    Case, INFLOW_LINE, NC, NF, RAIN, Rain, Raster, Scratch, bed, f64_attr, i64_attr, rain_cases,
    write,
};
use fast_unsteady_h5::Attr;
use fast_unsteady_h5::build::{attr_f32, attr_i32};
use fast_unsteady_swe_mode2::ras2025::{self, problem::Problem, run::Report};
use fast_unsteady_swe_mode2::{Mode2Error, Mode2Provenance, PhysicsMode, UnqualifiedMode2Token};

fn token() -> UnqualifiedMode2Token {
    UnqualifiedMode2Token::i_accept_results_that_are_not_regulatory(PhysicsMode::Ras2025Explicit)
}

fn load(name: &str, case: &Case) -> Result<Problem, Mode2Error> {
    let file = Scratch::new(name);
    write(&file.0, case);
    ras2025::load(&file.0)
}

fn solve(name: &str, case: &Case) -> Report {
    ras2025::run(&token(), &load(name, case).unwrap()).unwrap()
}

/// Largest difference from the depths HEC-RAS 2025 0.1.0.5048-dev saved at 24 s for the same file.
fn apart(report: &Report, official: &[f32; NC]) -> f32 {
    let last = report.rows.depth.last().unwrap();
    assert_eq!(report.rows.time, [0.0, 8.0, 16.0, 24.0]);
    last.iter()
        .zip(official)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

/// The saved depths are single-precision stages near 100 ft less the bed: one bit is 7.6e-6 ft.
const ONE_BIT: f32 = 1e-5;

/// Made with HEC-RAS 2025 0.1.0.5048-dev from files with the same contents as [`case::write`] makes.
const FB: [f32; NC] = [
    1.777664, 1.782951, 1.637527, 1.101616, 0.123528, 2.040138, 2.138809, 2.048599, 1.581642,
    0.194031, 1.775795, 1.780617, 1.636467, 1.104805, 0.125832,
];
const FBF: [f32; NC] = [
    1.757561, 1.81472, 1.624695, 1.023491, 0.252281, 2.012527, 2.12883, 1.992638, 1.383461,
    0.389992, 1.754288, 1.812111, 1.623596, 1.025223, 0.254593,
];
const LTS: [f32; NC] = [
    1.730736, 1.81813, 1.593872, 1.035889, 0.301338, 1.985641, 2.109924, 1.929489, 1.380089,
    0.487534, 1.72747, 1.815659, 1.592773, 1.037315, 0.304146,
];
const SURGE: [f32; NC] = [
    1.7016983,
    1.3192825,
    0.3715973,
    0.028549194,
    0.00019073486,
    3.0813599,
    2.2015915,
    1.5245209,
    0.62693024,
    0.093437195,
    1.2045898,
    0.81303406,
    0.17599487,
    0.007194519,
    0.000015258789,
];
const TRICKLE: [f32; NC] = [
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.000015258789,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
];
const LEAST_STEP: [f32; NC] = [
    0.051254272,
    0.22973633,
    0.2578125,
    0.06817627,
    0.22207642,
    0.115730286,
    0.30924988,
    0.33622742,
    0.079200745,
    0.26361847,
    0.05101776,
    0.22904205,
    0.2575531,
    0.06866455,
    0.22229767,
];
const FINER: [f32; NC] = [
    0.2223053,
    0.26863098,
    0.25941467,
    0.06060028,
    0.0470047,
    0.35767365,
    0.3734131,
    0.34734344,
    0.07131958,
    0.05354309,
    0.22101593,
    0.26805878,
    0.25964355,
    0.06097412,
    0.047073364,
];
const AGAIN: [f32; NC] = [
    0.31220245,
    0.2968521,
    0.26522064,
    0.060836792,
    0.0470047,
    1.2332993,
    0.7203598,
    0.42749023,
    0.083999634,
    0.054122925,
    0.25945282,
    0.29576874,
    0.26515198,
    0.061187744,
    0.047073364,
];
const OUTLET: [f32; NC] = [
    1.9108124, 2.0788116, 2.0608597, 1.891655, 1.8852768, 2.247467, 2.2684784, 2.3017578,
    2.2122269, 2.1447067, 1.7718048, 1.9895706, 2.0220642, 1.8760529, 1.8835144,
];
const OUTLET_PLAIN: [f32; NC] = [
    1.892273, 2.079155, 2.0756073, 1.9291077, 1.8597412, 2.2032013, 2.2424698, 2.3497849, 2.326271,
    2.1305695, 1.7598114, 1.998848, 2.0439453, 1.9197617, 1.8611603,
];
const PLAIN_LEVELS: [f32; NC] = [
    0.8086395,
    0.9445572,
    0.76280975,
    0.27677155,
    0.025566101,
    1.3225403,
    1.320404,
    1.0637894,
    0.39460754,
    0.040397644,
    0.7872162,
    0.93686676,
    0.7618027,
    0.27802277,
    0.026023865,
];
// Under a stage line, at 24 s.
const RISING: [f32; NC] = [
    1.8481369, 1.8558044, 1.6445465, 1.0334702, 0.82958984, 2.1248856, 2.2031326, 2.0518723,
    1.429184, 1.2216644, 1.8447952, 1.8533401, 1.6437836, 1.0363159, 0.84477997,
];
const FALLING: [f32; NC] = [
    2.5169067, 5.209732, 5.779442, 5.0144043, 4.3620453, 3.2506714, 5.7840805, 6.154541, 5.670395,
    4.9818573, 3.274414, 5.8363953, 6.1551514, 5.6838684, 4.863907,
];
const DRY: [f32; NC] = [
    6.1035156e-05,
    0.0,
    0.0,
    0.0,
    0.0594635,
    0.39614105,
    0.05280304,
    0.0009765625,
    0.0,
    0.13938904,
    7.6293945e-06,
    0.0,
    0.0,
    0.0,
    0.059501648,
];
const WARM_UP: [f32; NC] = [
    0.00031280518,
    0.0,
    0.0056152344,
    0.67826843,
    2.1006775,
    0.42770386,
    0.072128296,
    0.07381439,
    1.1754074,
    2.577629,
    8.392334e-05,
    0.0,
    0.013412476,
    0.80752563,
    2.3571167,
];
const THREE_KINDS: [f32; NC] = [
    1.6613693, 1.6710358, 1.9600143, 3.104454, 4.032669, 2.1002731, 2.0853806, 2.2824478,
    3.6908417, 4.780052, 1.7248154, 1.8760529, 1.994133, 3.208374, 4.6839523,
];

const MIXED_GLOBAL: [f32; NC] = [
    1.8851395, 2.0675278, 2.0781326, 1.9006805, 1.9267807, 2.2442322, 2.2435913, 2.2879486,
    2.2231216, 2.2629547, 1.7458344, 1.9753342, 2.0377655, 1.8857803, 1.9266129,
];
const MIXED_LEVELS: [f32; NC] = [
    0.82592773,
    0.94862366,
    0.7423706,
    0.25424194,
    0.032218933,
    1.3321762,
    1.3223419,
    1.0451355,
    0.37880707,
    0.063827515,
    0.8038788,
    0.9414978,
    0.7419281,
    0.25331116,
    0.033706665,
];
const MIXED_PLAIN: [f32; NC] = [
    1.8471909, 2.1110153, 2.094986, 1.9267654, 1.8495636, 2.2599792, 2.2437286, 2.3592072,
    2.320343, 2.0866394, 1.7185974, 2.0310059, 2.063507, 1.9176178, 1.8504944,
];
const MIXED_ALONE: [f32; NC] = [
    0.7578354,
    0.9259262,
    0.8136749,
    0.2746811,
    0.013671875,
    1.3028183,
    1.3194733,
    1.1607285,
    0.37771606,
    0.018188477,
    0.7559128,
    0.92406464,
    0.81365204,
    0.27763367,
    0.014030457,
];
const GLOBAL: [f32; NC] = [
    1.8927231, 2.0620575, 2.07473, 1.9016953, 1.9275818, 2.2357254, 2.2434845, 2.28611, 2.22258,
    2.2721786, 1.7527008, 1.9694595, 2.0343628, 1.886795, 1.9275436,
];
const GLOBAL_PLAIN: [f32; NC] = [
    1.9196396, 2.0844116, 2.040413, 1.8879623, 1.862175, 2.2628021, 2.2855225, 2.3100815,
    2.2325668, 2.082924, 1.7769012, 1.9990005, 2.0061035, 1.874794, 1.8630905,
];

const STAGE_GLOBAL: [f32; NC] = [
    1.7069931, 1.8296509, 1.605423, 1.225029, 1.1774826, 1.9518051, 2.1095963, 1.9460754, 1.694046,
    1.7101212, 1.7037811, 1.8270721, 1.6044235, 1.2285614, 1.2326508,
];
const STAGE_GLOBAL_MIXED: [f32; NC] = [
    2.580284, 5.1426697, 5.675461, 4.97332, 4.3560257, 3.3084488, 5.7268524, 6.0949173, 5.6391144,
    4.971588, 3.3069382, 5.783699, 6.1135178, 5.656822, 4.850891,
];

fn cases() -> [(&'static str, Case); 3] {
    [
        ("fb", Case::new(false, false, 1, 1.0)),
        ("fbf", Case::new(true, true, 1, 1.0)),
        ("lts", Case::new(true, true, 3, 0.0)),
    ]
}

#[test]
fn depths_match_the_official_program() {
    for ((name, case), official) in cases().iter().zip([FB, FBF, LTS]) {
        let off = apart(&solve(name, case), &official);
        assert!(off < ONE_BIT, "{name}: {off}");
    }
}

/// What the step control did: refused steps, steps taken again with finer levels, and the volume
/// that was asked for and did not enter (ft3).
#[test]
fn step_control_matches_the_official_program() {
    let dry = |flow| {
        let mut case = Case::new(true, true, 1, 1.0);
        (case.depth, case.flow) = (Some([0.0; 3]), flow);
        case
    };
    let fast = |levels| Case::new(true, true, levels, 0.0);
    let thin = [0.6, 0.3, 0.05];
    let cases = [
        ("surge", dry([4000.0, 6000.0]), SURGE, 2, 0, 0.0),
        ("trickle", dry([0.3, 0.6]), TRICKLE, 0, 0, 8.2931),
        (
            "least-step",
            fast(1).moving([0.3; 3], 20.0, [20.0, 40.0]).least_step(),
            LEAST_STEP,
            0,
            0,
            50.971,
        ),
        (
            "finer",
            fast(3).moving(thin, 25.0, [20.0, 40.0]).least_step(),
            FINER,
            0,
            1,
            0.0,
        ),
        (
            "again",
            fast(3).moving(thin, 25.0, [300.0, 2000.0]).least_step(),
            AGAIN,
            0,
            1,
            0.0,
        ),
        (
            "plain-levels",
            Case::new(false, true, 3, 0.0).moving([2.0, 0.8, 0.1], 5.0, [300.0, 600.0]),
            PLAIN_LEVELS,
            1,
            0,
            0.0,
        ),
    ];
    for (name, case, official, retries, refined, lost) in cases {
        let r = solve(name, &case);
        let off = apart(&r, &official);
        assert!(off < ONE_BIT, "{name}: {off}");
        assert_eq!((r.retries, r.refined), (retries, refined), "{name}");
        let missed = r.ledger.not_entered;
        assert!((missed - lost).abs() < 1e-3, "{name}: {missed}");
        assert!(r.volume_error().abs() < 1e-14, "{name}");
    }
}

#[test]
fn a_normal_depth_outlet_matches_the_official_program() {
    for (symmetric, implicit, official) in [(true, 0.0, OUTLET), (false, 1.0, OUTLET_PLAIN)] {
        let mut case = Case::new(symmetric, true, 3, implicit);
        case.outlet = true;
        let r = solve(
            &format!("outlet-{symmetric}"),
            &case.moving([3.0; 3], 5.0, [1500.0, 500.0]),
        );
        let off = apart(&r, &official);
        assert!(off < ONE_BIT, "{symmetric}: {off}");
        assert_eq!(r.retries, 1);
        assert!(r.ledger.outflow > 0.0);
        assert!(r.volume_error().abs() < 1e-14);
    }
}

/// Turbulent mixing with several levels, a plain plan and no advection, and plans of one global step.
#[test]
fn mixing_and_global_steps_match_the_official_program() {
    let official = [
        (MIXED_GLOBAL, 0),
        (MIXED_LEVELS, 0),
        (MIXED_PLAIN, 1),
        (MIXED_ALONE, 0),
        (GLOBAL, 0),
        (GLOBAL_PLAIN, 1),
    ];
    for ((name, case), (depths, retries)) in Case::mixed_and_global().iter().zip(official) {
        let r = solve(name, case);
        let off = apart(&r, &depths);
        assert!(off < ONE_BIT, "{name}: {off}");
        assert_eq!(r.retries, retries, "{name}");
        assert!(r.volume_error().abs() < 1e-14, "{name}");
    }
}

/// Mixing takes momentum from one cell and gives it to another: it moves nothing in still water.
#[test]
fn mixing_leaves_still_water_alone() {
    for symmetric in [false, true] {
        let mut case = Case::new(symmetric, true, 3, 1.0).mixed([20.0, 0.3, 0.1, 0.3]);
        (case.depth, case.flow) = (None, [0.0; 2]);
        let r = solve(&format!("mixed-rest-{symmetric}"), &case);
        let fastest = r.rows.velocity.last().unwrap();
        assert!(fastest.iter().all(|u| u.abs() < 1e-3), "{fastest:?}");
        assert!(r.volume_error().abs() < 1e-14);
    }
}

/// A sea that rises over the cells, one that falls under the bed, one that floods a dry bed, one
/// brought up in a warm-up, and one beside an inflow and an outlet.
fn stage_cases() -> [(&'static str, Case); 5] {
    let mut dry = Case::new(true, true, 1, 1.0);
    dry.depth = Some([0.0; 3]);
    let mut outlet = Case::new(false, true, 3, 1.0);
    outlet.outlet = true;
    outlet.outlet_line = [110.0, -5.0, 190.0, -5.0];
    let warm = i64_attr("Warmup Time", 40_000_000);
    [
        (
            "rising",
            Case::new(false, true, 1, 1.0).stage([99.0, 106.0]),
        ),
        (
            "falling",
            Case::new(true, true, 3, 0.0).stage([106.0, 96.0]),
        ),
        ("dry", dry.stage([98.0, 103.0])),
        (
            "warm-up",
            Case::new(true, true, 3, 0.0)
                .stage([100.5, 103.0])
                .with("Boundary Conditions", warm),
        ),
        (
            "three-kinds",
            outlet
                .moving([3.0; 3], 5.0, [1500.0, 500.0])
                .stage([101.0, 104.0]),
        ),
    ]
}

#[test]
fn a_stage_line_matches_the_official_program() {
    let official = [RISING, FALLING, DRY, WARM_UP, THREE_KINDS];
    let retries = [0, 2, 0, 0, 2];
    for (((name, case), official), retries) in stage_cases().iter().zip(official).zip(retries) {
        let r = solve(&format!("stage-{name}"), case);
        let off = apart(&r, &official);
        assert!(off < ONE_BIT, "{name}: {off}");
        assert_eq!(r.retries, retries, "{name}");
        assert!(r.volume_error().abs() < 1e-14, "{name}");
        // Some of the water came or went over the line.
        assert!(r.ledger.outflow > 0.0 || r.ledger.inflow > 0.0, "{name}");
    }
}

#[test]
fn a_stage_under_the_faces_lets_nothing_in() {
    let mut case = Case::new(true, true, 3, 0.0).stage([90.0, 95.0]);
    (case.depth, case.flow) = (Some([0.0; 3]), [0.0; 2]);
    let r = solve("stage-under", &case);
    assert_eq!((r.end_volume, r.ledger.inflow), (0.0, 0.0));
}

#[test]
fn a_stage_line_is_refused_inside_the_area_and_on_another_line() {
    let mut inside = Case::new(true, true, 3, 0.0).stage([101.0, 102.0]);
    inside.stage = Some(([150.0, 100.0, 350.0, 140.0], [101.0, 102.0]));
    let e = load("stage-inside", &inside).unwrap_err();
    assert_eq!(e.exit_code(), 3);
    assert!(e.to_string().contains("inside the area"), "{e}");
    let mut same = Case::new(true, true, 3, 0.0);
    same.stage = Some((INFLOW_LINE, [101.0, 102.0]));
    let e = load("stage-same", &same).unwrap_err().to_string();
    assert!(e.contains(r#""in" and "sea" both act on face 6"#), "{e}");
    let bad = Case::new(true, true, 1, 1.0).stage([f64::NAN, 1.0]);
    let e = load("stage-nan", &bad).unwrap_err().to_string();
    assert!(e.contains("its series holds the value"), "{e}");
}

#[test]
fn a_stage_line_in_one_global_step_matches_the_official_program() {
    let one = || Case::new(true, true, 1, 0.0).global();
    let mixed = one().stage([106.0, 96.0]).mixed([2.0, 0.3, 0.1, 0.05]);
    for (name, case, official) in [
        ("rising", one().stage([99.0, 106.0]), STAGE_GLOBAL),
        ("falling-mixed", mixed, STAGE_GLOBAL_MIXED),
    ] {
        let r = solve(&format!("stage-global-{name}"), &case);
        let off = apart(&r, &official);
        assert!(off < ONE_BIT, "{name}: {off}");
        assert!(r.volume_error().abs() < 1e-14, "{name}");
    }
}

#[test]
fn rain_matches_the_official_program() {
    let missed = ["rain-dry", "rain-retaken", "rain-refused"];
    for (name, case, official, retries) in rain_cases() {
        let r = solve(name, &case);
        let off = apart(&r, &official);
        assert!(off < ONE_BIT, "{name}: {off}");
        assert_eq!(r.retries, retries, "{name}");
        assert!(r.volume_error().abs() < 1e-14, "{name}");
        assert!(r.ledger.rain > 0.0, "{name}");
        assert_eq!(r.ledger.rain_missed > 0.0, missed.contains(&name), "{name}");
        let again = ["rain-retaken", "rain-refused"].contains(&name);
        assert_eq!(r.refined > 0, again, "{name}");
        // All that falls is taken or counted as missed.
        if let Some(Rain::Constant(rate, ratio)) = case.rain {
            let area = NC as f64 * 8000.0;
            let fell = f64::from(rate) * f64::from(ratio) / 43_200.0 * area * 24.0;
            let told = r.ledger.rain + r.ledger.rain_missed;
            assert!((told / fell - 1.0).abs() < 1e-12, "{name}: {told} {fell}");
        }
    }
}

#[test]
fn first_step_dry_rain_reaches_the_interior_only_with_the_extra_key() {
    let p = load("first-step-dry", &case::dry_rain()).unwrap();
    let native = ras2025::run(&token(), &p).unwrap();
    assert_eq!(native.steps, 1);
    assert_eq!(native.rows.depth[1][7].to_bits(), 0);
    // The unmodified engine wets only the inflow cell and its three neighbours.
    assert_eq!(native.ledger.rain.to_bits(), 320.0_f64.to_bits());
    assert_eq!(native.ledger.rain_missed.to_bits(), 880.0_f64.to_bits());

    let mode = PhysicsMode::Ras2025Explicit;
    let opted = UnqualifiedMode2Token::from_allowed_features(
        mode,
        [mode.feature_key(), case::DRY_RAIN_KEY],
    )
    .unwrap();
    let r = ras2025::run_on(&opted, &p, 4).unwrap();
    assert_eq!(r.steps, 1);
    assert_eq!(r.ledger.rain_missed.to_bits(), 0);
    assert_eq!(r.ledger.rain, 80.0 * NC as f64);
    assert_eq!(r.end_volume, r.ledger.rain);
    assert_eq!(r.volume_error(), 0.0);
    assert!(r.rows.depth[1].iter().all(|&d| d > 0.0));
    // On this slope a newly marked interior face also moves in the first velocity step.
    let moves = |r: &Report| {
        p.mesh
            .faces_of(7)
            .any(|k| r.rows.velocity[1][p.mesh.cf[k] as usize] != 0.0)
    };
    assert!(!moves(&native));
    assert!(moves(&r));
}

#[test]
fn first_step_dry_rain_follows_local_onset_in_each_area() {
    // One interior cell gets an eight-second pulse after a dry step. The other area stays dry.
    let mut wet = load("delayed-rain", &case::dry_rain()).unwrap();
    wet.plan.duration = 2 * wet.plan.base_step;
    let mut dry = wet.clone();
    dry.area = "Dry".into();
    dry.rain = None;
    let mut column = vec![0; NC];
    column[7] = 1;
    wet.rain = Some(ras2025::weather::Rain {
        column,
        columns: 2,
        ticks: vec![wet.plan.base_step],
        rate: vec![0.0, 54.0],
        ratio: 1.0,
    });
    let p = ras2025::MultiProblem {
        areas: vec![wet, dry],
    };
    let run = |grant: &UnqualifiedMode2Token| ras2025::multi_area::run_on(grant, &p, 2).unwrap();
    assert_eq!(run(&token()).total_ledger().rain_missed, 80.0);
    let mode = PhysicsMode::Ras2025Explicit;
    let opted = UnqualifiedMode2Token::from_allowed_features(
        mode,
        [mode.feature_key(), case::DRY_RAIN_KEY],
    )
    .unwrap();
    let r = run(&opted);
    assert_eq!(r.total_ledger().rain_missed, 0.0);
    assert_eq!(r.total_end_volume(), 80.0);
    assert_eq!(r.total_volume_error(), 0.0);
    assert_eq!(r.areas[1].end_volume, 0.0);
    assert_eq!(r.areas[0].rows.depth[1], [0.0; NC]);
    for (c, &depth) in r.areas[0].rows.depth[2].iter().enumerate() {
        assert_eq!(depth > 0.0, c == 7);
    }
}

#[test]
fn rain_that_does_not_fall_changes_no_bit() {
    let case = || Case::new(true, true, 3, 0.0);
    let without = solve("no-rain", &case());
    let mut none = Raster::over_the_mesh(&[0.0], 0.0);
    // The value HEC-RAS 2025 takes for no data.
    none.values[3] = -9999.0;
    let off = attr_i32("Enabled", 0);
    for (name, case) in [
        ("zero", case().rained_on(Rain::Constant(0.0, 1.0))),
        ("ratio", case().rained_on(Rain::Constant(9.0, 0.0))),
        (
            "off",
            case().rained_on(Rain::Constant(9.0, 1.0)).with(RAIN, off),
        ),
        ("no-data", case().rained_on(Rain::Gridded(none))),
    ] {
        let p = load(&format!("no-rain-{name}"), &case).unwrap();
        assert_eq!(p.rain, None, "{name}");
        let r = ras2025::run(&token(), &p).unwrap();
        assert_eq!(r.rows.depth, without.rows.depth, "{name}");
        assert_eq!(r.rows.velocity, without.rows.velocity, "{name}");
        assert_eq!(r.ledger, without.ledger, "{name}");
    }
}

#[test]
fn weather_and_losses_that_are_not_modelled_are_refused_by_name() {
    let base = || Case::new(true, true, 3, 0.0);
    let rain = || base().rained_on(Rain::Constant(1.0, 1.0));
    let grid = |change: fn(&mut Raster)| {
        let mut raster = Raster::over_the_mesh(&[0.0, 8.0], 10.0);
        change(&mut raster);
        base().rained_on(Rain::Gridded(raster))
    };
    let other = |group: &'static str, attrs: Vec<Attr>| {
        let mut case = base();
        case.group = Some(group);
        let kind = Attr::text("Spatial Data Type", "Constant");
        attrs
            .into_iter()
            .fold(case.with(group, kind), |c, a| c.with(group, a))
    };
    const WIND: &str = "Boundary Conditions/Meteorology/Wind";
    const DRYING: &str = "Boundary Conditions/Meteorology/Evapotranspiration";
    const LOSS: &str = "infiltration and other losses are not modelled";
    let kind = |k: &str| Attr::text("Spatial Data Type", k);
    let all = [
        (rain().with(RAIN, kind("Point")), "type \"Point\""),
        (rain().with(RAIN, kind("Hourly")), "type \"Hourly\""),
        (
            grid(|_| {}).with(RAIN, Attr::text("Grid Data Location", "External")),
            "its grid is \"External\"",
        ),
        (rain().with(RAIN, attr_f32("Constant", -1.0)), "rate -1"),
        (rain().with(RAIN, attr_f32("Ratio", -2.0)), "ratio -2"),
        (grid(|r| r.values[2] = -3.0), "rate -3"),
        (grid(|r| r.values[2] = f32::NAN), "rate NaN"),
        (grid(|r| r.times[1] = 0.0), "do not rise"),
        (grid(|r| r.left = 70.0), "is outside it"),
        (
            other(WIND, vec![f64_attr("Vx", 0.0), f64_attr("Vy", 9.0)]),
            "Meteorology/Wind is on",
        ),
        (
            other(DRYING, vec![attr_f32("Constant", 0.2)]),
            "Meteorology/Evapotranspiration is on",
        ),
        (other("Geometry/Infiltration", vec![]), LOSS),
        (other("Boundary Conditions/Soil Losses", vec![]), LOSS),
        (
            base().with("Plan Data", attr_i32("Use Curve Number", 1)),
            LOSS,
        ),
    ];
    for (k, (case, say)) in all.iter().enumerate() {
        let e = load(&format!("weather{k}"), case).unwrap_err();
        assert!(e.is_refusal(), "{say}");
        let e = e.to_string();
        assert!(e.contains(say), "{say}: {e}");
    }
}

#[test]
fn still_water_stays_still() {
    for (symmetric, levels, sea) in [
        (false, 1, false),
        (true, 1, false),
        (true, 3, false),
        (false, 3, true),
        (true, 3, true),
    ] {
        let mut case = Case::new(symmetric, true, levels, 1.0);
        case.depth = None;
        case.flow = [0.0; 2];
        if sea {
            case = case.stage([103.0; 2]);
        }
        let r = solve(&format!("rest{symmetric}{levels}{sea}"), &case);
        // Beds and depths are saved in single precision, so the stage starts level to that only.
        let last = r.rows.depth.last().unwrap();
        for (c, d) in last.iter().enumerate() {
            assert!((f64::from(*d) + bed(c) - 103.0).abs() < 2e-5, "{c}: {d}");
        }
        let fastest = r.rows.velocity.last().unwrap();
        assert!(fastest.iter().all(|u| u.abs() < 1e-3), "{fastest:?}");
        assert!(r.volume_error().abs() < 1e-14);
    }
}

#[test]
fn volume_is_kept_and_depth_is_never_negative() {
    for (name, case) in cases() {
        let r = solve(&format!("volume-{name}"), &case);
        assert!(r.volume_error().abs() < 1e-14, "{}", r.volume_error());
        assert!(r.ledger.inflow > 0.0 && r.ledger.outflow == 0.0);
        assert!(r.rows.depth.iter().flatten().all(|d| *d >= 0.0));
        assert_eq!(r.rows.flow[0].len(), NF);
    }
}

#[test]
fn a_run_repeats_to_the_bit() {
    let case = Case::new(true, true, 3, 0.0);
    let (a, b) = (solve("again-a", &case), solve("again-b", &case));
    let bits = |r: &Report| -> Vec<u32> {
        let rows = r.rows.depth.iter().chain(&r.rows.velocity);
        rows.flatten().map(|x| x.to_bits()).collect()
    };
    assert_eq!(bits(&a), bits(&b));
}

#[test]
fn another_physics_opt_in_does_not_run_it() {
    let p = load("token", &Case::new(true, true, 1, 1.0)).unwrap();
    let other = UnqualifiedMode2Token::i_accept_results_that_are_not_regulatory(PhysicsMode::SweSx);
    let refused = ras2025::run(&other, &p).unwrap_err();
    assert!(matches!(
        refused,
        Mode2Error::NotOptedIn {
            mode: PhysicsMode::Ras2025Explicit
        }
    ));
}

fn projection(unit: &str, size: &str) -> Attr {
    let degree = r#"GEOGCS["NAD83",UNIT["degree",0.0174532925199433]]"#;
    let wkt = format!(r#"PROJCS["here",{degree},UNIT["{unit}",{size},AUTHORITY["EPSG","1"]]]"#);
    Attr::text("Project Projection", &wkt)
}

#[test]
fn either_foot_is_taken_as_it_stands() {
    for (unit, size) in [("US survey foot", "0.304800609601219"), ("foot", "0.3048")] {
        let case = Case::new(true, true, 1, 1.0).with("", projection(unit, size));
        load(&format!("foot-{}", size.len()), &case).unwrap();
    }
}

#[test]
fn two_lines_on_one_face_are_refused_with_both_names_and_the_face() {
    let mut case = Case::new(true, true, 3, 0.0);
    case.outlet = true;
    load("apart", &case).unwrap();
    case.outlet_line = INFLOW_LINE;
    let e = load("overlap", &case).unwrap_err();
    assert_eq!(e.exit_code(), 3);
    let said = e.to_string();
    assert!(
        said.contains(r#"boundary lines "in" and "out" both act on face 6"#),
        "{said}"
    );
}

#[test]
fn forcing_that_is_not_a_number_is_refused() {
    for flow in [[f64::NAN, 1.0], [1.0, f64::INFINITY]] {
        let mut case = Case::new(true, true, 1, 1.0);
        case.flow = flow;
        let e = load("forcing", &case).unwrap_err().to_string();
        assert!(e.contains("its series holds the value"), "{e}");
    }
    let mut case = Case::new(true, true, 1, 1.0);
    case.n = 0.0;
    let e = load("smooth", &case).unwrap_err().to_string();
    assert!(e.contains("Manning n is 0"), "{e}");
}

#[test]
fn threads_do_not_change_a_bit() {
    let p = load("threads", &Case::new(true, true, 3, 0.0)).unwrap();
    let one = ras2025::run(&token(), &p).unwrap();
    for threads in [2, 4, 8] {
        let r = ras2025::run_on(&token(), &p, threads).unwrap();
        assert_eq!(r.ledger, one.ledger);
        assert_eq!(r.rows.depth, one.rows.depth);
        assert_eq!(r.rows.velocity, one.rows.velocity);
        assert_eq!(r.rows.flow, one.rows.flow);
    }
}

#[test]
fn what_is_not_modelled_is_refused_by_name() {
    const PLAN: &str = "Plan Data";
    let base = || Case::new(true, true, 3, 0.0);
    let mut met = base();
    met.group = Some("Boundary Conditions/Meteorology/Precipitation");
    let mut extra = base();
    extra.group = Some("Geometry/Bridges");
    let settings = [
        (PLAN, f64_attr("Latitude for Coriolis", 30.0), "Coriolis"),
        (
            PLAN,
            f64_attr("Advection Implicit Factor", 0.5),
            "Implicit Factor is 0.5",
        ),
        (
            PLAN,
            Attr::text("Equation Set", "Diffusion Wave"),
            "Equation Set",
        ),
        (PLAN, Attr::text("LTS Levels", "LtsLevels5"), "LtsLevels5"),
        (PLAN, f64_attr("Time Step Safety Factor", 1.5), "safety"),
        (
            "Geometry",
            Attr::text("Software Version", "0.2.0.1"),
            "0.1.0.5048-dev only",
        ),
        ("Results", Attr::text("Units", "SI"), "US Customary"),
        (
            "",
            Attr::text("Project Units", "SI"),
            "project units are \"SI\"",
        ),
        (
            "",
            Attr::text("Project Units", "Feet"),
            "project units are \"Feet\"",
        ),
        (
            "",
            Attr::text("Project Units", ""),
            "project units are \"\"",
        ),
        (
            "",
            projection("metre", "1"),
            "its projection is in \"metre\"",
        ),
        (
            "",
            projection("link", "0.201168"),
            "its projection is in \"link\"",
        ),
        (
            "",
            Attr::text("Project Projection", "unknown"),
            "no linear unit",
        ),
        ("", attr_i32("Project Projection", 1), "not text"),
    ];
    let mut all: Vec<(Case, &str)> = settings
        .into_iter()
        .map(|(group, attr, say)| (base().with(group, attr), say))
        .collect();
    all.push((met, "Precipitation"));
    let model = Attr::text("Turbulence Model", "Other");
    let other = base().mixed([0.0, 0.3, 0.1, 0.05]).with(PLAN, model);
    all.push((other, "Turbulence Model"));
    let negative = base().mixed([0.0, 0.3, -0.1, 0.05]);
    all.push((negative, "transverse mixing coefficient of -0.1"));
    let mut smooth = base();
    smooth.n = 0.00390625;
    all.push((smooth, "Manning n 0.00390625"));
    all.push((extra, "Geometry/Bridges"));
    for (k, (case, say)) in all.iter().enumerate() {
        let e = load(&format!("refuse{k}"), case).unwrap_err().to_string();
        assert!(e.contains(say), "{say}: {e}");
    }
}

const GROUP: &str = "Results/Unsteady/FastUnsteady/Mode2";

/// Asserts that a writer refused and left nothing behind, not even a partial file.
fn nothing_written(out: &Scratch, refused: Result<(), Mode2Error>, say: &str) {
    let e = refused.unwrap_err().to_string();
    assert!(e.contains(say), "{say}: {e}");
    assert!(!out.0.exists(), "{say}");
    let name = out.0.file_name().unwrap().to_str().unwrap();
    let beside = std::fs::read_dir(out.0.parent().unwrap()).unwrap();
    let left = beside.filter(|f| {
        let f = f.as_ref().unwrap().file_name();
        f.to_string_lossy().contains(name)
    });
    assert_eq!(left.count(), 0, "{say}");
}

#[test]
fn a_written_run_reads_back_and_is_never_overwritten() {
    use fast_unsteady_bundle::hdf::H5;
    use fast_unsteady_swe_mode2::output::{FILE_TYPE, read_provenance};
    let p = load("write-in", &Case::new(true, true, 3, 0.0)).unwrap();
    let r = ras2025::run(&token(), &p).unwrap();
    let out = Scratch::new("write-out");
    let made_by = Mode2Provenance::new(&token(), "cpu");
    ras2025::output::write(&out.0, &p, &r, &made_by).unwrap();
    let written = std::fs::read(&out.0).unwrap();
    let again = ras2025::output::write(&out.0, &p, &r, &made_by).unwrap_err();
    assert!(again.to_string().contains("refusing to overwrite"));
    assert_eq!(std::fs::read(&out.0).unwrap(), written);

    let h = H5::open(&out.0).unwrap();
    for (name, rows) in [
        ("Cell Depth", &r.rows.depth),
        ("Face Velocity", &r.rows.velocity),
        ("Face Flow", &r.rows.flow),
    ] {
        let (shape, values) = h.f32_array(&format!("{GROUP}/{name}")).unwrap();
        assert_eq!(shape, [4, rows[0].len() as u64]);
        assert_eq!(values, rows.concat());
    }
    let (_, time) = h.f64_array(&format!("{GROUP}/Time")).unwrap();
    assert_eq!(time, r.rows.time);
    let root = h.attrs("").unwrap();
    assert_eq!(root["File Type"].as_text(), Some(FILE_TYPE));
    assert_eq!(h.members("").unwrap().0, ["Results"]);
    let said = read_provenance(&out.0).unwrap();
    for (name, value) in [
        ("PhysicsMode", "ras2025-explicit"),
        ("RegulatoryParityQualified", "0"),
        ("Native702ParityTier", "NON_PARITY_CONSERVATIVE_SWE"),
        ("FormalProofPacks", "none"),
        ("Engine", "cpu"),
        ("ReferenceSolverVersion", "0.1.0.5048-dev"),
        ("Units", "US Customary"),
    ] {
        assert_eq!(said[name], value, "{name}");
    }
}

#[test]
fn only_its_own_key_opts_in() {
    let mode = PhysicsMode::Ras2025Explicit;
    for keys in [
        &[][..],
        &["physics.mode2"],
        &["physics.swe_sx", "physics.swe_hll_tsg"],
    ] {
        let refused = UnqualifiedMode2Token::from_allowed_features(mode, keys.iter().copied());
        assert_eq!(
            refused.unwrap_err(),
            Mode2Error::NotOptedIn { mode },
            "{keys:?}"
        );
    }
    let named = UnqualifiedMode2Token::from_allowed_features(mode, ["physics.ras2025_explicit"]);
    assert_eq!(named.unwrap().mode(), mode);
}

#[test]
fn a_provenance_of_another_physics_or_engine_is_not_written() {
    let p = load("cross-in", &Case::new(true, true, 1, 1.0)).unwrap();
    let r = ras2025::run(&token(), &p).unwrap();
    let out = Scratch::new("cross-out");
    let write = |by: &Mode2Provenance| ras2025::output::write(&out.0, &p, &r, by);
    for mode in [PhysicsMode::SweSx, PhysicsMode::SweHllTsg] {
        let other = UnqualifiedMode2Token::i_accept_results_that_are_not_regulatory(mode);
        let by = Mode2Provenance::new(&other, "cpu");
        nothing_written(&out, write(&by), "this is a result of ras2025-explicit");
    }
    for engine in ["cuda", "cuda-lts", "cpu-lts", "CPU", ""] {
        let by = Mode2Provenance::new(&token(), engine);
        nothing_written(&out, write(&by), "comes from cpu");
    }
    let mut by = Mode2Provenance::new(&token(), "cpu");
    by.engine = "cuda".into();
    nothing_written(&out, write(&by), "comes from cpu");
}

#[test]
fn a_report_that_is_not_sound_is_not_written() {
    let p = load("sound-in", &Case::new(true, true, 1, 1.0)).unwrap();
    let r = ras2025::run(&token(), &p).unwrap();
    let out = Scratch::new("sound-out");
    let by = Mode2Provenance::new(&token(), "cpu");
    type Spoil = fn(&mut Report);
    let spoils: [(&str, Spoil); 10] = [
        ("Cell Depth 2 is NaN at 24 s", |r| {
            r.rows.depth[3][2] = f32::NAN
        }),
        ("Cell Depth 0 is -1 at 0 s", |r| r.rows.depth[0][0] = -1.0),
        ("Face Velocity 5 is inf", |r| {
            r.rows.velocity[3][5] = f32::INFINITY
        }),
        ("Face Flow 0 is -inf", |r| {
            r.rows.flow[1][0] = f32::NEG_INFINITY
        }),
        ("a water surface is too large", |r| {
            r.rows.depth[3][0] = f32::MAX
        }),
        ("Cell Depth has 3 rows for 4 times", |r| {
            r.rows.depth.truncate(3)
        }),
        ("Face Flow at 8 s has 37 of 38", |r| {
            r.rows.flow[1].truncate(37)
        }),
        ("times do not rise", |r| r.rows.time[2] = 8.0),
        ("times do not rise", |r| r.rows.time[3] = f64::NAN),
        ("Boundary Inflow is NaN", |r| r.ledger.inflow = f64::NAN),
    ];
    for (say, spoil) in spoils {
        let mut bad = r.clone();
        spoil(&mut bad);
        if say.contains("too large") {
            // The largest `f32` takes a stage of 100 ft without a change, so raise the bed instead.
            let mut p = p.clone();
            p.mesh.cell.z[0] = f64::from(f32::MAX) * 0.5;
            p.mesh.cell.z[1] = f64::from(f32::MAX) * 0.75;
            nothing_written(&out, ras2025::output::write(&out.0, &p, &bad, &by), say);
            continue;
        }
        nothing_written(&out, ras2025::output::write(&out.0, &p, &bad, &by), say);
    }
}
