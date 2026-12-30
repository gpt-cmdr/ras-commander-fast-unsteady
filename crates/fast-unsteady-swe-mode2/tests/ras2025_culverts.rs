//! Culvert barrels of the explicit scheme against HEC-RAS 2025's own numbers on the made-up mesh of
//! `tests/ras2025.rs`, then volume, the written file and the refusals.

#[allow(dead_code)]
#[path = "common/ras2025_case.rs"]
mod case;

use case::{Case, NC, Pipe, Scratch, piped_cases, write};
use fast_unsteady_swe_mode2::ras2025::{self, problem::Problem, run::Report};
use fast_unsteady_swe_mode2::{Mode2Error, Mode2Provenance, PhysicsMode, UnqualifiedMode2Token};

fn token() -> UnqualifiedMode2Token {
    UnqualifiedMode2Token::i_accept_results_that_are_not_regulatory(PhysicsMode::Ras2025Explicit)
}

fn load(name: &str, case: &Case) -> Result<Problem, Mode2Error> {
    let file = Scratch::new(&format!("culverts-{name}"));
    write(&file.0, case);
    ras2025::load(&file.0)
}

fn solve(name: &str, case: &Case) -> Report {
    ras2025::run(&token(), &load(name, case).unwrap()).unwrap()
}

/// What HEC-RAS 2025 0.1.0.5048-dev saved for files with the same contents as [`case::write`]
/// makes: the depths at 24 s, the flow of each barrel at 0, 8, 16 and 24 s, and its velocity at 24 s.
struct Official {
    name: &'static str,
    depth: [f32; NC],
    flow: [[f32; 3]; 4],
    velocity: [f32; 3],
}

#[rustfmt::skip]
fn official() -> [Official; 11] {
    [
        Official {
            name: "fb",
            depth: [1.7674026, 1.7732468, 1.6304321, 1.10215, 0.124298096, 2.0345078, 2.125885, 2.0516891, 1.6002808, 0.20863342, 1.7656708, 1.7720413, 1.633934, 1.1230774, 0.1367569],
            flow: [[19.575802, 16.31298, -3.195717], [19.04026, 15.698316, -3.1380289], [18.236517, 14.442142, -2.8984416], [16.856075, 13.7498865, -2.3644116]],
            velocity: [4.9943924, 6.1698003, -2.101699],
        },
        Official {
            name: "fbf",
            depth: [1.7486649, 1.803833, 1.6163635, 1.0248718, 0.25360107, 2.0062714, 2.1130524, 1.9888916, 1.4036865, 0.40866852, 1.745964, 1.8018265, 1.6182098, 1.0465469, 0.26953888],
            flow: [[19.575802, 16.31298, -3.195717], [18.591095, 15.12558, -3.0832691], [18.148155, 14.3464, -2.8447948], [17.53662, 13.394342, -2.3991282]],
            velocity: [5.8997645, 6.102647, -2.1325583],
        },
        Official {
            name: "lts",
            depth: [1.7217407, 1.807724, 1.5861511, 1.0378723, 0.3021164, 1.9793854, 2.0939255, 1.9255142, 1.4000778, 0.50510406, 1.7189865, 1.8058472, 1.5880966, 1.0580292, 0.31941223],
            flow: [[19.575802, 16.31298, -3.195717], [18.560747, 15.080169, -3.0826685], [18.17967, 14.379102, -2.8398998], [17.520826, 13.361583, -2.3754556]],
            velocity: [5.908718, 6.0964594, -2.1115162],
        },
        Official {
            name: "plain-levels",
            depth: [0.80187225, 0.9394684, 0.7625427, 0.2822876, 0.025772095, 1.3174438, 1.3047638, 1.0544586, 0.41470337, 0.043930054, 0.7864685, 0.93354034, 0.76013947, 0.29436493, 0.028244019],
            flow: [[3.3069518, 1.9212136, -2.705824], [10.715902, 7.471685, -2.2686408], [11.265657, 7.9743366, -1.9783155], [9.747158, 6.823992, -1.8789763]],
            velocity: [5.178028, 4.7886424, -3.4259987],
        },
        Official {
            name: "moving",
            depth: [1.9033432, 2.071083, 2.0533218, 1.8900757, 1.9306107, 2.2428207, 2.2567902, 2.3001404, 2.2423859, 2.513771, 1.7656174, 1.9823685, 2.0170898, 1.8866882, 1.9438782],
            flow: [[19.575802, 16.31298, -3.195717], [21.530926, 18.275404, -2.4382863], [17.253736, 16.704737, -2.0791771], [14.248575, 14.29304, -1.9059888]],
            velocity: [4.2218, 5.1437707, -1.6942123],
        },
        Official {
            name: "warm",
            depth: [0.00031280518, 0.0, 0.0, 0.0, 0.0, 0.4277115, 0.07077789, 0.002105713, 0.0000076293945, 0.0, 0.00008392334, 0.0, 0.0, 0.0, 0.0],
            flow: [[0.0, 0.0, -0.0], [0.0, 0.0, -0.0], [0.0, 0.0, -0.0], [0.028016876, 0.008439609, -0.0]],
            velocity: [0.083909415, 0.031020798, -0.0],
        },
        Official {
            name: "finer",
            depth: [0.22156525, 0.27465057, 0.26480865, 0.083847046, 0.00831604, 0.36382294, 0.41101074, 0.31879425, 0.088661194, 0.010765076, 0.22083282, 0.2737503, 0.26583862, 0.10089111, 0.0104599],
            flow: [[0.5723287, 0.33217677, -1.3020943], [1.0147902, 0.5246069, -0.21550924], [0.9647755, 0.5094142, -0.18321009], [1.1074117, 0.5545578, -0.1442193]],
            velocity: [2.5095937, 2.038344, -1.0284716],
        },
        Official {
            name: "again",
            depth: [0.34457397, 0.2891159, 0.26551056, 0.08383942, 0.00831604, 1.2254562, 0.7644348, 0.37350464, 0.09320068, 0.010810852, 0.30766296, 0.28513336, 0.26650238, 0.10147095, 0.010475159],
            flow: [[0.5723287, 0.33217677, -1.3020943], [1.0330839, 0.5319417, -0.21719305], [1.5429842, 0.7157765, -0.21186817], [3.9475443, 2.3179398, -0.3177272]],
            velocity: [3.830826, 3.4764588, -1.8942804],
        },
        Official {
            name: "flood",
            depth: [2.4837036, 2.8423386, 2.4621277, 1.722374, 0.8809738, 3.8312378, 3.2173767, 2.745346, 2.253868, 2.2379074, 1.6579285, 2.0719986, 1.9362183, 1.3537598, 0.62783813],
            flow: [[4.832944, 3.096803, -3.195717], [29.198542, 25.036146, -2.9455519], [29.998615, 25.923714, -2.9382248], [28.491676, 26.193005, -2.4213874]],
            velocity: [8.441978, 8.857042, -2.1523445],
        },
        Official {
            name: "flood4",
            depth: [3.4573212, 3.7296371, 3.0919266, 2.203537, 1.2003326, 5.0404816, 4.086769, 3.368744, 2.6852264, 2.4693832, 2.5741806, 2.9472656, 2.568184, 1.8602982, 0.96300507],
            flow: [[14.856559, 10.896132, -2.705824], [30.144636, 26.039682, -2.8898387], [29.807808, 26.958519, -3.1499522], [29.461134, 28.290379, -2.723133]],
            velocity: [8.729225, 9.402418, -2.4205627],
        },
        Official {
            name: "level",
            depth: [2.83004, 3.2438583, 3.5724487, 3.931343, 4.3247986, 3.0575943, 3.4747162, 3.8551178, 4.227463, 4.6256256, 2.832672, 3.2449875, 3.573822, 3.9276962, 4.32782],
            flow: [[0.0, 0.0, 0.0], [31.801352, 23.952894, -12.645666], [40.338158, 29.667421, -22.1476], [44.461384, 32.50303, -17.726393]],
            velocity: [1.1999255, 1.3923925, -0.98479956],
        },
    ]
}

/// Between them the cases take plain and symmetric steps, one to four levels, a warm-up, refused
/// global steps, global steps taken again with finer levels, and barrels that swing about no flow.
#[test]
fn barrels_match_the_official_program() {
    let (mut retries, mut refined, mut against) = (0, 0, 0);
    for ((name, case), official) in piped_cases().iter().zip(official()) {
        assert_eq!(*name, official.name);
        let r = solve(name, case);
        assert_eq!(r.rows.time, [0.0, 8.0, 16.0, 24.0]);
        let last = r.rows.depth.last().unwrap();
        for (c, (ours, theirs)) in last.iter().zip(official.depth).enumerate() {
            // A stage near 100 ft is saved in single precision: one bit is 7.6e-6 ft.
            assert!(
                (ours - theirs).abs() < 1e-5,
                "{name}: cell {c}: {ours} for {theirs}"
            );
        }
        for (ours, theirs) in r.rows.culvert_flow.iter().zip(official.flow) {
            for (ours, theirs) in ours.iter().zip(theirs) {
                let most = f32::max(2e-3, 1e-3 * theirs.abs());
                assert!(
                    (ours - theirs).abs() < most,
                    "{name}: {ours} for {theirs} ft3/s"
                );
                against += u32::from(theirs < 0.0);
            }
        }
        for (ours, theirs) in r.rows.culvert_velocity[3].iter().zip(official.velocity) {
            assert!(
                (ours - theirs).abs() < 1e-2,
                "{name}: {ours} for {theirs} ft/s"
            );
        }
        assert!(
            r.volume_error().abs() < 1e-14,
            "{name}: {}",
            r.volume_error()
        );
        retries += r.retries;
        refined += r.refined;
    }
    assert!(retries > 0 && refined > 0 && against > 0);
}

#[test]
fn threads_do_not_change_a_bit() {
    for (name, case) in piped_cases() {
        let p = load(&format!("threads-{name}"), &case).unwrap();
        let one = ras2025::run_on(&token(), &p, 1).unwrap();
        for threads in [2, 4, 8] {
            let r = ras2025::run_on(&token(), &p, threads).unwrap();
            assert_eq!(r.ledger, one.ledger);
            for (a, b) in [
                (&r.rows.depth, &one.rows.depth),
                (&r.rows.velocity, &one.rows.velocity),
                (&r.rows.flow, &one.rows.flow),
                (&r.rows.culvert_flow, &one.rows.culvert_flow),
                (&r.rows.culvert_velocity, &one.rows.culvert_velocity),
            ] {
                assert_eq!(a, b, "{name}: {threads} threads");
            }
        }
    }
}

#[test]
fn what_is_not_modelled_is_refused_by_name() {
    let with = |change: fn(&mut Pipe)| {
        let mut case = Case::new(true, true, 3, 0.0).piped();
        change(&mut case.pipes[0]);
        case
    };
    let mut bridge = with(|_| ());
    bridge.group = Some("Geometry/Culverts/Weirs");
    let mut all = vec![(bridge, "Geometry/Culverts/Weirs is not modelled")];
    for (change, say) in [
        (
            (|p| p.shape = "Ellipse") as fn(&mut Pipe),
            "culvert barrel \"box\": its shape \"Ellipse\" is not modelled",
        ),
        (|p| p.shape = "Pipe Arch", "its shape \"Pipe Arch\""),
        (|p| p.opening = "2:2", "its opening \"2:2\" is not modelled"),
        (
            |p| p.opening = "57:1",
            "its opening \"57:1\" is not modelled",
        ),
        (
            |p| p.points.insert(1, [300.0, 90.0]),
            "its line has 3 points",
        ),
        (|p| p.points[1] = [900.0, 90.0], "is in no cell"),
        (
            |p| p.points[1] = [p.points[0][0] + 5.0, p.points[0][1]],
            "both its ends lie in cell 6",
        ),
        (|p| p.size[5] = 0.2, "whole 1024ths of a foot"),
        (|p| p.size[0] = -1.0, "has to be over zero"),
        (|p| p.invert[0] += 500.0, "steeper than its own line"),
    ] {
        all.push((with(change), say));
    }
    for (k, (case, say)) in all.iter().enumerate() {
        let e = load(&format!("refuse{k}"), case).unwrap_err();
        assert!(e.is_refusal(), "{e}");
        assert!(e.to_string().contains(say), "{say}: {e}");
    }
}

#[test]
fn a_written_run_has_the_barrels_only_when_there_are_any() {
    use fast_unsteady_bundle::hdf::H5;
    const GROUP: &str = "Results/Unsteady/FastUnsteady/Mode2";
    let made_by = Mode2Provenance::new(&token(), "cpu");
    let whole = Case::new(true, true, 3, 0.0);
    for (name, case, barrels) in [("with", whole.clone().piped(), 3), ("without", whole, 0)] {
        let p = load(name, &case).unwrap();
        let r = ras2025::run(&token(), &p).unwrap();
        let out = Scratch::new(&format!("culverts-out-{name}"));
        ras2025::output::write(&out.0, &p, &r, &made_by).unwrap();
        let h = H5::open(&out.0).unwrap();
        for (table, rows, wide) in [
            ("Culvert Flow", &r.rows.culvert_flow, 1),
            ("Culvert Velocity", &r.rows.culvert_velocity, 1),
            ("Culvert Outside Depth", &r.rows.culvert_depth, 2),
        ] {
            let path = format!("{GROUP}/{table}");
            assert_eq!(h.exists(&path).unwrap(), barrels > 0, "{path}");
            if barrels > 0 {
                let (shape, values) = h.f32_array(&path).unwrap();
                assert_eq!(shape, [4, barrels * wide]);
                assert_eq!(values, rows.concat());
            }
        }
        assert_eq!(
            h.exists(&format!("{GROUP}/Culvert Names")).unwrap(),
            barrels > 0
        );
    }
}
