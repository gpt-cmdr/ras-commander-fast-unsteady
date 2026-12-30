//! The rain that drives a run over the saved rows of a native result. Rain that is asked for and not
//! in the file must be a refusal: a run without it closes its volume perfectly on the wrong forcing.

#[path = "../../fast-unsteady-cli/tests/common/channel.rs"]
mod channel;

use channel::{ACCOUNT, RAIN, Scratch, i32_attr, plan, saved_depth, saved_rows, wave, write_plan};
use fast_unsteady_h5::File;
use fast_unsteady_h5::build::{attr_f32, f32_dataset};
use fast_unsteady_swe_mode2::Mode2Error;
use fast_unsteady_swe_mode2::hecras::{self, Forcing, Loaded, NativeRows};

const EXCESS: &str = "Cell Cumulative Excess Depth";
const FALLEN: &str = "Cell Cumulative Precipitation Depth";
const SOAKED: &str = "Cell Cumulative Infiltration Depth";
/// Three saved rows, and a rain that has all fallen by the second.
const MINUTES: [f64; 3] = [0.0, 10.0, 20.0];
const DEPTH: [f32; 3] = [0.0, 0.6, 0.6];

fn read(name: &str, change: impl Fn(&mut File)) -> (Loaded, Result<NativeRows, Mode2Error>) {
    let dir = Scratch::new(&format!("forcing-{name}"));
    let mut file = plan(&wave(100.0));
    saved_rows(&mut file, &MINUTES);
    change(&mut file);
    let path = write_plan(&dir.path("plan"), &file);
    let loaded = hecras::load(&path).unwrap();
    let rows = loaded.rows(None);
    // The stages alone can always be read, and never drive a run.
    let states = loaded.states(None).unwrap();
    assert_eq!(states.forcing, Forcing::NotRead);
    let e = states.excess_rate(0, 1, &loaded).unwrap_err();
    assert!(e.is_refusal(), "{e}");
    (loaded, rows)
}

fn accepted(name: &str, change: impl Fn(&mut File)) -> (Forcing, [f64; 2]) {
    let (loaded, rows) = read(name, change);
    let rows = rows.unwrap_or_else(|e| panic!("{name}: {e}"));
    let rate = |k: usize| rows.excess_rate(k, k + 1, &loaded).unwrap()[3];
    (rows.forcing, [rate(0), rate(1)])
}

fn refused(name: &str, change: impl Fn(&mut File)) -> String {
    let (_, rows) = read(name, change);
    let e = rows
        .err()
        .unwrap_or_else(|| panic!("{name}: a run without its rain"));
    assert_eq!(e.exit_code(), 3, "{e}");
    e.to_string()
}

fn rain(file: &mut File, enabled: Option<i32>) {
    let attrs = enabled.map(|v| i32_attr("Enabled", &[v]));
    file.group_attrs
        .push((RAIN.into(), attrs.into_iter().collect()));
}

fn booked(file: &mut File, acre_feet: f32) {
    let attrs = vec![attr_f32("Precip Excess (acre feet)", acre_feet)];
    file.group_attrs.push((ACCOUNT.into(), attrs));
}

fn hyetograph(file: &mut File) {
    let base = "Event Conditions/Unsteady/Boundary Conditions/Precipitation Hydrographs";
    let table = f32_dataset(&format!("{base}/2D: Mesh"), &[1, 2], &[0.0, 0.1], vec![]);
    file.datasets.push(table);
}

fn infiltration(file: &mut File) {
    let path = "Geometry/2D Flow Areas/Mesh/Infiltration/Curve Number";
    file.datasets
        .push(f32_dataset(path, &[20], &[80.0; 20], vec![]));
}

/// 0.6 in over a cell of 100 ft by 100 ft in ten minutes, in cubic feet per second.
const RATE: f64 = 0.05 * 10_000.0 / 600.0;

fn near(rates: [f64; 2]) {
    assert!((rates[0] - RATE).abs() < 1.0e-6 * RATE, "{rates:?}");
    assert_eq!(rates[1], 0.0);
}

#[test]
fn a_plan_without_rain_runs_without_rain() {
    assert_eq!(accepted("none", |_| {}), (Forcing::None, [0.0; 2]));
    let off = |f: &mut File| rain(f, Some(0));
    assert_eq!(accepted("off", off), (Forcing::None, [0.0; 2]));
    // An account that booked nothing, and an infiltration layer that has nothing to soak up.
    let dry = |f: &mut File| {
        booked(f, 0.0);
        infiltration(f);
    };
    assert_eq!(accepted("dry", dry), (Forcing::None, [0.0; 2]));
}

#[test]
fn net_excess_is_taken_before_precipitation() {
    let (forcing, rates) = accepted("net", |f| {
        rain(f, Some(1));
        infiltration(f);
        saved_depth(f, FALLEN, &[0.0, 1.5, 1.5]);
        saved_depth(f, SOAKED, &[0.0, 0.9, 0.9]);
        saved_depth(f, EXCESS, &DEPTH);
        booked(f, 2.0);
    });
    assert_eq!(forcing, Forcing::NetExcess);
    near(rates);
}

#[test]
fn precipitation_without_losses_is_all_excess() {
    // Older results have no `Enabled` attribute.
    for (name, enabled) in [("lossless", Some(1)), ("lossless-old", None)] {
        let (forcing, rates) = accepted(name, |f| {
            rain(f, enabled);
            saved_depth(f, FALLEN, &DEPTH);
            booked(f, 2.0);
        });
        assert_eq!(forcing, Forcing::LosslessPrecipitation);
        near(rates);
    }
}

#[test]
fn rain_that_is_not_in_the_file_is_refused() {
    // The plan rains and the result saved no depth.
    let e = refused("missing", |f| rain(f, Some(1)));
    assert!(e.contains(RAIN) && e.contains(EXCESS), "{e}");
    let e = refused("hyetograph", hyetograph);
    assert!(e.contains("Precipitation Hydrographs"), "{e}");
    let e = refused("booked", |f| booked(f, 5843.135));
    assert!(e.contains("Precip Excess"), "{e}");
    // The East Galveston Bay result: rain booked, and saved depths that are all zero.
    let e = refused("zeros", |f| {
        rain(f, None);
        saved_depth(f, FALLEN, &[0.0; 3]);
        booked(f, 5843.135);
    });
    assert!(e.contains("5843.1"), "{e}");
    let e = refused("zero-excess", |f| {
        saved_depth(f, EXCESS, &[0.0; 3]);
        booked(f, 1.0);
    });
    assert!(e.contains("all zero"), "{e}");
}

#[test]
fn rain_with_losses_and_no_net_excess_is_refused() {
    type Loss = fn(&mut File);
    let losses: [(&str, Loss); 3] = [
        ("Infiltration", infiltration),
        (SOAKED, |f| saved_depth(f, SOAKED, &[0.0, 0.1, 0.1])),
        ("Evapotranspiration", |f| {
            let path = "Event Conditions/Meteorology/Evapotranspiration";
            f.group_attrs.push((path.into(), Vec::new()));
        }),
    ];
    for (k, (name, add)) in losses.into_iter().enumerate() {
        let e = refused(&format!("loss-{k}"), |f| {
            rain(f, Some(1));
            saved_depth(f, FALLEN, &DEPTH);
            add(f);
        });
        assert!(e.contains(name) && e.contains("losses"), "{e}");
    }
}

#[test]
fn a_depth_that_is_no_depth_is_refused() {
    for (name, bad) in [("nan", f32::NAN), ("inf", f32::INFINITY), ("neg", -0.1)] {
        for of in [EXCESS, FALLEN] {
            let e = refused(&format!("{name}-{}", of.len()), |f| {
                rain(f, Some(1));
                saved_depth(f, of, &[0.0, bad, 0.6]);
            });
            assert!(e.contains(of) && e.contains("row 1"), "{e}");
        }
    }
}
