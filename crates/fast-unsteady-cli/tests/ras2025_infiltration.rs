//! The optional loss step, from a prepared file through both engines and the receipt.
#[allow(dead_code)]
#[path = "../src/mode2/infiltration.rs"]
mod adapter;
#[allow(dead_code)]
#[path = "../../fast-unsteady-swe-mode2/tests/common/ras2025_case.rs"]
mod case;
mod common;

use case::{Case, NC, Rain, Raster, Scratch, i64_attr, prepared};
use fast_unsteady_2d::infiltration::{InfiltrationLoss, RESET_PROPERTY};
use fast_unsteady_bundle::{hdf::H5, ruleset::RuleSet};
use fast_unsteady_h5::build::{attr_f32, compound_type, contiguous, f32_dataset};
use fast_unsteady_h5::{File, H5Type, write_new};
use fast_unsteady_swe_mode2::{
    PhysicsMode, UnqualifiedMode2Token,
    quarantine::HDF_GROUP,
    ras2025::{
        self,
        gpu::Library,
        infiltration::{Extension, KEY},
        multi_area,
    },
};

const PHYSICS: &str = "physics.ras2025_explicit";
const AREA: &str = "Geometry/2D Flow Areas/Mesh";
const LAYER: &str = "Geometry/2D Flow Areas/Mesh/Infiltration";
const DT: f64 = 0.25;
const RATE: f32 = 90.0;

fn column(file: &mut File, name: &str, value: f32) {
    file.datasets.push(f32_dataset(
        &format!("{LAYER}/{name}"),
        &[NC as u64],
        &[value; NC],
        vec![],
    ));
}

fn layer(case: &Case, kind: &str) -> File {
    let mut file = prepared(case);
    match kind {
        "cn" | "pi" => {
            column(&mut file, "Curve Number", 91.0);
            column(&mut file, "Minimum Infiltration Rate", 0.1);
            column(&mut file, "Abstraction Ratio", 0.2);
            let mut data = RESET_PROPERTY.as_bytes().to_vec();
            data.resize(40, 0);
            data.extend(24.0f32.to_le_bytes());
            file.datasets.push(contiguous(
                &format!("{LAYER}/Properties"),
                compound_type(&[
                    ("Name", H5Type::Str { len: 40 }),
                    ("Value", H5Type::Float { size: 4 }),
                ]),
                &[1],
                data,
            ));
            if kind == "pi" {
                let pi: Vec<_> = (0..NC).map(|c| [0., 25., 100.][c % 3]).collect();
                file.datasets.push(f32_dataset(
                    &format!("{AREA}/Percent Impervious/Percent Impervious"),
                    &[NC as u64],
                    &pi,
                    vec![],
                ));
            }
        }
        "ga" => {
            for (key, value) in [
                ("Wetting Front Suction", 3.0),
                ("Saturated Hydraulic Conductivity", 0.35),
                ("Initial Soil Water Content", 0.2),
                ("Saturated Soil Water Content", 0.45),
                ("Residual Soil Water Content", 0.1),
                ("Pore Size Distribution Index", 0.5),
            ] {
                column(&mut file, key, value);
            }
        }
        "dc" => {
            column(&mut file, "Initial Deficit", 0.12);
            column(&mut file, "Maximum Deficit", 1.0);
            column(&mut file, "Potential Percolation Rate", 0.25);
        }
        _ => unreachable!(),
    }
    file
}

fn storm() -> Case {
    Case::new(true, false, 1, 1.0)
        .moving([0.; 3], 0., [0.; 2])
        .with("Plan Data", i64_attr("Base Compute Timestep", 2_500_000))
        .with("Boundary Conditions", i64_attr("Warmup Time", 10_000_000))
        .rained_on(Rain::Constant(RATE, 1.0))
}

fn solve_command(input: &Scratch, out: &Scratch, keys: &[&str]) -> std::process::Command {
    let mut cmd = common::cli();
    cmd.arg("solve")
        .arg(&input.0)
        .args(["--physics", "ras2025-explicit"])
        .args(
            keys.iter()
                .flat_map(|&k| ["--allow-unqualified-feature", k]),
        )
        .arg("--out")
        .arg(&out.0);
    cmd
}

fn solve(input: &Scratch, out: &Scratch, keys: &[&str]) -> std::process::Output {
    solve_command(input, out, keys).output().unwrap()
}

#[test]
fn the_receipt_records_only_the_loss_settings_used_by_the_layers() {
    use fast_unsteady_2d::infiltration::{CN_LOSS_DIVIDES_ENV, CN_ROUNDING_NATIVE_ENV};

    let run = |file: File, keys: &[&str], overrides: &[(&str, &str)]| {
        let input = Scratch::new("settings-in");
        let out = Scratch::new("settings-out");
        write_new(&file, &input.0).unwrap();
        let result = solve_command(&input, &out, keys)
            .env_remove(CN_ROUNDING_NATIVE_ENV)
            .env_remove(CN_LOSS_DIVIDES_ENV)
            .envs(overrides.iter().copied())
            .output()
            .unwrap();
        assert!(result.status.success(), "{result:?}");
        serde_json::from_slice::<serde_json::Value>(&result.stdout).unwrap()
    };
    let keys = &[PHYSICS, KEY];
    let overrides = [(CN_ROUNDING_NATIVE_ENV, "1"), (CN_LOSS_DIVIDES_ENV, "1")];
    for (kind, env, rounding, divides) in [
        ("cn", &[][..], false, false),
        ("cn", &overrides[..1], true, false),
        ("cn", &overrides[1..], false, true),
        ("pi", &overrides[..], true, true),
    ] {
        let receipt = run(layer(&storm(), kind), keys, env);
        assert_eq!(receipt["cn_rounding_native"], rounding);
        assert_eq!(
            receipt["cn_loss_mode"],
            if divides { "linux" } else { "windows" }
        );
        assert_eq!(receipt["cn_loss_divides"], divides);
    }

    let soil = run(layer(&storm(), "ga"), keys, &overrides);
    assert_eq!(soil["cn_rounding_native"], true);
    assert!(soil.get("cn_loss_mode").is_none());
    assert!(soil.get("cn_loss_divides").is_none());

    for grants in [&[PHYSICS][..], &keys[..]] {
        let plain = run(prepared(&storm()), grants, &overrides);
        for key in ["cn_rounding_native", "cn_loss_mode", "cn_loss_divides"] {
            assert!(plain.get(key).is_none(), "{key}");
        }
    }
}

#[test]
fn each_loss_is_applied_in_the_step_and_booked_even_when_rain_is_missed() {
    for kind in ["cn", "pi", "ga", "dc"] {
        let input = Scratch::new(&format!("loss-{kind}"));
        let out = Scratch::new(&format!("loss-out-{kind}"));
        write_new(&layer(&storm(), kind), &input.0).unwrap();
        for keys in [[PHYSICS], [KEY]] {
            let refused = solve(&input, &out, &keys);
            assert_eq!(refused.status.code(), Some(3), "{refused:?}");
            assert!(!out.0.exists());
        }
        let result = solve(&input, &out, &[KEY, PHYSICS]);
        assert!(result.status.success(), "{result:?}");
        let receipt: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
        assert_eq!(
            receipt["unqualified_features_used"],
            serde_json::json!([KEY])
        );
        let run = &receipt["run"];
        assert_eq!(run["steps"], 96);
        assert!(run["warm_up_steps"].as_u64().unwrap() > 0);
        let n = |k: &str| run[k].as_f64().unwrap();
        let gross = n("rain_gross_ft3");
        let loss = n("infiltration_loss_ft3");
        let excess = n("rain_excess_ft3");
        let missed = n("rain_not_taken_ft3");
        assert!(loss > 0. && excess > 0.);
        assert!((gross - (loss + excess)).abs() <= 4. * f64::EPSILON * gross);
        assert!((n("rain_ft3") + missed - excess).abs() < 1e-12 * gross);
        assert!(
            (n("end_volume_ft3") - n("start_volume_ft3") + n("boundary_outflow_ft3")
                - n("boundary_inflow_ft3")
                - n("internal_sources_ft3")
                - (excess - missed))
                .abs()
                < 1e-12 * gross
        );
        if kind == "pi" {
            assert!(missed > 0.);
        }

        let h = H5::open(&input.0).unwrap();
        let model = InfiltrationLoss::read(&h, "Mesh", NC, RuleSet::Hecras70)
            .unwrap()
            .unwrap();
        let mut state = model.state();
        let rate = f64::from(RATE) / 43200.;
        for _ in 0..96 {
            state.route_trial(DT, &mut [rate; NC]).unwrap();
            state.accept_trial();
        }
        let written = H5::open(&out.0).unwrap();
        assert_eq!(
            written.attrs(HDF_GROUP).unwrap()["InfiltrationFeature"].as_text(),
            Some(KEY)
        );
        let (_, vol) = written
            .f64_array(&format!("{HDF_GROUP}/Cell Infiltration Loss"))
            .unwrap();
        let cells = &run["rain_by_cell"];
        for (c, (depth, net)) in state
            .cumulative_depth_ft()
            .zip(state.cumulative_excess_ft())
            .enumerate()
        {
            let f = if kind == "pi" {
                [1., 0.75, 0.][c % 3]
            } else {
                1.
            };
            let value = |key: &str| cells[key][c].as_f64().unwrap();
            let g = value("rain_gross_ft3");
            let l = value("infiltration_loss_ft3");
            let e = value("rain_excess_ft3");
            assert!((g - l - e).abs() <= 4. * f64::EPSILON * g);
            assert!(value("rain_not_taken_ft3") <= e);
            assert!((g / 8000. - rate * 24.).abs() < 1e-12);
            assert!(
                (l / 8000. - depth * f).abs() < 1e-12,
                "{kind} cell {c}: {l} {depth}"
            );
            assert!((e / 8000. - net).abs() < 1e-12);
            assert!((vol[c] - l).abs() < 1e-12);
        }
    }
}

#[test]
fn unsupported_losses_and_active_evapotranspiration_refuse_before_output() {
    for bad in [
        "unknown",
        "mixed",
        "et",
        "orphan",
        "misplaced",
        "bad-pi",
        "missing",
    ] {
        let input = Scratch::new(&format!("bad-loss-{bad}"));
        let out = Scratch::new(&format!("out-loss-{bad}"));
        let mut file = layer(&storm(), "pi");
        match bad {
            "unknown" => column(&mut file, "Other Loss", 1.),
            "mixed" => column(&mut file, "Initial Deficit", 0.1),
            "et" => file.group_attrs.push((
                "Boundary Conditions/Meteorology/Evapotranspiration".into(),
                vec![
                    fast_unsteady_h5::Attr::text("Spatial Data Type", "Constant"),
                    attr_f32("Constant", 1.),
                ],
            )),
            "bad-pi" => {
                file.datasets
                    .retain(|ds| !ds.name.ends_with("/Percent Impervious"));
                file.datasets.push(f32_dataset(
                    &format!("{AREA}/Percent Impervious/Percent Impervious"),
                    &[NC as u64],
                    &[101.; NC],
                    vec![],
                ));
            }
            "missing" => file
                .datasets
                .retain(|ds| !ds.name.ends_with("/Abstraction Ratio")),
            "orphan" => file.datasets.retain(|ds| !ds.name.starts_with(LAYER)),
            "misplaced" => file
                .group_attrs
                .push(("Plan Data/Soil".into(), vec![attr_f32("Constant", 1.)])),
            _ => unreachable!(),
        }
        write_new(&file, &input.0).unwrap();
        let output = solve(&input, &out, &[PHYSICS, KEY]);
        assert_eq!(output.status.code(), Some(3), "{bad}: {output:?}");
        assert!(!out.0.exists());
    }
}

#[test]
fn retries_and_local_steps_agree_bitwise_with_the_cuda_host_reference() {
    let token =
        UnqualifiedMode2Token::from_allowed_features(PhysicsMode::Ras2025Explicit, [PHYSICS, KEY])
            .unwrap();
    let extension = Extension::from_allowed_features([KEY].into_iter(), adapter::read);
    let lib = std::env::var_os(ras2025::gpu::ENV_LIB_PATH).map(|_| Library::load().unwrap());
    if lib.is_none() {
        eprintln!(
            "CUDA comparison skipped, set {} to the host reference library",
            ras2025::gpu::ENV_LIB_PATH
        );
    }
    for kind in ["cn", "pi", "ga", "dc"] {
        let mut moving = Case::new(true, true, 3, 0.).moving([3.; 3], 5., [1500., 500.]);
        moving.outlet = true;
        let rain = Raster::over_the_mesh(&[0., 3.5, 7., 10.25], 90.);
        for (i, case) in [storm(), moving.rained_on(Rain::Gridded(rain))]
            .iter()
            .enumerate()
        {
            let input = Scratch::new(&format!("loss-gpu-{kind}-{i}"));
            write_new(&layer(case, kind), &input.0).unwrap();
            let problem = multi_area::load_with(&input.0, extension.as_ref()).unwrap();
            let p = &problem.areas[0];
            let cpu = ras2025::run(&token, p).unwrap();
            if i == 1 {
                assert!(cpu.retries > 0 || cpu.refined > 0);
            }
            let mut expected = vec![0.; NC];
            p.rain
                .as_ref()
                .unwrap()
                .mean(0, p.plan.duration, &mut expected);
            let cells = cpu.rain_by_cell.as_ref().unwrap();
            for (c, v) in cells.iter().enumerate() {
                let column = p.rain.as_ref().unwrap().column[c] as usize;
                assert!((v.gross / p.mesh.cell.plan[c] - expected[column] * 24.).abs() < 1e-12);
            }
            assert!(cpu.volume_error().abs() < 1e-12);
            let Some(lib) = &lib else { continue };
            let gpu = ras2025::run_gpu(&token, p, lib.clone(), -1).unwrap();
            assert_eq!(
                (cpu.steps, cpu.refined, cpu.retries),
                (gpu.steps, gpu.refined, gpu.retries)
            );
            let bits = |r: &ras2025::Report| {
                let l = r.ledger;
                let mut b: Vec<_> = [
                    r.start_volume,
                    r.end_volume,
                    l.inflow,
                    l.outflow,
                    l.sources,
                    l.not_entered,
                    l.rain,
                    l.rain_missed,
                ]
                .into_iter()
                .map(f64::to_bits)
                .collect();
                for rows in [&r.rows.depth, &r.rows.velocity, &r.rows.flow] {
                    b.extend(rows.iter().flatten().map(|v| u64::from(v.to_bits())));
                }
                for v in r.rain_by_cell.as_ref().unwrap() {
                    b.extend([v.gross, v.loss, v.excess, v.missed].map(f64::to_bits));
                }
                b
            };
            assert_eq!(bits(&cpu), bits(&gpu));
        }
    }
}

#[test]
fn the_extra_grant_is_scoped_to_the_2025_solve() {
    let input = Scratch::new("scope-loss");
    let out = Scratch::new("scope-out");
    write_new(&layer(&storm(), "cn"), &input.0).unwrap();
    let result = common::cli()
        .arg("solve")
        .arg(&input.0)
        .args(["--allow-unqualified-feature", KEY])
        .arg("--out")
        .arg(&out.0)
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(3), "{result:?}");
    assert!(String::from_utf8_lossy(&result.stdout).contains(KEY));
    assert!(!out.0.exists());
}

#[test]
fn an_uncovered_area_contributes_gross_rain_to_the_combined_balance() {
    let token =
        UnqualifiedMode2Token::from_allowed_features(PhysicsMode::Ras2025Explicit, [PHYSICS, KEY])
            .unwrap();
    let extension = Extension::from_allowed_features([KEY].into_iter(), adapter::read);
    let mut areas = vec![];
    for (name, file) in [
        ("covered", layer(&storm(), "ga")),
        ("uncovered", prepared(&storm())),
    ] {
        let input = Scratch::new(name);
        write_new(&file, &input.0).unwrap();
        let mut p = multi_area::load_with(&input.0, extension.as_ref())
            .unwrap()
            .areas
            .remove(0);
        p.area = name.into();
        areas.push(p);
    }
    let problem = ras2025::MultiProblem { areas };
    let report = multi_area::run_on(&token, &problem, 2).unwrap();
    let v = report.total_rain().unwrap();
    let gross = f64::from(RATE) / 43200. * 24. * 8000. * NC as f64;
    assert!((v.gross - 2. * gross).abs() < 1e-12 * gross);
    assert!((v.gross - v.loss - v.excess).abs() < 1e-12 * gross);
    assert!(v.loss > 0. && v.loss < gross);
    assert!(
        report.areas[1]
            .rain_by_cell
            .as_ref()
            .unwrap()
            .iter()
            .all(|v| v.loss == 0. && v.excess == v.gross)
    );
    assert!(report.total_volume_error().abs() < 1e-12);
}
