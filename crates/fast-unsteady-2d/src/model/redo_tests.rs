//! A step taken again in smaller pieces against the run that takes those pieces as its steps:
//! whatever the discarded tries leave behind, or a piece leaves out, shows as a difference.

use super::tests::{area_rain_and_curve_number_model, flow_model};
use super::*;
use crate::pieces::{REDO_HALVINGS, forced};

/// Pieces of a step in these tests: every step is cut in halves of halves.
const LEVEL: u32 = 2;
const PIECES: i64 = 1 << LEVEL;

fn solver() -> Box<dyn LinearSolver> {
    #[cfg(feature = "faer")]
    return crate::dw::faer_solver();
    #[cfg(not(feature = "faer"))]
    Box::new(fast_unsteady_linalg::skyline::SkylineSolver::new())
}

fn step(model: &mut Model, seconds: i64) {
    model.base_step = seconds.into();
    model.areas[0].step.seconds = seconds as f64;
}

/// An inflow line beside a normal-depth style interior, 40 s in steps of 4 s.
fn inflow() -> Model {
    let mut model = flow_model(0, 0);
    model.end = 40;
    model.output_seconds = 4;
    model.additional.cell_water_surface_error = true;
    model.additional.face_courant = true;
    step(&mut model, 4);
    model
}

/// Rain with curve-number losses, 6 h in steps of 30 min.
fn rain() -> Model {
    area_rain_and_curve_number_model()
}

/// Water over a crest inside the area.
fn crest() -> Model {
    let mut model = inflow();
    model.additional = Default::default();
    model.same_mesh_links =
        vec![crate::same_mesh_link::crest_stop_tests::link(110.0, false, false).0];
    model
}

/// `plan` on the Courant clock, whose step stays the plan's.
fn courant(plan: fn() -> Model) -> Model {
    let mut model = plan();
    model.native_courant = Some(crate::adaptive::NativeCourantControls {
        minimum: 0.0,
        maximum: 1e6,
        count_to_double: 1000,
        max_doublings: 0,
        max_halvings: 0,
    });
    model
}

/// Everything a run writes but the rows of its steps.
fn written(area: &AreaOutput) -> Vec<(&'static str, Vec<f64>)> {
    let wide = |values: &[f32]| values.iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
    let summary = area.summary.as_ref().expect("the run keeps a summary");
    let mut kept = Vec::new();
    for (name, times, records) in [
        ("maximum stage", "its times", &summary.maximum_stage),
        ("minimum stage", "its times", &summary.minimum_stage),
        ("maximum velocity", "its times", &summary.maximum_velocity),
        ("minimum velocity", "its times", &summary.minimum_velocity),
        ("maximum error", "its times", &summary.maximum_error),
    ] {
        kept.push((name, records.iter().map(|r| r.value).collect()));
        kept.push((times, records.iter().map(|r| r.days.into()).collect()));
    }
    kept.extend([
        ("water surface", wide(&area.water_surface)),
        ("face velocity", wide(&area.face_velocity)),
        ("face Courant", wide(&area.face_courant)),
        ("cell error", wide(&area.cell_water_surface_error)),
        ("losses", wide(&area.cumulative_infiltration_inches)),
        ("excess", wide(&area.cumulative_excess_inches)),
        ("rain", wide(&area.cumulative_precipitation_inches)),
        ("volumes", area.external_volume.to_vec()),
        ("split volumes", wide(&area.split_volume)),
    ]);
    kept
}

/// Check `run` on `plan` with every step cut in pieces against the plan with the shorter step.
/// The host gives the same bits. On the device the solves of a discarded try leave their
/// multigrid levels behind, so the next solve ends elsewhere inside its tolerance; `within` is
/// that room, relative, and a record's time can then move between equal values.
fn pieces_match_the_shorter_step(
    name: &str,
    within: f64,
    plan: impl Fn() -> Model,
    run: impl Fn(&Model) -> Vec<AreaOutput>,
) {
    let mut short = plan();
    let seconds = short.areas[0].step.seconds as i64;
    let steps = (short.end - short.start) / seconds;
    step(&mut short, seconds / PIECES);
    let short = run(&short);
    let mut long = plan();
    long.redo_halvings = REDO_HALVINGS;
    let long = forced::with(LEVEL, || run(&long));
    for ((what, a), (_, b)) in written(&short[0]).into_iter().zip(written(&long[0])) {
        assert_eq!(a.len(), b.len(), "{name}: {what}");
        if within > 0.0 && what == "its times" {
            continue;
        }
        for (k, (a, b)) in a.iter().zip(&b).enumerate() {
            let same = a.to_bits() == b.to_bits() || (a - b).abs() <= within * a.abs().max(1.0);
            assert!(same, "{name}: {what} {k}: {a} vs {b}");
        }
    }
    let redone = &long[0].redone;
    assert_eq!(
        (
            redone.steps as i64,
            redone.pieces as i64,
            redone.unconverged
        ),
        (steps, steps * PIECES, 0),
        "{name}"
    );
    assert_eq!(redone.shortest_seconds, (seconds / PIECES) as f64, "{name}");
    // One row per step, and one for the start.
    assert_eq!(long[0].iterations.len() as i64, steps + 1, "{name}");
    let rows = &long[0].water_surface;
    let cells = long[0].cell_count;
    assert_ne!(
        rows[..cells],
        rows[rows.len() - cells..],
        "{name}: nothing moves"
    );
}

fn fixed(model: &Model) -> Vec<AreaOutput> {
    let run = model.run_fixed_step_outputs(solver, model.output_seconds);
    run.unwrap().areas
}

fn on_the_courant_clock(model: &Model) -> Vec<AreaOutput> {
    let run = model.run_native_courant(solver, model.output_seconds, model.output_seconds, false);
    run.unwrap().areas
}

#[test]
fn a_redone_fixed_step_is_the_shorter_steps() {
    pieces_match_the_shorter_step("inflow", 0.0, inflow, fixed);
    pieces_match_the_shorter_step("rain", 0.0, rain, fixed);
    pieces_match_the_shorter_step("crest", 0.0, crest, fixed);
}

#[test]
fn a_redone_courant_step_is_the_shorter_steps() {
    pieces_match_the_shorter_step("inflow", 0.0, || courant(inflow), on_the_courant_clock);
    pieces_match_the_shorter_step("rain", 0.0, || courant(rain), on_the_courant_clock);
    pieces_match_the_shorter_step("crest", 0.0, || courant(crest), on_the_courant_clock);
}

/// A strong inflow into a cell whose storage slope halves at each foot, 8 s in steps of 4 s. Each
/// foot that a step rises past takes one more solve.
fn stepped() -> Model {
    let mut model = flow_model(0, 0);
    model.geometry.areas = vec![crate::dw::native_iteration_cap_tests::stepped_area()];
    let BoundaryKind::Flow { series, .. } = &mut model.boundaries[0][0].kind else {
        unreachable!()
    };
    *series = crate::boundary::Hydrograph::from_points(vec![0.0, 1.0], vec![300.0; 2]);
    model.end = 8;
    model.output_seconds = 4;
    step(&mut model, 4);
    model
}

/// An inflow whose second solve is back where the first began, 4 s in one step.
fn cycling() -> Model {
    let mut model = stepped();
    model.geometry.areas = vec![crate::dw::native_iteration_cap_tests::cycling_area()];
    model.initial_elevations = vec![Some(100.5)];
    model.boundaries[0][0].faces.truncate(1);
    let BoundaryKind::Flow { series, .. } = &mut model.boundaries[0][0].kind else {
        unreachable!()
    };
    *series = crate::boundary::Hydrograph::from_points(vec![0.0, 1.0], vec![256.0; 2]);
    model.end = 4;
    model
}

/// `plan` with at most `solves` solves in an outer iteration, without the opt-in that ends such an
/// iteration as HEC-RAS does.
fn few_solves(plan: impl Fn() -> Model, solves: usize, halvings: u32) -> Model {
    let mut model = plan();
    model.redo_halvings = halvings;
    let step = &mut model.areas[0].step;
    assert!(!step.native_iteration_cap);
    step.max_iterations = solves;
    step.stage_tolerance = 1e-5;
    step.volume_tolerance = 1e-5;
    model
}

/// A [`stepped`] step whose volumes do not balance within the solves of an outer iteration stops a
/// run that follows HEC-RAS exactly. By default it is a step that did not converge, taken again in
/// pieces.
fn an_unbalanced_step_is_redone(
    name: &str,
    plan: impl Fn() -> Model,
    run: impl Fn(&Model) -> Result<Vec<AreaOutput>, String>,
) {
    let default = |solves| {
        run(&few_solves(&plan, solves, REDO_HALVINGS))
            .unwrap()
            .remove(0)
    };
    // The steps taken again, their pieces, and the steps whose smallest pieces do not balance.
    for (solves, expected) in [(1, (2, 32, 2)), (2, (1, 4, 0)), (3, (1, 2, 0))] {
        let error = run(&few_solves(&plan, solves, 0)).unwrap_err();
        assert!(crate::dw::ran_out_of_solves(&error), "{name}: {error}");
        let area = default(solves);
        let redone = &area.redone;
        let counts = (redone.steps, redone.pieces, redone.unconverged);
        assert_eq!(counts, expected, "{name}: {solves}");
        // Such a step stays in the record as one that did not converge.
        let left = area.iterations.iter().filter(|row| row.status < 0).count();
        assert_eq!(left as u64, redone.unconverged, "{name}: {solves}");
        assert!(area.water_surface.iter().all(|z| z.is_finite()), "{name}");
    }
    // A step that ends where it began has no correction left, but its inflow is missing.
    let cycle = || {
        let mut model = plan();
        let other = cycling();
        model.geometry.areas = other.geometry.areas;
        model.initial_elevations = other.initial_elevations;
        model.boundaries = other.boundaries;
        model.end = other.end;
        model
    };
    let area = run(&few_solves(cycle, 1, REDO_HALVINGS)).unwrap().remove(0);
    assert_eq!(area.redone.steps, 1, "{name}");
    let level = area.water_surface[area.water_surface.len() / 2];
    assert!((101.0..101.1).contains(&level), "{name}: {level} ft");
    // Enough solves for the whole step: nothing is redone, and nothing changes.
    let exact = run(&few_solves(&plan, 4, 0)).unwrap().remove(0);
    let area = default(4);
    assert_eq!(area.redone.steps, 0, "{name}");
    assert_eq!(area.iterations.len(), exact.iterations.len(), "{name}");
    assert_eq!(area.water_surface, exact.water_surface, "{name}");
}

#[test]
fn a_step_that_runs_out_of_solves_is_redone() {
    let seconds = |model: &Model| model.output_seconds;
    an_unbalanced_step_is_redone("fixed", stepped, |model| {
        let run = model.run_fixed_step_outputs(solver, seconds(model))?;
        Ok(run.areas)
    });
    let plan = || courant(stepped);
    an_unbalanced_step_is_redone("Courant", plan, |model| {
        let run = model.run_native_courant(solver, seconds(model), seconds(model), false)?;
        Ok(run.areas)
    });
}

#[cfg(all(feature = "faer", feature = "gpu-amg"))]
mod device {
    use super::*;

    const DEVICE: f64 = 1e-6;

    fn fixed_vram(model: &Model) -> Vec<AreaOutput> {
        let run = model.try_run_fixed_step_vram(model.output_seconds, false);
        run.unwrap().expect("the resident driver ran").areas
    }

    fn courant_vram(model: &Model) -> Vec<AreaOutput> {
        let seconds = model.output_seconds;
        let run = model.try_run_courant_vram(seconds, seconds, false, false);
        run.unwrap().expect("the resident driver ran").areas
    }

    #[test]
    #[ignore = "requires a CUDA device and the resident DW plugin"]
    fn vram_redone_steps_are_the_shorter_steps() {
        pieces_match_the_shorter_step("inflow", DEVICE, inflow, fixed_vram);
        pieces_match_the_shorter_step("rain", DEVICE, rain, fixed_vram);
        pieces_match_the_shorter_step("crest", DEVICE, crest, fixed_vram);
        pieces_match_the_shorter_step("Courant inflow", DEVICE, || courant(inflow), courant_vram);
        pieces_match_the_shorter_step("Courant rain", DEVICE, || courant(rain), courant_vram);
        pieces_match_the_shorter_step("Courant crest", DEVICE, || courant(crest), courant_vram);
    }

    #[test]
    fn the_device_reports_an_unbalanced_step_as_one() {
        use fast_unsteady_gpu_dw_cuda::DW_STEP_UNBALANCED;
        assert!(crate::dw::ran_out_of_solves(DW_STEP_UNBALANCED));
    }

    #[test]
    #[ignore = "requires a CUDA device and the resident DW plugin"]
    fn vram_steps_that_run_out_of_solves_are_redone() {
        an_unbalanced_step_is_redone("fixed", stepped, |model| {
            let run = model.try_run_fixed_step_vram(model.output_seconds, false)?;
            Ok(run.expect("the resident driver ran").areas)
        });
        let plan = || courant(stepped);
        an_unbalanced_step_is_redone("Courant", plan, |model| {
            let seconds = model.output_seconds;
            let run = model.try_run_courant_vram(seconds, seconds, false, false)?;
            Ok(run.expect("the resident driver ran").areas)
        });
        let on_device = || {
            let mut model = stepped();
            model.additional.face_flow = true;
            model.prepare_device_areas().unwrap();
            model
        };
        an_unbalanced_step_is_redone("area on the device", on_device, |model| {
            let run = model.run_fixed_step_outputs(solver, model.output_seconds)?;
            Ok(run.areas)
        });
    }

    /// The area steps on the device while the host keeps its forcing.
    #[test]
    #[ignore = "requires a CUDA device and the resident DW plugin"]
    fn vram_area_steps_redone_are_the_shorter_steps() {
        let on_device = |plan: fn() -> Model| {
            move || {
                let mut model = plan();
                model.additional.face_flow = true;
                model.prepare_device_areas().unwrap();
                model
            }
        };
        pieces_match_the_shorter_step("inflow", DEVICE, on_device(inflow), fixed);
        pieces_match_the_shorter_step("rain", DEVICE, on_device(rain), fixed);
    }
}

/// A run whose steps all converge does not depend on the rule, and one whose steps never do keeps
/// one row a step and says so.
#[test]
fn only_steps_that_do_not_converge_are_redone() {
    let with = |halvings, iterations: Option<usize>| {
        let mut model = inflow();
        model.redo_halvings = halvings;
        if let Some(limit) = iterations {
            model.areas[0].step.max_iterations = limit as _;
            model.areas[0].step.native_iteration_cap = true;
            model.areas[0].step.stage_tolerance = 1e-13;
            model.areas[0].step.volume_tolerance = 1e-13;
        }
        fixed(&model).remove(0)
    };
    let (exact, default) = (with(0, None), with(REDO_HALVINGS, None));
    assert_eq!(format!("{exact:?}"), format!("{default:?}"));
    assert_eq!(default.redone, Default::default());

    let (exact, default) = (with(0, Some(1)), with(REDO_HALVINGS, Some(1)));
    let left = exact.redone.unconverged;
    assert!(exact.redone.steps == 0 && left > 0, "{:?}", exact.redone);
    assert!(exact.redone.warning().is_none());
    let redone = &default.redone;
    assert!(redone.steps >= left && redone.unconverged > 0, "{redone:?}");
    // Every piece of such a step goes to the smallest size, unless its first halves converge.
    assert!(redone.pieces > 8 * redone.steps, "{redone:?}");
    assert_eq!(redone.shortest_seconds, 0.25);
    assert_eq!(default.iterations.len(), exact.iterations.len());
    let warning = redone.warning().unwrap();
    assert!(warning.contains(&format!("{} of them", redone.unconverged)));
}

#[test]
#[cfg(feature = "faer")]
fn substep_no_marks_preserves_rain_bits() {
    let mut model = rain();
    model.infiltration[0] = None;
    let bits = |model: &Model| {
        let output = fixed(model);
        let values = written(&output[0])
            .into_iter()
            .flat_map(|(_, v)| v)
            .map(f64::to_bits)
            .collect::<Vec<_>>();
        (values, output[0].substep)
    };
    let (baseline, off) = bits(&model);
    assert!(off.is_none());
    assert!(!baseline.is_empty());
    for estimator in [
        dw_substep::Estimator::Stage,
        dw_substep::Estimator::Hydraulic,
    ] {
        model.substep = Some(dw_substep::Config {
            tol_ft: 1e6,
            estimator,
            ..Default::default()
        });
        let (repeat, quiet) = bits(&model);
        assert_eq!(quiet.unwrap().steps, 0);
        assert_eq!(baseline, repeat);
    }
}

#[cfg(feature = "faer")]
pub(super) fn valley(interval: &str, refine: bool) -> Model {
    use crate::boundary::{BoundaryFace, Hydrograph};
    use crate::htab::Tables;

    let mut model = flow_model(0, 0);
    let (mut area, west, _) = crate::dw::amg_parity_tests::synthetic_flow_area(30, 24, 80.0);
    let (mesh, sections) = area.edit();
    // Orient each edge along its cell ring for hydraulic centroids.
    for face in &mut mesh.faces {
        if face.unit_normal[1] > 0.0 || face.unit_normal[0] < 0.0 {
            face.points.swap(0, 1);
        }
    }
    for cell in &mesh.cells[..mesh.physical_cell_count] {
        mesh.cell_faces[cell.faces.clone()].sort_by_key(|entry| {
            let [x, y] = mesh.faces[entry.face]
                .unit_normal
                .map(|d| d as i32 * entry.orientation);
            match (x, y) {
                (1, 0) => 0,
                (0, 1) => 1,
                (-1, 0) => 2,
                _ => 3,
            }
        });
    }
    let mut values = Vec::new();
    let mut ranges = Vec::new();
    for face in &mesh.faces {
        let start = values.len();
        let z = face.minimum_elevation;
        values.push([z, 0.0, face.length, 0.04]);
        values.push([z + 10.0, 10.0 * face.length, face.length, 0.04]);
        ranges.push(start..values.len());
    }
    *sections = Tables::from_owned(ranges, values);
    model.geometry.areas[0] = area;
    let start = "01Jan2000 00:00:00";
    model.start = parse_datetime(start).unwrap();
    model.end = model.start + 240;
    model.base_step = StepInterval::parse(interval).unwrap();
    model.areas[0].step.seconds = model.base_step.seconds();
    model.areas[0].step.stage_tolerance = 1e-6;
    model.areas[0].step.volume_tolerance = 1e-8;
    model.output_seconds = 30;
    model.precipitation = Some(
        GriddedRain::read_area_hydrograph(
            precipitation_hydrograph::AreaPrecipitation {
                area: model.geometry.areas[0].name.clone(),
                start_date: start.into(),
                ordinates: vec![[0.0, 0.0], [1.0 / 24.0, 2.0]],
            },
            &model.geometry,
            model.start,
        )
        .unwrap(),
    );
    model.boundaries[0] = vec![BoundaryLine {
        name: "Release".into(),
        kind: BoundaryKind::Flow {
            series: Hydrograph::from_points(
                [0.0, 30.0, 33.75, 90.0, 93.75, 240.0]
                    .map(|t| t / 3600.0)
                    .to_vec(),
                vec![0.0, 0.0, 120.0, 120.0, 0.0, 0.0],
            ),
            energy_slope: 0.001,
        },
        faces: vec![BoundaryFace {
            index: west[12],
            fraction: 1.0,
        }],
    }];
    model.redo_halvings = REDO_HALVINGS;
    model.substep = refine.then_some(dw_substep::Config {
        max_fraction: 0.5,
        full_closure: true,
        ..Default::default()
    });
    model
}

#[test]
#[cfg(feature = "faer")]
fn substep_reference_line_integrates_the_ramp_on_both_clocks() {
    use crate::boundary::Hydrograph;
    use fast_unsteady_results::twod::LineColumn;

    for adaptive in [false, true] {
        let mut model = adaptive_valley(false);
        if !adaptive {
            model.native_courant = None;
        }
        model.end = model.start + 90;
        let release = &mut model.boundaries[0][0];
        let face = release.faces[0].index;
        let (_, outward) = model.geometry.areas[0].mesh.boundary_cell(face).unwrap();
        // The first interval is quiet. The next eight pieces end at
        // 15, 30, ..., 120 cfs. Positive inflow crosses this line backwards.
        let ticks = (0..=8).map(|i| (30.0 + 3.75 * i as f32) / 3600.0).collect();
        let flows = (0..=8).map(|i| 15.0 * i as f32).collect();
        release.kind = BoundaryKind::Flow {
            series: Hydrograph::from_points(ticks, flows),
            energy_slope: 0.001,
        };
        model.reference_locations = vec![reference_output::Locations::synthetic(
            "Release section",
            &[(face, f64::from(outward))],
            &[],
        )];
        for refine in [false, true] {
            model.substep = refine.then_some(dw_substep::Config {
                max_fraction: 0.5,
                full_closure: true,
                ..Default::default()
            });
            let output = if adaptive {
                on_the_courant_clock(&model)
            } else {
                fixed(&model)
            };
            let samples = output[0].reference.as_ref().unwrap();
            let ramp = if refine { -540.0 * 3.75 } else { -120.0 * 30.0 };
            for rows in [samples.line_base(0), samples.line_hydrograph(0)] {
                assert_eq!(rows.len(), 4);
                assert_eq!(rows[2][LineColumn::Flow as usize], -120.0);
                let volume = |i: usize| rows[i][LineColumn::VolumeCumulative as usize];
                assert_eq!(volume(1), 0.0);
                assert_eq!(volume(2), (ramp / 43560.0) as f32);
                assert_eq!(volume(3), ((ramp - 3600.0) / 43560.0) as f32);
            }
        }
    }
}

#[test]
#[cfg(feature = "faer")]
fn substep_valley_crest_and_mass() {
    let run = |dt, refine| fixed(&valley(dt, refine)).remove(0);
    let coarse = run("30SEC", false);
    let fine = run("3.75SEC", false);
    let refined = run("30SEC", true);
    let stats = refined.substep.unwrap();
    let [start, end, inflow, outflow] = refined.external_volume;
    // Compare on the common 30 s output clock, one cell below the release.
    let crest = |a: &AreaOutput| {
        a.water_surface
            .chunks_exact(a.cell_count)
            .map(|z| f64::from(z[12 * 30 + 1]))
            .fold(f64::NEG_INFINITY, f64::max)
    };
    let error = |a: &AreaOutput| (crest(a) - crest(&fine)).abs();
    assert_eq!(
        (stats.coarse_steps, stats.steps, stats.full_fallbacks),
        (8, 7, 0)
    );
    assert!(stats.fraction_mean < 0.3 && stats.fraction_max <= 0.5);
    assert!(error(&coarse) > 0.1 && error(&refined) < 0.01 * error(&coarse));
    assert!(stats.coarse_outer_on_unrefined > 0 && stats.coarse_outer_on_refined > 0);
    assert_eq!(
        stats.coarse_outer_iterations,
        stats.coarse_outer_on_unrefined + stats.coarse_outer_on_refined
    );
    assert_eq!(
        stats.coarse_inner_iterations,
        stats.coarse_inner_on_unrefined + stats.coarse_inner_on_refined
    );
    assert!(stats.fine_substep_solves > 0 && stats.max_local_residual_ft <= 1e-8);
    assert_eq!((inflow, outflow), (7200.0, 0.0));
    let rate = valley("30SEC", false)
        .precipitation
        .unwrap()
        .warmup_rate()
        .unwrap();
    let input = inflow - outflow + 720.0 * 80.0 * 80.0 * rate * 240.0;
    println!(
        "crest (coarse, refined, reference) = {:?}, relative mass error = {}, {stats:?}",
        [crest(&coarse), crest(&refined), crest(&fine)],
        (end - start - input).abs() / input
    );
    assert!((end - start - input).abs() / input < 1e-10);
    assert!(stats.mass_closure_ft3 / input < 1e-10);

    // At the default 5% cap the developing wave eventually exceeds
    // the budget. Keep the coarse solution there, without a global redo.
    for estimator in [
        dw_substep::Estimator::Stage,
        dw_substep::Estimator::Hydraulic,
    ] {
        let mut model = valley("30SEC", false);
        model.substep = Some(dw_substep::Config {
            estimator,
            ..Default::default()
        });
        let limited = fixed(&model).remove(0);
        let stats = limited.substep.unwrap();
        let [start, end, inflow, outflow] = limited.external_volume;
        let input = inflow - outflow + 720.0 * 80.0 * 80.0 * rate * 240.0;
        let relative = (end - start - input).abs() / input;
        println!(
            "{estimator:?} 5% budget, crest {}, relative mass error {relative}, {stats:?}",
            crest(&limited)
        );
        let drops = stats.dropped_clusters_by_reason;
        assert_eq!(
            stats.dropped_clusters,
            drops.budget
                + drops.unsafe_border
                + drops.failed_solve
                + drops.front_at_cut
                + drops.closure
        );
        assert!(drops.budget > 0 && stats.steps > 0);
        assert_eq!(stats.full_fallbacks, 0);
        assert!(stats.fraction_max <= 0.05);
        assert!(error(&limited) < 0.5 * error(&coarse));
        assert!(relative < 1e-12);
    }
}

#[test]
#[cfg(feature = "faer")]
fn substep_unmarked_unconverged_steps_preserve_both_retry_clocks() {
    for adaptive in [false, true] {
        for (solves, halvings) in [(3, REDO_HALVINGS), (1, REDO_HALVINGS), (1, 0)] {
            let mut model = few_solves(
                || {
                    if adaptive {
                        courant(stepped)
                    } else {
                        stepped()
                    }
                },
                solves,
                halvings,
            );
            model.areas[0].step.native_iteration_cap = halvings == 0;
            model.additional.face_flow = true;
            let run = if adaptive {
                on_the_courant_clock
            } else {
                fixed
            };
            let off = run(&model).remove(0);
            assert!(off.redone.steps > 0 || off.iterations.iter().any(|row| row.status < 0));
            model.substep = Some(dw_substep::Config {
                tol_ft: 1e6,
                ..Default::default()
            });
            let mut on = run(&model).remove(0);
            let stats = on.substep.take().unwrap();
            assert_eq!((stats.steps, stats.full_fallbacks), (0, 0));
            assert_eq!(
                stats.coarse_outer_on_unrefined,
                stats.coarse_outer_iterations
            );
            assert_eq!(
                stats.coarse_inner_on_unrefined,
                stats.coarse_inner_iterations
            );
            for ((name, before), (_, after)) in written(&off).into_iter().zip(written(&on)) {
                assert!(
                    before
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(after.iter().map(|v| v.to_bits())),
                    "{name}"
                );
            }
            assert!(
                off.face_flow
                    .iter()
                    .map(|v| v.to_bits())
                    .eq(on.face_flow.iter().map(|v| v.to_bits()))
            );
            assert_eq!(format!("{off:?}"), format!("{on:?}"));
        }
    }
}

#[test]
#[cfg(feature = "faer")]
fn substep_marked_unconverged_piece_without_redos_uses_full_mesh() {
    let mut model = few_solves(stepped, 3, 0);
    model.areas[0].step.native_iteration_cap = true;
    model.initial_elevations[0] = Some(100.5);
    model.boundaries[0][0].faces.truncate(1);
    let BoundaryKind::Flow { series, .. } = &mut model.boundaries[0][0].kind else {
        unreachable!()
    };
    *series = crate::boundary::Hydrograph::from_points(
        vec![0.0, 4.0 / 3600.0, 8.0 / 3600.0],
        vec![0.0, 0.0, 372.0],
    );
    let coarse = fixed(&model).remove(0);
    assert!(
        coarse.iterations.last().unwrap().status < 0,
        "{:?}",
        coarse.iterations
    );
    model.substep = Some(dw_substep::Config::default());
    let area = fixed(&model).remove(0);
    let stats = area.substep.unwrap();
    assert_eq!(
        (stats.coarse_steps, stats.steps, stats.full_fallbacks),
        (2, 1, 1)
    );
    assert!(stats.marked_cell_fraction_max > 0.0);
    assert_eq!(stats.dropped_clusters, 0);
    assert!(area.iterations.last().unwrap().status >= 0);
}

#[test]
fn substep_refuses_structures_and_internal_lines() {
    assert!(crest().check_substep().unwrap_err().contains("connection"));
    let mut model = inflow();
    model.internal_lines = vec![vec![InternalLine {
        name: "Internal".into(),
        series: crate::boundary::Hydrograph::from_points(vec![0.0, 1.0], vec![1.0, 1.0]),
        cells: vec![crate::boundary::InternalCell {
            cell: 0,
            fraction: 1.0,
        }],
    }]];
    assert!(model.check_substep().unwrap_err().contains("internal"));
    model.internal_lines.clear();
    model.bridge_trial = true;
    assert_eq!(
        model.check_substep().unwrap_err(),
        "solver.dw_local_substep excludes 2D bridges"
    );
    model.bridge_trial = false;
    model.infiltration[0] = Some(Arc::new(InfiltrationLoss::fully_pervious_deficit_constant(
        &[[0.1, 0.3, 0.2]; 2],
    )));
    let detail = model.check_substep().unwrap_err();
    assert!(detail.contains("unsupported infiltration method"));
    assert!(!detail.contains("bridge") && !detail.contains("restart"));
}

#[cfg(feature = "faer")]
pub(super) fn adaptive_valley(loss: bool) -> Model {
    let mut model = valley("30SEC", false);
    model.additional.face_flow = true;
    model.native_courant = Some(crate::adaptive::NativeCourantControls {
        minimum: 0.15,
        maximum: 0.8,
        count_to_double: 2,
        max_doublings: 0,
        max_halvings: 3,
    });
    if loss {
        model.infiltration[0] = Some(Arc::new(InfiltrationLoss::mixed_curve_numbers(720)));
    }
    model
}

#[cfg(feature = "faer")]
#[test]
fn substep_wetting_front_checks_whole_mesh_and_patch_balance() {
    assert!(dw_substep::Config::default().full_closure);
    for adaptive in [false, true] {
        for full_closure in [false, true] {
            let mut model = adaptive_valley(false);
            model.initial_elevations[0] = Some(103.9);
            model.precipitation = None;
            model.substep = Some(dw_substep::Config {
                full_closure,
                max_fraction: 0.5,
                ..Default::default()
            });
            let area = if adaptive {
                model
                    .run_native_courant(solver, 30, 30, false)
                    .unwrap()
                    .areas
                    .remove(0)
            } else {
                model.native_courant = None;
                model
                    .run_fixed_step_outputs(solver, 30)
                    .unwrap()
                    .areas
                    .remove(0)
            };
            let stats = area.substep.unwrap();
            assert!(area.redone.steps > 0);
            assert_eq!(stats.full_fallbacks, 0);
            assert!(stats.fine_substep_solves_discarded > 0);
            let drops = stats.dropped_clusters_by_reason;
            assert!(drops.front_at_cut > 0);
            assert_eq!(stats.dropped_clusters, drops.front_at_cut + drops.closure);
            assert_eq!(drops.closure > 0, full_closure);
            if adaptive || !full_closure {
                assert!(stats.steps > 0);
            }
            assert!(stats.mass_closure_ft3.is_finite());
            // A release reaches an initially dry west-boundary cell.
            let z = area
                .water_surface
                .chunks_exact(area.cell_count)
                .map(|row| row[360])
                .collect::<Vec<_>>();
            let bed = model.geometry.areas[0].mesh.cells[360].minimum_elevation;
            assert!(z[0] <= bed && z.iter().any(|&stage| stage > bed));
        }
    }
}

#[cfg(feature = "faer")]
thread_local! {
    static TRACE: std::cell::RefCell<Option<Vec<u64>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(feature = "faer")]
pub(super) fn trace_step(state: &Step) {
    TRACE.with_borrow_mut(|bits| {
        if let Some(bits) = bits {
            bits.extend(
                state
                    .stage
                    .iter()
                    .chain(&state.discharge)
                    .map(|v| v.to_bits()),
            );
        }
    });
}

#[cfg(feature = "faer")]
fn adaptive_bits(model: &Model) -> (CourantOutput, Vec<u64>) {
    TRACE.set(Some(Vec::new()));
    let out = model.run_native_courant(solver, 30, 30, false).unwrap();
    let mut bits = TRACE.take().unwrap();
    assert_eq!(
        bits.len(),
        (out.computation_seconds.len() - 1) * (720 + out.areas[0].face_count)
    );
    bits.extend(
        out.computation_seconds
            .iter()
            .chain(&out.computation_days)
            .map(|v| v.to_bits()),
    );
    bits.extend(out.courant.iter().map(|v| u64::from(v.0.to_bits())));
    let area = &out.areas[0];
    assert!(!area.face_flow.is_empty());
    bits.extend(area.face_flow.iter().map(|v| u64::from(v.to_bits())));
    bits.extend(
        written(area)
            .into_iter()
            .flat_map(|(_, v)| v)
            .map(f64::to_bits),
    );
    (out, bits)
}

#[test]
#[cfg(feature = "faer")]
fn substep_adaptive_no_marks() {
    // Compare the two paths in this build. A different host can give
    // different low bits even with refinement disabled.
    for loss in [false, true] {
        let mut model = adaptive_valley(loss);
        let (off, bits) = adaptive_bits(&model);
        assert_eq!(off.computation_seconds.len(), 12);
        assert_eq!(&off.computation_seconds[..4], &[0.0, 30.0, 60.0, 75.0]);
        assert_eq!(off.computation_seconds[8], 150.0);
        assert_eq!(off.computation_seconds[9].round(), 180.0);
        assert!(off.areas[0].substep.is_none());
        for estimator in [
            dw_substep::Estimator::Stage,
            dw_substep::Estimator::Hydraulic,
        ] {
            model.substep = Some(dw_substep::Config {
                tol_ft: 1e6,
                estimator,
                ..Default::default()
            });
            let (quiet, repeat) = adaptive_bits(&model);
            assert_eq!(off.computation_seconds, quiet.computation_seconds);
            assert_eq!(off.courant, quiet.courant);
            assert_eq!(bits.len(), repeat.len());
            for (index, (baseline, actual)) in bits.iter().zip(&repeat).enumerate() {
                assert_eq!(baseline, actual, "loss={loss}, adaptive trace word {index}");
            }
            let stats = quiet.areas[0].substep.unwrap();
            assert_eq!(
                (stats.steps, stats.widened_steps, stats.full_fallbacks),
                (0, 0, 0)
            );
            assert_eq!(
                (
                    stats.substep_seconds,
                    stats.marked_cell_fraction_mean,
                    stats.marked_cell_fraction_max
                ),
                (0.0, 0.0, 0.0)
            );
        }
    }
}

#[test]
#[cfg(feature = "faer")]
fn substep_adaptive_whole_balance_with_curve_numbers_and_calibration() {
    // Original whole-mesh decisions on the same valley. Contrast a budget
    // admitting the release with one that drops most of its moving front.
    for (max_fraction, decisions) in [(0.5, (9, 0)), (0.05, (1, 8))] {
        let mut model = adaptive_valley(true);
        model.substep = Some(dw_substep::Config {
            max_fraction,
            ..Default::default()
        });
        let (reference, bits) = adaptive_bits(&model);
        super::regions::add_valley_region(&mut model);
        model.substep.as_mut().unwrap().full_closure = true;
        let (out, observed) = adaptive_bits(&model);
        assert!(out.calibration_regions.is_some());
        for run in [&reference, &out] {
            let stats = run.areas[0].substep.unwrap();
            assert_eq!((stats.steps, stats.dropped_clusters), decisions);
            assert_eq!(run.computation_seconds.len(), 11);
        }
        // Region accounting must leave each accepted stage, discharge,
        // timestamp and saved result unchanged, including transverse flows.
        let mesh = &model.geometry.areas[0].mesh;
        let stride = mesh.physical_cell_count + mesh.faces.len();
        assert!(observed[..10 * stride].chunks_exact(stride).any(|step| {
            step[mesh.physical_cell_count..]
                .iter()
                .zip(&mesh.faces)
                .any(|(&q, face)| face.unit_normal[1] != 0.0 && f64::from_bits(q) != 0.0)
        }));
        assert!(bits == observed);
    }
}

#[test]
#[cfg(feature = "faer")]
fn substep_adaptive_refines_on_the_accepted_clock() {
    for loss in [false, true] {
        let mut model = adaptive_valley(loss);
        let coarse = model.run_native_courant(solver, 30, 30, false).unwrap();
        model.substep = Some(dw_substep::Config {
            max_fraction: 0.5,
            full_closure: true,
            ..Default::default()
        });
        let out = model.run_native_courant(solver, 30, 30, false).unwrap();
        let area = &out.areas[0];
        let stats = area.substep.unwrap();
        let balance = &area.volume_accounting;
        println!(
            "loss={loss}, {stats:?}, {:?}, {balance:?}",
            out.computation_seconds
        );
        // The release first triggers refinement at 60 s. The ladder
        // must use its coarse Courant number and halve to 15 s.
        assert_eq!(out.courant[..3], coarse.courant[..3]);
        assert_eq!(&out.computation_seconds[..4], &[0.0, 30.0, 60.0, 75.0]);
        assert_ne!(area.water_surface, coarse.areas[0].water_surface);
        assert!(stats.steps > stats.full_fallbacks);
        assert!(stats.widened_steps <= stats.steps);
        assert!(stats.substep_seconds > 0.0 && stats.substep_seconds.is_finite());
        let phases = [
            stats.substep_forcing_seconds,
            stats.substep_assembly_seconds,
            stats.substep_solve_seconds,
            stats.substep_closure_copy_seconds,
        ];
        assert!(phases.iter().all(|&v| v > 0.0));
        assert!(phases.iter().sum::<f64>() <= stats.substep_seconds);
        assert!(
            stats.marked_cell_fraction_mean > 0.0
                && stats.marked_cell_fraction_mean <= stats.marked_cell_fraction_max
        );
        assert!(stats.marked_cell_fraction_max <= stats.fraction_max);
        assert!(balance.error_percent.abs() < 1e-8);
        assert!(stats.mass_closure_ft3 < 1e-10 * f64::from(balance.flux_in) * 43560.0);
        if loss {
            assert!(area.cumulative_infiltration_inches.iter().any(|&v| v > 0.0));
            assert!(area.cumulative_excess_inches.iter().any(|&v| v > 0.0));
        }
    }
}
