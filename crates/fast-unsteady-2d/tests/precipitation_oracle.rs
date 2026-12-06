//! Check materialized BaldEagle precipitation against native cumulative output.

use fast_unsteady_2d::{
    adaptive::{NativeCourantControls, NativeStepController},
    geometry::Geometry,
    infiltration::CurveNumberLoss,
    precipitation::GriddedRain,
};
use fast_unsteady_bundle::hdf::H5;
use fast_unsteady_results::time::parse_datetime;
use std::path::Path;

#[test]
fn gridded_period_depth_matches_native() {
    let (Some(bundle), Some(native)) = (
        std::env::var_os("FAST_UNSTEADY_RAIN_BUNDLE"),
        std::env::var_os("FAST_UNSTEADY_RAIN_NATIVE"),
    ) else {
        eprintln!("skipping gridded rain oracle: set both FAST_UNSTEADY_RAIN_* paths");
        return;
    };
    let bundle = H5::open(Path::new(&bundle)).unwrap();
    let controls = NativeCourantControls::read(&bundle).unwrap().unwrap();
    assert_eq!(controls.minimum, f64::from(0.45_f32));
    assert_eq!(controls.maximum, 1.0);
    assert_eq!(controls.count_to_double, 4);
    assert_eq!(controls.max_halvings, 0);
    assert_eq!(controls.max_doublings, 1);
    let geometry = Geometry::read(&bundle).unwrap();
    let origin = parse_datetime("09Sep2018 00:00:00").unwrap();
    let rain = GriddedRain::read(&bundle, &geometry, origin)
        .unwrap()
        .unwrap();
    let native = H5::open(Path::new(&native)).unwrap();
    let base = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series";
    let (_, times) = native.f64_array(&format!("{base}/Time")).unwrap();
    assert_eq!(times.len(), 13);
    assert!((times[12] * 86_400.0 - 7_200.0).abs() < 1e-8);

    for (index, area) in geometry.areas.iter().enumerate() {
        let path = format!(
            "{base}/2D Flow Areas/{}/Cell Cumulative Precipitation Depth",
            area.name
        );
        let (shape, native_depth) = native.f32_array(&path).unwrap();
        let width = area.mesh.cells.len();
        let count = area.mesh.physical_cell_count;
        assert_eq!(shape, [times.len() as u64, width as u64]);
        let mut depth = vec![0.0; count];
        let mut rate = vec![0.0; count];
        let mut state = rain.state(index);
        let mut hours = 0.0_f64;
        let mut maximum_error_inches = 0.0_f64;
        for (&time, row) in times.iter().zip(native_depth.chunks_exact(width)).skip(1) {
            let end = (time * 86_400.0).round();
            while hours * 3600.0 < end - 1e-6 {
                let next = hours + 60.0 / 3600.0;
                rain.step_rates(index, &mut state, hours, next, 60.0, &mut rate)
                    .unwrap();
                for (total, &r) in depth.iter_mut().zip(&rate) {
                    *total += r * ((next - hours) * 3600.0);
                }
                hours = next;
            }
            for (&depth_ft, &inches) in depth.iter().zip(row) {
                maximum_error_inches =
                    maximum_error_inches.max((depth_ft * 12.0 - f64::from(inches)).abs());
            }
        }
        assert!(depth.iter().any(|&value| value > 0.0));
        eprintln!("{} cells, max difference {maximum_error_inches} in", count);
        assert!(maximum_error_inches <= 2e-8);
    }
}

#[test]
fn bald_eagle_p06_courant_clock_and_infiltration() {
    let (Some(bundle), Some(native)) = (
        std::env::var_os("FAST_UNSTEADY_RAIN_BUNDLE"),
        std::env::var_os("FAST_UNSTEADY_RAIN_NATIVE"),
    ) else {
        eprintln!("skipping p06 oracle: set both FAST_UNSTEADY_RAIN_* paths");
        return;
    };
    let bundle = H5::open(Path::new(&bundle)).unwrap();
    let native = H5::open(Path::new(&native)).unwrap();
    let geometry = Geometry::read(&bundle).unwrap();
    let origin = parse_datetime("09Sep2018 00:00:00").unwrap();
    let rain = GriddedRain::read(&bundle, &geometry, origin)
        .unwrap()
        .unwrap();
    let controls = NativeCourantControls::read(&bundle).unwrap().unwrap();
    let blocks = "Results/Unsteady/Output/Output Blocks";
    let base = format!("{blocks}/Base Output/Unsteady Time Series");
    let (_, base_days) = native.f64_array(&format!("{base}/Time")).unwrap();
    let (_, native_days) = native
        .f64_array(&format!("{blocks}/Computation Block/Global/Time"))
        .unwrap();
    let to_seconds = |days: f64| (days * 86400.0).round() as i64;
    let steps = native_days.into_iter().map(to_seconds).collect::<Vec<_>>();
    assert_eq!(steps.len(), 183);
    let (area_index, area) = geometry
        .areas
        .iter()
        .enumerate()
        .find(|(_, area)| area.name == "BaldEagleCr")
        .unwrap();
    let series = format!("{base}/2D Flow Areas/{}", area.name);
    let (shape, courant) = native.f32_array(&format!("{series}/Face Courant")).unwrap();
    let mapping = to_seconds(base_days[1]) - to_seconds(base_days[0]);
    let mut controller = NativeStepController::new(controls, 20, mapping).unwrap();
    let mut last_courant = 0.0;
    let mut base_row = 0;
    let mut ticks = 0;
    for &expected in &steps[1..] {
        ticks += controller.next_ticks();
        let elapsed = (ticks as f64 * controller.tick_seconds()).round() as i64;
        assert_eq!(elapsed, expected);
        if base_days
            .get(base_row + 1)
            .is_some_and(|&t| elapsed == to_seconds(t))
        {
            base_row += 1;
            let width = shape[1] as usize;
            last_courant = f64::from(
                courant[base_row * width..][..width]
                    .iter()
                    .copied()
                    .fold(0.0, f32::max),
            );
        }
        // The first saved Courant field is zero. Subsequent base fields are held until the
        // next output. The saved native computation clock supplies the independent step oracle.
        controller.accept(ticks, last_courant);
    }
    assert_eq!(steps[4], 80);
    assert_eq!(steps[5], 120);

    let count = area.mesh.physical_cell_count;
    let loss = CurveNumberLoss::read(&bundle, &area.name, count)
        .unwrap()
        .unwrap();
    let mut state = loss.state();
    let (shape, reference) = native
        .f32_array(&format!("{series}/Cell Cumulative Infiltration Depth"))
        .unwrap();
    assert_eq!(
        shape,
        [base_days.len() as u64, area.mesh.cells.len() as u64]
    );
    let mut depth = vec![0.0; count];
    let mut rain_state = rain.state(area_index);
    let mut next_row = 1;
    let mut max_error_in = 0.0_f64;
    let mut maximum_net_depth = 0.0_f64;
    for window in steps.windows(2) {
        let [start, end] = [window[0] as f64, window[1] as f64];
        rain.step_rates(
            area_index,
            &mut rain_state,
            start / 3600.0,
            end / 3600.0,
            end - start,
            &mut depth,
        )
        .unwrap();
        state.route_trial(end - start, &mut depth).unwrap();
        state.accept_trial();
        maximum_net_depth = depth.iter().copied().fold(maximum_net_depth, f64::max);
        if base_days
            .get(next_row)
            .is_some_and(|&t| end == to_seconds(t) as f64)
        {
            let expected = &reference[next_row * area.mesh.cells.len()..][..count];
            for (ft, &inches) in state.cumulative_depth_ft().zip(expected) {
                max_error_in = max_error_in.max((12.0 * ft - f64::from(inches)).abs());
            }
            next_row += 1;
        }
    }
    assert_eq!(next_row, base_days.len());
    assert!(maximum_net_depth > 0.0);
    eprintln!(
        "p06: {} accepted steps, {count} cells, maximum loss depth difference {max_error_in} in",
        steps.len() - 1
    );
    assert!(max_error_in <= 2e-8);
}
