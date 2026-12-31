//! Streamed base output against the in-memory path, on synthetic 2D outputs.
//!
//! Each case records the same rows into an [`AreaOutput`] twice: once with no stage (every
//! value held, the file written at the end) and once inside a staged solve, where
//! [`AreaOutput::stream_row`] hands each wide row to the stage and drops it. The two files must
//! hold the same objects, attributes and values, and the same stored chunk bytes. The streamed
//! output must hold no more than one row of any streamed series at any time.

use super::{AreaOutput, BaseSeries};
use crate::forcing::tests::two_cell_area;
use fast_unsteady_h5::File;
use fast_unsteady_h5::image::{read_image, read_image_passthrough};
use fast_unsteady_h5::stage::{STREAM_MIN_WIDTH, Stage};
use fast_unsteady_results::ResultsTree;
use fast_unsteady_results::twod::{
    AreaComputation, AreaSeries, add_cumulative_losses, add_cumulative_precipitation,
    add_face_flow, prototype_series,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const AREA: &str = "Synthetic";

/// A fresh path for this process and call: the tests run in parallel.
fn scratch(name: &str) -> PathBuf {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("fu-2d-stream-{}-{n}-{name}", std::process::id()));
    let _ = std::fs::remove_file(&path);
    path
}

/// The shape of a synthetic run.
#[derive(Clone, Copy, Debug)]
struct Case {
    rows: usize,
    cells: usize,
    faces: usize,
    face_flow: bool,
    rain: bool,
    losses: bool,
}

/// A value of `series` at row `r`, column `k`, with signed zeros, NaN, infinities and fully dry
/// rows (every 4th row reports the bed and zero velocity and flow).
fn value(series: u32, r: usize, k: usize) -> f32 {
    let dry = r % 4 == 3;
    match (series, k % 997) {
        (_, 13) if r == 1 => f32::NAN,
        (_, 29) if r == 2 => f32::from_bits(0x7fc0_1234),
        (1, 31) => f32::INFINITY,
        (2, 37) if !dry => f32::NEG_INFINITY,
        (1, _) if dry => -0.0,
        (2, _) if dry => 0.0,
        (0, _) if dry => 90.0 + (k % 7) as f32,
        _ => {
            let x = (k as f32).mul_add(0.001, r as f32 * 0.37 + series as f32);
            if k.is_multiple_of(5) { -x } else { x }
        }
    }
}

/// What the value fields of an output held after each recorded row, at most.
#[derive(Debug, Default, PartialEq)]
struct Held {
    /// Values left in streamed series (none: the row goes to the stage).
    streamed_len: usize,
    /// The allocation of a streamed series' field (about one row).
    streamed_capacity: usize,
    /// Values of any series kept in memory.
    other_len: usize,
}

/// Record `case.rows` base rows as the drivers do: append one row to each recorded series, push
/// the row's computation, then stream it.
fn record(output: &mut AreaOutput, case: Case) -> Result<Held, String> {
    let mut held = Held::default();
    for r in 0..case.rows {
        output
            .water_surface
            .extend((0..case.cells).map(|k| value(0, r, k)));
        output
            .face_velocity
            .extend((0..case.faces).map(|k| value(1, r, k)));
        if case.face_flow {
            output
                .face_flow
                .extend((0..case.faces).map(|k| value(2, r, k)));
        }
        if case.rain {
            output
                .cumulative_precipitation_inches
                .extend((0..case.cells).map(|k| value(3, r, k).abs()));
        }
        if case.losses {
            output
                .cumulative_infiltration_inches
                .extend((0..case.cells).map(|k| value(4, r, k).abs()));
            output
                .cumulative_excess_inches
                .extend((0..case.cells).map(|k| value(5, r, k).abs()));
        }
        output.computations.push(AreaComputation {
            step_seconds: 60.0,
            volume_acre_feet: r as f32,
            maximum_velocity: (1.0, 0),
            maximum_stage: (100.0, 0),
            minimum_stage: (90.0, 0),
            courant: None,
        });
        output.stream_row(AREA)?;
        for series in BaseSeries::ALL {
            let values = output.values(series);
            if output.streamed[series as usize].is_some() {
                held.streamed_len = held.streamed_len.max(values.len());
                held.streamed_capacity = held.streamed_capacity.max(values.capacity());
            } else {
                held.other_len = held.other_len.max(values.len());
            }
        }
    }
    Ok(held)
}

fn new_output(case: Case) -> AreaOutput {
    let area = two_cell_area();
    let mut output = AreaOutput::new(&area.mesh, &[], case.rows, true);
    output.cell_count = case.cells;
    output.face_count = case.faces;
    output
}

/// The base-output tree of a recorded output, as the fixed-step tree builder assembles it.
fn tree(output: &AreaOutput, case: Case) -> ResultsTree {
    let times: Vec<i64> = (0..case.rows as i64).map(|r| 1_000_000 + 60 * r).collect();
    let steps = vec![60.0f32; case.rows];
    let areas = [AreaSeries {
        name: AREA,
        cell_count: case.cells,
        face_count: case.faces,
        water_surface: output.series(BaseSeries::WaterSurface),
        face_velocity: output.series(BaseSeries::FaceVelocity),
    }];
    let mut tree = prototype_series(&times, &steps, &areas).unwrap();
    let precipitation = output.series(BaseSeries::CumulativePrecipitation);
    if !precipitation.is_empty() {
        add_cumulative_precipitation(&mut tree, AREA, case.rows, case.cells, precipitation)
            .unwrap();
    }
    let flow = output.series(BaseSeries::FaceFlow);
    if !flow.is_empty() {
        add_face_flow(&mut tree, AREA, case.rows, case.faces, flow).unwrap();
    }
    add_cumulative_losses(
        &mut tree,
        AREA,
        case.rows,
        case.cells,
        output.series(BaseSeries::CumulativeInfiltration),
        output.series(BaseSeries::CumulativeExcess),
    )
    .unwrap();
    tree
}

/// The plan objects carried into every results file: a chunked plan series (copied as stored
/// chunks during the solve) and a small contiguous one.
fn template() -> Arc<File> {
    use fast_unsteady_h5::build::{attr_str, f32_dataset, i32_dataset};
    let source = scratch("plan.hdf");
    let mut plan = File::default();
    plan.attrs.push(attr_str("File Type", "HEC-RAS Results"));
    let values: Vec<f32> = (0..120_000).map(|k| k as f32 * 0.25).collect();
    plan.datasets.push(f32_dataset(
        "Geometry/2D Flow Areas/Synthetic/Cells Center Coordinate",
        &[60_000, 2],
        &values,
        Vec::new(),
    ));
    plan.datasets
        .push(i32_dataset("Plan Data/Count", &[2], &[1, 2], Vec::new()));
    fast_unsteady_h5::write_new(&plan, &source).unwrap();
    let image = read_image_passthrough(&source, &[]).unwrap();
    std::fs::remove_file(source).unwrap();
    Arc::new(image)
}

/// The in-memory path: every value held, one write at the end.
fn buffered(case: Case, out: &Path) -> Held {
    let mut output = new_output(case);
    let held = record(&mut output, case).unwrap();
    let results = tree(&output, case);
    assert!(results.streamed.is_empty());
    let mut image = template().as_ref().clone();
    results.apply(&mut image);
    fast_unsteady_h5::write_new(&image, out).unwrap();
    held
}

/// The staged path: wide rows streamed while recording, the rest written at the end.
fn streamed(case: Case, out: &Path) -> (Held, usize) {
    let template = template();
    let stage = Stage::start(template.clone(), out).unwrap();
    let mut output = new_output(case);
    let held = stage.during(|| record(&mut output, case)).unwrap();
    let mut results = tree(&output, case);
    let streamed = std::mem::take(&mut results.streamed);
    let mut image = template.as_ref().clone();
    results.apply(&mut image);
    assert!(!out.exists(), "published before finish");
    let metrics = stage.finish(&image, &streamed).unwrap();
    assert_eq!(metrics.rows, streamed.iter().map(|s| s.rows).sum::<usize>());
    (held, streamed.len())
}

/// Every object of two files: names, types, shapes, storage, attributes and values, then the
/// stored (compressed) chunk bytes, all bitwise.
fn assert_same_file(a: &Path, b: &Path) {
    let (left, right) = (read_image(a).unwrap(), read_image(b).unwrap());
    assert_eq!(format!("{:?}", left.attrs), format!("{:?}", right.attrs));
    assert_eq!(
        format!("{:?}", left.group_attrs),
        format!("{:?}", right.group_attrs)
    );
    assert_eq!(left.datasets.len(), right.datasets.len());
    for (x, y) in left.datasets.iter().zip(&right.datasets) {
        assert_eq!(x.name, y.name);
        assert_eq!(x.dtype, y.dtype, "{}", x.name);
        assert_eq!(x.shape, y.shape, "{}", x.name);
        assert_eq!(x.max_shape, y.max_shape, "{}", x.name);
        assert_eq!(
            format!("{:?}", x.storage),
            format!("{:?}", y.storage),
            "{}",
            x.name
        );
        assert_eq!(
            format!("{:?}", x.attrs),
            format!("{:?}", y.attrs),
            "{}",
            x.name
        );
        assert!(x.data == y.data, "{}: values differ", x.name);
    }
    let (left, right) = (
        read_image_passthrough(a, &[]).unwrap(),
        read_image_passthrough(b, &[]).unwrap(),
    );
    for (x, y) in left.datasets.iter().zip(&right.datasets) {
        assert_eq!(
            x.raw_chunks, y.raw_chunks,
            "{}: stored chunks differ",
            x.name
        );
    }
}

fn check(case: Case, expect_streamed: usize) {
    let tag = format!(
        "{}-{}-{}-{}{}{}",
        case.rows, case.cells, case.faces, case.face_flow, case.rain, case.losses
    );
    let (memory, staged) = (
        scratch(&format!("{tag}-memory.hdf")),
        scratch(&format!("{tag}-staged.hdf")),
    );
    let in_memory = buffered(case, &memory);
    let (staged_held, count) = streamed(case, &staged);
    assert_eq!(count, expect_streamed, "{case:?}: streamed series");
    assert_same_file(&memory, &staged);
    // The in-memory path holds every row; the staged path no row of a streamed series between
    // rows, in a field of about one row, and every row only of a narrow series.
    assert_eq!(
        in_memory,
        Held {
            other_len: case.rows * case.cells.max(case.faces),
            ..Held::default()
        }
    );
    let narrow = [case.cells, case.faces]
        .into_iter()
        .filter(|&w| w < STREAM_MIN_WIDTH)
        .max()
        .map_or(0, |w| w * case.rows);
    assert_eq!(staged_held.streamed_len, 0, "{case:?}");
    assert!(
        staged_held.streamed_capacity <= 2 * case.cells.max(case.faces),
        "{case:?}: {staged_held:?}"
    );
    assert_eq!(staged_held.other_len, narrow, "{case:?}");
    std::fs::remove_file(memory).unwrap();
    std::fs::remove_file(staged).unwrap();
}

#[test]
fn streamed_output_matches_the_in_memory_file_for_any_row_count() {
    for rows in [1, 2, 3, 7] {
        let case = Case {
            rows,
            cells: STREAM_MIN_WIDTH,
            faces: STREAM_MIN_WIDTH + 3,
            face_flow: true,
            rain: true,
            losses: true,
        };
        // Water Surface, Face Velocity, Face Flow, precipitation, infiltration, excess.
        check(case, 6);
    }
}

#[test]
fn narrow_series_stay_in_memory_beside_streamed_ones() {
    // The cells are one short of a one-row chunk: their series are written at the end, the face
    // series are streamed.
    let case = Case {
        rows: 5,
        cells: STREAM_MIN_WIDTH - 1,
        faces: STREAM_MIN_WIDTH,
        face_flow: true,
        rain: true,
        losses: false,
    };
    check(case, 2);
    let without_flow = Case {
        face_flow: false,
        ..case
    };
    check(without_flow, 1);
}

#[test]
fn an_output_outside_a_staged_solve_keeps_every_value() {
    let case = Case {
        rows: 3,
        cells: STREAM_MIN_WIDTH,
        faces: STREAM_MIN_WIDTH,
        face_flow: true,
        rain: false,
        losses: false,
    };
    let mut output = new_output(case);
    record(&mut output, case).unwrap();
    assert!(output.sink.is_none());
    assert!(output.streamed.iter().all(Option::is_none));
    assert_eq!(output.face_flow.len(), 3 * STREAM_MIN_WIDTH);
}

/// A solve that fails after streaming rows publishes nothing, and leaves no staging file.
#[test]
fn a_failed_staged_solve_publishes_nothing() {
    let case = Case {
        rows: 4,
        cells: STREAM_MIN_WIDTH,
        faces: STREAM_MIN_WIDTH,
        face_flow: true,
        rain: false,
        losses: false,
    };
    let out = scratch("failed.hdf");
    let partial = |out: &Path| {
        let name = out.file_name().unwrap().to_string_lossy().into_owned();
        std::fs::read_dir(out.parent().unwrap())
            .unwrap()
            .filter_map(Result::ok)
            .any(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with(&format!(".{name}.partial"))
            })
    };
    {
        let stage = Stage::start(template(), &out).unwrap();
        let mut output = new_output(case);
        stage.during(|| record(&mut output, case)).unwrap();
        assert!(partial(&out));
        // The solve returns an error here: the stage is dropped without finishing.
    }
    assert!(!out.exists() && !partial(&out));

    // A finished solve whose tree claims more rows than were streamed is refused.
    let template = template();
    let stage = Stage::start(template.clone(), &out).unwrap();
    let mut output = new_output(case);
    stage.during(|| record(&mut output, case)).unwrap();
    let mut results = tree(&output, case);
    let mut streamed = std::mem::take(&mut results.streamed);
    streamed[0].rows += 1;
    let mut image = template.as_ref().clone();
    results.apply(&mut image);
    let err = stage.finish(&image, &streamed).unwrap_err().to_string();
    assert!(err.contains("streamed series"), "{err}");
    assert!(!out.exists() && !partial(&out));

    // A tree whose streamed list was dropped cannot be written short either.
    let stage = Stage::start(template.clone(), &out).unwrap();
    let mut output = new_output(case);
    stage.during(|| record(&mut output, case)).unwrap();
    let results = tree(&output, case);
    let mut image = template.as_ref().clone();
    results.apply(&mut image);
    let err = stage.finish(&image, &[]).unwrap_err().to_string();
    assert!(err.contains("no values to write"), "{err}");
    assert!(!out.exists() && !partial(&out));
    let err = fast_unsteady_h5::write_new(&image, &out)
        .unwrap_err()
        .to_string();
    assert!(err.contains("no values to write"), "{err}");
    assert!(!out.exists() && !partial(&out));
}

/// Rows of a series from an earlier output (an abandoned attempt) never stand in for the
/// series of the output the results name, and a series that changes width is refused.
#[test]
fn only_the_named_output_s_rows_are_placed() {
    let case = Case {
        rows: 3,
        cells: STREAM_MIN_WIDTH,
        faces: STREAM_MIN_WIDTH,
        face_flow: false,
        rain: false,
        losses: false,
    };
    let template = template();
    let out = scratch("attempts.hdf");
    let stage = Stage::start(template.clone(), &out).unwrap();
    let (first, second) = stage.during(|| {
        let mut first = new_output(case);
        record(&mut first, case).unwrap();
        let mut second = new_output(Case { rows: 2, ..case });
        record(&mut second, Case { rows: 2, ..case }).unwrap();
        (first, second)
    });
    assert_ne!(
        first.sink.as_ref().unwrap().generation(),
        second.sink.as_ref().unwrap().generation()
    );
    let mut results = tree(&second, Case { rows: 2, ..case });
    let streamed = std::mem::take(&mut results.streamed);
    let mut image = template.as_ref().clone();
    results.apply(&mut image);
    stage.finish(&image, &streamed).unwrap();
    let decoded = read_image(&out).unwrap();
    let ws = decoded
        .datasets
        .iter()
        .find(|d| d.name.ends_with("/Water Surface"))
        .unwrap();
    assert_eq!(ws.shape.as_deref(), Some(&[2, STREAM_MIN_WIDTH as u64][..]));
    let expected: Vec<u8> = (0..2)
        .flat_map(|r| (0..case.cells).map(move |k| value(0, r, k)))
        .flat_map(f32::to_le_bytes)
        .collect();
    assert!(ws.data == expected);
    std::fs::remove_file(&out).unwrap();

    // A streamed series whose row changes width stops the solve.
    let stage = Stage::start(template, &out).unwrap();
    let err = stage.during(|| {
        let mut output = new_output(case);
        record(&mut output, Case { rows: 1, ..case }).unwrap();
        output
            .water_surface
            .extend((0..case.cells + 1).map(|k| value(0, 1, k)));
        output
            .face_velocity
            .extend((0..case.faces).map(|k| value(1, 1, k)));
        output.computations.push(output.computations[0]);
        output.stream_row(AREA).unwrap_err()
    });
    assert!(err.contains("Water Surface"), "{err}");
}

/// A 7-day, 1-minute plan of 50 000 cells and 100 000 faces: with every row reserved upfront
/// its two base series would take 5.6 GiB before row 0 is recorded.
fn wide_mesh(cells: usize, faces: usize) -> crate::mesh::Mesh {
    let mut mesh = two_cell_area().mesh.as_ref().clone();
    mesh.cells.resize(cells, mesh.cells[0].clone());
    mesh.faces.resize(faces, mesh.faces[0].clone());
    mesh
}

/// Inside a staged solve, an output reserves one row, not every row, of a series wide enough to
/// be streamed: the reservation for the run would be committed before `stream_row` can release
/// it. Outside a stage, or for a narrow series, every row is still reserved.
#[test]
fn a_staged_output_reserves_one_row_of_a_streamed_series() {
    let (rows, cells, faces) = (10_081, 50_000, 100_000);
    let mesh = wide_mesh(cells, faces);
    let out = scratch("reserve.hdf");
    let stage = Stage::start(template(), &out).unwrap();
    let output = stage.during(|| AreaOutput::new(&mesh, &[], rows, true));
    for series in BaseSeries::ALL {
        let width = if series.per_cell() { cells } else { faces };
        assert!(
            output.values(series).capacity() <= width,
            "{series:?}: {} values reserved for rows of {width}",
            output.values(series).capacity()
        );
    }
    assert_eq!(output.water_surface.capacity(), cells);
    assert_eq!(output.face_velocity.capacity(), faces);
    assert!(output.computations.capacity() >= rows);
    drop(output);
    drop(stage);
    assert!(!out.exists());

    // No stage: the in-memory path keeps its reservation for the run.
    let small = wide_mesh(4, 6);
    let output = AreaOutput::new(&small, &[], rows, true);
    assert!(output.water_surface.capacity() >= rows * 4);
    assert!(output.face_velocity.capacity() >= rows * 6);
    // A staged output whose series are too narrow to stream reserves every row, as before.
    let narrow = wide_mesh(STREAM_MIN_WIDTH - 1, 6);
    let out = scratch("reserve-narrow.hdf");
    let stage = Stage::start(template(), &out).unwrap();
    let output = stage.during(|| AreaOutput::new(&narrow, &[], 3, true));
    assert!(output.water_surface.capacity() >= 3 * (STREAM_MIN_WIDTH - 1));
    assert!(output.face_velocity.capacity() >= 3 * 6);
    drop(stage);
    assert!(!out.exists());
}

#[test]
fn slim_selection_precedes_allocation_and_follows_the_sink_to_a_worker() {
    use fast_unsteady_h5::stage::{SlimStage, StageOptions};
    let out = scratch("slim-select.hdf");
    let stage = Stage::start_slim(
        template(),
        &out,
        StageOptions::default(),
        SlimStage {
            policy: Default::default(),
            beds: None,
        },
    )
    .unwrap();
    let mesh = wide_mesh(37, 73);
    let mut output = stage.during(|| AreaOutput::new(&mesh, &[], 20_161, false));
    assert_eq!(output.water_surface.capacity(), 37);
    let selected = std::thread::spawn(move || {
        let selected = output.select_outputs(crate::additional_outputs::AdditionalOutputs {
            face_flow: true,
            cell_velocity: true,
            face_eddy_viscosity: true,
            face_water_surface: true,
            summary_face_shear: true,
            cell_water_surface_error: true,
            face_courant: true,
        });
        for series in BaseSeries::ALL {
            if series != BaseSeries::WaterSurface {
                assert_eq!(output.values(series).capacity(), 0, "{series:?}");
            }
        }
        assert!(output.dropped[BaseSeries::FaceVelocity as usize]);
        assert!(output.dropped[BaseSeries::CellVelocityX as usize]);
        selected
    })
    .join()
    .unwrap();
    assert!(selected.face_flow);
    assert!(
        !selected.cell_velocity && !selected.face_water_surface && !selected.summary_face_shear
    );
    assert!(!selected.cell_water_surface_error && !selected.face_courant);
    drop(stage);
    assert!(!out.exists());
}
