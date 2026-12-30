//! Report (not a gate): the dormant additional-output writers of the fixed-step DW run against the BE-p18v native.
//! Set `FAST_UNSTEADY_ADDL_BUNDLE` (the plan HDF the engine reads; the native result of the same plan works because it
//! carries the plan data) and `FAST_UNSTEADY_ADDL_NATIVE`. `FAST_UNSTEADY_ADDL_HOURS` trims the window.
//!
//! The test prints, and asserts nothing about, the comparison, so a Face Velocity that is not bitwise (Linux uses the
//! Rust pow, not HEC-RAS's Intel libm) still lets the other datasets be read. Faces are classed as `interior`,
//! `bc-flow`, `bc-stage`, `bc-normal-depth` (faces of boundary lines), `perimeter-flowing` (perimeter faces outside every
//! boundary line whose native Face Flow is nonzero in some row: the connection faces) and `perimeter-closed` (the rest).

#![cfg(feature = "faer")]

use fast_unsteady_2d::{
    additional_outputs::AdditionalOutputs, boundary::BoundaryKind, dw, model::Model,
};
use fast_unsteady_bundle::{Bundle, hdf::H5};
use fast_unsteady_results::twod::DssIntervals;
use std::collections::BTreeMap;
use std::path::Path;

const BASE: &str = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series";

#[derive(Default, Clone)]
struct Stat {
    faces: usize,
    values: usize,
    mismatch_values: usize,
    mismatch_faces: usize,
    zero_sign_only: usize,
    max_abs: f64,
    max_abs_native: f64,
    limit_violations: usize,
    first: Vec<(usize, usize, f32, f32)>,
    zero_first: Vec<(usize, usize, f32, f32)>,
    zero_rows: BTreeMap<usize, usize>,
}

fn classify(
    model: &Model,
    area_index: usize,
    face_count: usize,
    native_flow: &[f32],
    rows: usize,
) -> Vec<&'static str> {
    let mut class = vec!["interior"; face_count];
    for line in &model.boundaries[area_index] {
        let label = match line.kind {
            BoundaryKind::Flow { .. } => "bc-flow",
            BoundaryKind::Stage { .. } => "bc-stage",
            BoundaryKind::NormalDepth { .. } => "bc-normal-depth",
        };
        for face in &line.faces {
            class[face.index] = label;
        }
    }
    let mesh = &model.geometry.areas[area_index].mesh;
    for face in 0..face_count {
        if class[face] == "interior" && mesh.boundary_cell(face).is_some() {
            let flows = (0..rows).any(|r| native_flow[r * face_count + face] != 0.0);
            class[face] = if flows {
                "perimeter-flowing"
            } else {
                "perimeter-closed"
            };
        }
    }
    class
}

fn compare(
    class: &[&'static str],
    engine: &[f32],
    native: &[f32],
    face_count: usize,
    rows: usize,
    limit: impl Fn(f32) -> f64,
) -> BTreeMap<&'static str, Stat> {
    let mut stats: BTreeMap<&'static str, Stat> = BTreeMap::new();
    let peak = native
        .iter()
        .map(|v| f64::from(v.abs()))
        .fold(0.0, f64::max);
    let mut per_face_bad = vec![false; face_count];
    for r in 0..rows {
        for f in 0..face_count {
            let i = r * face_count + f;
            let (a, b) = (engine[i], native[i]);
            let s = stats.entry(class[f]).or_default();
            s.values += 1;
            if a.to_bits() != b.to_bits() {
                if a == 0.0 && b == 0.0 {
                    s.zero_sign_only += 1;
                    *s.zero_rows.entry(r).or_default() += 1;
                    if s.zero_first.len() < 8 {
                        s.zero_first.push((f, r, a, b));
                    }
                } else {
                    s.mismatch_values += 1;
                    per_face_bad[f] = true;
                    if s.first.len() < 6 {
                        s.first.push((f, r, a, b));
                    }
                }
            }
            let d = f64::from((a - b).abs());
            if d.is_finite() && d > s.max_abs {
                s.max_abs = d;
            }
            if d > limit(b) {
                s.limit_violations += 1;
            }
        }
    }
    for f in 0..face_count {
        let s = stats.entry(class[f]).or_default();
        s.faces += 1;
        if per_face_bad[f] {
            s.mismatch_faces += 1;
        }
    }
    for s in stats.values_mut() {
        s.max_abs_native = peak;
    }
    stats
}

fn print_stats(label: &str, area: &str, stats: &BTreeMap<&'static str, Stat>) {
    for (class, s) in stats {
        eprintln!(
            "REPORT {area} | {label} | {class}: faces {} values {} | bitwise-different values {} on {} faces | \
             sign-of-zero only {} | max abs diff {:.6e} (peak native {:.6e}, ratio {:.3e}) | beyond limit {}",
            s.faces,
            s.values,
            s.mismatch_values,
            s.mismatch_faces,
            s.zero_sign_only,
            s.max_abs,
            s.max_abs_native,
            if s.max_abs_native > 0.0 {
                s.max_abs / s.max_abs_native
            } else {
                0.0
            },
            s.limit_violations
        );
        for (f, r, a, b) in &s.first {
            eprintln!("REPORT   first: face {f} row {r} engine {a:?} native {b:?}");
        }
        for (f, r, a, b) in &s.zero_first {
            eprintln!("REPORT   sign-of-zero: face {f} row {r} engine {a:?} native {b:?}");
        }
        if !s.zero_rows.is_empty() {
            eprintln!(
                "REPORT   sign-of-zero rows {}: first {:?} last {:?}",
                s.zero_rows.len(),
                s.zero_rows.iter().next(),
                s.zero_rows.iter().next_back()
            );
        }
    }
}

#[test]
fn p18v_report() {
    let (Some(bundle), Some(native)) = (
        std::env::var_os("FAST_UNSTEADY_ADDL_BUNDLE"),
        std::env::var_os("FAST_UNSTEADY_ADDL_NATIVE"),
    ) else {
        eprintln!("skipping p18v report: set FAST_UNSTEADY_ADDL_BUNDLE and _NATIVE");
        return;
    };
    fast_unsteady_2d::require_intel_libm_from_env().unwrap();
    let bundle = Bundle::open(Path::new(&bundle), None).unwrap();
    let native = H5::open(Path::new(&native)).unwrap();
    let mut model = Model::read(&bundle)
        .unwrap()
        .with_additional_outputs(AdditionalOutputs {
            face_flow: true,
            face_water_surface: true,
            face_eddy_viscosity: true,
            summary_face_shear: true,
            cell_velocity: true,
            ..Default::default()
        });
    if let Ok(hours) = std::env::var("FAST_UNSTEADY_ADDL_HOURS") {
        let hours: i64 = hours.parse().unwrap();
        model.end = model.end.min(model.start + 3600 * hours);
    }
    let dss = DssIntervals::read(&bundle, model.base_step_seconds()).unwrap();
    let output = model
        .run_fixed_step_outputs(dw::faer_solver, dss.hydrograph_seconds)
        .unwrap();
    eprintln!("REPORT libm source: {:?}", fast_unsteady_2d::libm_source());
    for (ai, (area, result)) in model.geometry.areas.iter().zip(&output.areas).enumerate() {
        let root = format!("{BASE}/2D Flow Areas/{}", area.name);
        let name = area.name.as_str();
        let (shape, velocity) = native.f32_array(&format!("{root}/Face Velocity")).unwrap();
        let faces = shape[1] as usize;
        let rows = (result.face_velocity.len() / faces).min(shape[0] as usize);
        eprintln!(
            "REPORT {name}: native rows {} engine rows {} faces {faces}",
            shape[0], rows
        );
        let (_, native_flow) = native.f32_array(&format!("{root}/Face Flow")).unwrap();
        let (_, native_stage) = native
            .f32_array(&format!("{root}/Face Water Surface"))
            .unwrap();
        let class = classify(&model, ai, faces, &native_flow, rows);
        let vel = compare(
            &class,
            &result.face_velocity,
            &velocity,
            faces,
            rows,
            |_| 1e-3 * 0.0,
        );
        print_stats("Face Velocity (precondition)", name, &vel);
        let flow = compare(&class, &result.face_flow, &native_flow, faces, rows, |b| {
            1e-3 * f64::from(b.abs())
        });
        print_stats("Face Flow (limit 1e-3 relative)", name, &flow);
        let stage = compare(
            &class,
            &result.face_water_surface,
            &native_stage,
            faces,
            rows,
            |_| 0.01,
        );
        print_stats("Face Water Surface (limit 0.01 ft)", name, &stage);
        // Worst Face Water Surface misses outside the interior, one line per face.
        {
            let columns = result.water_surface.len() / rows.max(1);
            let (_, native_ws) = native.f32_array(&format!("{root}/Water Surface")).unwrap();
            let mut worst: Vec<(f32, usize, usize, usize)> = Vec::new();
            for (f, &kind) in class.iter().enumerate().take(faces) {
                if kind == "interior" {
                    continue;
                }
                let mut bad = 0usize;
                let mut top = (0.0_f32, 0usize);
                for r in 0..rows {
                    let i = r * faces + f;
                    let d = (result.face_water_surface[i] - native_stage[i]).abs();
                    if d > 0.01 {
                        bad += 1;
                    }
                    if d > top.0 {
                        top = (d, r);
                    }
                }
                if bad > 0 {
                    worst.push((top.0, f, top.1, bad));
                }
            }
            worst.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (d, f, r, bad) in worst.iter().take(40) {
                let i = r * faces + f;
                let cell = area.mesh.boundary_cell(*f).map(|(c, _)| c);
                let cells = area.mesh.faces[*f].cells;
                let col = |buf: &[f32], row: usize, c: usize| buf[row * columns + c];
                eprintln!(
                    "REPORT {name}: wsmiss face {f} class {} rows_bad {bad} worst_row {r} diff {d:.4} engine {} native {} invert {} boundary_cell {:?} cells {:?} engine_cell_ws {:?} native_cell_ws {:?} native_cell_ws_prev {:?}",
                    class[*f],
                    result.face_water_surface[i],
                    native_stage[i],
                    area.mesh.faces[*f].minimum_elevation,
                    cell,
                    cells,
                    cells.map(|c| col(&result.water_surface, *r, c)),
                    cells.map(|c| col(&native_ws, *r, c)),
                    cells.map(|c| col(&native_ws, r.saturating_sub(1), c)),
                );
            }
        }
        // Faces where Face Flow is nonzero and Face Velocity is zero in every row (p18v Upper face 171).
        for f in 0..faces {
            let odd = (0..rows).all(|r| velocity[r * faces + f] == 0.0)
                && (0..rows).any(|r| native_flow[r * faces + f] != 0.0);
            if !odd {
                continue;
            }
            eprintln!(
                "REPORT {name}: face {f} flow-without-velocity: class {} boundary_cell {:?}",
                class[f],
                area.mesh.boundary_cell(f)
            );
            for r in [0, 100, 200, 300, 346, 400, 500, 600, 700, rows - 1] {
                if r >= rows {
                    continue;
                }
                let i = r * faces + f;
                eprintln!(
                    "REPORT   row {r}: native Q {:?} V {:?} WS {:?} | engine Q {:?} V {:?} WS {:?}",
                    native_flow[i],
                    velocity[i],
                    native_stage[i],
                    result.face_flow[i],
                    result.face_velocity[i],
                    result.face_water_surface[i]
                );
            }
        }
    }
    // Connection Face Flow identities (p18v only): Upper 171 is the negative of BaldEagleCr 7214, and the weir-side faces
    // conserve.
    {
        let find = |name: &str| {
            model
                .geometry
                .areas
                .iter()
                .position(|a| a.name == name)
                .map(|i| (&model.geometry.areas[i], &output.areas[i]))
        };
        if let (Some((_, cr)), Some((_, up))) = (find("BaldEagleCr"), find("Upper 2D Area")) {
            let cr_faces = cr.face_count;
            let up_faces = up.face_count;
            let rows = (cr.face_flow.len() / cr_faces).min(up.face_flow.len() / up_faces);
            let (mut bitwise_equal, mut worst_sum) = (0usize, 0.0_f64);
            for r in 0..rows {
                let q = |buf: &[f32], faces: usize, f: usize| buf[r * faces + f];
                if q(&up.face_flow, up_faces, 171) == -q(&cr.face_flow, cr_faces, 7214) {
                    bitwise_equal += 1;
                }
                let up_sum: f64 = [58usize, 77, 171]
                    .iter()
                    .map(|&f| f64::from(q(&up.face_flow, up_faces, f)))
                    .sum();
                let cr_sum: f64 = [7122usize, 7132, 7214]
                    .iter()
                    .map(|&f| f64::from(q(&cr.face_flow, cr_faces, f)))
                    .sum();
                worst_sum = worst_sum.max((up_sum + cr_sum).abs());
            }
            eprintln!(
                "REPORT identity | Upper 171 == -BaldEagleCr 7214 bitwise in {bitwise_equal} of {rows} rows | worst |sum Upper (58,77,171) + sum BaldEagleCr (7122,7132,7214)| {worst_sum:.4} cfs"
            );
        }
    }
    // Tree hashes of every dataset, writers on (this run) and writers off (a second run), to prove the writers move nothing else.
    let tree_hash = |tree: &fast_unsteady_results::ResultsTree, label: &str| {
        use std::hash::{DefaultHasher, Hash, Hasher};
        for dataset in &tree.datasets {
            let mut h = DefaultHasher::new();
            dataset.data.hash(&mut h);
            eprintln!(
                "TREE {label} | {} | {} bytes | {:016x}",
                dataset.name,
                dataset.data.len(),
                h.finish()
            );
        }
    };
    let tree = model.fixed_step_result_tree(&bundle, &output).unwrap();
    tree_hash(&tree, "on");
    {
        let off_model = Model::read(&bundle).unwrap();
        let mut off_model = off_model;
        off_model.end = model.end;
        let off_output = off_model
            .run_fixed_step_outputs(dw::faer_solver, dss.hydrograph_seconds)
            .unwrap();
        let off_tree = off_model
            .fixed_step_result_tree(&bundle, &off_output)
            .unwrap();
        tree_hash(&off_tree, "off");
    }
    // Zero outputs through the result tree: values and attributes.
    for dataset in tree.datasets.iter().filter(|d| {
        d.name.contains("Eddy Viscosity") || d.name.ends_with("/Maximum Face Shear Stress")
    }) {
        let (shape, expected) = native.f32_array(&dataset.name).unwrap();
        let (actual, _) = dataset.data.as_chunks::<4>();
        let differing = actual
            .iter()
            .zip(&expected)
            .filter(|(a, e)| u32::from_le_bytes(**a) != e.to_bits())
            .count();
        let nonzero = actual
            .iter()
            .filter(|a| u32::from_le_bytes(**a) << 1 != 0)
            .count();
        let native_attrs = native.attrs(&dataset.name).unwrap_or_default();
        let engine_names: Vec<&str> = dataset.attrs.iter().map(|a| a.name.as_str()).collect();
        let native_names: Vec<&str> = native_attrs.keys().map(String::as_str).collect();
        let only_engine: Vec<_> = engine_names
            .iter()
            .filter(|n| !native_names.contains(n))
            .collect();
        let only_native: Vec<_> = native_names
            .iter()
            .filter(|n| !engine_names.contains(n))
            .collect();
        eprintln!(
            "REPORT zero | {} | shape engine {:?} native {:?} | values differing {differing} of {} | engine nonzero {nonzero} | \
             attrs only in engine {only_engine:?} only in native {only_native:?}",
            dataset.name,
            dataset.shape,
            shape,
            expected.len()
        );
        for a in &dataset.attrs {
            eprintln!("REPORT    engine attr {} = {:?}", a.name, a.values);
        }
        for (k, v) in &native_attrs {
            eprintln!("REPORT    native attr {k} = {v:?}");
        }
    }
    // Cell Velocity: cells outside the reference tolerance, per row.
    for dataset in tree
        .datasets
        .iter()
        .filter(|d| d.name.contains("/Cell Velocity - Velocity "))
    {
        let (shape, expected) = native.f32_array(&dataset.name).unwrap();
        let columns = shape[1] as usize;
        let (actual, _) = dataset.data.as_chunks::<4>();
        let mut per_row = Vec::new();
        let mut bitwise = 0usize;
        let mut total = 0usize;
        let mut worst: BTreeMap<usize, (usize, f64)> = BTreeMap::new();
        for r in 0..shape[0] as usize {
            let mut off = 0;
            for c in 0..columns {
                let i = r * columns + c;
                let a = f32::from_le_bytes(actual[i]);
                let e = expected[i];
                total += 1;
                if a.to_bits() == e.to_bits() {
                    bitwise += 1;
                }
                if (a - e).abs() > 2e-6 * e.abs().max(1.0) {
                    off += 1;
                    let w = worst.entry(c).or_insert((0, 0.0));
                    w.0 += 1;
                    w.1 =
                        w.1.max(f64::from((a - e).abs()) / f64::from(e.abs().max(1e-6)));
                }
            }
            per_row.push(off);
        }
        let max = per_row.iter().max().copied().unwrap_or(0);
        let rows_with = per_row.iter().filter(|n| **n > 0).count();
        eprintln!(
            "REPORT cellvel | {} | bitwise {bitwise} of {total} | rows with a cell outside the reference tolerance {rows_with} of {} | max per row {max} | per-row at 0,100,200,300,346,400,500,600,700,{}: {:?}",
            dataset.name,
            per_row.len(),
            per_row.len() - 1,
            [0, 100, 200, 300, 346, 400, 500, 600, 700, per_row.len() - 1]
                .iter()
                .filter(|r| **r < per_row.len())
                .map(|r| per_row[*r])
                .collect::<Vec<_>>()
        );
        let mut recurring: Vec<_> = worst.into_iter().collect();
        recurring.sort_by_key(|(_, (n, _))| std::cmp::Reverse(*n));
        eprintln!(
            "REPORT cellvel |   cells outside tolerance, most rows first (cell, rows, worst relative): {:?}",
            &recurring[..recurring.len().min(25)]
        );
    }
}
