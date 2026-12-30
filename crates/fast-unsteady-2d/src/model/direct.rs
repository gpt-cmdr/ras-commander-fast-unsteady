//! Discovery of compiled direct reach-end attachments for the coupled route.

mod upstream;
pub use upstream::{
    DIRECT_NATIVE_HANDOVER_ENV, DIRECT_XS_SPLIT_ENV, DirectShape, DirectUpstreamModel,
    DirectUpstreamOutput, direct_native_handover_from_env,
};
pub(crate) use upstream::{schematic_nodes, write_pool_laterals};

use fast_unsteady_bundle::{
    Bundle,
    hdf::{H5, Value},
};
use std::collections::BTreeSet;

const CENTERLINES: &str = "Geometry/River Centerlines/Attributes";
const CROSS_SECTIONS: &str = "Geometry/Cross Sections/Attributes";
const REACHES: &str = "Geometry/GeomPreprocess/Reach Connections";

pub(crate) const KEY: &str = "geometry.direct_1d_2d_interface";

/// A present attachment always produces a refusal until the exchange is qualified.
pub(crate) fn refusal(hdf: &H5) -> Result<Option<String>, String> {
    if !hdf.exists(CENTERLINES)? {
        return Ok(None);
    }
    let centerlines = hdf.compound_strings(
        CENTERLINES,
        &[
            "River Name",
            "Reach Name",
            "US Type",
            "US Name",
            "DS Type",
            "DS Name",
        ],
    )?;
    let mut attachments = Vec::new();
    for (reach, row) in centerlines.iter().enumerate() {
        for (end, element) in [("upstream", &row[2..4]), ("downstream", &row[4..6])] {
            if element[0] == "2D Flow Area" {
                let location = format!("{} {} {end} reach end to {}", row[0], row[1], element[1]);
                let detail = match read_faces(hdf, reach, end, &row[..2], &element[1]) {
                    Ok(faces) => format!("{location} ({} perimeter faces)", faces.len()),
                    Err(error) => format!("{location} (invalid compiled face map: {error})"),
                };
                attachments.push(detail);
            }
        }
    }
    Ok((!attachments.is_empty()).then(|| {
        format!(
            "{}. Direct finite-difference / 2D exchange is awaiting qualification.",
            attachments.join("; ")
        )
    }))
}

/// The end ("upstream" or "downstream") of the first reach attached to a 2D flow area. A
/// reach with both ends attached, or none, is refused.
pub(crate) fn attached_end(hdf: &H5) -> Result<&'static str, String> {
    let centerlines = hdf.compound_strings(CENTERLINES, &["US Type", "DS Type"])?;
    let [row] = centerlines.as_slice() else {
        return Err("direct DW/FD exchange requires a single reach".into());
    };
    match (row[0] == "2D Flow Area", row[1] == "2D Flow Area") {
        (true, false) => Ok("upstream"),
        (false, true) => Ok("downstream"),
        _ => {
            Err("direct DW/FD exchange requires exactly one reach end attached to a 2D area".into())
        }
    }
}

fn read_faces(
    hdf: &H5,
    reach: usize,
    end: &str,
    river_reach: &[String],
    area: &str,
) -> Result<Vec<usize>, String> {
    let (_, map) = reach_connection(hdf, reach, end, river_reach, area)?;
    let area_path = format!("{}/{area}", crate::geometry::AREAS);
    let attributes = hdf.attrs(&map)?;
    read_face_map(hdf, &map, &area_path, area, &attributes)
}

/// The reach-end section's ground and roughness cut at the face fractions of its compiled map.
fn read_slices(
    hdf: &H5,
    reach: usize,
    end: &str,
    river_reach: &[String],
    area: &str,
) -> Result<crate::xs_slices::XsSlices, String> {
    let (section, map) = reach_connection(hdf, reach, end, river_reach, area)?;
    let Some(Value::Floats(fractions)) = hdf.attrs(&map)?.remove("Face Point Fraction Along XS")
    else {
        return Err(format!("{map}: missing Face Point Fraction Along XS"));
    };
    let pairs = |info_name: &str, values_name: &str| -> Result<Vec<(f64, f64)>, String> {
        let (_, info) = hdf.i32_array(&format!("Geometry/Cross Sections/{info_name}"))?;
        let (_, values) = hdf.f32_array(&format!("Geometry/Cross Sections/{values_name}"))?;
        let (start, count) = (info.get(2 * section), info.get(2 * section + 1));
        let (Some(&start), Some(&count)) = (start, count) else {
            return Err(format!("{info_name}: no row for the reach-end section"));
        };
        let (start, count) = (start.max(0) as usize, count.max(0) as usize);
        values
            .get(2 * start..2 * (start + count))
            .map(|v| {
                v.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&[x, y]| (f64::from(x), f64::from(y)))
                    .collect()
            })
            .ok_or_else(|| "reach-end section rows exceed the value table".to_string())
    };
    let ground = pairs("Station Elevation Info", "Station Elevation Values")?;
    let roughness = pairs("Manning's n Info", "Manning's n Values")?;
    crate::xs_slices::XsSlices::new(ground, roughness, &fractions)
}

/// The reach-end section (0-based row of the cross-section table) and the path of its compiled
/// face map in the 2D area.
fn reach_connection(
    hdf: &H5,
    reach: usize,
    end: &str,
    river_reach: &[String],
    area: &str,
) -> Result<(usize, String), String> {
    let (node_key, type_key, expected_type) = if end == "upstream" {
        ("ICSU", "IUSTYP", 5)
    } else {
        ("ICSD", "IDSTYP", 7)
    };
    let (_, end_types) = hdf.i32_array(&format!("{REACHES}/{type_key}"))?;
    if end_types.get(reach) != Some(&expected_type) {
        return Err(format!(
            "{type_key} for reach {} is not {expected_type}",
            reach + 1
        ));
    }
    let (_, nodes) = hdf.i32_array(&format!("{REACHES}/{node_key}"))?;
    let sections = hdf.compound_strings(CROSS_SECTIONS, &["River", "Reach", "RS"])?;
    let (row, section) = nodes
        .get(reach)
        .and_then(|&node| usize::try_from(node).ok()?.checked_sub(1))
        .and_then(|node| Some((node, sections.get(node)?)))
        .filter(|(_, section)| &section[..2] == river_reach)
        .ok_or_else(|| format!("{node_key} does not identify the reach's end section"))?;
    let area_path = format!("{}/{area}", crate::geometry::AREAS);
    let map = format!(
        "{area_path}/Reach Connections/{} {} {}",
        section[0], section[1], section[2]
    );
    let attributes = hdf.attrs(&map)?;
    for (field, expected) in ["River", "Reach", "River Station"].into_iter().zip(section) {
        if attributes.get(field).and_then(Value::as_text) != Some(expected.as_str()) {
            return Err(format!(
                "{map}: {field} is missing or refers to a different section"
            ));
        }
    }
    Ok((row, map))
}

/// The ordered perimeter faces of a compiled reach-end face map.
fn read_face_map(
    hdf: &H5,
    map: &str,
    area_path: &str,
    area: &str,
    attributes: &std::collections::BTreeMap<String, Value>,
) -> Result<Vec<usize>, String> {
    let Some(Value::Ints(faces)) = attributes.get("Face Indexes") else {
        return Err(format!("{map}: missing Face Indexes"));
    };
    let Some(Value::Ints(points)) = attributes.get("Face Point Indexes") else {
        return Err(format!("{map}: missing Face Point Indexes"));
    };
    let Some(Value::Floats(fractions)) = attributes.get("Face Point Fraction Along XS") else {
        return Err(format!("{map}: missing Face Point Fraction Along XS"));
    };
    // Native p15's last fraction exceeds 1.0. Preserve the station axis as written.
    if faces.is_empty()
        || points.len() != faces.len() + 1
        || fractions.len() != points.len()
        || fractions.iter().any(|f| !f.is_finite())
        || fractions.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(format!(
            "{map}: invalid or unordered faces, face points, or fractions"
        ));
    }

    let (point_shape, face_points) =
        hdf.i32_array(&format!("{area_path}/Faces FacePoint Indexes"))?;
    let (cell_shape, face_cells) = hdf.i32_array(&format!("{area_path}/Faces Cell Indexes"))?;
    if point_shape.get(1) != Some(&2) || cell_shape != point_shape {
        return Err(format!(
            "{area_path}: inconsistent face topology dimensions"
        ));
    }
    let area_attrs = format!("{}/Attributes", crate::geometry::AREAS);
    let names = hdf.compound_strings(&area_attrs, &["Name"])?;
    let counts = hdf.compound_number(&area_attrs, "Cell Count")?;
    let physical_cells = names
        .iter()
        .position(|row| row[0] == area)
        .and_then(|i| counts.get(i).copied())
        .filter(|&n| n.is_finite() && n > 0.0 && n.fract() == 0.0)
        .ok_or_else(|| format!("{area_path}: missing physical cell count"))?
        as i64;

    let mut visited = BTreeSet::new();
    let mut ordered = Vec::with_capacity(faces.len());
    for (&face, pair) in faces.iter().zip(points.windows(2)) {
        let index = usize::try_from(face)
            .ok()
            .filter(|&index| index < face_points.len() / 2 && index < face_cells.len() / 2)
            .ok_or_else(|| format!("{map}: face index {face} is out of range"))?;
        let [a, b] = [face_points[2 * index], face_points[2 * index + 1]].map(i64::from);
        let [left, right] = [face_cells[2 * index], face_cells[2 * index + 1]].map(i64::from);
        if !visited.insert(face)
            || a < 0
            || b < 0
            || a == b
            || !(pair == [a, b] || pair == [b, a])
            || left < 0
            || right < 0
            || (left < physical_cells) == (right < physical_cells)
        {
            return Err(format!(
                "{map}: face {face} does not match the ordered perimeter"
            ));
        }
        ordered.push(index);
    }
    Ok(ordered)
}

pub(super) fn initial_elevations(
    bundle: &Bundle,
    areas: usize,
) -> Result<Vec<Option<f32>>, String> {
    let path = "Geometry/Storage Areas/Attributes";
    let pools = if bundle.h5.exists(path)? {
        bundle.h5.compound_strings(path, &["Name"])?.len()
    } else {
        0
    };
    let mut elevations = super::sidecar_storage_elevations(bundle, pools + areas)?;
    Ok(elevations.split_off(pools))
}

#[cfg(all(test, feature = "mkl-link"))]
mod qualification {
    use super::*;
    use crate::forcing::MappedStage;
    use fast_unsteady_fd1d::{
        engine::{CoupledStep, Engine},
        model::Model as River,
    };
    use std::path::PathBuf;

    #[test]
    #[ignore = "full HDF comparison against a retained p17 reference is run outside CI"]
    fn bald_eagle_p17_write_direct_result_file() {
        let root = PathBuf::from(std::env::var_os("FAST_UNSTEADY_BE17B").expect("BE17b directory"));
        let output =
            PathBuf::from(std::env::var_os("FAST_UNSTEADY_BE17B_OUTPUT").expect("candidate path"));
        let prepared = root.join("BaldEagleDamBrk.p17.tmp.hdf");
        let bundle = Bundle::open(&prepared, None).unwrap();
        let model = DirectUpstreamModel::read(&bundle).unwrap();
        let nodes = upstream::schematic_nodes(&bundle).unwrap();
        let expected_nodes = if bundle
            .h5
            .exists("Geometry/Storage Areas/Attributes")
            .unwrap()
        {
            85
        } else if bundle.h5.exists("Geometry/Structures/Attributes").unwrap() {
            76
        } else {
            70
        };
        assert_eq!(nodes.len(), expected_nodes);
        // Test-only switch for the qualification runs: `mkl` (the default) or `faer`. Any other
        // value fails the test, and so does `faer` in a build without the faer feature.
        let solver = std::env::var("FAST_UNSTEADY_BE17B_SOLVER");
        let make: fn() -> Box<dyn fast_unsteady_linalg::LinearSolver> = match solver.as_deref() {
            Err(_) | Ok("mkl") => crate::dw::mkl_solver,
            #[cfg(feature = "faer")]
            Ok("faer") => crate::dw::faer_solver,
            Ok(other) => panic!(
                "FAST_UNSTEADY_BE17B_SOLVER must be mkl or faer (faer needs the faer feature), got {other}"
            ),
        };
        let started = std::time::Instant::now();
        let measured = model.run(make, 1).unwrap();
        let mut tree = model
            .result_tree(&bundle, &measured, started.elapsed().as_secs_f64())
            .unwrap();
        if std::env::var_os("FAST_UNSTEADY_DIRECT_EXCHANGE_DIAGNOSTICS").is_some() {
            measured.add_exchange_diagnostics(&mut tree);
        }
        assert_eq!(measured.mesh.times.len(), 1_441);
        assert_eq!(measured.retries.len(), 7_200);
        eprintln!(
            "{} discarded sweeps; FD inflow and DW outflow integrals (ft3) {:?}",
            measured.retries.iter().sum::<u32>(),
            measured.exchange_ft3
        );
        let mut image =
            fast_unsteady_h5::image::read_image_passthrough(&prepared, &["Results"]).unwrap();
        tree.apply(&mut image);
        fast_unsteady_h5::write_new(&image, &output).unwrap();
    }

    #[test]
    #[ignore = "requires retained BE17b bundle, native result and MKL"]
    fn bald_eagle_p17_dw_start_and_first_exchange() {
        let root = PathBuf::from(std::env::var_os("FAST_UNSTEADY_BE17B").expect("BE17b directory"));
        let bundle = Bundle::open(&root.join("BaldEagleDamBrk.p17.tmp.hdf"), None).unwrap();
        let native = H5::open(&root.join("BaldEagleDamBrk.p17.hdf")).unwrap();
        let river = River::from_direct_upstream_mesh_bundle(&bundle).unwrap();
        let dw =
            super::super::Model::read_with_reach_options(&bundle, true, "Diffusion Wave", true)
                .unwrap();
        assert_eq!(dw.initial_elevations, vec![Some(566.42)]);
        let section = &river.xs[0];
        let area_name = &dw.geometry.areas[0].name;
        let faces = read_faces(&bundle.h5, 0, "upstream", &section[..2], area_name).unwrap();
        assert_eq!(faces.len(), 33);
        let mut engine = Engine::new(&river);
        let initial_fd_stage = MappedStage {
            faces: &faces,
            elevation_ft: engine.zold[0],
        };
        let mut area = dw
            .start_area_with_initial_fd_stage(
                0,
                2,
                crate::dw::mkl_solver(),
                true,
                None,
                None,
                dw.areas[0].warm_step_seconds,
                Some(initial_fd_stage),
            )
            .unwrap();
        let mapped_flow = |step: &crate::dw::Step| -> f32 {
            faces
                .iter()
                .map(|&i| {
                    let (_, sign) = dw.geometry.areas[0].mesh.boundary_cell(i).unwrap();
                    step.discharge[i] as f32 * sign as f32
                })
                .sum()
        };
        let base = fast_unsteady_results::BASE_TS;
        let (shape, stages) = native
            .f32_array(&format!("{base}/2D Flow Areas/{area_name}/Water Surface"))
            .unwrap();
        let (_, river_stage) = native
            .f32_array(&format!("{base}/Cross Sections/Water Surface"))
            .unwrap();
        let (_, river_flow) = native
            .f32_array(&format!("{base}/Cross Sections/Flow"))
            .unwrap();
        let max_difference = |stage: &[f64], native: &[f32]| -> f32 {
            stage
                .iter()
                .zip(native)
                .map(|(&actual, &expected)| (actual as f32 - expected).abs())
                .fold(0.0, f32::max)
        };
        let width = usize::try_from(shape[1]).unwrap();
        let initial_difference = max_difference(&area.state.stage, &stages[..width]);
        eprintln!(
            "warmup FD stage {} mesh mapped flow {} max physical WSE error {}",
            engine.zold[0],
            mapped_flow(&area.state),
            initial_difference
        );
        assert!(initial_difference <= 0.000_1);
        let mut last_flow = river.ic.q[0];
        let seconds = f64::from(river.params.dt_s);
        let due = usize::try_from(dw.output_seconds / dw.base_step_seconds()).unwrap();
        assert_eq!(due, 5);
        let full = std::env::var_os("FAST_UNSTEADY_BE17B_FULL").is_some();
        let steps = if full { river.steps } else { due };
        let n = river.net.nodes;
        let mut retries = 0;
        let mut unresolved = 0;
        let mut exchange_volume = 0.0_f64;
        let mut largest_exchange_error = 0.0_f32;
        let mut max_mesh_error = (0.0_f32, 0);
        let mut max_river_error = (0.0_f32, 0);
        let mut max_inlet_flow_error = (0.0_f32, 0);
        let mut first_mesh_outside = None;
        let mut first_river_outside = None;
        for step in 1..=steps {
            let clock = CoupledStep {
                main_step: Some(step),
                seconds: river.params.dt_s,
                theta: river.params.theta,
                boundary_hour: (seconds * step as f64 / 3600.0) as f32,
            };
            let elapsed = seconds * step as f64;
            let saved = engine.checkpoint_coupled_step().unwrap();
            let mut flow = last_flow;
            let mut lower = f32::NEG_INFINITY;
            let mut upper = f32::INFINITY;
            for retry in 0..=3 {
                let report = engine.step_with_direct_mesh_inflow(clock, flow).unwrap();
                area.forcing
                    .set_mapped_stage(Some(MappedStage {
                        faces: &faces,
                        elevation_ft: engine.zold[0],
                    }))
                    .unwrap();
                let candidate = area.advance(elapsed, seconds, None, &[]).unwrap();
                let next = mapped_flow(&candidate);
                if step <= due {
                    eprintln!(
                        "step {step} trial {retry} fd {flow} cfs dw {next} cfs end WSE {} ft",
                        engine.zold[0]
                    );
                }
                let error = next - flow;
                let converged = error.abs() <= 0.001 * next.abs().max(flow.abs());
                if retry == 3 || converged {
                    unresolved += usize::from(!converged);
                    exchange_volume += f64::from(error) * seconds;
                    largest_exchange_error = largest_exchange_error.max(error.abs());
                    area.state = candidate;
                    area.forcing.accept_flow_stages();
                    last_flow = next;
                    break;
                }
                engine.retry_coupled_step(&saved, report).unwrap();
                area.count_discarded_solve();
                retries += 1;
                if error > 0.0 {
                    lower = flow;
                } else {
                    upper = flow;
                }
                flow = if lower.is_finite() && upper.is_finite() {
                    (lower + upper) * 0.5
                } else {
                    (flow + next) * 0.5
                };
            }
            if step % due != 0 {
                continue;
            }
            let row = step / due;
            let mesh_error =
                max_difference(&area.state.stage, &stages[row * width..(row + 1) * width]);
            let river_error = engine
                .zold
                .iter()
                .zip(&river_stage[row * n..(row + 1) * n])
                .map(|(stage, native)| (stage - native).abs())
                .fold(0.0, f32::max);
            let flow_error = (engine.qold[0] - river_flow[row * n]).abs();
            if mesh_error > max_mesh_error.0 {
                max_mesh_error = (mesh_error, row);
            }
            if river_error > max_river_error.0 {
                max_river_error = (river_error, row);
            }
            if flow_error > max_inlet_flow_error.0 {
                max_inlet_flow_error = (flow_error, row);
            }
            if mesh_error > 0.01 {
                first_mesh_outside.get_or_insert((mesh_error, row));
            }
            if river_error > 0.01 {
                first_river_outside.get_or_insert((river_error, row));
            }
            if row == 1 || step % 1000 == 0 {
                eprintln!(
                    "base row {row}: FD stage {} vs {} native, flow {} vs {} native, maximum physical WSE error {mesh_error}",
                    engine.zold[0],
                    river_stage[row * n],
                    engine.qold[0],
                    river_flow[row * n]
                );
            }
        }
        eprintln!(
            "over {steps} steps: retries {retries}; capped {unresolved}; largest accepted exchange error {largest_exchange_error} cfs; signed exchange difference {exchange_volume} ft3"
        );
        eprintln!(
            "largest error and base row: mesh stage {max_mesh_error:?}; river stage {max_river_error:?}; inlet flow {max_inlet_flow_error:?}"
        );
        eprintln!(
            "first stage difference beyond 0.01 ft at base row: mesh {first_mesh_outside:?}; river {first_river_outside:?}"
        );
        assert!(max_mesh_error.0.is_finite());
    }
}
