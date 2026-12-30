//! Multiple uncoupled 2D flow areas for Mode 2b (`ras2025-explicit`):
//! - parity against HEC-RAS 2025 `0.1.0.5048-dev` single-area references (< 1e-5 ft, well under
//!   0.0001 ft),
//! - bitwise equivalence between multi-area runs and single-area runs,
//! - bitwise determinism across 1 / 2 / 4 / 8 CPU threads and GPU host-reference (device -1) /
//!   CUDA device 0 when the library is present,
//! - bitwise preservation of single-area output HDF files,
//! - per-area output HDF layout and volume ledgers, and
//! - strict refusals for inter-area structures, straddling/ambiguous BC lines, duplicate/bad area
//!   names, and missing opt-in.

#[allow(dead_code)]
#[path = "common/ras2025_case.rs"]
mod case;

use std::path::Path;

use case::{Case, NC, NF, NX, NY, Scratch, bed, f64_attr, i64_attr};
use fast_unsteady_bundle::hdf::H5;
use fast_unsteady_h5::build::{attr_i32, attr_i32_array, compound_type, contiguous};
use fast_unsteady_h5::{Attr, Dataset, File, H5Type};
use fast_unsteady_swe_mode2::output::{FILE_TYPE, read_provenance};
use fast_unsteady_swe_mode2::ras2025::gpu::Library;
use fast_unsteady_swe_mode2::ras2025::multi_area::{self, MultiProblem, MultiReport};
use fast_unsteady_swe_mode2::ras2025::{self, run::Report};
use fast_unsteady_swe_mode2::{Mode2Error, Mode2Provenance, PhysicsMode, UnqualifiedMode2Token};

const AREA: &str = "Geometry/2D Flow Areas";
const LINES: &str = "Boundary Conditions/BC Lines";
const PLAN: &str = "Plan Data";
const GROUP: &str = "Results/Unsteady/FastUnsteady/Mode2";
const TICKS: i64 = 10_000_000;
const START: i64 = 630_822_816_000_000_000;

const I32: H5Type = H5Type::Int {
    size: 4,
    signed: true,
};
const I64: H5Type = H5Type::Int {
    size: 8,
    signed: true,
};
const U8: H5Type = H5Type::Int {
    size: 1,
    signed: false,
};
const F32: H5Type = H5Type::Float { size: 4 };
const F64: H5Type = H5Type::Float { size: 8 };

/// Single-precision saved depths from official HEC-RAS 2025 `0.1.0.5048-dev` (matching `ras2025.rs`).
const OFFICIAL_LTS: [f32; NC] = [
    1.730736, 1.81813, 1.593872, 1.035889, 0.301338, 1.985641, 2.109924, 1.929489, 1.380089,
    0.487534, 1.72747, 1.815659, 1.592773, 1.037315, 0.304146,
];
const OFFICIAL_OUTLET: [f32; NC] = [
    1.9108124, 2.0788116, 2.0608597, 1.891655, 1.8852768, 2.247467, 2.2684784, 2.3017578,
    2.2122269, 2.1447067, 1.7718048, 1.9895706, 2.0220642, 1.8760529, 1.8835144,
];
const OFFICIAL_FINER: [f32; NC] = [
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
const ONE_BIT: f32 = 1e-5;

fn token() -> UnqualifiedMode2Token {
    UnqualifiedMode2Token::i_accept_results_that_are_not_regulatory(PhysicsMode::Ras2025Explicit)
}

#[derive(Clone)]
struct AreaSpec {
    name: String,
    x0: f64,
    y0: f64,
    depth: [f64; 3],
    velocity: f64,
    n: f64,
}

impl AreaSpec {
    fn standard(name: &str, x0: f64) -> Self {
        Self {
            name: name.to_string(),
            x0,
            y0: 0.0,
            depth: [3.0, 3.0, 0.8],
            velocity: 0.0,
            n: 0.04,
        }
    }
}

#[derive(Clone)]
enum BcSpec {
    Stage {
        name: String,
        line: [f64; 4],
        stages: [f64; 2],
    },
    Flow {
        name: String,
        line: [f64; 4],
        flow: [f64; 2],
    },
    NormalDepth {
        name: String,
        line: [f64; 4],
        slope: f64,
    },
}

fn doubles(path: &str, shape: &[u64], v: &[f64]) -> Dataset {
    let bytes = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    contiguous(path, F64, shape, bytes)
}

fn singles(path: &str, shape: &[u64], v: &[f64]) -> Dataset {
    let bytes = v.iter().flat_map(|x| (*x as f32).to_le_bytes()).collect();
    contiguous(path, F32, shape, bytes)
}

fn words(row: &mut Vec<u8>, text: &str, width: usize) {
    let mut b = text.as_bytes().to_vec();
    b.resize(width, 0);
    row.extend(b);
}

#[derive(Clone)]
struct MultiPlan {
    symmetric: bool,
    advection: bool,
    levels: u32,
    implicit: f64,
    base_step_s: i64,
    output_every_s: i64,
    duration_s: i64,
    warmup_s: i64,
    least_step: bool,
    extra_group: Option<String>,
}

impl Default for MultiPlan {
    fn default() -> Self {
        Self {
            symmetric: true,
            advection: true,
            levels: 3,
            implicit: 0.0,
            base_step_s: 4,
            output_every_s: 8,
            duration_s: 24,
            warmup_s: 0,
            least_step: false,
            extra_group: None,
        }
    }
}

fn write_multi(path: &Path, areas: &[AreaSpec], bcs: &[BcSpec], plan: &MultiPlan) {
    let file = multi_file(areas, bcs, plan);
    fast_unsteady_h5::write_new(&file, path).unwrap();
}

fn multi_file(areas: &[AreaSpec], bcs: &[BcSpec], plan: &MultiPlan) -> File {
    let node = |i: usize, j: usize| (j * (NX + 1) + i) as i32;
    let cell = |i: usize, j: usize| (j * NX + i) as i32;
    let with = |mut d: Dataset, attrs: Vec<Attr>| {
        d.attrs = attrs;
        d
    };
    let every_two = |n: usize| (0..n as i32).map(|k| 2 * k).collect::<Vec<_>>();

    let mut datasets = Vec::new();

    let name_width = areas.iter().map(|a| a.name.len()).max().unwrap_or(8).max(8);
    let mut area_bytes = Vec::new();
    for a in areas {
        words(&mut area_bytes, &a.name, name_width);
    }
    let area_type = compound_type(&[(
        "Name",
        H5Type::Str {
            len: name_width as u32,
        },
    )]);
    datasets.push(contiguous(
        &format!("{AREA}/Attributes"),
        area_type,
        &[areas.len() as u64],
        area_bytes,
    ));

    for a in areas {
        let mut nodes = Vec::new();
        for j in 0..=NY {
            for i in 0..=NX {
                nodes.push([
                    a.x0 + 100.0 * i as f64 + 0.2 * 80.0 * j as f64,
                    a.y0 + 80.0 * j as f64,
                ]);
            }
        }
        let mut faces: Vec<[i32; 4]> = Vec::new();
        for j in 0..NY {
            for i in 0..=NX {
                let (p, q) = (node(i, j), node(i, j + 1));
                faces.push(match i {
                    0 => [cell(0, j), -1, q, p],
                    NX => [cell(NX - 1, j), -1, p, q],
                    _ => [cell(i - 1, j), cell(i, j), p, q],
                });
            }
        }
        for j in 0..=NY {
            for i in 0..NX {
                let (p, q) = (node(i, j), node(i + 1, j));
                faces.push(match j {
                    0 => [cell(i, 0), -1, p, q],
                    NY => [cell(i, NY - 1), -1, q, p],
                    _ => [cell(i, j - 1), cell(i, j), q, p],
                });
            }
        }
        assert_eq!(faces.len(), NF);
        let centres: Vec<f64> = (0..NC)
            .flat_map(|c| {
                let y = 80.0 * (c / NX) as f64 + 40.0;
                [a.x0 + 100.0 * (c % NX) as f64 + 50.0 + 0.2 * y, a.y0 + y]
            })
            .collect();
        let cells: Vec<f64> = (0..NC)
            .flat_map(|c| [bed(c), 0.0, bed(c) + 30.0, 30.0 * 8000.0])
            .collect();
        let sections: Vec<f64> = faces
            .iter()
            .flat_map(|f| {
                let mut z = bed(f[0] as usize);
                if f[1] >= 0 {
                    z = z.max(bed(f[1] as usize));
                }
                let [p, q] = [nodes[f[2] as usize], nodes[f[3] as usize]];
                let long = (q[0] - p[0]).hypot(q[1] - p[1]);
                [z, 0.0, long, a.n, z + 30.0, 30.0 * long, long, a.n]
            })
            .collect();
        let depth: Vec<f64> = (0..NC)
            .map(|c| a.depth.get(c % NX).copied().unwrap_or(0.0))
            .collect();
        let velocity: Vec<f64> = (0..NF)
            .map(|f| {
                let along_x = f < (NX + 1) * NY && faces[f][1] >= 0;
                let wet = depth[faces[f][0] as usize] > 0.0;
                if along_x && wet { a.velocity } else { 0.0 }
            })
            .collect();

        let mesh_grp = format!("{AREA}/{}", a.name);
        let flat_nodes: Vec<f64> = nodes.iter().flatten().copied().collect();
        let face_bytes: Vec<u8> = faces
            .iter()
            .flatten()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let no_points = vec![
            attr_i32_array("Start", &[0; NF]),
            attr_i32_array("Count", &[0; NF]),
        ];
        datasets.push(doubles(
            &format!("{mesh_grp}/Cell Coordinates"),
            &[NC as u64, 2],
            &centres,
        ));
        datasets.push(doubles(
            &format!("{mesh_grp}/Node Coordinates"),
            &[nodes.len() as u64, 2],
            &flat_nodes,
        ));
        datasets.push(contiguous(
            &format!("{mesh_grp}/Face Data"),
            I32,
            &[NF as u64, 4],
            face_bytes,
        ));
        datasets.push(with(
            doubles(
                &format!("{mesh_grp}/Face Internal Points"),
                &[1, 2],
                &[0.0; 2],
            ),
            no_points,
        ));
        datasets.push(with(
            singles(
                &format!("{mesh_grp}/Property Tables/Cell Tables"),
                &[(cells.len() / 2) as u64, 2],
                &cells,
            ),
            vec![attr_i32_array("Start", &every_two(NC))],
        ));
        datasets.push(with(
            singles(
                &format!("{mesh_grp}/Property Tables/Face Tables"),
                &[(sections.len() / 4) as u64, 4],
                &sections,
            ),
            vec![attr_i32_array("Start", &every_two(NF))],
        ));
        let ic = format!("Results/Initial Conditions/2D Flow Areas/{}", a.name);
        datasets.push(singles(&format!("{ic}/Cell Depth"), &[NC as u64], &depth));
        datasets.push(singles(
            &format!("{ic}/Face Velocity"),
            &[NF as u64],
            &velocity,
        ));
    }

    // BC Lines
    let mut line_rows = Vec::new();
    let mut payload_rows = Vec::new();
    let mut poly_pts = Vec::new();
    let mut poly_start = Vec::new();
    let mut poly_count = Vec::new();
    let mut ts_defs = Vec::new();
    let mut ts_times: Vec<i64> = Vec::new();
    let mut ts_vals: Vec<f64> = Vec::new();

    for (k, bc) in bcs.iter().enumerate() {
        let (name, line) = match bc {
            BcSpec::Stage { name, line, .. }
            | BcSpec::Flow { name, line, .. }
            | BcSpec::NormalDepth { name, line, .. } => (name.as_str(), *line),
        };
        words(&mut line_rows, name, 25);
        line_rows.push(1);
        line_rows.extend([k as i32, 1].iter().flat_map(|x| x.to_le_bytes()));

        poly_start.push((poly_pts.len() / 2) as i32);
        poly_count.push(2i32);
        poly_pts.extend_from_slice(&line);

        match bc {
            BcSpec::Flow { name, flow, .. }
            | BcSpec::Stage {
                name, stages: flow, ..
            } => {
                let row_idx = ts_defs.len() as i32;
                let t_start = ts_times.len() as i32;
                let v_start = ts_vals.len() as i32;
                ts_times.extend_from_slice(&[0, 60 * TICKS]);
                ts_vals.extend_from_slice(flow);
                ts_defs.push([t_start, v_start, 2i32]);

                words(&mut payload_rows, name, 14);
                words(
                    &mut payload_rows,
                    if matches!(bc, BcSpec::Flow { .. }) {
                        "Flow"
                    } else {
                        "Stage"
                    },
                    12,
                );
                payload_rows.push(1);
                words(&mut payload_rows, "TimeSeries", 10);
                payload_rows.extend(0f64.to_le_bytes());
                payload_rows.extend(row_idx.to_le_bytes());
            }
            BcSpec::NormalDepth { name, slope, .. } => {
                words(&mut payload_rows, name, 14);
                words(&mut payload_rows, "Normal Depth", 12);
                payload_rows.push(1);
                words(&mut payload_rows, "Constant", 10);
                payload_rows.extend(slope.to_le_bytes());
                payload_rows.extend((-1i32).to_le_bytes());
            }
        }
    }

    let line_type = compound_type(&[
        ("Name", H5Type::Str { len: 25 }),
        ("Enabled", U8),
        ("Start", I32),
        ("Count", I32),
    ]);
    let payload_type = compound_type(&[
        ("Name", H5Type::Str { len: 14 }),
        ("Variable", H5Type::Str { len: 12 }),
        ("Enabled", U8),
        ("Mode", H5Type::Str { len: 10 }),
        ("Constant", F64),
        ("Row", I32),
    ]);
    let ts_type = compound_type(&[
        ("Start (Time)", I32),
        ("Start (Value)", I32),
        ("Count", I32),
    ]);
    datasets.push(contiguous(
        &format!("{LINES}/Attributes"),
        line_type,
        &[bcs.len() as u64],
        line_rows,
    ));
    datasets.push(with(
        doubles(
            &format!("{LINES}/Polyline"),
            &[2 * bcs.len() as u64, 2],
            &poly_pts,
        ),
        vec![
            attr_i32_array("Start", &poly_start),
            attr_i32_array("Count", &poly_count),
        ],
    ));
    datasets.push(contiguous(
        &format!("{LINES}/Payloads/Payloads"),
        payload_type,
        &[bcs.len() as u64],
        payload_rows,
    ));
    let ts_bytes: Vec<u8> = ts_defs
        .iter()
        .flatten()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    datasets.push(contiguous(
        &format!("{LINES}/Payloads/Time Series Definitions"),
        ts_type,
        &[ts_defs.len() as u64],
        ts_bytes,
    ));
    let tick_bytes: Vec<u8> = ts_times.iter().flat_map(|x| x.to_le_bytes()).collect();
    datasets.push(contiguous(
        &format!("{LINES}/Payloads/Times"),
        I64,
        &[ts_times.len() as u64],
        tick_bytes,
    ));
    datasets.push(doubles(
        &format!("{LINES}/Payloads/Values"),
        &[ts_vals.len() as u64],
        &ts_vals,
    ));

    let on = |name: &str, v: bool| attr_i32(name, i32::from(v));
    let mut group_attrs = vec![
        (
            "Geometry".to_string(),
            vec![Attr::text("Software Version", "0.1.0.5048-dev")],
        ),
        (
            "Results".to_string(),
            vec![Attr::text("Units", "USCustomary")],
        ),
        (
            "Boundary Conditions".to_string(),
            vec![
                i64_attr("Start Time", START),
                i64_attr("End Time", START + plan.duration_s * TICKS),
                i64_attr("Warmup Time", plan.warmup_s * TICKS),
            ],
        ),
        (
            PLAN.to_string(),
            vec![
                Attr::text("Equation Set", "Shallow Water Equations"),
                Attr::text("Time-stepping", "Explicit"),
                Attr::text("Time Window Mode", "BoundaryCondition"),
                Attr::text("Advection Scheme", "ExplicitUpwind"),
                Attr::text("LTS Levels", &format!("LtsLevels{}", plan.levels)),
                on("Use Diffusion", false),
                on("Use Advection", plan.advection),
                on("Use FBF", plan.symmetric),
                f64_attr("Linear Friction Coefficient", 0.0),
                f64_attr("Latitude for Coriolis", 0.0),
                f64_attr("Advection Implicit Factor", plan.implicit),
                f64_attr("Time Step Safety Factor", 0.9),
                on("Use Min Advective Time Step", plan.least_step),
                f64_attr(
                    "Minimum Advective Time Step",
                    if plan.least_step { 8.0 } else { 1.0 },
                ),
                f64_attr(
                    "Maximum Wet Ratio for Minimum Advective Time Step",
                    if plan.least_step { 150.0 } else { 50.0 },
                ),
                i64_attr("Base Compute Timestep", plan.base_step_s * TICKS),
                i64_attr("Base Output Interval", plan.output_every_s * TICKS),
            ],
        ),
    ];
    if let Some(extra) = &plan.extra_group {
        group_attrs.push((extra.clone(), vec![on("Enabled", true)]));
    }

    File {
        attrs: vec![Attr::text("Project Units", "USC")],
        datasets,
        group_attrs,
        ..File::default()
    }
}

fn bits(r: &Report) -> Vec<u64> {
    let mut out: Vec<u64> = r.rows.time.iter().map(|x| x.to_bits()).collect();
    for rows in [
        &r.rows.depth,
        &r.rows.velocity,
        &r.rows.flow,
        &r.rows.culvert_flow,
        &r.rows.culvert_velocity,
        &r.rows.culvert_depth,
    ] {
        out.extend(rows.iter().flatten().map(|x| u64::from(x.to_bits())));
    }
    for x in [
        r.start_volume,
        r.end_volume,
        r.ledger.inflow,
        r.ledger.outflow,
        r.ledger.sources,
        r.ledger.not_entered,
        r.ledger.rain,
        r.ledger.rain_missed,
    ] {
        out.push(x.to_bits());
    }
    out.extend([r.steps, r.retries, r.refined, r.warm_up_steps]);
    out
}

fn same_multi(label: &str, a: &MultiReport, b: &MultiReport) {
    assert_eq!(a.areas.len(), b.areas.len(), "{label}: area count");
    for (idx, (ra, rb)) in a.areas.iter().zip(&b.areas).enumerate() {
        assert_eq!(
            bits(ra),
            bits(rb),
            "{label}: area {idx} parted in saved bits or step counts"
        );
    }
}

fn max_apart(report: &Report, official: &[f32; NC]) -> f32 {
    report
        .rows
        .depth
        .last()
        .unwrap()
        .iter()
        .zip(official)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

#[test]
fn two_area_matches_official_ras2025_and_single_area_bitwise() {
    // AreaA: standard LTS (flow inflow); AreaB: moving with normal-depth outlet (triggers retry!).
    let area_a = AreaSpec::standard("AreaA", 0.0);
    let area_b = AreaSpec {
        name: "AreaB".into(),
        x0: 2000.0,
        y0: 0.0,
        depth: [3.0, 3.0, 3.0],
        velocity: 5.0,
        n: 0.04,
    };
    let bcs = vec![
        BcSpec::Flow {
            name: "inA".into(),
            line: [-5.0, 90.0, -5.0, 150.0],
            flow: [120.0, 300.0],
        },
        BcSpec::Flow {
            name: "inB".into(),
            line: [1995.0, 90.0, 1995.0, 150.0],
            flow: [1500.0, 500.0],
        },
        BcSpec::NormalDepth {
            name: "outB".into(),
            line: [2523.0, 90.0, 2535.0, 150.0],
            slope: 0.004,
        },
    ];
    let plan = MultiPlan {
        base_step_s: 8,
        ..MultiPlan::default()
    };
    let file = Scratch::new("multi-2area");
    write_multi(&file.0, &[area_a.clone(), area_b.clone()], &bcs, &plan);

    // Single-area load refuses multi-area cleanly; multi_area::load admits it.
    let single_err = ras2025::load(&file.0).unwrap_err();
    assert!(single_err.to_string().contains("2 2D flow areas"));

    let multi = multi_area::load(&file.0).unwrap();
    assert_eq!(multi.areas.len(), 2);
    assert_eq!(multi.areas[0].area, "AreaA");
    assert_eq!(multi.areas[1].area, "AreaB");
    assert_eq!(multi.areas[0].boundaries.len(), 1);
    assert_eq!(multi.areas[1].boundaries.len(), 2);

    let report = multi_area::run(&token(), &multi).unwrap();
    assert_eq!(report.areas.len(), 2);

    // AreaB matches official OUTLET reference to < 1e-5 ft (well inside 0.0001 ft) with 1 retry!
    let off_b = max_apart(&report.areas[1], &OFFICIAL_OUTLET);
    assert!(off_b < ONE_BIT, "AreaB vs official OUTLET: {off_b}");
    assert_eq!(report.areas[1].retries, 1);
    assert!(report.areas[1].ledger.outflow > 0.0);

    // Compare each area against solving it alone: 100% bitwise identical (no cross-contamination).
    let solo_a = ras2025::run(&token(), &multi.areas[0]).unwrap();
    let solo_b = ras2025::run(&token(), &multi.areas[1]).unwrap();
    assert_eq!(bits(&report.areas[0]), bits(&solo_a));
    assert_eq!(bits(&report.areas[1]), bits(&solo_b));
    assert!(report.areas[0].volume_error().abs() < 1e-14);
    assert!(report.areas[1].volume_error().abs() < 1e-14);
    assert!(report.total_volume_error().abs() < 1e-14);
}

#[test]
fn three_area_mixed_bcs_and_refinement_matches_official_and_threads_and_gpu() {
    // 3 areas with heterogeneous physics:
    // - AreaA: standard LTS with inflow
    // - AreaB: FINER case (triggers LTS refinement = 1, matches OFFICIAL_FINER < 1e-5 ft)
    // - AreaC: internal source line + area with NO perimeter BCs
    let area_a = AreaSpec::standard("AreaA", 0.0);
    let area_b = AreaSpec {
        name: "AreaB".into(),
        x0: 2000.0,
        y0: 0.0,
        depth: [0.6, 0.3, 0.05],
        velocity: 25.0,
        n: 0.04,
    };
    let area_c = AreaSpec {
        name: "AreaC".into(),
        x0: 4000.0,
        y0: 0.0,
        depth: [0.5, 0.5, 0.5],
        velocity: 0.0,
        n: 0.04,
    };
    let bcs = vec![
        BcSpec::Flow {
            name: "inA".into(),
            line: [-5.0, 90.0, -5.0, 150.0],
            flow: [120.0, 300.0],
        },
        BcSpec::Flow {
            name: "inB".into(),
            line: [1995.0, 90.0, 1995.0, 150.0],
            flow: [20.0, 40.0],
        },
        BcSpec::Flow {
            name: "srcC".into(),
            line: [4160.0, 120.0, 4260.0, 120.0],
            flow: [80.0, 160.0],
        },
    ];
    let plan = MultiPlan {
        base_step_s: 8,
        least_step: true,
        ..MultiPlan::default()
    };
    let file = Scratch::new("multi-3area");
    write_multi(&file.0, &[area_a, area_b, area_c], &bcs, &plan);
    let multi = multi_area::load(&file.0).unwrap();
    assert_eq!(multi.areas.len(), 3);

    let r1 = multi_area::run_on(&token(), &multi, 1).unwrap();
    let off_b = max_apart(&r1.areas[1], &OFFICIAL_FINER);
    assert!(off_b < ONE_BIT, "AreaB vs official FINER: {off_b}");
    assert_eq!(r1.areas[1].refined, 1);
    assert!(r1.areas[2].ledger.sources > 0.0);
    assert!(r1.total_volume_error().abs() < 1e-13);

    // 1 / 2 / 4 / 8 CPU threads produce the exact same bits.
    for threads in [2, 4, 8] {
        let rt = multi_area::run_on(&token(), &multi, threads).unwrap();
        same_multi(&format!("3area-cpu-{threads}t"), &r1, &rt);
    }

    // Standard 4s-base-step 2-area check against OFFICIAL_LTS on AreaA + no-BC AreaB.
    let lts_file = Scratch::new("multi-2area-lts-nobc");
    write_multi(
        &lts_file.0,
        &[
            AreaSpec::standard("AreaA", 0.0),
            AreaSpec::standard("AreaB", 2000.0),
        ],
        &[BcSpec::Flow {
            name: "inA".into(),
            line: [-5.0, 90.0, -5.0, 150.0],
            flow: [120.0, 300.0],
        }],
        &MultiPlan::default(),
    );
    let lts_multi = multi_area::load(&lts_file.0).unwrap();
    assert_eq!(lts_multi.areas[1].boundaries.len(), 0);
    let lts_r1 = multi_area::run(&token(), &lts_multi).unwrap();
    assert!(max_apart(&lts_r1.areas[0], &OFFICIAL_LTS) < ONE_BIT);
    assert!(lts_r1.areas[1].volume_error().abs() < 1e-14);

    // Warm-up multi-area check.
    let warm_file = Scratch::new("multi-2area-warmup");
    write_multi(
        &warm_file.0,
        &[
            AreaSpec::standard("AreaA", 0.0),
            AreaSpec::standard("AreaB", 2000.0),
        ],
        &[
            BcSpec::Flow {
                name: "inA".into(),
                line: [-5.0, 90.0, -5.0, 150.0],
                flow: [120.0, 300.0],
            },
            BcSpec::Flow {
                name: "inB".into(),
                line: [1995.0, 90.0, 1995.0, 150.0],
                flow: [240.0, 480.0],
            },
        ],
        &MultiPlan {
            warmup_s: 4,
            ..MultiPlan::default()
        },
    );
    let warm_multi = multi_area::load(&warm_file.0).unwrap();
    let warm_r1 = multi_area::run_on(&token(), &warm_multi, 1).unwrap();
    let warm_r4 = multi_area::run_on(&token(), &warm_multi, 4).unwrap();
    same_multi("2area-warmup-4t", &warm_r1, &warm_r4);
    assert!(warm_r1.areas[0].warm_up_steps > 0);
    assert!(warm_r1.areas[1].warm_up_steps > 0);

    // GPU host-ref (device -1) and CUDA device 0 (if present) match CPU bit-for-bit!
    if let Ok(lib) = Library::load() {
        for (label, prob, cpu_rep) in [
            ("3area", &multi, &r1),
            ("2area-nobc", &lts_multi, &lts_r1),
            ("2area-warmup", &warm_multi, &warm_r1),
        ] {
            let gpu_host = multi_area::run_gpu(&token(), prob, lib.clone(), -1).unwrap();
            same_multi(&format!("{label}-gpu-hostref"), cpu_rep, &gpu_host);
            if fast_unsteady_swe_mode2::ras2025::gpu::GpuEngine::new(lib.clone(), &prob.areas[0], 0)
                .is_ok()
            {
                let gpu_dev = multi_area::run_gpu(&token(), prob, lib.clone(), 0).unwrap();
                eprintln!("comparing {label} on CUDA device 0");
                same_multi(&format!("{label}-gpu-dev0"), cpu_rep, &gpu_dev);
            }
        }
    }
}

#[test]
fn single_area_output_hdf_is_byte_for_byte_identical() {
    let input = Scratch::new("multi-single-in");
    case::write(&input.0, &Case::new(true, true, 3, 0.0));

    let p_single = ras2025::load(&input.0).unwrap();
    let p_multi = multi_area::load(&input.0).unwrap();
    assert!(p_multi.is_single());

    let r_single = ras2025::run(&token(), &p_single).unwrap();
    let r_multi = multi_area::run(&token(), &p_multi).unwrap();
    assert_eq!(bits(&r_single), bits(&r_multi.areas[0]));

    let out_single = Scratch::new("multi-single-out-legacy");
    let out_multi = Scratch::new("multi-single-out-new");
    let prov = Mode2Provenance::new(&token(), "cpu");
    ras2025::output::write(&out_single.0, &p_single, &r_single, &prov).unwrap();
    multi_area::write(&out_multi.0, &p_multi, &r_multi, &prov).unwrap();

    assert_eq!(
        std::fs::read(&out_single.0).unwrap(),
        std::fs::read(&out_multi.0).unwrap(),
        "single-area output HDF must remain 100% byte-for-byte identical"
    );
}

#[test]
fn multi_area_output_hdf_reads_back_with_per_area_groups_and_ledgers() {
    let input = Scratch::new("multi-out-in");
    write_multi(
        &input.0,
        &[
            AreaSpec::standard("North", 0.0),
            AreaSpec::standard("South", 2000.0),
        ],
        &[
            BcSpec::Flow {
                name: "inN".into(),
                line: [-5.0, 90.0, -5.0, 150.0],
                flow: [120.0, 300.0],
            },
            BcSpec::Flow {
                name: "inS".into(),
                line: [1995.0, 90.0, 1995.0, 150.0],
                flow: [200.0, 400.0],
            },
        ],
        &MultiPlan::default(),
    );
    let p = multi_area::load(&input.0).unwrap();
    let r = multi_area::run(&token(), &p).unwrap();
    let out = Scratch::new("multi-out-h5");
    let prov = Mode2Provenance::new(&token(), "cpu");
    multi_area::write(&out.0, &p, &r, &prov).unwrap();

    // Never overwrites an existing output file.
    let written = std::fs::read(&out.0).unwrap();
    let err = multi_area::write(&out.0, &p, &r, &prov).unwrap_err();
    assert!(err.to_string().contains("refusing to overwrite"));
    assert_eq!(std::fs::read(&out.0).unwrap(), written);

    let h = H5::open(&out.0).unwrap();
    let root = h.attrs("").unwrap();
    assert_eq!(root["File Type"].as_text(), Some(FILE_TYPE));
    let said = read_provenance(&out.0).unwrap();
    assert_eq!(said["PhysicsMode"], "ras2025-explicit");
    assert_eq!(said["RegulatoryParityQualified"], "0");
    assert_eq!(said["Engine"], "cpu");
    assert_eq!(said["ReferenceSolverVersion"], "0.1.0.5048-dev");
    assert_eq!(said["Flow Area Count"], "2");
    assert_eq!(said["Flow Areas"], "North,South");
    assert_eq!(said["Units"], "US Customary");

    let (_, shared_time) = h.f64_array(&format!("{GROUP}/Time")).unwrap();
    assert_eq!(shared_time, r.areas[0].rows.time);

    for (area, rep) in p.areas.iter().zip(&r.areas) {
        let g = format!("{GROUP}/{}", area.area);
        let (_, t) = h.f64_array(&format!("{g}/Time")).unwrap();
        assert_eq!(t, rep.rows.time);
        for (name, rows) in [
            ("Cell Depth", &rep.rows.depth),
            ("Face Velocity", &rep.rows.velocity),
            ("Face Flow", &rep.rows.flow),
        ] {
            let (shape, values) = h.f32_array(&format!("{g}/{name}")).unwrap();
            assert_eq!(shape, [4, rows[0].len() as u64]);
            assert_eq!(values, rows.concat());
        }
        let attrs = h.attrs(&g).unwrap();
        assert_eq!(attrs["Flow Area"].as_text(), Some(area.area.as_str()));
        let first_f64 = |v: &fast_unsteady_bundle::hdf::Value| match v {
            fast_unsteady_bundle::hdf::Value::Float(x) => *x,
            fast_unsteady_bundle::hdf::Value::Floats(xs) => xs[0],
            other => panic!("expected float attr, got {other:?}"),
        };
        assert_eq!(first_f64(&attrs["End Volume"]), rep.end_volume);
        assert_eq!(first_f64(&attrs["Boundary Inflow"]), rep.ledger.inflow);
    }
}

#[test]
fn multi_area_refuses_inter_area_structures_ambiguous_lines_and_bad_names() {
    // 1. Inter-area structure / connection groups refused by name.
    for extra in [
        "Geometry/Structures",
        "Geometry/Connections",
        "Geometry/SA 2D Area Connections",
        "Geometry/2D Flow Areas/Connections",
    ] {
        let file = Scratch::new(&format!("multi-refuse-{}", extra.replace(['/', ' '], "_")));
        write_multi(
            &file.0,
            &[
                AreaSpec::standard("A", 0.0),
                AreaSpec::standard("B", 2000.0),
            ],
            &[],
            &MultiPlan {
                extra_group: Some(extra.to_string()),
                ..MultiPlan::default()
            },
        );
        let e = multi_area::load(&file.0).unwrap_err();
        assert_eq!(e.exit_code(), 3);
        assert!(e.to_string().contains(extra), "{extra}: {e}");
    }

    // 2. Duplicate area names refused.
    let dup = Scratch::new("multi-dup-name");
    write_multi(
        &dup.0,
        &[
            AreaSpec::standard("Same", 0.0),
            AreaSpec::standard("Same", 2000.0),
        ],
        &[],
        &MultiPlan::default(),
    );
    let e = multi_area::load(&dup.0).unwrap_err();
    assert_eq!(e.exit_code(), 3);
    assert!(e.to_string().contains("duplicate 2D flow area name"), "{e}");

    // 3. Straddling external BC line (one end near A, other end near B) refused.
    let straddle = Scratch::new("multi-straddle");
    write_multi(
        &straddle.0,
        &[
            AreaSpec::standard("AreaA", 0.0),
            AreaSpec::standard("AreaB", 2000.0),
        ],
        &[BcSpec::Flow {
            name: "cross".into(),
            line: [-5.0, 120.0, 1995.0, 120.0],
            flow: [100.0, 100.0],
        }],
        &MultiPlan::default(),
    );
    let e = multi_area::load(&straddle.0).unwrap_err();
    assert_eq!(e.exit_code(), 3);
    assert!(
        e.to_string()
            .contains("inter-area boundary lines are not modelled"),
        "{e}"
    );

    // 4. Internal line starting inside AreaA and ending inside AreaB refused.
    let internal_cross = Scratch::new("multi-internal-cross");
    write_multi(
        &internal_cross.0,
        &[
            AreaSpec::standard("AreaA", 0.0),
            AreaSpec::standard("AreaB", 2000.0),
        ],
        &[BcSpec::Flow {
            name: "bridge_src".into(),
            line: [200.0, 120.0, 2200.0, 120.0],
            flow: [100.0, 100.0],
        }],
        &MultiPlan::default(),
    );
    let e = multi_area::load(&internal_cross.0).unwrap_err();
    assert_eq!(e.exit_code(), 3);
    assert!(
        e.to_string()
            .contains("inter-area boundary lines are not modelled"),
        "{e}"
    );

    // 5. Equidistant line right between AreaA (x0=0, right edge x=500+0.2*y) and AreaB (x0=600,
    // left edge x=600+0.2*y) refused as ambiguous. Midline is x=550+0.2*y -> (568,90) to (580,150).
    let mid = Scratch::new("multi-equidistant");
    write_multi(
        &mid.0,
        &[
            AreaSpec::standard("AreaA", 0.0),
            AreaSpec::standard("AreaB", 600.0),
        ],
        &[BcSpec::Flow {
            name: "middle".into(),
            line: [568.0, 90.0, 580.0, 150.0],
            flow: [100.0, 100.0],
        }],
        &MultiPlan::default(),
    );
    let e = multi_area::load(&mid.0).unwrap_err();
    assert_eq!(e.exit_code(), 3);
    assert!(e.to_string().contains("equidistant between"), "{e}");

    // 6. Wrong opt-in token refused on both CPU and GPU before loading library.
    let ok_file = Scratch::new("multi-optin");
    write_multi(
        &ok_file.0,
        &[
            AreaSpec::standard("A", 0.0),
            AreaSpec::standard("B", 2000.0),
        ],
        &[],
        &MultiPlan::default(),
    );
    let mp: MultiProblem = multi_area::load(&ok_file.0).unwrap();
    let other = UnqualifiedMode2Token::i_accept_results_that_are_not_regulatory(PhysicsMode::SweSx);
    assert!(matches!(
        multi_area::run(&other, &mp).unwrap_err(),
        Mode2Error::NotOptedIn {
            mode: PhysicsMode::Ras2025Explicit
        }
    ));
    assert!(matches!(
        multi_area::run_on_device(&other, &mp, 0).unwrap_err(),
        Mode2Error::NotOptedIn {
            mode: PhysicsMode::Ras2025Explicit
        }
    ));
}

#[test]
fn independent_areas_share_rain_and_only_the_owner_gets_the_barrels_and_stage() {
    let mut file = multi_file(
        &[
            AreaSpec::standard("West", 0.0),
            AreaSpec::standard("East", 2000.0),
        ],
        &[BcSpec::Stage {
            name: "outlet".into(),
            line: [505.0, 5.0, 551.0, 235.0],
            stages: [106.0, 96.0],
        }],
        &MultiPlan::default(),
    );
    let (_, plan) = file
        .group_attrs
        .iter_mut()
        .find(|(path, _)| path == PLAN)
        .unwrap();
    plan.retain(|a| a.name != "Use Diffusion" && a.name != "LTS Levels");
    plan.extend([
        Attr::text("LTS Levels", "GlobalStepping"),
        attr_i32("Use Diffusion", 1),
        Attr::text("Turbulence Model", "Smagorinsky"),
        f64_attr("Base Eddy Viscosity", 2.0),
        f64_attr("Longitudinal Mixing Coefficient", 0.3),
        f64_attr("Transverse Mixing Coefficient", 0.1),
        f64_attr("Smagorinsky Mixing Coefficient", 0.05),
    ]);
    file.group_attrs.push((
        case::RAIN.into(),
        vec![
            attr_i32("Enabled", 1),
            Attr::text("Spatial Data Type", "Constant"),
            f64_attr("Constant", 60.0),
            f64_attr("Ratio", 1.0),
        ],
    ));
    file.datasets.extend(case::culverts(&case::pipes()));
    let input = Scratch::new("all-features");
    fast_unsteady_h5::write_new(&file, &input.0).unwrap();
    let problem = multi_area::load(&input.0).unwrap();
    let west = &problem.areas[0];
    assert_eq!(west.culverts.len(), 3);
    assert_eq!(west.boundaries.len(), 1);
    assert!(problem.areas[1].boundaries.is_empty() && problem.areas[1].culverts.is_empty());
    assert!(
        problem
            .areas
            .iter()
            .all(|p| p.rain.is_some() && p.plan.global && p.plan.mixing.is_some())
    );
    let cpu = multi_area::run(&token(), &problem).unwrap();
    assert!(cpu.areas.iter().all(|r| r.ledger.rain > 0.0));
    assert!(cpu.total_volume_error().abs() < 1e-12);
    for (p, report) in problem.areas.iter().zip(&cpu.areas) {
        assert_eq!(
            bits(report),
            bits(&ras2025::run_on(&token(), p, 4).unwrap())
        );
    }
    let out = Scratch::new("all-features-written");
    multi_area::write(
        &out.0,
        &problem,
        &cpu,
        &Mode2Provenance::new(&token(), "cpu"),
    )
    .unwrap();
    let h = H5::open(&out.0).unwrap();
    assert!(h.exists(&format!("{GROUP}/West/Culvert Flow")).unwrap());
    assert!(!h.exists(&format!("{GROUP}/East/Culvert Flow")).unwrap());
    assert_eq!(
        read_provenance(&out.0).unwrap()["Rain"],
        cpu.total_ledger().rain.to_string()
    );
    if let Ok(lib) = Library::load() {
        let host = multi_area::run_gpu(&token(), &problem, lib.clone(), -1).unwrap();
        same_multi("combined host", &cpu, &host);
        if ras2025::gpu::GpuEngine::new(lib.clone(), west, 0).is_ok() {
            let gpu = multi_area::run_gpu(&token(), &problem, lib, 0).unwrap();
            same_multi("combined CUDA", &cpu, &gpu);
            eprintln!("compared all features together on CUDA device 0");
        }
    }
}
