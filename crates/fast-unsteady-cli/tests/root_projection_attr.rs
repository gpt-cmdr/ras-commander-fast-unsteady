//! Regression tests verifying root HDF5 `Projection` attribute preservation across EVERY
//! `fast-unsteady` output path:
//! - `--output-profile full` (1D & 2D)
//! - `--output-profile fim-slim` (embedded minimal geometry & `--shared-geometry` external link)
//! - `--output-profile fim-slim-full-geom`
//! - `--output-profile envelope-only` (standalone & `--shared-geometry` external link)
//! - `solve-ensemble --campaign-pack` (embedded minimal geometry & `--shared-geometry`)
//! - `strip-results`
//! - AND confirming inputs without `Projection` emit no `Projection` attribute (preserving
//!   bitwise identity on existing fixtures).

#[cfg(feature = "faer")]
#[path = "common/channel.rs"]
mod channel;
mod common;

#[cfg(feature = "faer")]
use channel::{Scratch, plan, text, wave, write_plan};
use fast_unsteady_h5::build::{
    attr_f32, attr_i32, attr_str, compound_strings_dataset, f32_dataset,
};
use fast_unsteady_h5::image::read_open_root_attributes;
use fast_unsteady_h5::{Attr, File, H5Type, Values, write_new};
use std::path::{Path, PathBuf};

/// Realistic 569-byte public EPSG:2277 WKT1 CRS string (>512 bytes, standard public projection).
const PUBLIC_EPSG_2277_WKT1: &str = r#"PROJCS["NAD83 / Texas Central (ftUS)",GEOGCS["NAD83",DATUM["North_American_Datum_1983",SPHEROID["GRS 1980",6378137,298.257222101,AUTHORITY["EPSG","7019"]],AUTHORITY["EPSG","6269"]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4269"]],PROJECTION["Lambert_Conformal_Conic_2SP"],PARAMETER["latitude_of_origin",29.6666666666667],PARAMETER["central_meridian",-100.333333333333],PARAMETER["standard_parallel_1",31.8833333333333],PARAMETER["standard_parallel_2",30.1166666666667],PARAMETER["false_easting",2296583.333],PARAMETER["false_northing",9842500],UNIT["US survey foot",0.304800609601219,AUTHORITY["EPSG","9003"]],AXIS["Easting",EAST],AXIS["Northing",NORTH],AUTHORITY["EPSG","2277"]]"#;

/// Fixed-length NUL-padded ASCII string attribute (`H5T_STR_NULLPAD`), matching HEC-RAS native
/// root attribute encoding (`|S<N>`, `pad=1`, `cset=0`, scalar dataspace).
fn hecras_nullpad_str_attr(name: &str, value: &str) -> Attr {
    let width = value.len() as u32;
    let mut message = Vec::with_capacity(8);
    message.push(3 | (1 << 4));
    message.extend_from_slice(&[1, 0, 0]);
    message.extend_from_slice(&width.to_le_bytes());
    Attr {
        name: name.into(),
        dtype: H5Type::Encoded { message, width },
        shape: None,
        values: Values::Bytes(value.as_bytes().to_vec()),
    }
}

fn read_root_attrs(path: &Path) -> Vec<Attr> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let h5 = hdf5_reader::Hdf5File::from_vec(bytes).unwrap();
    read_open_root_attributes(&h5).unwrap()
}

fn assert_projection_exact(path: &Path, expected_wkt: &str, label: &str) {
    let attrs = read_root_attrs(path);
    let proj = attrs
        .iter()
        .find(|a| a.name == "Projection")
        .unwrap_or_else(|| {
            panic!(
                "{label} ({}): missing root Projection attribute; got {:?}",
                path.display(),
                attrs.iter().map(|a| a.name.as_str()).collect::<Vec<_>>()
            )
        });
    assert_eq!(proj.shape, None, "{label}: scalar dataspace");
    match &proj.dtype {
        H5Type::Encoded { message, width } => {
            assert_eq!(*width as usize, expected_wkt.len(), "{label}: dtype width");
            assert_eq!(message[0], 3 | (1 << 4), "{label}: string class v1");
            assert_eq!(message[1], 1, "{label}: H5T_STR_NULLPAD preserved");
        }
        other => panic!("{label}: unexpected dtype {other:?}"),
    }
    match &proj.values {
        Values::Bytes(b) => {
            assert_eq!(b.as_slice(), expected_wkt.as_bytes(), "{label}: WKT bytes");
        }
        other => panic!("{label}: unexpected values {other:?}"),
    }
    for required in ["File Type", "File Version", "Units System"] {
        assert!(
            attrs.iter().any(|a| a.name == required),
            "{label}: missing standard root attr {required}"
        );
    }
}

fn assert_no_projection(path: &Path, label: &str) {
    let attrs = read_root_attrs(path);
    assert!(
        !attrs.iter().any(|a| a.name == "Projection"),
        "{label} ({}): unexpectedly added Projection attribute",
        path.display()
    );
    for required in ["File Type", "File Version", "Units System"] {
        assert!(
            attrs.iter().any(|a| a.name == required),
            "{label}: missing standard root attr {required}"
        );
    }
}

fn run_cli(args: &[&str]) {
    let done = common::cli()
        .args(args)
        .env_remove("FAST_UNSTEADY_STAGE_DIR")
        .output()
        .expect("start fast-unsteady");
    assert!(
        matches!(done.status.code(), Some(0 | 4)),
        "command {args:?} failed (code {:?}):\nstdout: {}\nstderr: {}",
        done.status.code(),
        String::from_utf8_lossy(&done.stdout),
        String::from_utf8_lossy(&done.stderr)
    );
}

/// Minimal valid 1D FD bundle (for `--placeholder`, exercising the 1D `--output-profile full`
/// HDF5 writer path).
fn write_1d_bundle(dir: &Path, with_projection: bool) -> PathBuf {
    const RELEASE: &str = "HEC-RAS 7.0.2 October 2026";
    std::fs::create_dir_all(dir).unwrap();
    let mut attrs = vec![
        hecras_nullpad_str_attr("File Type", "HEC-RAS Results"),
        hecras_nullpad_str_attr("File Version", RELEASE),
        hecras_nullpad_str_attr("Units System", "US Customary"),
    ];
    if with_projection {
        attrs.insert(
            2,
            hecras_nullpad_str_attr("Projection", PUBLIC_EPSG_2277_WKT1),
        );
    }
    let mut file = File {
        attrs,
        ..File::default()
    };
    file.group_attrs.push((
        "Plan Data/Plan Information".into(),
        vec![
            attr_str("Plan Name", "OneD"),
            attr_str("Plan ShortID", "ONED"),
            attr_str("Geometry Filename", "OneD.g01"),
            attr_str("Simulation Start Time", "01Jan2020 00:00:00"),
            attr_str("Simulation End Time", "01Jan2020 01:00:00"),
            attr_str("Computation Time Step Base", "10MIN"),
            attr_str("Base Output Interval", "10MIN"),
        ],
    ));
    file.group_attrs.push((
        "Plan Data/Plan Parameters".into(),
        vec![
            attr_str("1D Methodology", "Finite Difference"),
            attr_f32("1D Theta", 1.0),
            attr_i32("1D Cores", 1),
            attr_i32("1D-2D Number of Warmup Steps", 0),
        ],
    ));
    file.group_attrs.push((
        "Geometry".into(),
        vec![attr_str("Complete Geometry", "True")],
    ));
    file.group_attrs
        .push(("Geometry/GeomPreprocess".into(), Vec::new()));
    file.group_attrs.push((
        "Event Conditions".into(),
        vec![attr_str("Completed Successfully", "True")],
    ));
    file.group_attrs.push((
        "Event Conditions/Unsteady/Initial Conditions".into(),
        vec![attr_str("Startup Mode", "Computed")],
    ));
    file.datasets.push(compound_strings_dataset(
        "Geometry/Cross Sections/Attributes",
        &[("River", 16), ("Reach", 16), ("RS", 8), ("Name", 16)],
        &[
            vec!["River".into(), "Reach".into(), "200".into(), String::new()],
            vec!["River".into(), "Reach".into(), "100".into(), String::new()],
        ],
    ));
    file.datasets.push(f32_dataset(
        "Event Conditions/Unsteady/Boundary Conditions/Flow Hydrographs/XS 200",
        &[2, 2],
        &[0.0, 100.0, 1.0, 100.0],
        Vec::new(),
    ));
    let hdf = dir.join("OneD.p01.tmp.hdf");
    write_new(&file, &hdf).unwrap();
    let b01 = format!(
        "{RELEASE}\r\nInitial Conditions Flow Information\r\n1\r\n\
         Flow and Seasonal Roughness Flag (plan)\r\nF F\r\n2 0 0\r\n3.1E+38\r\n1 1 0 0\r\n\
         Project Title, Plan Title and Plan ShortID\r\nOneD\r\nOneD\r\nONED\r\n\
         Job Control Information\r\n  Computation Interval  = 10MIN\r\n\
         \x20 Instantaneous Profile = 10MIN\r\n  Hydrograph Interval   = 10MIN\r\n"
    );
    std::fs::write(dir.join("OneD.b01"), b01).unwrap();
    std::fs::write(
        dir.join("OneD.x01"),
        format!("{RELEASE}\r\nSection - Arrays Sizes\r\nONED\r\n 1 2\r\n"),
    )
    .unwrap();
    hdf
}

#[cfg(feature = "faer")]
#[test]
fn root_projection_preserved_across_all_2d_profiles_campaign_pack_and_strip() {
    let scratch = Scratch::new("root-projection-2d");
    let mut plan_with_proj = plan(&wave(500.0));
    plan_with_proj
        .attrs
        .push(hecras_nullpad_str_attr("Projection", PUBLIC_EPSG_2277_WKT1));
    let input = write_plan(&scratch.path("with_proj"), &plan_with_proj);
    let shared_geom = scratch.path("shared_geom.hdf");
    std::fs::copy(&input, &shared_geom).unwrap();

    // 1. --output-profile full
    let out_full = scratch.path("out_full.hdf");
    run_cli(&[
        "solve",
        text(&input),
        "--out",
        text(&out_full),
        "--solver",
        "faer",
        "--output-profile",
        "full",
    ]);
    assert_projection_exact(&out_full, PUBLIC_EPSG_2277_WKT1, "2d full");

    // 2. --output-profile fim-slim (embedded minimal geometry)
    let out_slim = scratch.path("out_slim.hdf");
    run_cli(&[
        "solve",
        text(&input),
        "--out",
        text(&out_slim),
        "--solver",
        "faer",
        "--output-profile",
        "fim-slim",
    ]);
    assert_projection_exact(&out_slim, PUBLIC_EPSG_2277_WKT1, "2d fim-slim");

    // 3. --output-profile fim-slim --shared-geometry
    let out_slim_ext = scratch.path("out_slim_ext.hdf");
    run_cli(&[
        "solve",
        text(&input),
        "--out",
        text(&out_slim_ext),
        "--solver",
        "faer",
        "--output-profile",
        "fim-slim",
        "--shared-geometry",
        "shared_geom.hdf",
    ]);
    assert_projection_exact(
        &out_slim_ext,
        PUBLIC_EPSG_2277_WKT1,
        "2d fim-slim --shared-geometry",
    );

    // 4. --output-profile fim-slim-full-geom
    let out_slim_full = scratch.path("out_slim_full.hdf");
    run_cli(&[
        "solve",
        text(&input),
        "--out",
        text(&out_slim_full),
        "--solver",
        "faer",
        "--output-profile",
        "fim-slim-full-geom",
    ]);
    assert_projection_exact(
        &out_slim_full,
        PUBLIC_EPSG_2277_WKT1,
        "2d fim-slim-full-geom",
    );

    // 5. --output-profile envelope-only
    let out_env = scratch.path("out_env.hdf");
    run_cli(&[
        "solve",
        text(&input),
        "--out",
        text(&out_env),
        "--solver",
        "faer",
        "--output-profile",
        "envelope-only",
    ]);
    assert_projection_exact(&out_env, PUBLIC_EPSG_2277_WKT1, "2d envelope-only");

    // 6. --output-profile envelope-only --shared-geometry
    let out_env_ext = scratch.path("out_env_ext.hdf");
    run_cli(&[
        "solve",
        text(&input),
        "--out",
        text(&out_env_ext),
        "--solver",
        "faer",
        "--output-profile",
        "envelope-only",
        "--shared-geometry",
        "shared_geom.hdf",
    ]);
    assert_projection_exact(
        &out_env_ext,
        PUBLIC_EPSG_2277_WKT1,
        "2d envelope-only --shared-geometry",
    );

    // 7. solve-ensemble --campaign-pack (embedded minimal geometry)
    let pack_dir = scratch.path("pack_emb");
    let pack_emb = pack_dir.join("campaign.h5");
    run_cli(&[
        "solve-ensemble",
        text(&input),
        "--rain-scales",
        "1.0,1.2",
        "--out-dir",
        text(&pack_dir),
        "--solver",
        "faer",
        "--campaign-pack",
        text(&pack_emb),
    ]);
    assert_projection_exact(&pack_emb, PUBLIC_EPSG_2277_WKT1, "campaign-pack embedded");

    // 8. solve-ensemble --campaign-pack --shared-geometry (external link)
    let pack_ext_dir = scratch.path("pack_ext");
    std::fs::create_dir_all(&pack_ext_dir).unwrap();
    std::fs::copy(&input, pack_ext_dir.join("shared_geom.hdf")).unwrap();
    let pack_ext = pack_ext_dir.join("campaign.h5");
    run_cli(&[
        "solve-ensemble",
        text(&input),
        "--rain-scales",
        "1.0,1.2",
        "--out-dir",
        text(&pack_ext_dir),
        "--solver",
        "faer",
        "--campaign-pack",
        text(&pack_ext),
        "--shared-geometry",
        "shared_geom.hdf",
    ]);
    assert_projection_exact(
        &pack_ext,
        PUBLIC_EPSG_2277_WKT1,
        "campaign-pack external-link",
    );

    // 9. strip-results preserves Projection
    let stripped = scratch.path("stripped.hdf");
    run_cli(&["strip-results", text(&out_full), text(&stripped)]);
    assert_projection_exact(&stripped, PUBLIC_EPSG_2277_WKT1, "strip-results");
}

#[test]
fn root_projection_preserved_for_1d_full_and_strip_results() {
    let dir = std::env::temp_dir().join(format!("fu-proj-1d-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1D with Projection
    let one_d_with = write_1d_bundle(&dir.join("1d_with"), true);
    let one_d_with_out = dir.join("1d_with_out.hdf");
    run_cli(&[
        "solve",
        one_d_with.to_str().unwrap(),
        "--out",
        one_d_with_out.to_str().unwrap(),
        "--placeholder",
    ]);
    assert_projection_exact(&one_d_with_out, PUBLIC_EPSG_2277_WKT1, "1d full");

    // strip-results preserves Projection
    let stripped = dir.join("1d_stripped.hdf");
    run_cli(&[
        "strip-results",
        one_d_with_out.to_str().unwrap(),
        stripped.to_str().unwrap(),
    ]);
    assert_projection_exact(&stripped, PUBLIC_EPSG_2277_WKT1, "1d strip-results");

    // 1D without Projection
    let one_d_without = write_1d_bundle(&dir.join("1d_without"), false);
    let one_d_without_out = dir.join("1d_without_out.hdf");
    run_cli(&[
        "solve",
        one_d_without.to_str().unwrap(),
        "--out",
        one_d_without_out.to_str().unwrap(),
        "--placeholder",
    ]);
    assert_no_projection(&one_d_without_out, "1d full without Projection");

    std::fs::remove_dir_all(&dir).unwrap();
}

#[cfg(feature = "faer")]
#[test]
fn root_projection_absent_for_2d_when_input_has_none_and_per_plan_in_multi_bundle() {
    let scratch = Scratch::new("root-projection-2d-absent");

    // 2D without Projection across all output profiles + campaign pack
    let no_proj_plan = plan(&wave(500.0));
    let input_no_proj = write_plan(&scratch.path("2d_no_proj"), &no_proj_plan);
    for profile in ["full", "fim-slim", "fim-slim-full-geom", "envelope-only"] {
        let out = scratch.path(&format!("2d_no_proj_{profile}.hdf"));
        run_cli(&[
            "solve",
            text(&input_no_proj),
            "--out",
            text(&out),
            "--solver",
            "faer",
            "--output-profile",
            profile,
        ]);
        assert_no_projection(&out, &format!("2d {profile} without Projection"));
    }
    let pack_dir = scratch.path("pack_no_proj");
    let pack_path = pack_dir.join("campaign.h5");
    run_cli(&[
        "solve-ensemble",
        text(&input_no_proj),
        "--rain-scales",
        "1.0,1.2",
        "--out-dir",
        text(&pack_dir),
        "--solver",
        "faer",
        "--campaign-pack",
        text(&pack_path),
    ]);
    assert_no_projection(&pack_path, "campaign-pack without Projection");

    // Multi-bundle fim-slim ensemble where plans share Geometry but differ in root Projection:
    // each storm must carry its own input plan's root attributes.
    let mut with_proj_plan = plan(&wave(400.0));
    with_proj_plan
        .attrs
        .push(hecras_nullpad_str_attr("Projection", PUBLIC_EPSG_2277_WKT1));
    let input_with_proj = write_plan(&scratch.path("2d_bundle_with_proj"), &with_proj_plan);
    let multi_dir = scratch.path("multi_fim_slim");
    let bundles = format!("{},{}", text(&input_no_proj), text(&input_with_proj));
    run_cli(&[
        "solve-ensemble",
        "--bundles",
        &bundles,
        "--out-dir",
        text(&multi_dir),
        "--solver",
        "faer",
        "--output-profile",
        "fim-slim",
    ]);
    assert_no_projection(&multi_dir.join("storm-0.hdf"), "multi-bundle storm 0");
    assert_projection_exact(
        &multi_dir.join("storm-1.hdf"),
        PUBLIC_EPSG_2277_WKT1,
        "multi-bundle storm 1",
    );
}
