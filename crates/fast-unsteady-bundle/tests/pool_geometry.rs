//! Plans on one mesh share geometry values in a pool that shares geometry.
//!
//! Two scratch bundles are built from nothing but group, attribute and dataset names: the same
//! `Geometry` group under different plan forcing, and then a `Geometry` group that differs in one
//! value. Then plans compiled from one geometry at different times, and plans that differ in an
//! attribute other than those times. No retained project data is read.

use fast_unsteady_bundle::Bundle;
use fast_unsteady_bundle::pool::Pool;
use fast_unsteady_h5::build::{attr_f32, attr_i32, attr_str, f32_dataset};
use fast_unsteady_h5::{File, write_new};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const RELEASE: &str = "HEC-RAS 7.0.2 October 2026";
const SHORT_ID: &str = "SYNTH";

/// A scratch folder removed when the test ends, pass or fail.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("fu-pool-geometry-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create scratch folder");
        Self(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A plan whose `Geometry` group holds one area table (`cells`) and whose event holds one
/// boundary table (`flow`).
fn plan(cells: &[f32], flow: &[f32]) -> File {
    let mut file = File {
        attrs: vec![
            attr_str("File Type", "HEC-RAS Results"),
            attr_str("File Version", RELEASE),
            attr_str("Units System", "US Customary"),
        ],
        ..Default::default()
    };
    file.group_attrs.push((
        "Plan Data/Plan Information".into(),
        vec![
            attr_str("Plan Name", "Synthetic"),
            attr_str("Plan ShortID", SHORT_ID),
            attr_str("Geometry Filename", "Synth.g01"),
            attr_str("Simulation Start Time", "01JAN2020 00:00:00"),
            attr_str("Simulation End Time", "01JAN2020 06:00:00"),
            attr_str("Computation Time Step Base", "1MIN"),
            attr_str("Base Output Interval", "1HOUR"),
        ],
    ));
    file.group_attrs.push((
        "Plan Data/Plan Parameters".into(),
        vec![
            attr_str("1D Methodology", "Finite Difference"),
            attr_f32("1D Theta", 1.0),
            attr_i32("1D Cores", 1),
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
    file.datasets.push(f32_dataset(
        "Geometry/Synthetic Area/Cells",
        &[cells.len() as u64 / 2, 2],
        cells,
        vec![attr_str("Area", "Area 1")],
    ));
    file.datasets.push(f32_dataset(
        "Event Conditions/Unsteady/Boundary Conditions/Flow Hydrographs/Reach: Synthetic",
        &[flow.len() as u64 / 2, 2],
        flow,
        vec![attr_str("Data Type", "INST-VAL")],
    ));
    file
}

/// Writes the plan HDF and its two sidecars into `dir`.
fn write_bundle(dir: &Path, file: &File) -> PathBuf {
    std::fs::create_dir_all(dir).expect("create bundle folder");
    let hdf = dir.join("Synth.p01.tmp.hdf");
    write_new(file, &hdf).expect("write scratch HDF");
    std::fs::write(
        dir.join("Synth.b01"),
        format!(
            "{RELEASE}\r\nInitial Conditions Flow Information\r\n1\r\n\
             Project Title, Plan Title and Plan ShortID\r\nSynth\r\nSynthetic\r\n{SHORT_ID}\r\n"
        ),
    )
    .expect("write b01");
    std::fs::write(
        dir.join("Synth.x01"),
        format!("{RELEASE}\r\nSection - Arrays Sizes\r\n{SHORT_ID}\r\n 1 2\r\n"),
    )
    .expect("write x01");
    hdf
}

const CELLS: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
const FLOW: [f32; 4] = [0.0, 10.0, 1.0, 20.0];

/// `plan(cells, FLOW)` with HEC-RAS compile stamps `time` on its `Geometry` group and area group
/// (as GalIsWGalBay's AEP plans carry them), and a `Title`.
fn compiled(time: &str, title: &str, cells: &[f32]) -> File {
    let mut file = plan(cells, &FLOW);
    let stamp = time.to_uppercase();
    for (path, attrs) in &mut file.group_attrs {
        if path == "Geometry" {
            attrs.push(attr_str("Geometry Time", time));
            attrs.push(attr_str("Title", title));
        }
    }
    file.group_attrs.push((
        "Geometry/Synthetic Area".into(),
        vec![
            attr_str("Data Date", time),
            attr_str("Land Cover Date Last Modified", &stamp),
            attr_str("Land Cover File Date", &stamp),
            attr_str("Property Tables Last Computed", &stamp),
            attr_str("Terrain File Date", &stamp),
        ],
    ));
    file
}

#[test]
fn plans_on_one_mesh_share_geometry_values_and_keep_their_own() {
    let scratch = Scratch::new("same");
    let storm_a = write_bundle(&scratch.0.join("a"), &plan(&CELLS, &[0.0, 10.0, 1.0, 20.0]));
    let storm_b = write_bundle(&scratch.0.join("b"), &plan(&CELLS, &[0.0, 30.0, 1.0, 90.0]));
    for sharing in [true, false] {
        let pool = if sharing {
            Pool::sharing_geometry()
        } else {
            Pool::new()
        };
        let _entered = pool.enter();
        let a = Bundle::open_shared(&storm_a, None).expect("open a");
        let b = Bundle::open_shared(&storm_b, None).expect("open b");
        assert!(!Arc::ptr_eq(&a, &b));
        assert_eq!(a.shares_geometry_with(&b), sharing);
        let mesh = |x: &Bundle| {
            x.shared_geometry::<u64, String>("mesh", || Ok(x.instance()))
                .unwrap()
        };
        assert_eq!(Arc::ptr_eq(&mesh(&a), &mesh(&b)), sharing);
        let own = |x: &Bundle| x.shared::<u64, String>("own", || Ok(x.instance())).unwrap();
        assert!(
            !Arc::ptr_eq(&own(&a), &own(&b)),
            "forcing values stay per plan"
        );
        let stats = pool.stats();
        assert_eq!(stats.geometries, u64::from(sharing));
        assert_eq!((stats.bundles_opened, stats.bundles_reused), (2, 0));
        assert_eq!(a.h5.difference(&b.h5, "Geometry"), Ok(None));
        assert!(
            a.h5.difference(&b.h5, "Event Conditions")
                .unwrap()
                .unwrap()
                .contains("values differ")
        );
    }
}

#[test]
fn a_plan_on_another_mesh_gets_its_own_geometry_values() {
    let scratch = Scratch::new("other");
    let flow = [0.0, 10.0, 1.0, 20.0];
    let first = write_bundle(&scratch.0.join("a"), &plan(&CELLS, &flow));
    let other = write_bundle(&scratch.0.join("b"), &plan(&[1.0, 2.0, 3.0, 4.5], &flow));
    let pool = Pool::sharing_geometry();
    let _entered = pool.enter();
    let a = Bundle::open_shared(&first, None).expect("open a");
    let b = Bundle::open_shared(&other, None).expect("open b");
    assert!(!a.shares_geometry_with(&b));
    assert_eq!(pool.stats().geometries, 2);
    assert_eq!(
        a.h5.difference(&b.h5, "Geometry"),
        Ok(Some(
            "Geometry/Synthetic Area/Cells: values differ".to_owned()
        ))
    );
    // Reopening a plan gives the bundle the pool holds, and a third copy of the first mesh joins
    // its group.
    let again = write_bundle(&scratch.0.join("c"), &plan(&CELLS, &[0.0, 1.0, 1.0, 2.0]));
    let c = Bundle::open_shared(&again, None).expect("open c");
    assert!(c.shares_geometry_with(&a) && !c.shares_geometry_with(&b));
    assert!(Arc::ptr_eq(&a, &Bundle::open_shared(&first, None).unwrap()));
    assert_eq!(pool.stats().geometries, 2);
}

#[test]
fn plans_compiled_at_different_times_are_on_one_mesh() {
    let scratch = Scratch::new("stamps");
    let bundle = |name: &str, file: &File| write_bundle(&scratch.0.join(name), file);
    let first = bundle("a", &compiled("22Dec2026 01:51:21", "Synth", &CELLS));
    let later = bundle("b", &compiled("22Dec2026 02:01:49", "Synth", &CELLS));
    let titled = bundle("c", &compiled("22Dec2026 02:01:49", "Other", &CELLS));
    let not_a_time = bundle("d", &compiled("Synth.g01", "Synth", &CELLS));
    let moved = bundle(
        "e",
        &compiled("22Dec2026 02:01:49", "Synth", &[1.0, 2.0, 3.0, 4.5]),
    );
    let pool = Pool::sharing_geometry();
    let _entered = pool.enter();
    let open = |hdf: &Path| Bundle::open_shared(hdf, None).expect("open");
    let (a, b, c, d, e) = (
        open(&first),
        open(&later),
        open(&titled),
        open(&not_a_time),
        open(&moved),
    );
    // The compile times alone differ: one mesh, one copy of its values.
    assert_eq!(
        a.h5.difference(&b.h5, "Geometry"),
        Ok(Some("Geometry: attributes differ".to_owned())),
        "the strict comparison still sees the times"
    );
    assert_eq!(a.h5.mesh_difference(&b.h5, "Geometry"), Ok(None));
    assert!(a.shares_geometry_with(&b));
    let mesh = |x: &Bundle| {
        x.shared_geometry::<u64, String>("mesh", || Ok(x.instance()))
            .unwrap()
    };
    assert!(Arc::ptr_eq(&mesh(&a), &mesh(&b)));
    // Any other attribute, a stamp that holds no time, or a dataset keeps the plans apart.
    for (other, why) in [
        (&c, "Geometry: attributes differ"),
        (&d, "Geometry: attributes differ"),
        (&e, "Geometry/Synthetic Area/Cells: values differ"),
    ] {
        assert_eq!(
            a.h5.mesh_difference(&other.h5, "Geometry"),
            Ok(Some(why.to_owned()))
        );
        assert!(!a.shares_geometry_with(other));
    }
    assert_eq!(pool.stats().geometries, 4);
}

/// The byte record of a group ([`fast_unsteady_bundle::hdf::H5::canonical`]) is equal exactly
/// where the comparison finds no difference, and leaves out only what the caller names.
#[test]
fn a_group_record_changes_with_every_value_and_attribute_it_holds() {
    let scratch = Scratch::new("canonical");
    let record = |file: &File, name: &str, skip: &dyn Fn(&str, Option<&str>) -> bool| {
        let path = scratch.0.join(name);
        write_new(file, &path).expect("write plan");
        let h5 = fast_unsteady_bundle::hdf::H5::open(&path).expect("open plan");
        let mut out = Vec::new();
        for root in ["Plan Data", "Event Conditions", "Absent"] {
            h5.canonical(root, skip, &mut out).expect("record");
        }
        out
    };
    let all = |_: &str, _: Option<&str>| false;
    let base = record(&plan(&[1.0, 2.0], &[3.0, 4.0]), "a.hdf", &all);
    // Another mesh is outside the recorded groups.
    let mesh = record(&plan(&[1.0, 5.0], &[3.0, 4.0]), "b.hdf", &all);
    assert_eq!(base, mesh);
    let flow = plan(&[1.0, 2.0], &[3.0, 5.0]);
    assert_ne!(base, record(&flow, "c.hdf", &all));
    let mut titled = plan(&[1.0, 2.0], &[3.0, 4.0]);
    titled.group_attrs[0].1[0] = attr_str("Plan Name", "Renamed..");
    assert_ne!(base, record(&titled, "d.hdf", &all));

    let labels = |_: &str, name: Option<&str>| name == Some("Plan Name");
    let base = record(&plan(&[1.0, 2.0], &[3.0, 4.0]), "e.hdf", &labels);
    assert_eq!(base, record(&titled, "f.hdf", &labels));
    assert_ne!(base, record(&flow, "g.hdf", &labels));
    let events = |path: &str, name: Option<&str>| name.is_none() && path == "Event Conditions";
    let base = record(&plan(&[1.0, 2.0], &[3.0, 4.0]), "h.hdf", &events);
    assert_eq!(base, record(&flow, "i.hdf", &events));
}

#[test]
fn topology_excludes_only_storm_inputs_and_keeps_exact_geometry_separate() {
    let scratch = Scratch::new("topology");
    let pool = Pool::sharing_geometry();
    let _entered = pool.enter();
    let open = |name: &str, file: &File| {
        Bundle::open_shared(&write_bundle(&scratch.0.join(name), file), None).unwrap()
    };
    let path = "Geometry/2D Flow Areas/Basin/Faces Area Elevation Values";
    let mut file = plan(&CELLS, &FLOW);
    file.datasets.push(f32_dataset(
        path,
        &[2, 4],
        &[0., 0., 0., 0.02, 5., 8., 4., 0.05],
        vec![],
    ));
    let first = open("first", &file);
    let mut storm = file.clone();
    storm.datasets.last_mut().unwrap().data[28..32].copy_from_slice(&0.08_f32.to_le_bytes());
    let rough = open("rough", &storm);
    for group in [
        "Geometry/Infiltration",
        "Geometry/Land Cover (Manning's n)",
        "Geometry/2D Flow Areas/Basin/Infiltration",
        "Geometry/2D Flow Areas/Basin/Percent Impervious",
    ] {
        storm.datasets.push(f32_dataset(
            &format!("{group}/Values"),
            &[1],
            &[89.],
            vec![],
        ));
    }
    let wet = open("wet", &storm);
    let copy = open("copy", &storm);
    let mesh = |b: &Bundle| {
        b.shared_topology::<_, String>("value", || Ok(b.instance()))
            .unwrap()
    };
    let exact = |b: &Bundle| {
        b.shared_geometry::<_, String>("value", || Ok(b.instance()))
            .unwrap()
    };
    for b in [&rough, &wet, &copy] {
        assert!(b.shares_topology_with(&first));
        assert!(Arc::ptr_eq(&mesh(b), &mesh(&first)));
        assert!(!b.shares_geometry_with(&first));
        assert!(!Arc::ptr_eq(&exact(b), &exact(&first)));
        assert_ne!(b.geometry_id(), first.geometry_id());
        assert_eq!(b.h5.topology_difference(&first.h5, "/Geometry"), Ok(None));
        assert!(
            b.h5.mesh_difference(&first.h5, "Geometry")
                .unwrap()
                .is_some()
        );
    }
    assert_ne!(rough.geometry_id(), wet.geometry_id());
    assert_eq!(wet.geometry_id(), copy.geometry_id());
    assert!(Arc::ptr_eq(&exact(&wet), &exact(&copy)));
    assert_eq!(pool.stats().geometries, 3);
    assert_eq!(pool.stats().topologies, 1);

    for offset in [0, 4, 8, 16, 20, 24] {
        let mut changed = file.clone();
        changed.datasets.last_mut().unwrap().data[offset + 3] ^= 0x80; // includes +0 vs -0
        let other = open(&format!("cell-{offset}"), &changed);
        assert!(!first.shares_topology_with(&other));
        assert!(
            first
                .h5
                .topology_difference(&other.h5, "Geometry")
                .unwrap()
                .is_some()
        );
    }
    for (name, path) in [
        ("near", "Geometry/2D Flow Areas/Basin/Other/Infiltration"),
        ("root", "Geometry/Percent Impervious"),
        ("wrong", "Geometry/Other/Faces Area Elevation Values"),
    ] {
        let mut changed = file.clone();
        changed
            .datasets
            .push(f32_dataset(path, &[1], &[0.], vec![]));
        assert!(!first.shares_topology_with(&open(name, &changed)));
    }
    let mut changed = file.clone();
    // Change the dimensions and their maxima together.
    let dataset = changed.datasets.last_mut().unwrap();
    dataset.shape = Some(vec![1, 8]);
    dataset.max_shape = Some(vec![1, 8]);
    assert!(!first.shares_topology_with(&open("shape", &changed)));
    let mut changed = file.clone();
    changed.datasets.last_mut().unwrap().dtype = fast_unsteady_h5::build::I32;
    assert!(!first.shares_topology_with(&open("integer", &changed)));
    let mut changed = file;
    changed
        .datasets
        .last_mut()
        .unwrap()
        .attrs
        .push(attr_i32("Scale", 2));
    assert!(!first.shares_topology_with(&open("attribute", &changed)));
}
