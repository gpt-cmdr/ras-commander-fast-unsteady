//! The US Customary view of an SI plan HDF (docs/si-units.md).
//!
//! HEC-RAS computes an SI plan in US Customary units, so the reader presents one that way: each
//! float value is converted by the quantity `fast_unsteady_bundle::units` names for it, and a
//! float dataset that module does not name is an error. The file here is built in a scratch
//! folder from dataset names alone; no retained project data is read.

use fast_unsteady_bundle::hdf::H5;
use fast_unsteady_bundle::units::{FEET_PER_METRE, Quantity};
use fast_unsteady_h5::build::{attr_f32, attr_str, f32_dataset, f64_dataset, i32_dataset};
use fast_unsteady_h5::{File, write_new};
use std::path::PathBuf;

const AREA: &str = "Geometry/2D Flow Areas/Area 1";
const PARAMETERS: &str = "Plan Data/Plan Parameters";
const PRECIPITATION: &str = "Event Conditions/Meteorology/Precipitation";

/// A scratch file that is removed when the test ends, pass or fail.
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

const ELEVATIONS: [f32; 3] = [100.0, 250.25, 0.3048];
const AREAS: [f32; 2] = [10.0, 2500.0];
const VOLUMES: [f32; 4] = [100.0, 0.0, 101.5, 12.5];
const NORMALS: [f32; 3] = [0.6, 0.8, 30.0];
const RAIN: [f32; 4] = [0.0, 25.4, 2.54, 0.5];
const CENTRES: [f64; 4] = [500_000.0, 4_100_000.5, 500_030.25, 4_100_015.125];
const TOLERANCE: f32 = 0.003;
const GRAVITY: f32 = 32.174_05;

fn si_plan(name: &str) -> (Scratch, H5) {
    let mut file = File {
        attrs: vec![attr_str("Units System", "SI Units")],
        ..Default::default()
    };
    file.group_attrs.push((
        PARAMETERS.into(),
        vec![
            attr_f32("2D Water Surface Tolerance", TOLERANCE),
            attr_f32("Gravity", GRAVITY),
            attr_f32("2D Theta", 1.0),
        ],
    ));
    file.group_attrs
        .push((PRECIPITATION.into(), vec![attr_str("Units", "mm")]));
    let none = Vec::new;
    file.datasets.push(f32_dataset(
        &format!("{AREA}/Cells Minimum Elevation"),
        &[3],
        &ELEVATIONS,
        none(),
    ));
    file.datasets.push(f32_dataset(
        &format!("{AREA}/Cells Surface Area"),
        &[2],
        &AREAS,
        none(),
    ));
    file.datasets.push(f32_dataset(
        &format!("{AREA}/Cells Volume Elevation Values"),
        &[2, 2],
        &VOLUMES,
        none(),
    ));
    file.datasets.push(f32_dataset(
        &format!("{AREA}/Faces NormalUnitVector and Length"),
        &[1, 3],
        &NORMALS,
        none(),
    ));
    file.datasets.push(i32_dataset(
        &format!("{AREA}/Cells Face and Orientation Info"),
        &[2, 2],
        &[0, 4, 4, 3],
        none(),
    ));
    file.datasets.push(f32_dataset(
        &format!("{AREA}/A Table Added Later"),
        &[2],
        &[1.0, 2.0],
        none(),
    ));
    file.datasets.push(f32_dataset(
        &format!("{PRECIPITATION}/Values"),
        &[2, 2],
        &RAIN,
        none(),
    ));
    file.datasets.push(f64_dataset(
        &format!("{AREA}/Cells Center Coordinate"),
        &[2, 2],
        &CENTRES,
        none(),
    ));
    file.datasets.push(f64_dataset(
        &format!("{AREA}/Another Table Added Later"),
        &[2],
        &[1.0, 2.0],
        none(),
    ));
    let path = std::env::temp_dir().join(format!("fu-si-view-{}-{name}.hdf", std::process::id()));
    write_new(&file, &path).expect("write the scratch HDF");
    let h5 = H5::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    (Scratch(path), h5)
}

/// Feet from stored binary32 metres, as HEC-RAS converts them: a binary64 product, narrowed.
fn feet(metres: f32) -> f32 {
    (f64::from(metres) * FEET_PER_METRE) as f32
}

#[test]
fn a_plan_is_read_as_stored_until_the_view_is_asked_for() {
    let (_scratch, h5) = si_plan("stored");
    assert!(!h5.presents_us_customary_view());
    let (shape, values) = h5
        .f32_array(&format!("{AREA}/Cells Minimum Elevation"))
        .expect("read elevations");
    assert_eq!(shape, [3]);
    assert_eq!(values, ELEVATIONS);
    // Nothing is refused either: the strict table applies to the view only.
    let (_, later) = h5
        .f32_array(&format!("{AREA}/A Table Added Later"))
        .expect("read an unnamed table as stored");
    assert_eq!(later, [1.0, 2.0]);
    let attrs = h5.attrs(PRECIPITATION).expect("precipitation attributes");
    assert_eq!(attrs["Units"].as_text(), Some("mm"));
}

#[test]
fn the_view_converts_each_column_by_its_quantity() {
    let (_scratch, mut h5) = si_plan("columns");
    h5.present_si_as_us_customary();
    assert!(h5.presents_us_customary_view());

    let (_, elevations) = h5
        .f32_array(&format!("{AREA}/Cells Minimum Elevation"))
        .expect("read elevations");
    assert_eq!(elevations, ELEVATIONS.map(feet));
    // 0.3048 m is one foot to the last bit of the binary64 product.
    assert_eq!(elevations[2], 1.0);

    let (_, areas) = h5
        .f32_array(&format!("{AREA}/Cells Surface Area"))
        .expect("read areas");
    assert_eq!(areas, AREAS.map(|a| Quantity::Area.to_us_f32(a)));
    assert!((f64::from(areas[0]) - 107.639_150_5).abs() < 1e-4);

    // Elevation and volume columns of one table take different factors.
    let (shape, volumes) = h5
        .f32_array(&format!("{AREA}/Cells Volume Elevation Values"))
        .expect("read the volume table");
    assert_eq!(shape, [2, 2]);
    assert_eq!(
        volumes,
        [
            feet(VOLUMES[0]),
            Quantity::Volume.to_us_f32(VOLUMES[1]),
            feet(VOLUMES[2]),
            Quantity::Volume.to_us_f32(VOLUMES[3]),
        ]
    );

    // A unit vector is the same in both systems; the face length beside it is not.
    let (_, normals) = h5
        .f32_array(&format!("{AREA}/Faces NormalUnitVector and Length"))
        .expect("read the face normals");
    assert_eq!(normals, [NORMALS[0], NORMALS[1], feet(NORMALS[2])]);

    // Millimetres of rain read as inches.
    let (_, rain) = h5
        .f32_array(&format!("{PRECIPITATION}/Values"))
        .expect("read the rain record");
    assert_eq!(rain, RAIN.map(|mm| Quantity::Depth.to_us_f32(mm)));
    assert_eq!(rain[1], 1.0);

    // Binary64 coordinates convert in binary64.
    let (_, centres) = h5
        .f64_array(&format!("{AREA}/Cells Center Coordinate"))
        .expect("read the cell centres");
    assert_eq!(centres, CENTRES.map(|metres| metres * FEET_PER_METRE));

    // Integer tables are counts and indices.
    let (_, info) = h5
        .i32_array(&format!("{AREA}/Cells Face and Orientation Info"))
        .expect("read an integer table");
    assert_eq!(info, [0, 4, 4, 3]);
}

#[test]
fn the_view_refuses_a_float_table_it_has_no_quantity_for() {
    let (_scratch, mut h5) = si_plan("refused");
    h5.present_si_as_us_customary();
    let error = h5
        .f32_array(&format!("{AREA}/A Table Added Later"))
        .expect_err("an unnamed float table is not converted by guess");
    assert!(
        error.contains("no SI unit conversion is defined for this dataset"),
        "{error}"
    );
    assert!(error.contains("A Table Added Later"), "{error}");
    let error = h5
        .f64_array(&format!("{AREA}/Another Table Added Later"))
        .expect_err("nor in binary64");
    assert!(error.contains("no SI unit conversion"), "{error}");
}

#[test]
fn the_view_converts_tolerances_and_keeps_gravity() {
    let (_scratch, mut h5) = si_plan("attributes");
    let stored = h5.attrs(PARAMETERS).expect("plan parameters as stored");
    assert_eq!(
        stored["2D Water Surface Tolerance"].as_f64(),
        Some(f64::from(TOLERANCE))
    );

    h5.present_si_as_us_customary();
    let attrs = h5.attrs(PARAMETERS).expect("plan parameters");
    // The tolerance of an SI plan is metres; the engine iterates in feet.
    assert_eq!(
        attrs["2D Water Surface Tolerance"].as_f64(),
        Some(f64::from(feet(TOLERANCE)))
    );
    // HEC-RAS writes 32.17405 in an SI plan: the computation is in US Customary units.
    assert_eq!(attrs["Gravity"].as_f64(), Some(f64::from(GRAVITY)));
    assert_eq!(attrs["2D Theta"].as_f64(), Some(1.0));
    // The rain record was converted from millimetres, so its unit reads as inches.
    let rain = h5.attrs(PRECIPITATION).expect("precipitation attributes");
    assert_eq!(rain["Units"].as_text(), Some("in"));
}
