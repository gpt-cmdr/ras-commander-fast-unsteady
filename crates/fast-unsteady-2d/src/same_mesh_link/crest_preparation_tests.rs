//! Preparation of a connection's crest profile: interior face stations, and a crest below its
//! cells kept as printed.

use super::*;

#[test]
fn interior_face_stations_are_inserted() {
    let crest = [[0.0, 10.0], [10.0, 20.0]];
    let prepared = prepare_crest(&crest, &[0.0, 2.5, 10.0]);
    assert_eq!(prepared.profile, [[0.0, 10.0], [2.5, 12.5], [10.0, 20.0]]);
    // The end stations are clamped to the profile and never inserted.
    let clamped = prepare_crest(&crest, &[-1.0, 5.0, 11.0]);
    assert_eq!(clamped.stations, [0.0, 5.0, 10.0]);
    assert_eq!(clamped.profile, [[0.0, 10.0], [5.0, 15.0], [10.0, 20.0]]);
    // A station the profile has, a vertical step included, adds nothing.
    let step = [[0.0, 10.0], [5.0, 10.0], [5.0, 8.0], [10.0, 8.0]];
    assert_eq!(prepare_crest(&step, &[0.0, 5.0, 10.0]).profile, step);
}

#[test]
fn the_inserted_elevation_is_the_float32_interpolation() {
    let ([s0, z0], [s1, z1]) = ([0.3_f32, 657.13], [97.7_f32, 683.77]);
    let x = 41.9_f32;
    let prepared = prepare_crest(&[[s0, z0], [s1, z1]], &[s0, x, s1]);
    let expected = z0 + ((x - s0) / (s1 - s0)) * (z1 - z0);
    assert_eq!(prepared.profile[1][1].to_bits(), expected.to_bits());
    // An unset neighbour gives an unset point.
    let unset = prepare_crest(&[[0.0, 3.4e38], [10.0, 657.0]], &[0.0, 5.0, 10.0]);
    assert_eq!(unset.profile[1], [5.0, 3.4e38]);
}

#[test]
fn each_face_table_spans_its_own_stations() {
    let crest = [[0.0, 100.0], [10.0, 200.0]];
    // Without the interior station the first face's bracket reaches the far crest point.
    assert!(*crest_knots(&crest, 0.0, 5.0).unwrap().last().unwrap() >= 200.0);
    let prepared = prepare_crest(&crest, &[0.0, 5.0, 10.0]);
    let (knots, curve) = face_crest_table(&prepared.profile, 0.0, 5.0, 0.06).unwrap();
    assert_eq!(knots[0], 100.0);
    assert_eq!(*knots.last().unwrap(), 150.0);
    assert_eq!(curve[0][0], 100.0);
}

/// HEC-RAS 7.0.2, one face of a 26-face connection with `Use 2D for Overflow`: the printed crest
/// (`.x##` fields) runs from 75.66 ft down to 66.94 ft over the face, while its head-water and
/// tail-water cells have minimum elevations 82.838165 ft and 81.463776 ft. Native logs that the
/// weir is raised to the cell minimum, yet with both cells dry at those elevations on six output
/// rows it reports a face flow of 7206.062 cfs at a face velocity of 17.960812 ft/s (row 1), the
/// same 401.21 ft2 on every row. That is the printed crest's section at the bed-limited face
/// stage of the two dry cells; a crest raised to 82.838 ft has no section there.
#[test]
fn a_crest_below_both_cells_keeps_its_printed_section() {
    const PRINTED: [[f32; 2]; 14] = [
        [300.22, 79.61],
        [305.72, 77.43],
        [310.41, 75.66],
        [318.16, 73.77],
        [320.6, 73.15],
        [324.22, 72.37],
        [326.69, 71.87],
        [330.79, 70.97],
        [340.98, 69.64],
        [343.73, 68.96],
        [349.57, 67.64],
        [351.17, 67.25],
        [352.25, 66.94],
        [357.75, 65.49],
    ];
    let [start, end] = [310.3823_f32, 352.2673];
    let cells = [f32::from_bits(0x42a5_ad24), f32::from_bits(0x42a2_ed74)];
    assert_eq!((cells[0], cells[1]), (82.838165, 81.463776));
    let prepared = prepare_crest(&PRINTED, &[300.22, start, end, 357.75]);
    // The crest keeps every printed elevation; only the face stations are added.
    for point in PRINTED {
        assert!(prepared.profile.contains(&point), "{point:?}");
    }
    assert_eq!(prepared.profile.len(), PRINTED.len() + 2);
    let (knots, curve) = face_crest_table(&prepared.profile, start, end, 0.045).unwrap();
    assert!(knots[0] < 67.0 && curve[0][0] == knots[0]);
    // The face stage of the two dry cells over the crest's lowest point.
    let stage = crate::forcing::interior_face_stage(
        cells.map(f64::from),
        cells.map(f64::from),
        f64::from(knots[0]),
    );
    assert!((stage - 80.7766).abs() < 1e-3, "{stage}");
    let (area, _) = section(&clip_profile(&prepared.profile, start, end), stage);
    let native = 7206.062_f64 / 17.960812;
    assert!(
        (area / native - 1.0).abs() < 5e-4,
        "{area} against {native}"
    );
}

/// Report, for retained plan bundles, how many face tables differ from the tables of the
/// unprepared crest profile.
#[test]
#[ignore = "set FAST_UNSTEADY_CREST_PREP_BUNDLES to ':'-separated plan HDFs"]
fn report_crest_preparation_on_retained_bundles() {
    let Some(paths) = std::env::var_os("FAST_UNSTEADY_CREST_PREP_BUNDLES") else {
        eprintln!("skipping: set FAST_UNSTEADY_CREST_PREP_BUNDLES");
        return;
    };
    for path in std::env::split_paths(&paths) {
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned());
        let name = name.unwrap_or_default();
        let read = Bundle::open(&path, None)
            .map_err(|error| error.to_string())
            .and_then(|bundle| {
                let geometry = Geometry::read(&bundle.h5)?;
                let layouts = SameMeshLayout::read_all(&bundle, &geometry)?;
                Ok(layouts)
            });
        let layouts = match read {
            Ok(read) => read,
            Err(error) => {
                println!("CREST {name}: not read: {error}");
                continue;
            }
        };
        println!("CREST {name}: {} same-mesh connection(s)", layouts.len());
        for layout in layouts {
            let prepared = prepare_crest(&layout.crest, &layout.stations);
            let mut rows = 0;
            for k in 0..layout.faces.len() {
                let table = |profile: &[[f32; 2]], stations: &[f32]| {
                    face_crest_table(profile, stations[k], stations[k + 1], 0.06).map(|t| t.1)
                };
                let before = table(&layout.crest, &layout.stations);
                let after = table(&prepared.profile, &prepared.stations);
                let bits = |t: &Option<Vec<[f32; 4]>>| {
                    t.iter()
                        .flatten()
                        .flat_map(|row| row.map(f32::to_bits))
                        .collect::<Vec<_>>()
                };
                if bits(&before) != bits(&after) {
                    rows += 1;
                }
            }
            println!(
                "CREST {name}: {:?}: faces={} tables_changed={rows}",
                layout.name,
                layout.faces.len(),
            );
        }
    }
}
