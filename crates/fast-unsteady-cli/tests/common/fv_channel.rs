//! A rectangular 10 ft channel with three sections, steady inflow and a rising outlet.
use fast_unsteady_h5::build::{
    attr_f32, attr_i32, attr_str, compound_strings_dataset, f32_dataset, i32_dataset,
};
use std::path::{Path, PathBuf};

const RELEASE: &str = "HEC-RAS 7.0.2 October 2026";

pub fn write(dir: &Path) -> PathBuf {
    write_with(dir, |_| {})
}

pub fn write_with(dir: &Path, customize: impl FnOnce(&mut fast_unsteady_h5::File)) -> PathBuf {
    let mut file = fast_unsteady_h5::File {
        attrs: vec![
            attr_str("File Type", "HEC-RAS Results"),
            attr_str("File Version", RELEASE),
            attr_str("Units System", "US Customary"),
        ],
        group_attrs: vec![
            (
                "Plan Data/Plan Information".into(),
                vec![
                    attr_str("Plan Name", "Channel"),
                    attr_str("Plan ShortID", "CHANNEL"),
                    attr_str("Geometry Filename", "Channel.g01"),
                    attr_str("Simulation Start Time", "01Jan2020 00:00:00"),
                    attr_str("Simulation End Time", "01Jan2020 00:00:08"),
                    attr_str("Computation Time Step Base", "2SEC"),
                    attr_str("Base Output Interval", "2SEC"),
                ],
            ),
            (
                "Plan Data/Plan Parameters".into(),
                vec![
                    attr_str("1D Methodology", "Finite Volume"),
                    attr_str("2D Only", "False"),
                    attr_f32("1D Theta", 1.0),
                    attr_i32("1D Cores", 1),
                    attr_i32("1D-2D Number of Warmup Steps", 0),
                    attr_f32("1D-2D Warmup Time Step (hours)", 0.0),
                    attr_f32("Gravity", 32.17405),
                    attr_str("Friction Slope Average Method (XS)", "Average Conveyance"),
                    attr_f32("1D Water Surface Elevation Tolerance", 0.0001),
                    attr_i32("1D Maximum Iterations", 40),
                ],
            ),
            (
                "Geometry".into(),
                vec![attr_str("Complete Geometry", "True")],
            ),
            (
                "Event Conditions".into(),
                vec![attr_str("Completed Successfully", "True")],
            ),
            (
                "Event Conditions/Unsteady/Initial Conditions".into(),
                vec![attr_str("Startup Mode", "Computed")],
            ),
        ],
        ..Default::default()
    };
    let pre = "Geometry/GeomPreprocess";
    let rc = format!("{pre}/Reach Connections");
    let tables = "Geometry/Cross Sections/Property Tables";
    file.group_attrs
        .push((format!("{pre}/Skyline"), vec![attr_i32("NROW", 6)]));
    file.datasets.push(compound_strings_dataset(
        "Geometry/Cross Sections/Attributes",
        &[("River", 16), ("Reach", 16), ("RS", 8), ("Name", 16)],
        &["200", "100", "0"].map(|rs| vec!["Channel".into(), "Reach".into(), rs.into(), "".into()]),
    ));
    for (key, value) in [
        ("ICSU", 1),
        ("ICSD", 3),
        ("IUSTYP", 0),
        ("IDSTYP", 0),
        ("NUCON", 0),
        ("NDCON", 0),
        ("NNUCON", 0),
        ("NNDCON", 0),
    ] {
        file.datasets
            .push(i32_dataset(&format!("{rc}/{key}"), &[1], &[value], vec![]));
    }
    for key in ["QSIGNU", "QSIGND"] {
        file.datasets
            .push(f32_dataset(&format!("{rc}/{key}"), &[1], &[0.0], vec![]));
    }
    for (key, vals) in [
        ("NODE2ICS/ICS2NODE", [1, 2, 3]),
        ("NODE2ICS/NODE2ICS", [1, 2, 3]),
        ("Skyline/IROWZ", [2, 4, 6]),
    ] {
        file.datasets
            .push(i32_dataset(&format!("{pre}/{key}"), &[3], &vals, vec![]));
    }
    for (key, v) in [
        ("ZSTRT", 1.0),
        ("ZINC", 1.0),
        ("ZMN", 0.0),
        ("ELV", 10.0),
        ("Z_OB_Store", 10.0),
        ("Top of Pilot Channel", 3.4e38),
        ("Priessman Elevation", 3.4e38),
        ("SLGCH", 100.0),
        ("SLGV", 100.0),
    ] {
        file.datasets.push(f32_dataset(
            &format!("{pre}/XSEC Properties/{key}"),
            &[3],
            &[v; 3],
            vec![],
        ));
    }
    let rows: Vec<f32> = (0..=10)
        .flat_map(|i| {
            let depth = i as f32;
            let mut row = [0.0; 23];
            row[0] = depth;
            row[2] = 10.0 * depth;
            row[11] = 10.0 + 2.0 * depth;
            row[14] = 0.03;
            row[8] = 1.486 / row[14] * row[2] * (row[2] / row[11]).powf(2.0 / 3.0);
            row[16] = 10.0;
            row[20] = 1.0;
            row
        })
        .collect();
    file.datasets.extend([
        i32_dataset(
            &format!("{tables}/XSEC Info"),
            &[3, 3],
            &[0, 11, 0, 11, 11, 0, 22, 11, 0],
            vec![],
        ),
        f32_dataset(
            &format!("{tables}/XSEC Value"),
            &[33, 23],
            &rows.repeat(3),
            vec![],
        ),
        i32_dataset(
            &format!("{tables}/Cell Info"),
            &[2, 2],
            &[0, 2, 2, 2],
            vec![],
        ),
        f32_dataset(
            &format!("{tables}/Cell Value"),
            &[4, 3],
            &[0.0, 0.0, 1000.0, 10.0, 10000.0, 1000.0].repeat(2),
            vec![],
        ),
    ]);
    for (name, index, values) in [
        ("Flow Hydrographs/Inlet", 1, [40.0, 40.0]),
        ("Stage Hydrographs/Outlet", 3, [2.0, 2.25]),
    ] {
        file.datasets.push(f32_dataset(
            &format!("Event Conditions/Unsteady/Boundary Conditions/{name}"),
            &[2, 2],
            &[0.0, values[0], 10.0 / 86400.0, values[1]],
            vec![
                attr_i32("Node Index", index),
                attr_str("Data Type", "INST-VAL"),
                attr_str("Interval", "Days"),
                attr_f32("EG Slope For Distributing Flow", 0.001),
            ],
        ));
    }
    std::fs::create_dir_all(dir).unwrap();
    let path = dir.join("Channel.p01.tmp.hdf");
    customize(&mut file);
    fast_unsteady_h5::write_new(&file, &path).unwrap();
    let boundary = format!(
        "{RELEASE}\r\nInitial Conditions Flow Information\r\n1\r\n40 1\r\n\
         Flow and Seasonal Roughness Flag (plan)\r\nF F\r\n2 0 0\r\n1 2.0 0\r\n1 1 0 0\r\n\
         Project Title, Plan Title and Plan ShortID\r\nChannel\r\nChannel\r\nCHANNEL\r\n\
         Job Control Information\r\n  Computation Interval  = 2SEC\r\n\
         \x20 Instantaneous Profile = 2SEC\r\n  Hydrograph Interval   = 2SEC\r\n"
    );
    std::fs::write(dir.join("Channel.b01"), boundary).unwrap();
    let nodes = [200, 100, 0].map(|station| {
        format!(
            "NODE   1{:<16}{station:8}{:8}{:8}{:8}\n1 F\n4\n\
             {a:8}{b:8}{a:8}{a:8}{b:8}{a:8}{b:8}{b:8}\n\
             Section - XS Manning's/Roughness Data\n1 F F 0\n{a:8}     .03\n\
             {a:8}{a:8}{a:8}{a:8}       F       F{a:8}{b:8}       F       F{a:8}{a:8}{a:8}{a:8}\n\
             0 0 F\n0 F\n      .5     .47      20\n",
            "Channel",
            100,
            100,
            100,
            a = 0,
            b = 10
        )
    });

    let x = dir.join("Channel.x01");
    let header = format!("{RELEASE}\r\nSection - Arrays Sizes\r\nCHANNEL\r\n 1 2\r\n");
    std::fs::write(x, header + &nodes.concat()).unwrap();
    path
}
