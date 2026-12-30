//! Writes a small file with every builder the results writer uses, reads it back through the
//! independent pure-Rust reader, and checks shapes, payloads, compound layout and refusal to
//! overwrite.

use fast_unsteady_h5::build::*;
use fast_unsteady_h5::image::{
    read_image, read_image_excluding, read_image_passthrough, read_open_image_passthrough,
    remove_subtree, top_level_groups,
};
use fast_unsteady_h5::writer::{self, ChunkBytes};
use fast_unsteady_h5::{File, H5Type, Values, write_new};
use std::sync::Arc;

fn scratch(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("fu-h5-{}-{name}", std::process::id()));
    let _ = std::fs::remove_file(&d);
    d
}

fn sample() -> File {
    let mut f = File {
        attrs: vec![attr_str("File Type", "HEC-RAS Results")],
        ..Default::default()
    };
    f.group_attrs
        .push(("Plan Data".into(), vec![attr_i32("1D Cores", 1)]));
    f.group_attrs.push(("Results".into(), Vec::new()));
    f.group_attrs.push((
        "Results/Unsteady".into(),
        vec![attr_str("Placeholder", "TRUE"), attr_f32("Error", f32::NAN)],
    ));
    f.datasets.push(f32_dataset(
        "Results/Unsteady/WSE",
        &[3, 2],
        &[1.0, 2.0, 3.0, 4.0, 5.0, f32::NAN],
        vec![attr_str_array("Variable", 32, &[2], &["Stage", "Feet"])],
    ));
    f.datasets.push(f64_dataset(
        "Results/Unsteady/Time",
        &[3],
        &[0.0, 0.5, 1.0],
        Vec::new(),
    ));
    f.datasets.push(i32_dataset(
        "Results/Unsteady/Iter",
        &[2],
        &[-1, 7],
        Vec::new(),
    ));
    f.datasets.push(string_dataset(
        "Results/Unsteady/Stamp",
        19,
        &["03SEP1998 00:00:00".into(), "03SEP1998 01:00:00".into()],
        true,
    ));
    f.datasets.push(compound_strings_dataset(
        "Results/Unsteady/XS",
        &[("River", 16), ("Reach", 16), ("Station", 8), ("Name", 16)],
        &[vec![
            "Split".into(),
            "Upper".into(),
            "101".into(),
            String::new(),
        ]],
    ));
    f
}

#[test]
fn round_trips_through_the_reader() {
    let path = scratch("rt.hdf");
    write_new(&sample(), &path).unwrap();
    let img = read_image(&path).unwrap();
    assert_eq!(top_level_groups(&img), vec!["Plan Data", "Results"]);
    let ds = |n: &str| img.datasets.iter().find(|d| d.name == n).unwrap();

    let wse = ds("Results/Unsteady/WSE");
    assert_eq!(wse.shape.as_deref(), Some(&[3u64, 2][..]));
    let v: Vec<f32> = wse
        .data
        .chunks(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert_eq!(&v[..5], &[1.0, 2.0, 3.0, 4.0, 5.0]);
    assert!(v[5].is_nan());
    assert_eq!(wse.storage.deflate, Some(1));
    assert_eq!(wse.max_shape.as_ref().unwrap()[0], UNLIMITED);

    let xs = ds("Results/Unsteady/XS");
    assert_eq!(xs.data.len(), 56);
    assert_eq!(&xs.data[..5], b"Split");
    assert_eq!(&xs.data[32..35], b"101");
    match &xs.dtype {
        H5Type::Encoded { message, width } => {
            assert_eq!(*width, 56);
            assert_eq!(message[0] & 0x0f, 6, "compound class");
        }
        t => panic!("unexpected type {t:?}"),
    }
    let stamp = ds("Results/Unsteady/Stamp");
    assert_eq!(&stamp.data[19..37], b"03SEP1998 01:00:00");

    let attrs = &img
        .group_attrs
        .iter()
        .find(|(p, _)| p == "Results/Unsteady")
        .unwrap()
        .1;
    let ph = attrs.iter().find(|a| a.name == "Placeholder").unwrap();
    assert!(matches!(&ph.values, Values::Bytes(b) if b == b"TRUE"));

    // Re-encoding the read image reproduces the same objects (identity copy).
    let copy = scratch("rt-copy.hdf");
    write_new(&img, &copy).unwrap();
    let img2 = read_image(&copy).unwrap();
    assert_eq!(img.datasets.len(), img2.datasets.len());
    for (a, b) in img.datasets.iter().zip(&img2.datasets) {
        assert_eq!((a.name.as_str(), &a.data), (b.name.as_str(), &b.data));
    }

    // A pass-through copy (stored chunks copied, not decoded) reads back to the same values.
    let raw = fast_unsteady_h5::image::read_image_passthrough(&path, &[]).unwrap();
    let rw = raw
        .datasets
        .iter()
        .find(|d| d.name == "Results/Unsteady/WSE")
        .unwrap();
    assert!(rw.data.is_empty() && rw.raw_chunks.as_ref().is_some_and(|c| !c.is_empty()));
    let copy3 = scratch("rt-raw.hdf");
    write_new(&raw, &copy3).unwrap();
    let img3 = read_image(&copy3).unwrap();
    for (a, b) in img.datasets.iter().zip(&img3.datasets) {
        assert_eq!((a.name.as_str(), &a.data), (b.name.as_str(), &b.data));
    }
    std::fs::remove_file(copy3).unwrap();

    // Exclusion and subtree removal.
    let without = read_image_excluding(&path, &["Results"]).unwrap();
    assert_eq!(top_level_groups(&without), vec!["Plan Data"]);
    let mut stripped = img.clone();
    remove_subtree(&mut stripped, "Results");
    assert!(stripped.datasets.is_empty());

    // Never overwrites.
    assert!(write_new(&img, &path).is_err());
    std::fs::remove_file(path).unwrap();
    std::fs::remove_file(copy).unwrap();
}

#[test]
fn round_trips_unallocated_chunked_dataset() {
    let mut image = sample();
    let dataset = &mut image.datasets[0];
    dataset.data.clear();
    dataset.raw_chunks = Some(Arc::default());
    let path = scratch("empty-chunk-index.hdf");
    write_new(&image, &path).unwrap();

    let dataset = &image.datasets[0];
    let stored = fast_unsteady_h5::image::read_image_passthrough(&path, &[]).unwrap();
    let reread = stored
        .datasets
        .iter()
        .find(|d| d.name == dataset.name)
        .unwrap();
    assert_eq!(reread.shape, dataset.shape);
    assert_eq!(reread.raw_chunks, Some(Arc::default()));
    assert!(reread.storage.chunks.is_some());
    std::fs::remove_file(path).unwrap();
}

/// An image of an open file views the file's bytes, and a clone holds the same chunks; what is
/// written from either is what the copying reader's image writes.
#[test]
fn an_open_file_image_shares_its_chunks_and_writes_the_same_file() {
    let path = scratch("open.hdf");
    write_new(&sample(), &path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(bytes, writer::encode(&sample()), "streamed as encoded");

    let copied = read_image_passthrough(&path, &[]).unwrap();
    let file = hdf5_reader::Hdf5File::from_vec(bytes).unwrap();
    let open = read_open_image_passthrough(&file, &[]).unwrap();
    drop(file);
    let mut clone = open.clone();
    let mut chunked = 0;
    for (a, b) in open.datasets.iter().zip(&clone.datasets) {
        let (Some(a), Some(b)) = (&a.raw_chunks, &b.raw_chunks) else {
            continue;
        };
        chunked += 1;
        assert!(Arc::ptr_eq(a, b));
        assert!(
            a.iter()
                .all(|(_, bytes)| matches!(bytes, ChunkBytes::Input(_)))
        );
    }
    assert!(chunked > 0);
    let expected = writer::encode(&copied);
    assert_eq!(writer::encode(&open), expected);

    // What one clone adds reaches neither the original nor its other clones.
    clone.datasets.push(i32_dataset(
        "Results/Unsteady/Storm",
        &[1],
        &[3],
        Vec::new(),
    ));
    assert_ne!(writer::encode(&clone), expected);
    assert_eq!(writer::encode(&open), expected);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn staged_prefix_roundtrips_and_linked_replacements_win() {
    use fast_unsteady_h5::stage::{Row, Sink, Stage, Streamed};
    let input = scratch("source.hdf");
    let out = scratch("stream.hdf");
    write_new(&sample(), &input).unwrap();
    let template = Arc::new(read_image_passthrough(&input, &[]).unwrap());
    let mut image = template.as_ref().clone();
    let stage = Stage::start(template, &out).unwrap();
    let width = 50001;
    let mut values = vec![-0.0f32; width];
    values[17] = f32::from_bits(0x7fc0_1234);
    let name = "Results/Unsteady/Cells";
    let generation = stage.during(|| {
        let sink = Sink::current().unwrap();
        sink.send(vec![Row::new(name.into(), 0, &values).unwrap()])
            .unwrap();
        values.extend((0..width).map(|k| k as f32));
        sink.send(vec![Row::new(name.into(), 1, &values[width..]).unwrap()])
            .unwrap();
        sink.generation()
    });
    image
        .datasets
        .push(f32_streamed_dataset(name, &[2, width as u64], vec![]));
    let streamed = [Streamed {
        path: name.into(),
        generation,
        rows: 2,
        width,
    }];
    let changed = image
        .datasets
        .iter_mut()
        .find(|d| d.name.ends_with("Iter"))
        .unwrap();
    changed.raw_chunks = None;
    changed.data = [55i32.to_le_bytes(), 123i32.to_le_bytes()].concat();
    assert!(!out.exists());
    stage.finish(&image, &streamed).unwrap();
    let decoded = read_image(&out).unwrap();
    let get = |suffix: &str| {
        decoded
            .datasets
            .iter()
            .find(|d| d.name.ends_with(suffix))
            .unwrap()
            .data
            .as_slice()
    };
    let cells: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(get("Cells"), cells);
    assert_eq!(
        get("Iter"),
        [55i32.to_le_bytes(), 123i32.to_le_bytes()].concat()
    );
    assert_eq!(get("WSE"), sample().datasets[0].data);
    std::fs::remove_file(out).unwrap();
    std::fs::remove_file(input).unwrap();
}

#[test]
fn a_stage_is_active_only_on_the_thread_running_its_solve() {
    use fast_unsteady_h5::stage::{Sink, Stage, is_active};
    let out = scratch("active.hdf");
    let stage = Stage::start(Arc::new(sample()), &out).unwrap();
    assert!(!is_active());
    stage.during(|| {
        assert!(is_active());
        // Asking leaves the sink to take.
        assert!(Sink::current().is_some());
        assert!(is_active());
        assert!(!std::thread::spawn(is_active).join().unwrap());
    });
    assert!(!is_active());
    drop(stage);
    assert!(!out.exists());
}

#[test]
fn staged_abort_cleans_up_and_never_overwrites() {
    use fast_unsteady_h5::stage::Stage;
    let out = scratch("abort.hdf");
    let template = Arc::new(sample());
    drop(Stage::start(template.clone(), &out).unwrap());
    let retry = Stage::start(template.clone(), &out).unwrap();
    std::fs::write(&out, b"keep").unwrap();
    assert!(retry.finish(&template, &[]).is_err());
    assert_eq!(std::fs::read(&out).unwrap(), b"keep");
    std::fs::remove_file(out).unwrap();
}

/// A storm with a pool of its own holds one of its threads during the solve and the final write.
/// With a pool of one thread, staging must not wait for that pool. The bytes are those of a stage
/// that compresses on the shared pool.
#[cfg(feature = "parallel")]
#[test]
fn staging_beside_a_one_thread_storm_pool_ends_with_the_same_bytes() {
    use fast_unsteady_h5::stage::{Row, Sink, Stage, Streamed};
    fn write(out: &std::path::Path) -> Vec<u8> {
        let template = Arc::new(sample());
        let stage = Stage::start(template.clone(), out).unwrap();
        let (width, name) = (50_000, "Results/Unsteady/Cells");
        let generation = stage.during(|| {
            let sink = Sink::current().unwrap();
            for row in 0..6 {
                let values: Vec<f32> = (0..width).map(|k| (row * k) as f32 * 0.5).collect();
                sink.send(vec![Row::new(name.into(), row, &values).unwrap()])
                    .unwrap();
            }
            sink.generation()
        });
        let mut image = template.as_ref().clone();
        image
            .datasets
            .push(f32_streamed_dataset(name, &[6, width as u64], vec![]));
        let streamed = [Streamed {
            path: name.into(),
            generation,
            rows: 6,
            width,
        }];
        assert_eq!(stage.finish(&image, &streamed).unwrap().rows, 6);
        let bytes = std::fs::read(out).unwrap();
        std::fs::remove_file(out).unwrap();
        bytes
    }
    let (tx, rx) = std::sync::mpsc::channel();
    let own = scratch("own-pool.hdf");
    std::thread::spawn(move || {
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap(),
        );
        let run = || fast_unsteady_h5::with_codec_pool(pool.clone(), || write(&own));
        tx.send(pool.install(run)).unwrap();
    });
    let own = rx
        .recv_timeout(std::time::Duration::from_secs(120))
        .expect("the stage waited for the storm's only thread");
    assert!(own == write(&scratch("shared-pool.hdf")));
}

#[test]
fn external_link_encodes_valid_hdf5_message_header() {
    let mut f = File::default();
    f.attrs.push(attr_str("Schema", "test-extlink"));
    f.external_links.push((
        "Geometry".into(),
        "shared_geom.hdf".into(),
        "/Geometry".into(),
    ));
    f.datasets.push(f32_dataset(
        "Results/Data",
        &[2, 2],
        &[1.0, 2.0, 3.0, 4.0],
        Vec::new(),
    ));
    let path = scratch("extlink.hdf");
    write_new(&f, &path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    // External link payload carries version 0 + filename\0 + /Geometry\0
    let needle = b"\x00shared_geom.hdf\x00/Geometry\x00";
    assert!(
        bytes.windows(needle.len()).any(|w| w == needle),
        "external link payload not found in encoded HDF5"
    );
    std::fs::remove_file(&path).unwrap();
}

/// Realistic 569-byte public EPSG:2277 WKT1 CRS string matching HEC-RAS `Projection` length.
const PUBLIC_EPSG_2277_WKT1: &str = r#"PROJCS["NAD83 / Texas Central (ftUS)",GEOGCS["NAD83",DATUM["North_American_Datum_1983",SPHEROID["GRS 1980",6378137,298.257222101,AUTHORITY["EPSG","7019"]],AUTHORITY["EPSG","6269"]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4269"]],PROJECTION["Lambert_Conformal_Conic_2SP"],PARAMETER["latitude_of_origin",29.6666666666667],PARAMETER["central_meridian",-100.333333333333],PARAMETER["standard_parallel_1",31.8833333333333],PARAMETER["standard_parallel_2",30.1166666666667],PARAMETER["false_easting",2296583.333],PARAMETER["false_northing",9842500],UNIT["US survey foot",0.304800609601219,AUTHORITY["EPSG","9003"]],AXIS["Easting",EAST],AXIS["Northing",NORTH],AUTHORITY["EPSG","2277"]]"#;

/// Fixed-length NUL-padded ASCII string attribute (`H5T_STR_NULLPAD`), matching HEC-RAS native
/// root attributes (`File Type`, `File Version`, `Projection`, `Units System`).
fn hecras_nullpad_str_attr(name: &str, value: &str) -> fast_unsteady_h5::Attr {
    let width = value.len() as u32;
    let mut message = Vec::with_capacity(8);
    // Class 3 (string), version 1, padding = 1 (H5T_STR_NULLPAD), cset = 0 (ASCII).
    message.push(3 | (1 << 4));
    message.extend_from_slice(&[1, 0, 0]);
    message.extend_from_slice(&width.to_le_bytes());
    fast_unsteady_h5::Attr {
        name: name.into(),
        dtype: H5Type::Encoded { message, width },
        shape: None,
        values: Values::Bytes(value.as_bytes().to_vec()),
    }
}

#[test]
fn root_projection_attr_round_trips_byte_for_byte_across_all_h5_readers_and_campaign_pack() {
    use fast_unsteady_h5::campaign::{AreaPeakRow, CampaignPack, PackGeometry, StormMeta};
    use fast_unsteady_h5::image::{
        read_open_external_geometry_shell, read_open_minimal_geometry, read_open_root_attributes,
    };

    assert!(
        PUBLIC_EPSG_2277_WKT1.len() > 512,
        "realistic >512-byte WKT1 string"
    );
    let mut plan = sample();
    plan.attrs = vec![
        hecras_nullpad_str_attr("File Type", "HEC-RAS Results"),
        hecras_nullpad_str_attr("File Version", "HEC-RAS 7.0.2 October 2026"),
        hecras_nullpad_str_attr("Projection", PUBLIC_EPSG_2277_WKT1),
        hecras_nullpad_str_attr("Units System", "US Customary"),
    ];
    let src = scratch("proj-src.hdf");
    write_new(&plan, &src).unwrap();

    let h5 = hdf5_reader::Hdf5File::from_vec(std::fs::read(&src).unwrap()).unwrap();
    let root_attrs = read_open_root_attributes(&h5).unwrap();
    let check_projection = |attrs: &[fast_unsteady_h5::Attr], label: &str| {
        let proj = attrs
            .iter()
            .find(|a| a.name == "Projection")
            .unwrap_or_else(|| panic!("{label}: missing root Projection attribute"));
        assert_eq!(proj.shape, None, "{label}: scalar dataspace");
        match &proj.dtype {
            H5Type::Encoded { message, width } => {
                assert_eq!(*width as usize, PUBLIC_EPSG_2277_WKT1.len(), "{label}");
                assert_eq!(message[0], 3 | (1 << 4), "{label}: string v1");
                assert_eq!(message[1], 1, "{label}: H5T_STR_NULLPAD preserved");
            }
            other => panic!("{label}: unexpected Projection dtype {other:?}"),
        }
        match &proj.values {
            Values::Bytes(b) => {
                assert_eq!(b.as_slice(), PUBLIC_EPSG_2277_WKT1.as_bytes(), "{label}");
            }
            other => panic!("{label}: unexpected Projection values {other:?}"),
        }
    };
    check_projection(&root_attrs, "read_open_root_attributes");

    // Minimal embedded geometry and external-link geometry shell both preserve Projection.
    let min_img = read_open_minimal_geometry(&h5, &["Results"]).unwrap();
    check_projection(&min_img.attrs, "read_open_minimal_geometry");
    let ext_img = read_open_external_geometry_shell(&h5, &["Results"], "shared.hdf").unwrap();
    check_projection(&ext_img.attrs, "read_open_external_geometry_shell");

    // CampaignPack preserves Projection across Embedded, ExternalLink, and None geometry modes.
    for (tag, geom) in [
        ("embedded", PackGeometry::Embedded(min_img.clone())),
        ("extlink", PackGeometry::ExternalLink("shared.hdf".into())),
        ("none", PackGeometry::None),
    ] {
        let mut pack = CampaignPack::new("test-producer")
            .with_deflate_level(1)
            .with_geometry(geom)
            .with_root_attrs(root_attrs.clone());
        pack.push_storm(
            StormMeta {
                storm_index: 0,
                plan: "plan.hdf".into(),
                rain_scale: 1.0,
                exit_code: 0,
                wall_seconds: 1.0,
                corrections: Vec::new(),
                unqualified_features: Vec::new(),
            },
            vec![AreaPeakRow {
                area: "Mesh".into(),
                max_wse: vec![100.0; 8],
                max_days: vec![0.1; 8],
                max_depth: vec![1.0; 8],
                max_speed: None,
            }],
        )
        .unwrap();
        let pack_path = scratch(&format!("proj-pack-{tag}.h5"));
        pack.write_to(&pack_path).unwrap();
        let reread = read_image(&pack_path).unwrap();
        check_projection(&reread.attrs, &format!("campaign_pack:{tag}"));
        assert!(reread.attrs.iter().any(|a| a.name == "Schema"), "{tag}");
        assert!(
            reread.attrs.iter().any(|a| a.name == "Units System"),
            "{tag}"
        );
        std::fs::remove_file(&pack_path).unwrap();
    }

    // Input without Projection writes no Projection attribute.
    let no_proj_src = scratch("no-proj-src.hdf");
    write_new(&sample(), &no_proj_src).unwrap();
    let h5_no_proj = hdf5_reader::Hdf5File::from_vec(std::fs::read(&no_proj_src).unwrap()).unwrap();
    let no_proj_attrs = read_open_root_attributes(&h5_no_proj).unwrap();
    assert!(
        !no_proj_attrs.iter().any(|a| a.name == "Projection"),
        "must not synthesize Projection when absent"
    );

    std::fs::remove_file(&src).unwrap();
    std::fs::remove_file(&no_proj_src).unwrap();
}
