//! The pre-solve passthrough preflight and the writer's field limits: a plan HDF the copy cannot
//! reproduce, or a file the encoder would truncate, is refused up front with the object named.

use fast_unsteady_h5::build::*;
use fast_unsteady_h5::image::{preflight_passthrough, read_image, read_image_passthrough};
use fast_unsteady_h5::writer::{self, Attr};
use fast_unsteady_h5::{File, H5Type, Values, write_new};

fn scratch(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("fu-h5-pre-{}-{name}", std::process::id()));
    let _ = std::fs::remove_file(&d);
    d
}

fn supported() -> File {
    let mut f = File {
        attrs: vec![attr_str("File Type", "HEC-RAS Plan")],
        ..Default::default()
    };
    f.group_attrs
        .push(("Plan Data".into(), vec![attr_i32("1D Cores", 1)]));
    f.datasets.push(f32_dataset(
        "Geometry/Elevation",
        &[3],
        &[1.0, 2.0, 3.0],
        vec![attr_str("Units", "ft")],
    ));
    f
}

/// A dataset carrying a `DIMENSION_LIST`, a variable-length sequence of references that the
/// copy cannot reproduce.
fn with_variable_length_attribute() -> File {
    let mut f = supported();
    f.datasets[0].attrs.push(Attr {
        name: "DIMENSION_LIST".into(),
        dtype: H5Type::RefVlen,
        shape: Some(vec![1]),
        values: Values::DimensionList(vec![0]),
    });
    f
}

#[test]
fn preflight_accepts_what_the_copy_accepts() {
    let path = scratch("ok.hdf");
    write_new(&supported(), &path).unwrap();
    preflight_passthrough(&path, &["Results"]).unwrap();
    let image = read_image_passthrough(&path, &["Results"]).unwrap();
    assert_eq!(image.datasets.len(), 1);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn preflight_refuses_an_unsupported_attribute() {
    let path = scratch("vlen.hdf");
    write_new(&with_variable_length_attribute(), &path).unwrap();
    let preflight = preflight_passthrough(&path, &["Results"]).unwrap_err();
    assert!(
        preflight.to_string().contains("variable-length"),
        "{preflight}"
    );
    assert!(
        preflight
            .to_string()
            .contains("Geometry/Elevation@DIMENSION_LIST"),
        "{preflight}"
    );
    // The copy refuses it with the same message, which a solve met only after the engine ran.
    let copy = read_image_passthrough(&path, &["Results"]).unwrap_err();
    assert_eq!(preflight.to_string(), copy.to_string());
    let _ = std::fs::remove_file(&path);
}

#[test]
fn preflight_skips_excluded_subtrees_as_the_copy_does() {
    let mut f = supported();
    let mut bad = with_variable_length_attribute();
    bad.datasets[0].name = "Results/Elevation".into();
    f.datasets.push(bad.datasets.remove(0));
    let path = scratch("excluded.hdf");
    write_new(&f, &path).unwrap();
    preflight_passthrough(&path, &["Results"]).unwrap();
    assert!(preflight_passthrough(&path, &[]).is_err());
    let _ = std::fs::remove_file(&path);
}

#[test]
fn an_oversized_attribute_is_refused_instead_of_truncated() {
    let mut f = supported();
    // A message length is 16 bits: 70,000 bytes would wrap to 4,464 and corrupt the header.
    f.datasets[0]
        .attrs
        .push(attr_str("Notes", &"x".repeat(70_000)));
    let message = writer::validate(&f).unwrap_err().to_string();
    assert!(message.contains("Geometry/Elevation@Notes"), "{message}");
    assert!(message.contains("65535"), "{message}");
    let path = scratch("oversized.hdf");
    let error = write_new(&f, &path).unwrap_err().to_string();
    assert_eq!(error, message);
    assert!(!path.exists(), "nothing is written for a refused file");
    let staging = std::fs::read_dir(std::env::temp_dir())
        .unwrap()
        .filter_map(Result::ok)
        .any(|e| {
            e.file_name().to_string_lossy().contains(&format!(
                "fu-h5-pre-{}-oversized.hdf.partial",
                std::process::id()
            ))
        });
    assert!(!staging, "no partial file is left behind");
}

#[test]
fn a_link_name_past_255_bytes_is_refused() {
    let mut f = supported();
    f.datasets[0].name = format!("Geometry/{}", "n".repeat(300));
    let message = writer::validate(&f).unwrap_err().to_string();
    assert!(message.contains("link name of 300 bytes"), "{message}");
    assert!(writer::try_encode(&f).is_err());
}

#[test]
fn a_hard_link_to_nothing_is_refused_not_a_panic() {
    let mut f = supported();
    f.hard_links.push(("Alias".into(), "Missing".into()));
    let message = writer::validate(&f).unwrap_err().to_string();
    assert!(message.contains("Missing"), "{message}");
}

#[test]
fn a_file_within_the_limits_is_written_and_read_back_unchanged() {
    let f = supported();
    writer::validate(&f).unwrap();
    let path = scratch("within.hdf");
    write_new(&f, &path).unwrap();
    let on_disk = std::fs::read(&path).unwrap();
    // The file on disk is the encoder's output, and reading it back reproduces the dataset, the
    // attributes and (re-encoded) the same bytes.
    assert_eq!(on_disk, writer::encode(&f));
    let decoded = read_image(&path).unwrap();
    assert_eq!(decoded.datasets.len(), 1);
    assert_eq!(decoded.datasets[0].name, "Geometry/Elevation");
    assert_eq!(decoded.datasets[0].data, f.datasets[0].data);
    assert_eq!(decoded.datasets[0].attrs.len(), 1);
    assert_eq!(decoded.datasets[0].attrs[0].name, "Units");
    assert_eq!(decoded.attrs.len(), 1);
    let copy = read_image_passthrough(&path, &[]).unwrap();
    assert_eq!(writer::try_encode(&copy).unwrap(), on_disk);
    preflight_passthrough(&path, &[]).unwrap();
    let _ = std::fs::remove_file(&path);
}

/// A dataset element wider than an object header message holds, with no explicit fill value
/// (so no fill bytes are written): valid, and it must not be refused.
#[test]
fn a_wide_element_with_an_implicit_fill_validates_and_round_trips() {
    let mut f = supported();
    let rows = vec!["first".repeat(2_000), "second".to_owned()];
    f.datasets
        .push(string_dataset("Geometry/Blob", 70_000, &rows, false));
    let blob = &f.datasets[1];
    assert_eq!(blob.fill.len(), 70_000);
    assert!(!blob.fill_is_explicit);

    writer::validate(&f).expect("an implicit fill is not written, so it does not count");
    let path = scratch("wide.hdf");
    write_new(&f, &path).expect("written");
    let on_disk = std::fs::read(&path).unwrap();
    assert_eq!(on_disk, writer::encode(&f));

    // The preflight, run on what the copy reads, agrees with the copy.
    preflight_passthrough(&path, &["Results"]).expect("preflight accepts the file");
    let copy = read_image_passthrough(&path, &["Results"]).expect("the copy reads it");
    let read = copy
        .datasets
        .iter()
        .find(|d| d.name == "Geometry/Blob")
        .expect("dataset present");
    assert_eq!(read.data, f.datasets[1].data);
    assert!(!read.fill_is_explicit);
    assert_eq!(read.fill.len(), 70_000);
    // Re-encoding the copy reproduces the file byte for byte.
    assert_eq!(writer::try_encode(&copy).unwrap(), on_disk);
    let _ = std::fs::remove_file(&path);

    // An explicit fill value of that width is written, and cannot fit the message.
    f.datasets[1].fill_is_explicit = true;
    let message = writer::validate(&f).unwrap_err().to_string();
    assert!(message.contains("Geometry/Blob"), "{message}");
    assert!(message.contains("fill value (70000 bytes)"), "{message}");
}

/// The name and datatype lengths of an attribute are narrowed to 16 bits while the message is
/// built; `validate` must answer with an error, not reach that panic.
#[test]
fn an_oversized_attribute_name_or_datatype_is_an_error_not_a_panic() {
    for name_len in [65_535usize, 70_000] {
        let mut f = supported();
        f.datasets[0]
            .attrs
            .push(attr_str(&"n".repeat(name_len), "v"));
        let message = writer::validate(&f).unwrap_err().to_string();
        assert!(message.contains("Geometry/Elevation@"), "{message}");
        assert!(message.contains("65535"), "{message}");
        assert!(writer::try_encode(&f).is_err());
        let path = scratch("long-name.hdf");
        assert!(write_new(&f, &path).is_err());
        assert!(!path.exists());
    }
    // The same for the root group and for a wide datatype message.
    let mut f = supported();
    f.attrs.push(attr_str(&"n".repeat(70_000), "v"));
    assert!(writer::validate(&f).is_err());
    let mut f = supported();
    f.datasets[0].attrs.push(Attr {
        name: "Wide".into(),
        dtype: H5Type::Encoded {
            message: vec![0; 70_000],
            width: 4,
        },
        shape: None,
        values: Values::Bytes(vec![0; 4]),
    });
    let message = writer::validate(&f).unwrap_err().to_string();
    assert!(message.contains("Geometry/Elevation@Wide"), "{message}");
}
