//! Pure-Rust HDF5 writing for the fast-unsteady solver.
//!
//! - [`writer`]: a small HDF5 1.8-compatible encoder (superblock v2, v2 object headers, v1
//!   chunk B-trees, shuffle and deflate). Vendored; see the module header for provenance.
//! - [`image`]: reads an existing HDF5 file into a writer [`File`] image, so the pre-solve plan
//!   HDF can be carried into the results file unchanged.
//! - [`build`]: typed constructors for the attributes and datasets the results writer emits.
//!
//! No libhdf5 and no C compression library are linked.

pub mod build;
pub mod chunked;
pub mod image;
pub mod writer;

pub use writer::{Attr, Dataset, File, H5Type, Storage, Values};

use std::fmt;

/// An HDF5 read or write failure, with the object it concerns in the message.
#[derive(Debug)]
pub struct Error(String);

impl Error {
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<hdf5_reader::error::Error> for Error {
    fn from(e: hdf5_reader::error::Error) -> Self {
        Self(format!("hdf5 read: {e}"))
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self(format!("io: {e}"))
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Collects the many small stored chunks of a results file into few system calls.
const WRITE_BUFFER_BYTES: usize = 1 << 20;

/// Encodes an image and writes it to `path`, which must not exist. The bytes are written to a
/// sibling temporary file first and renamed into place, so a failed write never leaves a partial
/// file at `path`. They are written as they are encoded: no copy of the whole file is held.
pub fn write_new(image: &File, path: &std::path::Path) -> Result<()> {
    use std::io::Write as _;
    if path.exists() {
        return Err(Error::new(format!(
            "refusing to overwrite existing file {}",
            path.display()
        )));
    }
    let name = path
        .file_name()
        .ok_or_else(|| Error::new("output path has no file name"))?
        .to_string_lossy()
        .into_owned();
    let staging = path.with_file_name(format!(".{name}.partial-{}", std::process::id()));
    {
        let f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&staging)?;
        // No fsync: it cost about 3 ms of a 30 ms solve on the Windows test host, and HDF5 (native HEC-RAS)
        // does not sync either. The staging-then-rename still keeps a failed or interrupted
        // write from leaving a partial file at `path`.
        let mut f = std::io::BufWriter::with_capacity(WRITE_BUFFER_BYTES, f);
        writer::encode_to(image, &mut f)?;
        f.flush()?;
    }
    if path.exists() {
        let _ = std::fs::remove_file(&staging);
        return Err(Error::new(format!(
            "destination appeared during write: {}",
            path.display()
        )));
    }
    std::fs::rename(&staging, path)?;
    Ok(())
}
