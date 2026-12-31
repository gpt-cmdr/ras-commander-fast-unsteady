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
pub mod campaign;
pub mod chunked;
pub mod clone;
pub mod flush;
pub mod image;
pub mod slim;
pub mod stage;
pub mod writer;

pub use writer::{Attr, Dataset, File, H5Type, Storage, Values};

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

/// Lock-free atomic progress counter for HDF5 dataset/chunk encoding and writing.
///
/// Tracks exact completed and total work units (chunk compressions plus chunk/contiguous writes)
/// so a progress heartbeat can report `write_fraction` in `0.0..=1.0` without locking, guessing,
/// or altering output bytes.
#[derive(Debug, Default)]
pub struct WriteProgress {
    done: AtomicU64,
    total: AtomicU64,
}

impl WriteProgress {
    /// Creates an uninitialized counter (`fraction()` returns `None` until [`reset`](Self::reset)).
    pub const fn new() -> Self {
        Self {
            done: AtomicU64::new(0),
            total: AtomicU64::new(0),
        }
    }

    /// Initializes the counter for a new write of `total` exact work units.
    pub fn reset(&self, total: u64) {
        self.done.store(0, Ordering::Relaxed);
        self.total.store(total, Ordering::Release);
    }

    /// Advances completed work units by `delta`.
    pub fn advance(&self, delta: u64) {
        self.done.fetch_add(delta, Ordering::Relaxed);
    }

    /// Marks the active write complete (`fraction() == Some(1.0)` when initialized).
    pub fn finish(&self) {
        let total = self.total.load(Ordering::Acquire);
        if total > 0 {
            self.done.store(total, Ordering::Release);
        }
    }

    /// Returns the exact completed fraction in `0.0..=1.0`, or `None` before any total is known.
    pub fn fraction(&self) -> Option<f64> {
        let total = self.total.load(Ordering::Acquire);
        if total == 0 {
            return None;
        }
        let done = self.done.load(Ordering::Relaxed).min(total);
        Some(done as f64 / total as f64)
    }
}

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

/// Sets how many threads inflate HDF5 chunks on read and deflate them on write.
pub const IO_THREADS_ENV: &str = "FAST_UNSTEADY_IO_THREADS";

#[cfg(feature = "parallel")]
thread_local! {
    static LOCAL_POOL: std::cell::RefCell<Option<std::sync::Arc<CodecPool>>> = const {std::cell::RefCell::new(None)};
}

/// Use a storm's own Rayon pool for the driver thread's HDF work. Avoids
/// initializing the shared codec pool under the first storm's CPU mask.
#[cfg(feature = "parallel")]
pub fn with_codec_pool<T>(pool: std::sync::Arc<rayon::ThreadPool>, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<std::sync::Arc<CodecPool>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            LOCAL_POOL.set(self.0.take());
        }
    }
    let _restore = Restore(LOCAL_POOL.replace(Some(pool)));
    f()
}

/// The pool on which the chunks of large datasets are inflated ([`chunked`]) and deflated
/// ([`writer`]), or `None` for the calling thread alone.
///
/// It has [`IO_THREADS_ENV`] threads when that holds a positive integer, else one for each CPU
/// this process may use. It is not rayon's global pool, so a solve pinned with
/// `RAYON_NUM_THREADS=1` still reads and writes its files on every CPU it may use; its solver
/// threads are set by `--threads`. Every chunk is an independent zlib stream, so the bytes read
/// and written do not depend on the pool's size.
#[cfg(feature = "parallel")]
pub(crate) fn codec_pool() -> Option<std::sync::Arc<CodecPool>> {
    if let Some(pool) = LOCAL_POOL.with_borrow(Clone::clone) {
        return Some(pool);
    }
    static POOL: std::sync::OnceLock<Option<std::sync::Arc<CodecPool>>> =
        std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let threads = io_threads(std::env::var(IO_THREADS_ENV).ok().as_deref());
        if threads < 2 {
            return None;
        }
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("fu-hdf-io-{i}"))
            .build()
            .ok()
            .map(std::sync::Arc::new)
    })
    .clone()
}

#[cfg(not(feature = "parallel"))]
pub(crate) fn codec_pool() -> Option<std::sync::Arc<CodecPool>> {
    None
}

#[cfg(feature = "parallel")]
pub(crate) type CodecPool = rayon::ThreadPool;
/// Without the `parallel` feature there is no pool.
#[cfg(not(feature = "parallel"))]
pub(crate) type CodecPool = std::convert::Infallible;

/// The codec thread count for a value of [`IO_THREADS_ENV`]. A value that is not a positive
/// integer is ignored.
#[cfg(feature = "parallel")]
fn io_threads(value: Option<&str>) -> usize {
    value
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from))
}

/// The pool this thread's HDF work runs on, for a reader that decodes and checks what it has read:
/// a storm with a pool of its own ([`with_codec_pool`]) keeps to that one here too. `None`: the
/// calling thread alone.
#[cfg(feature = "parallel")]
pub fn reader_pool() -> Option<std::sync::Arc<rayon::ThreadPool>> {
    codec_pool()
}

/// The pool a solve's staging thread may compress on, asked for on the solve's own thread.
///
/// `None` when the solve runs on a pool of its own ([`with_codec_pool`]): the staging thread then
/// compresses by itself. It inherits the worker's CPUs. The shared pool must not start under one
/// worker's CPU mask, and the solve holds a thread of its own pool while it waits for the stage,
/// which with one thread would never end.
pub(crate) fn staging_pool() -> Option<std::sync::Arc<CodecPool>> {
    #[cfg(feature = "parallel")]
    if LOCAL_POOL.with_borrow(Option::is_some) {
        return None;
    }
    codec_pool()
}

/// Limit active finalizers to two and reserve at least two codec workers
/// per finalizer when the codec pool has four or more threads.
pub fn writer_count() -> usize {
    #[cfg(feature = "parallel")]
    if codec_pool().is_some_and(|pool| pool.current_num_threads() >= 4) {
        return 2;
    }
    1
}

/// Collects the many small stored chunks of a results file into few system calls.
/// 4 MiB reduces SMB/NAS round-trips while remaining tiny in memory and preserving identical bytes.
const WRITE_BUFFER_BYTES: usize = 4 << 20;

/// Encodes an image and writes it to `path`, which must not exist. The bytes are written to a
/// sibling temporary file first and renamed into place, so a failed write never leaves a partial
/// file at `path`. They are written as they are encoded: no copy of the whole file is held.
pub fn write_new(image: &File, path: &std::path::Path) -> Result<()> {
    write_impl(image, path, false, None)
}

/// As [`write_new`], updating `progress` atomically as chunks are compressed and written.
pub fn write_new_with_progress(
    image: &File,
    path: &std::path::Path,
    progress: Option<&WriteProgress>,
) -> Result<()> {
    write_impl(image, path, false, progress)
}

/// As [`write_new`], but atomically replaces `path` when it already exists (for `--in-place`).
pub fn write_replace(image: &File, path: &std::path::Path) -> Result<()> {
    write_impl(image, path, true, None)
}

/// As [`write_replace`], updating `progress` atomically as chunks are compressed and written.
pub fn write_replace_with_progress(
    image: &File,
    path: &std::path::Path,
    progress: Option<&WriteProgress>,
) -> Result<()> {
    write_impl(image, path, true, progress)
}

fn write_impl(
    image: &File,
    path: &std::path::Path,
    overwrite: bool,
    progress: Option<&WriteProgress>,
) -> Result<()> {
    use std::io::Write as _;
    if !overwrite && path.exists() {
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
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let staging = path.with_file_name(format!(".{name}.partial-{}-{seq}", std::process::id()));
    let f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&staging)?;
    // No fsync: it cost about 3 ms of a 30 ms solve on the Windows test host, and HDF5 (native HEC-RAS)
    // does not sync either. The staging-then-rename still keeps a failed or interrupted
    // write from leaving a partial file at `path`.
    let mut f = std::io::BufWriter::with_capacity(WRITE_BUFFER_BYTES, f);
    let written = writer::encode_to_with_progress(image, &mut f, progress).and_then(|()| f.flush());
    drop(f);
    if let Err(e) = written {
        // A refused or failed encode leaves no staging file either.
        let _ = std::fs::remove_file(&staging);
        return Err(e.into());
    }
    clone::publish_temp(&staging, path, overwrite)
}

#[cfg(all(test, feature = "parallel"))]
mod tests {
    #[test]
    fn io_threads_takes_a_positive_count_or_every_cpu() {
        let cpus = std::thread::available_parallelism().map_or(1, usize::from);
        assert_eq!(super::io_threads(Some("3")), 3);
        assert_eq!(super::io_threads(Some(" 1 ")), 1);
        for ignored in [None, Some(""), Some("0"), Some("-2"), Some("two")] {
            assert_eq!(super::io_threads(ignored), cpus, "{ignored:?}");
        }
    }
}
