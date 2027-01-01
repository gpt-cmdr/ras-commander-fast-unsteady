//! Write immutable plan chunks and complete, append-only 2D rows to the
//! staging file while the solver runs. Only the superblock is backpatched.
//!
//! A solve that streams a base series hands each finished row to the staging thread through a
//! [`Sink`] and then drops the row from memory. The series' dataset in the final image carries no
//! values; [`Stage::finish`] places the streamed chunks under it and refuses to publish the file
//! when any streamed series is incomplete. Output memory is then bounded by a few rows per series,
//! not by the number of output rows.
use crate::{
    Error, File, Result,
    slim::{FimSlimPolicy, SlimStats, direct_mesh_series},
    writer::{self, Chunk, Index},
};
use std::{
    collections::{BTreeMap, HashMap},
    io::{BufWriter, Seek, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, AtomicUsize, Ordering},
        mpsc,
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

/// The narrowest native series that is streamed. Slim stages accept all positive widths. Native result storage
/// ([`crate::build::result_chunks`]) gives a series at least this many `f32` values wide one row
/// per chunk, so a row can be compressed and written on its own, exactly as the final encoder
/// would write it.
pub const STREAM_MIN_WIDTH: usize = 50_000;

/// One finished output row of a base series.
#[derive(Debug)]
pub struct Row {
    path: String,
    number: usize,
    generation: u64,
    bytes: Vec<u8>,
}

impl Row {
    /// Row `number` of the series at `path`, `values` being that row alone. `None` for a series
    /// narrower than [`STREAM_MIN_WIDTH`], which is stored several rows to a chunk.
    pub fn new(path: String, number: usize, values: &[f32]) -> Option<Self> {
        if values.len() < STREAM_MIN_WIDTH {
            return None;
        }
        Some(Self::from_values(path, number, values, None))
    }

    fn from_values(path: String, number: usize, values: &[f32], factor: Option<f32>) -> Self {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&factor.map_or(v, |f| v * f).to_le_bytes());
        }
        Self {
            path,
            number,
            generation: 0,
            bytes,
        }
    }
}

/// The solve's end of a stage: its row queue, and what stopped the staging thread if an error did.
#[derive(Debug, Clone)]
struct Sender {
    rows: mpsc::SyncSender<Vec<Row>>,
    stopped: Arc<OnceLock<String>>,
    slim: Option<Arc<SlimStage>>,
}

thread_local! {
    static ACTIVE:std::cell::RefCell<Option<Sender>>=const{std::cell::RefCell::new(None)};
    static FACTOR:std::cell::Cell<Option<RowFactor>>=const{std::cell::Cell::new(None)};
}

/// The factor every value of a row of the streamed series at `path` is multiplied by, in
/// binary32, before the row is stored; `None` for a series the conversion does not cover.
pub type RowFactor = fn(path: &str) -> Option<f32>;

/// Run `run` with every sink taken on this thread inside it ([`Sink::current`]) converting the
/// rows it makes ([`Sink::row`]): the results of an SI plan are computed in US Customary units
/// and stored in SI units.
pub fn converting_rows<T>(factor: RowFactor, run: impl FnOnce() -> T) -> T {
    struct Restore(Option<RowFactor>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FACTOR.set(self.0.take());
        }
    }
    let _restore = Restore(FACTOR.replace(Some(factor)));
    run()
}

/// Whether a staged solve is running on this thread ([`Stage::during`]). Unlike
/// [`Sink::current`] this takes no sink and no generation: an output uses it at construction to
/// reserve one row, not every row, for a series wide enough to be streamed.
pub fn is_active() -> bool {
    ACTIVE.with_borrow(Option::is_some)
}

/// A slim stage uses the same policy and plan beds as the final summary pass.
#[derive(Debug, Clone)]
pub struct SlimStage {
    pub policy: FimSlimPolicy,
    pub beds: Option<Arc<BTreeMap<String, Vec<f32>>>>,
}

/// Whether even narrow series should reserve just one row on the solver thread.
pub fn is_slim() -> bool {
    ACTIVE.with_borrow(|tx| tx.as_ref().is_some_and(|tx| tx.slim.is_some()))
}

/// Check a series before allocating device output buffers on the solver thread.
pub fn keeps_series(leaf: &str, has_face_flow: bool) -> bool {
    ACTIVE.with_borrow(|tx| {
        tx.as_ref()
            .and_then(|tx| tx.slim.as_ref())
            .is_none_or(|config| config.policy.keeps_series(leaf, has_face_flow))
    })
}

/// A writer of rows into the stage that was active on the thread that took it.
///
/// Each sink has its own generation. Rows are matched to their series by path and generation, so
/// rows from an earlier attempt at the same series, or from another output, never stand in for
/// the series the final image names.
#[derive(Debug, Clone)]
pub struct Sink {
    tx: Sender,
    generation: u64,
    /// The conversion in force when the sink was taken ([`converting_rows`]).
    factor: Option<RowFactor>,
}

impl Sink {
    /// The sink of the stage running on this thread ([`Stage::during`]), with a fresh
    /// generation, or `None` outside a staged solve.
    pub fn current() -> Option<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        ACTIVE.with_borrow(|tx| {
            tx.clone().map(|tx| Self {
                tx,
                generation: NEXT.fetch_add(1, Ordering::Relaxed),
                factor: FACTOR.get(),
            })
        })
    }

    /// Carried with the sink when a recorder moves to a different thread.
    pub fn slim_policy(&self) -> Option<&FimSlimPolicy> {
        self.tx.slim.as_ref().map(|slim| &slim.policy)
    }

    /// Row `number` of the series at `path` as this sink stores it: [`Row::new`], each value
    /// first multiplied by the factor of the series when the sink converts its rows
    /// ([`converting_rows`]). A series without a factor is an error.
    pub fn row(
        &self,
        path: String,
        number: usize,
        values: &[f32],
    ) -> std::result::Result<Option<Row>, String> {
        if values.is_empty() || (self.tx.slim.is_none() && values.len() < STREAM_MIN_WIDTH) {
            return Ok(None);
        }
        let factor = self
            .factor
            .map(|get| {
                get(&path)
                    .ok_or_else(|| format!("{path}: no unit conversion for this streamed series"))
            })
            .transpose()?;
        Ok(Some(Row::from_values(path, number, values, factor)))
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Hand complete, immutable rows to the staging thread, in row order per series. Blocks
    /// while the staging thread is a batch behind, which bounds the rows held in memory. The error
    /// is what stopped the staging thread, a full disk for one: the solve cannot publish a result
    /// any more and should end.
    pub fn send(&self, mut rows: Vec<Row>) -> std::result::Result<(), String> {
        if rows.is_empty() {
            return Ok(());
        }
        for row in &mut rows {
            row.generation = self.generation;
        }
        let sent = self.tx.rows.send(rows);
        sent.map_err(|_| match self.tx.stopped.get() {
            Some(error) => format!("the HDF staging file cannot be written: {error}"),
            None => "the HDF stage has ended".to_owned(),
        })
    }
}

/// A base series whose rows were streamed: the dataset at `path` of the final image must take
/// rows `0..rows` of `width` values from the sink of `generation`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Streamed {
    pub path: String,
    pub generation: u64,
    pub rows: usize,
    pub width: usize,
}

/// The stored rows of one series from one sink.
struct Rows {
    width: usize,
    /// False after a gap, a repeated row or a change of width.
    in_order: bool,
    index: Index,
    count: usize,
    stats: SlimStats,
}

/// A single reusable row-major band. The local dataset lets both encoders use the same
/// edge padding, byte shuffle and deflater. Only offsets survive a flush.
struct Band {
    dataset: crate::Dataset,
    rows: Rows,
}

impl Band {
    fn new(path: &str, width: usize, steps: u64) -> Result<Self> {
        let bytes = usize::try_from(steps)
            .ok()
            .and_then(|steps| steps.checked_mul(width))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| Error::new("slim band size overflow"))?;
        let mut dataset = crate::build::f32_streamed_dataset(path, &[0, width as u64], vec![]);
        dataset
            .data
            .try_reserve_exact(bytes)
            .map_err(|e| Error::new(format!("{path}: {e}")))?;
        Ok(Self {
            dataset,
            rows: Rows {
                width,
                in_order: true,
                count: 0,
                index: Vec::new(),
                stats: SlimStats::default(),
            },
        })
    }

    fn flush(
        &mut self,
        prefix: &mut Prefix,
        slim: &SlimStage,
        pool: Option<&crate::CodecPool>,
    ) -> Result<()> {
        let d = &mut self.dataset;
        if d.data.is_empty() {
            return Ok(());
        }
        let started = Instant::now();
        let (mesh, leaf) = direct_mesh_series(&d.name)
            .ok_or_else(|| Error::new(format!("{}: expected a mesh time series", d.name)))?;
        let beds = slim
            .beds
            .as_ref()
            .and_then(|m| m.get(mesh))
            .map(Vec::as_slice);
        let width = self.rows.width;
        let height = d.data.len() / 4 / width;
        let first = self.rows.count - height;
        self.rows
            .stats
            .process_series(leaf, &mut d.data, width, beds, slim.policy.quantize_ft);
        // Clip the time chunk only when the entire run was shorter than one band.
        d.shape = Some(vec![height as u64, width as u64]);
        d.storage = slim
            .policy
            .series_storage(&[self.rows.count as u64, width as u64]);
        let chunks = d.storage.chunks.as_deref().unwrap();
        let tiles = width.div_ceil(chunks[1] as usize);
        prefix.metrics.compress_time += started.elapsed();
        // Bound encoded scratch independently of the number of spatial tiles.
        #[cfg(feature = "parallel")]
        let batch = pool.map_or(1, |p| p.current_num_threads().min(8));
        #[cfg(not(feature = "parallel"))]
        let batch = {
            let _ = pool;
            1
        };
        let encode = |k| writer::chunk_at(d, chunks, k);
        for start in (0..tiles).step_by(batch) {
            let started = Instant::now();
            let range = start..(start + batch).min(tiles);
            #[cfg(feature = "parallel")]
            let encoded: Vec<_> = if let Some(pool) = pool.filter(|_| range.len() > 1) {
                use rayon::prelude::*;
                pool.install(|| range.into_par_iter().map(encode).collect())
            } else {
                range.map(encode).collect()
            };
            #[cfg(not(feature = "parallel"))]
            let encoded: Vec<_> = range.map(encode).collect();
            prefix.metrics.compress_time += started.elapsed();
            let write = Instant::now();
            for (mut origin, bytes) in encoded {
                origin[0] += first as u64;
                let size =
                    u32::try_from(bytes.len()).map_err(|_| Error::new("oversized slim chunk"))?;
                self.rows.index.push((origin, size, prefix.append(&bytes)?));
                prefix.metrics.row_bytes += bytes.len() as u64;
                prefix.metrics.row_chunks += 1;
            }
            prefix.metrics.row_write_time += write.elapsed();
        }
        d.data.clear();
        Ok(())
    }
}

/// Time spent by a single staging worker, overlapping the hydraulic loop.
#[derive(Debug, Default, Clone)]
pub struct Metrics {
    /// Only value counts for the selected generations. Metadata and summaries come from
    /// `apply_fim_slim_with_beds` on the final image.
    pub slim_values: SlimStats,
    #[cfg(test)]
    peak_band_bytes: usize,
    pub template_bytes: u64,
    pub row_bytes: u64,
    pub rows: usize,
    pub row_chunks: usize,
    pub template_time: Duration,
    pub compress_time: Duration,
    pub row_write_time: Duration,
    pub drain_time: Duration,
    /// How the template prefix was created: `"overlapped-stream"`, `"reflink-ficlone"`,
    /// or `"reflink-refs"`.
    pub clone_method: &'static str,
}

/// Optional controls for [`Stage::start_with_options`].
#[derive(Debug, Default, Clone)]
pub struct StageOptions {
    /// When true (`--in-place`), atomically replace an existing destination file on publish.
    pub overwrite_dest: bool,
    /// Optional path to a cached raw-chunk prefix file (`.fuprefix`) that can be cloned in O(1)
    /// via filesystem CoW reflink (`FICLONE` / `FSCTL_DUPLICATE_EXTENTS_TO_FILE`) when supported.
    pub prefix_cache_path: Option<PathBuf>,
}

pub struct Stage {
    sender: Option<Sender>,
    worker: Option<JoinHandle<Result<Prefix>>>,
    destination: PathBuf,
    overwrite_dest: bool,
}

struct Temporary(PathBuf);
impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

type CopiedMap = HashMap<String, (Arc<Vec<Chunk>>, Index)>;

struct Prefix {
    file: BufWriter<std::fs::File>,
    temp: Temporary,
    at: u64,
    metrics: Metrics,
    copied: CopiedMap,
    rows: HashMap<(String, u64), Rows>,
}

impl Prefix {
    fn append(&mut self, bytes: &[u8]) -> Result<u64> {
        let at = self.at;
        self.file.write_all(bytes)?;
        self.at += bytes.len() as u64;
        Ok(at)
    }

    /// Build the raw-chunk index offsets matching [`Self::fill`] without writing bytes (used
    /// when the prefix file was cloned in O(1) via CoW reflink).
    fn compute_template_index(template: &File) -> (u64, CopiedMap) {
        let mut at = 48u64;
        let mut copied = HashMap::new();
        for d in &template.datasets {
            if let Some(raw) = &d.raw_chunks {
                let mut index = Vec::with_capacity(raw.len());
                for (offset, bytes) in raw.iter() {
                    let len = bytes.len() as u32;
                    index.push((offset.clone(), len, at));
                    at += u64::from(len);
                }
                copied.insert(d.name.clone(), (raw.clone(), index));
            }
        }
        (at, copied)
    }

    /// `lanes` and `pool` are read on the solve's thread, not here ([`crate::staging_pool`]).
    fn fill(
        mut self,
        template: Arc<File>,
        rx: &mpsc::Receiver<Vec<Row>>,
        lanes: usize,
        pool: Option<Arc<crate::CodecPool>>,
        already_cloned: Option<&'static str>,
        slim: Option<&SlimStage>,
    ) -> Result<Self> {
        if let Some(method) = already_cloned {
            self.metrics.clone_method = method;
            drop(template);
        } else {
            let begin = Instant::now();
            // Limit simultaneous multi-GB copies without holding a permit while
            // waiting for future snapshots. No codec thread waits for these locks.
            static LANES: [Mutex<()>; 2] = [Mutex::new(()), Mutex::new(())];
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let lane = NEXT.fetch_add(1, Ordering::Relaxed) % lanes;
            let copy = LANES[lane].lock().unwrap_or_else(|err| err.into_inner());
            self.append(&[0; 48])?;
            for d in &template.datasets {
                if let Some(raw) = &d.raw_chunks {
                    let mut index = Vec::with_capacity(raw.len());
                    for (offset, bytes) in raw.iter() {
                        index.push((offset.clone(), bytes.len() as u32, self.append(bytes)?));
                    }
                    self.copied.insert(d.name.clone(), (raw.clone(), index));
                }
            }
            drop(copy);
            self.metrics.template_time = begin.elapsed();
            self.metrics.template_bytes = self.at - 48;
            self.metrics.clone_method = "overlapped-stream";
            drop(template);
        }
        if let Some(slim) = slim {
            return self.fill_slim(rx, pool.as_deref(), slim);
        }
        for batch in rx {
            // The stage's own end marker ([`Stage::end_rows`]): sinks never send an empty batch,
            // and outputs may still hold theirs.
            if batch.is_empty() {
                break;
            }
            let started = Instant::now();
            let compress = |row: Row| {
                let bytes = writer::zlib(&row.bytes, 1);
                let width = row.bytes.len() / 4;
                (row.path, row.generation, row.number, width, bytes)
            };
            #[cfg(feature = "parallel")]
            let encoded: Vec<_> = if let Some(pool) = &pool {
                use rayon::prelude::*;
                pool.install(|| batch.into_par_iter().map(compress).collect())
            } else {
                batch.into_iter().map(compress).collect()
            };
            #[cfg(not(feature = "parallel"))]
            let encoded: Vec<_> = {
                let _ = &pool;
                batch.into_iter().map(compress).collect()
            };
            self.metrics.compress_time += started.elapsed();
            let write = Instant::now();
            self.metrics.rows += encoded.len();
            self.metrics.row_chunks += encoded.len();
            for (path, generation, number, width, bytes) in encoded {
                self.metrics.row_bytes += bytes.len() as u64;
                let at = self.append(&bytes)?;
                let rows = self.rows.entry((path, generation)).or_insert_with(|| Rows {
                    width,
                    in_order: true,
                    index: Vec::new(),
                    count: 0,
                    stats: SlimStats::default(),
                });
                rows.count += 1;
                if rows.index.len() != number || rows.width != width {
                    // A replay or a gap invalidates the entire series.
                    rows.in_order = false;
                }
                rows.index
                    .push((vec![number as u64, 0], bytes.len() as u32, at));
            }
            self.metrics.row_write_time += write.elapsed();
        }
        Ok(self)
    }

    fn fill_slim(
        mut self,
        rx: &mpsc::Receiver<Vec<Row>>,
        pool: Option<&crate::CodecPool>,
        slim: &SlimStage,
    ) -> Result<Self> {
        use std::collections::hash_map::Entry;
        let mut bands = HashMap::new();
        let steps = slim.policy.time_chunk_steps;
        for batch in rx {
            if batch.is_empty() {
                break;
            }
            for row in batch {
                let width = row.bytes.len() / 4;
                let band = match bands.entry((row.path, row.generation)) {
                    Entry::Occupied(e) => e.into_mut(),
                    Entry::Vacant(e) => {
                        let band = Band::new(&e.key().0, width, steps)?;
                        e.insert(band)
                    }
                };
                if band.rows.count != row.number || band.rows.width != width {
                    band.rows.in_order = false;
                    continue;
                }
                band.dataset.data.extend_from_slice(&row.bytes);
                #[cfg(test)]
                {
                    self.metrics.peak_band_bytes = self
                        .metrics
                        .peak_band_bytes
                        .max(band.dataset.data.capacity());
                }
                band.rows.count += 1;
                self.metrics.rows += 1;
                if (band.rows.count as u64).is_multiple_of(steps) {
                    band.flush(&mut self, slim, pool)?;
                }
            }
        }
        for (key, mut band) in bands {
            band.flush(&mut self, slim, pool)?;
            self.rows.insert(key, band.rows);
        }
        Ok(self)
    }

    fn finish(
        mut self,
        image: &File,
        streamed: &[Streamed],
        destination: &Path,
        overwrite_dest: bool,
        progress: Option<&crate::WriteProgress>,
        slim: Option<&SlimStage>,
    ) -> Result<Metrics> {
        let mut expected: HashMap<&str, &Streamed> = HashMap::with_capacity(streamed.len());
        for s in streamed {
            if expected.insert(s.path.as_str(), s).is_some() {
                return Err(Error::new(format!("{}: streamed twice", s.path)));
            }
        }
        let mut placed = Vec::with_capacity(image.datasets.len());
        for d in &image.datasets {
            if let Some(raw) = &d.raw_chunks {
                // Linked inflow replacement drops the old raw chunks.
                placed.push(
                    self.copied
                        .remove(&d.name)
                        .and_then(|(original, index)| Arc::ptr_eq(raw, &original).then_some(index)),
                );
                continue;
            }
            let Some(s) = expected.remove(d.name.as_str()) else {
                placed.push(None);
                continue;
            };
            let rows = self.rows.remove(&(s.path.clone(), s.generation));
            let shape = [s.rows as u64, s.width as u64];
            let storage = match slim {
                Some(slim) => slim.policy.series_storage(&shape),
                None => writer::Storage {
                    chunks: Some(vec![1, shape[1]]),
                    deflate: Some(1),
                    shuffle: false,
                },
            };
            let complete = rows.as_ref().is_some_and(|r| {
                r.in_order
                    && r.width == s.width
                    && r.count == s.rows
                    && s.rows > 0
                    && s.width > 0
                    && storage.chunks.as_ref().is_some_and(|c| {
                        shape[0].div_ceil(c[0]) * shape[1].div_ceil(c[1]) == r.index.len() as u64
                    })
            });
            let layout = d.dtype == crate::build::F32
                && d.shape.as_deref() == Some(&shape[..])
                && d.storage == storage
                && d.data.is_empty();
            if !complete || !layout {
                return Err(Error::new(format!(
                    "{}: the streamed series is incomplete or does not match its dataset \
                     ({} of {} rows staged)",
                    d.name,
                    rows.map_or(0, |r| r.count),
                    s.rows
                )));
            }
            placed.push(rows.map(|r| {
                self.metrics.slim_values.add_values(&r.stats);
                r.index
            }));
        }
        if let Some(path) = expected.keys().next() {
            return Err(Error::new(format!(
                "{path}: a streamed series has no dataset in the results"
            )));
        }
        let mut block = [0; 48];
        writer::encode_body(
            image,
            &mut self.file,
            &placed,
            self.at,
            Some(&mut block),
            progress,
        )?;
        self.file.rewind()?;
        self.file.write_all(&block)?;
        self.file.flush()?;
        drop(self.file);
        crate::clone::publish_file(&self.temp.0, destination, overwrite_dest)?;
        Ok(self.metrics)
    }
}

impl Stage {
    /// Start after admission. Any early exit drops the unpublished sibling.
    pub fn start(template: Arc<File>, path: &Path) -> Result<Self> {
        Self::start_with_options(template, path, StageOptions::default())
    }

    /// Write a reusable raw-chunk prefix cache file (`.fuprefix`) atomically so subsequent
    /// solves on reflink-capable filesystems (XFS/Btrfs/ReFS) can CoW-clone the template in O(1).
    pub fn write_prefix_cache(template: &File, cache_path: &Path) -> Result<u64> {
        if let Some(parent) = cache_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let name = cache_path
            .file_name()
            .ok_or_else(|| Error::new("prefix cache path has no file name"))?
            .to_string_lossy();
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let seq = NEXT.fetch_add(1, Ordering::Relaxed);
        let tmp = cache_path.with_file_name(format!(".{name}.tmp-{}-{seq}", std::process::id()));
        let f = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&tmp)?;
        let mut w = BufWriter::with_capacity(crate::clone::CONTIGUOUS_COPY_BYTES, f);
        let mut at = 48u64;
        let res = (|| -> std::io::Result<()> {
            w.write_all(&[0; 48])?;
            for d in &template.datasets {
                if let Some(raw) = &d.raw_chunks {
                    for (_, bytes) in raw.iter() {
                        w.write_all(bytes)?;
                        at += bytes.len() as u64;
                    }
                }
            }
            w.flush()
        })();
        drop(w);
        if let Err(e) = res {
            let _ = std::fs::remove_file(&tmp);
            return Err(e.into());
        }
        crate::clone::publish_temp(&tmp, cache_path, true)?;
        Ok(at)
    }

    /// Start an overlapped HDF staging worker with optional CoW reflink prefix cloning and
    /// `--in-place` atomic overwrite support.
    pub fn start_with_options(
        template: Arc<File>,
        path: &Path,
        opts: StageOptions,
    ) -> Result<Self> {
        Self::start_inner(template, path, opts, None)
    }

    /// Stream every kept mesh series in horizontal tiles, including narrow meshes.
    pub fn start_slim(
        template: Arc<File>,
        path: &Path,
        opts: StageOptions,
        slim: SlimStage,
    ) -> Result<Self> {
        slim.policy.validate().map_err(Error::new)?;
        Self::start_inner(template, path, opts, Some(Arc::new(slim)))
    }

    fn start_inner(
        template: Arc<File>,
        path: &Path,
        opts: StageOptions,
        slim: Option<Arc<SlimStage>>,
    ) -> Result<Self> {
        if !opts.overwrite_dest && path.try_exists()? {
            return Err(Error::new(format!(
                "refusing to overwrite existing file {}",
                path.display()
            )));
        }
        let name = path
            .file_name()
            .ok_or_else(|| Error::new("output path has no file name"))?
            .to_string_lossy();
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = path.with_file_name(format!(".{name}.partial-{}-{seq}", std::process::id()));

        // Fast path: if a matching prefix cache exists on a CoW reflink filesystem (XFS/Btrfs/ReFS),
        // clone the multi-GB raw-chunk prefix in O(1) without copying any data blocks.
        let mut reflink_state = None;
        if let Some(ref prefix_path) = opts.prefix_cache_path
            && let Ok(meta) = std::fs::metadata(prefix_path)
        {
            let (expected_len, copied) = Prefix::compute_template_index(&template);
            if meta.len() == expected_len {
                let t_ref = Instant::now();
                if let Ok(Some(method)) = crate::clone::try_reflink(prefix_path, &tmp) {
                    let mut file = std::fs::OpenOptions::new()
                        .read(true)
                        .write(true)
                        .open(&tmp)?;
                    file.seek(std::io::SeekFrom::Start(expected_len))?;
                    reflink_state = Some((file, expected_len, copied, method, t_ref.elapsed()));
                }
            }
        }

        let (prefix, already_cloned) = match reflink_state {
            Some((file, expected_len, copied, method, elapsed)) => (
                Prefix {
                    file: BufWriter::with_capacity(crate::clone::CONTIGUOUS_COPY_BYTES, file),
                    temp: Temporary(tmp),
                    at: expected_len,
                    metrics: Metrics {
                        template_bytes: expected_len.saturating_sub(48),
                        template_time: elapsed,
                        clone_method: method.as_str(),
                        ..Default::default()
                    },
                    copied,
                    rows: HashMap::new(),
                },
                Some(method.as_str()),
            ),
            None => {
                let file = std::fs::OpenOptions::new()
                    .create_new(true)
                    .write(true)
                    .open(&tmp)?;
                (
                    Prefix {
                        file: BufWriter::with_capacity(crate::clone::CONTIGUOUS_COPY_BYTES, file),
                        temp: Temporary(tmp),
                        at: 0,
                        metrics: Metrics::default(),
                        copied: HashMap::new(),
                        rows: HashMap::new(),
                    },
                    None,
                )
            }
        };
        let (tx, rx) = mpsc::sync_channel(1);
        let stopped = Arc::new(OnceLock::new());
        let tx = Sender {
            rows: tx,
            stopped: stopped.clone(),
            slim: slim.clone(),
        };
        let (lanes, pool) = (crate::writer_count(), crate::staging_pool());
        let worker = std::thread::Builder::new()
            .name("hdf-stage".into())
            .spawn(move || {
                let filled =
                    prefix.fill(template, &rx, lanes, pool, already_cloned, slim.as_deref());
                if let Err(error) = &filled {
                    // Before `rx` goes, which is what a sink notices.
                    let _ = stopped.set(error.to_string());
                }
                filled
            })?;
        Ok(Self {
            sender: Some(tx),
            worker: Some(worker),
            destination: path.into(),
            overwrite_dest: opts.overwrite_dest,
        })
    }

    /// Install this solve's sink only for the duration of the model run ([`Sink::current`]).
    /// Rows sent for a series are final: do not modify that series after sending them.
    pub fn during<T>(&self, run: impl FnOnce() -> T) -> T {
        struct Restore(Option<Sender>);
        impl Drop for Restore {
            fn drop(&mut self) {
                ACTIVE.set(self.0.take());
            }
        }
        let _restore = Restore(ACTIVE.replace(self.sender.clone()));
        run()
    }

    /// Add the metadata, indexes and remaining results, then publish. Every series of
    /// `streamed` must be complete in the staging file and name a valueless dataset of `image`
    /// with the selected layout. Otherwise nothing is published.
    pub fn finish(self, image: &File, streamed: &[Streamed]) -> Result<Metrics> {
        self.finish_with_progress(image, streamed, None)
    }

    /// As [`Self::finish`], updating `progress` atomically during the final encode and write.
    pub fn finish_with_progress(
        mut self,
        image: &File,
        streamed: &[Streamed],
        progress: Option<&crate::WriteProgress>,
    ) -> Result<Metrics> {
        let started = Instant::now();
        let slim = self.sender.as_ref().and_then(|tx| tx.slim.clone());
        self.end_rows();
        let mut prefix = self
            .worker
            .take()
            .unwrap()
            .join()
            .map_err(|_| Error::new("HDF staging worker panicked"))??;
        prefix.metrics.drain_time = started.elapsed();
        prefix.finish(
            image,
            streamed,
            &self.destination,
            self.overwrite_dest,
            progress,
            slim.as_deref(),
        )
    }
}

impl Stage {
    /// Tell the staging thread that no more rows follow. Rows sent after this are not written,
    /// and a series missing them is refused at [`Stage::finish`]. Sinks held by outputs that
    /// outlive the solve do not keep the staging thread waiting.
    fn end_rows(&mut self) {
        if let Some(tx) = self.sender.take() {
            // Fails only when the staging thread already stopped on an error.
            let _ = tx.rows.send(Vec::new());
        }
    }
}

impl Drop for Stage {
    fn drop(&mut self) {
        self.end_rows();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod slim;

    #[test]
    fn a_row_sent_after_the_stage_stopped_reports_what_stopped_it() {
        let (rows, received) = mpsc::sync_channel(1);
        let stopped = Arc::new(OnceLock::new());
        let sink = Sink {
            tx: Sender {
                rows,
                stopped: stopped.clone(),
                slim: None,
            },
            generation: 1,
            factor: None,
        };
        let row = || vec![Row::new("a".into(), 0, &[0.0; STREAM_MIN_WIDTH]).unwrap()];
        sink.send(row()).unwrap();
        stopped.set("no space left on device".into()).unwrap();
        drop(received);
        let error = sink.send(row()).unwrap_err();
        assert!(error.ends_with("no space left on device"), "{error}");
        // Nothing to write is no error.
        sink.send(Vec::new()).unwrap();
    }
}
