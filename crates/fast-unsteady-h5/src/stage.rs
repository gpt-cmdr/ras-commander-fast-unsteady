//! Write immutable plan chunks and complete, append-only 2D rows to the
//! staging file while the solver runs. Only the superblock is backpatched.
use crate::{
    Error, File, Result,
    writer::{self, Chunk, Index},
};
use std::{
    collections::HashMap,
    io::{BufWriter, Seek, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

pub struct Row {
    path: String,
    number: usize,
    bytes: Vec<u8>,
}

impl Row {
    /// Only full-width, one-row chunks can be sealed before the last step.
    pub fn latest(path: String, width: usize, values: &[f32]) -> Option<Self> {
        if width < 50_000 || values.is_empty() || !values.len().is_multiple_of(width) {
            return None;
        }
        let number = values.len() / width - 1;
        let bytes = values[number * width..]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        Some(Self {
            path,
            number,
            bytes,
        })
    }
}

type Sender = mpsc::SyncSender<Vec<Row>>;
thread_local! {
    static ACTIVE:std::cell::RefCell<Option<Sender>>=const{std::cell::RefCell::new(None)};
}

/// Supply complete, immutable rows in order on the solve thread only.
/// Other threads and solves without an active stage do no work.
pub fn submit(rows: impl FnOnce() -> Vec<Row>) {
    ACTIVE.with_borrow(|tx| {
        if let Some(tx) = tx {
            let batch = rows();
            if !batch.is_empty() {
                // A disconnected writer returns its I/O error from finish.
                let _ = tx.send(batch);
            }
        }
    });
}

/// Time spent by a single staging worker, overlapping the hydraulic loop.
#[derive(Default)]
pub struct Metrics {
    pub template_bytes: u64,
    pub row_bytes: u64,
    pub rows: usize,
    pub template_time: Duration,
    pub compress_time: Duration,
    pub row_write_time: Duration,
    pub drain_time: Duration,
}

pub struct Stage {
    sender: Option<Sender>,
    worker: Option<JoinHandle<Result<Prefix>>>,
    destination: PathBuf,
}

struct Temporary(PathBuf);
impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

struct Prefix {
    file: BufWriter<std::fs::File>,
    temp: Temporary,
    at: u64,
    metrics: Metrics,
    copied: HashMap<String, (Arc<Vec<Chunk>>, Index)>,
    rows: HashMap<String, (usize, Index)>,
}

impl Prefix {
    fn append(&mut self, bytes: &[u8]) -> Result<u64> {
        let at = self.at;
        self.file.write_all(bytes)?;
        self.at += bytes.len() as u64;
        Ok(at)
    }

    /// `lanes` and `pool` are read on the solve's thread, not here ([`crate::staging_pool`]).
    fn fill(
        mut self,
        template: Arc<File>,
        rx: mpsc::Receiver<Vec<Row>>,
        lanes: usize,
        pool: Option<Arc<crate::CodecPool>>,
    ) -> Result<Self> {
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
        drop(template);
        for batch in rx {
            let started = Instant::now();
            let compress = |row: Row| {
                let bytes = writer::zlib(&row.bytes, 1);
                (row.path, row.number, row.bytes.len() / 4, bytes)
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
            for (path, number, width, bytes) in encoded {
                self.metrics.row_bytes += bytes.len() as u64;
                let at = self.append(&bytes)?;
                let (cols, index) = self.rows.entry(path).or_insert_with(|| (width, Vec::new()));
                if index.len() != number || *cols != width {
                    // A replay or a gap invalidates the entire series.
                    *cols = 0;
                }
                index.push((vec![number as u64, 0], bytes.len() as u32, at));
            }
            self.metrics.row_write_time += write.elapsed();
        }
        Ok(self)
    }

    fn finish(mut self, image: &File, destination: &Path) -> Result<Metrics> {
        let placed: Vec<_> = image
            .datasets
            .iter()
            .map(|d| {
                if let Some(raw) = &d.raw_chunks {
                    let (original, index) = self.copied.remove(&d.name)?;
                    // Linked inflow replacement drops the old raw chunks.
                    return Arc::ptr_eq(raw, &original).then_some(index);
                }
                let (cols, index) = self.rows.remove(&d.name)?;
                (cols != 0
                    && d.dtype == crate::build::F32
                    && d.shape.as_deref() == Some(&[index.len() as u64, cols as u64])
                    && d.storage.chunks.as_deref() == Some(&[1, cols as u64])
                    && d.storage.deflate == Some(1)
                    && !d.storage.shuffle)
                    .then_some(index)
            })
            .collect();
        let mut block = [0; 48];
        writer::encode_body(image, &mut self.file, &placed, self.at, Some(&mut block))?;
        self.file.rewind()?;
        self.file.write_all(&block)?;
        self.file.flush()?;
        drop(self.file);
        if destination.try_exists()? {
            return Err(Error::new(format!(
                "destination appeared during write: {}",
                destination.display()
            )));
        }
        std::fs::rename(&self.temp.0, destination)?;
        Ok(self.metrics)
    }
}

impl Stage {
    /// Start after admission. Any early exit drops the unpublished sibling.
    pub fn start(template: Arc<File>, path: &Path) -> Result<Self> {
        if path.try_exists()? {
            return Err(Error::new(format!(
                "refusing to overwrite existing file {}",
                path.display()
            )));
        }
        let name = path
            .file_name()
            .ok_or_else(|| Error::new("output path has no file name"))?
            .to_string_lossy();
        let tmp = path.with_file_name(format!(".{name}.partial-{}", std::process::id()));
        let file = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&tmp)?;
        let prefix = Prefix {
            file: BufWriter::with_capacity(crate::WRITE_BUFFER_BYTES, file),
            temp: Temporary(tmp),
            at: 0,
            metrics: Metrics::default(),
            copied: HashMap::new(),
            rows: HashMap::new(),
        };
        let (tx, rx) = mpsc::sync_channel(1);
        let (lanes, pool) = (crate::writer_count(), crate::staging_pool());
        let worker = std::thread::Builder::new()
            .name("hdf-stage".into())
            .spawn(move || prefix.fill(template, rx, lanes, pool))?;
        Ok(Self {
            sender: Some(tx),
            worker: Some(worker),
            destination: path.into(),
        })
    }

    /// Install this solve's sink only for the duration of the model run.
    /// The complete rows submitted for a path are authoritative. Do not
    /// modify or replace that series after submitting it.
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

    /// Add the metadata, indexes and remaining results, then publish.
    /// Submitted values must be the final values for their paths in `image`.
    pub fn finish(mut self, image: &File) -> Result<Metrics> {
        let started = Instant::now();
        self.sender.take();
        let mut prefix = self
            .worker
            .take()
            .unwrap()
            .join()
            .map_err(|_| Error::new("HDF staging worker panicked"))??;
        prefix.metrics.drain_time = started.elapsed();
        prefix.finish(image, &self.destination)
    }
}

impl Drop for Stage {
    fn drop(&mut self) {
        self.sender.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
