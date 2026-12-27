//! Local NVMe staging and asynchronous 16 MiB contiguous flush to network/SMB/NAS destinations.
//!
//! Writing HDF5 files directly to SMB/NAS shares incurs metadata latency and stalls solver
//! threads while network packets drain. With `--stage-dir <LOCAL_DIR>`:
//! 1. The solver / HDF5 writer encodes and writes the finished file to fast local NVMe first.
//! 2. [`flush_staged_file`] (or [`AsyncFlusher`] for multi-storm ensembles) streams the completed
//!    file sequentially in `16 MiB` contiguous chunks to a sibling temporary file at the final
//!    destination, renames it atomically into place, and deletes the local staged copy.

use crate::clone::{CONTIGUOUS_COPY_BYTES, copy_contiguous, publish_file, publish_temp};
use crate::{Error, Result};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::Instant;

/// Metrics for one completed staged-to-destination flush.
#[derive(Debug, Clone)]
pub struct FlushReport {
    pub staged_path: PathBuf,
    pub destination: PathBuf,
    pub bytes: u64,
    pub flush_ms: f64,
    pub throughput_mbs: f64,
    /// `"rename"` when stage and destination share a filesystem; `"stream-16m"` across devices/SMB.
    pub method: &'static str,
}

/// Allocate a collision-free local staging path inside `stage_dir` for a file destined for
/// `final_dest`. Creates `stage_dir` if it does not exist.
pub fn allocate_stage_path(stage_dir: &Path, final_dest: &Path) -> Result<PathBuf> {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    std::fs::create_dir_all(stage_dir)?;
    let leaf = final_dest
        .file_name()
        .ok_or_else(|| Error::new("destination path has no file name"))?
        .to_string_lossy();
    let seq = NEXT.fetch_add(1, Ordering::Relaxed);
    Ok(stage_dir.join(format!(".fu-stage-{}-{seq}-{leaf}", std::process::id())))
}

/// Stream a completed local staged file to `final_dest` in `16 MiB` contiguous chunks, publish
/// atomically, and remove `staged_local`.
///
/// If `staged_local` and `final_dest` reside on the same filesystem, an instant rename is used.
pub fn flush_staged_file(
    staged_local: &Path,
    final_dest: &Path,
    overwrite: bool,
) -> Result<FlushReport> {
    let t0 = Instant::now();
    let publish = || -> Result<_> {
        if !overwrite && final_dest.try_exists()? {
            return Err(Error::new(format!(
                "refusing to overwrite existing file {}",
                final_dest.display()
            )));
        }
        if let Some(parent) = final_dest.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let bytes = std::fs::metadata(staged_local)?.len();
        if publish_file(staged_local, final_dest, overwrite).is_ok() {
            return Ok((bytes, "rename"));
        }

        // Only a disposable sibling is removed if a cross-device publish fails.
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let leaf = final_dest
            .file_name()
            .ok_or_else(|| Error::new("destination path has no file name"))?
            .to_string_lossy();
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let dest_tmp =
            final_dest.with_file_name(format!(".{leaf}.flush-{}-{seq}", std::process::id()));
        let copied = copy_contiguous(staged_local, &dest_tmp, CONTIGUOUS_COPY_BYTES)?;
        if copied != bytes {
            let _ = std::fs::remove_file(&dest_tmp);
            return Err(Error::new(format!("copied {copied} of {bytes} bytes")));
        }
        publish_temp(&dest_tmp, final_dest, overwrite)?;
        let _ = std::fs::remove_file(staged_local);
        Ok((copied, "stream-16m"))
    };
    let (bytes, method) = publish().map_err(|e| {
        Error::new(format!(
            "flush to {} failed: {e}. Result kept at {}",
            final_dest.display(),
            staged_local.display()
        ))
    })?;
    let flush_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(FlushReport {
        staged_path: staged_local.to_path_buf(),
        destination: final_dest.to_path_buf(),
        bytes,
        flush_ms,
        throughput_mbs: if flush_ms > 0.0 {
            bytes as f64 / (1024.0 * 1024.0) / (flush_ms / 1000.0)
        } else {
            0.0
        },
        method,
    })
}

struct FlushJob {
    storm: Option<usize>,
    staged_local: PathBuf,
    final_dest: PathBuf,
    overwrite: bool,
}

/// A publication outcome, including the storm index supplied at handoff.
#[derive(Debug)]
pub struct FlushOutcome {
    pub storm: Option<usize>,
    pub result: Result<FlushReport>,
}

/// Background worker pool that flushes completed local NVMe files to a remote/SMB destination
/// concurrently with subsequent solves and local writes.
pub struct AsyncFlusher {
    tx: Option<mpsc::SyncSender<FlushJob>>,
    workers: Vec<JoinHandle<Vec<FlushOutcome>>>,
}

impl AsyncFlusher {
    /// Start `worker_count` background flush threads with a bounded queue (`queue_depth` slots)
    /// so local NVMe disk usage stays bounded while hiding SMB/NAS latency.
    pub fn new(worker_count: usize, queue_depth: usize) -> Self {
        let count = worker_count.clamp(1, 8);
        let depth = queue_depth.max(count * 2);
        let (tx, rx) = mpsc::sync_channel::<FlushJob>(depth);
        let rx = Arc::new(Mutex::new(rx));
        let workers = (0..count)
            .map(|i| {
                let rx = rx.clone();
                std::thread::Builder::new()
                    .name(format!("fu-async-flush-{i}"))
                    .spawn(move || {
                        let mut reports = Vec::new();
                        loop {
                            let job = {
                                let guard = rx.lock().unwrap_or_else(|e| e.into_inner());
                                guard.recv().ok()
                            };
                            let Some(job) = job else { break };
                            let result = std::panic::catch_unwind(|| {
                                flush_staged_file(&job.staged_local, &job.final_dest, job.overwrite)
                            })
                            .unwrap_or_else(|_| {
                                Err(Error::new(format!(
                                    "flush panicked. Check staged result at {}",
                                    job.staged_local.display()
                                )))
                            });
                            reports.push(FlushOutcome {
                                storm: job.storm,
                                result,
                            });
                        }
                        reports
                    })
                    .expect("spawn async flush worker")
            })
            .collect();
        Self {
            tx: Some(tx),
            workers,
        }
    }

    /// Hand a completed local staged file to the background flush pool.
    pub fn submit(
        &self,
        staged_local: PathBuf,
        final_dest: PathBuf,
        overwrite: bool,
    ) -> Result<()> {
        self.enqueue(None, staged_local, final_dest, overwrite)
    }

    /// Submit a staged storm result and preserve its identity through completion.
    pub fn submit_storm(
        &self,
        storm: usize,
        staged_local: PathBuf,
        final_dest: PathBuf,
        overwrite: bool,
    ) -> Result<()> {
        self.enqueue(Some(storm), staged_local, final_dest, overwrite)
    }

    fn enqueue(
        &self,
        storm: Option<usize>,
        staged_local: PathBuf,
        final_dest: PathBuf,
        overwrite: bool,
    ) -> Result<()> {
        let tx = self.tx.as_ref().expect("finish consumes the flusher");
        tx.send(FlushJob {
            storm,
            staged_local,
            final_dest,
            overwrite,
        })
        .map_err(|e| {
            Error::new(format!(
                "async flush worker channel closed. Result kept at {}",
                e.0.staged_local.display()
            ))
        })
    }

    /// Join every worker, returning successes and failures even in a mixed batch.
    pub fn finish_all(mut self) -> Vec<FlushOutcome> {
        drop(self.tx.take());
        let mut all = Vec::new();
        for worker in self.workers.drain(..) {
            match worker.join() {
                Ok(batch) => all.extend(batch),
                Err(_) => all.push(FlushOutcome {
                    storm: None,
                    result: Err(Error::new("async flush worker panicked")),
                }),
            }
        }
        all
    }

    /// Wait for every queued file, aggregating all failures into one error.
    /// Use [Self::finish_all] to inspect individual outcomes in a mixed batch.
    pub fn finish(self) -> Result<Vec<FlushReport>> {
        let mut reports = Vec::new();
        let mut errors = Vec::new();
        for outcome in self.finish_all() {
            match outcome.result {
                Ok(report) => reports.push(report),
                Err(error) => errors.push(error.to_string()),
            }
        }
        if errors.is_empty() {
            Ok(reports)
        } else {
            Err(Error::new(errors.join("\n")))
        }
    }
}

impl Drop for AsyncFlusher {
    fn drop(&mut self) {
        drop(self.tx.take());
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_publish_keeps_the_only_copy_and_names_it() {
        let dir = std::env::temp_dir().join(format!("fu-flush-fail-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let staged = dir.join("only-copy");
        std::fs::write(&staged, b"new").unwrap();
        let old = dir.join("old");
        std::fs::write(&old, b"old").unwrap();
        let blocked = dir.join("directory");
        std::fs::create_dir_all(&blocked).unwrap();
        // Refusal, invalid copy destination, and a successful copy whose publish fails.
        for (dest, overwrite) in [(&old, false), (&old.join("child"), true), (&blocked, true)] {
            let err = flush_staged_file(&staged, dest, overwrite).unwrap_err();
            assert!(err.to_string().contains(&staged.display().to_string()));
            assert_eq!(std::fs::read(&staged).unwrap(), b"new");
            assert_eq!(std::fs::read(&old).unwrap(), b"old");
            assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 3);
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn finish_joins_later_workers_after_an_error() {
        let dir = std::env::temp_dir().join(format!("fu-flush-join-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let staged = dir.join("staged");
        let dest = dir.join("published");
        std::fs::write(&staged, b"complete").unwrap();
        let good = dest.clone();
        let workers = vec![
            std::thread::spawn(|| {
                vec![FlushOutcome {
                    storm: Some(1),
                    result: Err(Error::new("first")),
                }]
            }),
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(30));
                let result = flush_staged_file(&staged, &good, true);
                vec![
                    FlushOutcome {
                        storm: Some(2),
                        result,
                    },
                    FlushOutcome {
                        storm: Some(3),
                        result: Err(Error::new("last")),
                    },
                ]
            }),
        ];
        let err = AsyncFlusher { tx: None, workers }.finish().unwrap_err();
        assert_eq!(err.to_string(), "first\nlast");
        assert_eq!(std::fs::read(dest).unwrap(), b"complete");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn mixed_batch_returns_every_storm_outcome() {
        let dir = std::env::temp_dir().join(format!("fu-flush-mixed-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let flusher = AsyncFlusher::new(2, 4);
        for i in 0..8 {
            let dest = dir.join(format!("{i}"));
            if i % 2 == 0 {
                std::fs::write(&dest, b"old").unwrap();
            }
            let src = allocate_stage_path(&dir, &dest).unwrap();
            std::fs::write(&src, b"result").unwrap();
            flusher.submit_storm(i, src, dest, false).unwrap();
        }
        let mut results = flusher.finish_all();
        results.sort_by_key(|r| r.storm);
        assert_eq!(results.len(), 8);
        for (i, outcome) in results.into_iter().enumerate() {
            assert_eq!(outcome.storm, Some(i));
            assert_eq!(outcome.result.is_ok(), i % 2 == 1);
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn async_flusher_streams_and_cleans_up_staged_files() {
        let base = std::env::temp_dir().join(format!("fu-flush-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let stage_dir = base.join("stage");
        let dest_dir = base.join("dest");

        let flusher = AsyncFlusher::new(2, 4);
        let mut expected = Vec::new();
        for i in 0..4usize {
            let final_dest = dest_dir.join(format!("storm-{i}.hdf"));
            let staged = allocate_stage_path(&stage_dir, &final_dest).unwrap();
            let payload: Vec<u8> = (0..131_072).map(|k| ((k + i) & 0xFF) as u8).collect();
            std::fs::write(&staged, &payload).unwrap();
            flusher.submit(staged, final_dest.clone(), false).unwrap();
            expected.push((final_dest, payload));
        }
        let reports = flusher.finish().unwrap();
        assert_eq!(reports.len(), 4);
        for (path, payload) in expected {
            assert_eq!(std::fs::read(&path).unwrap(), payload);
        }
        let _ = std::fs::remove_dir_all(&base);
    }
}
