//! Output rows built on a thread of their own while the device computes the next steps.
//!
//! The solver thread takes one of a fixed number of buffers ([`RowWriter::reserve`]), queues the
//! device copy into it and hands the row over ([`RowWriter::queue`]). The writer thread takes the
//! rows in order and gives each buffer back when its row is recorded, so the solver waits only
//! when every buffer is still in use.

use std::sync::mpsc::{Receiver, SyncSender, TryRecvError, channel, sync_channel};
use std::thread::{Scope, ScopedJoinHandle};

pub(crate) struct RowWriter<'scope, J, T> {
    rows: Option<SyncSender<J>>,
    free: Receiver<()>,
    worker: Option<ScopedJoinHandle<'scope, Result<T, String>>>,
}

impl<'scope, J: Send + 'scope, T: Send + 'scope> RowWriter<'scope, J, T> {
    /// Record every queued row into `state` with `write`, `buffers` rows in flight at most.
    pub(crate) fn start(
        scope: &'scope Scope<'scope, '_>,
        buffers: usize,
        mut state: T,
        mut write: impl FnMut(&mut T, J) -> Result<(), String> + Send + 'scope,
    ) -> Self {
        let (rows, queue) = sync_channel::<J>(buffers);
        let (give_back, free) = channel();
        for _ in 0..buffers {
            // The receiver is held right here.
            let _ = give_back.send(());
        }
        let worker = scope.spawn(move || {
            for row in queue {
                write(&mut state, row)?;
                // A solver that stopped early no longer asks for buffers.
                let _ = give_back.send(());
            }
            Ok(state)
        });
        Self {
            rows: Some(rows),
            free,
            worker: Some(worker),
        }
    }

    /// Take a buffer, waiting while all of them hold rows not yet recorded.
    pub(crate) fn reserve(&mut self) -> Result<(), String> {
        match self.free.try_recv() {
            Ok(()) => return Ok(()),
            Err(TryRecvError::Disconnected) => return Err(self.failure()),
            Err(TryRecvError::Empty) => {}
        }
        let started = std::time::Instant::now();
        let taken = self.free.recv();
        fast_unsteady_gpu_dw_cuda::record_slot_wait(started.elapsed().as_secs_f64());
        taken.map_err(|_| self.failure())
    }

    /// Hand over the row whose buffer was taken last.
    pub(crate) fn queue(&mut self, row: J) -> Result<(), String> {
        match self.rows.as_ref().map(|rows| rows.send(row)) {
            Some(Ok(())) => Ok(()),
            _ => Err(self.failure()),
        }
    }

    /// Wait until every row is recorded.
    pub(crate) fn finish(mut self) -> Result<T, String> {
        self.join()
    }

    fn failure(&mut self) -> String {
        self.join()
            .err()
            .unwrap_or_else(|| "the output row writer stopped early".into())
    }

    fn join(&mut self) -> Result<T, String> {
        self.rows = None;
        self.worker
            .take()
            .ok_or("the output row writer has already failed")?
            .join()
            .map_err(|_| "the output row writer panicked")?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn rows_are_recorded_in_order_with_a_bounded_number_in_flight() {
        let in_flight = AtomicUsize::new(0);
        let rows = std::thread::scope(|scope| {
            let mut writer = RowWriter::start(scope, 2, Vec::new(), |rows, row: usize| {
                if row.is_multiple_of(7) {
                    std::thread::sleep(std::time::Duration::from_millis(3));
                }
                rows.push(row);
                in_flight.fetch_sub(1, Ordering::SeqCst);
                Ok(())
            });
            for row in 0..50 {
                writer.reserve().unwrap();
                assert!(in_flight.fetch_add(1, Ordering::SeqCst) < 2);
                writer.queue(row).unwrap();
            }
            writer.finish().unwrap()
        });
        assert_eq!(rows, (0..50).collect::<Vec<_>>());
    }

    #[test]
    fn a_failed_row_stops_the_solver_with_its_reason() {
        let failed = std::thread::scope(|scope| {
            let mut writer = RowWriter::start(scope, 2, (), |(), row: usize| {
                if row == 3 {
                    Err("row 3".to_owned())
                } else {
                    Ok(())
                }
            });
            (0..100).try_for_each(|row| {
                writer.reserve()?;
                writer.queue(row)
            })
        });
        assert_eq!(failed, Err("row 3".to_owned()));
        // One that fails after the last row was queued is reported at the end.
        let failed = std::thread::scope(|scope| {
            let mut writer = RowWriter::start(scope, 2, (), |(), ()| Err("last".to_owned()));
            writer.reserve().unwrap();
            writer.queue(()).unwrap();
            writer.finish()
        });
        assert_eq!(failed, Err("last".to_owned()));
    }

    #[test]
    fn a_solver_that_stops_early_leaves_no_thread_waiting() {
        let written = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            let mut writer = RowWriter::start(scope, 2, (), |(), ()| {
                written.fetch_add(1, Ordering::SeqCst);
                Ok(())
            });
            writer.reserve().unwrap();
            writer.queue(()).unwrap();
        });
        assert_eq!(written.into_inner(), 1);
    }
}
