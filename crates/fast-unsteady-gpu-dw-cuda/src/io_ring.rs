//! Output rows from the device without stalling it: the safe side of `cuda/gpu_io_stream.h`.
//!
//! An engine session queues a snapshot of its accepted state ([`crate::GpuVramSweSession::snapshot`],
//! [`crate::GpuVramDwSession::snapshot`]) and steps on at once. The copy runs on a stream of its own
//! into one of two page-locked buffers; the thread that writes the row waits for it there
//! ([`IoRing::wait`]) and gives the buffer back when the [`IoRow`] is dropped.

use std::ffi::{CStr, c_char, c_void};
use std::sync::Mutex;

/// The buffers of a ring (`GPU_IO_SLOTS`).
pub const IO_SLOTS: usize = 2;
/// The alignment of every field in a buffer (`GPU_IO_ALIGN`).
const ALIGN: usize = 64;

/// `sync` keeps the earlier transfers: the state read back after every step (SWE) or at every
/// output row (diffusion wave) with the solver waiting. Anything else, or unset: asynchronous.
pub const GPU_IO_ENV: &str = "FAST_UNSTEADY_GPU_IO";

/// Whether the engines may use the device envelopes and the asynchronous rows ([`GPU_IO_ENV`]).
pub fn async_io_enabled() -> bool {
    async_io_requested(std::env::var(GPU_IO_ENV).ok().as_deref())
}

fn async_io_requested(value: Option<&str>) -> bool {
    !value.is_some_and(|value| value.trim().eq_ignore_ascii_case("sync"))
}

/// Process-wide account of the device-to-host result transfers (for the run receipt).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GpuIoStats {
    /// Sessions whose rows or envelopes went the asynchronous way.
    pub async_sessions: u64,
    /// Output rows copied by the ring, their bytes and their time on the copy stream.
    pub rows: u64,
    pub row_bytes: u64,
    pub copy_s: f64,
    /// Time a solver thread waited for a free buffer.
    pub slot_wait_s: f64,
    /// Page-locked host memory and device memory of the largest ring.
    pub pinned_bytes: u64,
    pub vram_bytes: u64,
    /// Transfers the solver waited for, their bytes and time.
    pub blocking_reads: u64,
    pub blocking_bytes: u64,
    pub blocking_s: f64,
}

static STATS: Mutex<GpuIoStats> = Mutex::new(GpuIoStats {
    async_sessions: 0,
    rows: 0,
    row_bytes: 0,
    copy_s: 0.0,
    slot_wait_s: 0.0,
    pinned_bytes: 0,
    vram_bytes: 0,
    blocking_reads: 0,
    blocking_bytes: 0,
    blocking_s: 0.0,
});

/// Snapshot of the transfer account.
pub fn gpu_io_stats() -> GpuIoStats {
    STATS.lock().map(|stats| *stats).unwrap_or_default()
}

fn with_stats(update: impl FnOnce(&mut GpuIoStats)) {
    if let Ok(mut stats) = STATS.lock() {
        update(&mut stats);
    }
}

/// Count a session that steps without reading its state back every step or row.
pub fn record_async_session() {
    with_stats(|stats| stats.async_sessions += 1);
}

/// Count the time a solver thread waited for a free buffer.
pub fn record_slot_wait(seconds: f64) {
    with_stats(|stats| stats.slot_wait_s += seconds);
}

/// Count a transfer the solver waited for since `started`.
pub(crate) fn record_blocking_read(bytes: usize, started: std::time::Instant) {
    let seconds = started.elapsed().as_secs_f64();
    with_stats(|stats| {
        stats.blocking_reads += 1;
        stats.blocking_bytes += bytes as u64;
        stats.blocking_s += seconds;
    });
}

/// Opaque C ring (`GpuIoRing`).
#[repr(C)]
pub struct RawIoRing {
    _private: [u8; 0],
}

/// `GpuIoRingStats`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct RawIoRingStats {
    snapshots: u64,
    bytes: u64,
    copy_ms: f64,
    pinned_bytes: u64,
    device_bytes: u64,
}

pub(crate) type RingWaitFn =
    unsafe extern "C" fn(*mut RawIoRing, u64, *mut *const c_void, *mut u64) -> i32;
pub(crate) type RingReleaseFn = unsafe extern "C" fn(*mut RawIoRing, u64) -> i32;
pub(crate) type RingStatsFn = unsafe extern "C" fn(*mut RawIoRing, *mut RawIoRingStats) -> i32;
pub(crate) type RingDestroyFn = unsafe extern "C" fn(*mut RawIoRing);
pub(crate) type IoLastErrorFn = unsafe extern "C" fn() -> *const c_char;

/// The ring entry points of the plugin (all present or none).
#[derive(Clone, Copy)]
pub(crate) struct IoRingSymbols {
    pub(crate) fn_wait: RingWaitFn,
    pub(crate) fn_release: RingReleaseFn,
    pub(crate) fn_stats: RingStatsFn,
    pub(crate) fn_destroy: RingDestroyFn,
    pub(crate) fn_last_error: IoLastErrorFn,
}

/// Two page-locked buffers and a copy stream. The session that fills it and the thread that reads
/// it share it; the plugin stays loaded for the life of the process.
pub struct IoRing {
    raw: std::ptr::NonNull<RawIoRing>,
    syms: IoRingSymbols,
}

// SAFETY: the plugin serializes producers. Its mutex guards FREE -> QUEUED -> WAITING ->
// WAITED -> FREE. Exactly one wait can borrow each row. A failed wait returns the row to
// QUEUED without exposing bytes. The producer in `gpu_stream_snapshot_async` can only recycle FREE slots.
unsafe impl Send for IoRing {}
unsafe impl Sync for IoRing {}

impl IoRing {
    /// # Safety
    /// `raw` is a live ring of the plugin `syms` came from, owned by the result.
    pub(crate) unsafe fn from_raw(raw: *mut RawIoRing, syms: IoRingSymbols) -> Option<Self> {
        let ring = Self {
            raw: std::ptr::NonNull::new(raw)?,
            syms,
        };
        let held = ring.stats();
        with_stats(|stats| {
            stats.pinned_bytes = stats.pinned_bytes.max(held.pinned_bytes);
            stats.vram_bytes = stats.vram_bytes.max(held.device_bytes);
        });
        Some(ring)
    }

    pub(crate) fn as_ptr(&self) -> *mut RawIoRing {
        self.raw.as_ptr()
    }

    fn stats(&self) -> RawIoRingStats {
        let mut out = RawIoRingStats::default();
        // SAFETY: a live ring and a writable struct of the C layout.
        unsafe { (self.syms.fn_stats)(self.raw.as_ptr(), &mut out) };
        out
    }

    fn check(&self, rc: i32) -> Result<(), String> {
        if rc == 0 {
            return Ok(());
        }
        // SAFETY: the plugin returns a NUL-terminated string that lives until this thread's next
        // failure.
        let message = unsafe { CStr::from_ptr((self.syms.fn_last_error)()) };
        Err(format!("GPU output row: {}", message.to_string_lossy()))
    }

    /// Wait until the copy of row `ticket` is complete. Any thread may call it, once per row.
    pub fn wait(&self, ticket: u64) -> Result<IoRow<'_>, String> {
        let (mut data, mut bytes) = (std::ptr::null(), 0);
        // SAFETY: a live ring and writable outputs.
        let rc = unsafe { (self.syms.fn_wait)(self.raw.as_ptr(), ticket, &mut data, &mut bytes) };
        self.check(rc)?;
        let bytes = usize::try_from(bytes).map_err(|_| "GPU output row: size out of range")?;
        if data.is_null() {
            return Err("GPU output row: no buffer".into());
        }
        Ok(IoRow {
            ring: self,
            ticket,
            // SAFETY: the plugin returns `bytes` initialised bytes that nothing writes before the
            // row is released, which is when the borrow ends (`IoRow::drop`).
            data: unsafe { std::slice::from_raw_parts(data.cast::<u8>(), bytes) },
        })
    }
}

impl Drop for IoRing {
    fn drop(&mut self) {
        let done = self.stats();
        with_stats(|stats| {
            stats.rows += done.snapshots;
            stats.row_bytes += done.bytes;
            stats.copy_s += done.copy_ms * 1e-3;
        });
        // SAFETY: owned by this wrapper and destroyed once; no `IoRow` outlives it.
        unsafe { (self.syms.fn_destroy)(self.raw.as_ptr()) };
    }
}

/// One output row in its page-locked buffer. Dropping it gives the buffer back.
pub struct IoRow<'a> {
    ring: &'a IoRing,
    ticket: u64,
    data: &'a [u8],
}

impl Drop for IoRow<'_> {
    fn drop(&mut self) {
        // SAFETY: a live ring; the row was waited for.
        unsafe { (self.ring.syms.fn_release)(self.ring.raw.as_ptr(), self.ticket) };
    }
}

/// Values a buffer may hold: any bit pattern is one.
trait Plain: Copy {}
impl Plain for f64 {}
impl Plain for f32 {}

/// Takes the fields of a buffer in order, each at the next multiple of [`ALIGN`].
pub(crate) struct Fields<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Fields<'a> {
    pub(crate) fn of(row: &'a IoRow<'_>) -> Self {
        Self {
            data: row.data,
            at: 0,
        }
    }

    pub(crate) fn f64s(&mut self, count: usize) -> Result<&'a [f64], String> {
        self.take(count)
    }

    pub(crate) fn f32s(&mut self, count: usize) -> Result<&'a [f32], String> {
        self.take(count)
    }

    fn take<T: Plain>(&mut self, count: usize) -> Result<&'a [T], String> {
        let field = self
            .at
            .checked_next_multiple_of(ALIGN)
            .zip(count.checked_mul(size_of::<T>()))
            .and_then(|(start, bytes)| Some((start, start.checked_add(bytes)?)))
            .and_then(|(start, end)| Some((end, self.data.get(start..end)?)))
            .filter(|(_, field)| field.as_ptr().cast::<T>().is_aligned());
        let (end, field) = field.ok_or("GPU output row: a field lies outside its buffer")?;
        self.at = end;
        // SAFETY: `field` is `count * size_of::<T>()` initialised bytes, aligned for `T` (checked),
        // and every bit pattern is a value of `T`.
        Ok(unsafe { std::slice::from_raw_parts(field.as_ptr().cast(), count) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_sync_turns_the_asynchronous_rows_off() {
        assert!(async_io_requested(None));
        assert!(async_io_requested(Some("async")));
        assert!(async_io_requested(Some("")));
        assert!(!async_io_requested(Some("sync")));
        assert!(!async_io_requested(Some(" SYNC ")));
    }

    #[test]
    fn fields_follow_the_plugin_layout_and_stay_inside_the_buffer() {
        #[repr(align(64))]
        struct Buffer([u8; 148]);
        let mut buffer = Buffer([0; 148]);
        buffer.0[8..16].copy_from_slice(&2.5_f64.to_ne_bytes());
        buffer.0[128..132].copy_from_slice(&(-1.5_f32).to_ne_bytes());
        let fields = |at| Fields {
            data: &buffer.0,
            at,
        };
        // Nine binary64 values end at byte 72, so the next field starts at 128.
        let mut all = fields(0);
        assert_eq!(all.f64s(9).unwrap()[1], 2.5);
        assert_eq!(all.f32s(5).unwrap()[0], -1.5);
        assert!(all.f32s(1).is_err());
        assert!(fields(0).f64s(19).is_err());
        assert!(fields(0).f64s(usize::MAX).is_err());
        assert!(fields(usize::MAX - 3).f32s(1).is_err());
        assert_eq!(fields(0).f64s(0).unwrap().len(), 0);
    }
}
