//! Cross-platform process memory reporting for uniform `solve` benchmark receipts.
//!
//! Uses lightweight OS APIs / procfs with no additional Cargo dependencies:
//! - Windows: `K32GetProcessMemoryInfo` (`PeakWorkingSetSize`)
//! - Linux: `/proc/self/status` (`VmHWM`), falling back to `getrusage(RUSAGE_SELF)` (`ru_maxrss * 1024`)
//! - macOS: `getrusage(RUSAGE_SELF)` (`ru_maxrss`, already in bytes)
//! - Other Unix: `getrusage(RUSAGE_SELF)` (`ru_maxrss * 1024`)

use serde_json::{Value, json};

/// Peak resident set size of the current process in bytes, when available from the OS.
#[cfg(windows)]
pub fn peak_rss_bytes() -> Option<u64> {
    use core::ffi::c_void;

    #[repr(C)]
    #[derive(Default)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut c_void,
            ppsmem_counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }

    let cb = u32::try_from(size_of::<ProcessMemoryCounters>()).ok()?;
    let mut counters = ProcessMemoryCounters {
        cb,
        ..ProcessMemoryCounters::default()
    };
    // SAFETY: `GetCurrentProcess` returns the current-process pseudo-handle, and `counters`
    // matches Win32 `PROCESS_MEMORY_COUNTERS` with `cb` initialized to its exact byte size.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, cb) } != 0;
    let peak = u64::try_from(counters.peak_working_set_size).ok()?;
    (ok && peak > 0).then_some(peak)
}

/// Parses `VmHWM` from Linux `/proc/self/status` into bytes.
#[cfg(any(target_os = "linux", test))]
fn parse_proc_status_vmhwm(status: &str) -> Option<u64> {
    let line = status.lines().find(|line| line.starts_with("VmHWM:"))?;
    let mut parts = line["VmHWM:".len()..].split_whitespace();
    let value: u64 = parts.next()?.parse().ok()?;
    if value == 0 {
        return None;
    }
    let scale = match parts.next().unwrap_or("kB") {
        "B" => 1_u64,
        "kB" | "KB" => 1024,
        "mB" | "MB" => 1024 * 1024,
        "gB" | "GB" => 1024 * 1024 * 1024,
        _ => return None,
    };
    value.checked_mul(scale)
}

/// Peak resident set size of the current process in bytes, when available from the OS.
#[cfg(target_os = "linux")]
pub fn peak_rss_bytes() -> Option<u64> {
    if let Ok(status) = std::fs::read_to_string("/proc/self/status")
        && let Some(bytes) = parse_proc_status_vmhwm(&status)
    {
        return Some(bytes);
    }
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: `usage` points to valid writable storage for `libc::rusage`.
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
    if rc != 0 {
        return None;
    }
    // SAFETY: `getrusage` returned 0, so `usage` is fully initialized.
    let usage = unsafe { usage.assume_init() };
    u64::try_from(usage.ru_maxrss)
        .ok()
        .filter(|&kib| kib > 0)
        .and_then(|kib| kib.checked_mul(1024))
}

/// Peak resident set size of the current process in bytes, when available from the OS.
#[cfg(all(unix, not(target_os = "linux")))]
pub fn peak_rss_bytes() -> Option<u64> {
    use core::ffi::c_long;

    const RUSAGE_SELF: i32 = 0;

    #[repr(C)]
    #[derive(Default)]
    struct Rusage {
        ru_utime: [c_long; 2],
        ru_stime: [c_long; 2],
        ru_maxrss: c_long,
        ru_rest: [c_long; 13],
    }

    unsafe extern "C" {
        fn getrusage(who: i32, usage: *mut Rusage) -> i32;
    }

    let mut usage = Rusage::default();
    // SAFETY: `usage` has the C layout of POSIX `struct rusage` for `RUSAGE_SELF`.
    let rc = unsafe { getrusage(RUSAGE_SELF, &mut usage) };
    if rc != 0 {
        return None;
    }
    let raw = u64::try_from(usage.ru_maxrss).ok().filter(|&v| v > 0)?;
    if cfg!(target_os = "macos") {
        Some(raw)
    } else {
        raw.checked_mul(1024)
    }
}

/// Peak resident set size of the current process in bytes, when available from the OS.
#[cfg(not(any(windows, unix)))]
pub fn peak_rss_bytes() -> Option<u64> {
    None
}

/// Uniform `memory` object for the `solve` JSON report.
pub fn report(peak_device_bytes: Option<u64>) -> Value {
    json!({
        "peak_rss_bytes": peak_rss_bytes(),
        "peak_device_bytes": peak_device_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peak_rss_is_positive_on_supported_platforms() {
        let rss = peak_rss_bytes();
        #[cfg(any(windows, target_os = "linux", target_os = "macos"))]
        assert!(
            rss.is_some_and(|n| n > 0),
            "expected positive RSS, got {rss:?}"
        );
        #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
        let _ = rss;
    }

    #[test]
    fn proc_status_vmhwm_parser_handles_units_and_missing_lines() {
        let sample = "Name:\tfast-unsteady\nVmPeak:\t  204800 kB\nVmHWM:\t  123456 kB\n";
        assert_eq!(parse_proc_status_vmhwm(sample), Some(123_456 * 1024));
        assert_eq!(parse_proc_status_vmhwm("VmHWM: 512 B\n"), Some(512));
        assert_eq!(
            parse_proc_status_vmhwm("VmHWM: 2 MB\n"),
            Some(2 * 1024 * 1024)
        );
        assert_eq!(parse_proc_status_vmhwm("VmHWM: 0 kB\n"), None);
        assert_eq!(parse_proc_status_vmhwm("VmSize: 100 kB\n"), None);
        assert_eq!(parse_proc_status_vmhwm("VmHWM: bad kB\n"), None);
    }

    #[test]
    fn memory_report_sets_null_device_bytes_on_cpu() {
        let cpu = report(None);
        assert!(cpu["peak_device_bytes"].is_null());
        #[cfg(any(windows, target_os = "linux", target_os = "macos"))]
        assert!(cpu["peak_rss_bytes"].as_u64().is_some_and(|n| n > 0));

        let gpu = report(Some(1_048_576));
        assert_eq!(gpu["peak_device_bytes"], json!(1_048_576));
    }
}
