//! Copy-on-Write (CoW) file reflink cloning, high-throughput contiguous copy fallback,
//! and atomic file replacement across Linux and Windows.
//!
//! - **Linux:** `FICLONE` ioctl (`0x40049409`) on XFS, Btrfs, bcachefs, and overlayfs-backed
//!   reflink filesystems; cleanly returns `Ok(None)` on ext4/tmpfs/NFS.
//! - **Windows:** `FSCTL_DUPLICATE_EXTENTS_TO_FILE` (`0x00098344`) on ReFS volumes; cleanly
//!   returns `Ok(None)` on NTFS/FAT/SMB.
//! - **Fallback:** 16 MiB sequential buffered copy (`CONTIGUOUS_COPY_BYTES`).

use crate::{Error, Result};
use std::io::{Read, Write};
use std::path::Path;
use std::time::Instant;

/// 16 MiB sequential transfer buffer for non-reflink copies and SMB/NAS contiguous flushes.
pub const CONTIGUOUS_COPY_BYTES: usize = 16 << 20;

/// How a file clone was performed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloneMethod {
    /// Linux `FICLONE` ioctl (O(1) Copy-on-Write extent clone).
    ReflinkFiclone,
    /// Windows ReFS `FSCTL_DUPLICATE_EXTENTS_TO_FILE` (O(1) Copy-on-Write extent clone).
    ReflinkRefs,
    /// Sequential 16 MiB buffered copy fallback (NTFS / ext4 / cross-volume).
    SequentialCopy,
}

impl CloneMethod {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ReflinkFiclone => "reflink-ficlone",
            Self::ReflinkRefs => "reflink-refs",
            Self::SequentialCopy => "sequential-copy",
        }
    }

    pub const fn is_reflink(self) -> bool {
        matches!(self, Self::ReflinkFiclone | Self::ReflinkRefs)
    }
}

/// Summary metrics for a [`reflink_or_copy`] operation.
#[derive(Debug, Clone, Copy)]
pub struct CloneReport {
    pub method: CloneMethod,
    pub bytes: u64,
    pub elapsed_ms: f64,
}

/// Attempt an O(1) Copy-on-Write reflink clone from `src` to a brand-new file `dst`.
///
/// Returns:
/// - `Ok(Some(method))` when the filesystem created a CoW reflink at `dst`.
/// - `Ok(None)` when the filesystem does not support reflinks (e.g. NTFS, ext4, cross-device);
///   `dst` is removed so no partial file is left behind.
/// - `Err(_)` for real I/O errors (missing `src`, existing `dst`, permission denied).
pub fn try_reflink(src: &Path, dst: &Path) -> std::io::Result<Option<CloneMethod>> {
    #[cfg(target_os = "linux")]
    {
        try_reflink_linux(src, dst)
    }
    #[cfg(windows)]
    {
        try_reflink_windows(src, dst)
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        let _ = (src, dst);
        Ok(None)
    }
}

#[cfg(target_os = "linux")]
fn try_reflink_linux(src: &Path, dst: &Path) -> std::io::Result<Option<CloneMethod>> {
    use std::os::fd::AsRawFd;
    // `_IOW(0x94, 9, int)` from `<linux/fs.h>`.
    const FICLONE: libc::c_ulong = 0x4004_9409;

    let src_file = std::fs::File::open(src)?;
    let dst_file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(dst)?;
    // SAFETY: both descriptors belong to files that stay open through the call, and FICLONE takes
    // the source descriptor by value: the kernel reads and writes no memory of this process.
    let rc = unsafe { libc::ioctl(dst_file.as_raw_fd(), FICLONE as _, src_file.as_raw_fd()) };
    if rc == 0 {
        return Ok(Some(CloneMethod::ReflinkFiclone));
    }
    let err = std::io::Error::last_os_error();
    drop(dst_file);
    let _ = std::fs::remove_file(dst);
    match err.raw_os_error() {
        Some(libc::EOPNOTSUPP)
        | Some(libc::EXDEV)
        | Some(libc::EINVAL)
        | Some(libc::ENOSYS)
        | Some(libc::EPERM)
        | Some(libc::EBADF)
        | Some(libc::ETXTBSY) => Ok(None),
        _ => Err(err),
    }
}

#[cfg(windows)]
fn try_reflink_windows(src: &Path, dst: &Path) -> std::io::Result<Option<CloneMethod>> {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::io::AsRawHandle;

    // From `<winioctl.h>`.
    const FSCTL_DUPLICATE_EXTENTS_TO_FILE: u32 = 0x0009_8344;
    const ERROR_INVALID_FUNCTION: i32 = 1;
    const ERROR_NOT_SUPPORTED: i32 = 50;
    const ERROR_INVALID_PARAMETER: i32 = 87;
    const ERROR_NOT_SAME_DEVICE: i32 = 17;
    const ERROR_BLOCK_TOO_MANY_REFERENCES: i32 = 342;
    const ERROR_DEVICE_FEATURE_NOT_SUPPORTED: i32 = 316;

    #[repr(C)]
    struct DuplicateExtentsData {
        file_handle: *mut c_void,
        source_file_offset: i64,
        target_file_offset: i64,
        byte_count: i64,
    }

    unsafe extern "system" {
        fn DeviceIoControl(
            h_device: *mut c_void,
            dw_io_control_code: u32,
            lp_in_buffer: *const c_void,
            n_in_buffer_size: u32,
            lp_out_buffer: *mut c_void,
            n_out_buffer_size: u32,
            lp_bytes_returned: *mut u32,
            lp_overlapped: *mut c_void,
        ) -> i32;
        fn GetVolumeInformationByHandleW(
            h_file: *mut c_void,
            lp_volume_name_buffer: *mut u16,
            n_volume_name_size: u32,
            lp_volume_serial_number: *mut u32,
            lp_maximum_component_length: *mut u32,
            lp_file_system_flags: *mut u32,
            lp_file_system_name_buffer: *mut u16,
            n_file_system_name_size: u32,
        ) -> i32;
        fn GetDiskFreeSpaceW(
            lp_root_path_name: *const u16,
            lp_sectors_per_cluster: *mut u32,
            lp_bytes_per_sector: *mut u32,
            lp_number_of_free_clusters: *mut u32,
            lp_total_number_of_clusters: *mut u32,
        ) -> i32;
    }

    let src_file = std::fs::File::open(src)?;
    let src_len = src_file.metadata()?.len();

    // Quick check: only ReFS supports FSCTL_DUPLICATE_EXTENTS_TO_FILE.
    let mut fs_name = [0u16; 32];
    // SAFETY: the handle is that of the open `src_file`; `fs_name` is writable for the length
    // passed, in UTF-16 units; every other output is optional and null, the volume name with the
    // length 0 that goes with it.
    let ok = unsafe {
        GetVolumeInformationByHandleW(
            src_file.as_raw_handle(),
            std::ptr::null_mut(),
            0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            fs_name.as_mut_ptr(),
            fs_name.len() as u32,
        )
    };
    if ok != 0 {
        let nul = fs_name
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(fs_name.len());
        let fs = String::from_utf16_lossy(&fs_name[..nul]);
        if !fs.eq_ignore_ascii_case("ReFS") {
            return Ok(None);
        }
    }

    let dst_file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(dst)?;
    if src_len == 0 {
        return Ok(Some(CloneMethod::ReflinkRefs));
    }

    // ReFS requires cluster-aligned byte counts (4 KiB or 64 KiB clusters).
    let mut cluster_size: u64 = 65_536;
    if let Some(root) = dst.ancestors().last() {
        let mut root_w: Vec<u16> = root.as_os_str().encode_wide().collect();
        if !root_w.ends_with(&[b'\\' as u16]) {
            root_w.push(b'\\' as u16);
        }
        root_w.push(0);
        let (mut spc, mut bps, mut fc, mut tc) = (0u32, 0u32, 0u32, 0u32);
        // SAFETY: `root_w` ends with a zero and outlives the call, and the four outputs are
        // distinct live `u32` locals.
        let got =
            unsafe { GetDiskFreeSpaceW(root_w.as_ptr(), &mut spc, &mut bps, &mut fc, &mut tc) };
        if got != 0 && spc > 0 && bps > 0 {
            cluster_size = u64::from(spc) * u64::from(bps);
        }
    }

    let aligned_len = src_len.div_ceil(cluster_size) * cluster_size;
    if let Err(e) = dst_file.set_len(aligned_len) {
        drop(dst_file);
        let _ = std::fs::remove_file(dst);
        return Err(e);
    }

    // ReFS limits each single FSCTL call to < 4 GiB; loop in 2 GiB cluster-aligned chunks.
    const MAX_EXTENT_CHUNK: u64 = 2 * 1024 * 1024 * 1024;
    let mut offset = 0u64;
    while offset < aligned_len {
        let chunk = (aligned_len - offset).min(MAX_EXTENT_CHUNK);
        let dup = DuplicateExtentsData {
            file_handle: src_file.as_raw_handle(),
            source_file_offset: offset as i64,
            target_file_offset: offset as i64,
            byte_count: chunk as i64,
        };
        let mut returned = 0u32;
        // SAFETY: both handles belong to files open through the call. The input buffer is the live
        // `dup`, a `repr(C)` DUPLICATE_EXTENTS_DATA, passed with its own size; there is no output
        // buffer (null, length 0); `returned` is a live `u32`; and a null OVERLAPPED makes the
        // call synchronous, so nothing is accessed after it returns.
        let rc = unsafe {
            DeviceIoControl(
                dst_file.as_raw_handle(),
                FSCTL_DUPLICATE_EXTENTS_TO_FILE,
                (&raw const dup).cast::<c_void>(),
                std::mem::size_of::<DuplicateExtentsData>() as u32,
                std::ptr::null_mut(),
                0,
                &mut returned,
                std::ptr::null_mut(),
            )
        };
        if rc == 0 {
            let err = std::io::Error::last_os_error();
            drop(dst_file);
            let _ = std::fs::remove_file(dst);
            match err.raw_os_error() {
                Some(ERROR_INVALID_FUNCTION)
                | Some(ERROR_NOT_SUPPORTED)
                | Some(ERROR_INVALID_PARAMETER)
                | Some(ERROR_NOT_SAME_DEVICE)
                | Some(ERROR_BLOCK_TOO_MANY_REFERENCES)
                | Some(ERROR_DEVICE_FEATURE_NOT_SUPPORTED) => return Ok(None),
                _ => return Err(err),
            }
        }
        offset += chunk;
    }

    if aligned_len != src_len
        && let Err(e) = dst_file.set_len(src_len)
    {
        drop(dst_file);
        let _ = std::fs::remove_file(dst);
        return Err(e);
    }
    Ok(Some(CloneMethod::ReflinkRefs))
}

/// Clone `src` to `dst` using O(1) CoW reflink when supported, otherwise falling back to a
/// sequential 16 MiB buffered copy. `dst` must not exist.
pub fn reflink_or_copy(src: &Path, dst: &Path) -> Result<CloneReport> {
    let t0 = Instant::now();
    if let Some(method) = try_reflink(src, dst)? {
        let bytes = std::fs::metadata(dst).map(|m| m.len()).unwrap_or(0);
        return Ok(CloneReport {
            method,
            bytes,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }
    let bytes = copy_contiguous(src, dst, CONTIGUOUS_COPY_BYTES)?;
    Ok(CloneReport {
        method: CloneMethod::SequentialCopy,
        bytes,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Sequential buffered copy from `src` to a brand-new file `dst` using a `buf_bytes` buffer
/// (typically `16 MiB` to minimize SMB/NAS and NVMe syscall overhead).
pub fn copy_contiguous(src: &Path, dst: &Path, buf_bytes: usize) -> Result<u64> {
    let mut reader =
        std::fs::File::open(src).map_err(|e| Error::new(format!("open {}: {e}", src.display())))?;
    let mut writer = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(dst)
        .map_err(|e| Error::new(format!("create {}: {e}", dst.display())))?;
    let mut buf = vec![0u8; buf_bytes.max(64 * 1024)];
    let mut total = 0u64;
    let res = (|| -> std::io::Result<u64> {
        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            writer.write_all(&buf[..n])?;
            total += n as u64;
        }
        writer.flush()?;
        Ok(total)
    })();
    drop(writer);
    match res {
        Ok(n) => Ok(n),
        Err(e) => {
            let _ = std::fs::remove_file(dst);
            Err(Error::new(format!(
                "copy {} -> {}: {e}",
                src.display(),
                dst.display()
            )))
        }
    }
}

/// Atomically publish a finished file, leaving its source intact on error.
/// No-overwrite must be enforced by the filesystem, even for racing writers.
pub fn publish_file(temp: &Path, dest: &Path, overwrite: bool) -> Result<()> {
    #[cfg(windows)]
    {
        move_file(temp, dest, overwrite)
    }
    #[cfg(not(windows))]
    {
        if overwrite {
            std::fs::rename(temp, dest)?;
        } else {
            std::fs::hard_link(temp, dest).map_err(|e| {
                Error::new(format!(
                    "publish {} at {}: {e}",
                    temp.display(),
                    dest.display()
                ))
            })?;
            // The result is already visible. A failed unlink leaves a redundant link.
            let _ = std::fs::remove_file(temp);
        }
        Ok(())
    }
}

/// Only for disposable siblings (never a user's staged result).
pub(crate) fn publish_temp(temp: &Path, dest: &Path, overwrite: bool) -> Result<()> {
    publish_file(temp, dest, overwrite).inspect_err(|_| {
        let _ = std::fs::remove_file(temp);
    })
}

#[cfg(windows)]
fn move_file(src: &Path, dest: &Path, overwrite: bool) -> Result<()> {
    use std::os::windows::ffi::OsStrExt;
    const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
    unsafe extern "system" {
        fn MoveFileExW(
            lp_existing_file_name: *const u16,
            lp_new_file_name: *const u16,
            dw_flags: u32,
        ) -> i32;
    }
    let to_wide = |p: &Path| -> Vec<u16> {
        p.as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect()
    };
    let s = to_wide(src);
    let d = to_wide(dest);
    if s[..s.len() - 1].contains(&0) || d[..d.len() - 1].contains(&0) {
        return Err(Error::new("file path contains a NUL"));
    }
    let flags = if overwrite {
        MOVEFILE_REPLACE_EXISTING
    } else {
        0
    };
    // SAFETY: both paths are valid, nul-terminated UTF-16 buffers for this call.
    let rc = unsafe { MoveFileExW(s.as_ptr(), d.as_ptr(), flags) };
    if rc == 0 {
        let e = std::io::Error::last_os_error();
        return Err(Error::new(format!(
            "replace {} with {}: {e}",
            dest.display(),
            src.display()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_overwrite_publishes_exactly_one_concurrent_result() {
        let dir = std::env::temp_dir().join(format!("fu-publish-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("result");
        let barrier = std::sync::Barrier::new(8);
        let winners: Vec<_> = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..8u8)
                .map(|i| {
                    let src = dir.join(i.to_string());
                    std::fs::write(&src, [i]).unwrap();
                    let (barrier, dest) = (&barrier, &dest);
                    scope.spawn(move || {
                        barrier.wait();
                        let published = publish_temp(&src, dest, false).is_ok();
                        assert!(!src.exists());
                        published.then_some(i)
                    })
                })
                .collect();
            threads
                .into_iter()
                .filter_map(|t| t.join().unwrap())
                .collect()
        });
        assert_eq!(winners.len(), 1);
        assert_eq!(std::fs::read(&dest).unwrap(), winners);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn reflink_or_copy_produces_bitwise_identical_file() {
        let dir = std::env::temp_dir().join(format!("fu-clone-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("src.bin");
        let dst = dir.join("dst.bin");
        let payload: Vec<u8> = (0u32..65_536).flat_map(u32::to_le_bytes).collect();
        std::fs::write(&src, &payload).unwrap();

        let report = reflink_or_copy(&src, &dst).unwrap();
        assert_eq!(report.bytes, payload.len() as u64);
        assert_eq!(std::fs::read(&dst).unwrap(), payload);

        // Atomic replace test
        let repl = dir.join("repl.bin");
        let payload2 = vec![0xABu8; 4096];
        std::fs::write(&repl, &payload2).unwrap();
        publish_file(&repl, &dst, true).unwrap();
        assert_eq!(std::fs::read(&dst).unwrap(), payload2);
        assert!(!repl.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
