//! Map immutable local inputs only. Unknown filesystems use owned bytes.
use std::fs::File;
use std::path::Path;
use std::time::SystemTime;

/// Whether this particular open file is on a known local filesystem. Use an
/// owned snapshot for UNC paths, mapped network drives, remote mounts and
/// explicit opt-outs. This policy also applies to mapped mesh-cache tables.
pub fn can_map_file(path: &Path, file: &File) -> bool {
    let name = path.as_os_str().as_encoded_bytes();
    if name.starts_with(b"//") || name.starts_with(br"\\") && !name.starts_with(br"\\?\") {
        return false;
    }
    !name.starts_with(br"\\?\UNC\")
        && std::env::var("FAST_UNSTEADY_MMAP")
            .map_or(true, |s| !matches!(s.trim(), "0" | "false" | "off"))
        && is_local(path, file)
}

#[cfg(windows)]
fn is_local(_path: &Path, file: &File) -> bool {
    use std::os::windows::io::AsRawHandle;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetFinalPathNameByHandleW(
            handle: *mut std::ffi::c_void,
            name: *mut u16,
            size: u32,
            flags: u32,
        ) -> u32;
        fn GetDriveTypeW(root: *const u16) -> u32;
    }
    // Inspect the opened handle. A local junction can lead to a remote file.
    let mut name = [0u16; 1024];
    // SAFETY: the file stays open and the buffer has the specified number of UTF-16 units.
    let len = unsafe {
        GetFinalPathNameByHandleW(
            file.as_raw_handle(),
            name.as_mut_ptr(),
            name.len() as u32,
            0,
        )
    } as usize;
    if !(7..name.len()).contains(&len)
        || !name.starts_with(&[92, 92, 63, 92]) // verbatim DOS prefix
        || name[5] != b':' as u16
        || name[6] != b'\\' as u16
    {
        return false;
    }
    let root = [name[4], b':' as u16, b'\\' as u16, 0];
    // SAFETY: root is a NUL-terminated UTF-16 drive root. DRIVE_FIXED or DRIVE_RAMDISK.
    matches!(unsafe { GetDriveTypeW(root.as_ptr()) }, 3 | 6)
}

#[cfg(target_os = "linux")]
fn is_local(_path: &Path, file: &File) -> bool {
    use std::os::fd::AsRawFd;
    // Resolve the open descriptor's mount ID, not a textual path prefix. This
    // handles symlinks, bind mounts and namespaces, including mounted SMB/NFS.
    let Ok(info) = std::fs::read_to_string(format!("/proc/self/fdinfo/{}", file.as_raw_fd()))
    else {
        return false;
    };
    let Some(id) = info.lines().find_map(|line| line.strip_prefix("mnt_id:")) else {
        return false;
    };
    let Ok(mounts) = std::fs::read_to_string("/proc/self/mountinfo") else {
        return false;
    };
    mounts.lines().any(|line| {
        line.split_whitespace().next() == Some(id.trim())
            && matches!(
                line.split_once(" - ")
                    .and_then(|(_, s)| s.split_whitespace().next()),
                Some("ext2" | "ext3" | "ext4" | "xfs" | "btrfs" | "tmpfs" | "zfs" | "f2fs")
            )
    })
}

#[cfg(not(any(windows, target_os = "linux")))]
fn is_local(_path: &Path, _file: &File) -> bool {
    false
}

#[derive(PartialEq, Eq)]
struct FileIdentity {
    size: u64,
    modified: SystemTime,
    volume: u64,
    id: u128,
}

impl FileIdentity {
    fn read(file: &File) -> std::io::Result<Self> {
        let metadata = file.metadata()?;
        #[cfg(unix)]
        let (volume, id) = {
            use std::os::unix::fs::MetadataExt;
            (metadata.dev(), u128::from(metadata.ino()))
        };
        #[cfg(windows)]
        let (volume, id) = {
            use std::os::windows::io::AsRawHandle;
            #[repr(C)]
            struct FileIdInfo {
                volume: u64,
                id: [u8; 16],
            }
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn GetFileInformationByHandleEx(
                    handle: *mut std::ffi::c_void,
                    class: i32,
                    data: *mut FileIdInfo,
                    size: u32,
                ) -> i32;
            }
            let mut info = FileIdInfo {
                volume: 0,
                id: [0; 16],
            };
            // SAFETY: the handle stays live, and FileIdInfo (18) writes one FILE_ID_INFO.
            if unsafe {
                GetFileInformationByHandleEx(
                    file.as_raw_handle(),
                    18,
                    &mut info,
                    size_of::<FileIdInfo>() as u32,
                )
            } == 0
            {
                return Err(std::io::Error::last_os_error());
            }
            (info.volume, u128::from_le_bytes(info.id))
        };
        #[cfg(not(any(unix, windows)))]
        let (volume, id) = (0, 0);
        Ok(Self {
            size: metadata.len(),
            modified: metadata.modified()?,
            volume,
            id,
        })
    }
}

/// Identity of a mapped source, retained independently of its decoded data.
pub struct MappedInput {
    identity: FileIdentity,
    // Keep the original inode live and retain the Windows writer exclusion.
    _file: File,
}

impl MappedInput {
    pub(super) fn open(path: &Path) -> Option<(Self, memmap2::Mmap)> {
        let mut options = File::options();
        options.read(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            options.share_mode(1 | 4); // FILE_SHARE_READ | FILE_SHARE_DELETE
        }
        let file = options.open(path).ok()?;
        if !can_map_file(path, &file) {
            return None;
        }
        let identity = FileIdentity::read(&file).ok()?;
        // SAFETY: the solve requires immutable local inputs. Windows excludes writers.
        // On Unix, use FAST_UNSTEADY_MMAP=0 when a writer could mutate or truncate the input.
        let mmap = unsafe { memmap2::Mmap::map(&file) }.ok()?;
        Some((
            Self {
                identity,
                _file: file,
            },
            mmap,
        ))
    }

    /// Check that the source path still resolves to the original file.
    pub fn verify(&self, path: &Path) -> Result<(), String> {
        let current = File::open(path)
            .and_then(|f| FileIdentity::read(&f))
            .map_err(|e| format!("cannot recheck mapped input {}: {e}", path.display()))?;
        if current != self.identity {
            return Err(format!(
                "mapped input changed during the solve: {}",
                path.display()
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remote_names_never_select_a_file_mapping() {
        let f = File::open(std::env::current_exe().unwrap()).unwrap();
        for path in [
            r"\\server\share\model.hdf",
            r"\\?\UNC\server\share\model.hdf",
            "//server/share/model.hdf",
        ] {
            assert!(!can_map_file(Path::new(path), &f));
        }
    }

    #[test]
    fn replacement_with_identical_size_and_mtime_is_detected() {
        let path = std::env::temp_dir().join(format!("fu-id-{}", std::process::id()));
        let second = path.with_extension("new");
        std::fs::write(&path, b"abc").unwrap();
        let file = File::open(&path).unwrap();
        let identity = FileIdentity::read(&file).unwrap();
        std::fs::write(&second, b"xyz").unwrap();
        File::options()
            .write(true)
            .open(&second)
            .unwrap()
            .set_modified(identity.modified)
            .unwrap();
        let mapped = MappedInput {
            identity,
            _file: file,
        };
        mapped.verify(&path).unwrap();
        std::fs::rename(&second, &path).unwrap();
        assert!(mapped.verify(&path).unwrap_err().contains("changed"));
        drop(mapped);
        std::fs::remove_file(path).unwrap();
    }
}
