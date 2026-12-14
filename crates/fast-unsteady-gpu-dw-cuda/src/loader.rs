//! Pure-`std` cross-platform dynamic loader (`LoadLibraryW`/`dlopen`) and C ABI bindings for
//! `libfast_unsteady_gpu_agmg.{so,dll}` (zero external Cargo dependencies).

use fast_unsteady_accel_abi::{ABI_VERSION, AccelError};
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Shared-library base name (without platform prefix/extension).
pub const LIBRARY_STEM: &str = "fast_unsteady_gpu_agmg";

/// Environment variable pointing to an explicit plugin shared-library path.
pub const ENV_LIB_PATH: &str = "FAST_UNSTEADY_GPU_AMG_LIB";

/// C ABI cycle mode constants matching `cuda/agmg_plugin.h`.
pub const CYCLE_ADAPTIVE: i32 = 0;
pub const CYCLE_V_PCG: i32 = 1;
pub const CYCLE_KTOP2_FCG1: i32 = 2;

/// C ABI precision mode constants matching `cuda/agmg_plugin.h`.
pub const PREC_MP_SAFE_F32_ALL: i32 = 0;
pub const PREC_FP64: i32 = 1;

/// Status codes returned by the C ABI (`cuda/agmg_plugin.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum FfiStatus {
    Ok = 0,
    InvalidArg = -1,
    AbiMismatch = -2,
    NoDevice = -3,
    BudgetExceeded = -4,
    Cuda = -5,
    Pattern = -6,
    NotConverged = -7,
    OutOfOrder = -8,
    ZeroPivot = -9,
    Unknown = -99,
}

impl FfiStatus {
    pub fn from_code(code: i32) -> Self {
        match code {
            0 => Self::Ok,
            -1 => Self::InvalidArg,
            -2 => Self::AbiMismatch,
            -3 => Self::NoDevice,
            -4 => Self::BudgetExceeded,
            -5 => Self::Cuda,
            -6 => Self::Pattern,
            -7 => Self::NotConverged,
            -8 => Self::OutOfOrder,
            -9 => Self::ZeroPivot,
            _ => Self::Unknown,
        }
    }
}

/// Opaque C handle type (`FuGpuAgmgHandle`).
#[repr(C)]
pub struct FuGpuAgmgHandle {
    _private: [u8; 0],
}

/// C ABI device probe struct matching `FuGpuAgmgDeviceInfo`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CudaDeviceInfo {
    pub abi_version: u32,
    pub device_id: i32,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub multiprocessor_count: i32,
    pub unified_memory: i32,
    pub native_f64: i32,
    pub _pad0: i32,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub peak_bandwidth_gb_s: f64,
    pub name: [c_char; 256],
}

impl Default for CudaDeviceInfo {
    fn default() -> Self {
        Self {
            abi_version: 0,
            device_id: 0,
            sm_major: 0,
            sm_minor: 0,
            multiprocessor_count: 0,
            unified_memory: 0,
            native_f64: 0,
            _pad0: 0,
            total_vram_bytes: 0,
            free_vram_bytes: 0,
            peak_bandwidth_gb_s: 0.0,
            name: [0; 256],
        }
    }
}

impl CudaDeviceInfo {
    pub fn name_string(&self) -> String {
        // SAFETY: `self.name` is a NUL-terminated fixed-size C buffer written by `snprintf`
        // (or zero-initialized by `Default`).
        let bytes: Vec<u8> = self
            .name
            .iter()
            .take_while(|&&c| c != 0)
            .map(|&c| c as u8)
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// C ABI solver configuration struct matching `FuGpuAgmgConfig`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CudaSolveConfig {
    pub abi_version: u32,
    pub device_id: i32,
    pub max_vram_bytes: u64,
    pub tol: f64,
    pub max_iters: i32,
    pub cycle_mode: i32,
    pub precision_mode: i32,
    pub adaptive_switch_iters: i32,
    pub use_cuda_graph: i32,
    pub coarsest_max: i32,
    pub fuse_threshold: i32,
    pub freeze_steps: i32,
    pub beta: f64,
    pub mu_max: f64,
}

impl Default for CudaSolveConfig {
    fn default() -> Self {
        Self {
            abi_version: ABI_VERSION,
            device_id: 0,
            max_vram_bytes: 0,
            tol: 1e-9,
            max_iters: 100,
            cycle_mode: CYCLE_ADAPTIVE,
            precision_mode: PREC_MP_SAFE_F32_ALL,
            adaptive_switch_iters: 16,
            use_cuda_graph: 1,
            coarsest_max: 64,
            fuse_threshold: 512,
            freeze_steps: 20,
            beta: 0.25,
            mu_max: 4.0,
        }
    }
}

/// C ABI per-solve telemetry struct matching `FuGpuAgmgSolveInfo`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CudaSolveInfo {
    pub converged: i32,
    pub iters: i32,
    pub num_levels: i32,
    pub used_diag_refresh: i32,
    pub used_k_cycle: i32,
    pub galerkin_refreshes: i32,
    pub vram_used_bytes: u64,
    pub rel_residual: f64,
    pub setup_ms: f64,
    pub solve_ms: f64,
    pub operator_complexity: f64,
}

type ProbeFn = unsafe extern "C" fn(*mut CudaDeviceInfo) -> i32;
type CreateFn = unsafe extern "C" fn(*const CudaSolveConfig, *mut *mut FuGpuAgmgHandle) -> i32;
type AnalyzeFn = unsafe extern "C" fn(*mut FuGpuAgmgHandle, i32, *const i32, *const i32) -> i32;
type FactorSolveFn = unsafe extern "C" fn(
    *mut FuGpuAgmgHandle,
    *const f64,
    *const f64,
    *mut f64,
    *mut CudaSolveInfo,
) -> i32;
type DestroyFn = unsafe extern "C" fn(*mut FuGpuAgmgHandle);
type LastErrorFn = unsafe extern "C" fn(*const FuGpuAgmgHandle) -> *const c_char;

/// Platform dynamic library handle.
struct RawLib {
    handle: *mut c_void,
}

// SAFETY: OS shared-library handles (`HMODULE` / `dlopen` handle) are process-wide and thread-safe
// to resolve symbols from once loaded.
unsafe impl Send for RawLib {}
unsafe impl Sync for RawLib {}

impl Drop for RawLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: handle was returned by `LoadLibraryW` / `dlopen`.
            unsafe {
                platform::close(self.handle);
            }
        }
    }
}

/// Dynamically loaded CUDA AGMG plugin library.
pub struct AgmgLibrary {
    _lib: RawLib,
    loaded_path: String,
    fn_probe: ProbeFn,
    fn_create: CreateFn,
    fn_analyze: AnalyzeFn,
    fn_factor_solve: FactorSolveFn,
    fn_destroy: DestroyFn,
    fn_last_error: LastErrorFn,
}

// SAFETY: All function pointers reside in `_lib` which lives as long as `AgmgLibrary`.
unsafe impl Send for AgmgLibrary {}
unsafe impl Sync for AgmgLibrary {}

/// Platform default shared-library file name (`libfast_unsteady_gpu_agmg.so` or
/// `fast_unsteady_gpu_agmg.dll`).
pub fn default_library_filename() -> &'static str {
    #[cfg(target_os = "windows")]
    {
        "fast_unsteady_gpu_agmg.dll"
    }
    #[cfg(target_os = "macos")]
    {
        "libfast_unsteady_gpu_agmg.dylib"
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        "libfast_unsteady_gpu_agmg.so"
    }
}

static GLOBAL_LIB: OnceLock<Result<AgmgLibrary, String>> = OnceLock::new();

impl AgmgLibrary {
    /// Load (or return the process-cached) companion CUDA AGMG shared library.
    ///
    /// Search order:
    /// 1. `FAST_UNSTEADY_GPU_AMG_LIB` environment variable (explicit file path).
    /// 2. Executable-adjacent directory (`<exe_dir>/libfast_unsteady_gpu_agmg.{so,dll}`).
    /// 3. Standard OS dynamic library search path (`LD_LIBRARY_PATH` / `PATH`).
    pub fn global() -> Result<&'static Self, AccelError> {
        match GLOBAL_LIB.get_or_init(|| Self::load_default().map_err(|e| e.to_string())) {
            Ok(lib) => Ok(lib),
            Err(msg) => Err(AccelError::Unavailable(msg.clone())),
        }
    }

    /// Load the plugin directly from an explicit path (useful for tests or custom installations).
    pub fn load_from_path(path: &Path) -> Result<Self, AccelError> {
        let display = path.display().to_string();
        // SAFETY: OS dynamic loader call with valid path.
        let handle = unsafe { platform::open(path) }.map_err(|e| {
            AccelError::Unavailable(format!("failed to load CUDA AGMG plugin '{display}': {e}"))
        })?;
        Self::bind_symbols(RawLib { handle }, display)
    }

    fn load_default() -> Result<Self, AccelError> {
        if let Ok(explicit) = std::env::var(ENV_LIB_PATH) {
            let trimmed = explicit.trim();
            if !trimmed.is_empty() {
                return Self::load_from_path(Path::new(trimmed));
            }
        }

        let filename = default_library_filename();
        let mut tried: Vec<String> = Vec::new();

        if let Ok(exe) = std::env::current_exe()
            && let Some(dir) = exe.parent()
        {
            let adjacent: PathBuf = dir.join(filename);
            if adjacent.exists() {
                match Self::load_from_path(&adjacent) {
                    Ok(lib) => return Ok(lib),
                    Err(e) => tried.push(format!("{} ({e})", adjacent.display())),
                }
            } else {
                tried.push(adjacent.display().to_string());
            }
        }

        match Self::load_from_path(Path::new(filename)) {
            Ok(lib) => Ok(lib),
            Err(e) => {
                tried.push(format!("{filename} ({e})"));
                Err(AccelError::Unavailable(format!(
                    "CUDA AGMG plugin '{filename}' not found (tried: {}). \
                     Build it via crates/fast-unsteady-gpu-dw-cuda/cuda/build_plugin.sh \
                     (or build_plugin.ps1 on Windows) and set {ENV_LIB_PATH} or place it \
                     next to the fast-unsteady executable.",
                    tried.join("; ")
                )))
            }
        }
    }

    fn bind_symbols(lib: RawLib, loaded_path: String) -> Result<Self, AccelError> {
        unsafe fn load_sym<T: Copy>(
            handle: *mut c_void,
            name: &str,
            path: &str,
        ) -> Result<T, AccelError> {
            let cname = CString::new(name).expect("valid symbol name");
            // SAFETY: `handle` is valid and `cname` is NUL-terminated.
            let ptr = unsafe { platform::symbol(handle, cname.as_ptr()) }.ok_or_else(|| {
                AccelError::Backend(format!(
                    "CUDA AGMG plugin '{path}' is missing required symbol '{name}'"
                ))
            })?;
            // SAFETY: caller ensures `T` matches the exported C function signature in `agmg_plugin.h`.
            Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
        }

        // SAFETY: `lib.handle` is a valid loaded library; signatures match `cuda/agmg_plugin.h`.
        let (fn_probe, fn_create, fn_analyze, fn_factor_solve, fn_destroy, fn_last_error) = unsafe {
            (
                load_sym::<ProbeFn>(lib.handle, "fu_gpu_agmg_probe", &loaded_path)?,
                load_sym::<CreateFn>(lib.handle, "fu_gpu_agmg_create", &loaded_path)?,
                load_sym::<AnalyzeFn>(lib.handle, "fu_gpu_agmg_analyze", &loaded_path)?,
                load_sym::<FactorSolveFn>(lib.handle, "fu_gpu_agmg_factor_solve", &loaded_path)?,
                load_sym::<DestroyFn>(lib.handle, "fu_gpu_agmg_destroy", &loaded_path)?,
                load_sym::<LastErrorFn>(lib.handle, "fu_gpu_agmg_last_error", &loaded_path)?,
            )
        };

        Ok(Self {
            _lib: lib,
            loaded_path,
            fn_probe,
            fn_create,
            fn_analyze,
            fn_factor_solve,
            fn_destroy,
            fn_last_error,
        })
    }

    pub fn loaded_path(&self) -> &str {
        &self.loaded_path
    }

    pub fn last_global_error(&self) -> String {
        self.last_error(std::ptr::null())
    }

    pub(crate) fn last_error(&self, handle: *const FuGpuAgmgHandle) -> String {
        // SAFETY: `fn_last_error` accepts NULL or a valid handle and returns a NUL-terminated C string.
        let ptr = unsafe { (self.fn_last_error)(handle) };
        if ptr.is_null() {
            return String::new();
        }
        // SAFETY: plugin guarantees a valid NUL-terminated string until the next call on this thread.
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }

    pub fn probe(&self, device_id: i32) -> Result<CudaDeviceInfo, AccelError> {
        let mut info = CudaDeviceInfo {
            device_id,
            ..CudaDeviceInfo::default()
        };
        // SAFETY: `info` is valid `#[repr(C)]` memory matching `FuGpuAgmgDeviceInfo`.
        let rc = unsafe { (self.fn_probe)(&mut info) };
        match FfiStatus::from_code(rc) {
            FfiStatus::Ok => {
                if info.abi_version != ABI_VERSION {
                    return Err(AccelError::AbiVersionMismatch {
                        expected: ABI_VERSION,
                        found: info.abi_version,
                    });
                }
                Ok(info)
            }
            FfiStatus::NoDevice => Err(AccelError::Unavailable(self.last_error(std::ptr::null()))),
            _ => Err(AccelError::Backend(format!(
                "fu_gpu_agmg_probe failed (rc={rc}): {}",
                self.last_error(std::ptr::null())
            ))),
        }
    }

    pub fn create(&'static self, cfg: &CudaSolveConfig) -> Result<GpuHandle, (FfiStatus, String)> {
        let mut raw: *mut FuGpuAgmgHandle = std::ptr::null_mut();
        // SAFETY: valid config pointer and output pointer.
        let rc = unsafe { (self.fn_create)(cfg, &mut raw) };
        let status = FfiStatus::from_code(rc);
        if status == FfiStatus::Ok && !raw.is_null() {
            Ok(GpuHandle { lib: self, raw })
        } else {
            Err((status, self.last_error(std::ptr::null())))
        }
    }
}

/// RAII wrapper around an opaque `FuGpuAgmgHandle*`.
pub struct GpuHandle {
    lib: &'static AgmgLibrary,
    raw: *mut FuGpuAgmgHandle,
}

// SAFETY: A `FuGpuAgmgHandle` owns exclusive GPU resources and is only accessed via `&mut self`.
unsafe impl Send for GpuHandle {}

impl GpuHandle {
    pub fn analyze(
        &mut self,
        n: i32,
        row_ptr: &[i32],
        col_idx: &[i32],
    ) -> Result<(), (FfiStatus, String)> {
        // SAFETY: slices are valid for the duration of the FFI call and match `n`.
        let rc = unsafe { (self.lib.fn_analyze)(self.raw, n, row_ptr.as_ptr(), col_idx.as_ptr()) };
        let status = FfiStatus::from_code(rc);
        if status == FfiStatus::Ok {
            Ok(())
        } else {
            Err((status, self.lib.last_error(self.raw)))
        }
    }

    pub fn factor_solve(
        &mut self,
        upper_values: &[f64],
        rhs: &[f64],
        sol: &mut [f64],
    ) -> Result<CudaSolveInfo, (FfiStatus, String)> {
        let mut info = CudaSolveInfo::default();
        // SAFETY: buffers are valid and sized according to the analyzed pattern.
        let rc = unsafe {
            (self.lib.fn_factor_solve)(
                self.raw,
                upper_values.as_ptr(),
                rhs.as_ptr(),
                sol.as_mut_ptr(),
                &mut info,
            )
        };
        let status = FfiStatus::from_code(rc);
        if status == FfiStatus::Ok {
            Ok(info)
        } else {
            Err((status, self.lib.last_error(self.raw)))
        }
    }
}

impl Drop for GpuHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` was allocated by `fu_gpu_agmg_create` and is destroyed once here.
            unsafe {
                (self.lib.fn_destroy)(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

#[cfg(windows)]
mod platform {
    use std::ffi::{c_char, c_void};
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryW(lpLibFileName: *const u16) -> *mut c_void;
        fn GetProcAddress(hModule: *mut c_void, lpProcName: *const c_char) -> *mut c_void;
        fn FreeLibrary(hLibModule: *mut c_void) -> i32;
        fn GetLastError() -> u32;
    }

    pub unsafe fn open(path: &Path) -> Result<*mut c_void, String> {
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
        // SAFETY: `wide` is a NUL-terminated UTF-16 path.
        let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
        if handle.is_null() {
            // SAFETY: retrieves thread-local Windows error code from the failed `LoadLibraryW`.
            let err = unsafe { GetLastError() };
            Err(format!("Windows LoadLibraryW error code {err}"))
        } else {
            Ok(handle)
        }
    }

    pub unsafe fn symbol(handle: *mut c_void, name: *const c_char) -> Option<*mut c_void> {
        // SAFETY: `handle` is a valid module and `name` is NUL-terminated ASCII.
        let ptr = unsafe { GetProcAddress(handle, name) };
        (!ptr.is_null()).then_some(ptr)
    }

    pub unsafe fn close(handle: *mut c_void) {
        // SAFETY: `handle` was returned by `LoadLibraryW`.
        unsafe {
            FreeLibrary(handle);
        }
    }
}

#[cfg(unix)]
mod platform {
    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    const RTLD_NOW: c_int = 2;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
        fn dlerror() -> *const c_char;
    }

    pub unsafe fn open(path: &Path) -> Result<*mut c_void, String> {
        let cname = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| "library path contains interior NUL byte".to_string())?;
        // SAFETY: `cname` is a NUL-terminated path string.
        let handle = unsafe { dlopen(cname.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            // SAFETY: `dlerror` returns NULL or a NUL-terminated error message.
            let err = unsafe { dlerror() };
            let msg = if err.is_null() {
                "unknown dlopen failure".to_string()
            } else {
                unsafe { CStr::from_ptr(err) }
                    .to_string_lossy()
                    .into_owned()
            };
            Err(msg)
        } else {
            Ok(handle)
        }
    }

    pub unsafe fn symbol(handle: *mut c_void, name: *const c_char) -> Option<*mut c_void> {
        // SAFETY: `handle` is a valid `dlopen` handle and `name` is NUL-terminated.
        let ptr = unsafe { dlsym(handle, name) };
        (!ptr.is_null()).then_some(ptr)
    }

    pub unsafe fn close(handle: *mut c_void) {
        // SAFETY: `handle` was returned by `dlopen`.
        unsafe {
            dlclose(handle);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c_abi_struct_layouts_match_header() {
        // Verify sizes & alignment match the C header `cuda/agmg_plugin.h` on 64-bit targets.
        assert_eq!(std::mem::size_of::<CudaDeviceInfo>(), 312);
        assert_eq!(std::mem::size_of::<CudaSolveConfig>(), 72);
        assert_eq!(std::mem::size_of::<CudaSolveInfo>(), 64);

        let cfg = CudaSolveConfig::default();
        assert_eq!(cfg.abi_version, ABI_VERSION);
        assert_eq!(cfg.cycle_mode, CYCLE_ADAPTIVE);
        assert_eq!(cfg.precision_mode, PREC_MP_SAFE_F32_ALL);
    }

    #[test]
    fn missing_plugin_returns_clear_unavailable_error() {
        let err = AgmgLibrary::load_from_path(Path::new(
            "/nonexistent/libfast_unsteady_gpu_agmg_test.so",
        ))
        .err()
        .expect("loading nonexistent path must fail");
        assert!(matches!(err, AccelError::Unavailable(_)), "{err:?}");
    }
}
