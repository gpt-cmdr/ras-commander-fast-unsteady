//! Opt-in batched multi-storm `Ensemble-AGMG-B` solver (the plugin's optional `fu_gpu_ens_*`
//! exports).
//!
//! `B` storms on one mesh share one upper-triangle CSR pattern with different SPD M-matrix
//! values. The plugin builds one unscaled boolean double-pairwise hierarchy on the storms'
//! entrywise envelope (largest diagonal, most negative off-diagonal), assembles every storm's
//! own Galerkin operators on the shared coarse patterns, and runs V-cycle PCG on all storms
//! together with a per-storm active mask. Every storm solves its own matrix; a storm's iterates
//! are bitwise the same for every batch size and layout. Nothing here changes the single-storm
//! solver or the default solver selection.

use crate::loader::{AgmgLibrary, FfiStatus};
use std::ffi::{CStr, c_char};

/// C ABI version of the `fu_gpu_ens_*` exports (`FU_GPU_ENS_ABI_VERSION`).
pub const ENS_ABI_VERSION: u32 = 1;

/// Largest batch one handle solves (`FU_GPU_ENS_MAX_BATCH`).
pub const ENS_MAX_BATCH: usize = 16;

/// Device layout of the batch's values and vectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnsLayout {
    /// Storm fastest: values `[nnz][B]`, vectors `[n][B]`.
    Interleaved,
    /// Storm slowest: values `[B][nnz]`, vectors `[B][n]`.
    Blocked,
}

impl EnsLayout {
    /// The C ABI code (`FU_GPU_ENS_LAYOUT_*`).
    pub fn code(self) -> i32 {
        match self {
            Self::Interleaved => 0,
            Self::Blocked => 1,
        }
    }

    /// Short label (`il` / `bl`).
    pub fn label(self) -> &'static str {
        match self {
            Self::Interleaved => "il",
            Self::Blocked => "bl",
        }
    }

    /// Parse `il` / `interleaved` or `bl` / `blocked`.
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim() {
            "il" | "interleaved" => Some(Self::Interleaved),
            "bl" | "blocked" => Some(Self::Blocked),
            _ => None,
        }
    }
}

/// Handle configuration matching `FuGpuEnsConfig`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CudaEnsConfig {
    pub abi_version: u32,
    pub device_id: i32,
    pub batch: i32,
    pub layout: i32,
    pub tol: f64,
    pub max_iters: i32,
    pub coarsest_max: i32,
    pub beta: f64,
    pub mu_max: f64,
    pub omega_c: f64,
    pub use_cuda_graph: i32,
    pub polish_rounds: i32,
}

impl CudaEnsConfig {
    /// Defaults for `batch` storms in `layout`.
    pub fn new(batch: usize, layout: EnsLayout) -> Self {
        Self {
            batch: i32::try_from(batch).unwrap_or(i32::MAX),
            layout: layout.code(),
            ..Self::default()
        }
    }
}

impl Default for CudaEnsConfig {
    fn default() -> Self {
        Self {
            abi_version: ENS_ABI_VERSION,
            device_id: 0,
            batch: 1,
            layout: 0,
            tol: 1e-12,
            max_iters: 500,
            coarsest_max: 128,
            beta: 0.25,
            mu_max: 4.0,
            omega_c: 1.0,
            use_cuda_graph: 1,
            polish_rounds: 3,
        }
    }
}

/// Shared-hierarchy telemetry matching `FuGpuEnsHierarchyInfo`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CudaEnsHierarchyInfo {
    pub num_levels: i32,
    pub coarsest_n: i32,
    pub n: i32,
    pub full_nnz: i32,
    pub operator_complexity: f64,
    pub setup_ms: f64,
    pub vram_bytes: u64,
}

/// Per-solve telemetry matching `FuGpuEnsSolveInfo`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CudaEnsSolveInfo {
    pub batch: i32,
    pub all_converged: i32,
    pub iters: [i32; ENS_MAX_BATCH],
    pub converged: [i32; ENS_MAX_BATCH],
    pub rel_residual: [f64; ENS_MAX_BATCH],
    pub solve_ms: f64,
    pub gpu_ms: f64,
    pub kernels: i64,
    pub launches: i64,
    pub polish_rounds_used: i32,
    pub loop_iters: i32,
    pub vram_bytes: u64,
    pub device_used_bytes: u64,
}

/// Opaque C handle type (`FuGpuEnsHandle`).
#[repr(C)]
pub struct FuGpuEnsHandle {
    _private: [u8; 0],
}

pub(crate) type EnsCreateFn =
    unsafe extern "C" fn(*const CudaEnsConfig, *mut *mut FuGpuEnsHandle) -> i32;
pub(crate) type EnsSetupFn = unsafe extern "C" fn(
    *mut FuGpuEnsHandle,
    i32,
    *const i32,
    *const i32,
    i32,
    *const f64,
    *mut CudaEnsHierarchyInfo,
) -> i32;
pub(crate) type EnsUpdateFn =
    unsafe extern "C" fn(*mut FuGpuEnsHandle, *const f64, *mut f64) -> i32;
pub(crate) type EnsSolveFn =
    unsafe extern "C" fn(*mut FuGpuEnsHandle, *const f64, *mut f64, *mut CudaEnsSolveInfo) -> i32;
pub(crate) type EnsDestroyFn = unsafe extern "C" fn(*mut FuGpuEnsHandle);
pub(crate) type EnsLastErrorFn = unsafe extern "C" fn(*const FuGpuEnsHandle) -> *const c_char;

/// The `fu_gpu_ens_*` entry points (all present or none).
#[derive(Clone, Copy)]
pub(crate) struct EnsSymbols {
    pub(crate) create: EnsCreateFn,
    pub(crate) setup: EnsSetupFn,
    pub(crate) update: EnsUpdateFn,
    pub(crate) solve: EnsSolveFn,
    pub(crate) destroy: EnsDestroyFn,
    pub(crate) last_error: EnsLastErrorFn,
}

/// Result of an ensemble call: the plugin status and message on failure.
pub type EnsResult<T> = Result<T, (FfiStatus, String)>;

/// RAII wrapper around one `FuGpuEnsHandle*`.
pub struct EnsembleSolver {
    syms: EnsSymbols,
    raw: *mut FuGpuEnsHandle,
    batch: usize,
    n: usize,
    upper_nnz: usize,
}

// SAFETY: a handle owns exclusive GPU resources and is only used through `&mut self`.
unsafe impl Send for EnsembleSolver {}

fn ens_error(syms: &EnsSymbols, raw: *const FuGpuEnsHandle) -> String {
    // SAFETY: `last_error` accepts NULL or a valid handle and returns a NUL-terminated string.
    let ptr = unsafe { (syms.last_error)(raw) };
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY: the plugin keeps the string valid until the next call on this handle/thread.
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

fn invalid(msg: &str) -> (FfiStatus, String) {
    (FfiStatus::InvalidArg, msg.to_string())
}

pub(crate) fn check_row_ptr(row_ptr: &[i32]) -> EnsResult<()> {
    if row_ptr.first() != Some(&0) || row_ptr.windows(2).any(|w| w[1] <= w[0]) {
        return Err(invalid(
            "upper CSR must start at zero and have nonempty, increasing rows",
        ));
    }
    Ok(())
}

impl EnsembleSolver {
    /// Create a handle; fails with `NoDevice` when the plugin lacks the ensemble exports.
    pub fn new(lib: &AgmgLibrary, cfg: &CudaEnsConfig) -> EnsResult<Self> {
        let Some(syms) = lib.ens_symbols() else {
            return Err((
                FfiStatus::NoDevice,
                "loaded CUDA plugin does not export fu_gpu_ens_*".into(),
            ));
        };
        let batch = usize::try_from(cfg.batch)
            .ok()
            .filter(|b| (1..=ENS_MAX_BATCH).contains(b))
            .ok_or_else(|| invalid("batch must be in 1..=16"))?;
        let mut raw: *mut FuGpuEnsHandle = std::ptr::null_mut();
        // SAFETY: valid config and output pointers.
        let rc = unsafe { (syms.create)(cfg, &mut raw) };
        let status = FfiStatus::from_code(rc);
        if status != FfiStatus::Ok || raw.is_null() {
            return Err((status, ens_error(&syms, std::ptr::null())));
        }
        Ok(Self {
            syms,
            raw,
            batch,
            n: 0,
            upper_nnz: 0,
        })
    }

    /// Storms per solve.
    pub fn batch(&self) -> usize {
        self.batch
    }

    fn check(&self, rc: i32) -> EnsResult<()> {
        let status = FfiStatus::from_code(rc);
        if status == FfiStatus::Ok {
            Ok(())
        } else {
            Err((status, ens_error(&self.syms, self.raw)))
        }
    }

    /// Build the shared hierarchy on the envelope of the storms in `env_values` (any number of
    /// storm-major value sets of the pattern) and upload the patterns.
    pub fn setup(
        &mut self,
        row_ptr: &[i32],
        col_idx: &[i32],
        env_values: &[f64],
    ) -> EnsResult<CudaEnsHierarchyInfo> {
        let n = row_ptr
            .len()
            .checked_sub(1)
            .filter(|&n| n > 0)
            .ok_or_else(|| invalid("row_ptr must hold n + 1 >= 2 entries"))?;
        check_row_ptr(row_ptr)?;
        let nnz = usize::try_from(row_ptr[n]).map_err(|_| invalid("negative nnz"))?;
        if col_idx.len() != nnz || nnz == 0 {
            return Err(invalid("col_idx length must equal row_ptr[n]"));
        }
        if env_values.is_empty() || !env_values.len().is_multiple_of(nnz) {
            return Err(invalid("env_values must hold whole storms of the pattern"));
        }
        let storms =
            i32::try_from(env_values.len() / nnz).map_err(|_| invalid("too many storms"))?;
        let n_i32 = i32::try_from(n).map_err(|_| invalid("n exceeds i32"))?;
        let mut info = CudaEnsHierarchyInfo::default();
        // SAFETY: slices are valid for the call and match the declared lengths.
        let rc = unsafe {
            (self.syms.setup)(
                self.raw,
                n_i32,
                row_ptr.as_ptr(),
                col_idx.as_ptr(),
                storms,
                env_values.as_ptr(),
                &mut info,
            )
        };
        self.check(rc)?;
        self.n = n;
        self.upper_nnz = nnz;
        Ok(info)
    }

    /// Upload the batch's values (`batch * upper_nnz`, storm-major) and rebuild every storm's
    /// Galerkin operators on the frozen hierarchy. Returns the wall time in ms.
    pub fn update(&mut self, values: &[f64]) -> EnsResult<f64> {
        if self.upper_nnz == 0 {
            return Err((FfiStatus::OutOfOrder, "call setup first".into()));
        }
        if values.len() != self.batch * self.upper_nnz {
            return Err(invalid("values must hold batch * upper_nnz entries"));
        }
        let mut ms = 0.0;
        // SAFETY: `values` holds batch * upper_nnz entries.
        let rc = unsafe { (self.syms.update)(self.raw, values.as_ptr(), &mut ms) };
        self.check(rc)?;
        Ok(ms)
    }

    /// Solve every storm from a zero start (`batch * n` right-hand sides and solutions,
    /// storm-major). A storm that misses tolerance is reported in the info
    /// (`all_converged == 0`), not as an error.
    pub fn solve(&mut self, rhs: &[f64], sol: &mut [f64]) -> EnsResult<CudaEnsSolveInfo> {
        if self.n == 0 {
            return Err((FfiStatus::OutOfOrder, "call setup first".into()));
        }
        let len = self.batch * self.n;
        if rhs.len() != len || sol.len() != len {
            return Err(invalid("rhs and sol must hold batch * n entries"));
        }
        let mut info = CudaEnsSolveInfo::default();
        // SAFETY: buffers hold batch * n entries.
        let rc = unsafe { (self.syms.solve)(self.raw, rhs.as_ptr(), sol.as_mut_ptr(), &mut info) };
        match FfiStatus::from_code(rc) {
            FfiStatus::Ok | FfiStatus::NotConverged => Ok(info),
            status => Err((status, ens_error(&self.syms, self.raw))),
        }
    }
}

impl Drop for EnsembleSolver {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `raw` came from `fu_gpu_ens_create` and is destroyed once.
            unsafe { (self.syms.destroy)(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::*;

    #[test]
    fn ensemble_c_abi_layouts_match_header() {
        assert_eq!(std::mem::size_of::<CudaEnsConfig>(), 64);
        assert_eq!(std::mem::size_of::<CudaEnsHierarchyInfo>(), 40);
        assert_eq!(std::mem::size_of::<CudaEnsSolveInfo>(), 320);
        let cfg = CudaEnsConfig::new(8, EnsLayout::Blocked);
        assert_eq!(cfg.abi_version, ENS_ABI_VERSION);
        assert_eq!(cfg.batch, 8);
        assert_eq!(cfg.layout, 1);
        assert_eq!(cfg.tol, 1e-12);
        assert_eq!(EnsLayout::parse("il"), Some(EnsLayout::Interleaved));
        assert_eq!(EnsLayout::parse("blocked"), Some(EnsLayout::Blocked));
        assert_eq!(EnsLayout::parse("x"), None);
    }

    /// A storage-plus-conductance grid system: storm `s` scales storage and conductances by
    /// deterministic per-entry factors in `[1 / contrast, 1]`; storm 0 has its upper half dry
    /// (2 % storage, no coupling between dry cells).
    fn grid_storms(
        nx: usize,
        ny: usize,
        storms: usize,
        contrast: f64,
    ) -> (Vec<i32>, Vec<i32>, Vec<f64>) {
        let n = nx * ny;
        let mut row_ptr = vec![0i32];
        let mut col_idx = Vec::new();
        for i in 0..n {
            let (x, y) = (i % nx, i / nx);
            col_idx.push(i as i32);
            if x + 1 < nx {
                col_idx.push((i + 1) as i32);
            }
            if y + 1 < ny {
                col_idx.push((i + nx) as i32);
            }
            row_ptr.push(col_idx.len() as i32);
        }
        let nnz = col_idx.len();
        let hash = |a: usize, b: usize| {
            let mut z =
                (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (b as u64).wrapping_add(17);
            z = (z ^ (z >> 31)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            ((z ^ (z >> 29)) >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut values = vec![0.0; storms * nnz];
        for s in 0..storms {
            let v = &mut values[s * nnz..(s + 1) * nnz];
            let dry = |i: usize| s == 0 && i / nx >= ny / 2;
            let mut diag = vec![0.0; n];
            for i in 0..n {
                let base = 1.0 + 9.0 * hash(i, 1);
                let scale = contrast.powf(-hash(i, 2 + s));
                diag[i] = if dry(i) { 0.02 * base } else { base * scale };
            }
            for i in 0..n {
                for e in row_ptr[i] as usize..row_ptr[i + 1] as usize {
                    let j = col_idx[e] as usize;
                    if j == i {
                        continue;
                    }
                    let w = if dry(i) && dry(j) {
                        0.0
                    } else {
                        50.0 * (1.0 + hash(e, 3)) * contrast.powf(-hash(e, 4 + s))
                    };
                    v[e] = -w;
                    diag[i] += w;
                    diag[j] += w;
                }
            }
            for i in 0..n {
                v[row_ptr[i] as usize] = diag[i];
            }
        }
        (row_ptr, col_idx, values)
    }

    fn residual(row_ptr: &[i32], col_idx: &[i32], v: &[f64], x: &[f64], b: &[f64]) -> f64 {
        let mut r = b.to_vec();
        for i in 0..row_ptr.len() - 1 {
            for e in row_ptr[i] as usize..row_ptr[i + 1] as usize {
                let j = col_idx[e] as usize;
                r[i] -= v[e] * x[j];
                if j != i {
                    r[j] -= v[e] * x[i];
                }
            }
        }
        let num: f64 = r.iter().map(|t| t * t).sum();
        let den: f64 = b.iter().map(|t| t * t).sum();
        (num / den).sqrt()
    }

    /// Runs only where the plugin is reachable (`FAST_UNSTEADY_GPU_AMG_LIB` or next to the
    /// test binary) and exports the ensemble entry points; otherwise passes without a device.
    #[test]
    fn batched_storms_match_single_storm_solves_bitwise() {
        let Ok(lib) = AgmgLibrary::global() else {
            return;
        };
        if lib.ens_symbols().is_none() || lib.probe(0).is_err() {
            return;
        }
        let (nx, ny, storms) = (90, 70, 4);
        let (row_ptr, col_idx, values) = grid_storms(nx, ny, storms, 100.0);
        let n = nx * ny;
        let nnz = col_idx.len();
        let rhs: Vec<f64> = (0..storms * n)
            .map(|k| ((k % n) as f64 * 0.01 * (1.0 + (k / n) as f64)).sin() + 0.5)
            .collect();
        let mut batched = std::collections::HashMap::new();
        for layout in [EnsLayout::Interleaved, EnsLayout::Blocked] {
            let cfg = CudaEnsConfig {
                coarsest_max: 64,
                ..CudaEnsConfig::new(storms, layout)
            };
            let mut solver = EnsembleSolver::new(lib, &cfg).expect("create");
            let info = solver.setup(&row_ptr, &col_idx, &values).expect("setup");
            assert!(info.num_levels >= 3, "levels {}", info.num_levels);
            solver.update(&values).expect("update");
            let mut x = vec![0.0; storms * n];
            let out = solver.solve(&rhs, &mut x).expect("solve");
            assert_eq!(out.all_converged, 1, "{out:?}");
            for s in 0..storms {
                let res = residual(
                    &row_ptr,
                    &col_idx,
                    &values[s * nnz..(s + 1) * nnz],
                    &x[s * n..(s + 1) * n],
                    &rhs[s * n..(s + 1) * n],
                );
                assert!(res < 1e-10, "storm {s} residual {res}");
            }
            batched.insert(layout.label(), (x, out.iters));
        }
        let cfg = CudaEnsConfig {
            coarsest_max: 64,
            ..CudaEnsConfig::new(1, EnsLayout::Interleaved)
        };
        let mut one = EnsembleSolver::new(lib, &cfg).expect("create");
        one.setup(&row_ptr, &col_idx, &values).expect("setup");
        for s in 0..storms {
            one.update(&values[s * nnz..(s + 1) * nnz]).expect("update");
            let mut x1 = vec![0.0; n];
            let out = one.solve(&rhs[s * n..(s + 1) * n], &mut x1).expect("solve");
            for (label, (x, iters)) in &batched {
                assert_eq!(iters[s], out.iters[0], "{label} storm {s} iterations");
                let same = x[s * n..(s + 1) * n]
                    .iter()
                    .zip(&x1)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(
                    same,
                    "{label} storm {s} differs from the single-storm solve"
                );
            }
        }
    }
}
