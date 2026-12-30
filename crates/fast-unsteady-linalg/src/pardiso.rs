//! Intel oneMKL PARDISO through FFI (feature `mkl`; real calls need `mkl-link`).
//!
//! Bindings are written from Intel's public oneMKL Developer Reference (the C `pardiso` and
//! `pardisoinit` prototypes, `iparm` and `phase` tables). The native solver's PARDISO usage
//! pattern (phase 13 first, then 23, symbolic analysis reused, release with -1; mtype 11 or 2;
//! single precision on the 1D finite-difference option) is recorded in ASSESSMENT §7a and
//! `evidence/2026-11-30-mkl-usage-and-engines.md`; this backend exposes the knobs needed to
//! reproduce it. Matrix capture-and-replay (ASSESSMENT §10, item 4) qualifies it.
//!
//! Without `mkl-link`, every call returns [`SolverError::Unavailable`], so the crate builds and
//! tests on hosts without MKL.

// Without `mkl-link` the handle and matrix type are never passed to MKL.
#![cfg_attr(not(feature = "mkl-link"), allow(dead_code))]

#[cfg(feature = "mkl-link")]
mod fd32;
#[cfg(feature = "mkl-link")]
pub use fd32::PardisoFd32;

use crate::spd_reuse::{self, Lru};
use crate::{CsrMatrix, CsrPattern, LinearSolver, Precision, SolverError};
use std::cell::RefCell;
use std::ffi::c_void;

/// MKL's default 32-bit integer interface (LP64).
pub type MklInt = i32;

/// PARDISO matrix types used by HEC-RAS 7.0.2 (ASSESSMENT §7a).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum MatrixType {
    /// Real, structurally symmetric.
    RealStructSym = 1,
    /// Real, symmetric positive definite.
    RealSpd = 2,
    /// Real, nonsymmetric.
    RealNonsym = 11,
}

/// PARDISO `phase` values.
pub mod phase {
    pub const ANALYSIS: super::MklInt = 11;
    pub const ANALYSIS_FACTOR: super::MklInt = 12;
    pub const ANALYSIS_FACTOR_SOLVE: super::MklInt = 13;
    pub const FACTOR: super::MklInt = 22;
    pub const FACTOR_SOLVE: super::MklInt = 23;
    pub const SOLVE: super::MklInt = 33;
    pub const RELEASE_ALL: super::MklInt = -1;
}

/// Zero-based `iparm` indices (the reference manual numbers them from 1; index = number - 1).
pub mod iparm {
    /// iparm(1): 0 = fill all with defaults.
    pub const USE_NON_DEFAULTS: usize = 0;
    /// iparm(2): fill-in reducing ordering (2 = nested dissection from METIS).
    pub const ORDERING: usize = 1;
    /// iparm(28): 1 = single precision.
    pub const SINGLE_PRECISION: usize = 27;
    /// iparm(35): 1 = zero-based indexing.
    pub const ZERO_BASED: usize = 34;
    /// iparm(34): conditional numerical reproducibility / thread control on the engine-direct path.
    pub const CNR: usize = 33;
}

#[cfg(feature = "mkl-link")]
#[link(name = "mkl_rt")]
unsafe extern "C" {
    fn MKL_Set_Num_Threads_Local(n: MklInt) -> MklInt;
    fn pardisoinit(pt: *mut *mut c_void, mtype: *const MklInt, iparm: *mut MklInt);
    #[allow(clippy::too_many_arguments)]
    fn pardiso(
        pt: *mut *mut c_void,
        maxfct: *const MklInt,
        mnum: *const MklInt,
        mtype: *const MklInt,
        phase: *const MklInt,
        n: *const MklInt,
        a: *const c_void,
        ia: *const MklInt,
        ja: *const MklInt,
        perm: *mut MklInt,
        nrhs: *const MklInt,
        iparm: *mut MklInt,
        msglvl: *const MklInt,
        b: *mut c_void,
        x: *mut c_void,
        error: *mut MklInt,
    );
}

/// PARDISO error codes from the reference manual.
pub fn describe_error(code: MklInt) -> &'static str {
    match code {
        0 => "no error",
        -1 => "input inconsistent",
        -2 => "not enough memory",
        -3 => "reordering problem",
        -4 => "zero pivot, numerical factorization or iterative refinement problem",
        -5 => "unclassified (internal) error",
        -6 => "reordering failed",
        -7 => "diagonal matrix is singular",
        -8 => "32-bit integer overflow problem",
        -9 => "not enough memory for OOC",
        -10 => "error opening OOC files",
        -11 => "read/write error with OOC files",
        -12 => "pardiso_64 called from 32-bit library",
        -13 => "interrupted by the mkl_progress function",
        -15 => "reordering failed (feature not supported)",
        _ => "unknown PARDISO error",
    }
}

/// Engine-direct SPD configurations observed in native 2D captures.
#[derive(Clone, Copy)]
enum NativeSpd {
    /// Diffusion-wave and SWE-ELM direct solves (p4a).
    Direct {
        variable_pattern: bool,
        legacy_cnr: bool,
    },
    /// SWE-ELM SLS pressure solve (p4b).
    Sls,
}

/// A PARDISO backend instance (one handle, one matrix).
pub struct PardisoSolver {
    /// The opaque internal handle (`pt`); must be zeroed before the first call.
    pt: [*mut c_void; 64],
    iparm: [MklInt; 64],
    mtype: MatrixType,
    precision: Precision,
    n: MklInt,
    ia: Vec<MklInt>,
    ja: Vec<MklInt>,
    values_f64: Vec<f64>,
    values_f32: Vec<f32>,
    analysed: bool,
    factored: bool,
    pattern: Option<CsrPattern>,
    q1d: bool,
    q1d_symbolic_ready: bool,
    permutation: Vec<MklInt>,
    /// 2D engine-direct SPD mode.
    native_spd: Option<NativeSpd>,
    /// Whether PARDISO holds internal memory for the current handle.
    allocated: bool,
    rhs_f64: Vec<f64>,
    /// `values_f64` holds the values of the factor PARDISO currently holds (factor skip).
    last_factored: bool,
    /// The reuse counters of the solve this solver belongs to.
    counters: spd_reuse::HandleCounters,
}

/// A PARDISO handle parked by the pattern cache (`spd_reuse`).
struct ParkedHandle {
    pt: [*mut c_void; 64],
    iparm: [MklInt; 64],
    mtype: MklInt,
    n: MklInt,
    ia: Vec<MklInt>,
    ja: Vec<MklInt>,
    values: Vec<f64>,
    last_factored: bool,
    mode: u8,
}

impl ParkedHandle {
    /// Estimated bytes held: PARDISO's reported memory (iparm(15)-(17), in KiB) plus the arrays.
    fn bytes(&self) -> usize {
        let kib = |i: usize| usize::try_from(self.iparm[i]).unwrap_or(0);
        let internal = kib(14).max(kib(15) + kib(16)) * 1024;
        internal + 4 * (self.ia.len() + self.ja.len()) + 8 * self.values.len()
    }

    fn release(mut self) {
        #[cfg(feature = "mkl-link")]
        {
            let (maxfct, mnum, nrhs, msglvl, phase) = (1, 1, 1, 0, phase::RELEASE_ALL);
            let mut error: MklInt = 0;
            // SAFETY: the handle was produced by PARDISO for these arrays and is released once.
            unsafe {
                pardiso(
                    self.pt.as_mut_ptr(),
                    &maxfct,
                    &mnum,
                    &self.mtype,
                    &phase,
                    &self.n,
                    self.values.as_ptr().cast(),
                    self.ia.as_ptr(),
                    self.ja.as_ptr(),
                    std::ptr::null_mut(),
                    &nrhs,
                    self.iparm.as_mut_ptr(),
                    &msglvl,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    &mut error,
                );
            }
        }
        #[cfg(not(feature = "mkl-link"))]
        let _ = &mut self;
    }
}

#[derive(Default)]
struct HandleCache(Lru<ParkedHandle>);

impl Drop for HandleCache {
    fn drop(&mut self) {
        for handle in self.0.drain() {
            handle.release();
        }
    }
}

thread_local! {
    static HANDLES: RefCell<HandleCache> = RefCell::new(HandleCache::default());
}

impl PardisoSolver {
    pub fn new(mtype: MatrixType, precision: Precision) -> Self {
        crate::mkl_sequential_layer();
        Self {
            pt: [std::ptr::null_mut(); 64],
            iparm: [0; 64],
            mtype,
            precision,
            n: 0,
            ia: Vec::new(),
            ja: Vec::new(),
            values_f64: Vec::new(),
            values_f32: Vec::new(),
            analysed: false,
            factored: false,
            pattern: None,
            q1d: false,
            q1d_symbolic_ready: false,
            permutation: Vec::new(),
            native_spd: None,
            allocated: false,
            rhs_f64: Vec::new(),
            last_factored: false,
            counters: spd_reuse::HandleCounters::default(),
        }
    }

    fn mode_tag(&self) -> u8 {
        match self.native_spd {
            Some(NativeSpd::Direct {
                variable_pattern: false,
                legacy_cnr,
            }) => {
                if legacy_cnr {
                    4
                } else {
                    1
                }
            }
            Some(NativeSpd::Direct {
                variable_pattern: true,
                legacy_cnr,
            }) => {
                if legacy_cnr {
                    5
                } else {
                    2
                }
            }
            Some(NativeSpd::Sls) => 3,
            None => 0,
        }
    }

    fn handle_key(&self) -> u64 {
        spd_reuse::pattern_key(
            self.n as usize,
            self.ia.iter().map(|&v| v as u64),
            self.ja.iter().map(|&v| v as u64),
        ) ^ u64::from(self.mode_tag())
    }

    /// Pattern cache: park the analysed handle instead of releasing it.
    fn park(&mut self) {
        if !(spd_reuse::options().pattern_cache && self.native_spd.is_some() && self.allocated) {
            return;
        }
        let key = self.handle_key();
        let handle = ParkedHandle {
            pt: self.pt,
            iparm: self.iparm,
            mtype: self.mtype as MklInt,
            n: self.n,
            ia: std::mem::take(&mut self.ia),
            ja: std::mem::take(&mut self.ja),
            values: std::mem::take(&mut self.values_f64),
            last_factored: self.last_factored,
            mode: self.mode_tag(),
        };
        let bytes = handle.bytes();
        let options = spd_reuse::options();
        let evicted = HANDLES.with(|h| {
            h.borrow_mut()
                .0
                .put(key, handle, bytes, options, &self.counters)
        });
        for handle in evicted {
            spd_reuse::count("mkl.cache_evict");
            handle.release();
        }
        self.pt.fill(std::ptr::null_mut());
        self.allocated = false;
        self.last_factored = false;
        self.factored = false;
        self.analysed = false;
    }

    /// Pattern cache: adopt a parked handle for the current arrays, if any.
    fn adopt(&mut self) -> bool {
        if !(spd_reuse::options().pattern_cache && self.native_spd.is_some()) {
            return false;
        }
        let key = self.handle_key();
        let (mode, n) = (self.mode_tag(), self.n);
        let (ia, ja) = (&self.ia, &self.ja);
        let found = HANDLES.with(|h| {
            h.borrow_mut().0.take(key, |p| {
                p.mode == mode && p.n == n && &p.ia == ia && &p.ja == ja
            })
        });
        match found {
            Some(p) => {
                spd_reuse::count("mkl.cache_hit");
                self.counters.note_hit(true);
                self.pt = p.pt;
                self.iparm = p.iparm;
                self.values_f64 = p.values;
                self.last_factored = p.last_factored;
                self.allocated = true;
                true
            }
            None => {
                spd_reuse::count("mkl.cache_miss");
                self.counters.note_hit(false);
                false
            }
        }
    }

    /// Native engine-direct SPD configuration for serial Q1D.
    pub fn q1d_serial() -> Self {
        let mut solver = Self::new(MatrixType::RealSpd, Precision::Double);
        solver.q1d = true;
        solver
    }

    /// Use the 1-core engine-direct settings and phase sequence observed in native 2D captures.
    /// Set `variable_pattern` for the active-cell solver instance.
    pub fn native_spd(variable_pattern: bool) -> Self {
        Self::native_spd_with_legacy_cnr(variable_pattern, false)
    }

    /// Use the 6.6 direct solver's PARDISO defaults when requested.
    pub fn native_spd_with_legacy_cnr(variable_pattern: bool, legacy_cnr: bool) -> Self {
        let mut solver = Self::new(MatrixType::RealSpd, Precision::Double);
        solver.native_spd = Some(NativeSpd::Direct {
            variable_pattern,
            legacy_cnr,
        });
        solver
    }

    /// Use the one-core SLS PARDISO settings for an SPD pressure system.
    /// SLS leaves the default refinement limit in effect and uses one-based CSR.
    pub fn native_sls_spd() -> Self {
        let mut solver = Self::new(MatrixType::RealSpd, Precision::Double);
        solver.native_spd = Some(NativeSpd::Sls);
        solver
    }

    /// Mutable access to `iparm` for settings the native solver uses (ordering, CNR).
    pub fn iparm_mut(&mut self) -> &mut [MklInt; 64] {
        &mut self.iparm
    }

    #[cfg(feature = "mkl-link")]
    fn call(&mut self, phase: MklInt, b: *mut c_void, x: *mut c_void) -> Result<(), SolverError> {
        let a: *const c_void = match self.precision {
            Precision::Double => self.values_f64.as_ptr().cast(),
            Precision::Single => self.values_f32.as_ptr().cast(),
        };
        self.call_with_values(phase, a, b, x)
    }

    #[cfg(feature = "mkl-link")]
    fn call_with_values(
        &mut self,
        phase: MklInt,
        a: *const c_void,
        b: *mut c_void,
        x: *mut c_void,
    ) -> Result<(), SolverError> {
        let (maxfct, mnum, nrhs, msglvl) = (1, 1, 1, 0);
        let mtype = self.mtype as MklInt;
        let _timer = spd_reuse::timer(match phase {
            11 => "mkl.11 analysis",
            12 => "mkl.12",
            13 => "mkl.13 analysis+factor+solve",
            22 => "mkl.22 factor",
            23 => "mkl.23 factor+solve",
            33 => "mkl.33 solve",
            -1 => "mkl.-1 release",
            _ => "mkl.other",
        });
        let mut error: MklInt = 0;
        let permutation = if self.q1d {
            self.permutation.as_mut_ptr()
        } else {
            std::ptr::null_mut()
        };
        // Opt-in subnormal flush of the 2D (native SPD) calls; Q1D is never switched.
        let _flush = crate::fp_mode::Scope::new(
            self.native_spd.is_some() && crate::mkl_flush_subnormals(),
            false,
        );
        // SAFETY: all pointers are live for the call; lengths agree with `n`, `ia` and `ja`
        // (checked in `analyze`/`factor`), and `pt` is only touched by PARDISO.
        unsafe {
            let previous_threads = self.q1d.then(|| MKL_Set_Num_Threads_Local(1));
            pardiso(
                self.pt.as_mut_ptr(),
                &maxfct,
                &mnum,
                &mtype,
                &phase,
                &self.n,
                a,
                self.ia.as_ptr(),
                self.ja.as_ptr(),
                permutation,
                &nrhs,
                self.iparm.as_mut_ptr(),
                &msglvl,
                b,
                x,
                &mut error,
            );
            if let Some(previous_threads) = previous_threads {
                MKL_Set_Num_Threads_Local(previous_threads);
            }
        }
        if error == 0 {
            Ok(())
        } else {
            Err(SolverError::Backend(format!(
                "PARDISO phase {phase}: error {error} ({})",
                describe_error(error)
            )))
        }
    }

    #[cfg(not(feature = "mkl-link"))]
    fn call(&mut self, _: MklInt, _: *mut c_void, _: *mut c_void) -> Result<(), SolverError> {
        Err(SolverError::Unavailable(
            "built without `mkl-link`; enable it and put mkl_rt on the library path".into(),
        ))
    }

    fn release(&mut self) {
        if self.pt.iter().any(|ptr| !ptr.is_null()) {
            let _ = self.call(
                phase::RELEASE_ALL,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            );
            self.pt.fill(std::ptr::null_mut());
        }
        self.analysed = false;
        self.factored = false;
        self.q1d_symbolic_ready = false;
        self.allocated = false;
        self.last_factored = false;
    }

    fn copy_values(&mut self, matrix: &CsrMatrix) -> Result<(), SolverError> {
        self.factored = false;
        let pattern = self
            .pattern
            .as_ref()
            .ok_or(SolverError::OutOfOrder("factor before analyze"))?;
        if pattern != &matrix.pattern || matrix.values.len() != pattern.nnz() {
            return Err(SolverError::DimensionMismatch(
                "values or pattern differ from analysis".into(),
            ));
        }
        match self.precision {
            Precision::Double => self.values_f64.copy_from_slice(&matrix.values),
            Precision::Single => {
                for (d, s) in self.values_f32.iter_mut().zip(&matrix.values) {
                    *d = *s as f32;
                }
            }
        }
        Ok(())
    }

    /// The p4a 2D engine-direct sequence: analysis, factor and solve on the first system,
    /// then factor and solve, checking the system against the analysed one-based arrays.
    fn native_spd_factor_solve(
        &mut self,
        matrix: &CsrMatrix,
        rhs: &[f64],
        x: &mut [f64],
    ) -> Result<(), SolverError> {
        if !self.analysed {
            return Err(SolverError::OutOfOrder("factor_solve before analyze"));
        }
        self.factored = false;
        if rhs.len() != self.n as usize
            || x.len() != rhs.len()
            || matrix.pattern.n != rhs.len()
            || matrix.values.len() != self.ja.len()
            || matrix
                .pattern
                .row_ptr
                .iter()
                .zip(&self.ia)
                .any(|(&rust, &mkl)| rust + 1 != mkl as usize)
            || matrix
                .pattern
                .col_idx
                .iter()
                .zip(&self.ja)
                .any(|(&rust, &mkl)| rust + 1 != mkl as usize)
            || matrix.pattern.row_ptr.len() != self.ia.len()
            || matrix.pattern.col_idx.len() != self.ja.len()
        {
            return Err(SolverError::DimensionMismatch(
                "system differs from analysed pattern".into(),
            ));
        }
        let options = spd_reuse::options();
        let equal = (options.skip_equal || spd_reuse::STATS)
            && self.allocated
            && self.last_factored
            && spd_reuse::bitwise_equal(&self.values_f64, &matrix.values);
        if equal {
            spd_reuse::count("mkl.values_equal_last_factor");
        }
        // Bitwise-equal values need no copy.
        if !equal {
            self.values_f64.copy_from_slice(&matrix.values);
        }
        self.rhs_f64.copy_from_slice(rhs);
        let b: *mut c_void = self.rhs_f64.as_mut_ptr().cast();
        let xp: *mut c_void = x.as_mut_ptr().cast();
        let null = std::ptr::null_mut();
        self.last_factored = false;
        if equal && options.skip_equal {
            self.counters.note_skipped_factorization();
            self.counters.note_work(0, 0, 1);
            self.call(phase::SOLVE, b, xp)?;
        } else if options.split_phases {
            self.counters.note_work(u64::from(!self.allocated), 1, 1);
            if !self.allocated {
                self.allocated = cfg!(feature = "mkl-link");
                self.call(phase::ANALYSIS, null, null)?;
            }
            self.call(phase::FACTOR, null, null)?;
            self.call(phase::SOLVE, b, xp)?;
        } else {
            self.counters.note_work(u64::from(!self.allocated), 1, 1);
            let phase = if self.allocated {
                phase::FACTOR_SOLVE
            } else {
                phase::ANALYSIS_FACTOR_SOLVE
            };
            self.allocated = cfg!(feature = "mkl-link");
            self.call(phase, b, xp)?;
        }
        self.last_factored = true;
        self.factored = true;
        Ok(())
    }

    fn init(&mut self) {
        #[cfg(feature = "mkl-link")]
        {
            let mtype = self.mtype as MklInt;
            // SAFETY: `pt` and `iparm` are 64-element arrays as the API requires.
            unsafe { pardisoinit(self.pt.as_mut_ptr(), &mtype, self.iparm.as_mut_ptr()) };
        }
        if self.q1d {
            self.iparm[iparm::USE_NON_DEFAULTS] = 1;
            self.iparm[iparm::ORDERING] = 2;
            self.iparm[7] = 0; // No iterative refinement.
            self.iparm[iparm::CNR] = 1;
            self.iparm[iparm::ZERO_BASED] = 0;
        } else {
            self.iparm[iparm::ZERO_BASED] = 1;
        }
        self.iparm[iparm::SINGLE_PRECISION] = i32::from(self.precision == Precision::Single);
        if let Some(mode) = self.native_spd {
            self.iparm[iparm::USE_NON_DEFAULTS] = 1;
            self.iparm[2] = 1;
            self.iparm[iparm::ZERO_BASED] = 0;
            match mode {
                NativeSpd::Direct {
                    variable_pattern,
                    legacy_cnr,
                } => {
                    self.iparm[iparm::ORDERING] = if variable_pattern { 3 } else { 2 };
                    self.iparm[7] = 0;
                    // iparm(34) = 1 is what HEC-RAS sets and does not keep PARDISO on one thread. On
                    // Kalamazoo (48,124 cells, 4 threads) 1 and 4 take the same time and give the
                    // same file as one thread does; 0 takes a third less time and iparm(24) = 1
                    // 40 % less, but both change the last bits, so neither is used.
                    self.iparm[iparm::CNR] = i32::from(!legacy_cnr);
                }
                NativeSpd::Sls => {
                    self.iparm[iparm::ORDERING] = 3;
                }
            }
        }
    }
}

impl LinearSolver for PardisoSolver {
    fn name(&self) -> &'static str {
        "mkl-pardiso"
    }

    fn precision(&self) -> Precision {
        self.precision
    }

    fn analyze(&mut self, pattern: &CsrPattern) -> Result<(), SolverError> {
        if self.mtype == MatrixType::RealSpd {
            pattern.validate_spd_upper()?;
        } else {
            pattern.validate()?;
        }
        let to_int = |v: usize| {
            MklInt::try_from(v).map_err(|_| SolverError::Pattern("index exceeds MKL LP64".into()))
        };
        let n = to_int(pattern.n)?;
        let offset = usize::from(self.q1d || self.native_spd.is_some());
        let ia = pattern
            .row_ptr
            .iter()
            .map(|&v| to_int(v + offset))
            .collect::<Result<_, _>>()?;
        let ja = pattern
            .col_idx
            .iter()
            .map(|&v| to_int(v + offset))
            .collect::<Result<_, _>>()?;
        self.park();
        self.release();
        self.n = n;
        self.ia = ia;
        self.ja = ja;
        self.values_f64.resize(pattern.nnz(), 0.0);
        self.values_f32.resize(pattern.nnz(), 0.0);
        self.init();
        if spd_reuse::STATS && self.native_spd.is_some() {
            spd_reuse::pattern(
                if self.mode_tag() == 1 {
                    "mkl.fixed"
                } else {
                    "mkl.variable"
                },
                self.handle_key(),
            );
        }
        // A handle adopted from the pattern cache continues with phase 23.
        self.adopt();
        if self.q1d && cfg!(feature = "mkl-link") {
            self.permutation.resize(pattern.n, 0);
            self.rhs_f64.resize(pattern.n, 0.0);
        } else if self.native_spd.is_some() && cfg!(feature = "mkl-link") {
            // The native 2D sequence starts with a combined analysis, factor and solve.
            self.rhs_f64.resize(pattern.n, 0.0);
        } else {
            self.allocated = cfg!(feature = "mkl-link");
            self.call(phase::ANALYSIS, std::ptr::null_mut(), std::ptr::null_mut())?;
        }
        self.pattern = Some(pattern.clone());
        self.analysed = true;
        Ok(())
    }

    fn factor(&mut self, matrix: &CsrMatrix) -> Result<(), SolverError> {
        if !self.analysed {
            return Err(SolverError::OutOfOrder("factor before analyze"));
        }
        self.copy_values(matrix)?;
        let needs_analysis = if self.q1d {
            !self.q1d_symbolic_ready
        } else {
            self.native_spd.is_some() && !self.allocated
        };
        let phase = if needs_analysis {
            phase::ANALYSIS_FACTOR
        } else {
            phase::FACTOR
        };
        self.allocated = cfg!(feature = "mkl-link");
        self.call(phase, std::ptr::null_mut(), std::ptr::null_mut())?;
        self.q1d_symbolic_ready = self.q1d;
        self.factored = true;
        Ok(())
    }

    fn factor_solve(
        &mut self,
        matrix: &CsrMatrix,
        rhs: &[f64],
        x: &mut [f64],
    ) -> Result<(), SolverError> {
        if self.native_spd.is_some() {
            return self.native_spd_factor_solve(matrix, rhs, x);
        }
        if !self.q1d {
            self.factor(matrix)?;
            return self.solve(rhs, x);
        }
        if !self.analysed {
            return Err(SolverError::OutOfOrder("factor_solve before analyze"));
        }
        if rhs.len() != self.n as usize || x.len() != rhs.len() {
            return Err(SolverError::DimensionMismatch("vector length".into()));
        }
        self.copy_values(matrix)?;
        self.rhs_f64.copy_from_slice(rhs);
        let b = self.rhs_f64.as_mut_ptr().cast();
        let phase = if self.q1d_symbolic_ready {
            phase::FACTOR_SOLVE
        } else {
            phase::ANALYSIS_FACTOR_SOLVE
        };
        self.allocated = cfg!(feature = "mkl-link");
        self.call(phase, b, x.as_mut_ptr().cast())?;
        self.q1d_symbolic_ready = true;
        self.factored = true;
        Ok(())
    }

    fn solve(&mut self, rhs: &[f64], x: &mut [f64]) -> Result<(), SolverError> {
        if !self.factored {
            return Err(SolverError::OutOfOrder("solve before factor"));
        }
        let n = self.n as usize;
        if rhs.len() != n || x.len() != n {
            return Err(SolverError::DimensionMismatch("vector length".into()));
        }
        match self.precision {
            Precision::Double => {
                let mut b = rhs.to_vec();
                self.call(phase::SOLVE, b.as_mut_ptr().cast(), x.as_mut_ptr().cast())
            }
            Precision::Single => {
                let mut b: Vec<f32> = rhs.iter().map(|&v| v as f32).collect();
                let mut xs = vec![0f32; n];
                self.call(phase::SOLVE, b.as_mut_ptr().cast(), xs.as_mut_ptr().cast())?;
                for (d, s) in x.iter_mut().zip(xs) {
                    *d = f64::from(s);
                }
                Ok(())
            }
        }
    }
}

impl Drop for PardisoSolver {
    fn drop(&mut self) {
        self.park();
        self.release();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::banded;

    #[cfg(not(feature = "mkl-link"))]
    #[test]
    fn unlinked_backend_reports_unavailable() {
        let a = banded(5, 1);
        let mut s = PardisoSolver::new(MatrixType::RealNonsym, Precision::Double);
        assert!(matches!(
            s.analyze(&a.pattern),
            Err(SolverError::Unavailable(_))
        ));
    }

    #[cfg(feature = "mkl-link")]
    #[test]
    fn solves_banded_system() {
        let a = banded(40, 3);
        let b = vec![1.0; 40];
        let mut s = PardisoSolver::new(MatrixType::RealNonsym, Precision::Double);
        s.analyze(&a.pattern).unwrap();
        s.factor(&a).unwrap();
        let mut x = vec![0.0; 40];
        s.solve(&b, &mut x).unwrap();
        assert!(crate::test_support::max_residual(&a, &x, &b) < 1e-10);
    }
}
