//! The Mode 2 kernels on a CUDA device: [`CudaBackend`] over the C ABI `fu_gpu_m2_*` of
//! `swe_mode2_engine.cu`.
//!
//! The library (`fast_unsteady_gpu_mode2`) is loaded at run time with the operating system's own
//! loader, so this crate builds and tests without CUDA. It is a library of its own: the Mode 1
//! plugin is not loaded, not linked and not changed.
//!
//! The device runs the same operations in the same order as [`crate::kernels`], and the island
//! solves are host code shared with the CPU engine, so a CUDA run gives the same bits as a CPU
//! run. Device `-1` is the library's host reference (the same C++ kernels in a loop), which needs
//! no card.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::backend::{Backend, BeginOut, CpuBackend, FinishOut};
use crate::config::{Config, State};
use crate::engine::Engine;
use crate::lockstep::{Lockstep, Tally};
use crate::mesh::Mesh;
use crate::problems::Launch;
use crate::quarantine::{Mode2Error, UnqualifiedMode2Token};

/// Names the library file when it is not next to the program.
pub const ENV_LIB_PATH: &str = "FAST_UNSTEADY_GPU_MODE2_LIB";
/// The ABI this crate speaks (`FU_GPU_M2_ABI_VERSION`).
pub const ABI_VERSION: i32 = 1;

#[cfg(windows)]
const LIB_NAME: &str = "fast_unsteady_gpu_mode2.dll";
#[cfg(not(windows))]
const LIB_NAME: &str = "libfast_unsteady_gpu_mode2.so";

/// `fu_gpu_m2_mesh`.
#[repr(C)]
pub(crate) struct RawMesh {
    nc: u64,
    nf: u64,
    face_rows: u64,
    cell_rows: u64,
    cf_len: u64,
    n_imposed: u64,
    n_bfaces: u64,
    has_tilt: i32,
    reserved: i32,
    ca: *const u32,
    cb: *const u32,
    nx: *const f64,
    ny: *const f64,
    width: *const f64,
    inv_dist: *const f64,
    crest: *const f64,
    rax: *const f64,
    ray: *const f64,
    rbx: *const f64,
    rby: *const f64,
    beta_a: *const f64,
    beta_b: *const f64,
    ft_off: *const u32,
    ft_cnt: *const u32,
    ft_z: *const f32,
    ft_a: *const f32,
    ft_r: *const f32,
    ft_n: *const f32,
    ft_k: *const f64,
    cf_ptr: *const u32,
    cf_face: *const u32,
    ct_ptr: *const u32,
    ct_z: *const f32,
    ct_v: *const f32,
    surf: *const f64,
    bed: *const f64,
    imp_index: *const i32,
    sbm: *const f64,
    cf_cos: *const f64,
    zsa: *const f64,
    zsb: *const f64,
    bfaces: *const u32,
}

/// `fu_gpu_m2_config`.
#[repr(C)]
struct RawConfig {
    gravity: f64,
    eps: f64,
    r_hi: f64,
    r_lo: f64,
    froude_cap: f64,
    thrust: i32,
    hll: i32,
    tilt: i32,
    advect: i32,
    semi: i32,
    band_lo: i32,
}

type Handle = *mut c_void;

struct Api {
    abi_version: unsafe extern "C" fn() -> c_int,
    built_with_fmad: unsafe extern "C" fn() -> c_int,
    create:
        unsafe extern "C" fn(*const RawMesh, *const RawConfig, c_int, *mut c_char, usize) -> Handle,
    destroy: unsafe extern "C" fn(Handle),
    last_error: unsafe extern "C" fn(Handle) -> *const c_char,
    write_state: unsafe extern "C" fn(
        Handle,
        *const f64,
        *const f64,
        *const f64,
        *const f64,
        *const f64,
        *const f64,
        *const u8,
    ) -> c_int,
    read_state: unsafe extern "C" fn(
        Handle,
        *mut f64,
        *mut f64,
        *mut f64,
        *mut f64,
        *mut f64,
        *mut f64,
        *mut u8,
    ) -> c_int,
    set_source: unsafe extern "C" fn(Handle, *const f64) -> c_int,
    set_imposed: unsafe extern "C" fn(Handle, *const f64) -> c_int,
    begin: unsafe extern "C" fn(Handle, f64, *mut u64, *mut u64) -> c_int,
    read_flags: unsafe extern "C" fn(Handle, *mut u8) -> c_int,
    gather_faces: unsafe extern "C" fn(Handle, *const u32, u64, *mut f64) -> c_int,
    gather_cells: unsafe extern "C" fn(Handle, *const u32, u64, *mut f64) -> c_int,
    scatter_faces: unsafe extern "C" fn(Handle, *const u32, u64, *const f64) -> c_int,
    finish: unsafe extern "C" fn(Handle, f64, *mut f64, *mut f64, *mut u64) -> c_int,
    probe_rate: unsafe extern "C" fn(Handle, *mut f64) -> c_int,
    memory: unsafe extern "C" fn(Handle, *mut u64, *mut u64, *mut u64) -> c_int,
    device_name: unsafe extern "C" fn(Handle, *mut c_char, usize) -> c_int,
    sync: unsafe extern "C" fn(Handle) -> c_int,
}

/// The loaded Mode 2 library.
pub struct Library {
    handle: *mut c_void,
    path: PathBuf,
    api: Api,
}

// SAFETY: a shared-library handle is process-wide; the functions are plain C entry points.
unsafe impl Send for Library {}
unsafe impl Sync for Library {}

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: the handle came from `platform::open` and no engine outlives the library (each
        // holds an `Arc` of it).
        unsafe { platform::close(self.handle) }
    }
}

pub(crate) fn gpu(message: impl Into<String>) -> Mode2Error {
    Mode2Error::Gpu(message.into())
}

/// A symbol's address as the function pointer type the caller names.
///
/// # Safety
///
/// `ptr` must be the address of a function of the signature `F`, a function pointer type.
pub(crate) unsafe fn as_function<F: Copy>(ptr: *mut c_void) -> F {
    assert_eq!(std::mem::size_of::<F>(), std::mem::size_of::<*mut c_void>());
    // SAFETY: a function pointer and a data pointer have the same size on the platforms the
    // loader supports (checked above), and the caller vouches for the signature.
    unsafe { std::mem::transmute_copy::<*mut c_void, F>(&ptr) }
}

impl Library {
    /// Loads the library named by [`ENV_LIB_PATH`], or the one next to the program, or the one
    /// the system loader finds by name.
    pub fn load() -> Result<Arc<Self>, Mode2Error> {
        if let Some(explicit) = std::env::var_os(ENV_LIB_PATH) {
            return Self::load_from(Path::new(&explicit));
        }
        let beside = std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(|dir| dir.join(LIB_NAME)));
        match beside {
            Some(path) if path.is_file() => Self::load_from(&path),
            _ => Self::load_from(Path::new(LIB_NAME)),
        }
    }

    pub fn load_from(path: &Path) -> Result<Arc<Self>, Mode2Error> {
        // SAFETY: loading a library runs its initialisers; the path is the caller's choice.
        let handle = unsafe { platform::open(path) }.map_err(|e| {
            gpu(format!(
                "cannot load {}: {e}. Build it with crates/fast-unsteady-gpu-dw-cuda/cuda/build_plugin.sh (or \
                 build_plugin.ps1) and set {ENV_LIB_PATH}",
                path.display()
            ))
        })?;
        macro_rules! symbol {
            ($name:literal) => {{
                let name = concat!($name, "\0");
                // SAFETY: the name is NUL-terminated; the symbol has the C signature of the ABI
                // header, which `abi_version` vouches for below.
                match unsafe { platform::symbol(handle, name.as_ptr().cast()) } {
                    Some(ptr) => unsafe { as_function(ptr) },
                    None => {
                        unsafe { platform::close(handle) };
                        return Err(gpu(format!("{} has no symbol {}", path.display(), $name)));
                    }
                }
            }};
        }
        let api = Api {
            abi_version: symbol!("fu_gpu_m2_abi_version"),
            built_with_fmad: symbol!("fu_gpu_m2_built_with_fmad"),
            create: symbol!("fu_gpu_m2_create"),
            destroy: symbol!("fu_gpu_m2_destroy"),
            last_error: symbol!("fu_gpu_m2_last_error"),
            write_state: symbol!("fu_gpu_m2_write_state"),
            read_state: symbol!("fu_gpu_m2_read_state"),
            set_source: symbol!("fu_gpu_m2_set_source"),
            set_imposed: symbol!("fu_gpu_m2_set_imposed"),
            begin: symbol!("fu_gpu_m2_begin"),
            read_flags: symbol!("fu_gpu_m2_read_flags"),
            gather_faces: symbol!("fu_gpu_m2_gather_faces"),
            gather_cells: symbol!("fu_gpu_m2_gather_cells"),
            scatter_faces: symbol!("fu_gpu_m2_scatter_faces"),
            finish: symbol!("fu_gpu_m2_finish"),
            probe_rate: symbol!("fu_gpu_m2_probe_rate"),
            memory: symbol!("fu_gpu_m2_memory"),
            device_name: symbol!("fu_gpu_m2_device_name"),
            sync: symbol!("fu_gpu_m2_sync"),
        };
        let lib = Self {
            handle,
            path: path.to_path_buf(),
            api,
        };
        // SAFETY: a function of no arguments.
        let version = unsafe { (lib.api.abi_version)() };
        if version != ABI_VERSION {
            return Err(gpu(format!(
                "{} speaks ABI {version}, this crate {ABI_VERSION}",
                path.display()
            )));
        }
        Ok(Arc::new(lib))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Whether the device code was compiled with multiply-add contraction allowed. The results
    /// do not depend on it; the bit-match test runs both builds to show so.
    pub fn built_with_fmad(&self) -> bool {
        // SAFETY: a function of no arguments.
        unsafe { (self.api.built_with_fmad)() != 0 }
    }
}

/// What the device holds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeviceMemory {
    /// Bytes of the engine's own arrays.
    pub engine_bytes: u64,
    /// Free and total memory of the device (0 on the host reference).
    pub device_free: u64,
    pub device_total: u64,
}

/// The kernels on a CUDA device (or, for device `-1`, the library's host reference).
pub struct CudaBackend {
    lib: Arc<Library>,
    engine: Handle,
    mesh: Arc<Mesh>,
    on_device: bool,
    step: u64,
    time: f64,
}

/// Refuses a mesh whose arrays do not have the shape the kernels index by. `Mesh::build` makes
/// only such meshes, but the fields are public and the device does not check bounds.
pub(crate) fn check_mesh(m: &Mesh) -> Result<(), Mode2Error> {
    let (nc, nf) = (m.nc, m.nf);
    let rows = m.ft_z.len();
    let crows = m.ct_z.len();
    let faces = [
        m.nx.len(),
        m.ny.len(),
        m.width.len(),
        m.inv_dist.len(),
        m.crest.len(),
        m.rax.len(),
        m.ray.len(),
        m.rbx.len(),
        m.rby.len(),
        m.beta_a.len(),
        m.beta_b.len(),
        m.ca.len(),
        m.cb.len(),
        m.ft_off.len(),
        m.ft_cnt.len(),
    ];
    let mut ok = nc > 0
        && nc < (1 << 31)
        && nf < (1 << 31)
        && faces.iter().all(|&n| n == nf)
        && [m.ft_a.len(), m.ft_r.len(), m.ft_n.len(), m.ft_k.len()]
            .iter()
            .all(|&n| n == rows)
        && m.ct_v.len() == crows
        && rows < (1 << 32)
        && crows < (1 << 32)
        && m.cf_ptr.len() == nc + 1
        && m.ct_ptr.len() == nc + 1
        && m.cf_face.len() == 2 * nf
        && [m.surf.len(), m.bed.len(), m.imp_index.len()]
            .iter()
            .all(|&n| n == nc)
        && m.cf_ptr[0] == 0
        && m.cf_ptr[nc] as usize == 2 * nf
        && m.ct_ptr[0] == 0
        && m.ct_ptr[nc] as usize == crows;
    if ok && m.has_tilt {
        ok =
            m.sbm.len() == nc && m.cf_cos.len() == 2 * nf && m.zsa.len() == nf && m.zsb.len() == nf;
    }
    ok = ok
        && (0..nc).all(|c| m.cf_ptr[c] <= m.cf_ptr[c + 1] && m.ct_ptr[c] < m.ct_ptr[c + 1])
        && (0..nf).all(|f| {
            (m.ca[f] as usize) < nc
                && (m.cb[f] as usize) < nc
                && m.ft_cnt[f] >= 1
                && m.ft_off[f] as usize + m.ft_cnt[f] as usize <= rows
        })
        && m.cf_face.iter().all(|&e| ((e >> 1) as usize) < nf)
        && m.imp_index
            .iter()
            .all(|&i| i < 0 || (i as usize) < m.imposed.len())
        && m.bfaces.iter().all(|&f| (f as usize) < nf);
    if ok {
        Ok(())
    } else {
        Err(Mode2Error::Input(
            "the mesh arrays do not have the shape the Mode 2 kernels need".into(),
        ))
    }
}

/// The mesh as the libraries take it. It points into `m`.
pub(crate) fn raw_mesh(m: &Mesh) -> RawMesh {
    let tilt = |v: &Vec<f64>| {
        if m.has_tilt {
            v.as_ptr()
        } else {
            std::ptr::null()
        }
    };
    RawMesh {
        nc: m.nc as u64,
        nf: m.nf as u64,
        face_rows: m.ft_z.len() as u64,
        cell_rows: m.ct_z.len() as u64,
        cf_len: m.cf_face.len() as u64,
        n_imposed: m.imposed.len() as u64,
        n_bfaces: m.bfaces.len() as u64,
        has_tilt: i32::from(m.has_tilt),
        reserved: 0,
        ca: m.ca.as_ptr(),
        cb: m.cb.as_ptr(),
        nx: m.nx.as_ptr(),
        ny: m.ny.as_ptr(),
        width: m.width.as_ptr(),
        inv_dist: m.inv_dist.as_ptr(),
        crest: m.crest.as_ptr(),
        rax: m.rax.as_ptr(),
        ray: m.ray.as_ptr(),
        rbx: m.rbx.as_ptr(),
        rby: m.rby.as_ptr(),
        beta_a: m.beta_a.as_ptr(),
        beta_b: m.beta_b.as_ptr(),
        ft_off: m.ft_off.as_ptr(),
        ft_cnt: m.ft_cnt.as_ptr(),
        ft_z: m.ft_z.as_ptr(),
        ft_a: m.ft_a.as_ptr(),
        ft_r: m.ft_r.as_ptr(),
        ft_n: m.ft_n.as_ptr(),
        ft_k: m.ft_k.as_ptr(),
        cf_ptr: m.cf_ptr.as_ptr(),
        cf_face: m.cf_face.as_ptr(),
        ct_ptr: m.ct_ptr.as_ptr(),
        ct_z: m.ct_z.as_ptr(),
        ct_v: m.ct_v.as_ptr(),
        surf: m.surf.as_ptr(),
        bed: m.bed.as_ptr(),
        imp_index: m.imp_index.as_ptr(),
        sbm: tilt(&m.sbm),
        cf_cos: tilt(&m.cf_cos),
        zsa: tilt(&m.zsa),
        zsb: tilt(&m.zsb),
        bfaces: m.bfaces.as_ptr(),
    }
}

impl CudaBackend {
    /// Puts the mesh and the initial state on `device` (`-1`: the host reference).
    pub fn new(
        lib: Arc<Library>,
        mesh: Arc<Mesh>,
        cfg: &Config,
        st: &State,
        device: i32,
    ) -> Result<Self, Mode2Error> {
        cfg.check()?;
        check_mesh(&mesh)?;
        let m = &*mesh;
        let raw = raw_mesh(m);
        let config = RawConfig {
            gravity: cfg.gravity,
            eps: cfg.eps,
            r_hi: cfg.r_hi,
            r_lo: cfg.r_lo,
            froude_cap: cfg.froude_cap,
            thrust: i32::from(cfg.thrust),
            hll: i32::from(cfg.hll),
            tilt: i32::from(cfg.tilt),
            advect: i32::from(cfg.advect),
            semi: i32::from(cfg.semi),
            band_lo: i32::from(cfg.band_lo),
        };
        let mut err = [0 as c_char; 512];
        // SAFETY: `raw` points at arrays of the lengths it names (checked above), alive for the
        // call; the engine copies them.
        let engine =
            unsafe { (lib.api.create)(&raw, &config, device, err.as_mut_ptr(), err.len()) };
        if engine.is_null() {
            // SAFETY: `create` NUL-terminates what it writes, and the buffer started as zeros.
            let why = unsafe { CStr::from_ptr(err.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            return Err(gpu(why));
        }
        let mut be = Self {
            lib,
            engine,
            mesh,
            on_device: device >= 0,
            step: 0,
            time: 0.0,
        };
        be.write_state(st)?;
        let imposed: Vec<[f64; 3]> = be
            .mesh
            .imposed
            .iter()
            .map(|&c| {
                [
                    st.eta[c as usize],
                    st.vol[c as usize],
                    st.s_area[c as usize],
                ]
            })
            .collect();
        be.set_imposed(&imposed)?;
        Ok(be)
    }

    fn done(&self, code: c_int) -> Result<(), Mode2Error> {
        if code == 0 {
            return Ok(());
        }
        // SAFETY: the engine is alive; the message is a NUL-terminated string it owns.
        let why = unsafe { CStr::from_ptr((self.lib.api.last_error)(self.engine)) }
            .to_string_lossy()
            .into_owned();
        Err(gpu(format!("{why} (code {code})")))
    }

    pub fn memory(&self) -> Result<DeviceMemory, Mode2Error> {
        let mut mem = DeviceMemory::default();
        // SAFETY: three places for three numbers.
        let code = unsafe {
            (self.lib.api.memory)(
                self.engine,
                &mut mem.engine_bytes,
                &mut mem.device_free,
                &mut mem.device_total,
            )
        };
        self.done(code)?;
        Ok(mem)
    }

    pub fn device_name(&self) -> Result<String, Mode2Error> {
        let mut name = [0 as c_char; 256];
        // SAFETY: the buffer and its length.
        let code =
            unsafe { (self.lib.api.device_name)(self.engine, name.as_mut_ptr(), name.len()) };
        self.done(code)?;
        // SAFETY: NUL-terminated by the library.
        Ok(unsafe { CStr::from_ptr(name.as_ptr()) }
            .to_string_lossy()
            .into_owned())
    }

    pub fn library(&self) -> &Arc<Library> {
        &self.lib
    }
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        // SAFETY: the engine came from `create` and is destroyed once.
        unsafe { (self.lib.api.destroy)(self.engine) }
    }
}

fn fits(mesh: &Mesh, st: &State) -> Result<(), Mode2Error> {
    let cells = [
        st.vol.len(),
        st.eta.len(),
        st.eta_prev.len(),
        st.s_area.len(),
        st.flags.len(),
    ];
    if cells.iter().any(|&n| n != mesh.nc) || st.u.len() != mesh.nf || st.qlag.len() != mesh.nf {
        return Err(Mode2Error::Input("the state does not fit the mesh".into()));
    }
    Ok(())
}

impl Backend for CudaBackend {
    fn name(&self) -> &'static str {
        if self.on_device {
            "cuda"
        } else {
            "cuda-host-reference"
        }
    }

    fn begin(&mut self, dt: f64) -> Result<BeginOut, Mode2Error> {
        let mut out = BeginOut::default();
        // SAFETY: two places for two counts.
        let code = unsafe { (self.lib.api.begin)(self.engine, dt, &mut out.flagged, &mut out.wet) };
        self.done(code)?;
        Ok(out)
    }

    fn read_flags(&mut self, out: &mut [u8]) -> Result<(), Mode2Error> {
        if out.len() != self.mesh.nc {
            return Err(Mode2Error::Input("flags do not fit the cells".into()));
        }
        // SAFETY: `out` holds one byte per cell.
        let code = unsafe { (self.lib.api.read_flags)(self.engine, out.as_mut_ptr()) };
        self.done(code)
    }

    fn gather_faces(&mut self, idx: &[u32], out: &mut [[f64; 4]]) -> Result<(), Mode2Error> {
        if idx.len() != out.len() {
            return Err(Mode2Error::Input(
                "a gather needs one place per index".into(),
            ));
        }
        // SAFETY: `out` holds four doubles per index; the library checks the indexes.
        let code = unsafe {
            (self.lib.api.gather_faces)(
                self.engine,
                idx.as_ptr(),
                idx.len() as u64,
                out.as_mut_ptr().cast(),
            )
        };
        self.done(code)
    }

    fn gather_cells(&mut self, idx: &[u32], out: &mut [[f64; 4]]) -> Result<(), Mode2Error> {
        if idx.len() != out.len() {
            return Err(Mode2Error::Input(
                "a gather needs one place per index".into(),
            ));
        }
        // SAFETY: as `gather_faces`.
        let code = unsafe {
            (self.lib.api.gather_cells)(
                self.engine,
                idx.as_ptr(),
                idx.len() as u64,
                out.as_mut_ptr().cast(),
            )
        };
        self.done(code)
    }

    fn scatter_faces(&mut self, idx: &[u32], val: &[[f64; 2]]) -> Result<(), Mode2Error> {
        if idx.len() != val.len() {
            return Err(Mode2Error::Input(
                "a write-back needs one value pair per index".into(),
            ));
        }
        // SAFETY: `val` holds two doubles per index; the library checks the indexes.
        let code = unsafe {
            (self.lib.api.scatter_faces)(
                self.engine,
                idx.as_ptr(),
                idx.len() as u64,
                val.as_ptr().cast(),
            )
        };
        self.done(code)
    }

    fn finish(&mut self, dt: f64) -> Result<FinishOut, Mode2Error> {
        let mut out = FinishOut::default();
        // SAFETY: three places for three results.
        let code = unsafe {
            (self.lib.api.finish)(
                self.engine,
                dt,
                &mut out.rate_max,
                &mut out.boundary_in,
                &mut out.limited,
            )
        };
        self.done(code)?;
        Ok(out)
    }

    fn probe_rate(&mut self) -> Result<f64, Mode2Error> {
        let mut rate = 0.0;
        // SAFETY: one place for one number.
        let code = unsafe { (self.lib.api.probe_rate)(self.engine, &mut rate) };
        self.done(code)?;
        Ok(rate)
    }

    fn set_source(&mut self, src: &[f64]) -> Result<(), Mode2Error> {
        if src.len() != self.mesh.nc || src.iter().any(|s| !(*s >= 0.0 && s.is_finite())) {
            return Err(Mode2Error::Input(
                "a source must be one finite rate per cell, not negative".into(),
            ));
        }
        // SAFETY: one double per cell.
        let code = unsafe { (self.lib.api.set_source)(self.engine, src.as_ptr()) };
        self.done(code)
    }

    fn set_imposed(&mut self, vals: &[[f64; 3]]) -> Result<(), Mode2Error> {
        if vals.len() != self.mesh.imposed.len() {
            return Err(Mode2Error::Input(
                "imposed values do not fit the imposed cells".into(),
            ));
        }
        // SAFETY: three doubles per imposed cell.
        let code = unsafe { (self.lib.api.set_imposed)(self.engine, vals.as_ptr().cast()) };
        self.done(code)
    }

    fn read_state(&mut self, st: &mut State) -> Result<(), Mode2Error> {
        let (nc, nf) = (self.mesh.nc, self.mesh.nf);
        for v in [&mut st.vol, &mut st.eta, &mut st.eta_prev, &mut st.s_area] {
            v.resize(nc, 0.0);
        }
        st.u.resize(nf, 0.0);
        st.qlag.resize(nf, 0.0);
        st.flags.resize(nc, 0);
        // SAFETY: every array has the length the engine writes.
        let code = unsafe {
            (self.lib.api.read_state)(
                self.engine,
                st.vol.as_mut_ptr(),
                st.eta.as_mut_ptr(),
                st.eta_prev.as_mut_ptr(),
                st.s_area.as_mut_ptr(),
                st.u.as_mut_ptr(),
                st.qlag.as_mut_ptr(),
                st.flags.as_mut_ptr(),
            )
        };
        self.done(code)?;
        st.step = self.step;
        st.time = self.time;
        Ok(())
    }

    fn write_state(&mut self, st: &State) -> Result<(), Mode2Error> {
        fits(&self.mesh, st)?;
        // SAFETY: every array has the length the engine reads.
        let code = unsafe {
            (self.lib.api.write_state)(
                self.engine,
                st.vol.as_ptr(),
                st.eta.as_ptr(),
                st.eta_prev.as_ptr(),
                st.s_area.as_ptr(),
                st.u.as_ptr(),
                st.qlag.as_ptr(),
                st.flags.as_ptr(),
            )
        };
        self.done(code)?;
        self.step = st.step;
        self.time = st.time;
        Ok(())
    }

    fn sync(&mut self) -> Result<(), Mode2Error> {
        // SAFETY: the engine is alive.
        let code = unsafe { (self.lib.api.sync)(self.engine) };
        self.done(code)
    }

    fn device_memory(&mut self) -> Result<[u64; 3], Mode2Error> {
        let mem = self.memory()?;
        Ok([mem.engine_bytes, mem.device_free, mem.device_total])
    }
}

/// Runs a problem on a CUDA device (`device >= 0`) or on the library's host reference (`-1`).
pub struct OnCuda {
    pub lib: Arc<Library>,
    pub device: i32,
}

impl Launch for OnCuda {
    type B = CudaBackend;
    fn launch(
        &self,
        token: &UnqualifiedMode2Token,
        mesh: Arc<Mesh>,
        cfg: Config,
        st: State,
    ) -> Result<Engine<Self::B>, Mode2Error> {
        let be = CudaBackend::new(self.lib.clone(), mesh.clone(), &cfg, &st, self.device)?;
        Engine::with_backend(token, mesh, cfg, be)
    }
}

/// Runs a problem on the CPU engine and on the library at once, in lockstep: every half step of
/// both is compared (see [`crate::lockstep`]). The CPU engine leads.
pub struct OnBoth {
    pub lib: Arc<Library>,
    pub device: i32,
    pub tally: Arc<Tally>,
}

impl Launch for OnBoth {
    type B = Lockstep<CpuBackend, CudaBackend>;
    fn launch(
        &self,
        token: &UnqualifiedMode2Token,
        mesh: Arc<Mesh>,
        cfg: Config,
        st: State,
    ) -> Result<Engine<Self::B>, Mode2Error> {
        let cpu = CpuBackend::new(mesh.clone(), cfg.clone(), st.clone())?;
        let dev = CudaBackend::new(self.lib.clone(), mesh.clone(), &cfg, &st, self.device)?;
        let pair = Lockstep::new(cpu, dev, mesh.nc, mesh.nf, self.tally.clone())?;
        Engine::with_backend(token, mesh, cfg, pair)
    }
}

/// The arrays of two states that differ in any bit, with how many elements differ and the first.
pub fn bit_differences(a: &State, b: &State) -> Vec<(&'static str, usize, usize)> {
    fn count(
        name: &'static str,
        x: &[f64],
        y: &[f64],
        out: &mut Vec<(&'static str, usize, usize)>,
    ) {
        if x.len() != y.len() {
            out.push((name, usize::MAX, 0));
            return;
        }
        let differ: Vec<usize> = (0..x.len())
            .filter(|&i| x[i].to_bits() != y[i].to_bits())
            .collect();
        if let Some(&first) = differ.first() {
            out.push((name, differ.len(), first));
        }
    }
    let mut out = Vec::new();
    count("vol", &a.vol, &b.vol, &mut out);
    count("eta", &a.eta, &b.eta, &mut out);
    count("eta_prev", &a.eta_prev, &b.eta_prev, &mut out);
    count("s_area", &a.s_area, &b.s_area, &mut out);
    count("u", &a.u, &b.u, &mut out);
    count("qlag", &a.qlag, &b.qlag, &mut out);
    let flags = (0..a.flags.len().min(b.flags.len()))
        .filter(|&i| a.flags[i] != b.flags[i])
        .collect::<Vec<_>>();
    if a.flags.len() != b.flags.len() {
        out.push(("flags", usize::MAX, 0));
    } else if let Some(&first) = flags.first() {
        out.push(("flags", flags.len(), first));
    }
    out
}

#[cfg(windows)]
pub(crate) mod platform {
    use std::ffi::{c_char, c_void};
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryW(name: *const u16) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
        fn FreeLibrary(module: *mut c_void) -> i32;
        fn GetLastError() -> u32;
    }

    pub unsafe fn open(path: &Path) -> Result<*mut c_void, String> {
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
        // SAFETY: `wide` is a NUL-terminated UTF-16 path.
        let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
        if handle.is_null() {
            // SAFETY: reads the calling thread's last error code.
            Err(format!("Windows LoadLibraryW error code {}", unsafe {
                GetLastError()
            }))
        } else {
            Ok(handle)
        }
    }

    pub unsafe fn symbol(handle: *mut c_void, name: *const c_char) -> Option<*mut c_void> {
        // SAFETY: `handle` is a loaded module and `name` is NUL-terminated.
        let ptr = unsafe { GetProcAddress(handle, name) };
        (!ptr.is_null()).then_some(ptr)
    }

    pub unsafe fn close(handle: *mut c_void) {
        // SAFETY: `handle` came from `LoadLibraryW`.
        unsafe {
            FreeLibrary(handle);
        }
    }
}

#[cfg(unix)]
pub(crate) mod platform {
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
        let name = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| "the library path holds a NUL byte".to_string())?;
        // SAFETY: `name` is a NUL-terminated path.
        let handle = unsafe { dlopen(name.as_ptr(), RTLD_NOW) };
        if !handle.is_null() {
            return Ok(handle);
        }
        // SAFETY: `dlerror` gives NULL or a NUL-terminated message.
        let err = unsafe { dlerror() };
        if err.is_null() {
            Err("unknown dlopen failure".to_string())
        } else {
            // SAFETY: not NULL, NUL-terminated.
            Err(unsafe { CStr::from_ptr(err) }
                .to_string_lossy()
                .into_owned())
        }
    }

    pub unsafe fn symbol(handle: *mut c_void, name: *const c_char) -> Option<*mut c_void> {
        // SAFETY: `handle` is a `dlopen` handle and `name` is NUL-terminated.
        let ptr = unsafe { dlsym(handle, name) };
        (!ptr.is_null()).then_some(ptr)
    }

    pub unsafe fn close(handle: *mut c_void) {
        // SAFETY: `handle` came from `dlopen`.
        unsafe {
            dlclose(handle);
        }
    }
}
