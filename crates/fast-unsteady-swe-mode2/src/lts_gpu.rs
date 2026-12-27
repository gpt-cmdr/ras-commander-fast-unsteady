//! The LTS kernels on a CUDA device: [`LtsCuda`] over the C ABI `fu_gpu_m2_lts_*` of
//! `swe_mode2_lts.cu`, one or more storms to an engine.
//!
//! As with [`crate::gpu`], the library (`fast_unsteady_gpu_mode2_lts`) is loaded at run time, and
//! device `-1` is its host reference, which needs no card. Both give the bits of
//! [`crate::lts_cpu`], and a storm gives the same bits alone and in a batch.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::config::State;
use crate::drd::Clusters;
use crate::gpu::{RawMesh, as_function, check_mesh, gpu, platform, raw_mesh};
use crate::lts::{
    Census, Eddy, Exact, LEVELS_MAX, Look, LtsBackend, LtsConfig, LtsDriver, NO_LIMIT, Plan,
    Stepping, Tallies, boundary_slots,
};
use crate::lts_real::LtsLaunch;
use crate::mesh::{FaceTable, Mesh};
use crate::quarantine::{Mode2Error, UnqualifiedMode2Token};
use crate::structures::{DriveEnds, Opening, Specials};

/// Names the library file when it is not next to the program.
pub const ENV_LIB_PATH: &str = "FAST_UNSTEADY_GPU_MODE2_LTS_LIB";
/// The ABI this crate speaks (`FU_GPU_M2_LTS_ABI_VERSION`).
pub const ABI_VERSION: i32 = 3;

#[cfg(windows)]
const LIB_NAME: &str = "fast_unsteady_gpu_mode2_lts.dll";
#[cfg(not(windows))]
const LIB_NAME: &str = "libfast_unsteady_gpu_mode2_lts.so";

/// `fu_gpu_m2_lts_config`.
#[repr(C)]
struct RawConfig {
    gravity: f64,
    film: f64,
    front: f64,
    guard_ratio: f64,
    guard_jump: f64,
    longitudinal: f64,
    transverse: f64,
    smagorinsky: f64,
    advect: i32,
    stepping: i32,
    l_max: i32,
    halo: i32,
    rings: i32,
    skip_idle: i32,
    steps: i32,
    storms: i32,
}

/// `fu_gpu_m2_specials`.
#[repr(C)]
struct RawSpecials {
    n: u64,
    links: u64,
    series: u64,
    pieces: u64,
    gates: u64,
    kind: *const u32,
    root: *const f64,
    link: *const i32,
    x0: *const f64,
    x1: *const f64,
    point: *const u32,
    piece_ptr: *const u32,
    piece: *const f64,
    gate_ptr: *const u32,
    gate: *const f64,
    gate_series: *const u32,
    link_values: *const f64,
}

/// `fu_gpu_m2_lts_plan`.
#[repr(C)]
struct RawPlan {
    t_us: u64,
    us: u64,
    f_cfl: f64,
    dtl: [f64; LEVELS_MAX],
    active: i32,
    reserved: i32,
}

/// `fu_gpu_m2_lts_look`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RawLook {
    least: f64,
    ratio: u64,
    jump: u64,
    bad: u64,
    thin: u64,
}

type Handle = *mut c_void;
type Mask = *const u8;

struct Api {
    abi_version: unsafe extern "C" fn() -> c_int,
    create: unsafe extern "C" fn(
        *const RawMesh,
        *const RawConfig,
        *const i32,
        u64,
        c_int,
        *mut c_char,
        usize,
    ) -> Handle,
    destroy: unsafe extern "C" fn(Handle),
    last_error: unsafe extern "C" fn(Handle) -> *const c_char,
    on_device: unsafe extern "C" fn(Handle) -> c_int,
    write_state: unsafe extern "C" fn(
        Handle,
        u32,
        *const f64,
        *const f64,
        *const f64,
        *const f64,
        *const f64,
    ) -> c_int,
    read_state: unsafe extern "C" fn(
        Handle,
        u32,
        *mut f64,
        *mut f64,
        *mut f64,
        *mut f64,
        *mut f64,
    ) -> c_int,
    set_window: unsafe extern "C" fn(Handle, u32, u64, *const f64, *const f64, *const f64) -> c_int,
    set_specials: unsafe extern "C" fn(Handle, *const RawSpecials) -> c_int,
    set_drive:
        unsafe extern "C" fn(Handle, u32, *const f64, *const f64, *const f64, *const f64) -> c_int,
    set_breach: unsafe extern "C" fn(Handle, *const f64) -> c_int,
    set_face: unsafe extern "C" fn(
        Handle,
        u32,
        u32,
        f64,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f64,
    ) -> c_int,
    look_at: unsafe extern "C" fn(Handle, Mask, *const RawPlan, *mut RawLook) -> c_int,
    keep: unsafe extern "C" fn(Handle, Mask) -> c_int,
    tighten: unsafe extern "C" fn(Handle, Mask, *mut f64) -> c_int,
    save: unsafe extern "C" fn(Handle, Mask) -> c_int,
    restore: unsafe extern "C" fn(Handle, Mask) -> c_int,
    assign: unsafe extern "C" fn(Handle, *const RawPlan, *mut u64, *mut u64) -> c_int,
    run: unsafe extern "C" fn(Handle) -> c_int,
    read_limits: unsafe extern "C" fn(Handle, u32, *mut f64) -> c_int,
    peek: unsafe extern "C" fn(Handle, u32, c_int, *const u32, u64, *mut f64) -> c_int,
    set_clusters: unsafe extern "C" fn(
        Handle,
        u32,
        *const u32,
        *const u32,
        *const f64,
        *const f64,
        *const u32,
        *const u32,
        *const u32,
    ) -> c_int,
    read_levels: unsafe extern "C" fn(Handle, u32, *mut u8, *mut u8) -> c_int,
    tallies: unsafe extern "C" fn(Handle, u32, *mut f64, *mut u64, *mut u64) -> c_int,
    sync: unsafe extern "C" fn(Handle) -> c_int,
    memory: unsafe extern "C" fn(Handle, *mut u64, *mut u64, *mut u64) -> c_int,
    device_name: unsafe extern "C" fn(Handle, *mut c_char, usize) -> c_int,
    profile: unsafe extern "C" fn(Handle, c_int) -> c_int,
    profile_read: unsafe extern "C" fn(
        Handle,
        u32,
        *mut c_char,
        usize,
        *mut f64,
        *mut u64,
        *mut u64,
    ) -> c_int,
}

/// The loaded LTS library.
pub struct LtsLibrary {
    handle: *mut c_void,
    path: PathBuf,
    api: Api,
}

// SAFETY: a shared-library handle is process-wide; the functions are plain C entry points.
unsafe impl Send for LtsLibrary {}
unsafe impl Sync for LtsLibrary {}

impl Drop for LtsLibrary {
    fn drop(&mut self) {
        // SAFETY: the handle came from `platform::open`, and every engine holds an `Arc` of this.
        unsafe { platform::close(self.handle) }
    }
}

impl LtsLibrary {
    /// Loads the library named by [`ENV_LIB_PATH`], or the one next to the program, or the one the
    /// system loader finds by name.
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
                let name = concat!("fu_gpu_m2_lts_", $name, "\0");
                // SAFETY: the name is NUL-terminated; the symbol has the C signature of the ABI
                // header, which `abi_version` vouches for below.
                match unsafe { platform::symbol(handle, name.as_ptr().cast()) } {
                    Some(ptr) => unsafe { as_function(ptr) },
                    None => {
                        unsafe { platform::close(handle) };
                        return Err(gpu(format!(
                            "{} has no symbol fu_gpu_m2_lts_{}",
                            path.display(),
                            $name
                        )));
                    }
                }
            }};
        }
        let api = Api {
            abi_version: symbol!("abi_version"),
            create: symbol!("create"),
            destroy: symbol!("destroy"),
            last_error: symbol!("last_error"),
            on_device: symbol!("on_device"),
            write_state: symbol!("write_state"),
            read_state: symbol!("read_state"),
            set_window: symbol!("set_window"),
            set_specials: symbol!("set_specials"),
            set_drive: symbol!("set_drive"),
            set_breach: symbol!("set_breach"),
            set_face: symbol!("set_face"),
            look_at: symbol!("look_at"),
            keep: symbol!("keep"),
            tighten: symbol!("tighten"),
            save: symbol!("save"),
            restore: symbol!("restore"),
            assign: symbol!("assign"),
            run: symbol!("run"),
            read_limits: symbol!("read_limits"),
            peek: symbol!("peek"),
            set_clusters: symbol!("set_clusters"),
            read_levels: symbol!("read_levels"),
            tallies: symbol!("tallies"),
            sync: symbol!("sync"),
            memory: symbol!("memory"),
            device_name: symbol!("device_name"),
            profile: symbol!("profile"),
            profile_read: symbol!("profile_read"),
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
}

/// Time the device spent in one kernel.
#[derive(Debug, Clone, PartialEq)]
pub struct KernelTime {
    pub name: String,
    pub seconds: f64,
    pub launches: u64,
    /// Cells or faces the launches covered.
    pub items: u64,
}

/// The LTS kernels on a CUDA device (or, for device `-1`, the library's host reference).
pub struct LtsCuda {
    lib: Arc<LtsLibrary>,
    engine: Handle,
    storms: usize,
    nc: usize,
    nf: usize,
    imposed: usize,
    slots: usize,
    /// Faces a law drives, gate schedules and structures.
    driven: [usize; 3],
    on_device: bool,
}

// SAFETY: an engine is used from one thread at a time (`&mut self`); it may move between threads.
unsafe impl Send for LtsCuda {}

impl Drop for LtsCuda {
    fn drop(&mut self) {
        // SAFETY: the engine came from `create` and is destroyed once.
        unsafe { (self.lib.api.destroy)(self.engine) }
    }
}

impl LtsCuda {
    /// Puts the mesh and one state per storm on `device` (`-1`: the host reference).
    pub fn new(
        lib: Arc<LtsLibrary>,
        mesh: &Mesh,
        cfg: &LtsConfig,
        states: &[State],
        device: i32,
    ) -> Result<Self, Mode2Error> {
        cfg.check()?;
        check_mesh(mesh)?;
        let raw = raw_mesh(mesh);
        let (bslot, slots) = boundary_slots(mesh);
        let eddy = cfg.eddy.unwrap_or(Eddy {
            longitudinal: 0.0,
            transverse: 0.0,
            smagorinsky: 0.0,
        });
        let config = RawConfig {
            gravity: cfg.gravity,
            film: cfg.film,
            front: cfg.front,
            guard_ratio: cfg.guard_ratio,
            guard_jump: cfg.guard_jump,
            longitudinal: eddy.longitudinal,
            transverse: eddy.transverse,
            smagorinsky: eddy.smagorinsky,
            advect: i32::from(cfg.advect),
            stepping: match cfg.stepping {
                Stepping::Global => 0,
                Stepping::GlobalWet => 1,
                Stepping::Local => 2,
            },
            l_max: cfg.l_max as i32,
            halo: i32::from(cfg.halo),
            rings: i32::from(cfg.rings),
            skip_idle: i32::from(cfg.skip_idle && cfg.reuse == 1),
            steps: cfg.substeps() as i32,
            storms: states.len() as i32,
        };
        let mut err = [0 as c_char; 512];
        // SAFETY: `check_mesh` vouches for the array lengths, the engine copies what it is given,
        // and `err` has the length passed.
        let engine = unsafe {
            (lib.api.create)(
                &raw,
                &config,
                bslot.as_ptr(),
                slots as u64,
                device,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if engine.is_null() {
            // SAFETY: `create` writes a NUL-terminated message.
            let why = unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy();
            return Err(gpu(why.into_owned()));
        }
        // SAFETY: a live engine.
        let on_device = unsafe { (lib.api.on_device)(engine) } != 0;
        let me = Self {
            lib,
            engine,
            storms: states.len(),
            nc: mesh.nc,
            nf: mesh.nf,
            imposed: mesh.imposed.len(),
            slots,
            driven: [
                mesh.specials.kind.len(),
                mesh.specials.series,
                mesh.specials.links.len(),
            ],
            on_device,
        };
        if !mesh.specials.kind.is_empty() {
            me.set_specials(&mesh.specials)?;
        }
        for (k, st) in states.iter().enumerate() {
            if [st.vol.len(), st.eta.len(), st.s_area.len()] != [me.nc; 3]
                || [st.u.len(), st.qlag.len()] != [me.nf; 2]
            {
                return Err(Mode2Error::Input("a state does not fit the mesh".into()));
            }
            // SAFETY: the lengths were checked just above.
            me.done(unsafe {
                (me.lib.api.write_state)(
                    me.engine,
                    k as u32,
                    st.vol.as_ptr(),
                    st.eta.as_ptr(),
                    st.s_area.as_ptr(),
                    st.u.as_ptr(),
                    st.qlag.as_ptr(),
                )
            })?;
        }
        Ok(me)
    }

    fn set_specials(&self, s: &Specials) -> Result<(), Mode2Error> {
        let n = s.kind.len();
        if [
            s.root.len(),
            s.link.len(),
            s.x0.len(),
            s.x1.len(),
            s.points.len(),
        ] != [n; 5]
            || [s.piece_ptr.len(), s.gate_ptr.len()] != [n + 1; 2]
            || s.gate_series.len() != s.gates.len()
        {
            return Err(Mode2Error::Input("the driven faces do not fit".into()));
        }
        let raw = RawSpecials {
            n: n as u64,
            links: s.links.len() as u64,
            series: s.series as u64,
            pieces: s.pieces.len() as u64,
            gates: s.gates.len() as u64,
            kind: s.kind.as_ptr(),
            root: s.root.as_ptr(),
            link: s.link.as_ptr(),
            x0: s.x0.as_ptr(),
            x1: s.x1.as_ptr(),
            point: s.points.as_ptr().cast(),
            piece_ptr: s.piece_ptr.as_ptr(),
            piece: s.pieces.as_ptr().cast(),
            gate_ptr: s.gate_ptr.as_ptr(),
            gate: s.gates.as_ptr().cast(),
            gate_series: s.gate_series.as_ptr(),
            link_values: s.links.as_ptr().cast(),
        };
        // SAFETY: the lengths were checked just above; the engine checks the indexes and copies.
        self.done(unsafe { (self.lib.api.set_specials)(self.engine, &raw) })
    }

    fn done(&self, code: c_int) -> Result<(), Mode2Error> {
        if code == 0 {
            return Ok(());
        }
        // SAFETY: a live engine; the message is NUL-terminated and lives until the next call.
        let why = unsafe { CStr::from_ptr((self.lib.api.last_error)(self.engine)) };
        Err(gpu(why.to_string_lossy().into_owned()))
    }

    fn mask(&self, mask: &[bool]) -> Vec<u8> {
        assert_eq!(mask.len(), self.storms);
        mask.iter().map(|&m| u8::from(m)).collect()
    }

    fn plans(&self, plans: &[Plan]) -> Vec<RawPlan> {
        assert_eq!(plans.len(), self.storms);
        plans
            .iter()
            .map(|p| RawPlan {
                t_us: p.t_us,
                us: p.us,
                f_cfl: p.f_cfl,
                dtl: p.dtl,
                active: i32::from(p.active),
                reserved: 0,
            })
            .collect()
    }

    pub fn device_name(&mut self) -> Result<String, Mode2Error> {
        let mut name = [0 as c_char; 256];
        // SAFETY: the length passed is the buffer's.
        self.done(unsafe {
            (self.lib.api.device_name)(self.engine, name.as_mut_ptr(), name.len())
        })?;
        // SAFETY: the engine writes a NUL-terminated name.
        Ok(unsafe { CStr::from_ptr(name.as_ptr()) }
            .to_string_lossy()
            .into_owned())
    }

    /// Bytes of the engine's arrays, and free and total bytes of the device.
    pub fn memory(&mut self) -> Result<[u64; 3], Mode2Error> {
        let mut m = [0u64; 3];
        let p = m.as_mut_ptr();
        // SAFETY: three places of one array.
        self.done(unsafe { (self.lib.api.memory)(self.engine, p, p.add(1), p.add(2)) })?;
        Ok(m)
    }

    pub fn kernel_times(&mut self) -> Result<Vec<KernelTime>, Mode2Error> {
        let mut all = Vec::new();
        for k in 0.. {
            let mut name = [0 as c_char; 128];
            let (mut seconds, mut launches, mut items) = (0.0, 0, 0);
            // SAFETY: the places are locals of the right types.
            let code = unsafe {
                (self.lib.api.profile_read)(
                    self.engine,
                    k,
                    name.as_mut_ptr(),
                    name.len(),
                    &mut seconds,
                    &mut launches,
                    &mut items,
                )
            };
            if code == 1 {
                break;
            }
            self.done(code)?;
            all.push(KernelTime {
                // SAFETY: the engine writes a NUL-terminated name.
                name: unsafe { CStr::from_ptr(name.as_ptr()) }
                    .to_string_lossy()
                    .into_owned(),
                seconds,
                launches,
                items,
            });
        }
        Ok(all)
    }
}

impl LtsBackend for LtsCuda {
    fn name(&self) -> &'static str {
        if self.on_device {
            "cuda-lts"
        } else {
            "cuda-lts-host-reference"
        }
    }

    fn storms(&self) -> usize {
        self.storms
    }

    fn set_window(
        &mut self,
        storm: usize,
        span_us: u64,
        e0: &[f64],
        e1: &[f64],
        src: &[f64],
    ) -> Result<(), Mode2Error> {
        if e0.len() != self.imposed || e1.len() != self.imposed || src.len() != self.nc {
            return Err(Mode2Error::Input(
                "the forcing does not fit the mesh".into(),
            ));
        }
        // SAFETY: the lengths were checked just above.
        self.done(unsafe {
            (self.lib.api.set_window)(
                self.engine,
                storm as u32,
                span_us,
                e0.as_ptr(),
                e1.as_ptr(),
                src.as_ptr(),
            )
        })
    }

    fn set_drive(&mut self, storm: usize, ends: &DriveEnds) -> Result<(), Mode2Error> {
        let [faces, series, _] = self.driven;
        if [ends.q0.len(), ends.q1.len()] != [faces; 2]
            || [ends.open0.len(), ends.open1.len()] != [series; 2]
        {
            return Err(Mode2Error::Input("the drive does not fit the mesh".into()));
        }
        if faces == 0 {
            return Ok(());
        }
        // SAFETY: the lengths were checked just above.
        self.done(unsafe {
            (self.lib.api.set_drive)(
                self.engine,
                storm as u32,
                ends.q0.as_ptr(),
                ends.q1.as_ptr(),
                ends.open0.as_ptr(),
                ends.open1.as_ptr(),
            )
        })
    }

    fn set_breach(&mut self, openings: &[Opening]) -> Result<(), Mode2Error> {
        assert_eq!(openings.len(), self.driven[2]);
        // SAFETY: one opening per structure.
        self.done(unsafe { (self.lib.api.set_breach)(self.engine, openings.as_ptr().cast()) })
    }

    fn set_faces(&mut self, faces: &[(u32, FaceTable)]) -> Result<(), Mode2Error> {
        for (f, t) in faces {
            // SAFETY: a table has as many rows in every column; the engine checks that they end
            // inside its arrays.
            self.done(unsafe {
                (self.lib.api.set_face)(
                    self.engine,
                    *f,
                    t.rows() as u32,
                    t.crest,
                    t.z.as_ptr(),
                    t.a.as_ptr(),
                    t.r.as_ptr(),
                    t.n.as_ptr(),
                    t.k.as_ptr(),
                )
            })?;
        }
        Ok(())
    }

    fn look(
        &mut self,
        mask: &[bool],
        judge: Option<&[Plan]>,
        out: &mut [Look],
    ) -> Result<(), Mode2Error> {
        let bytes = self.mask(mask);
        let plans = judge.map(|p| self.plans(p));
        let mut raw = vec![RawLook::default(); self.storms];
        // SAFETY: one mask byte, plan and answer per storm.
        self.done(unsafe {
            (self.lib.api.look_at)(
                self.engine,
                bytes.as_ptr(),
                plans.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()),
                raw.as_mut_ptr(),
            )
        })?;
        for ((o, r), _) in out.iter_mut().zip(&raw).zip(mask).filter(|(_, m)| **m) {
            *o = Look {
                least: r.least,
                ratio: r.ratio,
                jump: r.jump,
                bad: r.bad,
                thin: r.thin,
            };
        }
        Ok(())
    }

    fn keep(&mut self, mask: &[bool]) -> Result<(), Mode2Error> {
        let bytes = self.mask(mask);
        // SAFETY: one mask byte per storm.
        self.done(unsafe { (self.lib.api.keep)(self.engine, bytes.as_ptr()) })
    }

    fn tighten(&mut self, mask: &[bool], least: &mut [f64]) -> Result<(), Mode2Error> {
        let bytes = self.mask(mask);
        assert_eq!(least.len(), self.storms);
        // SAFETY: one mask byte and one answer per storm.
        self.done(unsafe {
            (self.lib.api.tighten)(self.engine, bytes.as_ptr(), least.as_mut_ptr())
        })
    }

    fn save(&mut self, mask: &[bool]) -> Result<(), Mode2Error> {
        let bytes = self.mask(mask);
        // SAFETY: one mask byte per storm.
        self.done(unsafe { (self.lib.api.save)(self.engine, bytes.as_ptr()) })
    }

    fn restore(&mut self, mask: &[bool]) -> Result<(), Mode2Error> {
        let bytes = self.mask(mask);
        // SAFETY: one mask byte per storm.
        self.done(unsafe { (self.lib.api.restore)(self.engine, bytes.as_ptr()) })
    }

    fn assign(&mut self, plans: &[Plan], out: &mut [Census]) -> Result<(), Mode2Error> {
        let raw = self.plans(plans);
        let mut cells = vec![0u64; LEVELS_MAX * self.storms];
        let mut faces = cells.clone();
        // SAFETY: one plan and `LEVELS_MAX` counts per storm.
        self.done(unsafe {
            (self.lib.api.assign)(
                self.engine,
                raw.as_ptr(),
                cells.as_mut_ptr(),
                faces.as_mut_ptr(),
            )
        })?;
        for (k, o) in out.iter_mut().enumerate() {
            let at = k * LEVELS_MAX..(k + 1) * LEVELS_MAX;
            o.cells.copy_from_slice(&cells[at.clone()]);
            o.faces.copy_from_slice(&faces[at]);
        }
        Ok(())
    }

    fn run(&mut self, _plans: &[Plan]) -> Result<(), Mode2Error> {
        // SAFETY: a live engine; `assign` left it the plans.
        self.done(unsafe { (self.lib.api.run)(self.engine) })
    }

    fn read_limits(&mut self, storm: usize, out: &mut [f64]) -> Result<(), Mode2Error> {
        assert_eq!(out.len(), self.nc);
        // SAFETY: one place per cell.
        self.done(unsafe {
            (self.lib.api.read_limits)(self.engine, storm as u32, out.as_mut_ptr())
        })
    }

    fn peek_cells(&mut self, storm: usize, idx: &[u32]) -> Result<Vec<[f64; 2]>, Mode2Error> {
        self.peek(storm, 0, idx)
    }

    fn peek_faces(&mut self, storm: usize, idx: &[u32]) -> Result<Vec<[f64; 2]>, Mode2Error> {
        self.peek(storm, 1, idx)
    }

    fn set_clusters(
        &mut self,
        _storm: usize,
        k: &Clusters,
        limits: &[(u32, f64)],
    ) -> Result<(), Mode2Error> {
        // The members come with their limits, in one order.
        assert!(
            k.cell.len() == limits.len() && k.cell.iter().zip(limits).all(|(c, l)| *c == l.0),
            "a limit for every member"
        );
        let values: Vec<f64> = limits.iter().map(|l| l.1).collect();
        // SAFETY: `Clusters::choose` builds offsets that fit the lists; the engine checks the
        // indexes against its own sizes.
        self.done(unsafe {
            (self.lib.api.set_clusters)(
                self.engine,
                k.len() as u32,
                k.member_ptr.as_ptr(),
                k.cell.as_ptr(),
                k.share.as_ptr(),
                values.as_ptr(),
                k.hood_ptr.as_ptr(),
                k.entry_ptr.as_ptr(),
                k.entry.as_ptr(),
            )
        })
    }

    fn read_state(&mut self, storm: usize, st: &mut State) -> Result<(), Mode2Error> {
        for v in [&mut st.vol, &mut st.eta, &mut st.s_area] {
            v.resize(self.nc, 0.0);
        }
        for v in [&mut st.u, &mut st.qlag] {
            v.resize(self.nf, 0.0);
        }
        // SAFETY: the arrays were sized just above.
        self.done(unsafe {
            (self.lib.api.read_state)(
                self.engine,
                storm as u32,
                st.vol.as_mut_ptr(),
                st.eta.as_mut_ptr(),
                st.s_area.as_mut_ptr(),
                st.u.as_mut_ptr(),
                st.qlag.as_mut_ptr(),
            )
        })?;
        st.eta_prev.clone_from(&st.eta);
        st.flags = vec![0; self.nc];
        Ok(())
    }

    fn read_levels(
        &mut self,
        storm: usize,
        cells: &mut [u8],
        faces: &mut [u8],
    ) -> Result<(), Mode2Error> {
        assert_eq!((cells.len(), faces.len()), (self.nc, self.nf));
        // SAFETY: one byte per cell and face.
        self.done(unsafe {
            (self.lib.api.read_levels)(
                self.engine,
                storm as u32,
                cells.as_mut_ptr(),
                faces.as_mut_ptr(),
            )
        })
    }

    fn tallies(&mut self, storm: usize) -> Result<Tallies, Mode2Error> {
        let mut gain = vec![0.0; 2 * self.slots];
        let (mut limited, mut drd_cut) = (0, 0);
        // SAFETY: two values per slot and two locals.
        self.done(unsafe {
            (self.lib.api.tallies)(
                self.engine,
                storm as u32,
                gain.as_mut_ptr(),
                &mut limited,
                &mut drd_cut,
            )
        })?;
        Ok(Tallies {
            boundary_in: Exact::of(gain),
            limited,
            drd_cut,
        })
    }

    fn profile(&mut self, on: bool) -> Result<(), Mode2Error> {
        // SAFETY: a live engine.
        self.done(unsafe { (self.lib.api.profile)(self.engine, c_int::from(on)) })
    }

    fn detail(&mut self) -> Result<serde_json::Value, Mode2Error> {
        let [bytes, free, total] = self.memory()?;
        let kernels: Vec<_> = self
            .kernel_times()?
            .into_iter()
            .filter(|k| k.launches > 0)
            .map(|k| {
                serde_json::json!({"name": k.name, "seconds": k.seconds, "launches": k.launches, "items": k.items})
            })
            .collect();
        Ok(serde_json::json!({
            "device": self.device_name()?, "library": self.lib.path().display().to_string(),
            "engine_device_bytes": bytes, "device_free_bytes": free, "device_total_bytes": total,
            "kernels": kernels,
        }))
    }

    fn sync(&mut self) -> Result<(), Mode2Error> {
        // SAFETY: a live engine.
        self.done(unsafe { (self.lib.api.sync)(self.engine) })
    }
}

impl LtsCuda {
    fn peek(
        &mut self,
        storm: usize,
        faces: c_int,
        idx: &[u32],
    ) -> Result<Vec<[f64; 2]>, Mode2Error> {
        let mut out = vec![[0.0f64; 2]; idx.len()];
        // SAFETY: two values per index; the engine checks the indexes.
        self.done(unsafe {
            (self.lib.api.peek)(
                self.engine,
                storm as u32,
                faces,
                idx.as_ptr(),
                idx.len() as u64,
                out.as_mut_ptr().cast(),
            )
        })?;
        Ok(out)
    }
}

/// Runs on a CUDA device (`-1`: the library's host reference).
pub struct LtsOnCuda {
    pub lib: Arc<LtsLibrary>,
    pub device: i32,
}

impl LtsLaunch for LtsOnCuda {
    type B = LtsCuda;
    fn launch(
        &self,
        token: &UnqualifiedMode2Token,
        mesh: Arc<Mesh>,
        cfg: LtsConfig,
        states: &[State],
    ) -> Result<LtsDriver<Self::B>, Mode2Error> {
        debug_assert_eq!(NO_LIMIT, 1.0e30);
        let be = LtsCuda::new(self.lib.clone(), &mesh, &cfg, states, self.device)?;
        LtsDriver::new(token, &mesh, cfg, be)
    }
}
