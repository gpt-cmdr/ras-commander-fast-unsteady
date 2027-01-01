//! Mode 2b on a CUDA device: [`GpuEngine`] over the C ABI `fu_gpu_r25_*` of `ras2025_lts.cu`.
//!
//! The library (`fast_unsteady_gpu_ras2025`) is loaded at run time, as the Mode 2 ones are, so this
//! crate builds and tests without CUDA. It is a library of its own: neither the Mode 1 plugin nor
//! `swe_mode2_lts.cu` is loaded, linked or changed. Device `-1` is the library's host reference
//! (the same bodies in a loop), which needs no card.
//!
//! The device runs the same operations in the same order as [`super::engine`], so a GPU run gives
//! the bits of a CPU run; `tests/ras2025_gpu.rs` holds it to that when a library is present. The
//! host keeps the clock and the forcing series, exactly as in [`super::run`]: each global step the
//! source rate of every cell and the total of every inflow line go to the device once, and the
//! refine/retake loop inside the step never comes back.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::culverts::{COLUMNS, Culverts};
use super::engine::Ledger;
use super::inflow::Rating;
use super::problem::{Boundary, OUTSIDE, Problem, seconds};
use super::run::{Clock, Report, Rows, Steps, WARM_UP_STEP, advance, sound};
use super::stage_bc::{Moved, StageLines};
use crate::gpu::{as_function, gpu, platform};
use crate::quarantine::{Mode2Error, PhysicsMode, UnqualifiedMode2Token};

/// Names the library file when it is not next to the program.
pub const ENV_LIB_PATH: &str = "FAST_UNSTEADY_GPU_RAS2025_LIB";
/// The ABI this crate speaks (`FU_GPU_R25_ABI_VERSION`).
pub const ABI_VERSION: i32 = 3;

#[cfg(windows)]
const LIB_NAME: &str = "fast_unsteady_gpu_ras2025.dll";
#[cfg(not(windows))]
const LIB_NAME: &str = "libfast_unsteady_gpu_ras2025.so";

/// `fu_gpu_r25_mesh`.
#[repr(C)]
struct RawMesh {
    nc: u64,
    nf: u64,
    cf_len: u64,
    cell_rows: u64,
    face_rows: u64,
    n_inflows: u64,
    n_always: u64,
    n_edge_faces: u64,
    rating_rows: u64,
    rating_shares: u64,
    rating_faces: u64,
    rain_columns: u64,
    n_sources: u64,
    a: *const u32,
    b: *const u32,
    nx: *const f64,
    ny: *const f64,
    dist: *const f64,
    da: *const f64,
    db: *const f64,
    cf_ptr: *const u32,
    cf: *const u32,
    cf_sign: *const f64,
    area: *const f64,
    cell_ptr: *const u32,
    cell_z: *const f64,
    cell_v: *const f64,
    cell_plan: *const f64,
    face_ptr: *const u32,
    face_z: *const f64,
    face_a: *const f64,
    face_x: *const f64,
    face_p: *const f64,
    face_n: *const f64,
    face_gain: *const f64,
    face_plan: *const f64,
    edge_kind: *const i32,
    edge_inflow: *const i32,
    edge_place: *const i32,
    edge_root: *const f64,
    always: *const u32,
    edge_faces: *const u32,
    rating_ptr: *const u32,
    rating_face_ptr: *const u32,
    rating_share_ptr: *const u32,
    rating_stage: *const f64,
    rating_flow: *const f64,
    rating_share: *const f64,
    rating_faces_flat: *const u32,
    rain_column: *const u32,
    source_cells: *const u32,
}

/// `fu_gpu_r25_config`.
#[repr(C)]
struct RawConfig {
    gravity: f64,
    friction: f64,
    manning: f64,
    min_depth: f64,
    min_weight: f64,
    max_rise: f64,
    safety: f64,
    least_outflow_step: f64,
    damp_ratio: f64,
    implicit_share: f64,
    levels: i32,
    advection: i32,
    symmetric: i32,
    reserved: i32,
}

/// `fu_gpu_r25_culverts`.
#[repr(C)]
struct RawCulverts {
    n: u64,
    columns: u64,
    rows: u64,
    cell: *const u32,
    invert: *const f64,
    along: *const f64,
    row_ptr: *const u32,
    row: *const f64,
    flow: *const f64,
    headwater: *const f64,
    velocity: *const f64,
    closed: *const f64,
    cell_ptr: *const u32,
    cell_barrel: *const u32,
    cell_sign: *const f64,
}

type Handle = *mut c_void;

/// Culvert calls required by the unified ABI.
#[derive(Clone, Copy)]
struct CulvertApi {
    set: unsafe extern "C" fn(Handle, *const RawCulverts) -> c_int,
    rest: unsafe extern "C" fn(Handle) -> c_int,
    read: unsafe extern "C" fn(Handle, *mut f64, *mut f64) -> c_int,
}

struct Api {
    abi_version: unsafe extern "C" fn() -> c_int,
    built_with_fmad: unsafe extern "C" fn() -> c_int,
    create:
        unsafe extern "C" fn(*const RawMesh, *const RawConfig, c_int, *mut c_char, usize) -> Handle,
    destroy: unsafe extern "C" fn(Handle),
    last_error: unsafe extern "C" fn(Handle) -> *const c_char,
    on_device: unsafe extern "C" fn(Handle) -> c_int,
    device_name: unsafe extern "C" fn(Handle, *mut c_char, usize) -> c_int,
    sync: unsafe extern "C" fn(Handle) -> c_int,
    memory: unsafe extern "C" fn(Handle, *mut u64, *mut u64, *mut u64) -> c_int,
    set_state: unsafe extern "C" fn(Handle, *const f64, *const f64) -> c_int,
    read_state: unsafe extern "C" fn(
        Handle,
        *mut f64,
        *mut f64,
        *mut f64,
        *mut f64,
        *mut f64,
        *mut u64,
    ) -> c_int,
    clear_ledger: unsafe extern "C" fn(Handle) -> c_int,
    enable_first_step_dry_rain: Option<unsafe extern "C" fn(Handle) -> c_int>,
    set_scheme: unsafe extern "C" fn(Handle, c_int, *const f64) -> c_int,
    set_stage_lines: unsafe extern "C" fn(Handle, u64, u64, *const u32) -> c_int,
    set_stages: unsafe extern "C" fn(Handle, *const f64, *const f64) -> c_int,
    limits: unsafe extern "C" fn(Handle, *const f64, *const f64, *mut f64) -> c_int,
    step: unsafe extern "C" fn(Handle, f64, c_int, c_int, *const f64, *mut c_int) -> c_int,
    read_rain_flow: Option<unsafe extern "C" fn(Handle, *mut f64) -> c_int>,
    read_diag: unsafe extern "C" fn(Handle, *mut f64, *mut u8, *mut u8) -> c_int,
    culverts: CulvertApi,
}

/// The loaded ras2025 GPU library.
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
        // SAFETY: the handle came from `platform::open`, and every engine holds an `Arc` of this.
        unsafe { platform::close(self.handle) }
    }
}

impl Library {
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
                let name = concat!("fu_gpu_r25_", $name, "\0");
                // SAFETY: the name is NUL-terminated; the symbol has the C signature of the ABI
                // header, which `abi_version` vouches for below.
                match unsafe { platform::symbol(handle, name.as_ptr().cast()) } {
                    Some(ptr) => unsafe { as_function(ptr) },
                    None => {
                        unsafe { platform::close(handle) };
                        return Err(gpu(format!(
                            "{} has no symbol fu_gpu_r25_{}",
                            path.display(),
                            $name
                        )));
                    }
                }
            }};
        }
        let api = Api {
            abi_version: symbol!("abi_version"),
            built_with_fmad: symbol!("built_with_fmad"),
            create: symbol!("create"),
            destroy: symbol!("destroy"),
            last_error: symbol!("last_error"),
            on_device: symbol!("on_device"),
            device_name: symbol!("device_name"),
            sync: symbol!("sync"),
            memory: symbol!("memory"),
            set_state: symbol!("set_state"),
            read_state: symbol!("read_state"),
            clear_ledger: symbol!("clear_ledger"),
            // SAFETY: optional ABI 3 extension with the signature in ras2025_lts.h.
            // Older libraries still run the reference scheme.
            enable_first_step_dry_rain: unsafe {
                platform::symbol(handle, c"fu_gpu_r25_enable_first_step_dry_rain".as_ptr())
                    .map(|ptr| as_function(ptr))
            },
            set_scheme: symbol!("set_scheme"),
            set_stage_lines: symbol!("set_stage_lines"),
            set_stages: symbol!("set_stages"),
            limits: symbol!("limits"),
            step: symbol!("step"),
            read_diag: symbol!("read_diag"),
            // SAFETY: optional ABI 3 export as declared in ras2025_lts.h.
            read_rain_flow: unsafe {
                platform::symbol(handle, c"fu_gpu_r25_read_rain_flow".as_ptr())
                    .map(|ptr| as_function(ptr))
            },
            culverts: CulvertApi {
                set: symbol!("set_culverts"),
                rest: symbol!("rest_culverts"),
                read: symbol!("read_culverts"),
            },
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

    /// Whether the device code was built with multiply-add contraction allowed. The arithmetic
    /// does not depend on it; the parity test reads it to say under which build it compared.
    pub fn built_with_fmad(&self) -> bool {
        // SAFETY: a function of no arguments.
        unsafe { (self.api.built_with_fmad)() != 0 }
    }
}

/// `edge_kind` of a face under a stage line.
const STAGE: i32 = 3;

/// The flattened arrays `create` copies from. Held by the engine, though the copy is done (and
/// the stream drained) before `create` returns, so nothing here is read again.
struct Flat {
    edge_kind: Vec<i32>,
    edge_inflow: Vec<i32>,
    edge_place: Vec<i32>,
    edge_root: Vec<f64>,
    always: Vec<u32>,
    edge_faces: Vec<u32>,
    source_cells: Vec<u32>,
    rating_ptr: Vec<u32>,
    rating_face_ptr: Vec<u32>,
    rating_share_ptr: Vec<u32>,
    rating_stage: Vec<f64>,
    rating_flow: Vec<f64>,
    rating_share: Vec<f64>,
    rating_faces: Vec<u32>,
    /// The boundary of each inflow, in inflow order.
    inflow_boundary: Vec<usize>,
}

/// Stage at a face, as `Engine::face_stage` has it.
fn face_stage(p: &Problem, lines: &StageLines, eta: &[f64], f: usize, u: f64) -> f64 {
    let m = &p.mesh;
    let ea = eta[m.a[f] as usize];
    if m.b[f] == OUTSIDE {
        return lines.face_stage(f, ea);
    }
    let eb = eta[m.b[f] as usize];
    if u > 0.0 {
        ea
    } else if u < 0.0 {
        eb
    } else {
        ea.max(eb)
    }
}

fn flatten(p: &Problem, lines: &StageLines) -> Flat {
    let m = &p.mesh;
    let mut flat = Flat {
        edge_kind: vec![0; m.nf],
        edge_inflow: vec![-1; m.nf],
        edge_place: vec![-1; m.nf],
        edge_root: vec![0.0; m.nf],
        always: Vec::new(),
        edge_faces: Vec::new(),
        source_cells: Vec::new(),
        rating_ptr: vec![0],
        rating_face_ptr: vec![0],
        rating_share_ptr: vec![0],
        rating_stage: Vec::new(),
        rating_flow: Vec::new(),
        rating_share: Vec::new(),
        rating_faces: Vec::new(),
        inflow_boundary: Vec::new(),
    };
    for (i, b) in p.boundaries.iter().enumerate() {
        match b {
            Boundary::Flow { faces, .. } => {
                let inflow = flat.inflow_boundary.len() as i32;
                for (k, &f) in faces.iter().enumerate() {
                    flat.edge_kind[f as usize] = 1;
                    flat.edge_inflow[f as usize] = inflow;
                    flat.edge_place[f as usize] = k as i32;
                }
                let rating = Rating::new(m, &p.constants, faces);
                let (stage, flow, share) = rating.table();
                flat.rating_stage.extend_from_slice(stage);
                flat.rating_flow.extend_from_slice(flow);
                flat.rating_share.extend_from_slice(share);
                flat.rating_faces.extend_from_slice(rating.faces());
                flat.rating_ptr.push(flat.rating_stage.len() as u32);
                flat.rating_face_ptr.push(flat.rating_faces.len() as u32);
                flat.rating_share_ptr.push(flat.rating_share.len() as u32);
                flat.inflow_boundary.push(i);
            }
            Boundary::NormalDepth { faces, slope, .. } => {
                for &f in faces {
                    flat.edge_kind[f as usize] = 2;
                    flat.edge_root[f as usize] = slope.sqrt();
                }
            }
            Boundary::Stage { faces, .. } => {
                for &f in faces {
                    let line = lines.line(f as usize).expect("a stage face has a line");
                    flat.edge_kind[f as usize] = STAGE;
                    flat.edge_inflow[f as usize] = line as i32;
                }
            }
            Boundary::Source { .. } => {}
        }
    }
    // Engine::new, the cells looked at whether or not they are wet: at the start every cell is at
    // its lowest point, so a face already open then is one under a neighbour's bed.
    let eta0: Vec<f64> = (0..m.nc)
        .map(|c| {
            m.cell
                .stage(c, m.cell.volume(c, m.cell.bottom(c)), &mut 0)
                .0
        })
        .collect();
    for f in 0..m.nf {
        if !matches!(flat.edge_kind[f], 0 | STAGE) {
            flat.edge_faces.push(f as u32);
        }
        let open = m.face.area(f, face_stage(p, lines, &eta0, f, 0.0), &mut 0) > 0.0;
        if flat.edge_kind[f] != 0 || open {
            flat.always.push(m.a[f]);
            if m.b[f] != OUTSIDE {
                flat.always.push(m.b[f]);
            }
        }
    }
    for b in &p.boundaries {
        if let Boundary::Source { cells, .. } = b {
            flat.source_cells.extend(cells.iter().map(|&(c, _)| c));
        }
    }
    flat.source_cells.sort_unstable();
    flat.source_cells.dedup();
    flat.always.extend(&flat.source_cells);
    let ends = p.culverts.iter().flat_map(|b| b.ends);
    flat.always.extend(ends.map(|e| e.cell));
    flat
}

/// What one read of the device state gives.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Snapshot {
    pub vol: Vec<f64>,
    pub eta: Vec<f64>,
    pub u: Vec<f64>,
    pub q: Vec<f64>,
    pub ledger: Ledger,
    pub refined: u64,
}

/// The limits and levels of the last step, read back for tests.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Diag {
    pub limit: Vec<f64>,
    pub level: Vec<u8>,
    pub face_level: Vec<u8>,
}

/// The ras2025 engine on a CUDA device (or, for device `-1`, the library's host reference), with
/// the same calls the clock of [`super::run`] makes on the CPU one.
pub struct GpuEngine<'a> {
    p: &'a Problem,
    lib: Arc<Library>,
    engine: Handle,
    on_device: bool,
    held: bool,
    flat: Flat,
    stages: StageLines,
    /// Whether the rain may fall yet, the time of the step at hand, and the mean rate of each
    /// column over it.
    raining: bool,
    now: i64,
    mean: Vec<f64>,
    // Number of row starts through now. None after an interval spanning rows.
    cached_row: Option<usize>,
    storm: Option<super::infiltration::Storm<'a>>,
    rain_flow: Vec<f64>,
}

// SAFETY: an engine is used from one thread at a time (`&mut self`); it may move between threads.
unsafe impl Send for GpuEngine<'_> {}

impl Drop for GpuEngine<'_> {
    fn drop(&mut self) {
        // SAFETY: the engine came from `create` and is destroyed once.
        unsafe { (self.lib.api.destroy)(self.engine) }
    }
}

impl<'a> GpuEngine<'a> {
    pub fn new(lib: Arc<Library>, p: &'a Problem, device: i32) -> Result<Self, Mode2Error> {
        let m = &p.mesh;
        let stages = StageLines::new(p);
        let flat = flatten(p, &stages);
        // Distinct soil states require one rate per physical cell even on a
        // constant storm. Leave the original compressed mapping intact otherwise.
        let per_cell = p.rain.is_some() && p.infiltration.is_some();
        if per_cell && lib.api.read_rain_flow.is_none() {
            return Err(Mode2Error::Input(format!(
                "{} requires a GPU library with rain flow readback",
                super::infiltration::KEY
            )));
        }
        let identity: Vec<_> = if per_cell {
            (0..m.nc as u32).collect()
        } else {
            vec![]
        };
        let raw = RawMesh {
            nc: m.nc as u64,
            nf: m.nf as u64,
            cf_len: m.cf.len() as u64,
            cell_rows: m.cell.z.len() as u64,
            face_rows: m.face.z.len() as u64,
            n_inflows: flat.inflow_boundary.len() as u64,
            n_always: flat.always.len() as u64,
            n_edge_faces: flat.edge_faces.len() as u64,
            rating_rows: flat.rating_stage.len() as u64,
            rating_shares: flat.rating_share.len() as u64,
            rating_faces: flat.rating_faces.len() as u64,
            n_sources: flat.source_cells.len() as u64,
            source_cells: flat.source_cells.as_ptr(),
            rain_columns: if per_cell {
                m.nc as u64
            } else {
                p.rain.as_ref().map_or(0, |r| r.columns as u64)
            },
            a: m.a.as_ptr(),
            b: m.b.as_ptr(),
            nx: m.nx.as_ptr(),
            ny: m.ny.as_ptr(),
            dist: m.dist.as_ptr(),
            da: m.da.as_ptr(),
            db: m.db.as_ptr(),
            cf_ptr: m.cf_ptr.as_ptr(),
            cf: m.cf.as_ptr(),
            cf_sign: m.cf_sign.as_ptr(),
            area: m.area.as_ptr(),
            cell_ptr: m.cell.ptr.as_ptr(),
            cell_z: m.cell.z.as_ptr(),
            cell_v: m.cell.v.as_ptr(),
            cell_plan: m.cell.plan.as_ptr(),
            face_ptr: m.face.ptr.as_ptr(),
            face_z: m.face.z.as_ptr(),
            face_a: m.face.a.as_ptr(),
            face_x: m.face.x.as_ptr(),
            face_p: m.face.p.as_ptr(),
            face_n: m.face.n.as_ptr(),
            face_gain: m.face.gain.as_ptr(),
            face_plan: m.face.plan.as_ptr(),
            edge_kind: flat.edge_kind.as_ptr(),
            edge_inflow: flat.edge_inflow.as_ptr(),
            edge_place: flat.edge_place.as_ptr(),
            edge_root: flat.edge_root.as_ptr(),
            always: flat.always.as_ptr(),
            edge_faces: flat.edge_faces.as_ptr(),
            rating_ptr: flat.rating_ptr.as_ptr(),
            rating_face_ptr: flat.rating_face_ptr.as_ptr(),
            rating_share_ptr: flat.rating_share_ptr.as_ptr(),
            rating_stage: flat.rating_stage.as_ptr(),
            rating_flow: flat.rating_flow.as_ptr(),
            rating_share: flat.rating_share.as_ptr(),
            rating_faces_flat: flat.rating_faces.as_ptr(),
            rain_column: if per_cell {
                identity.as_ptr()
            } else {
                p.rain
                    .as_ref()
                    .map_or(std::ptr::null(), |r| r.column.as_ptr())
            },
        };
        let cfg = RawConfig {
            gravity: p.constants.gravity,
            friction: p.constants.friction,
            manning: p.constants.manning,
            min_depth: p.constants.min_depth,
            min_weight: p.constants.min_weight,
            max_rise: p.constants.max_rise,
            safety: p.plan.safety,
            least_outflow_step: p.plan.least_outflow_step,
            damp_ratio: p.plan.damp_ratio,
            implicit_share: p.plan.implicit,
            levels: p.plan.levels as i32,
            advection: i32::from(p.plan.advection),
            symmetric: i32::from(p.plan.symmetric),
            reserved: 0,
        };
        let mut err = vec![0u8; 512];
        // SAFETY: `raw` and `cfg` outlive the call and name the arrays above with their lengths;
        // the plugin copies them.
        let engine =
            unsafe { (lib.api.create)(&raw, &cfg, device, err.as_mut_ptr().cast(), err.len()) };
        if engine.is_null() {
            let why = CStr::from_bytes_until_nul(&err)
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|_| "unknown reason".into());
            return Err(gpu(format!(
                "the ras2025 GPU engine did not start on device {device}: {why}"
            )));
        }
        // SAFETY: the engine has just been created.
        let on_device = unsafe { (lib.api.on_device)(engine) != 0 };
        let mut e = Self {
            p,
            lib,
            engine,
            on_device,
            held: false,
            flat,
            stages,
            raining: false,
            now: 0,
            mean: Vec::new(),
            cached_row: None,
            storm: super::infiltration::Storm::new(p),
            rain_flow: if per_cell { vec![0.; m.nc] } else { vec![] },
        };
        if p.plan.global || p.plan.mixing.is_some() {
            let mixing = p
                .plan
                .mixing
                .map(|x| [x.base, x.longitudinal, x.transverse, x.smagorinsky]);
            let mixing = mixing.as_ref().map_or(std::ptr::null(), |x| x.as_ptr());
            // SAFETY: the four coefficients outlive the call, which copies them.
            let rc = unsafe { (e.lib.api.set_scheme)(e.engine, i32::from(p.plan.global), mixing) };
            e.check(rc, "setting the GPU scheme failed")?;
        }
        let moved = Moved::new(p);
        let moved = moved.faces();
        let lines = e.stages.stages().0.len() as u64;
        // SAFETY: the faces outlive the call, which copies them.
        let rc = unsafe {
            (e.lib.api.set_stage_lines)(engine, lines, moved.len() as u64, moved.as_ptr())
        };
        e.check(rc, "setting the stage lines failed")?;
        e.lay_culverts()?;
        // Engine::new starts from dry cells at rest.
        let dry = vec![0.0; m.nc];
        let still = vec![0.0; m.nf];
        e.set(&dry, &still)?;
        Ok(e)
    }

    /// Makes the culvert tables as the CPU engine does and hands them to the library.
    fn lay_culverts(&mut self) -> Result<(), Mode2Error> {
        if self.p.culverts.is_empty() {
            return Ok(());
        }
        let api = self.lib.api.culverts;
        let made = Culverts::new(&self.p.culverts, self.p.mesh.nc);
        let (cell_ptr, cell_barrel, cell_sign) = made.by_cell();
        let (mut cell, mut invert, mut along) = (vec![], vec![], vec![]);
        let (mut row_ptr, mut row, mut closed) = (vec![0u32], vec![], vec![]);
        let (mut flow, mut headwater, mut velocity) = (vec![], vec![], vec![]);
        let mut rows = 0;
        for b in &made.laid {
            cell.extend(b.cell);
            invert.extend(b.invert);
            along.extend(b.along);
            for t in &b.table {
                rows += t.rows as u64;
                row_ptr.push(
                    u32::try_from(rows).map_err(|_| gpu("the culvert tables are too large"))?,
                );
                row.push(t.row);
                closed.extend(t.closed.numbers());
                flow.extend_from_slice(&t.q);
                headwater.extend_from_slice(&t.headwater);
                velocity.extend_from_slice(&t.velocity);
            }
        }
        let raw = RawCulverts {
            n: made.laid.len() as u64,
            columns: COLUMNS as u64,
            rows,
            cell: cell.as_ptr(),
            invert: invert.as_ptr(),
            along: along.as_ptr(),
            row_ptr: row_ptr.as_ptr(),
            row: row.as_ptr(),
            flow: flow.as_ptr(),
            headwater: headwater.as_ptr(),
            velocity: velocity.as_ptr(),
            closed: closed.as_ptr(),
            cell_ptr: cell_ptr.as_ptr(),
            cell_barrel: cell_barrel.as_ptr(),
            cell_sign: cell_sign.as_ptr(),
        };
        // SAFETY: `raw` names the arrays above with their lengths; the library has copied them when
        // the call returns.
        let rc = unsafe { (api.set)(self.engine, &raw) };
        self.check(rc, "laying the culverts on the GPU failed")
    }

    /// Flow and velocity of every culvert barrel as HEC-RAS 2025 saves them.
    pub fn culverts(&mut self) -> Result<(Vec<f64>, Vec<f64>), Mode2Error> {
        let n = self.p.culverts.len();
        let (mut q, mut v) = (vec![0.0; n], vec![0.0; n]);
        if n > 0 {
            let api = self.lib.api.culverts;
            // SAFETY: both arrays outlive the call with one entry per barrel.
            let rc = unsafe { (api.read)(self.engine, q.as_mut_ptr(), v.as_mut_ptr()) };
            self.check(rc, "reading the GPU culverts failed")?;
        }
        Ok((q, v))
    }

    fn failed(&self, what: &str) -> Mode2Error {
        // SAFETY: the engine is alive; the string is NUL-terminated or NULL.
        let why = unsafe { (self.lib.api.last_error)(self.engine) };
        let why = if why.is_null() {
            String::new()
        } else {
            // SAFETY: as above.
            unsafe { CStr::from_ptr(why) }
                .to_string_lossy()
                .into_owned()
        };
        gpu(if why.is_empty() {
            what.to_string()
        } else {
            format!("{what}: {why}")
        })
    }

    fn check(&self, rc: c_int, what: &str) -> Result<(), Mode2Error> {
        if rc == 0 {
            Ok(())
        } else {
            Err(self.failed(what))
        }
    }

    /// Whether this engine runs on a CUDA device rather than the host reference.
    pub fn on_device(&self) -> bool {
        self.on_device
    }

    /// The device's name ("host" on the host reference).
    pub fn device_name(&self) -> Result<String, Mode2Error> {
        let mut buf = vec![0u8; 128];
        // SAFETY: the buffer outlives the call with its length.
        let rc =
            unsafe { (self.lib.api.device_name)(self.engine, buf.as_mut_ptr().cast(), buf.len()) };
        self.check(rc, "reading the device name failed")?;
        Ok(CStr::from_bytes_until_nul(&buf)
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default())
    }

    /// Sets the state from depths over the cells' lowest points and face velocities.
    pub fn set(&mut self, depth: &[f64], velocity: &[f64]) -> Result<(), Mode2Error> {
        let t = &self.p.mesh.cell;
        let vol: Vec<f64> = (0..depth.len())
            .map(|c| t.volume(c, t.bottom(c) + depth[c]))
            .collect();
        // SAFETY: both arrays outlive the call with the mesh's lengths.
        let rc = unsafe { (self.lib.api.set_state)(self.engine, vol.as_ptr(), velocity.as_ptr()) };
        self.check(rc, "setting the GPU state failed")
    }

    /// Leaves the sources out of the next global step, the first after a warm-up, and lets the
    /// culverts start from no flow again.
    pub fn hold_sources(&mut self) -> Result<(), Mode2Error> {
        self.held = true;
        if self.p.culverts.is_empty() {
            return Ok(());
        }
        let api = self.lib.api.culverts;
        // SAFETY: the engine is alive.
        let rc = unsafe { (api.rest)(self.engine) };
        self.check(rc, "setting the GPU culverts at rest failed")
    }

    /// Lets the rain fall: a warm-up has none.
    pub fn open_weather(&mut self) {
        self.raining = self.p.rain.is_some();
    }

    /// Zeroes the ledger and forgets what global steps hand on, as at the end of a warm-up.
    pub fn clear_ledger(&mut self) -> Result<(), Mode2Error> {
        // SAFETY: the engine is alive.
        let rc = unsafe { (self.lib.api.clear_ledger)(self.engine) };
        self.check(rc, "clearing the GPU ledger failed")
    }

    /// The longest step of every active cell; returns the shortest of them. The series are read
    /// here, on the host, as Engine::force reads them; the entry stage and the shares are the
    /// device's, from the same rating table.
    pub fn limits(&mut self, t: i64, ramp: f64) -> Result<f64, Mode2Error> {
        self.now = t;
        let mut source = vec![0.0; self.flat.source_cells.len()];
        if !self.held {
            for b in &self.p.boundaries {
                if let Boundary::Source { cells, series, .. } = b {
                    let q = series.at(t) * ramp;
                    for &(c, share) in cells {
                        let slot = self.flat.source_cells.binary_search(&c).unwrap();
                        source[slot] += q * share;
                    }
                }
            }
        }
        let totals: Vec<f64> = self
            .flat
            .inflow_boundary
            .iter()
            .map(|&i| match &self.p.boundaries[i] {
                Boundary::Flow { series, .. } => series.at(t) * ramp,
                _ => unreachable!("an inflow is made from a flow boundary"),
            })
            .collect();
        self.stages.read(self.p, t, ramp);
        // What a row is saved with. The device itself goes back to the last stage for its first flows.
        self.stages.go_on();
        let (last, next) = self.stages.stages();
        if !next.is_empty() {
            // SAFETY: both arrays have a stage for each line and outlive the call.
            let rc =
                unsafe { (self.lib.api.set_stages)(self.engine, last.as_ptr(), next.as_ptr()) };
            self.check(rc, "sending the stages failed")?;
        }
        let mut least = 0.0;
        // SAFETY: both arrays outlive the call with the lengths the mesh was made with.
        let rc = unsafe {
            (self.lib.api.limits)(self.engine, source.as_ptr(), totals.as_ptr(), &mut least)
        };
        self.check(rc, "the GPU limits failed")?;
        Ok(least)
    }

    /// Takes one global step of `g` ticks after [`GpuEngine::limits`]; `again` after a refusal.
    /// Returns false, with the state as it was, when the step is refused.
    pub fn step(&mut self, g: i64, again: bool) -> Result<bool, Mode2Error> {
        let mut accepted = 0;
        let mut update = std::ptr::null();
        if self.raining
            && let Some(rain) = &self.p.rain
        {
            if let Some(storm) = &mut self.storm {
                // Recompute even within a cached row and on a shorter retry.
                storm.trial(rain, self.now, g)?;
                update = storm.excess.as_ptr();
            } else {
                // A step ending exactly at a row boundary still takes just the old rate.
                // Recompute weighted means for crossing steps and their shortened retries.
                let row = rain.ticks.partition_point(|&t| t <= self.now);
                let single = rain.ticks.get(row).is_none_or(|&t| self.now + g <= t);
                if !single || self.cached_row != Some(row) {
                    rain.mean(self.now, g, &mut self.mean);
                    update = self.mean.as_ptr();
                    self.cached_row = single.then_some(row);
                }
            }
        }
        // SAFETY: update is NULL to reuse device rates or points to rain_columns
        // doubles through the call. The separate flag suppresses rain during warm-up.
        let rc = unsafe {
            (self.lib.api.step)(
                self.engine,
                seconds(g),
                i32::from(again),
                i32::from(self.raining),
                update,
                &mut accepted,
            )
        };
        self.check(rc, "the GPU step failed")?;
        let accepted = accepted != 0;
        if accepted {
            if self.raining
                && let Some(read) = self.lib.api.read_rain_flow
                && self.storm.is_some()
            {
                // SAFETY: a live engine with rain and one double per cell.
                let rc = unsafe { read(self.engine, self.rain_flow.as_mut_ptr()) };
                self.check(rc, "reading the accepted rain flows failed")?;
                if let (Some(storm), Some(rain)) = (&mut self.storm, &self.p.rain) {
                    storm.accept(rain, &self.p.mesh.cell.plan, &self.rain_flow, seconds(g));
                }
            }
            self.held = false;
        }
        Ok(accepted)
    }

    /// The whole state, for a saved row, a volume, or a comparison against the CPU engine.
    pub fn snapshot(&mut self) -> Result<Snapshot, Mode2Error> {
        let m = &self.p.mesh;
        let mut s = Snapshot {
            vol: vec![0.0; m.nc],
            eta: vec![0.0; m.nc],
            u: vec![0.0; m.nf],
            q: vec![0.0; m.nf],
            ..Snapshot::default()
        };
        let mut ledger = [0.0; 6];
        // SAFETY: every array outlives the call with the mesh's lengths.
        let rc = unsafe {
            (self.lib.api.read_state)(
                self.engine,
                s.vol.as_mut_ptr(),
                s.eta.as_mut_ptr(),
                s.u.as_mut_ptr(),
                s.q.as_mut_ptr(),
                ledger.as_mut_ptr(),
                &mut s.refined,
            )
        };
        self.check(rc, "reading the GPU state failed")?;
        s.ledger = Ledger {
            inflow: ledger[0],
            outflow: ledger[1],
            sources: ledger[2],
            not_entered: ledger[3],
            rain: ledger[4],
            rain_missed: ledger[5],
        };
        Ok(s)
    }

    /// Waits for the device to finish what was launched (for timing).
    pub fn sync(&self) -> Result<(), Mode2Error> {
        // SAFETY: the engine is alive.
        let rc = unsafe { (self.lib.api.sync)(self.engine) };
        self.check(rc, "waiting for the GPU failed")
    }

    /// Bytes the engine holds, and the device's free and total memory (both 0 on the host).
    pub fn memory(&self) -> Result<(u64, u64, u64), Mode2Error> {
        let (mut held, mut free, mut total) = (0, 0, 0);
        // SAFETY: the out parameters outlive the call.
        let rc = unsafe { (self.lib.api.memory)(self.engine, &mut held, &mut free, &mut total) };
        self.check(rc, "reading the GPU memory failed")?;
        Ok((held, free, total))
    }

    /// The limits, cell levels and face levels of the last step, for tests.
    pub fn diag(&mut self) -> Result<Diag, Mode2Error> {
        let m = &self.p.mesh;
        let (mut limit, mut level, mut face_level) =
            (vec![0.0; m.nc], vec![0u8; m.nc], vec![0u8; m.nf]);
        // SAFETY: every array outlives the call with the mesh's lengths.
        let rc = unsafe {
            (self.lib.api.read_diag)(
                self.engine,
                limit.as_mut_ptr(),
                level.as_mut_ptr(),
                face_level.as_mut_ptr(),
            )
        };
        self.check(rc, "reading the GPU diagnostics failed")?;
        Ok(Diag {
            limit,
            level,
            face_level,
        })
    }

    /// Depth of a cell as HEC-RAS 2025 saves it, from a snapshot.
    fn saved_depth(&self, s: &Snapshot, c: usize) -> f32 {
        s.eta[c] as f32 - self.p.mesh.cell.bottom(c) as f32
    }

    /// Flow of a face as HEC-RAS 2025 saves it, from a snapshot.
    fn saved_flow(&self, s: &Snapshot, f: usize) -> f32 {
        let m = &self.p.mesh;
        if m.b[f] == OUTSIDE && self.stages.line(f).is_none() {
            return s.q[f] as f32;
        }
        let u = s.u[f];
        let z = face_stage(self.p, &self.stages, &s.eta, f, u);
        (m.face.area(f, z, &mut 0) * u) as f32
    }
}

impl Steps for GpuEngine<'_> {
    fn limits(&mut self, t: i64, ramp: f64) -> Result<f64, Mode2Error> {
        GpuEngine::limits(self, t, ramp)
    }
    fn step(&mut self, g: i64, again: bool) -> Result<bool, Mode2Error> {
        GpuEngine::step(self, g, again)
    }
}

/// Runs a problem on a CUDA device (or, for device `-1`, the library's host reference). The token
/// is the caller's opt-in to `ras2025-explicit`, and it is checked before any library is needed,
/// so a refusal never depends on whether a card happens to be present.
pub fn run_gpu(
    token: &UnqualifiedMode2Token,
    p: &Problem,
    lib: Arc<Library>,
    device: i32,
) -> Result<Report, Mode2Error> {
    if token.mode() != PhysicsMode::Ras2025Explicit {
        return Err(Mode2Error::NotOptedIn {
            mode: PhysicsMode::Ras2025Explicit,
        });
    }
    p.check()?;
    let started = std::time::Instant::now();
    let mut e = GpuEngine::new(lib, p, device)?;
    if token.first_step_dry_rain() {
        let enable = e.lib.api.enable_first_step_dry_rain.ok_or_else(|| {
            Mode2Error::Input(format!(
                "{} requires a GPU library built with first-step dry rain support",
                crate::quarantine::FIRST_STEP_DRY_RAIN
            ))
        })?;
        // SAFETY: a live engine, before any step or CUDA graph capture.
        let rc = unsafe { enable(e.engine) };
        e.check(rc, "enabling first-step dry rain failed")?;
    }
    let mut clock = Clock::default();
    let mut report = Report::default();
    let base = p.plan.base_step;
    if p.plan.warm_up > 0 {
        let warm = p.plan.warm_up;
        let rise = |t: i64| (0, (2.0 * (t as f64) / warm as f64).min(1.0));
        let mut t = 0;
        while t < warm {
            let length = WARM_UP_STEP.min(warm - t);
            advance(&mut e, &p.plan, &mut clock, t, length, &rise)?;
            t += length;
        }
        report.warm_up_steps = clock.steps;
        clock.steps = 0;
        e.clear_ledger()?;
        e.hold_sources()?;
    } else {
        e.set(&p.depth, &p.velocity)?;
    }
    e.open_weather();
    report.start_volume = e.snapshot()?.vol.iter().sum();
    fn save(e: &mut GpuEngine, t: i64, rows: &mut Rows) -> Result<(), Mode2Error> {
        let s = e.snapshot()?;
        let t = seconds(t);
        let depth: Vec<f32> = (0..e.p.mesh.nc).map(|c| e.saved_depth(&s, c)).collect();
        let velocity: Vec<f32> = s.u.iter().map(|&u| u as f32).collect();
        let flow: Vec<f32> = (0..e.p.mesh.nf).map(|f| e.saved_flow(&s, f)).collect();
        sound("Cell Depth", t, &depth)?;
        sound("Face Velocity", t, &velocity)?;
        sound("Face Flow", t, &flow)?;
        let (q, v) = e.culverts()?;
        rows.culverts(e.p, t, &depth, |i| (q[i], v[i]))?;
        rows.time.push(t);
        rows.depth.push(depth);
        rows.velocity.push(velocity);
        rows.flow.push(flow);
        Ok(())
    }
    e.limits(0, 1.0)?;
    save(&mut e, 0, &mut report.rows)?;
    let mut t = 0;
    while t < p.plan.duration {
        let length = base.min(p.plan.duration - t);
        advance(&mut e, &p.plan, &mut clock, t, length, &|t| (t, 1.0))?;
        t += length;
        if t % p.plan.output_every == 0 || t == p.plan.duration {
            save(&mut e, t, &mut report.rows)?;
        }
    }
    let end = e.snapshot()?;
    report.steps = clock.steps;
    report.retries = clock.retries;
    report.refined = end.refined;
    report.end_volume = end.vol.iter().sum();
    report.rain_by_cell = e.storm.take().map(super::infiltration::Storm::finish);
    report.ledger = end.ledger;
    report.check(p)?;
    report.wall_s = started.elapsed().as_secs_f64();
    Ok(report)
}

pub use super::multi_area::{run_gpu as run_multi_gpu, run_on_device as run_multi_on_device};

/// Runs a problem on a CUDA device, loading the library the way [Library::load] finds it. The
/// token is checked first, so a missing opt-in is refused whether or not a library is present.
pub fn run_on_device(
    token: &UnqualifiedMode2Token,
    p: &Problem,
    device: i32,
) -> Result<Report, Mode2Error> {
    if token.mode() != PhysicsMode::Ras2025Explicit {
        return Err(Mode2Error::NotOptedIn {
            mode: PhysicsMode::Ras2025Explicit,
        });
    }
    run_gpu(token, p, Library::load()?, device)
}

#[cfg(test)]
mod tests {
    use super::*;

    // The Rust mirrors of ras2025_lts.h must keep the header's layout: thirteen counts and
    // thirty-eight pointers, and ten doubles and four words.
    #[test]
    fn raw_layouts_match_the_header() {
        assert_eq!(std::mem::size_of::<RawMesh>(), 51 * 8);
        assert_eq!(std::mem::size_of::<RawConfig>(), 10 * 8 + 4 * 4);
        assert_eq!(std::mem::size_of::<RawCulverts>(), 15 * 8);
        assert_eq!(ABI_VERSION, 3);
    }

    #[test]
    fn a_missing_library_is_a_gpu_error_naming_the_env_var() {
        let err = Library::load_from(Path::new("no-such-ras2025-gpu-library.dll"))
            .err()
            .unwrap();
        assert!(matches!(err, Mode2Error::Gpu(_)), "{err}");
        assert!(err.to_string().contains(ENV_LIB_PATH), "{err}");
    }
}
