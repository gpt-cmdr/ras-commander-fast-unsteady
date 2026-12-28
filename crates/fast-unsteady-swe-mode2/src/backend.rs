//! Where the kernels of a step run: on the CPU ([`CpuBackend`]) or on a CUDA device
//! ([`crate::gpu::CudaBackend`]). The step itself, with its island solves, is the same host code
//! on both (see [`crate::engine`]), which is why the two agree bit for bit.

use std::sync::Arc;

use crate::config::{Config, State};
use crate::kernels::{
    FLAG_BACKBONE, View, boundary_gain, cell_forward, k_adv, k_face, k_finish, k_limit_a,
    k_limit_b, k_recon, k_select, k_update,
};
use crate::mesh::Mesh;
use crate::quarantine::Mode2Error;

/// What the first half of a step found.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BeginOut {
    /// Cells flagged for an implicit or damped face (`swe-sx` only).
    pub flagged: u64,
    /// Wet cells among those the engine updates (`swe-sx` only).
    pub wet: u64,
}

/// What the second half of a step did.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FinishOut {
    /// The largest `(|u| + c) / distance` over the faces: an explicit step wants `dt * rate < 1`.
    pub rate_max: f64,
    /// Volume that came in through the boundary faces, summed in the order of `Mesh::bfaces`.
    pub boundary_in: f64,
    /// Cells whose outflows the limiter scaled.
    pub limited: u64,
}

/// The kernels of a step. `begin` leaves the state untouched; only `finish` advances it.
pub trait Backend {
    fn name(&self) -> &'static str;
    /// K1 to K4: reconstruction, advection aggregates, the explicit face update, the selection.
    fn begin(&mut self, dt: f64) -> Result<BeginOut, Mode2Error>;
    /// The flags K4 left on every cell.
    fn read_flags(&mut self, out: &mut [u8]) -> Result<(), Mode2Error>;
    /// `[ustar, area, gamma, flux]` of the named faces, as K3 left them.
    fn gather_faces(&mut self, idx: &[u32], out: &mut [[f64; 4]]) -> Result<(), Mode2Error>;
    /// `[volume, stage, stage one step back, source]` of the named cells.
    fn gather_cells(&mut self, idx: &[u32], out: &mut [[f64; 4]]) -> Result<(), Mode2Error>;
    /// Replaces `[flux, velocity]` of the named faces (each named once) with an island's.
    fn scatter_faces(&mut self, idx: &[u32], val: &[[f64; 2]]) -> Result<(), Mode2Error>;
    /// K5 to K8: the limiter, the volume update and the face clean-up.
    fn finish(&mut self, dt: f64) -> Result<FinishOut, Mode2Error>;
    /// The largest wave rate of the state as it stands (the kernels at `dt = 0`).
    fn probe_rate(&mut self) -> Result<f64, Mode2Error>;
    /// A volume source per cell (volume per time, not negative).
    fn set_source(&mut self, src: &[f64]) -> Result<(), Mode2Error>;
    /// `[stage, volume, storage slope]` the imposed cells take at the end of the next step.
    fn set_imposed(&mut self, vals: &[[f64; 3]]) -> Result<(), Mode2Error>;
    fn read_state(&mut self, st: &mut State) -> Result<(), Mode2Error>;
    fn write_state(&mut self, st: &State) -> Result<(), Mode2Error>;
    /// Waits until everything launched has run (a device works behind the call; the host does not).
    fn sync(&mut self) -> Result<(), Mode2Error> {
        Ok(())
    }
    /// `[bytes the engine holds on its device, free bytes of the device, total bytes of the
    /// device]`; zeros on the host.
    fn device_memory(&mut self) -> Result<[u64; 3], Mode2Error> {
        Ok([0; 3])
    }
}

/// Fills `out[i] = f(i)` on up to `threads` threads. Each element depends only on its index, so
/// the result is the same for any thread count.
pub fn par_fill<T: Send, F: Fn(usize) -> T + Sync>(out: &mut [T], threads: usize, f: F) {
    let n = out.len();
    if threads <= 1 || n < 8192 {
        for (i, o) in out.iter_mut().enumerate() {
            *o = f(i);
        }
        return;
    }
    let chunk = n.div_ceil(threads);
    std::thread::scope(|scope| {
        for (k, part) in out.chunks_mut(chunk).enumerate() {
            let f = &f;
            scope.spawn(move || {
                let base = k * chunk;
                for (i, o) in part.iter_mut().enumerate() {
                    *o = f(base + i);
                }
            });
        }
    });
}

/// The reference engine: the kernels on host threads.
pub struct CpuBackend {
    mesh: Arc<Mesh>,
    cfg: Config,
    st: State,
    src: Vec<f64>,
    imposed: Vec<[f64; 3]>,
    uxy: Vec<[f64; 2]>,
    adv: Vec<[f64; 5]>,
    fw: Vec<[f64; 6]>,
    ok: Vec<u8>,
    lim: Vec<[f64; 2]>,
    upd: Vec<[f64; 3]>,
    fin: Vec<[f64; 3]>,
    flags: Vec<u8>,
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

/// The values the imposed cells start from: their own stage, volume and slope.
pub fn imposed_from_stage(mesh: &Mesh, eta: &[f64]) -> Result<Vec<[f64; 3]>, Mode2Error> {
    if eta.len() != mesh.imposed.len() {
        return Err(Mode2Error::Input(format!(
            "{} imposed stages for {} imposed cells",
            eta.len(),
            mesh.imposed.len()
        )));
    }
    Ok(mesh
        .imposed
        .iter()
        .zip(eta)
        .map(|(&c, &e)| {
            let (z, v) = mesh.cell_table(c as usize);
            let (vol, slope) = cell_forward(z, v, mesh.surf[c as usize], e);
            [e, vol, slope]
        })
        .collect())
}

impl CpuBackend {
    pub fn new(mesh: Arc<Mesh>, cfg: Config, st: State) -> Result<Self, Mode2Error> {
        cfg.check()?;
        fits(&mesh, &st)?;
        let (nc, nf) = (mesh.nc, mesh.nf);
        let imposed = mesh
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
        Ok(Self {
            src: vec![0.0; nc],
            imposed,
            uxy: vec![[0.0; 2]; nc],
            adv: vec![[0.0; 5]; nc],
            fw: vec![[0.0; 6]; nf],
            ok: vec![0; nc],
            lim: vec![[0.0; 2]; nc],
            upd: vec![[0.0; 3]; nc],
            fin: vec![[0.0; 3]; nf],
            flags: vec![0; nc],
            mesh,
            cfg,
            st,
        })
    }

    pub fn state(&self) -> &State {
        &self.st
    }

    fn faces(&mut self, dt: f64) {
        let Self {
            mesh,
            cfg,
            st,
            src,
            uxy,
            adv,
            fw,
            ..
        } = self;
        let v = View {
            m: mesh,
            c: cfg,
            dt,
            vol: &st.vol,
            eta: &st.eta,
            s_area: &st.s_area,
            u: &st.u,
            qlag: &st.qlag,
            src,
        };
        let t = cfg.threads;
        par_fill(uxy, t, |i| k_recon(&v, i));
        let uxy = &*uxy;
        par_fill(adv, t, |i| k_adv(&v, uxy, i));
        let adv = &*adv;
        par_fill(fw, t, |f| k_face(&v, uxy, adv, f));
    }
}

impl Backend for CpuBackend {
    fn name(&self) -> &'static str {
        "cpu"
    }

    #[allow(clippy::needless_range_loop)]
    fn begin(&mut self, dt: f64) -> Result<BeginOut, Mode2Error> {
        self.faces(dt);
        let mut out = BeginOut::default();
        if self.cfg.semi {
            let Self {
                mesh,
                cfg,
                st,
                src,
                fw,
                flags,
                ..
            } = self;
            let v = View {
                m: mesh,
                c: cfg,
                dt,
                vol: &st.vol,
                eta: &st.eta,
                s_area: &st.s_area,
                u: &st.u,
                qlag: &st.qlag,
                src,
            };
            let (fw, old) = (&*fw, &st.flags);
            par_fill(flags, cfg.threads, |i| k_select(&v, fw, old[i], i));
            for c in 0..mesh.nc {
                out.flagged += u64::from(flags[c] != 0);
                out.wet += u64::from(mesh.imp_index[c] < 0 && st.vol[c] > 0.0);
            }
        }
        Ok(out)
    }

    fn read_flags(&mut self, out: &mut [u8]) -> Result<(), Mode2Error> {
        out.copy_from_slice(&self.flags);
        Ok(())
    }

    fn gather_faces(&mut self, idx: &[u32], out: &mut [[f64; 4]]) -> Result<(), Mode2Error> {
        for (o, &f) in out.iter_mut().zip(idx) {
            let w = &self.fw[f as usize];
            *o = [w[0], w[1], w[2], w[5]];
        }
        Ok(())
    }

    fn gather_cells(&mut self, idx: &[u32], out: &mut [[f64; 4]]) -> Result<(), Mode2Error> {
        for (o, &c) in out.iter_mut().zip(idx) {
            let c = c as usize;
            *o = [
                self.st.vol[c],
                self.st.eta[c],
                self.st.eta_prev[c],
                self.src[c],
            ];
        }
        Ok(())
    }

    fn scatter_faces(&mut self, idx: &[u32], val: &[[f64; 2]]) -> Result<(), Mode2Error> {
        for (&f, v) in idx.iter().zip(val) {
            let w = &mut self.fw[f as usize];
            w[5] = v[0];
            w[4] = v[1];
        }
        Ok(())
    }

    #[allow(clippy::needless_range_loop)]
    fn finish(&mut self, dt: f64) -> Result<FinishOut, Mode2Error> {
        let Self {
            mesh,
            cfg,
            st,
            src,
            imposed,
            fw,
            ok,
            lim,
            upd,
            fin,
            flags,
            ..
        } = self;
        let t = cfg.threads;
        let mut out = FinishOut::default();
        {
            let v = View {
                m: mesh,
                c: cfg,
                dt,
                vol: &st.vol,
                eta: &st.eta,
                s_area: &st.s_area,
                u: &st.u,
                qlag: &st.qlag,
                src,
            };
            let fw = &*fw;
            par_fill(ok, t, |i| k_limit_a(&v, fw, i));
            let ok = &*ok;
            par_fill(lim, t, |i| k_limit_b(&v, fw, ok, i));
            let lim = &*lim;
            par_fill(upd, t, |i| k_update(&v, fw, ok, lim, imposed, i));
            par_fill(fin, t, |f| k_finish(&v, fw, lim, f));
            for &f in &mesh.bfaces {
                out.boundary_in += boundary_gain(&v, fw, lim, f as usize);
            }
            for c in 0..mesh.nc {
                out.limited += u64::from(lim[c][1] < 1.0);
            }
        }
        for c in 0..mesh.nc {
            st.eta_prev[c] = st.eta[c];
            st.vol[c] = upd[c][0];
            st.eta[c] = upd[c][1];
            st.s_area[c] = upd[c][2];
        }
        for f in 0..mesh.nf {
            st.u[f] = fin[f][0];
            st.qlag[f] = fin[f][1];
            if out.rate_max < fin[f][2] {
                out.rate_max = fin[f][2];
            }
        }
        if cfg.semi {
            for c in 0..mesh.nc {
                st.flags[c] = flags[c] & FLAG_BACKBONE;
            }
        }
        Ok(out)
    }

    fn probe_rate(&mut self) -> Result<f64, Mode2Error> {
        self.faces(0.0);
        let mut rate = 0.0;
        for f in 0..self.mesh.nf {
            let w = &self.fw[f];
            let au = if w[4] < 0.0 { -w[4] } else { w[4] };
            let cel = (self.cfg.gravity * w[1] / self.mesh.width[f]).sqrt();
            let r = (au + cel) * self.mesh.inv_dist[f];
            if rate < r {
                rate = r;
            }
        }
        Ok(rate)
    }

    fn set_source(&mut self, src: &[f64]) -> Result<(), Mode2Error> {
        if src.len() != self.mesh.nc || src.iter().any(|s| !(*s >= 0.0 && s.is_finite())) {
            return Err(Mode2Error::Input(
                "a source must be one finite rate per cell, not negative".into(),
            ));
        }
        self.src.copy_from_slice(src);
        Ok(())
    }

    fn set_imposed(&mut self, vals: &[[f64; 3]]) -> Result<(), Mode2Error> {
        if vals.len() != self.imposed.len() {
            return Err(Mode2Error::Input(
                "imposed values do not fit the imposed cells".into(),
            ));
        }
        self.imposed.copy_from_slice(vals);
        Ok(())
    }

    fn read_state(&mut self, st: &mut State) -> Result<(), Mode2Error> {
        st.clone_from(&self.st);
        Ok(())
    }

    fn write_state(&mut self, st: &State) -> Result<(), Mode2Error> {
        fits(&self.mesh, st)?;
        self.st.clone_from(st);
        Ok(())
    }
}
