//! What a Mode 2 engine is told to do, and what it carries from step to step.

use crate::kernels::{cell_forward, cell_inverse};
use crate::mesh::Mesh;
use crate::quarantine::{Mode2Error, PercolationGuard, PhysicsMode, UnqualifiedMode2Token};

/// The scheme of one engine. [`Config::new`] gives the two shipped presets; the switches exist so
/// that a test can take one ingredient away.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub mode: PhysicsMode,
    pub gravity: f64,
    /// Pressure as the thrust difference on the face table (`swe-hll-tsg`) instead of the stage
    /// difference at the HEC-RAS face stage (`swe-sx`).
    pub thrust: bool,
    /// Mass flux by the HLL donor split instead of area times velocity.
    pub hll: bool,
    /// Tilted-surface reconstruction where the mesh has bed slopes.
    pub tilt: bool,
    /// Conservative upwind momentum advection.
    pub advect: bool,
    /// Weighted-edge selection of implicit faces and micro-island solves (`swe-sx`).
    pub semi: bool,
    /// Strict slack of the charge bound.
    pub eps: f64,
    /// A cell joins the backbone above this share of its charge budget ...
    pub r_hi: f64,
    /// ... and leaves it only below this one.
    pub r_lo: f64,
    /// The centred damping `C_n` of a face whose cell just switched, as a multiple of its weight.
    pub c_scale: f64,
    /// Damp every cell between the two shares as well, not only those that just switched.
    pub band_lo: bool,
    /// A moving face is charged `(1 + min(Fr, cap))^2` times its wave weight.
    pub froude_cap: f64,
    /// Worker threads of the CPU engine. The result does not depend on it.
    pub threads: usize,
    /// The largest dense core an island may leave.
    pub core_max: usize,
    pub newton_max: usize,
    pub guard: PercolationGuard,
}

impl Config {
    /// The preset of the physics the token was given for.
    pub fn new(token: &UnqualifiedMode2Token, gravity: f64) -> Self {
        let mode = token.mode();
        let explicit = mode == PhysicsMode::SweHllTsg;
        Self {
            mode,
            gravity,
            thrust: explicit,
            hll: explicit,
            tilt: explicit,
            advect: true,
            semi: !explicit,
            eps: 0.005,
            r_hi: 0.9,
            r_lo: 0.6,
            c_scale: 1.0,
            band_lo: false,
            froude_cap: 10.0,
            threads: 1,
            core_max: 256,
            newton_max: 60,
            guard: PercolationGuard::default(),
        }
    }

    pub fn check(&self) -> Result<(), Mode2Error> {
        let ok = self.gravity > 0.0
            && self.gravity.is_finite()
            && (0.0..0.5).contains(&self.eps)
            && self.r_lo > 0.0
            && self.r_lo <= self.r_hi
            && self.r_hi <= 1.0
            && self.c_scale >= 0.0
            && self.froude_cap >= 0.0
            && self.threads >= 1;
        if ok {
            Ok(())
        } else {
            Err(Mode2Error::Input(format!(
                "the Mode 2 configuration is out of range: {self:?}"
            )))
        }
    }
}

/// The state of a run. Volumes are what is conserved; stages follow from them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct State {
    pub vol: Vec<f64>,
    pub eta: Vec<f64>,
    /// Stages one step back (for the centred damping).
    pub eta_prev: Vec<f64>,
    /// Storage slope `dV/dz` at the stage.
    pub s_area: Vec<f64>,
    /// Face-normal velocity, positive from `a` to `b`.
    pub u: Vec<f64>,
    /// The mass flux the last step moved through each face, after its limiter.
    pub qlag: Vec<f64>,
    /// Backbone flag of each cell.
    pub flags: Vec<u8>,
    pub step: u64,
    pub time: f64,
}

impl State {
    /// A state at the given stages and face velocities, with the mass flux the velocities carry
    /// through the faces' areas (`area[f]`, zero for a still start).
    #[allow(clippy::needless_range_loop)]
    pub fn from_stage(
        mesh: &Mesh,
        eta: &[f64],
        u: &[f64],
        area: Option<&[f64]>,
    ) -> Result<Self, Mode2Error> {
        if eta.len() != mesh.nc || u.len() != mesh.nf {
            return Err(Mode2Error::Input(
                "the initial state does not fit the mesh".into(),
            ));
        }
        let mut st = Self {
            vol: vec![0.0; mesh.nc],
            eta: vec![0.0; mesh.nc],
            eta_prev: vec![0.0; mesh.nc],
            s_area: vec![0.0; mesh.nc],
            u: u.to_vec(),
            qlag: vec![0.0; mesh.nf],
            flags: vec![0; mesh.nc],
            step: 0,
            time: 0.0,
        };
        for c in 0..mesh.nc {
            if !eta[c].is_finite() {
                return Err(Mode2Error::Input(format!(
                    "the initial stage of cell {c} is {}",
                    eta[c]
                )));
            }
            let (z, v) = mesh.cell_table(c);
            let (vol, slope) = cell_forward(z, v, mesh.surf[c], eta[c]);
            st.vol[c] = vol;
            st.s_area[c] = slope;
            // A dry cell stands at the level it starts to fill from, whatever stage was given.
            st.eta[c] = if vol > 0.0 {
                eta[c]
            } else {
                cell_inverse(z, v, mesh.surf[c], 0.0).0
            };
            st.eta_prev[c] = st.eta[c];
        }
        if let Some(area) = area {
            for f in 0..mesh.nf {
                st.qlag[f] = area[f] * u[f];
            }
        }
        Ok(st)
    }

    /// Volume held by the cells the engine updates, summed in cell order.
    pub fn volume(&self, mesh: &Mesh) -> f64 {
        let mut sum = 0.0;
        for c in 0..mesh.nc {
            if mesh.imp_index[c] < 0 {
                sum += self.vol[c];
            }
        }
        sum
    }

    /// Writes the arrays of the state as they are in memory: little-endian doubles (volumes,
    /// stages, previous stages, storage slopes, face velocities, face fluxes), then the flag
    /// bytes. Two runs ended on the same bits exactly when their files have the same digest.
    pub fn write_raw(&self, path: &std::path::Path) -> std::io::Result<()> {
        use std::io::Write;
        let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
        for array in [
            &self.vol,
            &self.eta,
            &self.eta_prev,
            &self.s_area,
            &self.u,
            &self.qlag,
        ] {
            for v in array {
                out.write_all(&v.to_le_bytes())?;
            }
        }
        out.write_all(&self.flags)?;
        out.flush()
    }
}
