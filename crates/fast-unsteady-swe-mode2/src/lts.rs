//! Conservative local time stepping (LTS) for `swe-sx` without micro-islands.
//!
//! Cells and faces carry a level `L`; a level-`L` element steps with `2^L` times the base step. The
//! rules are the published ones of HEC-RAS 2025 (after Sanders 2008) for a staggered
//! forward-backward scheme:
//!
//! ```text
//!   1/dt_i = 1/dt_vol + 1/dt_wave + 1/dt_diff      (dt_diff only with eddy viscosity)
//!   L0 cell = floor(log2(f_cfl dt_i / dt_base)), clamped to 0..=l_max
//!   L1 face = min of its two L0     L2 cell = min of its faces' L1
//!   L3 face = min of its two L2     L4 cell = min of its faces' L3
//! ```
//!
//! Fluxes run at L1 and volumes at L2 (`halo = 1`), or at L3 and L4 (`halo = 2`). Either pair keeps
//! `L_cell <= L_face` on every face, so while a face holds its flux `q` for `2^L_face` base steps both
//! cells integrate that same `q` over the same time, and what one loses the other gains. The donor
//! limiter can change the share `phi` of `q` that moves from one step of the donor to the next:
//!
//! * a donor at the acceptor's level or above fixes `phi` for at least the acceptor's whole step, and
//!   `dt * (phi * q)` scales exactly with a power of two, so the acceptor adds up the same volume;
//! * a donor below the acceptor's level adds each volume it lets go to `acc` of the face, and the
//!   acceptor takes that sum at the end of its step.
//!
//! A period of `2^l_max` base steps is a whole number of microseconds, and time is kept as that
//! integer; the place of a base step in its period is an integer too, so no clock drifts. Level lists
//! are rebuilt once per period. The same pass checks the steps just taken against the limits of the
//! state they led to; when a wave ran into a cell that stepped too coarsely, the period is rolled
//! back and repeated.
//!
//! This file is the control, shared by the CPU engine ([`crate::lts_cpu`]) and the CUDA engine
//! ([`crate::lts_gpu`]): both take every decision from the same host code. A driver marches one or
//! more storms over one mesh; each storm has its own clock, step and levels, and gives the bits it
//! gives when it runs alone.

use std::time::Instant;

use crate::config::State;
use crate::drd::{Clusters, DrdConfig};
use crate::drive::Control;
use crate::mesh::{FaceTable, Mesh};
use crate::quarantine::{Mode2Error, Mode2Provenance, PhysicsMode, UnqualifiedMode2Token};
use crate::structures::{DriveEnds, Opening};

/// Levels an engine can hold: `l_max` is at most one less.
pub const LEVELS_MAX: usize = 7;
/// Stands for "no limit" on a cell's step.
pub const NO_LIMIT: f64 = 1.0e30;

/// At or below this fraction of the film volume (storage slope times film depth), use
/// the empty-cell step limit. A donor can retain roundoff while its faces still carry
/// outflow, which would otherwise collapse the base step. Keep in sync with CUDA BodyLimit.
pub(crate) const DRY_FILM_FRACTION: f64 = 1.0e-6;

/// How the levels are chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stepping {
    /// Every cell and face at level 0: the global explicit scheme.
    Global,
    /// Level 0 wherever there is water or an open face, the top level elsewhere: the global explicit
    /// scheme that skips dry ground.
    GlobalWet,
    /// Local time steps.
    Local,
}

impl Stepping {
    pub fn name(self) -> &'static str {
        match self {
            Self::Global => "global",
            Self::GlobalWet => "global-wet",
            Self::Local => "lts",
        }
    }
}

/// Eddy viscosity: `nu = D u* h + (Cs dx)^2 |S|` on every face, with
/// `D = longitudinal cos^2 + transverse sin^2` of the angle between the velocity and the face
/// normal, and the flux `nu A (du/dn)` taken from one cell and given to the other.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Eddy {
    pub longitudinal: f64,
    pub transverse: f64,
    pub smagorinsky: f64,
}

impl Eddy {
    /// Without a coefficient there is nothing to compute.
    pub fn some(self) -> Option<Self> {
        (self.longitudinal > 0.0 || self.transverse > 0.0 || self.smagorinsky > 0.0).then_some(self)
    }
}

/// What an LTS engine is told to do.
#[derive(Debug, Clone, PartialEq)]
pub struct LtsConfig {
    pub gravity: f64,
    pub advect: bool,
    /// `None`: no kernel of the eddy viscosity runs.
    pub eddy: Option<Eddy>,
    pub stepping: Stepping,
    pub l_max: usize,
    /// 1: fluxes at L1, volumes at L2. 2: fluxes at L3, volumes at L4.
    pub halo: u8,
    /// Rings of neighbours a level is spread over before the halo rule. A front crosses about one
    /// cell per step of the cells behind it, so several between two rebuilds: without rings it runs
    /// into cells that were given long steps while they were calm. On Stoker's dam break the bore
    /// is then 1 % to 5 % slow on every mesh; with four rings it is as fast as on global steps.
    pub rings: u8,
    /// Rings grow only from the cells of a front: ones whose water would deepen a neighbour by more
    /// than this share of what it holds (and by more than the film). 0: from every cell.
    /// On the dam break 0.05 is as good as every cell; with 0.5 the finest mesh is 0.9 % slow.
    pub front: f64,
    /// Share of the step limit a cell may use.
    pub f_cfl: f64,
    /// Run an area with structures or breaches at one to three levels and an `f_cfl` of
    /// [`UNSTABLE_CFL`] or more all the same, for research into that instability
    /// (see [`check_driven`](Self::check_driven)).
    pub accept_unstable_levels: bool,
    /// Depth of the film a cell may drain within one step: `dt_vol = (V + S film) / outflow`. The
    /// donor limiter, not the step, keeps volumes from going below zero, so a film that empties
    /// mid-step loses accuracy in the film and nothing else. With 0 a cell the limiter has just
    /// drained to its last bits, water still moving on its faces, would stop the clock.
    pub film: f64,
    /// Rounds of `2^l_max` base steps between two rebuilds.
    pub reuse: u32,
    /// Leave out cells and faces that cannot change before the next rebuild.
    pub skip_idle: bool,
    /// Longest time between two rebuilds.
    pub period_max_us: u64,
    /// Take periods of this length whatever the limits say (tests).
    pub fixed_period_us: Option<u64>,
    /// Roll back when a cell stepped further than this multiple of its limit in the state the period
    /// ended in (0: never), if it holds more than the film spread over its plan area. A sliver under
    /// a metre of water that overruns goes unstable and stays so. A cell with less in it cannot do
    /// harm, the limiter keeps its volume from going below zero, and on a large mesh under rain
    /// there is one in nearly every period: those are counted and not repeated.
    /// A cell that goes unstable overshoots by far, so any ratio from 1.5 to 4 catches the sliver;
    /// at 3 the large meshes repeat a tenth of the periods they repeat at 1.5 or fewer.
    pub guard_ratio: f64,
    /// Roll back when a stage ends this far above every stage around it at the period's start
    /// (0: never). A bore that crosses more than one cell in a period does that rightly.
    pub guard_jump: f64,
    /// Repeats of one period before a step that is only too coarse is let through.
    pub retries_max: u32,
    pub drd: Option<DrdConfig>,
    /// Worker threads of the CPU engine. The result does not depend on it.
    pub threads: usize,
}

/// The share of the step limit from which few levels are refused on a driven area.
pub const UNSTABLE_CFL: f64 = 0.7;

impl LtsConfig {
    /// Five levels at 0.7 of the step limit: what the command line runs and what was graded.
    pub fn new(gravity: f64) -> Self {
        Self {
            gravity,
            advect: true,
            eddy: None,
            stepping: Stepping::Local,
            l_max: 5,
            halo: 1,
            rings: 4,
            front: 0.05,
            f_cfl: 0.7,
            accept_unstable_levels: false,
            // a hundredth of a foot
            film: if gravity > 20.0 { 0.01 } else { 0.003_048 },
            reuse: 1,
            skip_idle: true,
            period_max_us: 60_000_000,
            fixed_period_us: None,
            guard_ratio: 3.0,
            // a metre
            guard_jump: if gravity > 20.0 { 3.280_84 } else { 1.0 },
            retries_max: 4,
            drd: None,
            threads: 1,
        }
    }

    pub fn check(&self) -> Result<(), Mode2Error> {
        let ok = self.gravity > 0.0
            && self.gravity.is_finite()
            && self.l_max < LEVELS_MAX
            && (self.halo == 1 || self.halo == 2)
            && self.f_cfl > 0.0
            && self.f_cfl <= 1.0
            && self.film >= 0.0
            && self.front >= 0.0
            && self.film.is_finite()
            && (1..=1024).contains(&self.reuse)
            && self.period_max_us > 0
            && self.fixed_period_us != Some(0)
            && self.guard_ratio >= 0.0
            && self.guard_jump >= 0.0
            && self.eddy.is_none_or(|e| {
                [e.longitudinal, e.transverse, e.smagorinsky]
                    .iter()
                    .all(|c| *c >= 0.0 && *c <= 100.0)
            })
            && self.threads >= 1;
        if ok {
            Ok(())
        } else {
            Err(Mode2Error::Input(format!(
                "the LTS configuration is out of range: {self:?}"
            )))
        }
    }

    /// Refuses the levels that are known to go unstable where structures or breaches drive the area.
    ///
    /// BaldEagle p01, 72 h, local steps with `l_max` 3 and `f_cfl` 0.7: between hour 66 and hour 67
    /// the RMS stage gap to `l_max` 5 in the deep channel (431 cells) grew from 0.010858 ft to
    /// 0.430331 ft, 39.6 times, as a ripple from cell to cell up to 2.29 ft high. No guard objected
    /// and the volume closed to 1.1e-13. `l_max` 4 and 5 and global steps stay clean at 0.7, `l_max`
    /// 3 does at 0.5. One and two levels were not run on that event and are held to the same rule.
    pub fn check_driven(&self) -> Result<(), Mode2Error> {
        if self.stepping != Stepping::Local
            || !(1..=3).contains(&self.l_max)
            || self.f_cfl < UNSTABLE_CFL
            || self.accept_unstable_levels
        {
            return Ok(());
        }
        Err(Mode2Error::Input(format!(
            "local steps with l_max {} and f_cfl {} on an area with structures or breaches: l_max 3 \
             at 0.7 went unstable on BaldEagle p01 after 66 h (stage error up 39.6 times in one \
             hour, 2.3 ft at worst). Use l_max 4 or 5, an f_cfl of 0.5, or global steps; \
             accept_unstable_levels runs it all the same",
            self.l_max, self.f_cfl
        )))
    }

    /// Base steps between two rebuilds.
    pub fn substeps(&self) -> u32 {
        self.reuse << self.l_max
    }
}

/// Counts and sums of one storm over a run.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LtsTotals {
    /// Periods that advanced the state, and their base steps.
    pub periods: u64,
    pub substeps: u64,
    /// Periods undone and repeated: because a cell stepped past its limit, because a stage jumped,
    /// because a volume was negative or not a number.
    pub rollbacks: u64,
    pub rollbacks_ratio: u64,
    pub rollbacks_jump: u64,
    pub rollbacks_bad: u64,
    /// Cells with no more than a film in them that had stepped past their limit, summed over the
    /// periods that stand.
    pub thin_overruns: u64,
    /// Periods let through although the guard still objected after `retries_max` repeats.
    pub let_through: u64,
    /// Cell and face steps computed, repeats included.
    pub cell_updates: u64,
    pub face_updates: u64,
    /// Cells redistributed, summed over periods.
    pub drd_cells: u64,
    /// The base step, smallest and largest, in microseconds.
    pub base_min_us: f64,
    pub base_max_us: f64,
    /// Volume the sources brought in.
    pub source_in: f64,
}

/// Counters an engine keeps beside its state.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Tallies {
    /// Volume that came in through the boundary faces.
    pub boundary_in: f64,
    /// Cell steps whose outflow the limiter cut.
    pub limited: u64,
    /// Cluster steps whose redistribution was cut to keep a volume from going below zero.
    pub drd_cut: u64,
}

/// A sum that keeps what each addition rounds away (Neumaier).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Exact {
    sum: f64,
    rest: f64,
}

impl Exact {
    pub fn add(&mut self, x: f64) {
        let t = self.sum + x;
        self.rest += if self.sum.abs() >= x.abs() {
            (self.sum - t) + x
        } else {
            (x - t) + self.sum
        };
        self.sum = t;
    }

    pub fn value(self) -> f64 {
        self.sum + self.rest
    }

    /// The sum as rounded, and what it lost.
    pub fn parts(self) -> [f64; 2] {
        [self.sum, self.rest]
    }

    pub fn of(values: impl IntoIterator<Item = f64>) -> f64 {
        let mut s = Self::default();
        values.into_iter().for_each(|x| s.add(x));
        s.value()
    }
}

/// Volume of the updated cells, without the rounding of a plain sum.
pub fn exact_volume(mesh: &Mesh, vol: &[f64]) -> f64 {
    Exact::of(
        (0..mesh.nc)
            .filter(|&c| mesh.imp_index[c] < 0)
            .map(|c| vol[c]),
    )
}

/// A place for the boundary gain of every updated cell next to an imposed one: the place of each
/// cell (or -1) and how many there are.
pub fn boundary_slots(mesh: &Mesh) -> (Vec<i32>, usize) {
    let mut slot = vec![-1i32; mesh.nc];
    let mut n = 0;
    for &f in &mesh.bfaces {
        for c in [mesh.ca[f as usize] as usize, mesh.cb[f as usize] as usize] {
            if mesh.imp_index[c] < 0 && slot[c] < 0 {
                slot[c] = n;
                n += 1;
            }
        }
    }
    (slot, n as usize)
}

/// Length of the next period in microseconds: `substeps` steps of at most `dt_min` seconds, not past
/// the end of the window, and without leaving a sliver of a period behind.
pub fn period_us(dt_min: f64, substeps: u32, cap_us: u64, left_us: u64) -> u64 {
    let want = dt_min * substeps as f64 * 1.0e6;
    let full = if want < cap_us as f64 {
        (want as u64).max(1)
    } else {
        cap_us
    };
    if left_us <= full {
        left_us
    } else if left_us < 2 * full {
        left_us.div_ceil(2)
    } else {
        full
    }
}

/// The highest level that starts a step at base step `m` of a period.
#[inline(always)]
pub fn level_at(m: u32, l_max: usize) -> usize {
    if m == 0 {
        l_max
    } else {
        (m.trailing_zeros() as usize).min(l_max)
    }
}

/// The next period of one storm.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Plan {
    /// False: the storm sits this round out.
    pub active: bool,
    /// Where the window stands and how long the period is.
    pub t_us: u64,
    pub us: u64,
    pub f_cfl: f64,
    /// Seconds of a step at each level.
    pub dtl: [f64; LEVELS_MAX],
}

impl Default for Plan {
    fn default() -> Self {
        Self {
            active: false,
            t_us: 0,
            us: 0,
            f_cfl: 0.0,
            dtl: [0.0; LEVELS_MAX],
        }
    }
}

/// What a look at the state found.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Look {
    /// The smallest step limit.
    pub least: f64,
    /// Cells that had stepped past their limit; stages above everything around them; volumes that
    /// are negative or not a number.
    pub ratio: u64,
    pub jump: u64,
    pub bad: u64,
    /// Cells past their limit with no more than a film in them.
    pub thin: u64,
}

impl Default for Look {
    fn default() -> Self {
        Self {
            least: NO_LIMIT,
            ratio: 0,
            jump: 0,
            bad: 0,
            thin: 0,
        }
    }
}

/// Cells and faces that step in a period, by level.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Census {
    pub cells: [u64; LEVELS_MAX],
    pub faces: [u64; LEVELS_MAX],
}

/// The kernels of an LTS march. Storms are numbered; a mask names the ones a call is about.
pub trait LtsBackend {
    fn name(&self) -> &'static str;
    fn storms(&self) -> usize;
    /// The forcing of the next window: the imposed stages go linearly from `e0` to `e1` over
    /// `span_us`, and every cell takes in `src` (volume per time).
    fn set_window(
        &mut self,
        storm: usize,
        span_us: u64,
        e0: &[f64],
        e1: &[f64],
        src: &[f64],
    ) -> Result<(), Mode2Error>;
    /// The flows of the special faces and the gate openings at the two ends of the window
    /// ([`crate::drive`]).
    fn set_drive(&mut self, _storm: usize, _ends: &DriveEnds) -> Result<(), Mode2Error> {
        Err(no_drive())
    }
    /// The breach opening of every structure at a storage area over the next period.
    fn set_breach(&mut self, _openings: &[Opening]) -> Result<(), Mode2Error> {
        Err(no_drive())
    }
    /// New tables and crests for some faces; each fits the rows its face has.
    fn set_faces(&mut self, _faces: &[(u32, FaceTable)]) -> Result<(), Mode2Error> {
        Err(no_drive())
    }
    /// The open area of every face and the step limit of every cell as the state stands. With
    /// `judge` the plans of the period that led there, to grade its steps by.
    fn look(
        &mut self,
        mask: &[bool],
        judge: Option<&[Plan]>,
        out: &mut [Look],
    ) -> Result<(), Mode2Error>;
    /// Takes the limits of the last look as the ones to step by.
    fn keep(&mut self, mask: &[bool]) -> Result<(), Mode2Error>;
    /// Holds every cell to the stricter of the limits kept and the last look's; the smallest limit
    /// goes to `least`.
    fn tighten(&mut self, mask: &[bool], least: &mut [f64]) -> Result<(), Mode2Error>;
    /// Remembers the state, and goes back to it.
    fn save(&mut self, mask: &[bool]) -> Result<(), Mode2Error>;
    fn restore(&mut self, mask: &[bool]) -> Result<(), Mode2Error>;
    /// Levels and lists of the next period.
    fn assign(&mut self, plans: &[Plan], out: &mut [Census]) -> Result<(), Mode2Error>;
    /// The base steps of the period.
    fn run(&mut self, plans: &[Plan]) -> Result<(), Mode2Error>;
    /// The kept limits of every cell; `[volume, storage slope]` of the named cells; `[A/d, A u]` of
    /// the named faces. For the choice of the cells to redistribute.
    fn read_limits(&mut self, storm: usize, out: &mut [f64]) -> Result<(), Mode2Error>;
    fn peek_cells(&mut self, storm: usize, idx: &[u32]) -> Result<Vec<[f64; 2]>, Mode2Error>;
    fn peek_faces(&mut self, storm: usize, idx: &[u32]) -> Result<Vec<[f64; 2]>, Mode2Error>;
    /// The clusters of the next period, and the limits the redistribution gives their cells.
    fn set_clusters(
        &mut self,
        storm: usize,
        clusters: &Clusters,
        limits: &[(u32, f64)],
    ) -> Result<(), Mode2Error>;
    fn read_state(&mut self, storm: usize, st: &mut State) -> Result<(), Mode2Error>;
    fn read_levels(
        &mut self,
        storm: usize,
        cells: &mut [u8],
        faces: &mut [u8],
    ) -> Result<(), Mode2Error>;
    fn tallies(&mut self, storm: usize) -> Result<Tallies, Mode2Error>;
    /// Starts (or stops) timing every kernel, where the engine can.
    fn profile(&mut self, _on: bool) -> Result<(), Mode2Error> {
        Ok(())
    }
    /// What the engine has to say about itself, for a record.
    fn detail(&mut self) -> Result<serde_json::Value, Mode2Error> {
        Ok(serde_json::Value::Null)
    }
    /// Waits until everything launched has run.
    fn sync(&mut self) -> Result<(), Mode2Error> {
        Ok(())
    }
}

fn no_drive() -> Mode2Error {
    Mode2Error::Input("this engine runs no boundary lines, structures or breaches".into())
}

/// Where a storm stands.
#[derive(Debug, Clone, Copy)]
struct Storm {
    t_us: u64,
    span_us: u64,
    src_sum: f64,
    source: Exact,
    least: f64,
    tries: u32,
    share: f64,
    drd_now: usize,
}

/// Seconds the host spent in each part of a march, up to the point where the device was done with
/// it when `timed` is set.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LtsSeconds {
    pub steps: f64,
    pub look: f64,
    pub assign: f64,
    pub save: f64,
    pub drd: f64,
}

/// The arrays a `Topology` borrows.
type Faces = (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>, Vec<bool>);

/// Marches storms over one mesh.
pub struct LtsDriver<B: LtsBackend> {
    pub be: B,
    cfg: LtsConfig,
    updated: Vec<bool>,
    cell_faces: Faces,
    storms: Vec<Storm>,
    totals: Vec<LtsTotals>,
    provenance: Mode2Provenance,
    /// Wait for the device after every part, so that `seconds` tells them apart (slower).
    pub timed: bool,
    pub seconds: LtsSeconds,
    /// Levels of the last period of each storm.
    pub census: Vec<Census>,
    /// Stop a march at the first rebuild after this instant (its window is then not finished).
    pub deadline: Option<Instant>,
    /// Every period tried, up to `log_max` of them.
    pub log: Vec<PeriodLog>,
    pub log_max: usize,
    /// The breaches, for a run that has some.
    control: Option<Control>,
}

/// One period as it was tried.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PeriodLog {
    pub storm: usize,
    pub t_us: u64,
    pub us: u64,
    /// Cells that step, and cell steps taken.
    pub cells: u64,
    pub updates: u64,
    pub look: Look,
    pub stood: bool,
}

impl<B: LtsBackend> LtsDriver<B> {
    pub fn new(
        token: &UnqualifiedMode2Token,
        mesh: &Mesh,
        cfg: LtsConfig,
        be: B,
    ) -> Result<Self, Mode2Error> {
        cfg.check()?;
        if token.mode() != PhysicsMode::SweSx {
            return Err(Mode2Error::Input(
                "local time stepping runs swe-sx only".into(),
            ));
        }
        let n = be.storms();
        if cfg.drd.is_some() && n != 1 {
            return Err(Mode2Error::Input(
                "delta redistribution runs one storm at a time".into(),
            ));
        }
        let updated: Vec<bool> = mesh.imp_index.iter().map(|&i| i < 0).collect();
        let cell_faces = if cfg.drd.is_some() {
            (
                mesh.cf_ptr.clone(),
                mesh.cf_face.clone(),
                mesh.ca.clone(),
                mesh.cb.clone(),
                updated.clone(),
            )
        } else {
            Default::default()
        };
        Ok(Self {
            provenance: Mode2Provenance::new(token, be.name()),
            be,
            cfg,
            updated,
            cell_faces,
            storms: vec![
                Storm {
                    t_us: 0,
                    span_us: 0,
                    src_sum: 0.0,
                    source: Exact::default(),
                    least: NO_LIMIT,
                    tries: 0,
                    share: 1.0,
                    drd_now: 0,
                };
                n
            ],
            totals: vec![
                LtsTotals {
                    base_min_us: f64::INFINITY,
                    ..LtsTotals::default()
                };
                n
            ],
            timed: false,
            seconds: LtsSeconds::default(),
            census: vec![Census::default(); n],
            deadline: None,
            log: Vec::new(),
            log_max: 0,
            control: None,
        })
    }

    /// Gives the driver the breaches to grow. One storm at a time: the storms share the mesh.
    pub fn attach(&mut self, control: Control) -> Result<(), Mode2Error> {
        if self.storms.len() != 1 {
            return Err(Mode2Error::Input(
                "a mesh with a breach runs one storm at a time".into(),
            ));
        }
        self.cfg.check_driven()?;
        self.control = Some(control);
        Ok(())
    }

    pub fn control(&mut self) -> Option<&mut Control> {
        self.control.as_mut()
    }

    /// Cuts the openings the last period ended with into the mesh, and takes the limits of the state
    /// on the mesh as it is then.
    fn cut(&mut self, looks: &mut [Look]) -> Result<(), Mode2Error> {
        let Some(control) = &mut self.control else {
            return Ok(());
        };
        let faces = control.cuts()?;
        if !faces.is_empty() {
            self.be.set_faces(&faces)?;
            self.be.look(&[true], None, looks)?;
            self.be.keep(&[true])?;
            self.storms[0].least = looks[0].least;
        }
        Ok(())
    }

    pub fn config(&self) -> &LtsConfig {
        &self.cfg
    }

    pub fn provenance(&self) -> &Mode2Provenance {
        &self.provenance
    }

    /// Seconds of its window a storm has behind it.
    pub fn reached(&self, storm: usize) -> f64 {
        self.storms[storm].t_us as f64 * 1.0e-6
    }

    pub fn totals(&self, storm: usize) -> LtsTotals {
        let mut t = self.totals[storm];
        t.source_in = self.storms[storm].source.value();
        t
    }

    pub fn state(&mut self, storm: usize) -> Result<State, Mode2Error> {
        let mut st = State::default();
        self.be.read_state(storm, &mut st)?;
        st.step = self.totals[storm].substeps;
        Ok(st)
    }

    /// The forcing of a storm's next window (see [`LtsBackend::set_window`]).
    pub fn set_window(
        &mut self,
        storm: usize,
        span_us: u64,
        e0: &[f64],
        e1: &[f64],
        src: &[f64],
    ) -> Result<(), Mode2Error> {
        if src.len() != self.updated.len() || src.iter().any(|s| !(*s >= 0.0 && s.is_finite())) {
            return Err(Mode2Error::Input(
                "a source must be one finite rate per cell, not negative".into(),
            ));
        }
        self.be.set_window(storm, span_us, e0, e1, src)?;
        let s = &mut self.storms[storm];
        s.t_us = 0;
        s.span_us = span_us;
        s.src_sum = Exact::of(
            src.iter()
                .zip(&self.updated)
                .filter(|(_, u)| **u)
                .map(|(v, _)| *v),
        );
        Ok(())
    }

    fn mark(
        &mut self,
        from: Instant,
        part: fn(&mut LtsSeconds) -> &mut f64,
    ) -> Result<(), Mode2Error> {
        if self.timed {
            self.be.sync()?;
        }
        *part(&mut self.seconds) += from.elapsed().as_secs_f64();
        Ok(())
    }

    /// Marches every storm to the end of its window.
    pub fn march(&mut self) -> Result<(), Mode2Error> {
        let n = self.storms.len();
        let mut looks = vec![Look::default(); n];
        let mut plans = vec![Plan::default(); n];
        let running: Vec<bool> = self.storms.iter().map(|s| s.t_us < s.span_us).collect();
        if !running.contains(&true) {
            return Ok(());
        }
        let clock = Instant::now();
        self.be.look(&running, None, &mut looks)?;
        self.be.keep(&running)?;
        self.mark(clock, |s| &mut s.look)?;
        for (s, l) in self.storms.iter_mut().zip(&looks) {
            s.least = l.least;
            s.tries = 0;
            s.share = 1.0;
        }
        let mut fresh = running;
        loop {
            let active: Vec<bool> = self.storms.iter().map(|s| s.t_us < s.span_us).collect();
            if !active.contains(&true) || self.deadline.is_some_and(|d| Instant::now() >= d) {
                return self.be.sync();
            }
            let clock = Instant::now();
            if fresh.contains(&true) {
                self.cut(&mut looks)?;
                self.be.save(&fresh)?;
            }
            self.mark(clock, |s| &mut s.save)?;
            if self.cfg.drd.is_some() {
                let clock = Instant::now();
                self.redistribute()?;
                self.mark(clock, |s| &mut s.drd)?;
            }
            let steps = self.cfg.substeps();
            let cap = self.control.as_ref().map_or(u64::MAX, Control::cap_us);
            let cap = cap.min(self.cfg.period_max_us);
            for ((p, s), &on) in plans.iter_mut().zip(&self.storms).zip(&active) {
                p.active = on;
                if !on {
                    continue;
                }
                let mut left = s.span_us - s.t_us;
                if let Some(c) = &self.control {
                    left = left.min(c.wait_us(s.t_us));
                }
                p.f_cfl = self.cfg.f_cfl * s.share;
                p.t_us = s.t_us;
                p.us = match self.cfg.fixed_period_us {
                    Some(us) => us.min(left),
                    None => period_us(p.f_cfl * s.least, steps, cap, left),
                };
                let base = p.us as f64 * 1.0e-6 / f64::from(steps);
                for (l, d) in p.dtl.iter_mut().enumerate() {
                    *d = base * (1u64 << l) as f64;
                }
            }
            let clock = Instant::now();
            if let Some(control) = &mut self.control {
                let held = self.be.peek_cells(0, control.head_cells())?;
                let openings = control.try_period(plans[0].t_us, plans[0].us, &held);
                if !openings.is_empty() {
                    self.be.set_breach(&openings)?;
                }
            }
            self.be.assign(&plans, &mut self.census)?;
            self.mark(clock, |s| &mut s.assign)?;
            let clock = Instant::now();
            self.be.run(&plans)?;
            self.mark(clock, |s| &mut s.steps)?;
            let clock = Instant::now();
            self.be.look(&active, Some(&plans), &mut looks)?;
            self.mark(clock, |s| &mut s.look)?;
            // Who stands, who goes back.
            let mut stand = vec![false; n];
            let mut again = vec![false; n];
            for k in 0..n {
                if !active[k] {
                    continue;
                }
                let (s, t, l, p) = (
                    &mut self.storms[k],
                    &mut self.totals[k],
                    &looks[k],
                    &plans[k],
                );
                let (mut updates, c) = (0, &self.census[k]);
                for l in 0..=self.cfg.l_max {
                    let times = u64::from(steps >> l);
                    updates += c.cells[l] * times;
                    t.face_updates += c.faces[l] * times;
                }
                t.cell_updates += updates;
                let soft = l.ratio + l.jump > 0;
                if self.log.len() < self.log_max {
                    self.log.push(PeriodLog {
                        storm: k,
                        t_us: s.t_us,
                        us: p.us,
                        cells: c.cells.iter().sum(),
                        updates,
                        look: *l,
                        stood: l.bad == 0 && (!soft || s.tries >= self.cfg.retries_max),
                    });
                }
                if l.bad == 0 && (!soft || s.tries >= self.cfg.retries_max) {
                    let base = p.us as f64 / f64::from(steps);
                    t.let_through += u64::from(soft);
                    t.thin_overruns += l.thin;
                    t.periods += 1;
                    t.substeps += u64::from(steps);
                    t.drd_cells += s.drd_now as u64;
                    t.base_min_us = t.base_min_us.min(base);
                    t.base_max_us = t.base_max_us.max(base);
                    s.source.add(s.src_sum * (p.us as f64 * 1.0e-6));
                    s.t_us += p.us;
                    s.tries = 0;
                    s.share = 1.0;
                    s.least = l.least;
                    stand[k] = true;
                    if let Some(control) = &mut self.control {
                        control.accept();
                    }
                    continue;
                }
                if s.tries >= self.cfg.retries_max + 8 {
                    return Err(Mode2Error::Solver(format!(
                        "storm {k}: {} volumes negative or not a number after {} repeats at {} us",
                        l.bad, s.tries, s.t_us
                    )));
                }
                t.rollbacks += 1;
                if l.bad > 0 {
                    t.rollbacks_bad += 1;
                } else if l.ratio > 0 {
                    t.rollbacks_ratio += 1;
                } else {
                    t.rollbacks_jump += 1;
                }
                // A repeat holds every cell to the limits it ran into; from the second on, or when
                // that would not help, it also halves the step.
                if s.tries >= 1 || l.ratio == 0 || l.bad > 0 {
                    s.share *= 0.5;
                }
                s.tries += 1;
                again[k] = true;
            }
            let clock = Instant::now();
            if stand.contains(&true) {
                self.be.keep(&stand)?;
            }
            if again.contains(&true) {
                let mut least = vec![NO_LIMIT; n];
                self.be.tighten(&again, &mut least)?;
                self.be.restore(&again)?;
                // The open areas at the start again: the lists are made from them.
                self.be.look(&again, None, &mut looks)?;
                for k in 0..n {
                    if again[k] {
                        self.storms[k].least = least[k];
                    }
                }
            }
            self.mark(clock, |s| &mut s.look)?;
            fresh = stand;
            for (f, s) in fresh.iter_mut().zip(&self.storms) {
                *f = *f && s.t_us < s.span_us;
            }
        }
    }

    /// Chooses the cells to redistribute in the next period of the one storm.
    fn redistribute(&mut self) -> Result<(), Mode2Error> {
        let Some(drd) = self.cfg.drd else {
            return Ok(());
        };
        if self.storms[0].t_us >= self.storms[0].span_us {
            return Ok(());
        }
        let mut limits = vec![0.0; self.updated.len()];
        self.be.read_limits(0, &mut limits)?;
        let (ptr, list, ca, cb, updated) = &self.cell_faces;
        let topo = crate::drd::Topology {
            ptr,
            list,
            ca,
            cb,
            updated,
        };
        let be = &mut self.be;
        let choice = Clusters::choose(
            &topo,
            (self.cfg.gravity, self.cfg.film),
            drd,
            &limits,
            |cells, faces| Ok((be.peek_cells(0, cells)?, be.peek_faces(0, faces)?)),
        )?;
        self.be.set_clusters(0, &choice.clusters, &choice.limits)?;
        self.storms[0].least = choice.least;
        self.storms[0].drd_now = choice.lifted;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_period_is_whole_microseconds_and_ends_on_the_window() {
        assert_eq!(period_us(0.25, 8, 60_000_000, 10_000_000), 2_000_000);
        // nearly two periods left: two equal ones, not a sliver
        assert_eq!(period_us(0.25, 8, 60_000_000, 2_000_001), 1_000_001);
        assert_eq!(period_us(0.25, 8, 60_000_000, 1_000_000), 1_000_000);
        assert_eq!(period_us(0.25, 8, 60_000_000, 7), 7);
        assert_eq!(period_us(NO_LIMIT, 8, 60_000_000, 200_000_000), 60_000_000);
        // however small the limit, the clock moves
        assert_eq!(period_us(1.0e-12, 8, 60_000_000, 10), 1);
        let (mut left, mut steps) = (1_234_567u64, 0);
        while left > 0 {
            left -= period_us(0.0173, 4, 60_000_000, left);
            steps += 1;
        }
        assert_eq!(steps, 18);
    }

    #[test]
    fn the_schedule_gives_every_level_its_steps() {
        for l_max in 0..LEVELS_MAX {
            let mut starts = [0u32; LEVELS_MAX];
            for m in 0..(1u32 << l_max) {
                let z = level_at(m, l_max);
                for (l, s) in starts.iter_mut().enumerate().take(z + 1) {
                    assert_eq!(m % (1 << l), 0);
                    *s += 1;
                }
            }
            for (l, s) in starts.iter().enumerate().take(l_max + 1) {
                assert_eq!(*s, 1 << (l_max - l));
            }
        }
    }

    #[test]
    fn the_exact_sum_keeps_what_is_rounded_away() {
        assert_eq!(Exact::of([1.0, 1.0e100, 1.0, -1.0e100]), 2.0);
    }
}
