//! Opt-in uniform-lift safeguard for inexact diffusion-wave Newton solves (`T10`).
//!
//! `FAST_UNSTEADY_NEWTON_SAFEGUARD=1` turns it on; it is off by default, and then nothing here is
//! allocated or evaluated. `FAST_UNSTEADY_NEWTON_SAFEGUARD_LOG=1` prints one summary line per
//! flow area when its solver is dropped.
//!
//! # Method
//!
//! A Newton step solves `A d = r` with `A = diag(p) + T`, where `p` is the storage slope at the
//! current stage `x`, `T` the face operator and `r = b - V(x) - T x` the volume residual. A
//! *supersolution* is a stage with `r <= 0` in every cell. An exact step from a supersolution of a
//! convex storage law lands on a supersolution that is nowhere higher; an inexact one need not.
//! For any trial correction `d`, with linear residual `e = A d - r` and row sums
//! `rate = p + sum_j T_ij`:
//!
//! * the minimal uniform lift is `a = max(0, max_i -e_i / rate_i)`, a depth;
//! * on the first solve of an outer iteration the correction becomes `d + a` (no clip);
//! * on later solves it becomes `min(d + a, 0)`.
//!
//! The lift is divided by the Newton row sum, not by the area of the residual-depth stopping test,
//! which does not give a valid lift. Both updates then end on a supersolution. These are the `T10`
//! statements `first_step_lift_super` and its safeguarded successors (gate-passed, unsandboxed).
//! They are exact-arithmetic statements for convex storage tables, so here they hold to rounding.
//! One pass over the matrix is needed per solve, `O(nnz)`.
//!
//! # What this module adds to the theorem
//!
//! * The first-solve statement needs a start at or above every table invert. The caller raises
//!   lower stages to the invert at the start of each outer iteration ([`raise_to_inverts`]).
//! * A negative linear residual within rounding of the row's own terms does not cause a lift, so a
//!   direct solve gives `a = 0`.
//! * Clipping requires a supersolution. If the current stage is not one, that solve is treated as a
//!   first solve (a *restart*): clipping there could keep a cell from rising and stall the step.
//! * If a row needs a lift but has no positive row sum, or the lift exceeds [`MAX_LIFT`], the
//!   trial correction is applied unchanged (a *fallback*).
//! * The iteration cap and the non-convergence error of the caller are unchanged. A linear solver
//!   that returns a zero correction still stalls (a *stall*); the safeguard does not repair that.
//!
//! # Not covered
//!
//! The local partial-grid correction (it iterates a frozen matrix, outside the theorem), SWE-ELM,
//! and the VRAM-resident GPU engine (a run that asks for the safeguard uses the CPU loop instead).
//! Convergence is not guaranteed, and one cell with a small row sum raises every cell of the
//! solved block.

use crate::dw::StorageMemo;
use crate::mesh::Mesh;
use fast_unsteady_linalg::CsrMatrix;
use std::ffi::OsStr;

const ENABLE_ENV: &str = "FAST_UNSTEADY_NEWTON_SAFEGUARD";
const LOG_ENV: &str = "FAST_UNSTEADY_NEWTON_SAFEGUARD_LOG";
/// Largest uniform lift applied, in model length units.
const MAX_LIFT: f64 = 1.0;
/// A negative linear residual smaller than this times the row's absolute terms is rounding.
const ROUNDING: f64 = 64.0 * f64::EPSILON;
/// Depths below this fraction of the volume tolerance do not affect the stopping test.
const NEGLIGIBLE_FRACTION: f64 = 1e-3;

fn flag(value: Option<&OsStr>) -> bool {
    value.is_some_and(|value| value == "1")
}

/// Whether the run asks for the safeguard.
pub(crate) fn requested() -> bool {
    flag(std::env::var_os(ENABLE_ENV).as_deref())
}

/// Counts over the life of one flow area's solver.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct Stats {
    /// Linear solves seen.
    pub solves: u64,
    /// Solves with a positive lift.
    pub lifted: u64,
    /// Largest lift applied.
    pub max_lift: f64,
    /// Solves whose correction was changed, by lift or clip.
    pub activations: u64,
    /// Cell corrections clipped to zero.
    pub clipped_cells: u64,
    /// Later solves that started from a stage that was not a supersolution.
    pub restarts: u64,
    /// Solves left unchanged for want of a valid lift within [`MAX_LIFT`].
    pub fallbacks: u64,
    /// Solves that moved no cell although the residual test failed.
    pub stalls: u64,
    /// Time steps finished by the unsafeguarded local partial-grid correction.
    pub partial_grid_steps: u64,
}

/// The Newton system at the current stage, as the solver assembled it.
pub(crate) struct NewtonSystem<'a> {
    pub matrix: &'a CsrMatrix,
    pub rhs: &'a [f64],
    /// Per-cell storage evaluations at the current stage.
    pub storage: &'a [StorageMemo],
    /// Face weights of the diagonal, including stage boundaries.
    pub pressure_diag: &'a [f64],
    /// Interior face weights of the diagonal.
    pub conductance_sum: &'a [f64],
    /// Areas of the residual-depth stopping test.
    pub residual_area: &'a [f64],
    /// Residual-depth tolerance of the stopping test.
    pub tolerance: f64,
}

impl NewtonSystem<'_> {
    /// Row sum of the Newton matrix, formed without cancelling the interior couplings.
    fn rate(&self, cell: usize) -> f64 {
        let surface = self.storage[cell].2;
        if surface + self.pressure_diag[cell] == 0.0 {
            // The solver's positive floor on an isolated dry row.
            self.matrix.values[self.matrix.pattern.row_ptr[cell]]
        } else {
            surface + (self.pressure_diag[cell] - self.conductance_sum[cell])
        }
    }
}

pub(crate) struct Safeguard {
    area: String,
    log: bool,
    /// `A d - r`.
    linear: Vec<f64>,
    /// Sum of the absolute values of the terms of each row of `linear`.
    magnitude: Vec<f64>,
    pub(crate) stats: Stats,
}

impl Safeguard {
    pub(crate) fn from_env(area: &str, cells: usize) -> Option<Box<Self>> {
        requested().then(|| {
            Box::new(Self::new(
                area,
                cells,
                flag(std::env::var_os(LOG_ENV).as_deref()),
            ))
        })
    }

    pub(crate) fn new(area: &str, cells: usize, log: bool) -> Self {
        Self {
            area: area.to_owned(),
            log,
            linear: vec![0.0; cells],
            magnitude: vec![0.0; cells],
            stats: Stats::default(),
        }
    }

    /// Replace the trial correction `delta` by the safeguarded one and return the lift applied.
    ///
    /// `first` marks the first solve of an outer iteration. `block` lists the cells of a decoupled
    /// active domain; cells outside it have zero residual and no coupling, so they are not moved.
    /// A non-finite correction is left for the caller to reject.
    pub(crate) fn apply(
        &mut self,
        system: &NewtonSystem<'_>,
        delta: &mut [f64],
        first: bool,
        block: Option<&[usize]>,
    ) -> f64 {
        self.stats.solves += 1;
        if delta.iter().any(|value| !value.is_finite()) {
            return 0.0;
        }
        self.linear_residual(system, delta);
        let negligible = NEGLIGIBLE_FRACTION * system.tolerance;
        let restart = !first
            && system
                .rhs
                .iter()
                .zip(system.residual_area)
                .any(|(&residual, &area)| residual > negligible * area);
        if restart {
            self.stats.restarts += 1;
        }
        let clip = !first && !restart;

        let mut lift = 0.0f64;
        let mut valid = true;
        for (cell, (&linear, &magnitude)) in self.linear.iter().zip(&self.magnitude).enumerate() {
            if -linear > ROUNDING * magnitude {
                let rate = system.rate(cell);
                if rate > 0.0 {
                    lift = lift.max(-linear / rate);
                } else {
                    valid = false;
                }
            }
        }
        if !valid || lift > MAX_LIFT {
            self.stats.fallbacks += 1;
            return 0.0;
        }

        let mut changed = false;
        let mut moved = false;
        let mut clipped = 0;
        let mut update = |value: &mut f64| {
            let mut next = *value + lift;
            if clip && next > 0.0 {
                next = 0.0;
                clipped += 1;
            }
            changed |= next != *value;
            moved |= next != 0.0;
            *value = next;
        };
        match block {
            Some(cells) => cells.iter().for_each(|&cell| update(&mut delta[cell])),
            None => delta.iter_mut().for_each(update),
        }
        self.stats.clipped_cells += clipped;
        self.stats.activations += u64::from(changed);
        if lift > 0.0 {
            self.stats.lifted += 1;
            self.stats.max_lift = self.stats.max_lift.max(lift);
        }
        if !moved
            && system
                .rhs
                .iter()
                .zip(system.residual_area)
                .any(|(&residual, &area)| residual.abs() > system.tolerance * area)
        {
            self.stats.stalls += 1;
        }
        lift
    }

    /// Whether a lift is large enough that the solver must test the residual again.
    pub(crate) fn needs_retest(lift: f64, tolerance: f64) -> bool {
        lift > NEGLIGIBLE_FRACTION * tolerance
    }

    /// One pass over the upper-triangle CSR: `linear = A d - r` and the row magnitudes.
    fn linear_residual(&mut self, system: &NewtonSystem<'_>, delta: &[f64]) {
        for ((linear, magnitude), &residual) in self
            .linear
            .iter_mut()
            .zip(&mut self.magnitude)
            .zip(system.rhs)
        {
            *linear = -residual;
            *magnitude = residual.abs();
        }
        let pattern = &system.matrix.pattern;
        let values = &system.matrix.values;
        for (row, bounds) in pattern.row_ptr.windows(2).enumerate() {
            let (start, end) = (bounds[0], bounds[1]);
            let diagonal = values[start] * delta[row];
            self.linear[row] += diagonal;
            self.magnitude[row] += diagonal.abs();
            let couplings = values[start + 1..end]
                .iter()
                .zip(&pattern.col_idx[start + 1..end]);
            for (&value, &column) in couplings {
                let upper = value * delta[column];
                let lower = value * delta[row];
                self.linear[row] += upper;
                self.magnitude[row] += upper.abs();
                self.linear[column] += lower;
                self.magnitude[column] += lower.abs();
            }
        }
    }
}

impl Drop for Safeguard {
    fn drop(&mut self) {
        if self.log && self.stats.solves > 0 {
            let s = self.stats;
            eprintln!(
                "newton-safeguard area={:?} solves={} lifted={} max_lift={:.3e} activations={} \
                 clipped_cells={} restarts={} fallbacks={} stalls={} partial_grid_steps={}",
                self.area,
                s.solves,
                s.lifted,
                s.max_lift,
                s.activations,
                s.clipped_cells,
                s.restarts,
                s.fallbacks,
                s.stalls,
                s.partial_grid_steps,
            );
        }
    }
}

/// Raise every stage below its cell's table invert to the invert. Storage there is zero, and at
/// or above the invert the table slope is a subgradient, which the first solve's lift needs.
pub(crate) fn raise_to_inverts(mesh: &Mesh, curve_start: impl Fn(usize) -> f64, stage: &mut [f64]) {
    for (cell, z) in stage.iter_mut().enumerate() {
        let invert = f64::from(mesh.cells[cell].minimum_elevation).max(curve_start(cell));
        if *z < invert {
            *z = invert;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fast_unsteady_linalg::CsrPattern;

    /// Two cells joined by one face of weight `k`, with storage slopes `p` and no boundary.
    struct Pair {
        matrix: CsrMatrix,
        rhs: Vec<f64>,
        storage: Vec<StorageMemo>,
        weights: Vec<f64>,
        area: Vec<f64>,
    }

    impl Pair {
        fn new(p: [f64; 2], k: f64, rhs: [f64; 2]) -> Self {
            Self {
                matrix: CsrMatrix {
                    pattern: CsrPattern {
                        n: 2,
                        row_ptr: vec![0, 2, 3],
                        col_idx: vec![0, 1, 1],
                    },
                    values: vec![p[0] + k, -k, p[1] + k],
                },
                rhs: rhs.to_vec(),
                storage: p.iter().map(|&p| (0, 0.0, p, 0)).collect(),
                weights: vec![k; 2],
                area: vec![1.0; 2],
            }
        }

        fn system(&self) -> NewtonSystem<'_> {
            NewtonSystem {
                matrix: &self.matrix,
                rhs: &self.rhs,
                storage: &self.storage,
                pressure_diag: &self.weights,
                conductance_sum: &self.weights,
                residual_area: &self.area,
                tolerance: 1e-3,
            }
        }
    }

    #[test]
    fn only_the_value_one_enables_the_safeguard() {
        assert!(flag(Some(OsStr::new("1"))));
        for value in [None, Some(""), Some("0"), Some("true")] {
            assert!(!flag(value.map(OsStr::new)), "{value:?}");
        }
    }

    #[test]
    fn lift_is_minimal_and_divided_by_the_row_sum() {
        // A = [[4, -2], [-2, 3]], row sums (2, 1). With d = (-1, -1): A d = (-2, -1),
        // e = A d - r = (-1, 0), so the lift is 1/2.
        let pair = Pair::new([2.0, 1.0], 2.0, [-1.0, -1.0]);
        let mut guard = Safeguard::new("pair", 2, false);
        let mut first = [-1.0, -1.0];
        assert_eq!(guard.apply(&pair.system(), &mut first, true, None), 0.5);
        assert_eq!(first, [-0.5, -0.5]);
    }

    #[test]
    fn later_solves_clip_and_first_solves_do_not() {
        let pair = Pair::new([2.0, 1.0], 2.0, [-1.0, -1.0]);
        let mut guard = Safeguard::new("pair", 2, false);
        // d = (-1, -1/2): A d = (-3, 1/2), e = (-2, 3/2), lift 1.
        let mut first = [-1.0, -0.5];
        assert_eq!(guard.apply(&pair.system(), &mut first, true, None), 1.0);
        assert_eq!(first, [0.0, 0.5]);
        let mut later = [-1.0, -0.5];
        assert_eq!(guard.apply(&pair.system(), &mut later, false, None), 1.0);
        assert_eq!(later, [0.0, 0.0]);
        assert_eq!(guard.stats.clipped_cells, 1);
        assert_eq!(guard.stats.lifted, 2);
        assert_eq!(guard.stats.max_lift, 1.0);
    }

    #[test]
    fn a_later_solve_from_a_non_supersolution_does_not_clip() {
        // The exact correction of r = (1, 1) raises both cells; clipping would stall.
        let pair = Pair::new([1.0, 1.0], 2.0, [1.0, 1.0]);
        let mut guard = Safeguard::new("pair", 2, false);
        let mut delta = [1.0, 1.0];
        assert_eq!(guard.apply(&pair.system(), &mut delta, false, None), 0.0);
        assert_eq!(delta, [1.0, 1.0]);
        assert_eq!(guard.stats.restarts, 1);
        assert_eq!(guard.stats.activations, 0);
    }

    #[test]
    fn without_a_usable_lift_the_trial_correction_is_unchanged() {
        // Closed pair with no storage slope: row sums are zero, so no uniform lift exists.
        let closed = Pair::new([0.0, 0.0], 2.0, [-1.0, 0.0]);
        let mut guard = Safeguard::new("pair", 2, false);
        let mut delta = [-1.0, -0.25];
        assert_eq!(guard.apply(&closed.system(), &mut delta, false, None), 0.0);
        assert_eq!(delta, [-1.0, -0.25]);
        // A row sum so small that the lift exceeds the cap.
        let tiny = Pair::new([1e-9, 1.0], 2.0, [-1.0, -1.0]);
        let mut delta = [-2.0, -1.0];
        assert_eq!(guard.apply(&tiny.system(), &mut delta, true, None), 0.0);
        assert_eq!(delta, [-2.0, -1.0]);
        assert_eq!(guard.stats.fallbacks, 2);
        // A non-finite correction is left for the solver to reject.
        let mut delta = [f64::NAN, 0.0];
        assert_eq!(guard.apply(&tiny.system(), &mut delta, false, None), 0.0);
        assert!(delta[0].is_nan());
    }
}

/// Whole Casulli steps on a synthetic wet/dry mesh with a deliberately inexact linear solver.
#[cfg(all(test, feature = "faer"))]
mod step_tests {
    use super::Safeguard;
    use crate::dw::tests::synthetic_flow_area;
    use crate::dw::{DiffusionWave, FaceTerm, Step, StepControls, faer_solver};
    use crate::geometry::FlowArea;
    use crate::htab::cell_storage;
    use fast_unsteady_linalg::{CsrMatrix, CsrPattern, LinearSolver, SolverError};

    /// Dense Gaussian elimination, then a relative error of alternating sign: cell `i` receives
    /// `1 + error` or `1 - error` times its exact correction.
    struct Inexact {
        error: f64,
        matrix: Option<CsrMatrix>,
    }

    impl LinearSolver for Inexact {
        fn name(&self) -> &'static str {
            "test-inexact"
        }

        fn analyze(&mut self, _: &CsrPattern) -> Result<(), SolverError> {
            Ok(())
        }

        fn factor(&mut self, matrix: &CsrMatrix) -> Result<(), SolverError> {
            self.matrix = Some(matrix.clone());
            Ok(())
        }

        fn solve(&mut self, rhs: &[f64], x: &mut [f64]) -> Result<(), SolverError> {
            let matrix = self.matrix.as_ref().unwrap();
            let pattern = &matrix.pattern;
            let n = pattern.n;
            let mut dense = vec![0.0; n * n];
            for row in 0..n {
                for index in pattern.row_ptr[row]..pattern.row_ptr[row + 1] {
                    let column = pattern.col_idx[index];
                    dense[row * n + column] = matrix.values[index];
                    dense[column * n + row] = matrix.values[index];
                }
            }
            x.copy_from_slice(rhs);
            for pivot in 0..n {
                for row in pivot + 1..n {
                    let factor = dense[row * n + pivot] / dense[pivot * n + pivot];
                    if factor != 0.0 {
                        for column in pivot..n {
                            dense[row * n + column] -= factor * dense[pivot * n + column];
                        }
                        x[row] -= factor * x[pivot];
                    }
                }
            }
            for row in (0..n).rev() {
                for column in row + 1..n {
                    x[row] -= dense[row * n + column] * x[column];
                }
                x[row] /= dense[row * n + row];
            }
            for (i, value) in x.iter_mut().enumerate() {
                *value *= if i % 2 == 0 {
                    1.0 + self.error
                } else {
                    1.0 - self.error
                };
            }
            Ok(())
        }
    }

    const CONTROLS: StepControls = StepControls {
        seconds: 15.0,
        theta: 1.0,
        stage_tolerance: 1e-4,
        volume_tolerance: 1e-6,
        max_iterations: 40,
    };

    struct Case {
        area: FlowArea,
        previous: Vec<f64>,
        terms: Vec<FaceTerm>,
        sources: Vec<f64>,
    }

    /// A pool 3 ft deep on the western third of a dry mesh; face conductances differ by up to
    /// six decades; the eastern faces hold a low stage.
    fn case() -> Case {
        let (nx, ny) = (12, 6);
        let (area, _, east) = synthetic_flow_area(nx, ny, 50.0);
        let n = area.mesh.physical_cell_count;
        let previous: Vec<f64> = (0..n)
            .map(|i| {
                let invert = f64::from(area.mesh.cells[i].minimum_elevation);
                invert + if i % nx < nx / 3 { 3.0 } else { 0.0 }
            })
            .collect();
        let mut terms = vec![FaceTerm::Closed; area.mesh.faces.len()];
        for (index, face) in area.mesh.faces.iter().enumerate() {
            let [a, b] = face.cells;
            if a < n && b < n {
                let wet = usize::from(a % nx < nx / 3) + usize::from(b % nx < nx / 3);
                let conductance = [1e-3, 5.0, 1e3][wet];
                terms[index] = FaceTerm::Interior { conductance };
            }
        }
        for &index in &east {
            let cell = area.mesh.faces[index].cells[0];
            terms[index] = FaceTerm::Stage {
                conductance: 20.0,
                elevation: f64::from(area.mesh.cells[cell].minimum_elevation),
            };
        }
        Case {
            area,
            previous,
            terms,
            sources: vec![0.0; n],
        }
    }

    /// `V(previous) - V(stage) - dt * outflow`, formed independently of the solver's matrix.
    fn residual(case: &Case, stage: &[f64]) -> Vec<f64> {
        let mesh = &case.area.mesh;
        let volume = |cell: usize, z: f64| {
            cell_storage(
                case.area.tables.cell_volume.curve(cell),
                f64::from(mesh.cells[cell].surface_area),
                z,
            )
            .0
        };
        let mut residual: Vec<f64> = (0..stage.len())
            .map(|i| volume(i, case.previous[i]) - volume(i, stage[i]))
            .collect();
        for (index, term) in case.terms.iter().enumerate() {
            let [a, b] = mesh.faces[index].cells;
            match *term {
                FaceTerm::Interior { conductance } => {
                    let flow = CONTROLS.seconds * conductance * (stage[a] - stage[b]);
                    residual[a] -= flow;
                    residual[b] += flow;
                }
                FaceTerm::Stage {
                    conductance,
                    elevation,
                } => {
                    residual[a] -= CONTROLS.seconds * conductance * (stage[a] - elevation);
                }
                _ => {}
            }
        }
        residual
    }

    fn run<'a>(
        case: &'a Case,
        solver: Box<dyn LinearSolver>,
        safeguard: bool,
    ) -> (DiffusionWave<'a>, Result<Step, String>) {
        let mut dw = DiffusionWave::new(&case.area, solver).unwrap();
        dw.safeguard = safeguard.then(|| {
            Box::new(Safeguard::new(
                "synthetic",
                case.area.mesh.physical_cell_count,
                false,
            ))
        });
        let step = dw.step(&case.previous, &case.terms, &case.sources, CONTROLS);
        (dw, step)
    }

    fn inexact(error: f64) -> Box<dyn LinearSolver> {
        Box::new(Inexact {
            error,
            matrix: None,
        })
    }

    /// Largest residual as a depth over the cell area (positive: not a supersolution).
    fn worst(case: &Case, stage: &[f64]) -> f64 {
        residual(case, stage)
            .iter()
            .zip(&case.area.mesh.cells)
            .map(|(&r, cell)| r / f64::from(cell.surface_area))
            .fold(f64::NEG_INFINITY, f64::max)
    }

    const ROUNDING_DEPTH: f64 = 1e-9;

    /// Check the supersolution property after every solve and no rise after every later solve.
    fn assert_monotone_supersolutions(case: &Case, trace: &[(usize, Vec<f64>, Vec<f64>)]) {
        let mut later = 0;
        for pair in trace.windows(2) {
            let (inner, stage, _) = &pair[1];
            if *inner == 0 {
                continue;
            }
            let worst = worst(case, stage);
            assert!(worst <= ROUNDING_DEPTH, "solve {inner}: R = {worst:.3e} ft");
            if *inner >= 2 {
                later += 1;
                for (cell, (&next, &previous)) in stage.iter().zip(&pair[0].1).enumerate() {
                    assert!(next <= previous, "cell {cell} rose {previous} -> {next}");
                }
            }
        }
        assert!(later >= 2, "expected several safeguarded later solves");
    }

    #[test]
    fn unsafeguarded_inexact_newton_loses_the_supersolution() {
        let case = case();
        let (dw, step) = run(&case, inexact(2e-3), false);
        step.unwrap();
        let lost = dw
            .trace
            .iter()
            .filter(|(inner, ..)| *inner >= 1)
            .any(|(_, stage, _)| worst(&case, stage) > 1e-5);
        assert!(lost, "the inexact solve should leave a positive residual");
    }

    #[test]
    fn safeguarded_inexact_newton_stays_a_monotone_supersolution() {
        let case = case();
        let (dw, step) = run(&case, inexact(2e-3), true);
        let step = step.unwrap();
        // first_step_lift_super: a supersolution after one lifted, unclipped solve.
        let (start, first) = (&dw.trace[0], &dw.trace[1]);
        assert_eq!((start.0, first.0), (0, 1));
        assert!(
            worst(&case, &start.1) > 0.0,
            "the start is not a supersolution"
        );
        assert!(worst(&case, &first.1) <= ROUNDING_DEPTH);
        assert!(
            first.1.iter().zip(&start.1).any(|(a, b)| a > b),
            "the first solve must be free to raise cells"
        );
        assert_monotone_supersolutions(&case, &dw.trace);
        let stats = dw.safeguard.as_ref().unwrap().stats;
        assert!(stats.lifted > 0 && stats.max_lift > 0.0, "{stats:?}");
        assert!(stats.activations > 0, "{stats:?}");
        assert_eq!((stats.fallbacks, stats.restarts, stats.stalls), (0, 0, 0));

        let (_, exact) = run(&case, faer_solver(), false);
        for (&a, &b) in step.stage.iter().zip(&exact.unwrap().stage) {
            assert!((a - b).abs() < 1e-3, "{a} vs {b}");
        }
    }

    #[test]
    fn exact_solves_are_not_lifted() {
        let case = case();
        for solver in [inexact(0.0), faer_solver()] {
            let (guarded, step) = run(&case, solver, true);
            let step = step.unwrap();
            let stats = guarded.safeguard.as_ref().unwrap().stats;
            assert!(stats.solves > 2);
            assert_eq!((stats.lifted, stats.max_lift), (0, 0.0), "{stats:?}");
            assert_eq!((stats.fallbacks, stats.restarts), (0, 0), "{stats:?}");
            // safeguard_noop: with a zero lift the first solve is the plain one, bit for bit.
            let (unguarded, plain) = run(&case, faer_solver(), false);
            let plain = plain.unwrap();
            assert_eq!(step.iterations, plain.iterations);
            if guarded.solver_name() == unguarded.solver_name() {
                assert_eq!(guarded.trace[1].1, unguarded.trace[1].1);
            }
            // Later, raising below-invert cells at an outer restart moves the answer within the
            // stopping tolerance.
            for (&a, &b) in step.stage.iter().zip(&plain.stage) {
                assert!((a - b).abs() < CONTROLS.volume_tolerance, "{a} vs {b}");
            }
        }
    }

    #[test]
    fn a_stalled_solver_ends_at_the_iteration_cap() {
        let case = case();
        struct Zero;
        impl LinearSolver for Zero {
            fn name(&self) -> &'static str {
                "test-zero"
            }
            fn analyze(&mut self, _: &CsrPattern) -> Result<(), SolverError> {
                Ok(())
            }
            fn factor(&mut self, _: &CsrMatrix) -> Result<(), SolverError> {
                Ok(())
            }
            fn solve(&mut self, _: &[f64], x: &mut [f64]) -> Result<(), SolverError> {
                x.fill(0.0);
                Ok(())
            }
        }
        let (dw, step) = run(&case, Box::new(Zero), true);
        let error = step.unwrap_err();
        assert!(error.contains("did not converge"), "{error}");
        let stats = dw.safeguard.as_ref().unwrap().stats;
        assert_eq!(stats.solves, CONTROLS.max_iterations as u64);
        assert!(stats.stalls + stats.fallbacks > 0, "{stats:?}");
    }

    #[test]
    fn the_safeguard_is_absent_unless_requested() {
        let case = case();
        let dw = DiffusionWave::new(&case.area, faer_solver()).unwrap();
        assert_eq!(dw.safeguard.is_some(), super::requested());
    }
}
