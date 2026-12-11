//! Wet fixed-step Q1D iteration for simple forward-flow reaches and junctions.

use crate::advection::{AdvectingFace, TrackingOptions, wet_departures_with_tracking};
use crate::arithmetic::Arithmetic;
use crate::boundary::{Boundary, InletForcing};
use crate::continuity::{FrozenContinuity, IterationLimits};
use crate::crossing::Crossing;
use crate::grid::Grid;
use crate::momentum::{FaceMomentum, FrictionZones};
use crate::pool::HagerWeir;
use fast_unsteady_fd1d::steady::XGeometry;
use fast_unsteady_linalg::LinearSolver;

pub struct WetStep<'a> {
    pub grid: &'a Grid,
    pub geometry: &'a XGeometry,
    pub boundaries: &'a [Option<Boundary>],
    pub iteration: IterationLimits,
    pub gravity_ft_s2: f64,
}

#[derive(Debug)]
pub struct WetStepState {
    pub cell_stage_ft: Vec<f64>,
    pub face_velocity_ft_s: Vec<f64>,
    face_area_ft2: Vec<f64>,
    /// Accepted face discharge that native carries into the next step's first pass.
    face_discharge_cfs: Vec<f64>,
    inlet_search_stage_ft: Vec<Option<f32>>,
}

impl WetStepState {
    pub fn starting(cell_stage_ft: Vec<f64>, face_velocity_ft_s: Vec<f64>) -> Self {
        let inlet_search_stage_ft = vec![None; face_velocity_ft_s.len()];
        Self {
            cell_stage_ft,
            face_velocity_ft_s,
            face_area_ft2: Vec::new(),
            face_discharge_cfs: Vec::new(),
            inlet_search_stage_ft,
        }
    }
}

#[derive(Debug)]
pub struct WetStepSolution {
    pub state: WetStepState,
    pub face_stage_ft: Vec<f64>,
    pub face_discharge_cfs: Vec<f64>,
    pub passes: usize,
    pub solves: usize,
    pub stage_change_ft: f64,
    /// Pool stage used to evaluate the last outer pass's lateral exchange.
    pub pool_assembly_stage_ft: Option<f32>,
    pub lateral_headwater_flow_cfs: Option<f32>,
    pub(crate) crossing_samples: Vec<[f32; 3]>,
    /// Crossing node values left by the last outer pass, for the summary envelopes.
    pub(crate) crossing_pass_values: Vec<Option<[f32; 3]>>,
}

#[derive(Clone, Copy)]
pub struct LateralStep<'a> {
    pub weir: &'a HagerWeir,
    pub starting_face_stage_ft: &'a [f32],
    pub starting_energy_heads_ft: &'a [f32],
}

#[derive(Clone, Copy)]
pub struct CrossingStep<'a> {
    pub crossings: &'a [Crossing],
    pub starting_discharge_cfs: &'a [f64],
    pub warmup_weight: f32,
}

enum InternalBoundaries<'a> {
    None,
    Lateral(LateralStep<'a>),
    Crossings(CrossingStep<'a>),
}

impl WetStep<'_> {
    /// Analyzes the fixed wet-grid sparsity once for a series of steps.
    pub fn prepare_solver(&self, solver: &mut dyn LinearSolver) -> Result<(), String> {
        solver
            .analyze(&self.grid.matrix_pattern())
            .map_err(|e| e.to_string())
    }

    /// Advances one wet theta-one step with a prepared solver.
    pub fn advance(
        &self,
        solver: &mut dyn LinearSolver,
        previous: &WetStepState,
        dt_s: f64,
        elapsed_hours: f64,
    ) -> Result<WetStepSolution, String> {
        self.advance_with_boundaries(
            solver,
            previous,
            dt_s,
            elapsed_hours,
            InternalBoundaries::None,
        )
    }

    /// Advances the river and any connected lateral pool in one sparse system.
    pub fn advance_with_pool(
        &self,
        solver: &mut dyn LinearSolver,
        previous: &WetStepState,
        dt_s: f64,
        elapsed_hours: f64,
        lateral: Option<LateralStep<'_>>,
    ) -> Result<WetStepSolution, String> {
        self.advance_with_boundaries(
            solver,
            previous,
            dt_s,
            elapsed_hours,
            lateral.map_or(InternalBoundaries::None, InternalBoundaries::Lateral),
        )
    }

    /// Advances a wet river step with the native rating families on its internal faces.
    pub fn advance_with_crossings(
        &self,
        solver: &mut dyn LinearSolver,
        previous: &WetStepState,
        dt_s: f64,
        elapsed_hours: f64,
        crossings: CrossingStep<'_>,
    ) -> Result<WetStepSolution, String> {
        self.advance_with_boundaries(
            solver,
            previous,
            dt_s,
            elapsed_hours,
            InternalBoundaries::Crossings(crossings),
        )
    }

    fn advance_with_boundaries(
        &self,
        solver: &mut dyn LinearSolver,
        previous: &WetStepState,
        dt_s: f64,
        elapsed_hours: f64,
        internal: InternalBoundaries<'_>,
    ) -> Result<WetStepSolution, String> {
        let n = self.grid.faces().len();
        let lateral = match &internal {
            InternalBoundaries::Lateral(value) => Some(value),
            _ => None,
        };
        let crossings = match &internal {
            InternalBoundaries::Crossings(value) => Some(value),
            _ => None,
        };
        let previous_stage_ft = &previous.cell_stage_ft;
        let previous_velocity_ft_s = &previous.face_velocity_ft_s;
        if previous_stage_ft.len() != self.grid.cells().len()
            || [self.boundaries.len(), previous_velocity_ft_s.len()] != [n; 2]
            || previous.inlet_search_stage_ft.len() != n
            || !dt_s.is_finite()
            || dt_s <= 0.0
            || lateral.is_some() == self.grid.pool_river_cells().is_empty()
        {
            return Err("invalid Q1D step input dimensions or duration".into());
        }
        if let Some(crossings) = crossings
            && (crossings.starting_discharge_cfs.len() != n
                || crossings.crossings.iter().any(|c| c.faces[0] >= n)
                || !(0.0..=1.0).contains(&crossings.warmup_weight))
        {
            return Err("invalid Q1D crossing step inputs".into());
        }
        let prescribed_stage = self
            .boundaries
            .iter()
            .any(|bc| matches!(bc, Some(Boundary::StageHydrograph { .. })));
        let arithmetic =
            Arithmetic::for_linked_mkl(prescribed_stage || crossings.is_some(), solver.name());
        let initial_face_stages = self.grid.starting_face_stages(previous_stage_ft)?;
        let inlets = self.inlet_states(
            &initial_face_stages,
            &previous.inlet_search_stage_ft,
            elapsed_hours,
            arithmetic,
        )?;
        let downstream_stages_ft = self
            .boundaries
            .iter()
            .zip(self.grid.faces())
            .map(|(boundary, face)| match boundary {
                Some(bc @ Boundary::StageHydrograph { .. }) => {
                    if face.downstream.is_some() || face.upstream.is_none() {
                        return Err("Q1D stage hydrographs require an external downstream face");
                    }
                    bc.stage_at_hours(elapsed_hours)
                        .filter(|stage| stage.is_finite())
                        .map(Some)
                        .ok_or("invalid Q1D stage hydrograph")
                }
                _ => Ok(None),
            })
            .collect::<Result<Vec<_>, _>>()?;
        if lateral.is_some() && prescribed_stage {
            return Err(
                "Q1D lateral pool with a prescribed downstream stage is unqualified".into(),
            );
        }
        let at_stage_boundary = |face: usize, stage: f64| {
            downstream_stages_ft[face].map_or(stage, |fixed| stage.max(fixed))
        };
        let lengths = self.grid.dual_face_lengths(self.geometry)?;
        let order = self.grid.cell_face_order(self.geometry)?;
        let previous_volume = self
            .grid
            .cells()
            .iter()
            .zip(previous_stage_ft)
            .map(|(cell, &stage)| cell.at_stage(stage).map(|p| p.volume))
            .collect::<Result<Vec<_>, _>>()?;
        let mut result = WetStepSolution {
            state: WetStepState {
                cell_stage_ft: previous_stage_ft.to_vec(),
                face_velocity_ft_s: previous_velocity_ft_s.to_vec(),
                face_area_ft2: Vec::with_capacity(n),
                face_discharge_cfs: Vec::new(),
                inlet_search_stage_ft: inlets
                    .iter()
                    .map(|x| x.map(|f| f.search_stage_ft))
                    .collect(),
            },
            face_stage_ft: Vec::with_capacity(n),
            face_discharge_cfs: Vec::with_capacity(n),
            passes: 0,
            solves: 0,
            stage_change_ft: 0.0,
            pool_assembly_stage_ft: None,
            lateral_headwater_flow_cfs: None,
            crossing_samples: Vec::new(),
            crossing_pass_values: Vec::new(),
        };
        let mut lagged_area = Vec::with_capacity(n);
        for (face, (&stage, &velocity)) in initial_face_stages
            .iter()
            .zip(previous_velocity_ft_s)
            .enumerate()
        {
            let area = if let Some(&area) = previous.face_area_ft2.get(face) {
                area
            } else {
                let stage = if let Some(inlet) = inlets[face] {
                    inlet.stage_ft
                } else if crossings.is_some() {
                    // Start tracking from the projected wet area, including the
                    // upstream face at an energy junction.
                    self.grid
                        .wet_face_stage(face, previous_stage_ft, velocity)?
                } else {
                    stage
                };
                total_area(self.grid.wet_face_zones(
                    face,
                    at_stage_boundary(face, stage),
                    arithmetic,
                )?)
            };
            lagged_area.push(area);
            // Rated crossings start the first pass from the stored accepted
            // discharge, not the velocity-area product.
            let carried = crossings.and_then(|_| previous.face_discharge_cfs.get(face));
            result
                .face_discharge_cfs
                .push(carried.copied().unwrap_or(velocity * area));
        }
        let previous_area = lagged_area.clone();
        let mut midpoint = vec![0.0; previous_stage_ft.len()];
        let mut best_crossing: Option<(f64, Vec<f64>)> = None;
        loop {
            if let Some(crossings) = crossings {
                result.crossing_pass_values.clear();
                result
                    .crossing_pass_values
                    .extend(crossings.crossings.iter().map(|crossing| {
                        crossing.pass_node_values(
                            self.grid,
                            &result.state.cell_stage_ft,
                            &result.face_discharge_cfs,
                        )
                    }));
            }
            for ((z, &previous), &trial) in midpoint
                .iter_mut()
                .zip(previous_stage_ft)
                .zip(&result.state.cell_stage_ft)
            {
                *z = 0.5 * (previous + trial);
            }
            let mut zones = Vec::with_capacity(n);
            let mut transport = Vec::with_capacity(n);
            result.face_stage_ft.clear();
            for (face, lagged) in lagged_area.iter_mut().enumerate() {
                let q = result.face_discharge_cfs[face];
                let stage = if let Some(inlet) = inlets[face] {
                    inlet.stage_ft
                } else {
                    at_stage_boundary(face, self.grid.wet_face_stage(face, &midpoint, q)?)
                };
                result.face_stage_ft.push(stage);
                zones.push(self.grid.wet_face_zones(face, stage, arithmetic)?);
                transport.push(AdvectingFace::after_outer_solve(
                    previous_velocity_ft_s[face],
                    result.state.face_velocity_ft_s[face],
                    *lagged,
                ));
                *lagged = 0.5 * (previous_area[face] + total_area(zones[face]));
            }
            let areas: Vec<_> = zones.iter().map(|z| z.area_ft2).collect();
            let departure = wet_departures_with_tracking(
                self.grid,
                self.geometry,
                &areas,
                &transport,
                &result.face_discharge_cfs,
                dt_s,
                TrackingOptions {
                    // Crossing and stage-boundary plans reconstruct the reached
                    // trial discharge on junction and reach walks. That is native
                    // tracking behaviour, not oneMKL arithmetic, so faer follows it.
                    reconstruct_reached_discharge: prescribed_stage || crossings.is_some(),
                    choose_junction_by_flow: crossings.is_some(),
                    native_junction: crossings.is_some(),
                },
            )?;
            result.crossing_samples.clear();
            let mut check_outer_stage = crossings.is_none();
            let mut crossing_multipliers = crossings.map(|_| vec![None; n]);
            if let Some((crossings, multipliers)) = crossings.zip(crossing_multipliers.as_mut()) {
                for crossing in crossings.crossings {
                    let face = crossing.faces[0];
                    let stage = &result.state.cell_stage_ft;
                    let rating = crossing
                        .response_at_cells(stage)
                        .ok_or("Q1D crossing could not evaluate the trial rating")?
                        .with_warmup_flow(
                            crossings.starting_discharge_cfs[face] as f32,
                            crossings.warmup_weight,
                        );
                    let endpoints = crossing.stage_cells.map(|cell| stage[cell]);
                    result.crossing_samples.push([
                        rating.flow_cfs,
                        endpoints[0] as f32,
                        endpoints[1] as f32,
                    ]);
                    check_outer_stage |=
                        rating.checks_outer_stage(result.face_discharge_cfs[face] as f32);
                    let base = zones[face]
                        .resistance(
                            transport[face].trial_velocity_ft_s,
                            self.gravity_ft_s2,
                            dt_s,
                        )
                        .momentum_multiplier;
                    multipliers[face] = Some(rating.momentum_multiplier(
                        zones[face],
                        lengths[face],
                        endpoints,
                        [previous_velocity_ft_s[face], departure[face]],
                        dt_s * self.gravity_ft_s2,
                        base,
                    ));
                }
            }
            let terms: Vec<_> = zones
                .iter()
                .enumerate()
                .map(|(face, &zone)| match &self.boundaries[face] {
                    Some(Boundary::FlowHydrograph { .. }) => FaceMomentum {
                        pressure_ft2: 0.0,
                        constant_ft3: dt_s * inlets[face].unwrap().discharge_cfs,
                    },
                    Some(Boundary::NormalDepth { slope }) => {
                        let [channel, left, right] = zone.conveyance;
                        FaceMomentum {
                            pressure_ft2: 0.0,
                            constant_ft3: dt_s * slope.normal_flow((channel + left) + right),
                        }
                    }
                    None | Some(Boundary::StageHydrograph { .. }) => {
                        let trial = transport[face].trial_velocity_ft_s;
                        if let Some(multiplier) =
                            crossing_multipliers.as_ref().and_then(|m| m[face])
                        {
                            zone.momentum_with_multiplier(
                                lengths[face],
                                [trial, departure[face]],
                                self.gravity_ft_s2,
                                dt_s,
                                1.0,
                                multiplier,
                            )
                        } else {
                            zone.momentum(
                                lengths[face],
                                trial,
                                departure[face],
                                self.gravity_ft_s2,
                                dt_s,
                                1.0,
                            )
                        }
                    }
                })
                .collect();
            let mut balance = if let Some(lateral) = &lateral {
                let pool_stage = result.state.cell_stage_ft[0];
                result.pool_assembly_stage_ft = Some(pool_stage as f32);
                result.lateral_headwater_flow_cfs =
                    Some(lateral.weir.trial_discharge(&result.face_discharge_cfs));
                let projected;
                let faces = if previous.face_area_ft2.is_empty() && result.passes == 0 {
                    lateral.starting_face_stage_ft
                } else {
                    projected = result
                        .face_stage_ft
                        .iter()
                        .map(|&z| z as f32)
                        .collect::<Vec<_>>();
                    &projected
                };
                let exchanges =
                    lateral
                        .weir
                        .exchanges(faces, pool_stage, lateral.starting_energy_heads_ft)?;
                FrozenContinuity::with_pool_exchanges(
                    self.grid,
                    &order,
                    &terms,
                    &exchanges,
                    &result.state.cell_stage_ft,
                    dt_s,
                )
            } else {
                FrozenContinuity::with_stage_boundaries(
                    self.grid,
                    &order,
                    &terms,
                    &downstream_stages_ft,
                    arithmetic.is_native(),
                )
            }
            .map_err(|e| e.to_string())?;
            let inner = balance
                .solve_stages(
                    solver,
                    self.grid.cells(),
                    &previous_volume,
                    &result.state.cell_stage_ft,
                    self.iteration,
                )
                .map_err(|e| e.to_string())?;
            result.stage_change_ft =
                max_abs_stage_change(&result.state.cell_stage_ft, &inner.stage_ft)
                    .map_err(|e| e.to_string())?;
            result.state.cell_stage_ft = inner.stage_ft;
            result.solves += inner.solves;
            result.passes += 1;
            let continue_outer = result.solves < self.iteration.max_solves
                && result.stage_change_ft != 0.0
                && (!check_outer_stage || result.stage_change_ft >= self.iteration.tolerance_ft);
            if continue_outer
                && crossings.is_some()
                && best_crossing
                    .as_ref()
                    .is_none_or(|(best_error, _)| result.stage_change_ft < *best_error)
            {
                best_crossing = Some((result.stage_change_ft, result.state.cell_stage_ft.clone()));
            }
            if !continue_outer
                && result.stage_change_ft >= self.iteration.tolerance_ft
                && result.passes > 1
                && check_outer_stage
            {
                if crossings.is_none() {
                    return Err("Q1D solve limit requires outer candidate selection".into());
                }
                // The solver restores the best cell stages and updates discharge with the
                // latest frozen face coefficients.
                if let Some((best_error, best_stage)) = best_crossing.take()
                    && best_error < result.stage_change_ft
                {
                    result.stage_change_ft = best_error;
                    result.state.cell_stage_ft = best_stage;
                }
            }

            result.state.face_area_ft2.clear();
            for (face, link) in self.grid.faces().iter().enumerate() {
                let z = &result.state.cell_stage_ft;
                let q = match &self.boundaries[face] {
                    Some(Boundary::FlowHydrograph { .. }) => inlets[face].unwrap().discharge_cfs,
                    Some(Boundary::NormalDepth { slope }) => {
                        let [channel, left, right] = zones[face].conveyance;
                        slope.normal_flow((channel + left) + right)
                    }
                    None | Some(Boundary::StageHydrograph { .. }) => {
                        let downstream = link
                            .downstream
                            .map(|cell| z[cell])
                            .or(downstream_stages_ft[face])
                            .ok_or_else(|| {
                                format!("Q1D face {} has no downstream stage", face + 1)
                            })?;
                        let stages = [z[link.upstream.unwrap()], downstream];
                        if let Some(multiplier) =
                            crossing_multipliers.as_ref().and_then(|m| m[face])
                        {
                            zones[face].discharge_with_multiplier(
                                lengths[face],
                                departure[face],
                                stages,
                                dt_s * self.gravity_ft_s2,
                                multiplier,
                            )
                        } else {
                            zones[face].solved_discharge_cfs(
                                lengths[face],
                                transport[face].trial_velocity_ft_s,
                                departure[face],
                                stages,
                                self.gravity_ft_s2,
                                dt_s,
                            )
                        }
                    }
                };
                result.face_discharge_cfs[face] = q;
                result.state.face_area_ft2.push(total_area(zones[face]));
            }
            arithmetic.velocities(
                &result.face_discharge_cfs,
                &result.state.face_area_ft2,
                &mut result.state.face_velocity_ft_s,
            );
            // Flow inlets post the prescribed single-precision velocity.
            for (velocity, inlet) in result.state.face_velocity_ft_s.iter_mut().zip(&inlets) {
                if let Some(inlet) = inlet {
                    *velocity = inlet.velocity_ft_s;
                }
            }
            if !continue_outer {
                if crossings.is_some() {
                    result
                        .state
                        .face_discharge_cfs
                        .clone_from(&result.face_discharge_cfs);
                }
                return Ok(result);
            }
        }
    }

    fn inlet_states(
        &self,
        stages_ft: &[f64],
        previous_search_stage_ft: &[Option<f32>],
        elapsed_hours: f64,
        arithmetic: Arithmetic,
    ) -> Result<Vec<Option<InletForcing>>, String> {
        self.boundaries
            .iter()
            .enumerate()
            .map(|(face, boundary)| {
                let Some(inlet @ Boundary::FlowHydrograph { .. }) = boundary else {
                    return Ok(None);
                };
                inlet
                    .inlet_forcing_with_arithmetic(
                        self.grid,
                        face,
                        stages_ft[face],
                        elapsed_hours,
                        previous_search_stage_ft[face],
                        arithmetic,
                    )
                    .map(Some)
            })
            .collect()
    }
}

fn total_area(zones: FrictionZones) -> f64 {
    let [channel, left, right] = zones.area_ft2;
    (channel + left) + right
}

/// Failure modes when computing the outer iteration's stage change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StageChangeError {
    /// Before/after stage slices do not have the same cell count.
    LengthMismatch { before: usize, after: usize },
    /// A cell stage change is `NaN` or infinite (non-finite stage or finite difference overflow).
    NonFiniteChange { cell: usize },
}

impl std::fmt::Display for StageChangeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::LengthMismatch { before, after } => write!(
                f,
                "Q1D stage solve returned {after} cell stages for {before} cells; refusing to \
                 accept the step as converged"
            ),
            Self::NonFiniteChange { cell } => write!(
                f,
                "Q1D stage solve produced a non-finite stage change at cell {cell} (non-finite \
                 stage or difference overflow); refusing to accept the step as converged"
            ),
        }
    }
}

/// The largest `|after - before|` over the cells: the outer iteration's stage change.
///
/// Fails closed: `Err(StageChangeError::LengthMismatch)` if the slices differ in length, or
/// `Err(StageChangeError::NonFiniteChange)` if any change is not finite (`NaN`, or an infinity
/// from a non-finite stage or overflow of a difference between two finite stages). `f64::max`
/// returns its non-`NaN` operand, so folding `f64::max` over the changes would turn an all-`NaN`
/// solve into `0.0`, which the caller reads as "converged exactly".
pub(crate) fn max_abs_stage_change(before: &[f64], after: &[f64]) -> Result<f64, StageChangeError> {
    if before.len() != after.len() {
        return Err(StageChangeError::LengthMismatch {
            before: before.len(),
            after: after.len(),
        });
    }
    let mut largest = 0.0_f64;
    let mut i = 0;
    while i < before.len() {
        let change = (after[i] - before[i]).abs();
        if !change.is_finite() {
            return Err(StageChangeError::NonFiniteChange { cell: i });
        }
        if change > largest {
            largest = change;
        }
        i += 1;
    }
    Ok(largest)
}

#[cfg(test)]
mod tests {
    use super::{StageChangeError, max_abs_stage_change};

    #[test]
    fn largest_absolute_change_wins() {
        assert_eq!(
            max_abs_stage_change(&[1.0, 5.0, 3.0], &[1.5, 4.0, 3.0]),
            Ok(1.0)
        );
        assert_eq!(max_abs_stage_change(&[2.0, 2.0], &[2.0, 2.0]), Ok(0.0));
        assert_eq!(max_abs_stage_change(&[], &[]), Ok(0.0));
    }

    #[test]
    fn all_nan_solve_is_refused_not_converged() {
        // The live bug: f64::max(0.0, NaN) == 0.0, so the fold reported stage_change == 0.0.
        let nan = f64::NAN;
        let err = max_abs_stage_change(&[1.0, 2.0], &[nan, nan]).unwrap_err();
        assert_eq!(err, StageChangeError::NonFiniteChange { cell: 0 });
        assert!(err.to_string().contains("stage change"), "{err}");
        assert!(err.to_string().contains("overflow"), "{err}");
    }

    #[test]
    fn one_nan_cell_among_finite_ones_is_refused() {
        // A single NaN must not be absorbed by the finite changes on either side of it.
        assert_eq!(
            max_abs_stage_change(&[0.0, 0.0, 0.0], &[3.0, f64::NAN, 7.0]),
            Err(StageChangeError::NonFiniteChange { cell: 1 })
        );
        assert_eq!(
            max_abs_stage_change(&[0.0, f64::NAN], &[1.0, 1.0]),
            Err(StageChangeError::NonFiniteChange { cell: 1 })
        );
    }

    #[test]
    fn infinite_change_is_refused() {
        assert_eq!(
            max_abs_stage_change(&[0.0], &[f64::INFINITY]),
            Err(StageChangeError::NonFiniteChange { cell: 0 })
        );
        assert_eq!(
            max_abs_stage_change(&[f64::NEG_INFINITY], &[1.0]),
            Err(StageChangeError::NonFiniteChange { cell: 0 })
        );
        // Same-sign infinities (`inf - inf` and `(-inf) - (-inf)`) are NaN.
        assert_eq!(
            max_abs_stage_change(&[f64::INFINITY], &[f64::INFINITY]),
            Err(StageChangeError::NonFiniteChange { cell: 0 })
        );
        assert_eq!(
            max_abs_stage_change(&[f64::NEG_INFINITY], &[f64::NEG_INFINITY]),
            Err(StageChangeError::NonFiniteChange { cell: 0 })
        );
        // The finite difference of two finite stages can itself overflow to infinity.
        assert_eq!(
            max_abs_stage_change(&[-f64::MAX], &[f64::MAX]),
            Err(StageChangeError::NonFiniteChange { cell: 0 })
        );
    }

    #[test]
    fn length_mismatch_is_refused_not_truncated() {
        let err = max_abs_stage_change(&[1.0, 2.0], &[1.0]).unwrap_err();
        assert_eq!(
            err,
            StageChangeError::LengthMismatch {
                before: 2,
                after: 1
            }
        );
        assert!(
            err.to_string().contains("1 cell stages for 2 cells"),
            "{err}"
        );
        assert_eq!(
            max_abs_stage_change(&[], &[1.0]),
            Err(StageChangeError::LengthMismatch {
                before: 0,
                after: 1
            })
        );
    }
}
