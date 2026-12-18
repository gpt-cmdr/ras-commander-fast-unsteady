//! Starting cross-section stages and discharges from the shared steady initializer.

use fast_unsteady_bundle::Bundle;
use fast_unsteady_fd1d::htab::read_xs_property;
use fast_unsteady_fd1d::initial::InitialState;

use crate::{crossing::Crossing, grid::Grid};

#[derive(Debug)]
pub struct FaceProfile {
    pub elevation_ft: Vec<f64>,
    pub discharge_cfs: Vec<f64>,
}

impl FaceProfile {
    /// Reads the boundary and execution sidecars and computes the steady-start profile.
    pub fn computed(bundle: &Bundle) -> Result<Self, String> {
        if bundle.summary.units_system != "US Customary" {
            return Err("Q1D initial profile requires US Customary units".into());
        }
        let state = InitialState::computed_from_bundle(bundle).map_err(|err| err.to_string())?;
        Ok(Self::from_initial_state(state))
    }

    pub(crate) fn computed_with_dry_mesh_laterals(bundle: &Bundle) -> Result<Self, String> {
        let state =
            InitialState::computed_with_dry_mesh_laterals(bundle).map_err(|err| err.to_string())?;
        Ok(Self::from_initial_state(state))
    }

    /// Computes the steady profile using the rating families in the pre-solve bundle.
    pub fn computed_with_crossings(bundle: &Bundle) -> Result<Self, String> {
        let state = InitialState::computed_with_crossings(bundle).map_err(|err| err.to_string())?;
        Ok(Self::from_initial_state(state))
    }

    fn from_initial_state(state: InitialState) -> Self {
        Self {
            elevation_ft: state.z.into_iter().map(f64::from).collect(),
            discharge_cfs: state.q.into_iter().map(f64::from).collect(),
        }
    }

    /// Converts computed steady discharges and stages into the Q1D starting velocities.
    pub fn velocities_ft_s(&self, grid: &Grid) -> Result<Vec<f64>, String> {
        self.starting_velocities(grid, |face, stage, discharge| {
            grid.starting_velocity(face, stage, discharge)
        })
    }

    pub(crate) fn mesh_velocities_ft_s(
        &self,
        grid: &Grid,
        bundle: &Bundle,
    ) -> Result<Vec<f64>, String> {
        let inverts = read_xs_property(&bundle.h5, "ZMN", grid.faces().len())
            .map_err(|error| error.to_string())?;
        self.starting_velocities(grid, |face, stage, discharge| {
            grid.starting_mesh_velocity(face, stage, discharge, inverts[face])
        })
    }

    fn starting_velocities(
        &self,
        grid: &Grid,
        velocity: impl Fn(usize, f32, f32) -> Result<f32, String>,
    ) -> Result<Vec<f64>, String> {
        if self.elevation_ft.len() != grid.faces().len()
            || self.discharge_cfs.len() != grid.faces().len()
        {
            return Err("Q1D starting profile dimensions differ from the grid".into());
        }
        self.elevation_ft
            .iter()
            .zip(&self.discharge_cfs)
            .enumerate()
            .map(|(face, (&stage, &discharge))| {
                velocity(face, stage as f32, discharge as f32).map(f64::from)
            })
            .collect()
    }

    /// Projects the steady face stages to the real cells in matrix order.
    pub fn cell_stages(&self, grid: &Grid) -> Result<Vec<f64>, String> {
        if self.elevation_ft.len() != grid.faces().len() {
            return Err("Q1D starting elevation count differs from the grid".into());
        }

        let mut incident = vec![Vec::new(); grid.cells().len()];
        for (&elevation, face) in self.elevation_ft.iter().zip(grid.faces()) {
            if !elevation.is_finite() {
                return Err("Q1D starting face elevation is not finite".into());
            }
            for cell in [face.upstream, face.downstream].into_iter().flatten() {
                incident[cell].push(elevation as f32);
            }
        }

        incident
            .iter()
            .enumerate()
            .map(|(cell, elevations)| {
                if let Some(stage) = grid.initial_pool_stage_ft().filter(|_| cell == 0) {
                    Ok(stage)
                } else if cell < grid.junction_cells() {
                    elevations
                        .iter()
                        .copied()
                        .reduce(f32::min)
                        .map(f64::from)
                        .ok_or_else(|| format!("Q1D junction cell {} has no faces", cell + 1))
                } else if let [upstream, downstream] = elevations.as_slice() {
                    Ok(f64::from((upstream + downstream) * 0.5))
                } else {
                    Err(format!("Q1D reach cell {} requires two faces", cell + 1))
                }
            })
            .collect()
    }

    /// Projects steady stages into real cells, including the tail depth at rated crossings.
    pub fn cell_stages_with_crossings(
        &self,
        grid: &Grid,
        crossings: &[Crossing],
    ) -> Result<Vec<f64>, String> {
        let mut stages = self.cell_stages(grid)?;
        for crossing in crossings {
            let downstream = crossing.faces[1];
            let next_cell = grid
                .faces()
                .get(downstream)
                .and_then(|face| face.downstream)
                .ok_or("Q1D crossing startup requires a downstream river cell")?;
            let tail = self.elevation_ft[downstream] as f32;
            let downstream_stage = stages[next_cell] as f32;
            stages[crossing.stage_cells[1]] = f64::from(tail + (tail - downstream_stage).max(0.0));
        }
        Ok(stages)
    }
}
