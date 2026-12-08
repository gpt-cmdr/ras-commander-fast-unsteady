//! Single-area standalone 2D model runner backed by [`fast_unsteady_gpu_wgpu::WgpuExplicitSolver`]
//! (`--rust-mode fast-gpu`).
//!
//! Bridges HEC-RAS 2D [`Model`] bundles (boundary lines, warmup ramp, optional [`GriddedRain`]
//! precipitation and [`CurveNumberLoss`] infiltration, and native fixed-step [`Output`] /
//! [`AreaOutput`] recording) onto the pure-Rust `wgpu` `AoSoA-32` `Fixed64` explicit engine (`P08`).

/// GPU execution diagnostics returned alongside [`crate::model::Output`] for CLI `engine_report` JSON.
#[derive(Debug, Clone)]
pub struct GpuRunStats {
    pub adapter: String,
    pub backend: String,
    pub vram_bytes: u64,
    pub total_substeps: usize,
    pub max_relative_mass_error: f64,
    pub gpu_compute_s: f64,
    /// Negative-volume clamp firings over warmup and run. Anything but zero created water.
    pub clamp_firings: u64,
    pub clamp_created_ft3: f64,
}

#[cfg(feature = "gpu-wgpu")]
mod inner {
    use super::GpuRunStats;
    use crate::boundary::{self, BoundaryLine};
    use crate::geometry::FlowArea;
    use crate::imex::{ImexBoundaryTerm, compute_face_distances};
    use crate::imex_model::{
        ImexBoundaryDriver, choose_substeps, record_output_row_from_slices, record_summary,
    };
    use crate::infiltration::CurveNumberLoss;
    use crate::model::{AreaOutput, Model, Output, boundary_series};
    use crate::soa::{FlowAreaSoa, MeshSoa, unpack_oriented_face};
    use fast_unsteady_gpu_wgpu::{
        DEFAULT_GRAVITY_FT_S2, GpuBoundaryTerm, GpuMeshInput, GpuSolverConfig, VOLUME_QUANTUM_INV,
        WgpuExplicitSolver,
    };
    use fast_unsteady_results::VolumeAccounting;
    use fast_unsteady_results::time::axis;
    use fast_unsteady_results::twod::AreaIteration;

    const FT3_PER_ACRE_FOOT: f64 = 43_560.0;
    const MAX_SUBSTEPS_PER_MACRO: usize = 20_000;

    /// Configuration for [`Model::run_gpu_with_config`].
    #[derive(Debug, Clone)]
    pub struct GpuModelConfig {
        /// Explicit gravity-wave CFL target `alpha in (0, 1]` (default `0.45`).
        pub cfl_alpha: f64,
        /// Underlying GPU solver configuration.
        pub solver: GpuSolverConfig,
    }

    impl Default for GpuModelConfig {
        fn default() -> Self {
            Self {
                cfl_alpha: 0.45,
                solver: GpuSolverConfig::default(),
            }
        }
    }

    impl GpuModelConfig {
        pub fn validate(&self) -> Result<(), String> {
            if !(self.cfl_alpha.is_finite() && self.cfl_alpha > 0.0 && self.cfl_alpha <= 1.0) {
                return Err("GpuModelConfig::cfl_alpha must be in (0, 1]".into());
            }
            self.solver.validate()
        }
    }

    /// Build a [`GpuModelConfig`] from optional environment overrides:
    /// - `FAST_UNSTEADY_GPU_CFL`: gravity-wave CFL target in `(0, 1]` (default `0.45`).
    /// - `FAST_UNSTEADY_GPU_THETA`: de Almeida inertial damping in `(0, 1]` (default `1.0`).
    pub fn gpu_model_config_from_env() -> Result<GpuModelConfig, String> {
        let mut cfg = GpuModelConfig::default();
        if let Ok(raw) = std::env::var("FAST_UNSTEADY_GPU_CFL") {
            cfg.cfl_alpha = raw
                .trim()
                .parse::<f64>()
                .map_err(|_| format!("invalid FAST_UNSTEADY_GPU_CFL={raw:?}"))?;
        }
        if let Ok(raw) = std::env::var("FAST_UNSTEADY_GPU_THETA") {
            cfg.solver.theta_stab = raw
                .trim()
                .parse::<f32>()
                .map_err(|_| format!("invalid FAST_UNSTEADY_GPU_THETA={raw:?}"))?;
        }
        cfg.validate()?;
        Ok(cfg)
    }

    /// Convert a [`FlowAreaSoa`] into a POD [`GpuMeshInput`] ready for Hilbert + `AoSoA-32` GPU upload.
    pub fn flow_area_soa_to_gpu_input(soa: &FlowAreaSoa) -> Result<GpuMeshInput, String> {
        let mesh = &soa.mesh;
        let tables = &soa.tables;
        let n = mesh.physical_cell_count;
        let f = mesh.face_count;
        let (face_dx, _) = compute_face_distances(mesh)?;

        // Slice cell HTAB CSR to physical cells only (ghost cells have empty curves).
        let cell_htab_end = tables.cell_offsets[n] as usize;
        let cell_htab_offsets = tables.cell_offsets[..=n].to_vec();
        let cell_htab_elev = tables.cell_elev[..cell_htab_end].to_vec();
        let cell_htab_volume = tables.cell_volume[..cell_htab_end].to_vec();

        Ok(GpuMeshInput {
            physical_cell_count: n,
            face_count: f,
            cell_center_x: mesh.cell_center_x[..n].to_vec(),
            cell_center_y: mesh.cell_center_y[..n].to_vec(),
            cell_min_elev: mesh.cell_min_elev[..n].to_vec(),
            cell_surface_area: mesh.cell_surface_area[..n].to_vec(),
            cell_htab_offsets,
            cell_htab_elev,
            cell_htab_volume,
            face_cell_a: mesh.face_cell_a.clone(),
            face_cell_b: mesh.face_cell_b.clone(),
            face_length: mesh.face_length.clone(),
            face_min_elev: mesh.face_min_elev.clone(),
            face_dx,
            face_normal_x: mesh.face_unit_normal_x.clone(),
            face_normal_y: mesh.face_unit_normal_y.clone(),
            face_htab_offsets: tables.face_offsets.clone(),
            face_htab_elev: tables.face_elev.clone(),
            face_htab_area: tables.face_area.clone(),
            face_htab_perimeter: tables.face_perimeter.clone(),
            face_htab_manning_n: tables.face_manning_n.clone(),
        })
    }

    fn compute_cell_min_dx(mesh: &MeshSoa, face_dx: &[f64]) -> Vec<f64> {
        let n = mesh.physical_cell_count;
        let mut cell_min_dx = vec![f64::INFINITY; n];
        for (f, &dx) in face_dx.iter().enumerate() {
            let a = mesh.face_cell_a[f] as usize;
            let b = mesh.face_cell_b[f] as usize;
            if a < n && b < n {
                if dx < cell_min_dx[a] {
                    cell_min_dx[a] = dx;
                }
                if dx < cell_min_dx[b] {
                    cell_min_dx[b] = dx;
                }
            }
        }
        for (i, min_dx) in cell_min_dx.iter_mut().enumerate() {
            let area = f64::from(mesh.cell_surface_area[i]);
            let mut perim = 0.0_f64;
            let mut max_len = 0.0_f64;
            for &packed in mesh.cell_faces_packed(i) {
                let (f, _) = unpack_oriented_face(packed);
                let len = f64::from(mesh.face_length[f]);
                perim += len;
                if len > max_len {
                    max_len = len;
                }
            }
            if area > 0.0 && perim > 0.0 {
                let hyd_diam = 4.0 * area / perim;
                if hyd_diam < *min_dx {
                    *min_dx = hyd_diam;
                }
            }
            if area > 0.0 && max_len > 0.0 {
                let min_width = area / max_len;
                if min_width < *min_dx {
                    *min_dx = min_width;
                }
            }
            if !min_dx.is_finite() {
                *min_dx = area.sqrt().max(1.0);
            }
        }
        cell_min_dx
    }

    fn convert_bc_terms(src: &[ImexBoundaryTerm], dst: &mut [GpuBoundaryTerm]) {
        for (s, d) in src.iter().zip(dst.iter_mut()) {
            *d = match *s {
                ImexBoundaryTerm::Closed => GpuBoundaryTerm::Closed,
                ImexBoundaryTerm::Flux { discharge } => GpuBoundaryTerm::Flux { discharge },
                ImexBoundaryTerm::Stage { elevation } => GpuBoundaryTerm::Stage { elevation },
                ImexBoundaryTerm::NormalDepth { energy_slope } => {
                    GpuBoundaryTerm::NormalDepth { energy_slope }
                }
            };
        }
    }

    /// Estimate CFL-safe substep duration accounting for current cell depths, active Stage BCs,
    /// and expected rainfall depth increment over `dt_macro`.
    fn estimate_gpu_cfl_dt(
        area: &FlowArea,
        stage: &[f64],
        cell_min_dx: &[f64],
        bc_driver: &ImexBoundaryDriver,
        sources: &[f64],
        dt_macro: f64,
        config: &GpuModelConfig,
    ) -> f64 {
        let cfl_alpha = config.cfl_alpha;
        let gravity = config.solver.gravity.max(DEFAULT_GRAVITY_FT_S2 * 0.1);
        let mesh = &area.mesh;
        let n = mesh.physical_cell_count;
        let mut dt_min = f64::INFINITY;

        for c in 0..n {
            let z_min = f64::from(mesh.cells[c].minimum_elevation);
            let sa = f64::from(mesh.cells[c].surface_area).max(1.0);
            let rain_dh = (sources[c].max(0.0) * dt_macro) / sa;
            let depth = (stage[c] - z_min).max(0.0) + rain_dh;
            if depth > 1e-6 {
                let dt_c = cfl_alpha * cell_min_dx[c] / (gravity * depth).sqrt();
                if dt_c < dt_min {
                    dt_min = dt_c;
                }
            }
        }

        for &(face, cell, _) in &bc_driver.boundary_faces {
            if let Some(elev) = bc_driver.stage_elevations[face] {
                let depth = elev - f64::from(mesh.cells[cell].minimum_elevation);
                if depth > 1e-6 {
                    let dt_c = cfl_alpha * cell_min_dx[cell] / (gravity * depth).sqrt();
                    if dt_c < dt_min {
                        dt_min = dt_c;
                    }
                }
            }
            // Account for prescribed Flow inflow entering a dry boundary cell.
            if let ImexBoundaryTerm::Flux { discharge } = bc_driver.bc_terms[face]
                && discharge.abs() > 0.0
            {
                let sa = f64::from(mesh.cells[cell].surface_area).max(1.0);
                let est_depth = ((discharge.abs() * dt_macro) / sa).max(1.0);
                let dt_c = cfl_alpha * cell_min_dx[cell] / (gravity * est_depth).sqrt();
                if dt_c < dt_min {
                    dt_min = dt_c;
                }
            }
        }

        dt_min
    }

    #[derive(Default)]
    struct GpuVolumeTally {
        initial_quanta: u128,
        cumulative_net_quanta: i128,
        flux_in_ft3: f64,
        flux_out_ft3: f64,
        source_ft3: f64,
        max_relative_mass_error: f64,
    }

    impl GpuVolumeTally {
        fn record_batch(
            &mut self,
            report: &fast_unsteady_gpu_wgpu::GpuBatchReport,
            current_total_u128: u128,
        ) {
            self.flux_in_ft3 += report.bc_inflow_volume_ft3;
            self.flux_out_ft3 += report.bc_outflow_volume_ft3;
            self.source_ft3 += report.source_volume_ft3;
            self.cumulative_net_quanta += report.net_inflow_quanta;

            let expected = (self.initial_quanta as i128) + self.cumulative_net_quanta;
            let diff = ((current_total_u128 as i128) - expected).abs();
            let denom = expected.abs().max(1) as f64;
            let rel_err = (diff as f64) / denom;
            if rel_err > self.max_relative_mass_error {
                self.max_relative_mass_error = rel_err;
            }
        }

        fn finish(&self, end_volume_ft3: f64) -> VolumeAccounting {
            let init_ft3 = self.initial_quanta as f64 * VOLUME_QUANTUM_INV;
            let error = (end_volume_ft3 - init_ft3)
                - ((self.flux_in_ft3 + self.source_ft3) - self.flux_out_ft3);
            let denominator = init_ft3 + self.flux_in_ft3 + self.source_ft3;
            VolumeAccounting {
                error: (error / FT3_PER_ACRE_FOOT) as f32,
                error_percent: if denominator > 0.0 {
                    ((error / denominator).abs() * 100.0) as f32
                } else {
                    0.0
                },
                flux_in: (self.flux_in_ft3 / FT3_PER_ACRE_FOOT) as f32,
                flux_out: (self.flux_out_ft3 / FT3_PER_ACRE_FOOT) as f32,
                volume_start: (init_ft3 / FT3_PER_ACRE_FOOT) as f32,
                volume_end: (end_volume_ft3 / FT3_PER_ACRE_FOOT) as f32,
                ..VolumeAccounting::default()
            }
        }
    }

    impl Model {
        /// Run a single-area standalone 2D model on GPU via [`WgpuExplicitSolver`], reading
        /// optional `FAST_UNSTEADY_GPU_*` environment overrides.
        pub fn run_gpu(&self, hydrograph_seconds: i64) -> Result<(Output, GpuRunStats), String> {
            let cfg = gpu_model_config_from_env()?;
            self.run_gpu_with_config(hydrograph_seconds, cfg)
        }

        /// Run a single-area standalone 2D model on GPU with an explicit [`GpuModelConfig`].
        pub fn run_gpu_with_config(
            &self,
            hydrograph_seconds: i64,
            config: GpuModelConfig,
        ) -> Result<(Output, GpuRunStats), String> {
            if self.geometry.areas.len() != 1 {
                return Err(format!(
                    "fast-gpu supports single-area standalone 2D plans only (found {} 2D flow areas)",
                    self.geometry.areas.len()
                ));
            }
            if self.pool_connection.is_some() {
                return Err("fast-gpu does not support storage-area pool connections".into());
            }
            if self.mesh_link_count() > 0 {
                return Err("fast-gpu does not support two-mesh SA/2D connections".into());
            }
            if self.native_courant.is_some() {
                return Err("fast-gpu fixed-step output requires a fixed computation clock".into());
            }
            if self.base_step_seconds <= 0
                || hydrograph_seconds <= 0
                || hydrograph_seconds % self.base_step_seconds != 0
            {
                return Err("DSS hydrograph interval must fall on the computation grid".into());
            }
            if self.output_seconds <= 0 || self.output_seconds % self.base_step_seconds != 0 {
                return Err("base step must divide the output interval".into());
            }
            config.validate()?;

            let area = &self.geometry.areas[0];
            let mesh = &area.mesh;
            let setup = &self.areas[0];
            let bc: &[BoundaryLine] = &self.boundaries[0];
            let n_phys = mesh.physical_cell_count;
            let f_count = mesh.faces.len();

            let times = axis(self.start, self.end, self.output_seconds)?;
            let hydrograph_due = |time: i64| time % hydrograph_seconds == 0;

            let mut init_stage = boundary::initial_stage(mesh, bc);
            if let Some(elevation) = self.initial_elevations[0] {
                for z in &mut init_stage {
                    *z = z.max(f64::from(elevation));
                }
            }

            let soa = FlowAreaSoa::from_flow_area(area)?;
            let gpu_input = flow_area_soa_to_gpu_input(&soa)?;
            let cell_min_dx = compute_cell_min_dx(&soa.mesh, &gpu_input.face_dx);

            let mut solver =
                WgpuExplicitSolver::new(&gpu_input, &init_stage, config.solver.clone())
                    .map_err(|e| format!("fast-gpu initialization failed: {e}"))?;
            solver.initialize_manning_equilibrium_velocity();

            let mut bc_driver = ImexBoundaryDriver::new(area, bc);
            bc_driver.update(area, bc, 0.0, None)?;
            let mut gpu_bc_terms = vec![GpuBoundaryTerm::Closed; f_count];
            convert_bc_terms(&bc_driver.bc_terms, &mut gpu_bc_terms);
            solver
                .set_boundaries(&gpu_bc_terms)
                .map_err(|e| e.to_string())?;

            let mut total_substeps = 0usize;
            let mut gpu_compute_s = 0.0_f64;
            let zero_sources = vec![0.0_f64; n_phys];

            // Warmup ramp (batched per warmup macro-step).
            let step_hours = (setup.warm_step_seconds / 3600.0) as f32;
            let area_steps = if step_hours > 0.0 {
                (setup.warm_seconds as f64 / 3600.0 / f64::from(step_hours)) as usize
            } else {
                0
            };
            let ramp_hours = (setup.warm_seconds as f64 * setup.ramp_fraction / 3600.0) as f32;
            for step in 1..=area_steps {
                let weight = if ramp_hours > 0.0 {
                    let elapsed_hours = step as f64 * setup.warm_step_seconds / 3600.0;
                    ((elapsed_hours / f64::from(ramp_hours)) as f32).min(1.0)
                } else {
                    1.0
                };
                bc_driver.update(area, bc, 0.0, Some(weight))?;
                convert_bc_terms(&bc_driver.bc_terms, &mut gpu_bc_terms);
                solver
                    .set_boundaries(&gpu_bc_terms)
                    .map_err(|e| e.to_string())?;
                let dt_cfl = estimate_gpu_cfl_dt(
                    area,
                    solver.stage(),
                    &cell_min_dx,
                    &bc_driver,
                    &zero_sources,
                    setup.warm_step_seconds,
                    &config,
                );
                let k = choose_substeps(setup.warm_step_seconds, dt_cfl, MAX_SUBSTEPS_PER_MACRO);
                let dt_sub = setup.warm_step_seconds / k as f64;
                let rep = solver
                    .step_batch(dt_sub, k)
                    .map_err(|e| format!("fast-gpu warmup failed: {e}"))?;
                solver.readback_state().map_err(|e| e.to_string())?;
                total_substeps += rep.steps_executed;
                gpu_compute_s += rep.wall_seconds;
            }

            // Prepare native output structures, infiltration state, and time-zero snapshot.
            let mut area_output = AreaOutput::new(mesh, bc, times.len(), true);
            debug_assert_eq!(area_output.boundaries.len(), bc.len());
            let _ = boundary_series;
            let mut loss = self.infiltration[0].as_ref().map(CurveNumberLoss::state);
            let mut sources = vec![0.0_f64; n_phys];
            let mut prev_stage = solver.stage().to_vec();
            let mut velocity_envelope_started = vec![false; f_count];

            let mut tally = GpuVolumeTally {
                initial_quanta: solver.total_volume_u128(),
                ..Default::default()
            };

            let wet_count = |stages: &[f64]| -> usize {
                stages
                    .iter()
                    .enumerate()
                    .filter(|&(c, &z)| z > f64::from(mesh.cells[c].minimum_elevation))
                    .count()
            };

            let init_wet = wet_count(solver.stage());
            area_output.iterations.push(AreaIteration {
                inner: 0,
                outer: 0,
                residual: (0.0, -1),
                correction: (0.0, -1),
                trimmed_correction: None,
                status: 1,
                sampled_status: None,
                percent_active: if n_phys > 0 {
                    (100.0 * init_wet as f64 / n_phys as f64) as f32
                } else {
                    0.0
                },
            });
            if let Some(summary) = &mut area_output.summary {
                record_summary(
                    summary,
                    &mut velocity_envelope_started,
                    area,
                    &bc_driver,
                    solver.stage(),
                    solver.velocity(),
                    &prev_stage,
                    0,
                    false,
                    init_wet > 0,
                );
            }

            let base = self.base_step_seconds;
            let mut time = 0i64;
            let mut computation_times = vec![self.start];
            let mut step_seconds = Vec::with_capacity(times.len());
            let mut last_substep_dt = base as f64;
            let mut main_step_count = 0usize;

            for &output_time in &times {
                let target = output_time - self.start;
                while time < target {
                    let step = base.min(target - time);
                    let next = time + step;

                    if let Some(rain) = &self.precipitation {
                        rain.step_depth_ft(0, time as f64, next as f64, &mut sources)?;
                        if let Some(loss_state) = &mut loss {
                            loss_state.route_trial(step as f64, &mut sources)?;
                        }
                        let inv_dt = 1.0 / step as f64;
                        for (rate, cell) in sources.iter_mut().zip(&mesh.cells) {
                            *rate *= inv_dt;
                            if !rate.is_finite() || *rate < 0.0 {
                                return Err(
                                    "rainfall requires finite nonnegative rates in ft/s".into()
                                );
                            }
                            *rate *= f64::from(cell.surface_area);
                        }
                        solver.set_sources(&sources).map_err(|e| e.to_string())?;
                    }

                    bc_driver.update(area, bc, next as f64, None)?;
                    convert_bc_terms(&bc_driver.bc_terms, &mut gpu_bc_terms);
                    solver
                        .set_boundaries(&gpu_bc_terms)
                        .map_err(|e| e.to_string())?;

                    prev_stage.copy_from_slice(solver.stage());

                    let dt_macro = step as f64;
                    let dt_cfl = estimate_gpu_cfl_dt(
                        area,
                        solver.stage(),
                        &cell_min_dx,
                        &bc_driver,
                        &sources,
                        dt_macro,
                        &config,
                    );
                    let k = choose_substeps(dt_macro, dt_cfl, MAX_SUBSTEPS_PER_MACRO);
                    let dt_sub = dt_macro / k as f64;

                    // Batched multi-step submission: all k substeps in ONE GPU command encoder!
                    let rep = solver
                        .step_batch(dt_sub, k)
                        .map_err(|e| format!("fast-gpu step failed at t={time}s: {e}"))?;
                    solver.readback_state().map_err(|e| e.to_string())?;

                    total_substeps += rep.steps_executed;
                    gpu_compute_s += rep.wall_seconds;
                    last_substep_dt = dt_sub;
                    main_step_count += 1;

                    tally.record_batch(&rep, solver.total_volume_u128());

                    if let Some(loss_state) = &mut loss {
                        loss_state.accept_trial();
                    }

                    let mut max_dz = (0.0_f64, -1i32);
                    let mut wet_cells = 0usize;
                    for (c, (&z_new, &z_old)) in solver.stage().iter().zip(&prev_stage).enumerate()
                    {
                        if z_new > f64::from(mesh.cells[c].minimum_elevation) {
                            wet_cells += 1;
                        }
                        let dz = (z_new - z_old).abs();
                        if dz > max_dz.0 {
                            max_dz = (dz, c as i32);
                        }
                    }
                    area_output.iterations.push(AreaIteration {
                        inner: 0,
                        outer: rep.steps_executed as i32,
                        residual: (0.0, -1),
                        correction: (max_dz.0 as f32, max_dz.1),
                        trimmed_correction: None,
                        status: 1,
                        sampled_status: None,
                        percent_active: if n_phys > 0 {
                            (100.0 * wet_cells as f64 / n_phys as f64) as f32
                        } else {
                            0.0
                        },
                    });
                    if let Some(summary) = &mut area_output.summary {
                        record_summary(
                            summary,
                            &mut velocity_envelope_started,
                            area,
                            &bc_driver,
                            solver.stage(),
                            solver.velocity(),
                            &prev_stage,
                            next,
                            main_step_count == 1,
                            wet_cells > 0,
                        );
                    }

                    time = next;
                    computation_times.push(self.start + time);

                    if time < target && hydrograph_due(time) {
                        record_output_row_from_slices(
                            &mut area_output,
                            area,
                            bc,
                            &bc_driver,
                            solver.stage(),
                            solver.discharge(),
                            solver.velocity(),
                            solver.total_volume(),
                            loss.as_ref(),
                            last_substep_dt,
                            false,
                            true,
                        );
                    }
                }

                record_output_row_from_slices(
                    &mut area_output,
                    area,
                    bc,
                    &bc_driver,
                    solver.stage(),
                    solver.discharge(),
                    solver.velocity(),
                    solver.total_volume(),
                    loss.as_ref(),
                    last_substep_dt,
                    true,
                    hydrograph_due(time),
                );
                step_seconds.push(base as f32);
            }

            if let Some(summary) = &mut area_output.summary
                && summary.starting_stage[1].is_empty()
            {
                summary.starting_stage[1] = summary.starting_stage[0].clone();
                summary.starting_velocity[1] = summary.starting_velocity[0].clone();
            }

            let end_volume = solver.total_volume();
            let init_volume = tally.initial_quanta as f64 * VOLUME_QUANTUM_INV;
            area_output.volume_accounting = tally.finish(end_volume);
            area_output.split_volume = [
                (tally.flux_in_ft3 / FT3_PER_ACRE_FOOT) as f32,
                (tally.flux_out_ft3 / FT3_PER_ACRE_FOOT) as f32,
                0.0,
                0.0,
            ];
            area_output.external_volume = [
                init_volume,
                end_volume,
                tally.flux_in_ft3,
                tally.flux_out_ft3,
            ];

            let info = solver.info();
            let stats = GpuRunStats {
                adapter: info.adapter_name.clone(),
                backend: info.backend_name.clone(),
                vram_bytes: info.vram_bytes,
                total_substeps,
                max_relative_mass_error: tally.max_relative_mass_error,
                gpu_compute_s,
                clamp_firings: solver.clamp_firings(),
                clamp_created_ft3: solver.clamp_created_volume(),
            };

            let output = Output {
                times,
                computation_times,
                step_seconds,
                storage_connection: Vec::new(),
                mesh_links: Vec::new(),
                mesh_link_steps: Vec::new(),
                pool_results: None,
                areas: vec![area_output],
            };

            Ok((output, stats))
        }
    }
}

#[cfg(feature = "gpu-wgpu")]
pub use inner::{GpuModelConfig, flow_area_soa_to_gpu_input, gpu_model_config_from_env};

#[cfg(all(test, feature = "gpu-wgpu"))]
mod tests {
    use super::*;
    use crate::boundary::{BoundaryFace, BoundaryKind, BoundaryLine, Hydrograph};
    use crate::dw::StepControls;
    use crate::geometry::{FlowArea, Geometry};
    use crate::htab::{HydraulicTables, Tables};
    use crate::imex::{ImexConfig, PartitionMode};
    use crate::infiltration::CurveNumberLoss;
    use crate::mesh::{Cell, Face, Mesh, OrientedFace};
    use crate::model::{AreaControls, Model};
    use crate::precipitation::GriddedRain;
    use fast_unsteady_gpu_wgpu::probe_wgpu_adapters;
    use fast_unsteady_results::time::parse_datetime;

    fn has_gpu_adapter() -> bool {
        probe_wgpu_adapters().is_ok_and(|v| !v.is_empty())
    }

    fn build_test_area(
        name: &str,
        nx: usize,
        ny: usize,
        dx: f64,
        bed_slope_x: f64,
        manning_n: f32,
        knots: usize,
    ) -> (FlowArea, Vec<usize>, Vec<usize>) {
        let n_phys = nx * ny;
        let total_x = nx as f64 * dx;
        let mut face_points = Vec::with_capacity((nx + 1) * (ny + 1));
        for j in 0..=ny {
            for i in 0..=nx {
                face_points.push([i as f64 * dx, j as f64 * dx]);
            }
        }
        let pt_id = |i: usize, j: usize| j * (nx + 1) + i;
        let cell_id = |i: usize, j: usize| j * nx + i;

        let mut cell_z_min = vec![0.0_f32; n_phys];
        let cell_area = vec![(dx * dx) as f32; n_phys];
        let mut cell_center = vec![[0.0_f64; 2]; n_phys];
        for j in 0..ny {
            for i in 0..nx {
                let c = cell_id(i, j);
                let cx = (i as f64 + 0.5) * dx;
                let cy = (j as f64 + 0.5) * dx;
                cell_center[c] = [cx, cy];
                cell_z_min[c] = (100.0 + bed_slope_x * (total_x - cx)) as f32;
            }
        }

        let mut faces = Vec::new();
        let mut cell_face_lists: Vec<Vec<OrientedFace>> = vec![Vec::new(); n_phys];
        let mut upstream_faces = Vec::new();
        let mut downstream_faces = Vec::new();

        for j in 0..ny {
            for i in 1..nx {
                let ca = cell_id(i - 1, j);
                let cb = cell_id(i, j);
                let f = faces.len();
                let f_min = cell_z_min[ca].max(cell_z_min[cb]);
                faces.push(Face {
                    cells: [ca, cb],
                    points: [pt_id(i, j), pt_id(i, j + 1)],
                    unit_normal: [1.0, 0.0],
                    length: dx as f32,
                    minimum_elevation: f_min,
                });
                cell_face_lists[ca].push(OrientedFace {
                    face: f,
                    orientation: 1,
                });
                cell_face_lists[cb].push(OrientedFace {
                    face: f,
                    orientation: -1,
                });
            }
        }
        for j in 1..ny {
            for i in 0..nx {
                let ca = cell_id(i, j - 1);
                let cb = cell_id(i, j);
                let f = faces.len();
                let f_min = cell_z_min[ca].max(cell_z_min[cb]);
                faces.push(Face {
                    cells: [ca, cb],
                    points: [pt_id(i + 1, j), pt_id(i, j)],
                    unit_normal: [0.0, 1.0],
                    length: dx as f32,
                    minimum_elevation: f_min,
                });
                cell_face_lists[ca].push(OrientedFace {
                    face: f,
                    orientation: 1,
                });
                cell_face_lists[cb].push(OrientedFace {
                    face: f,
                    orientation: -1,
                });
            }
        }

        let mut ghost_centers = Vec::new();
        let mut ghost_z = Vec::new();
        let mut ghost_face_lists: Vec<Vec<OrientedFace>> = Vec::new();
        let mut add_bc_face = |phys: usize, pts: [usize; 2], normal: [f32; 2], mid: [f64; 2]| {
            let ghost = n_phys + ghost_centers.len();
            let f = faces.len();
            let f_min = cell_z_min[phys];
            faces.push(Face {
                cells: [phys, ghost],
                points: pts,
                unit_normal: normal,
                length: dx as f32,
                minimum_elevation: f_min,
            });
            cell_face_lists[phys].push(OrientedFace {
                face: f,
                orientation: 1,
            });
            ghost_centers.push(mid);
            ghost_z.push(f_min);
            ghost_face_lists.push(vec![OrientedFace {
                face: f,
                orientation: -1,
            }]);
            f
        };

        for j in 0..ny {
            let f = add_bc_face(
                cell_id(0, j),
                [pt_id(0, j + 1), pt_id(0, j)],
                [-1.0, 0.0],
                [0.0, (j as f64 + 0.5) * dx],
            );
            upstream_faces.push(f);
        }
        for j in 0..ny {
            let f = add_bc_face(
                cell_id(nx - 1, j),
                [pt_id(nx, j), pt_id(nx, j + 1)],
                [1.0, 0.0],
                [total_x, (j as f64 + 0.5) * dx],
            );
            downstream_faces.push(f);
        }
        for i in 0..nx {
            add_bc_face(
                cell_id(i, 0),
                [pt_id(i, 0), pt_id(i + 1, 0)],
                [0.0, -1.0],
                [(i as f64 + 0.5) * dx, 0.0],
            );
        }
        for i in 0..nx {
            add_bc_face(
                cell_id(i, ny - 1),
                [pt_id(i + 1, ny), pt_id(i, ny)],
                [0.0, 1.0],
                [(i as f64 + 0.5) * dx, ny as f64 * dx],
            );
        }

        let mut cells = Vec::with_capacity(n_phys + ghost_centers.len());
        let mut flat_cell_faces = Vec::new();
        for c in 0..n_phys {
            let [cx, cy] = cell_center[c];
            cell_face_lists[c].sort_by(|a, b| {
                let mid_angle = |of: &OrientedFace| {
                    let [p0, p1] = faces[of.face].points;
                    let mx = 0.5 * (face_points[p0][0] + face_points[p1][0]) - cx;
                    let my = 0.5 * (face_points[p0][1] + face_points[p1][1]) - cy;
                    my.atan2(mx)
                };
                mid_angle(a).total_cmp(&mid_angle(b))
            });
            let start = flat_cell_faces.len();
            flat_cell_faces.extend_from_slice(&cell_face_lists[c]);
            let end = flat_cell_faces.len();
            cells.push(Cell::new(
                cell_center[c],
                cell_z_min[c],
                cell_area[c],
                start..end,
            ));
        }
        for (g_idx, list) in ghost_face_lists.into_iter().enumerate() {
            let start = flat_cell_faces.len();
            flat_cell_faces.extend_from_slice(&list);
            let end = flat_cell_faces.len();
            cells.push(Cell::new(
                ghost_centers[g_idx],
                ghost_z[g_idx],
                0.0,
                start..end,
            ));
        }

        let mesh = Mesh::new(cells, faces, face_points, n_phys, flat_cell_faces);
        let n_total = mesh.cells.len();
        let mut cv_ranges = Vec::with_capacity(n_total);
        let mut cv_values = Vec::with_capacity(n_phys * knots);
        let max_depth = 20.0_f32;
        for c in 0..n_total {
            let start = cv_values.len();
            if c < n_phys {
                let z0 = mesh.cells[c].minimum_elevation;
                let area = mesh.cells[c].surface_area;
                for k in 0..knots {
                    let depth = (k as f32 / (knots - 1) as f32) * max_depth;
                    cv_values.push([z0 + depth, area * depth]);
                }
            }
            cv_ranges.push(start..cv_values.len());
        }

        let f_count = mesh.faces.len();
        let mut fa_ranges = Vec::with_capacity(f_count);
        let mut fa_values = Vec::with_capacity(f_count * knots);
        for f in 0..f_count {
            let start = fa_values.len();
            let z0 = mesh.faces[f].minimum_elevation;
            let len = mesh.faces[f].length;
            for k in 0..knots {
                let depth = (k as f32 / (knots - 1) as f32) * max_depth;
                let flow_area = len * depth;
                let perim = if depth > 0.0 { len } else { 0.0 };
                fa_values.push([z0 + depth, flow_area, perim, manning_n]);
            }
            fa_ranges.push(start..fa_values.len());
        }

        (
            FlowArea {
                name: name.into(),
                mesh,
                tables: HydraulicTables::new(
                    Tables::new(cv_ranges, cv_values),
                    Tables::new(fa_ranges, fa_values),
                ),
            },
            upstream_faces,
            downstream_faces,
        )
    }

    fn default_controls(base_step: i64, warm_seconds: i64) -> AreaControls {
        AreaControls {
            step: StepControls {
                seconds: base_step as f64,
                theta: 1.0,
                stage_tolerance: 1e-4,
                volume_tolerance: 1e-4,
                max_iterations: 20,
            },
            warm_seconds,
            warm_step_seconds: base_step as f64,
            ramp_fraction: 0.5,
        }
    }

    #[cfg(feature = "faer")]
    #[test]
    fn gpu_vs_cpu_imex_and_dw_mild_slope_flood_wave() {
        if !has_gpu_adapter() {
            eprintln!("skipping GPU test: no hardware wgpu adapter available");
            return;
        }
        let slope = 0.0005_f64;
        let (area, up_faces, dn_faces) = build_test_area("Wave2D", 20, 5, 100.0, slope, 0.04, 24);
        let n_phys = area.mesh.physical_cell_count;
        let n_cells = area.mesh.cells.len();

        let flow_bc = BoundaryLine {
            name: "Inflow".into(),
            faces: up_faces
                .iter()
                .map(|&index| BoundaryFace {
                    index,
                    fraction: 1.0 / up_faces.len() as f64,
                })
                .collect(),
            kind: BoundaryKind::Flow {
                series: Hydrograph::from_hours(
                    0.0,
                    vec![0.0, 0.0333333, 0.10],
                    vec![200.0, 800.0, 800.0],
                ),
                energy_slope: slope,
            },
        };
        let nd_bc = BoundaryLine {
            name: "Outflow".into(),
            faces: dn_faces
                .iter()
                .map(|&index| BoundaryFace {
                    index,
                    fraction: 1.0 / dn_faces.len() as f64,
                })
                .collect(),
            kind: BoundaryKind::NormalDepth {
                energy_slope: slope,
            },
        };

        let start = parse_datetime("01JAN2020 00:00:00").unwrap();
        let end = start + 360;
        let model = Model::for_imex_test(
            Geometry { areas: vec![area] },
            None,
            vec![None],
            vec![Some(102.5)],
            vec![vec![flow_bc, nd_bc]],
            vec![default_controls(10, 0)],
            start,
            end,
            60,
            10,
        );

        let dw_out = model
            .run_fixed_step_outputs(crate::dw::faer_solver, 60)
            .unwrap();
        let imex_cfg = ImexConfig {
            partition_mode: PartitionMode::AllExplicit,
            cfl_alpha: 0.45,
            ..Default::default()
        };
        let (imex_out, _) = model.run_imex_with_config(60, imex_cfg).unwrap();
        let (gpu_out, gpu_stats) = model
            .run_gpu_with_config(60, GpuModelConfig::default())
            .unwrap();

        let n_rows = gpu_out.times.len();
        assert_eq!(n_rows, dw_out.times.len());
        assert_eq!(n_rows, imex_out.times.len());

        let last_off = (n_rows - 1) * n_cells;
        let mut max_dw_diff = 0.0_f64;
        let mut max_imex_diff = 0.0_f64;
        for c in 0..n_phys {
            let z_gpu = f64::from(gpu_out.areas[0].water_surface[last_off + c]);
            let z_dw = f64::from(dw_out.areas[0].water_surface[last_off + c]);
            let z_imex = f64::from(imex_out.areas[0].water_surface[last_off + c]);
            max_dw_diff = max_dw_diff.max((z_gpu - z_dw).abs());
            max_imex_diff = max_imex_diff.max((z_gpu - z_imex).abs());
        }

        eprintln!(
            "Mild-slope flood wave ({}): max|GPU - DW| = {max_dw_diff:.5} ft, max|GPU - CPU IMEX| = {max_imex_diff:.5} ft, rel_mass_err = {:.3e}, substeps = {}",
            gpu_stats.adapter, gpu_stats.max_relative_mass_error, gpu_stats.total_substeps
        );
        assert!(
            max_dw_diff <= 0.10,
            "GPU vs DW WSE difference {max_dw_diff:.4} ft exceeded 0.10 ft fast-mode gate"
        );
        assert!(
            max_imex_diff <= 0.02,
            "GPU vs CPU explicit IMEX WSE difference {max_imex_diff:.4} ft exceeded 0.02 ft"
        );
        assert!(
            gpu_stats.max_relative_mass_error < 1e-12,
            "GPU relative mass error {:.3e} >= 1e-12",
            gpu_stats.max_relative_mass_error
        );
    }

    #[test]
    fn model_run_gpu_end_to_end_rain_infiltration_and_boundaries() {
        if !has_gpu_adapter() {
            eprintln!("skipping GPU test: no hardware wgpu adapter available");
            return;
        }
        let slope = 0.001_f64;
        let (area, up_faces, dn_faces) =
            build_test_area("RainBasin", 12, 6, 100.0, slope, 0.035, 20);
        let n_phys = area.mesh.physical_cell_count;
        let n_cells = area.mesh.cells.len();
        let n_faces = area.mesh.faces.len();

        let flow_bc = BoundaryLine {
            name: "UpFlow".into(),
            faces: up_faces
                .iter()
                .map(|&index| BoundaryFace {
                    index,
                    fraction: 1.0 / up_faces.len() as f64,
                })
                .collect(),
            kind: BoundaryKind::Flow {
                series: Hydrograph::from_hours(0.0, vec![0.0, 0.05], vec![120.0, 240.0]),
                energy_slope: slope,
            },
        };
        let stage_bc = BoundaryLine {
            name: "DnStage".into(),
            faces: dn_faces
                .iter()
                .map(|&index| BoundaryFace {
                    index,
                    fraction: 1.0 / dn_faces.len() as f64,
                })
                .collect(),
            kind: BoundaryKind::Stage {
                series: Hydrograph::from_hours(0.0, vec![0.0, 0.05], vec![101.5, 101.5]),
                use_initial_stage: true,
            },
        };

        // Gridded rain + SCS Curve Number infiltration (CN=85, 5% impervious).
        let rain =
            GriddedRain::uniform_for_test(vec![0.0, 180.0, 360.0], vec![0.0, 0.6, 0.4], n_phys);
        let infil = CurveNumberLoss::uniform_for_test(n_phys, 85.0, 0.2, 0.05, 10.0, 24.0);

        let start = parse_datetime("01JAN2020 00:00:00").unwrap();
        let end = start + 180;
        let model = Model::for_imex_test(
            Geometry { areas: vec![area] },
            Some(rain),
            vec![Some(infil)],
            vec![None],
            vec![vec![flow_bc, stage_bc]],
            vec![default_controls(10, 20)],
            start,
            end,
            60,
            10,
        );

        let (out, stats) = model.run_gpu(60).unwrap();
        assert_eq!(out.times.len(), 4); // 0, 60, 120, 180
        assert_eq!(out.computation_times.len(), 19); // 0..=180 by 10s
        assert_eq!(out.step_seconds, vec![10.0; 4]);
        assert!(!stats.adapter.is_empty());
        assert!(!stats.backend.is_empty());
        assert!(stats.vram_bytes > 0);
        assert!(stats.total_substeps >= 20);
        assert!(stats.gpu_compute_s >= 0.0);
        assert!(
            stats.max_relative_mass_error < 1e-12,
            "rel_err={:.3e}",
            stats.max_relative_mass_error
        );

        let a = &out.areas[0];
        assert_eq!(a.water_surface.len(), 4 * n_cells);
        assert_eq!(a.face_velocity.len(), 4 * n_faces);
        assert_eq!(a.cumulative_infiltration_inches.len(), 4 * n_cells);
        assert_eq!(a.boundaries.len(), 2);
        assert_eq!(a.computations.len(), 4);
        assert!(a.summary.is_some());
        assert!(a.volume_accounting.error.abs() < 1e-4);
        // Verify infiltration occurred over the 3-minute storm.
        let last_infil = a.cumulative_infiltration_inches[3 * n_cells];
        assert!(
            last_infil > 0.0,
            "expected positive CN infiltration, got {last_infil}"
        );
    }
}
