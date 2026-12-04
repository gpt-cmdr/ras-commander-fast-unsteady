//! Level-pool storage and river-to-pool exchange for the FV continuity system.

use fast_unsteady_bundle::Bundle;
use fast_unsteady_fd1d::{
    Refusal,
    initial::InitialState,
    libm::powf,
    steady::{XGeometry, XsSteady},
};
use fast_unsteady_results::{LateralWeirSeries, LateralWeirValues};

use crate::grid::Grid;
use crate::initial::FaceProfile;
use crate::momentum::FaceMomentum;

const STRUCTURE: &str = "Geometry/Structures/Attributes";
const CONNECTIVITY: &str = "Geometry/Structures/Default Weir Connectivity";

pub(crate) struct LevelPool {
    pub(crate) minimum_stage_ft: f64,
    pub(crate) initial_stage_ft: f64,
    pub(crate) surface_area_ft2: f64,
}

/// A signed exchange, with positive flow from the river cell to the pool.
#[derive(Debug, Clone, Copy)]
pub struct PoolExchange {
    pub discharge_cfs: f32,
    pub d_flow_d_river_stage: f32,
    pub d_flow_d_pool_stage: f32,
}

impl PoolExchange {
    pub(crate) fn linearize(
        self,
        dt_s: f64,
        river_stage_ft: f64,
        pool_stage_ft: f64,
    ) -> FaceMomentum {
        let slope = f64::from(self.d_flow_d_river_stage) - f64::from(self.d_flow_d_pool_stage);
        let pressure_ft2 = (0.5 * dt_s) * slope;
        FaceMomentum {
            pressure_ft2,
            constant_ft3: dt_s * f64::from(self.discharge_cfs)
                - pressure_ft2 * (river_stage_ft - pool_stage_ft),
        }
    }
}

/// Read the simple level pool and Headwater XS connectivity for a lateral weir.
/// The grid keeps its river faces and adds one real cell ahead of the river cells.
pub fn attach_lateral_pool(bundle: &Bundle, grid: Grid) -> Result<Grid, String> {
    const POOL: &str = "Geometry/Storage Areas/Attributes";
    const INITIAL: &str = "Event Conditions/Unsteady/Initial Conditions";
    let hdf = &bundle.h5;
    let attrs = hdf.compound_strings(STRUCTURE, &["Type", "US Type", "DS Type"])?;
    if attrs.len() != 1 || attrs[0] != ["Lateral", "XS", "SA"] {
        return Err("Q1D pool requires one lateral connection from a cross section".into());
    }
    let mode = hdf.compound_strings(POOL, &["Mode"])?;
    let area = hdf.compound_f32(POOL, "Avg Area")?;
    let minimum = hdf.compound_f32(POOL, "Min Elev")?;
    let (_, initial) = hdf.f32_array(&format!("{INITIAL}/Storage Area Elevations"))?;
    let fixed = hdf
        .dataset(&format!("{INITIAL}/Storage Area Fixed"))?
        .ok_or("Q1D pool startup has no fixed-stage flag")?
        .read_raw_bytes()
        .map_err(|err| err.to_string())?;
    let ([area], [minimum], [initial]) = (area.as_slice(), minimum.as_slice(), initial.as_slice())
    else {
        return Err("Q1D pool requires one storage area and initial stage".into());
    };
    if mode.len() != 1
        || mode[0] != ["Simple Area"]
        || fixed != [0]
        || !area.is_finite()
        || *area <= 0.0
        || !minimum.is_finite()
        || !initial.is_finite()
        || initial < minimum
    {
        return Err("Q1D pool requires a variable stage and valid constant area".into());
    }
    let faces = headwater_faces(bundle)?;
    let river_cells = faces
        .windows(2)
        .map(|pair| {
            let up = grid.faces().get(pair[0]).and_then(|face| face.downstream);
            let down = grid.faces().get(pair[1]).and_then(|face| face.upstream);
            up.filter(|cell| Some(*cell) == down)
                .ok_or("Q1D lateral headwater sections must flank a river cell")
        })
        .collect::<Result<Vec<_>, _>>()?;
    grid.with_pool(
        LevelPool {
            minimum_stage_ft: f64::from(*minimum),
            initial_stage_ft: f64::from(*initial),
            surface_area_ft2: f64::from(*area) * 43_560.0,
        },
        river_cells,
    )
}

fn headwater_faces(bundle: &Bundle) -> Result<Vec<usize>, String> {
    let cross_sections = bundle.cross_sections().map_err(|err| err.to_string())?;
    bundle
        .h5
        .compound_strings(CONNECTIVITY, &["HW/TW", "RS/FP"])?
        .iter()
        .map(|row| {
            if row[0] != "HW" {
                return Err("Q1D lateral pool requires cross-section headwater connectors".into());
            }
            cross_sections
                .iter()
                .position(|xs| xs[2].trim() == row[1].trim())
                .ok_or_else(|| "Q1D lateral headwater section is outside the grid".into())
        })
        .collect()
}

/// Straight broad-crested Hager weir connecting river sections to a level pool.
pub struct HagerWeir {
    name: String,
    faces: Vec<usize>,
    stations: Vec<f32>,
    river_stations: Vec<String>,
    crest: [f32; 2],
    crest_slope: f32,
    crest_intercept: f32,
    height: f32,
    slope: f32,
    radius: f32,
    gravity: f32,
    fallback: f32,
}

#[derive(Default)]
struct CrestStatistics {
    width: f32,
    depth: f32,
    area: f32,
    coefficient: f32,
    ratio: f32,
}

impl HagerWeir {
    pub fn read(bundle: &Bundle) -> Result<Self, String> {
        let hdf = &bundle.h5;
        let shape = hdf.compound_strings(STRUCTURE, &["Weir Shape"])?;
        if shape.len() != 1 || shape[0] != ["Broad Crested"] {
            return Err("Q1D Hager exchange requires one broad-crested weir".into());
        }
        let parameter = |name| {
            let values = hdf.compound_f32(STRUCTURE, name)?;
            values
                .first()
                .copied()
                .filter(|value| value.is_finite())
                .ok_or_else(|| format!("invalid Q1D Hager parameter {name}"))
        };
        let (shape, profile) = hdf.f32_array("Geometry/Structures/Profile Data")?;
        let [x0, z0, x1, z1] = profile.as_slice() else {
            return Err("Q1D Hager exchange requires a straight crest profile".into());
        };
        let stations = hdf.compound_f32(CONNECTIVITY, "Station")?;
        let faces = headwater_faces(bundle)?;
        let height = parameter("Hagers Height")?;
        let slope = parameter("Hagers Slope")?;
        let radius = parameter("Weir Width")?;
        let fallback = parameter("Hagers Weir Coef")?;
        let gravity = bundle
            .summary
            .plan_parameters
            .get("Gravity")
            .and_then(|attr| attr.as_f64())
            .filter(|value| value.is_finite() && *value > 0.0)
            .ok_or("invalid Q1D Hager gravity")? as f32;
        if shape != [2, 2]
            || profile.iter().any(|value| !value.is_finite())
            || stations.len() != faces.len()
            || stations.len() < 2
            || stations.first() != Some(x0)
            || stations.last() != Some(x1)
            || stations.iter().any(|value| !value.is_finite())
            || stations.windows(2).any(|pair| pair[0] >= pair[1])
            || faces.windows(2).any(|pair| pair[0] + 1 != pair[1])
            || height <= 0.0
            || radius <= 0.0
            || fallback <= 0.0
        {
            return Err("invalid Q1D Hager crest or headwater connections".into());
        }
        let crest_slope = (z0 - z1) / (x0 - x1);
        let attributes = hdf.compound_strings(STRUCTURE, &["River", "Reach", "RS"])?;
        let name = attributes
            .first()
            .filter(|row| row.iter().all(|value| !value.is_empty()))
            .ok_or("Q1D Hager structure has no output name")?
            .join(" ");
        let river_stations = hdf
            .compound_strings(CONNECTIVITY, &["RS/FP"])?
            .into_iter()
            .map(|mut row| row.remove(0))
            .collect();
        Ok(Self {
            name,
            faces,
            stations,
            river_stations,
            crest: [*z0, *z1],
            crest_slope,
            crest_intercept: z0 - x0 * crest_slope,
            height,
            slope,
            radius,
            gravity,
            fallback,
        })
    }

    /// Compute the startup profile and the net exchange applied in its steady calculation.
    pub fn computed_profile(
        &self,
        bundle: &Bundle,
        pool_stage_ft: f32,
    ) -> Result<(FaceProfile, f32), String> {
        let (initial, transfer) =
            InitialState::computed_with_lateral_pool(bundle, self.faces[0], |geometry, z, q| {
                let energy = self
                    .starting_energy_heads(geometry, z, q)
                    .map_err(Refusal::invalid)?;
                let exchanges = self
                    .exchanges(z, f64::from(pool_stage_ft), &energy)
                    .map_err(Refusal::invalid)?;
                Ok(exchanges
                    .into_iter()
                    .map(|exchange| exchange.discharge_cfs)
                    .collect())
            })
            .map_err(|error| error.to_string())?;
        Ok((
            FaceProfile {
                elevation_ft: initial.z.into_iter().map(f64::from).collect(),
                discharge_cfs: initial.q.into_iter().map(f64::from).collect(),
            },
            transfer,
        ))
    }

    /// Capture the steady energy heads that feed the transient Hager coefficient.
    pub fn starting_energy_heads(
        &self,
        geometry: &XGeometry,
        stage_ft: &[f32],
        discharge_cfs: &[f32],
    ) -> Result<Vec<f32>, String> {
        let energy = self
            .faces
            .iter()
            .map(|&face| {
                let node = geometry.nodes.get(face)?;
                let (&stage, &flow) = stage_ft.get(face).zip(discharge_cfs.get(face))?;
                Some(
                    XsSteady::new(node)
                        .hydraulics_at(stage, flow, self.gravity)
                        .eg,
                )
            })
            .collect::<Option<Vec<_>>>()
            .ok_or("Q1D Hager startup profile dimensions differ from the geometry")?;
        Ok(energy
            .windows(2)
            .zip(self.stations.windows(2))
            .map(|(ends, stations)| {
                let crest = (self.crest_at(stations[0]) + self.crest_at(stations[1])) * 0.5;
                (ends[0] + ends[1]) * 0.5 - crest
            })
            .collect())
    }

    /// Evaluate the attached exchange segments at the current face and pool stages.
    pub fn exchanges(
        &self,
        face_stage_ft: &[f32],
        pool_stage_ft: f64,
        starting_energy_heads_ft: &[f32],
    ) -> Result<Vec<PoolExchange>, String> {
        let headwater = self
            .faces
            .iter()
            .map(|&face| face_stage_ft.get(face).copied())
            .collect::<Option<Vec<_>>>()
            .ok_or("Q1D Hager face stage is missing")?;
        self.exchanges_at_headwater(&headwater, pool_stage_ft, starting_energy_heads_ft)
    }

    /// Evaluate from the headwater stages at the crest's connected sections.
    pub fn exchanges_at_headwater(
        &self,
        headwater_ft: &[f32],
        pool_stage_ft: f64,
        starting_energy_heads_ft: &[f32],
    ) -> Result<Vec<PoolExchange>, String> {
        if !pool_stage_ft.is_finite()
            || headwater_ft.len() != self.stations.len()
            || starting_energy_heads_ft.len() + 1 != self.stations.len()
        {
            return Err("invalid Q1D Hager exchange input".into());
        }
        let pool_stage = pool_stage_ft as f32;
        let segments = headwater_ft
            .windows(2)
            .zip(self.stations.windows(2))
            .zip(starting_energy_heads_ft)
            .map(|((headwater, stations), &energy)| {
                if headwater.iter().any(|stage| !stage.is_finite()) || !energy.is_finite() {
                    return Err("Q1D Hager exchange stage is not finite".into());
                }
                Ok(self.segment(
                    [stations[0], stations[1]],
                    [headwater[0], headwater[1]],
                    pool_stage,
                    energy,
                ))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let (weighted_submergence, flow_magnitude) =
            segments
                .iter()
                .fold((0.0, 0.0), |(submergence, flow), (exchange, stats)| {
                    let magnitude = exchange.discharge_cfs.abs();
                    (submergence + magnitude * stats.ratio, flow + magnitude)
                });
        let numeric_gradients =
            flow_magnitude > 0.0 && weighted_submergence / flow_magnitude > 0.75;
        let max_headwater = headwater_ft
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let dz = ((max_headwater - pool_stage).abs() / 10.0).clamp(0.01, 0.1);
        Ok(segments
            .into_iter()
            .enumerate()
            .map(|(i, (mut exchange, _))| {
                if numeric_gradients {
                    let stations = [self.stations[i], self.stations[i + 1]];
                    let headwater = [headwater_ft[i], headwater_ft[i + 1]];
                    let energy = starting_energy_heads_ft[i];
                    let flow =
                        |head, pool| self.segment(stations, head, pool, energy).0.discharge_cfs;
                    exchange.d_flow_d_river_stage = (flow(headwater.map(|z| z + dz), pool_stage)
                        - flow(headwater.map(|z| z - dz), pool_stage))
                        / (dz + dz);
                    // the native routine adds the perturbation in the pool's stored precision.
                    let pool_plus = (pool_stage_ft + f64::from(dz)) as f32;
                    let pool_minus = (pool_stage_ft - f64::from(dz)) as f32;
                    exchange.d_flow_d_pool_stage =
                        (flow(headwater, pool_plus) - flow(headwater, pool_minus)) / (dz + dz);
                }
                exchange
            })
            .collect())
    }

    pub(crate) fn headwater_flows(&self, flow: &[f32]) -> [f32; 2] {
        [flow[self.faces[0]], flow[self.faces[self.faces.len() - 1]]]
    }

    pub(crate) fn trial_discharge(&self, flow: &[f64]) -> f32 {
        flow[self.faces[0]] as f32
    }

    pub(crate) fn result<'a>(
        &'a self,
        cadences: &'a [LateralWeirSeries; 3],
    ) -> LateralWeirValues<'a> {
        LateralWeirValues {
            name: &self.name,
            after_node: self.faces[0],
            schematic_node: self.faces[0],
            stations: &self.stations,
            river_stations: &self.river_stations,
            tailwater_stations: None,
            gate_names: Vec::new(),
            culvert_name: None,
            // The FV pool weir reports its last crest station for both sides.
            report_station: self.stations[self.stations.len() - 1],
            cadences,
            rules: None,
        }
    }

    /// Records the packed segment series and returns the structure discharge.
    pub(crate) fn record(
        &self,
        series: &mut LateralWeirSeries,
        stage: &[f32],
        [flow_us, flow_ds]: [f32; 2],
        pool: f32,
        energy: &[f32],
    ) -> f32 {
        let mut area = 0.0;
        let mut depth: f32 = 0.0;
        let mut width = 0.0;
        let mut ratio = 0.0;
        let mut coefficient = 0.0;
        let mut magnitude = 0.0;
        let mut total = 0.0;
        for (i, &energy) in energy.iter().enumerate() {
            let ([x0, x1], [up, down]) = (
                [self.stations[i], self.stations[i + 1]],
                [stage[self.faces[i]], stage[self.faces[i + 1]]],
            );
            let (exchange, stats) = self.segment([x0, x1], [up, down], pool, energy);
            let q = exchange.discharge_cfs;
            total += q;
            magnitude += q.abs();
            coefficient += q.abs() * stats.coefficient;
            ratio += q.abs() * stats.ratio;
            width += stats.width;
            depth = depth.max(stats.depth);
            area += stats.area;
            series.segment_flow.push(q);
        }
        series.segment_flow.push(0.0);
        series
            .headwater
            .extend(self.faces.iter().map(|&face| stage[face]));
        let left = self.faces[0];
        let right = self.faces[self.faces.len() - 1];
        series.structure.push([
            total,
            total,
            0.5 * (stage[left] + stage[right]),
            pool,
            flow_us,
            flow_ds,
            stage[left],
            stage[right],
        ]);
        series.weir.push([
            total,
            self.stations[0],
            self.stations[self.stations.len() - 1],
            width,
            depth,
            area / width,
            area,
            coefficient / magnitude,
            ratio / magnitude,
        ]);
        total
    }

    fn crest_at(&self, station: f32) -> f32 {
        if Some(&station) == self.stations.first() {
            self.crest[0]
        } else if Some(&station) == self.stations.last() {
            self.crest[1]
        } else {
            self.crest_intercept + station * self.crest_slope
        }
    }

    fn coefficient(&self, water_head: f32, energy_head: f32) -> f32 {
        if energy_head <= water_head {
            return self.fallback;
        }
        let shape = 1.0 - 2.0 / ((powf(energy_head / self.radius, 4.0) + 1.0) * 9.0);
        let depth = (water_head + self.height) / (energy_head + self.height);
        let base = self.height / (energy_head + self.height);
        let acceleration = powf((1.0 - base) / ((3.0 - (depth + depth)) - base), 0.5);
        let correction = 1.0 - self.slope * powf(((1.0 - depth) * 3.0) / (depth - base), 0.5);
        (shape * 0.6 * powf(self.gravity, 0.5) * acceleration * correction).max(0.0)
    }

    fn segment(
        &self,
        [start, end]: [f32; 2],
        [up, down]: [f32; 2],
        pool: f32,
        energy: f32,
    ) -> (PoolExchange, CrestStatistics) {
        let crest = [self.crest_at(start), self.crest_at(end)];
        let slope = (up - down) / (start - end);
        let intercept = up - start * slope;
        let river = [start, end].map(|x| slope * x + intercept);
        let reverse = (river[0] + river[1]) * 0.5 < pool;
        let surface = if reverse { [pool; 2] } else { river };
        let [h0, h1] = [surface[0] - crest[0], surface[1] - crest[1]];
        let mut exchange = PoolExchange {
            discharge_cfs: 0.0,
            d_flow_d_river_stage: 0.0,
            d_flow_d_pool_stage: 0.0,
        };
        if h0 <= 0.0 && h1 <= 0.0 {
            return (exchange, CrestStatistics::default());
        }
        let (mut wet_start, mut wet_end) = (start, end);
        let mut wet_crest = crest;
        let mut wet_surface = surface;
        if h0 < 0.0 || h1 < 0.0 {
            let fraction = f64::from(h0) / (f64::from(h0) - f64::from(h1));
            let cross = (f64::from(start) + f64::from(end - start) * fraction) as f32;
            let elevation =
                (f64::from(crest[0]) + f64::from(crest[1] - crest[0]) * fraction) as f32;
            let side = usize::from(h1 < 0.0);
            wet_crest[side] = elevation;
            wet_surface[side] = elevation;
            if side == 0 {
                wet_start = cross;
            } else {
                wet_end = cross;
            }
        }
        let crest_mean = (wet_crest[0] + wet_crest[1]) * 0.5;
        let high = (wet_surface[0] + wet_surface[1]) * 0.5;
        let low = if reverse {
            ((wet_start * slope + intercept) + (wet_end * slope + intercept)) * 0.5
        } else {
            pool
        };
        let ratio = ((low - crest_mean) / (high - crest_mean)).clamp(0.0, 1.0);
        let high_endpoints = if reverse { [pool; 2] } else { [up, down] };
        let water_head = (high_endpoints[0].max(crest[0]) + high_endpoints[1].max(crest[1])) * 0.5
            - (crest[0] + crest[1]) * 0.5;
        let c = self.coefficient(water_head, energy);
        let (high_slope, high_intercept) = if reverse {
            (0.0, pool)
        } else {
            (slope, intercept)
        };
        let gradient = high_slope - self.crest_slope;
        let (flow, derivative) = if gradient.abs() <= 0.0001 {
            let head = h0.max(0.0);
            let flow = (wet_end - wet_start) * c * powf(head, 1.5);
            (flow, (flow * 1.5) / head.max(0.001))
        } else {
            let offset = high_intercept - self.crest_intercept;
            let clipped_head = |station: f32, head: f32| {
                if head.abs() <= 0.0001 {
                    0.0
                } else {
                    (station * gradient + offset).max(0.0)
                }
            };
            let a = clipped_head(start, h0);
            let b = clipped_head(end, h1);
            (
                (0.4 * c * (powf(b, 2.5) - powf(a, 2.5))) / gradient,
                (c * (powf(b, 1.5) - powf(a, 1.5))) / gradient,
            )
        };
        let discharge = flow * broad_crest_factor(ratio);
        let receiving_derivative = if ratio >= 0.75 {
            -((ratio - 0.75) * derivative) / 0.25
        } else {
            0.0
        };
        if reverse {
            exchange.discharge_cfs = -discharge;
            exchange.d_flow_d_river_stage = -receiving_derivative;
            exchange.d_flow_d_pool_stage = -derivative;
        } else {
            exchange.discharge_cfs = discharge;
            exchange.d_flow_d_river_stage = derivative;
            exchange.d_flow_d_pool_stage = receiving_derivative;
        }
        let width = wet_end - wet_start;
        let lower = if reverse { river } else { [pool; 2] };
        let depth = (surface[0] - crest[0].max(lower[0]))
            .max(surface[1] - crest[1].max(lower[1]))
            .max(0.0);
        (
            exchange,
            CrestStatistics {
                width,
                depth,
                area: (0.5 * width) * (h0.max(0.0) + h1.max(0.0)),
                coefficient: c,
                ratio,
            },
        )
    }
}

// Shared chart arithmetic from the P2a broad-crested exchange.
fn broad_crest_factor(ratio: f32) -> f32 {
    const RATIOS: [f32; 10] = [0.76, 0.84, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 0.995, 1.0];
    const FACTORS: [f32; 10] = [1.0, 0.985, 0.96, 0.93, 0.88, 0.82, 0.72, 0.575, 0.35, 0.0];
    if ratio < RATIOS[0] {
        return 1.0;
    }
    if 1.0 - ratio <= 0.0001 {
        return 0.0;
    }
    let i = RATIOS.partition_point(|&r| r <= ratio);
    let f = (ratio - RATIOS[i - 1]) / (RATIOS[i] - RATIOS[i - 1]);
    f * (FACTORS[i] - FACTORS[i - 1]) + FACTORS[i - 1]
}
