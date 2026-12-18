//! Staggered-grid topology from the plan preprocessor.

use fast_unsteady_bundle::hdf::H5;
use fast_unsteady_fd1d::htab::{ZONE2_FLOOR, read_xs_property};
use fast_unsteady_fd1d::steady::XGeometry;
use fast_unsteady_linalg::CsrPattern;

use crate::arithmetic::Arithmetic;
use crate::momentum::FrictionZones;
use crate::pool::LevelPool;

const REACHES: &str = "Geometry/GeomPreprocess/Reach Connections";
const TABLES: &str = "Geometry/Cross Sections/Property Tables";

#[derive(Debug, Clone, Copy)]
pub struct Face {
    /// Reach cell or junction on the upstream side of this cross section.
    pub upstream: Option<usize>,
    /// Reach cell or junction on the downstream side of this cross section.
    pub downstream: Option<usize>,
}

pub struct Grid {
    /// Faces in cross-section order.
    faces: Vec<Face>,
    /// Cells in native matrix order, with junction cells first.
    cells: Vec<CellTable>,
    junction_cells: usize,
    reach_ends: Vec<(usize, usize)>,
    /// Cross-section property tables in face order.
    sections: Vec<Vec<SectionRow>>,
    startup_axes: Vec<StartupAxis>,
    pool: Option<(f64, Vec<usize>)>,
}

struct StartupAxis {
    origin: f32,
    increment: f32,
    bank_stage: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct CellRow {
    pub elevation: f64,
    pub volume: f64,
    pub area: f64,
}

pub struct CellTable(Vec<CellRow>);

#[derive(Debug, Clone, Copy)]
pub struct CellHydraulics {
    pub volume: f64,
    pub surface_area: f64,
}

impl CellTable {
    pub fn rows(&self) -> &[CellRow] {
        &self.0
    }

    /// Piecewise-linear stage-volume evaluation using the segment's constant area.
    pub fn at_stage(&self, stage: f64) -> Result<CellHydraulics, String> {
        if !stage.is_finite() {
            return Err("Q1D cell stage is not finite".into());
        }
        let rows = self.rows();
        let index = rows
            .partition_point(|row| row.elevation < stage)
            .saturating_sub(1);
        let row = rows[index];
        Ok(CellHydraulics {
            volume: if stage <= rows[0].elevation {
                0.0
            } else {
                (stage - row.elevation) * row.area + row.volume
            },
            surface_area: row.area,
        })
    }

    fn set_terminal_area(
        &mut self,
        upstream_widths: [f64; 3],
        downstream_widths: [f64; 3],
        reach_lengths: [f64; 3],
    ) -> Result<(), String> {
        let area = upstream_widths
            .into_iter()
            .zip(downstream_widths)
            .zip(reach_lengths)
            .map(|((up, down), length)| 0.5 * (up + down) * length)
            .sum::<f64>();
        if !area.is_finite() || area <= 0.0 {
            return Err("Q1D terminal storage needs a positive cross-section footprint".into());
        }
        self.0.last_mut().unwrap().area = area;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SectionRow {
    pub elevation: f64,
    /// Left overbank, channel, right overbank.
    pub area: [f64; 3],
    /// The three `Area Ineff` columns, in the stored order.
    pub area_ineff: [f64; 3],
    pub conveyance: [f64; 3],
    pub wetted_perimeter: [f64; 3],
    pub manning_n: [f64; 3],
    pub alpha: f32,
}

impl Grid {
    /// Reads simple cross-section reaches with at most one junction.
    pub fn read(hdf: &H5) -> Result<Self, String> {
        let root = hdf.attrs("")?;
        if root.get("Units System").and_then(|unit| unit.as_text()) != Some("US Customary") {
            return Err("Q1D grid requires US Customary units".into());
        }
        let junctions = if hdf.exists(&format!("{TABLES}/Junction Cell Info"))? {
            read_cells(hdf, "Junction Cell")?
        } else {
            Vec::new()
        };
        if junctions.len() > 1 {
            return Err("Q1D grid: multiple junctions require verified junction ordering".into());
        }
        let river_cells = read_cells(hdf, "Cell")?;
        let sections = read_tables::<3, 23, _>(hdf, "XSEC", false, |row| {
            let zone = |start: usize| std::array::from_fn(|i| f64::from(row[start + i]));
            SectionRow {
                elevation: f64::from(row[0]),
                area: zone(1),
                area_ineff: zone(4),
                conveyance: zone(7),
                wetted_perimeter: zone(10),
                manning_n: zone(13),
                alpha: row[20],
            }
        })?;
        let num_faces = sections.len();
        let startup_property =
            |name| read_xs_property(hdf, name, num_faces).map_err(|error| error.to_string());
        let startup_axes = startup_property("ZSTRT")?
            .into_iter()
            .zip(startup_property("ZINC")?)
            .zip(startup_property("ELV")?)
            .map(|((origin, increment), bank_stage)| StartupAxis {
                origin,
                increment,
                bank_stage,
            })
            .collect();
        let (first_shape, first) = hdf.i32_array(&format!("{REACHES}/ICSU"))?;
        if first_shape != [first.len() as u64] || first.is_empty() {
            return Err("Q1D grid: missing reach extents".into());
        }
        let reach_column = |name: &str| -> Result<Vec<i32>, String> {
            let (shape, data) = hdf.i32_array(&format!("{REACHES}/{name}"))?;
            if shape != first_shape {
                return Err(format!(
                    "Q1D {name}: expected {first_shape:?}, found {shape:?}"
                ));
            }
            Ok(data)
        };
        let last = reach_column("ICSD")?;
        let up_type = reach_column("IUSTYP")?;
        let down_type = reach_column("IDSTYP")?;
        let end_cell = |code: i32, supported: &[i32]| -> Result<Option<usize>, String> {
            if code == 0 {
                return Ok(None);
            }
            if junctions.is_empty() || !supported.contains(&code) {
                return Err(format!("Q1D grid: unsupported reach end type {code}"));
            }
            Ok(Some(0))
        };
        let mut faces = Vec::with_capacity(num_faces);
        let mut next_cell = junctions.len();
        for r in 0..first.len() {
            if first[r] != faces.len() as i32 + 1
                || last[r] <= first[r]
                || last[r] as usize > num_faces
            {
                return Err(format!(
                    "Q1D grid: invalid cross-section range in reach {}",
                    r + 1
                ));
            }
            let mut upstream = end_cell(up_type[r], &[2, 3])?;
            let down = end_cell(down_type[r], &[5, 6])?;
            for _ in first[r]..last[r] {
                faces.push(Face {
                    upstream,
                    downstream: Some(next_cell),
                });
                upstream = Some(next_cell);
                next_cell += 1;
            }
            faces.push(Face {
                upstream,
                downstream: down,
            });
        }
        if faces.len() != num_faces || next_cell != junctions.len() + river_cells.len() {
            return Err("Q1D grid: table counts disagree with reach topology".into());
        }
        Ok(Self {
            faces,
            startup_axes,
            pool: None,
            junction_cells: junctions.len(),
            reach_ends: first
                .into_iter()
                .zip(last)
                .map(|(lo, hi)| (lo as usize - 1, hi as usize - 1))
                .collect(),
            cells: junctions
                .into_iter()
                .chain(river_cells)
                .map(CellTable)
                .collect(),
            sections,
        })
    }

    pub fn faces(&self) -> &[Face] {
        &self.faces
    }

    /// Projects wet cell stages to their faces before external flow overrides.
    pub fn starting_face_stages(&self, cells: &[f64]) -> Result<Vec<f64>, String> {
        if cells.len() != self.cells.len() || cells.iter().any(|stage| !stage.is_finite()) {
            return Err("Q1D face projection needs one finite stage per cell".into());
        }
        Ok(self
            .faces
            .iter()
            .map(|face| {
                [face.upstream, face.downstream]
                    .into_iter()
                    .flatten()
                    .map(|cell| cells[cell])
                    .fold(f64::NEG_INFINITY, f64::max)
            })
            .collect())
    }

    /// Projects the supplied wet cell stages, smoothing a shallow drop in the flow direction.
    pub fn wet_face_stage(
        &self,
        face: usize,
        stages_ft: &[f64],
        discharge_cfs: f64,
    ) -> Result<f64, String> {
        let link = self
            .faces
            .get(face)
            .ok_or_else(|| format!("Q1D face {} is outside the grid", face + 1))?;
        if stages_ft.len() != self.cells.len() || !discharge_cfs.is_finite() {
            return Err("invalid Q1D wet face projection inputs".into());
        }
        let [up, down] = if discharge_cfs < 0.0 {
            [link.downstream, link.upstream]
        } else {
            [link.upstream, link.downstream]
        };
        let (Some(up), Some(down)) = (up, down) else {
            return Ok(stages_ft[up.or(down).unwrap()]);
        };
        let upstream = stages_ft[up];
        let downstream = stages_ft[down];
        let bed = self.cells[up].rows()[0].elevation;
        let drop = bed - self.cells[down].rows()[0].elevation;
        let depth = upstream - bed;
        let face_bed = self.sections[face][0].elevation;
        if drop <= 0.0 || upstream <= downstream || upstream <= face_bed || depth >= 2.0 * drop {
            return Ok(upstream.max(downstream));
        }

        let base = face_bed.max(downstream);
        let base_depth = base - bed;
        let adjusted = base + ((depth * depth) - (base_depth * base_depth)) / (2.0 * drop);
        Ok(if depth > drop {
            (((2.0 * drop) - depth) * adjusted + (depth - drop) * upstream) / drop
        } else {
            adjusted
        })
    }

    pub fn cells(&self) -> &[CellTable] {
        &self.cells
    }

    pub(crate) fn with_pool(
        mut self,
        pool: LevelPool,
        river_cells: Vec<usize>,
    ) -> Result<Self, String> {
        if self.pool.is_some()
            || self.junction_cells != 0
            || self.reach_ends.len() != 1
            || river_cells.is_empty()
            || river_cells.iter().any(|&cell| cell >= self.cells.len())
            || river_cells.windows(2).any(|pair| pair[1] <= pair[0])
        {
            return Err("Q1D lateral pool requires ordered links within one river reach".into());
        }
        for face in &mut self.faces {
            face.upstream = face.upstream.map(|cell| cell + 1);
            face.downstream = face.downstream.map(|cell| cell + 1);
        }
        self.cells.insert(
            0,
            CellTable(vec![CellRow {
                elevation: pool.minimum_stage_ft,
                volume: 0.0,
                area: pool.surface_area_ft2,
            }]),
        );
        self.pool = Some((
            pool.initial_stage_ft,
            river_cells.into_iter().map(|cell| cell + 1).collect(),
        ));
        Ok(self)
    }

    pub fn initial_pool_stage_ft(&self) -> Option<f64> {
        self.pool.as_ref().map(|(stage, _)| *stage)
    }

    /// River cells linked to pool cell 0, in lateral segment order.
    pub fn pool_river_cells(&self) -> &[usize] {
        self.pool.as_ref().map_or(&[], |(_, cells)| cells)
    }

    pub(crate) fn reach_extents(&self) -> &[(usize, usize)] {
        &self.reach_ends
    }

    pub(crate) fn junction_cells(&self) -> usize {
        self.junction_cells
    }

    /// Whether this grid has one reach and no junction cells.
    pub fn is_single_reach(&self) -> bool {
        self.reach_ends.len() == 1 && self.junction_cells == 0
    }

    /// Extend storage above the last elevation by the full cross-section footprint.
    pub(crate) fn with_coupled_terminal_storage(mut self, hdf: &H5) -> Result<Self, String> {
        const XS: &str = "Geometry/Cross Sections";
        let count = self.faces.len();
        if !self.is_single_reach() || self.cells.len() + 1 != count {
            return Err("Q1D terminal storage requires one unbranched reach".into());
        }
        let (info_shape, info) = hdf.i32_array(&format!("{XS}/Station Elevation Info"))?;
        let (point_shape, point_data) = hdf.f32_array(&format!("{XS}/Station Elevation Values"))?;
        if info_shape != [count as u64, 2] || point_shape.len() != 2 || point_shape[1] != 2 {
            return Err(
                "Q1D terminal storage requires one station-elevation profile per face".into(),
            );
        }
        let (points, _) = point_data.as_chunks::<2>();
        let attrs = format!("{XS}/Attributes");
        let left_bank = hdf.compound_number(&attrs, "Left Bank")?;
        let right_bank = hdf.compound_number(&attrs, "Right Bank")?;
        let left_length = hdf.compound_number(&attrs, "Len Left")?;
        let channel_length = hdf.compound_number(&attrs, "Len Channel")?;
        let right_length = hdf.compound_number(&attrs, "Len Right")?;
        if [
            left_bank.len(),
            right_bank.len(),
            left_length.len(),
            channel_length.len(),
            right_length.len(),
        ] != [count; 5]
        {
            return Err("Q1D terminal storage geometry dimensions differ from the grid".into());
        }
        let (profile_ranges, _) = info.as_chunks::<2>();
        let widths = profile_ranges
            .iter()
            .enumerate()
            .map(|(face, &[offset, size])| {
                let start = offset as usize;
                let profile = (offset >= 0 && size >= 2)
                    .then(|| points.get(start..start + size as usize))
                    .flatten()
                    .ok_or_else(|| {
                        format!("Q1D face {} has no station-elevation profile", face + 1)
                    })?;
                let stations = [
                    f64::from(profile[0][0]),
                    left_bank[face],
                    right_bank[face],
                    f64::from(profile[profile.len() - 1][0]),
                ];
                let widths = std::array::from_fn(|zone| stations[zone + 1] - stations[zone]);
                if widths
                    .iter()
                    .any(|width| !width.is_finite() || *width < 0.0)
                {
                    return Err(format!("Q1D face {} has invalid bank stations", face + 1));
                }
                Ok(widths)
            })
            .collect::<Result<Vec<_>, String>>()?;
        for (up, pair) in widths.windows(2).enumerate() {
            let cell = self.faces[up]
                .downstream
                .ok_or("Q1D terminal storage face has no downstream cell")?;
            let lengths = [left_length[up], channel_length[up], right_length[up]];
            if lengths
                .iter()
                .any(|length| !length.is_finite() || *length < 0.0)
            {
                return Err(format!("Q1D face {} has invalid reach lengths", up + 1));
            }
            self.cells[cell].set_terminal_area(pair[0], pair[1], lengths)?;
        }
        Ok(self)
    }

    pub fn sections(&self) -> &[Vec<SectionRow>] {
        &self.sections
    }

    /// Face traversal for the continuity row of each real cell.
    pub fn cell_face_order(&self, geometry: &XGeometry) -> Result<Vec<Vec<usize>>, String> {
        if geometry.junctions.len() != self.junction_cells {
            return Err("Q1D execution junction count differs from the grid".into());
        }
        let mut out = vec![Vec::new(); self.cells.len()];
        for (i, face) in self.faces.iter().enumerate() {
            if let Some(upstream) = face.upstream {
                out[upstream].insert(0, i);
            }
            if let Some(downstream) = face.downstream {
                out[downstream].push(i);
            }
        }
        for (cell, j) in geometry.junctions.iter().enumerate() {
            let mut order = Vec::with_capacity(j.up.len() + j.down.len());
            for (&reach, upstream) in
                j.up.iter()
                    .map(|r| (r, true))
                    .chain(j.down.iter().map(|r| (r, false)))
            {
                let &(first, last) = reach
                    .checked_sub(1)
                    .and_then(|r| self.reach_ends.get(r))
                    .ok_or_else(|| "Q1D junction reach is outside the grid".to_string())?;
                let face = if upstream { last } else { first };
                if !out[cell].contains(&face) || order.contains(&face) {
                    return Err("Q1D junction face order differs from the grid".into());
                }
                order.push(face);
            }
            if order.len() != out[cell].len() {
                return Err("Q1D junction faces differ from the execution geometry".into());
            }
            out[cell] = order;
        }
        Ok(out)
    }

    /// Dual lengths in channel, left-overbank, right-overbank order.
    pub fn dual_face_lengths(&self, geometry: &XGeometry) -> Result<Vec<[f64; 3]>, String> {
        if geometry.nodes.len() != self.faces.len()
            || geometry.junctions.len() != self.junction_cells
        {
            return Err("Q1D execution geometry dimensions differ from the grid".into());
        }

        let mut lengths = vec![[0.0; 3]; self.faces.len()];
        for &(first, last) in &self.reach_ends {
            for face in first..last {
                for (zone, index) in [1, 0, 2].into_iter().enumerate() {
                    let half = 0.5 * f64::from(geometry.nodes[face].len[index]);
                    lengths[face][zone] += half;
                    lengths[face + 1][zone] += half;
                }
            }
        }

        for junction in &geometry.junctions {
            let (common, branches, split) = match (junction.up.as_slice(), junction.down.as_slice())
            {
                ([up], down) if !down.is_empty() => (*up, down, true),
                (up, [down]) if !up.is_empty() => (*down, up, false),
                _ => return Err("Q1D junction requires a single reach on one side".into()),
            };
            if branches.len() != junction.zone_lengths.len() {
                return Err("Q1D junction branch lengths differ from the reach list".into());
            }
            let endpoint = |reach: usize, goes_into_junction: bool| {
                let (first, last) = *self.reach_ends.get(reach.checked_sub(1)?)?;
                let face = &self.faces[if goes_into_junction { last } else { first }];
                let cell = if goes_into_junction {
                    face.downstream
                } else {
                    face.upstream
                };
                cell.filter(|&cell| cell < self.junction_cells)
                    .map(|_| if goes_into_junction { last } else { first })
            };
            let common = endpoint(common, split)
                .ok_or_else(|| "Q1D common junction reach differs from the grid".to_string())?;
            for (zone, index) in [1, 0, 2].into_iter().enumerate() {
                let shortest = junction
                    .zone_lengths
                    .iter()
                    .map(|len| f64::from(len[index]))
                    .fold(f64::INFINITY, f64::min);
                let common_half = shortest * 0.5;
                lengths[common][zone] += common_half;
                for (&reach, len) in branches.iter().zip(&junction.zone_lengths) {
                    let face = endpoint(reach, !split)
                        .ok_or_else(|| "Q1D junction branch differs from the grid".to_string())?;
                    lengths[face][zone] += f64::from(len[index]) - common_half;
                }
            }
        }
        if lengths
            .iter()
            .flatten()
            .any(|&length| !length.is_finite() || length <= 0.0)
        {
            return Err("Q1D dual lengths must be finite and positive".into());
        }
        Ok(lengths)
    }

    fn section_segment(&self, face: usize, stage_ft: f64) -> Result<[&SectionRow; 2], String> {
        let rows = self
            .sections
            .get(face)
            .ok_or_else(|| format!("Q1D face {} is outside the grid", face + 1))?;
        if !stage_ft.is_finite() || stage_ft > rows[rows.len() - 1].elevation {
            return Err(format!(
                "Q1D face {} stage {stage_ft} is outside the supported table range",
                face + 1
            ));
        }
        let high = rows.partition_point(|row| row.elevation < stage_ft).max(1);
        Ok([&rows[high - 1], &rows[high]])
    }

    /// Inverts the wet area of an external face against its cross-section table.
    pub fn stage_from_area(&self, face: usize, area_ft2: f64) -> Result<f64, String> {
        let rows = self
            .sections
            .get(face)
            .ok_or_else(|| format!("Q1D face {} is outside the grid", face + 1))?;
        let area = |row: &SectionRow| (row.area[1] + row.area[0]) + row.area[2];
        if !area_ft2.is_finite()
            || area_ft2 <= area(&rows[0])
            || area_ft2 > area(rows.last().unwrap())
        {
            return Err(format!(
                "Q1D face {} area {area_ft2} is outside the table",
                face + 1
            ));
        }
        let high = rows.partition_point(|row| area(row) < area_ft2);
        let [lo, hi] = [&rows[high - 1], &rows[high]];
        let fraction = (area_ft2 - area(lo)) / (area(hi) - area(lo));
        Ok(lo.elevation + fraction * (hi.elevation - lo.elevation))
    }

    /// Computes the initial, alpha-adjusted face velocity in single precision.
    pub fn starting_velocity(
        &self,
        face: usize,
        stage_ft: f32,
        discharge_cfs: f32,
    ) -> Result<f32, String> {
        let [lo, hi] = self.section_segment(face, f64::from(stage_ft))?;
        let axis = &self.startup_axes[face];
        let (lo, hi, fraction) = if stage_ft >= axis.origin {
            let rows = &self.sections[face];
            if !axis.increment.is_finite() || axis.increment <= 0.0 || rows.len() < 3 {
                return Err(format!(
                    "Q1D face {} has an invalid startup table axis",
                    face + 1
                ));
            }
            let index = (stage_ft - axis.origin) / axis.increment + 1.0;
            let row = (index as usize).clamp(1, rows.len() - 2);
            (&rows[row], &rows[row + 1], index - row as f32)
        } else {
            let lower = lo.elevation as f32;
            let upper = hi.elevation as f32;
            (lo, hi, (stage_ft.max(lower) - lower) / (upper - lower))
        };
        let interpolate = |low, high| (high - low) * fraction + low;
        let channel = interpolate(lo.area[1] as f32, hi.area[1] as f32);
        let overbank = |row: &SectionRow| (row.area[0] as f32) + (row.area[2] as f32);
        let overbank = if stage_ft > axis.bank_stage {
            interpolate(overbank(lo), overbank(hi))
        } else {
            0.0
        };
        let area = channel + (overbank + ZONE2_FLOOR);
        let alpha = interpolate(lo.alpha, hi.alpha);
        let velocity = (discharge_cfs / area) * alpha;
        if !velocity.is_finite() {
            return Err(format!(
                "Q1D face {} has an invalid initial velocity",
                face + 1
            ));
        }
        Ok(velocity)
    }

    /// Seeds a coupled FV face from the first regular row when the steady stage
    /// falls between the invert and the regular table.
    pub(crate) fn starting_mesh_velocity(
        &self,
        face: usize,
        stage_ft: f32,
        discharge_cfs: f32,
        invert_ft: f32,
    ) -> Result<f32, String> {
        let axis = &self.startup_axes[face];
        if stage_ft >= axis.origin {
            return self.starting_velocity(face, stage_ft, discharge_cfs);
        }
        if !invert_ft.is_finite() || stage_ft < invert_ft {
            return Err(format!("Q1D face {} starts below its invert", face + 1));
        }

        let fraction = (stage_ft - invert_ft) / (axis.origin - invert_ft);
        let row = &self.sections[face][1];
        let channel = row.area[1] as f32 * fraction;
        let overbank = if stage_ft > axis.bank_stage {
            (row.area[0] as f32 + row.area[2] as f32) * fraction
        } else {
            0.0
        };
        let area = channel + (overbank + ZONE2_FLOOR);
        let velocity = (discharge_cfs / area) * (row.alpha * fraction);
        if !velocity.is_finite() {
            return Err(format!(
                "Q1D face {} has an invalid initial velocity",
                face + 1
            ));
        }
        Ok(velocity)
    }

    /// Interpolates the face properties used by the wet momentum calculation.
    pub fn face_zones(&self, face: usize, stage_ft: f64) -> Result<FrictionZones, String> {
        self.wet_face_zones(face, stage_ft, Arithmetic::Scalar)
    }

    pub(crate) fn wet_face_zones(
        &self,
        face: usize,
        stage_ft: f64,
        arithmetic: Arithmetic,
    ) -> Result<FrictionZones, String> {
        self.face_zones_with_exponent(face, stage_ft, 2.0 / 3.0, arithmetic)
    }

    pub(crate) fn inlet_area_and_conveyance(
        &self,
        face: usize,
        stage_ft: f64,
        arithmetic: Arithmetic,
    ) -> Result<(f64, f64), String> {
        let zones =
            self.face_zones_with_exponent(face, stage_ft, f64::from(2.0_f32 / 3.0), arithmetic)?;
        let [a, b, c] = zones.area_ft2;
        let [k, l, m] = zones.conveyance;
        Ok(((a + b) + c, (k + l) + m))
    }

    fn face_zones_with_exponent(
        &self,
        face: usize,
        stage_ft: f64,
        radius_exponent: f64,
        arithmetic: Arithmetic,
    ) -> Result<FrictionZones, String> {
        let [lo, hi] = self.section_segment(face, stage_ft)?;
        let stage = stage_ft.max(lo.elevation);
        let fraction = (hi.elevation - stage) / (lo.elevation - hi.elevation);
        let interpolate = |low, high| (high - low) * fraction + high;
        let radius = |row: &SectionRow, zone: usize| {
            let perimeter = row.wetted_perimeter[zone];
            if perimeter > 0.0 {
                row.area[zone] / perimeter
            } else {
                0.0
            }
        };

        // Convert the US customary Manning coefficient at each knot before interpolating.
        const MANNING_US_FACTOR: f64 = 1.485_918_577_496_260_7;
        let mut zones = FrictionZones {
            area_ft2: [0.0; 3],
            hydraulic_radius_ft: [0.0; 3],
            conveyance: [0.0; 3],
        };
        for (output, zone) in [1, 0, 2].into_iter().enumerate() {
            let area = interpolate(lo.area[zone], hi.area[zone]);
            let radius = interpolate(radius(lo, zone), radius(hi, zone));
            zones.area_ft2[output] = area;
            zones.hydraulic_radius_ft[output] = radius;
            if area > 0.0 && radius > 0.0 {
                let mut n = [lo.manning_n[zone], hi.manning_n[zone]];
                for n in &mut n {
                    if *n <= 0.0 {
                        *n = self.sections[face]
                            .iter()
                            .map(|row| row.manning_n[zone])
                            .find(|&value| value > 0.0)
                            .ok_or_else(|| {
                                format!("Q1D face {} has missing roughness", face + 1)
                            })?;
                    }
                    *n /= MANNING_US_FACTOR;
                }
                zones.conveyance[output] =
                    arithmetic.conveyance(area, radius, radius_exponent, interpolate(n[0], n[1]));
            }
        }
        Ok(zones)
    }

    /// Forms the upper-triangular pattern for cell-stage corrections.
    pub fn matrix_pattern(&self) -> CsrPattern {
        let n = self.cells.len();
        let mut rows: Vec<_> = (0..n).map(|i| vec![i]).collect();
        for face in &self.faces {
            if let (Some(a), Some(b)) = (face.upstream, face.downstream) {
                rows[a.min(b)].push(a.max(b));
            }
        }
        rows[0].extend_from_slice(self.pool_river_cells());
        let mut row_ptr = vec![0];
        let mut col_idx = Vec::new();
        for mut row in rows {
            row.sort_unstable();
            row.dedup();
            col_idx.extend(row);
            row_ptr.push(col_idx.len());
        }
        CsrPattern {
            n,
            row_ptr,
            col_idx,
        }
    }
}

fn read_cells(hdf: &H5, table: &str) -> Result<Vec<Vec<CellRow>>, String> {
    let cells = read_tables::<2, 3, _>(hdf, table, true, |row| CellRow {
        elevation: f64::from(row[0]),
        volume: f64::from(row[1]),
        area: f64::from(row[2]),
    })?;
    if cells
        .iter()
        .flatten()
        .any(|row| row.volume < 0.0 || row.area < 0.0)
    {
        return Err(format!(
            "Q1D {table}: negative storage or wetted surface area"
        ));
    }
    Ok(cells)
}

fn read_tables<const INDEX_WIDTH: usize, const ROW_WIDTH: usize, Row>(
    hdf: &H5,
    table: &str,
    allow_empty: bool,
    parse: impl Fn(&[f32; ROW_WIDTH]) -> Row,
) -> Result<Vec<Vec<Row>>, String> {
    let (info_shape, indexes) = hdf.i32_array(&format!("{TABLES}/{table} Info"))?;
    let (values_shape, values) = hdf.f32_array(&format!("{TABLES}/{table} Value"))?;
    let (indexes, extra_indexes) = indexes.as_chunks::<INDEX_WIDTH>();
    let (values, extra_values) = values.as_chunks::<ROW_WIDTH>();
    if info_shape != [indexes.len() as u64, INDEX_WIDTH as u64]
        || values_shape != [values.len() as u64, ROW_WIDTH as u64]
        || !extra_indexes.is_empty()
        || !extra_values.is_empty()
    {
        return Err(format!(
            "Q1D {table}: invalid property table shapes {info_shape:?}, {values_shape:?}"
        ));
    }
    let mut result = Vec::new();
    let mut next_row = 0;
    for entry in indexes {
        let [start, count] = [entry[0], entry[1]];
        if allow_empty && start == 0 && count == 0 {
            continue;
        }
        if start < 0 || start as usize != next_row || count < 2 {
            return Err(format!("Q1D {table}: invalid row range [{start}, {count}]"));
        }
        let end = next_row + count as usize;
        let rows = values
            .get(next_row..end)
            .ok_or_else(|| format!("Q1D {table}: row range [{start}, {count}] exceeds table"))?;
        if rows.iter().flatten().any(|value| !value.is_finite())
            || rows.windows(2).any(|pair| pair[0][0] >= pair[1][0])
        {
            return Err(format!("Q1D {table}: invalid elevations at row {start}"));
        }
        result.push(rows.iter().map(&parse).collect());
        next_row = end;
    }
    if next_row != values.len() {
        return Err(format!("Q1D {table}: unused property table rows"));
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_cross_section_widths_extend_only_the_terminal_storage_segment() {
        let mut table = CellTable(vec![
            CellRow {
                elevation: 10.0,
                volume: 0.0,
                area: 50.0,
            },
            CellRow {
                elevation: 12.0,
                volume: 100.0,
                area: 80.0,
            },
        ]);
        table
            .set_terminal_area([4.0, 10.0, 2.0], [6.0, 14.0, 4.0], [30.0, 20.0, 40.0])
            .unwrap();

        assert_eq!(table.at_stage(11.0).unwrap().volume, 50.0);
        assert_eq!(table.at_stage(12.0).unwrap().volume, 100.0);
        let above = table.at_stage(12.5).unwrap();
        assert_eq!(above.surface_area, 510.0);
        assert_eq!(above.volume, 355.0);
    }

    fn startup_grid() -> Grid {
        let section = |elevation, area, alpha| SectionRow {
            elevation,
            area,
            area_ineff: [0.0; 3],
            conveyance: [0.0; 3],
            wetted_perimeter: [0.0; 3],
            manning_n: [0.0; 3],
            alpha,
        };
        let face_table = vec![
            section(10.0, [0.0; 3], 1.0),
            section(11.0, [4.0, 40.0, 8.0], 1.25),
            section(12.0, [8.0, 80.0, 16.0], 1.25),
        ];
        Grid {
            faces: vec![
                Face {
                    upstream: None,
                    downstream: Some(0),
                },
                Face {
                    upstream: Some(0),
                    downstream: None,
                },
            ],
            cells: vec![CellTable(vec![
                CellRow {
                    elevation: 10.0,
                    volume: 0.0,
                    area: 100.0,
                },
                CellRow {
                    elevation: 11.0,
                    volume: 100.0,
                    area: 100.0,
                },
            ])],
            junction_cells: 0,
            reach_ends: vec![(0, 1)],
            sections: vec![face_table.clone(), face_table],
            startup_axes: (0..2)
                .map(|_| StartupAxis {
                    origin: 11.0,
                    increment: 1.0,
                    bank_stage: 10.25,
                })
                .collect(),
            pool: None,
        }
    }

    #[test]
    fn mesh_startup_scales_area_and_alpha_below_the_regular_table() {
        let grid = startup_grid();
        let expected = (50.0_f32 / (20.0 + (6.0 + ZONE2_FLOOR))) * 0.625;
        assert_eq!(
            grid.starting_mesh_velocity(0, 10.5, 50.0, 10.0),
            Ok(expected)
        );
    }

    #[test]
    fn mesh_startup_respects_invert_bank_and_first_regular_row() {
        let grid = startup_grid();
        assert!(grid.starting_mesh_velocity(0, 9.75, 50.0, 10.0).is_err());
        assert_eq!(grid.starting_mesh_velocity(0, 10.0, 50.0, 10.0), Ok(0.0));
        let at_bank = (50.0_f32 / (10.0 + ZONE2_FLOOR)) * 0.3125;
        assert_eq!(
            grid.starting_mesh_velocity(0, 10.25, 50.0, 10.0),
            Ok(at_bank)
        );
        assert_eq!(
            grid.starting_mesh_velocity(0, 11.0, 50.0, 10.0),
            grid.starting_velocity(0, 11.0, 50.0)
        );
    }
}
