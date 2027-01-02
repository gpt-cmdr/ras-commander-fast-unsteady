//! Land-cover calibration-region series of a 2D-only DW run (HEC-RAS 7.0.2 rules,
//! `docs/calibration-regions.md`).
//!
//! Each region tallies its perimeter flow after every accepted step and writes one row per
//! output time of each live block: interval-mean perimeter flows, storage, the interval volume
//! error and the water-surface statistics of its cells. A fixed-step run has two live blocks
//! (Base Output, DSS Hydrograph Output). A Courant-stepping run has Base Output and DSS
//! Adaptive Hydrograph Output live; its DSS Hydrograph Output block is resampled from the
//! adaptive rows after the run ([`RegionOutput::resample_fixed`]).

use super::AreaRun;
use crate::boundary::InternalLine;
#[cfg(feature = "gpu-amg")]
use crate::cell_beds::CellBeds;
use crate::dw::{FaceTerm, Transfer};
use crate::geometry::{FlowArea, Geometry};
use crate::htab::cell_storage;
use crate::mesh::Mesh;
use crate::same_mesh_link::SameMeshLink;
use fast_unsteady_bundle::Bundle;
use fast_unsteady_bundle::hdf::H5;
use fast_unsteady_h5::build::{attr_str, f32_dataset};
use fast_unsteady_results::ResultsTree;

const LAND_COVER: &str = "Geometry/Land Cover (Manning's n)";
const CUBIC_FEET_PER_ACRE_FOOT: f64 = 43560.0;
/// Native's statistics sentinel: 3.4e38 rounded to float32, held in float64.
const SENTINEL: f64 = f64::from_bits(0x47ef_f933_c000_0000);

/// Number of result series per block, in output order (see [`SERIES`]).
pub(crate) const SERIES_COUNT: usize = 10;
/// Dataset names and units of the region series, in output order.
pub(crate) const SERIES: [(&str, &str); SERIES_COUNT] = [
    ("Flow Roughness Factor", "-"),
    ("Inflow - Perimeter", "cfs"),
    ("Net Inflow - Internal", "cfs"),
    ("Net Inflow - Perimeter", "cfs"),
    ("Outflow - Perimeter", "cfs"),
    ("Volume", "acre-ft"),
    ("Volume Error", "acre-ft"),
    ("WSE Avg", "ft"),
    ("WSE Max", "ft"),
    ("WSE Min", "ft"),
];

/// Static description of every calibration region of the plan.
#[derive(Debug)]
pub(crate) struct CalibrationRegions {
    regions: Vec<Region>,
}

#[derive(Debug)]
struct Region {
    area: usize,
    /// Member cells in `Internal Cells` order.
    cells: Vec<usize>,
    /// Whether each mesh cell (ghost cells included) is a member.
    member: Vec<bool>,
    /// Perimeter faces in `External Faces` order, with the sign that turns the face discharge
    /// into the outflow from the region.
    faces: Vec<(usize, f64)>,
    /// Lowest cell minimum elevation of the members, ft.
    reference: f64,
}

impl Region {
    /// Take the flow (ft³/s) that `lines` put into member cells off the internal net outflow.
    fn book_lines(&self, lines: &[InternalLine], flows: &[f32], internal: &mut f64) {
        let mut flows = flows.iter();
        for line in lines {
            for (cell, &flow) in line.cells.iter().zip(flows.by_ref()) {
                if self.member[cell.cell] {
                    *internal -= f64::from(flow);
                }
            }
        }
    }
}

impl CalibrationRegions {
    /// Perimeter membership and signed outward orientation for local flux deltas.
    pub(super) fn refinement_faces(&self) -> impl Iterator<Item = (usize, usize, f64)> + '_ {
        self.regions.iter().enumerate().flat_map(|(i, region)| {
            region
                .faces
                .iter()
                .map(move |&(face, sign)| (face, i, sign))
        })
    }

    /// Read the regions of the land-cover group; `None` when the plan has none.
    ///
    /// A region with a blank area name and no cells or faces is left out: HEC-RAS 7.0.2 writes no
    /// column for it and its other results do not change (`docs/calibration-regions.md`). A blank
    /// name on a region that owns a cell or a face, on which 7.0.2 stops, and a named region
    /// without cells, for which it writes a column, are refused.
    pub(crate) fn read(bundle: &Bundle, geometry: &Geometry) -> Result<Option<Self>, String> {
        Self::read_from(&bundle.h5, geometry)
    }

    fn read_from(h5: &H5, geometry: &Geometry) -> Result<Option<Self>, String> {
        let attributes = format!("{LAND_COVER}/Attributes");
        if !h5.exists(&attributes)? {
            return Ok(None);
        }
        let names = h5.compound_strings(&attributes, &["2D Area Name"])?;
        if names.is_empty() {
            return Ok(None);
        }
        let mut regions = Vec::with_capacity(names.len());
        for name in &names {
            if name[0].trim().is_empty() {
                regions.push(None);
                continue;
            }
            let area = geometry
                .areas
                .iter()
                .position(|area| area.name == name[0])
                .ok_or_else(|| format!("calibration region names unknown 2D area {:?}", name[0]))?;
            regions.push(Some(Region {
                area,
                cells: Vec::new(),
                member: vec![false; geometry.areas[area].mesh.cells.len()],
                faces: Vec::new(),
                reference: SENTINEL,
            }));
        }
        let membership = format!("{LAND_COVER}/Internal Cells");
        let ids = h5.compound_number(&membership, "Region ID")?;
        let cells = h5.compound_number(&membership, "Cell Index")?;
        for (id, cell) in ids.into_iter().zip(cells) {
            let region = named(&mut regions, id)?;
            let area = &geometry.areas[region.area];
            let cell = index(cell, area.mesh.physical_cell_count)?;
            if area.tables.cell_volume.curve(cell).is_empty() {
                return Err(format!(
                    "calibration region cell {cell} has no volume table"
                ));
            }
            region.cells.push(cell);
            region.member[cell] = true;
            // The reference is the running float64 minimum, in membership order.
            let elevation = f64::from(area.mesh.cells[cell].minimum_elevation);
            region.reference = if region.reference < elevation {
                region.reference
            } else {
                elevation
            };
        }
        let perimeter = format!("{LAND_COVER}/External Faces");
        let ids = h5.compound_number(&perimeter, "Region ID")?;
        let faces = h5.compound_number(&perimeter, "Face Index")?;
        for (id, face) in ids.into_iter().zip(faces) {
            let region = named(&mut regions, id)?;
            let mesh = &geometry.areas[region.area].mesh;
            let face = index(face, mesh.faces.len())?;
            // The first member (in membership order) on either side of the face orients it.
            let [left, right] = mesh.faces[face].cells;
            let member = region
                .cells
                .iter()
                .find(|&&cell| cell == left || cell == right)
                .ok_or_else(|| {
                    format!("calibration region perimeter face {face} has no member cell")
                })?;
            region
                .faces
                .push((face, if *member == left { 1.0 } else { -1.0 }));
        }
        if regions.iter().any(Option::is_none) {
            let interior = format!("{LAND_COVER}/Internal Faces");
            for id in h5.compound_number(&interior, "Region ID")? {
                named(&mut regions, id)?;
            }
        }
        let regions: Vec<Region> = regions.into_iter().flatten().collect();
        if regions.iter().any(|region| region.cells.is_empty()) {
            return Err("calibration region has no physical cells".into());
        }
        Ok((!regions.is_empty()).then_some(Self { regions }))
    }
}

/// The region a membership row belongs to; an error when that region names no 2D area.
fn named(regions: &mut [Option<Region>], id: f64) -> Result<&mut Region, String> {
    let row = index(id, regions.len())?;
    regions[row]
        .as_mut()
        .ok_or_else(|| "calibration region names unknown 2D area \"\"".into())
}

fn index(value: f64, count: usize) -> Result<usize, String> {
    if value >= 0.0 && value < count as f64 && value.fract() == 0.0 {
        Ok(value as usize)
    } else {
        Err(format!(
            "calibration membership index {value} is out of range"
        ))
    }
}

/// Region series of one output block: per series, rows of one value per region.
#[derive(Debug, Default)]
pub struct RegionBlock {
    pub series: [Vec<f32>; SERIES_COUNT],
}

/// Region series of the run. The second block is DSS Hydrograph Output for a fixed-step run
/// and DSS Adaptive Hydrograph Output for a Courant-stepping run.
#[derive(Debug)]
pub struct RegionOutput {
    pub count: usize,
    pub blocks: [RegionBlock; 2],
}

impl RegionOutput {
    /// Rows of block `slot` (0 Base Output, 1 DSS Adaptive Hydrograph Output).
    pub fn rows(&self, slot: usize) -> usize {
        match self.count {
            0 => 0,
            count => self.blocks[slot].series[0].len() / count,
        }
    }

    /// The fixed DSS Hydrograph Output block of a Courant-stepping run: the adaptive block's rows
    /// (`blocks[1]`) resampled at the fixed instants. `adaptive_days` and `fixed_days` are the
    /// blocks' `Time` values (days).
    ///
    /// Native output resamples every series, interval quantities included: a row within 0.3 s of the instant is copied (the earlier
    /// bracketing row is tested first), otherwise the two rows that bracket the instant are
    /// interpolated linearly in float64 on the widened float32 values and rounded to float32.
    /// Times are the days values times 24 (hours, float64).
    pub fn resample_fixed(&self, adaptive_days: &[f64], fixed_days: &[f64]) -> RegionBlock {
        let adaptive = &self.blocks[1];
        let count = self.count;
        let mut block = RegionBlock::default();
        for series in &mut block.series {
            series.reserve(fixed_days.len() * count);
        }
        for row in fixed_rows(adaptive_days, fixed_days) {
            for (target, source) in block.series.iter_mut().zip(&adaptive.series) {
                for region in 0..count {
                    target.push(row.value(|at| source[at * count + region]));
                }
            }
        }
        block
    }
}

/// Where a row of the fixed DSS Hydrograph Output block of a Courant-stepping run comes from:
/// the rule of [`RegionOutput::resample_fixed`], which the same-mesh connection series share.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum FixedRow {
    /// One adaptive row unchanged.
    Copy(usize),
    /// Linear in time between two adaptive rows, at `hours` before, after and at the instant.
    Between { rows: [usize; 2], hours: [f64; 3] },
}

impl FixedRow {
    /// The row's value of the series whose adaptive row `r` holds `at(r)`.
    pub(crate) fn value(&self, at: impl Fn(usize) -> f32) -> f32 {
        match *self {
            Self::Copy(row) => at(row),
            Self::Between {
                rows: [before, after],
                hours: [t1, t2, t],
            } => interpolate(at(before), at(after), t1, t2, t),
        }
    }
}

/// The source of each fixed row, from the `Time` values (days) of the two blocks.
/// `adaptive_days` must hold a row.
pub(crate) fn fixed_rows(adaptive_days: &[f64], fixed_days: &[f64]) -> Vec<FixedRow> {
    let hours: Vec<f64> = adaptive_days.iter().map(|day| day * 24.0).collect();
    let last = hours.len().saturating_sub(1);
    let source = |day: &f64| {
        let instant = day * 24.0;
        let first_at_or_after = hours.partition_point(|&t| t < instant);
        let after = first_at_or_after.min(last);
        let before = first_at_or_after.saturating_sub(1).min(last);
        [before, after]
            .into_iter()
            .find(|&row| (hours[row] - instant).abs() <= RESAMPLE_COPY_HOURS)
            .map_or(
                FixedRow::Between {
                    rows: [before, after],
                    hours: [hours[before], hours[after], instant],
                },
                FixedRow::Copy,
            )
    };
    fixed_days.iter().map(source).collect()
}

/// Native's copy tolerance of the DSS resampler: 0.3 s in hours.
const RESAMPLE_COPY_HOURS: f64 = 0.3 / 3600.0;

/// Double-precision linear interpolation on widened float32 values, rounded to float32.
fn interpolate(y1: f32, y2: f32, t1: f64, t2: f64, t: f64) -> f32 {
    let (y1, y2) = (f64::from(y1), f64::from(y2));
    if t1 == t2 {
        return ((y1 + y2) / 2.0) as f32;
    }
    (y2 + ((y2 - y1) * (t2 - t)) / (t1 - t2)) as f32
}

#[derive(Debug, Default)]
struct Tally {
    /// Cumulative perimeter inflow, perimeter outflow and internal net outflow, ft³.
    cumulative: [f64; 3],
    /// Perimeter inflow and outflow rates of the latest accepted step, rounded to float32 as
    /// native stores them for a block's first row.
    rates: [f32; 2],
    /// Cumulative values at the last write of each block.
    snapshot: [[f64; 3]; 2],
    /// The totals began before model start (HEC-RAS 6.6, [`RegionRun::new`]).
    carried: bool,
    /// Storage at the last write of each block, ft³.
    volume_snapshot: [f64; 2],
    /// Clock of the last write of each block, hours.
    last_write: [f64; 2],
    written: [bool; 2],
    /// Clock of the cached statistics, hours.
    statistics_time: Option<f64>,
    volume: f64,
    /// Average, maximum and minimum water surface, ft.
    surface: [f64; 3],
}

impl Tally {
    /// Book one accepted step's perimeter inflow, perimeter outflow and internal net outflow
    /// rates (ft³/s) over `hours`.
    fn book(&mut self, rates: [f64; 3], hours: f64) {
        self.rates = [rates[0] as f32, rates[1] as f32];
        for (total, rate) in self.cumulative.iter_mut().zip(rates) {
            *total += (rate * hours) * 3600.0;
        }
    }
}

pub(crate) struct RegionRun<'a> {
    refined: bool,
    geometry: &'a CalibrationRegions,
    tallies: Vec<Tally>,
    output: RegionOutput,
}

impl<'a> RegionRun<'a> {
    /// Start the tally, and the engines' tracking of the stage of their last cell-volume
    /// evaluation, at the initial state of the runs.
    ///
    /// The first row of a block reports the latest step's perimeter rates. After a connection
    /// warm-up (combined or two-mesh) those are the last warm-up step's: HEC-RAS 7.0.2 tallies
    /// the warm-up steps and writes their final rates on row 0 (BaldEagle p03 with its region:
    /// 26.25 cfs in, 31.26 cfs out), while the totals start at model start. A region in an area
    /// whose only warm-up is its initial-conditions ramp reports zero (Silver Creek p10, 7.0.2:
    /// a 1 h ramp and 19 regions, all zero), as does an area without a warm-up.
    ///
    /// HEC-RAS 6.6 does not clear the totals at model start. Row 0 of a block then holds the
    /// volumes (ft³) that crossed the perimeter in the combined warm-up steps, and row 1, a mean
    /// over the first interval, counts them again (stock BaldEagle p03: 14,632.2 on row 0 and
    /// 53.81 cfs on row 1, which is 14,632.2 / 600 s above the interval's own 29.42 cfs).
    /// [`AreaRun::region_warmup`] has those totals; only the steps an area takes on its own
    /// book them, so linked meshes keep the 7.0.2 rows (no 6.6 result was compared).
    pub(super) fn new(geometry: &'a CalibrationRegions, runs: &mut [AreaRun<'_>]) -> Self {
        for region in &geometry.regions {
            let run = &mut runs[region.area];
            if run.engine.volume_stage().is_none() {
                run.engine.track_volume_stage(&run.state.stage);
            }
        }
        let mut this = Self::start(geometry);
        let connection_warmed = |run: &AreaRun<'_>| run.warm_steps > run.area_warm_steps;
        if geometry
            .regions
            .iter()
            .any(|r| connection_warmed(&runs[r.area]))
        {
            this.step(runs, 0.0);
            for (region, tally) in geometry.regions.iter().zip(&mut this.tallies) {
                if !connection_warmed(&runs[region.area]) {
                    tally.rates = [0.0; 2];
                }
            }
        }
        for (k, (region, tally)) in geometry.regions.iter().zip(&mut this.tallies).enumerate() {
            if let Some(&totals) = runs[region.area].region_warmup.get(k) {
                tally.cumulative = totals;
                tally.carried = true;
            }
        }
        this
    }

    /// Start an empty tally; the caller tracks the stage of the last cell-volume evaluation.
    pub(crate) fn start(geometry: &'a CalibrationRegions) -> Self {
        Self {
            geometry,
            refined: false,
            tallies: geometry.regions.iter().map(|_| Tally::default()).collect(),
            output: RegionOutput {
                count: geometry.regions.len(),
                blocks: Default::default(),
            },
        }
    }

    /// Start the tally of a single-area run whose engine is not a host engine: the caller
    /// tracks the stage of the last cell-volume evaluation itself.
    #[cfg(feature = "gpu-amg")]
    pub(crate) fn detached(geometry: &'a CalibrationRegions) -> Self {
        Self::start(geometry)
    }

    /// Every region's perimeter faces, region after region in `External Faces` order: the
    /// order [`Self::book_perimeter`] takes their flows in.
    #[cfg(feature = "gpu-amg")]
    pub(crate) fn perimeter_faces(&self) -> Vec<i32> {
        self.geometry
            .regions
            .iter()
            .flat_map(|region| region.faces.iter().map(|&(face, _)| face as i32))
            .collect()
    }

    /// [`Self::step`] from the perimeter face values already evaluated at the accepted stage, in
    /// the order of [`Self::perimeter_faces`], and the [`applied_gates`] of the step.
    #[cfg(feature = "gpu-amg")]
    pub(crate) fn book_perimeter(&mut self, hours: f64, flows: &[f64], gates: &[GateFlow]) {
        let mut at = 0;
        for (region, tally) in self.geometry.regions.iter().zip(&mut self.tallies) {
            let (mut inflow, mut outflow, mut internal) = (0.0_f64, 0.0_f64, 0.0_f64);
            for &(flow, cells) in gates {
                book_gate(flow, cells, &region.member, &mut internal);
            }
            let end = at + region.faces.len();
            for (&(_, sign), &discharge) in region.faces.iter().zip(&flows[at..end]) {
                book_face(sign * discharge, &mut inflow, &mut outflow);
            }
            at = end;
            tally.book([inflow, outflow, internal], hours);
        }
    }

    /// Every region's totals, in region order.
    pub(super) fn totals(&self) -> Vec<[f64; 3]> {
        self.tallies.iter().map(|tally| tally.cumulative).collect()
    }

    /// Refined trials integrate both directions separately on the fine clock.
    /// Only the final, accepted trial reaches these live block totals.
    pub(super) fn step_or_refined(
        &mut self,
        runs: &[AreaRun<'_>],
        hours: f64,
        volumes: Option<Vec<[f64; 3]>>,
    ) {
        self.refined = volumes.is_some();
        let Some(volumes) = volumes else {
            self.step(runs, hours);
            return;
        };
        debug_assert_eq!(volumes.len(), self.tallies.len());
        for (tally, volume) in self.tallies.iter_mut().zip(volumes) {
            for (total, v) in tally.cumulative.iter_mut().zip(volume) {
                *total += v;
            }
            tally.rates = [volume[0], volume[1]].map(|v| (v / (hours * 3600.0)) as f32);
        }
    }

    /// Book the perimeter flow of an accepted step of `hours` (the step's clock increment).
    pub(super) fn step(&mut self, runs: &[AreaRun<'_>], hours: f64) {
        for (area, run) in runs.iter().enumerate() {
            self.step_area(area, run, hours);
        }
    }

    /// [`Self::step`] for the regions of one area.
    pub(super) fn step_area(&mut self, area: usize, run: &AreaRun<'_>, hours: f64) {
        for (region, tally) in self.geometry.regions.iter().zip(&mut self.tallies) {
            if region.area != area {
                continue;
            }
            let (terms, prepared) = run.forcing.prepared_terms();
            let stage = &run.state.stage;
            let (mut inflow, mut outflow, mut internal) = (0.0_f64, 0.0_f64, 0.0_f64);
            // Gate transfers are cell sources: they enter the internal term through the member
            // cells they leave or reach, at the flow the step applied (the held flow plus the
            // upstream tangent to the accepted stage). Crest overflow, a gate face's included,
            // is an ordinary face flow, booked on the perimeter. Ungraded. HEC-RAS 7.0.2 p06
            // result: `Net Inflow - Internal` follows the total gate flow and leaves the weir
            // flow out.
            if run.gate_stage.len() == stage.len() {
                let links = run.same_mesh.iter().copied();
                let stages = [stage, &run.gate_stage[..]];
                for (flow, cells) in
                    applied_gates(links, &run.gate_applied, &run.geometry.mesh, stages)
                {
                    book_gate(flow, cells, &region.member, &mut internal);
                }
            }
            // Internal boundary-condition lines are cell sources: the flow they put into
            // member cells enters the internal term (Silver Creek p10, 7.0.2: each region's
            // `Net Inflow - Internal` is the flow of the lines through its cells).
            region.book_lines(run.internal, &run.line_flows, &mut internal);
            for &(face, sign) in &region.faces {
                // Region accounting evaluates the final face conductance at the accepted
                // stage after the dry-cell clamp. The solver discharge uses the pre-clamp stage.
                let discharge = match terms[face] {
                    FaceTerm::Interior { .. } => {
                        let [left, right] = run.geometry.mesh.faces[face].cells;
                        let pressure = prepared.pressure[face];
                        // Preserve the gradient rounding before applying the hydraulic factor.
                        let gradient = (stage[left] - stage[right]) * pressure.inverse_distance;
                        pressure.factor * gradient
                    }
                    _ => run.state.discharge[face],
                };
                book_face(sign * discharge, &mut inflow, &mut outflow);
            }
            tally.book([inflow, outflow, internal], hours);
        }
    }

    /// Standalone SWE uses the accepted momentum flux on each perimeter face.
    /// `lines` are the internal boundary-condition lines with the flow of each of their cells.
    pub(crate) fn step_swe(
        &mut self,
        discharge: &[f64],
        (lines, flows): (&[InternalLine], &[f32]),
        seconds: f64,
    ) {
        for (region, tally) in self.geometry.regions.iter().zip(&mut self.tallies) {
            let mut internal = 0.0;
            region.book_lines(lines, flows, &mut internal);
            tally.cumulative[2] += internal * seconds;
            let (mut inflow, mut outflow) = (0.0, 0.0);
            for &(face, sign) in &region.faces {
                book_face(sign * discharge[face], &mut inflow, &mut outflow);
            }
            tally.rates = [inflow as f32, outflow as f32];
            tally.cumulative[0] += inflow * seconds;
            tally.cumulative[1] += outflow * seconds;
        }
    }

    /// Write one row of block `slot` (0 Base Output, 1 DSS Hydrograph Output) at the clock
    /// `hours`.
    pub(super) fn write(&mut self, slot: usize, hours: f64, runs: &[AreaRun<'_>]) {
        let refined = self.refined;
        self.write_rows(slot, hours, |region, tally| {
            let run = &runs[region.area];
            let stage = &run.state.stage;
            // The refined balance is evaluated at the accepted stage itself.
            let volume_stage = if refined {
                stage
            } else {
                run.engine.volume_stage().unwrap_or(stage)
            };
            let beds = run.engine.beds();
            let table_stage = |cell, z| beds.stored_stage(cell, z);
            statistics(
                region,
                tally,
                run.geometry,
                stage,
                volume_stage,
                table_stage,
            );
        });
    }

    /// [`Self::write`] of a single-area run from its accepted stage and the stage of its last
    /// cell-volume evaluation.
    #[cfg(feature = "gpu-amg")]
    pub(crate) fn write_area(
        &mut self,
        slot: usize,
        hours: f64,
        area: &FlowArea,
        beds: &CellBeds,
        stage: &[f64],
        volume_stage: &[f64],
    ) {
        let table_stage = |cell, z| beds.stored_stage(cell, z);
        self.write_rows(slot, hours, |region, tally| {
            statistics(region, tally, area, stage, volume_stage, table_stage);
        });
    }

    /// [`Self::write`] of a standalone SWE run: its accepted stage is also its volume stage.
    pub(crate) fn write_swe(&mut self, slot: usize, hours: f64, area: &FlowArea, stage: &[f64]) {
        self.write_rows(slot, hours, |region, tally| {
            statistics(region, tally, area, stage, stage, |_, z| z);
        });
    }

    fn write_rows(&mut self, slot: usize, hours: f64, evaluate: impl Fn(&Region, &mut Tally)) {
        let block = &mut self.output.blocks[slot];
        for (region, tally) in self.geometry.regions.iter().zip(&mut self.tallies) {
            if tally.statistics_time != Some(hours) {
                evaluate(region, tally);
                tally.statistics_time = Some(hours);
            }
            let [cum_in, cum_out, cum_internal] = tally.cumulative;
            let [snap_in, snap_out, snap_internal] = tally.snapshot[slot];
            // Native's float64 sums; additions commute, so `x += y` is native's `y + x`.
            let row = if tally.written[slot] && hours > tally.last_write[slot] {
                let seconds = (hours - tally.last_write[slot]) * 3600.0;
                let rate = |delta: f64| delta * (1.0 / seconds);
                let inflow = rate(cum_in - snap_in);
                let mut net_out = -inflow;
                let outflow = rate(cum_out - snap_out);
                net_out += outflow;
                let internal = rate(snap_internal - cum_internal);
                net_out += rate(cum_internal - snap_internal);
                let error = (tally.volume - tally.volume_snapshot[slot]) + net_out * seconds;
                series_row(inflow, outflow, internal, net_out, error, tally)
            } else {
                // A block's first row, or a repeated clock, reports the latest step's float32
                // rates (zero before any step, the last warm-up step's after a warm-up), not the
                // cumulative totals. Its net comes from the unchanged totals, not from those
                // rates: HEC-RAS 7.0.2 writes -0 after a warm-up (derived BaldEagle p18 and p19).
                let carried = tally.carried && !tally.written[slot];
                let [rate_in, rate_out] = if carried {
                    [cum_in, cum_out]
                } else {
                    tally.rates.map(f64::from)
                };
                let mut net_out = if carried { cum_out - cum_in } else { 0.0 };
                net_out += cum_internal;
                tally.volume_snapshot[slot] = tally.volume;
                let error = (tally.volume - tally.volume_snapshot[slot]) + net_out * 0.0;
                series_row(rate_in, rate_out, -cum_internal, net_out, error, tally)
            };
            // Totals carried into the first row are counted again in the next one.
            if tally.written[slot] || !tally.carried {
                tally.snapshot[slot] = tally.cumulative;
            }
            tally.volume_snapshot[slot] = tally.volume;
            tally.last_write[slot] = hours;
            tally.written[slot] = true;
            for (series, value) in block.series.iter_mut().zip(row) {
                series.push(value);
            }
        }
    }

    pub(crate) fn finish(self) -> RegionOutput {
        self.output
    }
}

/// Book the outflow `q` (ft³/s, positive out of the region) of one perimeter face: its magnitude
/// joins the perimeter inflow or outflow (addition commutes).
fn book_face(q: f64, inflow: &mut f64, outflow: &mut f64) {
    if q < 0.0 {
        *inflow += q.abs();
    } else if q > 0.0 {
        *outflow += q;
    }
}

/// A gate's flow (ft³/s, positive from the first cell of its face to the second) and those cells.
pub(crate) type GateFlow = (f64, [usize; 2]);

/// The gate flows among the transfers `taken` by a step: each held flow plus its upstream tangent
/// from the stage of its evaluation to the accepted one (`[accepted, evaluated]`).
pub(crate) fn applied_gates<'t>(
    links: impl Iterator<Item = &'t SameMeshLink>,
    taken: &[Transfer],
    mesh: &Mesh,
    [stage, gate_stage]: [&[f64]; 2],
) -> Vec<GateFlow> {
    let gate_faces: Vec<usize> = links.flat_map(|link| link.gate_faces()).collect();
    taken
        .iter()
        .filter(|t| gate_faces.contains(&t.face))
        .map(|t| {
            let flow = t.discharge + t.slope * (stage[t.cell] - gate_stage[t.cell]);
            (t.sign * flow, mesh.faces[t.face].cells)
        })
        .collect()
}

/// Book a gate transfer `q` (ft³/s, positive from the face's first cell to its second) in the
/// internal net outflow: it leaves through a member it comes from and enters through a member it
/// reaches, so the two cancel when both cells are members.
fn book_gate(q: f64, [from, to]: [usize; 2], member: &[bool], internal: &mut f64) {
    if member[from] {
        *internal += q;
    }
    if member[to] {
        *internal -= q;
    }
}

/// Push the `Calibration Regions` group of each block (`<block>/Unsteady Time Series` paths)
/// with its series.
pub(crate) fn add_region_series(
    tree: &mut ResultsTree,
    blocks: &[String],
    output: &RegionOutput,
) -> Result<(), String> {
    let values: Vec<&RegionBlock> = output.blocks.iter().collect();
    add_region_blocks(tree, blocks, &values, output.count)
}

/// Push the `Calibration Regions` group of each of `blocks` with the matching `values`.
pub(crate) fn add_region_blocks(
    tree: &mut ResultsTree,
    blocks: &[String],
    values: &[&RegionBlock],
    count: usize,
) -> Result<(), String> {
    if blocks.len() != values.len() {
        return Err("calibration-region block names and series have different counts".into());
    }
    if count == 0 {
        return Err("calibration-region series require at least one region".into());
    }
    for values in values {
        let len = values.series[0].len();
        if !len.is_multiple_of(count) || values.series.iter().any(|series| series.len() != len) {
            return Err("calibration-region series have inconsistent rows".into());
        }
    }
    for (block, values) in blocks.iter().zip(values) {
        let rows = values.series[0].len() / count;
        let root = format!("{block}/Calibration Regions");
        tree.groups
            .push((root.clone(), vec![attr_str("Vol Accounting in", "acre-ft")]));
        let width = [rows as u64, count as u64];
        for ((name, units), series) in SERIES.iter().zip(&values.series) {
            tree.datasets.push(f32_dataset(
                &format!("{root}/{name}"),
                &width,
                series,
                vec![attr_str("Units", units)],
            ));
        }
    }
    Ok(())
}

fn series_row(
    inflow: f64,
    outflow: f64,
    internal: f64,
    net_out: f64,
    error: f64,
    tally: &Tally,
) -> [f32; SERIES_COUNT] {
    let [average, maximum, minimum] = tally.surface;
    [
        1.0,
        inflow as f32,
        internal as f32,
        (-net_out) as f32,
        outflow as f32,
        (tally.volume / CUBIC_FEET_PER_ACRE_FOOT) as f32,
        // Native books the interval error in ft³ under the acre-ft label.
        error as f32,
        average as f32,
        maximum as f32,
        minimum as f32,
    ]
}

/// Storage (at native's last cell-volume evaluation) and water-surface statistics (at the
/// accepted stage) of the region. `table_stage` gives the elevation a cell's volume table is read
/// at (`CellBeds::stored_stage`).
fn statistics(
    region: &Region,
    tally: &mut Tally,
    area: &FlowArea,
    stage: &[f64],
    volume_stage: &[f64],
    table_stage: impl Fn(usize, f64) -> f64,
) {
    let mesh = &area.mesh;
    let tables = &area.tables;
    let reference = region.reference;
    let (mut volume, mut weight, mut weighted) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut maximum, mut minimum) = (-SENTINEL, SENTINEL);
    let mut dry = true;
    for &cell in &region.cells {
        let curve = tables.cell_volume.curve(cell);
        let surface_area = f64::from(mesh.cells[cell].surface_area);
        let z = stage[cell];
        volume += cell_storage(curve, surface_area, table_stage(cell, volume_stage[cell])).0;
        // Native tests the running region volume, not the cell's own: once any member holds
        // water, every later member enters the statistics.
        if volume > 0.0 {
            dry = false;
            maximum = if maximum > z { maximum } else { z };
            minimum = if minimum < z { minimum } else { z };
            let area = wet_area(curve, surface_area, table_stage(cell, z));
            weight += area;
            weighted += area * (z - reference);
        }
    }
    tally.surface = if !dry && weight > 0.0 {
        [weighted / weight + reference, maximum, minimum]
    } else {
        [reference; 3]
    };
    tally.volume = volume;
}

/// Native's plan-view wet area of a cell: the storage slopes interpolated linearly in
/// elevation between table rows, capped at the slope above the table (the surface area).
fn wet_area(curve: &[[f32; 2]], surface_area: f64, z: f64) -> f64 {
    let n = curve.len();
    let elevation = |k: usize| f64::from(curve[k][0]);
    let slope = |k: usize| {
        if k + 1 < n {
            (f64::from(curve[k + 1][1]) - f64::from(curve[k][1]))
                / (elevation(k + 1) - elevation(k))
        } else {
            surface_area
        }
    };
    if elevation(0) >= z {
        return slope(0);
    }
    if z >= elevation(n - 1) {
        return slope(n - 1);
    }
    let upper = curve.partition_point(|row| f64::from(row[0]) < z);
    let value = ((elevation(upper) - z) / (elevation(upper - 1) - elevation(upper)))
        * (slope(upper) - slope(upper - 1))
        + slope(upper);
    let top = slope(n - 1);
    if top < value { top } else { value }
}

#[cfg(all(test, feature = "faer"))]
pub(super) fn add_valley_region(model: &mut super::Model) {
    let mesh = &model.geometry.areas[0].mesh;
    let n = mesh.physical_cell_count;
    let face = model.boundaries[0][0].faces[0].index;
    let sign = if mesh.faces[face].cells[0] < n {
        1.0
    } else {
        -1.0
    };
    // One region covers the whole valley. Only the release crosses its perimeter.
    model.calibration = Some(CalibrationRegions {
        regions: vec![Region {
            area: 0,
            cells: (0..n).collect(),
            member: (0..mesh.cells.len()).map(|i| i < n).collect(),
            faces: vec![(face, sign)],
            reference: mesh.cells[..n]
                .iter()
                .map(|c| f64::from(c.minimum_elevation))
                .fold(f64::INFINITY, f64::min),
        }],
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use fast_unsteady_h5::build::{compound_strings_dataset, compound_type, contiguous};
    use fast_unsteady_h5::{File, H5Type, write_new};

    #[cfg(feature = "faer")]
    #[test]
    fn substep_calibration_integrates_the_release_on_both_clocks() {
        use crate::model::{dw_substep::Config, redo_tests::adaptive_valley};
        let mut model = adaptive_valley(true);
        add_valley_region(&mut model);
        for adaptive in [true, false] {
            if !adaptive {
                model.native_courant = None;
            }
            let mut run = |config| {
                model.substep = config;
                let (output, volume) = if adaptive {
                    let out = model
                        .run_native_courant(crate::dw::faer_solver, 30, 30, false)
                        .unwrap();
                    (
                        out.calibration_regions.unwrap(),
                        out.areas[0].volume_accounting.volume_end,
                    )
                } else {
                    let out = model
                        .run_fixed_step_outputs(crate::dw::faer_solver, 30)
                        .unwrap();
                    (
                        out.calibration_regions.unwrap(),
                        out.areas[0].volume_accounting.volume_end,
                    )
                };
                assert_eq!(output.rows(0), 9);
                (output, volume)
            };
            let (coarse, _) = run(None);
            let (quiet, _) = run(Some(Config {
                tol_ft: 1e6,
                ..Default::default()
            }));
            let (refined, volume) = run(Some(Config {
                max_fraction: 0.5,
                ..Default::default()
            }));
            for slot in 0..2 {
                assert_eq!(quiet.blocks[slot].series, coarse.blocks[slot].series);
                let series = &refined.blocks[slot].series;
                assert_eq!(series[5].last(), Some(&volume));
                // The falling limb ends 3.75 s after 90 s. Only the adaptive
                // 1.875 s pieces sample a nonzero (60 cfs) point on it.
                assert_eq!(series[1][4], if adaptive { 3.75 } else { 0.0 });
                assert_eq!(series[1][2], 120.0);
                assert_ne!(series[8], coarse.blocks[slot].series[8]);
            }
        }
    }

    /// The regions read from a two-cell mesh. `names` are the 2D area names, and the tables hold
    /// (region, index) rows: internal cells, external faces and internal faces.
    fn read_regions(
        tag: &str,
        names: &[&str],
        tables: [&[[i32; 2]]; 3],
    ) -> Result<Option<CalibrationRegions>, String> {
        let path = std::env::temp_dir().join(format!("fu-calreg-{}-{tag}.hdf", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut file = File::default();
        for group in ["Geometry", LAND_COVER] {
            file.group_attrs.push((group.into(), Vec::new()));
        }
        let rows: Vec<_> = names.iter().map(|name| vec![(*name).to_owned()]).collect();
        file.datasets.push(compound_strings_dataset(
            &format!("{LAND_COVER}/Attributes"),
            &[("2D Area Name", 11)],
            &rows,
        ));
        for ((table, index), rows) in [
            ("Internal Cells", "Cell Index"),
            ("External Faces", "Face Index"),
            ("Internal Faces", "Face Index"),
        ]
        .into_iter()
        .zip(tables)
        {
            let int = H5Type::Int {
                size: 4,
                signed: true,
            };
            file.datasets.push(contiguous(
                &format!("{LAND_COVER}/{table}"),
                compound_type(&[("Region ID", int.clone()), (index, int)]),
                &[rows.len() as u64],
                rows.iter()
                    .flatten()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            ));
        }
        write_new(&file, &path).expect("write scratch HDF");
        let area = crate::forcing::tests::two_cell_area();
        let geometry = Geometry { areas: vec![area] };
        let regions = CalibrationRegions::read_from(&H5::open(&path).unwrap(), &geometry);
        let _ = std::fs::remove_file(&path);
        regions
    }

    #[test]
    fn a_blank_region_without_members_is_left_out() {
        let area = crate::forcing::tests::two_cell_area().name;
        // The other region keeps its row number in the membership tables.
        for (tag, names, id) in [
            ("alone", vec![area.as_str()], 0),
            ("first", vec!["", &area], 1),
            ("last", vec![&area, ""], 0),
            ("around", vec!["", &area, "  "], 1),
        ] {
            let tables: [&[[i32; 2]]; 3] = [&[[id, 0]], &[[id, 0], [id, 2]], &[]];
            let read = read_regions(tag, &names, tables).unwrap().unwrap();
            assert_eq!(read.regions.len(), 1, "{tag}");
            assert_eq!(read.regions[0].cells, [0], "{tag}");
            assert_eq!(read.regions[0].faces, [(0, 1.0), (2, 1.0)], "{tag}");
        }
    }

    #[test]
    fn every_other_empty_or_unnamed_region_is_refused() {
        let area = crate::forcing::tests::two_cell_area().name;
        let cells: &[[i32; 2]] = &[[1, 0]];
        let unnamed = "calibration region names unknown 2D area";
        let empty = "calibration region has no physical cells";
        for (tag, names, tables, message) in [
            // A blank name on a region that owns a cell, a perimeter face or an interior face.
            (
                "cell",
                ["", &area],
                [&[[0, 1], [1, 0]][..], &[], &[]],
                unnamed,
            ),
            ("face", ["", &area], [cells, &[[0, 1]], &[]], unnamed),
            ("inner", ["", &area], [cells, &[], &[[0, 2]]], unnamed),
            // A name that no 2D area has, and a named region without cells.
            ("other", ["Elsewhere", &area], [cells, &[], &[]], unnamed),
            ("named", [&area, &area], [cells, &[], &[]], empty),
        ] {
            let error = read_regions(tag, &names, tables).unwrap_err();
            assert!(error.contains(message), "{tag}: {error}");
        }
    }

    #[test]
    fn adaptive_and_fixed_region_blocks_keep_their_independent_shapes() {
        let names = [
            "Base Output",
            "DSS Adaptive Hydrograph Output",
            "DSS Hydrograph Output",
        ]
        .map(|name| format!("{name}/Unsteady Time Series"));
        let row_counts = [2_usize, 4, 3];
        let region_count = 2;
        let blocks = row_counts.map(|rows| RegionBlock {
            series: std::array::from_fn(|_| vec![0.0; rows * region_count]),
        });
        let mut tree = ResultsTree::default();
        add_region_blocks(&mut tree, &names, &blocks.each_ref(), region_count).unwrap();
        assert_eq!(tree.groups.len(), 3);
        assert_eq!(tree.datasets.len(), 30);
        for ((group, rows), datasets) in tree
            .groups
            .iter()
            .zip(row_counts)
            .zip(tree.datasets.as_chunks::<SERIES_COUNT>().0)
        {
            for (dataset, (name, _)) in datasets.iter().zip(SERIES) {
                assert_eq!(dataset.name, format!("{}/{name}", group.0));
                assert_eq!(dataset.shape.as_deref(), Some(&[rows as u64, 2][..]));
            }
        }
    }

    #[test]
    fn region_writer_refuses_incomplete_blocks_before_altering_the_tree() {
        let names = [String::from("Base"), String::from("Adaptive")];
        let valid = RegionBlock {
            series: std::array::from_fn(|_| vec![0.0; 2]),
        };
        let invalid = RegionBlock {
            series: std::array::from_fn(|_| vec![0.0; 3]),
        };
        let mut tree = ResultsTree::default();
        assert!(add_region_blocks(&mut tree, &names, &[&valid], 2).is_err());
        assert!(add_region_blocks(&mut tree, &names, &[&valid, &invalid], 2).is_err());
        assert!(tree.groups.is_empty() && tree.datasets.is_empty());
    }

    #[test]
    fn wet_area_interpolates_slopes_between_rows() {
        let curve = [[0.0, 0.0], [1.0, 10.0], [2.0, 40.0]];
        // Slopes: 10 (row 0), 30 (row 1), 50 (above the table).
        assert_eq!(wet_area(&curve, 50.0, -1.0), 10.0);
        assert_eq!(wet_area(&curve, 50.0, 0.5), 20.0);
        assert_eq!(wet_area(&curve, 50.0, 1.5), 40.0);
        assert_eq!(wet_area(&curve, 50.0, 3.0), 50.0);
        // Capped at the slope above the table.
        assert_eq!(wet_area(&curve, 25.0, 1.5), 25.0);
    }

    #[test]
    fn resample_copies_within_the_tolerance_and_interpolates_between_bracketing_rows() {
        let mut adaptive = RegionBlock::default();
        for (k, series) in adaptive.series.iter_mut().enumerate() {
            let k = k as f32;
            *series = vec![k, 10.0 + k, 20.0 + k, 40.0 + k];
        }
        let output = RegionOutput {
            count: 1,
            blocks: [RegionBlock::default(), adaptive],
        };
        // Rows at 0, 60, 120 and 160 s; instants at 0 and 60 (copied), 90 and 140 (interpolated)
        // and 120.2 s (within 0.3 s of a row: copied).
        let days = |seconds: [f64; 4]| seconds.map(|s| s / 86400.0);
        let fixed = [0.0, 60.0, 90.0, 140.0, 120.2].map(|s| s / 86400.0);
        let block = output.resample_fixed(&days([0.0, 60.0, 120.0, 160.0]), &fixed);
        let first = &block.series[0];
        assert_eq!(first[0], 0.0);
        assert_eq!(first[1], 10.0);
        assert!((first[2] - 15.0).abs() < 1e-5);
        assert!((first[3] - 30.0).abs() < 1e-5);
        assert_eq!(first[4], 20.0);
    }

    /// HEC-RAS 6.6 writes the warm-up volume on row 0 and counts it again on row 1 (stock
    /// BaldEagle p03: 14,632.2, then 53.81 cfs for an interval of 29.42 cfs).
    #[test]
    fn totals_carried_from_a_warm_up_enter_the_first_two_rows() {
        let area = crate::forcing::tests::two_cell_area();
        let geometry = CalibrationRegions {
            regions: vec![Region {
                area: 0,
                cells: vec![0],
                member: vec![true, false, false, false],
                faces: vec![(0, -1.), (2, 1.)],
                reference: 100.,
            }],
        };
        let mut run = RegionRun::start(&geometry);
        run.tallies[0].cumulative = [14_632.2, 600., 0.];
        run.tallies[0].carried = true;
        let stage = [101., 100.5];
        run.write_swe(0, 0., &area, &stage);
        for row in 1..=2 {
            run.step_swe(&[29.42, 0., 1.], (&[], &[]), 600.);
            run.write_swe(0, f64::from(row) / 6., &area, &stage);
        }
        let series = run.finish().blocks[0].series.clone();
        let near = |found: &[f32], wanted: [f32; 3]| {
            for (found, wanted) in found.iter().zip(wanted) {
                assert!((found - wanted).abs() < 2e-3, "{found} {wanted}");
            }
        };
        near(&series[1], [14_632.2, 53.807, 29.42]);
        near(&series[4], [600., 2., 1.]);
    }

    #[test]
    fn swe_regions_integrate_signed_flux_on_independent_clocks() {
        let area = crate::forcing::tests::two_cell_area();
        let geometry = CalibrationRegions {
            regions: vec![Region {
                area: 0,
                cells: vec![0],
                member: vec![true, false, false, false],
                faces: vec![(0, -1.), (2, 1.)],
                reference: 100.,
            }],
        };
        let mut run = RegionRun::start(&geometry);
        let stage = [101., 100.5];
        run.write_swe(0, 0., &area, &stage);
        run.write_swe(1, 0., &area, &stage);
        run.step_swe(&[3., 0., 1.], (&[], &[]), 30.);
        run.write_swe(1, 30. / 3600., &area, &stage);
        run.step_swe(&[-1., 0., 0.], (&[], &[]), 30.);
        run.write_swe(0, 60. / 3600., &area, &stage);
        let result = run.finish();
        assert_eq!(result.blocks[0].series[1], [0., 1.5]);
        assert_eq!(result.blocks[0].series[4], [0., 1.]);
        assert_eq!(result.blocks[1].series[3], [0., 2.]);
        assert_eq!(result.blocks[1].series[7], [101., 101.]);
    }

    #[cfg(feature = "gpu-amg")]
    #[test]
    fn a_resident_step_books_its_gate_flows_in_the_internal_term() {
        let area = crate::forcing::tests::two_cell_area();
        let geometry = CalibrationRegions {
            regions: vec![Region {
                area: 0,
                cells: vec![0],
                member: vec![true, false, false, false],
                faces: vec![(0, -1.), (2, 1.)],
                reference: 100.,
            }],
        };
        let mut run = RegionRun::detached(&geometry);
        let stage = [101., 100.5];
        run.write_swe(0, 0., &area, &stage);
        // A gate takes 5 ft³/s from cell 0, a member, to cell 1; another one stays outside.
        run.book_perimeter(1., &[3., 1.], &[(5., [0, 1]), (7., [1, 2])]);
        run.write_swe(0, 1., &area, &stage);
        let row = |name| {
            let series = SERIES.iter().position(|(series, _)| *series == name);
            run.output.blocks[0].series[series.unwrap()][1]
        };
        assert_eq!(row("Net Inflow - Internal"), -5.);
        assert_eq!(row("Inflow - Perimeter"), 3.);
        assert_eq!(row("Outflow - Perimeter"), 1.);
    }

    #[test]
    fn a_crest_face_on_the_perimeter_is_perimeter_flow() {
        let (mut inflow, mut outflow) = (0.0, 0.0);
        // Crest overflow is an ordinary face flow: one face in, one out of the region.
        book_face(-100.0, &mut inflow, &mut outflow);
        book_face(30.0, &mut inflow, &mut outflow);
        assert_eq!((inflow, outflow), (100.0, 30.0));
    }

    #[test]
    fn a_gate_books_the_internal_term_by_member_cell() {
        // Cells 0 and 1 are members, cell 2 is not.
        let member = [true, true, false];
        let book = |q, cells| {
            let mut internal = 0.0;
            book_gate(q, cells, &member, &mut internal);
            internal
        };
        // Into the region from outside: a negative net outflow. Out of it: positive.
        assert_eq!(book(50.0, [2, 0]), -50.0);
        assert_eq!(book(50.0, [0, 2]), 50.0);
        // Both cells in the region: the two entries cancel.
        assert_eq!(book(50.0, [0, 1]), 0.0);
    }

    #[test]
    fn interpolation_of_equal_times_is_the_mean() {
        assert_eq!(interpolate(1.0, 3.0, 5.0, 5.0, 5.0), 2.0);
    }

    #[test]
    fn sentinel_is_float32_rounded() {
        assert_eq!(SENTINEL, f64::from(3.4e38_f32));
    }
}
