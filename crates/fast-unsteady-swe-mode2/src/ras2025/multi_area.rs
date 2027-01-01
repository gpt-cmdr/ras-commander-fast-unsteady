//! Multiple uncoupled 2D flow areas for Mode 2b (`ras2025-explicit`), on the CPU (Rayon) and on
//! a CUDA device (`ras2025_lts.cu` per-area engines).
//!
//! Black-box checks against HEC-RAS 2025 `0.1.0.5048-dev` show that the reference binary itself
//! currently accepts only one 2D mesh (`Error: Only supporting one mesh currently.`). For files
//! with several uncoupled 2D flow areas (no inter-area structures or connections — any unsupported
//! `Geometry/*` group is refused by name), each area is hydraulically independent and is solved
//! with its own clock, LTS levels, retries, refinements, and volume ledger so every area matches
//! its own single-area `0.1.0.5048-dev` run.
//!
//! Single-area files delegate directly to [`super::load`], [`super::run`], [`super::gpu`], and
//! [`super::output`], keeping their behaviour, output HDF schema, and file hashes bitwise
//! unchanged.

use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

use fast_unsteady_bundle::hdf::H5;
use fast_unsteady_h5::build::f64_dataset;
use fast_unsteady_h5::{Attr, File};

use super::engine::Ledger;
use super::gpu::Library;
use super::lines::{inside, perimeter};
use super::load::{
    AREAS, REFERENCE_VERSION, RawBcLine, Reader, bad, mesh as load_mesh, place_bc_line,
    plan as load_plan, read_bc_lines, read_initial, units, validate_geometry,
};
use super::output::{ENGINES, number};
use super::par::{GRAIN, SERIAL};
use super::problem::{Constants, Mesh, Problem};
use super::run::Report;
use crate::output::FILE_TYPE;
use crate::quarantine::{
    HDF_GROUP, Mode2Error, Mode2Provenance, PhysicsMode, UnqualifiedMode2Token,
};

/// Relative tolerance below which two areas are treated as equidistant from a boundary-line end
/// point and refused as ambiguous rather than guessed.
const TIE_REL_TOL: f64 = 1.0e-6;

/// One or more uncoupled 2D flow areas loaded from a prepared HEC-RAS 2025 file.
#[derive(Debug, Clone)]
pub struct MultiProblem {
    pub areas: Vec<Problem>,
}

impl MultiProblem {
    pub fn is_single(&self) -> bool {
        self.areas.len() == 1
    }

    /// Fails unless every area is sound, area names are unique and valid HDF group segments, and
    /// every area shares the same plan window and settings.
    pub fn check(&self) -> Result<(), Mode2Error> {
        if self.areas.is_empty() {
            return Err(bad("0 2D flow areas"));
        }
        let mut seen = HashSet::with_capacity(self.areas.len());
        let first_plan = &self.areas[0].plan;
        for area in &self.areas {
            let name = area.area.trim();
            if name.is_empty() || name != area.area {
                return Err(bad(format!("invalid 2D flow area name {:?}", area.area)));
            }
            if name.contains(['/', '\\', '\0']) {
                return Err(bad(format!(
                    "2D flow area name {:?} contains a path separator",
                    area.area
                )));
            }
            if !seen.insert(name.to_string()) {
                return Err(bad(format!("duplicate 2D flow area name {:?}", area.area)));
            }
            area.check()?;
            if area.infiltration.is_some() != self.areas[0].infiltration.is_some() {
                return Err(bad(
                    "the infiltration extension must cover all area ledgers",
                ));
            }
            if &area.plan != first_plan {
                return Err(bad(format!(
                    "2D flow area {:?} does not share the plan settings of {:?}",
                    area.area, self.areas[0].area
                )));
            }
        }
        Ok(())
    }

    pub fn total_cells(&self) -> usize {
        self.areas.iter().map(|a| a.mesh.nc).sum()
    }

    pub fn total_faces(&self) -> usize {
        self.areas.iter().map(|a| a.mesh.nf).sum()
    }
}

/// Results of a multi-area run: one [`Report`] per 2D flow area, in input order.
#[derive(Debug, Clone, Default)]
pub struct MultiReport {
    pub areas: Vec<Report>,
    pub wall_s: f64,
}

impl MultiReport {
    /// Fails unless every area report is sound and all areas share the same saved output times.
    pub fn check(&self, p: &MultiProblem) -> Result<(), Mode2Error> {
        if self.areas.len() != p.areas.len() {
            return Err(Mode2Error::Solver(format!(
                "the result is not sound: {} area reports for {} 2D flow areas",
                self.areas.len(),
                p.areas.len()
            )));
        }
        let expected_time = self.areas.first().map(|r| r.rows.time.as_slice());
        for (area, report) in p.areas.iter().zip(&self.areas) {
            report.check(area)?;
            if let Some(time) = expected_time
                && report.rows.time != time
            {
                return Err(Mode2Error::Solver(format!(
                    "the result is not sound: 2D flow area {:?} saved different output times",
                    area.area
                )));
            }
        }
        Ok(())
    }

    pub fn total_rain(&self) -> Option<super::infiltration::Volumes> {
        self.areas.first()?.rain_by_cell.as_ref()?;
        Some(
            self.areas
                .iter()
                .filter_map(|r| r.rain_by_cell.as_ref())
                .flat_map(|cells| cells.iter().copied())
                .sum(),
        )
    }

    pub fn total_start_volume(&self) -> f64 {
        self.areas.iter().map(|r| r.start_volume).sum()
    }

    pub fn total_end_volume(&self) -> f64 {
        self.areas.iter().map(|r| r.end_volume).sum()
    }

    pub fn total_ledger(&self) -> Ledger {
        let mut l = Ledger::default();
        for r in &self.areas {
            l.inflow += r.ledger.inflow;
            l.outflow += r.ledger.outflow;
            l.sources += r.ledger.sources;
            l.not_entered += r.ledger.not_entered;
            l.rain += r.ledger.rain;
            l.rain_missed += r.ledger.rain_missed;
        }
        l
    }

    pub fn total_volume_error(&self) -> f64 {
        let l = self.total_ledger();
        let start = self.total_start_volume();
        let gained = self.total_end_volume() - start;
        let scale = start.abs() + l.inflow + l.sources + l.rain;
        (gained - (l.inflow + l.sources + l.rain - l.outflow)) / scale.max(1.0)
    }

    pub fn total_steps(&self) -> u64 {
        self.areas.iter().map(|r| r.steps).sum()
    }

    pub fn total_warm_up_steps(&self) -> u64 {
        self.areas.iter().map(|r| r.warm_up_steps).sum()
    }

    pub fn total_retries(&self) -> u64 {
        self.areas.iter().map(|r| r.retries).sum()
    }

    pub fn total_refined(&self) -> u64 {
        self.areas.iter().map(|r| r.refined).sum()
    }
}

/// Squared Euclidean distance from `p` to the closest point on the closed perimeter `ring`.
fn min_perimeter_dist2(m: &Mesh, ring: &[u32], p: [f64; 2]) -> f64 {
    let mut best = f64::INFINITY;
    for &f in ring {
        let [a, b] = m.ends[f as usize];
        let d = [b[0] - a[0], b[1] - a[1]];
        let denom = d[0] * d[0] + d[1] * d[1];
        let t = (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / denom).clamp(0.0, 1.0);
        let e = [a[0] + t * d[0] - p[0], a[1] + t * d[1] - p[1]];
        let dist2 = e[0] * e[0] + e[1] * e[1];
        if dist2 < best {
            best = dist2;
        }
    }
    best
}

/// Finds the unique area strictly nearest to point `p`, refusing ties between the two closest areas.
fn nearest_area(
    line_name: &str,
    area_names: &[String],
    meshes: &[Mesh],
    rings: &[Vec<u32>],
    p: [f64; 2],
) -> Result<usize, Mode2Error> {
    let mut best = (f64::INFINITY, 0usize);
    let mut second = (f64::INFINITY, 0usize);
    for (idx, (mesh, ring)) in meshes.iter().zip(rings).enumerate() {
        let d2 = min_perimeter_dist2(mesh, ring, p);
        if d2 < best.0 {
            second = best;
            best = (d2, idx);
        } else if d2 < second.0 {
            second = (d2, idx);
        }
    }
    let d_best = best.0.sqrt();
    let d_second = second.0.sqrt();
    if d_second - d_best <= TIE_REL_TOL * d_second.max(1.0) {
        return Err(bad(format!(
            "boundary line {line_name}: equidistant between 2D flow areas {:?} and {:?}; \
             cannot assign uniquely",
            area_names[best.1], area_names[second.1]
        )));
    }
    Ok(best.1)
}

/// Assigns one boundary line to its unique owning 2D flow area. Refuses lines that straddle two
/// areas, lie inside overlapping areas, or sit equidistant between two areas.
fn assign_bc_line(
    area_names: &[String],
    meshes: &[Mesh],
    rings: &[Vec<u32>],
    line: &RawBcLine,
) -> Result<usize, Mode2Error> {
    let (Some(&p), Some(&q)) = (line.path.first(), line.path.last()) else {
        return Err(bad(format!("{}: the line has no points", line.name)));
    };
    if line.path.len() < 2 {
        return Err(bad(format!("{}: the line has one point", line.name)));
    }
    let in_p: Vec<usize> = (0..meshes.len())
        .filter(|&i| inside(&meshes[i], &rings[i], p))
        .collect();
    let in_q: Vec<usize> = (0..meshes.len())
        .filter(|&i| inside(&meshes[i], &rings[i], q))
        .collect();
    if in_p.len() > 1 || in_q.len() > 1 {
        return Err(bad(format!(
            "boundary line {}: lies inside more than one 2D flow area",
            line.name
        )));
    }
    match (in_p.first().copied(), in_q.first().copied()) {
        (Some(a), Some(b)) if a == b => Ok(a),
        (Some(a), Some(b)) => Err(bad(format!(
            "boundary line {}: starts in 2D flow area {:?} and ends in {:?}; inter-area \
             boundary lines are not modelled",
            line.name, area_names[a], area_names[b]
        ))),
        (Some(a), None) => {
            let near = nearest_area(&line.name, area_names, meshes, rings, q)?;
            if near != a {
                return Err(bad(format!(
                    "boundary line {}: starts in 2D flow area {:?} and ends nearest {:?}; \
                     inter-area boundary lines are not modelled",
                    line.name, area_names[a], area_names[near]
                )));
            }
            Ok(a)
        }
        (None, Some(b)) => {
            let near = nearest_area(&line.name, area_names, meshes, rings, p)?;
            if near != b {
                return Err(bad(format!(
                    "boundary line {}: starts nearest 2D flow area {:?} and ends in {:?}; \
                     inter-area boundary lines are not modelled",
                    line.name, area_names[near], area_names[b]
                )));
            }
            Ok(b)
        }
        (None, None) => {
            let near_p = nearest_area(&line.name, area_names, meshes, rings, p)?;
            let near_q = nearest_area(&line.name, area_names, meshes, rings, q)?;
            if near_p != near_q {
                return Err(bad(format!(
                    "boundary line {}: starts nearest 2D flow area {:?} and ends nearest {:?}; \
                     inter-area boundary lines are not modelled",
                    line.name, area_names[near_p], area_names[near_q]
                )));
            }
            Ok(near_p)
        }
    }
}

/// Reads and checks a prepared HEC-RAS 2025 file with one or more uncoupled 2D flow areas.
///
/// Single-area files delegate directly to [`super::load::load`].
pub fn load(path: &Path) -> Result<MultiProblem, Mode2Error> {
    load_with(path, None)
}

/// Apply an explicitly granted infiltration reader to every declared area.
pub fn load_with(
    path: &Path,
    extension: Option<&super::infiltration::Extension>,
) -> Result<MultiProblem, Mode2Error> {
    let h = H5::open(path).map_err(bad)?;
    let r = Reader { h: &h };
    units(&r)?;
    let version = r.text("Geometry", "Software Version")?;
    if version != REFERENCE_VERSION {
        return Err(bad(format!(
            "HEC-RAS 2025 {version}: the scheme follows {REFERENCE_VERSION} only; prepare \
             the plan with that version"
        )));
    }
    let names = h
        .compound_strings(&format!("{AREAS}/Attributes"), &["Name"])
        .map_err(bad)?;
    if names.is_empty() {
        return Err(bad("0 2D flow areas"));
    }
    if names.len() == 1 {
        // Drop the handle before delegating so single-area files follow the exact legacy path.
        drop(h);
        return Ok(MultiProblem {
            areas: vec![super::load::load_with(path, extension)?],
        });
    }
    let plan = load_plan(&r)?;

    let mut area_names = Vec::with_capacity(names.len());
    let mut seen = HashSet::with_capacity(names.len());
    for row in &names {
        let name = row[0].trim().to_string();
        if name.is_empty() {
            return Err(bad(
                "an entry in Geometry/2D Flow Areas/Attributes has an empty Name",
            ));
        }
        if name.contains(['/', '\\', '\0']) {
            return Err(bad(format!(
                "2D flow area name {name:?} contains a path separator"
            )));
        }
        if !seen.insert(name.clone()) {
            return Err(bad(format!("duplicate 2D flow area name {name:?}")));
        }
        area_names.push(name);
    }

    validate_geometry(&h, &area_names, extension)?;
    // Refuse any unexpected subgroup under Geometry/2D Flow Areas (such as inter-area connections).
    let (subgroups, _) = h.members(AREAS).map_err(bad)?;
    for sub in &subgroups {
        if !seen.contains(sub) {
            return Err(bad(format!("{AREAS}/{sub} is not modelled")));
        }
    }

    let mut meshes = Vec::with_capacity(area_names.len());
    let mut rings = Vec::with_capacity(area_names.len());
    for name in &area_names {
        let mesh = load_mesh(&r, &format!("{AREAS}/{name}"))?;
        let ring = perimeter(&mesh).map_err(|e| bad(format!("2D flow area {name:?}: {e}")))?;
        meshes.push(mesh);
        rings.push(ring);
    }

    let raw_lines = read_bc_lines(&r, &plan)?;
    let mut area_boundaries: Vec<Vec<_>> = (0..area_names.len()).map(|_| Vec::new()).collect();
    for line in &raw_lines {
        let owner = assign_bc_line(&area_names, &meshes, &rings, line)?;
        let placed = place_bc_line(&meshes[owner], line)?;
        area_boundaries[owner].push(placed);
    }

    let paths: Vec<_> = area_names
        .iter()
        .zip(&meshes)
        .map(|(name, mesh)| (format!("{AREAS}/{name}"), mesh.nc))
        .collect();
    let barrels = super::culverts::read(&r, &paths)?;

    let mut areas = Vec::with_capacity(area_names.len());
    for (((area, mesh), boundaries), culverts) in area_names
        .into_iter()
        .zip(meshes)
        .zip(area_boundaries)
        .zip(barrels)
    {
        let (depth, velocity) = read_initial(&h, &area, &mesh, &boundaries)?;
        areas.push(Problem {
            infiltration: extension
                .map(|ext| ext.read(&h, &area, mesh.nc))
                .transpose()?,
            rain: super::weather::load(&h, &mesh, plan.start)?,
            culverts,
            mesh,
            plan: plan.clone(),
            boundaries,
            depth,
            velocity,
            constants: Constants::US,
            area,
        });
    }
    h.verify_source().map_err(bad)?;
    let multi = MultiProblem { areas };
    multi.check()?;
    Ok(multi)
}

/// Runs a multi-area problem on one CPU thread.
pub fn run(token: &UnqualifiedMode2Token, p: &MultiProblem) -> Result<MultiReport, Mode2Error> {
    run_on(token, p, 1)
}

/// Runs a multi-area problem on `threads` CPU threads. Every area produces the same bits on any
/// thread count, and matches its single-area run bit for bit.
pub fn run_on(
    token: &UnqualifiedMode2Token,
    p: &MultiProblem,
    threads: usize,
) -> Result<MultiReport, Mode2Error> {
    let grain = if threads > 1 { GRAIN } else { SERIAL };
    run_in_tasks_of(token, p, threads, grain)
}

/// As [`run_on`], with an explicit Rayon task grain (for determinism tests).
pub(super) fn run_in_tasks_of(
    token: &UnqualifiedMode2Token,
    p: &MultiProblem,
    threads: usize,
    grain: usize,
) -> Result<MultiReport, Mode2Error> {
    if token.mode() != PhysicsMode::Ras2025Explicit {
        return Err(Mode2Error::NotOptedIn {
            mode: PhysicsMode::Ras2025Explicit,
        });
    }
    p.check()?;
    if p.is_single() {
        let r = super::run::run_in_tasks_of(token, &p.areas[0], threads, grain)?;
        return Ok(MultiReport {
            wall_s: r.wall_s,
            areas: vec![r],
        });
    }
    let started = std::time::Instant::now();
    let solve_all = || -> Result<Vec<Report>, Mode2Error> {
        let mut reports = Vec::with_capacity(p.areas.len());
        for area in &p.areas {
            reports.push(super::run::solve(token, area, grain)?);
        }
        Ok(reports)
    };
    let areas = if threads <= 1 {
        solve_all()?
    } else {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("ras2025-{i}"))
            .build()
            .map_err(|e| Mode2Error::Solver(format!("{threads} threads: {e}")))?
            .install(solve_all)?
    };
    let report = MultiReport {
        areas,
        wall_s: started.elapsed().as_secs_f64(),
    };
    report.check(p)?;
    Ok(report)
}

/// Runs a multi-area problem on a CUDA device (or `-1` for the library's host reference), creating
/// and releasing one `ras2025_lts.cu` engine per 2D flow area so peak VRAM stays bounded by the
/// largest single area.
pub fn run_gpu(
    token: &UnqualifiedMode2Token,
    p: &MultiProblem,
    lib: Arc<Library>,
    device: i32,
) -> Result<MultiReport, Mode2Error> {
    if token.mode() != PhysicsMode::Ras2025Explicit {
        return Err(Mode2Error::NotOptedIn {
            mode: PhysicsMode::Ras2025Explicit,
        });
    }
    p.check()?;
    if p.is_single() {
        let r = super::gpu::run_gpu(token, &p.areas[0], lib, device)?;
        return Ok(MultiReport {
            wall_s: r.wall_s,
            areas: vec![r],
        });
    }
    let started = std::time::Instant::now();
    let mut areas = Vec::with_capacity(p.areas.len());
    for area in &p.areas {
        areas.push(super::gpu::run_gpu(token, area, lib.clone(), device)?);
    }
    let report = MultiReport {
        areas,
        wall_s: started.elapsed().as_secs_f64(),
    };
    report.check(p)?;
    Ok(report)
}

/// Runs a multi-area problem on a CUDA device, loading the library once via [`Library::load`].
/// The opt-in token is checked before loading the library.
pub fn run_on_device(
    token: &UnqualifiedMode2Token,
    p: &MultiProblem,
    device: i32,
) -> Result<MultiReport, Mode2Error> {
    if token.mode() != PhysicsMode::Ras2025Explicit {
        return Err(Mode2Error::NotOptedIn {
            mode: PhysicsMode::Ras2025Explicit,
        });
    }
    p.check()?;
    run_gpu(token, p, Library::load()?, device)
}

/// Writes a single-area or multi-area run to a new HDF file under [`HDF_GROUP`].
///
/// Single-area runs delegate directly to [`super::output::write`], producing bitwise identical
/// output files. Multi-area runs write provenance and aggregate ledger attributes on
/// [`HDF_GROUP`], shared `Time` on [`HDF_GROUP`]`/Time`, and per-area datasets and volume ledgers
/// under [`HDF_GROUP`]`/<area>`.
pub fn write(
    path: &Path,
    p: &MultiProblem,
    report: &MultiReport,
    provenance: &Mode2Provenance,
) -> Result<(), Mode2Error> {
    if p.is_single() && report.areas.len() == 1 {
        return super::output::write(path, &p.areas[0], &report.areas[0], provenance);
    }
    provenance.admit(path, &[PhysicsMode::Ras2025Explicit], &ENGINES)?;
    p.check()?;
    report.check(p)?;

    let shared_time = &report.areas[0].rows.time;
    let times = shared_time.len() as u64;
    let mut datasets = Vec::with_capacity(1 + 5 * p.areas.len());
    datasets.push(f64_dataset(
        &format!("{HDF_GROUP}/Time"),
        &[times],
        shared_time,
        vec![],
    ));

    let area_list: Vec<&str> = p.areas.iter().map(|a| a.area.as_str()).collect();
    let total_ledger = report.total_ledger();
    let mut root_group_attrs = provenance.hdf_attrs();
    root_group_attrs.push(Attr::text("ReferenceSolverVersion", REFERENCE_VERSION));
    root_group_attrs.push(number("Flow Area Count", p.areas.len() as f64));
    root_group_attrs.push(Attr::text("Flow Areas", &area_list.join(",")));
    root_group_attrs.push(Attr::text("Units", "US Customary"));
    for (name, value) in [
        ("Start Volume", report.total_start_volume()),
        ("End Volume", report.total_end_volume()),
        ("Boundary Inflow", total_ledger.inflow),
        ("Boundary Outflow", total_ledger.outflow),
        ("Internal Sources", total_ledger.sources),
        ("Inflow Not Entered", total_ledger.not_entered),
        ("Volume Error", report.total_volume_error()),
        ("Steps", report.total_steps() as f64),
        ("Warm-up Steps", report.total_warm_up_steps() as f64),
    ] {
        root_group_attrs.push(number(name, value));
    }

    if p.areas.iter().any(|a| a.rain.is_some()) {
        root_group_attrs.push(number("Rain", total_ledger.rain));
        root_group_attrs.push(number("Rain Not Taken", total_ledger.rain_missed));
    }
    if let Some(total) = report.total_rain() {
        super::output::rain_attrs(&mut root_group_attrs, total);
    }
    let mut group_attrs = Vec::with_capacity(1 + p.areas.len());
    group_attrs.push((HDF_GROUP.to_string(), root_group_attrs));

    for (area, rep) in p.areas.iter().zip(&report.areas) {
        let group = format!("{HDF_GROUP}/{}", area.area);
        datasets.extend(super::output::area_datasets(&group, area, rep)?);
        let mut area_attrs = vec![
            Attr::text("Flow Area", &area.area),
            Attr::text("Units", "US Customary"),
        ];
        for (name, value) in [
            ("Start Volume", rep.start_volume),
            ("End Volume", rep.end_volume),
            ("Boundary Inflow", rep.ledger.inflow),
            ("Boundary Outflow", rep.ledger.outflow),
            ("Internal Sources", rep.ledger.sources),
            ("Inflow Not Entered", rep.ledger.not_entered),
            ("Volume Error", rep.volume_error()),
            ("Steps", rep.steps as f64),
            ("Warm-up Steps", rep.warm_up_steps as f64),
            ("Refused Steps", rep.retries as f64),
            ("Refined Steps", rep.refined as f64),
        ] {
            area_attrs.push(number(name, value));
        }
        if area.rain.is_some() {
            area_attrs.push(number("Rain", rep.ledger.rain));
            area_attrs.push(number("Rain Not Taken", rep.ledger.rain_missed));
        }
        if let (Some(layer), Some(cells)) = (&area.infiltration, &rep.rain_by_cell) {
            area_attrs.push(Attr::text("Infiltration Method", layer.method()));
            super::output::rain_attrs(&mut area_attrs, cells.iter().copied().sum());
        }
        group_attrs.push((group, area_attrs));
    }

    let file = File {
        attrs: vec![Attr::text("File Type", FILE_TYPE)],
        datasets,
        group_attrs,
        ..File::default()
    };
    fast_unsteady_h5::write_new(&file, path)
        .map_err(|e| Mode2Error::Input(format!("{}: {e}", path.display())))
}

#[cfg(test)]
mod tests {
    use super::super::tests::case;
    use super::*;
    use crate::ras2025::problem::{Boundary, Series};

    fn make_problem(tag: &str, symmetric: bool) -> Problem {
        let file = case::Scratch::new(tag);
        case::write(&file.0, &case::Case::new(symmetric, true, 3, 0.0));
        super::super::load(&file.0).unwrap()
    }

    #[test]
    fn small_grain_multi_area_threads_match_to_the_bit() {
        let mut p1 = make_problem("multi-unit-grain-a", true);
        p1.area = "Alpha".into();
        let mut p2 = make_problem("multi-unit-grain-b", true);
        p2.area = "Beta".into();
        p2.boundaries.push(Boundary::Source {
            name: "spring".into(),
            cells: vec![(7, 0.25), (3, 0.75)],
            series: Series::constant(12.0),
        });
        let multi = MultiProblem {
            areas: vec![p1, p2],
        };
        let tok = UnqualifiedMode2Token::i_accept_results_that_are_not_regulatory(
            PhysicsMode::Ras2025Explicit,
        );
        let one = run_in_tasks_of(&tok, &multi, 1, SERIAL).unwrap();
        for (threads, grain) in [(2, 1), (4, 1), (8, 1), (8, 3)] {
            let r = run_in_tasks_of(&tok, &multi, threads, grain).unwrap();
            assert_eq!(r.areas.len(), 2);
            for i in 0..2 {
                assert_eq!(r.areas[i].rows.depth, one.areas[i].rows.depth);
                assert_eq!(r.areas[i].rows.velocity, one.areas[i].rows.velocity);
                assert_eq!(r.areas[i].rows.flow, one.areas[i].rows.flow);
                assert_eq!(r.areas[i].ledger, one.areas[i].ledger);
                assert_eq!(r.areas[i].steps, one.areas[i].steps);
                assert_eq!(r.areas[i].retries, one.areas[i].retries);
                assert_eq!(r.areas[i].refined, one.areas[i].refined);
            }
        }
    }

    #[test]
    fn multi_problem_check_rejects_mismatched_plan_and_bad_names() {
        let p1 = make_problem("multi-unit-check-a", true);
        let mut p2 = make_problem("multi-unit-check-b", false);
        p2.area = "Other".into();
        let e = MultiProblem {
            areas: vec![p1.clone(), p2],
        }
        .check()
        .unwrap_err();
        assert!(
            e.to_string().contains("does not share the plan settings"),
            "{e}"
        );

        let mut slash = p1.clone();
        slash.area = "Bad/Name".into();
        let e = MultiProblem { areas: vec![slash] }.check().unwrap_err();
        assert!(e.to_string().contains("path separator"), "{e}");

        let e = MultiProblem { areas: vec![] }.check().unwrap_err();
        assert!(e.to_string().contains("0 2D flow areas"), "{e}");
    }
}
