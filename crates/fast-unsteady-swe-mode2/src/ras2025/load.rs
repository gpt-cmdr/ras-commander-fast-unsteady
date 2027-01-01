//! Reads a prepared HEC-RAS 2025 run file (`.r2r.h5`), or a result file, which holds the same
//! input groups. Anything the scheme here does not model is refused by name.

use std::path::Path;

use fast_unsteady_bundle::hdf::{H5, Value};

use super::culverts;
use super::diffusion::Mixing;
use super::lines::{Placed, place};
use super::problem::{Boundary, Constants, Mesh, MeshParts, Plan, Problem, Series};
use super::stage_bc;
use super::tables::{CellTables, FaceTables};
use super::{infiltration, weather};
use crate::quarantine::Mode2Error;

/// The version the scheme is compared with. Files of other versions are refused.
pub const REFERENCE_VERSION: &str = "0.1.0.5048-dev";
pub(super) const AREAS: &str = "Geometry/2D Flow Areas";
const LINES: &str = "Boundary Conditions/BC Lines";

pub(super) fn bad(e: impl Into<String>) -> Mode2Error {
    Mode2Error::Input(e.into())
}

/// The values `start..start + count`, when both are whole numbers from zero up and in range.
pub(super) fn span<T>(values: &[T], [start, count]: [f64; 2]) -> Option<&[T]> {
    let whole = |x: f64| (x >= 0.0 && x.fract() == 0.0 && x < 4e9).then_some(x as usize);
    let (start, count) = (whole(start)?, whole(count)?);
    values.get(start..start.checked_add(count)?)
}

pub(super) struct Reader<'a> {
    pub(super) h: &'a H5,
}

impl Reader<'_> {
    fn attr(&self, path: &str, name: &str) -> Result<Value, Mode2Error> {
        self.h
            .attrs(path)
            .map_err(bad)?
            .remove(name)
            .ok_or_else(|| bad(format!("{path} has no attribute {name}")))
    }
    pub(super) fn text(&self, path: &str, name: &str) -> Result<String, Mode2Error> {
        match self.attr(path, name)? {
            Value::Text(t) => Ok(t.trim().to_string()),
            _ => Err(bad(format!("{path}: {name} is not text"))),
        }
    }
    fn int(&self, path: &str, name: &str) -> Result<i64, Mode2Error> {
        self.attr(path, name)?
            .as_i64()
            .ok_or_else(|| bad(format!("{path}: {name} is not a whole number")))
    }
    fn number(&self, path: &str, name: &str) -> Result<f64, Mode2Error> {
        self.attr(path, name)?
            .as_f64()
            .ok_or_else(|| bad(format!("{path}: {name} is not a number")))
    }
    fn ints(&self, path: &str, name: &str) -> Result<Vec<i64>, Mode2Error> {
        match self.attr(path, name)? {
            Value::Int(i) => Ok(vec![i]),
            Value::Ints(v) => Ok(v),
            _ => Err(bad(format!(
                "{path}: {name} is not a list of whole numbers"
            ))),
        }
    }
    /// The start and count of each range, as [`span`] takes them.
    pub fn ranges(&self, path: &str, count: usize) -> Result<Vec<[f64; 2]>, Mode2Error> {
        let (starts, counts) = (self.ints(path, "Start")?, self.ints(path, "Count")?);
        if starts.len() != count || counts.len() != count {
            return Err(bad(format!(
                "{path}: {} starts and {} counts for {count} ranges",
                starts.len(),
                counts.len()
            )));
        }
        let pairs = starts.iter().zip(&counts);
        Ok(pairs.map(|(&s, &n)| [s as f64, n as f64]).collect())
    }
    /// `count` pairs of doubles.
    pub fn points(&self, path: &str) -> Result<Vec<[f64; 2]>, Mode2Error> {
        let (shape, v) = self.h.f64_array(path).map_err(bad)?;
        if shape.len() != 2 || shape[1] != 2 {
            return Err(bad(format!("{path}: shape {shape:?}, expected n x 2")));
        }
        Ok(v.as_chunks::<2>().0.to_vec())
    }
    /// Table starts with the end appended, checked to rise.
    fn starts(&self, path: &str, rows: usize) -> Result<Vec<u32>, Mode2Error> {
        let mut s = self.ints(path, "Start")?;
        s.push(rows as i64);
        if s[0] != 0 || s.windows(2).any(|w| w[1] < w[0]) || rows > u32::MAX as usize {
            return Err(bad(format!("{path}: its Start list does not rise")));
        }
        Ok(s.into_iter().map(|x| x as u32).collect())
    }
    fn table(&self, path: &str, width: usize) -> Result<(Vec<u32>, Vec<Vec<f64>>), Mode2Error> {
        let (shape, v) = self.h.f32_array(path).map_err(bad)?;
        if shape.len() != 2 || shape[1] as usize != width {
            return Err(bad(format!(
                "{path}: shape {shape:?}, expected n x {width}"
            )));
        }
        let columns = (0..width)
            .map(|j| {
                v.iter()
                    .skip(j)
                    .step_by(width)
                    .map(|&x| f64::from(x))
                    .collect()
            })
            .collect();
        Ok((self.starts(path, shape[0] as usize)?, columns))
    }
    fn i64_values(&self, path: &str) -> Result<Vec<i64>, Mode2Error> {
        let d = self
            .h
            .dataset(path)
            .map_err(bad)?
            .ok_or_else(|| bad(format!("missing dataset {path}")))?;
        let n = d.shape().iter().product::<u64>() as usize;
        let raw = d
            .read_raw_bytes()
            .map_err(|e| bad(format!("{path}: {e}")))?;
        if raw.len() != n * 8 {
            return Err(bad(format!("{path}: expected 8-byte whole numbers")));
        }
        Ok(raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b))
            .collect())
    }
}

/// The unit names HEC-RAS 2025 writes for US Customary units: of the project, and of the prepared
/// tables and results. All the example projects carry this pair.
const US_UNITS: [&str; 2] = ["USC", "USCustomary"];

/// Refuses a file unless everything that names a unit names feet. A file may contradict itself: one
/// that says SI for the project and US Customary for the results holds nobody knows what.
pub(super) fn units(r: &Reader) -> Result<(), Mode2Error> {
    let found = [r.text("", "Project Units")?, r.text("Results", "Units")?];
    if found != US_UNITS {
        return Err(bad(format!(
            "the project units are {:?} and the results units {:?}: the scheme runs in US \
             Customary units only, which a file names {:?} and {:?}",
            found[0], found[1], US_UNITS[0], US_UNITS[1]
        )));
    }
    // A project without a projection has no more units to compare.
    let unit = match r.h.attrs("").map_err(bad)?.get("Project Projection") {
        None => return Ok(()),
        Some(Value::Text(wkt)) if wkt.trim().is_empty() => return Ok(()),
        Some(Value::Text(wkt)) => projected_in_feet(wkt),
        Some(_) => Err("something that is not text".into()),
    };
    unit.map_err(|unit| {
        bad(format!(
            "the project units are {:?}, but its projection is in {unit}",
            found[0]
        ))
    })
}

/// Checks that every linear unit of a projection is a foot, the international or the US survey
/// foot. They differ by 2 parts in a million, and the coordinates are used as they stand.
fn projected_in_feet(wkt: &str) -> Result<(), String> {
    let mut feet = false;
    // `UNIT["name",size,...]`, also as LENGTHUNIT and ANGLEUNIT.
    for unit in wkt.split("UNIT[").skip(1) {
        let mut parts = unit.trim_start_matches('"').splitn(2, '"');
        let name = parts.next().unwrap_or_default();
        let size = parts.next().unwrap_or_default().trim_start_matches(',');
        let size = size.split([',', ']']).next().unwrap_or_default().trim();
        let lower = name.to_ascii_lowercase();
        if ["degree", "radian", "grad", "gon"]
            .iter()
            .any(|a| lower.contains(a))
        {
            continue;
        }
        match size.parse::<f64>() {
            Ok(metres) if (metres - 0.3048).abs() < 1e-6 => feet = true,
            _ => return Err(format!("{name:?} of {size} m")),
        }
    }
    if feet {
        Ok(())
    } else {
        Err("no linear unit".into())
    }
}

/// Refuse unknown geometry and losses before constructing any area.
pub(super) fn validate_geometry(
    h: &H5,
    areas: &[String],
    extension: Option<&infiltration::Extension>,
) -> Result<(), Mode2Error> {
    let groups = ["Geometry", "Boundary Conditions", "Plan Data"];
    if extension.is_some() {
        infiltration::scan(h, &groups, areas)?;
        if h.exists("Event Conditions").map_err(bad)? {
            return Err(bad(
                "Event Conditions (including evapotranspiration) are not supported in a prepared 2025 file",
            ));
        }
    } else {
        infiltration::refuse(h, &groups)?;
    }
    let (_, structures) = h.members("Geometry").map_err(bad)?;
    let known = [
        "2D Flow Areas",
        "Culverts",
        "Mesh Topology",
        "Prepare Summary",
    ];
    let (groups, _) = h.members("Geometry").map_err(bad)?;
    for name in groups.iter().chain(&structures) {
        if !known.contains(&name.as_str()) {
            return Err(bad(format!("Geometry/{name} is not modelled")));
        }
    }
    Ok(())
}

/// Reads optional initial depth and velocity for one 2D flow area.
pub(super) fn read_initial(
    h: &H5,
    area: &str,
    mesh: &Mesh,
    boundaries: &[Boundary],
) -> Result<(Vec<f64>, Vec<f64>), Mode2Error> {
    let initial = format!("Results/Initial Conditions/2D Flow Areas/{area}");
    let (mut depth, mut velocity) = (vec![0.0; mesh.nc], vec![0.0; mesh.nf]);
    if h.exists(&format!("{initial}/Cell Depth")).map_err(bad)? {
        let (_, d) = h.f32_array(&format!("{initial}/Cell Depth")).map_err(bad)?;
        let (_, u) = h
            .f32_array(&format!("{initial}/Face Velocity"))
            .map_err(bad)?;
        // A prescribed stage needs the single-precision still-water start.
        // Otherwise keep the stored depths, including small rain films.
        depth = if boundaries
            .iter()
            .any(|b| matches!(b, Boundary::Stage { .. }))
        {
            stage_bc::start_depths(&mesh.cell, &d)
        } else {
            d.into_iter().map(f64::from).collect()
        };
        velocity = u.into_iter().map(f64::from).collect();
    }
    Ok((depth, velocity))
}

/// Reads and checks a run file.
pub fn load(path: &Path) -> Result<Problem, Mode2Error> {
    load_with(path, None)
}

pub(super) fn load_with(
    path: &Path,
    extension: Option<&infiltration::Extension>,
) -> Result<Problem, Mode2Error> {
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
    let plan = plan(&r)?;
    let names = h
        .compound_strings(&format!("{AREAS}/Attributes"), &["Name"])
        .map_err(bad)?;
    let [area] = names.as_slice() else {
        return Err(bad(format!("{} 2D flow areas: one is run", names.len())));
    };
    let area = area[0].trim().to_string();
    validate_geometry(&h, std::slice::from_ref(&area), extension)?;
    let mesh = mesh(&r, &format!("{AREAS}/{area}"))?;
    let boundaries = boundaries(&r, &mesh, &plan)?;
    let mut by_area = culverts::read(&r, &[(format!("{AREAS}/{area}"), mesh.nc)])?;
    let culverts = by_area.pop().unwrap();
    let rain = weather::load(&h, &mesh, plan.start)?;
    let (depth, velocity) = read_initial(&h, &area, &mesh, &boundaries)?;
    let infiltration = extension
        .map(|ext| ext.read(&h, &area, mesh.nc))
        .transpose()?;
    h.verify_source().map_err(bad)?;
    let problem = Problem {
        mesh,
        plan,
        boundaries,
        culverts,
        rain,
        infiltration,
        depth,
        velocity,
        constants: Constants::US,
        area,
    };
    problem.check()?;
    Ok(problem)
}

pub(super) fn plan(r: &Reader) -> Result<Plan, Mode2Error> {
    const P: &str = "Plan Data";
    let want = |name: &str, value: &str| {
        let found = r.text(P, name)?;
        if found == value {
            Ok(())
        } else {
            Err(bad(format!(
                "plan {name} is {found:?}; only {value:?} is run"
            )))
        }
    };
    want("Equation Set", "Shallow Water Equations")?;
    want("Time-stepping", "Explicit")?;
    let off = |name: &str| {
        if r.number(P, name)? == 0.0 {
            Ok(())
        } else {
            Err(bad(format!("plan {name} is on; it is not modelled")))
        }
    };
    off("Linear Friction Coefficient")?;
    off("Latitude for Coriolis")?;
    let advection = r.int(P, "Use Advection")? != 0;
    let mut implicit = 1.0;
    if advection {
        want("Advection Scheme", "ExplicitUpwind")?;
        implicit = r.number(P, "Advection Implicit Factor")?;
        if implicit != 0.0 && implicit != 1.0 {
            return Err(bad(format!(
                "plan Advection Implicit Factor is {implicit}; only 0 and 1 are run"
            )));
        }
    }
    let lts = r.text(P, "LTS Levels")?;
    let levels = match lts.as_str() {
        "GlobalStepping" | "LtsLevels1" => 1,
        "LtsLevels2" => 2,
        "LtsLevels3" => 3,
        "LtsLevels4" => 4,
        other => return Err(bad(format!("plan LTS Levels is {other:?}"))),
    };
    let b = "Boundary Conditions";
    let window = r.text(P, "Time Window Mode")?;
    if window != "BoundaryCondition" {
        return Err(bad(format!(
            "plan Time Window Mode is {window:?}; only \"BoundaryCondition\" is run"
        )));
    }
    let (start, end) = (r.int(b, "Start Time")?, r.int(b, "End Time")?);
    let duration = end
        .checked_sub(start)
        .ok_or_else(|| bad("the plan's window is out of range"))?;
    let mixing = if r.number(P, "Use Diffusion")? == 0.0 {
        None
    } else {
        want("Turbulence Model", "Smagorinsky")
            .map_err(|e| bad(format!("Use Diffusion requires a turbulence model: {e}")))?;
        Some(Mixing {
            base: r.number(P, "Base Eddy Viscosity")?,
            longitudinal: r.number(P, "Longitudinal Mixing Coefficient")?,
            transverse: r.number(P, "Transverse Mixing Coefficient")?,
            smagorinsky: r.number(P, "Smagorinsky Mixing Coefficient")?,
        })
    };
    let least_outflow_step = if r.int(P, "Use Min Advective Time Step")? != 0 {
        r.number(P, "Minimum Advective Time Step")?
    } else {
        0.0
    };
    Ok(Plan {
        start,
        duration,
        warm_up: r.int(b, "Warmup Time")?,
        base_step: r.int(P, "Base Compute Timestep")?,
        output_every: r.int(P, "Base Output Interval")?,
        levels,
        safety: r.number(P, "Time Step Safety Factor")?,
        least_outflow_step,
        damp_ratio: r.number(P, "Maximum Wet Ratio for Minimum Advective Time Step")? / 100.0,
        advection,
        implicit,
        symmetric: r.int(P, "Use FBF")? != 0,
        global: lts == "GlobalStepping",
        mixing,
    })
}

pub(super) fn mesh(r: &Reader, g: &str) -> Result<Mesh, Mode2Error> {
    let centre = r.points(&format!("{g}/Cell Coordinates"))?;
    let nodes = r.points(&format!("{g}/Node Coordinates"))?;
    let path = format!("{g}/Face Data");
    let (shape, faces) = r.h.i32_array(&path).map_err(bad)?;
    if shape.len() != 2 || shape[1] != 4 {
        return Err(bad(format!("{path}: shape {shape:?}, expected n x 4")));
    }
    let path = format!("{g}/Face Internal Points");
    let mut inner = vec![Vec::new(); shape[0] as usize];
    let points = r.points(&path)?;
    let ranges = r.ranges(&path, inner.len())?;
    for (slot, range) in inner.iter_mut().zip(ranges) {
        // A face without points may have any start.
        if range[1] != 0.0 {
            *slot = span(&points, range)
                .ok_or_else(|| bad(format!("{path}: a range is outside the points")))?
                .to_vec();
        }
    }
    let (ptr, mut c) = r.table(&format!("{g}/Property Tables/Cell Tables"), 2)?;
    let (v, z) = (c.pop().unwrap(), c.pop().unwrap());
    let cell = CellTables {
        ptr,
        z,
        v,
        plan: vec![],
    };
    let (ptr, mut c) = r.table(&format!("{g}/Property Tables/Face Tables"), 4)?;
    let (n, p, a, z) = (
        c.pop().unwrap(),
        c.pop().unwrap(),
        c.pop().unwrap(),
        c.pop().unwrap(),
    );
    let face = FaceTables::new(ptr, z, a, &p, &n).map_err(|e| bad(format!("face tables: {e}")))?;
    Mesh::new(MeshParts {
        centre,
        faces: faces.as_chunks::<4>().0.to_vec(),
        nodes,
        inner,
        cell,
        face,
    })
}

/// On smoother inflow faces HEC-RAS 2025 caps the entry velocity at `20 R^(2/3)` ft/s.
const LEAST_INFLOW_N: f64 = 0.0075;

/// One enabled boundary-condition payload read from `Boundary Conditions/BC Lines`, before
/// spatial placement onto a 2D flow area.
pub(super) struct RawBcLine {
    pub name: String,
    pub path: Vec<[f64; 2]>,
    pub kind: String,
    pub mode: String,
    pub constant: f64,
    pub series: Series,
}

/// Reads and checks `Boundary Conditions` and every enabled payload under `BC Lines`.
pub(super) fn read_bc_lines(r: &Reader, plan: &Plan) -> Result<Vec<RawBcLine>, Mode2Error> {
    let h = r.h;
    let (groups, _) = h.members("Boundary Conditions").map_err(bad)?;
    for g in &groups {
        match g.as_str() {
            "BC Lines" | "Meteorology" => {}
            other => {
                return Err(bad(format!("Boundary Conditions/{other} is not modelled")));
            }
        }
    }
    let attrs = format!("{LINES}/Attributes");
    let names = h.compound_strings(&attrs, &["Name"]).map_err(bad)?;
    let column = |f: &str| h.compound_number(&attrs, f).map_err(bad);
    let (enabled, first, count) = (column("Enabled")?, column("Start")?, column("Count")?);
    if names.is_empty() && enabled.is_empty() && first.is_empty() && count.is_empty() {
        return Ok(Vec::new());
    }
    let line = format!("{LINES}/Polyline");
    let points = r.points(&line)?;
    let paths = r.ranges(&line, names.len())?;
    let rows = format!("{LINES}/Payloads/Payloads");
    let kinds = h
        .compound_strings(&rows, &["Name", "Variable", "Mode"])
        .map_err(bad)?;
    let column = |f: &str| h.compound_number(&rows, f).map_err(bad);
    let (on, constant, series_row) = (column("Enabled")?, column("Constant")?, column("Row")?);
    let same = |n: usize, columns: [&Vec<f64>; 3]| columns.iter().all(|c| c.len() == n);
    if !same(names.len(), [&enabled, &first, &count])
        || !same(kinds.len(), [&on, &constant, &series_row])
    {
        return Err(bad(format!("{LINES}: its columns disagree in length")));
    }
    let slots: Vec<usize> = (0..kinds.len()).collect();
    let defs = format!("{LINES}/Payloads/Time Series Definitions");
    let column = |f: &str| h.compound_number(&defs, f).map_err(bad);
    let mut out = Vec::new();
    for (i, name) in names.iter().enumerate() {
        let name = name[0].trim().to_string();
        if enabled[i] == 0.0 {
            continue;
        }
        let path = span(&points, paths[i])
            .ok_or_else(|| bad(format!("{line}: a range is outside the points")))?;
        let slots = span(&slots, [first[i], count[i]]).ok_or_else(|| {
            bad(format!(
                "boundary line {name}: its {} settings from {} are outside the {} of the file",
                count[i],
                first[i],
                kinds.len()
            ))
        })?;
        for &k in slots {
            if on[k] == 0.0 {
                continue;
            }
            let (kind, mode) = (kinds[k][1].trim(), kinds[k][2].trim());
            let series = match mode {
                "Constant" => Series::constant(constant[k]),
                "TimeSeries" => {
                    let row = series_row[k];
                    let at = |f: &str| {
                        let found = span(&column(f)?, [row, 1.0]).map(|x| x[0]);
                        found.ok_or_else(|| bad(format!("{name}: no time series {row}")))
                    };
                    let (t, v, n) = (at("Start (Time)")?, at("Start (Value)")?, at("Count")?);
                    let ticks = r.i64_values(&format!("{LINES}/Payloads/Times"))?;
                    let (_, value) = h
                        .f64_array(&format!("{LINES}/Payloads/Values"))
                        .map_err(bad)?;
                    let (Some(ticks), Some(value)) = (span(&ticks, [t, n]), span(&value, [v, n]))
                    else {
                        return Err(bad(format!(
                            "{name}: its time series is outside the values"
                        )));
                    };
                    // Times are from the start of the window in every file seen so far.
                    if ticks.first().is_some_and(|&t| t >= plan.start) {
                        return Err(bad(format!("{name}: its series is in calendar time")));
                    }
                    Series {
                        ticks: ticks.to_vec(),
                        value: value.to_vec(),
                    }
                }
                other => return Err(bad(format!("{name}: mode {other:?} is not modelled"))),
            };
            out.push(RawBcLine {
                name: name.clone(),
                path: path.to_vec(),
                kind: kind.to_string(),
                mode: mode.to_string(),
                constant: constant[k],
                series,
            });
        }
    }
    Ok(out)
}

/// Places one parsed boundary payload onto `mesh` and checks the entry roughness floor.
pub(super) fn place_bc_line(mesh: &Mesh, line: &RawBcLine) -> Result<Boundary, Mode2Error> {
    let placed = place(mesh, &line.path).map_err(|e| bad(format!("{}: {e}", line.name)))?;
    if let (Placed::Faces(faces), "Flow") = (&placed, line.kind.as_str())
        && let Some(f) = faces
            .iter()
            .find(|&&f| mesh.face.least_n(f as usize) < LEAST_INFLOW_N)
    {
        return Err(bad(format!(
            "boundary line {}: Manning n {} on face {f}; HEC-RAS 2025 limits the \
             velocity of an inflow there, and that limit is not modelled",
            line.name,
            mesh.face.least_n(*f as usize)
        )));
    }
    match (line.kind.as_str(), placed) {
        ("Flow", Placed::Faces(faces)) => Ok(Boundary::Flow {
            name: line.name.clone(),
            faces,
            series: line.series.clone(),
        }),
        ("Flow", Placed::Cells(cells)) => Ok(Boundary::Source {
            name: line.name.clone(),
            cells,
            series: line.series.clone(),
        }),
        ("Normal Depth", Placed::Faces(faces)) if line.mode == "Constant" => {
            Ok(Boundary::NormalDepth {
                name: line.name.clone(),
                faces,
                slope: line.constant,
            })
        }
        ("Stage", Placed::Faces(faces)) => Ok(Boundary::Stage {
            name: line.name.clone(),
            faces,
            series: line.series.clone(),
        }),
        ("Stage", Placed::Cells(_)) => Err(bad(format!(
            "boundary line {}: a stage on a line inside the area, HEC-RAS 2025 takes only a flow there",
            line.name
        ))),
        (kind, _) => Err(bad(format!(
            "boundary line {}: a {kind:?} boundary here is not modelled",
            line.name
        ))),
    }
}

fn boundaries(r: &Reader, mesh: &Mesh, plan: &Plan) -> Result<Vec<Boundary>, Mode2Error> {
    read_bc_lines(r, plan)?
        .iter()
        .map(|line| place_bc_line(mesh, line))
        .collect()
}
