//! Reads a HEC-RAS 2D flow area (geometry and property tables) and its saved result rows from a
//! plan or result HDF file, for Mode 2 runs on real meshes.
//!
//! Only what Mode 2 needs is read: the cell and face tables, the face geometry, the faces of the
//! external boundary lines, and the saved rows of stage, face velocity and rain excess. Nothing
//! is written to the file. Table rows HEC-RAS would not accept as rising are repaired the
//! smallest way and counted in the [`LoadReport`], never silently.

use std::path::Path;

use fast_unsteady_bundle::hdf::H5;
use fast_unsteady_results::time::{parse_datetime, timestamps_at};

use crate::mesh::{EdgeFace, FaceTable, Mesh, MeshInput, WALL};
use crate::quarantine::Mode2Error;

/// `1 / 1.486`: Manning's equation in US Customary units, as HEC-RAS scales it.
pub const MANNING_US: f64 = 0.672_984_384_975_506_2;
const SERIES: &str = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series";

/// What the loader found and what it had to repair.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LoadReport {
    pub area: String,
    pub units: String,
    pub gravity: f64,
    pub cells: usize,
    pub ghost_cells: usize,
    pub faces: usize,
    pub interior_faces: usize,
    pub cell_rows: usize,
    pub face_rows: usize,
    /// Table rows dropped because their level did not rise.
    pub cell_rows_dropped: usize,
    pub face_rows_dropped: usize,
    /// Table values raised to the row before them (a table must not fall).
    pub cell_volumes_raised: usize,
    pub face_areas_raised: usize,
    /// Faces whose stored length was not positive (the chord is used).
    pub face_lengths_replaced: usize,
    pub boundary_cells: usize,
}

/// A 2D flow area ready for an engine.
pub struct Loaded {
    pub mesh: Mesh,
    pub report: LoadReport,
    /// `+1` where the face's stored normal points the mesh's way (`a -> b`), `-1` where not.
    pub native_sign: Vec<f64>,
    /// The cells next to an external boundary line (already marked imposed in the mesh).
    pub boundary_cells: Vec<u32>,
    /// Cells of the flow area that are not ghosts.
    pub cells: usize,
    /// Root HDF5 attributes preserved from the input plan HDF (e.g. `Projection`, `Units System`).
    pub root_attrs: Vec<fast_unsteady_h5::Attr>,
    /// The faces on the edge of the area, walls in the mesh, by their place in the file.
    edges: Vec<EdgeFace>,
    path: std::path::PathBuf,
    mapped_input: Option<fast_unsteady_bundle::hdf::MappedInput>,
    /// Cells with ghosts, and faces, as stored: the widths of the result rows.
    all_cells: usize,
    all_faces: usize,
}

fn refuse(e: String) -> Mode2Error {
    Mode2Error::Input(e)
}

fn pairs(shape: &[u64], width: usize, what: &str) -> Result<usize, Mode2Error> {
    if shape.len() == 2 && shape[1] as usize == width {
        Ok(shape[0] as usize)
    } else {
        Err(refuse(format!(
            "{what}: shape {shape:?}, expected n x {width}"
        )))
    }
}

/// Reads the first 2D flow area of the file.
pub fn load(path: &Path) -> Result<Loaded, Mode2Error> {
    let h = H5::open(path).map_err(refuse)?;
    let mut report = LoadReport::default();
    let attrs = "Geometry/2D Flow Areas/Attributes";
    let names = h.compound_strings(attrs, &["Name"]).map_err(refuse)?;
    let counts = h.compound_number(attrs, "Cell Count").map_err(refuse)?;
    if names.len() != 1 {
        return Err(refuse(format!(
            "{} 2D flow areas: Mode 2 runs one",
            names.len()
        )));
    }
    report.area = names[0][0].trim().to_string();
    let p = counts[0] as usize;
    let g = format!("Geometry/2D Flow Areas/{}", report.area);
    let root = h.attrs("").map_err(refuse)?;
    let root_attrs = fast_unsteady_h5::image::read_open_root_attributes(&h.file)
        .map_err(|e| refuse(e.to_string()))?;
    report.units = root
        .get("Units System")
        .and_then(|v| v.as_text())
        .unwrap_or("")
        .to_string();
    let scale = match report.units.as_str() {
        "US Customary" => MANNING_US,
        "SI Units" => 1.0,
        other => return Err(refuse(format!("units system {other:?}"))),
    };
    report.gravity = h
        .attrs("Plan Data/Plan Parameters")
        .map_err(refuse)?
        .get("Gravity")
        .and_then(|v| v.as_f64())
        .ok_or_else(|| refuse("the plan has no Gravity".into()))?;

    let (shape, bed) = h
        .f32_array(&format!("{g}/Cells Minimum Elevation"))
        .map_err(refuse)?;
    let all = shape[0] as usize;
    if p == 0 || p > all {
        return Err(refuse(format!("{p} cells of {all} stored")));
    }
    let (_, surf) = h
        .f32_array(&format!("{g}/Cells Surface Area"))
        .map_err(refuse)?;
    let (shape, points) = h
        .f64_array(&format!("{g}/FacePoints Coordinate"))
        .map_err(refuse)?;
    let np = pairs(&shape, 2, "FacePoints Coordinate")?;
    let (shape, fcells) = h
        .i32_array(&format!("{g}/Faces Cell Indexes"))
        .map_err(refuse)?;
    let nf = pairs(&shape, 2, "Faces Cell Indexes")?;
    let (shape, fpts) = h
        .i32_array(&format!("{g}/Faces FacePoint Indexes"))
        .map_err(refuse)?;
    if pairs(&shape, 2, "Faces FacePoint Indexes")? != nf {
        return Err(refuse("face arrays disagree in length".into()));
    }
    let (shape, normal) = h
        .f32_array(&format!("{g}/Faces NormalUnitVector and Length"))
        .map_err(refuse)?;
    if pairs(&shape, 3, "Faces NormalUnitVector and Length")? != nf {
        return Err(refuse("face arrays disagree in length".into()));
    }
    let (_, crest) = h
        .f32_array(&format!("{g}/Faces Minimum Elevation"))
        .map_err(refuse)?;
    if crest.len() != nf || surf.len() != all {
        return Err(refuse("face or cell arrays disagree in length".into()));
    }

    let mut input = MeshInput {
        gravity: report.gravity,
        ..MeshInput::default()
    };
    // Cell volume tables of the cells that are not ghosts.
    {
        let (shape, info) = h
            .i32_array(&format!("{g}/Cells Volume Elevation Info"))
            .map_err(refuse)?;
        if pairs(&shape, 2, "Cells Volume Elevation Info")? != all {
            return Err(refuse(
                "Cells Volume Elevation Info does not fit the cells".into(),
            ));
        }
        let (shape, values) = h
            .f32_array(&format!("{g}/Cells Volume Elevation Values"))
            .map_err(refuse)?;
        let rows = pairs(&shape, 2, "Cells Volume Elevation Values")?;
        input.cell_ptr.reserve(p + 1);
        input.cell_ptr.push(0);
        for c in 0..p {
            let (start, count) = (info[2 * c] as usize, info[2 * c + 1] as usize);
            if start + count > rows {
                return Err(refuse(format!("cell {c}: table rows past the end")));
            }
            if count == 0 {
                input.cell_z.push(bed[c]);
                input.cell_v.push(0.0);
            }
            let first = input.cell_z.len();
            for k in start..start + count {
                let (z, v) = (values[2 * k], values[2 * k + 1]);
                if input.cell_z.len() == first {
                    if v != 0.0 {
                        return Err(refuse(format!(
                            "cell {c}: the volume table starts at {v}, not 0"
                        )));
                    }
                    input.cell_z.push(z);
                    input.cell_v.push(v);
                    continue;
                }
                let (lz, lv) = (*input.cell_z.last().unwrap(), *input.cell_v.last().unwrap());
                if !(z > lz) {
                    report.cell_rows_dropped += 1;
                    continue;
                }
                if v < lv {
                    report.cell_volumes_raised += 1;
                }
                input.cell_z.push(z);
                input.cell_v.push(if v < lv { lv } else { v });
            }
            input.cell_ptr.push(input.cell_z.len() as u32);
            input.surf.push(surf[c] as f64);
            input.bed.push(bed[c] as f64);
        }
        report.cell_rows = input.cell_z.len();
    }
    // Face tables: level, area, radius (area over wetted perimeter), scaled Manning n.
    {
        let (shape, info) = h
            .i32_array(&format!("{g}/Faces Area Elevation Info"))
            .map_err(refuse)?;
        if pairs(&shape, 2, "Faces Area Elevation Info")? != nf {
            return Err(refuse(
                "Faces Area Elevation Info does not fit the faces".into(),
            ));
        }
        let (shape, values) = h
            .f32_array(&format!("{g}/Faces Area Elevation Values"))
            .map_err(refuse)?;
        let rows = pairs(&shape, 4, "Faces Area Elevation Values")?;
        input.face_ptr.reserve(nf + 1);
        input.face_ptr.push(0);
        for f in 0..nf {
            let (start, count) = (info[2 * f] as usize, info[2 * f + 1] as usize);
            if start + count > rows {
                return Err(refuse(format!("face {f}: table rows past the end")));
            }
            let first = input.face_z.len();
            for k in start..start + count {
                let (z, a, per, n) = (
                    values[4 * k],
                    values[4 * k + 1],
                    values[4 * k + 2],
                    values[4 * k + 3],
                );
                let mut area = a;
                if input.face_z.len() > first {
                    let (lz, la) = (*input.face_z.last().unwrap(), *input.face_a.last().unwrap());
                    if !(z > lz) {
                        report.face_rows_dropped += 1;
                        continue;
                    }
                    if a < la {
                        report.face_areas_raised += 1;
                        area = la;
                    }
                }
                if !(area >= 0.0) || !(n >= 0.0) || !per.is_finite() {
                    return Err(refuse(format!(
                        "face {f}: table row {k} is not a number or negative"
                    )));
                }
                input.face_z.push(z);
                input.face_a.push(area);
                input.face_r.push(if per > 0.0 { area / per } else { 0.0 });
                input.face_n.push((n as f64 * scale) as f32);
            }
            input.face_ptr.push(input.face_z.len() as u32);
        }
        report.face_rows = input.face_z.len();
    }
    // Face geometry. A face with a ghost cell on one side is a wall.
    let cell = |c: i32| {
        if c >= 0 && (c as usize) < p {
            c as u32
        } else {
            WALL
        }
    };
    let mut edges = Vec::new();
    for f in 0..nf {
        let (i0, i1) = (fpts[2 * f], fpts[2 * f + 1]);
        if i0 < 0 || i1 < 0 || i0 as usize >= np || i1 as usize >= np {
            return Err(refuse(format!("face {f}: face point out of range")));
        }
        let (p0, p1) = (
            [points[2 * i0 as usize], points[2 * i0 as usize + 1]],
            [points[2 * i1 as usize], points[2 * i1 as usize + 1]],
        );
        let mut width = normal[3 * f + 2] as f64;
        if !(width > 0.0) {
            report.face_lengths_replaced += 1;
            width = ((p1[0] - p0[0]).powi(2) + (p1[1] - p0[1]).powi(2)).sqrt();
        }
        let sides = [cell(fcells[2 * f]), cell(fcells[2 * f + 1])];
        let part = input.face_ptr[f] as usize..input.face_ptr[f + 1] as usize;
        if sides.contains(&WALL) && sides != [WALL; 2] && !part.is_empty() {
            edges.push(EdgeFace {
                inner: if sides[0] == WALL { sides[1] } else { sides[0] },
                p0,
                p1,
                width,
                table: FaceTable::new(
                    crest[f] as f64,
                    input.face_z[part.clone()].to_vec(),
                    input.face_a[part.clone()].to_vec(),
                    input.face_r[part.clone()].to_vec(),
                    input.face_n[part].to_vec(),
                ),
                input: f as u32,
            });
        }
        input.face_cells.push(sides);
        input.face_p0.push(p0);
        input.face_p1.push(p1);
        input.face_width.push(width);
        input.face_crest.push(crest[f] as f64);
    }
    // Cells next to the external boundary lines.
    let external = "Geometry/Boundary Condition Lines/External Faces";
    let mut boundary_cells: Vec<u32> = Vec::new();
    if h.exists(external).map_err(refuse)? {
        for face in h.compound_number(external, "Face Index").map_err(refuse)? {
            let f = face as usize;
            if f >= nf {
                return Err(refuse(format!("boundary face {f} is not in the mesh")));
            }
            for c in [cell(fcells[2 * f]), cell(fcells[2 * f + 1])] {
                if c != WALL {
                    boundary_cells.push(c);
                }
            }
        }
    }
    boundary_cells.sort_unstable();
    boundary_cells.dedup();
    h.verify_source().map_err(refuse)?;
    let mapped_input = h.into_mapped_input();

    let mut mesh = Mesh::build(input)?;
    mesh.set_imposed(&boundary_cells)?;
    let native_sign = mesh
        .face_of_input
        .iter()
        .enumerate()
        .map(|(k, &f)| {
            let f = f as usize;
            let dot = normal[3 * f] as f64 * mesh.nx[k] + normal[3 * f + 1] as f64 * mesh.ny[k];
            if dot >= 0.0 { 1.0 } else { -1.0 }
        })
        .collect();
    report.cells = p;
    report.ghost_cells = all - p;
    report.faces = nf;
    report.interior_faces = mesh.nf;
    report.boundary_cells = boundary_cells.len();
    Ok(Loaded {
        mesh,
        report,
        native_sign,
        boundary_cells,
        cells: p,
        root_attrs,
        edges,
        path: path.to_path_buf(),
        mapped_input,
        all_cells: all,
        all_faces: nf,
    })
}

/// The saved rows of a result file for the flow area of a [`Loaded`] mesh.
pub struct NativeRows {
    /// Seconds from the start of the simulation.
    pub times: Vec<f64>,
    stage: Vec<f32>,
    velocity: Vec<f32>,
    /// Cumulative rain excess, in the length unit of the mesh (empty when the run had none).
    excess: Vec<f64>,
    all_cells: usize,
    all_faces: usize,
    /// Rows made from the plan's rain and not saved by a solver: their stages are the first one's.
    pub made: bool,
}

impl Loaded {
    /// Check the mesh source across the row, forcing and eddy reads and the solve.
    pub fn verify_source(&self) -> Result<(), Mode2Error> {
        if let Some(input) = &self.mapped_input {
            input.verify(&self.path).map_err(refuse)?;
        }
        Ok(())
    }

    /// A face on the edge of the area, by its place in the file.
    pub fn edge(&self, face: u32) -> Option<&EdgeFace> {
        let at = self.edges.binary_search_by_key(&face, |e| e.input);
        at.ok().map(|k| &self.edges[k])
    }

    /// Reads the saved rows (the result file may be the file the mesh came from).
    pub fn rows(&self, result: Option<&Path>) -> Result<NativeRows, Mode2Error> {
        let h = H5::open(result.unwrap_or(&self.path)).map_err(refuse)?;
        let (_, days) = h.f64_array(&format!("{SERIES}/Time")).map_err(refuse)?;
        let base = format!("{SERIES}/2D Flow Areas/{}", self.report.area);
        let (shape, stage) = h
            .f32_array(&format!("{base}/Water Surface"))
            .map_err(refuse)?;
        if shape.len() != 2
            || shape[0] as usize != days.len()
            || shape[1] as usize != self.all_cells
        {
            return Err(refuse(format!("Water Surface is {shape:?}")));
        }
        let (shape, velocity) = h
            .f32_array(&format!("{base}/Face Velocity"))
            .map_err(refuse)?;
        if shape.len() != 2
            || shape[0] as usize != days.len()
            || shape[1] as usize != self.all_faces
        {
            return Err(refuse(format!("Face Velocity is {shape:?}")));
        }
        let path = format!("{base}/Cell Cumulative Excess Depth");
        let mut excess = Vec::new();
        if h.exists(&path).map_err(refuse)? {
            let units = h
                .attrs(&path)
                .map_err(refuse)?
                .get("Units")
                .and_then(|v| v.as_text().map(str::to_string));
            let to_length = match units.as_deref() {
                Some("in") => 1.0 / 12.0,
                Some("mm") => 1.0e-3,
                other => return Err(refuse(format!("rain excess in units {other:?}"))),
            };
            let (shape, raw) = h.f32_array(&path).map_err(refuse)?;
            if shape.len() != 2
                || shape[0] as usize != days.len()
                || shape[1] as usize != self.all_cells
            {
                return Err(refuse(format!("Cell Cumulative Excess Depth is {shape:?}")));
            }
            excess = raw.iter().map(|&v| v as f64 * to_length).collect();
        }
        h.verify_source().map_err(refuse)?;
        Ok(NativeRows {
            times: days
                .iter()
                .map(|d| (d * 86_400.0e3).round() / 1.0e3)
                .collect(),
            stage,
            velocity,
            excess,
            all_cells: self.all_cells,
            all_faces: self.all_faces,
            made: false,
        })
    }

    /// Rows for a plan the native solver has no usable result of: the first saved state, its
    /// boundary stages held, and the plan's own gridded rain (no infiltration), a row every
    /// `every_s` seconds. Record timestamps are period ends, independent of the output cadence.
    pub fn event_rows(&self, every_s: f64, count: usize) -> Result<NativeRows, Mode2Error> {
        let mut rows = self.rows(None)?;
        let h = H5::open(&self.path).map_err(refuse)?;
        let rain = "Event Conditions/Meteorology/Precipitation";
        let a = h.attrs(rain).map_err(refuse)?;
        let text = |k: &str| a.get(k).and_then(|v| v.as_text()).unwrap_or("").to_string();
        if text("Mode") != "Gridded" || text("Data Type") != "per-cum" || text("Units") != "in" {
            return Err(refuse(format!(
                "rain is {:?}, {:?} in {:?}: only gridded inches per interval are read",
                text("Mode"),
                text("Data Type"),
                text("Units")
            )));
        }
        let ratio = a.get("Ratio").and_then(|v| v.as_f64()).unwrap_or(1.0);
        let (shape, values) = h.f32_array(&format!("{rain}/Values")).map_err(refuse)?;
        let at = format!("{rain}/2D Flow Areas/{}", self.report.area);
        let (info_shape, info) = h.i32_array(&format!("{at}/Cell Info")).map_err(refuse)?;
        let (_, index) = h.i32_array(&format!("{at}/Cell Indexes")).map_err(refuse)?;
        let (_, weight) = h.f32_array(&format!("{at}/Cell Weights")).map_err(refuse)?;
        let plan = h.attrs("Plan Data/Plan Information").map_err(refuse)?;
        let origin = plan
            .get("Simulation Start Time")
            .and_then(|v| v.as_text())
            .ok_or_else(|| refuse("rain requires Simulation Start Time".into()))?;
        let ends = timestamps_at(
            &h,
            &format!("{rain}/Timestamp"),
            parse_datetime(origin).map_err(refuse)?,
        )
        .map_err(refuse)?;
        if shape.len() != 2
            || count == 0
            || !(every_s > 0.0 && (every_s * count as f64).is_finite())
            || ends.len() < 2
            || shape[0] as usize != ends.len()
            || shape[1] == 0
            || !ratio.is_finite()
            || ratio < 0.0
            || values.iter().any(|v| !v.is_finite() || *v < 0.0)
            || pairs(&info_shape, 2, "rain Cell Info")? < self.cells
            || index.len() != weight.len()
        {
            return Err(refuse(format!("rain Values are {shape:?}, {count} asked")));
        }
        let width = shape[1] as usize;
        let mut sum = vec![0.0f64; self.all_cells];
        let mut excess = sum.clone();
        for step in 0..count {
            let from_s = step as f64 * every_s;
            let to_s = (step + 1) as f64 * every_s;
            for (k, fraction) in wet_periods(&ends, from_s, to_s) {
                for (c, s) in sum.iter_mut().enumerate().take(self.cells) {
                    let (from, n) = (info[2 * c] as usize, info[2 * c + 1] as usize);
                    let part = from..from
                        .checked_add(n)
                        .ok_or_else(|| refuse("rain cell offset overflow".into()))?;
                    let (Some(cells), Some(w)) = (index.get(part.clone()), weight.get(part)) else {
                        return Err(refuse(format!("rain weights of cell {c}")));
                    };
                    for (&i, &w) in cells.iter().zip(w) {
                        let v = values[k * width..][..width]
                            .get(i as usize)
                            .copied()
                            .ok_or_else(|| refuse(format!("rain cell index {i}")))?;
                        if !w.is_finite() || w < 0.0 {
                            return Err(refuse(format!("rain weight of cell {c}")));
                        }
                        if v > 0.0 {
                            *s += f64::from(v) * f64::from(w) * ratio / 12.0 * fraction;
                        }
                    }
                }
            }
            excess.extend_from_slice(&sum);
        }
        rows.stage.truncate(self.all_cells);
        rows.velocity.truncate(self.all_faces);
        rows.stage = rows.stage.repeat(count + 1);
        rows.velocity = rows.velocity.repeat(count + 1);
        rows.times = (0..=count).map(|k| k as f64 * every_s).collect();
        rows.excess = excess;
        rows.made = true;
        h.verify_source().map_err(refuse)?;
        Ok(rows)
    }
}

impl NativeRows {
    /// Stage of every cell of the mesh at a saved row.
    pub fn stage(&self, row: usize, loaded: &Loaded) -> Vec<f64> {
        let at = row * self.all_cells;
        self.stage[at..at + loaded.cells]
            .iter()
            .map(|&v| v as f64)
            .collect()
    }

    /// Face-normal velocity of every face of the mesh at a saved row, in the mesh's sense.
    pub fn velocity(&self, row: usize, loaded: &Loaded) -> Vec<f64> {
        let at = row * self.all_faces;
        loaded
            .mesh
            .face_of_input
            .iter()
            .zip(&loaded.native_sign)
            .map(|(&f, &s)| s * self.velocity[at + f as usize] as f64)
            .collect()
    }

    /// The mean rain-excess rate of each cell between two rows, as a volume per time.
    pub fn excess_rate(&self, row0: usize, row1: usize, loaded: &Loaded) -> Vec<f64> {
        let span = self.times[row1] - self.times[row0];
        if self.excess.is_empty() || !(span > 0.0) {
            return vec![0.0; loaded.cells];
        }
        let (a, b) = (row0 * self.all_cells, row1 * self.all_cells);
        (0..loaded.cells)
            .map(|c| {
                let depth = self.excess[b + c] - self.excess[a + c];
                if depth > 0.0 {
                    depth * loaded.mesh.surf[c] / span
                } else {
                    0.0
                }
            })
            .collect()
    }
}

/// Fraction of each observed period inside this step. As in the native clock, the first
/// period has the duration between the first two endpoints. There is no endpoint hold.
fn wet_periods(ends: &[f64], from: f64, to: f64) -> impl Iterator<Item = (usize, f64)> + '_ {
    let first = ends.partition_point(|&t| t <= from);
    (first..ends.len())
        .map(move |k| {
            let start = if k == 0 {
                ends[0] - (ends[1] - ends[0])
            } else {
                ends[k - 1]
            };
            (k, start, ends[k])
        })
        .take_while(move |&(_, start, _)| start < to)
        .map(move |(k, start, end)| (k, (end.min(to) - start.max(from)) / (end - start)))
}

#[cfg(test)]
mod rain_tests {
    use super::wet_periods;

    #[test]
    fn offset_grid_crosses_last_wet_period_then_stays_dry() {
        let ends = [30., 40., 60.];
        let depths = [2., 4., 8.];
        let mut total = 0.;
        let cumulative = (0..6)
            .map(|k| {
                let t = f64::from(k) * 16.;
                for (j, fraction) in wet_periods(&ends, t, t + 16.) {
                    total += depths[j] * fraction;
                }
                total
            })
            .collect::<Vec<_>>();
        assert_eq!(cumulative, [0., 2.8, 9.2, 14., 14., 14.]);
        assert_eq!(wet_periods(&ends, 60., 3600.).count(), 0);
    }
}
