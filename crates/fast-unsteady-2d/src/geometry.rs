//! Read the preprocessed geometry embedded in a plan HDF, or the standalone geometry HDF.

use crate::dw_gradient::FaceGradients;
use crate::htab::{HydraulicTables, Tables, repair_repeats};
use crate::mesh::{Cell, Face, Mesh, OrientedFace};
use fast_unsteady_bundle::{Bundle, hdf::H5};
use std::sync::{Arc, OnceLock};
use std::{ops::Range, path::Path};

pub(crate) const AREAS: &str = "Geometry/2D Flow Areas";

/// One 2D flow area. The mesh and the table values are read-only during a run, so solves of one
/// plan in one process hold the same copy ([`FlowArea::share`]). Code that edits them while a
/// model is read goes through [`FlowArea::edit`].
#[derive(Debug)]
pub struct FlowArea {
    pub name: String,
    pub mesh: Arc<Mesh>,
    pub tables: HydraulicTables,
    derived: Arc<Derived>,
}

/// Values computed from an area's mesh and tables alone: built on first use, then shared by
/// every user of the area.
#[derive(Default)]
pub(crate) struct Derived {
    gradients: OnceLock<Result<FaceGradients, String>>,
    /// The arrays a VRAM-resident session uploads, kept only while a session is being created.
    #[cfg(feature = "gpu-amg")]
    pub(crate) upload: std::sync::Mutex<std::sync::Weak<crate::model::vram_dw::StaticUpload>>,
    /// Likewise for the SWE engine.
    #[cfg(feature = "gpu-amg")]
    pub(crate) swe_upload:
        std::sync::Mutex<std::sync::Weak<fast_unsteady_gpu_dw_cuda::SweVramMesh>>,
}

impl std::fmt::Debug for Derived {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Derived").finish_non_exhaustive()
    }
}

#[derive(Debug)]
pub struct Geometry {
    pub areas: Vec<FlowArea>,
}

/// Whether a file is solved under the HEC-RAS 6.6 SWE-ELM rules (docs/rulesets.md): raw stored face
/// normals, the 6.6 boundary friction order and the 6.6 accumulation orders.
fn legacy_swe(h5: &H5) -> Result<bool, String> {
    let root = h5.attrs("/")?;
    let version = root.get("File Version").and_then(|v| v.as_text());
    Ok(version.and_then(fast_unsteady_bundle::ruleset::of_file)
        == Some(fast_unsteady_bundle::ruleset::RuleSet::Hecras66))
}

impl Geometry {
    /// The geometry of the bundle's plan. Solves that share a pooled bundle, or pooled bundles
    /// with identical `Geometry` groups ([`Bundle::shared_geometry`]), share one read of it: it
    /// is read from that group alone. When `--mesh-cache` / `FAST_UNSTEADY_MESH_CACHE` is active,
    /// loads from (or populates) a SHA-256-keyed `.fumesh` mmap snapshot.
    pub fn from_bundle(bundle: &Bundle) -> Result<Self, String> {
        let read_with_cache = || {
            if let Some(cache_dir) = crate::mesh_cache::cache_dir() {
                let (mut geom, _) = crate::mesh_cache::load_snapshot(&cache_dir, &bundle.h5)?;
                // The snapshot may be from a run under the other rule set.
                let legacy = legacy_swe(&bundle.h5)?;
                for area in &mut geom.areas {
                    if area.mesh.legacy_swe != legacy {
                        Arc::get_mut(&mut area.mesh)
                            .ok_or("a mesh snapshot is shared before it is complete")?
                            .legacy_swe = legacy;
                    }
                }
                return Ok(geom);
            }
            Self::read(&bundle.h5)
        };
        if !bundle.is_shared() {
            return read_with_cache();
        }
        let read =
            bundle.shared_geometry("2d.geometry", || read_with_cache().map(Self::without_memos))?;
        Ok(read.share())
    }

    /// The geometry as a source of [`Geometry::share`] only: it evaluates no section itself, so
    /// it keeps no memo.
    pub(crate) fn without_memos(mut self) -> Self {
        for area in &mut self.areas {
            area.tables.face_memo = Default::default();
        }
        self
    }

    /// Another geometry over the same meshes and tables.
    pub(crate) fn share(&self) -> Self {
        Self {
            areas: self.areas.iter().map(FlowArea::share).collect(),
        }
    }

    pub fn open(path: &Path) -> Result<Self, String> {
        Self::read(&H5::open(path)?)
    }

    pub fn read(h5: &H5) -> Result<Self, String> {
        let attributes = format!("{AREAS}/Attributes");
        let names = h5.compound_strings(&attributes, &["Name"])?;
        let counts = h5.compound_number(&attributes, "Cell Count")?;
        let areas = names
            .into_iter()
            .zip(counts)
            .map(|(row, count)| {
                let name = &row[0];
                if name.is_empty() || count < 1.0 {
                    return Err(format!(
                        "{attributes}: invalid name or cell count ({name:?}, {count})"
                    ));
                }
                FlowArea::read(h5, name, count as usize).map_err(|error| format!("{name}: {error}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        if areas.is_empty() {
            return Err(format!("{attributes}: no 2D flow areas"));
        }
        h5.verify_source()?;
        Ok(Self { areas })
    }
}

impl FlowArea {
    pub(crate) fn new(name: String, mesh: Mesh, tables: HydraulicTables) -> Self {
        Self {
            name,
            mesh: Arc::new(mesh),
            tables,
            derived: Arc::default(),
        }
    }

    /// Another area over the same mesh, tables and derived values, with a section memo of its
    /// own: the memo follows the stages of one run.
    pub(crate) fn share(&self) -> Self {
        Self {
            name: self.name.clone(),
            mesh: self.mesh.clone(),
            tables: self.tables.share(),
            derived: self.derived.clone(),
        }
    }

    /// The mesh and the face tables for an edit. Parts another area also holds are copied first,
    /// and the values derived from them are dropped.
    pub(crate) fn edit(&mut self) -> (&mut Mesh, &mut Tables<4>) {
        self.derived = Arc::default();
        (
            Arc::make_mut(&mut self.mesh),
            Arc::make_mut(&mut self.tables.face_area),
        )
    }

    /// The normal and tangential gradient stencils of the mesh faces.
    pub(crate) fn gradients(&self) -> Result<&FaceGradients, String> {
        self.derived
            .gradients
            .get_or_init(|| FaceGradients::build(&self.mesh))
            .as_ref()
            .map_err(Clone::clone)
    }

    #[cfg(feature = "gpu-amg")]
    pub(crate) fn derived(&self) -> &Derived {
        &self.derived
    }

    fn read(h5: &H5, name: &str, physical_cell_count: usize) -> Result<Self, String> {
        let path = |dataset: &str| format!("{AREAS}/{name}/{dataset}");
        let centers = rows::<2, _>(
            h5.f64_array(&path("Cells Center Coordinate"))?,
            "cell centers",
        )?;
        let cell_count = centers.len();
        if physical_cell_count > cell_count {
            return Err("physical cell count exceeds cell rows".into());
        }
        let cell_z = column(
            h5.f32_array(&path("Cells Minimum Elevation"))?,
            cell_count,
            "cell minimum elevation",
        )?;
        let cell_area = column(
            h5.f32_array(&path("Cells Surface Area"))?,
            cell_count,
            "cell surface area",
        )?;
        let face_points = rows::<2, _>(
            h5.f64_array(&path("FacePoints Coordinate"))?,
            "face point coordinates",
        )?;
        let face_cells = rows::<2, _>(h5.i32_array(&path("Faces Cell Indexes"))?, "face cells")?;
        let face_count = face_cells.len();
        let face_nodes = rows::<2, _>(
            h5.i32_array(&path("Faces FacePoint Indexes"))?,
            "face endpoints",
        )?;
        let normals = rows::<3, _>(
            h5.f32_array(&path("Faces NormalUnitVector and Length"))?,
            "face normals and lengths",
        )?;
        let face_z = column(
            h5.f32_array(&path("Faces Minimum Elevation"))?,
            face_count,
            "face minimum elevation",
        )?;
        if face_count == 0 || face_count != face_nodes.len() || face_count != normals.len() {
            return Err("inconsistent face counts".into());
        }

        let mut faces = Vec::with_capacity(face_count);
        for (index, ((cells, nodes), normal)) in face_cells
            .into_iter()
            .zip(face_nodes)
            .zip(normals)
            .enumerate()
        {
            let cells = indices(cells, cell_count, "cell", index)?;
            let points = indices(nodes, face_points.len(), "point", index)?;
            let [nx, ny, length] = normal;
            if cells[0] == cells[1]
                || cells.iter().all(|&cell| cell >= physical_cell_count)
                || points[0] == points[1]
                || !length.is_finite()
                || length <= 0.0
                || !nx.is_finite()
                || !ny.is_finite()
                || !face_z[index].is_finite()
            {
                return Err(format!("invalid face {index}"));
            }
            faces.push(Face {
                cells,
                points,
                unit_normal: [nx, ny],
                length,
                minimum_elevation: face_z[index],
            });
        }

        let cell_face_rows = rows::<2, _>(
            h5.i32_array(&path("Cells Face and Orientation Values"))?,
            "oriented cell faces",
        )?;
        let cell_face_ranges = ranges(
            h5.i32_array(&path("Cells Face and Orientation Info"))?,
            cell_count,
            cell_face_rows.len(),
            "oriented cell faces",
        )?;
        let mut cells = Vec::with_capacity(cell_count);
        let mut cell_faces = Vec::with_capacity(cell_face_rows.len());
        let mut face_sides = vec![[false; 2]; face_count];
        for (cell, range) in cell_face_ranges.into_iter().enumerate() {
            if range.is_empty()
                || !centers[cell].iter().all(|x| x.is_finite())
                || (cell < physical_cell_count
                    && (!cell_z[cell].is_finite()
                        || !cell_area[cell].is_finite()
                        || cell_area[cell] <= 0.0))
            {
                return Err(format!("invalid cell {cell}"));
            }
            for &[id, orientation] in &cell_face_rows[range.clone()] {
                let face =
                    usize::try_from(id).map_err(|_| format!("cell {cell}: negative face {id}"))?;
                let side = match orientation {
                    1 => 0,
                    -1 => 1,
                    _ => {
                        return Err(format!(
                            "cell {cell}: invalid face orientation {orientation}"
                        ));
                    }
                };
                if faces.get(face).map(|f| f.cells[side]) != Some(cell) || face_sides[face][side] {
                    return Err(format!("cell {cell}: inconsistent adjacency for face {id}"));
                }
                face_sides[face][side] = true;
                cell_faces.push(OrientedFace { face, orientation });
            }
            cells.push(Cell {
                center: centers[cell],
                minimum_elevation: cell_z[cell],
                surface_area: cell_area[cell],
                faces: range,
            });
        }
        if face_sides.contains(&[false, true])
            || face_sides.contains(&[true, false])
            || face_sides.contains(&[false, false])
        {
            return Err("a face is missing from its adjacent cells".into());
        }

        let cell_volume = table(
            h5,
            &path("Cells Volume Elevation"),
            cell_count,
            |cell, curve| repair_repeats(curve, f64::from(cells[cell].surface_area)),
        )?;
        let face_area = table(h5, &path("Faces Area Elevation"), face_count, |_, _| ())?;
        for cell in 0..cell_count {
            if cell_volume.curve(cell).is_empty() == (cell < physical_cell_count) {
                return Err(format!("cell {cell}: unexpected volume curve length"));
            }
        }
        if face_area.ranges.iter().any(|r| r.len() < 2) {
            return Err("face area curve has fewer than two rows".into());
        }

        let mut mesh =
            Mesh::with_edge_vectors(cells, faces, face_points, physical_cell_count, cell_faces);
        mesh.legacy_swe = legacy_swe(h5)?;
        let tables = HydraulicTables {
            cell_volume: Arc::new(cell_volume),
            face_memo: crate::htab::FaceMemo::new(face_area.ranges.len()),
            face_area: Arc::new(face_area),
        };
        let area = Self::new(name.to_owned(), mesh, tables);
        crate::htab::certify::audit_or_enforce_from_env(&area)?;
        Ok(area)
    }
}

fn indices(pair: [i32; 2], bound: usize, kind: &str, face: usize) -> Result<[usize; 2], String> {
    let [a, b] = pair.map(|i| i as usize);
    if a >= bound || b >= bound {
        return Err(format!(
            "face {face}: {kind} indices {pair:?} outside 0..{bound}"
        ));
    }
    Ok([a, b])
}

pub(crate) fn rows<const N: usize, T: Copy>(
    (shape, values): (Vec<u64>, Vec<T>),
    label: &str,
) -> Result<Vec<[T; N]>, String> {
    if shape.len() != 2 || shape[1] != N as u64 {
        return Err(format!("{label}: expected {N} columns, got {shape:?}"));
    }
    Ok(values.as_chunks::<N>().0.to_vec())
}

fn column<T>(
    (shape, values): (Vec<u64>, Vec<T>),
    count: usize,
    label: &str,
) -> Result<Vec<T>, String> {
    if shape != [count as u64] {
        return Err(format!("{label}: expected {count} rows, got {shape:?}"));
    }
    Ok(values)
}

pub(crate) fn ranges(
    raw: (Vec<u64>, Vec<i32>),
    count: usize,
    value_count: usize,
    label: &str,
) -> Result<Vec<Range<usize>>, String> {
    let keys = rows::<2, _>(raw, label)?;
    if keys.len() != count {
        return Err(format!("{label}: expected {count} index rows"));
    }
    let mut next = 0;
    let ranges = keys
        .into_iter()
        .map(|[start, len]| {
            if start as usize != next || len < 0 || len as usize > value_count - next {
                return Err(format!("{label}: invalid range ({start}, {len}) at {next}"));
            }
            let end = next + len as usize;
            let range = next..end;
            next = end;
            Ok(range)
        })
        .collect::<Result<Vec<_>, _>>()?;
    if next != value_count {
        return Err(format!(
            "{label}: index rows cover {next} of {value_count} values"
        ));
    }
    Ok(ranges)
}

/// The tables at `path`, each passed through `repair` before it is checked.
fn table<const N: usize>(
    h5: &H5,
    path: &str,
    count: usize,
    repair: impl Fn(usize, &mut [[f32; N]]),
) -> Result<Tables<N>, String> {
    let mut values = rows::<N, _>(h5.f32_array(&format!("{path} Values"))?, path)?;
    let ranges = ranges(
        h5.i32_array(&format!("{path} Info"))?,
        count,
        values.len(),
        path,
    )?;
    for (index, range) in ranges.iter().enumerate() {
        let curve = &mut values[range.clone()];
        repair(index, curve);
        if curve.iter().flatten().any(|x| !x.is_finite())
            || curve.windows(2).any(|w| w[0][0] >= w[1][0])
        {
            return Err(format!("{path}: invalid curve in row {index}"));
        }
    }
    Ok(Tables::from_owned(ranges, values))
}
