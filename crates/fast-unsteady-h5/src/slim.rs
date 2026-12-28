//! Pre-slimmed HDF5 layout matching FIM Commander (`fim_commander.execution.hdf_slim`) and
//! `ras_commander.hdf.HdfSlim` (`inundation-mapping` preset), written directly by the solver so
//! no post-run slimming/repacking pass is required.
//!
//! Kept 2D per-mesh time series under [`FIM_SLIM_SERIES_ROOT`]:
//! - `Water Surface` (required for depth/WSE mapping, arrival/duration, parent extract)
//! - `Face Flow` (required for parent extract / Gen 5 section sampling), falling back to
//!   `Face Velocity` ONLY for meshes that do not carry `Face Flow`
//! - `Cell Cumulative Precipitation Depth` and `Cell Cumulative Excess Depth` (kept whenever
//!   present, for Gen 5.1 pluvial index and forcing extraction)
//! - `Depth` (kept whenever present)
//! - Any caller-supplied `extra_series`
//!
//! All other per-mesh 2D `(nt, ne)` time series are dropped, and kept series are tiled into
//! `(min(time_chunk_steps, nt), min(space_chunk_size, ne))` chunks (default `16 x 16384`) with
//! HDF5 `shuffle` + `deflate` (default level 4).

use crate::writer::{Dataset, File, Storage};
use std::collections::{BTreeMap, BTreeSet};

/// Base Output 2D Flow Areas unsteady time-series root (identical to `hdf_slim.SERIES_ROOT`).
pub const FIM_SLIM_SERIES_ROOT: &str =
    "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/2D Flow Areas";

/// Base Output 2D Flow Areas summary output root.
pub const FIM_SLIM_SUMMARY_ROOT: &str =
    "Results/Unsteady/Output/Output Blocks/Base Output/Summary Output/2D Flow Areas";

/// Default FIM Commander time-axis chunk length (matches `SlimPolicy.time_chunk_steps = 16`).
pub const DEFAULT_TIME_CHUNK_STEPS: u64 = 16;

/// Default FIM Commander spatial chunk width (matches `SlimPolicy.space_chunk_size = 16384`).
pub const DEFAULT_SPACE_CHUNK_SIZE: u64 = 16_384;

/// Default FIM Commander deflate level (matches `SlimPolicy.deflate_level = 4`).
pub const DEFAULT_DEFLATE_LEVEL: u32 = 4;

/// Series always kept when present (matches `DEFAULT_KEEP` + `KEEP_IF_PRESENT` in `hdf_slim`).
pub const FIM_SLIM_BASE_KEEP: &[&str] = &[
    "Water Surface",
    "Face Flow",
    "Cell Cumulative Precipitation Depth",
    "Cell Cumulative Excess Depth",
    "Depth",
];

/// Fallback kept ONLY for a mesh that lacks `Face Flow` (matches `FACE_FLOW_FALLBACK`).
pub const FIM_SLIM_FACE_FLOW_FALLBACK: &str = "Face Velocity";

/// Geometry datasets under `Geometry/2D Flow Areas/<mesh>/` needed by `fast-map`, `fast-hdf`,
/// `ras-commander`, and FIM Commander mapping — omitting the multi-GB preprocessed hydraulic
/// property tables (`Faces Profile Values`, `Faces Area Elevation Values`,
/// `Cells Volume Elevation Values`, etc.).
pub const MINIMAL_MESH_GEOMETRY_DATASETS: &[&str] = &[
    "Cell Info",
    "Cells Center Coordinate",
    "Cells Center Manning's n",
    "Cells Face and Orientation Info",
    "Cells Face and Orientation Values",
    "Cells FacePoint Indexes",
    "Cells Minimum Elevation",
    "Cells Surface Area",
    "FacePoints Coordinate",
    "FacePoints Elevation",
    "FacePoints Face and Orientation Info",
    "FacePoints Face and Orientation Values",
    "FacePoints Is Perimeter",
    "Faces Cell Indexes",
    "Faces FacePoint Indexes",
    "Faces Low Elevation Centroid",
    "Faces Minimum Elevation",
    "Faces NormalUnitVector and Length",
    "Faces Perimeter Info",
    "Faces Perimeter Values",
    "Perimeter",
];

/// Policy governing direct FIM-slim packing at write time.
#[derive(Debug, Clone, PartialEq)]
pub struct FimSlimPolicy {
    /// Additional per-mesh 2D time-series dataset names kept besides the FIM Commander defaults.
    pub extra_series: Vec<String>,
    /// Tile length along the time axis (default 16).
    pub time_chunk_steps: u64,
    /// Tile width along the cell/face axis (default 16384).
    pub space_chunk_size: u64,
    /// HDF5 deflate level: `1..=9` for shuffle+deflate, or `0` for uncompressed tiled/contiguous.
    pub deflate_level: u32,
    /// Also apply shuffle+deflate spatial tiling to 2D `Summary Output` datasets.
    pub tile_summaries: bool,
    /// Strictly opt-in mantissa bit-grooming tolerance in feet (default `None` = lossless).
    /// When set, low mantissa bits below the tolerance are zeroed (round-to-nearest-even)
    /// before HDF5 byte-shuffle + deflate, guaranteeing `|q(x) - x| <= tol` on every cell.
    /// Never active in `--output-profile full` or default `fim-slim`.
    pub quantize_ft: Option<f32>,
}

impl Default for FimSlimPolicy {
    fn default() -> Self {
        Self {
            extra_series: Vec::new(),
            time_chunk_steps: DEFAULT_TIME_CHUNK_STEPS,
            space_chunk_size: DEFAULT_SPACE_CHUNK_SIZE,
            deflate_level: DEFAULT_DEFLATE_LEVEL,
            tile_summaries: true,
            quantize_ft: None,
        }
    }
}

impl FimSlimPolicy {
    /// Validate chunk and compression settings.
    pub fn validate(&self) -> Result<(), String> {
        if self.time_chunk_steps == 0 || self.space_chunk_size == 0 {
            return Err("fim-slim chunk dimensions must be positive".into());
        }
        if self.deflate_level > 9 {
            return Err(format!(
                "fim-slim deflate level must be 0..=9, got {}",
                self.deflate_level
            ));
        }
        if let Some(tol) = self.quantize_ft
            && (!tol.is_finite() || tol <= 0.0)
        {
            return Err(format!(
                "--slim-quantize tolerance must be finite and positive, got {tol}"
            ));
        }
        for name in &self.extra_series {
            if name.trim().is_empty() || name.contains('/') {
                return Err(format!("invalid --extra-series name {name:?}"));
            }
        }
        Ok(())
    }

    /// Whether `dataset_name` directly inside a mesh time-series group should be kept.
    pub fn keeps_series(&self, dataset_name: &str, mesh_has_face_flow: bool) -> bool {
        if FIM_SLIM_BASE_KEEP.contains(&dataset_name) {
            return true;
        }
        if !mesh_has_face_flow && dataset_name == FIM_SLIM_FACE_FLOW_FALLBACK {
            return true;
        }
        self.extra_series.iter().any(|extra| extra == dataset_name)
    }

    /// Storage layout for a kept 2D `(nt, ne)` time series.
    pub fn series_storage(&self, shape: &[u64]) -> Storage {
        if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
            return Storage::default();
        }
        let tc = self.time_chunk_steps.min(shape[0]).max(1);
        let ec = self.space_chunk_size.min(shape[1]).max(1);
        if self.deflate_level == 0 {
            Storage {
                chunks: None,
                deflate: None,
                shuffle: false,
            }
        } else {
            Storage {
                chunks: Some(vec![tc, ec]),
                deflate: Some(self.deflate_level),
                shuffle: true,
            }
        }
    }

    /// Storage layout for a 2D summary dataset (e.g. `[2, N_cells]` `Maximum Water Surface`).
    pub fn summary_storage(&self, shape: &[u64]) -> Storage {
        if self.deflate_level == 0 {
            return Storage {
                chunks: None,
                deflate: None,
                shuffle: false,
            };
        }
        let level = self.deflate_level.min(4);
        match shape {
            [rows, cols] if *rows > 0 && *cols > 0 => Storage {
                chunks: Some(vec![(*rows).min(2), (*cols).min(self.space_chunk_size)]),
                deflate: Some(level),
                shuffle: true,
            },
            [len] if *len > 0 => Storage {
                chunks: Some(vec![(*len).min(self.space_chunk_size)]),
                deflate: Some(level),
                shuffle: true,
            },
            _ => Storage::default(),
        }
    }
}

/// Summary of what [`apply_fim_slim`] kept, dropped, canonicalized, quantized, and re-tiled.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SlimStats {
    pub kept_series: Vec<String>,
    pub dropped_series: Vec<String>,
    pub face_velocity_fallback_meshes: Vec<String>,
    pub rechunked_datasets: usize,
    pub rechunked_summaries: usize,
    pub canonicalized_dry_values: usize,
    pub quantized_values: usize,
    pub quantize_max_abs_err: f32,
}

/// Round-to-nearest-even mantissa bit-grooming for IEEE-754 `f32`.
///
/// Clears the largest number of low mantissa bits such that `|quantize_f32(x, tol) - x| <= tol`
/// holds for EVERY finite `f32` value `x`. Zeroing low mantissa bits exposes long runs of zero
/// bytes in the LSB plane after HDF5 byte-shuffle, dramatically improving deflate speed and ratio.
#[inline]
pub fn quantize_f32(x: f32, tol: f32) -> f32 {
    if !x.is_finite() || !tol.is_finite() || tol <= 0.0 {
        return x;
    }
    if x.abs() <= 0.5 * tol {
        return 0.0;
    }
    let bits = x.to_bits();
    let biased_exp = ((bits >> 23) & 0xFF) as i32;
    if biased_exp == 0 || biased_exp >= 254 {
        return x;
    }
    let exp_x = biased_exp - 127;
    let exp_tol = ((tol.to_bits() >> 23) & 0xFF) as i32 - 127;
    // With `z` low mantissa bits cleared via round-to-nearest-even:
    //   max_err <= 0.5 * 2^(exp_x - 23 + z) = 2^(exp_x - 24 + z).
    // Picking `z = clamp(exp_tol - exp_x + 24, 0, 23)` guarantees
    //   max_err <= 2^exp_tol <= tol.
    let z = (exp_tol - exp_x + 24).clamp(0, 23) as u32;
    if z == 0 {
        return x;
    }
    let sign = bits & 0x8000_0000;
    let mag = bits & 0x7FFF_FFFF;
    let half = 1u32 << (z - 1);
    let mask = !((1u32 << z) - 1);
    let lsb = (mag >> z) & 1;
    let rounded = (mag + (half - 1) + lsb) & mask;
    f32::from_bits(sign | rounded)
}

/// Canonicalize dry cells (`wse <= bed_min`) in a row-major `[rows, stride]` float32 WSE buffer
/// to exact `bed_min` bits (losslessly eliminating wetting/drying ULP jitter), and optionally
/// quantize wet cells with `quantize_ft` while clamping quantized wet values `>= bed_min`.
///
/// Returns `(canonicalized_dry_count, quantized_count, max_abs_err)`.
pub fn process_wse_bytes(
    bytes: &mut [u8],
    rows: usize,
    stride: usize,
    bed_min: Option<&[f32]>,
    quantize_ft: Option<f32>,
) -> (usize, usize, f32) {
    let mut dry_canon = 0usize;
    let mut q_count = 0usize;
    let mut max_err = 0.0f32;
    let row_bytes = stride * 4;
    if row_bytes == 0 || bytes.len() < rows * row_bytes {
        return (0, 0, 0.0);
    }
    for r in 0..rows {
        let row = &mut bytes[r * row_bytes..(r + 1) * row_bytes];
        let (chunks, _) = row.as_chunks_mut::<4>();
        for (c, cell_bytes) in chunks.iter_mut().enumerate() {
            let v = f32::from_le_bytes(*cell_bytes);
            if !v.is_finite() {
                continue;
            }
            if let Some(beds) = bed_min
                && let Some(&bed) = beds.get(c)
                && bed.is_finite()
            {
                if v <= bed {
                    if v.to_bits() != bed.to_bits() {
                        *cell_bytes = bed.to_le_bytes();
                        dry_canon += 1;
                    }
                    continue;
                }
                if let Some(tol) = quantize_ft {
                    let q = quantize_f32(v, tol).max(bed);
                    let err = (q - v).abs();
                    if err > max_err {
                        max_err = err;
                    }
                    *cell_bytes = q.to_le_bytes();
                    q_count += 1;
                }
                continue;
            }
            if let Some(tol) = quantize_ft {
                let q = quantize_f32(v, tol);
                let err = (q - v).abs();
                if err > max_err {
                    max_err = err;
                }
                *cell_bytes = q.to_le_bytes();
                q_count += 1;
            }
        }
    }
    (dry_canon, q_count, max_err)
}

/// Canonicalize non-positive depth cells (`<= 0.0`) to exact `+0.0` and optionally quantize
/// positive values with `quantize_ft`.
pub fn process_depth_bytes(bytes: &mut [u8], quantize_ft: Option<f32>) -> (usize, usize, f32) {
    let mut dry_canon = 0usize;
    let mut q_count = 0usize;
    let mut max_err = 0.0f32;
    let (chunks, _) = bytes.as_chunks_mut::<4>();
    for cell_bytes in chunks {
        let v = f32::from_le_bytes(*cell_bytes);
        if !v.is_finite() {
            continue;
        }
        if v <= 0.0 {
            if v.to_bits() != 0.0f32.to_bits() {
                *cell_bytes = 0.0f32.to_le_bytes();
                dry_canon += 1;
            }
            continue;
        }
        if let Some(tol) = quantize_ft {
            let q = quantize_f32(v, tol).max(0.0);
            let err = (q - v).abs();
            if err > max_err {
                max_err = err;
            }
            *cell_bytes = q.to_le_bytes();
            q_count += 1;
        }
    }
    (dry_canon, q_count, max_err)
}

/// Quantize a contiguous slice of little-endian `f32` values in-place (used for non-WSE physical
/// series when `--slim-quantize <TOL>` is explicitly enabled).
pub fn quantize_f32_bytes(bytes: &mut [u8], tol: f32) -> (usize, f32) {
    let mut q_count = 0usize;
    let mut max_err = 0.0f32;
    let (chunks, _) = bytes.as_chunks_mut::<4>();
    for cell_bytes in chunks {
        let v = f32::from_le_bytes(*cell_bytes);
        if !v.is_finite() {
            continue;
        }
        let q = quantize_f32(v, tol);
        let err = (q - v).abs();
        if err > max_err {
            max_err = err;
        }
        *cell_bytes = q.to_le_bytes();
        q_count += 1;
    }
    (q_count, max_err)
}

/// Whether `path` is a dataset directly under `FIM_SLIM_SUMMARY_ROOT/<mesh>/<dataset>`.
fn direct_mesh_summary(path: &str) -> Option<(&str, &str)> {
    let rest = path
        .strip_prefix(FIM_SLIM_SUMMARY_ROOT)?
        .strip_prefix('/')?;
    let (mesh, leaf) = rest.split_once('/')?;
    if mesh.is_empty() || leaf.is_empty() || leaf.contains('/') {
        return None;
    }
    Some((mesh, leaf))
}

/// Split a path directly under `FIM_SLIM_SERIES_ROOT/<mesh>/<dataset>` into `(mesh, dataset)`.
/// Returns `None` for nested subgroups (e.g. `Boundary Conditions/...` or `Computations/...`).
fn direct_mesh_series(path: &str) -> Option<(&str, &str)> {
    let rest = path.strip_prefix(FIM_SLIM_SERIES_ROOT)?.strip_prefix('/')?;
    let (mesh, leaf) = rest.split_once('/')?;
    if mesh.is_empty() || leaf.is_empty() || leaf.contains('/') {
        return None;
    }
    Some((mesh, leaf))
}

/// Whether `path` is a dataset directly under `FIM_SLIM_SUMMARY_ROOT/<mesh>/<dataset>`.
fn is_mesh_summary_dataset(path: &str) -> bool {
    let Some(rest) = path
        .strip_prefix(FIM_SLIM_SUMMARY_ROOT)
        .and_then(|s| s.strip_prefix('/'))
    else {
        return false;
    };
    let Some((mesh, leaf)) = rest.split_once('/') else {
        return false;
    };
    !mesh.is_empty() && !leaf.is_empty() && !leaf.contains('/')
}

fn is_numeric_type(d: &Dataset) -> bool {
    matches!(
        d.dtype,
        crate::writer::H5Type::Float { .. } | crate::writer::H5Type::Int { .. }
    )
}

/// Apply the FIM Commander slim policy directly to an in-memory HDF5 [`File`] image before
/// encoding: drops unneeded per-mesh 2D time series, canonicalizes dry values (when bed
/// elevations are available), optionally applies `--slim-quantize`, and re-tiles kept series to
/// `(16, 16384)` + `shuffle` + `deflate(level)`.
pub fn apply_fim_slim(image: &mut File, policy: &FimSlimPolicy) -> SlimStats {
    apply_fim_slim_with_beds(image, policy, None)
}

/// As [`apply_fim_slim`], additionally supplying per-mesh `Cells Minimum Elevation` arrays so
/// dry cells (`wse <= bed_min`) are losslessly canonicalized to exact `bed_min` even when
/// `Geometry` is stored as compressed passthrough chunks or an external link.
pub fn apply_fim_slim_with_beds(
    image: &mut File,
    policy: &FimSlimPolicy,
    bed_elevations: Option<&BTreeMap<String, Vec<f32>>>,
) -> SlimStats {
    let mut stats = SlimStats::default();

    // First pass: discover each mesh's time-axis length (from Water Surface) and whether it
    // carries `Face Flow`.
    let mut mesh_nt: BTreeMap<String, u64> = BTreeMap::new();
    let mut mesh_has_face_flow: BTreeSet<String> = BTreeSet::new();
    for d in &image.datasets {
        if let Some((mesh, leaf)) = direct_mesh_series(&d.name) {
            if leaf == "Water Surface"
                && let Some(shape) = d.shape.as_deref()
                && shape.len() == 2
            {
                mesh_nt.insert(mesh.to_owned(), shape[0]);
            }
            if leaf == "Face Flow" {
                mesh_has_face_flow.insert(mesh.to_owned());
            }
        }
    }
    for mesh in mesh_nt.keys() {
        if !mesh_has_face_flow.contains(mesh) {
            stats.face_velocity_fallback_meshes.push(mesh.clone());
        }
    }

    let mut retained = Vec::with_capacity(image.datasets.len());
    for mut d in std::mem::take(&mut image.datasets) {
        if let Some((mesh, leaf)) = direct_mesh_series(&d.name) {
            let nt = mesh_nt.get(mesh).copied();
            let is_time_series = d
                .shape
                .as_deref()
                .is_some_and(|s| s.len() == 2 && nt.is_some_and(|n| s[0] == n))
                && is_numeric_type(&d);
            if is_time_series {
                let has_ff = mesh_has_face_flow.contains(mesh);
                if !policy.keeps_series(leaf, has_ff) {
                    stats.dropped_series.push(d.name);
                    continue;
                }
                if let Some(shape) = d.shape.as_deref() {
                    // Only transform/re-tile in-memory datasets; raw_chunks are verbatim passthrough.
                    if d.raw_chunks.is_none() {
                        if d.dtype == crate::build::F32 {
                            let beds = bed_elevations.and_then(|m| m.get(mesh)).map(Vec::as_slice);
                            match leaf {
                                "Water Surface" => {
                                    let (dry, q, err) = process_wse_bytes(
                                        &mut d.data,
                                        shape[0] as usize,
                                        shape[1] as usize,
                                        beds,
                                        policy.quantize_ft,
                                    );
                                    stats.canonicalized_dry_values += dry;
                                    stats.quantized_values += q;
                                    stats.quantize_max_abs_err =
                                        stats.quantize_max_abs_err.max(err);
                                }
                                "Depth" => {
                                    let (dry, q, err) =
                                        process_depth_bytes(&mut d.data, policy.quantize_ft);
                                    stats.canonicalized_dry_values += dry;
                                    stats.quantized_values += q;
                                    stats.quantize_max_abs_err =
                                        stats.quantize_max_abs_err.max(err);
                                }
                                _ => {
                                    if let Some(tol) = policy.quantize_ft {
                                        let (q, err) = quantize_f32_bytes(&mut d.data, tol);
                                        stats.quantized_values += q;
                                        stats.quantize_max_abs_err =
                                            stats.quantize_max_abs_err.max(err);
                                    }
                                }
                            }
                        }
                        d.storage = policy.series_storage(shape);
                        stats.rechunked_datasets += 1;
                    }
                }
                stats.kept_series.push(d.name.clone());
            }
        } else if let Some((mesh, leaf)) = direct_mesh_summary(&d.name)
            && d.raw_chunks.is_none()
            && is_numeric_type(&d)
            && let Some(shape) = d.shape.as_deref()
        {
            if d.dtype == crate::build::F32 && shape.len() == 2 {
                let cols = shape[1] as usize;
                let row0_bytes = (cols * 4).min(d.data.len());
                let beds = bed_elevations.and_then(|m| m.get(mesh)).map(Vec::as_slice);
                match leaf {
                    "Maximum Water Surface" | "Minimum Water Surface" => {
                        // Row 0 is WSE (ft); Row 1 is Time (days) — never quantize Time!
                        let (dry, q, err) = process_wse_bytes(
                            &mut d.data[..row0_bytes],
                            1,
                            cols,
                            beds,
                            policy.quantize_ft,
                        );
                        stats.canonicalized_dry_values += dry;
                        stats.quantized_values += q;
                        stats.quantize_max_abs_err = stats.quantize_max_abs_err.max(err);
                    }
                    "Maximum Depth" => {
                        let (dry, q, err) =
                            process_depth_bytes(&mut d.data[..row0_bytes], policy.quantize_ft);
                        stats.canonicalized_dry_values += dry;
                        stats.quantized_values += q;
                        stats.quantize_max_abs_err = stats.quantize_max_abs_err.max(err);
                    }
                    _ => {
                        if let Some(tol) = policy.quantize_ft {
                            let (q, err) = quantize_f32_bytes(&mut d.data[..row0_bytes], tol);
                            stats.quantized_values += q;
                            stats.quantize_max_abs_err = stats.quantize_max_abs_err.max(err);
                        }
                    }
                }
            }
            if policy.tile_summaries {
                d.storage = policy.summary_storage(shape);
                stats.rechunked_summaries += 1;
            }
        } else if policy.tile_summaries
            && is_mesh_summary_dataset(&d.name)
            && d.raw_chunks.is_none()
            && is_numeric_type(&d)
            && let Some(shape) = d.shape.as_deref()
        {
            d.storage = policy.summary_storage(shape);
            stats.rechunked_summaries += 1;
        }
        retained.push(d);
    }
    image.datasets = retained;
    if let Some(tol) = policy.quantize_ft
        && let Some((_, attrs)) = image
            .group_attrs
            .iter_mut()
            .find(|(p, _)| p == "Results/Unsteady")
    {
        attrs.retain(|a| a.name != "Fast Unsteady Quantize Tol");
        attrs.push(crate::build::attr_f32("Fast Unsteady Quantize Tol", tol));
    }
    stats
}

/// Apply fast shuffle+deflate spatial tiling to a standalone `envelope-only` HDF5 image.
pub fn optimize_envelope_storage(image: &mut File, deflate_level: u32) {
    let policy = FimSlimPolicy {
        deflate_level,
        tile_summaries: true,
        ..Default::default()
    };
    for d in &mut image.datasets {
        if d.raw_chunks.is_none()
            && is_numeric_type(d)
            && let Some(shape) = d.shape.as_deref()
        {
            d.storage = policy.summary_storage(shape);
        }
    }
}

/// Whether a group path in an input plan HDF should be traversed when extracting minimal mapping
/// geometry (drops `Event Conditions`, `Geometry/GeomPreprocess`, `Geometry/Land Cover*`,
/// `Geometry/Infiltration*`, and run-product groups).
pub fn keep_minimal_group(path: &str) -> bool {
    if path.is_empty() {
        return true;
    }
    if path == "Plan Data" || path.starts_with("Plan Data/") {
        return true;
    }
    if path == "Geometry"
        || path == "Geometry/2D Flow Areas"
        || path == "Geometry/Boundary Condition Lines"
        || path == "Geometry/Reference Lines"
        || path == "Geometry/Reference Points"
    {
        return true;
    }
    // Keep direct mesh groups `Geometry/2D Flow Areas/<mesh>` (not deep subtrees if any).
    if let Some(rest) = path.strip_prefix("Geometry/2D Flow Areas/") {
        return !rest.is_empty() && !rest.contains('/');
    }
    false
}

/// Whether a dataset path in an input plan HDF belongs to the minimal mapping & metadata set.
pub fn keep_minimal_dataset(path: &str) -> bool {
    if path.starts_with("Plan Data/") {
        return true;
    }
    if path == "Geometry/2D Flow Areas/Attributes" {
        return true;
    }
    if path.starts_with("Geometry/Boundary Condition Lines/")
        || path.starts_with("Geometry/Reference Lines/")
        || path.starts_with("Geometry/Reference Points/")
    {
        return true;
    }
    if let Some(rest) = path.strip_prefix("Geometry/2D Flow Areas/")
        && let Some((mesh, leaf)) = rest.split_once('/')
        && !mesh.is_empty()
        && !leaf.contains('/')
    {
        return MINIMAL_MESH_GEOMETRY_DATASETS.contains(&leaf);
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build::f32_dataset;

    #[test]
    fn fim_slim_keeps_exact_series_and_tiles_them() {
        let mut f = File::default();
        let root = format!("{FIM_SLIM_SERIES_ROOT}/Mesh A");
        for (name, cols) in [
            ("Water Surface", 20_000usize),
            ("Face Flow", 30_000),
            ("Face Velocity", 30_000),
            ("Cell Cumulative Precipitation Depth", 20_000),
            ("Cell Cumulative Excess Depth", 20_000),
            ("Cell Cumulative Infiltration Depth", 20_000),
            ("Face Water Surface", 30_000),
            ("Face Shear Stress", 30_000),
        ] {
            f.datasets.push(f32_dataset(
                &format!("{root}/{name}"),
                &[20, cols as u64],
                &vec![1.0; 20 * cols],
                Vec::new(),
            ));
        }
        // Subgroup dataset must never be dropped.
        f.datasets.push(f32_dataset(
            &format!("{root}/Boundary Conditions/BC_1"),
            &[20, 2],
            &[0.0; 40],
            Vec::new(),
        ));

        let stats = apply_fim_slim(&mut f, &FimSlimPolicy::default());
        let names: BTreeSet<&str> = f.datasets.iter().map(|d| d.name.as_str()).collect();
        assert!(names.contains(format!("{root}/Water Surface").as_str()));
        assert!(names.contains(format!("{root}/Face Flow").as_str()));
        assert!(names.contains(format!("{root}/Cell Cumulative Precipitation Depth").as_str()));
        assert!(names.contains(format!("{root}/Cell Cumulative Excess Depth").as_str()));
        assert!(names.contains(format!("{root}/Boundary Conditions/BC_1").as_str()));
        assert!(!names.contains(format!("{root}/Face Velocity").as_str()));
        assert!(!names.contains(format!("{root}/Cell Cumulative Infiltration Depth").as_str()));
        assert!(!names.contains(format!("{root}/Face Water Surface").as_str()));
        assert!(!names.contains(format!("{root}/Face Shear Stress").as_str()));
        assert!(stats.face_velocity_fallback_meshes.is_empty());

        let ws = f
            .datasets
            .iter()
            .find(|d| d.name.ends_with("/Water Surface"))
            .unwrap();
        assert_eq!(ws.storage.chunks.as_deref(), Some(&[16u64, 16_384][..]));
        assert!(ws.storage.shuffle);
        assert_eq!(ws.storage.deflate, Some(4));
    }

    #[test]
    fn fim_slim_falls_back_to_face_velocity_when_face_flow_absent() {
        let mut f = File::default();
        let root = format!("{FIM_SLIM_SERIES_ROOT}/Mesh B");
        for (name, cols) in [
            ("Water Surface", 100usize),
            ("Face Velocity", 200),
            ("Cell Cumulative Infiltration Depth", 100),
        ] {
            f.datasets.push(f32_dataset(
                &format!("{root}/{name}"),
                &[8, cols as u64],
                &vec![2.0; 8 * cols],
                Vec::new(),
            ));
        }
        let stats = apply_fim_slim(&mut f, &FimSlimPolicy::default());
        assert_eq!(stats.face_velocity_fallback_meshes, vec!["Mesh B"]);
        assert!(
            f.datasets
                .iter()
                .any(|d| d.name.ends_with("/Face Velocity"))
        );
        assert!(
            !f.datasets
                .iter()
                .any(|d| d.name.ends_with("/Cell Cumulative Infiltration Depth"))
        );
    }

    #[test]
    fn canonical_dry_and_quantize_enforce_exact_error_bound() {
        let beds = vec![100.0f32, 200.5, 50.25, 0.0];
        let mut wse = [
            // Row 0: dry with jitter below bed, wet, dry exact, negative zero
            99.99999f32,
            205.12346,
            50.25,
            -0.0,
            // Row 1: wet barely above bed, large WSE, dry below bed, wet
            100.00002,
            1234.5679,
            50.24999,
            12.345678,
        ];
        let mut bytes: Vec<u8> = wse.iter().flat_map(|v| v.to_le_bytes()).collect();
        // Lossless canonical dry only
        let (dry, q, err) = process_wse_bytes(&mut bytes, 2, 4, Some(&beds), None);
        assert_eq!(q, 0);
        assert_eq!(err, 0.0);
        assert_eq!(dry, 3); // 99.99999, -0.0, 50.24999
        let got: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        assert_eq!(got[0].to_bits(), 100.0f32.to_bits());
        assert_eq!(got[3].to_bits(), 0.0f32.to_bits());
        assert_eq!(got[6].to_bits(), 50.25f32.to_bits());
        // Wet values are untouched bit-for-bit!
        assert_eq!(got[1].to_bits(), wse[1].to_bits());
        assert_eq!(got[4].to_bits(), wse[4].to_bits());

        // Quantized with tol = 1e-4 ft across wide dynamic range
        for tol in [1e-5f32, 1e-4, 1e-3, 1e-2] {
            let mut max_observed = 0.0f32;
            for k in -5000..=5000 {
                let x = (k as f32) * 0.137_913 + 0.000_071 * (k as f32).sin();
                let qv = quantize_f32(x, tol);
                let e = (qv - x).abs();
                assert!(e <= tol, "tol={tol} x={x} q={qv} err={e}");
                max_observed = max_observed.max(e);
            }
            assert!(max_observed <= tol);
        }

        // Quantized WSE never drops a wet cell below bed_min and keeps dry cells exact.
        wse[0] = 99.9999;
        let mut qbytes: Vec<u8> = wse.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (_, qn, qerr) = process_wse_bytes(&mut qbytes, 2, 4, Some(&beds), Some(1e-4));
        assert!(qn > 0);
        assert!(qerr <= 1e-4);
        let qgot: Vec<f32> = qbytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        assert_eq!(qgot[0].to_bits(), 100.0f32.to_bits());
        assert!(qgot[4] >= beds[0]);
    }
}
