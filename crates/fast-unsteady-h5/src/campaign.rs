//! Compact multi-storm campaign pack (`fast-unsteady-campaign-pack/v1`).
//!
//! Stores `N` storms' peak 2D envelopes (`Maximum Water Surface`, `Maximum Water Surface Time`,
//! `Maximum Depth`, and optional `Maximum Incident Face Speed` / `Maximum Face Velocity`) as
//! contiguous 2D `[N_storms, N_cells]` float32 matrices in a single HDF5 file with a single
//! shared geometry (either embedded minimal mapping geometry or an HDF5 External Link).
//!
//! Designed to be called directly from both Mode 1 `solve-ensemble` and Mode 2 GPU LTS sweeps:
//! 100 storms write ONE compact, parallel-compressed HDF5 file in milliseconds per storm instead
//! of 100 separate multi-GB plan HDF copies.

use crate::build::{
    F32, attr_f32, attr_i32, attr_str, attr_str_array, f64_dataset, i32_dataset, string_dataset,
};
use crate::slim::{DEFAULT_SPACE_CHUNK_SIZE, DEFAULT_TIME_CHUNK_STEPS, quantize_f32};
use crate::writer::{Dataset, File, Storage};
use crate::{Error, Result, write_new};
use std::path::Path;

/// Root schema attribute written to every campaign pack.
pub const CAMPAIGN_PACK_SCHEMA: &str = "fast-unsteady-campaign-pack/v1";

/// Root HDF5 group holding campaign metadata and `[N_storms, N_cells]` matrices.
pub const CAMPAIGN_ROOT: &str = "Campaign";

/// Metadata for a single storm row in the campaign pack.
#[derive(Debug, Clone)]
pub struct StormMeta {
    pub storm_index: i32,
    pub plan: String,
    pub rain_scale: f64,
    pub exit_code: i32,
    pub wall_seconds: f64,
}

/// Per-area peak vectors produced by one storm.
#[derive(Debug, Clone)]
pub struct AreaPeakRow {
    pub area: String,
    pub max_wse: Vec<f32>,
    pub max_days: Vec<f32>,
    pub max_depth: Vec<f32>,
    pub max_speed: Option<Vec<f32>>,
}

/// Geometry embedding mode for a campaign pack.
#[derive(Debug, Clone)]
pub enum PackGeometry {
    /// No geometry group in the pack (envelope matrices + metadata only).
    None,
    /// Embed a minimal mapping geometry [`File`] image once for all `N` storms.
    Embedded(File),
    /// Point `Geometry` to an external HDF5 file via an HDF5 External Link.
    ExternalLink(String),
}

/// Builder that accumulates storm rows in memory and emits one compact HDF5 file.
#[derive(Debug)]
pub struct CampaignPack {
    pub producer: String,
    pub deflate_level: u32,
    pub time_chunk_storms: u64,
    pub space_chunk_cells: u64,
    pub geometry: PackGeometry,
    /// Root attributes preserved from the input plan HDF (e.g. `Projection`, `Units System`,
    /// `File Type`, `File Version`), copied byte-for-byte before the pack's own metadata keys.
    pub root_attrs: Vec<crate::Attr>,
    /// Optional per-area cell minimum elevations (`bed_min`) for lossless canonical-dry packing.
    pub bed_elevations: std::collections::BTreeMap<String, Vec<f32>>,
    /// Strictly opt-in mantissa quantization tolerance in feet (`None` by default = lossless).
    pub quantize_ft: Option<f32>,
    storms: Vec<(StormMeta, Vec<AreaPeakRow>)>,
}

/// Result of [`CampaignPack::build_file`]: encoded HDF5 image plus area cell counts and geometry mode.
#[derive(Debug)]
pub struct BuiltCampaignPack {
    pub file: File,
    pub areas: Vec<(String, usize)>,
    pub geometry_mode: &'static str,
}

/// Write summary returned by [`CampaignPack::write_to`].
#[derive(Debug, Clone)]
pub struct CampaignPackStats {
    pub storms: usize,
    pub areas: Vec<(String, usize)>,
    pub output_bytes: u64,
    pub geometry_mode: &'static str,
}

impl CampaignPack {
    pub fn new(producer: impl Into<String>) -> Self {
        Self {
            producer: producer.into(),
            deflate_level: 1,
            time_chunk_storms: DEFAULT_TIME_CHUNK_STEPS,
            space_chunk_cells: DEFAULT_SPACE_CHUNK_SIZE,
            geometry: PackGeometry::None,
            root_attrs: Vec::new(),
            bed_elevations: std::collections::BTreeMap::new(),
            quantize_ft: None,
            storms: Vec::new(),
        }
    }

    pub fn with_deflate_level(mut self, level: u32) -> Self {
        self.deflate_level = level.min(9);
        self
    }

    pub fn with_geometry(mut self, geometry: PackGeometry) -> Self {
        self.geometry = geometry;
        self
    }

    pub fn with_root_attrs(mut self, root_attrs: Vec<crate::Attr>) -> Self {
        self.root_attrs = root_attrs;
        self
    }

    pub fn with_quantize_ft(mut self, tol: Option<f32>) -> Self {
        self.quantize_ft = tol;
        self
    }

    pub fn with_bed_elevations(mut self, area: impl Into<String>, bed_min: Vec<f32>) -> Self {
        self.bed_elevations.insert(area.into(), bed_min);
        self
    }

    /// Append one completed storm's peak envelopes. Storms may be pushed in any order;
    /// [`Self::build_file`] sorts them by `meta.storm_index` so matrix rows are deterministic.
    pub fn push_storm(&mut self, meta: StormMeta, areas: Vec<AreaPeakRow>) -> Result<()> {
        if let Some((_, first_areas)) = self.storms.first() {
            if areas.len() != first_areas.len() {
                return Err(Error::new(format!(
                    "campaign pack storm {} has {} areas, expected {}",
                    meta.storm_index,
                    areas.len(),
                    first_areas.len()
                )));
            }
            for (got, expected) in areas.iter().zip(first_areas) {
                if got.area != expected.area || got.max_wse.len() != expected.max_wse.len() {
                    return Err(Error::new(format!(
                        "campaign pack storm {} area {:?} ({} cells) does not match {:?} ({} cells)",
                        meta.storm_index,
                        got.area,
                        got.max_wse.len(),
                        expected.area,
                        expected.max_wse.len()
                    )));
                }
            }
        }
        for area in &areas {
            let n = area.max_wse.len();
            if area.max_days.len() != n || area.max_depth.len() != n {
                return Err(Error::new(format!(
                    "campaign pack area {:?}: mismatched peak vector lengths",
                    area.area
                )));
            }
            if let Some(speed) = &area.max_speed
                && speed.len() != n
            {
                return Err(Error::new(format!(
                    "campaign pack area {:?}: mismatched max_speed length",
                    area.area
                )));
            }
        }
        self.storms.push((meta, areas));
        Ok(())
    }

    /// Remove rows whose per-storm output subsequently failed to publish.
    /// The original storm indices remain the keys of the surviving rows.
    pub fn retain_storms(&mut self, mut keep: impl FnMut(&StormMeta) -> bool) {
        self.storms.retain(|(meta, _)| keep(meta));
    }

    /// Build the in-memory HDF5 [`File`] image for the pack.
    pub fn build_file(&self) -> Result<BuiltCampaignPack> {
        if self.storms.is_empty() {
            return Err(Error::new("campaign pack contains no storms"));
        }
        let mut order: Vec<usize> = (0..self.storms.len()).collect();
        order.sort_by_key(|&i| self.storms[i].0.storm_index);

        let (mut file, geom_mode) = match &self.geometry {
            PackGeometry::None => (File::default(), "none"),
            PackGeometry::Embedded(img) => (img.clone(), "minimal-embedded"),
            PackGeometry::ExternalLink(target) => {
                let mut f = File::default();
                f.external_links
                    .push(("Geometry".into(), target.clone(), "/Geometry".into()));
                (f, "external-link")
            }
        };

        let n_storms = order.len();
        let area_defs: Vec<(String, usize)> = self.storms[order[0]]
            .1
            .iter()
            .map(|a| (a.area.clone(), a.max_wse.len()))
            .collect();
        let area_names: Vec<&str> = area_defs.iter().map(|(n, _)| n.as_str()).collect();

        // Root attributes (preserve input plan metadata byte-for-byte, then set pack metadata
        // cleanly without duplicating keys).
        let set_attr = |attrs: &mut Vec<crate::Attr>, attr: crate::Attr| {
            attrs.retain(|a| a.name != attr.name);
            attrs.push(attr);
        };
        for attr in &self.root_attrs {
            set_attr(&mut file.attrs, attr.clone());
        }
        set_attr(&mut file.attrs, attr_str("Schema", CAMPAIGN_PACK_SCHEMA));
        set_attr(&mut file.attrs, attr_str("Producer", &self.producer));
        set_attr(&mut file.attrs, attr_i32("Storm Count", n_storms as i32));
        set_attr(&mut file.attrs, attr_str("Geometry Mode", geom_mode));
        if let Some(tol) = self.quantize_ft {
            set_attr(&mut file.attrs, attr_f32("Fast Unsteady Quantize Tol", tol));
        }
        if let PackGeometry::ExternalLink(target) = &self.geometry {
            set_attr(&mut file.attrs, attr_str("Shared Geometry Path", target));
        }

        let mut campaign_attrs = vec![
            attr_str("Schema", CAMPAIGN_PACK_SCHEMA),
            attr_i32("Storm Count", n_storms as i32),
        ];
        if !area_names.is_empty() {
            let max_len = area_names
                .iter()
                .map(|s| s.len())
                .max()
                .unwrap_or(1)
                .max(16) as u32;
            campaign_attrs.push(attr_str_array(
                "2D Flow Areas",
                max_len,
                &[area_names.len() as u64],
                &area_names,
            ));
        }
        file.group_attrs
            .push((CAMPAIGN_ROOT.to_owned(), campaign_attrs));

        // Per-storm metadata columns under `Campaign/Storms/`.
        let storm_indices: Vec<i32> = order
            .iter()
            .map(|&i| self.storms[i].0.storm_index)
            .collect();
        let rain_scales: Vec<f64> = order.iter().map(|&i| self.storms[i].0.rain_scale).collect();
        let exit_codes: Vec<i32> = order.iter().map(|&i| self.storms[i].0.exit_code).collect();
        let wall_s: Vec<f64> = order
            .iter()
            .map(|&i| self.storms[i].0.wall_seconds)
            .collect();
        let plans: Vec<String> = order
            .iter()
            .map(|&i| self.storms[i].0.plan.clone())
            .collect();
        let plan_width = plans
            .iter()
            .map(|s| s.len())
            .max()
            .unwrap_or(16)
            .clamp(16, 256) as u32;
        let storms_root = format!("{CAMPAIGN_ROOT}/Storms");
        file.datasets.push(i32_dataset(
            &format!("{storms_root}/Storm Index"),
            &[n_storms as u64],
            &storm_indices,
            Vec::new(),
        ));
        file.datasets.push(f64_dataset(
            &format!("{storms_root}/Rain Scale"),
            &[n_storms as u64],
            &rain_scales,
            Vec::new(),
        ));
        file.datasets.push(i32_dataset(
            &format!("{storms_root}/Exit Code"),
            &[n_storms as u64],
            &exit_codes,
            Vec::new(),
        ));
        file.datasets.push(f64_dataset(
            &format!("{storms_root}/Wall Seconds"),
            &[n_storms as u64],
            &wall_s,
            vec![attr_str("Units", "s")],
        ));
        file.datasets.push(string_dataset(
            &format!("{storms_root}/Plan"),
            plan_width,
            &plans,
            false,
        ));

        // 2D `[N_storms, N_cells]` float32 matrices per area.
        let make_matrix = |path: String,
                           rows: usize,
                           cols: usize,
                           data: Vec<u8>,
                           units: &str,
                           desc: &str|
         -> Dataset {
            let storage = if self.deflate_level == 0 {
                Storage::default()
            } else {
                Storage {
                    chunks: Some(vec![
                        (rows as u64).min(self.time_chunk_storms).max(1),
                        (cols as u64).min(self.space_chunk_cells).max(1),
                    ]),
                    deflate: Some(self.deflate_level),
                    shuffle: true,
                }
            };
            Dataset {
                name: path,
                dtype: F32,
                shape: Some(vec![rows as u64, cols as u64]),
                max_shape: None,
                data,
                raw_chunks: None,
                fill: vec![0; 4],
                fill_is_explicit: false,
                storage,
                attrs: vec![
                    attr_str("Units", units),
                    attr_str("Description", desc),
                    attr_str("Rows", "Storm"),
                    attr_str("Columns", "Cell"),
                ],
            }
        };

        for (ai, (area_name, n_cells)) in area_defs.iter().enumerate() {
            let area_root = format!("{CAMPAIGN_ROOT}/2D Flow Areas/{area_name}");
            let total_bytes = n_storms * n_cells * 4;
            let mut wse_bytes = Vec::with_capacity(total_bytes);
            let mut days_bytes = Vec::with_capacity(total_bytes);
            let mut depth_bytes = Vec::with_capacity(total_bytes);
            let has_speed = order
                .iter()
                .all(|&i| self.storms[i].1[ai].max_speed.is_some());
            let mut speed_bytes = if has_speed {
                Vec::with_capacity(total_bytes)
            } else {
                Vec::new()
            };

            let beds = self.bed_elevations.get(area_name).map(Vec::as_slice);
            for &si in &order {
                let row = &self.storms[si].1[ai];
                for (c, (&z_raw, &d_raw)) in row.max_wse.iter().zip(&row.max_depth).enumerate() {
                    let (mut z, mut d) = (z_raw, d_raw);
                    // Unconditionally canonicalize dry cells to exact bed_min and depth +0.0.
                    if let Some(bed) = beds.and_then(|b| b.get(c).copied())
                        && bed.is_finite()
                        && z.is_finite()
                        && z <= bed
                    {
                        z = bed;
                        d = 0.0;
                    } else if d.is_finite() && d <= 0.0 {
                        d = 0.0;
                    }
                    if let Some(tol) = self.quantize_ft {
                        if let Some(bed) = beds.and_then(|b| b.get(c).copied())
                            && bed.is_finite()
                        {
                            if z > bed {
                                z = quantize_f32(z, tol).max(bed);
                            }
                        } else {
                            z = quantize_f32(z, tol);
                        }
                        if d > 0.0 {
                            d = quantize_f32(d, tol).max(0.0);
                        }
                    }
                    wse_bytes.extend_from_slice(&z.to_le_bytes());
                    depth_bytes.extend_from_slice(&d.to_le_bytes());
                }
                // Maximum Water Surface Time is in days — never quantize with a feet tolerance.
                for &v in &row.max_days {
                    days_bytes.extend_from_slice(&v.to_le_bytes());
                }
                if let Some(speed) = &row.max_speed
                    && has_speed
                {
                    for &v in speed {
                        let v = match self.quantize_ft {
                            Some(tol) => quantize_f32(v, tol),
                            None => v,
                        };
                        speed_bytes.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }

            file.datasets.push(make_matrix(
                format!("{area_root}/Maximum Water Surface"),
                n_storms,
                *n_cells,
                wse_bytes,
                "ft",
                "Peak water surface elevation per storm and physical cell",
            ));
            file.datasets.push(make_matrix(
                format!("{area_root}/Maximum Water Surface Time"),
                n_storms,
                *n_cells,
                days_bytes,
                "days",
                "Time of peak water surface elevation in days from simulation start",
            ));
            file.datasets.push(make_matrix(
                format!("{area_root}/Maximum Depth"),
                n_storms,
                *n_cells,
                depth_bytes,
                "ft",
                "Peak water depth above cell minimum elevation per storm and physical cell",
            ));
            if has_speed {
                file.datasets.push(make_matrix(
                    format!("{area_root}/Maximum Incident Face Speed"),
                    n_storms,
                    *n_cells,
                    speed_bytes,
                    "ft/s",
                    "Peak absolute incident face velocity per storm and physical cell",
                ));
            }
        }
        Ok(BuiltCampaignPack {
            file,
            areas: area_defs,
            geometry_mode: geom_mode,
        })
    }

    /// Encode and atomically write the campaign pack to `path`.
    pub fn write_to(&self, path: &Path) -> Result<CampaignPackStats> {
        let built = self.build_file()?;
        write_new(&built.file, path)?;
        let output_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        Ok(CampaignPackStats {
            storms: self.storms.len(),
            areas: built.areas,
            output_bytes,
            geometry_mode: built.geometry_mode,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::read_image;

    #[test]
    fn campaign_pack_round_trips_sorted_storm_matrices() {
        let mut pack = CampaignPack::new("test-producer").with_deflate_level(1);
        for (idx, scale) in [(2i32, 2.0f64), (0, 0.5), (1, 1.0)] {
            pack.push_storm(
                StormMeta {
                    storm_index: idx,
                    plan: format!("storm-{idx}.hdf"),
                    rain_scale: scale,
                    exit_code: 0,
                    wall_seconds: 1.0 + idx as f64,
                },
                vec![AreaPeakRow {
                    area: "Mesh1".into(),
                    max_wse: vec![100.0 + idx as f32; 64],
                    max_days: vec![0.25 * idx as f32; 64],
                    max_depth: vec![1.5 * idx as f32; 64],
                    max_speed: Some(vec![3.0 + idx as f32; 64]),
                }],
            )
            .unwrap();
        }
        let out = std::env::temp_dir().join(format!("fu-pack-{}.h5", std::process::id()));
        let _ = std::fs::remove_file(&out);
        let stats = pack.write_to(&out).unwrap();
        assert_eq!(stats.storms, 3);
        assert!(stats.output_bytes > 0);
        let read = read_image(&out).unwrap();
        let wse = read
            .datasets
            .iter()
            .find(|d| d.name == "Campaign/2D Flow Areas/Mesh1/Maximum Water Surface")
            .unwrap();
        assert_eq!(wse.shape.as_deref(), Some(&[3u64, 64][..]));
        assert!(wse.storage.shuffle);
        assert_eq!(wse.storage.deflate, Some(1));
        let vals: Vec<f32> = wse
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        // Rows are sorted by storm_index: 0, 1, 2
        assert_eq!(vals[0], 100.0);
        assert_eq!(vals[64], 101.0);
        assert_eq!(vals[128], 102.0);
        std::fs::remove_file(&out).unwrap();
    }
}
