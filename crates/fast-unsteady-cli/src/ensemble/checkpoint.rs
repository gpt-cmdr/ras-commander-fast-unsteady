//! Checkpoints of a pack-only ensemble.
//!
//! The storms of an envelope-only ensemble leave nothing on disk but the campaign pack, which is
//! written once the last of them has ended. Until then [`Checkpoints`] keeps a pack of the storms
//! completed so far beside it, so that a run that is killed loses only the storms in progress.
//! Every write replaces the file at once (a temporary sibling is renamed over it); the file is a
//! complete campaign pack at any time, and it is removed when the final pack is published.

use super::allocate_stage_path;
use fast_unsteady_bundle::{Bundle, OpenOptions, RUN_PRODUCT_GROUPS};
use fast_unsteady_h5::campaign::{CampaignPack, PackGeometry};
use fast_unsteady_h5::flush::flush_staged_file;
use fast_unsteady_h5::{Error, Result};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

/// What a pack holds beside its storms: the plan's root attributes, the mapping geometry (or the
/// link to a shared one) and the cell beds, which make the dry cells canonical.
pub fn describe(
    pack: &mut CampaignPack,
    plan: &Path,
    x: Option<&str>,
    options: OpenOptions,
    shared: Option<&str>,
) -> Result<()> {
    let b = Bundle::open_shared_with_options(plan, x, options)
        .map_err(|e| Error::new(e.to_string()))?;
    pack.root_attrs = fast_unsteady_h5::image::read_open_root_attributes(&b.h5.file)?;
    pack.geometry = if let Some(shared) = shared {
        PackGeometry::ExternalLink(shared.to_owned())
    } else {
        let image = b.shared_geometry("h5.minimal_geometry", || {
            fast_unsteady_h5::image::read_open_minimal_geometry(&b.h5.file, RUN_PRODUCT_GROUPS)
        })?;
        PackGeometry::Embedded(image.as_ref().clone())
    };
    // Attach bed elevations for lossless dry canonicalization.
    let (meshes, _) = b.h5.members("Geometry/2D Flow Areas").map_err(Error::new)?;
    for m in meshes {
        let p = format!("Geometry/2D Flow Areas/{m}/Cells Minimum Elevation");
        if let Ok((_, v)) = b.h5.f32_array(&p) {
            pack.bed_elevations.insert(m, v);
        }
    }
    b.h5.verify_source().map_err(Error::new)
}

#[derive(Default)]
struct State {
    /// The pack has its geometry.
    described: bool,
    /// Storms in the last checkpoint written.
    storms: usize,
    written: usize,
    seconds: f64,
    error: Option<String>,
}

/// The checkpoint file of one ensemble.
pub struct Checkpoints {
    path: PathBuf,
    /// Storms between two checkpoints.
    every: usize,
    stage_dir: Option<PathBuf>,
    /// The bundle's second input, as the storms give it.
    x: Option<String>,
    options: OpenOptions,
    shared_geometry: Option<String>,
    state: Mutex<State>,
}

/// The checkpoint beside the campaign pack at `pack`.
pub fn path_beside(pack: &Path) -> PathBuf {
    let mut name = pack.file_name().unwrap_or_default().to_owned();
    name.push(".checkpoint");
    pack.with_file_name(name)
}

impl Checkpoints {
    pub fn new(
        pack: &Path,
        every: usize,
        stage_dir: Option<PathBuf>,
        x: Option<String>,
        options: OpenOptions,
        shared_geometry: Option<String>,
    ) -> Self {
        Self {
            path: path_beside(pack),
            every,
            stage_dir,
            x,
            options,
            shared_geometry,
            state: Mutex::default(),
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Write a checkpoint when `every` storms have joined `pack` since the last one. Storms that
    /// end while one is being written wait for it, and one more then covers them all. A failure
    /// is reported and does not fail the storm: the final pack may still be written.
    pub fn storm_joined(&self, pack: &Mutex<CampaignPack>, plan: &Path) {
        let mut state = self.state();
        let started = Instant::now();
        let result = self.write_if_due(&mut state, pack, plan);
        state.seconds += started.elapsed().as_secs_f64();
        if let Err(e) = result {
            eprintln!(
                "fast-unsteady: campaign checkpoint {}: {e}",
                self.path.display()
            );
            state.error = Some(e.to_string());
        }
    }

    fn write_if_due(
        &self,
        state: &mut State,
        pack: &Mutex<CampaignPack>,
        plan: &Path,
    ) -> Result<()> {
        // The rows are copied under the lock and encoded outside it.
        let (built, storms) = {
            let mut pack = pack.lock().unwrap_or_else(|e| e.into_inner());
            if pack.storm_count() < state.storms + self.every {
                return Ok(());
            }
            if !state.described {
                let (x, shared) = (self.x.as_deref(), self.shared_geometry.as_deref());
                describe(&mut pack, plan, x, self.options, shared)?;
                state.described = true;
            }
            (pack.build_file()?, pack.storm_count())
        };
        if let Some(dir) = &self.stage_dir {
            let staged = allocate_stage_path(dir, &self.path)?;
            let flushed = fast_unsteady_h5::write_new(&built.file, &staged)
                .and_then(|()| flush_staged_file(&staged, &self.path, true).map(drop));
            if flushed.is_err() {
                // The next checkpoint holds these storms too.
                let _ = std::fs::remove_file(&staged);
            }
            flushed?;
        } else {
            fast_unsteady_h5::write_replace(&built.file, &self.path)?;
        }
        state.storms = storms;
        state.written += 1;
        state.error = None;
        Ok(())
    }

    /// Remove the checkpoint: the final pack is published.
    pub fn superseded(&self) {
        let mut state = self.state();
        if state.written > 0
            && let Err(e) = std::fs::remove_file(&self.path)
        {
            state.error = Some(format!("the checkpoint was not removed: {e}"));
        }
    }

    pub fn report(&self) -> serde_json::Value {
        let state = self.state();
        json!({
            "path": self.path,
            "every_storms": self.every,
            "written": state.written,
            "write_seconds": state.seconds,
            "kept": state.written > 0 && self.path.exists(),
            "error": state.error,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fast_unsteady_h5::campaign::{AreaPeakRow, StormMeta};
    use fast_unsteady_h5::image::read_image;

    fn storm(index: i32) -> (StormMeta, Vec<AreaPeakRow>) {
        let meta = StormMeta {
            storm_index: index,
            plan: "plan.hdf".into(),
            rain_scale: 1.0,
            exit_code: 0,
            wall_seconds: 1.0,
            corrections: vec![],
            unqualified_features: vec![],
        };
        let row = AreaPeakRow {
            area: "Area".into(),
            max_wse: vec![index as f32; 3],
            max_days: vec![0.5; 3],
            max_depth: vec![1.0; 3],
            max_speed: None,
        };
        (meta, vec![row])
    }

    /// The storm indices of the pack at `path`.
    fn storms_of(path: &Path) -> Vec<i32> {
        let image = read_image(path).unwrap();
        let index = (image.datasets.iter())
            .find(|d| d.name.ends_with("Storm Index"))
            .unwrap();
        (index.data.as_chunks::<4>().0.iter())
            .map(|&b| i32::from_le_bytes(b))
            .collect()
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("fu-checkpoint-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_checkpoint_holds_every_completed_storm_and_goes_with_the_final_pack() {
        for staged in [false, true] {
            let dir = scratch(if staged { "staged" } else { "direct" });
            let stage_dir = staged.then(|| dir.join("stage"));
            let checkpoints = Checkpoints::new(
                &dir.join("peaks.h5"),
                2,
                stage_dir,
                None,
                OpenOptions::default(),
                None,
            );
            checkpoints.state().described = true; // no plan to read here
            let pack = Mutex::new(CampaignPack::new("test"));
            for (index, held) in [(3, None), (0, Some(vec![0, 3])), (2, Some(vec![0, 3]))] {
                let (meta, areas) = storm(index);
                pack.lock().unwrap().push_storm(meta, areas).unwrap();
                checkpoints.storm_joined(&pack, Path::new("plan.hdf"));
                match held {
                    None => assert!(!checkpoints.path.exists()),
                    Some(held) => assert_eq!(storms_of(&checkpoints.path), held),
                }
            }
            let (meta, areas) = storm(1);
            pack.lock().unwrap().push_storm(meta, areas).unwrap();
            checkpoints.storm_joined(&pack, Path::new("plan.hdf"));
            assert_eq!(storms_of(&checkpoints.path), [0, 1, 2, 3]);
            let report = checkpoints.report();
            assert_eq!(
                (&report["written"], &report["kept"]),
                (&json!(2), &json!(true))
            );
            checkpoints.superseded();
            assert_eq!(checkpoints.report()["kept"], json!(false));
            assert!(!checkpoints.path.exists());
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn a_failed_checkpoint_is_reported_and_keeps_the_storms() {
        let dir = scratch("failed");
        let checkpoints = Checkpoints::new(
            &dir.join("none/peaks.h5"),
            1,
            None,
            None,
            OpenOptions::default(),
            None,
        );
        checkpoints.state().described = true;
        let pack = Mutex::new(CampaignPack::new("test"));
        let (meta, areas) = storm(0);
        pack.lock().unwrap().push_storm(meta, areas).unwrap();
        checkpoints.storm_joined(&pack, Path::new("plan.hdf"));
        let report = checkpoints.report();
        assert_eq!(report["written"], json!(0));
        assert!(report["error"].is_string());
        assert_eq!(pack.lock().unwrap().storm_count(), 1);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
