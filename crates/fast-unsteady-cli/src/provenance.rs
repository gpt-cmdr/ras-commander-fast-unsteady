//! What a run did that a reader of its results must know, built once and used for every record of
//! the run: the solve receipt, the result HDF and the summary of an ensemble or graph.

use crate::request::RunRequest;
use fast_unsteady_bundle::SiblingExecutionSidecar;
use fast_unsteady_results::{ResultsTree, RunMarks};
use serde::Serialize;
use serde_json::{Value, json};
use std::cell::RefCell;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct RunProvenance {
    /// `hecras-702`, or the research mode that ran.
    pub physics: &'static str,
    /// What solved the linear systems. `None` for a run without any (a placeholder).
    pub linear_solver: Option<String>,
    /// Where the run stepped: `host` or `cuda-resident`.
    pub execution_target: &'static str,
    /// The opt-in keys given, used or not.
    pub granted: Vec<String>,
    /// Everything in the run that no HEC-RAS result qualifies, the assumption switches included,
    /// in the order it was recorded and each once.
    pub unqualified_features_used: Vec<String>,
    /// The assumption switches among them.
    pub assumption_switches: Vec<String>,
    /// The corrections of native defects that the run applied (docs/native-defects.md).
    pub corrections: Vec<String>,
    /// The factor on the 2D rain; 1 when none was asked for.
    pub rain_scale: f64,
    /// The requested constants in native plan units, keyed by the original line names.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub member: Option<crate::ensemble::Member>,
    /// The user-facing solver that ran (`placeholder` without one), for the HDF record.
    pub solver: String,
    /// The accuracy tier (`L1`, `L2` or `unqualified`); `unqualified` until the solve path
    /// sets it from the evidence table.
    pub accuracy_tier: String,
    /// Sibling `.x##` execution sidecar provenance when `--x-from-sibling-plan` reused another
    /// plan's execution sidecar on the same geometry.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sibling_execution_sidecar: Option<SiblingExecutionSidecar>,
}

impl RunProvenance {
    pub fn new(
        request: &RunRequest,
        (linear_solver, execution_target): (Option<String>, &'static str),
        features: &[&'static str],
        switches: &[&'static str],
    ) -> Self {
        let mut used: Vec<String> = Vec::new();
        for key in features.iter().chain(switches) {
            if !used.iter().any(|seen| seen == key) {
                used.push((*key).to_owned());
            }
        }
        let solver = match &linear_solver {
            Some(name) if execution_target == "cuda-resident" && name == "gpu-amg" => {
                "gpu-amg-vram".to_owned()
            }
            Some(name) => name.clone(),
            None => "placeholder".to_owned(),
        };
        Self {
            solver,
            physics: request.physics.name(),
            linear_solver,
            execution_target,
            granted: request.grants.clone(),
            unqualified_features_used: used,
            assumption_switches: switches.iter().map(|s| (*s).to_owned()).collect(),
            corrections: Vec::new(),
            rain_scale: request.rain_scale.unwrap_or(1.0),
            member: None,
            accuracy_tier: crate::accuracy_tier::UNQUALIFIED.to_owned(),
            sibling_execution_sidecar: None,
        }
    }

    /// Records sibling `.x##` execution sidecar provenance when `--x-from-sibling-plan` reused
    /// another plan's sidecar on the same geometry.
    pub fn with_sibling_execution_sidecar(
        mut self,
        sibling: Option<SiblingExecutionSidecar>,
    ) -> Self {
        self.sibling_execution_sidecar = sibling;
        self
    }

    /// Sets the user-facing solver and accuracy tier the solve path resolved (the same
    /// values its engine report carries), for the permanent HDF record.
    pub fn with_solver_and_tier(mut self, solver: &str, accuracy_tier: &str) -> Self {
        self.solver = solver.to_owned();
        self.accuracy_tier = accuracy_tier.to_owned();
        self
    }

    /// Compact, deterministic, key-sorted JSON for `Fast Unsteady Provenance`: keys in
    /// sorted order, no times, durations or generated ids.
    pub fn provenance_json(&self) -> String {
        let mut map = serde_json::Map::new();
        map.insert("accuracy_tier".into(), json!(self.accuracy_tier));
        map.insert(
            "assumption_switches".into(),
            json!(self.assumption_switches),
        );
        map.insert("corrections".into(), json!(self.corrections));
        map.insert("execution_target".into(), json!(self.execution_target));
        map.insert("linear_solver".into(), json!(self.solver));
        if let Some(member) = &self.member {
            map.insert("member".into(), json!(member));
        }
        map.insert("physics".into(), json!(self.physics));
        map.insert("producer".into(), json!(fast_unsteady_results::PRODUCER));
        map.insert("rain_scale".into(), json!(self.rain_scale));
        if let Some(sibling) = &self.sibling_execution_sidecar {
            map.insert(
                "sibling_execution_sidecar".into(),
                json!({
                    "plan_geometry_number": sibling.plan_geometry_number,
                    "plan_short_id": sibling.plan_short_id,
                    "sidecar_geometry_number": sibling.sidecar_geometry_number,
                    "sidecar_short_id": sibling.sidecar_short_id,
                }),
            );
        }
        map.insert(
            "unqualified_features_used".into(),
            json!(self.unqualified_features_used),
        );
        serde_json::to_string(&Value::Object(map)).expect("provenance JSON serializes")
    }

    pub fn with_corrections(mut self, applied: &[&str]) -> Self {
        self.corrections = applied.iter().map(|s| (*s).to_owned()).collect();
        self
    }

    /// Marks the results: permanent solver/tier/provenance attributes and the compute-messages banner on every run, plus the summary marks. What is as in HEC-RAS 7.0.2 leaves no summary mark, so a plain run with nothing to
    /// tell writes the bytes it always wrote.
    pub fn mark(&self, tree: &mut ResultsTree) {
        let provenance_json = self.provenance_json();
        tree.record_run_marks(&RunMarks {
            unqualified_features: &self.unqualified_features_used,
            assumption_switches: &self.assumption_switches,
            rain_scale: (self.rain_scale != 1.0).then_some(self.rain_scale),
            physics: (self.physics != crate::PhysicsMode::default().name()).then_some(self.physics),
            solver: &self.solver,
            execution_target: self.execution_target,
            accuracy_tier: &self.accuracy_tier,
            provenance_json: &provenance_json,
            corrections: &self.corrections,
            physics_name: self.physics,
        });
    }

    /// Writes the record into a solve receipt: whole under `provenance`, and the two lists also
    /// under their earlier keys, which are there only when they have entries.
    pub fn record(&self, receipt: &mut Value) {
        receipt["provenance"] = json!(self);
        for (key, list) in [
            ("unqualified_features_used", &self.unqualified_features_used),
            ("assumption_switches", &self.assumption_switches),
        ] {
            if !list.is_empty() {
                receipt[key] = json!(list);
            }
        }
    }
}

thread_local! {
    /// The provenance of the solve this thread runs, for the batch it belongs to.
    static IN_BATCH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static OF_THIS_THREAD: RefCell<Option<RunProvenance>> = const { RefCell::new(None) };
}

pub(crate) fn in_batch() -> bool {
    IN_BATCH.get()
}

/// Leaves the provenance of the solve on this thread for [`collect`].
pub(crate) fn publish(provenance: &RunProvenance) {
    OF_THIS_THREAD.set(Some(provenance.clone()));
}

/// Runs one solve of a batch on this thread, and returns the provenance it published. A solve
/// that was refused or failed before it had results has none.
pub(crate) fn collect<T>(solve: impl FnOnce() -> T) -> (T, Option<RunProvenance>) {
    OF_THIS_THREAD.set(None);
    let prior = IN_BATCH.replace(true);
    let ended = solve();
    IN_BATCH.set(prior);
    (ended, OF_THIS_THREAD.take())
}

/// Adds to a batch's entry of one solve the fields the solve's own receipt has. `asked` is the
/// rain scale the batch gave it, which stands for a solve without provenance.
pub(crate) fn record_in_batch(
    entry: &mut Value,
    provenance: Option<&RunProvenance>,
    asked: Option<f64>,
) {
    entry["provenance"] = json!(provenance);
    entry["rain_scale"] = json!(provenance.map_or(asked.unwrap_or(1.0), |p| p.rain_scale));
    entry["unqualified_features_used"] = json!(provenance.map(|p| &p.unqualified_features_used));
    entry["assumption_switches"] = json!(provenance.map(|p| &p.assumption_switches));
    entry["corrections"] = json!(provenance.map(|p| &p.corrections));
}

/// The number of an exit code a solve returns. `ExitCode` does not give it out.
pub(crate) fn exit_number(code: std::process::ExitCode) -> Option<u8> {
    [0, 1, 2, 3, 4, 101]
        .into_iter()
        .find(|&n| std::process::ExitCode::from(n) == code)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fast_unsteady_2d::route::PhysicsMode;
    use fast_unsteady_h5::{File, Values};

    fn request(rain_scale: Option<f64>) -> RunRequest {
        RunRequest {
            physics: PhysicsMode::HecRas702,
            grants: vec!["event.wind".into()],
            rain_scale,
        }
    }

    fn text(values: &Values) -> String {
        let Values::Bytes(bytes) = values else {
            panic!("a text attribute")
        };
        String::from_utf8(bytes.clone()).unwrap()
    }

    fn attrs(provenance: &RunProvenance) -> Vec<(String, String)> {
        let mut tree = ResultsTree::default();
        provenance.mark(&mut tree);
        let mut image = File::default();
        tree.apply(&mut image);
        let path = format!("{}/Summary", fast_unsteady_results::UNSTEADY);
        let mut all: Vec<_> = image
            .group_attrs
            .iter()
            .filter(|(group, _)| **group == path)
            .flat_map(|(_, attrs)| attrs)
            .map(|a| (a.name.clone(), text(&a.values)))
            .collect();
        all.sort();
        all
    }

    #[test]
    fn a_plain_run_leaves_no_mark_in_its_results() {
        let plain = RunProvenance::new(&request(None), (Some("mkl".into()), "host"), &[], &[]);
        assert_eq!(attrs(&plain), []);
        let mut receipt = json!({});
        plain.record(&mut receipt);
        assert!(receipt.get("unqualified_features_used").is_none());
        assert!(receipt.get("assumption_switches").is_none());
        assert_eq!(receipt["provenance"]["rain_scale"], 1.0);
        assert_eq!(receipt["provenance"]["physics"], "hecras-702");
        // Given and unused is not used.
        assert_eq!(receipt["provenance"]["granted"], json!(["event.wind"]));
        assert_eq!(
            receipt["provenance"]["unqualified_features_used"],
            json!([])
        );
    }

    /// The receipt, the results and a batch entry of one run say the same.
    #[test]
    fn every_record_of_a_run_agrees() {
        let run = RunProvenance::new(
            &request(Some(1.25)),
            (Some("gpu-amg".into()), "cuda-resident"),
            &["event.wind", "solver.gpu_dw_vram", "event.wind"],
            &["A_SWITCH", "event.wind"],
        )
        .with_corrections(&["ND-0 a correction"]);
        let used = ["event.wind", "solver.gpu_dw_vram", "A_SWITCH"];
        assert_eq!(run.unqualified_features_used, used);
        let mut receipt = json!({});
        run.record(&mut receipt);
        let mut entry = json!({});
        record_in_batch(&mut entry, Some(&run), Some(9.0));
        for key in [
            "unqualified_features_used",
            "assumption_switches",
            "provenance",
        ] {
            assert_eq!(receipt[key], entry[key], "{key}");
        }
        assert_eq!(receipt["provenance"]["rain_scale"], entry["rain_scale"]);
        assert_eq!(entry["corrections"], json!(["ND-0 a correction"]));
        assert_eq!(
            attrs(&run),
            [
                (
                    fast_unsteady_results::ASSUMPTION_SWITCHES_ATTR.to_owned(),
                    "A_SWITCH; event.wind".to_owned()
                ),
                (
                    fast_unsteady_results::RAIN_SCALE_ATTR.to_owned(),
                    "1.25".to_owned()
                ),
                (
                    fast_unsteady_results::UNQUALIFIED_FEATURES_ATTR.to_owned(),
                    used.join("; ")
                ),
            ]
        );
    }

    fn marked(provenance: &RunProvenance) -> File {
        let mut tree = ResultsTree::default();
        tree.record_corrections(
            &provenance
                .corrections
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
        );
        provenance.mark(&mut tree);
        let mut image = File::default();
        tree.apply(&mut image);
        image
    }

    fn unsteady(image: &File) -> Vec<(String, String)> {
        let mut all: Vec<_> = image
            .group_attrs
            .iter()
            .filter(|(group, _)| group == fast_unsteady_results::UNSTEADY)
            .flat_map(|(_, attrs)| attrs)
            .map(|a| (a.name.clone(), text(&a.values)))
            .collect();
        all.sort();
        all
    }

    fn messages(image: &File) -> String {
        let ds = image
            .datasets
            .iter()
            .find(|d| d.name == fast_unsteady_results::COMPUTE_MESSAGES)
            .expect("compute messages");
        let end = ds
            .data
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(ds.data.len());
        String::from_utf8(ds.data[..end].to_vec()).unwrap()
    }

    /// Every run, plain or not, carries the four permanent attributes and the banner; the
    /// experimental line appears exactly for an unqualified or corrected run.
    #[test]
    fn permanent_attributes_and_banner_on_every_run() {
        let qualified = RunProvenance::new(&request(None), (Some("mkl".into()), "host"), &[], &[])
            .with_solver_and_tier("mkl", "L1");
        let image = marked(&qualified);
        let permanent: Vec<_> = unsteady(&image)
            .into_iter()
            .filter(|(name, _)| {
                [
                    fast_unsteady_results::SOLVER_ATTR,
                    fast_unsteady_results::EXECUTION_TARGET_ATTR,
                    fast_unsteady_results::ACCURACY_TIER_ATTR,
                    fast_unsteady_results::PROVENANCE_ATTR,
                ]
                .contains(&name.as_str())
            })
            .collect();
        assert_eq!(permanent.len(), 4, "{permanent:?}");
        let json_text = &permanent
            .iter()
            .find(|(n, _)| n == fast_unsteady_results::PROVENANCE_ATTR)
            .unwrap()
            .1;
        let parsed: Value = serde_json::from_str(json_text).unwrap();
        assert_eq!(parsed["producer"], json!(fast_unsteady_results::PRODUCER));
        assert_eq!(parsed["physics"], "hecras-702");
        assert_eq!(parsed["linear_solver"], "mkl");
        assert_eq!(parsed["execution_target"], "host");
        assert_eq!(parsed["accuracy_tier"], "L1");
        assert_eq!(parsed["unqualified_features_used"], json!([]));
        assert_eq!(parsed["corrections"], json!([]));
        assert_eq!(parsed["rain_scale"], 1.0);
        // Key-sorted and compact: keys appear in alphabetical order in the text.
        let keys: Vec<&str> = parsed
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        let mut sorted = keys.clone();
        sorted.sort_unstable();
        assert_eq!(keys, sorted);
        let version = fast_unsteady_results::PRODUCER
            .strip_prefix("ras-commander-fast-unsteady ")
            .unwrap();
        let text = messages(&image);
        assert_eq!(
            text.lines().next().unwrap(),
            format!(
                "[ras-commander-fast-unsteady {version} | solver=mkl | target=host | physics=hecras-702 | tier=L1]"
            )
        );
        assert!(!text.contains("EXPERIMENTAL"), "{text}");

        let experimental = RunProvenance::new(
            &request(Some(1.25)),
            (Some("gpu-amg".into()), "cuda-resident"),
            &["solver.gpu_dw_vram"],
            &[],
        )
        .with_corrections(&["ND-0 a correction"])
        .with_solver_and_tier("gpu-amg-vram", "unqualified");
        let image = marked(&experimental);
        let attrs = unsteady(&image);
        assert!(attrs.contains(&("Fast Unsteady Solver".into(), "gpu-amg-vram".into())));
        assert!(attrs.contains(&(
            "Fast Unsteady Execution Target".into(),
            "cuda-resident".into()
        )));
        assert!(attrs.contains(&("Fast Unsteady Accuracy Tier".into(), "unqualified".into())));
        assert!(attrs.contains(&(
            "Fast Unsteady Corrections".into(),
            "ND-0 a correction".into()
        )));
        let text = messages(&image);
        let mut lines = text.lines();
        assert_eq!(
            lines.next().unwrap(),
            format!(
                "[ras-commander-fast-unsteady {version} | solver=gpu-amg-vram | target=cuda-resident | physics=hecras-702 | tier=unqualified (EXPERIMENTAL)]"
            )
        );
        assert_eq!(
            lines.next().unwrap(),
            "*** EXPERIMENTAL / UNQUALIFIED RUN *** (unqualified=[solver.gpu_dw_vram], corrections=[ND-0 a correction])"
        );
        // The RTF twin the GUI reads and the zero-time process table ride along.
        let names: Vec<&str> = image.datasets.iter().map(|d| d.name.as_str()).collect();
        assert!(names.contains(&fast_unsteady_results::COMPUTE_MESSAGES_RTF));
        assert!(names.contains(&fast_unsteady_results::COMPUTE_PROCESSES));
        let rtf = image
            .datasets
            .iter()
            .find(|d| d.name == fast_unsteady_results::COMPUTE_MESSAGES_RTF)
            .unwrap();
        let rtf_text = String::from_utf8(rtf.data.clone()).unwrap();
        assert!(rtf_text.starts_with("{\\rtf1"), "{rtf_text}");
        assert!(rtf_text.contains("solver=gpu-amg-vram"), "{rtf_text}");
        assert!(
            rtf_text.contains("EXPERIMENTAL / UNQUALIFIED RUN"),
            "{rtf_text}"
        );
        assert!(rtf_text.ends_with('}'), "{rtf_text}");
        let processes = image
            .datasets
            .iter()
            .find(|d| d.name == fast_unsteady_results::COMPUTE_PROCESSES)
            .unwrap();
        // Native row width: 34+64+21+4+7+213+12+4.
        assert_eq!(processes.data.len(), 359);
        assert!(processes.data.starts_with(b"ras-commander-fast-unsteady"));
        // Marking again writes the same bytes (no second banner, no duplicate attributes).
        let again = marked(&experimental);
        assert_eq!(messages(&again), text);
        assert_eq!(unsteady(&again), attrs);
    }

    /// A run without a linear solver is recorded as a placeholder, never left blank.
    #[test]
    fn a_placeholder_run_names_itself() {
        let run = RunProvenance::new(&request(None), (None, "host"), &[], &[]);
        assert_eq!(run.solver, "placeholder");
        assert_eq!(run.accuracy_tier, "unqualified");
        let image = marked(&run);
        assert!(unsteady(&image).contains(&("Fast Unsteady Solver".into(), "placeholder".into())));
        assert!(messages(&image).contains("solver=placeholder"));
    }

    #[test]
    fn a_batch_takes_the_provenance_of_each_solve_and_no_other() {
        let run = RunProvenance::new(&request(Some(2.0)), (None, "host"), &[], &[]);
        let (code, seen) = collect(|| {
            publish(&run);
            7
        });
        assert_eq!((code, seen.as_ref()), (7, Some(&run)));
        // The next solve on this thread is refused: it does not inherit the last one's.
        let (_, seen) = collect(|| ());
        assert_eq!(seen, None);
        let mut entry = json!({});
        record_in_batch(&mut entry, None, Some(3.0));
        assert!(entry["provenance"].is_null() && entry["unqualified_features_used"].is_null());
        assert_eq!(entry["rain_scale"], 3.0);
    }

    #[test]
    fn exit_codes_have_their_numbers() {
        for n in [0, 1, 2, 3, 4, 101] {
            assert_eq!(exit_number(std::process::ExitCode::from(n)), Some(n));
        }
        assert_eq!(exit_number(std::process::ExitCode::from(77)), None);
    }

    #[test]
    fn sibling_execution_sidecar_is_recorded_in_provenance_json_and_omitted_by_default() {
        let plain = RunProvenance::new(&request(None), (Some("mkl".into()), "host"), &[], &[]);
        let plain_json: Value = serde_json::from_str(&plain.provenance_json()).unwrap();
        assert!(plain_json.get("sibling_execution_sidecar").is_none());

        let sibling = SiblingExecutionSidecar {
            plan_short_id: "TARGET_100YR".into(),
            sidecar_short_id: "SIBLING_500YR".into(),
            plan_geometry_number: "04".into(),
            sidecar_geometry_number: "04".into(),
        };
        let with_sibling = RunProvenance::new(
            &request(None),
            (Some("mkl".into()), "host"),
            &[fast_unsteady_bundle::capability::SIBLING_EXECUTION_SIDECAR_KEY],
            &[],
        )
        .with_sibling_execution_sidecar(Some(sibling));
        let parsed: Value = serde_json::from_str(&with_sibling.provenance_json()).unwrap();
        assert_eq!(
            parsed["sibling_execution_sidecar"]["plan_short_id"],
            "TARGET_100YR"
        );
        assert_eq!(
            parsed["sibling_execution_sidecar"]["sidecar_short_id"],
            "SIBLING_500YR"
        );
        // Keys remain sorted alphabetically.
        let keys: Vec<&str> = parsed
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        let mut sorted = keys.clone();
        sorted.sort_unstable();
        assert_eq!(keys, sorted);
    }
}
