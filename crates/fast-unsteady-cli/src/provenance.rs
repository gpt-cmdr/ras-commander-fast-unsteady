//! What a run did that a reader of its results must know, built once and used for every record of
//! the run: the solve receipt, the result HDF and the summary of an ensemble or graph.

use crate::request::RunRequest;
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
    /// The factor on the 2D rain; 1 when none was asked for.
    pub rain_scale: f64,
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
        Self {
            physics: request.physics.name(),
            linear_solver,
            execution_target,
            granted: request.grants.clone(),
            unqualified_features_used: used,
            assumption_switches: switches.iter().map(|s| (*s).to_owned()).collect(),
            rain_scale: request.rain_scale.unwrap_or(1.0),
        }
    }

    /// Marks the results. What is as in HEC-RAS 7.0.2 leaves no mark, so a run with nothing to
    /// tell writes the bytes it always wrote.
    pub fn mark(&self, tree: &mut ResultsTree) {
        tree.record_run_marks(&RunMarks {
            unqualified_features: &self.unqualified_features_used,
            assumption_switches: &self.assumption_switches,
            rain_scale: (self.rain_scale != 1.0).then_some(self.rain_scale),
            physics: (self.physics != crate::PhysicsMode::default().name()).then_some(self.physics),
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
        );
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
}
