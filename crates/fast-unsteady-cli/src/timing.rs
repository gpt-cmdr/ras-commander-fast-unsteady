//! The wall time of one solve by phase, and its solver's work, for the receipt.

use fast_unsteady_2d::phases::Seconds;
use fast_unsteady_linalg::spd_reuse::WorkStats;
use serde_json::{Value, json};

/// The seconds spent outside the 2D engine, none of them inside another of these.
pub struct Outside {
    /// From the start of the process (of the storm, in an ensemble) to the opening of the bundle.
    pub startup_s: f64,
    pub bundle_open_s: f64,
    /// Capability checks, without the model they read.
    pub admission_s: f64,
    /// The whole engine run, for an engine that marks no phases (the 1D routes).
    pub engine_s: f64,
    /// The hand-off to the ensemble's writer thread.
    pub writer_handoff_s: f64,
    pub read_image_s: f64,
    pub encode_write_s: f64,
}

/// Uniform 5-field benchmark timing summary for the `solve` JSON report.
///
/// Any phase that could not be measured is `None` (serialized as JSON `null`, never `0.0`).
/// `total_s` is measured independently end-to-end rather than summed from the sub-phases.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenchmarkTimings {
    pub read_s: Option<f64>,
    pub setup_s: Option<f64>,
    pub solve_s: Option<f64>,
    pub write_s: Option<f64>,
    pub total_s: f64,
}

/// The additive `timings` object of every `solve` JSON report.
pub fn benchmark_report(t: &BenchmarkTimings) -> Value {
    let finite_nonneg = |v: Option<f64>| v.filter(|x| x.is_finite()).map(|x| x.max(0.0));
    json!({
        "read_s": finite_nonneg(t.read_s),
        "setup_s": finite_nonneg(t.setup_s),
        "solve_s": finite_nonneg(t.solve_s),
        "write_s": finite_nonneg(t.write_s),
        "total_s": if t.total_s.is_finite() { t.total_s.max(0.0) } else { 0.0 },
    })
}

/// The `timing` object. Its parts do not overlap, and `other_s` is what they leave of `total_s`.
/// An engine that does not mark its time loop has `loop_s` null and its time in
/// `engine_unsplit_s`.
pub fn report(phases: &Seconds, total_s: f64, outside: &Outside) -> Value {
    let looped = phases.time_loop > 0.0;
    let of_loop = |seconds: f64| looped.then_some(seconds);
    let engine = if looped || phases.session > 0.0 {
        phases.session
    } else {
        outside.engine_s
    };
    let parts = [
        outside.startup_s,
        outside.bundle_open_s,
        outside.admission_s,
        phases.geometry_read,
        phases.model_build,
        engine,
        phases.time_loop,
        phases.teardown,
        phases.result_tree,
        outside.writer_handoff_s,
        outside.read_image_s,
        outside.encode_write_s,
    ];
    json!({
        "startup_s": outside.startup_s,
        "bundle_open_s": outside.bundle_open_s,
        "admission_s": outside.admission_s,
        "geometry_read_s": phases.geometry_read,
        "model_build_s": phases.model_build,
        "session_s": of_loop(phases.session),
        "loop_s": of_loop(phases.time_loop),
        "teardown_s": of_loop(phases.teardown),
        "engine_unsplit_s": (!looped).then_some(engine),
        "result_tree_s": phases.result_tree,
        "writer_handoff_s": outside.writer_handoff_s,
        "read_image_s": outside.read_image_s,
        "encode_write_s": outside.encode_write_s,
        "other_s": total_s - parts.iter().sum::<f64>(),
        "steps": looped.then_some(phases.steps),
    })
}

/// What the direct solver of a CPU run did.
pub fn work(work: &WorkStats, skipped_factorizations: u64) -> Value {
    json!({
        "analyses": work.analyses,
        "factorizations": work.factorizations,
        "skipped_factorizations": skipped_factorizations,
        "solves": work.solves,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const OUTSIDE: Outside = Outside {
        startup_s: 0.25,
        bundle_open_s: 0.5,
        admission_s: 0.25,
        engine_s: 6.0,
        writer_handoff_s: 0.0,
        read_image_s: 0.5,
        encode_write_s: 1.0,
    };

    #[test]
    fn the_parts_and_the_rest_add_up_to_the_total() {
        let phases = Seconds {
            geometry_read: 1.0,
            model_build: 0.5,
            session: 0.25,
            time_loop: 8.0,
            teardown: 0.25,
            result_tree: 0.5,
            steps: 360,
            loop_timed: true,
        };
        let timing = report(&phases, 14.0, &OUTSIDE);
        assert_eq!(timing["other_s"], json!(1.0));
        assert_eq!(timing["steps"], json!(360));
        let sum: f64 = (timing.as_object().unwrap().iter())
            .filter(|(name, _)| name.ends_with("_s"))
            .filter_map(|(_, seconds)| seconds.as_f64())
            .sum();
        assert_eq!(sum, 14.0);
    }

    #[test]
    fn benchmark_timings_preserves_null_for_unmeasured_phases_and_keeps_total_independent() {
        let measured = benchmark_report(&BenchmarkTimings {
            read_s: Some(0.1),
            setup_s: Some(0.2),
            solve_s: Some(1.5),
            write_s: Some(0.3),
            total_s: 2.5,
        });
        assert_eq!(measured["read_s"], json!(0.1));
        assert_eq!(measured["setup_s"], json!(0.2));
        assert_eq!(measured["solve_s"], json!(1.5));
        assert_eq!(measured["write_s"], json!(0.3));
        assert_eq!(measured["total_s"], json!(2.5));

        let unmeasured = benchmark_report(&BenchmarkTimings {
            read_s: Some(0.1),
            setup_s: None,
            solve_s: None,
            write_s: Some(0.2),
            total_s: 0.35,
        });
        assert_eq!(unmeasured["read_s"], json!(0.1));
        assert!(unmeasured["setup_s"].is_null());
        assert!(unmeasured["solve_s"].is_null());
        assert_eq!(unmeasured["write_s"], json!(0.2));
        assert_eq!(unmeasured["total_s"], json!(0.35));
    }

    #[test]
    fn an_engine_without_loop_marks_reports_one_time() {
        let phases = Seconds {
            session: 4.0,
            ..Seconds::default()
        };
        let timing = report(&phases, 7.0, &OUTSIDE);
        assert_eq!(timing["engine_unsplit_s"], json!(4.0));
        for name in ["session_s", "loop_s", "teardown_s", "steps"] {
            assert!(timing[name].is_null(), "{name}");
        }
        assert_eq!(timing["other_s"], json!(0.5));
        // A 1D route marks nothing at all.
        let timing = report(&Seconds::default(), 9.0, &OUTSIDE);
        assert_eq!(timing["engine_unsplit_s"], json!(6.0));
        assert_eq!(timing["other_s"], json!(0.5));
    }
}
