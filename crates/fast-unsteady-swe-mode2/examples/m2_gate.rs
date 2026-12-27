//! Stage 1 gate of Mode 2: the analytic verification problems on the CPU engine.
//!
//! usage: m2_gate <out.json> [quick]
//!
//! Writes one record per run and prints a line for each. Nothing here is a regulatory result.

use fast_unsteady_swe_mode2::problems::{
    OnCpu, Outcome, ponds_run, sheet_run, square_run, stoker_run,
};
use fast_unsteady_swe_mode2::{Mode2Error, PhysicsMode};
use serde_json::{Value, json};

fn show(label: &str, run: Result<Outcome, Mode2Error>, runs: &mut Vec<Value>) {
    let mut rec = match run {
        Ok(o) => o.report,
        Err(e) => json!({ "failed": e.to_string(), "exit_code": e.exit_code() }),
    };
    rec["label"] = json!(label);
    let pick = |k: &str| {
        rec.get(k)
            .filter(|v| !v.is_null())
            .map(|v| format!(" {k}={v}"))
            .unwrap_or_default()
    };
    println!(
        "{label}:{}{}{}{}{}{}{}{}{}{}{}",
        pick("failed"),
        pick("bore_error_pct"),
        pick("grader_error"),
        pick("mass_closure"),
        pick("inside_bound"),
        pick("tips"),
        pick("bitwise_at_rest"),
        pick("max_relative_asymmetry"),
        pick("implicit_cells_max"),
        pick("kron_core_max"),
        pick("min_volume"),
    );
    runs.push(rec);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "m2_gate.json".into());
    let quick = args.get(2).is_some_and(|a| a == "quick");
    let sx = PhysicsMode::SweSx;
    let hll = PhysicsMode::SweHllTsg;
    let mut runs = Vec::new();
    let sizes: &[(usize, usize)] = if quick {
        &[(200, 4)]
    } else {
        &[(200, 4), (400, 8), (800, 16)]
    };
    for &(n, sub) in sizes {
        show(
            &format!("stoker swe-sx N={n}"),
            stoker_run(&OnCpu, sx, n, sub, &[], 1, |_| {}),
            &mut runs,
        );
        show(
            &format!("stoker swe-hll-tsg N={n}"),
            stoker_run(&OnCpu, hll, n, sub, &[], 1, |_| {}),
            &mut runs,
        );
    }
    let (n, sub) = *sizes.last().unwrap();
    show(
        &format!("stoker swe-sx N={n}, advection off (ablation)"),
        stoker_run(&OnCpu, sx, n, sub, &[], 1, |c| c.advect = false),
        &mut runs,
    );
    show(
        &format!("stoker swe-sx N={n}, half step"),
        stoker_run(&OnCpu, sx, n, sub * 2, &[], 1, |_| {}),
        &mut runs,
    );
    // Stiff cells in the bore's path: three base cells split in eight.
    for &(n, sub) in sizes {
        let refine = [n / 2 + n / 10, n / 2 + n / 5, n / 2 + 3 * n / 10];
        show(
            &format!("stoker swe-sx N={n}, 3 cells split in 8 (micro-islands)"),
            stoker_run(&OnCpu, sx, n, sub, &refine, 8, |_| {}),
            &mut runs,
        );
        show(
            &format!("stoker swe-sx N={n}, 3 cells split in 8, forced explicit (ablation)"),
            stoker_run(&OnCpu, sx, n, sub, &refine, 8, |c| c.semi = false),
            &mut runs,
        );
    }
    let cells: &[f64] = if quick {
        &[20.0, 5.0]
    } else {
        &[20.0, 10.0, 5.0, 2.0, 1.0]
    };
    for &dx in cells {
        show(
            &format!("sheet swe-hll-tsg dx={dx}"),
            sheet_run(&OnCpu, hll, dx, |_| {}),
            &mut runs,
        );
    }
    for &dx in cells {
        show(
            &format!("sheet swe-hll-tsg dx={dx}, tilt off (ablation)"),
            sheet_run(&OnCpu, hll, dx, |c| c.tilt = false),
            &mut runs,
        );
    }
    for mode in [sx, hll] {
        let name = mode.cli_name();
        show(
            &format!("ponds {name}"),
            ponds_run(&OnCpu, mode, 2000, 10.0, 1.0, 0.0),
            &mut runs,
        );
        show(
            &format!("ponds {name}, awkward numbers"),
            ponds_run(&OnCpu, mode, 2000, 7.3, 0.731, 0.123_456_7),
            &mut runs,
        );
        show(
            &format!("square {name}"),
            square_run(&OnCpu, mode, 40, 200, |_| {}),
            &mut runs,
        );
    }
    let doc = json!({ "stage": "1 analytic gate", "engine": "cpu", "runs": runs });
    std::fs::write(&out, serde_json::to_string_pretty(&doc).unwrap())
        .expect("write the gate record");
    println!("wrote {out}");
}
