//! Flow-hydrograph boundary rules R1-R4 (tiny, zero and negative flow) against native runs.
//!
//! Two private regression fixtures, each a pre-solve bundle and the native HEC-RAS 7.0.2 result:
//! * `FAST_UNSTEADY_BCFLOW_CHIPPEWA_BUNDLE` / `_NATIVE`: Chippewa_2D p02 with a derived
//!   "Upstream" hydrograph (zero, tiny positive, negative, then rising) on a wet line.
//! * `FAST_UNSTEADY_BCFLOW_LARGE_A_BUNDLE` / `_NATIVE` / `_AREA` / `_LINE`: a 292k-cell
//!   watershed, 0-6 h, a dry 82-face inflow line (named by `_LINE` in the area named by `_AREA`)
//!   with tiny, negative and volume-limited flows (1-minute DSS hydrograph output).
//!
//! Each run must reproduce native bitwise, except the rows listed as known output differences
//! (the open items of the R1-R4 tracing note). The area volume accounting must match native
//! bitwise too: native books a withdrawal nowhere (ND-2, docs/native-defects.md), and the
//! `bc_withdrawal_volume` correction books it as outflow. `FAST_UNSTEADY_BCFLOW_BACKEND` selects `mkl`
//! (with `mkl-link`) or `faer` (the default).

#![cfg(feature = "faer")]

use fast_unsteady_2d::{corrections::Corrections, dw, model::Model};
use fast_unsteady_bundle::{
    Bundle,
    hdf::{H5, Value},
};
use fast_unsteady_results::twod::{BoundarySamples, DssIntervals};
use std::ops::RangeInclusive;
use std::path::Path;

const OUTPUT: &str = "Results/Unsteady/Output/Output Blocks";

struct Fixture {
    label: &'static str,
    variable: &'static str,
    area: &'static str,
    line: &'static str,
    /// DSS hydrograph rows per base output row. Exempt rows use the DSS numbering.
    rows_per_base: usize,
    /// Rows whose per-face flows may differ only in the sign of zero.
    zero_sign_rows: Option<RangeInclusive<usize>>,
    /// Inclusive row spans whose line and per-face stages may differ.
    stage_rows: &'static [(usize, usize)],
}

#[test]
fn chippewa_wet_line_follows_native() {
    run(&CHIPPEWA, Corrections::default());
}

#[test]
fn large_a_dry_line_follows_native() {
    run(&LARGE_A, Corrections::default());
}

/// ND-2 correction: the volume the dry large-mesh line withdraws is booked as outflow, so the
/// area's cumulative outflow is that volume and the reported error vanishes.
#[test]
fn large_a_withdrawal_correction_books_outflow() {
    let fix = Corrections {
        bc_withdrawal_volume: true,
        ..Corrections::default()
    };
    run(&LARGE_A, fix);
}

const CHIPPEWA: Fixture = Fixture {
    label: "Chippewa",
    variable: "FAST_UNSTEADY_BCFLOW_CHIPPEWA",
    area: "Perimeter 1",
    line: "Upstream",
    rows_per_base: 15,
    zero_sign_rows: None,
    // Zero flow on the wet line before it first carries flow: native reports a stage near
    // the adjacent cell water surface (open item).
    stage_rows: &[(1, 52)],
};

/// The area and line names come from `_AREA` and `_LINE`.
const LARGE_A: Fixture = Fixture {
    label: "Large mesh A",
    variable: "FAST_UNSTEADY_BCFLOW_LARGE_A",
    area: "",
    line: "",
    rows_per_base: 60,
    // A line that has never carried flow reports +0 natively (open item).
    zero_sign_rows: Some(1..=150),
    // Row 0: starting per-face stage (unchanged from 0.1.1-exp). Rows 184-190: the native
    // line-stage threshold on that path is unresolved (open item).
    stage_rows: &[(0, 0), (184, 190)],
};

fn run(fixture: &Fixture, corrections: Corrections) {
    let (Some(bundle), Some(native)) = (
        std::env::var_os(format!("{}_BUNDLE", fixture.variable)),
        std::env::var_os(format!("{}_NATIVE", fixture.variable)),
    ) else {
        eprintln!(
            "skipping {}: set {}_BUNDLE and _NATIVE",
            fixture.label, fixture.variable
        );
        return;
    };
    let name = |suffix: &str, default: &str| {
        std::env::var(format!("{}_{suffix}", fixture.variable)).unwrap_or_else(|_| default.into())
    };
    let (area_name, line_name) = (name("AREA", fixture.area), name("LINE", fixture.line));
    if area_name.is_empty() || line_name.is_empty() {
        eprintln!(
            "skipping {}: set {}_AREA and _LINE",
            fixture.label, fixture.variable
        );
        return;
    }
    let bundle = Bundle::open(Path::new(&bundle), None).unwrap();
    let native = H5::open(Path::new(&native)).unwrap();
    let mut model = Model::read(&bundle).unwrap();
    model.corrections = corrections;
    let dss = DssIntervals::read(&bundle, model.base_step_seconds).unwrap();
    let solver = match std::env::var("FAST_UNSTEADY_BCFLOW_BACKEND").as_deref() {
        #[cfg(feature = "mkl-link")]
        Ok("mkl") => dw::mkl_solver,
        Ok("faer") | Err(std::env::VarError::NotPresent) => dw::faer_solver,
        other => panic!("unsupported backend {other:?}"),
    };
    let output = model
        .run_fixed_step_outputs_with_threads(solver, dss.hydrograph_seconds, 1)
        .unwrap();
    let index = model
        .geometry
        .areas
        .iter()
        .position(|a| a.name == area_name)
        .unwrap();
    let area = &output.areas[index];
    let line = area
        .boundaries
        .iter()
        .find(|b| b.name == line_name)
        .unwrap();
    let faces = line.face_ids.len();

    let read = |block: &str, name: &str| {
        let path =
            format!("{OUTPUT}/{block}/Unsteady Time Series/2D Flow Areas/{area_name}/{name}");
        native.f32_array(&path).unwrap().1
    };
    let mut failures = Vec::new();
    for (block, samples) in [
        ("Base Output", &line.base),
        ("DSS Hydrograph Output", &line.hydrograph),
    ] {
        let root = format!("Boundary Conditions/{line_name}");
        let check = Check {
            label: fixture.label,
            block,
            fixture,
            samples,
        };
        check.line(&read(block, &root), &mut failures);
        check.faces(
            "Flow per Face",
            &read(block, &format!("{root} - Flow per Face")),
            &samples.flows,
            faces,
            &mut failures,
        );
        check.faces(
            "Stage per Face",
            &read(block, &format!("{root} - Stage per Face")),
            &samples.stages,
            faces,
            &mut failures,
        );
    }
    let water = read("Base Output", "Water Surface");
    let bitwise = area
        .water_surface
        .iter()
        .zip(&water)
        .filter(|(a, b)| a.to_bits() == b.to_bits())
        .count();
    eprintln!(
        "{} Base Water Surface: {bitwise}/{} bitwise",
        fixture.label,
        area.water_surface.len()
    );
    if bitwise != area.water_surface.len() {
        failures.push(format!("{} Water Surface differs", fixture.label));
    }
    let accounting = native
        .attrs(&format!(
            "Results/Unsteady/Summary/Volume Accounting/Volume Accounting 2D/{area_name}"
        ))
        .unwrap();
    let attr = |name: &str| match accounting.get(name) {
        Some(Value::Float(v)) => *v as f32,
        other => panic!("{name}: {other:?}"),
    };
    let volume = &area.volume_accounting;
    if corrections.bc_withdrawal_volume {
        // The booked outflow is the volume native leaves in its error.
        eprintln!(
            "{} corrected: Cum Outflow {} Error {} (native Error {})",
            fixture.label,
            volume.flux_out,
            volume.error,
            attr("Error")
        );
        if !(volume.flux_out > 0.0 && volume.error.abs() < 1e-3 * volume.flux_out) {
            failures.push(format!(
                "{} corrected accounting: Cum Outflow {} Error {}",
                fixture.label, volume.flux_out, volume.error
            ));
        }
    } else {
        for (name, actual) in [
            ("Cum Inflow", volume.flux_in),
            ("Cum Outflow", volume.flux_out),
            ("Error", volume.error),
            ("Error Percent", volume.error_percent),
        ] {
            if actual.to_bits() != attr(name).to_bits() {
                failures.push(format!(
                    "{} volume accounting {name}: {actual} versus {}",
                    fixture.label,
                    attr(name)
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

struct Check<'a> {
    label: &'a str,
    block: &'a str,
    fixture: &'a Fixture,
    samples: &'a BoundarySamples,
}

impl Check<'_> {
    /// The DSS hydrograph row of `row` in this block.
    fn dss_row(&self, row: usize) -> usize {
        if self.block == "Base Output" {
            row * self.fixture.rows_per_base
        } else {
            row
        }
    }

    fn stage_exempt(&self, row: usize) -> bool {
        let row = self.dss_row(row);
        self.fixture
            .stage_rows
            .iter()
            .any(|&(first, last)| (first..=last).contains(&row))
    }

    fn zero_sign_exempt(&self, row: usize) -> bool {
        let row = self.dss_row(row);
        self.fixture
            .zero_sign_rows
            .as_ref()
            .is_some_and(|r| r.contains(&row))
    }

    fn line(&self, native: &[f32], failures: &mut Vec<String>) {
        let rows = self.samples.total.len();
        let mut flow_bitwise = 0;
        let mut stage_bitwise = 0;
        for (row, (actual, expected)) in self.samples.total.iter().zip(native.chunks(2)).enumerate()
        {
            if actual[1].to_bits() == expected[1].to_bits() {
                flow_bitwise += 1;
            } else {
                failures.push(format!(
                    "{} {} line flow row {row}: {} versus {}",
                    self.label, self.block, actual[1], expected[1]
                ));
            }
            if actual[0].to_bits() == expected[0].to_bits() {
                stage_bitwise += 1;
            } else if !self.stage_exempt(row) {
                failures.push(format!(
                    "{} {} line stage row {row}: {} versus {}",
                    self.label, self.block, actual[0], expected[0]
                ));
            }
        }
        eprintln!(
            "{} {} line: flow {flow_bitwise}/{rows}, stage {stage_bitwise}/{rows} bitwise",
            self.label, self.block
        );
    }

    fn faces(
        &self,
        name: &str,
        native: &[f32],
        actual: &[f32],
        faces: usize,
        failures: &mut Vec<String>,
    ) {
        let mut bitwise = 0;
        for (i, (a, b)) in actual.iter().zip(native).enumerate() {
            let row = i / faces;
            if a.to_bits() == b.to_bits() {
                bitwise += 1;
                continue;
            }
            let exempt = if name == "Flow per Face" {
                self.zero_sign_exempt(row) && a == b
            } else {
                self.stage_exempt(row)
            };
            if !exempt {
                failures.push(format!(
                    "{} {} {name} row {row} face {}: {a} versus {b}",
                    self.label,
                    self.block,
                    i % faces
                ));
            }
        }
        eprintln!(
            "{} {} {name}: {bitwise}/{} bitwise",
            self.label,
            self.block,
            actual.len()
        );
    }
}
