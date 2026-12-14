//! Unit-test oracle: the systems native HEC-RAS 7.0.2 passed to PARDISO in our own
//! JunctionHydraulics p04 run (`UNET Pardiso=-1`), exported by
//! `harness/export_capture_fixture.py`. Needs (else skipped):
//! - `FAST_UNSTEADY_CAPTURES`: folder holding `jh_p04_fdpar_calls.json`;
//! - `FAST_UNSTEADY_JH_BUNDLE`, `FAST_UNSTEADY_JH_ORACLE`: the captured pre-solve bundle and the
//!   native results HDF (initial stages).
//!
//! Gates: every matrix entry and right-hand side bitwise; the f32 skyline solution of native's
//! matrix within single-precision round-off of native's PARDISO solution.

use fast_unsteady_bundle::Bundle;
use fast_unsteady_fd1d::assemble::{Assembler, Iterate};
use fast_unsteady_fd1d::model::Model;
use serde_json::Value;
use std::path::PathBuf;

fn env(k: &str) -> Option<PathBuf> {
    std::env::var_os(k)
        .map(PathBuf::from)
        .filter(|p| p.exists())
}

fn f32s(v: &Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|b| f32::from_bits(b.as_u64().unwrap() as u32))
        .collect()
}

fn ulps(a: f32, b: f32) -> u32 {
    let key = |x: f32| {
        let i = x.to_bits() as i32;
        if i < 0 { i32::MIN - i } else { i }
    };
    (i64::from(key(a)) - i64::from(key(b))).unsigned_abs() as u32
}

#[test]
fn jh_p04_assembly_and_solve_against_native_captures() {
    let (Some(dir), Some(bp), Some(op)) = (
        env("FAST_UNSTEADY_CAPTURES"),
        env("FAST_UNSTEADY_JH_BUNDLE"),
        env("FAST_UNSTEADY_JH_ORACLE"),
    ) else {
        eprintln!("skipped: capture fixture or bundle not available");
        return;
    };
    let fx: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("jh_p04_fdpar_calls.json")).unwrap(),
    )
    .unwrap();
    let bundle = Bundle::open(&bp, None).unwrap();
    let m = Model::from_bundle(&bundle, Some(&op)).unwrap();
    let n = m.net.nrow;
    assert_eq!(fx["n"].as_u64().unwrap() as usize, n);
    let verbose = std::env::var_os("FAST_UNSTEADY_ORACLE_VERBOSE").is_some();
    let mut asm = Assembler::new(m.net.nodes);
    for call in fx["calls"].as_array().unwrap() {
        let (zold, qold) = (f32s(&call["zold"]), f32s(&call["qold"]));
        let (dzc, dqc) = (f32s(&call["dzc"]), f32s(&call["dqc"]));
        let a_nat = f32s(&call["a_dense"]);
        let b_nat = f32s(&call["b"]);
        let x_nat = f32s(&call["x_pardiso"]);
        let mut sys = m.system.clone();
        let it = Iterate {
            zold: &zold,
            qold: &qold,
            dzc: &dzc,
            dqc: &dqc,
            theta: 1.0,
            dt: 300.0,
            t_bc: 0.0,
        };
        asm.assemble(&m, &it, &mut sys);
        let mut total = 0;
        for r in 1..=n {
            for c in 1..=n {
                let nat = a_nat[(r - 1) * n + c - 1];
                let mine = sys.get(r, c);
                if nat == 0.0 && mine == 0.0 {
                    continue;
                }
                total += 1;
                let u = ulps(nat, mine);
                if u != 0 && verbose {
                    eprintln!(
                        "  call {} A({r},{c}) native {nat:e} ours {mine:e} ({u} ulp)",
                        call["call"]
                    );
                }
                assert_eq!(
                    u, 0,
                    "call {} A({r},{c}): native {nat:e}, ours {mine:e}",
                    call["call"]
                );
            }
            let (nb, mb) = (b_nat[r - 1], sys.rhs[r - 1]);
            if nb.to_bits() != mb.to_bits() && verbose {
                eprintln!("  call {} b({r}) native {nb:e} ours {mb:e}", call["call"]);
            }
            assert_eq!(
                nb.to_bits(),
                mb.to_bits(),
                "call {} b({r}): {nb:e} vs {mb:e}",
                call["call"]
            );
        }
        eprintln!("call {}: {total} matrix entries bitwise", call["call"]);

        // Skyline solve of native's own system against native's PARDISO solution.
        let mut s2 = m.system.clone();
        for r in 1..=n {
            for c in 1..=n {
                let v = a_nat[(r - 1) * n + c - 1];
                if v != 0.0 {
                    s2.set(r, c, v);
                }
            }
        }
        s2.rhs.copy_from_slice(&b_nat);
        let mut x = vec![0.0f32; n];
        s2.solve(&mut x);
        let scale = x_nat.iter().fold(0.0f32, |a, v| a.max(v.abs())).max(1.0);
        for k in 0..n {
            assert!(
                (x[k] - x_nat[k]).abs() <= 2e-5 * scale,
                "call {} x[{k}]: skyline {} vs PARDISO {}",
                call["call"],
                x[k],
                x_nat[k]
            );
        }
    }
}
