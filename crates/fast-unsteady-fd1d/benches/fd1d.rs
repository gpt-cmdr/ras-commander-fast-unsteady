//! Criterion benches for the 1D finite-difference engine.
//!
//! - `skyline_solve_jh`: one f32 skyline elimination + back substitution on the JunctionHydraulics
//!   g03 profile (n = 24), the per-iteration linear-algebra cost.
//! - `assemble_jh`, `iteration_jh`, `run_jh`, `run_3r`: need a captured pre-solve bundle and a
//!   native oracle; set `FAST_UNSTEADY_JH_BUNDLE` / `FAST_UNSTEADY_JH_ORACLE` (and `_3R_`) to
//!   their paths. They are skipped when unset (CI).

use criterion::{Criterion, criterion_group, criterion_main};
use fast_unsteady_bundle::Bundle;
use fast_unsteady_fd1d::assemble::{Assembler, Iterate};
use fast_unsteady_fd1d::engine::Engine;
use fast_unsteady_fd1d::model::Model;
use fast_unsteady_linalg::hec_skyline::{SkylineProfile, SkylineSystem};
use std::hint::black_box;
use std::path::PathBuf;

fn jh_profile() -> SkylineProfile {
    SkylineProfile::from_preprocessor(
        24,
        &[
            1, 3, 7, 13, 16, 21, 24, 29, 32, 35, 38, 43, 46, 51, 54, 59, 70, 81, 84, 89, 92, 97,
            100, 105,
        ],
        &[
            0, 1, 2, 1, 2, 1, 2, 1, 1, 1, 2, 1, 2, 1, 2, 1, 9, 1, 2, 1, 2, 1, 2, 1,
        ],
        &[
            0, 1, 2, 3, 1, 2, 1, 2, 1, 1, 1, 2, 1, 2, 1, 2, 9, 1, 1, 2, 1, 2, 1, 2,
        ],
        &[
            1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 0, 1, 2, 1, 2, 1, 2, 1, 0,
        ],
        &[
            1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4,
        ],
        &[1, 3, 3, 4, 4],
        &[3, 4, 17, 0],
    )
    .unwrap()
}

fn skyline(c: &mut Criterion) {
    let p = jh_profile();
    let mut sys = SkylineSystem::new(p.clone());
    let mut base = vec![0.0f32; p.len()];
    for r in 1..=24 {
        for col in 1..=24 {
            if let Some(k) = p.index(r, col) {
                base[k] = if r == col {
                    10.0 + r as f32
                } else {
                    0.1 * ((r + 2 * col) % 7) as f32 - 0.3
                };
            }
        }
    }
    let rhs: Vec<f32> = (0..24).map(|i| (i as f32).cos()).collect();
    let mut x = vec![0.0f32; 24];
    c.bench_function("skyline_solve_jh", |b| {
        b.iter(|| {
            sys.a.copy_from_slice(&base);
            sys.rhs.copy_from_slice(&rhs);
            sys.solve(&mut x);
            black_box(&x);
        })
    });
}

fn env_path(k: &str) -> Option<PathBuf> {
    std::env::var_os(k)
        .map(PathBuf::from)
        .filter(|p| p.exists())
}

fn engine(c: &mut Criterion) {
    for (tag, bk, ok) in [
        ("jh", "FAST_UNSTEADY_JH_BUNDLE", "FAST_UNSTEADY_JH_ORACLE"),
        ("3r", "FAST_UNSTEADY_3R_BUNDLE", "FAST_UNSTEADY_3R_ORACLE"),
    ] {
        let (Some(bp), Some(op)) = (env_path(bk), env_path(ok)) else {
            eprintln!("skipping engine benches for {tag}: set {bk} and {ok}");
            continue;
        };
        let bundle = Bundle::open(&bp, None).expect("bundle");
        let model = Model::from_bundle(&bundle, Some(&op)).expect("model");
        let mut asm = Assembler::new(model.net.nodes);
        let mut sys = SkylineSystem::new(model.profile.clone());
        let zero = vec![0.0f32; model.net.nodes];
        let mut x = vec![0.0f32; model.net.nrow];
        c.bench_function(&format!("assemble_{tag}"), |b| {
            b.iter(|| {
                let it = Iterate {
                    zold: &model.ic.z,
                    qold: &model.ic.q,
                    dzc: &zero,
                    dqc: &zero,
                    theta: 1.0,
                    dt: model.params.dt_s,
                    t_bc: 0.0,
                };
                black_box(asm.assemble(&model, &it, &mut sys));
            })
        });
        c.bench_function(&format!("iteration_{tag}"), |b| {
            b.iter(|| {
                let it = Iterate {
                    zold: &model.ic.z,
                    qold: &model.ic.q,
                    dzc: &zero,
                    dqc: &zero,
                    theta: 1.0,
                    dt: model.params.dt_s,
                    t_bc: 0.0,
                };
                asm.assemble(&model, &it, &mut sys);
                sys.solve(&mut x);
                black_box(&x);
            })
        });
        c.bench_function(&format!("run_{tag}"), |b| {
            b.iter(|| black_box(Engine::new(&model).run().expect("run")))
        });
    }
}

criterion_group!(benches, skyline, engine);
criterion_main!(benches);
