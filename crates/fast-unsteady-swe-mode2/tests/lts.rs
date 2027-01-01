//! Local time stepping of Mode 2: the schedule against the plain explicit engine, rest, mass,
//! positivity, the bore of Stoker's dam break, the rollback, and delta redistribution. All on the
//! CPU engine; the last test runs the same marches through the CUDA library (it is ignored without).

use std::sync::Arc;

use fast_unsteady_swe_mode2::analytic::{GridSpec, grid};
use fast_unsteady_swe_mode2::drd::DrdConfig;
use fast_unsteady_swe_mode2::lts::{Exact, LtsBackend, exact_volume};
use fast_unsteady_swe_mode2::lts_problems::{StokerSpec, stoker_lts};
use fast_unsteady_swe_mode2::lts_real::{LtsLaunch, LtsOnCpu};
use fast_unsteady_swe_mode2::{
    Config, Engine, LtsConfig, LtsDriver, Mesh, PhysicsMode, State, Stepping, UnqualifiedMode2Token,
};

fn token() -> UnqualifiedMode2Token {
    UnqualifiedMode2Token::i_accept_results_that_are_not_regulatory(PhysicsMode::SweSx)
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

fn same_bits(a: &[f64], b: &[f64], what: &str) {
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            x.to_bits() == y.to_bits() || (*x == 0.0 && *y == 0.0),
            "{what}[{i}]: {x:e} and {y:e}"
        );
    }
}

/// A grid whose cells differ in length and depth by far more than one level, with a bumpy bed.
fn uneven(n: usize, seed: u64, manning: f64) -> (Arc<Mesh>, Lcg) {
    let mut rng = Lcg(seed);
    let mut nodes = vec![0.0];
    for i in 0..n {
        let step = match i % 7 {
            0 => 0.6,
            1 | 6 => 2.0,
            _ => 9.0 + 3.0 * rng.next(),
        };
        nodes.push(nodes[i] + step);
    }
    let spec = GridSpec {
        xs: nodes.clone(),
        ys: nodes,
        node_z: None,
        cell_z: Some((0..n * n).map(|_| 1.3 * rng.next()).collect()),
        manning,
        gravity: 9.81,
        table_rows: 2,
    };
    (Arc::new(grid(&spec).unwrap()), rng)
}

/// Part wet, part dry, moving in every direction.
fn stormy(mesh: &Mesh, rng: &mut Lcg, speed: f64) -> State {
    let eta: Vec<f64> = (0..mesh.nc)
        .map(|c| {
            if rng.next() < 0.6 {
                mesh.bed[c] + 2.0 * rng.next()
            } else {
                mesh.bed[c]
            }
        })
        .collect();
    let u: Vec<f64> = (0..mesh.nf).map(|_| speed * (rng.next() - 0.5)).collect();
    State::from_stage(mesh, &eta, &u, None).unwrap()
}

fn still(mesh: &Mesh) -> Vec<f64> {
    vec![0.0; mesh.nc]
}

fn levels<B: LtsBackend>(d: &mut LtsDriver<B>, m: &Mesh) -> (Vec<u8>, Vec<u8>) {
    let (mut c, mut f) = (vec![0; m.nc], vec![0; m.nf]);
    d.be.read_levels(0, &mut c, &mut f).unwrap();
    (c, f)
}

#[test]
fn one_level_gives_the_bits_of_the_explicit_engine() {
    let (mesh, mut rng) = uneven(20, 5, 0.03);
    let st = stormy(&mesh, &mut rng, 3.0);
    let src: Vec<f64> = (0..mesh.nc)
        .map(|c| if c % 3 == 0 { 0.02 * rng.next() } else { 0.0 })
        .collect();
    let tk = token();
    let mut plain_cfg = Config::new(&tk, 9.81);
    plain_cfg.semi = false;
    let us = 4_000u64;
    let steps = 200u64;
    let mut plain = Engine::cpu(&tk, mesh.clone(), plain_cfg, st.clone()).unwrap();
    plain.set_source(&src).unwrap();
    for _ in 0..steps {
        plain.step(us as f64 * 1.0e-6).unwrap();
    }
    let want = plain.state().unwrap();
    for stepping in [Stepping::Global, Stepping::GlobalWet, Stepping::Local] {
        for skip in [false, true] {
            let mut cfg = LtsConfig::new(9.81);
            cfg.stepping = stepping;
            cfg.l_max = 0;
            cfg.skip_idle = skip;
            cfg.fixed_period_us = Some(us);
            cfg.guard_ratio = 0.0;
            cfg.guard_jump = 0.0;
            let mut d = LtsOnCpu
                .launch(&tk, mesh.clone(), cfg, std::slice::from_ref(&st))
                .unwrap();
            d.set_window(0, us * steps, &[], &[], &src).unwrap();
            d.march().unwrap();
            let got = d.state(0).unwrap();
            assert_eq!(d.totals(0).periods, steps);
            same_bits(&got.vol, &want.vol, "volume");
            same_bits(&got.eta, &want.eta, "stage");
            same_bits(&got.u, &want.u, "velocity");
            same_bits(&got.qlag, &want.qlag, "flux");
        }
    }
}

/// Global steps through the level machinery (every element at level 0 of three) are the same
/// steps again, one rebuild in eight.
#[test]
fn level_zero_of_many_is_still_the_global_scheme() {
    let (mesh, mut rng) = uneven(18, 8, 0.02);
    let st = stormy(&mesh, &mut rng, 2.0);
    let run = |l_max: usize, us: u64| {
        let mut cfg = LtsConfig::new(9.81);
        cfg.stepping = Stepping::Global;
        cfg.l_max = l_max;
        cfg.fixed_period_us = Some(us);
        cfg.guard_ratio = 0.0;
        cfg.guard_jump = 0.0;
        let mut d = LtsOnCpu
            .launch(&token(), mesh.clone(), cfg, std::slice::from_ref(&st))
            .unwrap();
        d.set_window(0, 1_024_000, &[], &[], &still(&mesh)).unwrap();
        d.march().unwrap();
        (d.state(0).unwrap(), d.totals(0))
    };
    // 1024 us / 8 and 128 us / 1: the same base step in the same bits
    let (a, ta) = run(3, 32_000);
    let (b, tb) = run(0, 4_000);
    assert_eq!((ta.substeps, tb.substeps), (256, 256));
    assert_eq!(32_000.0 * 1.0e-6 / 8.0, 4_000.0 * 1.0e-6);
    same_bits(&a.vol, &b.vol, "volume");
    same_bits(&a.u, &b.u, "velocity");
}

#[test]
fn a_lake_at_rest_keeps_every_bit_on_every_level() {
    // Two lakes at different stages behind dry sills, over cells from 0.6 to 12 m long.
    for (scale, shift) in [(1.0, 0.0), (0.731, 0.123_456_7)] {
        let (mesh, _) = uneven(28, 3, 0.03);
        let n = 28;
        let mut mesh = (*mesh).clone();
        let _ = &mut mesh;
        // the bed again, with a dry ridge between the lakes
        let mut rng = Lcg(3);
        let mut nodes = vec![0.0];
        for i in 0..n {
            let step = if i % 7 == 0 { 0.6 } else { 11.3 * scale };
            nodes.push(nodes[i] + step);
        }
        let z: Vec<f64> = (0..n * n)
            .map(|c| {
                let i = c % n;
                let ridge = if (13..15).contains(&i) { 9.0 } else { 0.0 };
                (ridge + 1.3 * rng.next()) * scale + shift
            })
            .collect();
        let mesh = Arc::new(
            grid(&GridSpec {
                xs: nodes.clone(),
                ys: nodes,
                node_z: None,
                cell_z: Some(z),
                manning: 0.03,
                gravity: 9.81,
                table_rows: 2,
            })
            .unwrap(),
        );
        let eta: Vec<f64> = (0..n * n)
            .map(|c| {
                let stage = if c % n < 14 { 6.37 } else { 1.61 };
                (stage * scale + shift).max(mesh.bed[c])
            })
            .collect();
        let st = State::from_stage(&mesh, &eta, &vec![0.0; mesh.nf], None).unwrap();
        for halo in [1, 2] {
            for drd in [None, Some(DrdConfig { cells: 13 })] {
                let mut cfg = LtsConfig::new(9.81);
                cfg.l_max = 5;
                cfg.halo = halo;
                cfg.rings = 0;
                cfg.drd = drd;
                let mut d = LtsOnCpu
                    .launch(&token(), mesh.clone(), cfg, std::slice::from_ref(&st))
                    .unwrap();
                d.set_window(0, 60_000_000, &[], &[], &still(&mesh))
                    .unwrap();
                d.march().unwrap();
                let now = d.state(0).unwrap();
                same_bits(&now.vol, &st.vol, "volume");
                same_bits(&now.eta, &st.eta, "stage");
                assert!(now.u.iter().chain(&now.qlag).all(|v| *v == 0.0));
                let (cells, _) = levels(&mut d, &mesh);
                let used = (0..6).filter(|l| cells.contains(l)).count();
                assert!(used >= 3, "halo {halo}: only {used} levels in use");
            }
        }
    }
}

#[test]
fn a_cell_never_steps_further_than_its_faces() {
    let (mesh, mut rng) = uneven(28, 41, 0.03);
    let st = stormy(&mesh, &mut rng, 2.0);
    let one_period = {
        let mut cfg = LtsConfig::new(9.81);
        cfg.l_max = 5;
        let mut d = LtsOnCpu
            .launch(&token(), mesh.clone(), cfg, std::slice::from_ref(&st))
            .unwrap();
        d.log_max = 1;
        d.set_window(0, 10_000_000, &[], &[], &still(&mesh))
            .unwrap();
        d.march().unwrap();
        d.log[0].us
    };
    let mut per_halo = Vec::new();
    for halo in [1, 2] {
        let mut cfg = LtsConfig::new(9.81);
        cfg.l_max = 5;
        cfg.halo = halo;
        let mut d = LtsOnCpu
            .launch(&token(), mesh.clone(), cfg, std::slice::from_ref(&st))
            .unwrap();
        // one period, so that both widths see the levels of the same state
        d.set_window(0, one_period, &[], &[], &still(&mesh))
            .unwrap();
        d.march().unwrap();
        assert_eq!(d.totals(0).periods, 1);
        let (lc, lf) = levels(&mut d, &mesh);
        for f in 0..mesh.nf {
            let (a, b) = (lc[mesh.ca[f] as usize], lc[mesh.cb[f] as usize]);
            assert!(a <= lf[f] && b <= lf[f], "face {f}: {a} {b} over {}", lf[f]);
        }
        // and the face is as slow as the slower of its cells needs, not slower
        for (c, l) in lc.iter().enumerate() {
            let least = mesh
                .cell_faces(c)
                .iter()
                .map(|e| lf[(e >> 1) as usize])
                .min()
                .unwrap();
            assert!(*l <= least);
        }
        per_halo.push(lc.iter().map(|l| 0.5f64.powi(i32::from(*l))).sum::<f64>());
    }
    assert!(per_halo[1] >= per_halo[0], "a wider halo is not less work");
}

/// The bore crosses two base cells split in eight. The published halo rule alone lets it run into
/// cells that still hold the long steps they were given ahead of it; with rings it does not.
#[test]
fn the_bore_crosses_split_cells_at_the_right_speed_for_less_work() {
    for (n, gate) in [(200, 1.0), (400, 0.75), (800, 0.5)] {
        let run = |stepping: Stepping, rings: u8| {
            let (r, st) = stoker_lts(&LtsOnCpu, &StokerSpec::split(n), |c| {
                c.stepping = stepping;
                c.l_max = if stepping == Stepping::Global { 0 } else { 3 };
                c.rings = rings;
                c.f_cfl = 0.6;
            })
            .unwrap();
            assert!(st.vol.iter().all(|v| *v >= 0.0));
            assert!(r["mass_drift"].as_f64().unwrap() < 1.0e-13, "N={n}: {r}");
            (
                r["bore_error_pct"].as_f64().unwrap_or(f64::NAN),
                r["updates_per_cell"].as_f64().unwrap(),
            )
        };
        let (global, all) = run(Stepping::Global, 0);
        let (local, some) = run(Stepping::Local, 4);
        let (bare, _) = run(Stepping::Local, 0);
        println!(
            "stoker N={n}: global {global:+.3} %, lts {local:+.3} %, lts without rings {bare:+.3} %, work {all} -> {some}"
        );
        assert!(local.abs() < gate, "N={n}: bore off by {local} %");
        assert!(
            local.abs() < global.abs() + 0.1,
            "N={n}: {global} % became {local} %"
        );
        assert!(
            bare.abs() > 2.0 * local.abs(),
            "N={n}: the rings do nothing"
        );
        assert!(some < 0.35 * all, "N={n}: {some} updates against {all}");
    }
}

/// The same in two dimensions: three rows of cells give what one gives.
#[test]
fn rows_of_the_dam_break_stay_alike() {
    let mut spec = StokerSpec::split(200);
    spec.rows = 3;
    let (r, st) = stoker_lts(&LtsOnCpu, &spec, |c| c.f_cfl = 0.6).unwrap();
    assert!(r["bore_error_pct"].as_f64().unwrap().abs() < 1.0, "{r}");
    assert!(r["mass_drift"].as_f64().unwrap() < 1.0e-13);
    // The middle row has two more open faces, so its levels, and with them its rounding and its
    // truncation, are not the ones of the rows at the walls.
    let columns = st.vol.len() / 3;
    let mut worst = 0.0f64;
    for c in 0..columns {
        for j in 1..3 {
            worst = worst.max((st.vol[c] - st.vol[c + j * columns]).abs() / st.vol[c]);
        }
    }
    println!("rows differ by {worst:.2e} of a cell's volume at most");
    assert!(worst < 0.02, "rows differ by {worst}");
}

/// Steps far past every limit, rebuilds off: the scheme is wrong, and still no volume goes below
/// zero and none is lost across the levels.
#[test]
fn hostile_steps_lose_no_volume_and_leave_none_below_zero() {
    for (seed, us) in [(11u64, 60_000u64), (23, 400_000), (97, 3_000_000)] {
        for halo in [1, 2] {
            for reuse in [1, 3] {
                let (mesh, mut rng) = uneven(24, seed, 0.03);
                let st = stormy(&mesh, &mut rng, 40.0);
                let src: Vec<f64> = (0..mesh.nc).map(|_| 0.1 * rng.next()).collect();
                let mut cfg = LtsConfig::new(9.81);
                cfg.l_max = 4;
                cfg.halo = halo;
                cfg.rings = 0;
                cfg.reuse = reuse;
                cfg.fixed_period_us = Some(us);
                cfg.guard_ratio = 0.0;
                cfg.guard_jump = 0.0;
                let mut d = LtsOnCpu
                    .launch(&token(), mesh.clone(), cfg, std::slice::from_ref(&st))
                    .unwrap();
                let v0 = exact_volume(&mesh, &st.vol);
                for _ in 0..12 {
                    d.set_window(0, us, &[], &[], &src).unwrap();
                    d.march().unwrap();
                    let now = d.state(0).unwrap();
                    assert!(now.vol.iter().all(|v| *v >= 0.0 && v.is_finite()));
                    assert!(now.u.iter().chain(&now.eta).all(|v| v.is_finite()));
                }
                let now = d.state(0).unwrap();
                let (t, y) = (d.totals(0), d.be.tallies(0).unwrap());
                let v1 = exact_volume(&mesh, &now.vol);
                let drift = Exact::of([v1, -v0, -t.source_in]).abs() / v1;
                assert!(drift < 1.0e-13, "seed {seed} halo {halo}: drift {drift:e}");
                assert!(y.limited > 0, "the limiter was never needed");
                assert_eq!(t.rollbacks, 0);
                let (lc, _) = levels(&mut d, &mesh);
                assert!(lc.iter().max() > lc.iter().min(), "one level only");
            }
        }
    }
}

#[test]
fn dry_film_after_drainage_does_not_hold_back_the_next_period() {
    let g = 32.2;
    let mesh = Arc::new(grid(&GridSpec::flat_strip(2, 1.0, 1.0, 0.0, g)).unwrap());
    let st = State::from_stage(&mesh, &[0.001, 1.0], &[10.0], None).unwrap();
    let initial = exact_volume(&mesh, &st.vol);
    let mut cfg = LtsConfig::new(g);
    cfg.l_max = 1;
    let mut d = LtsOnCpu.launch(&token(), mesh.clone(), cfg, &[st]).unwrap();

    // The donor limiter drains the shallow cell while the face still carries outflow.
    d.set_window(0, 200, &[], &[], &[0.0; 2]).unwrap();
    d.march().unwrap();
    let drained = d.state(0).unwrap();
    let cutoff = 1.0e-6 * drained.s_area[0] * d.config().film;
    assert!(drained.vol[0] > 0.0 && drained.vol[0] < cutoff);
    assert!(drained.u[0] > 0.0);

    let before = d.totals(0).periods;
    d.set_window(0, 62_500, &[], &[], &[0.0; 2]).unwrap();
    d.march().unwrap();
    assert_eq!(d.reached(0), 0.0625);
    let final_volume = exact_volume(&mesh, &d.state(0).unwrap().vol);
    assert!((final_volume - initial).abs() / initial < 1.0e-14);
    assert_eq!(d.totals(0).periods - before, 1);
}

/// A channel fed by an imposed cell at one end and drained at the other: what is in the cells is
/// what came in through the edges and from the sky.
#[test]
fn volume_through_the_edges_is_booked() {
    let (mesh, mut rng) = uneven(20, 77, 0.03);
    let mut mesh = (*mesh).clone();
    let edge: Vec<u32> = (0..20u32).flat_map(|j| [j * 20, j * 20 + 19]).collect();
    mesh.set_imposed(&edge).unwrap();
    let mesh = Arc::new(mesh);
    let st = stormy(&mesh, &mut rng, 1.0);
    let e0: Vec<f64> = mesh.imposed.iter().map(|&c| st.eta[c as usize]).collect();
    let e1: Vec<f64> = mesh
        .imposed
        .iter()
        .map(|&c| {
            if c % 20 == 0 {
                3.5
            } else {
                mesh.bed[c as usize] + 0.2
            }
        })
        .collect();
    let src: Vec<f64> = (0..mesh.nc).map(|_| 0.01 * rng.next()).collect();
    let mut cfg = LtsConfig::new(9.81);
    cfg.l_max = 4;
    let mut d = LtsOnCpu
        .launch(&token(), mesh.clone(), cfg, std::slice::from_ref(&st))
        .unwrap();
    d.set_window(0, 20_000_000, &e0, &e1, &src).unwrap();
    d.march().unwrap();
    let now = d.state(0).unwrap();
    for (k, &c) in mesh.imposed.iter().enumerate() {
        assert_eq!(now.eta[c as usize], e1[k], "an imposed stage");
    }
    let (t, y) = (d.totals(0), d.be.tallies(0).unwrap());
    let (v0, v1) = (exact_volume(&mesh, &st.vol), exact_volume(&mesh, &now.vol));
    let drift = Exact::of([v1, -v0, -t.source_in, -y.boundary_in]).abs() / v0.max(v1);
    assert!(y.boundary_in.abs() > 1.0, "nothing came through the edges");
    assert!(drift < 1.0e-13, "drift {drift:e}");
}

/// A wall of water over a nearly dry floor of large cells: they were given long steps while they
/// were calm, the front runs into them, and the period has to be done again.
#[test]
fn a_front_that_outruns_its_levels_rolls_the_period_back() {
    let n = 60;
    let mesh = Arc::new(grid(&GridSpec::flat_strip(n, 10.0, 10.0, 0.0, 9.81)).unwrap());
    let eta: Vec<f64> = (0..n).map(|i| if i < 20 { 12.0 } else { 0.004 }).collect();
    let st = State::from_stage(&mesh, &eta, &vec![0.0; mesh.nf], None).unwrap();
    let run = |guard: f64| {
        let mut cfg = LtsConfig::new(9.81);
        cfg.l_max = 5;
        cfg.guard_ratio = guard;
        cfg.guard_jump = 0.0;
        cfg.rings = 0;
        let mut d = LtsOnCpu
            .launch(&token(), mesh.clone(), cfg, std::slice::from_ref(&st))
            .unwrap();
        d.set_window(0, 8_000_000, &[], &[], &still(&mesh)).unwrap();
        d.march().unwrap();
        let now = d.state(0).unwrap();
        let v0 = exact_volume(&mesh, &st.vol);
        let drift = (exact_volume(&mesh, &now.vol) - v0).abs() / v0;
        assert!(drift < 1.0e-14, "a rollback lost volume: {drift:e}");
        assert!(now.vol.iter().all(|v| *v >= 0.0));
        d.totals(0)
    };
    let (held, loose) = (run(1.0), run(0.0));
    assert!(held.rollbacks > 0, "nothing was rolled back");
    assert_eq!(held.rollbacks, held.rollbacks_ratio);
    assert_eq!(loose.rollbacks, 0);
    assert!(held.let_through <= held.periods / 4);
}

#[test]
fn neither_threads_nor_skipping_change_a_bit() {
    let (mesh, mut rng) = uneven(70, 19, 0.03);
    let st = stormy(&mesh, &mut rng, 1.0);
    let run = |threads: usize, skip: bool| {
        let mut cfg = LtsConfig::new(9.81);
        cfg.l_max = 4;
        cfg.threads = threads;
        cfg.skip_idle = skip;
        let mut d = LtsOnCpu
            .launch(&token(), mesh.clone(), cfg, std::slice::from_ref(&st))
            .unwrap();
        d.set_window(0, 1_500_000, &[], &[], &still(&mesh)).unwrap();
        d.march().unwrap();
        d.state(0).unwrap()
    };
    let one = run(1, true);
    for other in [run(4, true), run(3, false)] {
        same_bits(&one.vol, &other.vol, "volume");
        same_bits(&one.eta, &other.eta, "stage");
        same_bits(&one.u, &other.u, "velocity");
        same_bits(&one.qlag, &other.qlag, "flux");
    }
}

/// Redistribution keeps volume and signs, and lets the few slivers step with the rest.
#[test]
fn delta_redistribution_lifts_the_base_step_and_keeps_the_volume() {
    let n = 24;
    let mut rng = Lcg(6);
    let mut xs = vec![0.0];
    for i in 0..n {
        xs.push(xs[i] + if i == 11 { 0.7 } else { 10.0 });
    }
    let ys: Vec<f64> = (0..=4).map(|j| j as f64 * 10.0).collect();
    let mesh = Arc::new(
        grid(&GridSpec {
            xs,
            ys,
            node_z: None,
            cell_z: Some((0..4 * n).map(|_| 0.4 * rng.next()).collect()),
            manning: 0.03,
            gravity: 9.81,
            table_rows: 2,
        })
        .unwrap(),
    );
    let eta: Vec<f64> = (0..4 * n)
        .map(|c| if c % n < 8 { 4.0 } else { 1.0 })
        .collect();
    let st = State::from_stage(&mesh, &eta, &vec![0.0; mesh.nf], None).unwrap();
    let run = |drd: Option<DrdConfig>| {
        let mut cfg = LtsConfig::new(9.81);
        cfg.l_max = 3;
        cfg.drd = drd;
        let mut d = LtsOnCpu
            .launch(&token(), mesh.clone(), cfg, std::slice::from_ref(&st))
            .unwrap();
        d.set_window(0, 20_000_000, &[], &[], &still(&mesh))
            .unwrap();
        d.march().unwrap();
        let now = d.state(0).unwrap();
        let v0 = exact_volume(&mesh, &st.vol);
        let drift = (exact_volume(&mesh, &now.vol) - v0).abs() / v0;
        assert!(drift < 1.0e-13, "drift {drift:e}");
        assert!(now.vol.iter().all(|v| *v >= 0.0 && v.is_finite()));
        (now, d.totals(0))
    };
    let (plain, t0) = run(None);
    let (lifted, t1) = run(Some(DrdConfig { cells: 8 }));
    assert!(t1.drd_cells > 0);
    assert!(
        t1.substeps as f64 <= 0.6 * t0.substeps as f64,
        "{} base steps became {}",
        t0.substeps,
        t1.substeps
    );
    let worst = plain
        .eta
        .iter()
        .zip(&lifted.eta)
        .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    println!(
        "drd: {} base steps, without {}, worst stage difference {worst:.3} m",
        t1.substeps, t0.substeps
    );
    assert!(worst < 0.25, "stages differ by {worst}");
}

#[test]
fn a_bad_configuration_is_refused() {
    let mesh = Arc::new(grid(&GridSpec::flat_strip(4, 1.0, 1.0, 0.0, 9.81)).unwrap());
    let st = State::from_stage(&mesh, &[1.0; 4], &vec![0.0; mesh.nf], None).unwrap();
    let bad: [fn(&mut LtsConfig); 5] = [
        |c| c.l_max = 7,
        |c| c.halo = 3,
        |c| c.f_cfl = 1.5,
        |c| c.film = f64::NAN,
        |c| c.fixed_period_us = Some(0),
    ];
    for f in bad {
        let mut cfg = LtsConfig::new(9.81);
        f(&mut cfg);
        let r = LtsOnCpu.launch(&token(), mesh.clone(), cfg, std::slice::from_ref(&st));
        assert_eq!(r.err().map(|e| e.exit_code()), Some(3));
    }
    let hll =
        UnqualifiedMode2Token::i_accept_results_that_are_not_regulatory(PhysicsMode::SweHllTsg);
    let r = LtsOnCpu.launch(&hll, mesh, LtsConfig::new(9.81), &[st]);
    assert!(r.is_err(), "local steps are for swe-sx");
}

/// `FAST_UNSTEADY_GPU_MODE2_LTS_LIB`. Runs on the library's host reference, and on the device named by
/// `FAST_UNSTEADY_GPU_MODE2_TEST_DEVICE` when that is set.
#[test]
#[ignore = "needs the Mode 2 LTS library (FAST_UNSTEADY_GPU_MODE2_LTS_LIB)"]
fn the_cuda_library_gives_the_bits_of_the_cpu_engine_and_batches_keep_them() {
    use fast_unsteady_swe_mode2::lts_gpu::{LtsLibrary, LtsOnCuda};
    let lib = LtsLibrary::load().unwrap();
    let mut devices = vec![-1];
    if let Ok(d) = std::env::var("FAST_UNSTEADY_GPU_MODE2_TEST_DEVICE") {
        devices.push(d.parse().unwrap());
    }
    // Two edges with imposed stages, rain, dry ground, bumps, and long and short cells.
    let (mesh, mut rng) = uneven(40, 77, 0.03);
    let mut mesh = (*mesh).clone();
    let edge: Vec<u32> = (0..40u32).flat_map(|j| [j * 40, j * 40 + 39]).collect();
    mesh.set_imposed(&edge).unwrap();
    let mesh = Arc::new(mesh);
    let states: Vec<State> = [1.0, 12.0, 3.0]
        .iter()
        .map(|&speed| stormy(&mesh, &mut rng, speed))
        .collect();
    let sources: Vec<Vec<f64>> = (0..3)
        .map(|k| {
            (0..mesh.nc)
                .map(|_| 0.01 * f64::from(k) * rng.next())
                .collect()
        })
        .collect();
    let forcing = |st: &State| -> (Vec<f64>, Vec<f64>) {
        let e0: Vec<f64> = mesh.imposed.iter().map(|&c| st.eta[c as usize]).collect();
        let e1 = e0.iter().map(|e| e + 0.7).collect();
        (e0, e1)
    };
    type Tune = fn(&mut LtsConfig);
    let cases: [(&str, u64, Tune); 9] = [
        ("defaults", 4_000_000, |c| c.l_max = 4),
        ("no rings, halo 2", 4_000_000, |c| {
            c.rings = 0;
            c.halo = 2;
            c.l_max = 5;
        }),
        ("odd rings, halo 2", 3_000_000, |c| {
            c.rings = 3;
            c.halo = 2;
        }),
        ("rings everywhere", 2_000_000, |c| c.front = 0.0),
        ("global", 600_000, |c| c.stepping = Stepping::Global),
        ("global on wet ground", 600_000, |c| {
            c.stepping = Stepping::GlobalWet
        }),
        ("tight guards", 3_000_000, |c| {
            c.guard_ratio = 1.0;
            c.guard_jump = 0.05;
            c.l_max = 5;
            c.rings = 0;
        }),
        ("hostile, three rounds", 6_000_000, |c| {
            c.fixed_period_us = Some(1_500_000);
            c.reuse = 3;
            c.guard_ratio = 0.0;
            c.guard_jump = 0.0;
            c.rings = 0;
        }),
        ("redistribution", 4_000_000, |c| {
            c.drd = Some(DrdConfig { cells: 13 })
        }),
    ];
    for (name, span, tune) in cases {
        let mut cfg = LtsConfig::new(9.81);
        tune(&mut cfg);
        let mut want = Vec::new();
        for (st, src) in states.iter().zip(&sources) {
            let mut d = LtsOnCpu
                .launch(
                    &token(),
                    mesh.clone(),
                    cfg.clone(),
                    std::slice::from_ref(st),
                )
                .unwrap();
            let (e0, e1) = forcing(st);
            d.set_window(0, span, &e0, &e1, src).unwrap();
            d.march().unwrap();
            let l = levels(&mut d, &mesh);
            want.push((
                d.state(0).unwrap(),
                d.totals(0),
                d.be.tallies(0).unwrap(),
                l,
            ));
        }
        if name == "tight guards" {
            assert!(
                want.iter().any(|w| w.1.rollbacks > 0),
                "no rollback to compare"
            );
        }
        if name == "redistribution" {
            assert!(
                want.iter().any(|w| w.1.drd_cells > 0),
                "no cluster to compare"
            );
        }
        for &device in &devices {
            let on = LtsOnCuda {
                lib: lib.clone(),
                device,
            };
            // Alone, then all in one engine (redistribution runs alone only).
            let mut batches: Vec<Vec<usize>> = vec![vec![0], vec![1], vec![2]];
            if cfg.drd.is_none() {
                batches.push(vec![0, 1, 2]);
            }
            for batch in batches {
                let start: Vec<State> = batch.iter().map(|&k| states[k].clone()).collect();
                let mut d = on
                    .launch(&token(), mesh.clone(), cfg.clone(), &start)
                    .unwrap();
                for (slot, &k) in batch.iter().enumerate() {
                    let (e0, e1) = forcing(&states[k]);
                    d.set_window(slot, span, &e0, &e1, &sources[k]).unwrap();
                }
                d.march().unwrap();
                for (slot, &k) in batch.iter().enumerate() {
                    let (w, totals, tallies, (lc, lf)) = &want[k];
                    let got = d.state(slot).unwrap();
                    let at = format!("{name}, device {device}, storm {k} of {}", batch.len());
                    same_bits(&got.vol, &w.vol, &format!("{at}: volume"));
                    same_bits(&got.eta, &w.eta, &format!("{at}: stage"));
                    same_bits(&got.u, &w.u, &format!("{at}: velocity"));
                    same_bits(&got.qlag, &w.qlag, &format!("{at}: flux"));
                    assert_eq!(&d.totals(slot), totals, "{at}");
                    assert_eq!(&d.be.tallies(slot).unwrap(), tallies, "{at}");
                    let (mut c, mut f) = (vec![0; mesh.nc], vec![0; mesh.nf]);
                    d.be.read_levels(slot, &mut c, &mut f).unwrap();
                    assert!(&c == lc && &f == lf, "{at}: levels");
                }
            }
        }
    }
}
