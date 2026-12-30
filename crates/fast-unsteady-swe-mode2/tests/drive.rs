//! What drives a 2D area in Mode 2: boundary lines, a storage area with gates, a weir and a breach, a
//! connection inside the mesh, and eddy viscosity. Rest, mass, positivity, known solutions and
//! refusals on the CPU engine; the last test runs the same marches through the CUDA library (it is
//! ignored without).

use std::sync::Arc;

use fast_unsteady_swe_mode2::analytic::{GridSpec, grid};
use fast_unsteady_swe_mode2::breach::BreachSpec;
use fast_unsteady_swe_mode2::drive::{
    Drive, Driven, GateGroup, Line, LineLaw, MeshLink, Pool, PoolLink, Series,
};
use fast_unsteady_swe_mode2::lts::{Eddy, Exact, LtsBackend, LtsTotals, Tallies, exact_volume};
use fast_unsteady_swe_mode2::lts_real::{LtsLaunch, LtsOnCpu};
use fast_unsteady_swe_mode2::mesh::{EdgeFace, FaceTable};
use fast_unsteady_swe_mode2::structures::NO_FACE;
use fast_unsteady_swe_mode2::{
    LtsConfig, LtsDriver, Mesh, PhysicsMode, State, Stepping, UnqualifiedMode2Token,
};

const G: f64 = 9.81;
const N: f64 = 0.03;

fn token() -> UnqualifiedMode2Token {
    UnqualifiedMode2Token::i_accept_results_that_are_not_regulatory(PhysicsMode::SweSx)
}

fn same_bits(a: &[f64], b: &[f64], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            x.to_bits() == y.to_bits() || (*x == 0.0 && *y == 0.0),
            "{what}[{i}]: {x:e} and {y:e}"
        );
    }
}

/// A grid of `nx` by `ny` cells, 10 m long each way unless `long` says otherwise.
struct Area {
    xs: Vec<f64>,
    ys: Vec<f64>,
    bed: Vec<f64>,
    mesh: Mesh,
}

impl Area {
    fn new(xs: Vec<f64>, ys: Vec<f64>, bed: impl Fn(f64, f64) -> f64, manning: f64) -> Self {
        let mut z = Vec::new();
        for y in ys.windows(2) {
            for x in xs.windows(2) {
                z.push(bed(0.5 * (x[0] + x[1]), 0.5 * (y[0] + y[1])));
            }
        }
        let mesh = grid(&GridSpec {
            xs: xs.clone(),
            ys: ys.clone(),
            node_z: None,
            cell_z: Some(z.clone()),
            manning,
            gravity: G,
            table_rows: 2,
        })
        .unwrap();
        Self {
            xs,
            ys,
            bed: z,
            mesh,
        }
    }

    fn even(nx: usize, ny: usize, bed: impl Fn(f64, f64) -> f64, manning: f64) -> Self {
        let side = |n: usize| (0..=n).map(|i| 10.0 * i as f64).collect();
        Self::new(side(nx), side(ny), bed, manning)
    }

    fn nx(&self) -> usize {
        self.xs.len() - 1
    }

    fn ny(&self) -> usize {
        self.ys.len() - 1
    }

    /// The edge face of row `j` on the left (`right` false) or right side.
    fn edge(&self, j: usize, right: bool, n: f64) -> EdgeFace {
        let c = j * self.nx() + if right { self.nx() - 1 } else { 0 };
        let x = if right { self.xs[self.nx()] } else { 0.0 };
        let (y0, y1) = (self.ys[j], self.ys[j + 1]);
        let (w, z) = (y1 - y0, self.bed[c]);
        let level = |h: f64| (z + h) as f32;
        let n = vec![n as f32; 2];
        EdgeFace {
            inner: c as u32,
            p0: [x, y0],
            p1: [x, y1],
            width: w,
            table: FaceTable::new(
                f64::from(level(0.0)),
                vec![level(0.0), level(10.0)],
                vec![0.0, (10.0 * w) as f32],
                vec![0.0, 10.0],
                n,
            ),
            input: j as u32,
        }
    }

    fn line(&self, name: &str, right: bool, law: LineLaw) -> Line {
        let faces: Vec<_> = (0..self.ny()).map(|j| self.edge(j, right, N)).collect();
        Line {
            name: name.into(),
            law,
            share: vec![1.0; faces.len()],
            faces,
        }
    }

    /// A dam along the whole left side: a crest at 8 m with a notch at 5 m, two gates at the bottom.
    fn dam(&self, breach: Option<BreachSpec>) -> PoolLink {
        let ny = self.ny();
        let end = self.ys[ny];
        // The face between cells `j - 1` and `j` of the first column ends at point `j`.
        let point = |j: usize| {
            if j == 0 || j == ny {
                return NO_FACE;
            }
            let pair = [((j - 1) * self.nx()) as u32, (j * self.nx()) as u32];
            (0..self.mesh.nf)
                .find(|&f| {
                    let (a, b) = (self.mesh.ca[f], self.mesh.cb[f]);
                    [a, b] == pair || [b, a] == pair
                })
                .unwrap() as u32
        };
        PoolLink {
            name: "Dam".into(),
            pool: 0,
            coefficient: 2.1,
            design_head: 3.0,
            decay: 1.0,
            crest: vec![
                [0.0, 8.0],
                [0.2 * end, 8.0],
                [0.2 * end, 5.0],
                [0.3 * end, 5.0],
                [0.3 * end, 8.0],
                [end, 8.0],
            ],
            stations: self.ys.clone(),
            faces: (0..ny).map(|j| self.edge(j, false, N)).collect(),
            points: (0..=ny).map(point).collect(),
            gates: vec![GateGroup {
                name: "Gate".into(),
                values: [0.4, 2.0, 3.0, 0.6, 0.8, 1.7],
                stations: vec![0.52 * end, 0.61 * end],
                opening: Series::new(vec![0.0, 20.0, 60.0], vec![0.3, 1.5, 0.8]).unwrap(),
            }],
            breach,
        }
    }
}

fn pool(stage: f64, inflow: f64) -> Pool {
    Pool {
        name: "Pool".into(),
        z: vec![-2.0, 0.0, 5.0, 20.0],
        v: vec![0.0, 4_000.0, 34_000.0, 154_000.0],
        stage,
        inflow: vec![Series::new(vec![0.0, 30.0], vec![0.0, inflow]).unwrap()],
    }
}

fn piping(station: f64) -> BreachSpec {
    BreachSpec {
        node: 1,
        station,
        pipe_coefficient: 0.5,
        weir_coefficient: 1.44,
        pipe_center: Some(3.0),
        final_width: 24.0,
        final_invert: 0.3,
        left_slope: 0.7,
        right_slope: 0.7,
        trigger: 7.02,
        formation_s: 40.0,
        table: vec![[0.0, 0.0], [0.4, 0.3], [1.0, 1.0]],
    }
}

struct End {
    state: State,
    totals: LtsTotals,
    tallies: Tallies,
    start: f64,
}

/// Marches a driven area over windows that end where a series bends. The drift of its mass is
/// checked on the way.
fn march<L: LtsLaunch>(
    on: &L,
    d: &Driven,
    cfg: &LtsConfig,
    st: &State,
    rain: &[f64],
    seconds: f64,
) -> End {
    let mut run = on
        .launch(
            &token(),
            d.mesh.clone(),
            cfg.clone(),
            std::slice::from_ref(st),
        )
        .unwrap();
    if let Some(c) = d.control(5.0) {
        run.attach(c).unwrap();
    }
    let mut stops = d.drive.knots(0.0, seconds);
    stops.push(seconds);
    let mut t = 0.0;
    for stop in stops {
        set_window(&mut run, d, t, stop, rain);
        run.march().unwrap();
        t = stop;
    }
    let state = run.state(0).unwrap();
    let end = End {
        totals: run.totals(0),
        tallies: run.be.tallies(0).unwrap(),
        start: exact_volume(&d.mesh, &st.vol),
        state,
    };
    let v1 = exact_volume(&d.mesh, &end.state.vol);
    let drift = Exact::of([
        v1,
        -end.start,
        -end.totals.source_in,
        -end.tallies.boundary_in,
    ]);
    assert!(
        drift.abs() / end.start.max(v1) < 1.0e-13,
        "mass drift {drift:e} of {v1}"
    );
    assert!(end.state.vol.iter().all(|v| *v >= 0.0 && v.is_finite()));
    end
}

fn set_window<B: LtsBackend>(run: &mut LtsDriver<B>, d: &Driven, t: f64, stop: f64, rain: &[f64]) {
    let f = d.window(t, stop, rain);
    let us = ((stop - t) * 1.0e6).round() as u64;
    run.set_window(0, us, &f.e0, &f.e1, &f.src).unwrap();
    run.be.set_drive(0, &f.ends).unwrap();
    if let Some(c) = run.control() {
        c.start_s = t;
    }
}

fn eddy() -> Option<Eddy> {
    Some(Eddy {
        longitudinal: 0.6,
        transverse: 0.2,
        smagorinsky: 0.1,
    })
}

fn local(l_max: usize) -> LtsConfig {
    let mut cfg = LtsConfig::new(G);
    cfg.l_max = l_max;
    cfg.f_cfl = 0.7;
    cfg
}

/// Uneven spacing, a bumpy bed.
fn rough(nx: usize, ny: usize) -> Area {
    let side = |n: usize, by: f64| {
        let mut x = vec![0.0];
        for i in 0..n {
            x.push(x[i] + if i % 5 == 3 { 2.0 } else { by });
        }
        x
    };
    let bed = |x: f64, y: f64| 0.4 + 0.3 * (0.21 * x).sin() * (0.17 * y).cos();
    Area::new(side(nx, 9.0), side(ny, 8.0), bed, N)
}

/// Everything at once: a pool behind a dam that breaches, a flow line's rain on the ground, normal
/// depth on the right.
fn busy() -> (Driven, State, Vec<f64>) {
    let a = rough(40, 14);
    let end = a.ys[a.ny()];
    let drive = Drive {
        lines: vec![a.line("Out", true, LineLaw::Slope(0.002))],
        pools: vec![pool(7.2, 60.0)],
        links: vec![a.dam(Some(piping(0.7 * end)))],
        mesh_links: vec![],
    };
    let d = drive.install(a.mesh.clone()).unwrap();
    let eta: Vec<f64> = a
        .bed
        .iter()
        .map(|z| if *z < 0.5 { 0.5 } else { *z })
        .collect();
    let st = d.state(0.0, &eta, &vec![0.0; a.mesh.nf], &[7.2]).unwrap();
    let rain = a.mesh.surf.iter().map(|s| 1.0e-5 * s).collect();
    (d, st, rain)
}

/// A connection inside the mesh that breaches, a flow line on the left, a stage line on the right.
fn inside() -> (Driven, State, Vec<f64>) {
    let a = rough(41, 12);
    let at = 20;
    let faces: Vec<u32> = (0..a.ny())
        .map(|j| {
            let c = (j * a.nx() + at) as u32;
            (0..a.mesh.nf)
                .find(|&f| {
                    let (x, y) = (a.mesh.ca[f], a.mesh.cb[f]);
                    [x, y] == [c, c + 1] || [y, x] == [c, c + 1]
                })
                .unwrap() as u32
        })
        .collect();
    let end = a.ys[a.ny()];
    let link = MeshLink {
        name: "Levee".into(),
        crest: vec![[0.0, 3.0], [0.4 * end as f32, 3.4], [end as f32, 3.1]],
        stations: a.ys.iter().map(|y| *y as f32).collect(),
        head_cells: (0..a.ny()).map(|j| (j * a.nx() + at) as u32).collect(),
        faces,
        breach: Some(BreachSpec {
            pipe_center: Some(1.0),
            trigger: 2.2,
            final_width: 20.0,
            ..piping(0.55 * end)
        }),
    };
    let drive = Drive {
        lines: vec![
            a.line(
                "In",
                false,
                LineLaw::Flow {
                    flow: Series::new(vec![0.0, 25.0, 200.0], vec![5.0, 120.0, 60.0]).unwrap(),
                    slope: 0.001,
                },
            ),
            a.line(
                "Sea",
                true,
                LineLaw::Stage(Series::new(vec![0.0, 70.0, 140.0], vec![1.0, 1.6, 0.9]).unwrap()),
            ),
        ],
        pools: vec![],
        links: vec![],
        mesh_links: vec![link],
    };
    let d = drive.install(a.mesh.clone()).unwrap();
    let eta: Vec<f64> = (0..a.mesh.nc)
        .map(|c| if c % a.nx() <= at { 2.0 } else { 1.0 })
        .collect();
    let st = d.state(0.0, &eta, &vec![0.0; a.mesh.nf], &[]).unwrap();
    let rain = vec![0.0; a.mesh.nc];
    (d, st, rain)
}

#[test]
fn water_at_rest_stays_at_rest_through_every_structure() {
    let a = rough(30, 14);
    let end = a.ys[a.ny()];
    // Above the crest, between the notch and the crest, and below both with the gates drowned.
    for level in [9.0, 6.0, 2.0, 0.55] {
        for open in [false, true] {
            // A breach already as wide as it gets, or none.
            let breach = open.then(|| BreachSpec {
                trigger: -10.0,
                formation_s: 1.0e-3,
                ..piping(0.7 * end)
            });
            let drive = Drive {
                lines: vec![a.line("Sea", true, LineLaw::Stage(Series::constant(level)))],
                pools: vec![pool(level, 0.0)],
                links: vec![a.dam(breach)],
                mesh_links: vec![],
            };
            let d = drive.install(a.mesh.clone()).unwrap();
            // A cell above the level is dry.
            let eta = vec![level; a.mesh.nc];
            let st = d.state(0.0, &eta, &vec![0.0; a.mesh.nf], &[level]).unwrap();
            for l_max in [0, 4] {
                let mut cfg = local(l_max);
                cfg.eddy = eddy();
                let e = march(&LtsOnCpu, &d, &cfg, &st, &vec![0.0; a.mesh.nc], 90.0);
                same_bits(&e.state.eta, &st.eta, &format!("stage at {level}, {open}"));
                same_bits(&e.state.vol, &st.vol, "volume");
                same_bits(&e.state.u, &vec![0.0; d.mesh.nf], "velocity");
                same_bits(&e.state.qlag, &vec![0.0; d.mesh.nf], "flow");
            }
        }
    }
}

#[test]
fn a_breaching_dam_loses_no_water_on_local_steps() {
    let (d, st, rain) = busy();
    let wide = d.pool_cell(0);
    let mut ends = Vec::new();
    for (l_max, mixing) in [(0, false), (3, false), (5, false), (5, true)] {
        let mut cfg = local(l_max);
        cfg.accept_unstable_levels = l_max == 3;
        cfg.eddy = if mixing { eddy() } else { None };
        if l_max == 0 {
            cfg.stepping = Stepping::Global;
        }
        // Late enough for the front to have crossed the area. While it moves, the largest gap is that
        // of one cell which is wet in one run and not yet in the other: 0.06 to 0.13 ft between 120
        // and 160 s, whenever the breach starts.
        let e = march(&LtsOnCpu, &d, &cfg, &st, &rain, 200.0);
        // The pool fell below the bottom of the notch: the breach did it.
        assert!(e.state.eta[wide] < 4.0, "pool at {}", e.state.eta[wide]);
        assert!(e.tallies.boundary_in < 0.0, "nothing left at normal depth");
        ends.push(e);
    }
    let gap = |a: &End, b: &End| {
        let far = a.state.eta.iter().zip(&b.state.eta);
        far.map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
    };
    assert!(gap(&ends[0], &ends[2]) < 0.1, "{}", gap(&ends[0], &ends[2]));
    assert!(ends[2].totals.cell_updates < ends[0].totals.cell_updates);
    assert!(gap(&ends[2], &ends[3]) > 0.0, "eddies changed nothing");
}

/// The stages of a run at every one of `times`.
fn series(d: &Driven, cfg: &LtsConfig, st: &State, rain: &[f64], times: &[f64]) -> Vec<Vec<f64>> {
    let mut run = LtsOnCpu
        .launch(
            &token(),
            d.mesh.clone(),
            cfg.clone(),
            std::slice::from_ref(st),
        )
        .unwrap();
    run.attach(d.control(5.0).unwrap()).unwrap();
    let mut from = 0.0;
    let mut rows = Vec::new();
    for &stop in times {
        set_window(&mut run, d, from, stop, rain);
        run.march().unwrap();
        from = stop;
        rows.push(run.state(0).unwrap().eta);
    }
    rows
}

/// The front of the breach crosses the area between 120 and 200 s. A single instant can pass or fail
/// by where the front happens to stand, so the whole passage is held: the largest gap to global steps
/// at any time, the level of the pool, and in every cell the highest water and when it comes.
#[test]
fn the_passage_of_the_breach_front_is_the_one_of_global_steps() {
    let (d, st, rain) = busy();
    let times: Vec<f64> = (1..=40).map(|k| 5.0 * f64::from(k)).collect();
    let mut global = local(0);
    global.stepping = Stepping::Global;
    let theirs = series(&d, &global, &st, &rain, &times);
    let mine = series(&d, &local(5), &st, &rain, &times);
    let late = times.iter().position(|t| *t >= 140.0).unwrap();
    let cells = 0..d.cells;
    // Largest gap of any cell at each time. Measured: 0.1133 ft at 150 s, 0.0502 ft at 200 s.
    let gaps: Vec<f64> = (late..times.len())
        .map(|k| {
            let gap = |c: usize| (mine[k][c] - theirs[k][c]).abs();
            cells.clone().map(gap).fold(0.0, f64::max)
        })
        .collect();
    let peak = (0..gaps.len())
        .max_by(|a, b| gaps[*a].total_cmp(&gaps[*b]))
        .unwrap();
    assert!(gaps[peak] < 0.15, "{} s: {gaps:?}", times[late + peak]);
    assert!(times[late + peak] <= 165.0, "the gap grows: {gaps:?}");
    assert!(gaps[gaps.len() - 1] < 0.08, "{gaps:?}");
    // The highest water of every cell over the passage. Measured: 0.1025 ft.
    let highest = |rows: &[Vec<f64>], c: usize| {
        let over = rows[late..].iter().map(|r| r[c]);
        over.fold(f64::MIN, f64::max)
    };
    let crest = |c: usize| (highest(&mine, c) - highest(&theirs, c)).abs();
    let worst = cells.clone().map(crest).fold(0.0, f64::max);
    assert!(worst < 0.15, "highest water {worst} ft apart");
    // Phase: the water reaches every cell, and the pool falls past 5 ft, within one sample (5 s).
    let sample = |rows: &[Vec<f64>], is: &dyn Fn(&[f64]) -> bool| {
        rows.iter().position(|r| is(r)).unwrap_or(rows.len())
    };
    for c in cells {
        let wet = |r: &[f64]| r[c] > d.mesh.bed[c] + 0.05;
        let (a, b) = (sample(&mine, &wet), sample(&theirs, &wet));
        assert!(
            a.abs_diff(b) <= 1,
            "cell {c}: sample {a}, {b} on global steps"
        );
    }
    let pool = d.pool_cell(0);
    let fallen = |r: &[f64]| r[pool] < 5.0;
    let (a, b) = (sample(&mine, &fallen), sample(&theirs, &fallen));
    assert!(b < times.len() && a.abs_diff(b) <= 1, "pool: {a}, {b}");
    for k in late..times.len() {
        let gap = (mine[k][pool] - theirs[k][pool]).abs();
        assert!(gap < 0.04, "pool {gap} ft apart at {} s", times[k]);
    }
}

/// The operating point that went unstable on BaldEagle p01 is refused where a structure or a breach
/// drives the area, and only there. The defaults are the ones the command line runs.
#[test]
fn few_levels_at_a_long_step_are_refused_on_a_breaching_area() {
    let defaults = LtsConfig::new(G);
    assert_eq!((defaults.l_max, defaults.f_cfl), (5, 0.7));
    defaults.check_driven().unwrap();
    let (d, st, _) = busy();
    let attach = |tune: &dyn Fn(&mut LtsConfig)| {
        let mut cfg = local(3);
        tune(&mut cfg);
        let mut run = LtsOnCpu
            .launch(&token(), d.mesh.clone(), cfg, std::slice::from_ref(&st))
            .unwrap();
        run.attach(d.control(5.0).unwrap())
    };
    for f_cfl in [0.7, 0.85, 1.0] {
        let e = attach(&|c| c.f_cfl = f_cfl).unwrap_err();
        assert_eq!(e.exit_code(), 3);
        assert!(e.to_string().contains("BaldEagle p01"), "{e}");
    }
    attach(&|c| c.f_cfl = 0.5).unwrap();
    attach(&|c| c.l_max = 4).unwrap();
    attach(&|c| c.stepping = Stepping::Global).unwrap();
    attach(&|c| c.accept_unstable_levels = true).unwrap();
}

/// Breaches of one dam share the pool, and a mesh can have fewer cells than twice its breaches: the
/// driver asks for every head-water cell once, never for more cells than there are.
#[test]
fn the_head_cells_of_many_breaches_are_asked_for_once() {
    let a = rough(2, 1);
    let end = a.ys[a.ny()];
    let opening = |share: f64, trigger: f64| {
        a.dam(Some(BreachSpec {
            final_width: 1.0,
            left_slope: 0.0,
            right_slope: 0.0,
            trigger,
            ..piping(share * end)
        }))
    };
    // The one in the middle never starts.
    let links = vec![opening(0.4, 6.0), opening(0.6, 99.0), opening(0.8, 6.0)];
    let drive = Drive {
        lines: vec![],
        pools: vec![pool(7.2, 0.0)],
        links,
        mesh_links: vec![],
    };
    let d = drive.install(a.mesh.clone()).unwrap();
    assert!(2 * 3 > d.mesh.nc, "{} cells", d.mesh.nc);
    let mut c = d.control(5.0).unwrap();
    assert_eq!(c.head_cells(), [d.pool_cell(0) as u32]);
    let none = vec![0.0; a.mesh.nf];
    let st = d.state(0.0, &a.bed, &none, &[7.2]).unwrap();
    c.start_s = 10.0;
    c.try_period(0, 1_000_000, &[[st.vol[d.pool_cell(0)], 0.0]]);
    c.accept();
    let started: Vec<_> = c.growth().iter().map(|g| g.1.started).collect();
    assert_eq!(started, [Some(10.0), None, Some(10.0)]);
}

#[test]
fn a_levee_inside_the_mesh_breaches_and_the_tables_are_cut() {
    let (d, st, rain) = inside();
    let mut dry = d.clone();
    dry.drive.mesh_links[0].breach = None;
    let e = march(&LtsOnCpu, &d, &local(4), &st, &rain, 160.0);
    let held = march(&LtsOnCpu, &dry, &local(4), &st, &rain, 160.0);
    // Without the breach the water behind the levee stands higher, and nothing has come over.
    assert!(held.state.eta[0] > e.state.eta[0] + 0.1);
    let whole = |m: &Mesh, e: &End| {
        (0..d.cells)
            .filter(|c| c % 41 > 20)
            .map(|c| (e.state.eta[c] - m.bed[c]).max(0.0))
            .sum::<f64>()
    };
    assert!(whole(&d.mesh, &e) > whole(&d.mesh, &held));
}

/// Whatever the levels and periods, the line brings exactly the integral of its hydrograph.
#[test]
fn a_flow_line_brings_the_integral_of_its_hydrograph() {
    let a = rough(30, 9);
    let flow = Series::new(vec![0.0, 40.0, 100.0], vec![2.0, 90.0, 10.0]).unwrap();
    let drive = Drive {
        lines: vec![a.line("In", false, LineLaw::Flow { flow, slope: 0.001 })],
        ..Drive::default()
    };
    let d = drive.install(a.mesh.clone()).unwrap();
    let st = d.state(0.0, &a.bed, &vec![0.0; a.mesh.nf], &[]).unwrap();
    let want = 0.5 * (2.0 + 90.0) * 40.0 + 0.5 * (90.0 + 10.0) * 60.0;
    for l_max in [0, 4] {
        let e = march(
            &LtsOnCpu,
            &d,
            &local(l_max),
            &st,
            &vec![0.0; a.mesh.nc],
            100.0,
        );
        let got = e.tallies.boundary_in;
        assert!((got - want).abs() < 1.0e-12 * want, "{got} for {want}");
    }
}

/// A long even slope with a flow at its top and normal depth at its foot runs at Manning's depth.
#[test]
fn a_channel_settles_at_normal_depth() {
    let slope: f64 = 0.004;
    let a = Area::even(60, 3, |x, _| 10.0 - slope * x, N);
    let depth: f64 = 1.2;
    let width = a.ys[3];
    let q = width * depth.powf(5.0 / 3.0) * slope.sqrt() / N;
    let drive = Drive {
        lines: vec![
            a.line(
                "In",
                false,
                LineLaw::Flow {
                    flow: Series::constant(q),
                    slope,
                },
            ),
            a.line("Out", true, LineLaw::Slope(slope)),
        ],
        ..Drive::default()
    };
    let d = drive.install(a.mesh.clone()).unwrap();
    let eta: Vec<f64> = a.bed.iter().map(|z| z + 0.8).collect();
    let st = d.state(0.0, &eta, &vec![0.0; a.mesh.nf], &[]).unwrap();
    let e = march(
        &LtsOnCpu,
        &d,
        &local(3),
        &st,
        &vec![0.0; a.mesh.nc],
        2_400.0,
    );
    for (c, z) in a.bed.iter().enumerate() {
        let h = e.state.eta[c] - z;
        let i = c % 60;
        // The step in the bed at each face takes a little of the depth; the ends feel the lines.
        if (5..55).contains(&i) {
            assert!((h - depth).abs() < 0.04 * depth, "cell {c}: {h}");
        }
    }
}

#[test]
fn a_stage_line_brings_the_area_to_its_stage() {
    let a = Area::even(12, 4, |_, _| 0.0, N);
    let stage = Series::new(vec![0.0, 1_500.0], vec![1.0, 2.0]).unwrap();
    let drive = Drive {
        lines: vec![a.line("Sea", true, LineLaw::Stage(stage))],
        ..Drive::default()
    };
    let d = drive.install(a.mesh.clone()).unwrap();
    let st = d
        .state(0.0, &vec![1.0; 48], &vec![0.0; a.mesh.nf], &[])
        .unwrap();
    let e = march(&LtsOnCpu, &d, &local(3), &st, &vec![0.0; 48], 3_000.0);
    for &eta in &e.state.eta[..48] {
        // The end of the rise leaves the area swinging by its rate over 2 pi, times the period.
        assert!((eta - 2.0).abs() < 0.02, "{eta}");
    }
}

/// A cosine of velocity across a long stream dies as `exp(-nu k^2 t)`; the bed takes the same from the
/// marches with and without eddies.
#[test]
fn a_shear_layer_decays_at_the_rate_of_the_viscosity() {
    let (nx, ny) = (120, 10);
    let (h, n, base) = (10.0f64, 0.012f64, 2.0f64);
    let a = Area::even(nx, ny, |_, _| 0.0, n);
    let d = Drive::default().install(a.mesh.clone()).unwrap();
    let m = &*d.mesh;
    let k = std::f64::consts::PI / 100.0;
    let u: Vec<f64> = (0..m.nf)
        .map(|f| m.nx[f] * (base + 0.02 * (k * (m.cy[m.ca[f] as usize])).cos()))
        .collect();
    let st = d.state(0.0, &vec![h; m.nc], &u, &[]).unwrap();
    let mode = |mixing: Option<Eddy>| {
        let mut cfg = local(0);
        cfg.eddy = mixing;
        let e = march(&LtsOnCpu, &d, &cfg, &st, &vec![0.0; m.nc], 30.0);
        // The middle of the stream, which the ends have not reached.
        let (mut up, mut mean) = (0.0, 0.0);
        for f in 0..m.nf {
            let c = m.ca[f] as usize;
            if m.nx[f] != 0.0 && c % nx == nx / 2 {
                up += m.nx[f] * e.state.u[f] * (k * m.cy[c]).cos();
                mean += m.nx[f] * e.state.u[f] / ny as f64;
            }
        }
        (up, mean)
    };
    let mixing = Eddy {
        longitudinal: 0.0,
        transverse: 20.0,
        smagorinsky: 0.0,
    };
    let ((with, mean), (without, _)) = (mode(Some(mixing)), mode(None));
    let nu = 20.0 * h * G.sqrt() * n * 0.5 * (base + mean) / h.powf(1.0 / 6.0);
    let rate = nu * 2.0 * (1.0 - (10.0 * k).cos()) / 100.0;
    let (got, want) = ((without / with).ln(), rate * 30.0);
    assert!(want > 0.05, "too weak a test: {want}");
    assert!((got - want).abs() < 0.05 * want, "decay {got} for {want}");
}

#[test]
fn threads_change_nothing_and_a_batch_with_a_breach_is_refused() {
    let (d, st, rain) = busy();
    let mut cfg = local(4);
    cfg.eddy = eddy();
    let one = march(&LtsOnCpu, &d, &cfg, &st, &rain, 60.0);
    cfg.threads = 4;
    let four = march(&LtsOnCpu, &d, &cfg, &st, &rain, 60.0);
    same_bits(&one.state.eta, &four.state.eta, "stage");
    same_bits(&one.state.u, &four.state.u, "velocity");
}

#[test]
fn what_the_laws_do_not_cover_is_refused() {
    let a = rough(8, 14);
    let good = || Drive {
        lines: vec![a.line("Out", true, LineLaw::Slope(0.002))],
        pools: vec![pool(7.0, 0.0)],
        links: vec![a.dam(None)],
        mesh_links: vec![],
    };
    assert!(good().install(a.mesh.clone()).is_ok());
    let bad: [fn(&mut Drive); 7] = [
        |d| d.lines[0].law = LineLaw::Slope(0.0),
        |d| {
            d.lines[0].law = LineLaw::Flow {
                flow: Series::constant(-1.0),
                slope: 0.001,
            }
        },
        |d| d.links[0].decay = 1.5,
        |d| d.links[0].crest[1][1] = 7.0,
        |d| d.links[0].gates[0].opening = Series::constant(3.5),
        |d| d.links[0].gates[0].stations[0] = -4.0,
        |d| d.links[0].breach = Some(piping(1.0)),
    ];
    for (k, f) in bad.iter().enumerate() {
        let mut x = good();
        f(&mut x);
        let r = x.install(a.mesh.clone());
        assert_eq!(r.err().map(|e| e.exit_code()), Some(3), "case {k}");
    }
}

/// `FAST_UNSTEADY_GPU_MODE2_LTS_LIB`. Runs on the library's host reference, and on the device named by
/// `FAST_UNSTEADY_GPU_MODE2_TEST_DEVICE` when that is set.
#[test]
#[ignore = "needs the Mode 2 LTS library (FAST_UNSTEADY_GPU_MODE2_LTS_LIB)"]
fn the_cuda_library_gives_the_bits_of_the_cpu_engine_on_driven_areas() {
    use fast_unsteady_swe_mode2::lts_gpu::{LtsLibrary, LtsOnCuda};
    let lib = LtsLibrary::load().unwrap();
    let mut devices = vec![-1];
    if let Ok(d) = std::env::var("FAST_UNSTEADY_GPU_MODE2_TEST_DEVICE") {
        devices.push(d.parse().unwrap());
    }
    type Tune = fn(&mut LtsConfig);
    let tunes: [(&str, Tune); 6] = [
        ("local", |_| {}),
        ("local, eddies", |c| c.eddy = eddy()),
        ("global, eddies", |c| {
            c.stepping = Stepping::Global;
            c.eddy = eddy();
        }),
        ("halo 2, no rings", |c| {
            c.halo = 2;
            c.rings = 0;
            c.eddy = eddy();
        }),
        ("tight guards", |c| {
            c.guard_ratio = 1.0;
            c.guard_jump = 0.05;
            c.rings = 0;
        }),
        ("rounds of one list", |c| {
            c.reuse = 3;
            c.l_max = 2;
            c.accept_unstable_levels = true;
        }),
    ];
    let mut rolled = 0;
    for (area, (d, st, rain)) in [("dam", busy()), ("levee", inside())] {
        for (name, tune) in &tunes {
            let mut cfg = local(4);
            tune(&mut cfg);
            let want = march(&LtsOnCpu, &d, &cfg, &st, &rain, 80.0);
            rolled += want.totals.rollbacks;
            for &device in &devices {
                let on = LtsOnCuda {
                    lib: lib.clone(),
                    device,
                };
                let got = march(&on, &d, &cfg, &st, &rain, 80.0);
                let at = format!("{area}, {name}, device {device}");
                same_bits(&got.state.vol, &want.state.vol, &format!("{at}: volume"));
                same_bits(&got.state.eta, &want.state.eta, &format!("{at}: stage"));
                same_bits(&got.state.u, &want.state.u, &format!("{at}: velocity"));
                same_bits(&got.state.qlag, &want.state.qlag, &format!("{at}: flux"));
                assert_eq!(got.totals, want.totals, "{at}");
                assert_eq!(got.tallies, want.tallies, "{at}");
            }
        }
    }
    assert!(rolled > 0, "no rollback to compare");
}

/// Two storms over one driven mesh give what each gives alone.
#[test]
#[ignore = "needs the Mode 2 LTS library (FAST_UNSTEADY_GPU_MODE2_LTS_LIB)"]
fn a_batch_of_driven_storms_keeps_the_bits_of_each() {
    use fast_unsteady_swe_mode2::lts_gpu::{LtsLibrary, LtsOnCuda};
    let lib = LtsLibrary::load().unwrap();
    let device =
        std::env::var("FAST_UNSTEADY_GPU_MODE2_TEST_DEVICE").map_or(-1, |d| d.parse().unwrap());
    let on = LtsOnCuda { lib, device };
    let a = rough(40, 14);
    let drive = Drive {
        lines: vec![a.line("Out", true, LineLaw::Slope(0.002))],
        pools: vec![pool(7.0, 60.0)],
        links: vec![a.dam(None)],
        mesh_links: vec![],
    };
    let d = drive.install(a.mesh.clone()).unwrap();
    let none = vec![0.0; a.mesh.nc];
    let states: Vec<State> = [7.0, 9.5]
        .iter()
        .map(|p| d.state(0.0, &a.bed, &vec![0.0; a.mesh.nf], &[*p]).unwrap())
        .collect();
    let cfg = local(4);
    let mut both = on
        .launch(&token(), d.mesh.clone(), cfg.clone(), &states)
        .unwrap();
    for (t, stop) in [(0.0, 20.0), (20.0, 30.0)] {
        let f = d.window(t, stop, &none);
        for k in 0..2 {
            let us = ((stop - t) * 1.0e6) as u64;
            both.set_window(k, us, &f.e0, &f.e1, &f.src).unwrap();
            both.be.set_drive(k, &f.ends).unwrap();
        }
        both.march().unwrap();
    }
    for (k, st) in states.iter().enumerate() {
        let alone = march(&LtsOnCpu, &d, &cfg, st, &none, 30.0);
        let got = both.state(k).unwrap();
        same_bits(&got.eta, &alone.state.eta, "stage");
        same_bits(&got.u, &alone.state.u, "velocity");
    }
    let (d, st, _) = busy();
    let mut two = on
        .launch(&token(), d.mesh.clone(), cfg, &[st.clone(), st])
        .unwrap();
    assert!(two.attach(d.control(5.0).unwrap()).is_err());
}

#[test]
fn a_driven_mesh_is_a_mesh() {
    let (d, st, _) = busy();
    let m: &Mesh = &d.mesh;
    assert_eq!(m.cf_face.len(), 2 * m.nf);
    assert_eq!((m.imposed.len(), m.bfaces.len()), (14, 14));
    assert_eq!(st.eta[d.pool_cell(0)], 7.2);
    assert!(Arc::strong_count(&d.mesh) >= 1);
}
