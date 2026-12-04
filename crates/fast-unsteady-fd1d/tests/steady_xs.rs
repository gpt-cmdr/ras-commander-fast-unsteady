//! Steady exact-geometry hydraulics and standard step against numbers from our own native
//! HEC-RAS 7.0.2 run of JunctionHydraulics p04 (`JunctionHydraulics.ic.o04`, initial profile).
//! The geometry is cross sections 101 and 100 of reach Upper as written to the execution sidecar.

#![allow(clippy::excessive_precision)]

use fast_unsteady_fd1d::steady::XGeometry;
use fast_unsteady_fd1d::steady::section_hydraulics::XsSteady;
use fast_unsteady_fd1d::steady::step::{SteadyCtx, SteadyState, StepOpts};

const X: &str = r"HEC-RAS 7.0.2 October 2026
Section - River Reach Data
NODE   1Upper           101          550     500     450       0                          -0.061            0.96
       1       F
       8
     110   94.53  120.37   84.53  203.31   82.53  217.71   74.53  246.51   75.53
  260.91   83.53  374.96   85.53  385.33   95.53
Section - XS Manning's/Roughness Data
       4       F       F       0
     110     .06  203.31    .035  260.91     .05  385.33     .05
                                       F       F  203.31  260.91       F       F      .1      .3                
       0       0       F
       0       F
   75.03       1      20
NODE   1Upper           100          500     500     500       0                           0.105           0.831
       1       F
       8
     110    93.3     120    83.3     200    81.3     210    73.3     230    74.3
     240    82.3     350    84.3     360    94.3
Section - XS Manning's/Roughness Data
       3       F       F       0
     110     .06     200    .035     240     .05
                                       F       F     200     240       F       F      .1      .3                
       0       0       F
       0       F
    73.8       1      20
";

fn bits(name: &str, ours: f32, native: f32) {
    assert_eq!(
        ours.to_bits(),
        native.to_bits(),
        "{name}: ours {ours:e}, native {native:e}"
    );
}

#[test]
fn hydraulics_and_step_bitwise() {
    let g = XGeometry::parse(X).unwrap();
    assert_eq!(g.nodes.len(), 2);
    let xs: Vec<XsSteady> = g.nodes.iter().map(XsSteady::new).collect();
    let grav = 32.174_049f32;
    // Native initial stage at 101 and its steady output.
    let h = xs[0].hydraulics_at(79.576_355, 505.0, grav);
    bits("area", h.a[0], 168.589_87);
    bits("wetted perimeter", h.p[0], 47.540_398);
    bits("conveyance", h.k[0], 16_644.523);
    bits("top width", h.top_width, 45.166_885);
    bits("velocity head", h.vh, 0.139_438_94);
    bits("energy", h.eg, 79.715_8);
    // One standard step from the native stage at 100 to 101 reproduces the native stage.
    let ctx = SteadyCtx {
        g: grav,
        tol: 0.01,
        max_iter: 20,
        friction: 2,
    };
    let dn = xs[1].hydraulics_at(78.930_64, 505.0, grav);
    // Native seed: the average friction slope of the previous step (100 from 99).
    let mut st = SteadyState::with_prev_sf(f32::from_bits(994_828_995));
    let r = ctx
        .step(&mut st, &xs[0], 505.0, &dn, StepOpts::default())
        .unwrap();
    bits("stage", r.hyd.ws, 79.576_355);
    assert_eq!(r.iterations, 3);
}
