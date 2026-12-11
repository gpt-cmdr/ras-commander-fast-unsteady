//! A small synthetic model for unit tests that need a real `Engine` or `Assembler` without a
//! plan HDF.

use crate::model::Model;
use crate::network::EndKind;
use fast_unsteady_linalg::hec_skyline::{SkylineProfile, SkylineSystem};

/// A one-reach, two-node trapezoid channel (flow hydrograph upstream, normal depth
/// downstream), small enough to step in a unit test. `qtol` of zero never converges.
pub(crate) fn trapezoid_model(max_iter: u32, qtol: f32) -> Model {
    use crate::boundary::{Boundaries, FlowHydrograph, NormalDepth};
    use crate::htab::{BIG, XsScalars, XsTable, col};
    use crate::initial::{IcSource, InitialState};
    use crate::model::ExternalBc;
    use crate::network::{Network, Reach};
    use crate::params::{FrictionMethod, Params};
    // Bed at 100 ft, 50 ft bottom width, 2H:1V banks, n = 0.035; row 0 is the invert row and
    // row k >= 1 the depth 0.5 + (k - 1) ft.
    let mut rows = vec![[0.0; col::N]];
    for k in 0..14 {
        let d = 0.5 + k as f32;
        let area = d * (50.0 + 2.0 * d);
        let radius = area / (50.0 + 2.0 * d * 5.0f32.sqrt());
        let mut row = [0.0; col::N];
        row[col::ELEV] = 100.0 + d;
        row[col::AREA_CH] = area;
        row[col::CONV_CH] = 1.486 / 0.035 * area * radius.powf(2.0 / 3.0);
        row[col::TOP_WIDTH] = 50.0 + 4.0 * d;
        row[col::ALPHA] = 1.0;
        rows.push(row);
    }
    let table = |xs| {
        XsTable::new(
            &rows,
            XsScalars {
                zstrt: 100.5,
                zinc: 1.0,
                zmn: 100.01,
                elv: 200.0,
                z_ob_store: 200.0,
                pilot_top: BIG,
                slot_elev: BIG,
            },
            xs,
        )
        .unwrap()
    };
    let profile = SkylineProfile::from_preprocessor(
        4,
        &[1, 3, 7, 13],
        &[0, 1, 2, 3],
        &[0, 1, 2, 3],
        &[3, 2, 1, 0],
        &[1, 1, 1, 1],
        &[1, 1],
        &[],
    )
    .unwrap();
    let start = fast_unsteady_results::time::parse_datetime("01Jan2000 00:00:00").unwrap();
    Model {
        params: Params {
            theta: 1.0,
            theta_warmup: 1.0,
            max_iter,
            max_iter_without_improvement: 0,
            ztol: 0.01,
            qtol,
            zsatol: 0.01,
            dz_abort: 10.0,
            warmup_steps: 0,
            warmup_dt_s: 60.0,
            dt_s: 60.0,
            dt_whole_s: 60,
            output_whole_s: 60,
            gravity: 32.174,
            friction: FrictionMethod::AverageConveyance,
            write_warmup: false,
            pardiso: false,
            cores: 1,
        },
        lpi: None,
        net: Network {
            nodes: 2,
            reaches: vec![Reach {
                first: 0,
                last: 1,
                upstream: EndKind::External,
                downstream: EndKind::External,
            }],
            row_z: vec![2, 4],
            nrow: 4,
            storage_attachments: Vec::new(),
        },
        tables: vec![table(0), table(1)],
        inline_overflows: Vec::new(),
        bridges: Default::default(),
        len_ch: vec![1000.0; 2],
        len_ob: vec![1000.0; 2],
        unsteady_losses: None,
        bc: Boundaries {
            flow: vec![FlowHydrograph {
                name: "upstream".into(),
                node: 0,
                t_days: vec![0.0, 1.0],
                q: vec![200.0, 200.0],
                interval_s: 86400.0,
                critical: None,
            }],
            normal_depth: vec![NormalDepth {
                name: "downstream".into(),
                node: 1,
                slope: 0.0004,
                sqrt_slope: 0.02,
            }],
            ..Default::default()
        },
        lateral_inflow: Vec::new(),
        storage: Vec::new(),
        storage_weirs: Vec::new(),
        pump: None,
        lateral_weir: None,
        additional_lateral_weirs: Vec::new(),
        lateral_rules: None,
        initial_pool_spill: 0.0,
        initial_inline_gate_flow: None,
        mesh_laterals: Vec::new(),
        mesh_lateral_stability: 1.0,
        bc_up: vec![Some(ExternalBc::Flow(0))],
        bc_down: vec![Some(ExternalBc::NormalDepth(0))],
        system: SkylineSystem::new(profile.clone()),
        profile,
        ic: InitialState {
            z: vec![105.1, 105.0],
            q: vec![200.0, 200.0],
            source: IcSource::Computed,
            flows_match_oracle: None,
        },
        restart: None,
        steady: None,
        steady_state: Default::default(),
        xs: vec![
            ["R".into(), "r".into(), "2".into(), "".into()],
            ["R".into(), "r".into(), "1".into(), "".into()],
        ],
        sim_start: start,
        sim_end: start,
        steps: 1,
        out_stride: 1,
        outputs: Default::default(),
    }
}
