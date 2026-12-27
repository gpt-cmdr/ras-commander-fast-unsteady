//! The independently solved native placeholder reach in an all-2D plan.

use crate::{
    Refusal,
    boundary::{Boundaries, FlowHydrograph, NormalDepth},
    engine::Engine,
    htab::{XsScalars, XsTable, col},
    initial::{IcSource, InitialState},
    model::{ExternalBc, Model},
    network::{EndKind, Network, Reach},
    params::Params,
    steady::{SteadyModel, ic},
};
use fast_unsteady_bundle::{Bundle, hdf::Value, ruleset::RuleSet};
use fast_unsteady_linalg::hec_skyline::{SkylineProfile, SkylineSystem};
use fast_unsteady_results::time;

const PREP: &str = "Geometry/GeomPreprocess";
const TABLES: &str = "Geometry/Cross Sections/Property Tables";
const SECTION_COUNT: usize = 2;
/// The engine solves the placeholder with this normal-depth slope for both the
/// computed initial profile and the downstream boundary. The sidecar's authored
/// slopes do not reach it: a derived Linux 7.0.1 run with both set to 0.005
/// reproduced the 0.001 run's per-section errors bitwise.
const PLACEHOLDER_SLOPE: f32 = 0.0001;
const REACH_ROWS: usize = 2 * SECTION_COUNT;

/// Reproduce the accepted 1D stage corrections that the native header includes
/// for an all-2D plan with a single independent placeholder reach.
pub fn maximum_placeholder_wsel_error(
    bundle: &Bundle,
    main_steps: usize,
) -> Result<Option<f32>, Refusal> {
    let Some(model) = placeholder_model(bundle, main_steps)? else {
        return Ok(None);
    };
    let mut engine = Engine::new(&model);
    let p = &model.params;
    let comp = f64::from(p.dt_s);
    // The per-section maxima start at the time-zero record, the last warm-up solve.
    let mut maximum = 0.0_f32;
    for _ in 0..p.warmup_steps {
        maximum = engine.step(p.warmup_dt_s, p.theta_warmup, 0.0)?.zerr;
    }
    let mut hour = 0.0_f64;
    for _ in 0..main_steps {
        hour += comp / 3600.0;
        maximum = maximum.max(engine.step(p.dt_s, p.theta, hour as f32)?.zerr);
    }
    Ok(Some(maximum))
}

/// Build the independent placeholder-reach model, or `None` when the plan
/// does not carry the native two-section placeholder.
pub fn placeholder_model(bundle: &Bundle, main_steps: usize) -> Result<Option<Model>, Refusal> {
    let h = &bundle.h5;
    let s = &bundle.summary;
    if s.cross_sections != 0
        || s.units_system != "US Customary"
        || s.plan_parameters.get("2D Only").and_then(Value::as_text) != Some("True")
    {
        return Ok(None);
    }
    let read_i32 =
        |group: &str, name: &str| h.i32_array(&format!("{PREP}/{group}/{name}")).map(|r| r.1);
    let reach_field = |name| read_i32("Reach Connections", name);
    let sky = |name| read_i32("Skyline", name);
    if reach_field("ICSU")? != [1]
        || reach_field("ICSD")? != [SECTION_COUNT as i32]
        || reach_field("IUSTYP")? != [0]
        || reach_field("IDSTYP")? != [0]
        || sky("IROWZ")? != [2, 4]
    {
        return Ok(None);
    }
    let section_nodes = read_i32("NODE2ICS", "ICS2NODE")?;
    let ids = h.compound_strings(
        &format!("{PREP}/Node Info/Node Attributes"),
        &["River", "Reach", "Station", "Name", "Type"],
    )?;
    let [up_id, down_id, remaining @ ..] = section_nodes.as_slice() else {
        return Ok(None);
    };
    let node_id = |&id| usize::try_from(id).ok().and_then(|i| i.checked_sub(1));
    let Some((up, down)) = node_id(up_id)
        .and_then(|i| ids.get(i))
        .zip(node_id(down_id).and_then(|i| ids.get(i)))
    else {
        return Ok(None);
    };
    if up_id == down_id
        || remaining.iter().any(|&id| id != 0)
        || [up, down]
            .into_iter()
            .any(|id| id[0] != "Fake River" || id[1] != "Fake Reach" || id[4] != "Cross Section")
    {
        return Ok(None);
    }

    let (idia, left, high, right) = (sky("IDIA")?, sky("ILEFT")?, sky("IHIGH")?, sky("IRIGHT")?);
    let (rw, idx, sp) = (sky("ICSPRW")?, sky("ICIDX")?, sky("ICSP")?);
    let profile_of = |n| {
        SkylineProfile::from_preprocessor(
            n,
            &idia[..n],
            &left[..n],
            &high[..n],
            &right[..n],
            &rw[..n],
            &idx,
            &sp,
        )
        .map_err(|e| Refusal::invalid(e.to_string()))
    };
    if idia.len() < REACH_ROWS || [left.len(), high.len(), right.len(), rw.len()] != [idia.len(); 4]
    {
        return Err(Refusal::invalid("inconsistent placeholder skyline lengths"));
    }
    let full = profile_of(idia.len())?;
    let nrow = h
        .attrs(&format!("{PREP}/Skyline"))?
        .get("NROW")
        .and_then(Value::as_i64);
    if nrow != Some(full.n() as i64) {
        return Err(Refusal::invalid(
            "placeholder skyline NROW differs from its arrays",
        ));
    }
    // Native solves the 1D system only when it holds rows beyond the placeholder reach,
    // such as a storage-area row. A placeholder-only system reports zero error.
    if full.n() == REACH_ROWS {
        return Ok(None);
    }
    if (1..=REACH_ROWS).any(|i| {
        (REACH_ROWS + 1..=full.n())
            .any(|j| full.index(i, j).is_some() || full.index(j, i).is_some())
    }) {
        return Ok(None);
    }
    let profile = profile_of(REACH_ROWS)?;
    let net = Network {
        nodes: SECTION_COUNT,
        reaches: vec![Reach {
            first: 0,
            last: SECTION_COUNT - 1,
            upstream: EndKind::External,
            downstream: EndKind::External,
        }],
        upstream_mesh: false,
        downstream_mesh: false,
        mesh_end_stage: None,
        mesh_pools: false,
        row_z: vec![2, 4],
        nrow: REACH_ROWS,
        storage_attachments: Vec::new(),
    };
    let comp = time::parse_interval(&s.plan.computation_interval)?;
    let out = time::parse_interval(&s.plan.output_interval)?;
    let params = Params::from_plan(&s.plan_parameters, comp, out)?;
    let sim_start = time::parse_datetime(&s.plan.simulation_start)?;
    let sim_end = time::parse_datetime(&s.plan.simulation_end)?;
    if comp <= 0
        || sim_end < sim_start
        || params.pardiso
        || main_steps > ((sim_end - sim_start) / comp) as usize
    {
        return Ok(None);
    }
    if h.attrs("Event Conditions/Unsteady/Initial Conditions")?
        .get("Startup Mode")
        .and_then(Value::as_text)
        != Some("Computed")
    {
        return Ok(None);
    }
    let path = &s.boundary_sidecar.path;
    let text = std::fs::read_to_string(path)
        .map_err(|e| Refusal::invalid(format!("{}: {e}", path.display())))?;
    if crate::lpi::Lpi::from_text(&text)?.is_some() {
        return Ok(None);
    }
    let Some(bc) = placeholder_boundaries(&text, up, down, main_steps as f64 * comp as f64)? else {
        return Ok(None);
    };
    let (ic_bounds, ic_ratings) = ic::read_network_boundaries(&text, &net)?;
    if !matches!(ic_bounds.as_slice(), [ic::IcBoundary::NormalDepth { .. }]) {
        return Ok(None);
    }
    let ic_bounds = [ic::IcBoundary::NormalDepth {
        slope: PLACEHOLDER_SLOPE,
    }];
    let stations = [up[2].clone(), down[2].clone()];
    let allow_zero_pilot = s.ruleset == Some(RuleSet::Hecras66);
    let steady = SteadyModel::build(
        &s.execution_sidecar.path,
        &net,
        &stations,
        &params,
        allow_zero_pilot,
    )?;
    if !steady.geom.junctions.is_empty() || steady.geom.nodes.iter().any(|node| node.reach != up[1])
    {
        return Ok(None);
    }
    let Some(initial_flow) = placeholder_initial_flow(&text, *up_id, bc.flow[0].at_hours(0.0))?
    else {
        return Ok(None);
    };
    let q = vec![initial_flow; SECTION_COUNT];
    let start = ic::compute(
        &steady.ctx,
        &steady.geom,
        &steady.xs,
        &net,
        &q,
        &ic_bounds,
        &ic_ratings,
    )?;
    let xprop = |name| -> Result<Vec<f32>, Refusal> {
        let values = h.f32_array(&format!("{PREP}/XSEC Properties/{name}"))?.1;
        if values.len() != SECTION_COUNT {
            return Err(Refusal::invalid(format!(
                "invalid placeholder XSEC Properties/{name} length"
            )));
        }
        Ok(values)
    };
    let (zstrt, zinc, zmn) = (xprop("ZSTRT")?, xprop("ZINC")?, xprop("ZMN")?);
    let (elv, zob) = (xprop("ELV")?, xprop("Z_OB_Store")?);
    let (pilot, slot) = (
        xprop("Top of Pilot Channel")?,
        xprop("Priessman Elevation")?,
    );
    let (shape, info) = h.i32_array(&format!("{TABLES}/XSEC Info"))?;
    let (vshape, values) = h.f32_array(&format!("{TABLES}/XSEC Value"))?;
    if shape != [SECTION_COUNT as u64, 3] || vshape.get(1) != Some(&(col::N as u64)) {
        return Err(Refusal::invalid(
            "invalid placeholder property-table dimensions",
        ));
    }
    let rows = values.as_chunks::<{ col::N }>().0;
    let mut tables = Vec::with_capacity(SECTION_COUNT);
    for i in 0..SECTION_COUNT {
        let first =
            usize::try_from(info[i * 3]).map_err(|_| Refusal::invalid("negative XSEC offset"))?;
        let count = usize::try_from(info[i * 3 + 1])
            .map_err(|_| Refusal::invalid("negative XSEC count"))?;
        let rows = first
            .checked_add(count)
            .and_then(|end| rows.get(first..end))
            .ok_or_else(|| Refusal::invalid("placeholder XSEC rows outside the table"))?;
        tables.push(XsTable::new(
            rows,
            XsScalars {
                zstrt: zstrt[i],
                zinc: zinc[i],
                zmn: zmn[i],
                elv: elv[i],
                z_ob_store: zob[i],
                pilot_top: pilot[i],
                slot_elev: slot[i],
            },
            i,
        )?);
    }
    let model = Model {
        params,
        lpi: None,
        net,
        tables,
        inline_overflows: Vec::new(),
        bridges: Default::default(),
        routing: None,
        bridge_curve_memory: false,
        len_ch: xprop("SLGCH")?,
        len_ob: xprop("SLGV")?,
        // The placeholder reach was qualified without unsteady contraction/expansion terms.
        unsteady_losses: None,
        minor_losses: None,
        bc,
        lateral_inflow: Vec::new(),
        storage: Vec::new(),
        storage_weirs: Vec::new(),
        pump: None,
        pump_rules: None,
        pump_switch_once: false,
        lateral_weir: None,
        additional_lateral_weirs: Vec::new(),
        lateral_rules: None,
        initial_pool_spill: 0.0,
        inline_starts: Vec::new(),
        mesh_laterals: Vec::new(),
        mesh_lateral_stability: 1.0,
        bc_up: vec![Some(ExternalBc::Flow(0))],
        bc_down: vec![Some(ExternalBc::NormalDepth(0))],
        system: SkylineSystem::new(profile.clone()),
        profile,
        ic: InitialState {
            z: start.z,
            q,
            source: IcSource::Computed,
            flows_match_oracle: None,
            entered: None,
        },
        restart: None,
        restart_write: None,
        steady: Some(steady),
        steady_state: start.state,
        xs: [up, down]
            .map(|id| std::array::from_fn(|i| id[i].clone()))
            .to_vec(),
        sim_start,
        sim_end,
        steps: main_steps,
        out_stride: 1,
        outputs: Default::default(),
    };
    Ok(Some(model))
}

fn placeholder_boundaries(
    text: &str,
    up: &[String],
    down: &[String],
    duration_seconds: f64,
) -> Result<Option<Boundaries>, Refusal> {
    let missing = || Refusal::invalid("malformed placeholder boundary sidecar");
    let mut lines = text.lines().map(str::trim);
    let title = format!(
        "Upstream Flow Hydrograph - River: {}  Reach: {}  RS: {}",
        up[0], up[1], up[2]
    );
    if lines
        .by_ref()
        .find(|line| *line == "Hydrograph Data")
        .is_none()
        || lines.next() != Some("1")
        || lines.nth(1) != Some(title.as_str())
        || lines.next() != Some("2")
    {
        return Ok(None);
    }
    let fields: Vec<f32> = lines
        .next()
        .ok_or_else(missing)?
        .split_whitespace()
        .map(|v| v.parse().map_err(|_| missing()))
        .collect::<Result<_, _>>()?;
    let &[t0, q0, t1, q1] = fields.as_slice() else {
        return Err(missing());
    };
    let interval_s = f64::from(t1 - t0) * 3600.0;
    if t0 != 0.0
        || !interval_s.is_finite()
        || interval_s < duration_seconds
        || interval_s <= 0.0
        || !q0.is_finite()
        || q0 <= 0.0
        || q0 != q1
        || lines.nth(2) != Some("Downstream Normal Depth")
    {
        return Ok(None);
    }
    let slope: f32 = lines
        .next()
        .ok_or_else(missing)?
        .parse()
        .map_err(|_| missing())?;
    if !slope.is_finite() || slope <= 0.0 {
        return Err(missing());
    }
    Ok(Some(Boundaries {
        flow: vec![FlowHydrograph {
            name: title,
            node: 0,
            t_days: vec![t0 / 24.0, t1 / 24.0],
            q: vec![q0, q1],
            interval_s,
            critical: None,
        }],
        normal_depth: vec![NormalDepth {
            name: format!("{} {} {}", down[0], down[1], down[2]),
            node: SECTION_COUNT - 1,
            slope: PLACEHOLDER_SLOPE,
            sqrt_slope: PLACEHOLDER_SLOPE.sqrt(),
        }],
        ..Default::default()
    }))
}

fn placeholder_initial_flow(
    text: &str,
    up_node: i32,
    upstream_flow: f32,
) -> Result<Option<f32>, Refusal> {
    let mut lines = text.lines().map(str::trim);
    if lines
        .by_ref()
        .find(|line| *line == "Initial Conditions Flow Information")
        .is_none()
        || lines.next().and_then(|line| line.split_whitespace().next()) != Some("1")
    {
        return Ok(None);
    }
    let fields: Vec<_> = lines
        .next()
        .unwrap_or_default()
        .split_whitespace()
        .collect();
    let [flow, node] = fields.as_slice() else {
        return Ok(None);
    };
    if node.parse().ok() != Some(up_node) {
        return Ok(None);
    }
    let flow: f32 = flow
        .parse()
        .map_err(|_| Refusal::invalid("invalid placeholder initial flow"))?;
    const UNSET_FLOW: f32 = 3.1e38;
    let value = if flow == UNSET_FLOW {
        upstream_flow
    } else {
        flow
    };
    Ok((value.is_finite() && value > 0.0).then_some(value))
}
