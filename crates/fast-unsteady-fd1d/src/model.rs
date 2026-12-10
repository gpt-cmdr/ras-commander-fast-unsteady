//! Everything the engine needs, read once from the pre-solve bundle.

use crate::Refusal;
use crate::boundary::Boundaries;
use crate::htab::{XsScalars, XsTable, col};
use crate::initial::InitialState;
use crate::network::{EndKind, Network};
use crate::params::Params;
use crate::steady::{SteadyModel, SteadyState};
use fast_unsteady_bundle::Bundle;
use fast_unsteady_linalg::hec_skyline::{SkylineProfile, SkylineSystem};
use fast_unsteady_results::time;
use serde::Serialize;
use std::path::Path;

/// How an external reach end is closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ExternalBc {
    /// Index into [`Boundaries::flow`].
    Flow(usize),
    /// Index into [`Boundaries::normal_depth`].
    NormalDepth(usize),
    /// Index into [`Boundaries::stage`].
    StageHydrograph(usize),
    /// Index into [`Boundaries::rating`].
    RatingCurve(usize),
}

#[derive(Debug, Clone, Serialize)]
pub struct Model {
    pub params: Params,
    #[serde(skip)]
    pub(crate) lpi: Option<crate::lpi::Lpi>,
    #[serde(skip)]
    pub net: Network,
    #[serde(skip)]
    pub tables: Vec<XsTable>,
    pub(crate) inline_overflows: Vec<crate::structure_path::InlineOverflow>,
    pub(crate) bridges: std::collections::BTreeMap<usize, crate::structure_bridge::Bridge>,
    /// Per node: channel and overbank reach lengths to the next node downstream.
    pub len_ch: Vec<f32>,
    pub len_ob: Vec<f32>,
    /// Per node: unsteady contraction and expansion coefficients, `Contr (USF)` and
    /// `Expan (USF)`, for the segment that ends at the node. `None` when all are zero.
    #[serde(skip)]
    pub(crate) unsteady_losses: Option<Vec<[f32; 2]>>,
    #[serde(skip)]
    pub bc: Boundaries,
    #[serde(skip)]
    pub(crate) lateral_inflow: Vec<crate::lateral_inflow::Inflow>,
    #[serde(skip)]
    pub(crate) storage: Vec<crate::storage::Pool>,
    #[serde(skip)]
    pub(crate) storage_weirs: Vec<crate::storage_connection::Weir>,
    #[serde(skip)]
    pub(crate) pump: Option<crate::structure_pump::Connection>,
    #[serde(skip)]
    pub(crate) lateral_weir: Option<crate::lateral_weir::LateralWeir>,
    #[serde(skip)]
    pub(crate) additional_lateral_weirs: Vec<crate::lateral_weir::LateralWeir>,
    pub(crate) lateral_rules: Option<crate::structure_rules::InlineRules>,
    #[serde(skip)]
    pub(crate) initial_pool_spill: f32,
    pub(crate) initial_inline_gate_flow: Option<f32>,
    #[serde(skip)]
    pub mesh_laterals: Vec<crate::lateral_mesh::LateralMesh>,
    #[serde(skip)]
    pub(crate) mesh_lateral_stability: f32,
    /// Per reach: the external closure of each end (`None` for junction ends).
    pub bc_up: Vec<Option<ExternalBc>>,
    pub bc_down: Vec<Option<ExternalBc>>,
    #[serde(skip)]
    pub profile: SkylineProfile,
    /// An empty system with its elimination plan built once; engines clone it.
    #[serde(skip)]
    pub system: SkylineSystem,
    #[serde(skip)]
    pub ic: InitialState,
    #[serde(skip)]
    pub(crate) restart: Option<RestartStages>,
    /// Steady routines on exact geometry (computed initial conditions, energy junctions).
    /// `None` only when the initial stages come from an oracle and the sidecar is outside the
    /// steady scope.
    #[serde(skip)]
    pub steady: Option<SteadyModel>,
    /// Steady module state after the initial profile (seeds the energy-junction steps).
    #[serde(skip)]
    pub steady_state: SteadyState,
    /// (River, Reach, RS, Name) per node.
    pub xs: Vec<[String; 4]>,
    pub sim_start: time::Instant,
    pub sim_end: time::Instant,
    /// Number of main computation steps.
    pub steps: usize,
    /// Output every `out_stride` computation steps.
    pub out_stride: usize,
    /// DSS output blocks and velocity flow-distribution tables.
    #[serde(skip)]
    pub outputs: crate::outputs::OutputSpec,
}

const RC: &str = "Geometry/GeomPreprocess/Reach Connections";
const SK: &str = "Geometry/GeomPreprocess/Skyline";
const PT: &str = "Geometry/Cross Sections/Property Tables";

#[derive(Debug, Clone)]
pub(crate) struct RestartStages {
    pub(crate) sections: Vec<f64>,
    pub(crate) crossings: Vec<[f32; 2]>,
}

impl Model {
    pub(crate) fn lateral_weirs(&self) -> impl Iterator<Item = &crate::lateral_weir::LateralWeir> {
        self.lateral_weir
            .iter()
            .chain(&self.additional_lateral_weirs)
    }

    /// Whether retrying a coupled trial only requires restoring the reach stage and flow.
    pub fn supports_mesh_retries(&self) -> bool {
        self.inline_overflows.is_empty() && self.bridges.is_empty() && self.storage.is_empty()
    }

    /// Recomputes the initial profile with the model's parsed lateral structure.
    pub fn computed_initial(
        &self,
        bundle: &Bundle,
    ) -> Result<(InitialState, crate::steady::ic::IcProfile), Refusal> {
        let steady = self
            .steady
            .as_ref()
            .ok_or_else(|| Refusal::invalid("steady geometry is unavailable"))?;
        let stage = self
            .lateral_weir
            .as_ref()
            .and_then(|w| w.pool_index())
            .map(|i| self.storage[i].initial);
        InitialState::computed_structures_with_pools(
            bundle,
            steady,
            &self.net,
            &self.bridges,
            &self.inline_overflows,
            self.lateral_weir
                .as_ref()
                .filter(|_| self.additional_lateral_weirs.is_empty()),
            stage,
            &self.storage,
        )
        .map(|(ic, profile, _)| (ic, profile))
    }

    pub fn linear_solver(&self) -> &'static str {
        if self.params.pardiso {
            crate::sparse::backend_name()
        } else {
            "skyline f32"
        }
    }

    /// Reads and checks every input. `ic_oracle` is a native results HDF of the same plan whose
    /// initial backwater stages are used (spec gap 3; see [`crate::initial`]).
    pub fn from_bundle(b: &Bundle, ic_oracle: Option<&Path>) -> Result<Self, Refusal> {
        Self::read(b, ic_oracle, false)
    }

    /// Read a finite-difference reach whose only structures are lateral weirs to a mesh.
    pub fn from_coupled_bundle(b: &Bundle) -> Result<Self, Refusal> {
        Self::read(b, None, true)
    }

    fn read(b: &Bundle, ic_oracle: Option<&Path>, coupled: bool) -> Result<Self, Refusal> {
        let s = &b.summary;
        let h = &b.h5;
        // Refuse enabled, absent, duplicated, or unreadable roughness switches before the
        // restart / native-oracle / computed startup split so no FD1D entry path can bypass it.
        crate::steady::ic::refuse_roughness_factors_from_path(&s.boundary_sidecar.path)?;
        let comp = time::parse_interval(&s.plan.computation_interval)?;
        let outi = time::parse_interval(&s.plan.output_interval)?;
        let mut params = Params::from_plan(&s.plan_parameters, comp, outi)?;
        let initial_attrs = h.attrs("Event Conditions/Unsteady/Initial Conditions")?;
        let restart_start =
            initial_attrs.get("Startup Mode").and_then(|v| v.as_text()) == Some("Restart File");
        if restart_start {
            if ic_oracle.is_some() {
                return Err(Refusal::unsupported(
                    "ic.restart_file",
                    "native stage oracle with restart startup",
                    "P5",
                ));
            }
            params.warmup_steps = 0;
        }
        let lpi = crate::lpi::Lpi::read(&s.boundary_sidecar.path)?;
        if params.write_warmup {
            return Err(Refusal::unsupported(
                "plan.hdf_write_warmup",
                "HDF Write Warmup = True changes the output layout",
                "P1",
            ));
        }
        if outi % comp != 0 {
            return Err(Refusal::unsupported(
                "plan.output_interval",
                "output interval is not a multiple of the computation interval",
                "P1",
            ));
        }
        let start = time::parse_datetime(&s.plan.simulation_start)?;
        let end = time::parse_datetime(&s.plan.simulation_end)?;
        if (end - start) % comp != 0 {
            return Err(Refusal::unsupported(
                "plan.window",
                "simulation window is not a whole number of computation steps",
                "P1",
            ));
        }
        let steps = ((end - start) / comp) as usize;

        // Topology and skyline.
        let nodes = s.cross_sections as usize;
        let i32s = |p: &str| -> Result<Vec<i32>, Refusal> { Ok(h.i32_array(p)?.1) };
        let f32s = |p: &str| -> Result<Vec<f32>, Refusal> { Ok(h.f32_array(p)?.1) };
        let nrow = h
            .attrs(SK)?
            .get("NROW")
            .and_then(|v| v.as_i64())
            .ok_or_else(|| Refusal::invalid("Skyline@NROW missing"))? as usize;
        let (ushape, nucon) = h.i32_array(&format!("{RC}/NUCON"))?;
        let width = *ushape.get(1).unwrap_or(&1) as usize;
        let storage_rows = i32s(&format!("{SK}/IROWZSA"))?;
        let compound =
            fast_unsteady_bundle::storage_connection::compound_river_storage_supported(h)?;
        let sa = "Geometry/GeomPreprocess/Storage Areas";
        let nsac = if compound {
            i32s(&format!("{sa}/NSAC"))?
        } else {
            Vec::new()
        };
        let nsacon = if compound {
            i32s(&format!("{sa}/NSACON"))?
        } else {
            Vec::new()
        };
        let net = Network::new_with_storage(
            nodes,
            nrow,
            &i32s(&format!("{SK}/IROWZ"))?,
            &i32s(&format!("{RC}/ICSU"))?,
            &i32s(&format!("{RC}/ICSD"))?,
            &i32s(&format!("{RC}/IUSTYP"))?,
            &i32s(&format!("{RC}/IDSTYP"))?,
            &nucon,
            &i32s(&format!("{RC}/NDCON"))?,
            &i32s(&format!("{RC}/NNUCON"))?,
            &i32s(&format!("{RC}/NNDCON"))?,
            &f32s(&format!("{RC}/QSIGNU"))?,
            &f32s(&format!("{RC}/QSIGND"))?,
            width,
            if compound { &storage_rows } else { &[] },
            &nsac,
            &nsacon,
        )?;
        let profile = SkylineProfile::from_preprocessor(
            nrow,
            &i32s(&format!("{SK}/IDIA"))?,
            &i32s(&format!("{SK}/ILEFT"))?,
            &i32s(&format!("{SK}/IHIGH"))?,
            &i32s(&format!("{SK}/IRIGHT"))?,
            &i32s(&format!("{SK}/ICSPRW"))?,
            &i32s(&format!("{SK}/ICIDX"))?,
            &i32s(&format!("{SK}/ICSP"))?,
        )
        .map_err(|e| Refusal::invalid(e.to_string()))?;
        let gated_pool_pair = fast_unsteady_bundle::storage_connection::inline_with_gated_pair(h)?;
        let storage_weir_family =
            compound || gated_pool_pair || fast_unsteady_bundle::storage_connection::supported(h)?;
        let mut additional_lateral_weirs = Vec::new();
        let lateral_weir = if compound {
            for id in [1, 2] {
                if !fast_unsteady_bundle::lateral_weir::supported_at(h, id)? {
                    return Err(Refusal::unsupported(
                        "geometry.compound_lateral",
                        format!("unsupported lateral structure {id} in compound pool topology"),
                        "P2",
                    ));
                }
            }
            additional_lateral_weirs.push(crate::lateral_weir::read_at(
                b,
                &net,
                &profile,
                &storage_rows,
                params.gravity,
                2,
            )?);
            Some(crate::lateral_weir::read_at(
                b,
                &net,
                &profile,
                &storage_rows,
                params.gravity,
                1,
            )?)
        } else if fast_unsteady_bundle::lateral_weir::supported(h)? {
            Some(crate::lateral_weir::read(
                b,
                &net,
                &profile,
                &storage_rows,
                params.gravity,
            )?)
        } else {
            None
        };
        let lateral_pool = lateral_weir.as_ref().and_then(|weir| weir.pool_index());
        let pump = crate::structure_pump::read(b)?;
        let mut pool_rows: Vec<_> = storage_rows.iter().copied().filter(|&r| r != 0).collect();
        pool_rows.sort_unstable();
        if nrow != 2 * nodes + pool_rows.len()
            || (!compound
                && !pool_rows
                    .iter()
                    .map(|&r| r as usize)
                    .eq(2 * nodes + 1..=nrow))
            || (!storage_weir_family && pool_rows.len() != usize::from(lateral_pool.is_some()))
        {
            return Err(Refusal::unsupported(
                "network.extra_unknowns",
                format!(
                    "NROW {nrow} and storage rows {pool_rows:?} do not match supported topology"
                ),
                "P2",
            ));
        }
        let node_map = crate::structure_input::SectionIndex::read(b)?;
        let xs = b
            .cross_sections()
            .map_err(|e| Refusal::invalid(e.to_string()))?;
        let mesh_laterals = if coupled {
            if net.reaches.len() != 1
                || lateral_weir.is_some()
                || storage_weir_family
                || !pool_rows.is_empty()
            {
                return Err(Refusal::unsupported(
                    "network.mesh_coupling",
                    "mesh coupling requires a single reach with no active storage rows",
                    "P4C",
                ));
            }
            crate::lateral_mesh::read(b, &xs, |node| node_map.is_section(node))?
        } else {
            Vec::new()
        };
        let mesh_lateral_stability = s
            .plan_parameters
            .get("1D-2D LS Stablity Factor")
            .and_then(|value| value.as_f64())
            .unwrap_or(2.0) as f32;
        if coupled && (!mesh_lateral_stability.is_finite() || mesh_lateral_stability <= 0.0) {
            return Err(Refusal::invalid("invalid 1D–2D lateral stability factor"));
        }
        let inline_overflows = crate::structure_path::InlineOverflow::read(b, &net, &node_map)?;
        let lateral_rules = if let (Some(weir), Some(inline)) =
            (&lateral_weir, inline_overflows.first())
        {
            let unqualified = || {
                Refusal::unsupported(
                    "geometry.inline_and_lateral_rules",
                    "expected one inline rule set and one rule-controlled lateral outlet segment",
                    "P2",
                )
            };
            let inline_rules = inline.rules.as_ref().ok_or_else(unqualified)?;
            let [native_node, _]: [i32; 2] = i32s("Geometry/GeomPreprocess/IBC_CON/snet_node_pt")?
                .try_into()
                .map_err(|_| unqualified())?;
            let node = usize::try_from(native_node)
                .ok()
                .filter(|&node| node != 0 && node <= node_map.schematic_count())
                .ok_or_else(unqualified)?;
            if !weir.supports_fixed_outlet() || params.warmup_steps != 1 || !pool_rows.is_empty() {
                return Err(unqualified());
            }
            let text = std::fs::read_to_string(&s.boundary_sidecar.path)
                .map_err(|err| Refusal::invalid(format!("boundary sidecar: {err}")))?;
            let rules = crate::structure_rules::InlineRules::read_lateral(&text, node, &node_map)?
                .ok_or_else(unqualified)?;
            if inline_rules
                .structure_sources()
                .chain(rules.structure_sources())
                .any(|(node, _)| node != inline.schematic_node + 1)
                || rules.pool_sources().next().is_some()
            {
                return Err(unqualified());
            }
            Some(rules)
        } else {
            None
        };
        if lateral_rules.is_none()
            && inline_overflows
                .iter()
                .filter_map(|s| s.rules.as_ref())
                .any(|rules| {
                    rules.structure_sources().any(|(node, _)| {
                        !inline_overflows
                            .iter()
                            .any(|s| node == s.schematic_node + 1)
                    })
                })
        {
            return Err(Refusal::unsupported(
                "bc.rule_source",
                "rule flow read refers to a structure outside the inline network",
                "P2",
            ));
        }
        let bridges = crate::structure_bridge::Bridge::read(b, &net)?;
        for name in ["NODE2IBC", "NODE2NRC"] {
            if !bridges.is_empty() {
                break;
            }
            if !inline_overflows.is_empty() && name == "NODE2IBC" {
                continue;
            }
            let v = i32s(&format!("Geometry/GeomPreprocess/NODE2ICS/{name}"))?;
            let allowed = storage_weir_family || lateral_weir.is_some();
            if v.len() != node_map.schematic_count()
                || v.iter().enumerate().any(|(i, &x)| {
                    x != 0
                        && !(allowed && !node_map.is_section(i))
                        && !(name == "NODE2IBC" && mesh_laterals.iter().any(|weir| weir.node == i))
                })
            {
                return Err(Refusal::unsupported(
                    "network.internal_boundaries",
                    format!("{name} has internal boundaries or rating curves"),
                    "P2",
                ));
            }
        }

        // Property tables.
        let (ishape, info) = h.i32_array(&format!("{PT}/XSEC Info"))?;
        let (vshape, val) = h.f32_array(&format!("{PT}/XSEC Value"))?;
        let extra = inline_overflows.len() as u64;
        if ishape != [nodes as u64 + extra, 3] || vshape.get(1) != Some(&(col::N as u64)) {
            return Err(Refusal::invalid(format!(
                "property tables: XSEC Info {ishape:?}, XSEC Value {vshape:?}"
            )));
        }
        let xp = |name: &str| -> Result<Vec<f32>, Refusal> {
            let v = f32s(&format!("Geometry/GeomPreprocess/XSEC Properties/{name}"))?;
            if v.len() != nodes {
                return Err(Refusal::invalid(format!("XSEC Properties/{name}: length")));
            }
            Ok(v)
        };
        let (zstrt, zinc, zmn) = (xp("ZSTRT")?, xp("ZINC")?, xp("ZMN")?);
        let (elv, zob) = (xp("ELV")?, xp("Z_OB_Store")?);
        let (pilot, slot) = (xp("Top of Pilot Channel")?, xp("Priessman Elevation")?);
        let mut tables = Vec::with_capacity(nodes);
        for i in 0..nodes {
            let (st, cnt) = (info[3 * i] as usize, info[3 * i + 1] as usize);
            let rows: Vec<[f32; col::N]> = (st..st + cnt)
                .map(|r| {
                    let mut a = [0.0f32; col::N];
                    a.copy_from_slice(&val[r * col::N..(r + 1) * col::N]);
                    a
                })
                .collect();
            let sc = XsScalars {
                zstrt: zstrt[i],
                zinc: zinc[i],
                zmn: zmn[i],
                elv: elv[i],
                z_ob_store: zob[i],
                pilot_top: pilot[i],
                slot_elev: slot[i],
            };
            tables.push(XsTable::new(&rows, sc, i)?);
        }

        // Reach lengths to the next node downstream, as the preprocessor stores them for the
        // solver: channel SLGCH and overbank SLGV (= (left + right)/2).
        let lc = xp("SLGCH")?;
        let len_ob = xp("SLGV")?;
        let unsteady_losses = unsteady_loss_coefficients(h, nodes)?;

        // Boundaries.
        let bc = Boundaries::read(b, nodes)?;
        let (pool_inflows, reach_inflows): (Vec<_>, Vec<_>) =
            fast_unsteady_bundle::lateral_inflow::read(&s.boundary_sidecar.path)
                .map_err(|e| Refusal::unsupported("bc.lateral_inflow", e, "P2"))?
                .into_iter()
                .partition(|f| f.storage_area.is_some());
        if pool_inflows.iter().any(|f| f.critical.is_some()) {
            return Err(Refusal::unsupported(
                "bc.critical_flow",
                "critical-boundary time slicing on a storage-area inflow",
                "P5",
            ));
        }
        let lateral_inflow = crate::lateral_inflow::read(reach_inflows, &node_map, &net, &len_ob)?;
        if inline_overflows.iter().any(|s| s.navigation.is_some())
            && ((inline_overflows.len() == 1
                && (params.warmup_steps != 0 || !lateral_inflow.is_empty()))
                || lateral_weir.is_some()
                || lateral_inflow.iter().any(|inflow| {
                    inline_overflows
                        .iter()
                        .any(|s| inflow.covers_segment(s.upstream))
                        || bridges.keys().any(|&node| inflow.covers_segment(node))
                }))
        {
            return Err(Refusal::unsupported(
                "bc.navigation_dam",
                "navigation control with warm-up or lateral flows",
                "P2",
            ));
        }
        // The preprocessor includes placeholders for DW areas in IROWZSA.
        let active_storage_rows = if coupled {
            &[][..]
        } else {
            storage_rows.as_slice()
        };
        let storage = crate::storage::read(
            b,
            active_storage_rows,
            pool_inflows,
            pump.is_some() || gated_pool_pair,
        )?;
        let pump = pump
            .map(|station| station.bind(&storage, lateral_pool, &net))
            .transpose()?;
        if (storage_weir_family || lateral_pool.is_some())
            && (!params.zsatol.is_finite() || params.zsatol <= 0.0)
        {
            return Err(Refusal::invalid(
                "invalid coupled storage elevation tolerance",
            ));
        }
        let storage_weirs = if storage_weir_family {
            let weirs = crate::storage_connection::read(
                b,
                &storage,
                &profile,
                params.gravity,
                gated_pool_pair,
            )?;
            if storage.iter().enumerate().any(|(i, pool)| {
                pool.row.is_some() && !weirs.iter().any(|weir| weir.pools.contains(&i))
            }) {
                return Err(Refusal::unsupported(
                    "network.storage_rows",
                    "storage row with no supported connection",
                    "P2",
                ));
            }
            weirs
        } else {
            Vec::new()
        };
        let rules = inline_overflows
            .iter()
            .find_map(|inline| inline.rules.as_ref());
        let storage_gate = storage_weirs
            .iter()
            .find_map(crate::storage_connection::Weir::gate);
        if gated_pool_pair
            && (params.warmup_steps != 0
                || params.theta != 1.0
                || rules.is_none()
                || storage.len() != 2
                || storage_gate.is_none_or(|gate| gate.schematic_node != storage.len()))
        {
            return Err(Refusal::unsupported(
                "geometry.rule_pool_connection",
                "expected a single prescribed gate between two pools alongside an inline rule set",
                "P2",
            ));
        }
        if rules.is_some_and(|rules| {
            rules.pool_sources().any(|(node, source)| {
                use crate::structure_rules::ConnectionSource::{GateOpening, PoolInflow};
                match source {
                    GateOpening => storage_gate.is_none_or(|gate| gate.schematic_node != node),
                    PoolInflow => !gated_pool_pair || node >= storage.len(),
                }
            })
        }) {
            return Err(Refusal::unsupported(
                "bc.rule_source",
                "rule source is outside the supported pool or scheduled gate",
                "P2",
            ));
        }
        let mut used_flow = vec![false; bc.flow.len()];
        let mut used_nd = vec![false; bc.normal_depth.len()];
        let mut used_sh = vec![false; bc.stage.len()];
        let mut used_rc = vec![false; bc.rating.len()];
        let mut bc_up = Vec::new();
        let mut bc_down = Vec::new();
        for (r, reach) in net.reaches.iter().enumerate() {
            bc_up.push(if reach.upstream == EndKind::External {
                let k = bc
                    .flow
                    .iter()
                    .position(|f| f.node == reach.first)
                    .ok_or_else(|| {
                        Refusal::unsupported(
                            "bc.upstream_type",
                            format!(
                                "reach {} upstream end has no flow hydrograph (other upstream \
                                 types are spec gap 2)",
                                r + 1
                            ),
                            "P1",
                        )
                    })?;
                used_flow[k] = true;
                Some(ExternalBc::Flow(k))
            } else {
                None
            });
            bc_down.push(if reach.downstream == EndKind::External {
                let at = reach.last;
                if let Some(k) = bc.normal_depth.iter().position(|f| f.node == at) {
                    used_nd[k] = true;
                    Some(ExternalBc::NormalDepth(k))
                } else if let Some(k) = bc.stage.iter().position(|f| f.node == at) {
                    used_sh[k] = true;
                    Some(ExternalBc::StageHydrograph(k))
                } else if let Some(k) = bc.rating.iter().position(|f| f.node == at) {
                    used_rc[k] = true;
                    Some(ExternalBc::RatingCurve(k))
                } else {
                    return Err(Refusal::unsupported(
                        "bc.downstream_type",
                        format!(
                            "reach {} downstream end has no normal-depth, stage-hydrograph or \
                             rating-curve boundary",
                            r + 1
                        ),
                        "P1",
                    ));
                }
            } else {
                None
            });
        }
        if used_flow
            .iter()
            .chain(&used_nd)
            .chain(&used_sh)
            .chain(&used_rc)
            .any(|u| !u)
        {
            return Err(Refusal::unsupported(
                "bc.interior",
                "a boundary condition is not at a reach end (lateral or internal boundaries)",
                "P1",
            ));
        }

        let reaches: Vec<(usize, usize)> = net.reaches.iter().map(|r| (r.first, r.last)).collect();
        let stations: Vec<String> = xs.iter().map(|x| x[2].clone()).collect();
        let sidecar = &b.summary.execution_sidecar.path;
        let has_crossings = !inline_overflows.is_empty() || !bridges.is_empty();
        let has_laterals = lateral_weir.is_some() || !mesh_laterals.is_empty();
        let steady = if has_laterals
            || !inline_overflows.is_empty()
            || (!bridges.is_empty() && (net.reaches.len() > 1 || ic_oracle.is_none()))
        {
            SteadyModel::build_structures(
                sidecar,
                &net,
                &stations,
                &params,
                has_crossings,
                has_laterals,
            )
            .map(|mut steady| {
                // Mesh laterals need the lateral sidecar records but not the finite-difference
                // repeated lateral-profile pass.
                steady.lateral = lateral_weir.is_some();
                Some(steady)
            })
        } else if bridges.is_empty() {
            SteadyModel::build(sidecar, &net, &stations, &params).map(Some)
        } else {
            Ok(None)
        };
        let stage = lateral_pool.map(|i| storage[i].initial);
        // Pump-connected pools take their prescribed reach profile before lateral and pump
        // exchange are advanced in warm-up. Keep the steady repeated lateral pass.
        // Culverts and prescribed gates in this rated-reach configuration begin with
        // authored section flows. Their coupled exchange enters during warm-up.
        let lateral_warmup = params.warmup_steps > 0
            && matches!(bc_down.as_slice(), [Some(ExternalBc::RatingCurve(_))])
            && lateral_inflow.is_empty()
            && lateral_weir
                .as_ref()
                .is_some_and(|weir| weir.pool_index().is_some() && weir.uses_initial_ratio());
        let startup_weir = lateral_weir
            .as_ref()
            .filter(|_| !compound && pump.is_none() && !lateral_warmup && lateral_rules.is_none());
        let mut restart = None;
        let (ic, steady, steady_state, initial_pool_spill, initial_inline_gate_flow) =
            match ic_oracle {
                None if restart_start => {
                    if !storage.is_empty() || !inline_overflows.is_empty() || lateral_weir.is_some()
                    {
                        return Err(Refusal::unsupported(
                            "ic.restart_structure",
                            "restart state for storage, inline or lateral structures",
                            "P5",
                        ));
                    }
                    let path = fast_unsteady_bundle::restart::input_path(b, &initial_attrs)
                        .map_err(|e| Refusal::unsupported("ic.restart_file", e, "P5"))?;
                    let saved = fast_unsteady_bundle::restart::read(&path, &s.file_version, &xs)
                        .map_err(|e| Refusal::unsupported("ic.restart_file", e, "P5"))?;
                    if saved.crossing_stages.len() != bridges.len() {
                        return Err(Refusal::invalid(
                            "restart crossing count differs from geometry",
                        ));
                    }
                    let crossings = bridges
                        .values()
                        .map(|bridge| {
                            saved
                                .crossing_stages
                                .get(&(bridge.schematic_node + 1))
                                .copied()
                                .ok_or_else(|| {
                                    Refusal::invalid(format!(
                                        "restart is missing bridge {}",
                                        bridge.label
                                    ))
                                })
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    let ic = InitialState {
                        z: saved.stage.iter().map(|&z| z as f32).collect(),
                        q: saved.flow,
                        source: crate::initial::IcSource::RestartFile,
                        flows_match_oracle: None,
                    };
                    restart = Some(RestartStages {
                        sections: saved.stage,
                        crossings,
                    });
                    (ic, steady?, Default::default(), 0.0, None)
                }
                Some(p) => {
                    let ic = InitialState::from_oracle_with_flow(
                        b,
                        p,
                        &reaches,
                        nodes,
                        lateral_weir.is_some(),
                    )?;
                    let steady = if has_crossings {
                        steady?
                    } else {
                        steady.ok().flatten()
                    };
                    let (st, spill, gate_flow) = steady
                        .as_ref()
                        .filter(|_| !has_crossings || gated_pool_pair)
                        .and_then(|s| {
                            InitialState::computed_structures(
                                b,
                                s,
                                &net,
                                &bridges,
                                &inline_overflows,
                                startup_weir,
                                stage,
                            )
                            .map(|(_, prof, spill)| (prof.state, spill, prof.inline_gate_flow))
                            .or_else(|_| {
                                InitialState::computed(b, s, &net)
                                    .map(|(_, prof)| (prof.state, 0.0, None))
                            })
                            .ok()
                        })
                        .unwrap_or_default();
                    (ic, steady, st, spill, gate_flow)
                }
                None => {
                    let steady =
                        steady?.ok_or_else(|| Refusal::invalid("missing steady geometry"))?;
                    let (ic, prof, spill) = InitialState::computed_structures_with_pools(
                        b,
                        &steady,
                        &net,
                        &bridges,
                        &inline_overflows,
                        startup_weir,
                        stage,
                        &storage,
                    )?;
                    (ic, Some(steady), prof.state, spill, prof.inline_gate_flow)
                }
            };
        let outputs = crate::outputs::OutputSpec::read(b, &tables, comp, nodes)?;
        Ok(Self {
            params,
            lpi,
            net,
            tables,
            inline_overflows,
            bridges,
            len_ch: lc,
            len_ob,
            unsteady_losses,
            bc,
            lateral_inflow,
            storage,
            storage_weirs,
            pump,
            lateral_weir,
            additional_lateral_weirs,
            lateral_rules,
            initial_pool_spill,
            initial_inline_gate_flow,
            mesh_laterals,
            mesh_lateral_stability,
            bc_up,
            bc_down,
            system: SkylineSystem::new(profile.clone()),
            profile,
            ic,
            restart,
            steady,
            steady_state,
            xs,
            sim_start: start,
            sim_end: end,
            steps,
            out_stride: (outi / comp) as usize,
            outputs,
        })
    }
}

/// Reads the unsteady contraction and expansion coefficients in geometry order.
fn unsteady_loss_coefficients(
    h: &fast_unsteady_bundle::hdf::H5,
    nodes: usize,
) -> Result<Option<Vec<[f32; 2]>>, Refusal> {
    const XS: &str = "Geometry/Cross Sections/Attributes";
    let field = |name| -> Result<Option<Vec<f32>>, Refusal> {
        // Unset coefficients are stored as NaN; native's positive test skips them.
        match h.compound_f32(XS, name) {
            Ok(v) => Ok(Some(
                v.into_iter()
                    .map(|c| if c.is_nan() { 0.0 } else { c })
                    .collect(),
            )),
            Err(_) => Ok(None),
        }
    };
    let (Some(contraction), Some(expansion)) = (field("Contr (USF)")?, field("Expan (USF)")?)
    else {
        return Ok(None);
    };
    if contraction.iter().chain(&expansion).all(|&c| c == 0.0) {
        return Ok(None);
    }
    if contraction.len() != nodes || expansion.len() != nodes {
        return Err(Refusal::unsupported(
            "geometry.unsteady_losses",
            "unsteady contraction/expansion coefficients do not map one-to-one onto nodes",
            "P2",
        ));
    }
    if contraction
        .iter()
        .chain(&expansion)
        .any(|c| c.is_infinite() || *c < 0.0)
    {
        return Err(Refusal::invalid(
            "invalid unsteady contraction/expansion coefficient",
        ));
    }
    Ok(Some(
        contraction
            .into_iter()
            .zip(expansion)
            .map(|(c, e)| [c, e])
            .collect(),
    ))
}
