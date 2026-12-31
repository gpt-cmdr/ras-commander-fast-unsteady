//! Everything the engine needs, read once from the pre-solve bundle.

use crate::Refusal;
use crate::boundary::Boundaries;
use crate::core_switches::CoreSwitches;
use crate::htab::{XsScalars, XsTable, col};
use crate::initial::InitialState;
use crate::network::{EndKind, Network};
use crate::params::Params;
use crate::steady::{SteadyModel, SteadyState};
use crate::storage::UnsetLevel;
use fast_unsteady_bundle::{Bundle, capability::Forms, ruleset::RuleSet};
use fast_unsteady_linalg::hec_skyline::{SkylineProfile, SkylineSystem};
use fast_unsteady_results::time;
use serde::Serialize;
use std::path::Path;

mod accounts;
mod coupled_pools;
mod direct;

pub use accounts::CrossingNode;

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
    /// Modified Puls routing region; attached only on opt-in (`attach_modified_puls`).
    #[serde(skip)]
    pub(crate) routing: Option<crate::routing::Region>,
    /// `structure.bridge_curve_memory`, an opt-in assumption that is off by default: keep each
    /// rated crossing's upper curve index across lookups.
    #[serde(skip)]
    pub bridge_curve_memory: bool,
    /// Per node: channel and overbank reach lengths to the next node downstream.
    pub len_ch: Vec<f32>,
    pub len_ob: Vec<f32>,
    /// Per node: unsteady contraction and expansion coefficients, `Contr (USF)` and
    /// `Expan (USF)`, for the segment that ends at the node. `None` when all are zero.
    #[serde(skip)]
    pub(crate) unsteady_losses: Option<Vec<[f32; 2]>>,
    /// Per node: cross section `Minor Loss` coefficient, for the segment that ends at the node
    /// (the steady initial profile applies it to the reach below the node). `None` when all are
    /// zero or unset.
    #[serde(skip)]
    pub(crate) minor_losses: Option<Vec<f32>>,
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
    /// The pump station's rules, read only when the caller opted in.
    #[serde(skip)]
    pub(crate) pump_rules: Option<crate::structure_rules::InlineRules>,
    /// Choose the pumps once per step from the accepted headwater, before the iterations.
    #[serde(skip)]
    pub(crate) pump_switch_once: bool,
    #[serde(skip)]
    pub(crate) lateral_weir: Option<crate::lateral_weir::LateralWeir>,
    #[serde(skip)]
    pub(crate) additional_lateral_weirs: Vec<crate::lateral_weir::LateralWeir>,
    pub(crate) lateral_rules: Option<crate::structure_rules::InlineRules>,
    #[serde(skip)]
    pub(crate) initial_pool_spill: f32,
    #[serde(skip)]
    pub(crate) inline_starts: Vec<crate::structure_path::InlineStart>,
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
    /// The plan's restart-file request and what this run can write (`None`: no request).
    #[serde(skip)]
    pub restart_write: Option<crate::restart_write::RestartWrite>,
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Layout {
    River,
    MeshLaterals,
    DirectUpstreamMesh,
    /// The bits of the warmed area's interface stage that closes the initial profile, once known.
    DirectDownstreamMesh {
        stage_bits: Option<u32>,
    },
}

#[derive(Debug, Clone)]
pub(crate) struct RestartStages {
    pub(crate) sections: Vec<f64>,
    pub(crate) crossings: Vec<[f32; 2]>,
}

/// Opt-ins for inline structure forms that are not qualified against HEC-RAS.
#[derive(Debug, Clone, Copy, Default)]
pub struct InlineOptIns {
    /// The critical-stage and gates-only starting trials, with standard gravity in the gate
    /// law, for an inline structure whose only outlets are free broad-crested sluice gates.
    pub gate_trials: bool,
    /// The closed, sill, blended and submerged regimes of a broad-crested sluice gate, which
    /// otherwise stop the solve (`structure.gate_regime_unqualified`).
    pub gate_regimes: bool,
}

/// Gives each pool without a starting level the level [`LateralWeir::start_level`] finds from the
/// lateral structure that is open to it, and leaves it at its minimum when none is. A pool that
/// two structures would set, or that a reach end needs before the profile exists, is refused.
///
/// [`LateralWeir::start_level`]: crate::lateral_weir::LateralWeir::start_level
fn set_unset_levels<'a>(
    pools: &mut [crate::storage::Pool],
    net: &Network,
    laterals: impl Iterator<Item = &'a crate::lateral_weir::LateralWeir> + Clone,
    steady: Option<&SteadyModel>,
    ic: &InitialState,
) -> Result<(), Refusal> {
    for (index, pool) in pools.iter_mut().enumerate().filter(|(_, pool)| pool.unset) {
        let attached = net.reaches.iter().any(|reach| {
            [&reach.upstream, &reach.downstream]
                .into_iter()
                .any(|end| matches!(end, EndKind::StorageStage { .. }))
        });
        let mut levels = Vec::new();
        for weir in laterals
            .clone()
            .filter(|weir| weir.pool_index() == Some(index))
        {
            let steady = steady.ok_or_else(|| Refusal::invalid("missing steady geometry"))?;
            levels.extend(weir.start_level(steady, &ic.z, &ic.q, pool.minimum)?);
        }
        if attached || levels.len() > 1 {
            return Err(Refusal::unsupported(
                "storage.unset_level",
                format!(
                    "the plan gives pool {:?} no starting level and more than one is possible",
                    pool.name
                ),
                "P2",
            ));
        }
        if let [level] = levels[..] {
            pool.start_at(level);
        }
    }
    Ok(())
}

impl Model {
    /// Attaches the Modified Puls region of the execution sidecar, when it has one (opt-in,
    /// unqualified). Routed sections start at their rating stage for the initial flow. A plan
    /// outside the one form the rule covers is refused.
    pub fn attach_modified_puls(&mut self, b: &Bundle) -> Result<(), Refusal> {
        let path = &b.summary.execution_sidecar.path;
        let bytes = std::fs::read(path)
            .map_err(|e| Refusal::invalid(format!("{}: {e}", path.display())))?;
        let Some(region) = crate::routing::Region::parse(&String::from_utf8_lossy(&bytes))? else {
            return Ok(());
        };
        let covered = self.net.reaches.len() == 1
            && matches!(self.bc_up.first(), Some(Some(ExternalBc::Flow(_))))
            && region.count + 2 <= self.net.nodes
            && self.lateral_inflow.is_empty()
            && self.inline_overflows.is_empty()
            && self.bridges.is_empty()
            && self.storage.is_empty()
            && self.pump.is_none()
            && self.lateral_weir.is_none()
            && self.additional_lateral_weirs.is_empty()
            && self.mesh_laterals.is_empty()
            && self.lpi.is_none()
            && self.restart.is_none()
            && !crate::time_slice::enabled(self);
        if !covered {
            return Err(Refusal::unsupported(
                "geometry.routing_reach",
                "Modified Puls: only one reach with a flow boundary and no structures, storage, \
                 laterals, restart or time slicing",
                "P2",
            ));
        }
        crate::restart_write::refuse_routed(self.restart_write.as_ref())?;
        for node in 0..region.count {
            self.ic.z[node] = region.stage(node, self.ic.q[node]);
        }
        self.routing = Some(region);
        Ok(())
    }

    pub(crate) fn lateral_weirs(&self) -> impl Iterator<Item = &crate::lateral_weir::LateralWeir> {
        self.lateral_weir
            .iter()
            .chain(&self.additional_lateral_weirs)
    }

    /// Whether retrying a coupled trial only requires restoring the reach stage and flow.
    pub fn supports_mesh_retries(&self) -> bool {
        self.inline_overflows.is_empty() && self.bridges.is_empty() && self.storage.is_empty()
    }

    /// Whether an inline gate uses the free-flow broad-crested sluice equation (Q-019). The form
    /// is qualified against native HEC-RAS at L2, so a solve that uses it is capped at L2.
    pub fn uses_broad_sluice(&self) -> bool {
        self.inline_overflows
            .iter()
            .any(|overflow| overflow.has_broad_sluice())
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
            &self.lateral_inflow,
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
        Self::from_bundle_with_forms(b, ic_oracle, Forms::default())
    }

    /// [`Model::from_bundle`], admitting the geometry layouts the caller opted in to. With every
    /// field of `forms` off, the model is the same.
    pub fn from_bundle_with_forms(
        b: &Bundle,
        ic_oracle: Option<&Path>,
        forms: Forms,
    ) -> Result<Self, Refusal> {
        Self::from_bundle_with_inline_opt_ins(b, ic_oracle, forms, InlineOptIns::default())
    }

    /// [`Self::from_bundle_with_forms`] with the inline forms in `opt_ins` admitted.
    pub fn from_bundle_with_inline_opt_ins(
        b: &Bundle,
        ic_oracle: Option<&Path>,
        forms: Forms,
        opt_ins: InlineOptIns,
    ) -> Result<Self, Refusal> {
        Self::read(b, ic_oracle, Layout::River, false, forms, opt_ins)
    }

    /// Whether any inline structure passes flow through culverts.
    pub fn uses_inline_culvert(&self) -> bool {
        self.inline_overflows.iter().any(|s| s.has_culverts())
    }

    /// Whether any inline structure is a weir with neither gates nor culverts.
    pub fn uses_bare_inline_weir(&self) -> bool {
        self.inline_overflows.iter().any(|s| s.is_bare_weir())
    }

    /// Read scheduled broad-crested inline sluices with opening-centerline head for qualification.
    ///
    /// The form is unqualified for complete plans. Gate-flow discrepancies remain open
    /// for four BaldEagle cases:
    ///
    /// - Stock p15: 5.448 cfs.
    /// - Breach-disabled p15b: 5.601 cfs.
    /// - Stock p13: 8.104 cfs at time zero.
    /// - BE13b2 derivative: 0.678 cfs.
    ///
    /// The CLI refuses the form with `geometry.inline_structure`.
    pub fn from_bundle_with_centerline_sluice(
        b: &Bundle,
        ic_oracle: Option<&Path>,
    ) -> Result<Self, Refusal> {
        Self::read(
            b,
            ic_oracle,
            Layout::River,
            true,
            Forms::default(),
            InlineOptIns::default(),
        )
    }

    /// Read a finite-difference reach whose structures are lateral weirs to a mesh and the
    /// river bridges that the reach rates itself.
    pub fn from_coupled_bundle(b: &Bundle) -> Result<Self, Refusal> {
        Self::from_coupled_bundle_with_breach(b, false)
    }

    /// [`Self::from_coupled_bundle`], admitting the breach of a lateral weir into a 2D area.
    pub fn from_coupled_bundle_with_breach(
        b: &Bundle,
        allow_breach: bool,
    ) -> Result<Self, Refusal> {
        Self::read(
            b,
            None,
            Layout::MeshLaterals,
            false,
            Forms {
                breach: allow_breach,
                ..Forms::default()
            },
            InlineOptIns::default(),
        )
    }

    /// Read the FD side of an upstream direct 2D interface for qualification runs.
    ///
    /// The caller must pass each trial's mesh discharge to the FD engine. The normal capability
    /// route continues to refuse direct 1D–2D interfaces.
    pub fn from_direct_upstream_mesh_bundle(b: &Bundle) -> Result<Self, Refusal> {
        Self::read(
            b,
            None,
            Layout::DirectUpstreamMesh,
            false,
            Forms::default(),
            InlineOptIns::default(),
        )
    }

    /// Read the FD side of a downstream direct 2D interface for qualification runs: the reach's
    /// last section drains into the attached area.
    ///
    /// The caller must pass each trial's interface stage of the attached area to the FD engine;
    /// the area takes the reach-end flow. Until the area has warmed up, the initial profile
    /// starts provisionally from critical depth at the reach end ([`Self::from_direct_downstream_mesh_bundle_at`]
    /// replaces it). The normal capability route refuses the attachment.
    pub fn from_direct_downstream_mesh_bundle(b: &Bundle) -> Result<Self, Refusal> {
        Self::read(
            b,
            None,
            Layout::DirectDownstreamMesh { stage_bits: None },
            false,
            Forms::default(),
            InlineOptIns::default(),
        )
    }

    /// [`Self::from_direct_downstream_mesh_bundle`] with the initial profile closed at the warmed
    /// area's interface stage `stage` (ft) instead of critical depth.
    pub fn from_direct_downstream_mesh_bundle_at(b: &Bundle, stage: f32) -> Result<Self, Refusal> {
        if !stage.is_finite() {
            return Err(Refusal::invalid(
                "non-finite downstream mesh starting stage",
            ));
        }
        Self::read(
            b,
            None,
            Layout::DirectDownstreamMesh {
                stage_bits: Some(stage.to_bits()),
            },
            false,
            Forms::default(),
            InlineOptIns::default(),
        )
    }

    /// Whether the reach's downstream end drains into a directly attached 2D area.
    pub fn has_downstream_mesh(&self) -> bool {
        self.net.downstream_mesh
    }

    /// The number of storage-area pools the reach solves.
    pub fn pool_count(&self) -> usize {
        self.storage.len()
    }

    /// The node at the reach end attached to a 2D area, or `None` without a direct attachment.
    pub fn direct_mesh_node(&self) -> Option<usize> {
        let reach = self.net.reaches.first()?;
        if self.net.upstream_mesh {
            Some(reach.first)
        } else if self.net.downstream_mesh {
            Some(reach.last)
        } else {
            None
        }
    }

    /// Shortens the simulation window to `end` (which must lie on the computation step grid and
    /// not exceed the plan's original window). Re-plans any restart write targets accordingly.
    pub fn cap_window(&mut self, bundle: &Bundle, end: time::Instant) -> Result<(), String> {
        let start = self.sim_start;
        let comp = self.params.dt_whole_s;
        let span = end - start;
        if span < 0 || comp <= 0 || span % comp != 0 {
            return Err(format!(
                "capped 1D window of {span} s is not a whole number of {comp} s steps"
            ));
        }
        let steps = (span / comp) as usize;
        if steps > self.steps {
            return Err(format!(
                "{}: capped window ({steps} steps) exceeds plan window ({} steps)",
                fast_unsteady_results::bench_window::STOP_AFTER_HOURS_EXCEEDS_WINDOW_KEY,
                self.steps
            ));
        }
        self.steps = steps;
        self.replan_restart_write(bundle);
        Ok(())
    }

    fn read(
        b: &Bundle,
        ic_oracle: Option<&Path>,
        layout: Layout,
        allow_centerline_sluice: bool,
        forms: Forms,
        inline_opt_ins: InlineOptIns,
    ) -> Result<Self, Refusal> {
        let _phase =
            fast_unsteady_results::phases::enter(fast_unsteady_results::phases::Phase::Model);
        let coupled = layout == Layout::MeshLaterals;
        let direct_end = match layout {
            Layout::DirectUpstreamMesh => Some(direct::DirectEnd::Upstream),
            Layout::DirectDownstreamMesh { .. } => Some(direct::DirectEnd::Downstream),
            Layout::River | Layout::MeshLaterals => None,
        };
        // Either end of the reach takes its flow from an attached 2D area at each trial.
        let direct_mesh_inflow = direct_end.is_some();
        let upstream_mesh = direct_end == Some(direct::DirectEnd::Upstream);
        let downstream_mesh = direct_end == Some(direct::DirectEnd::Downstream);
        let s = &b.summary;
        // The river layout is qualified under both rule sets, the 1D + 2D coupling under the 7.0
        // rule set only. The CLI refuses the others first; this keeps direct library callers from
        // solving them.
        let admitted = s
            .ruleset
            .is_some_and(|rules| layout == Layout::River || rules.admits_coupled());
        if !admitted {
            let key = match s.ruleset {
                Some(RuleSet::Hecras66) => "ruleset.hecras_6_6",
                _ => "ruleset.unsupported",
            };
            return Err(Refusal::unsupported(
                key,
                format!(
                    "{}: the 1D engine is not qualified under this rule set and layout",
                    s.file_version
                ),
                "out of scope",
            ));
        }
        let h = &b.h5;
        // The solver reads the preprocessed property tables as they are and never reads
        // `Plan Data/Encroachments`. A river plan is admitted with the plan group and its
        // encroached tables together. Refuse either marker alone, and any beside a 2D area, here
        // too, so a direct library caller cannot solve tables whose construction the engine does
        // not know.
        let river = layout == Layout::River;
        if let Some(feature) =
            fast_unsteady_bundle::capability::encroachment_features_with(h, river)?
                .into_iter()
                .find(|f| {
                    !matches!(
                        f.support,
                        fast_unsteady_bundle::capability::Support::Supported
                    )
                })
        {
            return Err(Refusal::unsupported(
                &feature.key,
                feature.detail,
                "unsteady encroachment qualification",
            ));
        }
        let comp = time::parse_interval(&s.plan.computation_interval)?;
        let outi = time::parse_interval(&s.plan.output_interval)?;
        // The same 1D-only test as `capabilities`, so both give one warm-up theta verdict.
        let one_d_only = !h
            .members("Geometry")?
            .0
            .iter()
            .any(|g| g == "2D Flow Areas");
        let mut params = Params::from_plan_layout(&s.plan_parameters, comp, outi, one_d_only)?;
        if one_d_only && s.ruleset == Some(fast_unsteady_bundle::ruleset::RuleSet::Hecras66) {
            params.enter_warmup_step();
            params.overflow_steps_back = true;
        }
        let initial_attrs = h.attrs("Event Conditions/Unsteady/Initial Conditions")?;
        let restart_start =
            initial_attrs.get("Startup Mode").and_then(|v| v.as_text()) == Some("Restart File");
        if direct_mesh_inflow && (restart_start || params.warmup_steps != 0) {
            return Err(Refusal::unsupported(
                if downstream_mesh {
                    "network.direct_downstream_mesh"
                } else {
                    "network.direct_upstream_mesh"
                },
                "expected a computed start and zero combined warmup steps",
                "P4C",
            ));
        }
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
        let native_storage_rows = i32s(&format!("{SK}/IROWZSA"))?;
        let direct = direct_end
            .map(|end| direct::DirectUpstream::read(h, &native_storage_rows, end))
            .transpose()?;
        // Pools beside the mesh laterals of a lateral-coupled layout.
        let coupled_pools = if coupled {
            coupled_pools::read(h, &native_storage_rows)?
        } else {
            None
        };
        let storage_rows = direct
            .as_ref()
            .map(|direct| direct.pool_rows)
            .or(coupled_pools
                .as_ref()
                .map(|pools| pools.pool_rows.as_slice()))
            .unwrap_or(native_storage_rows.as_slice());
        // Pools bound by a direct or coupled reader: their skyline rows come from it and no
        // reach end attaches to them.
        let bound_pools = direct_mesh_inflow || coupled_pools.is_some();
        // The 1D schematic and steady profile still use an ordinary external endpoint at the
        // attached end. The transient equation at that endpoint takes its flow from the caller
        // for every trial.
        let upstream_type = if upstream_mesh {
            vec![0]
        } else {
            i32s(&format!("{RC}/IUSTYP"))?
        };
        let downstream_type = if downstream_mesh {
            vec![0]
        } else {
            i32s(&format!("{RC}/IDSTYP"))?
        };
        let compound =
            fast_unsteady_bundle::storage_connection::compound_river_storage_supported(h)?;
        let gated_pool_pair = fast_unsteady_bundle::storage_connection::inline_with_gated_pair(h)?;
        let storage_weir_family =
            compound || gated_pool_pair || fast_unsteady_bundle::storage_connection::supported(h)?;
        // Rated crossings beside several pool laterals, only when the caller opted in; under the
        // 6.6 rule set, any structure network no dedicated form covers.
        let pool_network = if layout == Layout::River && !storage_weir_family {
            fast_unsteady_bundle::lateral_weir::network(h, s.ruleset, forms.pool_network)?
        } else {
            None
        };
        // End type 5: a storage area heads the reach.
        let pool_head = pool_network.is_some() && upstream_type.contains(&5);
        // 6.6 numbers the storage rows among the section rows, so the network binds them by table.
        let hecras_6_6 = s.ruleset == Some(fast_unsteady_bundle::ruleset::RuleSet::Hecras66);
        let interior_pools =
            pool_network.is_some() && hecras_6_6 && storage_rows.iter().any(|&row| row != 0);
        let pools_by_table = compound || pool_head || interior_pools;
        let sa = "Geometry/GeomPreprocess/Storage Areas";
        let nsac = if bound_pools {
            vec![0; storage_rows.len()]
        } else if pools_by_table {
            i32s(&format!("{sa}/NSAC"))?
        } else {
            Vec::new()
        };
        let nsacon = if pools_by_table && nsac.iter().any(|&count| count != 0) {
            i32s(&format!("{sa}/NSACON"))?
        } else {
            Vec::new()
        };
        let mut net = Network::new_with_storage(
            nodes,
            nrow,
            &i32s(&format!("{SK}/IROWZ"))?,
            &i32s(&format!("{RC}/ICSU"))?,
            &i32s(&format!("{RC}/ICSD"))?,
            &upstream_type,
            &downstream_type,
            &nucon,
            &i32s(&format!("{RC}/NDCON"))?,
            &i32s(&format!("{RC}/NNUCON"))?,
            &i32s(&format!("{RC}/NNDCON"))?,
            &f32s(&format!("{RC}/QSIGNU"))?,
            &f32s(&format!("{RC}/QSIGND"))?,
            width,
            if pools_by_table || bound_pools {
                storage_rows
            } else {
                &[]
            },
            &nsac,
            &nsacon,
        )?;
        if compound
            && net
                .reaches
                .iter()
                .any(|reach| matches!(reach.upstream, EndKind::StorageStage { .. }))
        {
            return Err(Refusal::unsupported(
                "network.reach_end_type",
                "a storage area heads a reach of the compound pool topology",
                "P2",
            ));
        }
        net.upstream_mesh = upstream_mesh;
        net.downstream_mesh = downstream_mesh;
        if let Layout::DirectDownstreamMesh {
            stage_bits: Some(bits),
        } = layout
        {
            net.mesh_end_stage = Some(f32::from_bits(bits));
        }
        net.mesh_pools = coupled_pools.is_some();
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
        // The direct and coupled mesh layouts and the pool network all list their lateral rows.
        let listed_laterals = direct
            .as_ref()
            .map(|direct| direct.laterals.as_slice())
            .or(coupled_pools
                .as_ref()
                .map(|pools| pools.laterals.as_slice()))
            .or(pool_network.as_ref().map(|net| net.laterals.as_slice()));
        let pool_links = pool_network
            .as_ref()
            .map_or(&[][..], |net| net.links.as_slice());
        let rated_links = pool_network
            .as_ref()
            .map_or(&[][..], |net| net.rated.as_slice());
        let mut additional_lateral_weirs = Vec::new();
        let mut lateral_weir = if let Some(ids) = listed_laterals {
            let network = pool_network.is_some();
            let mut laterals = ids.iter().map(|&id| {
                crate::lateral_weir::read_at(
                    b,
                    &net,
                    &profile,
                    storage_rows,
                    params.gravity,
                    id,
                    network,
                )
            });
            let first = laterals.next().transpose()?;
            additional_lateral_weirs.extend(laterals.collect::<Result<Vec<_>, _>>()?);
            first
        } else if compound {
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
                storage_rows,
                params.gravity,
                2,
                false,
            )?);
            Some(crate::lateral_weir::read_at(
                b,
                &net,
                &profile,
                storage_rows,
                params.gravity,
                1,
                false,
            )?)
        } else if fast_unsteady_bundle::lateral_weir::supported(h)?
            || (forms.lateral_gate_and_culvert
                && layout == Layout::River
                && fast_unsteady_bundle::lateral_weir::supported_gate_and_culvert(h)?)
        {
            Some(crate::lateral_weir::read(
                b,
                &net,
                &profile,
                storage_rows,
                params.gravity,
            )?)
        } else {
            None
        };
        let mut served = std::collections::BTreeMap::new();
        for weir in lateral_weir.iter_mut().chain(&mut additional_lateral_weirs) {
            if let Some(pool) = weir.pool_index() {
                let count = served.entry(pool).or_insert(0);
                weir.pool_slot = *count;
                *count += 1;
            }
        }
        let lateral_pool = lateral_weir.as_ref().and_then(|weir| weir.pool_index());
        // Pool rows that a lateral serves: one outside the pool network, where the pools of all
        // the laterals, links and reach ends count once each.
        let lateral_pool_rows = if pool_network.is_some() {
            for (pool, ends) in net.storage_attachments.iter().enumerate() {
                if !ends.is_empty() {
                    served.entry(pool).or_insert(0);
                }
            }
            for &link in pool_links.iter().chain(rated_links) {
                for pool in crate::storage_connection::link_pools(h, link)? {
                    served.entry(pool).or_insert(0);
                }
            }
            served.len()
        } else {
            usize::from(lateral_pool.is_some())
        };
        let pump = crate::structure_pump::read(b, forms)?;
        let mut pool_rows: Vec<_> = storage_rows.iter().copied().filter(|&r| r != 0).collect();
        pool_rows.sort_unstable();
        if nrow != 2 * nodes + pool_rows.len()
            || (!compound
                && !interior_pools
                && !pool_rows
                    .iter()
                    .map(|&r| r as usize)
                    .eq(2 * nodes + 1..=nrow))
            || (!bound_pools && !storage_weir_family && pool_rows.len() != lateral_pool_rows)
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
            // Pool laterals and pool rows are admitted only as the coupled pool reader bound them.
            let pools_bound = coupled_pools.is_some();
            if net.reaches.len() != 1
                || (lateral_weir.is_some() && !pools_bound)
                || storage_weir_family
                || (!pool_rows.is_empty() && !pools_bound)
            {
                return Err(Refusal::unsupported(
                    "network.mesh_coupling",
                    "mesh coupling requires a single reach with no active storage rows",
                    "P4C",
                ));
            }
            crate::lateral_mesh::read(
                b,
                &xs,
                |node| node_map.is_section(node),
                Some(params.gravity),
                forms.breach,
            )?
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
        // A station's rule set is labelled with its name.
        let rule_station = pump.as_ref().map(|station| station.name.as_str());
        let mut inline_overflows = crate::structure_path::InlineOverflow::read(
            b,
            &net,
            &node_map,
            allow_centerline_sluice || forms.centerline_gate,
            forms,
            rule_station,
            inline_opt_ins,
            params.gravity,
        )?;
        // HEC-RAS 6.6 starts the headwater search from these trials (BaldEagle p01, ContExp p01,
        // p03 and p04: the start profile is bitwise with them, 0.0025 ft off without).
        if inline_opt_ins.gate_trials || hecras_6_6 {
            inline_overflows
                .iter_mut()
                .for_each(crate::structure_path::InlineOverflow::use_gate_trials);
        }
        // The start rows of BaldEagleDamBrk p03 to p11 (6.6) come from a search that begins at the
        // gate sill.
        if hecras_6_6 {
            inline_overflows
                .iter_mut()
                .for_each(crate::structure_path::InlineOverflow::use_sill_start);
        }
        if forms.breach && layout == Layout::River {
            let refusal = |detail: String| Refusal::unsupported(crate::breach::KEY, detail, "P2");
            let sidecar = std::fs::read(&s.boundary_sidecar.path)
                .map_err(|err| Refusal::invalid(format!("boundary sidecar: {err}")))?;
            let records =
                crate::breach::read_records(&String::from_utf8_lossy(&sidecar)).map_err(refusal)?;
            for record in &records {
                let inline = inline_overflows
                    .iter_mut()
                    .find(|s| s.schematic_node + 1 == record.node);
                let lateral = lateral_weir
                    .iter_mut()
                    .chain(&mut additional_lateral_weirs)
                    .find(|w| w.schematic_node + 1 == record.node);
                match (inline, lateral) {
                    (Some(inline), None) => inline.bind_breach(record)?,
                    (None, Some(lateral)) => lateral.bind_breach(record)?,
                    _ => {
                        return Err(refusal(format!(
                            "the breach record of node {} matches no inline or lateral structure",
                            record.node
                        )));
                    }
                }
            }
        } else if layout == Layout::River
            && !allow_centerline_sluice
            && fast_unsteady_bundle::breach::requires_routing(b)
        {
            // The bundle report refuses the plan first; this keeps library callers from solving it
            // without its breach. The centerline qualification reader is exempt.
            return Err(Refusal::unsupported(
                crate::breach::KEY,
                "active or unresolved breach",
                "P3",
            ));
        }
        // In the pool network the inline structure and the laterals work independently: every
        // lateral is an uncontrolled weir into a pool, so there is no lateral rule set to read.
        let lateral_rules = if let (Some(weir), Some(inline)) =
            (&lateral_weir, inline_overflows.first())
            && pool_network.is_none()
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
        // The lateral reader has accepted every internal boundary of a coupled layout, so its
        // lateral rows may sit beside the rated crossings, as in the direct mesh layout.
        let validated = if pool_network.is_some() {
            match s.ruleset {
                Some(RuleSet::Hecras66) => crate::structure_bridge::VALIDATED_NETWORK_66,
                _ => crate::structure_bridge::VALIDATED_NETWORK,
            }
        } else if coupled || direct_mesh_inflow {
            crate::structure_bridge::VALIDATED_LATERALS
        } else {
            &[]
        };
        let bridges = crate::structure_bridge::Bridge::read_beside(b, &net, validated)?;
        if coupled {
            accounts::check_coupled_crossings(b, &bridges)?;
        }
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
        let core_switches = CoreSwitches::from_env().map_err(Refusal::invalid)?;
        let encroached = h.exists(fast_unsteady_bundle::capability::ENCROACHMENT_TABLE_MARKER)?;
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
            let mut table = XsTable::new(&rows, sc, i)?;
            table.set_encroached(encroached);
            table.set_pilot_tie_first_row(core_switches.pilot_tie_first_row);
            table.set_pilot_below_top_from_invert(core_switches.pilot_below_top_from_invert);
            tables.push(table);
        }

        // Reach lengths to the next node downstream, as the preprocessor stores them for the
        // solver: channel SLGCH and overbank SLGV (= (left + right)/2).
        let lc = xp("SLGCH")?;
        let len_ob = xp("SLGV")?;
        let unsteady_losses = unsteady_loss_coefficients(h, nodes)?;
        let minor_losses = minor_loss_coefficients(h, nodes)?;

        // Boundaries.
        let bc = if direct_mesh_inflow {
            Boundaries::read_with_mesh(b, nodes)?
        } else {
            Boundaries::read(b, nodes)?
        };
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
        let structure = |segment: usize| {
            bridges.contains_key(&segment) || inline_overflows.iter().any(|s| s.upstream == segment)
        };
        let lateral_inflow =
            crate::lateral_inflow::read(reach_inflows, &node_map, &net, &len_ob, structure)?;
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
        // The preprocessor includes placeholders for DW areas in IROWZSA; bound coupled pools
        // keep only their own rows.
        let active_storage_rows = if coupled && coupled_pools.is_none() {
            &[][..]
        } else {
            storage_rows
        };
        let levels;
        let unset_level = if pool_head {
            let text = std::fs::read_to_string(&s.boundary_sidecar.path)
                .map_err(|err| Refusal::invalid(format!("boundary sidecar: {err}")))?;
            levels = crate::steady::ic::read_pool_levels(&text, &net, storage_rows.len())?;
            UnsetLevel::Listed(&levels)
        } else if bound_pools {
            // Pools bound beside a mesh may be unauthored; they start empty at their minimum.
            UnsetLevel::Empty
        } else if hecras_6_6 && (pool_network.is_some() || lateral_weir.is_some()) {
            UnsetLevel::River
        } else {
            UnsetLevel::Refuse
        };
        let mut storage = crate::storage::read(
            b,
            active_storage_rows,
            pool_inflows,
            pump.is_some() || gated_pool_pair || pool_network.is_some(),
            unset_level,
        )?;
        let pump = pump
            .map(|station| station.bind(&storage, lateral_pool, &net))
            .transpose()?;
        let pump_rules = match &pump {
            Some(pump) => {
                let text = std::fs::read_to_string(&s.boundary_sidecar.path)
                    .map_err(|err| Refusal::invalid(format!("boundary sidecar: {err}")))?;
                crate::structure_rules::InlineRules::read_pump(
                    &text,
                    &node_map,
                    &pump.station.name,
                )?
            }
            None => None,
        };
        if let (Some(rules), Some(pump)) = (&pump_rules, &pump) {
            check_pump_rules(rules, pump, &inline_overflows)?;
        }
        // Rules and ramps fix each pump's status once per step, before the iterations.
        let pump_switch_once = pump.as_ref().is_some_and(|pump| {
            pump_rules.is_some()
                || pump.station.has_ramps()
                || core_switches.pump_switch_accepted_stage
        });
        if (storage_weir_family || lateral_pool.is_some() || !rated_links.is_empty())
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
                None,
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
            let mut links =
                crate::storage_connection::read_links(b, &storage, &profile, pool_links)?;
            if !rated_links.is_empty() {
                links.extend(crate::storage_connection::read(
                    b,
                    &storage,
                    &profile,
                    params.gravity,
                    false,
                    Some(rated_links),
                )?);
                // Results list a pool's connections in geometry order.
                links.sort_by_key(|link| link.structure);
            }
            links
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
                use crate::structure_rules::ConnectionSource::{
                    GateOpening, GateTarget, PoolInflow, PoolStage,
                };
                match source {
                    GateOpening => storage_gate.is_none_or(|gate| gate.schematic_node != node),
                    PoolInflow => !gated_pool_pair || node >= storage.len(),
                    // Sources of pump rules only.
                    PoolStage | GateTarget => true,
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
            bc_up.push(if reach.upstream == EndKind::External && !upstream_mesh {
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
            bc_down.push(
                if reach.downstream == EndKind::External && downstream_mesh {
                    // The attached area closes this end with the flow it takes at each trial.
                    None
                } else if reach.downstream == EndKind::External {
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
                },
            );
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
                [has_crossings, has_laterals, hecras_6_6],
            )
            .map(|mut steady| {
                // Mesh laterals need the lateral sidecar records but not the finite-difference
                // repeated lateral-profile pass.
                steady.lateral = lateral_weir.is_some() && !direct_mesh_inflow;
                Some(steady)
            })
        } else if bridges.is_empty() {
            SteadyModel::build(sidecar, &net, &stations, &params, hecras_6_6).map(Some)
        } else {
            Ok(None)
        };
        // An encroachment plan: the steady initial profile takes the encroachment stations the
        // encroached property tables were built with.
        let steady = match steady {
            Ok(Some(mut model)) => {
                if let Some(stations) = encroachment_stations(h, xs.len())? {
                    model.encroach(&stations)?;
                }
                Ok(Some(model))
            }
            other => other,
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
        let startup_weir = lateral_weir.as_ref().filter(|_| {
            // HEC-RAS 6.6 with warm-up steps leaves every lateral exchange to them, however
            // large it is (LatMultXS p01 with its crest cut below the river at the start).
            !(hecras_6_6 && params.warmup_steps > 0)
                && !direct_mesh_inflow
                && !compound
                && pump.is_none()
                && !lateral_warmup
                && lateral_rules.is_none()
        });
        let mut restart = None;
        let mut prescribed_start = false;
        let (ic, steady, steady_state, initial_pool_spill, inline_starts) = match ic_oracle {
            None if restart_start => {
                if !storage.is_empty() || !inline_overflows.is_empty() || lateral_weir.is_some() {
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
                    entered: None,
                };
                restart = Some(RestartStages {
                    sections: saved.stage,
                    crossings,
                });
                (ic, steady?, Default::default(), 0.0, Vec::new())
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
                let (st, spill, inline_starts) = steady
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
                        .map(|(_, prof, spill)| (prof.state, spill, prof.inline_starts))
                        .or_else(|_| {
                            InitialState::computed(b, s, &net)
                                .map(|(_, prof)| (prof.state, 0.0, Vec::new()))
                        })
                        .ok()
                    })
                    .unwrap_or_default();
                (ic, steady, st, spill, inline_starts)
            }
            None => {
                let steady = steady?.ok_or_else(|| Refusal::invalid("missing steady geometry"))?;
                let (ic, prof, spill) = InitialState::computed_structures_with_pools(
                    b,
                    &steady,
                    &net,
                    &bridges,
                    &inline_overflows,
                    startup_weir,
                    stage,
                    &storage,
                    &lateral_inflow,
                )?;
                prescribed_start = prof.prescribed;
                (ic, Some(steady), prof.state, spill, prof.inline_starts)
            }
        };
        set_unset_levels(
            &mut storage,
            &net,
            lateral_weir.iter().chain(&additional_lateral_weirs),
            steady.as_ref(),
            &ic,
        )?;
        // The computed start checks only the first lateral weir for flow at time zero. In the
        // pool network, hold every further weir to the same test.
        if pool_network.is_some()
            && !prescribed_start
            && startup_weir.is_some()
            && additional_lateral_weirs
                .iter()
                .any(|weir| !weir.is_dry(&ic.z))
        {
            return Err(Refusal::unsupported(
                "structure.lateral_wet_start",
                "a further lateral weir is not dry in the computed start",
                "P2",
            ));
        }
        if let Some(pump) = &pump
            && let crate::structure_pump::Source::Section(inlet) = pump.source
            && !pump.station.inactive_at(ic.z[inlet])
        {
            return Err(Refusal::unsupported(
                "structure.pump_station",
                "pump needs an inactive computed start",
                "P2",
            ));
        }
        let outputs = crate::outputs::OutputSpec::read(b, &tables, comp, nodes)?;
        let mut model = Self {
            params,
            lpi,
            net,
            tables,
            inline_overflows,
            bridges,
            routing: None,
            bridge_curve_memory: false,
            len_ch: lc,
            len_ob,
            unsteady_losses,
            minor_losses,
            bc,
            lateral_inflow,
            storage,
            storage_weirs,
            pump,
            pump_rules,
            pump_switch_once,
            lateral_weir,
            additional_lateral_weirs,
            lateral_rules,
            initial_pool_spill,
            inline_starts,
            mesh_laterals,
            mesh_lateral_stability,
            bc_up,
            bc_down,
            system: SkylineSystem::new(profile.clone()),
            profile,
            ic,
            restart,
            restart_write: None,
            steady,
            steady_state,
            xs,
            sim_start: start,
            sim_end: end,
            steps,
            out_stride: (outi / comp) as usize,
            outputs,
        };
        // The step loop (shared by the river, coupled and direct-mesh layouts) refuses
        // critical-boundary slicing combined with other per-step state at the first sliced step.
        // Predicting it here keeps `capabilities` equal to `solve`.
        crate::time_slice::preflight(&model)?;
        model.restart_write = crate::restart_write::plan(b, &model, restart_start, false);
        Ok(model)
    }
}

/// Hold the pump rules to their station: it is all they may drive, and the inlet pool's level
/// and the target of a single inline gate are all they may read from a structure.
fn check_pump_rules(
    rules: &crate::structure_rules::InlineRules,
    pump: &crate::structure_pump::Connection,
    inline_overflows: &[crate::structure_path::InlineOverflow],
) -> Result<(), Refusal> {
    use crate::structure_pump::Source;
    use crate::structure_rules::ConnectionSource;
    rules.check_pumps(
        &pump.station.group_name,
        &pump.station.pump_names,
        pump.station.capacity(),
    )?;
    let supported = rules.structure_sources().next().is_none()
        && rules.pool_sources().all(|(node, source)| match source {
            ConnectionSource::PoolStage => {
                matches!(pump.source, Source::Pool { pool, .. } if pool == node)
            }
            ConnectionSource::GateTarget => inline_overflows.iter().any(|inline| {
                inline.schematic_node + 1 == node
                    && inline
                        .rules
                        .as_ref()
                        .is_some_and(|rules| rules.gate_count() == 1)
            }),
            ConnectionSource::GateOpening | ConnectionSource::PoolInflow => false,
        });
    if !supported {
        return Err(Refusal::unsupported(
            "bc.rule_source",
            "pump rule source is outside the inlet pool or one inline gate",
            "P2",
        ));
    }
    Ok(())
}

/// Reads the encroachment stations the property tables were built with: the `Encroachment_L_R`
/// dataset, left stations in its first row and right stations in its second, one column per
/// cross section in geometry order. `None` when the dataset is absent.
fn encroachment_stations(
    h: &fast_unsteady_bundle::hdf::H5,
    nodes: usize,
) -> Result<Option<Vec<[f32; 2]>>, Refusal> {
    use fast_unsteady_bundle::capability::ENCROACHMENT_TABLE_MARKER;
    if !h.exists(ENCROACHMENT_TABLE_MARKER)? {
        return Ok(None);
    }
    let (shape, values) = h
        .f32_array(ENCROACHMENT_TABLE_MARKER)
        .map_err(|e| Refusal::invalid(format!("encroachment stations: {e}")))?;
    if shape != [2, nodes as u64] || values.len() != 2 * nodes {
        return Err(Refusal::invalid(format!(
            "encroachment stations of shape {shape:?} for {nodes} cross sections"
        )));
    }
    Ok(Some(
        (0..nodes).map(|k| [values[k], values[nodes + k]]).collect(),
    ))
}

/// Reads the cross section minor loss coefficients in geometry order. Unset (NaN) is no loss;
/// `None` when the column is absent or every value is zero.
fn minor_loss_coefficients(
    h: &fast_unsteady_bundle::hdf::H5,
    nodes: usize,
) -> Result<Option<Vec<f32>>, Refusal> {
    const XS: &str = "Geometry/Cross Sections/Attributes";
    if !h.has_compound_member(XS, "Minor Loss").unwrap_or(false) {
        return Ok(None);
    }
    let values: Vec<f32> = h
        .compound_f32(XS, "Minor Loss")
        .map_err(|e| Refusal::invalid(format!("cross section Minor Loss: {e}")))?
        .into_iter()
        .map(|k| if k.is_nan() { 0.0 } else { k })
        .collect();
    if values.iter().all(|&k| k == 0.0) {
        return Ok(None);
    }
    if values.len() != nodes {
        return Err(Refusal::unsupported(
            "geometry.xs_minor_loss",
            "cross section minor loss coefficients do not map one-to-one onto nodes",
            "P2",
        ));
    }
    if values.iter().any(|k| k.is_infinite() || *k < 0.0) {
        return Err(Refusal::invalid(
            "invalid cross section minor loss coefficient",
        ));
    }
    Ok(Some(values))
}

impl Model {
    /// The model applies a cross section minor loss.
    pub fn applies_minor_loss(&self) -> bool {
        self.minor_losses.is_some()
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
