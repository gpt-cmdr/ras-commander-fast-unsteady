//! Same-mesh SA/2D connections in the diffusion-wave run (design C, gate C2).
//!
//! In the qualified form (`Use 2D for Overflow`), native routes the overflow through the
//! connection's own mesh faces with the ordinary face equations, but over the structure's crest
//! instead of the terrain: each connection face takes the section of the printed crest profile
//! over its weir-station interval, as table rows at elevation knots (`install_crest_sections`).
//! A stepped face's table is not read above its last knot: the run stops first
//! (`SameMeshLink::check_crest_reads`), unless the caller opted in to the section's extension
//! there (`SameMeshLink::extend_above_last_knot`).
//! Gate openings move water between the headwater and tailwater cells of the face interval that
//! holds their station, beside the face's own crest flux. A gate is evaluated once per outer
//! iteration of the DW step, at the stage entering it, and holds that flow inside the iteration
//! (`dw::InteriorFlux`); a tabulated gate also carries the upstream cell's tangent. Each
//! structure's flow is relaxed from one outer iteration to the next, on a local grid too, and a
//! moving flow takes another one (`gate_coupling`, `dw_partial::LocalTransfers`). The law
//! (`Gate::law`) covers weir flow through the opening, free and submerged sluice flow and reverse
//! flow. A run stops when it would take a submerged state outside the graded band
//! (`SameMeshLink::check_gate_state`).
//!
//! An outlet rating curve beside the gates is one more transfer, between the cells of the interval
//! that holds the curve's station (`same_mesh_outlet`).

use crate::cell_beds::CellBeds;
use crate::coupling::Series;
use crate::dw::{Transfer, TransferMode};
use crate::gate_coupling::FlowTolerance;
use crate::geometry::{FlowArea, Geometry};
use crate::plan_gravity::plan_two_g;
use crate::same_mesh::{CREST_ABOVE_LAST_KNOT_KEY, GATE_RANGE_KEY};
use crate::same_mesh_breach::{BreachState, LinkBreach};
use crate::same_mesh_culvert::Culvert;
use crate::same_mesh_layout::SameMeshLayout;
use crate::same_mesh_outlet::OutletCurve;
use crate::same_mesh_weir::{Overflow as EquationOverflow, WeirWater};
use fast_unsteady_bundle::{Bundle, ruleset::RuleSet};
use fast_unsteady_fd1d::structure_user_gate::UserGateCurve;
use fast_unsteady_fd1d::weir_submergence::broad_crest_factor;
use fast_unsteady_results::twod::{BreachRow, MeshLinkGeometry, MeshLinkSample};
use std::sync::{Arc, Mutex};

const GATES: &str = "Geometry/Structures/Gate Groups/Attributes";
const TABLES: &str = "Geometry/Structures/Table Info";
const PROFILES: &str = "Geometry/Structures/Profile Data";

/// One gate opening: its interval face and the cells on each side.
#[derive(Debug, Clone)]
struct Opening {
    face: usize,
    headwater_cell: usize,
    tailwater_cell: usize,
}

/// The single qualified sluice gate group of a connection.
#[derive(Debug)]
struct Gate {
    width: f32,
    height: f32,
    invert: f32,
    sluice_coefficient: f32,
    orifice_coefficient: f32,
    weir_coefficient: f32,
    /// The group's spillway is broad-crested, the only weir form below the opening here.
    broad_crested: bool,
    /// Twice the plan's `Gravity` (see `plan_two_g`), in float32.
    two_g: f32,
    openings: Vec<Opening>,
    schedule: Series,
}

#[derive(Debug)]
pub(crate) struct SameMeshLink {
    pub(crate) layout: SameMeshLayout,
    gate: Option<Arc<Gate>>,
    /// The outlet rating curve beside the gates.
    outlet: Option<Arc<OutletCurve>>,
    culvert: Option<Arc<Culvert>>,
    equation_overflow: Option<EquationOverflow>,
    user_curve: Option<UserGateCurve>,
    /// Each connection face's crest table, in `layout.faces` order.
    crest: Vec<CrestRange>,
    zero_initial_weir_flow: bool,
    /// Station of the lowest point of the structure's centerline profile (weir axis), NaN
    /// without a profile. A connection without an outlet reports its `Structure Variables`
    /// stages at the face interval that holds it.
    weir_low_station: f32,
    /// The caller opted in to reading stepped faces above their last knot.
    extends_above_last_knot: bool,
    reads: Mutex<CapRowTally>,
    /// The highest submergence of a weir-equation crest over the accepted steps, and the hour it
    /// first reached [`DROWNED_FROM`].
    drowned: Mutex<(f32, f32)>,
    /// The breach's parameters, read-only: its run state is a [`BreachState`] of the run.
    breach: Option<Arc<LinkBreach>>,
}

impl SameMeshLink {
    /// Read every same-mesh connection and give its faces the crest section.
    ///
    /// Solves that share a pooled bundle also share one edited geometry. The edit depends only on
    /// the bundle and the process-wide rule switches, and it starts from the geometry every one
    /// of them reads. `lower_beds` says whether the equation set, fixed by the bundle, takes a
    /// crest just below a cell as the cell's bed ([`lower_beds_to_crests`]).
    pub(crate) fn read_all(
        bundle: &Bundle,
        geometry: &mut Geometry,
        lower_beds: bool,
    ) -> Result<Vec<Self>, String> {
        let read_into = |geometry: &mut Geometry| {
            let links = Self::read_into(bundle, geometry)?;
            for link in links.iter().filter(|_| lower_beds) {
                lower_beds_to_crests(&mut geometry.areas[link.layout.area], &link.layout.faces);
            }
            Ok::<_, String>(links)
        };
        if !bundle.is_shared() {
            return read_into(geometry);
        }
        let read = bundle.shared("2d.same_mesh", || {
            let mut edited = geometry.share();
            let links = read_into(&mut edited)?;
            Ok::<_, String>((edited.without_memos(), links))
        })?;
        let (edited, links) = &*read;
        *geometry = edited.share();
        Ok(links.iter().map(Self::share).collect())
    }

    /// The same connection for another run, with a read tally of its own.
    fn share(&self) -> Self {
        Self {
            layout: self.layout.clone(),
            gate: self.gate.clone(),
            outlet: self.outlet.clone(),
            culvert: self.culvert.clone(),
            equation_overflow: self.equation_overflow.clone(),
            user_curve: self.user_curve.clone(),
            crest: self.crest.clone(),
            zero_initial_weir_flow: self.zero_initial_weir_flow,
            weir_low_station: self.weir_low_station,
            extends_above_last_knot: self.extends_above_last_knot,
            reads: Mutex::default(),
            drowned: Mutex::default(),
            breach: self.breach.clone(),
        }
    }

    fn read_into(bundle: &Bundle, geometry: &mut Geometry) -> Result<Vec<Self>, String> {
        let layouts = SameMeshLayout::read_all(bundle, geometry)?;
        if layouts.is_empty() {
            return Ok(Vec::new());
        }
        // The route precheck refuses these first; the reader repeats the guard so a direct
        // `Model::read` cannot route a connection outside the qualified form.
        let refused: Vec<_> = crate::same_mesh::classify(bundle)?
            .into_iter()
            .filter(|c| !c.is_qualified())
            .map(|c| c.detail())
            .collect();
        if !refused.is_empty() {
            return Err(refused.join("; "));
        }
        let ruleset = bundle.summary.ruleset.unwrap_or(RuleSet::Hecras70);
        let h = &bundle.h5;
        let two_g = plan_two_g(h)?;
        let sidecar =
            std::fs::read(&bundle.summary.boundary_sidecar.path).map_err(|e| e.to_string())?;
        let sidecar = String::from_utf8_lossy(&sidecar);
        let (structures, gate_fields) = if h.exists(GATES)? {
            (
                h.compound_number(GATES, "Structure ID")?,
                [
                    "Width",
                    "Height",
                    "Invert",
                    "Sluice Coef",
                    "Orifice Coef",
                    "Weir Coef",
                ]
                .map(|field| h.compound_f32(GATES, field)),
            )
        } else {
            (Vec::new(), std::array::from_fn(|_| Ok(Vec::new())))
        };
        // A group without this field is treated as not broad-crested.
        let shapes = h
            .compound_strings(GATES, &["Spillway Shape"])
            .unwrap_or_default();
        let [widths, heights, inverts, sluice, orifice, weir] = gate_fields;
        let (widths, heights, inverts) = (widths?, heights?, inverts?);
        let (sluice, orifice, weir) = (sluice?, orifice?, weir?);
        let mut links = Vec::with_capacity(layouts.len());

        let switches = crate::rule_switches::switches();
        let zero_initial_weir_flow = switches.zero_initial_weir_flow;
        // The classifier has refused any connection whose culverts or weir-equation overflow are
        // outside the implemented forms, and any bundle without these columns.
        let culvert_counts = h
            .compound_number("Geometry/Structures/Attributes", "Culvert Groups")
            .unwrap_or_default();
        let overflow_modes = h
            .compound_number("Geometry/Structures/Attributes", "Use 2D for Overflow")
            .unwrap_or_default();
        let breaches = crate::breach::read(&sidecar, two_g)?;
        let design_heads = if breaches.is_empty() {
            Vec::new()
        } else {
            h.compound_f32("Geometry/Structures/Attributes", "Weir Design EG Head")?
        };
        let low_stations = weir_low_stations(bundle)?;
        let (methods, curve_sets) = if switches.same_mesh_user_gate && !structures.is_empty() {
            (
                h.compound_number(GATES, "Method")?,
                h.compound_strings(GATES, &["User Curve Set"])?,
            )
        } else {
            (Vec::new(), Vec::new())
        };
        for layout in layouts {
            let mut user_curve = None;
            let gate = match layout.gates.as_slice() {
                [] => None,
                [group] => {
                    let row = structures
                        .iter()
                        .position(|&id| id == layout.structure as f64)
                        .ok_or_else(|| format!("{}: gate group row is missing", layout.name))?;
                    let node = usize::try_from(layout.node_pointer)
                        .map_err(|_| format!("{}: invalid node pointer", layout.name))?;
                    if methods.get(row) == Some(&4.0) {
                        user_curve = Some(
                            UserGateCurve::read_connection(
                                h,
                                layout.structure,
                                &curve_sets[row][0],
                            )
                            .map_err(|error| error.to_string())?,
                        );
                    }
                    let openings = group
                        .openings
                        .iter()
                        .map(|opening| Opening {
                            face: layout.faces[layout.interval(opening.station)],
                            headwater_cell: opening.headwater_cell,
                            tailwater_cell: opening.tailwater_cell,
                        })
                        .collect();
                    Some(Arc::new(Gate {
                        width: widths[row],
                        height: heights[row],
                        invert: inverts[row],
                        sluice_coefficient: sluice[row],
                        orifice_coefficient: orifice[row],
                        weir_coefficient: weir[row],
                        broad_crested: shapes.get(row).is_some_and(|s| s[0] == "Broad Crested"),
                        two_g,
                        openings,
                        schedule: Series::gate(
                            &sidecar,
                            node,
                            &group.name,
                            bundle.summary.written_by,
                        )?,
                    }))
                }
                _ => return Err(format!("{}: more than one gate group", layout.name)),
            };
            let outlet = OutletCurve::read(h, &geometry.areas[layout.area], &layout)?.map(Arc::new);
            let culvert = if culvert_counts
                .get(layout.structure)
                .is_some_and(|&count| count > 0.0)
            {
                Some(Arc::new(Culvert::read(
                    bundle,
                    &geometry.areas[layout.area],
                    &layout,
                    two_g * 0.5,
                )?))
            } else {
                None
            };
            let equation_overflow = if overflow_modes.get(layout.structure) == Some(&0.0) {
                let area = &geometry.areas[layout.area];
                let weir = EquationOverflow::read(bundle, area, &layout)?;
                if gate.is_none() && culvert.is_none() {
                    refuse_raised_crest(&layout.name, &weir)?;
                }
                Some(weir)
            } else {
                None
            };
            let prepared = prepare_crest(&layout.crest, &layout.stations);
            let crest = install_crest_sections(geometry, &layout, &prepared)?;
            let weir_low_station = low_stations
                .get(layout.structure)
                .copied()
                .unwrap_or(f32::NAN);
            let record = match usize::try_from(layout.node_pointer) {
                Ok(node) => crate::breach::for_node(bundle, &breaches, node)?,
                Err(_) => None,
            };
            if record.is_some() && ruleset != RuleSet::Hecras70 {
                return Err(format!(
                    "{}: a breach under the {} rule set is unsupported",
                    layout.name,
                    ruleset.name()
                ));
            }
            let breach = match record {
                Some(_) if culvert.is_some() || equation_overflow.is_some() || outlet.is_some() => {
                    return Err(format!(
                        "{}: a breach beside culverts, weir-equation overflow or an outlet rating \
                         curve is unsupported",
                        layout.name
                    ));
                }
                Some(input) => {
                    let design_head = design_heads[layout.structure];
                    Some(Arc::new(LinkBreach::new(input, &layout, design_head)?))
                }
                None => None,
            };
            links.push(Self {
                breach,
                layout,
                gate,
                outlet,
                culvert,
                equation_overflow,
                user_curve,
                crest,
                zero_initial_weir_flow,
                weir_low_station,
                extends_above_last_knot: false,
                reads: Mutex::default(),
                drowned: Mutex::default(),
            });
        }
        Ok(links)
    }

    /// Opt in to reading stepped faces above their last knot. The row above the crest top then
    /// holds the exact section there: the area grows by the face's station width per foot and
    /// the wetted perimeter stays that of the top. The reads are still counted and reported.
    pub(crate) fn extend_above_last_knot(&mut self) {
        self.extends_above_last_knot = true;
    }

    /// Face indices whose crest discharge comes from the weir equation.
    pub(crate) fn equation_pressure_faces(&self) -> impl Iterator<Item = usize> + '_ {
        self.equation_overflow
            .iter()
            .flat_map(EquationOverflow::faces)
    }

    /// The weir-equation overflow of the connection, if it has one.
    pub(crate) fn equation_overflow(&self) -> Option<&crate::same_mesh_weir::EquationOverflow> {
        self.equation_overflow.as_ref()?.as_swe()
    }

    /// Whether the connection passes its flow only over the crest: through the mesh faces, or by
    /// the weir equation. These are the forms SWE-ELM steps.
    pub(crate) fn is_overflow_only(&self) -> bool {
        self.gate.is_none() && self.culvert.is_none() && self.outlet.is_none()
    }

    /// Whether the connection has a prescribed transfer between cells.
    pub(crate) fn has_outlets(&self) -> bool {
        self.gate.is_some()
            || self.outlet.is_some()
            || self.culvert.is_some()
            || self.equation_overflow.is_some()
    }

    /// The headwater and tailwater cells that seed the step-start active grid of a diffusion-wave
    /// step: those of a connection with outlets, and none for a crest whose overflow is left to
    /// the mesh faces.
    ///
    /// HEC-RAS 7.0.2 reports the grid's size in `Percent Active Cells`. While the cells beside
    /// them are dry, the three mesh-overflow levees of BaldEagle p02 add nothing to it (4,625
    /// cells fewer than with their seeds), nor do those of p04 (2,095). The weir-equation levees,
    /// culverts and gated dam of p05 and the gated dam of p03 add every cell within five hops.
    pub(crate) fn active_grid_seeds(&self) -> impl Iterator<Item = usize> + '_ {
        let layout = self.has_outlets().then_some(&self.layout);
        layout.into_iter().flat_map(|layout| {
            layout
                .headwater_cells
                .iter()
                .chain(&layout.tailwater_cells)
                .copied()
        })
    }

    /// Structure node and name of the breached connection.
    pub(crate) fn breach_identity(&self) -> Option<(usize, &str)> {
        self.breach
            .as_ref()
            .map(|breach| (breach.input.node, self.layout.name.as_str()))
    }

    /// Take the breach through the step over `[start, end]` seconds that starts at `stage`.
    pub(crate) fn begin_breach_step(
        &self,
        state: &mut BreachState,
        water: (&FlowArea, &CellBeds),
        stage: &[f64],
        seconds: [f64; 2],
    ) -> Result<(), String> {
        match &self.breach {
            Some(breach) => breach.begin_step(state, &self.layout, water, stage, seconds),
            None => Ok(()),
        }
    }

    /// Stop the run when a pipe beside a gate ended the step drawing from a dry cell.
    /// Without a gate the pipe moves no water, so there is nothing to stop for.
    pub(crate) fn check_breach(
        &self,
        state: &BreachState,
        beds: &CellBeds,
        stage: &[f64],
    ) -> Result<(), String> {
        match &self.breach {
            Some(breach) if self.gate.is_some() => {
                breach.check_pipe(state, &self.layout, beds, stage)
            }
            _ => Ok(()),
        }
    }

    /// Stop the run when the outlet rating curve ended a step with its head-water cell dry. `taken`
    /// is what the step took from every connection and `group` this one's place among them. The
    /// curve gives the same flow however little water the cell holds, and HEC-RAS 7.0.2 then takes
    /// the cell far below its bed and swings from step to step (BaldEagle p06 with an added
    /// curve): there is no result to match.
    pub(crate) fn check_outlet_source(
        &self,
        taken: &[Transfer],
        group: usize,
        beds: &CellBeds,
        stage: &[f64],
        hour: f32,
    ) -> Result<(), String> {
        let Some(outlet) = &self.outlet else {
            return Ok(());
        };
        let cell = self.layout.headwater_cells[outlet.interval];
        let gates = self.gate.as_ref().map_or(0, |gate| gate.openings.len());
        let flows = (taken.iter().filter(|t| t.group == group).nth(gates))
            .is_some_and(|t| t.discharge != 0.0);
        if flows && !beds.wet(cell, stage[cell]) {
            return Err(outlet_source_stop(&self.layout.name, cell, hour));
        }
        Ok(())
    }

    /// The transfer of each opening at a stage, in opening order. Refused where the gate law has
    /// no value: the weir part of a spillway that is not broad-crested, from 0.76 of the head.
    pub(crate) fn outlet_transfers(
        &self,
        area: &FlowArea,
        water: WeirWater,
        hour: f32,
    ) -> Result<Vec<Transfer>, String> {
        let stage = water.stage;
        // Gate openings, then the outlet rating curve, then culvert barrels, then weir-equation
        // faces: every evaluation gives the same transfers in the same order, as relaxation needs.
        let mut transfers = match &self.gate {
            Some(gate) => self.gate_transfers(gate, area, stage, hour)?,
            None => Vec::new(),
        };
        if let Some(outlet) = &self.outlet {
            transfers.push(outlet.transfer(&self.layout, &area.mesh, water));
        }
        if let Some(culvert) = &self.culvert {
            transfers.extend(culvert.transfers(stage)?);
        }
        if let Some(weir) = &self.equation_overflow {
            transfers.extend(weir.transfers(water));
        }
        Ok(transfers)
    }

    /// The cells whose stages the connection reads beside those of its faces.
    #[cfg(feature = "gpu-amg")]
    pub(crate) fn read_cells(&self) -> Vec<usize> {
        let openings = self.gate.iter().flat_map(|gate| &gate.openings);
        let layout = &self.layout;
        (layout.headwater_cells.iter())
            .chain(&layout.tailwater_cells)
            .copied()
            .chain(openings.flat_map(|o| [o.headwater_cell, o.tailwater_cell]))
            .chain(self.culvert.iter().flat_map(|culvert| culvert.cells()))
            .chain(
                self.equation_overflow
                    .iter()
                    .flat_map(EquationOverflow::cells),
            )
            .collect()
    }

    /// The most transfers one evaluation of the connection gives: its outlets, and the pipe of a
    /// breach beside a gate.
    #[cfg(feature = "gpu-amg")]
    pub(crate) fn most_transfers(&self) -> usize {
        let gates = self.gate.as_ref().map_or(0, |gate| {
            gate.openings.len() + usize::from(self.breach.is_some())
        });
        let barrels = self.culvert.as_ref().map_or(0, |c| c.transfer_count());
        let faces = (self.equation_overflow.as_ref()).map_or(0, EquationOverflow::face_count);
        gates + usize::from(self.outlet.is_some()) + barrels + faces
    }

    /// The transfer of each gate opening at a stage, in opening order.
    fn gate_transfers(
        &self,
        gate: &Gate,
        area: &FlowArea,
        stage: &[f64],
        hour: f32,
    ) -> Result<Vec<Transfer>, String> {
        let group = self.layout.gates.first().map_or("", |g| g.name.as_str());
        let opening = gate.schedule.at(hour);
        if opening > gate.height {
            let stop = opening_above_height_stop(&self.layout.name, group, gate, opening, hour);
            return Err(stop);
        }
        let mesh = &area.mesh;
        let mut transfers = Vec::with_capacity(gate.openings.len());
        for o in &gate.openings {
            let upstream_stage = stage[o.headwater_cell] as f32;
            let downstream_stage = stage[o.tailwater_cell] as f32;
            let head = upstream_stage - gate.invert;
            let tail = downstream_stage - gate.invert;
            let evaluated = if let Some(curve) = &self.user_curve {
                let [flow, slope] =
                    curve.sample_connection(opening, upstream_stage, downstream_stage);
                Some(GateFlow {
                    flow: flow.abs(),
                    slope,
                    reversed: flow < 0.0,
                })
            } else {
                // An outer iteration holds the flow evaluated at the stage entering it, without a
                // tangent, at every head. HEC-RAS 7.0.2, one core, BaldEagle p06 with the breach
                // off: the first 30 free-sluice steps (heads of 2.55 to 4.9 ft over a 2 ft
                // opening) take native's outer iterations this way, and a tangent there left the
                // head-water cell 0.011 ft off. The derived p03 plans agree as well (weir, band,
                // free and submerged sluice flow).
                gate.law(opening, head, tail)
                    .map(|flow| GateFlow { slope: 0.0, ..flow })
            };
            let Some(flow) = evaluated else {
                let name = &self.layout.name;
                return Err(no_flow_law_stop(
                    name, group, gate, opening, head, tail, hour,
                ));
            };
            let first_is_headwater = mesh.faces[o.face].cells[0] == o.headwater_cell;
            let upstream = if flow.reversed {
                o.tailwater_cell
            } else {
                o.headwater_cell
            };
            transfers.push(Transfer {
                face: o.face,
                cell: upstream,
                sign: if first_is_headwater != flow.reversed {
                    1.0
                } else {
                    -1.0
                },
                discharge: f64::from(flow.flow),
                slope: f64::from(flow.slope),
                toward: if first_is_headwater { 1.0 } else { -1.0 },
                group: 0,
                // The gate face keeps its own crest flux: once the water tops the crest there,
                // the overflow passes that face as on the others, and the opening adds the gate
                // flow between the two cells. Derived BaldEagle p03 with raised downstream
                // roughness (HEC-RAS 7.0.2): the gate segment reports the gate flow plus 588 cfs
                // of overflow 9.9 ft above the crest, and the gate face a velocity.
                mode: TransferMode::AddBetweenCells {
                    cells: mesh.faces[o.face].cells,
                },
                evaluated: if flow.reversed { -flow.flow } else { flow.flow },
                open_area: gate.open_area(opening, head, tail),
                submergence: if self.user_curve.is_some() || flow.flow == 0.0 {
                    0.0
                } else {
                    submergence(head, tail)
                },
            });
        }
        Ok(transfers)
    }

    /// Stop the run on a submerged state outside the graded band: the lower water at 0.67 of the
    /// higher above the invert or more, with the gate open, and either the tail water above the
    /// head water or the submergence at [`SUBMERGED_GRADED_BELOW`] or more. A stage the solver
    /// only passes through is not checked.
    ///
    /// The graded band (submergence from 0.67 below 0.9, flow from head water to tail water) runs.
    /// Derived BaldEagle p03 with raised downstream roughness (HEC-RAS 7.0.2, one core) takes it
    /// through weir flow at 0.71, the band at 0.88, orifice flow alone from 0.80 to 0.85 and the
    /// submerged sluice blend down to 0.67: the engine's Gate Flow is within 0.45 cfs of native's
    /// on those rows and every cell water surface within 0.0094 ft until the crest overtops.
    ///
    /// Weir flow through the opening of a broad-crested group (the higher water at or below the
    /// opening) runs at every submergence and in both directions. A reference plan whose outlet rating
    /// curve lifts the tail water above the head water (HEC-RAS 7.0.2, one core) takes it to
    /// submergence 0.98 with the flow reversed, and the law is within 0.2 cfs of native's Gate
    /// Flow on every row.
    pub(crate) fn check_gate_state(&self, stage: &[f64], hour: f32) -> Result<(), String> {
        if self.user_curve.is_some() {
            return Ok(());
        }
        let Some(gate) = &self.gate else {
            return Ok(());
        };
        let group = self.layout.gates.first().map_or("", |g| g.name.as_str());
        let opening = gate.schedule.at(hour);
        for o in &gate.openings {
            let head = stage[o.headwater_cell] as f32 - gate.invert;
            let tail = stage[o.tailwater_cell] as f32 - gate.invert;
            let high = head.max(tail);
            if !(opening > 0.0 && high > 0.0) {
                continue;
            }
            let submergence = head.min(tail).max(0.0) / high;
            let weir = gate.broad_crested && high <= opening;
            let graded = weir || (tail <= head && submergence < SUBMERGED_GRADED_BELOW);
            if submergence >= SUBMERGED_FROM && !graded {
                let name = &self.layout.name;
                return Err(submerged_state_stop(
                    name, group, gate, opening, head, tail, hour,
                ));
            }
        }
        Ok(())
    }
}

impl SameMeshLink {
    /// Interval faces of the gate openings, each once, in opening order, and of the outlet rating
    /// curve.
    pub(crate) fn gate_faces(&self) -> Vec<usize> {
        let mut faces = Vec::new();
        for opening in self.gate.iter().flat_map(|gate| &gate.openings) {
            if !faces.contains(&opening.face) {
                faces.push(opening.face);
            }
        }
        if let Some(outlet) = &self.outlet
            && !faces.contains(&outlet.face)
        {
            faces.push(outlet.face);
        }
        faces
    }

    /// Native `2D Hyd Conn` / `SA 2D Area Conn` geometry of this connection.
    pub(crate) fn output_geometry(&self) -> MeshLinkGeometry {
        let l = &self.layout;
        let ids = |v: &[usize]| v.iter().map(|&c| c as i32).collect::<Vec<_>>();
        let stations = l.output_stations();
        let (gate_name, openings) = match l.gates.first() {
            Some(group) => (group.name.clone(), group.openings.as_slice()),
            None => (String::new(), &[][..]),
        };
        let breach_station = self.breach.as_ref().map(|breach| breach.input.station);
        let reference = if let Some(station) = breach_station {
            station
        } else if let Some(culvert) = &self.culvert {
            culvert.reference_station
        } else if self.equation_overflow.is_some() && openings.is_empty() {
            self.equation_reference()
        } else if openings.is_empty() {
            // No outlet: the low point of the weir profile.
            self.weir_low_station
        } else {
            reference_station(openings)
        };
        let cells = [ids(&l.headwater_cells), ids(&l.tailwater_cells)];
        MeshLinkGeometry {
            connection_name: l.name.clone(),
            gate_name,
            culvert: self.culvert.as_ref().map(|culvert| culvert.output_groups()),
            culvert_velocities: self
                .culvert
                .as_ref()
                .is_none_or(|c| c.rules == RuleSet::Hecras70),
            equation_weir: self.equation_overflow.is_some(),
            outlet_curve: self.outlet.is_some(),
            node_pointer: l.node_pointer,
            starting_station: l.starting_station(),
            reference_station: reference,
            face_points: [ids(&l.face_points), ids(&l.face_points)],
            face_point_stations: [stations.clone(), stations.clone()],
            cells: cells.clone(),
            segment_stations: stations,
            segment_cells: cells,
            truncate_tailwater_cells_to_headwater: false,
            breach_station,
            gate_cells: [
                openings.iter().map(|o| o.headwater_cell as i32).collect(),
                openings.iter().map(|o| o.tailwater_cell as i32).collect(),
            ],
        }
    }

    /// Whether the cell and segment water surfaces are reported at the stage the step started
    /// from: a connection without a gate and with mesh overflow (BaldEagle N1, 7.0.2). With a
    /// gate they are the stages of the step's last gate evaluation (`result_sample`); with
    /// weir-equation overflow, see [`Self::reports_last_evaluation`].
    pub(crate) fn reports_step_start(&self) -> bool {
        self.gate.is_none() && self.equation_overflow.is_none()
    }

    /// Whether the cell and segment water surfaces are reported at the stage the structure was
    /// last evaluated at (the stage entering the step's last outer iteration): an ungated
    /// connection with weir-equation overflow. On BaldEagle g03's levees (HEC-RAS 7.0.2) the
    /// reported head-water cells are within 0.0075 ft of the accepted state on every row but
    /// equal to it on only 255 of 432, and up to 1.8 ft from the step start (assumption: the
    /// last-evaluation stage is not written by native).
    pub(crate) fn reports_last_evaluation(&self) -> bool {
        self.gate.is_none() && self.equation_overflow.is_some()
    }

    /// Whether the overflow follows the weir equation.
    pub(crate) fn has_equation_overflow(&self) -> bool {
        self.equation_overflow.is_some()
    }

    /// Whether a step needs the stage the step before began with: a connection that reports it
    /// ([`Self::reports_step_start`]) or whose crest reads it ([`StructureFlux::before`]).
    pub(crate) fn keeps_step_start(&self) -> bool {
        self.reports_step_start() || self.has_equation_overflow()
    }

    /// The station a weir-equation connection refers its `Structure Variables` stages to: the
    /// first culvert group's, else the middle of the lowest run of the centerline profile, else
    /// (no profile) the middle of the connection's stations.
    fn equation_reference(&self) -> f32 {
        let l = &self.layout;
        if let Some(culvert) = &self.culvert {
            culvert.reference_station
        } else if self.weir_low_station.is_finite() {
            self.weir_low_station
        } else {
            (l.stations[0] + l.stations[l.stations.len() - 1]) * 0.5
        }
    }

    /// The weir-equation faces and their flow areas at `used`, for the face velocity output.
    pub(crate) fn overflow_velocity_sections(&self, used: WeirWater) -> Vec<(usize, f64)> {
        self.equation_overflow
            .as_ref()
            .filter(|_| self.gate.is_none())
            .map(|weir| weir.velocity_sections(used))
            .unwrap_or_default()
    }

    /// One output row after a step: `taken` is this connection's transfers as the step took them
    /// (empty before any step), `used` is the stage of the step's last gate evaluation, `points`
    /// the stage that evaluation took the face points of a weir-equation crest from, `stage` and
    /// `discharge` the accepted state, and `report` the stage the cell and segment
    /// water surfaces are written at (`reports_step_start`; `used` with a gate). Gate Flow is the
    /// relaxed flow in `taken` (the law at `used` when it is empty), without the tangent the
    /// step's volume balance carries. `breach` and `beds` are the state after the step and
    /// `face_area` the flow area the step used for a mesh face.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn result_sample(
        &self,
        (area, beds): (&FlowArea, &CellBeds),
        [used, points]: [&[f64]; 2],
        stage: &[f64],
        report: &[f64],
        discharge: &[f64],
        hour: f32,
        taken: &[Transfer],
        breach: &BreachState,
        face_area: &dyn Fn(usize) -> f64,
    ) -> Result<MeshLinkSample, String> {
        self.record_cap_rows((area, beds), stage, hour, breach);
        let water = WeirWater {
            stage: used,
            start: points,
            beds,
        };
        self.record_submergence(water, hour);
        let l = &self.layout;
        let mesh = &area.mesh;
        let n = l.face_points.len();
        let mut segment_flows = vec![0.0_f32; n];
        let mut weir = 0.0_f32;
        // The overtopping Chippewa reference reports zero in the first segment-flow row.
        let zero_start = self.zero_initial_weir_flow
            && self.gate.is_none()
            && self.equation_overflow.is_none()
            && hour == 0.0;
        // Weir Flow is the crest flux summed over every face, a gate face's included; the gate
        // flow is added to its face's segment below. BaldEagle p06 matches it on all 257 rows
        // with overflow (to 7.3e-4 cfs) with a gate face that never overtops; on derived p03 with
        // raised downstream roughness the gate face overtops and native's Weir Flow is the
        // segment total less the gate flow (rows 400 and 432 to 0.013 cfs).
        // The step's transfers: gate openings, culvert barrels, then weir-equation faces.
        let gates = self.gate.as_ref().map_or(0, |gate| gate.openings.len());
        let barrels = self
            .culvert
            .as_ref()
            .map_or(0, |culvert| culvert.transfer_count());
        let taken_barrels = taken.get(gates..gates + barrels).unwrap_or_default();
        if let Some(equation) = &self.equation_overflow {
            let faces = equation.face_count();
            let held = taken
                .get(gates + barrels..gates + barrels + faces)
                .filter(|held| !held.is_empty());
            let evaluated;
            let faces = match held {
                Some(held) => held,
                None => {
                    evaluated = equation.transfers(water);
                    &evaluated[..]
                }
            };
            for face in faces {
                // As for a gate, the segments take the law at the last evaluation and the weir's
                // own total the blended flow the step took (derived BaldEagle p05 `dwweq`,
                // HEC-RAS 7.0.2, one core).
                segment_flows[gate_interval(&l.faces, face.face)] += face.evaluated;
                weir += face.headwater_flow();
            }
        } else if let Some(initial) = self
            .culvert
            .as_ref()
            .and_then(|culvert| culvert.start_overflow(hour, water))
        {
            weir = initial;
            segment_flows[0] = initial;
        } else {
            for (k, &face) in l.faces.iter().enumerate() {
                if zero_start {
                    continue;
                }
                let sign = if mesh.faces[face].cells[0] == l.headwater_cells[k] {
                    1.0
                } else {
                    -1.0
                };
                let q = (sign * discharge[face]) as f32;
                segment_flows[k] = q;
                weir += q;
            }
        }
        // With a gate, the cell, segment and gate stages are those of the step's last gate
        // evaluation; only `Structure Variables` holds the accepted ones. Stock BaldEagle p06
        // (HEC-RAS 7.0.2, one core): `Structure Variables` equals the mesh water surface on all
        // 721 base rows, the other stages on 400 (head water) and 266 (tail water) of them, and
        // the gate segment's flow is the law at those other stages.
        let surfaces = if self.gate.is_some() { used } else { report };
        let side = |cells: &[usize]| {
            cells
                .iter()
                .map(|&c| surfaces[c] as f32)
                .collect::<Vec<_>>()
        };
        let cells = [side(&l.headwater_cells), side(&l.tailwater_cells)];
        let mut gate_row = [0.0_f32; 6];
        let mut gate_flow = 0.0_f32;
        let [mut head_stage, mut tail_stage] = [f32::NAN; 2];
        if self.equation_overflow.is_some() && self.gate.is_none() {
            // The accepted stages of the cells either side of the face interval that holds the
            // reported weir station (BaldEagle g03 levees and weir-equation Sayers Dam, with and
            // without culverts, HEC-RAS 7.0.2: every row exact).
            let k = l.interval(self.equation_reference());
            head_stage = stage[l.headwater_cells[k]] as f32;
            tail_stage = stage[l.tailwater_cells[k]] as f32;
        } else if self.equation_overflow.is_some() {
            // The single-face weir-equation crest beside a method-4 gate: its own cells.
            let k = l.interval((l.stations[0] + l.stations[l.stations.len() - 1]) * 0.5);
            head_stage = report[l.headwater_cells[k]] as f32;
            tail_stage = report[l.tailwater_cells[k]] as f32;
        } else if !self.has_outlets() && self.weir_low_station.is_finite() {
            // A connection without an outlet reports the accepted stages of the cells either side
            // of the face interval that holds the weir's low point (two benchmark plans, 19 of 19
            // connections, every row exact). A low point at the very end of the connection gives
            // the last interval at time zero and the first one on every later row (two crests on
            // Chippewa_2D, HEC-RAS 7.0.2, at 20 s and 5 s).
            let at_end = self.weir_low_station >= l.stations[l.stations.len() - 1];
            let k = if at_end && hour > 0.0 {
                0
            } else {
                l.interval(self.weir_low_station)
            };
            head_stage = stage[l.headwater_cells[k]] as f32;
            tail_stage = stage[l.tailwater_cells[k]] as f32;
        }
        if let Some(gate) = &self.gate {
            let opening = gate.schedule.at(hour);
            // The stages are those of the cells beside the face interval that holds the openings'
            // reference station, which need not be the first opening's: a reference plan has eight
            // openings over two intervals (HEC-RAS 7.0.2, one core).
            let openings = l.gates.first().map_or(&[][..], |g| g.openings.as_slice());
            let reference = l.interval(reference_station(openings));
            let [head_cell, tail_cell] =
                [l.headwater_cells[reference], l.tailwater_cells[reference]];
            [head_stage, tail_stage] = [stage[head_cell] as f32, stage[tail_cell] as f32];
            // The gate table reports the stages its law was last evaluated at (`used`);
            // Structure Variables reports the accepted ones. Derived BaldEagle p03 (HEC-RAS
            // 7.0.2, Sayers Dam, 30 s output): the gate Stage HW is exact on 4478 of 5281 rows
            // this way against 4124 at the accepted stage, Stage TW on 1039 against 725.
            let [gate_head, gate_tail] = [used[head_cell] as f32, used[tail_cell] as f32];
            let mut area_open = 0.0_f64;
            let mut submerged = Submergence::default();
            for (i, o) in gate.openings.iter().enumerate() {
                let used_head = used[o.headwater_cell] as f32 - gate.invert;
                let used_tail = used[o.tailwater_cell] as f32 - gate.invert;
                // The relaxed flow the step took; before any step, the law.
                let q = match taken.get(i) {
                    Some(t) => t.headwater_flow(),
                    None => self.user_curve.as_ref().map_or_else(
                        || {
                            gate.discharge(opening, used_head, used_tail)
                                .unwrap_or(f32::NAN)
                        },
                        |curve| {
                            curve.sample_connection(
                                opening,
                                used[o.headwater_cell] as f32,
                                used[o.tailwater_cell] as f32,
                            )[0]
                        },
                    ),
                };
                gate_flow += q;
                // Native reports the mean area of the openings, relaxed over the outer iterations
                // with the weights of the flow (BaldEagle p03: 2 x 7 ft at 2 ft; p06's partly open
                // rows; a reference plan with openings over two intervals).
                area_open += f64::from(taken.get(i).map_or_else(
                    || gate.open_area(opening, used_head, used_tail),
                    |t| t.open_area,
                ));
                // And their mean submergence, weighted by flow, relaxed like the area (stock
                // BaldEagle p06 row 974, and that plan; HEC-RAS 7.0.2).
                submerged.add(
                    q,
                    match taken.get(i) {
                        Some(t) => t.submergence,
                        None if self.user_curve.is_none() && q != 0.0 => {
                            submergence(used_head, used_tail)
                        }
                        None => 0.0,
                    },
                );
                // The gate's segment takes the law at the last evaluation, not the relaxed flow.
                segment_flows[gate_interval(&l.faces, o.face)] +=
                    taken.get(i).map_or(q, |t| t.evaluated);
            }
            // A tabulated gate that starts closed has no initial submergence value.
            // Later rows report zero for this gate method, including while it passes flow.
            let submergence = if self.user_curve.is_some() && opening == 0.0 && hour == 0.0 {
                f32::NAN
            } else {
                submerged.mean()
            };
            gate_row = [
                gate_flow,
                opening,
                gate_head,
                gate_tail,
                (area_open / gate.openings.len() as f64) as f32,
                submergence,
            ];
        }
        // The outlet rating curve: the relaxed flow in the total and its own column, the flow of
        // the last evaluation in its segment, as for a gate.
        let curve_flow = self.outlet.as_ref().map(|outlet| {
            let (applied, evaluated) = match taken.get(gates) {
                Some(t) => (t.headwater_flow(), t.evaluated),
                None => {
                    let q = outlet.flow(l, water);
                    (q, q)
                }
            };
            segment_flows[outlet.interval] += evaluated;
            applied
        });
        let culvert = self
            .culvert
            .as_ref()
            .map(|culvert| culvert.sample(used, taken_barrels, &mut segment_flows))
            .transpose()?;
        let outlet_flow = match culvert.as_deref() {
            Some(rows @ [first, rest @ ..]) => {
                // Beside mesh overflow the stages are those of the reference group, the one with
                // the lowest invert. The earlier first-group rule came from Chippewa; the lowest
                // group is an assumption carried over from the weir-equation reference of derived
                // BaldEagle Sayers Dam (HEC-RAS 7.0.2). Beside weir-equation overflow they stay at
                // the reference interval set above.
                if self.equation_overflow.is_none() {
                    let reference = self.culvert.as_ref().map_or(0, |c| c.reference_group);
                    let row = rows.get(reference).unwrap_or(first);
                    [head_stage, tail_stage] = [row[1], row[2]];
                }
                rest.iter().fold(first[0], |sum, group| sum + group[0])
            }
            _ => gate_flow,
        };
        let culvert_flow = if self.culvert.is_some() {
            outlet_flow
        } else {
            0.0
        };
        let mut total = weir + gate_flow + culvert_flow;
        if let Some(flow) = curve_flow {
            total += flow;
        }
        let breach_row = self.breach.as_ref().map(|model| {
            let k = model.interval();
            let [head, tail] = model.cells(l);
            head_stage = stage[head] as f32;
            tail_stage = stage[tail] as f32;
            let reported = (report, self.gate.is_some() || breach.piping());
            let (values, pipe_flow) = model.sample(breach, l, beds, reported, |k| {
                let face = l.faces[k];
                let toward = if mesh.faces[face].cells[0] == l.headwater_cells[k] {
                    1.0
                } else {
                    -1.0
                };
                [toward * discharge[face], face_area(face)]
            });
            // The pipe's own flow is in the total. Its segment carries the relaxed transfer the
            // step took beside a gate (derived BaldEagle p03, HEC-RAS 7.0.2) and the pipe's own
            // flow without one, where the step took none (p04).
            total += pipe_flow;
            let gates = self.gate.as_ref().map_or(0, |gate| gate.openings.len());
            if breach.piping() {
                segment_flows[k] += taken
                    .get(gates)
                    .map_or(pipe_flow, |pipe| pipe.headwater_flow());
            }
            BreachRow {
                values,
                started_at: breach.started_at(),
            }
        });
        Ok(MeshLinkSample {
            breach: breach_row,
            gate: gate_row,
            culvert,
            structure: [
                total,
                weir,
                head_stage,
                tail_stage,
                outlet_flow,
                curve_flow.unwrap_or(0.0),
            ],
            weir: self
                .equation_overflow
                .as_ref()
                .map_or([f32::NAN; 9], |equation| equation.sample(water, weir)),
            segment_flows,
            segment_stages: [
                point_stages(surfaces, &l.headwater_cells, beds),
                point_stages(surfaces, &l.tailwater_cells, beds),
            ],
            cells,
        })
    }

    /// Stop the run when a step starting at `stage` would read a stepped crest face's table
    /// above its last knot, unless the caller opted in ([`Self::extend_above_last_knot`]): the
    /// section there is unqualified, so by default the run does not solve on it. A flat face
    /// keeps the cap row and does not stop the run, nor does a face an open breach has cut: on
    /// derived BaldEagle p03 and p04 such faces were read up to 39 ft above the last knot with
    /// every stage within 0.01 ft of HEC-RAS 7.0.2 (`docs/2d-breach.md`). The stop opens with
    /// [`CREST_ABOVE_LAST_KNOT_KEY`].
    pub(crate) fn check_crest_reads(
        &self,
        water: (&FlowArea, &CellBeds),
        stage: &[f64],
        hour: f32,
        breach: &BreachState,
    ) -> Result<(), String> {
        if self.extends_above_last_knot {
            return Ok(());
        }
        let heights = self.heights_over_last_knot(water, stage, breach);
        let above = heights
            .iter()
            .enumerate()
            .filter(|&(k, &height)| self.crest[k].stepped && height > 0.0)
            .max_by(|a, b| a.1.total_cmp(b.1));
        let Some((k, &height)) = above else {
            return Ok(());
        };
        Err(crest_above_last_knot_stop(
            &self.layout.name,
            self.layout.faces[k],
            f64::from(self.crest[k].last),
            height,
            hour,
        ))
    }

    /// The height of each face's table read above its last knot at `stage`, the state
    /// the next step reads the tables at (`CellBeds::interior_face_stage`, as `forcing` does), in
    /// `layout.faces` order. A gate face keeps its crest table beside the gate transfer and is
    /// read like the others. NaN for a face an open breach has cut, which is not checked.
    fn heights_over_last_knot(
        &self,
        (area, beds): (&FlowArea, &CellBeds),
        stage: &[f64],
        breach: &BreachState,
    ) -> Vec<f64> {
        let mesh = &area.mesh;
        self.layout
            .faces
            .iter()
            .zip(&self.crest)
            .enumerate()
            .map(|(k, (&face, &crest))| {
                if breach.is_cut(k) {
                    return f64::NAN;
                }
                let f = &mesh.faces[face];
                let invert = f64::from(f.minimum_elevation);
                let read =
                    beds.interior_face_stage(f.cells, f.cells.map(|cell| stage[cell]), invert);
                read - f64::from(crest.last)
            })
            .collect()
    }

    /// Keep the highest submergence of the accepted steps, and of the pieces of a step taken in
    /// pieces, and the hour it first reached [`DROWNED_FROM`]. Hour 0 starts the run's record.
    pub(crate) fn record_submergence(&self, water: WeirWater, hour: f32) {
        let Some(weir) = self.equation_overflow.as_ref().and_then(|w| w.as_dw()) else {
            return;
        };
        let submergence = weir.submergence(water);
        let mut record = (self.drowned.lock()).unwrap_or_else(std::sync::PoisonError::into_inner);
        if hour == 0.0 {
            *record = (0.0, 0.0);
        }
        if record.0 < DROWNED_FROM && submergence >= DROWNED_FROM {
            record.1 = hour;
        }
        record.0 = record.0.max(submergence);
    }

    /// The warning of a run in which the tail water drowned this weir-equation crest beyond the
    /// range compared with HEC-RAS ([`DROWNED_FROM`]).
    pub(crate) fn drowned_warning(&self) -> Option<String> {
        let (highest, from) =
            *(self.drowned.lock()).unwrap_or_else(std::sync::PoisonError::into_inner);
        (highest >= DROWNED_FROM).then(|| {
            format!(
                "{}: from hour {from:.4} the lower water stood at {DROWNED_FROM} or more of the \
                 higher one above the weir crest (at most {highest:.3}). There the weir equation \
                 is so steep that HEC-RAS does not repeat its own flows, and with long steps its \
                 own water levels, when an inflow changes by 0.1 cfs. This run can differ from \
                 HEC-RAS as much (docs/same-mesh-connections.md, \"Drowned crests\"). A shorter \
                 computation interval, or overflow by the 2D equations, may help.",
                self.layout.name
            )
        })
    }

    /// The height of each face's table read above its last knot at `stage`, joined to the tally
    /// of the accepted steps (`heights_over_last_knot`).
    fn record_cap_rows(
        &self,
        water: (&FlowArea, &CellBeds),
        stage: &[f64],
        hour: f32,
        breach: &BreachState,
    ) {
        let heights = self.heights_over_last_knot(water, stage, breach);
        let stepped: Vec<bool> = self.crest.iter().map(|crest| crest.stepped).collect();
        self.reads
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .observe(&stepped, &self.layout.faces, hour, heights);
    }
}

/// The submergence from which a weir-equation crest counts as drowned. Runs up to 0.92 equal
/// HEC-RAS 7.0.2 within L2; a HEC-RAS run first departs from its own copy with 0.01 cfs more
/// inflow at 0.957 or above (eleven derived Chippewa_2D p02 pairs, one core).
const DROWNED_FROM: f32 = 0.95;

/// How far a weir-equation crest may lie below a cell bed, ft: the rounding of the stored profile,
/// as for a connection between two meshes (`geometry.sa_2d_crest_below_cells`).
const RAISED_CREST_LIMIT: f32 = 0.005;

/// Refuse a weir-equation crest below the bed of a cell beside it. HEC-RAS 7.0.2 raises such a
/// crest as the run starts. Of the two forms compared, HEC-RAS itself does not converge on one
/// (derived Chippewa_2D p02) and stays stable on the other, where this engine does not (derived
/// BaldEagle p05).
fn refuse_raised_crest(name: &str, weir: &EquationOverflow) -> Result<(), String> {
    match weir.as_dw().map(|weir| weir.raised()) {
        Some(raised) if raised > RAISED_CREST_LIMIT => Err(format!(
            "{name}: the weir crest lies up to {raised:.2} ft below the bed of a cell beside it. \
             HEC-RAS raises such a crest when the run starts; that rule is not reproduced \
             (docs/same-mesh-connections.md, \"Crests below a cell bed\")"
        )),
        _ => Ok(()),
    }
}

/// The last knot of a connection face's crest table; `stepped` when it has more than
/// one knot. A flat face reads the cap row, which is ours, above its single knot. A stepped
/// face is not read above its last knot (`check_crest_reads` stops the run first) without the
/// opt-in.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CrestRange {
    last: f32,
    stepped: bool,
}

impl CrestRange {
    /// The range of a table with these elevation knots (one or more).
    pub(crate) fn of(knots: &[f32]) -> Self {
        Self {
            last: knots[knots.len() - 1],
            stepped: knots.len() > 1,
        }
    }
}

/// Table reads above the last knot over the accepted steps of one connection. A step
/// reads the tables at its start state, which `result_sample` saw one call earlier (the
/// initial state, then each accepted state): each call keeps its heights pending and counts
/// the pending heights of the call before, so the final state, never read, is not counted.
#[derive(Debug, Default)]
struct CapRowTally {
    pending: Option<(f32, Vec<f64>)>,
    /// Per accepted step: whether a stepped face read above its last knot.
    steps: Vec<bool>,
    /// The stepped faces (`layout.faces` order) that did.
    faces: Vec<bool>,
    /// The largest height above a stepped face's last knot: (ft, face, hour of the state read).
    largest: Option<(f64, usize, f32)>,
    /// The largest head over a flat face's single knot (ft).
    flat_head: f64,
}

impl CapRowTally {
    /// `heights`: per face, the read stage minus the last knot (NaN for a breach-cut face). The first
    /// call of a run (hour 0) starts the tally again.
    fn observe(&mut self, stepped: &[bool], faces: &[usize], hour: f32, heights: Vec<f64>) {
        if hour == 0.0 {
            *self = Self::default();
        }
        if let Some((read_hour, read)) = self.pending.take() {
            self.faces.resize(read.len(), false);
            let mut above = false;
            for (k, &height) in read.iter().enumerate() {
                if height.is_nan() || height <= 0.0 {
                    continue;
                }
                if !stepped[k] {
                    self.flat_head = self.flat_head.max(height);
                    continue;
                }
                above = true;
                self.faces[k] = true;
                if self.largest.is_none_or(|(largest, ..)| height > largest) {
                    self.largest = Some((height, faces[k], read_hour));
                }
            }
            self.steps.push(above);
        }
        self.pending = Some((hour, heights));
    }
}

/// Same-mesh crest tables read above their last knot, over accepted steps, at the stage
/// each step read them. HEC-RAS 7.0 diffusion-wave results cover this range
/// (`docs/same-mesh-connections.md`); elsewhere `check_crest_reads` stops the run before such a
/// step unless the caller opted in, and the caller prints [`Self::warning`]. A flat face's single
/// knot is its crest, so every wet flat face reads the cap row; only its largest head is
/// reported (`docs/same-mesh-connections.md` gives the comparison with HEC-RAS).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CapRowReads {
    /// Accepted steps in which a stepped face read above its last knot.
    pub steps: u64,
    /// Stepped faces that did, each counted once.
    pub faces: u64,
    /// The largest height above a stepped face's last knot (ft; 0 when none).
    pub largest_height_ft: f64,
    /// Where: connection, mesh face, and the step's start in hours after the simulation start.
    pub at: Option<(String, usize, f32)>,
    /// The largest head over a flat face's knot (ft; 0 when none).
    pub flat_largest_head_ft: f64,
}

impl CapRowReads {
    pub(crate) fn collect(links: &[SameMeshLink]) -> Self {
        let tallies: Vec<_> = links
            .iter()
            .map(|link| {
                let tally = link
                    .reads
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                (link.layout.name.as_str(), tally)
            })
            .collect();
        Self::merge(tallies.iter().map(|(name, tally)| (*name, &**tally)))
    }

    /// One report over connections: a step counts when any connection's stepped face read
    /// above its last knot in it.
    fn merge<'a>(tallies: impl IntoIterator<Item = (&'a str, &'a CapRowTally)>) -> Self {
        let mut out = Self::default();
        let mut steps: Vec<bool> = Vec::new();
        for (name, tally) in tallies {
            if steps.len() < tally.steps.len() {
                steps.resize(tally.steps.len(), false);
            }
            for (step, &above) in steps.iter_mut().zip(&tally.steps) {
                *step |= above;
            }
            out.faces += tally.faces.iter().filter(|&&f| f).count() as u64;
            if let Some((height, face, hour)) = tally.largest
                && height > out.largest_height_ft
            {
                out.largest_height_ft = height;
                out.at = Some((name.to_owned(), face, hour));
            }
            out.flat_largest_head_ft = out.flat_largest_head_ft.max(tally.flat_head);
        }
        out.steps = steps.iter().filter(|&&s| s).count() as u64;
        out
    }

    /// The stderr warning, when a stepped face read above its last knot in a plan outside the
    /// form HEC-RAS results cover.
    pub fn warning(&self) -> Option<String> {
        let (connection, face, hour) = self.at.as_ref()?;
        Some(format!(
            "same-mesh crest tables were read above their last knot on {} accepted steps ({} \
             faces; largest {:.4} ft above the last knot, {connection} face {face}, step \
             starting {hour:.4} h after the simulation start). In this kind of plan that range \
             has not been compared with HEC-RAS.",
            self.steps, self.faces, self.largest_height_ft
        ))
    }
}

fn gate_interval(faces: &[usize], face: usize) -> usize {
    faces.iter().position(|&f| f == face).unwrap_or(0)
}

/// Reported face-point water surfaces of one side, as on the two-mesh connection: the mean of
/// two wet cells, else the lower stage, and the end cell at either end of the map.
pub(crate) fn point_stages(stage: &[f64], cells: &[usize], beds: &CellBeds) -> Vec<f32> {
    (0..=cells.len())
        .map(|j| point_stage(stage, cells, beds, j))
        .collect()
}

/// The water surface at face point `j` of one side ([`point_stages`]).
pub(crate) fn point_stage(stage: &[f64], cells: &[usize], beds: &CellBeds, j: usize) -> f32 {
    let at = |i: usize| stage[cells[i]] as f32;
    let wet = |i: usize| beds.wet(cells[i], stage[cells[i]]);
    if j == 0 {
        at(0)
    } else if j == cells.len() {
        at(j - 1)
    } else if wet(j - 1) && wet(j) {
        0.5 * (at(j - 1) + at(j))
    } else {
        at(j - 1).min(at(j))
    }
}

/// The stages a same-mesh gate row's discharge is evaluated at.
///
/// After a step they are the stages of the step's final evaluation (`used`). A plan with no warm-up
/// has run no step when the time-zero row is taken; the starting stages stand in for them then.
/// ASSUMPTION: native has no evidence for a wet start without a warm-up. The stand-in is exact
/// when the headwater is below the gate invert (every gate discharge is then 0 cfs, as in the p06
/// native up to DSS row 169). After any step an empty or short `used` is an error, never a fallback.
pub(crate) fn used_gate_stage<'a>(
    stepped: bool,
    used: &'a [f64],
    starting: &'a [f64],
) -> Result<&'a [f64], String> {
    if used.len() == starting.len() {
        Ok(used)
    } else if !stepped && used.is_empty() {
        Ok(starting)
    } else {
        Err(format!(
            "the gate stages of the last step cover {} cells of {}",
            used.len(),
            starting.len()
        ))
    }
}

/// The gates of one area's same-mesh connections at one time, for the DW outer iterations.
pub(crate) struct StructureFlux<'a> {
    pub(crate) links: &'a [&'a SameMeshLink],
    /// The breach of each link in this step.
    pub(crate) breaches: &'a [BreachState],
    pub(crate) area: &'a FlowArea,
    /// The beds the step reads.
    pub(crate) beds: &'a CellBeds,
    /// The stage the step begins with.
    pub(crate) start: &'a [f64],
    /// The stage the step before began with; `start` when there was none. The face points of a
    /// weir-equation crest have the water of that step in this step's first evaluation
    /// ([`Self::face_point_stage`]).
    pub(crate) before: &'a [f64],
    pub(crate) hour: f32,
    /// The stage of the latest evaluation: the one the last outer iteration was entered at.
    pub(crate) last: std::cell::RefCell<Vec<f64>>,
    /// The plan's 1D-2D flow tolerances; `None` only in an area without a gate.
    pub(crate) tolerance: Option<FlowTolerance>,
    /// The transfers the step takes, after the latest evaluation.
    pub(crate) applied: std::cell::RefCell<Vec<Transfer>>,
    /// The step's first outer iteration has its flows.
    pub(crate) entered: std::cell::Cell<bool>,
    /// The latest evaluation read its face points at the stage the step begins with.
    pub(crate) last_read_start: std::cell::Cell<bool>,
    /// The part of each transfer the step moves, the evaluated flow (`Transfer::evaluated`)
    /// included: the settled test compares two scaled evaluations. Derived BaldEagle p03 written
    /// with its warm-up rows (HEC-RAS 7.0.2, one core): so each of the 20 combined warm-up steps
    /// takes native's outer iterations, and with the whole evaluations the first steps do not.
    pub(crate) fraction: f32,
}

impl StructureFlux<'_> {
    /// The stage the face points of a weir-equation crest take their water from in the next
    /// evaluation.
    ///
    /// HEC-RAS 7.0.2 sets the water at the mesh faces for a step after the step's first evaluation
    /// of the structures, so that evaluation still reads the faces of the step before. Derived
    /// BaldEagle p05 `dwweq` (one core, 5 s steps) while its pool rises 0.0017 ft a step: the weir
    /// flow of every row is the law's at a head half a step behind the head-water cells, on the
    /// first row too, whose step made one evaluation. The blended flow stands 0.0500 of a step's
    /// change behind the last evaluation after three outer iterations and 0.1000 after two, which
    /// are the weights of [`crate::gate_coupling`] over exactly one step between the first and the
    /// last evaluation.
    fn face_point_stage(&self) -> &[f64] {
        if self.entered.get() {
            self.start
        } else {
            self.before
        }
    }

    /// The stage the latest evaluation took the water of its face points from.
    pub(crate) fn last_face_point_stage(&self) -> &[f64] {
        if self.last_read_start.get() {
            self.start
        } else {
            self.before
        }
    }

    /// Every transfer at `stage`, in opening order, without keeping the stage in `last`.
    pub(crate) fn transfers(&self, stage: &[f64]) -> Result<Vec<Transfer>, String> {
        let mut all = Vec::new();
        self.last_read_start.set(self.entered.get());
        let water = WeirWater {
            stage,
            start: self.face_point_stage(),
            beds: self.beds,
        };
        for (group, link) in self.links.iter().enumerate() {
            if let Some(breach) = &link.breach {
                breach.evaluated_at(&self.breaches[group], &link.layout, self.beds, stage);
            }
            let transfers = link.outlet_transfers(self.area, water, self.hour)?;
            // Without a gate the pipe's flow is reported but moves no water (`same_mesh_breach`).
            let piped = link.breach.as_ref().filter(|_| link.gate.is_some());
            let pipe = piped.and_then(|breach| {
                let water = (self.area, self.beds);
                breach.pipe_transfer(&self.breaches[group], &link.layout, water, stage)
            });
            all.extend(
                transfers
                    .into_iter()
                    .chain(pipe)
                    .map(|t| Transfer { group, ..t }),
            );
        }
        if self.fraction != 1.0 {
            for t in &mut all {
                t.set_headwater_flow(self.fraction * t.headwater_flow());
                t.evaluated *= self.fraction;
                t.slope *= f64::from(self.fraction);
            }
        }
        Ok(all)
    }
}

impl crate::dw::InteriorFlux for StructureFlux<'_> {
    fn evaluate(&self, stage: &[f64]) -> Result<Vec<Transfer>, String> {
        let mut last = self.last.borrow_mut();
        last.clear();
        last.extend_from_slice(stage);
        drop(last);
        self.transfers(stage)
    }

    fn relax(
        &self,
        fresh: &mut [Transfer],
        applied: &[Transfer],
        k: usize,
    ) -> Result<bool, String> {
        if fresh.is_empty() && applied.is_empty() {
            return Ok(false);
        }
        let tolerance = self
            .tolerance
            .ok_or("a same-mesh gate without flow tolerances")?;
        crate::gate_coupling::relax_with(fresh, applied, k, tolerance, |group, weight| {
            if let Some(breach) = self.breaches.get(group) {
                breach.blend_heads(k, weight);
            }
        })
    }

    fn applied(&self, transfers: &[Transfer]) {
        self.entered.set(true);
        for breach in self.breaches {
            breach.hold_heads();
        }
        let mut applied = self.applied.borrow_mut();
        applied.clear();
        applied.extend_from_slice(transfers);
    }
}

/// The structures of an area in a step of its own initial-conditions ramp
/// (`2D Initial Conditions Ramp Up Time`).
///
/// HEC-RAS 7.0.2 carries a structure's flow through these steps by another rule than through the
/// event and the combined warm-up, whose steps [`StructureFlux`] takes:
///
/// - every outer iteration applies 0.15 of its own evaluation and 0.85 of a flow before it: in the
///   step's first iteration the last evaluation of the step before, as the law gave it, and in
///   each later one the flow applied before;
/// - the flow tolerances do not keep the step going: the stage tolerance alone ends it.
///
/// Read off BaldEagle p03 with its 20 h ramp cut at each step around the first gate flow (one
/// core): docs/same-mesh-connections.md, "Initial-condition ramp-up". Assumptions: the first step
/// of a ramp has no flow before it (no plan with a wet gate there was compared), and an outlet
/// curve, a culvert and weir-equation overflow follow the gate's rule.
pub(crate) struct RampFlux<'a> {
    pub(crate) flux: StructureFlux<'a>,
    /// The last evaluation of the ramp step before; empty before the first.
    before: &'a [Transfer],
    /// The latest evaluation, before blending.
    pub(crate) evaluated: std::cell::RefCell<Vec<Transfer>>,
    /// The step's first outer iteration has its flows.
    entered: std::cell::Cell<bool>,
}

impl<'a> RampFlux<'a> {
    pub(crate) fn new(flux: StructureFlux<'a>, before: &'a [Transfer]) -> Self {
        Self {
            flux,
            before,
            evaluated: Default::default(),
            entered: Default::default(),
        }
    }
}

impl crate::dw::InteriorFlux for RampFlux<'_> {
    fn evaluate(&self, stage: &[f64]) -> Result<Vec<Transfer>, String> {
        let mut transfers = self.flux.evaluate(stage)?;
        self.evaluated.replace(transfers.clone());
        if !self.entered.get() {
            crate::gate_coupling::relax_ramp(&mut transfers, self.before)?;
        }
        Ok(transfers)
    }

    fn relax(
        &self,
        fresh: &mut [Transfer],
        applied: &[Transfer],
        _k: usize,
    ) -> Result<bool, String> {
        crate::gate_coupling::relax_ramp(fresh, applied)?;
        Ok(false)
    }

    fn applied(&self, transfers: &[Transfer]) {
        self.entered.set(true);
        self.flux.applied(transfers);
    }
}

/// The lower over the higher water above the gate invert, 0 with the lower below it.
fn submergence(head: f32, tail: f32) -> f32 {
    head.min(tail).max(0.0) / head.max(tail)
}

/// The flow-weighted mean of the openings' submergence. Without flow it is the first opening's.
/// Openings that share a submergence give exactly that value.
#[derive(Debug, Default)]
struct Submergence {
    first: Option<f32>,
    weighted: f64,
    flow: f64,
}

impl Submergence {
    fn add(&mut self, flow: f32, submergence: f32) {
        self.first.get_or_insert(submergence);
        let weight = f64::from(flow.abs());
        self.weighted += weight * f64::from(submergence);
        self.flow += weight;
    }

    fn mean(&self) -> f32 {
        if self.flow > 0.0 {
            (self.weighted / self.flow) as f32
        } else {
            self.first.unwrap_or(0.0)
        }
    }
}

/// The flow of one opening out of its upstream side.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GateFlow {
    pub(crate) flow: f32,
    /// d flow / d upstream stage.
    pub(crate) slope: f32,
    /// The tail water is above the head water, which is then the downstream side.
    pub(crate) reversed: bool,
}

/// Submergence (lower over higher water above the invert) from which the sluice flow is no longer
/// the free one: the sluice head becomes 3 times the head difference, and above it orifice flow
/// enters. Compared with HEC-RAS 7.0.2 on derived BaldEagle p03 rows from 0.67 to 0.78.
const SUBMERGED_FROM: f32 = 0.67;
/// Submergence from which the flow above the opening is orifice flow alone. Compared with
/// HEC-RAS 7.0.2 on derived BaldEagle p03 rows from 0.80 to 0.85.
const ORIFICE_ALONE: f32 = 0.8;
/// Submergence up to which the weir reduction factor is 1. From here up only the broad-crested
/// curve is applied. A derived BaldEagle p03 weir row at 0.71 agrees; above 0.76, an assumption.
const WEIR_KNOWN_BELOW: f32 = 0.76;
/// The run stops on a submerged gate state from this submergence up (`check_gate_state`): no
/// HEC-RAS row on a same-mesh connection reaches it. The level-pool connection uses the same
/// bound.
const SUBMERGED_GRADED_BELOW: f32 = 0.9;
/// A head or head difference at or below this gives no flow (ft). Assumption.
const LEAST_HEAD: f32 = 0.001;

/// What the gate law reads from a gate group, for every kind of connection.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GateCoefficients {
    pub(crate) width: f32,
    pub(crate) sluice_coefficient: f32,
    pub(crate) orifice_coefficient: f32,
    pub(crate) weir_coefficient: f32,
    pub(crate) broad_crested: bool,
    pub(crate) two_g: f32,
}

impl Gate {
    fn coefficients(&self) -> GateCoefficients {
        GateCoefficients {
            width: self.width,
            sluice_coefficient: self.sluice_coefficient,
            orifice_coefficient: self.orifice_coefficient,
            weir_coefficient: self.weir_coefficient,
            broad_crested: self.broad_crested,
            two_g: self.two_g,
        }
    }

    fn discharge(&self, opening: f32, head: f32, tail: f32) -> Option<f32> {
        self.coefficients().discharge(opening, head, tail)
    }

    /// The flow area of one opening at head-water and tail-water heights above the invert.
    fn open_area(&self, opening: f32, head: f32, tail: f32) -> f32 {
        self.width * head.max(tail).clamp(0.0, opening)
    }

    fn law(&self, opening: f32, head: f32, tail: f32) -> Option<GateFlow> {
        self.coefficients().law(opening, head, tail)
    }
}

impl GateCoefficients {
    /// Signed flow of one opening, positive from head water to tail water; `None` where the law
    /// has no value.
    pub(crate) fn discharge(&self, opening: f32, head: f32, tail: f32) -> Option<f32> {
        self.law(opening, head, tail).map(|g| {
            if g.reversed && g.flow != 0.0 {
                -g.flow
            } else {
                g.flow
            }
        })
    }

    /// The gate law at head-water and tail-water heights above the invert, in float32.
    ///
    /// Free flow, compared with HEC-RAS: sluice flow from 1.25 times the opening with the
    /// submergence below 0.67 (BaldEagle p06 rows). Weir flow through the opening while the head
    /// is at most the opening, and the blend from it to sluice flow up to 1.25 times the opening,
    /// follow BaldEagle p03 rows with the tail water below the invert.
    ///
    /// Assumptions, none compared with HEC-RAS on this connection: the tail water above the
    /// invert in weir flow with a reduction factor of 1 below 0.76; a sluice head of 3 times the
    /// head difference from 0.67; orifice flow above 0.67, blended with the sluice flow up to 0.8
    /// and alone from there; and a tail water above the head water swapping the two sides.
    pub(crate) fn law(&self, opening: f32, head: f32, tail: f32) -> Option<GateFlow> {
        use crate::native_pow::pow32;
        let reversed = tail > head;
        let (high, low) = if reversed { (tail, head) } else { (head, tail) };
        let gate = |(flow, slope)| {
            Some(GateFlow {
                flow,
                slope,
                reversed,
            })
        };
        if opening <= 0.0 || high <= 0.0 {
            return gate((0.0, 0.0));
        }
        let difference = high - low;
        if low > 0.0 && difference <= LEAST_HEAD {
            return gate((0.0, 0.0));
        }
        let submergence = low.max(0.0) / high;
        let full = 1.25 * opening;
        if high >= full {
            return gate(self.sluice_side(opening, high, difference, submergence));
        }
        if submergence >= WEIR_KNOWN_BELOW && !self.broad_crested {
            return None;
        }
        // Weir flow through the opening. A broad-crested weir is reduced from 0.76 by the
        // submergence curve the 1D weirs use (an assumption for a gate); the factor is exactly 1
        // below that.
        let factor = if self.broad_crested {
            broad_crest_factor(submergence)
        } else {
            1.0
        };
        let weir = self.weir_coefficient * factor * self.width * pow32(high, 1.5);
        let weir_slope = 1.5 * weir / high.max(LEAST_HEAD);
        if high <= opening {
            return gate((weir, weir_slope));
        }
        // Between the opening and 1.25 times it: the weir flow at the full head moved toward the
        // sluice side at that head in proportion to the head's way through the band (native p03
        // DSS rows 251, 260 and 299 to 1e-3 cfs). The slope is the two slopes by the same weight,
        // without the weight's own rise. A same-mesh gate does not use the slope
        // (`outlet_transfers`).
        let (sluice, sluice_slope) = self.sluice_side(opening, high, difference, submergence);
        let fraction = (high - opening) / (full - opening);
        let slope = weir_slope + fraction * (sluice_slope - weir_slope);
        gate((weir + fraction * (sluice - weir), slope.max(0.0)))
    }

    /// Flow and slope of an opening below the upstream water: sluice flow, orifice flow or their
    /// blend by submergence.
    fn sluice_side(
        &self,
        opening: f32,
        head: f32,
        difference: f32,
        submergence: f32,
    ) -> (f32, f32) {
        use crate::native_pow::pow32;
        // 2g is twice the plan's Gravity. BaldEagle p06 stores 32.174, so its 2g is 64.348, and
        // its results confirm the law on their own: on 3161 free-sluice rows of steps without
        // outer iterations, Gate Flow is within one float32 step of it, while 64.3481 puts every
        // row 6e-7 to 8e-7 high. The gated BaldEagle p03 base plan stores 32.17405 and fits
        // 2 x 32.17405 better than 64.348, but a check of its rows does not separate steps without
        // outer iterations.
        let free = (submergence < ORIFICE_ALONE).then(|| {
            let h = if submergence < SUBMERGED_FROM {
                head
            } else {
                3.0 * difference
            };
            let flow = pow32(self.two_g, 0.5)
                * self.sluice_coefficient
                * self.width
                * opening
                * pow32(h, 0.5);
            (flow, 0.5 * flow / h)
        });
        let orifice = (submergence > SUBMERGED_FROM && difference > LEAST_HEAD).then(|| {
            let root = pow32(self.two_g * difference, 0.5);
            let flow = self.orifice_coefficient * self.width * opening * root;
            (flow, 0.5 * flow / difference)
        });
        match (free, orifice) {
            (Some((free, free_slope)), Some((orifice, orifice_slope))) => {
                let weight = (submergence - SUBMERGED_FROM) / (ORIFICE_ALONE - SUBMERGED_FROM);
                (
                    free + weight * (orifice - free),
                    free_slope + weight * (orifice_slope - free_slope),
                )
            }
            (Some(one), None) | (None, Some(one)) => one,
            (None, None) => (0.0, 0.0),
        }
    }
}

/// The station a gated connection's head-water and tail-water stages refer to: the midpoint of
/// the openings' station extent, as read from the HEC-RAS 7.0.2 solver.
/// BaldEagle p06's two openings (5258 and 5278 ft, reference 5268 ft) confirm it but cannot tell
/// it from their mean; for three or more unevenly spaced openings it is an assumption. NaN
/// without an opening.
fn reference_station(openings: &[crate::same_mesh_layout::SameMeshOpening]) -> f32 {
    let mut stations = openings.iter().map(|o| o.station);
    let Some(first) = stations.next() else {
        return f32::NAN;
    };
    let (low, high) = stations.fold((first, first), |(low, high), s| (low.min(s), high.max(s)));
    0.5 * (low + high)
}

/// The low point of each structure's centerline profile, by structure row (`Table Info`
/// `Centerline Profile` into `Profile Data`): the middle of the first run of consecutive lowest
/// points ([`lowest_run_middle`]), NaN for a structure without a profile. A plan without the
/// tables gives an empty list. A connection without an outlet reports it as `Weir Sta for WS HW`
/// and `TW`.
fn weir_low_stations(bundle: &Bundle) -> Result<Vec<f32>, String> {
    let h = &bundle.h5;
    if !h.exists(TABLES)? || !h.exists(PROFILES)? {
        return Ok(Vec::new());
    }
    let (shape, profile) = h.f32_array(PROFILES)?;
    if !matches!(shape.as_slice(), [_, 2]) {
        return Err(format!("{PROFILES}: expected station-elevation rows"));
    }
    let profile = profile.as_chunks::<2>().0;
    let starts = h.compound_number(TABLES, "Centerline Profile (Index)")?;
    let counts = h.compound_number(TABLES, "Centerline Profile (Count)")?;
    Ok(starts
        .iter()
        .zip(&counts)
        .map(|(&start, &count)| {
            if !(start >= 0.0 && count >= 1.0) {
                return f32::NAN;
            }
            let start = start as usize;
            profile
                .get(start..start.saturating_add(count as usize))
                .map_or(f32::NAN, lowest_run_middle)
        })
        .collect())
}

/// The middle of the first run of consecutive points at the profile's lowest finite elevation,
/// NaN without one. A single lowest point gives its own station. HEC-RAS 7.0.2 reports this
/// station with mesh overflow (Chippewa_2D crests with one, two and 32 lowest points, and with
/// two separate low runs) and with weir-equation overflow: BaldEagle g03's levees (single low points at 7990.29, 10025.5 and
/// 2819.67 ft) and Sayers Dam with a weir-equation crest (657 ft from 1774.3 to 2374.3 ft,
/// reported 2074.3 ft).
pub(crate) fn lowest_run_middle(points: &[[f32; 2]]) -> f32 {
    let low = points
        .iter()
        .map(|point| point[1])
        .filter(|z| z.is_finite())
        .fold(f32::INFINITY, f32::min);
    let Some(first) = points.iter().position(|point| point[1] == low) else {
        return f32::NAN;
    };
    let last = points[first..]
        .iter()
        .take_while(|point| point[1] == low)
        .count()
        + first
        - 1;
    0.5 * (points[first][0] + points[last][0])
}

/// The run-time stop on a submerged state the run would take. Whether a run reaches one depends
/// on the stages, so no plan check can refuse it before the run.
fn submerged_state_stop(
    connection: &str,
    group: &str,
    gate: &Gate,
    opening: f32,
    head: f32,
    tail: f32,
    hour: f32,
) -> String {
    format!(
        "{GATE_RANGE_KEY}: {connection}: gate group {group:?} is submerged {hour:.4} h after the \
         simulation start (head water {head:.3} ft and tail water {tail:.3} ft above the {invert} \
         ft invert, opening {opening} ft; the lower water is at or above 0.67 of the higher, \
         and the tail water is above the head water or at or above 0.9 of it). Submerged gate \
         flow has been compared with HEC-RAS only below 0.9 with the head water higher, so the \
         run stops here and writes no results.",
        invert = gate.invert,
    )
}

/// The run-time stop when an outlet rating curve has emptied the cell it draws from.
fn outlet_source_stop(connection: &str, cell: usize, hour: f32) -> String {
    format!(
        "{GATE_RANGE_KEY}: {connection}: the outlet rating curve has emptied its head-water cell \
         {cell} {hour:.4} h after the simulation start. HEC-RAS then takes the cell below its bed, \
         so there is no result to compare with; the run stops here and writes no results."
    )
}

/// The run-time stop when the gate law has no value at a stage the step evaluates it at.
fn no_flow_law_stop(
    connection: &str,
    group: &str,
    gate: &Gate,
    opening: f32,
    head: f32,
    tail: f32,
    hour: f32,
) -> String {
    format!(
        "{GATE_RANGE_KEY}: {connection}: gate group {group:?} has no flow law {hour:.4} h after \
         the simulation start (head water {head:.3} ft and tail water {tail:.3} ft above the \
         {invert} ft invert, opening {opening} ft). Below 1.25 openings of head the weir \
         part from submergence 0.76 has a curve only for a broad-crested spillway, so the \
         run stops here and writes no results.",
        invert = gate.invert,
    )
}

/// The run-time stop when a step would read a stepped crest face's table above its last knot.
/// The section above that knot has been compared with HEC-RAS only in 2D-only 7.0 diffusion-wave
/// plans, so any other run does not solve there. The stable key leads the detail.
fn crest_above_last_knot_stop(
    connection: &str,
    face: usize,
    last: f64,
    height: f64,
    hour: f32,
) -> String {
    format!(
        "{CREST_ABOVE_LAST_KNOT_KEY}: {connection}: the crest table of mesh face {face} would be \
         read {height:.4} ft above its last knot ({last:.5} ft) in the step starting {hour:.4} h \
         after the simulation start (0 in a warm-up step). The section above the last knot \
         has not been compared with HEC-RAS in this kind of plan, so the run stops here and \
         writes no results."
    )
}

/// The run-time stop when the prescribed opening is above the gate height. The plan check
/// refuses such a schedule before the run; this is the backstop.
fn opening_above_height_stop(
    connection: &str,
    group: &str,
    gate: &Gate,
    opening: f32,
    hour: f32,
) -> String {
    format!(
        "{GATE_RANGE_KEY}: {connection}: gate group {group:?}: gate opening exceeds the group \
         height ({opening} ft against {height} ft, {hour:.4} h after the simulation start). \
         The run stops here and writes no results.",
        height = gate.height,
    )
}

/// A connection's crest profile and face-point stations as its crest tables use them.
#[derive(Debug, PartialEq)]
pub(crate) struct PreparedCrest {
    /// Face-point stations clamped to the ends of the profile (one more than the faces).
    pub(crate) stations: Vec<f32>,
    /// (station, elevation), with every interior face station present.
    pub(crate) profile: Vec<[f32; 2]>,
}

/// Prepare a connection's crest profile for its face tables, all in float32. `stations` are the
/// face-point stations. Each interior face station the profile lacks is inserted by linear
/// interpolation, so each face table spans exactly its own stations.
///
/// The crest keeps its printed elevations where it lies below a face's cells. HEC-RAS 7.0.2 logs
/// that it raises such a weir to the cell minimum, but its face results show the face sections
/// are not raised: on a 26-face connection whose crest lies up to 18.33 ft below both cells of
/// four faces, native reports flow over those faces with both cells dry, and the ratio of the
/// reported face flow to the face velocity on the deepest of them (401.2 ft2 on six rows) is the
/// printed crest's section at the bed-limited face stage (`forcing::interior_face_stage`) of the
/// two dry cells (400.8 ft2), where a raised crest has no section at all.
pub(crate) fn prepare_crest(profile: &[[f32; 2]], stations: &[f32]) -> PreparedCrest {
    let mut profile = profile.to_vec();
    let mut stations = stations.to_vec();
    let (Some(&[first, _]), Some(&[last, _])) = (profile.first(), profile.last()) else {
        return PreparedCrest { stations, profile };
    };
    for station in &mut stations {
        *station = station.clamp(first, last);
    }
    // The head-water and tail-water face maps of a same-mesh connection are equal (the layout
    // reader checks it), so one pass inserts the stations of both sides.
    let interior = stations.len().saturating_sub(1);
    for &station in stations.iter().take(interior).skip(1) {
        insert_station(&mut profile, station);
    }
    PreparedCrest { stations, profile }
}

/// Insert the profile point at `station`, unless one is there or the station is outside the
/// profile. An unset neighbour gives an unset elevation.
fn insert_station(profile: &mut Vec<[f32; 2]>, station: f32) {
    let at = profile.partition_point(|p| p[0] < station);
    if at == 0 || at == profile.len() || profile[at][0] == station {
        return;
    }
    let ([s0, z0], [s1, z1]) = (profile[at - 1], profile[at]);
    let elevation = if z0 >= UNSET_CREST {
        z0
    } else if z1 >= UNSET_CREST {
        z1
    } else {
        z0 + ((station - s0) / (s1 - s0)) * (z1 - z0)
    };
    profile.insert(at, [station, elevation]);
}

/// How far a crest may lie below a cell beside it and still become that cell's bed, in ft.
///
/// Read off the starting stages of a 300,219-cell rain plan (HEC-RAS 7.0.2, 17 connections): the
/// 37 dry cells beside a crest 1e-4 to 0.0082 ft below them start at the crest's lowest point; the
/// eleven beside a crest 0.0155 to 18.3 ft below them keep their beds.
const CREST_BED_TOLERANCE: f32 = 0.01;

/// Lower the bed of every cell that lies less than [`CREST_BED_TOLERANCE`] above the crest of a
/// connection face beside it to that crest, and slide the cell's volume table down with it. The
/// mesh keeps the bed the cell had: the face stages take their bed step from it (`CellBeds`). The
/// crest sections must be installed: a connection face's minimum elevation is then its crest's
/// lowest point.
fn lower_beds_to_crests(area: &mut FlowArea, faces: &[usize]) {
    let mesh = &area.mesh;
    let mut lowered = std::collections::BTreeMap::new();
    for &face in faces {
        let crest = mesh.faces[face].minimum_elevation;
        for cell in mesh.faces[face].cells {
            let drop = mesh.cells[cell].minimum_elevation - crest;
            if mesh.is_physical_cell(cell) && drop > 0.0 && drop <= CREST_BED_TOLERANCE {
                let low = lowered.entry(cell).or_insert(crest);
                *low = crest.min(*low);
            }
        }
    }
    if lowered.is_empty() {
        return;
    }
    let volumes = Arc::make_mut(&mut area.tables.cell_volume);
    for (&cell, &crest) in &lowered {
        let bed = area.mesh.cells[cell].minimum_elevation;
        for row in volumes.curve_mut(cell) {
            row[0] = if row[0] == bed {
                crest
            } else {
                row[0] - (bed - crest)
            };
        }
    }
    let (mesh, _) = area.edit();
    for (cell, crest) in lowered {
        let own = mesh.cells[cell].minimum_elevation;
        if mesh.own_beds.iter().all(|&(known, _)| known != cell) {
            mesh.own_beds.push((cell, own));
        }
        mesh.cells[cell].minimum_elevation = crest;
    }
}

/// Replace each connection face's hydraulic table by crest-section rows at elevation knots over
/// its weir-station interval of the prepared crest ([`prepare_crest`], [`crest_knots`],
/// [`section_table`]), and its minimum elevation by the first knot. Between rows the ordinary
/// face-table interpolation applies (`htab::face_section`: area and hydraulic radius linear in
/// stage), as in HEC-RAS 7.0.2 (observed on BaldEagle N1: the stepped faces 7 and 10 show the
/// radius linear between knots about 0.52 ft apart). The earlier exact radius at the stage was
/// chosen against a three-row table (crest minimum, top, top + 100 ft) on BaldEagle p03.
fn install_crest_sections(
    geometry: &mut Geometry,
    layout: &SameMeshLayout,
    prepared: &PreparedCrest,
) -> Result<Vec<CrestRange>, String> {
    let (mesh, tables) = geometry.areas[layout.area].edit();
    let mut ranges = Vec::with_capacity(layout.faces.len());
    for (k, &face) in layout.faces.iter().enumerate() {
        let [start, end] = [prepared.stations[k], prepared.stations[k + 1]];
        let roughness = tables
            .curve(face)
            .first()
            .map(|row| row[3])
            .ok_or_else(|| format!("{}: face {face} has no hydraulic table", layout.name))?;
        let (knots, curve) = face_crest_table(&prepared.profile, start, end, roughness)
            .ok_or_else(|| format!("{}: face {face} has no crest elevation", layout.name))?;
        let begin = tables.values.len();
        tables.values.extend_from_slice(&curve);
        tables.set_range(face, begin..tables.values.len());
        mesh.faces[face].minimum_elevation = curve[0][0];
        ranges.push(CrestRange::of(&knots));
    }
    Ok(ranges)
}

/// The elevation knots and table rows of the face over `[start, end]` of a crest profile; `None`
/// when no elevation there is set.
pub(crate) fn face_crest_table(
    profile: &[[f32; 2]],
    start: f32,
    end: f32,
    roughness: f32,
) -> Option<(Vec<f32>, Vec<[f32; 4]>)> {
    let knots = crest_knots(profile, start, end)?;
    let curve = section_table(&clip_profile(profile, start, end), &knots, roughness);
    Some((knots, curve))
}

/// A crest elevation at or above this is unset.
pub(crate) const UNSET_CREST: f32 = 1.0e38;

/// Elevation knots of a connection face's crest table, by the rule read from HEC-RAS 7.0.2
/// (a hypothesis until a native confirms it). The crest points that bracket
/// `[start, end]` run from the last at or before `start` to the first at or after `end`, at least
/// two points. Bottom and top are their lowest and highest set elevation;
/// `dz = max((top - bottom) / 50, 0.5)`; the knots run from bottom by repeated float32 addition
/// until one reaches top. A flat face has the single knot `bottom`. `None` when no elevation is set.
fn crest_knots(crest: &[[f32; 2]], start: f32, end: f32) -> Option<Vec<f32>> {
    let last = crest.len().checked_sub(1)?;
    let first = crest.partition_point(|p| p[0] <= start).saturating_sub(1);
    let stop = crest
        .partition_point(|p| p[0] < end)
        .max(first + 1)
        .min(last);
    let (bottom, top) = crest[first..=stop]
        .iter()
        .map(|p| p[1])
        .filter(|&z| z < UNSET_CREST)
        .fold(None, |range: Option<(f32, f32)>, z| {
            Some(range.map_or((z, z), |(low, high)| (low.min(z), high.max(z))))
        })?;
    let dz = ((top - bottom) / 50.0).max(0.5);
    let mut knots = vec![bottom];
    let mut z = bottom;
    while z < top {
        z += dz;
        knots.push(z);
    }
    Some(knots)
}

/// Crest elevation just right of `station` (`right`) or just left of it.
pub(crate) fn crest_at(profile: &[[f32; 2]], station: f32, right: bool) -> f32 {
    let index = if right {
        profile.partition_point(|p| p[0] <= station)
    } else {
        profile.partition_point(|p| p[0] < station)
    };
    if index == 0 {
        return profile[0][1];
    }
    let Some(&[s1, z1]) = profile.get(index) else {
        return profile[profile.len() - 1][1];
    };
    let [s0, z0] = profile[index - 1];
    if s1 == s0 {
        return z1;
    }
    z0 + (z1 - z0) * (station - s0) / (s1 - s0)
}

/// The crest profile over `[start, end]`, keeping interior vertical steps.
pub(crate) fn clip_profile(profile: &[[f32; 2]], start: f32, end: f32) -> Vec<[f64; 2]> {
    let mut out = vec![[f64::from(start), f64::from(crest_at(profile, start, true))]];
    out.extend(
        profile
            .iter()
            .filter(|p| start < p[0] && p[0] < end)
            .map(|p| [f64::from(p[0]), f64::from(p[1])]),
    );
    out.push([f64::from(end), f64::from(crest_at(profile, end, false))]);
    out
}

/// Area and wetted perimeter of a station-elevation profile at a water surface.
pub(crate) fn section(profile: &[[f64; 2]], water: f64) -> (f64, f64) {
    let (mut area, mut perimeter) = (0.0, 0.0);
    for pair in profile.windows(2) {
        let ([s0, z0], [s1, z1]) = (pair[0], pair[1]);
        let width = s1 - s0;
        let (low, high) = (z0.min(z1), z0.max(z1));
        if water <= low {
            continue;
        }
        if width == 0.0 {
            // A vertical step wets its wall (p03 face 10: excluding it is 42% fast at 36 h).
            perimeter += water.min(high) - low;
            continue;
        }
        let length = width.hypot(z1 - z0);
        if water >= high {
            area += width * (water - (z0 + z1) * 0.5);
            perimeter += length;
        } else {
            let wet = (water - low) / (high - low);
            area += 0.5 * wet * width * (water - low);
            perimeter += wet * length;
        }
    }
    (area, perimeter)
}

/// Rows (elevation, area, wetted perimeter, Manning's n): the exact section of `profile` at each
/// knot, with zero area at the first, then one row 100 ft above the highest profile elevation.
/// HEC-RAS 7.0.2 widens a stepped face above its last knot by the part of the profile wet at that
/// knot alone. The last knot lies above the crest top in most tables, so the whole face counts.
/// Where the knots land on the top exactly, crest at that elevation carries nothing at any stage:
/// a breach cut 1 ft into a level crest conveys through the opening alone, and one cut 0.8 ft
/// conveys over the whole face (derived Chippewa_2D p02, ten openings, `docs/2d-breach.md`). A
/// flat face has one knot and keeps its whole width and an exact radius (R = depth).
fn section_table(profile: &[[f64; 2]], knots: &[f32], roughness: f32) -> Vec<[f32; 4]> {
    let mut rows: Vec<[f32; 4]> = knots
        .iter()
        .enumerate()
        .map(|(k, &knot)| {
            let (area, perimeter) = section(profile, f64::from(knot));
            let area = if k == 0 { 0.0 } else { area as f32 };
            [knot, area, perimeter as f32, roughness]
        })
        .collect();
    let cap = profile.iter().map(|p| p[1]).fold(f64::MIN, f64::max) + 100.0;
    if rows.last().is_some_and(|row| cap > f64::from(row[0])) {
        let last = knots.last().map_or(f64::NAN, |&knot| f64::from(knot));
        let (mut area, mut perimeter) = (0.0, 0.0);
        for span in profile.windows(2) {
            if knots.len() == 1 || span[0][1].min(span[1][1]) < last {
                let wet = section(span, cap);
                area += wet.0;
                perimeter += wet.1;
            }
        }
        rows.push([cap as f32, area as f32, perimeter as f32, roughness]);
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    const CREST: [[f32; 2]; 7] = [
        [-0.08, 683.0],
        [0.0, 683.0],
        [1774.3, 683.0],
        [1774.3, 657.0],
        [2374.3, 657.0],
        [2374.3, 683.0],
        [6823.917, 683.0],
    ];

    #[test]
    fn clips_the_crest_with_its_steps() {
        let face = clip_profile(&CREST, 1762.955, 1965.452);
        assert_eq!(face.len(), 4);
        assert_eq!(face[0][1], 683.0);
        assert_eq!(face[1], [f64::from(1774.3_f32), 683.0]);
        assert_eq!(face[2], [f64::from(1774.3_f32), 657.0]);
        assert_eq!(face[3][1], 657.0);
        let flat = clip_profile(&CREST, 1965.452, 2211.492);
        assert_eq!(
            flat.iter().map(|p| p[1]).collect::<Vec<_>>(),
            [657.0, 657.0]
        );
    }

    /// One connection of a 300,219-cell rain plan (HEC-RAS 7.0.2): a dry cell with its bed at
    /// 113.6875 ft starts at the 113.6793 ft low of the crest beside it; the cell with its bed at
    /// 114.5673 ft keeps it beside a crest that is 0.0155 ft lower.
    #[test]
    fn a_crest_just_below_a_cell_becomes_its_bed() {
        let mut area = crate::forcing::tests::two_cell_area();
        let volumes = area.tables.cell_volume.clone();
        let beds = |area: &FlowArea| [0, 1].map(|i| area.mesh.cells[i].minimum_elevation);
        let crest = |area: &mut FlowArea, z: f32| {
            area.edit().0.faces[2].minimum_elevation = z;
            lower_beds_to_crests(area, &[2]);
        };
        // Beds 100 and 100.5 ft: a crest above both, level with one, or too far below it.
        for z in [100.7, 100.5, 100.4845] {
            crest(&mut area, z);
            assert_eq!(beds(&area), [100.0, 100.5], "{z}");
            assert!(Arc::ptr_eq(&volumes, &area.tables.cell_volume));
        }
        crest(&mut area, 100.4918);
        assert_eq!(beds(&area), [100.0, 100.4918]);
        let slid = area.tables.cell_volume.curve(1);
        assert_eq!(slid[0], [100.4918, 0.0]);
        for (row, own) in slid.iter().zip(volumes.curve(1)) {
            assert!((own[0] - row[0] - 0.0082).abs() < 2e-5 && row[1] == own[1]);
        }
        assert_eq!(area.tables.cell_volume.curve(0), volumes.curve(0));
        // The dry cell starts there.
        assert_eq!(
            crate::boundary::initial_stage(&area.mesh, &[]),
            [100.0, f64::from(100.4918_f32)]
        );
        // A crest far below the one cell can still be the bed of the other.
        crest(&mut area, 99.995);
        assert_eq!(beds(&area), [99.995, 100.4918]);
        // Lowered again by another connection, a cell keeps its first bed.
        crest(&mut area, 99.99);
        assert_eq!(area.mesh.own_beds, [(1, 100.5), (0, 100.0)]);
    }

    #[test]
    fn crest_section_of_a_flat_face_is_rectangular() {
        let flat = clip_profile(&CREST, 1965.452, 2211.492);
        let table = section_table(&flat, &[657.0], 0.1);
        assert_eq!(table[0], [657.0, 0.0, 0.0, 0.1]);
        let width = f64::from(2211.492_f32) - f64::from(1965.452_f32);
        let (area, perimeter) = section(&flat, 670.0);
        assert!((area - 13.0 * width).abs() < 1e-9);
        assert!((perimeter - width).abs() < 1e-9);
    }

    fn gate() -> Gate {
        Gate {
            width: 7.0,
            height: 15.0,
            invert: 593.0,
            sluice_coefficient: 0.65,
            orifice_coefficient: 0.8,
            weir_coefficient: 3.0,
            broad_crested: true,
            two_g: 2.0 * 32.17405,
            openings: Vec::new(),
            schedule: Series::constant(2.0),
        }
    }

    #[test]
    fn gate_regimes_follow_the_native_rows() {
        let g = gate();
        // Weir through the opening (p03 DSS row 236: 112.9856 cfs for two openings).
        let weir = 2.0 * g.discharge(2.0, 1.93427, 0.0).unwrap();
        assert!((weir - 112.9856).abs() < 2e-3, "{weir}");
        // Transition: weir at the full head moved toward sluice (rows 251, 260, 299).
        for (head, native) in [
            (2.02112, 124.3497),
            (2.04736, 131.1719),
            (2.21991, 173.4893),
        ] {
            let q = 2.0 * g.discharge(2.0, head, 0.0).unwrap();
            assert!((q - native).abs() < 5e-3, "{head}: {q} vs {native}");
        }
        // Free sluice from 1.25 times the opening (row 480 segment flow at 10.75018 ft).
        let sluice = 2.0 * g.discharge(2.0, 10.75018, 0.0).unwrap();
        assert!((sluice - 478.6821).abs() < 2e-3, "{sluice}");
        assert_eq!(g.discharge(0.0, 5.0, 0.0), Some(0.0));
        // From 0.76 the broad-crested curve reduces the weir part below 1.25 openings.
        let drowned = g.discharge(2.0, 2.2, 1.76).unwrap();
        assert!(drowned < g.discharge(2.0, 2.2, 0.0).unwrap(), "{drowned}");
    }

    #[test]
    fn time_zero_gate_row_uses_the_starting_stages_before_any_step() {
        let starting = [590.0, 591.0, 600.0];
        // No step yet and no gate stages: the starting stages stand in.
        assert_eq!(used_gate_stage(false, &[], &starting).unwrap(), &starting);
        // The gate is dry at that start (head below the invert 593 ft): every opening reads 0 cfs.
        let g = gate();
        assert_eq!(
            g.discharge(2.0, 591.0 - g.invert, 590.0 - g.invert),
            Some(0.0)
        );
    }

    #[test]
    fn an_empty_or_short_gate_stage_after_a_step_is_an_error() {
        let starting = [590.0, 591.0, 600.0];
        assert!(used_gate_stage(true, &[], &starting).is_err());
        assert!(used_gate_stage(true, &[590.0], &starting).is_err());
        assert!(used_gate_stage(false, &[590.0], &starting).is_err());
        // A full set is used as it is, stepped or not.
        let used = [591.5, 592.0, 601.0];
        assert_eq!(used_gate_stage(true, &used, &starting).unwrap(), &used);
    }

    #[test]
    fn stepped_face_counts_the_wall() {
        let face = clip_profile(&CREST, 1762.955, 1965.452);
        let (area, perimeter) = section(&face, 670.0);
        let spill = f64::from(1965.452_f32) - f64::from(1774.3_f32);
        assert!((area - 13.0 * spill).abs() < 1e-6);
        assert!((perimeter - (spill + 13.0)).abs() < 1e-6);
    }
}

#[cfg(test)]
mod same_mesh_form_tests {
    use super::{CapRowReads, CapRowTally, clip_profile, crest_knots, section, section_table};
    use crate::htab::face_section;

    /// Sayers Dam's crest (BaldEagle N1 `.x09`).
    const CREST: [[f32; 2]; 7] = [
        [-0.08, 683.0],
        [0.0, 683.0],
        [1774.3, 683.0],
        [1774.3, 657.0],
        [2374.3, 657.0],
        [2374.3, 683.0],
        [6823.917, 683.0],
    ];

    #[test]
    fn stepped_face_knots_follow_the_rule() {
        // Segment 7: bracketing points 1..=4, bottom 657, top 683.
        let knots = crest_knots(&CREST, 1762.955, 1965.452).unwrap();
        let dz = 26.0_f32 / 50.0;
        assert_eq!(dz.to_bits(), 0x3f05_1eb8);
        assert_eq!(knots.len(), 51);
        assert_eq!(knots[0], 657.0);
        assert_eq!(knots[1], 657.0_f32 + dz);
        assert_eq!(knots[2], 657.0_f32 + dz + dz);
        assert!(
            knots[49] < 683.0 && knots[50] >= 683.0,
            "{:?}",
            &knots[48..]
        );
        // 683 + 2^-10: sixteen f32 steps above the top.
        assert_eq!(knots[50].to_bits(), 683.0_f32.to_bits() + 16);
        // Segment 10 brackets the step from the other side and gets the same knots.
        assert_eq!(crest_knots(&CREST, 2365.105, 2672.695).unwrap(), knots);
    }

    #[test]
    fn flat_face_has_one_knot_and_the_cap_row() {
        let knots = crest_knots(&CREST, 1965.452, 2211.492).unwrap();
        assert_eq!(knots, [657.0]);
        let flat = clip_profile(&CREST, 1965.452, 2211.492);
        let table = section_table(&flat, &knots, 0.1);
        assert_eq!(table.len(), 2);
        assert_eq!(table[0], [657.0, 0.0, 0.0, 0.1]);
        assert_eq!(table[1][0], 757.0);
        // The radius stays the depth between the bottom and the cap.
        let width = f64::from(2211.492_f32) - f64::from(1965.452_f32);
        for stage in [657.0309, 657.5344, 658.4485] {
            let (h, radius) = face_section(&table, width, stage, 1.0);
            let depth = stage - 657.0;
            assert!((radius / depth - 1.0).abs() < 1e-6, "{stage}: {radius}");
            assert!(
                (h.area / (width * depth) - 1.0).abs() < 1e-6,
                "{stage}: {}",
                h.area
            );
        }
    }

    #[test]
    fn stepped_face_radius_is_linear_between_knots() {
        let face = clip_profile(&CREST, 2365.105, 2672.695);
        let knots = crest_knots(&CREST, 2365.105, 2672.695).unwrap();
        let table = section_table(&face, &knots, 0.08);
        assert_eq!(table.len(), 52);
        assert_eq!(table[0], [657.0, 0.0, 0.0, 0.08]);
        assert_eq!(table[51][0], 783.0);
        let width = f64::from(2374.3_f32) - f64::from(2365.105_f32);
        let exact = |depth: f64| width * depth / (width + depth);
        for (k, row) in table.iter().enumerate().take(50).skip(1) {
            let depth = f64::from(row[0]) - 657.0;
            let (area, perimeter) = section(&face, f64::from(row[0]));
            assert_eq!(row[1], area as f32, "knot {k}");
            assert_eq!(row[2], perimeter as f32, "knot {k}");
            assert!((f64::from(row[1] / row[2]) / exact(depth) - 1.0).abs() < 1e-6);
        }
        // Halfway to the first knot the radius is half the knot's, below the exact radius.
        let half = (657.0 + f64::from(table[1][0])) / 2.0;
        let (h, radius) = face_section(&table, width, half, 1.0);
        let at_knot = f64::from(table[1][1] / table[1][2]);
        assert!((radius - at_knot / 2.0).abs() < 1e-7, "{radius}");
        assert!(radius < exact(half - 657.0));
        assert!((h.area - width * (half - 657.0)).abs() < 1e-4, "{}", h.area);
    }

    #[test]
    fn bracket_reaches_the_points_outside_the_face() {
        // The face [12, 18] lies on a slope; its bracketing points are 10 (650) and 20 (683).
        let crest = [[0.0, 683.0], [10.0, 650.0], [20.0, 683.0]];
        let knots = crest_knots(&crest, 12.0, 18.0).unwrap();
        assert_eq!(knots[0], 650.0);
        assert_eq!(knots[1], 650.0_f32 + 33.0 / 50.0);
        assert!(*knots.last().unwrap() >= 683.0);
        // Unset elevations do not count; none set gives no knots.
        let unset = [[0.0, 3.4e38], [10.0, 657.0], [20.0, 3.4e38]];
        assert_eq!(crest_knots(&unset, 12.0, 18.0).unwrap(), [657.0]);
        assert_eq!(crest_knots(&[[0.0, 3.4e38], [1.0, 3.4e38]], 0.0, 1.0), None);
    }

    /// Each step reads the state of the call before it; the final state is never read.
    #[test]
    fn cap_row_reads_count_the_step_that_reads_the_state() {
        let stepped = [true, false];
        let faces = [28334, 28248];
        let mut tally = CapRowTally::default();
        tally.observe(&stepped, &faces, 0.0, vec![-0.1, 0.2]);
        tally.observe(&stepped, &faces, 0.5, vec![0.3, 0.4]);
        tally.observe(&stepped, &faces, 1.0, vec![0.05, f64::NAN]);
        tally.observe(&stepped, &faces, 1.5, vec![9.0, 9.0]);
        assert_eq!(tally.steps, [false, true, true]);
        assert_eq!(tally.faces, [true, false]);
        assert_eq!(tally.largest, Some((0.3, 28334, 0.5)));
        assert_eq!(tally.flat_head, 0.4);
        // A run starts the tally again.
        tally.observe(&stepped, &faces, 0.0, vec![-1.0, -1.0]);
        assert!(tally.steps.is_empty() && tally.largest.is_none());
        assert_eq!(tally.flat_head, 0.0);
    }

    #[test]
    fn cap_row_report_joins_connections_by_step() {
        let mut first = CapRowTally::default();
        let mut second = CapRowTally::default();
        let rows = [
            (0.0, 0.2, -1.0),
            (1.0, -1.0, -1.0),
            (2.0, -1.0, 0.5),
            (3.0, 0.0, 0.0),
        ];
        for (hour, a, b) in rows {
            first.observe(&[true], &[7], hour, vec![a]);
            second.observe(&[true], &[10], hour, vec![b]);
        }
        let report = CapRowReads::merge([("Dam A", &first), ("Dam B", &second)]);
        assert_eq!(report.steps, 2);
        assert_eq!(report.faces, 2);
        assert_eq!(report.largest_height_ft, 0.5);
        assert_eq!(report.at, Some(("Dam B".to_owned(), 10, 2.0)));
        let warning = report.warning().unwrap();
        assert!(
            warning.contains("on 2 accepted steps (2 faces"),
            "{warning}"
        );
        assert!(warning.contains("Dam B face 10"), "{warning}");
        assert!(
            warning.contains("has not been compared with HEC-RAS"),
            "{warning}"
        );
        // Flat faces alone: the largest head, no warning.
        let mut flat = CapRowTally::default();
        flat.observe(&[false], &[8], 0.0, vec![1.2]);
        flat.observe(&[false], &[8], 1.0, vec![1.3]);
        let report = CapRowReads::merge([("Dam A", &flat)]);
        assert_eq!((report.steps, report.faces), (0, 0));
        assert_eq!(report.flat_largest_head_ft, 1.2);
        assert_eq!(report.warning(), None);
    }

    /// Sayers Dam's gate group in stock BaldEagle p06 (`Gate Groups/Attributes`).
    fn sayers_gate() -> super::Gate {
        super::Gate {
            width: 7.0,
            height: 15.0,
            invert: 593.0,
            sluice_coefficient: 0.65,
            orifice_coefficient: 0.8,
            weir_coefficient: 3.0,
            broad_crested: true,
            two_g: 2.0 * 32.174,
            openings: Vec::new(),
            schedule: super::Series::constant(2.0),
        }
    }

    /// Stock BaldEagle p06 (HEC-RAS 7.0.2, one core), Sayers Dam's DSS Hydrograph Output gate
    /// table: free-sluice rows of steps without outer iterations, as float32 bits (row, head
    /// water, tail water, opening, Gate Flow of the two openings).
    const P06_SLUICE: [(usize, u32, u32, u32, u32); 10] = [
        (1737, 0x441e_78de, 0x4414_3a58, 0x4000_0000, 0x4469_6380),
        (1882, 0x441f_1bd9, 0x4414_3f6b, 0x4000_0000, 0x4470_8bf6),
        (3594, 0x4423_124c, 0x4414_55e4, 0x4000_0000, 0x448c_8400),
        (3889, 0x4423_72b2, 0x4414_56b9, 0x4000_0000, 0x448e_4a16),
        (4923, 0x4424_7c05, 0x4414_5c07, 0x4000_0000, 0x4493_0fa2),
        (5048, 0x4424_9172, 0x4414_5f2b, 0x4000_0000, 0x4493_708d),
        (5374, 0x4424_bc09, 0x4414_6762, 0x4000_0000, 0x4494_3079),
        (6130, 0x4424_e8f5, 0x4414_731f, 0x4000_0000, 0x4494_f9db),
        (6849, 0x4424_f217, 0x4414_75d4, 0x4000_0000, 0x4495_22ab),
        (7200, 0x4424_f1c1, 0x4414_75d9, 0x4000_0000, 0x4495_212a),
    ];

    /// With p06's Gravity (32.174) the free-sluice law equals native's Gate Flow bitwise on every
    /// row; with the other plan gravity (32.17405) the same rows are at least five float32 steps
    /// high, so 2g cannot stay one constant.
    #[test]
    fn p06_free_sluice_rows_follow_twice_the_plan_gravity() {
        use crate::native_pow::pow32;
        let gate = sayers_gate();
        for (row, hw, tw, opening, flow) in P06_SLUICE {
            let [hw, tw, opening, flow] = [hw, tw, opening, flow].map(f32::from_bits);
            let (head, tail) = (hw - 593.0, tw - 593.0);
            let q = 2.0 * gate.discharge(opening, head, tail).unwrap();
            assert_eq!(q.to_bits(), flow.to_bits(), "row {row}: {q} against {flow}");
            let old = 2.0 * (pow32(64.3481, 0.5) * 0.65 * 7.0 * opening * pow32(head, 0.5));
            assert!(
                old.to_bits() >= flow.to_bits() + 5,
                "row {row}: 64.3481 gives {old}"
            );
        }
    }

    #[test]
    fn reference_station_is_the_midpoint_of_the_openings() {
        let opening = |station: f32| crate::same_mesh_layout::SameMeshOpening {
            name: String::new(),
            station,
            headwater_cell: 0,
            tailwater_cell: 0,
        };
        let p06 = [opening(5258.0), opening(5278.0)];
        assert_eq!(super::reference_station(&p06), 5268.0);
        // Three unevenly spaced openings: the extent midpoint, not the mean (an assumption).
        let uneven = [opening(0.0), opening(10.0), opening(40.0)];
        assert_eq!(super::reference_station(&uneven), 20.0);
        assert!(super::reference_station(&[]).is_nan());
    }

    /// A connection without outlets refers to the middle of the first run of lowest points; a
    /// lowest point on its own gives its station, a later run at the same elevation is ignored.
    #[test]
    fn the_reported_low_point_is_the_middle_of_the_lowest_run() {
        let sayers = [
            [0.0, 683.0],
            [1774.3, 657.0],
            [2374.3, 657.0],
            [2400.0, 683.0],
        ];
        assert_eq!(super::lowest_run_middle(&sayers), 0.5 * (1774.3 + 2374.3));
        let levee = [[0.0, 580.0], [7990.29, 570.94], [9000.0, 575.0]];
        assert_eq!(super::lowest_run_middle(&levee), 7990.29);
        let two_runs = [[0.0, 84.0], [10.0, 84.0], [20.0, 90.0], [30.0, 84.0]];
        assert_eq!(super::lowest_run_middle(&two_runs), 5.0);
        assert!(super::lowest_run_middle(&[[0.0, f32::NAN]]).is_nan());
        assert!(super::lowest_run_middle(&[]).is_nan());
    }

    /// The submerged pieces at p06's gate, at stages a solver passed through (an independent
    /// evaluation of the same formulas gives these values).
    #[test]
    fn submerged_sluice_follows_the_blend_and_orifice_formulas() {
        let g = sayers_gate();
        let two = |hw: f32, tw: f32| 2.0 * g.discharge(2.0, hw - 593.0, tw - 593.0).unwrap();
        // Submergence 0.7029: sluice and orifice flow blended, then weir and sluice side.
        let blend = two(595.13687, 594.502);
        assert!((blend - 146.40).abs() < 0.02, "{blend}");
        // The tail water below the invert: free flow.
        let free = two(595.1197, 588.3881);
        assert!((free - 149.465).abs() < 0.02, "{free}");
        // Orifice flow alone from 0.8.
        let orifice = g.discharge(2.0, 10.0, 9.0).unwrap();
        assert!((orifice - 89.843).abs() < 1e-3, "{orifice}");
    }

    #[test]
    fn the_law_is_continuous_across_its_switch_points() {
        let g = sayers_gate();
        let q = |head: f32, tail: f32| g.discharge(2.0, head, tail).unwrap();
        let near = |a: f32, b: f32, limit: f32| assert!((a / b - 1.0).abs() < limit, "{a} {b}");
        // Submergence 0.67: the sluice head becomes 3 times the head difference.
        near(q(10.0, 6.699), q(10.0, 6.701), 0.01);
        near(q(2.136871, 1.4316), q(2.136871, 1.4318), 0.003);
        // Submergence 0.8: orifice flow alone.
        near(q(10.0, 7.999), q(10.0, 8.001), 0.002);
        // The head at the opening and at 1.25 times it.
        near(q(1.9999, 0.0), q(2.0001, 0.0), 1e-3);
        near(q(2.4999, 0.0), q(2.5001, 0.0), 1e-3);
    }

    #[test]
    fn the_tangent_weights_the_two_slopes_through_the_opening_blend() {
        // Tail water below the invert. Outside the band the slope held is the derivative of the
        // flow; inside it, the two slopes by the head's place in the band, without the rise of
        // that weight.
        let g = sayers_gate();
        let law = |head: f32| g.law(2.0, head, 0.0).unwrap();
        for head in [1.5_f32, 3.0] {
            let rise = (law(head + 0.01).flow - law(head - 0.01).flow) / 0.02;
            let slope = law(head).slope;
            assert!((slope / rise - 1.0).abs() < 0.01, "{head}: {slope} {rise}");
        }
        for head in [2.05_f32, 2.25, 2.45] {
            let weir_slope = 1.5 * 3.0 * 7.0 * head.sqrt();
            let sluice_slope = 0.5 * (2.0 * 32.174_f32).sqrt() * 0.65 * 7.0 * 2.0 / head.sqrt();
            let fraction = (head - 2.0) / 0.5;
            let held = weir_slope + fraction * (sluice_slope - weir_slope);
            let slope = law(head).slope;
            assert!((slope / held - 1.0).abs() < 1e-5, "{head}: {slope} {held}");
        }
    }

    #[test]
    fn tail_water_above_head_water_swaps_the_sides() {
        let g = sayers_gate();
        for (high, low) in [(5.0, 3.0), (2.2, 0.5), (1.5, 0.5), (10.0, -4.0)] {
            let forward = g.discharge(2.0, high, low).unwrap();
            assert!(forward > 0.0, "{high} {low}");
            assert_eq!(g.discharge(2.0, low, high), Some(-forward), "{high} {low}");
        }
        // Level water, or both sides below the invert: no flow.
        for (head, tail) in [(5.0, 5.0), (1.5, 1.5), (-1.0, -2.0)] {
            assert_eq!(g.discharge(2.0, head, tail), Some(0.0), "{head} {tail}");
        }
    }

    #[test]
    fn weir_flow_follows_the_broad_crested_curve_from_076() {
        let g = sayers_gate();
        assert_eq!(g.discharge(2.0, 1.0, 0.25), g.discharge(2.0, 1.0, 0.0));
        // Submergence 0.8 sits halfway between the 0.76 and 0.84 knots of the curve.
        let free = g.discharge(2.0, 1.5, 0.0).unwrap();
        let drowned = g.discharge(2.0, 1.5, 1.2).unwrap();
        assert!(drowned < free && drowned > 0.98 * free, "{drowned} {free}");
    }

    #[test]
    fn the_gate_stops_carry_the_key_and_plain_messages() {
        let gate = sayers_gate();
        let text =
            super::submerged_state_stop("Sayers Dam", "Gate #1", &gate, 2.0, 10.0, 9.5, 12.5);
        assert_eq!(
            text,
            "geometry.same_mesh_gate_range: Sayers Dam: gate group \"Gate #1\" is submerged \
             12.5000 h after the simulation start (head water 10.000 ft and tail water 9.500 ft \
             above the 593 ft invert, opening 2 ft; the lower water is at or above 0.67 of the \
             higher, and the tail water is above the head water or at or above 0.9 of it). \
             Submerged gate flow has been compared with HEC-RAS only below 0.9 with the head \
             water higher, so the run stops here and writes no results."
        );
        let none = super::no_flow_law_stop("Dam", "G", &gate, 2.0, 2.2, 1.76, 0.0);
        assert!(
            none.starts_with("geometry.same_mesh_gate_range: Dam: gate group \"G\" has no flow"),
            "{none}"
        );
    }

    #[test]
    fn an_opening_above_the_gate_height_stops_with_a_plain_message() {
        let gate = sayers_gate();
        let text = super::opening_above_height_stop("Sayers Dam", "Gate #1", &gate, 16.0, 3.25);
        assert_eq!(
            text,
            "geometry.same_mesh_gate_range: Sayers Dam: gate group \"Gate #1\": gate opening \
             exceeds the group height (16 ft against 15 ft, 3.2500 h after the simulation \
             start). The run stops here and writes no results."
        );
    }
}

#[cfg(test)]
mod gate_p06_tests;

#[cfg(test)]
mod outlet_tests;

#[cfg(test)]
pub(crate) mod crest_stop_tests;

#[cfg(test)]
mod breach_tests;

#[cfg(test)]
mod crest_preparation_tests;
