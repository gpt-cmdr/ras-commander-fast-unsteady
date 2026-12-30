//! Finite-difference inline results at the accepted solve and each output cadence.

use crate::Refusal;
use crate::breach::Opening;
use crate::engine::Engine;
use crate::lateral_culvert::InlineStages;
use crate::structure_path::{BreachFlow, InlineFlow, InlineOverflow};
use fast_unsteady_results::{BreachStart, InlineBreachSeries, InlineSeries};

#[derive(Debug, Clone)]
pub struct InlineOutput {
    structure: [Vec<f32>; 3],
    gates: Vec<[Vec<f32>; 3]>,
    gate_sample: Vec<[f32; 2]>,
    /// Culvert Flow of each culvert group per block.
    culverts: Vec<[Vec<f32>; 3]>,
    culvert_sample: Vec<f32>,
    rule_samples: Vec<f32>,
    observed_openings: Option<Vec<[f32; 2]>>,
    /// This step's gate subtotal, whether every gate is closed, and the written
    /// Total Gate Flow cell of each sampled block.
    step_gates: Option<(f32, bool)>,
    sampled: [bool; 3],
    pending: [Option<usize>; 3],
    breach: [Vec<f32>; 3],
    /// Elapsed seconds at which the structure's breach started.
    pub(crate) breach_started_at: Option<f64>,
}

impl InlineOutput {
    pub(crate) fn new(structure: &InlineOverflow) -> Self {
        let gate_count = structure.gate_names.len();
        Self {
            structure: Default::default(),
            gates: vec![Default::default(); gate_count],
            gate_sample: Vec::with_capacity(gate_count),
            culverts: vec![Default::default(); structure.culvert_names().count()],
            culvert_sample: Vec::new(),
            rule_samples: Vec::new(),
            step_gates: None,
            sampled: [false; 3],
            pending: [None; 3],
            breach: Default::default(),
            breach_started_at: None,
            observed_openings: structure.observed.as_ref().map(|_| {
                structure
                    .openings_at(0.0)
                    .map(|initial| [initial, initial])
                    .collect()
            }),
        }
    }

    pub(crate) fn advance_observed(
        &mut self,
        e: &Engine,
        index: usize,
    ) -> Result<Option<InlineFlow>, Refusal> {
        let Some(openings) = &mut self.observed_openings else {
            return Ok(None);
        };
        let m = e.m;
        let s = &m.inline_overflows[index];
        let (i, j) = (s.upstream, s.downstream);
        let (stage, flow) = if e.solves == 0 {
            (&e.zold, &e.qold)
        } else {
            (&e.asm.z, &e.asm.q)
        };
        let target = e.asm.inline[index].observed_flow.unwrap_or(flow[i]);
        let result = s
            .evaluate_observed(
                [stage[i], stage[j]],
                [target, m.ic.q[i]],
                m.params.gravity,
                openings,
                &mut self.gate_sample,
            )
            .ok_or_else(|| {
                Refusal::unsupported(
                    "output.observed_inline_flow",
                    "observed inline flow outside the qualified regime",
                    "P2",
                )
            })?;
        Ok(Some(result))
    }

    pub(crate) fn sample(
        &mut self,
        e: &Engine,
        index: usize,
        step: usize,
        hour: f32,
    ) -> Result<(), Refusal> {
        let m = e.m;
        let s = &m.inline_overflows[index];
        let sample_at = [
            m.out_stride,
            m.outputs.hydro_stride,
            m.outputs.profile_stride,
        ]
        .map(|stride| step.is_multiple_of(stride));
        if sample_at[0] && s.rules.is_some() {
            self.rule_samples
                .extend(e.asm.inline[index].rules.trace.iter().flatten().copied());
        }
        self.step_gates = None;
        self.sampled = sample_at;
        self.pending = [None; 3];
        let observed = self.advance_observed(e, index)?;
        if !sample_at.into_iter().any(|on| on) {
            return Ok(());
        }
        let (i, j) = (s.upstream, s.downstream);
        let g = m.params.gravity;
        let culverts_at_solve = e.asm.inline[index].culverts.as_slice();
        let (flow, gate_sample) = if let Some(flow) = observed {
            (flow, self.gate_sample.as_slice())
        } else if e.solves == 0 {
            let steady = m
                .steady
                .as_ref()
                .ok_or_else(|| Refusal::invalid("missing inline initial geometry"))?;
            let energy = steady.ctx.hyd(&steady.xs[i], e.zold[i], e.qold[i]).eg;
            let tailwater = steady.ctx.hyd(&steady.xs[j], e.zold[j], e.qold[j]);
            self.gate_sample.clear();
            self.culvert_sample.clear();
            let stages = InlineStages {
                up_energy: energy,
                up_stage: e.zold[i],
                down_stage: e.zold[j],
            };
            let mut flow = s
                .evaluate(hour, energy, e.zold[j], tailwater.eg, g, |q, opening| {
                    self.gate_sample.push([q, opening])
                })
                .and_then(|flow| {
                    s.with_culverts(flow, stages, &Default::default(), |q| {
                        self.culvert_sample.push(q)
                    })
                })
                .ok_or_else(|| {
                    Refusal::unsupported(
                        "output.inline_flow",
                        "stage outside the inline free-flow regime",
                        "P2",
                    )
                })?;
            if s.prescribed_start_stage.is_some() {
                let start = m
                    .inline_starts
                    .iter()
                    .find(|start| start.upstream == i)
                    .ok_or_else(|| {
                        Refusal::unsupported(
                            "output.inline_start_gate",
                            "the structure's steady start is outside the implemented regime",
                            "P2",
                        )
                    })?;
                if s.rules.is_some() {
                    flow.gate = start.flow.gate;
                } else {
                    // With scheduled gates the whole row is the steady solution, found before
                    // the prescribed stage replaced its headwater.
                    flow = start.flow;
                    self.gate_sample.clone_from(&start.gates);
                }
            }
            (flow, self.gate_sample.as_slice())
        } else {
            let flow = e.asm.inline[index]
                .flow
                .ok_or_else(|| Refusal::invalid("inline flow was not assembled"))?;
            (flow, e.asm.inline[index].gates.as_slice())
        };
        let culvert_sample = if e.solves == 0 {
            self.culvert_sample.as_slice()
        } else {
            culverts_at_solve
        };
        if culvert_sample.len() != self.culverts.len() {
            return Err(Refusal::invalid("inline culvert flow was not evaluated"));
        }
        let q = e.qold[i];
        let raw_total = flow.total.discharge;
        let ratio = if raw_total == 0.0 { 1.0 } else { q / raw_total };
        let [hw, tw] = e.inline_stages[index];
        // At the initial profile, structure components are unscaled. Gate-group series use
        // the same discharge ratio as later steps. Preserve the multiply after dividing.
        // Culvert groups follow the weir (ContExp p01 culvert fixtures, HEC-RAS 7.0.2: the
        // first row's weir and culvert flows are unscaled, and later rows' weir and culvert
        // flows add up to the total).
        let culvert_scale = if e.solves == 0 { 1.0 } else { ratio };
        let culvert_flows: Vec<f32> = culvert_sample.iter().map(|q| q * culvert_scale).collect();
        let culvert_total = culvert_sample.iter().sum::<f32>() * culvert_scale;
        let [total, weir, gates] = if e.solves == 0 {
            [q, flow.weir, flow.gate]
        } else {
            [raw_total * ratio, flow.weir * ratio, flow.gate * ratio]
        };
        if !gate_sample.is_empty() {
            let closed = gate_sample.iter().all(|&[q, _]| q == 0.0);
            self.step_gates = Some((gates, closed));
        }
        let breach = s.breach.as_ref().map(|data| {
            let row = breach_row(e.asm.inline[index].breach.opening(), flow.breach);
            (row, if data.is_piping() { 7 } else { 6 })
        });
        for (block, on) in sample_at.into_iter().enumerate() {
            if on {
                if let Some((row, width)) = &breach {
                    self.breach[block].extend(&row[..*width]);
                }
                self.structure[block].extend([total, hw, tw, weir]);
                if s.writes_total_gate() {
                    self.pending[block] = Some(self.structure[block].len());
                    self.structure[block].push(gates);
                } else if s.has_culverts() {
                    self.structure[block].push(culvert_total);
                }
                for (series, &[q_group, opening]) in self.gates.iter_mut().zip(gate_sample) {
                    series[block].extend([q_group * ratio, opening]);
                }
                for (series, &q_group) in self.culverts.iter_mut().zip(&culvert_flows) {
                    series[block].push(q_group);
                }
            }
        }
        Ok(())
    }

    pub(crate) fn series<'a>(
        &'a self,
        s: &'a InlineOverflow,
        sim_start: fast_unsteady_results::time::Instant,
    ) -> InlineSeries<'a> {
        let block_slices =
            |b: &'a [Vec<f32>; 3]| [b[0].as_slice(), b[1].as_slice(), b[2].as_slice()];
        InlineSeries {
            schematic_node: s.schematic_node,
            label: &s.label,
            includes_total_gate: s.writes_total_gate(),
            includes_total_culvert: !s.writes_total_gate() && s.has_culverts(),
            blocks: block_slices(&self.structure),
            culverts: s
                .culvert_names()
                .zip(&self.culverts)
                .map(|(name, c)| (name, block_slices(c)))
                .collect(),
            rules: s
                .rules
                .as_ref()
                .map(|rules| fast_unsteady_results::RuleSeries {
                    descriptions: &rules.descriptions,
                    samples: &self.rule_samples,
                }),
            gates: s
                .gate_names
                .iter()
                .zip(&self.gates)
                .map(|(name, g)| (name.as_str(), block_slices(g)))
                .collect(),
            breach: s.breach.as_ref().map(|data| InlineBreachSeries {
                piping: data.is_piping(),
                blocks: block_slices(&self.breach),
                start: self
                    .breach_started_at
                    .map(|seconds| BreachStart::new(sim_start, seconds)),
            }),
        }
    }
}

/// One `Breaching Variables` row: bottom width, bottom, side slopes, flow, velocity and pipe top.
/// Nothing is known before the breach, a pipe has no side slopes and an open breach has no top.
/// The last column is written for a piping failure only.
fn breach_row(opening: Option<Opening>, flow: Option<BreachFlow>) -> [f32; 7] {
    let Some((opening, flow)) = opening.zip(flow) else {
        return [f32::NAN; 7];
    };
    let [left_slope, right_slope] = if opening.top.is_some() {
        [f32::NAN; 2]
    } else {
        [opening.left_slope, opening.right_slope]
    };
    // An opening still above the water has neither flow nor velocity while the rest of the weir
    // runs (BaldEagleDamBrk p11), and zeros while no part of the weir does (p05, overtopping).
    let [discharge, velocity] = if flow.area > 0.0 {
        [flow.discharge, flow.discharge / flow.area]
    } else if flow.weir_runs {
        [f32::NAN; 2]
    } else {
        [0.0; 2]
    };
    [
        opening.width,
        opening.bottom,
        left_slope,
        right_slope,
        discharge,
        velocity,
        opening.top.unwrap_or(f32::NAN),
    ]
}

/// Native writes the Base, DSS Profile and DSS Hydrograph blocks in that order, each over
/// all inline structures. Its DSS Total Gate Flow comes from one value shared by the gated
/// structures: a structure whose gates are all closed writes the value left by the gated
/// structure written before it, and every other gated structure refreshes it. A structure
/// never inherits its own earlier subtotal: with no other structure behind the shared value
/// it writes zero (Overflow p03, the single elevation-controlled gate after it closes).
pub(crate) fn carry_gate_totals(outputs: &mut [InlineOutput], carried: &mut (f32, Option<usize>)) {
    for block in [0, 2, 1] {
        for (index, output) in outputs.iter_mut().enumerate() {
            let Some((gates, closed)) = output.step_gates else {
                continue;
            };
            if !output.sampled[block] {
                continue;
            }
            let Some(cell) = output.pending[block] else {
                if block == 0 || !closed {
                    *carried = (gates, Some(index));
                }
                continue;
            };
            if block != 0 && closed {
                output.structure[block][cell] = if carried.1 == Some(index) {
                    0.0
                } else {
                    carried.0
                };
            } else {
                *carried = (gates, Some(index));
            }
        }
    }
}
