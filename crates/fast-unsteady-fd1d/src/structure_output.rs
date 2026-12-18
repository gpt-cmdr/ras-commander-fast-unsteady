//! Finite-difference inline results at the accepted solve and each output cadence.

use crate::Refusal;
use crate::engine::Engine;
use crate::lateral_culvert::InlineStages;
use crate::structure_path::{InlineFlow, InlineOverflow};
use fast_unsteady_results::InlineSeries;

#[derive(Debug, Clone)]
pub struct InlineOutput {
    structure: [Vec<f32>; 3],
    gates: Vec<[Vec<f32>; 3]>,
    gate_sample: Vec<[f32; 2]>,
    rule_samples: Vec<f32>,
    observed_openings: Option<Vec<[f32; 2]>>,
    /// This step's gate subtotal, whether every gate is closed, and the written
    /// Total Gate Flow cell of each sampled block.
    step_gates: Option<(f32, bool)>,
    sampled: [bool; 3],
    pending: [Option<usize>; 3],
}

impl InlineOutput {
    pub(crate) fn new(structure: &InlineOverflow) -> Self {
        let gate_count = structure.gate_names.len();
        Self {
            structure: Default::default(),
            gates: vec![Default::default(); gate_count],
            gate_sample: Vec::with_capacity(gate_count),
            rule_samples: Vec::new(),
            step_gates: None,
            sampled: [false; 3],
            pending: [None; 3],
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
            let stages = InlineStages {
                up_energy: energy,
                up_stage: e.zold[i],
                down_energy: tailwater.eg,
                down_stage: e.zold[j],
            };
            let mut flow = s
                .evaluate(hour, energy, e.zold[j], tailwater.eg, g, |q, opening| {
                    self.gate_sample.push([q, opening])
                })
                .and_then(|flow| s.with_culverts(flow, stages, &Default::default()))
                .ok_or_else(|| {
                    Refusal::unsupported(
                        "output.inline_flow",
                        "stage outside the inline free-flow regime",
                        "P2",
                    )
                })?;
            if s.rule_initial_stage.is_some() {
                flow.gate = m.initial_inline_gate_flow.ok_or_else(|| {
                    Refusal::unsupported(
                        "output.inline_start_gate",
                        "rule structure's steady gate subtotal is outside the implemented regime",
                        "P2",
                    )
                })?;
            }
            (flow, self.gate_sample.as_slice())
        } else {
            let flow = e.asm.inline[index]
                .flow
                .ok_or_else(|| Refusal::invalid("inline flow was not assembled"))?;
            (flow, e.asm.inline[index].gates.as_slice())
        };
        let q = e.qold[i];
        let raw_total = flow.total.discharge;
        let ratio = if raw_total == 0.0 { 1.0 } else { q / raw_total };
        let [hw, tw] = e.inline_stages[index];
        // At the initial profile, structure components are unscaled. Gate-group series use
        // the same discharge ratio as later steps. Preserve the multiply after dividing.
        let [total, weir, gates] = if e.solves == 0 {
            [q, flow.weir, flow.gate]
        } else {
            [raw_total * ratio, flow.weir * ratio, flow.gate * ratio]
        };
        if !gate_sample.is_empty() {
            let closed = gate_sample.iter().all(|&[q, _]| q == 0.0);
            self.step_gates = Some((gates, closed));
        }
        for (block, on) in sample_at.into_iter().enumerate() {
            if on {
                self.structure[block].extend([total, hw, tw, weir]);
                if s.writes_total_gate() {
                    self.pending[block] = Some(self.structure[block].len());
                    self.structure[block].push(gates);
                }
                for (series, &[q_group, opening]) in self.gates.iter_mut().zip(gate_sample) {
                    series[block].extend([q_group * ratio, opening]);
                }
            }
        }
        Ok(())
    }

    pub(crate) fn series<'a>(&'a self, s: &'a InlineOverflow) -> InlineSeries<'a> {
        let block_slices =
            |b: &'a [Vec<f32>; 3]| [b[0].as_slice(), b[1].as_slice(), b[2].as_slice()];
        InlineSeries {
            schematic_node: s.schematic_node,
            label: &s.label,
            includes_total_gate: s.writes_total_gate(),
            blocks: block_slices(&self.structure),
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
        }
    }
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
