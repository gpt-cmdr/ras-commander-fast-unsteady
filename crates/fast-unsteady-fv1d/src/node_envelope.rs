//! Cross-section values that feed the finite-volume summary envelopes.
//!
//! Native keeps single-precision node stages and discharges between steps. At
//! the end of each step it forms the change from the accepted face values to the
//! current node values, then applies that change to the double-precision node
//! stage and the single-precision node discharge before the envelopes are
//! updated. The accepted face stages are copied back over the node stages only
//! afterwards. For ordinary nodes the current values are the previous step's,
//! so the envelope sees the accepted values. Crossing passes overwrite their
//! nodes with trial values, so their envelope input is shifted by the
//! difference.

use crate::crossing::Crossing;

pub(crate) struct NodeEnvelope {
    stage_ft: Vec<f32>,
    discharge_cfs: Vec<f32>,
}

impl NodeEnvelope {
    pub(crate) fn new(stage_ft: &[f32], discharge_cfs: &[f32]) -> Self {
        Self {
            stage_ft: stage_ft.to_vec(),
            discharge_cfs: discharge_cfs.to_vec(),
        }
    }

    /// Returns the stages and discharges that the envelope update sees for this
    /// step, given the accepted face values and the last pass's crossing node
    /// values.
    pub(crate) fn advance(
        &mut self,
        crossings: &[Crossing],
        pass_values: &[Option<[f32; 3]>],
        stage_ft: &[f32],
        discharge_cfs: &[f32],
    ) -> (Vec<f32>, Vec<f32>) {
        let mut current_stage = self.stage_ft.clone();
        let mut current_discharge = self.discharge_cfs.clone();
        for (crossing, values) in crossings.iter().zip(pass_values) {
            if let Some([head, tail, flow]) = *values {
                let [up, down] = crossing.faces;
                current_stage[up] = head;
                current_stage[down] = tail;
                current_discharge[up] = flow;
            }
        }
        let envelope_stage = stage_ft
            .iter()
            .zip(&self.stage_ft)
            .zip(&current_stage)
            .map(|((&accepted, &stored), &current)| {
                (f64::from(stored) + f64::from(accepted - current)) as f32
            })
            .collect();
        let envelope_discharge: Vec<f32> = discharge_cfs
            .iter()
            .zip(&current_discharge)
            .map(|(&accepted, &current)| current + (accepted - current))
            .collect();
        self.stage_ft.copy_from_slice(stage_ft);
        self.discharge_cfs.copy_from_slice(&envelope_discharge);
        (envelope_stage, envelope_discharge)
    }
}
