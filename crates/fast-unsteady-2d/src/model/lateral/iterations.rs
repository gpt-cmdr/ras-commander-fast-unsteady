use crate::mesh::Cell;
use fast_unsteady_bundle::Bundle;

#[derive(Debug)]
pub(super) struct CouplingIterations {
    pub(super) maximum: u32,
    relative_flow_tolerance: f32,
    minimum_flow_tolerance: f32,
}

impl CouplingIterations {
    pub(super) fn read(bundle: &Bundle) -> Result<Self, String> {
        let parameters = &bundle.summary.plan_parameters;
        let maximum = parameters
            .get("1D-2D Maximum Iterations")
            .and_then(|value| value.as_i64())
            .and_then(|value| u32::try_from(value).ok())
            .ok_or("invalid 1D-2D maximum iterations")?;
        let tolerance = |name| {
            parameters
                .get(name)
                .and_then(|value| value.as_f64())
                .map(|value| value as f32)
                .filter(|value| value.is_finite() && *value > 0.0)
                .ok_or_else(|| format!("invalid {name}"))
        };
        // The plan flow tolerance is a percentage: native `redo_1d_2d_q_tol` holds it / 100
        // (9.9999997e-10 for a 1e-7 plan value on Linux 7.0.1).
        let (relative_flow_tolerance, minimum_flow_tolerance) = if maximum == 0 {
            (0.0, 0.0)
        } else {
            (
                tolerance("1D-2D Flow Tolerance")? / 100.0,
                tolerance("1D-2D Minimum Flow Tolerance")?,
            )
        };
        Ok(Self {
            maximum,
            relative_flow_tolerance,
            minimum_flow_tolerance,
        })
    }

    pub(super) fn flow_error(&self, prior: &[f32], checked: &[f32]) -> Option<f32> {
        let prior: f32 = prior.iter().copied().sum();
        let checked: f32 = checked.iter().copied().sum();
        let residual = checked - prior;
        let absolute = residual.abs();
        (prior != 0.0
            && checked != 0.0
            && absolute > self.minimum_flow_tolerance
            && absolute / prior.abs().max(checked.abs()) > self.relative_flow_tolerance)
            .then_some(residual)
    }

    /// Whether any receiving piece's flow error is above tolerance: the verdict the retry loop
    /// reaches for a sweep, which a step that spent its retries never gets to take.
    pub(super) fn any_flow_error(&self, prior: &[Vec<f32>], checked: &[Vec<f32>]) -> bool {
        prior
            .iter()
            .zip(checked)
            .any(|(prior, checked)| self.flow_error(prior, checked).is_some())
    }

    pub(super) fn weights(retries: u32, residual: f32, previous: f32) -> [f32; 3] {
        if retries == 0 {
            return [0.3, 0.7, 0.0];
        }
        if residual * previous < 0.0 {
            let new = (previous / (previous - residual)).clamp(0.0, 1.0);
            if retries.is_multiple_of(4) {
                return [new * 0.8, (1.0 - new) * 0.8, 0.2];
            }
            return [new, 1.0 - new, 0.0];
        }
        [0.5, 0.5, 0.0]
    }

    pub(super) fn relax(
        held: &mut [Option<f32>],
        updated: &[Option<f32>],
        initial: &[Option<f32>],
        receivers: &[(usize, usize)],
        cells: &[Cell],
        [new, old, anchor]: [f32; 3],
    ) {
        for (((held, updated), initial), &(_, cell)) in
            held.iter_mut().zip(updated).zip(initial).zip(receivers)
        {
            if held.is_some() || updated.is_some() || (anchor != 0.0 && initial.is_some()) {
                let invert = cells[cell].minimum_elevation;
                let stage = (old * held.unwrap_or(invert) + new * updated.unwrap_or(invert))
                    + anchor * initial.unwrap_or(invert);
                *held = (stage > invert).then_some(stage);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flow_tolerance_is_a_percentage() {
        // Muncie p03 tight, step 6403: native retries a one-ulp residual at 425 cfs.
        let tight = CouplingIterations {
            maximum: 3,
            relative_flow_tolerance: 1e-7 / 100.0,
            minimum_flow_tolerance: 1e-6,
        };
        // 9.9999997e-10 as float32.
        assert_eq!(tight.relative_flow_tolerance.to_bits(), 0x3089_705f);
        assert!(tight.flow_error(&[425.31955], &[425.31958]).is_some());
        assert!(tight.flow_error(&[0.0], &[2.1122494e-5]).is_none());
    }

    /// The cap observer: a sweep whose flow error is above tolerance on any piece is
    /// unconverged, one within tolerance on every piece is not.
    #[test]
    fn any_flow_error_flags_a_sweep_still_above_tolerance() {
        let iterations = CouplingIterations {
            maximum: 3,
            relative_flow_tolerance: 0.01,
            minimum_flow_tolerance: 1.0,
        };
        let settled = vec![vec![100.0, 50.0], vec![40.0]];
        let nudged = vec![vec![100.0, 50.4], vec![40.0]];
        assert!(!iterations.any_flow_error(&settled, &nudged));
        let moving = vec![vec![100.0, 50.0], vec![48.0]];
        assert!(iterations.any_flow_error(&settled, &moving));
        assert!(!iterations.any_flow_error(&[], &[]));
    }

    #[test]
    fn first_wet_retry_matches_muncie_stage() {
        // The first tailwater point at Muncie p03 step 4540 on Linux HEC-RAS 7.0.1.
        let mut held = [Some(932.96924)];
        let anchor = [Some(932.96826)];
        let checked = [Some(932.9811)];
        let cells = [Cell {
            center: [0.0; 2],
            minimum_elevation: 932.96826,
            surface_area: 1.0,
            faces: 0..0,
        }];
        let weights = CouplingIterations::weights(0, 0.004336469, 0.004378695);
        CouplingIterations::relax(&mut held, &checked, &anchor, &[(0, 0)], &cells, weights);
        assert_eq!(held, [Some(932.9728)]);
    }
}
