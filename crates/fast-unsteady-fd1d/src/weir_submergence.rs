//! Shared broad-crested weir submergence correction from the native chart.

/// Native W_C_SUB submergence of a weir segment: the stage ratio (TW - crest) / H, blended
/// toward the energy ratio (TE - crest) / H once that exceeds 0.95, 0.97 and 0.99, then
/// clamped to [0, 1] (Linux 7.0.1 w_c_sub_; the ogee path in `structure_radial` applies the
/// same blend).
pub(crate) fn blended_ratio(crest: f32, head: f32, tailwater: f32, tail_energy: f32) -> f32 {
    let energy_ratio = ((tail_energy - crest) / head).min(1.0);
    let mut ratio = ((tailwater - crest) / head).min(1.0);
    for threshold in [0.95, 0.97, 0.99] {
        if energy_ratio > threshold {
            ratio = crate::structure_path::interpolate(
                threshold,
                1.0,
                energy_ratio,
                ratio,
                energy_ratio,
            );
        }
    }
    ratio.clamp(0.0, 1.0)
}

pub fn broad_crest_factor(ratio: f32) -> f32 {
    const RATIOS: [f32; 10] = [0.76, 0.84, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 0.995, 1.0];
    const FACTORS: [f32; 10] = [1.0, 0.985, 0.96, 0.93, 0.88, 0.82, 0.72, 0.575, 0.35, 0.0];
    if ratio < RATIOS[0] {
        return 1.0;
    }
    if 1.0 - ratio <= 0.0001 {
        return 0.0;
    }
    let i = RATIOS.partition_point(|&r| r <= ratio);
    let f = (ratio - RATIOS[i - 1]) / (RATIOS[i] - RATIOS[i - 1]);
    f * (FACTORS[i] - FACTORS[i - 1]) + FACTORS[i - 1]
}

#[cfg(test)]
mod tests {
    use super::blended_ratio;

    #[test]
    fn stage_ratio_below_the_energy_threshold() {
        // Energy ratio 0.9 keeps the stage ratio (TW - crest) / H.
        assert_eq!(blended_ratio(0.0, 1.0, 0.8, 0.9), 0.8);
    }

    #[test]
    fn blends_toward_the_energy_ratio_and_clamps() {
        let r = blended_ratio(0.0, 1.0, 0.8, 0.96);
        assert!(r > 0.8 && r < 0.96);
        assert_eq!(blended_ratio(0.0, 1.0, -0.5, 0.2), 0.0);
        assert_eq!(blended_ratio(0.0, 1.0, 1.5, 1.5), 1.0);
    }
}
