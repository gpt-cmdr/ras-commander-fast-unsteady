//! Face resistance for the channel and the two overbanks.

/// Hydraulic properties in channel, left-overbank, right-overbank order.
#[derive(Debug, Clone, Copy)]
pub struct FrictionZones {
    pub area_ft2: [f64; 3],
    pub conveyance: [f64; 3],
    /// Zone hydraulic radius used for the wet cutoff and velocity distribution.
    pub hydraulic_radius_ft: [f64; 3],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaceResistance {
    /// Conveyance-weighted terms used when distributing the updated velocity.
    pub distribution_scale: f64,
    /// Attenuation of the explicit velocity and implicit pressure terms.
    pub momentum_multiplier: f64,
}

impl FrictionZones {
    /// Recovers the wet interior discharge from the solved stage gradient.
    pub fn solved_discharge_cfs(
        self,
        dual_lengths_ft: [f64; 3],
        trial_velocity_ft_s: f64,
        departure_velocity_ft_s: f64,
        stages_ft: [f64; 2],
        gravity_ft_s2: f64,
        dt_s: f64,
    ) -> f64 {
        let multiplier = self
            .resistance(trial_velocity_ft_s, gravity_ft_s2, dt_s)
            .momentum_multiplier;
        self.discharge_with_multiplier(
            dual_lengths_ft,
            departure_velocity_ft_s,
            stages_ft,
            dt_s * gravity_ft_s2,
            multiplier,
        )
    }

    pub(crate) fn discharge_with_multiplier(
        self,
        dual_lengths_ft: [f64; 3],
        departure_velocity_ft_s: f64,
        stages_ft: [f64; 2],
        gravity_step_ft_s: f64,
        multiplier: f64,
    ) -> f64 {
        let [channel, left, right] = self.area_ft2;
        let total_area = (channel + left) + right;
        let gradient_volume = self.gradient_volume(dual_lengths_ft, stages_ft);
        let acceleration = gravity_step_ft_s * gradient_volume;
        multiplier * ((departure_velocity_ft_s * total_area) + acceleration)
    }

    pub(crate) fn gradient_volume(self, dual_lengths_ft: [f64; 3], [up, down]: [f64; 2]) -> f64 {
        self.area_ft2
            .into_iter()
            .zip(dual_lengths_ft)
            .map(|(area, length)| {
                let inverse = 1.0 / length;
                area * ((up * inverse) - (down * inverse))
            })
            .fold(0.0, |total, part| total + part)
    }

    /// Evaluates the frozen resistance for the velocity used by the current outer iteration.
    pub fn resistance(self, velocity_ft_s: f64, gravity_ft_s2: f64, dt_s: f64) -> FaceResistance {
        let [kc, kl, kr] = self.conveyance;
        let [ac, al, ar] = self.area_ft2;
        let k_total = (kc + kl) + kr;
        let [wc, wl, wr] = self.hydraulic_radius_ft;
        if (wc + wl) + wr < 1e-10 {
            return FaceResistance {
                distribution_scale: 0.0,
                momentum_multiplier: 0.0,
            };
        }

        let area_velocity_over_conveyance =
            (((ac + al) + ar) * velocity_ft_s.abs()) / k_total.max(1e-20);
        let mut distribution = [0.0; 3];
        let mut resistance = [0.0; 3];
        for (i, radius) in self.hydraulic_radius_ft.into_iter().enumerate() {
            if radius >= 1e-10 {
                let area = self.area_ft2[i];
                let conveyance = self.conveyance[i];
                let area_times_gravity = area * gravity_ft_s2;
                distribution[i] = (((radius * gravity_ft_s2).sqrt() * radius)
                    * area_velocity_over_conveyance)
                    * conveyance;
                let resistance_per_conveyance =
                    (area_times_gravity * area_velocity_over_conveyance) / conveyance;
                resistance[i] = resistance_per_conveyance * conveyance;
            }
        }
        let [dc, dl, dr] = distribution;
        let [fc, fl, fr] = resistance;
        FaceResistance {
            distribution_scale: ((dc + dl) + dr) / k_total,
            momentum_multiplier: k_total / ((((fc + fl) + fr) * dt_s) + k_total),
        }
    }
}

/// Contributions of one internal face to the continuity system, in downstream orientation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaceMomentum {
    /// Pressure coefficient multiplying upstream stage minus downstream stage.
    pub pressure_ft2: f64,
    /// Time-integrated flux before implicit pressure is applied.
    pub constant_ft3: f64,
}

impl FaceMomentum {
    /// Recovers the theta-weighted discharge using the solved cell stages.
    pub fn discharge_cfs(self, upstream_stage_ft: f64, downstream_stage_ft: f64, dt_s: f64) -> f64 {
        (self.constant_ft3 + self.pressure_ft2 * (upstream_stage_ft - downstream_stage_ft)) / dt_s
    }
}

impl FrictionZones {
    /// Builds the time-integrated pressure and flux terms from a frozen face state.
    ///
    /// The explicit velocity includes the previous-stage pressure gradient and the
    /// Lagrangian velocity contribution. The old velocity is the previous-step face velocity.
    pub fn momentum(
        self,
        dual_lengths_ft: [f64; 3],
        old_velocity_ft_s: f64,
        explicit_velocity_ft_s: f64,
        gravity_ft_s2: f64,
        dt_s: f64,
        theta: f64,
    ) -> FaceMomentum {
        let multiplier = self
            .resistance(old_velocity_ft_s, gravity_ft_s2, dt_s)
            .momentum_multiplier;
        self.momentum_with_multiplier(
            dual_lengths_ft,
            [old_velocity_ft_s, explicit_velocity_ft_s],
            gravity_ft_s2,
            dt_s,
            theta,
            multiplier,
        )
    }

    pub(crate) fn momentum_with_multiplier(
        self,
        dual_lengths_ft: [f64; 3],
        [old_velocity_ft_s, explicit_velocity_ft_s]: [f64; 2],
        gravity_ft_s2: f64,
        dt_s: f64,
        theta: f64,
        multiplier: f64,
    ) -> FaceMomentum {
        let [ac, al, ar] = self.area_ft2;
        let total = (ac + al) + ar;
        let new_weight = (dt_s * theta) * total * multiplier;
        let old_weight = (dt_s * (1.0 - theta)) * total;
        let mut pressure_ft2 = 0.0;
        if total > 1e-15 {
            let scale = (dt_s * gravity_ft_s2) * new_weight;
            for (area, length) in self.area_ft2.into_iter().zip(dual_lengths_ft) {
                if length > 0.0 {
                    let zone_pressure = (area * scale) / total;
                    pressure_ft2 += zone_pressure * (1.0 / length);
                }
            }
        }
        FaceMomentum {
            pressure_ft2,
            constant_ft3: old_weight * old_velocity_ft_s + new_weight * explicit_velocity_ft_s,
        }
    }
}
