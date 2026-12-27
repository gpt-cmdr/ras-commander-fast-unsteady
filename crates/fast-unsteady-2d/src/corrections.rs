//! Opt-in corrections of native HEC-RAS defects (docs/native-defects.md).
//!
//! By default the engine reproduces HEC-RAS, defects included, so results can be checked
//! against native output. Each known defect that HEC has not fixed has one correction, off by
//! default; a run records the corrections it applied.

/// The CLI flag that selects the corrected face Courant record (native defect ND-1).
pub const CORRECT_FACE_COURANT_RECORD: &str = "--correct-face-courant-record";

/// The CLI flag that books 2D flow-hydrograph withdrawals as outflow (native defect ND-2).
pub const CORRECT_BC_WITHDRAWAL_VOLUME: &str = "--correct-bc-withdrawal-volume";

/// The CLI flag that solves the SWE-ELM equations of an SI plan with the plan's gravity as the
/// interface wrote it, 32.174 ft/s^2 (native defect ND-3).
pub const CORRECT_SI_SWE_GRAVITY: &str = "--correct-si-swe-gravity";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Corrections {
    /// ND-1: keep the largest face Courant number in the summary record. Native replaces the
    /// record when the Courant number exceeds the record's stored time in days.
    pub face_courant_record: bool,
    /// ND-2: book the volume a 2D flow-hydrograph line withdraws (negative flow) as area
    /// outflow. Native books it nowhere, so the reported volume error absorbs it.
    pub bc_withdrawal_volume: bool,
    /// ND-3: solve the SWE-ELM equations of an SI plan with the plan's gravity, 32.174 ft/s^2.
    /// Native converts that value from metres to feet a second time and solves with
    /// 105.558 ft/s^2 (32.174 m/s^2).
    pub si_swe_gravity: bool,
}

impl Corrections {
    /// The applied corrections by defect id, for reports and the result file.
    pub fn applied(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.face_courant_record {
            out.push("ND-1 face Courant record keeps the maximum");
        }
        if self.bc_withdrawal_volume {
            out.push("ND-2 flow-hydrograph withdrawals booked as outflow");
        }
        if self.si_swe_gravity {
            out.push("ND-3 SWE-ELM of an SI plan solved with the plan's gravity");
        }
        out
    }
}

/// Update one face of the summary face Courant record (value and time in days) with a step's
/// binary32 Courant number. Native (ND-1) compares the Courant number with the stored time;
/// the correction compares it with the stored value.
#[inline]
pub fn update_face_courant(
    value: &mut f32,
    day: &mut f32,
    courant: f32,
    step_day: f32,
    corrections: Corrections,
) {
    let reference = if corrections.face_courant_record {
        *value
    } else {
        *day
    };
    if courant > reference {
        *value = courant;
        *day = step_day;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_record_compares_with_the_stored_day() {
        // Chippewa face 451: a larger Courant number at 0.14 d does not survive a smaller one
        // at the end of the run, because the comparison uses the stored time.
        let (mut value, mut day) = (0.0_f32, 0.0_f32);
        update_face_courant(&mut value, &mut day, 0.854, 0.14, Corrections::default());
        update_face_courant(&mut value, &mut day, 0.842, 0.1667, Corrections::default());
        assert_eq!((value, day), (0.842, 0.1667));
        // A Courant number below the stored day never updates the record.
        update_face_courant(&mut value, &mut day, 0.1, 0.17, Corrections::default());
        assert_eq!((value, day), (0.842, 0.1667));
    }

    #[test]
    fn corrected_record_keeps_the_maximum() {
        let fix = Corrections {
            face_courant_record: true,
            ..Corrections::default()
        };
        let (mut value, mut day) = (0.0_f32, 0.0_f32);
        update_face_courant(&mut value, &mut day, 0.854, 0.14, fix);
        update_face_courant(&mut value, &mut day, 0.842, 0.1667, fix);
        assert_eq!((value, day), (0.854, 0.14));
        assert_eq!(fix.applied().len(), 1);
        assert!(Corrections::default().applied().is_empty());
    }

    #[test]
    fn withdrawal_volume_correction_is_listed() {
        let fix = Corrections {
            bc_withdrawal_volume: true,
            ..Corrections::default()
        };
        assert_eq!(
            fix.applied(),
            ["ND-2 flow-hydrograph withdrawals booked as outflow"]
        );
    }

    #[test]
    fn si_swe_gravity_correction_is_listed() {
        let fix = Corrections {
            si_swe_gravity: true,
            ..Corrections::default()
        };
        assert_eq!(
            fix.applied(),
            ["ND-3 SWE-ELM of an SI plan solved with the plan's gravity"]
        );
    }
}
