//! The unit system of a plan, and the US Customary view of an SI plan.
//!
//! HEC-RAS 7.0 computes an SI project in US Customary units. Its interface writes the boundary
//! and geometry sidecars of an SI plan in feet (`DZ Tolerance = .0656` for an authored 0.02 m);
//! the solver converts the metric tables of the plan HDF to feet as it reads them and converts
//! each result back as it writes it. The plan's `Gravity` attribute therefore stays 32.17405
//! in an SI plan, and its tolerances are metres.
//!
//! A native SI result shows both factors. A cell that never gets wet reports its minimum
//! elevation as its water surface, and that value is the stored binary32 elevation `z` after
//!
//! ```text
//! feet   = binary32(binary64(z) x 3.28084)
//! metres = binary32(feet x binary32(0.3048))
//! ```
//!
//! bit for bit in all 87,097 cells of a real rain-on-grid plan (docs/si-units.md). About 45% of
//! those cells differ from the stored elevation by one unit in the last place, always upward:
//! the product of the two factors is 1 + 4.4e-8.
//!
//! The first line narrows to binary32 where native writes the result. While it computes, native
//! keeps every converted table value in binary64 (docs/si-units.md, "Precision of the converted
//! tables"). The view of this module narrows each converted value to the binary32 type of its
//! dataset as it is read, so the engine computes what HEC-RAS computes for the same plan written
//! in US Customary units, and each table value is within half a binary32 step of native's.
//!
//! [`Quantity`] names the two conversions. [`dataset`], [`compound_member`] and [`attribute`]
//! name the quantity of every float value the 2D engine reads from the plan HDF of an SI plan,
//! so that [`crate::hdf::H5`] presents such a plan in US Customary units. A float dataset this
//! module does not name is refused when it is read: nothing is converted by guess.

/// Feet per metre as HEC-RAS converts an SI plan's lengths (binary64 product).
pub const FEET_PER_METRE: f64 = 3.28084;
/// Metres per foot as HEC-RAS writes an SI plan's results (binary32 product).
pub const METRES_PER_FOOT: f32 = 0.3048;
/// Millimetres per inch.
pub const MILLIMETRES_PER_INCH: f64 = 25.4;
/// Square feet per acre.
pub const SQUARE_FEET_PER_ACRE: f64 = 43_560.0;

/// The `Units System` values of the plan HDF root.
pub const US_CUSTOMARY: &str = "US Customary";
pub const SI: &str = "SI Units";

/// The unit system a plan HDF declares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnitSystem {
    UsCustomary,
    Si,
}

impl UnitSystem {
    /// The system of a root `Units System` attribute; `None` for any other text.
    pub fn of(units_system: &str) -> Option<Self> {
        match units_system {
            US_CUSTOMARY => Some(Self::UsCustomary),
            SI => Some(Self::Si),
            _ => None,
        }
    }
}

/// What a number measures, as far as the two unit systems differ.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quantity {
    /// The same number in both systems: a count, ratio, slope, coefficient, time, Manning's n
    /// or the plan's `Gravity`.
    Same,
    /// Metres and feet; metres per second and feet per second.
    Length,
    /// Square metres and square feet.
    Area,
    /// Cubic metres and cubic feet; cubic metres per second and cubic feet per second.
    Volume,
    /// Millimetres and inches of rain or loss; millimetres per hour and inches per hour.
    Depth,
    /// Thousands of cubic metres and acre-feet (volume accounting).
    AccountedVolume,
}

impl Quantity {
    /// An SI plan value in US Customary units, in binary64.
    pub fn to_us(self, si: f64) -> f64 {
        match self {
            Self::Same => si,
            Self::Length => si * FEET_PER_METRE,
            Self::Area => si * (FEET_PER_METRE * FEET_PER_METRE),
            Self::Volume => si * (FEET_PER_METRE * FEET_PER_METRE * FEET_PER_METRE),
            Self::Depth => si / MILLIMETRES_PER_INCH,
            Self::AccountedVolume => {
                si * 1000.0 * (FEET_PER_METRE * FEET_PER_METRE * FEET_PER_METRE)
                    / SQUARE_FEET_PER_ACRE
            }
        }
    }

    /// A stored binary32 SI plan value in US Customary units: the binary64 conversion, narrowed.
    pub fn to_us_f32(self, si: f32) -> f32 {
        match self {
            Self::Same => si,
            _ => self.to_us(f64::from(si)) as f32,
        }
    }

    /// The binary32 factor of a result written in SI units.
    pub fn si_factor_f32(self) -> f32 {
        let metres = f64::from(METRES_PER_FOOT);
        match self {
            Self::Same => 1.0,
            Self::Length => METRES_PER_FOOT,
            Self::Area => (metres * metres) as f32,
            Self::Volume => (metres * metres * metres) as f32,
            Self::Depth => MILLIMETRES_PER_INCH as f32,
            Self::AccountedVolume => {
                (SQUARE_FEET_PER_ACRE * (0.3048_f64 * 0.3048 * 0.3048) / 1000.0) as f32
            }
        }
    }

    /// A binary32 US Customary result in SI units: a binary32 product, as HEC-RAS writes it.
    pub fn to_si_f32(self, us: f32) -> f32 {
        match self {
            Self::Same => us,
            _ => us * self.si_factor_f32(),
        }
    }

    /// A binary64 US Customary result in SI units.
    pub fn to_si(self, us: f64) -> f64 {
        match self {
            Self::Same => us,
            Self::Length => us * 0.3048,
            Self::Area => us * (0.3048 * 0.3048),
            Self::Volume => us * (0.3048 * 0.3048 * 0.3048),
            Self::Depth => us * MILLIMETRES_PER_INCH,
            Self::AccountedVolume => {
                us * SQUARE_FEET_PER_ACRE * (0.3048 * 0.3048 * 0.3048) / 1000.0
            }
        }
    }
}

const AREAS: &str = "Geometry/2D Flow Areas/";
const BOUNDARIES: &str = "Event Conditions/Unsteady/Boundary Conditions/";
const PRECIPITATION: &str = "Event Conditions/Meteorology/Precipitation";

/// The quantity of each column of the float dataset at `path` of an SI plan HDF (one entry for a
/// dataset of one quantity), or `None` for a dataset the SI reader does not know.
pub fn dataset(path: &str) -> Option<&'static [Quantity]> {
    use Quantity::{Area, Depth, Length, Same, Volume};
    let (parent, leaf) = path.rsplit_once('/').unwrap_or(("", path));
    if let Some(rest) = parent.strip_prefix(AREAS) {
        return match rest.split_once('/') {
            None => match leaf {
                "Cells Center Coordinate"
                | "FacePoints Coordinate"
                | "Perimeter"
                | "Faces Perimeter Values" => Some(&[Length]),
                "Cells Minimum Elevation" | "Faces Minimum Elevation" | "FacePoints Elevation" => {
                    Some(&[Length])
                }
                "Cells Surface Area" => Some(&[Area]),
                "Cells Center Manning's n" => Some(&[Same]),
                "Cells Volume Elevation Values" => Some(&[Length, Volume]),
                // Elevation, flow area, wetted perimeter, Manning's n.
                "Faces Area Elevation Values" => Some(&[Length, Area, Length, Same]),
                // Unit normal (x, y) and face length.
                "Faces NormalUnitVector and Length" => Some(&[Same, Same, Length]),
                // Station and elevation.
                "Faces Profile Values" => Some(&[Length]),
                _ => None,
            },
            Some((_, "Infiltration")) => match leaf {
                "Curve Number" | "Abstraction Ratio" => Some(&[Same]),
                "Minimum Infiltration Rate" => Some(&[Depth]),
                _ => None,
            },
            Some((_, "Percent Impervious")) => match leaf {
                "Percent Impervious" => Some(&[Same]),
                _ => None,
            },
            Some(_) => None,
        };
    }
    if let Some(rest) = path.strip_prefix(BOUNDARIES) {
        return match rest.split_once('/')?.0 {
            // Time (days) and flow.
            "Flow Hydrographs" => Some(&[Same, Volume]),
            // Time (days) and stage.
            "Stage Hydrographs" => Some(&[Same, Length]),
            // The friction slope.
            "Normal Depths" => Some(&[Same]),
            _ => None,
        };
    }
    if let Some(rest) = path.strip_prefix(PRECIPITATION) {
        return match rest {
            // Period depths, millimetres in an SI plan.
            "/Values" => Some(&[Depth]),
            _ if parent
                .starts_with("Event Conditions/Meteorology/Precipitation/2D Flow Areas/")
                && matches!(leaf, "Cell Weights" | "Face Weights") =>
            {
                Some(&[Same])
            }
            _ => None,
        };
    }
    None
}

/// The quantity of the float member `member` of the compound dataset at `path` of an SI plan HDF,
/// or `None` for a member the SI reader does not know.
pub fn compound_member(path: &str, member: &str) -> Option<Quantity> {
    use Quantity::{Length, Same};
    match (path, member) {
        ("Geometry/Boundary Condition Lines/Attributes", "Length") => Some(Length),
        (
            "Geometry/Boundary Condition Lines/External Faces"
            | "Geometry/Boundary Condition Lines/Internal Cells"
            | "Geometry/Reference Lines/Internal Faces",
            "Station Start" | "Station End",
        ) => Some(Length),
        ("Geometry/Reference Lines/Attributes", "Length") => Some(Length),
        // The curve-number reset time, hours.
        (_, "Value") if path.starts_with(AREAS) && path.ends_with("/Infiltration/Properties") => {
            Some(Same)
        }
        _ => None,
    }
}

/// The quantity of the float attribute `name` of the object at `path` of an SI plan HDF. An
/// attribute this function does not name is the same number in both systems, as far as the 2D
/// engine reads it.
pub fn attribute(path: &str, name: &str) -> Quantity {
    match (path, name) {
        (
            "Plan Data/Plan Parameters",
            "2D Water Surface Tolerance"
            | "2D Volume Tolerance"
            | "2D WS Max Tolerance"
            | "2D WS RMS Tolerance"
            | "2D WS Stalling Tolerance"
            | "1D Water Surface Elevation Tolerance"
            | "1D Storage Area Elevation Tolerance"
            | "1D Maximum Water Surface Error To Abort"
            | "1D-2D Water Surface Tolerance",
        ) => Quantity::Length,
        ("Plan Data/Plan Parameters", "1D-2D Minimum Flow Tolerance") => Quantity::Volume,
        _ => Quantity::Same,
    }
}

/// The text of the string attribute `name` of the object at `path`, as the US Customary view of
/// an SI plan gives it: the gridded precipitation record, converted from millimetres, reads as
/// inches. Any other text is unchanged.
pub fn attribute_text<'a>(path: &str, name: &str, text: &'a str) -> &'a str {
    if path == PRECIPITATION && name == "Units" && text == "mm" {
        "in"
    } else {
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_length_takes_native_factors_in_native_precision() {
        // Two stored minimum elevations of an SI plan with the water surface HEC-RAS 7.0
        // reports for them while dry (the lowest cell that moved a last place, the highest that
        // did not), and a round number.
        for (stored, feet, last_places_up) in [
            (278.398_53_f32, 913.381_04_f32, 1),
            (352.276_55, 1_155.763, 0),
            (300.0, 984.252, 1),
        ] {
            assert_eq!(Quantity::Length.to_us_f32(stored).to_bits(), feet.to_bits());
            let metres = Quantity::Length.to_si_f32(feet);
            assert_eq!(
                metres.to_bits(),
                stored.to_bits() + last_places_up,
                "{stored}"
            );
        }
    }

    #[test]
    fn the_same_quantity_keeps_every_bit() {
        for value in [
            0.0_f32,
            -0.0,
            0.035,
            f32::NAN,
            f32::INFINITY,
            3.402_823_5e38,
        ] {
            assert_eq!(Quantity::Same.to_us_f32(value).to_bits(), value.to_bits());
            assert_eq!(Quantity::Same.to_si_f32(value).to_bits(), value.to_bits());
        }
        assert_eq!(Quantity::Same.to_us(0.1), 0.1);
        assert_eq!(Quantity::Same.to_si(0.1), 0.1);
    }

    #[test]
    fn derived_factors_follow_the_length_factor() {
        let k = FEET_PER_METRE;
        assert_eq!(Quantity::Area.to_us(2.0), 2.0 * (k * k));
        assert_eq!(Quantity::Volume.to_us(2.0), 2.0 * (k * k * k));
        assert_eq!(Quantity::Depth.to_us(25.4), 1.0);
        assert_eq!(Quantity::Depth.to_si_f32(1.0), 25.4);
        // One acre-foot is 1233.48 cubic metres.
        let thousand_m3 = Quantity::AccountedVolume.to_si_f32(1.0);
        assert!((thousand_m3 - 1.233_481_8).abs() < 1e-6);
        let acre_feet = Quantity::AccountedVolume.to_us(1.0);
        assert!((acre_feet - 0.810_713).abs() < 1e-5);
    }

    #[test]
    fn the_tables_name_what_the_2d_reader_reads() {
        use Quantity::{Area, Depth, Length, Same, Volume};
        let area = "Geometry/2D Flow Areas/Perimeter 1";
        assert_eq!(
            dataset(&format!("{area}/Faces Area Elevation Values")),
            Some(&[Length, Area, Length, Same][..])
        );
        assert_eq!(
            dataset(&format!("{area}/Cells Volume Elevation Values")),
            Some(&[Length, Volume][..])
        );
        assert_eq!(
            dataset(&format!("{area}/Infiltration/Minimum Infiltration Rate")),
            Some(&[Depth][..])
        );
        assert_eq!(
            dataset(&format!("{area}/Infiltration/Curve Number")),
            Some(&[Same][..])
        );
        assert_eq!(
            dataset("Event Conditions/Meteorology/Precipitation/Values"),
            Some(&[Depth][..])
        );
        let line = "Event Conditions/Unsteady/Boundary Conditions";
        assert_eq!(
            dataset(&format!("{line}/Flow Hydrographs/2D: A BCLine: Up")),
            Some(&[Same, Volume][..])
        );
        assert_eq!(
            dataset(&format!("{line}/Stage Hydrographs/2D: A BCLine: Down")),
            Some(&[Same, Length][..])
        );
        // Not named: refused when read from an SI plan.
        assert_eq!(
            dataset(&format!("{line}/Rating Curves/2D: A BCLine: Down")),
            None
        );
        assert_eq!(
            dataset("Event Conditions/Meteorology/Wind/Speed/Values"),
            None
        );
        assert_eq!(
            dataset("Geometry/Cross Sections/Station Elevation Values"),
            None
        );
        assert_eq!(
            dataset(&format!("{area}/Infiltration/Wetting Front Suction")),
            None
        );
    }

    #[test]
    fn plan_tolerances_are_lengths_and_gravity_is_not() {
        let plan = "Plan Data/Plan Parameters";
        assert_eq!(
            attribute(plan, "2D Water Surface Tolerance"),
            Quantity::Length
        );
        assert_eq!(attribute(plan, "2D Volume Tolerance"), Quantity::Length);
        assert_eq!(attribute(plan, "Gravity"), Quantity::Same);
        assert_eq!(attribute(plan, "2D Theta"), Quantity::Same);
        assert_eq!(attribute_text(PRECIPITATION, "Units", "mm"), "in");
        assert_eq!(attribute_text(PRECIPITATION, "Units", "cm"), "cm");
        assert_eq!(attribute_text("Plan Data", "Units", "mm"), "mm");
    }
}
