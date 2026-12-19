//! User-entered breach on a level-pool connection to 2D perimeter faces.

use crate::native_pow::pow32;
use fast_unsteady_bundle::Bundle;

pub(crate) const PLAN_GROUP: &str = "Plan Data/Breach Data";
pub const CAPABILITY_KEY: &str = "plan.breach";

pub(crate) fn sidecar_has_breach(sidecar: &str) -> bool {
    let mut lines = sidecar.lines();
    lines.any(|line| line.trim() == "Breach Data") && lines.next().map(str::trim) != Some("0")
}

pub(crate) fn present(bundle: &Bundle) -> Result<bool, String> {
    if bundle.h5.exists(PLAN_GROUP)? {
        return Ok(fast_unsteady_bundle::breach::requires_routing(bundle));
    }
    let sidecar =
        std::fs::read(&bundle.summary.boundary_sidecar.path).map_err(|error| error.to_string())?;
    Ok(sidecar_has_breach(&String::from_utf8_lossy(&sidecar)))
}

/// Check that optional HDF breach metadata names only the bound connection or
/// unresolved river records in a 2D-only plan.
pub(crate) fn check_binding(bundle: &Bundle, name: &str) -> Result<(), String> {
    if !bundle.h5.exists(PLAN_GROUP)? {
        return Ok(());
    }
    let path = format!("{PLAN_GROUP}/Names");
    let dataset = bundle.h5.dataset(&path)?.ok_or("missing breach names")?;
    let datatype = dataset.raw_datatype().map_err(|error| error.to_string())?;
    let [count] = dataset.shape() else {
        return Err("expected one-dimensional breach names".into());
    };
    if datatype.len() < 8 || datatype[0] & 0x0f != 3 || *count == 0 {
        return Err("expected fixed-length breach names".into());
    }
    let width = u32::from_le_bytes(datatype[4..8].try_into().unwrap()) as usize;
    let raw = dataset
        .read_raw_bytes()
        .map_err(|error| error.to_string())?;
    if width == 0 || (*count as usize).checked_mul(width) != Some(raw.len()) {
        return Err("invalid breach names dataset size".into());
    }
    let exact_name = format!("Connection|{name}");
    let mut bindings = 0;
    for bytes in raw.chunks_exact(width) {
        let row = std::str::from_utf8(bytes)
            .map_err(|error| error.to_string())?
            .trim_matches(['\0', ' ']);
        if row == exact_name {
            bindings += 1;
        } else if bundle.summary.cross_sections != 0 || !row.starts_with("UnknownType|") {
            return Err(format!("unsupported active breach identity {row:?}"));
        }
    }
    if bindings != 1 {
        return Err("breach HDF identity does not bind uniquely to the pool connection".into());
    }
    Ok(())
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    pub node: usize,
    pub station: f32,
    pub final_width: f32,
    pub final_invert: f32,
    pub side_slope: f32,
    pipe_coefficient: f32,
    weir_coefficient: f32,
    trigger: f32,
    formation_seconds: f64,
    pipe_center: f32,
    /// Twice the plan's gravity, in float32 (`plan_gravity`).
    two_g: f32,
    /// The plan's 1D-2D weir submergence decay exponent, applied to the opening's
    /// submergence factor.
    submergence_exponent: f32,
}

impl Input {
    /// The breach with the plan's 1D-2D weir submergence decay exponent.
    pub(crate) fn with_submergence_exponent(self, submergence_exponent: f32) -> Self {
        Self {
            submergence_exponent,
            ..self
        }
    }
}

/// Parse the executable sidecar record, whose node is the hydraulic structure identity.
/// The HDF group alone lists authored names, widths and slopes, including unresolved names.
pub(crate) fn read(sidecar: &str, two_g: f32) -> Result<Option<Input>, String> {
    let mut lines = sidecar.lines();
    if !lines.any(|line| line.trim() == "Breach Data") {
        return Ok(None);
    }
    let count = lines
        .next()
        .and_then(|line| line.trim().parse::<usize>().ok())
        .ok_or("invalid count in Breach Data")?;
    if count == 0 {
        return Ok(None);
    }
    if count != 1 {
        return Err("expected one executable breach record".into());
    }
    let mut row = || lines.next().ok_or("truncated Breach Data record");
    let identity = fields::<14>(row()?)?;
    let geometry = fields::<8>(row()?)?;
    let timing = fields::<11>(row()?)?;
    let points = fields::<1>(row()?)?;
    let progression = fields::<4>(row()?)?;
    // These fields select user-entered geometry, piping, water-surface trigger,
    // default growth ratio, and the linear two-point table.
    if identity[3..8] != ["T", "F", "", "", ""]
        || identity[9..] != ["0", "T", "T", "", "0"]
        || !geometry[2].is_empty()
        || geometry[5..] != ["T", "T", "1"]
        || timing[4..] != ["T", "F", "F", "", "", "F", "F"]
        || number(timing[1])? != 0.0
        || points[0] != "2"
        || progression.map(|value| number(value).ok())
            != [Some(0.0), Some(0.0), Some(1.0), Some(1.0)]
        || lines.next().map(str::trim) != Some("Hydrograph Data")
    {
        return Err("unsupported breach controls or progression".into());
    }

    let side_slope = number(geometry[3])?;
    let input = Input {
        node: identity[0]
            .parse()
            .map_err(|_| "invalid breach node pointer")?,
        station: number(identity[1])?,
        pipe_coefficient: number(identity[2])?,
        weir_coefficient: number(identity[8])?,
        final_width: number(geometry[0])?,
        final_invert: number(geometry[1])?,
        side_slope,
        trigger: number(timing[0])?,
        formation_seconds: 3600.0 * f64::from(number(timing[2])?),
        pipe_center: number(timing[3])?,
        two_g,
        submergence_exponent: 1.0,
    };
    if input.node == 0
        || input.station < 0.0
        || input.final_width <= 0.0
        || input.side_slope < 0.0
        || side_slope != number(geometry[4])?
        || !(0.0..=1.0).contains(&input.pipe_coefficient)
        || input.pipe_coefficient == 0.0
        || input.weir_coefficient <= 0.0
        || input.formation_seconds <= 0.0
        || input.pipe_center <= input.final_invert
        || input.trigger <= input.pipe_center
    {
        return Err("unsupported breach geometry or timing".into());
    }
    Ok(Some(input))
}

fn fields<const N: usize>(row: &str) -> Result<[&str; N], String> {
    if !row.is_ascii() || row.len() != N * 8 {
        return Err("invalid fixed-width Breach Data record".into());
    }
    Ok(std::array::from_fn(|i| row[i * 8..(i + 1) * 8].trim()))
}

fn number(field: &str) -> Result<f32, String> {
    field
        .parse::<f32>()
        .ok()
        .filter(|value| value.is_finite())
        .ok_or_else(|| format!("invalid Breach Data number {field:?}"))
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Opening {
    pub width: f32,
    pub bottom: f32,
    pub side_slope: f32,
    pub top: Option<f32>,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Progress {
    pub started_at: Option<f64>,
    step_start: Option<f64>,
    opening: Option<Opening>,
    lower_offset: f32,
    open_growth: Option<OpenGrowth>,
}

#[derive(Debug, Clone, Copy)]
struct OpenGrowth {
    invert_rate: f32,
    slope_rate: f32,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct OpenTransfer {
    pub discharge: f32,
    pub area: f32,
    pub derivative: f32,
    pub maximum_head: f32,
    pub weighted_submergence: f32,
}

impl OpenTransfer {
    pub(crate) fn add(&mut self, other: Self) {
        self.discharge += other.discharge;
        self.area += other.area;
        self.derivative += other.derivative;
        self.maximum_head = self.maximum_head.max(other.maximum_head);
        self.weighted_submergence += other.weighted_submergence;
    }
}

impl Input {
    pub(crate) fn weir_coefficient(self) -> f32 {
        self.weir_coefficient
    }

    /// Advance a copy of accepted state. A rejected time step cannot trigger a breach.
    pub(crate) fn trial(
        self,
        previous: Progress,
        elapsed: f64,
        step_start: f64,
        headwater: f32,
    ) -> (Progress, Option<Opening>) {
        let mut state = previous;
        if state.started_at.is_none() && elapsed > 0.0 && headwater >= self.trigger {
            // The water level just used for assembly belongs to the start of
            // the current fixed computation step.
            state.started_at = Some(step_start);
        }
        let Some(start) = state.started_at else {
            return (state, None);
        };
        // Reassembly at the same computation time uses the same breach geometry.
        if state.step_start == Some(step_start) {
            return (state, state.opening);
        }
        let hours = self.formation_seconds as f32 / 3600.0;
        let initial_hour = (start / 3600.0) as f32;
        let current_hour = (step_start / 3600.0) as f32;
        let step_hours = (elapsed - step_start) as f32 / 3600.0;
        let end_hour = initial_hour + hours;
        let opening = if current_hour >= end_hour {
            Opening {
                width: self.final_width,
                bottom: self.final_invert,
                side_slope: self.side_slope,
                top: None,
            }
        } else {
            let start_fraction = (current_hour - initial_hour) / hours;
            let end_fraction = start_fraction + step_hours / hours;
            // Keep the upper-knot interpolation and incremental growth in
            // single precision, including the rounding at the first step.
            let progress = |fraction| 1.0_f32 - (1.0_f32 - fraction);
            let erosion_hours = (progress(end_fraction) - progress(start_fraction)) * hours;
            let width_inc = (self.final_width / hours) * erosion_hours;
            let width = (state.opening.map_or(0.0, |opening| opening.width) + width_inc)
                .min(self.final_width);
            if let Some(growth) = state.open_growth {
                state.lower_offset += growth.invert_rate * erosion_hours;
                let previous_slope = state.opening.unwrap().side_slope;
                Opening {
                    width,
                    bottom: (self.pipe_center - state.lower_offset).max(self.final_invert),
                    side_slope: (previous_slope + growth.slope_rate * erosion_hours)
                        .min(self.side_slope),
                    top: None,
                }
            } else {
                state.lower_offset += 0.5 * width_inc;
                let bottom = (self.pipe_center - state.lower_offset).max(self.final_invert);
                let top = self.pipe_center + state.lower_offset;
                let top = if top >= headwater {
                    let remaining = hours * (1.0 - progress(start_fraction));
                    state.open_growth = Some(OpenGrowth {
                        invert_rate: (bottom - self.final_invert) / remaining,
                        slope_rate: self.side_slope / remaining,
                    });
                    None
                } else {
                    Some(top)
                };
                Opening {
                    width,
                    bottom,
                    side_slope: 0.0,
                    top,
                }
            }
        };
        state.opening = Some(opening);
        state.step_start = Some(step_start);
        (state, state.opening)
    }

    /// Positive discharge moves water from the pool into the receiving face.
    pub(crate) fn pipe_discharge(
        self,
        opening: Opening,
        top: f32,
        hw: f32,
        tw: f32,
        design_head: f32,
    ) -> (f32, f32, f32) {
        let depth = (hw - opening.bottom).max(0.0);
        if depth == 0.0 || hw <= tw {
            return (0.0, 0.0, 0.0);
        }
        let height = top - opening.bottom;
        let area = opening.width * height;
        let orifice_head = (hw - (0.5 * (opening.bottom + top)).max(tw)).max(0.0);
        let orifice = self.pipe_coefficient * area * pow32(self.two_g * orifice_head, 0.5);
        let blend = ((depth / height - 1.0) / 0.25).clamp(0.0, 1.0);
        let orifice_slope = 0.5 * orifice / orifice_head.max(0.001);
        if blend == 1.0 {
            return (orifice, area, orifice_slope);
        }
        let tail_depth = (tw - opening.bottom).max(0.0);
        let coefficient = self.weir_coefficient;
        let power = pow32(depth, 1.5);
        let ogee = crate::mesh_connection::ogee_ratio(depth / design_head);
        let correction = if tail_depth == 0.0 {
            ogee
        } else {
            ogee * crate::mesh_connection::decayed(
                crate::mesh_connection::ogee_submergence((hw - tw) / depth),
                self.submergence_exponent,
            )
        };
        // The coefficient is corrected first, then scaled by width and head: with this order
        // all 38 piping rows of BaldEagle p19 match the HEC-RAS 7.0.2 Breach Flow bit for bit.
        let pipe_weir = ((coefficient * correction) * opening.width) * power;
        (
            pipe_weir + blend * (orifice - pipe_weir),
            area,
            orifice_slope * blend + 1.5 * pipe_weir / depth * (1.0 - blend),
        )
    }

    /// Integrate the clipped open-breach crest over one half-face. The tailwater
    /// line is defined by the receiving cell center and its adjacent face point.
    ///
    /// The trapezoid is cut into the structure crest at elevation `top`: each side slope runs
    /// from the crest down to the breach bottom, and its dry part above the water surface is
    /// clipped away. `running` keeps native's running float32 totals of discharge and flow
    /// area over every piece of the connection, in station order.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_piece(
        self,
        opening: Opening,
        stage: f32,
        top: f32,
        design_head: f32,
        face: [f32; 2],
        tail: [f32; 2],
        running: &mut [f32; 2],
    ) -> OpenTransfer {
        let half = 0.5 * opening.width;
        // The cut reaches the crest; when the water is above it the side ends at the water.
        let rim = top.min(stage).max(opening.bottom);
        let wing = opening.side_slope * (rim - opening.bottom);
        let points = [
            (self.station - (half + wing), rim),
            (self.station - half, opening.bottom),
            (self.station + half, opening.bottom),
            (self.station + (half + wing), rim),
        ];
        let mut transfer = OpenTransfer::default();
        let coefficient = self.weir_coefficient;
        let tail_grade = (tail[1] - tail[0]) / (face[1] - face[0]);
        let tail_intercept = tail[0] - face[0] * tail_grade;
        for pair in points.windows(2) {
            let [(lo, low), (hi, high)] = [pair[0], pair[1]];
            let mut left = lo.max(face[0]);
            let mut right = hi.min(face[1]);
            if right - left <= 0.0 {
                continue;
            }
            let crest_grade = (high - low) / (hi - lo);
            let mut left_crest = low + (left - lo) * crest_grade;
            let mut right_crest = low + (right - lo) * crest_grade;
            // Clip a side slope where it rises out of the water.
            if crest_grade != 0.0 && (left_crest > stage || right_crest > stage) {
                let wet_edge = lo + (stage - low) / crest_grade;
                if left_crest > stage {
                    left = left.max(wet_edge);
                    left_crest = stage;
                } else {
                    right = right.min(wet_edge);
                    right_crest = stage;
                }
            }
            let length = right - left;
            if length <= 0.0 {
                continue;
            }
            let left_depth = (stage - left_crest).max(0.0);
            let right_depth = (stage - right_crest).max(0.0);
            let mean_crest = 0.5 * (left_crest + right_crest);
            let mean_depth = stage - mean_crest;
            if mean_depth <= 0.0 {
                continue;
            }
            let (free, slope) = if crest_grade == 0.0 {
                let free = (pow32(left_depth, 1.5) * length) * coefficient;
                (free, 1.5 * free / mean_depth.max(0.001))
            } else {
                let free = 0.4 * coefficient * (pow32(left_depth, 2.5) - pow32(right_depth, 2.5))
                    / crest_grade;
                let slope =
                    coefficient * (pow32(left_depth, 1.5) - pow32(right_depth, 1.5)) / crest_grade;
                (free, slope)
            };
            let tail_stage = |station| station * tail_grade + tail_intercept;
            let left_tail = tail_stage(left);
            let right_tail = tail_stage(right);
            let mean_tail = 0.5 * (left_tail + right_tail);
            let ratio = (stage - mean_tail) / mean_depth;
            let drowned = if ratio >= 1.0 {
                1.0
            } else {
                crate::mesh_connection::decayed(
                    crate::mesh_connection::ogee_submergence(ratio),
                    self.submergence_exponent,
                )
            };
            let discharge =
                free * drowned * crate::mesh_connection::ogee_ratio(mean_depth / design_head);
            let piece_area = (0.5 * length) * (left_depth + right_depth);
            running[0] += discharge;
            running[1] += piece_area;
            transfer.discharge += discharge;
            transfer.area += piece_area;
            transfer.derivative += slope;
            transfer.maximum_head = transfer
                .maximum_head
                .max(left_depth.min(stage - left_tail))
                .max(right_depth.min(stage - right_tail));
            let submergence = ((mean_tail - mean_crest) / mean_depth).clamp(0.0, 1.0);
            transfer.weighted_submergence += discharge * submergence;
        }
        transfer
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Sample {
    pub progress: Progress,
    pub values: [f32; 10],
    pub maximum_weir_head: f32,
    pub weighted_submergence: f32,
}

impl Sample {
    pub(crate) fn dry(progress: Progress, headwater: f32, tailwater: f32) -> Self {
        let mut values = [f32::NAN; 10];
        values[..2].copy_from_slice(&[headwater, tailwater]);
        Self {
            progress,
            values,
            maximum_weir_head: 0.0,
            weighted_submergence: 0.0,
        }
    }
}

/// Project the actively wetted opening onto intervals of the structure centerline.
pub(crate) fn wetted_interval(
    opening: Opening,
    center: f32,
    stage: f32,
    [lo, hi]: [f32; 2],
) -> [f32; 2] {
    let half_width = 0.5 * opening.width;
    let bottom_left = center - half_width;
    let bottom_right = center + half_width;
    let top = opening.top.unwrap_or(stage).min(stage);
    let height = (top - opening.bottom).max(0.0);
    let flat = (hi.min(bottom_right) - lo.max(bottom_left)).max(0.0);
    let mut area = flat * height;
    let mut conveyance = flat * pow32(height, 1.5);
    if opening.side_slope == 0.0 {
        return [area, conveyance];
    }
    let wing = height * opening.side_slope;
    for (near, far) in [
        (bottom_left - hi, bottom_left - lo),
        (lo - bottom_right, hi - bottom_right),
    ] {
        let a = near.clamp(0.0, wing);
        let b = far.clamp(0.0, wing);
        if b > a {
            let depth_a = (height - a / opening.side_slope).max(0.0);
            let depth_b = (height - b / opening.side_slope).max(0.0);
            area += (b - a) * 0.5 * (depth_a + depth_b);
            conveyance += 0.4 * opening.side_slope * (pow32(depth_a, 2.5) - pow32(depth_b, 2.5));
        }
    }
    [area, conveyance]
}

#[cfg(test)]
mod tests {
    use super::{Input, Opening, Progress, read, sidecar_has_breach, wetted_interval};

    /// 2 x 32.17405: the plan gravity of the BaldEagle plans with a breach.
    const TWO_G: f32 = 2.0 * 32.17405;

    fn record() -> String {
        let rows: [&[&str]; 5] = [
            &[
                "3", "500", ".5", "T", "F", "", "", "", "2.6", "0", "T", "T", "", "0",
            ],
            &["200", "595", "", ".5", ".5", "T", "T", "1"],
            &["661", "0.", "2", "630", "T", "F", "F", "", "", "F", "F"],
            &["2"],
            &["0", "0", "1", "1"],
        ];
        let fields = rows.map(|row| {
            row.iter()
                .map(|field| format!("{field:>8}"))
                .collect::<String>()
        });
        format!(
            "Breach Data\n       1\n{}\nHydrograph Data\n",
            fields.join("\n")
        )
    }

    #[test]
    fn unsupported_executable_records_remain_visible_to_the_guard() {
        let sidecar = record();
        assert_eq!(read(&sidecar, TWO_G).unwrap().unwrap().station, 500.0);
        assert!(sidecar_has_breach(&sidecar));
        for unsupported in [
            sidecar.replace("       1\n", "       2\n"),
            sidecar.replace("     661", "     NaN"),
            sidecar.replace("     630       T", "     630       F"),
            sidecar.replace("Hydrograph Data", "Unrecognized Control"),
        ] {
            assert!(sidecar_has_breach(&unsupported));
            assert!(read(&unsupported, TWO_G).is_err());
        }
        assert!(!sidecar_has_breach(
            "Breach Data\n       0\nHydrograph Data\n"
        ));
    }

    #[test]
    fn rejected_trial_does_not_advance_trigger_or_pipe_collapse() {
        let input: Input = read(&record(), TWO_G).unwrap().unwrap();
        let initial = Progress::default();
        let (triggered, at_trigger) = input.trial(initial, 120.0, 100.0, 661.0);
        assert_eq!(triggered.started_at, Some(100.0));
        assert!(at_trigger.unwrap().top.is_some());
        assert!(input.trial(initial, 120.0, 100.0, 660.0).1.is_none());
        let mut piping = triggered;
        for step_start in (120..2420).step_by(20) {
            let end = f64::from(step_start + 20);
            let (progress, opening) = input.trial(piping, end, f64::from(step_start), 662.5);
            assert!(opening.unwrap().top.is_some());
            piping = progress;
        }
        let (collapsed, opening) = input.trial(piping, 2440.0, 2420.0, 661.0);
        let opening = opening.unwrap();
        assert!(opening.top.is_none());
        let (_, reassembled) = input.trial(collapsed, 2440.0, 2420.0, 666.0);
        let reassembled = reassembled.unwrap();
        assert_eq!(
            [
                reassembled.width,
                reassembled.bottom,
                reassembled.side_slope
            ],
            [opening.width, opening.bottom, opening.side_slope]
        );
        let (_, growing) = input.trial(collapsed, 2460.0, 2440.0, 661.0);
        assert!((growing.unwrap().side_slope - 0.5 * 20.0 / 4880.0).abs() < 1e-7);
        assert!(
            input
                .trial(piping, 2440.0, 2420.0, 666.0)
                .1
                .unwrap()
                .top
                .is_some()
        );
        let mut forming = collapsed;
        for step_start in (2440..7300).step_by(20) {
            let start = f64::from(step_start);
            forming = input.trial(forming, start + 20.0, start, 660.0).0;
        }
        let (_, complete) = input.trial(forming, 7320.0, 7300.0, 660.0);
        let complete = complete.unwrap();
        assert_eq!(
            [complete.width, complete.bottom, complete.side_slope],
            [200.0, 595.0, 0.5]
        );
        assert!(complete.top.is_none());
    }

    #[test]
    fn open_level_crest_uses_the_wetted_overlap() {
        let input = read(&record(), TWO_G).unwrap().unwrap();
        let opening = Opening {
            width: 10.0,
            bottom: 595.0,
            side_slope: 0.0,
            top: None,
        };
        let mut running = [0.0; 2];
        let result = input.open_piece(
            opening,
            615.0,
            683.0,
            20.0,
            [493.0, 520.0],
            [605.0; 2],
            &mut running,
        );
        let free = (super::pow32(20.0, 1.5) * 10.0) * input.weir_coefficient();
        let submerged = free * crate::mesh_connection::ogee_submergence(0.5);
        assert_eq!(result.discharge, submerged);
        assert_eq!(result.area, 200.0);
        assert_eq!(running, [result.discharge, result.area]);
        // The plan's weir decay exponent raises the submergence factor only.
        let decayed = input.with_submergence_exponent(3.0).open_piece(
            opening,
            615.0,
            683.0,
            20.0,
            [493.0, 520.0],
            [605.0; 2],
            &mut running,
        );
        let factor = crate::mesh_connection::ogee_submergence(0.5);
        assert!(factor < 1.0);
        assert_eq!(decayed.discharge, free * super::pow32(factor, 3.0));
        assert_eq!(decayed.area, result.area);
        assert_eq!(running[1], 400.0);
        let free_flow = input.with_submergence_exponent(3.0).open_piece(
            opening,
            615.0,
            683.0,
            20.0,
            [493.0, 520.0],
            [590.0; 2],
            &mut [0.0; 2],
        );
        assert_eq!(free_flow.discharge, free);
    }

    #[test]
    fn open_side_slopes_are_cut_from_the_crest_and_clipped_at_the_water() {
        let input = read(&record(), TWO_G).unwrap().unwrap();
        let opening = Opening {
            width: 10.0,
            bottom: 600.0,
            side_slope: 1.0,
            top: None,
        };
        // Station 500: the cut runs from 412 to 588 at the 683 ft crest; water at 610
        // wets 485..515, a trapezoid of (10 + 30) / 2 * 10 = 200 ft2.
        let mut running = [0.0; 2];
        let mut area = 0.0;
        for face in [[440.0, 490.0], [490.0, 510.0], [510.0, 560.0]] {
            area += input
                .open_piece(opening, 610.0, 683.0, 20.0, face, [590.0; 2], &mut running)
                .area;
        }
        assert_eq!(area, 200.0);
        assert_eq!(running[1], 200.0);
        // The wetted wings are the same whether cut from the crest or the water surface.
        let mut flat = [0.0; 2];
        for face in [[440.0, 490.0], [490.0, 510.0], [510.0, 560.0]] {
            input.open_piece(opening, 610.0, 610.0, 20.0, face, [590.0; 2], &mut flat);
        }
        assert_eq!(flat[1], 200.0);
    }

    #[test]
    fn wetted_area_is_conserved_across_face_intervals() {
        let opening = Opening {
            width: 12.0,
            bottom: 10.0,
            side_slope: 0.5,
            top: None,
        };
        let [left, left_weight] = wetted_interval(opening, 15.0, 14.0, [0.0, 12.0]);
        let [right, right_weight] = wetted_interval(opening, 15.0, 14.0, [12.0, 30.0]);
        assert_eq!(left + right, (12.0 + 0.5 * 4.0) * 4.0);
        assert!((left_weight + right_weight - (12.0 + 0.8 * 0.5 * 4.0) * 8.0).abs() < 1e-5);
    }

    #[test]
    fn full_orifice_weight_returns_orifice_discharge() {
        let input = read(&record(), TWO_G).unwrap().unwrap();
        let hw = 661.007_9;
        let tw = 590.2337;
        let (_, opening) = input.trial(Progress::default(), 110_100.0, 110_080.0, hw);
        let opening = opening.unwrap();
        assert_eq!(opening.width, 0.55555105);
        let top = opening.top.unwrap();
        let area = opening.width * (top - opening.bottom);
        let orifice_head = hw - (0.5 * (opening.bottom + top));
        let expected = 0.5 * area * super::pow32(64.3481 * orifice_head, 0.5);
        assert_eq!(input.pipe_discharge(opening, top, hw, tw, 20.0).0, expected);
    }

    #[test]
    fn pipe_orifice_follows_twice_the_plan_gravity() {
        let hw = 661.007_9;
        let tw = 590.2337;
        let discharge = |two_g: f32| {
            let input = read(&record(), two_g).unwrap().unwrap();
            let (_, opening) = input.trial(Progress::default(), 110_100.0, 110_080.0, hw);
            let opening = opening.unwrap();
            let top = opening.top.unwrap();
            let area = opening.width * (top - opening.bottom);
            let orifice_head = hw - (0.5 * (opening.bottom + top));
            let expected = 0.5 * area * super::pow32(two_g * orifice_head, 0.5);
            (input.pipe_discharge(opening, top, hw, tw, 20.0).0, expected)
        };
        let (flow, expected) = discharge(2.0 * 32.174);
        assert_eq!(flow, expected);
        assert_ne!(flow, discharge(TWO_G).0);
    }
}
