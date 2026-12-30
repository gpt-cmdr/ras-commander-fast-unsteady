//! User-entered breach of an SA/2D connection: the sidecar records, the opening over time, the
//! piping law and the weir form of an open breach of a level-pool connection. The open breach of
//! a connection inside one mesh is in `same_mesh_breach`, that of a two-mesh connection in
//! `mesh_connection`.

use crate::native_pow::pow32;
use fast_unsteady_bundle::Bundle;
use fast_unsteady_fd1d::breach::Growth;
pub(crate) use fast_unsteady_fd1d::breach::{Opening, Progress};

pub(crate) const PLAN_GROUP: &str = "Plan Data/Breach Data";
pub const CAPABILITY_KEY: &str = fast_unsteady_fd1d::breach::KEY;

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

/// Check the optional HDF breach metadata against the connections `names` whose breach the run
/// models. The boundary sidecar decides which connections breach: HEC-RAS 7.0.2 breaches a
/// connection that has a sidecar record without an HDF name (BaldEagle p18 with the p19 Dam
/// record), and leaves one with an HDF name but no sidecar record alone (BaldEagle p04 with one
/// levee record). So an HDF name without a record is inert here, and a bound name may be absent
/// but not repeated. Any other identity is refused when the plan has cross sections.
pub(crate) fn check_binding(bundle: &Bundle, names: &[&str]) -> Result<(), String> {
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
    let rows = raw
        .chunks_exact(width)
        .map(|bytes| {
            std::str::from_utf8(bytes)
                .map(|row| row.trim_matches(['\0', ' ']))
                .map_err(|error| error.to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    check_names(&rows, names, bundle.summary.cross_sections != 0)
}

/// [`check_binding`] on the trimmed `Names` rows; `river` when the plan has cross sections.
fn check_names(rows: &[&str], names: &[&str], river: bool) -> Result<(), String> {
    let mut bound = vec![false; names.len()];
    for row in rows {
        let connection = row.strip_prefix("Connection|").map(str::trim);
        if let Some(i) = names.iter().position(|&name| connection == Some(name)) {
            if std::mem::replace(&mut bound[i], true) {
                return Err(format!(
                    "breach identity {row:?} is repeated in the plan HDF"
                ));
            }
        } else if river || !(connection.is_some() || row.starts_with("UnknownType|")) {
            return Err(format!("unsupported active breach identity {row:?}"));
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub(crate) struct Input {
    pub node: usize,
    pub station: f32,
    pub growth: Growth,
    pipe_coefficient: f32,
    weir_coefficient: f32,
    /// Elevation the pipe starts at.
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

    /// The breach with the crest elevation it is cut into, which sets its growth rate when it is
    /// taller than wide.
    pub(crate) fn with_crest(self, crest: f32) -> Self {
        Self {
            growth: self.growth.with_crest(crest),
            ..self
        }
    }
}

/// Parse the executable sidecar records, whose nodes are the hydraulic structure identities. A
/// connection takes a piping breach; its progression table may have any admitted form. Empty when
/// the plan has no executable breach.
pub(crate) fn read(sidecar: &str, two_g: f32) -> Result<Vec<Input>, String> {
    let mut inputs: Vec<Input> = Vec::new();
    for record in fast_unsteady_fd1d::breach::read_records(sidecar)? {
        let Some(pipe_center) = record
            .pipe_center
            .filter(|_| record.second_flag && !record.lateral)
        else {
            return Err("unsupported breach controls or progression".into());
        };
        if inputs.iter().any(|other| other.node == record.node) {
            return Err(format!(
                "more than one breach record for structure node {}",
                record.node
            ));
        }
        inputs.push(Input {
            node: record.node,
            station: record.station,
            // A piping breach starts at the pipe, not at the crest.
            growth: record.growth(f32::NAN),
            pipe_coefficient: record.pipe_coefficient,
            weir_coefficient: record.weir_coefficient,
            pipe_center,
            two_g,
            submergence_exponent: 1.0,
        });
    }
    Ok(inputs)
}

/// The record of structure node `node`, with the plan's weir submergence decay exponent.
pub(crate) fn for_node(
    bundle: &Bundle,
    records: &[Input],
    node: usize,
) -> Result<Option<Input>, String> {
    let Some(input) = records.iter().find(|input| input.node == node) else {
        return Ok(None);
    };
    let exponent = crate::mesh_connection::weir_decay_exponent(bundle)?;
    Ok(Some(input.clone().with_submergence_exponent(exponent)))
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
    pub(crate) fn weir_coefficient(&self) -> f32 {
        self.weir_coefficient
    }

    pub(crate) fn pipe_center(&self) -> f32 {
        self.pipe_center
    }

    /// Advance a copy of accepted state. A rejected time step cannot trigger a breach.
    pub(crate) fn trial(
        &self,
        previous: Progress,
        elapsed: f64,
        step_start: f64,
        headwater: f32,
    ) -> (Progress, Option<Opening>) {
        self.growth.trial(previous, elapsed, step_start, headwater)
    }

    /// [`Self::trial`] for a breach whose pipe also opens where it reaches the crest at `crest`.
    pub(crate) fn trial_under(
        &self,
        previous: Progress,
        elapsed: f64,
        step_start: f64,
        headwater: f32,
        crest: f32,
    ) -> (Progress, Option<Opening>) {
        self.growth
            .trial_under(previous, elapsed, step_start, headwater, crest)
    }

    /// Positive discharge moves water from the head water to the tail water. A design head that is
    /// not positive (NaN on a broad crest) takes no ogee correction (derived BaldEagle p04, a
    /// levee breach slowed to 40 hours: the free factor is 1 to 1e-4). The tail water then reduces
    /// the weir part by the broad-crested factor, an assumption: the tail water was dry there.
    pub(crate) fn pipe_discharge(
        &self,
        opening: Opening,
        top: f32,
        hw: f32,
        tw: f32,
        design_head: f32,
    ) -> (f32, f32, f32) {
        let ogee = design_head > 0.0;
        let (flow, area, [slope, _]) = fast_unsteady_fd1d::breach::pipe_discharge(
            opening,
            top,
            hw,
            tw,
            [self.pipe_coefficient, self.weir_coefficient],
            self.two_g,
            pow32,
            |depth, tail_depth| {
                let free = if ogee {
                    crate::mesh_connection::ogee_ratio(depth / design_head)
                } else {
                    1.0
                };
                if tail_depth == 0.0 {
                    return free;
                }
                let drowned = if ogee {
                    crate::mesh_connection::ogee_submergence((hw - tw) / depth)
                } else {
                    fast_unsteady_fd1d::weir_submergence::broad_crest_factor(tail_depth / depth)
                };
                free * crate::mesh_connection::decayed(drowned, self.submergence_exponent)
            },
        );
        (flow, area, slope)
    }

    /// Wetted area of the piping breach, between its end stations on the centerline.
    pub(crate) fn wetted_pipe(&self, opening: Opening, top: f32, stage: f32) -> f32 {
        let half = 0.5 * opening.width;
        let width = (self.station + half) - (self.station - half);
        width * (top.min(stage) - opening.bottom).max(0.0)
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
        &self,
        opening: Opening,
        stage: f32,
        top: f32,
        design_head: f32,
        face: [f32; 2],
        tail: [f32; 2],
        running: &mut [f32; 2],
    ) -> OpenTransfer {
        let half = 0.5 * opening.width;
        // The cut always reaches the crest; a side below the water is clipped where it rises out
        // of it (below). Cutting the side at the water instead gives the same wetted figure but
        // other float32 corner stations: HEC-RAS 7.0.2 BaldEagle p19 Breach Flow Area matches the
        // crest cut on 644 of its 646 fully formed rows, and the water cut on 197.
        let rim = top.max(opening.bottom);
        let wing_left = opening.left_slope * (rim - opening.bottom);
        let wing_right = opening.right_slope * (rim - opening.bottom);
        let points = [
            (self.station - (half + wing_left), rim),
            (self.station - half, opening.bottom),
            (self.station + half, opening.bottom),
            (self.station + (half + wing_right), rim),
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
            // The tail water of a side is read at the ends of its whole length in this half-face,
            // also where its upper part is dry, as HEC-RAS 7.0.2 does on every crest piece
            // (docs/2d-breach.md, "Tail water of a partly dry side").
            let tail_stage = |station| station * tail_grade + tail_intercept;
            let [left_tail, right_tail] = [tail_stage(left), tail_stage(right)];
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

#[cfg(test)]
pub(crate) mod tests {
    use super::{Input, Opening, Progress, check_names, sidecar_has_breach};

    /// 2 x 32.17405: the plan gravity of the BaldEagle plans with a breach.
    const TWO_G: f32 = 2.0 * 32.17405;

    /// A breach at station 5, 4 ft wide from 99 ft up with vertical sides, that starts at 105 ft
    /// as a pipe around 101 ft and forms in an hour.
    pub(crate) fn small_breach() -> Input {
        let lines = [
            row(&[
                "1", "5", ".5", "T", "F", "", "", "", "2.6", "0", "T", "T", "", "0",
            ]),
            row(&["4", "99", "", "0", "0", "T", "T", "1"]),
            row(&["105", "0.", "1", "101", "T", "F", "F", "", "", "F", "F"]),
            row(&["2"]),
            row(&["0", "0", "1", "1"]),
        ];
        read(&sidecar(&[lines.join("\n")]), TWO_G).unwrap().unwrap()
    }

    fn row(fields: &[&str]) -> String {
        fields.iter().map(|field| format!("{field:>8}")).collect()
    }

    /// One record of structure node `node` with the formation table `table`.
    fn rows(node: &str, table: &[&str]) -> String {
        let points = (table.len() / 2).to_string();
        let mut lines = vec![
            row(&[
                node, "500", ".5", "T", "F", "", "", "", "2.6", "0", "T", "T", "", "0",
            ]),
            row(&["200", "595", "", ".5", ".5", "T", "T", "1"]),
            row(&["661", "0.", "2", "630", "T", "F", "F", "", "", "F", "F"]),
            row(&[&points]),
        ];
        lines.extend(table.chunks(10).map(row));
        lines.join("\n")
    }

    fn sidecar(records: &[String]) -> String {
        format!(
            "Breach Data\n{:>8}\n{}\nHydrograph Data\n",
            records.len(),
            records.join("\n")
        )
    }

    fn record() -> String {
        sidecar(&[rows("3", &["0", "0", "1", "1"])])
    }

    /// The only record of `sidecar`.
    fn read(sidecar: &str, two_g: f32) -> Result<Option<Input>, String> {
        super::read(sidecar, two_g).map(|mut records| {
            assert!(records.len() < 2);
            records.pop()
        })
    }

    #[test]
    fn every_record_and_its_whole_formation_table_is_read() {
        let curve = [
            "0", "0", ".05", ".006", ".1", ".024", ".5", ".5", ".9", ".976", "1", "1",
        ];
        let text = sidecar(&[rows("3", &curve), rows("6", &["0", "0", "1", "1"])]);
        let records = super::read(&text, TWO_G).unwrap();
        assert_eq!(
            records.iter().map(|r| r.node).collect::<Vec<_>>(),
            [3, 6],
            "records in sidecar order"
        );
        // The fraction of the 200 ft width reached `hours` into the two-hour formation time.
        let reached = |input: &Input, hours: f64| {
            let (_, opening) = input.trial(Progress::default(), hours * 3600.0, 0.0, 900.0);
            opening.unwrap().width / 200.0
        };
        // Linear between knots, exact at them.
        assert_eq!(reached(&records[0], 1.0), 0.5);
        assert!((reached(&records[0], 0.6) - 0.262).abs() < 1e-6);
        assert!((reached(&records[0], 0.05) - 0.003).abs() < 1e-7);
        assert_eq!(reached(&records[1], 0.5), 0.25);
        for (bad, why) in [
            (
                sidecar(&[
                    rows("3", &["0", "0", "1", "1"]),
                    rows("3", &["0", "0", "1", "1"]),
                ]),
                "one node twice",
            ),
            (
                sidecar(&[rows("3", &["0", "0", ".5", ".6", ".4", ".7", "1", "1"])]),
                "time goes back",
            ),
            (
                sidecar(&[rows("3", &["0", "0", ".4", ".7", ".5", ".6", "1", "1"])]),
                "progress goes back",
            ),
            (sidecar(&[rows("3", &["0", "0", "1", ".9"])]), "never full"),
        ] {
            assert!(super::read(&bad, TWO_G).is_err(), "{why}");
        }
    }

    #[test]
    fn breach_names_bind_at_most_once_and_the_sidecar_governs_the_rest() {
        let names = ["Dam", "Upper Levee"];
        let check = |rows: &[&str], river| check_names(rows, &names, river);
        check(&["Connection|Dam", "Connection|Upper Levee"], false).unwrap();
        // A record without a name, a name without a record, and unresolved river rows.
        check(&["Connection|Other", "UnknownType|River|Reach|100"], false).unwrap();
        assert!(check(&["Connection|Dam", "Connection|Dam"], false).is_err());
        assert!(check(&["Inline Structure|River|Reach|100"], false).is_err());
        assert!(check(&["UnknownType|River|Reach|100"], true).is_err());
    }

    /// Derived BaldEagle p03 (HEC-RAS 7.0.2): once the pipe bottom is at the final invert the
    /// pipe keeps growing upward as a square.
    #[test]
    fn a_pipe_at_its_final_invert_keeps_growing_upward_as_a_square() {
        let deep = record().replace("     630       T", "     605       T");
        let input = read(&deep, TWO_G).unwrap().unwrap();
        let mut progress = Progress::default();
        for step in 0..240 {
            let start = f64::from(step * 20);
            let (next, opening) = input.trial(progress, start + 20.0, start, 900.0);
            progress = next;
            let opening = opening.unwrap();
            let top = opening.top.unwrap();
            assert!(
                (top - opening.bottom - opening.width).abs() < 1e-3,
                "{opening:?}"
            );
        }
        assert_eq!(progress.opening().unwrap().bottom, 595.0);
        assert!(progress.opening().unwrap().top.unwrap() > 700.0);
    }

    /// The pipe opens in the step in which its last top plus the step's whole growth reaches a
    /// crest under water (HEC-RAS 7.0.2, derived Chippewa_2D p02). It starts at 630 ft and grows
    /// 200/360 ft a step, half of it upward.
    #[test]
    fn a_pipe_under_a_drowned_crest_opens_where_it_reaches_the_crest() {
        let input = read(&record(), TWO_G).unwrap().unwrap();
        let steps_as_a_pipe = |crest: f32| {
            let mut progress = Progress::default();
            (0..60).find(|&step| {
                let start = f64::from(step * 20);
                let (next, opening) =
                    input.trial_under(progress, start + 20.0, start, 661.0, crest);
                progress = next;
                opening.unwrap().top.is_none()
            })
        };
        // The tops are 630.2778, 630.5556, ...: the seventh would be 631.9444.
        assert_eq!(steps_as_a_pipe(632.0), Some(6));
        assert_eq!(steps_as_a_pipe(630.5), Some(0));
        assert_eq!(steps_as_a_pipe(f32::INFINITY), None);
    }

    /// A pipe that would grow past the crest stops there, and its bottom takes the rest of the
    /// growth: HEC-RAS 7.0.2 opens a pipe around 674.1 ft that grows 0.83333 ft in its first step,
    /// under a crest at 674.42 ft, with its bottom at 673.58667 ft (derived Chippewa_2D p02).
    #[test]
    fn the_growth_a_crest_stops_goes_to_the_bottom() {
        let input = read(&record(), TWO_G).unwrap().unwrap();
        let bottom = |crest: f32| {
            let (_, opening) = input.trial_under(Progress::default(), 20.0, 0.0, 661.0, crest);
            opening.unwrap().bottom
        };
        // 0.55556 ft of growth around 630 ft: 0.27778 ft each way under a crest it does not pass.
        assert!((bottom(630.5) - 629.722_2).abs() < 1e-3);
        assert!((bottom(630.2) - 629.644_4).abs() < 1e-3);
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
                reassembled.left_slope,
                reassembled.right_slope,
            ],
            [
                opening.width,
                opening.bottom,
                opening.left_slope,
                opening.right_slope,
            ]
        );
        let (_, growing) = input.trial(collapsed, 2460.0, 2440.0, 661.0);
        let growing = growing.unwrap();
        assert!((growing.left_slope - 0.5 * 20.0 / 4880.0).abs() < 1e-7);
        assert!((growing.right_slope - 0.5 * 20.0 / 4880.0).abs() < 1e-7);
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
            [
                complete.width,
                complete.bottom,
                complete.left_slope,
                complete.right_slope,
            ],
            [200.0, 595.0, 0.5, 0.5]
        );
        assert!(complete.top.is_none());
    }

    #[test]
    fn open_level_crest_uses_the_wetted_overlap() {
        let input = read(&record(), TWO_G).unwrap().unwrap();
        let opening = Opening {
            width: 10.0,
            bottom: 595.0,
            left_slope: 0.0,
            right_slope: 0.0,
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
        let decayed = input.clone().with_submergence_exponent(3.0).open_piece(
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
        let free_flow = input.clone().with_submergence_exponent(3.0).open_piece(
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
            left_slope: 1.0,
            right_slope: 1.0,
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
        // A crest at the water surface wets the same trapezoid.
        let mut flat = [0.0; 2];
        for face in [[440.0, 490.0], [490.0, 510.0], [510.0, 560.0]] {
            input.open_piece(opening, 610.0, 610.0, 20.0, face, [590.0; 2], &mut flat);
        }
        assert_eq!(flat[1], 200.0);

        // Unequal slopes: left vertical (0.0), right 0.6. Water at 610 (10 ft deep) wets
        // 495..505 bottom (100 ft2) plus right triangle 505..511 (0.5 * 6 * 10 = 30 ft2).
        let asym = Opening {
            width: 10.0,
            bottom: 600.0,
            left_slope: 0.0,
            right_slope: 0.6,
            top: None,
        };
        let mut left_run = [0.0; 2];
        let left_half = input.open_piece(
            asym,
            610.0,
            683.0,
            20.0,
            [440.0, 500.0],
            [590.0; 2],
            &mut left_run,
        );
        let mut right_run = [0.0; 2];
        let right_half = input.open_piece(
            asym,
            610.0,
            683.0,
            20.0,
            [500.0, 560.0],
            [590.0; 2],
            &mut right_run,
        );
        assert!((left_half.area - 50.0).abs() < 1e-4);
        assert!((right_half.area - 80.0).abs() < 1e-4);
        assert!(right_half.discharge > left_half.discharge);
    }

    #[test]
    fn a_side_slope_reads_the_tail_water_over_its_whole_length() {
        let input = read(&record(), TWO_G).unwrap().unwrap();
        let opening = Opening {
            width: 10.0,
            bottom: 600.0,
            left_slope: 1.0,
            right_slope: 1.0,
            top: None,
        };
        // The left side runs from station 412 (683 ft) to 495 (600 ft); water at 610 wets
        // 485..495. The tail water falls from 609 ft at 412 to 604.85 ft at 495: 606.925 ft at
        // the middle of the side, 605.1 ft at the middle of its wet part.
        let tail = |station: f32| 609.0 - (station - 412.0) * 0.05;
        let mut running = [0.0; 2];
        let side = input.open_piece(
            opening,
            610.0,
            683.0,
            20.0,
            [412.0, 495.0],
            [tail(412.0), tail(495.0)],
            &mut running,
        );
        let free = 0.4 * input.weir_coefficient() * super::pow32(10.0, 2.5);
        let expected = free
            * crate::mesh_connection::ogee_submergence((610.0 - 606.925) / 5.0)
            * crate::mesh_connection::ogee_ratio(5.0 / 20.0);
        assert!((side.discharge - expected).abs() < 1e-3 * expected);
        assert_eq!(side.area, 50.0);
        let submergence = side.weighted_submergence / side.discharge;
        assert!((submergence - (606.925 - 605.0) / 5.0).abs() < 1e-3);
    }

    #[test]
    fn the_wetted_pipe_ends_at_the_water_surface() {
        let opening = Opening {
            width: 12.0,
            bottom: 100.0,
            left_slope: 0.0,
            right_slope: 0.0,
            top: Some(112.0),
        };
        let area = |stage| small_breach().wetted_pipe(opening, 112.0, stage);
        assert_eq!([area(99.0), area(104.0), area(120.0)], [0.0, 48.0, 144.0]);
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
