//! Structure breaches: the executable records, how an opening grows, and the crest tables of a
//! connection inside the 2D area with an opening cut into it. All of it runs on the host.
//!
//! The rules are the ones of `fast_unsteady_fd1d::breach`, `same_mesh_link` and `same_mesh_breach`
//! of Mode 1, which grade them against HEC-RAS 7.0.2; Mode 2 may not link those crates. The growth
//! is on doubles here and the crest tables on single precision as there.

use crate::mesh::FaceTable;
use crate::structures::Opening;

/// Rows a crest table can have: 50 steps, the first knot, one step of rounding, and the cap.
pub const CREST_ROWS: usize = 54;

/// One breach of the `Breach Data` section of a `.b##` file.
#[derive(Debug, Clone, PartialEq)]
pub struct BreachSpec {
    /// Node of the structure, as `SNN ID` numbers it.
    pub node: usize,
    pub station: f64,
    pub pipe_coefficient: f64,
    pub weir_coefficient: f64,
    /// Where a pipe starts; without one the opening grows down from the crest.
    pub pipe_center: Option<f64>,
    pub final_width: f64,
    pub final_invert: f64,
    pub side_slope: f64,
    pub trigger: f64,
    pub formation_s: f64,
    /// Share of the final width at each share of the formation time.
    pub table: Vec<[f64; 2]>,
}

fn number(field: &str) -> Result<f64, String> {
    field
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("Breach Data: {field:?} is not a number"))
}

fn fields(line: &str, count: usize) -> Result<Vec<&str>, String> {
    if !line.is_ascii() || line.len() > 8 * count {
        return Err(format!("Breach Data: {line:?} is not {count} fields"));
    }
    Ok((0..count)
        .map(|k| {
            let end = line.len().min(8 * k + 8);
            line.get(8 * k..end).unwrap_or("").trim()
        })
        .collect())
}

/// The records of the `Breach Data` section; none when there is no section. A control this module
/// does not know is a refusal.
pub fn read_records(sidecar: &str) -> Result<Vec<BreachSpec>, String> {
    let mut lines = sidecar.lines();
    if !lines.any(|l| l.trim() == "Breach Data") {
        return Ok(Vec::new());
    }
    let mut next = || lines.next().ok_or("Breach Data ends early".to_string());
    let count: usize = next()?
        .trim()
        .parse()
        .map_err(|_| "Breach Data: no count".to_string())?;
    let mut out = Vec::new();
    for _ in 0..count {
        let id = fields(next()?, 14)?;
        let shape = fields(next()?, 8)?;
        let time = fields(next()?, 11)?;
        let points: usize = next()?
            .trim()
            .parse()
            .map_err(|_| "Breach Data: no table count".to_string())?;
        let mut values = Vec::new();
        while values.len() < 2 * points {
            let line = next()?;
            if line.is_empty() || line.len() % 8 != 0 {
                return Err("Breach Data: a table row is not fixed width".into());
            }
            for f in fields(line, line.len() / 8)? {
                values.push(number(f)?);
            }
        }
        let known = id[3..8] == ["T", "F", "", "", ""]
            && id[9..14] == ["0", "T", "T", "", "0"]
            && shape[2].is_empty()
            && matches!(shape[5], "T" | "F")
            && shape[6..] == ["T", "1"]
            && time[4..] == ["T", "F", "F", "", "", "F", "F"]
            && number(time[1])? == 0.0;
        if !known {
            return Err("Breach Data: controls that Mode 2 does not run".into());
        }
        let table: Vec<[f64; 2]> = values.as_chunks::<2>().0.to_vec();
        let spec = BreachSpec {
            node: id[0]
                .parse()
                .map_err(|_| "Breach Data: no node".to_string())?,
            station: number(id[1])?,
            pipe_coefficient: number(id[2])?,
            weir_coefficient: number(id[8])?,
            pipe_center: if shape[5] == "T" {
                Some(number(time[3])?)
            } else {
                None
            },
            final_width: number(shape[0])?,
            final_invert: number(shape[1])?,
            side_slope: number(shape[3])?,
            trigger: number(time[0])?,
            formation_s: 3600.0 * number(time[2])?,
            table,
        };
        if number(shape[4])? != spec.side_slope {
            return Err("Breach Data: the two side slopes differ".into());
        }
        spec.check()?;
        out.push(spec);
    }
    Ok(out)
}

impl BreachSpec {
    pub fn check(&self) -> Result<(), String> {
        let t = &self.table;
        let ok = t.len() >= 2
            && t[0] == [0.0; 2]
            && t[t.len() - 1] == [1.0; 2]
            && t.windows(2)
                .all(|w| w[0][0] < w[1][0] && w[0][1] <= w[1][1])
            && self.final_width > 0.0
            && self.side_slope >= 0.0
            && self.weir_coefficient > 0.0
            && self.formation_s > 0.0
            && self
                .pipe_center
                .is_none_or(|c| self.pipe_coefficient > 0.0 && c >= self.final_invert);
        if ok {
            Ok(())
        } else {
            Err(format!("breach of node {}: {self:?}", self.node))
        }
    }

    fn reached_at(&self, share: f64) -> f64 {
        let t = &self.table;
        let i = t.partition_point(|p| p[0] <= share).clamp(1, t.len() - 1);
        let ([x0, y0], [x1, y1]) = (t[i - 1], t[i]);
        y0 + (share - x0) / (x1 - x0) * (y1 - y0)
    }

    /// The opening over a step from `from` to `to` seconds with the head water at `head`, and the
    /// state after it. `crest` is the crest level at the breach. `was` is the state the step starts
    /// from and stays as it is, so that a step that is undone has not moved the breach.
    pub fn step(&self, was: &Growth, crest: f64, from: f64, to: f64, head: f64) -> Growth {
        let mut s = was.clone();
        if s.started.is_none() && head >= self.trigger {
            s.started = Some(from);
        }
        let Some(start) = s.started else {
            return s;
        };
        let hours = self.formation_s / 3600.0;
        if from >= start + self.formation_s {
            s.pipe = false;
            s.shape = Some([
                2.0,
                self.final_width,
                self.final_invert,
                self.side_slope,
                0.0,
            ]);
            return s;
        }
        let share = (from - start) / self.formation_s;
        let reached = self.reached_at(share);
        let eroded = (self.reached_at(share + (to - from) / self.formation_s) - reached) * hours;
        let extent = self.final_width.max(crest - self.final_invert);
        let more = extent / hours * eroded;
        s.reached += more;
        let width = s.reached.min(self.final_width);
        let Some(center) = self.pipe_center else {
            s.lowered += more;
            let bottom = (crest - s.lowered).max(self.final_invert);
            s.shape = Some([2.0, width, bottom, self.side_slope, 0.0]);
            return s;
        };
        s.shape = Some(if let Some([invert_rate, slope_rate]) = s.opened {
            s.lowered += invert_rate * eroded;
            let slope = s.shape.map_or(0.0, |o| o[3]);
            [
                2.0,
                width,
                (center - s.lowered).max(self.final_invert),
                (slope + slope_rate * eroded).min(self.side_slope),
                0.0,
            ]
        } else {
            // A pipe grows about its centre until its bottom is at the final invert, then upward.
            s.lowered += 0.5 * more;
            let bottom = center - s.lowered;
            let (bottom, top) = if bottom < self.final_invert {
                (self.final_invert, self.final_invert + s.reached)
            } else {
                (bottom, center + s.lowered)
            };
            if top >= head {
                let left = hours * (1.0 - reached);
                s.opened = Some([(bottom - self.final_invert) / left, self.side_slope / left]);
                [2.0, width, bottom, 0.0, 0.0]
            } else {
                [1.0, width, bottom, 0.0, top]
            }
        });
        s.pipe = s.shape.is_some_and(|o| o[0] < 1.5);
        s
    }
}

/// How far a breach has grown.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Growth {
    pub started: Option<f64>,
    reached: f64,
    lowered: f64,
    /// Rates of the bottom and of the side slopes once a pipe has fallen in.
    opened: Option<[f64; 2]>,
    pub pipe: bool,
    pub shape: Option<Opening>,
}

/// Crest level just right (`right`) or just left of a station.
pub fn crest_at(crest: &[[f32; 2]], station: f32, right: bool) -> f32 {
    let i = if right {
        crest.partition_point(|p| p[0] <= station)
    } else {
        crest.partition_point(|p| p[0] < station)
    };
    if i == 0 {
        return crest[0][1];
    }
    let Some(&[s1, z1]) = crest.get(i) else {
        return crest[crest.len() - 1][1];
    };
    let [s0, z0] = crest[i - 1];
    if s1 == s0 {
        return z1;
    }
    z0 + (z1 - z0) * (station - s0) / (s1 - s0)
}

/// The face stations held inside the crest line, and the crest line with a point at every inner one.
pub fn prepare_crest(crest: &[[f32; 2]], stations: &[f32]) -> (Vec<f32>, Vec<[f32; 2]>) {
    let mut line = crest.to_vec();
    let (first, last) = (crest[0][0], crest[crest.len() - 1][0]);
    let held: Vec<f32> = stations.iter().map(|s| s.clamp(first, last)).collect();
    for &s in &held[1..held.len().max(2) - 1] {
        let at = line.partition_point(|p| p[0] < s);
        if at == 0 || at == line.len() || line[at][0] == s {
            continue;
        }
        let ([s0, z0], [s1, z1]) = (line[at - 1], line[at]);
        line.insert(at, [s, z0 + ((s - s0) / (s1 - s0)) * (z1 - z0)]);
    }
    (held, line)
}

/// Area and wetted perimeter of the crest line under a water level.
fn section(line: &[[f64; 2]], water: f64) -> (f64, f64) {
    let (mut area, mut wet) = (0.0, 0.0);
    for w in line.windows(2) {
        let ([s0, z0], [s1, z1]) = (w[0], w[1]);
        let width = s1 - s0;
        let (low, high) = (z0.min(z1), z0.max(z1));
        if water <= low {
            continue;
        }
        if width == 0.0 {
            wet += water.min(high) - low;
            continue;
        }
        let length = (width * width + (z1 - z0) * (z1 - z0)).sqrt();
        if water >= high {
            area += width * (water - (z0 + z1) * 0.5);
            wet += length;
        } else {
            let share = (water - low) / (high - low);
            area += 0.5 * share * width * (water - low);
            wet += share * length;
        }
    }
    (area, wet)
}

/// The table of a face that is the crest line between two stations: HEC-RAS's knots, from the lowest
/// crest point around the face up by `max(range / 50, 0.5)`, and a row 100 ft above the highest.
/// `n` is the Manning value of the face's own table.
pub fn crest_table(line: &[[f32; 2]], from: f32, to: f32, n: f32) -> Result<FaceTable, String> {
    let last = line.len() - 1;
    let first = line.partition_point(|p| p[0] <= from).saturating_sub(1);
    let stop = line.partition_point(|p| p[0] < to).max(first + 1).min(last);
    let (bottom, top) = line[first..=stop]
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), p| {
            (a.min(p[1]), b.max(p[1]))
        });
    if !(to > from) || !bottom.is_finite() || !top.is_finite() {
        return Err(format!("no crest between stations {from} and {to}"));
    }
    let step = ((top - bottom) / 50.0).max(0.5);
    let mut knots = vec![bottom];
    let mut z = bottom;
    while z < top {
        z += step;
        knots.push(z);
    }
    let wide = |x: f32| f64::from(x);
    let mut part = vec![[wide(from), wide(crest_at(line, from, true))]];
    part.extend(
        line.iter()
            .filter(|p| from < p[0] && p[0] < to)
            .map(|p| [wide(p[0]), wide(p[1])]),
    );
    part.push([wide(to), wide(crest_at(line, to, false))]);
    let cap = part.iter().map(|p| p[1]).fold(f64::MIN, f64::max) + 100.0;
    if cap > wide(knots[knots.len() - 1]) {
        knots.push(cap as f32);
    }
    let (mut a, mut r) = (Vec::new(), Vec::new());
    for (k, &z) in knots.iter().enumerate() {
        let (area, wet) = section(&part, wide(z));
        let area = if k == 0 { 0.0 } else { area as f32 };
        // A rounding must not make a table fall.
        let area = a.last().map_or(area, |&was: &f32| area.max(was));
        a.push(area);
        r.push(if wet > 0.0 { area / wet as f32 } else { 0.0 });
    }
    let count = knots.len();
    if count > CREST_ROWS {
        return Err(format!("{count} crest rows"));
    }
    Ok(FaceTable::new(wide(bottom), knots, a, r, vec![n; count]))
}

/// The crest line with an open breach cut into it: the lower of the two, and the stations where the
/// sides meet the crest. An error when they do not meet it inside the line.
pub fn cut_crest(
    crest: &[[f32; 2]],
    station: f64,
    o: &Opening,
) -> Result<(Vec<[f32; 2]>, [f32; 2]), String> {
    let (width, bottom, slope) = (o[1], o[2], o[3]);
    let half = 0.5 * width;
    let off = || format!("the breach at {station} does not lie inside the crest");
    // Where the side that leaves the corner `toe` outward meets the crest, and the first crest point
    // beyond it.
    let meet = |up: bool| -> Result<([f64; 2], usize), String> {
        let sign = if up { 1.0 } else { -1.0 };
        let toe = station + sign * half;
        let side = |x: f64| bottom + sign * (x - toe) / slope;
        let mut next = if up {
            crest.partition_point(|p| f64::from(p[0]) <= toe)
        } else {
            crest.partition_point(|p| f64::from(p[0]) < toe)
        };
        let mut near = [toe, f64::from(crest_at(crest, toe as f32, up))];
        if near[1] <= bottom {
            return Err(off());
        }
        if slope == 0.0 {
            return Ok((near, next));
        }
        loop {
            let i = if up {
                next
            } else {
                next.checked_sub(1).ok_or_else(off)?
            };
            let far = crest.get(i).ok_or_else(off)?.map(f64::from);
            let (g0, g1) = (near[1] - side(near[0]), far[1] - side(far[0]));
            if g1 <= 0.0 {
                let t = if g0 > g1 { g0 / (g0 - g1) } else { 0.0 };
                let x = near[0] + t * (far[0] - near[0]);
                return Ok(([x, near[1] + t * (far[1] - near[1])], next));
            }
            near = far;
            next = if up { i + 1 } else { i };
        }
    };
    let (first, last) = (f64::from(crest[0][0]), f64::from(crest[crest.len() - 1][0]));
    if station - half <= first || station + half >= last {
        return Err(off());
    }
    let ((left, keep), (right, from)) = (meet(false)?, meet(true)?);
    let narrow = |p: [f64; 2]| p.map(|v| v as f32);
    let mut line = crest[..keep].to_vec();
    line.extend([
        narrow(left),
        narrow([station - half, bottom]),
        narrow([station + half, bottom]),
        narrow(right),
    ]);
    line.extend_from_slice(&crest[from..]);
    if line.windows(2).any(|w| w[0][0] > w[1][0]) {
        return Err(off());
    }
    Ok((line, [left[0] as f32, right[0] as f32]))
}

#[cfg(test)]
mod tests {
    use super::*;

    pub fn dam() -> BreachSpec {
        BreachSpec {
            node: 3,
            station: 5700.0,
            pipe_coefficient: 0.5,
            weir_coefficient: 2.6,
            pipe_center: Some(630.0),
            final_width: 200.0,
            final_invert: 595.0,
            side_slope: 0.5,
            trigger: 676.0,
            formation_s: 3.2 * 3600.0,
            table: vec![[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]],
        }
    }

    #[test]
    fn records_are_read_and_unknown_controls_refused() {
        let row = |f: &[&str]| f.iter().map(|x| format!("{x:>8}")).collect::<String>() + "\n";
        let text = |mode: &str| {
            [
                "title\nBreach Data\n       1\n".to_string(),
                row(&[
                    "2", "2600", ".5", "T", "F", "", "", "", "2.6", "0", "T", "T", "", "0",
                ]),
                row(&["100", "673.42", "", ".5", ".5", "T", "T", "1"]),
                row(&[
                    "680.60", "0.", ".05", "673.9", mode, "F", "F", "", "", "F", "F",
                ]),
                row(&["2"]),
                row(&["0", "0", "1", "1"]),
                "Hydrograph Data\n".into(),
            ]
            .concat()
        };
        let r = read_records(&text("T")).unwrap();
        assert_eq!((r.len(), r[0].node, r[0].station), (1, 2, 2600.0));
        assert_eq!(r[0].pipe_center, Some(673.9));
        assert!((r[0].formation_s - 180.0).abs() < 1.0e-9);
        assert!(read_records(&text("F")).is_err());
        assert!(read_records("title\n").unwrap().is_empty());
    }

    #[test]
    fn a_breach_starts_at_its_trigger_grows_as_a_pipe_and_ends_in_its_final_shape() {
        let b = dam();
        let mut s = Growth::default();
        let dt = 10.0;
        let (mut pipes, mut open) = (0, 0);
        for k in 0..1400 {
            let t = f64::from(k) * dt;
            let head = if k < 20 { 675.9 } else { 676.2 };
            let trial = b.step(&s, 683.0, t, t + dt, head);
            // an undone step leaves nothing behind
            assert_eq!(trial, b.step(&s, 683.0, t, t + dt, head));
            if let (Some(o), Some(was)) = (trial.shape, s.shape) {
                assert!(o[1] >= was[1] && o[2] <= was[2] && o[0] >= was[0]);
            }
            s = trial;
            assert_eq!(s.started.is_some(), k >= 20);
            match s.shape {
                Some(o) if o[0] < 1.5 => pipes += 1,
                Some(_) => open += 1,
                None => {}
            }
        }
        assert!(pipes > 100 && open > 100, "{pipes} {open}");
        assert_eq!(s.shape, Some([2.0, 200.0, 595.0, 0.5, 0.0]));
    }

    #[test]
    fn crest_tables_follow_the_knot_rule() {
        let crest = [
            [0.0, 683.0],
            [1774.3, 683.0],
            [1774.3, 657.0],
            [2374.3, 657.0],
            [2374.3, 683.0],
            [6823.0, 683.0],
        ];
        // A flat face: its level, and the cap.
        let t = crest_table(&crest, 1800.0, 1900.0, 0.03).unwrap();
        assert_eq!(t.z, [657.0, 757.0]);
        assert_eq!((t.crest, t.a[1], t.r[1]), (657.0, 10_000.0, 100.0));
        // A step inside the face: knots every 0.52 ft.
        let t = crest_table(&crest, 1762.955, 1965.452, 0.03).unwrap();
        assert!((t.z[1] - 657.52).abs() < 1.0e-3 && (51..=CREST_ROWS).contains(&t.rows()));
        assert!((t.a[1] - 0.52 * (1965.452 - 1774.3)).abs() < 0.1);
    }

    #[test]
    fn a_cut_lies_inside_the_crest_and_never_above_it() {
        let crest = [[0.0, 674.42f32], [5000.0, 674.42]];
        let o = [2.0, 100.0, 673.42, 0.5, 0.0];
        let (line, ends) = cut_crest(&crest, 2600.0, &o).unwrap();
        assert_eq!(ends, [2549.5, 2650.5]);
        assert_eq!(line[2], [2550.0, 673.42]);
        assert!(cut_crest(&crest, 30.0, &o).is_err());
        // Uneven crest: the sides stop where they meet it.
        let crest = [[0.0, 10.0f32], [40.0, 12.0], [60.0, 9.0], [100.0, 11.0]];
        let (line, _) = cut_crest(&crest, 50.0, &[2.0, 10.0, 5.0, 2.0, 0.0]).unwrap();
        for p in &line {
            assert!(p[1] <= crest_at(&crest, p[0], true) + 1.0e-4, "{p:?}");
        }
        assert!(line.windows(2).all(|w| w[0][0] <= w[1][0]));
    }
}
