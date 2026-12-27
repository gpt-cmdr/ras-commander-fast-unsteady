//! Reader for the execution geometry sidecar (`<project>.x##`) that HEC-RAS 7.0.2 writes beside
//! the pre-solve plan HDF.
//!
//! The file is text with carriage-return line ends and fixed 8-column numeric fields. The steady
//! standard step (initial conditions and the energy-option junction) works on the exact cross-
//! section geometry it holds, not on the property tables in the HDF. Only the sections and fields
//! those computations read are decoded here:
//! - `Section - Junction Information`: the reaches on each side of a junction and the junction
//!   lengths;
//! - `Section - River Reach Data`: one `NODE` block per cross section with the reach lengths, the
//!   station-elevation points, the Manning's n break stations and values, the bank stations, the
//!   contraction and expansion coefficients and the ineffective-flow areas.
//!
//! Unsupported node data, including lids and several channel n values without a bank steeper
//! than 5H:1V, produces a refusal.

use super::levee::Levees;
use crate::Refusal;
use std::path::Path;

/// One ineffective-flow area: active while the water surface is at or below `elev`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ineffective {
    pub x_left: f32,
    pub x_right: f32,
    pub elev: f32,
    pub permanent: bool,
}

impl Ineffective {
    fn read(line: &str) -> Result<Self, Refusal> {
        // A station can fill its entire eight-column field, so adjacent
        // numeric fields need not have whitespace between them.
        let fields = if line.len() == 32 && line.is_ascii() {
            fields8(line)
        } else {
            line.split_whitespace().collect()
        };
        let [left, right, elevation, permanent] = fields.as_slice() else {
            return Err(bad(format!("ineffective area fields {line:?}")));
        };
        Ok(Self {
            x_left: f32_field(left)?,
            x_right: f32_field(right)?,
            elev: f32_field(elevation)?,
            permanent: permanent.trim() == "T",
        })
    }
}

/// Ground elevation at `station`; the left face of a vertical segment.
fn ground(x: &[f32], y: &[f32], station: f32) -> f32 {
    let k = x.partition_point(|&s| s < station).clamp(1, x.len() - 1);
    if x[k] == station || x[k] == x[k - 1] {
        y[k]
    } else {
        y[k - 1] + (y[k] - y[k - 1]) * (station - x[k - 1]) / (x[k] - x[k - 1])
    }
}

/// Whether a ground segment between the bank stations is steeper than the default 5H:1V
/// composite slope.
fn steep_bank(x: &[f32], y: &[f32], left: f32, right: f32) -> bool {
    x.windows(2)
        .zip(y.windows(2))
        .any(|(x, y)| left <= x[0] && x[1] <= right && (y[1] - y[0]).abs() * 5.0 > x[1] - x[0])
}

/// Manning's n by elevation: one row of values per elevation, one value per n break station.
#[derive(Debug, Clone, PartialEq)]
pub struct VerticalN {
    elevations: Vec<f32>,
    rows: Vec<Vec<f32>>,
}

impl VerticalN {
    /// The n values at water surface `ws`: linear between the tabulated elevations and constant
    /// beyond them.
    pub fn at(&self, ws: f32, out: &mut Vec<f32>) {
        out.clear();
        let z = &self.elevations;
        let above = z.partition_point(|&e| e < ws);
        if above == 0 {
            out.extend_from_slice(&self.rows[0]);
        } else if above == z.len() {
            out.extend_from_slice(&self.rows[above - 1]);
        } else {
            let (low, high) = (&self.rows[above - 1], &self.rows[above]);
            let interpolate = |(&a, &b): (&f32, &f32)| {
                super::hydpar::line_interp(z[above - 1], z[above], ws, a, b)
            };
            out.extend(low.iter().zip(high).map(interpolate));
        }
    }

    /// Reads the table under a `Section - XS Manning's` header whose vertical option is set: a
    /// flow option, the break stations, the elevations, then the values of each station.
    /// Returns the stations, the table and the next line.
    fn read(
        lines: &[&str],
        at: usize,
        stations: usize,
        elevations: usize,
    ) -> Result<(Vec<f32>, Self, usize), Refusal> {
        if lines.get(at).map(|line| line.trim()) != Some("F") {
            return Err(Refusal::unsupported(
                "geometry.mannings_n_mode",
                "Manning's n varies with flow",
                "P2",
            ));
        }
        let mut next = at + 1;
        let mut block = |count: usize| -> Result<Vec<f32>, Refusal> {
            let mut values = Vec::with_capacity(count);
            while values.len() < count {
                let line = lines.get(next).ok_or_else(|| bad("vertical n truncated"))?;
                for field in fields8(line) {
                    values.push(f32_field(field)?);
                }
                next += 1;
            }
            if values.len() != count {
                return Err(bad("vertical n row length"));
            }
            Ok(values)
        };
        let breaks = block(stations)?;
        let z = block(elevations)?;
        let columns = (0..stations)
            .map(|_| block(elevations))
            .collect::<Result<Vec<_>, _>>()?;
        if z.is_empty()
            || breaks.is_empty()
            || !z.windows(2).all(|pair| pair[0] < pair[1])
            || columns.iter().flatten().any(|&n| n.is_nan() || n <= 0.0)
        {
            return Err(bad("vertical n elevations or values"));
        }
        let rows = (0..elevations)
            .map(|k| columns.iter().map(|column| column[k]).collect())
            .collect();
        let table = Self {
            elevations: z,
            rows,
        };
        Ok((breaks, table, next))
    }
}

/// The ineffective flow areas of cross section `section` (zero-based, in node order) of a 6.6
/// execution sidecar.
pub(crate) fn ineffective_areas(text: &str, section: usize) -> Result<Vec<Ineffective>, Refusal> {
    let geometry = XGeometry::parse_options(text, true, true, true)?;
    geometry
        .nodes
        .into_iter()
        .nth(section)
        .map(|node| node.ineffective)
        .ok_or_else(|| bad("inline structure upstream section"))
}

/// One cross-section node of the execution sidecar.
#[derive(Debug, Clone, PartialEq)]
pub struct XsNode {
    pub reach: String,
    pub station: String,
    /// Reach lengths to the next node downstream: left overbank, channel, right overbank.
    pub len: [f32; 3],
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    /// Manning's n break stations and values (the value applies from its station rightwards).
    pub n_sta: Vec<f32>,
    pub n_val: Vec<f32>,
    /// Whether a main channel with several n values is subdivided at its n breaks instead of
    /// taking a composite n (6.6 only; the 7.0 rule set refuses that case).
    pub(super) subdivided: bool,
    /// The start profile solves the section once per range between ineffective-flow levels.
    pub(super) by_level: bool,
    /// Manning's n that varies with elevation; `n_val` then holds its lowest row.
    pub vertical_n: Option<VerticalN>,
    pub bank_left: f32,
    pub bank_right: f32,
    pub contraction: f32,
    pub expansion: f32,
    /// Minor loss coefficient `K` (head loss `K V^2/2g` over the reach to the next node
    /// downstream); zero when none is entered.
    pub minor_loss: f32,
    pub ineffective: Vec<Ineffective>,
    pub(super) pilot_channel: bool,
    pub(super) levees: Levees,
}

/// A junction: the reaches on each side (one-based reach numbers, in file order) and the
/// junction length of each listed reach on the side that has several reaches.
#[derive(Debug, Clone, PartialEq)]
pub struct XJunction {
    pub up: Vec<usize>,
    pub down: Vec<usize>,
    /// Channel junction length per reach of the multi-reach side, in the listed order.
    pub lengths: Vec<f32>,
    /// Junction lengths in left-overbank, channel, right-overbank order (finite-volume grid).
    pub zone_lengths: Vec<[f32; 3]>,
    /// The junction's `Unsteady Energy` option (sixth header field).
    pub energy: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct XGeometry {
    pub nodes: Vec<XsNode>,
    pub junctions: Vec<XJunction>,
}

fn bad(what: impl Into<String>) -> Refusal {
    Refusal::invalid(format!("execution sidecar: {}", what.into()))
}

fn f32_field(s: &str) -> Result<f32, Refusal> {
    s.trim()
        .parse::<f32>()
        .map_err(|_| bad(format!("number {s:?}")))
}

/// Splits a line into its non-blank 8-column fields.
fn fields8(line: &str) -> Vec<&str> {
    let b = line.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let j = (i + 8).min(b.len());
        let f = &line[i..j];
        if !f.trim().is_empty() {
            out.push(f);
        }
        i = j;
    }
    out
}

impl XGeometry {
    pub fn read(path: &Path) -> Result<Self, Refusal> {
        Self::read_structures(path, false, false)
    }

    /// Reads the sidecar, skipping lateral structure records when `lateral` is set. Used by
    /// the finite-volume engine.
    pub fn read_with_lateral(path: &Path, lateral: bool) -> Result<Self, Refusal> {
        Self::read_structures(path, false, lateral)
    }

    /// Reads the sidecar, skipping bridge and culvert records. Used by the finite-volume engine.
    pub fn read_with_crossings(path: &Path) -> Result<Self, Refusal> {
        Self::read_structures(path, true, false)
    }

    pub(crate) fn read_structures(
        path: &Path,
        crossings: bool,
        lateral: bool,
    ) -> Result<Self, Refusal> {
        Self::read_options(path, crossings, lateral, false)
    }

    /// Reads the sidecar; `hecras_6_6` admits the card forms qualified for that release alone.
    pub(crate) fn read_options(
        path: &Path,
        crossings: bool,
        lateral: bool,
        hecras_6_6: bool,
    ) -> Result<Self, Refusal> {
        let raw = std::fs::read(path).map_err(|e| bad(format!("{}: {e}", path.display())))?;
        let text = String::from_utf8_lossy(&raw);
        Self::parse_options(&text, crossings, lateral, hecras_6_6)
    }

    pub fn parse(text: &str) -> Result<Self, Refusal> {
        Self::parse_options(text, false, false, false)
    }

    fn parse_options(
        text: &str,
        crossings: bool,
        lateral: bool,
        hecras_6_6: bool,
    ) -> Result<Self, Refusal> {
        let lines: Vec<&str> = text.split(['\r', '\n']).filter(|l| !l.is_empty()).collect();
        let mut junctions = Vec::new();
        let mut nodes = Vec::new();
        // File-order ordinal among the cross-section NODE blocks (skipped ones included) of each
        // kept node, and the per-section minor loss coefficients when the section is present.
        let mut ordinals = Vec::new();
        let mut node_count = 0usize;
        let mut minor: Option<Vec<f32>> = None;
        let mut i = 0;
        while i < lines.len() {
            let l = lines[i];
            if l.starts_with("Section - Minor Loss Coefficients") {
                let (values, next) = Self::minor_losses(&lines, i + 1)?;
                minor = Some(values);
                i = next;
                continue;
            }
            // The minor loss section lists cross sections (NODE type 1) only.
            if l.starts_with("NODE") && l.get(4..8).map(str::trim) == Some("1") {
                node_count += 1;
            }
            if l.starts_with("Section - Junction Information") {
                i += 1;
                while i < lines.len() && !lines[i].starts_with("Section") {
                    let head: Vec<&str> = lines[i].split_whitespace().collect();
                    if head.len() < 3 {
                        return Err(bad("junction header"));
                    }
                    let n_up: usize = head[1].parse().map_err(|_| bad("junction up count"))?;
                    let n_dn: usize = head[2].parse().map_err(|_| bad("junction down count"))?;
                    let reaches = |line: &str, n: usize| -> Result<Vec<usize>, Refusal> {
                        let b = line.as_bytes();
                        let mut v = Vec::new();
                        for k in 0..n {
                            let s = 16 * k;
                            let f = line
                                .get(s..(s + 8).min(b.len()))
                                .ok_or_else(|| bad("junction reach list"))?;
                            v.push(f.trim().parse().map_err(|_| bad("junction reach"))?);
                        }
                        Ok(v)
                    };
                    let up = reaches(lines.get(i + 1).ok_or_else(|| bad("junction"))?, n_up)?;
                    let down = reaches(lines.get(i + 2).ok_or_else(|| bad("junction"))?, n_dn)?;
                    let multi = if n_dn > 1 { n_dn } else { n_up };
                    let mut vals = Vec::new();
                    let mut k = i + 3;
                    while vals.len() < 3 * multi {
                        let line = lines.get(k).ok_or_else(|| bad("junction lengths"))?;
                        for f in fields8(line) {
                            vals.push(f32_field(f)?);
                        }
                        k += 1;
                    }
                    let lengths = (0..multi).map(|r| vals[3 * r + 1]).collect();
                    let zone_lengths = (0..multi)
                        .map(|r| [vals[3 * r], vals[3 * r + 1], vals[3 * r + 2]])
                        .collect();
                    let energy = head.get(5) == Some(&"T");
                    junctions.push(XJunction {
                        up,
                        down,
                        lengths,
                        zone_lengths,
                        energy,
                    });
                    i = k;
                }
                continue;
            }
            if lateral && l.starts_with("NODE") && l.get(4..8).is_some_and(|s| s.trim() == "6") {
                i += 1;
                while i < lines.len() && !lines[i].starts_with("NODE") {
                    i += 1;
                }
                continue;
            }
            if l.starts_with("NODE") {
                if crossings && matches!(l.get(4..8).map(str::trim), Some("2" | "3" | "4" | "5")) {
                    i += 1;
                    while i < lines.len()
                        && !lines[i].starts_with("NODE")
                        && !lines[i].starts_with("Section - River Reach Data")
                    {
                        i += 1;
                    }
                    continue;
                }
                let (node, next) = Self::node(&lines, i, hecras_6_6)?;
                nodes.push(node);
                ordinals.push(node_count - 1);
                i = next;
                continue;
            }
            i += 1;
        }
        if nodes.is_empty() {
            return Err(bad("no NODE blocks"));
        }
        if let Some(minor) = minor.filter(|m| m.iter().any(|&k| k != 0.0)) {
            if minor.len() != node_count {
                return Err(Refusal::unsupported(
                    "geometry.xs_minor_loss",
                    format!(
                        "execution sidecar: {} minor loss coefficients for {node_count} nodes",
                        minor.len()
                    ),
                    "P2",
                ));
            }
            if minor.iter().any(|k| !k.is_finite() || *k < 0.0) {
                return Err(bad("negative or non-finite minor loss coefficient"));
            }
            for (node, &ordinal) in nodes.iter_mut().zip(&ordinals) {
                node.minor_loss = minor[ordinal];
            }
        }
        Ok(Self { nodes, junctions })
    }

    /// The `Minor Loss Coefficients` section from its count line at `at`: one 8-column field
    /// per cross-section NODE in file order, ten to a line, a blank field being no loss.
    /// Returns the values and the next line.
    fn minor_losses(lines: &[&str], at: usize) -> Result<(Vec<f32>, usize), Refusal> {
        let count: usize = lines
            .get(at)
            .and_then(|l| l.trim().parse().ok())
            .ok_or_else(|| bad("minor loss count"))?;
        let mut values = Vec::with_capacity(count);
        let mut i = at + 1;
        while values.len() < count {
            let line = lines
                .get(i)
                .ok_or_else(|| bad("minor loss values truncated"))?;
            if line.starts_with("Section") {
                return Err(bad("minor loss values truncated"));
            }
            for k in 0..(count - values.len()).min(10) {
                let field = line.get(k * 8..(k * 8 + 8).min(line.len())).unwrap_or("");
                values.push(if field.trim().is_empty() {
                    0.0
                } else {
                    f32_field(field)?
                });
            }
            i += 1;
        }
        Ok((values, i))
    }

    fn node(lines: &[&str], at: usize, hecras_6_6: bool) -> Result<(XsNode, usize), Refusal> {
        let h = lines[at];
        let kind: i32 = h
            .get(4..8)
            .and_then(|s| s.trim().parse().ok())
            .ok_or_else(|| bad("node type"))?;
        if kind != 1 {
            return Err(Refusal::unsupported(
                "geometry.node_type",
                format!("execution sidecar node type {kind} (only cross sections)"),
                "P2",
            ));
        }
        let reach = h.get(8..24).unwrap_or("").trim().to_owned();
        let station = h.get(24..32).unwrap_or("").trim().to_owned();
        let mut len = [0.0; 3];
        for (index, value) in len.iter_mut().enumerate() {
            let a = 32 + index * 8;
            let field = h
                .get(a..a + 8)
                .ok_or_else(|| bad(format!("node {station}: lengths")))?;
            if !field.trim().is_empty() {
                *value = f32_field(field)?;
            }
        }
        let mut i = at + 1;
        // "1 F"
        i += 1;
        let npts: usize = lines
            .get(i)
            .and_then(|l| l.split_whitespace().next())
            .and_then(|t| t.parse().ok())
            .ok_or_else(|| bad(format!("node {station}: point count")))?;
        i += 1;
        let mut v = Vec::with_capacity(2 * npts);
        while v.len() < 2 * npts {
            let line = lines.get(i).ok_or_else(|| bad("points truncated"))?;
            for f in fields8(line) {
                v.push(f32_field(f)?);
            }
            i += 1;
        }
        let mut x: Vec<f32> = (0..npts).map(|k| v[2 * k]).collect();
        let mut y: Vec<f32> = (0..npts).map(|k| v[2 * k + 1]).collect();
        if !lines
            .get(i)
            .is_some_and(|l| l.starts_with("Section - XS Manning"))
        {
            return Err(bad(format!("node {station}: Manning's n section")));
        }
        i += 1;
        let mh: Vec<&str> = lines
            .get(i)
            .ok_or_else(|| bad("n header"))?
            .split_whitespace()
            .collect();
        let nn: usize = mh
            .first()
            .and_then(|t| t.parse().ok())
            .ok_or_else(|| bad("n count"))?;
        let vertical = match mh.get(1..4) {
            Some(["F", "F", "0"]) => None,
            Some(["F", "T", count]) if hecras_6_6 => Some(count.parse().unwrap_or(0)),
            _ => Some(0),
        };
        if vertical == Some(0) {
            return Err(Refusal::unsupported(
                "geometry.mannings_n_mode",
                format!("node {station}: Manning's n options {:?}", &mh[1..]),
                "P2",
            ));
        }
        i += 1;
        let (n_sta, n_val, vertical_n) = if let Some(elevations) = vertical {
            let (n_sta, table, next) = VerticalN::read(lines, i, nn, elevations)?;
            i = next;
            (n_sta, table.rows[0].clone(), Some(table))
        } else {
            let mut v = Vec::with_capacity(2 * nn);
            while v.len() < 2 * nn {
                let line = lines.get(i).ok_or_else(|| bad("n values truncated"))?;
                for f in fields8(line) {
                    v.push(f32_field(f)?);
                }
                i += 1;
            }
            let n_sta: Vec<f32> = (0..nn).map(|k| v[2 * k]).collect();
            let n_val: Vec<f32> = (0..nn).map(|k| v[2 * k + 1]).collect();
            (n_sta, n_val, None)
        };
        let b = lines.get(i).ok_or_else(|| bad("bank line"))?;
        let field = |k: usize| b.get(k * 8..k * 8 + 8).map_or("", str::trim);
        if field(8) != "F" || field(9) != "F" {
            return Err(Refusal::unsupported(
                "geometry.bank_options",
                format!("node {station}: bank options {b:?}"),
                "P2",
            ));
        }
        let levees = Levees::read(field)?;
        let (bank_left, bank_right) = (f32_field(field(6))?, f32_field(field(7))?);
        let (contraction, expansion) = (f32_field(field(10))?, f32_field(field(11))?);
        i += 1;
        let ob: Vec<&str> = lines
            .get(i)
            .ok_or_else(|| bad("obstruction line"))?
            .split_whitespace()
            .collect();
        let obstruction_count: usize = ob
            .first()
            .and_then(|s| s.parse().ok())
            .filter(|n| *n <= 20)
            .ok_or_else(|| bad("obstruction count"))?;
        if ob.get(1) != Some(&"0") || ob.get(2) != Some(&"F") {
            return Err(Refusal::unsupported(
                "geometry.blocked_obstructions",
                format!("node {station}: obstruction data {ob:?}"),
                "P2",
            ));
        }
        i += 1;
        let mut obstruction_fields = Vec::with_capacity(obstruction_count * 3);
        while obstruction_fields.len() < obstruction_count * 3 {
            let line = lines
                .get(i)
                .ok_or_else(|| bad("obstruction data truncated"))?;
            for field in fields8(line) {
                obstruction_fields.push(f32_field(field)?);
            }
            i += 1;
        }
        if obstruction_fields.len() != obstruction_count * 3 {
            return Err(bad("obstruction data field count"));
        }
        let ih: Vec<&str> = lines
            .get(i)
            .ok_or_else(|| bad("ineffective header"))?
            .split_whitespace()
            .collect();
        let nin: usize = ih
            .first()
            .and_then(|t| t.parse().ok())
            .ok_or_else(|| bad("ineffective count"))?;
        let mut pilot_channel = ih.get(1) == Some(&"T");
        i += 1;
        let mut ineffective = Vec::with_capacity(nin);
        for _ in 0..nin {
            let line = lines.get(i).ok_or_else(|| bad("ineffective area"))?;
            ineffective.push(Ineffective::read(line).map_err(|mut e| {
                e.detail = format!("{} at node {station}", e.detail);
                e
            })?);
            i += 1;
        }
        if pilot_channel {
            let line = lines
                .get(i)
                .ok_or_else(|| bad("missing pilot channel card"))?;
            let fields = fields8(line);
            let [invert, width, roughness] = fields.as_slice() else {
                return Err(bad(format!(
                    "node {station}: pilot channel fields {line:?}"
                )));
            };
            let (invert, width, roughness) =
                (f32_field(invert)?, f32_field(width)?, f32_field(roughness)?);
            if hecras_6_6 && invert == 0.0 && width == 0.0 && roughness == 0.0 {
                // HEC-RAS 6.6 writes an inactive `0 T` + `0 0 0` pilot card on placeholder
                // Fake Reach nodes where 7.0.2 writes `0 F`.
                pilot_channel = false;
            } else if !invert.is_finite() || width <= 0.0 || roughness <= 0.0 {
                return Err(bad(format!("node {station}: invalid pilot channel")));
            }
            // The transient solver uses its native preprocessed pilot tables. The
            // initial profile retains the supplied station/elevation geometry.
            i += 1;
        }
        // HTAB parameter line, then the next NODE or section.
        i += 1;
        let extra = lines
            .get(i)
            .filter(|l| !l.starts_with("NODE") && !l.starts_with("Section"));
        if let Some(l) = extra {
            return Err(Refusal::unsupported(
                "geometry.node_extra",
                format!("node {station}: unrecognised data {l:?}"),
                "P2",
            ));
        }
        if npts < 2 || nn < 1 || bank_left > bank_right {
            return Err(bad(format!("node {station}: geometry")));
        }
        if !x.windows(2).all(|w| w[0] <= w[1]) {
            return Err(bad(format!("node {station}: stations not ascending")));
        }
        for &[left, right, top] in obstruction_fields.as_chunks::<3>().0 {
            if !left.is_finite() || !right.is_finite() || !top.is_finite() || left >= right {
                return Err(bad("obstruction stations or elevation"));
            }
            super::obstruction::apply(&mut x, &mut y, [left, right, top]);
        }
        // Several n values in the main channel select the composite channel n where a channel bank
        // is steeper than the default 5H:1V composite slope. The flatter case, a channel
        // subdivided at its n breaks, is qualified against 6.6 property tables only.
        let channel_regions = (0..nn)
            .filter(|&k| {
                n_sta.get(k + 1).copied().unwrap_or(f32::INFINITY) > bank_left
                    && n_sta[k] < bank_right
            })
            .count();
        // HEC-RAS 6.6 measures the side slope between adjacent n breaks and bank stations.
        let subdivided = hecras_6_6 && channel_regions > 1 && {
            let ends = n_sta
                .iter()
                .copied()
                .filter(|&s| bank_left < s && s < bank_right)
                .chain([bank_right]);
            let mut from = bank_left;
            !ends.into_iter().any(|to| {
                let rise = (ground(&x, &y, to) - ground(&x, &y, from)).abs();
                let run = to - from;
                from = to;
                rise * 5.0 > run
            })
        };
        if channel_regions > 1 && !hecras_6_6 && !steep_bank(&x, &y, bank_left, bank_right) {
            return Err(Refusal::unsupported(
                "geometry.channel_composite_n",
                format!(
                    "node {station}: several channel n values without a bank steeper than 5H:1V"
                ),
                "P2",
            ));
        }
        Ok((
            XsNode {
                reach,
                station,
                len,
                x,
                y,
                n_sta,
                n_val,
                subdivided,
                by_level: hecras_6_6,
                vertical_n,
                bank_left,
                bank_right,
                contraction,
                expansion,
                minor_loss: 0.0,
                ineffective,
                pilot_channel,
                levees,
            },
            i,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::{Ineffective, VerticalN, XGeometry};

    #[test]
    fn vertical_n_is_linear_between_its_elevations_and_constant_beyond() {
        let table = VerticalN {
            elevations: vec![10.0, 20.0],
            rows: vec![vec![0.10, 0.04], vec![0.06, 0.04]],
        };
        let mut n = Vec::new();
        for (stage, expected) in [(5.0, 0.10), (10.0, 0.10), (15.0, 0.08), (25.0, 0.06)] {
            table.at(stage, &mut n);
            assert!((n[0] - expected).abs() < 1e-7, "{stage}: {n:?}");
            assert_eq!(n[1], 0.04);
        }
    }

    #[test]
    fn minor_loss_fields_are_positional_with_blank_as_zero() {
        let blank = " ".repeat(80);
        let second = format!("{:>16}{:>8}{}", ".3", ".25", " ".repeat(56));
        let lines = [
            "      12",
            blank.as_str(),
            second.as_str(),
            "Section - Job Control",
        ];
        let (values, next) = XGeometry::minor_losses(&lines, 0).unwrap();
        let mut expected = [0.0f32; 12];
        expected[11] = 0.3;
        assert_eq!(next, 3);
        assert_eq!(values.len(), 12);
        assert_eq!(values[..10], expected[..10]);
        // The second line holds nodes 10 and 11: a blank field, then .3.
        assert_eq!(values[10], 0.0);
        assert_eq!(values[11], 0.3);
        assert!(XGeometry::minor_losses(&lines[..2], 0).is_err());
    }

    #[test]
    fn ineffective_area_reads_adjacent_eight_column_values() {
        let area = Ineffective::read("  808.43 1381.62952.5518       T").unwrap();
        assert_eq!(
            area,
            Ineffective {
                x_left: 808.43,
                x_right: 1381.62,
                elev: 952.5518,
                permanent: true,
            },
        );
    }

    #[test]
    fn zero_pilot_channel_card_requires_hecras66_placeholder_opt_in() {
        let sidecar = concat!(
            "NODE   1Fake Reach      100                  100               0                                                \n",
            "       1       F\n",
            "       4\n",
            "       0      10       0       0     100       0     100      10\n",
            "Section - XS Manning's/Roughness Data\n",
            "       1       F       F       0\n",
            "       0     .03\n",
            "       0       0       0       0       F       F       0     100       F       F       0       0       0       0\n",
            "       1       0       F\n",
            "       0     100       0\n",
            "       0       T\n",
            "       0       0       0\n",
            "      .5     .47      20\n",
        );
        assert!(XGeometry::parse(sidecar).is_err());
        let geom = XGeometry::parse_options(sidecar, false, false, true).unwrap();
        assert_eq!(geom.nodes.len(), 1);
        assert!(!geom.nodes[0].pilot_channel);
    }
}
