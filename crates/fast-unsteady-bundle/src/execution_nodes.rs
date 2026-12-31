//! River node records of the `.x##` execution sidecar.
//!
//! HEC-RAS 7.0.2 stores the cross sections a lateral structure is attached to in
//! `Geometry/Structures/Default Weir Connectivity` of the plan HDF. HEC-RAS 6.6 does not write
//! that dataset. The same table is in the execution sidecar, in the lateral's `NODE` record of
//! `Section - River Reach Data`, as `(schematic node, station)` pairs in fixed 8-character
//! fields. The 6.6 rule set reads it there.

/// The `NODE` record type of a cross section.
const CROSS_SECTION: i32 = 1;
/// The `NODE` record type of a lateral structure.
const LATERAL: i32 = 6;
/// Characters per field of the numeric records.
const FIELD: usize = 8;

/// One `NODE` record. The schematic nodes of a plan are its storage areas, their connections and
/// pump stations, then the river nodes in the order of these records.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Node {
    kind: i32,
    /// Reach name (16-character field), as the sidecar prints it.
    pub reach: String,
    /// River station, as the sidecar prints it.
    pub station: String,
    /// Line index of the record's header.
    line: usize,
}

impl Node {
    /// Numeric `NODE` record type (`1` cross section, `2` culvert, `3` bridge, `4` multiple
    /// opening, `5` inline structure, `6` lateral structure, `7` ungaged Z-Q bound).
    pub fn kind(&self) -> i32 {
        self.kind
    }

    pub fn is_cross_section(&self) -> bool {
        self.kind == CROSS_SECTION
    }

    /// Zero-based line index of the `NODE` header line in the execution sidecar.
    pub fn line(&self) -> usize {
        self.line
    }
}

/// What a lateral record holds beyond the plan HDF.
#[derive(Debug, Clone, PartialEq)]
pub struct Lateral {
    /// `(schematic node, crest station)` of the attached cross sections, upstream first.
    pub headwater: Vec<(usize, f32)>,
    /// The same for a receiving reach; empty for a storage area or no receiver.
    pub tailwater: Vec<(usize, f32)>,
    /// The structure also diverts flow by a rating curve.
    pub diversion: Option<Diversion>,
}

/// A lateral structure's diversion rating curve.
#[derive(Debug, Clone, PartialEq)]
pub struct Diversion {
    /// The curve is entered against the river stage, not the river flow.
    pub by_stage: bool,
    /// Crest station of the diversion.
    pub station: f32,
    /// `[flow or stage, diverted flow]`, ascending.
    pub curve: Vec<[f32; 2]>,
}

/// The river node records of an execution sidecar, in schematic order.
#[derive(Debug, Clone)]
pub struct ExecutionNodes<'a> {
    lines: Vec<&'a str>,
    pub nodes: Vec<Node>,
    /// Schematic nodes before the first river node.
    before: usize,
}

fn field(line: &str, index: usize) -> &str {
    let start = index * FIELD;
    let end = (start + FIELD).min(line.len());
    line.get(start..end).unwrap_or("").trim()
}

impl<'a> ExecutionNodes<'a> {
    /// `schematic` is the plan's number of schematic nodes.
    pub fn parse(text: &'a str, schematic: usize) -> Result<Self, String> {
        let lines: Vec<&str> = text.lines().collect();
        let mut nodes = Vec::new();
        for (line, row) in lines.iter().enumerate() {
            let Some(rest) = row.strip_prefix("NODE") else {
                continue;
            };
            let kind = rest
                .get(..4)
                .and_then(|v| v.trim().parse().ok())
                .ok_or_else(|| format!("line {}: unreadable NODE type", line + 1))?;
            // The reach name takes 16 characters and the river station the next 8.
            let reach = row.get(8..24).unwrap_or("").trim().to_owned();
            let station = row.get(24..32).unwrap_or("").trim().to_owned();
            nodes.push(Node {
                kind,
                reach,
                station,
                line,
            });
        }
        let before = schematic.checked_sub(nodes.len()).ok_or_else(|| {
            format!(
                "{} NODE records for {schematic} schematic nodes",
                nodes.len()
            )
        })?;
        Ok(Self {
            lines,
            nodes,
            before,
        })
    }

    /// The position in [`Self::nodes`] of the one-based schematic node `number`.
    pub fn index(&self, number: usize) -> Option<usize> {
        number
            .checked_sub(self.before + 1)
            .filter(|&i| i < self.nodes.len())
    }

    /// The lateral structure at the one-based schematic node `number`.
    pub fn lateral(&self, number: usize) -> Result<Lateral, String> {
        let node = self
            .index(number)
            .map(|i| &self.nodes[i])
            .filter(|node| node.kind == LATERAL)
            .ok_or_else(|| format!("schematic node {number} is not a lateral structure"))?;
        let context = format!("lateral structure at line {}", node.line + 1);
        let row = |at: usize| {
            self.lines
                .get(at)
                .copied()
                .ok_or_else(|| format!("{context}: the record ends early"))
        };
        let logical = |line: &str, index: usize| match field(line, index) {
            "T" => Ok(true),
            "F" => Ok(false),
            other => Err(format!("{context}: expected T or F, found {other:?}")),
        };
        let count = |line: &str, index: usize| {
            field(line, index)
                .parse::<usize>()
                .map_err(|_| format!("{context}: unreadable count {:?}", field(line, index)))
        };
        // The weir line, with one more line when its seventh field is set; then the crest line.
        let mut at = node.line + 1;
        at += if field(row(at)?, 6) == "T" { 2 } else { 1 };
        at += 1;
        // A structure placed next to a bank station (positions 1 and 2) has one more line, a zero.
        let beside_a_bank = logical(row(at - 1)?, 7)?;
        let ends = row(at)?;
        let diverts = logical(ends, 4)? || logical(ends, 5)?;
        // Fields 7 and 8 place the inflow of a structure that ends at a cross section (field 2).
        if !logical(ends, 2)? && (count(ends, 7)? != 0 || count(ends, 8)? != 0) {
            return Err(format!("{context}: user-defined weir connectivity"));
        }
        let counts = [count(ends, 10)?, count(ends, 11)?];
        at += 1;
        if beside_a_bank {
            if row(at)?.trim() != "0" {
                return Err(format!("{context}: unreadable line {:?}", row(at)?));
            }
            at += 1;
        }
        let mut pairs = |count: usize| -> Result<Vec<(usize, f32)>, String> {
            let mut out = Vec::new();
            while out.len() < count {
                let line = row(at)?;
                at += 1;
                for slot in 0..(count - out.len()).min(5) {
                    let node = field(line, 2 * slot).parse().ok();
                    let station = field(line, 2 * slot + 1).parse().ok();
                    let pair = node
                        .zip(station.filter(|x: &f32| x.is_finite()))
                        .ok_or_else(|| format!("{context}: unreadable attachment {line:?}"))?;
                    out.push(pair);
                }
            }
            Ok(out)
        };
        let headwater = pairs(counts[0])?;
        let tailwater = pairs(counts[1])?;
        let diversion = diverts
            .then(|| self.diversion(at))
            .transpose()
            .map_err(|part| format!("{context}: diversion curve: {part}"))?;
        Ok(Lateral {
            headwater,
            tailwater,
            diversion,
        })
    }

    /// The diversion curve of the lateral record whose attachments end before line `from`. It is
    /// the last part of the record's gate section: the ordinate count, `T` for a curve against
    /// stage, the crest station, then five pairs to a line.
    fn diversion(&self, from: usize) -> Result<Diversion, &'static str> {
        let section = self.lines[from..]
            .iter()
            .take_while(|line| !line.starts_with("NODE"))
            .position(|line| line.trim() == "Section - Gate Data")
            .ok_or("missing")?;
        let mut at = from + section + 1;
        let head = self.lines.get(at).copied().ok_or("missing")?;
        let count = field(head, 0)
            .parse::<usize>()
            .ok()
            .filter(|&count| 2 <= count && count <= self.lines.len() * 5)
            .ok_or("unreadable ordinate count")?;
        let by_stage = match field(head, 1) {
            "T" => true,
            "F" => false,
            _ => return Err("it follows gates or culverts"),
        };
        let number = |line: &str, index: usize| {
            field(line, index)
                .parse::<f32>()
                .ok()
                .filter(|value| value.is_finite())
        };
        let station = number(head, 2).ok_or("unreadable station")?;
        let mut curve: Vec<[f32; 2]> = Vec::with_capacity(count);
        while curve.len() < count {
            at += 1;
            let line = self.lines.get(at).copied().ok_or("it ends early")?;
            for slot in 0..(count - curve.len()).min(5) {
                let pair = number(line, 2 * slot)
                    .zip(number(line, 2 * slot + 1))
                    .ok_or("unreadable ordinate")?;
                curve.push(pair.into());
            }
        }
        if curve.windows(2).any(|pair| pair[0][0] >= pair[1][0]) {
            return Err("its ordinates do not ascend");
        }
        Ok(Diversion {
            by_stage,
            station,
            curve,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The layout HEC-RAS 6.6 writes, with made-up names and numbers.
    const SIDECAR: &str = "\
HEC-RAS 6.6 September 2024
Section - River Reach Data
NODE   1Reach One       500.25    40.5    40.5    40.5       0
       1       F
NODE   6Reach One       450                                    0
       F     2.6     .98       F                       F       F       T       F
     2.6       2       T       3     200       F       0       F     .02
       T       3       F       0       F       F       F       0       0       T       2       0       F
       1    -150       361234.5678
       0      31     100      31
 3.4E+38
NODE   1Reach One       400       40.5    40.5    40.5       0
       1       F
NODE   6Reach One       350                                    0
       F     1.5     .98       F                       F       F       T       F
     1.5       2       F       4      25       F       0       F     .02
       F       0       F       0       T       T       F       0       0       T       1       0       F
       3     -25
       0      60     100    52.5
 3.4E+38
Section - Gate Data
       6       F      40
       0       0     100       5     250    22.5     400      40    1000     120
    2000     300
";

    #[test]
    fn lateral_attachments_come_from_fixed_width_fields() {
        let nodes = ExecutionNodes::parse(SIDECAR, 4).unwrap();
        let sections: Vec<_> = nodes
            .nodes
            .iter()
            .map(|n| (n.is_cross_section(), n.station.as_str()))
            .collect();
        let expected = [
            (true, "500.25"),
            (false, "450"),
            (true, "400"),
            (false, "350"),
        ];
        assert_eq!(sections, expected);
        // The second station fills its field, so no blank separates it from the node number.
        let lateral = nodes.lateral(2).unwrap();
        assert_eq!(lateral.headwater, [(1, -150.0), (3, 61234.56)]);
        assert!(lateral.tailwater.is_empty() && lateral.diversion.is_none());
        // Two storage areas come first in this plan's numbering.
        let shifted = ExecutionNodes::parse(SIDECAR, 6).unwrap();
        assert_eq!(shifted.lateral(4), Ok(lateral));
        assert_eq!([2, 3, 7].map(|n| shifted.index(n)), [None, Some(0), None]);
        assert!(ExecutionNodes::parse(SIDECAR, 3).is_err());
    }

    #[test]
    fn a_diversion_curve_is_read_after_the_attachments() {
        let nodes = ExecutionNodes::parse(SIDECAR, 4).unwrap();
        let curve = nodes.lateral(4).unwrap().diversion.unwrap();
        assert!(!curve.by_stage && curve.station == 40.0 && curve.curve.len() == 6);
        assert_eq!(
            [curve.curve[2], curve.curve[5]],
            [[250.0, 22.5], [2000.0, 300.0]]
        );
        let bad = SIDECAR.replace("     250    22.5", "      90    22.5");
        assert!(ExecutionNodes::parse(&bad, 4).unwrap().lateral(4).is_err());
        for not_a_lateral in [0, 1, 5] {
            assert!(nodes.lateral(not_a_lateral).is_err());
        }
    }
}
