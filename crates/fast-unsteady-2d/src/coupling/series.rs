//! Storage inflow and prescribed gate openings from the execution boundary sidecar.

use fast_unsteady_bundle::ruleset::RuleSet;

/// The paired fixed fields and right-anchored interpolation follow the P2 sidecar readers.
#[derive(Debug)]
pub(crate) struct Series(Vec<[f32; 2]>);

impl Series {
    /// A schedule that holds one value (unit tests).
    #[cfg(test)]
    pub(crate) fn constant(value: f32) -> Self {
        Self(vec![[0.0, value], [1.0e6, value]])
    }

    pub(super) fn storage_inflows(sidecar: &str, pool: &str) -> Result<Vec<Self>, String> {
        let marker = format!("Lateral Inflow Time Series - SA: {pool} BCLine:");
        let mut lines = sidecar.lines();
        let mut series = Vec::new();
        while lines.by_ref().any(|line| line.starts_with(&marker)) {
            let count = count(lines.next())?;
            series.push(Self::read(&mut lines, count)?);
        }
        Ok(series)
    }

    pub(crate) fn gate(
        sidecar: &str,
        node: usize,
        name: &str,
        ruleset: RuleSet,
    ) -> Result<Self, String> {
        const HEADER: &str = "Number of Gate Groups and Internal Boundaries with Gates";
        let mut lines = sidecar.lines();
        if !lines.by_ref().any(|line| line.trim() == HEADER) {
            return Err("execution boundary sidecar has no gate schedule".into());
        }
        let counts = fields::<4>(lines.next())?;
        if counts[0] != "1" || counts[2..] != ["1", "0"] {
            return Err("the storage connection requires one prescribed gate group".into());
        }
        let starts = lines
            .next()
            .is_some_and(|line| line.starts_with("Time Series of Gate Opening Data for:"));
        let control = fields::<5>(lines.next())?;
        let gate = lines
            .next()
            .and_then(|line| line.strip_prefix("Gate:"))
            .map(str::trim);
        if !starts
            || control[0].parse::<usize>().ok() != Some(node)
            || control[1..] != ["1", "T", "F", "F"]
            || gate != Some(name)
        {
            return Err("prescribed gate schedule does not match its structure group".into());
        }
        let n = count(lines.next())?;
        let header_count = counts[1].parse::<usize>().ok();
        let count_ok = match ruleset {
            // HEC-RAS 6.6 writes 0 in the header ordinate-count slot for SA/2D connection gate
            // schedules and carries the series length only on the per-gate count line (`read_gate_ts_`).
            RuleSet::Hecras66 => header_count == Some(0) || header_count == Some(n),
            RuleSet::Hecras70 => header_count == Some(n),
        };
        if !count_ok {
            return Err("gate ordinate counts disagree".into());
        }
        let series = Self::read(&mut lines, n)?;
        if series.0.iter().any(|&[_, v]| v < 0.0) {
            return Err("gate opening must be nonnegative".into());
        }
        Ok(series)
    }

    fn read<'a>(lines: &mut impl Iterator<Item = &'a str>, count: usize) -> Result<Self, String> {
        let mut pairs: Vec<[f32; 2]> = Vec::new();
        while pairs.len() < count {
            let line = lines
                .next()
                .ok_or("missing execution boundary series row")?;
            let (parts, remainder) = line.as_bytes().as_chunks::<16>();
            if parts.is_empty() || !remainder.is_empty() || parts.len() > count - pairs.len() {
                return Err("invalid fixed-width execution boundary series".into());
            }
            for part in parts {
                let parse = |s| std::str::from_utf8(s).ok()?.trim().parse::<f32>().ok();
                let hour = parse(&part[..8]).ok_or("invalid execution boundary time")?;
                let value = parse(&part[8..]).ok_or("invalid execution boundary value")?;
                if !hour.is_finite()
                    || !value.is_finite()
                    || pairs.last().is_some_and(|p| hour <= p[0])
                {
                    return Err(
                        "execution boundary series must be finite and strictly increasing".into(),
                    );
                }
                pairs.push([hour, value]);
            }
        }
        Ok(Self(pairs))
    }

    pub(crate) fn at(&self, hour: f32) -> f32 {
        let hi = self.0.partition_point(|&[x, _]| x < hour);
        if hi == 0 {
            return self.0[0][1];
        }
        let Some(&[right, value]) = self.0.get(hi) else {
            return self.0[hi - 1][1];
        };
        let [left, before] = self.0[hi - 1];
        (value - before) * (right - hour) / (left - right) + value
    }
}

fn count(line: Option<&str>) -> Result<usize, String> {
    line.and_then(|line| line.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .ok_or_else(|| "invalid execution boundary series length".into())
}

fn fields<const N: usize>(line: Option<&str>) -> Result<[&str; N], String> {
    line.ok_or("missing execution boundary controls")?
        .split_whitespace()
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| "invalid execution boundary controls".into())
}

#[cfg(test)]
mod tests {
    use super::Series;
    use fast_unsteady_bundle::ruleset::RuleSet;

    #[test]
    fn gate_header_zero_ordinate_count_admitted_only_under_hecras66() {
        let b66 = "\
Number of Gate Groups and Internal Boundaries with Gates
       1       0       1       0
Time Series of Gate Opening Data for:Dam             
       3       1       T       F       F
Gate:Gate #1     
       2
       0       2       1       3
";
        let s = Series::gate(b66, 3, "Gate #1", RuleSet::Hecras66).unwrap();
        assert_eq!(s.at(0.0), 2.0);
        assert_eq!(s.at(1.0), 3.0);
        let err = Series::gate(b66, 3, "Gate #1", RuleSet::Hecras70).unwrap_err();
        assert_eq!(err, "gate ordinate counts disagree");
    }
}
