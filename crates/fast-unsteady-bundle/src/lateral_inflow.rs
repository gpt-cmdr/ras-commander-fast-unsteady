//! Inline lateral-inflow records from the preprocessed boundary sidecar.

use std::path::Path;

const HEADER: &str = "Lateral Inflows, Ungaged Lateral Inflows, Outlet TS, and Observed DSS";

#[derive(Debug)]
pub struct LateralInflow {
    /// One-based upstream cross-section index from the preprocessor.
    pub first: usize,
    /// One-based downstream endpoint for a uniform inflow.
    pub end: Option<usize>,
    /// Name of an isolated storage area when the hydrograph applies to a pool.
    pub storage_area: Option<String>,
    /// (Hours from simulation start, total cfs), in sidecar order.
    pub ordinates: Vec<(f32, f32)>,
    /// Critical-boundary change threshold (cfs) that requests time slicing, when finite.
    pub critical: Option<f32>,
}

const UPSTREAM: &str = "Upstream Flow Hydrograph - ";

/// Critical limit cards of the upstream flow hydrographs in the boundary sidecar, keyed by the
/// location suffix of the record title (`River: ...  Reach: ...  RS: ...`). The card, not the
/// plan HDF `Critical Flow` attribute, carries the critical flag: a disabled boundary has
/// ` 3.4E+38` even when a threshold is authored. `None` marks a disabled card.
pub fn upstream_critical_cards(path: &Path) -> Result<Vec<(String, Option<f32>)>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse_upstream_cards(&String::from_utf8_lossy(&bytes))
}

fn parse_upstream_cards(text: &str) -> Result<Vec<(String, Option<f32>)>, String> {
    let mut out = Vec::new();
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        let Some(location) = line.strip_prefix(UPSTREAM) else {
            continue;
        };
        let n: usize = lines
            .next()
            .and_then(|l| l.trim().parse().ok())
            .ok_or("invalid upstream flow hydrograph length")?;
        let mut seen = 0;
        while seen < n {
            let l = lines.next().ok_or("truncated upstream flow hydrograph")?;
            seen += l.len() / 16;
        }
        let limit: f32 = lines
            .next()
            .and_then(|l| l.trim().parse().ok())
            .ok_or("invalid upstream flow hydrograph limit")?;
        let critical = if limit == 3.4e38 {
            None
        } else if limit.is_finite() && limit > 0.0 {
            Some(limit)
        } else {
            return Err(format!("invalid upstream flow critical threshold {limit}"));
        };
        out.push((location.trim_end().to_owned(), critical));
    }
    Ok(out)
}

pub fn read(path: &Path) -> Result<Vec<LateralInflow>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let text = String::from_utf8_lossy(&bytes);
    parse(&text)
}

fn parse(text: &str) -> Result<Vec<LateralInflow>, String> {
    let mut lines = text.lines().skip_while(|l| l.trim() != HEADER);
    if lines.next().is_none() {
        return Ok(Vec::new());
    }
    let mut next = || {
        lines
            .next()
            .ok_or_else(|| "truncated lateral-inflow block".to_string())
    };
    let counts = next()?
        .split_whitespace()
        .map(str::parse::<usize>)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| "invalid lateral-inflow counts")?;
    let [count, ungaged, outlet, _observed] = counts.as_slice() else {
        return Err("invalid lateral-inflow count record".into());
    };
    if *ungaged != 0 || *outlet != 0 {
        return Err(
            "ungaged lateral inflows and outlet time series require separate support".into(),
        );
    }
    let mut inflows = Vec::new();
    for _ in 0..*count {
        let header = next()?;
        let fields: Vec<_> = header.split_whitespace().collect();
        let &[first, end, uniform, "F", "F"] = fields.as_slice() else {
            return Err(format!("unsupported lateral-inflow record {header:?}"));
        };
        let first = first.parse().map_err(|_| "invalid lateral-inflow node")?;
        let end = match (uniform, end) {
            // The preprocessor offsets the unused end field by the number of pools.
            ("F", end) if end.parse::<usize>().is_ok() => None,
            ("T", end) => Some(
                end.parse()
                    .map_err(|_| "invalid uniform lateral endpoint")?,
            ),
            _ => return Err(format!("unsupported lateral-inflow range {header:?}")),
        };
        let title = next()?.trim_start();
        let prefix = if end.is_some() {
            "Uniform Lateral Inflow Time Series"
        } else {
            "Lateral Inflow Time Series"
        };
        if !title.starts_with(prefix) {
            return Err(format!("unsupported lateral-inflow type {title:?}"));
        }
        let storage_area = title
            .strip_prefix("Lateral Inflow Time Series - SA: ")
            .map(str::trim)
            .map(str::to_owned);
        let n: usize = next()?
            .trim()
            .parse()
            .map_err(|_| "invalid lateral-inflow length")?;
        if n < 2 {
            return Err("lateral-inflow series needs at least two ordinates".into());
        }
        let mut ordinates = Vec::new();
        while ordinates.len() < n {
            let line = next()?;
            let (pairs, remainder) = line.as_bytes().as_chunks::<16>();
            if !line.is_ascii() || !remainder.is_empty() {
                return Err("invalid lateral-inflow ordinate record".into());
            }
            for pair in pairs {
                let parse = |field| {
                    std::str::from_utf8(field)
                        .ok()
                        .and_then(|s| s.trim().parse::<f32>().ok())
                        .filter(|v| v.is_finite())
                        .ok_or_else(|| "invalid lateral-inflow ordinate".to_string())
                };
                let t = parse(&pair[..8])?;
                let q = parse(&pair[8..])?;
                if ordinates.last().is_some_and(|&(prev, _)| t <= prev) {
                    return Err("lateral-inflow times must increase strictly".into());
                }
                ordinates.push((t, q));
            }
        }
        if ordinates.len() != n {
            return Err("lateral-inflow count does not match its ordinates".into());
        }
        let limit: f32 = next()?
            .trim()
            .parse()
            .map_err(|_| "invalid lateral-inflow limit")?;
        // The finite card is a critical-boundary time-slicing threshold; 3.4e38 disables it.
        let critical = if limit == 3.4e38 {
            None
        } else if limit.is_finite() && limit > 0.0 {
            Some(limit)
        } else {
            return Err(format!("invalid lateral-inflow critical threshold {limit}"));
        };
        inflows.push(LateralInflow {
            first,
            end,
            storage_area,
            ordinates,
            critical,
        });
    }
    Ok(inflows)
}

#[cfg(test)]
mod tests {
    use super::{HEADER, parse, parse_upstream_cards};

    #[test]
    fn reads_upstream_critical_cards() {
        let text = "Upstream Flow Hydrograph - River: R  Reach: L  RS: 12
       6
       0    1311      .1    1311      .2    1311      .3    1311      .4    1311
      .5    1311
 3.4E+38
Upstream Flow Hydrograph - River: R  Reach: L  RS: 9
       2
       0      10      .1      20
     500
";
        let cards = parse_upstream_cards(text).unwrap();
        assert_eq!(cards[0], ("River: R  Reach: L  RS: 12".to_owned(), None));
        assert_eq!(
            cards[1],
            ("River: R  Reach: L  RS: 9".to_owned(), Some(500.0))
        );
    }

    #[test]
    fn reads_the_critical_threshold_of_a_variable_hydrograph() {
        let input = |limit| {
            format!(
                "{HEADER}
1 0 0 0
2 3 F F F
Lateral Inflow Time Series
2
{:8}{:8}{:8}{:8}
{limit}
",
                0, 380, 1, 480
            )
        };
        let inflows = parse(&input("500")).unwrap();
        assert_eq!(inflows[0].ordinates, [(0.0, 380.0), (1.0, 480.0)]);
        assert_eq!(inflows[0].critical, Some(500.0));
        assert_eq!(parse(&input("3.4E+38")).unwrap()[0].critical, None);
        assert!(parse(&input("-1")).is_err());
    }
}
