//! Inline structure and gate group datasets.

use super::{ResultsTree, UNSTEADY, variable_unit};
use crate::time::{Instant, stamp};
use fast_unsteady_h5::Attr;
use fast_unsteady_h5::build::{attr_f32, attr_str, attr_str_array, f32_dataset, string_dataset};

/// When a structure breach started.
#[derive(Debug, Clone)]
pub struct BreachStart {
    stamp: String,
    days: f32,
}

impl BreachStart {
    /// A breach `seconds` after the simulation `start`.
    pub fn new(start: Instant, seconds: f64) -> Self {
        Self {
            stamp: stamp(start + seconds as i64),
            days: (seconds / 86_400.0) as f32,
        }
    }

    pub(super) fn attrs(&self) -> [Attr; 2] {
        [
            attr_f32("Breach at Time (Days)", self.days),
            attr_str("Breach at", &self.stamp),
        ]
    }
}

/// The breach of an inline structure. Each of the three output blocks has six columns, and a
/// seventh with the pipe top for a piping failure.
#[derive(Debug, Clone)]
pub struct InlineBreachSeries<'a> {
    pub piping: bool,
    pub blocks: [&'a [f32]; 3],
    pub start: Option<BreachStart>,
}

#[derive(Debug, Clone)]
pub struct InlineSeries<'a> {
    pub schematic_node: usize,
    pub label: &'a str,
    pub includes_total_gate: bool,
    /// The fifth `Structure Variables` column is `Total Culvert Flow` (a structure with culvert
    /// groups and no gate total).
    pub includes_total_culvert: bool,
    pub rules: Option<RuleSeries<'a>>,
    /// Base Output, DSS Hydrograph Output and DSS Profile Output.
    pub blocks: [&'a [f32]; 3],
    /// Gate group name and its three blocks' interleaved flow and opening.
    pub gates: Vec<(&'a str, [&'a [f32]; 3])>,
    /// Culvert group name and its three blocks' `Culvert Flow`.
    pub culverts: Vec<(&'a str, [&'a [f32]; 3])>,
    pub breach: Option<InlineBreachSeries<'a>>,
}

/// Rule values and execution state sampled at the base-output cadence.
#[derive(Debug, Clone)]
pub struct RuleSeries<'a> {
    pub descriptions: &'a [String],
    pub samples: &'a [f32],
}

pub(super) fn write(t: &mut ResultsTree, s: &InlineSeries, dss: bool) -> Result<(), String> {
    let names = ["Base Output", "DSS Hydrograph Output", "DSS Profile Output"];
    let count = if dss { names.len() } else { 1 };
    if s.includes_total_gate && s.includes_total_culvert {
        return Err(format!(
            "{}: a gate total beside a culvert total has no HEC-RAS layout",
            s.label
        ));
    }
    let fifth = if s.includes_total_culvert {
        ("Total Culvert Flow", "cfs")
    } else {
        ("Total Gate Flow", "cfs")
    };
    let columns = [
        ("Total Flow", "cfs"),
        ("Stage HW", "ft"),
        ("Stage TW", "ft"),
        ("Weir Flow", "cfs"),
        fifth,
    ];
    let width = if s.includes_total_gate || s.includes_total_culvert {
        5
    } else {
        4
    };
    for (block, name) in names[..count].iter().enumerate() {
        let data = s.blocks[block];
        if !data.len().is_multiple_of(width) {
            return Err(format!("invalid inline data shape for {}", s.label));
        }
        let parent = format!(
            "{UNSTEADY}/Output/Output Blocks/{name}/Unsteady Time Series/Inline Structures"
        );
        t.group(&parent, Vec::new());
        let root = format!("{parent}/{}", s.label);
        t.group(&root, Vec::new());
        let rows = data.len() / width;
        t.datasets.push(f32_dataset(
            &format!("{root}/Structure Variables"),
            &[rows as u64, width as u64],
            data,
            vec![variable_unit(&columns[..width])],
        ));
        if let Some(breach) = &s.breach {
            let data = breach.blocks[block];
            let columns = [
                ("Bottom-Width", "ft"),
                ("Bottom-Elevation", "ft"),
                ("Left Side Slope", "feet/feet"),
                ("Right Side Slope", "feet/feet"),
                ("Breach Flow", "cfs"),
                ("Breach Velocity", "ft/s"),
                ("Top-Elevation", "ft"),
            ];
            let width = if breach.piping { 7 } else { 6 };
            if data.len() != rows * width {
                return Err(format!("invalid breach data shape for {}", s.label));
            }
            let mut attrs = vec![variable_unit(&columns[..width])];
            attrs.extend(breach.start.iter().flat_map(BreachStart::attrs));
            t.datasets.push(f32_dataset(
                &format!("{root}/Breaching Variables"),
                &[rows as u64, width as u64],
                data,
                attrs,
            ));
        }
        if !s.culverts.is_empty() {
            let root = format!("{root}/Culvert Groups");
            t.group(&root, Vec::new());
            for (name, blocks) in &s.culverts {
                let data = blocks[block];
                if data.len() != rows {
                    return Err(format!("invalid culvert group data shape for {name}"));
                }
                t.datasets.push(f32_dataset(
                    &format!("{root}/{name}"),
                    &[rows as u64, 1],
                    data,
                    vec![variable_unit(&[("Culvert Flow", "cfs")])],
                ));
            }
        }
        let root = format!("{root}/Gate Groups");
        t.group(&root, Vec::new());
        for (name, blocks) in &s.gates {
            let data = blocks[block];
            if data.len() != rows * 2 {
                return Err(format!("invalid gate group data shape for {name}"));
            }
            t.datasets.push(f32_dataset(
                &format!("{root}/{name}"),
                &[rows as u64, 2],
                data,
                vec![variable_unit(&[
                    ("Gate Flow", "cfs"),
                    ("Gate Opening", "ft"),
                ])],
            ));
        }
    }
    if let Some(rules) = &s.rules {
        write_rules(t, s.label, rules, s.blocks[0].len() / width)?;
    }
    Ok(())
}

pub(super) fn write_rules(
    t: &mut ResultsTree,
    label: &str,
    s: &RuleSeries,
    rows: usize,
) -> Result<(), String> {
    let operations = s.descriptions.len();
    if operations == 0 || s.samples.len() != rows * operations * 8 {
        return Err(format!("invalid rule operation data shape for {label}"));
    }
    let parent =
        format!("{UNSTEADY}/Output/Output Blocks/Base Output/Unsteady Time Series/Rule Sets");
    if !t.groups.iter().any(|(name, _)| name == &parent) {
        t.group(&parent, Vec::new());
    }
    let root = format!("{parent}/{label}");
    t.group(&root, Vec::new());
    t.datasets.push(string_dataset(
        &format!("{root}/Rule Descriptions"),
        64,
        s.descriptions,
        false,
    ));
    let variables = [
        "Rule Operation Value",
        "Real Value of Rule, or for Logical Rules, 1 = True, -1 = False",
        "Rule Operation Value Final (if changed by another rule)",
        "Real Value of Rule, or for Logical Rules, 1 = True, -1 = False",
        "Did Rule execute this time step?",
        "1 = Yes, -1 = No",
        "Was this Rule Operation Value changed by another Rule Operation?",
        "Positive = Yes (= Row pointer of rule causing change), -1 = No",
        "Value, if any, of Expression 1",
        "",
        "Value, if any, of Expression 2",
        "",
        "Value, if any, of Expression 3",
        "",
        "Value, if any, of Expression 4",
        "",
    ];
    t.datasets.push(f32_dataset(
        &format!("{root}/Rule Operations"),
        &[rows as u64, operations as u64, 8],
        s.samples,
        vec![
            attr_str_array(
                "Dimension",
                32,
                &[3],
                &["Time", "Rule Operations", "Rule Output Variables"],
            ),
            attr_str_array("Rule Output Variables", 64, &[8, 2], &variables),
        ],
    ));
    Ok(())
}
