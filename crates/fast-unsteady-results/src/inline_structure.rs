//! Inline structure and gate group datasets.

use super::{ResultsTree, UNSTEADY, variable_unit};
use fast_unsteady_h5::build::{attr_str_array, f32_dataset, string_dataset};

#[derive(Debug, Clone)]
pub struct InlineSeries<'a> {
    pub schematic_node: usize,
    pub label: &'a str,
    pub includes_total_gate: bool,
    pub rules: Option<RuleSeries<'a>>,
    /// Base Output, DSS Hydrograph Output and DSS Profile Output.
    pub blocks: [&'a [f32]; 3],
    /// Gate group name and its three blocks' interleaved flow and opening.
    pub gates: Vec<(&'a str, [&'a [f32]; 3])>,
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
    let columns = [
        ("Total Flow", "cfs"),
        ("Stage HW", "ft"),
        ("Stage TW", "ft"),
        ("Weir Flow", "cfs"),
        ("Total Gate Flow", "cfs"),
    ];
    let width = if s.includes_total_gate { 5 } else { 4 };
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
