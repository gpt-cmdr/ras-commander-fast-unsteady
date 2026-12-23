//! The graph file of `solve-dag`: its schema, and the checks that need no plan.

use fast_unsteady_2d::hydro::{LineKind, Transfer};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// The refusal key of a graph whose nodes feed each other.
pub const CYCLE: &str = "dag.cycle_unsupported";
/// The refusal key of an edge that names a node the graph does not have.
pub const UNKNOWN_NODE: &str = "dag.unknown_node";
/// The refusal key of an inflow line fed by several edges that do not all ask for their sum.
pub const DUPLICATE_TARGET: &str = "dag.duplicate_target";
/// The refusal key of an inflow line fed by edges with different transfer modes.
pub const MIXED_TRANSFER: &str = "dag.mixed_transfer";

/// A linked watershed.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Graph {
    /// The storms every node solves; one unnamed storm without any.
    #[serde(default)]
    pub storms: Vec<Storm>,
    pub nodes: BTreeMap<String, Node>,
    #[serde(default)]
    pub edges: Vec<Edge>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Storm {
    pub name: String,
    /// The `--rain-scale` of the storm's solves; without it each plan's rain is read unchanged.
    pub rain_scale: Option<f64>,
}

/// One sub-basin: a 2D plan.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Node {
    /// The plan HDF, relative to the graph file.
    pub plan: Option<PathBuf>,
    /// The plan HDF of a storm that has its own, by storm name.
    #[serde(default)]
    pub plans: BTreeMap<String, PathBuf>,
    /// The `--x` of the node's solves.
    pub x: Option<String>,
    /// `--allow-unqualified-feature` keys of this node's solves only.
    #[serde(default)]
    pub allow: Vec<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FromKind {
    #[default]
    Bc,
    Reference,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TransferMode {
    #[default]
    ExactF32Dss,
    F64Native,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Aggregate {
    Sum,
}

/// The flow of a line of one node that feeds an inflow line of another.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Edge {
    pub from: String,
    pub line: String,
    #[serde(default)]
    pub from_kind: FromKind,
    /// Needed when lines of several 2D areas of the plan have the name.
    pub from_area: Option<String>,
    pub to: String,
    pub to_line: String,
    pub to_area: Option<String>,
    #[serde(default = "one")]
    pub scale: f64,
    #[serde(default)]
    pub time_shift_seconds: i64,
    #[serde(default)]
    pub transfer: TransferMode,
    pub aggregate: Option<Aggregate>,
}

fn one() -> f64 {
    1.0
}

impl Edge {
    pub fn kind(&self) -> LineKind {
        match self.from_kind {
            FromKind::Bc => LineKind::Boundary,
            FromKind::Reference => LineKind::Reference,
        }
    }

    pub fn transfer(&self) -> Transfer {
        match self.transfer {
            TransferMode::ExactF32Dss => Transfer::ExactF32Dss,
            TransferMode::F64Native => Transfer::F64Native,
        }
    }

    pub fn name(&self) -> EdgeName {
        EdgeName {
            from: self.from.clone(),
            line: self.line.clone(),
            to: self.to.clone(),
            to_line: self.to_line.clone(),
        }
    }
}

/// An edge in a report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct EdgeName {
    pub from: String,
    pub line: String,
    pub to: String,
    pub to_line: String,
}

impl std::fmt::Display for EdgeName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self {
            from,
            line,
            to,
            to_line,
        } = self;
        write!(f, "{from} ({line}) -> {to} ({to_line})")
    }
}

/// One reason not to run a graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Refusal {
    pub key: String,
    pub detail: String,
    /// The nodes of a cycle, from one of them back to it.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub cycle: Vec<String>,
    pub edges: Vec<EdgeName>,
}

impl Refusal {
    pub fn new(key: &str, detail: String, edges: Vec<EdgeName>) -> Self {
        Self {
            key: key.to_owned(),
            detail,
            cycle: Vec::new(),
            edges,
        }
    }
}

/// A name that is also a file name.
fn check_name(what: &str, name: &str) -> Result<(), String> {
    let plain = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.');
    if name.is_empty() || name.starts_with('.') || !name.chars().all(plain) {
        return Err(format!(
            "{what} name {name:?}: use letters, digits, '_', '-' and '.', not starting with '.'"
        ));
    }
    Ok(())
}

impl Graph {
    /// Reads a `.toml` or `.json` graph.
    pub fn read(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("--graph: cannot read {}: {e}", path.display()))?;
        let format = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        let graph = match format.to_ascii_lowercase().as_str() {
            "toml" => Self::from_toml(&text),
            "json" => Self::from_json(&text),
            _ => Err("the graph file must end in .toml or .json".into()),
        };
        graph.map_err(|e| format!("--graph {}: {e}", path.display()))
    }

    pub fn from_toml(text: &str) -> Result<Self, String> {
        toml::from_str(text)
            .map_err(|e| e.to_string())
            .and_then(Self::checked)
    }

    pub fn from_json(text: &str) -> Result<Self, String> {
        serde_json::from_str(text)
            .map_err(|e| e.to_string())
            .and_then(Self::checked)
    }

    /// The checks of one entry at a time.
    fn checked(self) -> Result<Self, String> {
        if self.nodes.is_empty() {
            return Err("the graph has no nodes".into());
        }
        let mut storms = BTreeSet::new();
        for storm in &self.storms {
            check_name("storm", &storm.name)?;
            if !storms.insert(storm.name.as_str()) {
                return Err(format!("two storms are named {:?}", storm.name));
            }
            if storm
                .rain_scale
                .is_some_and(|x| !(x.is_finite() && x > 0.0))
            {
                return Err(format!(
                    "storm {:?}: rain_scale is not a finite positive number",
                    storm.name
                ));
            }
        }
        for (name, node) in &self.nodes {
            check_name("node", name)?;
            if let Some(storm) = node.plans.keys().find(|s| !storms.contains(s.as_str())) {
                return Err(format!("node {name:?}: no storm is named {storm:?}"));
            }
            let covered = !storms.is_empty() && storms.iter().all(|s| node.plans.contains_key(*s));
            if node.plan.is_none() && !covered {
                return Err(format!(
                    "node {name:?} needs a plan, or one in plans for every storm"
                ));
            }
        }
        for edge in &self.edges {
            if !edge.scale.is_finite() || edge.scale == 0.0 {
                return Err(format!(
                    "edge {}: scale must be finite and not zero",
                    edge.name()
                ));
            }
        }
        Ok(self)
    }

    /// The node names, upstream before downstream, or why the graph has no such order.
    pub fn order(&self) -> Result<Vec<&str>, Vec<Refusal>> {
        let unknown: Vec<_> = self
            .edges
            .iter()
            .filter_map(|edge| {
                let name = [&edge.from, &edge.to]
                    .into_iter()
                    .find(|name| !self.nodes.contains_key(*name))?;
                Some(Refusal::new(
                    UNKNOWN_NODE,
                    format!("the graph has no node {name:?}"),
                    vec![edge.name()],
                ))
            })
            .collect();
        if !unknown.is_empty() {
            return Err(unknown);
        }
        let mut left: BTreeSet<&str> = self.nodes.keys().map(String::as_str).collect();
        let mut order = Vec::with_capacity(left.len());
        let mut cycles = Vec::new();
        while !left.is_empty() {
            let ready: Vec<&str> = left
                .iter()
                .copied()
                .filter(|node| !self.upstream(node).any(|edge| left.contains(&*edge.from)))
                .collect();
            if ready.is_empty() {
                let cycle = self.find_cycle(&left);
                for edge in &cycle {
                    left.remove(edge.from.as_str());
                }
                cycles.push(cycle_refusal(&cycle));
                continue;
            }
            for node in ready {
                left.remove(node);
                order.push(node);
            }
        }
        if cycles.is_empty() {
            Ok(order)
        } else {
            Err(cycles)
        }
    }

    fn upstream<'a>(&'a self, node: &'a str) -> impl Iterator<Item = &'a Edge> {
        self.edges.iter().filter(move |edge| edge.to == node)
    }

    /// The edges of one cycle among `left`, in flow order. Every node of `left` has an upstream
    /// node in it, so a walk upstream comes back to a node it has passed.
    fn find_cycle<'a>(&'a self, left: &BTreeSet<&'a str>) -> Vec<&'a Edge> {
        let mut node = *left.first().expect("a cycle has nodes");
        let mut passed = vec![node];
        let mut walk: Vec<&Edge> = Vec::new();
        loop {
            let edge = self
                .upstream(node)
                .find(|edge| left.contains(&*edge.from))
                .expect("every node left is fed by another");
            walk.push(edge);
            node = &edge.from;
            if let Some(start) = passed.iter().position(|&n| n == node) {
                let mut cycle = walk.split_off(start);
                cycle.reverse();
                return cycle;
            }
            passed.push(node);
        }
    }

    /// The edges of each inflow line that has any, by node and line, in the order of the file.
    /// Refuses lines whose edges do not say how they combine.
    pub fn targets(&self) -> Result<Vec<Vec<&Edge>>, Vec<Refusal>> {
        let mut targets: BTreeMap<(&str, Option<&str>, &str), Vec<&Edge>> = BTreeMap::new();
        for edge in &self.edges {
            targets
                .entry((&edge.to, edge.to_area.as_deref(), &edge.to_line))
                .or_default()
                .push(edge);
        }
        let mut refusals = Vec::new();
        for edges in targets.values().filter(|edges| edges.len() > 1) {
            let names = || edges.iter().map(|e| e.name()).collect();
            let line = format!("{:?} of node {:?}", edges[0].to_line, edges[0].to);
            if edges.iter().any(|e| e.aggregate != Some(Aggregate::Sum)) {
                refusals.push(Refusal::new(
                    DUPLICATE_TARGET,
                    format!(
                        "{} edges feed {line}; give each of them aggregate = \"sum\" to add their \
                         flows",
                        edges.len()
                    ),
                    names(),
                ));
            }
            if edges.iter().any(|e| e.transfer != edges[0].transfer) {
                refusals.push(Refusal::new(
                    MIXED_TRANSFER,
                    format!("the edges that feed {line} have different transfer modes"),
                    names(),
                ));
            }
        }
        if refusals.is_empty() {
            Ok(targets.into_values().collect())
        } else {
            Err(refusals)
        }
    }
}

fn cycle_refusal(cycle: &[&Edge]) -> Refusal {
    let edges: Vec<EdgeName> = cycle.iter().map(|edge| edge.name()).collect();
    let listed: Vec<String> = edges.iter().map(EdgeName::to_string).collect();
    let mut nodes: Vec<String> = edges.iter().map(|edge| edge.from.clone()).collect();
    nodes.push(edges[0].from.clone());
    Refusal {
        key: CYCLE.to_owned(),
        detail: format!(
            "the graph has a cycle: {}. Each of these models needs the flow of another at the same \
             time, which one pass over the graph cannot give; join them in one model or drop one \
             of the edges",
            listed.join(", ")
        ),
        cycle: nodes,
        edges,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TREE: &str = r#"
        [[storms]]
        name = "design"

        [[storms]]
        name = "extreme"
        rain_scale = 1.5

        [nodes.west]
        plan = "west.p01.tmp.hdf"
        allow = ["event.2d_rainfall"]

        [nodes.east]
        plans = { design = "east.p01.tmp.hdf", extreme = "east.p02.tmp.hdf" }

        [nodes.south]
        plan = "south.p01.tmp.hdf"
        x = "x02"

        [[edges]]
        from = "west"
        line = "Out"
        to = "south"
        to_line = "In"
        aggregate = "sum"

        [[edges]]
        from = "east"
        line = "Gauge"
        from_kind = "reference"
        to = "south"
        to_line = "In"
        scale = 0.5
        time_shift_seconds = 1800
        transfer = "exact_f32_dss"
        aggregate = "sum"
    "#;

    /// A graph of edges `a>b`, all between lines `Out` and `In`.
    fn edges(list: &[&str]) -> Graph {
        let mut nodes = BTreeSet::new();
        let mut text = String::new();
        for edge in list {
            let (from, to) = edge.split_once('>').unwrap();
            nodes.extend([from, to]);
            text += &format!(
                "[[edges]]\nfrom = \"{from}\"\nline = \"Out\"\nto = \"{to}\"\nto_line = \"In-{from}\"\n"
            );
        }
        for node in nodes {
            text += &format!("[nodes.{node}]\nplan = \"{node}.hdf\"\n");
        }
        Graph::from_toml(&text).unwrap()
    }

    #[test]
    fn toml_and_json_say_the_same() {
        let toml = Graph::from_toml(TREE).unwrap();
        let json = Graph::from_json(
            r#"{
              "storms": [{"name": "design"}, {"name": "extreme", "rain_scale": 1.5}],
              "nodes": {
                "west": {"plan": "west.p01.tmp.hdf", "allow": ["event.2d_rainfall"]},
                "east": {"plans": {"design": "east.p01.tmp.hdf", "extreme": "east.p02.tmp.hdf"}},
                "south": {"plan": "south.p01.tmp.hdf", "x": "x02"}
              },
              "edges": [
                {"from": "west", "line": "Out", "to": "south", "to_line": "In", "aggregate": "sum"},
                {"from": "east", "line": "Gauge", "from_kind": "reference", "to": "south",
                 "to_line": "In", "scale": 0.5, "time_shift_seconds": 1800, "aggregate": "sum"}
              ]
            }"#,
        )
        .unwrap();
        assert_eq!(toml, json);
        assert_eq!(toml.order().unwrap(), ["east", "west", "south"]);
        let targets = toml.targets().unwrap();
        assert_eq!(targets.len(), 1);
        assert_eq!(targets[0].len(), 2);
        assert_eq!(targets[0][0].from, "west", "file order");
        assert_eq!(targets[0][1].kind(), LineKind::Reference);
    }

    #[test]
    fn malformed_graphs_are_errors() {
        for (bad, why) in [
            ("", "nodes"),
            ("[nodes]", "no nodes"),
            ("[nodes.a]", "needs a plan"),
            ("[nodes.a]\nplan = \"p\"\nplam = 1", "plam"),
            ("[nodes.\"a/b\"]\nplan = \"p\"", "name"),
            ("[nodes.\"..\"]\nplan = \"p\"", "name"),
            ("[nodes.a]\nplan = \"p\"\nplans = { x = \"q\" }", "no storm"),
            (
                "[[storms]]\nname = \"s\"\nrain_scale = 0.0\n[nodes.a]\nplan = \"p\"",
                "rain_scale",
            ),
            (
                "[[storms]]\nname = \"s\"\n[[storms]]\nname = \"s\"\n[nodes.a]\nplan = \"p\"",
                "two storms",
            ),
        ] {
            let error = Graph::from_toml(bad).unwrap_err();
            assert!(error.contains(why), "{bad:?}: {error}");
        }
        let zero = TREE.replace("scale = 0.5", "scale = 0");
        assert!(Graph::from_toml(&zero).unwrap_err().contains("scale"));
        let mean = TREE.replace("aggregate = \"sum\"", "aggregate = \"mean\"");
        assert!(Graph::from_toml(&mean).is_err());
    }

    #[test]
    fn upstream_comes_first() {
        assert_eq!(edges(&["c>b", "b>a"]).order().unwrap(), ["c", "b", "a"]);
        let tree = edges(&["n6>n5", "n4>n3", "n5>n1", "n3>n1", "n2>n1"]);
        let order = tree.order().unwrap();
        let at = |name: &str| order.iter().position(|n| *n == name).unwrap();
        for edge in &tree.edges {
            assert!(at(&edge.from) < at(&edge.to), "{}", edge.name());
        }
    }

    /// Two models, east and west, feed each other.
    #[test]
    fn a_cycle_is_refused_by_name() {
        let graph = edges(&["hills>east", "east>west", "west>east", "west>coast"]);
        let refusals = graph.order().unwrap_err();
        assert_eq!(refusals.len(), 1);
        let refusal = &refusals[0];
        assert_eq!(refusal.key, CYCLE);
        assert_eq!(refusal.cycle.first(), refusal.cycle.last());
        assert_eq!(refusal.cycle.len(), 3);
        let mut listed: Vec<_> = refusal
            .edges
            .iter()
            .map(|e| (e.from.as_str(), e.to.as_str()))
            .collect();
        listed.sort_unstable();
        assert_eq!(listed, [("east", "west"), ("west", "east")]);
        assert!(refusal.detail.contains("east (Out) -> west (In-east)"));
    }

    #[test]
    fn every_separate_cycle_is_listed() {
        let own = edges(&["a>a"]).order().unwrap_err();
        assert_eq!(own[0].cycle, ["a", "a"]);
        let two = edges(&["a>b", "b>a", "c>d", "d>e", "e>c", "e>f"]);
        let refusals = two.order().unwrap_err();
        assert_eq!(refusals.len(), 2);
        assert_eq!(refusals[1].edges.len(), 3);
        for pair in refusals[1].edges.windows(2) {
            assert_eq!(pair[0].to, pair[1].from, "in flow order");
        }
    }

    #[test]
    fn unknown_nodes_and_unmarked_sums_are_refused() {
        let mut graph = Graph::from_toml(TREE).unwrap();
        graph.edges[0].aggregate = None;
        assert_eq!(graph.targets().unwrap_err()[0].key, DUPLICATE_TARGET);
        graph.edges[0].aggregate = Some(Aggregate::Sum);
        graph.edges[0].transfer = TransferMode::F64Native;
        assert_eq!(graph.targets().unwrap_err()[0].key, MIXED_TRANSFER);
        graph.edges[0].from = "north".into();
        let unknown = graph.order().unwrap_err();
        assert_eq!(unknown[0].key, UNKNOWN_NODE);
        assert!(unknown[0].detail.contains("north"));
    }
}
