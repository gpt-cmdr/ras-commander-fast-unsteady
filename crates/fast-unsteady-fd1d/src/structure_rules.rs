//! Compiled inline, lateral and pump-station rules from the unsteady boundary sidecar.

use crate::Refusal;
use crate::structure_input::SectionIndex;
use fast_unsteady_results::time::{Instant, civil_from_days};
use std::collections::BTreeMap;

const HEADER: &str = "Number of Gate Groups and Internal Boundaries with Gates";
const RULES_HEADER: &str = "Rules (number of rule sets, number of lookbacks, number of tables)";

#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct InlineRules {
    gates: Vec<Gate>,
    instructions: Vec<Instruction>,
    pub(crate) descriptions: Vec<String>,
    rows: Vec<u16>,
}

#[derive(Debug, Clone, serde::Serialize)]
struct Instruction {
    operation: Operation,
    next: usize,
    alternate: usize,
}

#[derive(Debug, Clone, serde::Serialize)]
struct Gate {
    name: String,
    opening_rate: f32,
    closing_rate: f32,
    maximum: f32,
    minimum: f32,
    initial: f32,
}

#[derive(Debug, Clone, serde::Serialize)]
enum Operation {
    DeclareInteger,
    DeclareReal,
    Read(Source),
    Test {
        first: Comparison,
        second: Option<(bool, Comparison)>,
    },
    Calculate {
        destination: usize,
        initial: Expression,
        remaining: Vec<(Math, Expression)>,
    },
    ControlGate {
        gate: usize,
        action: GateAction,
    },
    FixedStructureFlow(Option<Expression>),
    /// A pump-station statement. `pump` is empty for the station-wide limit and for the
    /// statement that names no action.
    Pump {
        group: String,
        pump: String,
        action: PumpAction,
    },
    Table {
        table: Table,
        x: Expression,
        y: Option<Expression>,
    },
    End,
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
enum PumpAction {
    On,
    Off,
    OnElevation(Expression),
    StationMaximum(Expression),
    /// An action row with no group and no function: it changes nothing and is traced.
    Nothing,
}

/// What the rules have ordered for one pump. An order holds until another replaces it.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct PumpOrder {
    pub(crate) forced: Option<bool>,
    pub(crate) on_level: Option<f32>,
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
enum GateAction {
    Opening(Expression),
    FixedFlow(Option<Expression>),
    DesiredFlow(Option<Expression>),
    OpeningRate(f32),
    ClosingRate(f32),
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
enum Source {
    Time { component: Clock, end: bool },
    TimeStepHours,
    Stage(usize),
    Discharge(usize),
    Connection { node: usize, kind: ConnectionSource },
    StructureDischarge { node: usize, lookback: Option<f32> },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Structure {
    Inline,
    Lateral,
    Pump,
}

impl Structure {
    fn label(self) -> &'static str {
        match self {
            Self::Inline => "Inline Structures",
            Self::Lateral => "Lateral Structures",
            Self::Pump => "Pump Stations",
        }
    }
}

#[derive(Debug, Clone, serde::Serialize)]
struct Table {
    x: Vec<f32>,
    y: Vec<f32>,
    values: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub(crate) enum ConnectionSource {
    GateOpening,
    PoolInflow,
    /// Stage of a storage area, read by pump-station rules.
    PoolStage,
    /// Target opening of an inline structure's gate, read by pump-station rules.
    GateTarget,
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
enum Clock {
    Hour,
    Minute,
    Day,
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
struct Expression {
    variable: Option<usize>,
    coefficient: f32,
    constant: Option<f32>,
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
struct Comparison {
    lhs: Expression,
    rhs: Expression,
    code: u8,
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
enum Math {
    Add,
    Subtract,
    Multiply,
    Divide,
}

#[derive(Default)]
pub(crate) struct RuleState {
    variables: Vec<f32>,
    gates: Vec<GateState>,
    fixed_flow: Option<f32>,
    fixed_structure_flow: Option<f32>,
    /// Orders given to each pump, by pump name.
    pub(crate) pumps: BTreeMap<String, PumpOrder>,
    pub(crate) trace: Vec<[f32; 8]>,
}

struct GateState {
    target: f32,
    opening_rate: f32,
    closing_rate: f32,
    desired_flow: Option<f32>,
}

fn unsupported(detail: &str) -> Refusal {
    Refusal::unsupported("bc.operation_rules", detail, "P2")
}

impl InlineRules {
    /// The inline rule set. A set labelled `pump_station` belongs to that station and is left
    /// to [`InlineRules::read_pump`]; `None` reads every set as a structure's.
    pub(crate) fn read(
        text: &str,
        node: usize,
        sections: &SectionIndex,
        pump_station: Option<&str>,
    ) -> Result<Option<Self>, Refusal> {
        Self::read_for(text, node, sections, Structure::Inline, pump_station)
    }

    pub(crate) fn read_lateral(
        text: &str,
        node: usize,
        sections: &SectionIndex,
    ) -> Result<Option<Self>, Refusal> {
        Self::read_for(text, node, sections, Structure::Lateral, None)
    }

    /// The rule set of one pump station, which the sidecar labels with the station's name.
    pub(crate) fn read_pump(
        text: &str,
        sections: &SectionIndex,
        station: &str,
    ) -> Result<Option<Self>, Refusal> {
        // Schematic nodes count from one, so no node matches zero.
        Self::read_for(text, 0, sections, Structure::Pump, Some(station))
    }

    fn read_for(
        text: &str,
        node: usize,
        sections: &SectionIndex,
        structure: Structure,
        pump_station: Option<&str>,
    ) -> Result<Option<Self>, Refusal> {
        let mut lines = text.lines();
        if lines
            .by_ref()
            .find(|line| line.trim() == RULES_HEADER)
            .is_none()
        {
            return Ok(None);
        }
        let invalid = || Refusal::invalid("malformed operation rules");
        let counts = lines
            .next()
            .ok_or_else(invalid)?
            .split_whitespace()
            .map(str::parse::<usize>)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| invalid())?;
        let [sets, lookbacks, tables] = counts[..] else {
            return Err(invalid());
        };
        if sets == 0 && lookbacks == 0 && tables == 0 {
            return Ok(None);
        }
        let scope = || unsupported("requires one inline rule set and at most one lateral rule set");
        if !(1..=2).contains(&sets) {
            return Err(scope());
        }
        let GateInputs {
            inline_node,
            inline: gates,
            scheduled,
        } = match read_gates(text) {
            Ok(inputs) => inputs,
            // A plan whose only rules drive pumps has no inline gate to read.
            Err(_) if structure == Structure::Pump => GateInputs {
                inline_node: 0,
                inline: Vec::new(),
                scheduled: BTreeMap::new(),
            },
            Err(error) => return Err(error),
        };
        let mut selected = None;
        let mut seen_inline = false;
        let mut seen_lateral = false;
        let mut seen_pump = false;
        let mut seen_lookbacks = 0;
        let mut seen_tables = 0;
        for _ in 0..sets {
            let label = lines.next().ok_or_else(invalid)?;
            let (rule_node, count) = pair(lines.next().ok_or_else(invalid)?).ok_or_else(invalid)?;
            if rule_node == 0
                || rule_node > sections.schematic_count()
                || sections.is_section(rule_node - 1)
                || count == 0
                || count > text.len() / 72
            {
                return Err(invalid());
            }
            let pump_set = pump_station.is_some_and(|station| label.trim() == station);
            let (kind, gates, seen) = if pump_set {
                (Structure::Pump, Vec::new(), &mut seen_pump)
            } else if rule_node == inline_node {
                (Structure::Inline, gates.clone(), &mut seen_inline)
            } else {
                (Structure::Lateral, Vec::new(), &mut seen_lateral)
            };
            if *seen || (kind == structure && !pump_set && node != rule_node) {
                return Err(scope());
            }
            *seen = true;
            let rules = Self::read_set(
                &mut lines,
                count,
                kind,
                gates,
                &scheduled,
                sections,
                text.len() / 8,
            )?;
            seen_lookbacks += rules
                .structure_sources()
                .filter(|(_, lookback)| lookback.is_some())
                .count();
            seen_tables += rules
                .instructions
                .iter()
                .filter(|row| matches!(row.operation, Operation::Table { .. }))
                .count();
            if kind == structure {
                selected = Some(rules);
            }
        }
        let missing_inline = structure != Structure::Pump && !seen_inline;
        if missing_inline || seen_lookbacks != lookbacks || seen_tables != tables {
            return Err(scope());
        }
        Ok(selected)
    }

    fn read_set<'a>(
        lines: &mut impl Iterator<Item = &'a str>,
        count: usize,
        structure: Structure,
        gates: Vec<Gate>,
        scheduled: &BTreeMap<usize, Vec<&str>>,
        sections: &SectionIndex,
        max_entries: usize,
    ) -> Result<Self, Refusal> {
        let invalid = || Refusal::invalid("malformed operation rules");
        let mut instructions = Vec::with_capacity(count);
        let mut descriptions = Vec::with_capacity(count);
        let mut rows = Vec::with_capacity(count);
        for index in 0..count {
            let row = lines.next().ok_or_else(invalid)?;
            let row_id = row
                .strip_prefix("row:")
                .and_then(|s| s.get(..4))
                .ok_or_else(invalid)?;
            rows.push(row_id.parse().map_err(|_| invalid())?);
            let (next, alternate) =
                pair(row.get(8..24).ok_or_else(invalid)?).ok_or_else(invalid)?;
            // Sidecar addresses are one-based. Zero terminates the rule set.
            let successor = |target: usize| match target {
                0 => Ok(count),
                target if (index + 2..=count).contains(&target) => Ok(target - 1),
                _ => Err(unsupported("operation rule successor must be a later row")),
            };
            let (next, alternate) = (successor(next)?, successor(alternate)?);
            let label = row.get(72..).ok_or_else(invalid)?.trim();
            let flags = row.get(24..72).ok_or_else(invalid)?;
            let fields = flags.split_whitespace().collect::<Vec<_>>();
            let mut control_description = None;
            let operation = match fields.as_slice() {
                ["T", "F", "F", "F", "F", "F"] => {
                    let data = lines.next().ok_or_else(invalid)?;
                    match data.split_whitespace().collect::<Vec<_>>().as_slice() {
                        ["F", "T", "0", "F", "F"] => Operation::DeclareInteger,
                        ["T", "0", "F", "F", "F"] | ["T", "F", "F", "F"] => Operation::DeclareReal,
                        _ => {
                            return Err(unsupported(&format!(
                                "unqualified rule variable declaration at row {row_id}: {data}"
                            )));
                        }
                    }
                }
                ["F", "T", "F", "F", "F", "F"] => {
                    Operation::Read(read_source(lines, sections, scheduled, structure)?)
                }
                ["F", "F", "T", "F", "F", "F"] => {
                    let key = lines.next().ok_or_else(invalid)?;
                    let (operation, description) =
                        read_control(lines, key, structure, &gates, index)?;
                    control_description = Some(description);
                    operation
                }
                ["F", "F", "F", "T", "F", "F"] => {
                    let key = lines.next().ok_or_else(invalid)?;
                    if let Ok(kind) = key.trim().parse::<u8>() {
                        if !matches!(kind, 2 | 4) {
                            return Err(unsupported("unqualified operation-rule branch"));
                        }
                        let first = read_comparison(lines, index)?;
                        let second = if kind == 4 {
                            let or = match lines.next().map(str::trim) {
                                Some("T") => true,
                                Some("F") => false,
                                _ => return Err(invalid()),
                            };
                            Some((or, read_comparison(lines, index)?))
                        } else {
                            None
                        };
                        Operation::Test { first, second }
                    } else {
                        let (operation, description) =
                            read_control(lines, key, structure, &gates, index)?;
                        if !matches!(
                            operation,
                            Operation::FixedStructureFlow(None)
                                | Operation::ControlGate {
                                    action: GateAction::DesiredFlow(None),
                                    ..
                                }
                        ) {
                            return Err(unsupported("unqualified operation-rule branch"));
                        }
                        control_description = Some(description);
                        operation
                    }
                }
                ["F", "F", "F", "F", "T", "F"] => read_calculation(lines, index)?,
                ["F", "F", "F", "F", "F", "T"] => read_table(lines, index, max_entries)?,
                ["F", "F", "F", "F", "F", "F"] => Operation::End,
                _ => return Err(unsupported("unqualified operation-rule statement")),
            };
            if !matches!(operation, Operation::Test { .. }) && next != alternate {
                return Err(invalid());
            }
            let description = match &operation {
                Operation::Test { .. } => "If/Then Test".to_owned(),
                Operation::ControlGate { .. } | Operation::FixedStructureFlow(_) => {
                    control_description.expect("compiled gate description")
                }
                Operation::Pump { .. } => control_description.expect("compiled pump description"),
                Operation::Calculate { destination, .. } if *destination != index => {
                    if label.is_empty() {
                        "Set".to_owned()
                    } else {
                        format!("Set {label}")
                    }
                }
                _ => label.to_owned(),
            };
            descriptions.push(if description.is_empty() {
                format!("Row# {row_id}")
            } else {
                format!("Row# {row_id} {description}")
            });
            instructions.push(Instruction {
                operation,
                next,
                alternate,
            });
        }
        Ok(Self {
            gates,
            instructions,
            descriptions,
            rows,
        })
    }

    pub(crate) fn pool_sources(&self) -> impl Iterator<Item = (usize, ConnectionSource)> + '_ {
        self.instructions.iter().filter_map(|instruction| {
            if let Operation::Read(Source::Connection { node, kind }) = instruction.operation {
                Some((node, kind))
            } else {
                None
            }
        })
    }

    pub(crate) fn structure_sources(&self) -> impl Iterator<Item = (usize, Option<f32>)> + '_ {
        self.instructions.iter().filter_map(|instruction| {
            if let Operation::Read(Source::StructureDischarge { node, lookback }) =
                instruction.operation
            {
                Some((node, lookback))
            } else {
                None
            }
        })
    }

    pub(crate) fn gate_count(&self) -> usize {
        self.gates.len()
    }

    /// Hold a pump rule set to the one station it may drive: its group, its pumps, and a
    /// station limit that cannot bind.
    pub(crate) fn check_pumps(
        &self,
        station_group: &str,
        station_pumps: &[String],
        capacity: f32,
    ) -> Result<(), Refusal> {
        for instruction in &self.instructions {
            let Operation::Pump {
                group,
                pump,
                action,
            } = &instruction.operation
            else {
                continue;
            };
            match action {
                PumpAction::Nothing => {}
                PumpAction::StationMaximum(limit) => {
                    let constant = limit.constant.filter(|_| limit.variable.is_none());
                    if !group.is_empty() || constant.is_none_or(|limit| limit < capacity) {
                        return Err(unsupported(
                            "a pump station flow limit that could bind is unqualified",
                        ));
                    }
                }
                PumpAction::On | PumpAction::Off | PumpAction::OnElevation(_) => {
                    if group != station_group || !station_pumps.contains(pump) {
                        return Err(unsupported("rule action names no pump of the station"));
                    }
                }
            }
        }
        Ok(())
    }

    pub(crate) fn schedule_inputs(&self) -> impl Iterator<Item = (&str, f32)> {
        self.gates
            .iter()
            .map(|gate| (gate.name.as_str(), gate.initial))
    }

    pub(crate) fn gate_stays_closed(&self, name: &str) -> bool {
        self.gates
            .iter()
            .position(|gate| gate.name == name && gate.initial == 0.0)
            .is_some_and(|index| {
                !self.instructions.iter().any(|row|
                matches!(row.operation, Operation::ControlGate { gate, .. } if gate == index))
            })
    }

    pub(crate) fn reorder_gates(&mut self, names: &[String]) -> Result<(), Refusal> {
        let invalid = || Refusal::invalid("rule gate names differ from inline geometry");
        if self.gates.len() != names.len() {
            return Err(invalid());
        }
        let map = self
            .gates
            .iter()
            .map(|gate| {
                names
                    .iter()
                    .position(|name| name == &gate.name)
                    .ok_or_else(invalid)
            })
            .collect::<Result<Vec<_>, _>>()?;
        for instruction in &mut self.instructions {
            if let Operation::ControlGate { gate, .. } = &mut instruction.operation {
                *gate = map[*gate];
            }
        }
        let mut gates = std::mem::take(&mut self.gates)
            .into_iter()
            .map(Some)
            .collect::<Vec<_>>();
        for name in names {
            let gate = gates
                .iter_mut()
                .find(|g| g.as_ref().is_some_and(|g| &g.name == name))
                .and_then(Option::take)
                .ok_or_else(invalid)?;
            self.gates.push(gate);
        }
        Ok(())
    }

    pub(crate) fn reset(&self, state: &mut RuleState) {
        state.variables.clear();
        state.variables.resize(self.instructions.len(), 0.0);
        state.trace.clear();
        state.trace.resize(
            self.instructions.len(),
            [0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
        );
        state.fixed_flow = None;
        state.fixed_structure_flow = None;
        state.pumps.clear();
        state.gates.clear();
        state.gates.extend(self.gates.iter().map(|gate| GateState {
            target: gate.initial,
            opening_rate: gate.opening_rate,
            closing_rate: gate.closing_rate,
            desired_flow: None,
        }));
    }

    pub(crate) fn advance(&self, state: &mut RuleState, openings: &mut [f32], step: RuleStep<'_>) {
        let end = step.start + (f64::from(step.hour) * 3600.0).round() as i64;
        let begin = if step.hour > 0.0 {
            end - step.dt as i64
        } else {
            end
        };
        for row in &mut state.trace {
            row[2] = -1.0;
            row[3] = -1.0;
        }
        let mut i = 0;
        while let Some(instruction) = self.instructions.get(i) {
            let mut inputs = [0.0; 4];
            let value = match &instruction.operation {
                Operation::Read(source) => match *source {
                    Source::Time {
                        component,
                        end: next,
                    } => {
                        let t = if next { end } else { begin };
                        let seconds = t.rem_euclid(86400);
                        match component {
                            Clock::Hour => (seconds / 3600) as f32,
                            Clock::Minute => ((seconds / 60) % 60) as f32,
                            Clock::Day => civil_from_days(t.div_euclid(86400)).2 as f32,
                        }
                    }
                    Source::Stage(section) => step.stages[section],
                    Source::TimeStepHours => step.dt / 3600.0,
                    Source::Discharge(section) => step.flows[section],
                    Source::Connection { node, kind } => (step.connection_sample)(node, kind),
                    Source::StructureDischarge { node, lookback } => {
                        (step.structure_discharge)(node, lookback)
                    }
                },
                Operation::Test { first, second } => {
                    let (left, right, pass_first) = first.evaluate(&state.variables);
                    inputs[..2].copy_from_slice(&[left, right]);
                    let pass = if let Some((or, second)) = second {
                        let (left, right, pass_second) = second.evaluate(&state.variables);
                        inputs[2..].copy_from_slice(&[left, right]);
                        if *or {
                            pass_first || pass_second
                        } else {
                            pass_first && pass_second
                        }
                    } else {
                        pass_first
                    };
                    state.record(i, left, inputs);
                    i = if pass {
                        instruction.next
                    } else {
                        instruction.alternate
                    };
                    continue;
                }
                Operation::Calculate {
                    destination,
                    initial,
                    remaining,
                } => {
                    let mut value = initial.value(&state.variables);
                    inputs[0] = value;
                    for (index, (op, rhs)) in remaining.iter().enumerate() {
                        let rhs = rhs.value(&state.variables);
                        inputs[index + 1] = rhs;
                        value = match op {
                            Math::Add => value + rhs,
                            Math::Subtract => value - rhs,
                            Math::Multiply => value * rhs,
                            Math::Divide => value / rhs,
                        };
                    }
                    if *destination != i {
                        let integer = matches!(
                            self.instructions[*destination].operation,
                            Operation::DeclareInteger
                        );
                        if integer {
                            value = value.round() as i32 as f32;
                            state.trace[*destination][0] = value;
                        } else if value != state.variables[*destination] {
                            // Native records the setting row only when the value changes.
                            state.trace[*destination][3] = f32::from(self.rows[i]);
                        }
                        state.variables[*destination] = value;
                        state.trace[*destination][1] = value;
                    }
                    value
                }
                Operation::ControlGate { gate, action } => {
                    let value = match *action {
                        GateAction::Opening(expression) => {
                            let value = expression.value(&state.variables);
                            let settings = &self.gates[*gate];
                            state.gates[*gate].target =
                                value.clamp(settings.minimum, settings.maximum);
                            state.gates[*gate].desired_flow = None;
                            value
                        }
                        GateAction::FixedFlow(expression) => {
                            state.fixed_flow = expression.map(|v| v.value(&state.variables));
                            state.fixed_flow.unwrap_or_default()
                        }
                        GateAction::DesiredFlow(expression) => {
                            let value = expression.map(|value| value.value(&state.variables));
                            state.gates[*gate].desired_flow = value;
                            value.unwrap_or_default()
                        }
                        GateAction::OpeningRate(value) => {
                            state.gates[*gate].opening_rate = value;
                            value
                        }
                        GateAction::ClosingRate(value) => {
                            state.gates[*gate].closing_rate = value;
                            value
                        }
                    };
                    inputs[0] = value;
                    value
                }
                Operation::FixedStructureFlow(expression) => {
                    state.fixed_structure_flow =
                        expression.map(|value| value.value(&state.variables));
                    let Some(value) = state.fixed_structure_flow else {
                        // Clearing the override changes no traced rule output.
                        i = instruction.next;
                        continue;
                    };
                    inputs[0] = value;
                    value
                }
                Operation::Pump { pump, action, .. } => {
                    let value = match *action {
                        PumpAction::On => {
                            state.pumps.entry(pump.clone()).or_default().forced = Some(true);
                            0.0
                        }
                        PumpAction::Off => {
                            state.pumps.entry(pump.clone()).or_default().forced = Some(false);
                            0.0
                        }
                        PumpAction::OnElevation(expression) => {
                            let level = expression.value(&state.variables);
                            state.pumps.entry(pump.clone()).or_default().on_level = Some(level);
                            level
                        }
                        // Admitted only where it cannot bind.
                        PumpAction::StationMaximum(expression) => {
                            expression.value(&state.variables)
                        }
                        PumpAction::Nothing => 0.0,
                    };
                    inputs[0] = value;
                    value
                }
                Operation::Table { table, x, y } => {
                    let x = x.value(&state.variables);
                    let y = y.map_or(0.0, |value| value.value(&state.variables));
                    inputs[..2].copy_from_slice(&[x, y]);
                    table.value(x, y)
                }
                Operation::DeclareInteger | Operation::DeclareReal => {
                    state.trace[i][0] = state.variables[i];
                    state.trace[i][1] = state.variables[i];
                    i = instruction.next;
                    continue;
                }
                Operation::End => {
                    i = instruction.next;
                    continue;
                }
            };
            state.record(i, value, inputs);
            i = instruction.next;
        }
        if state.fixed_flow.is_some() || state.fixed_structure_flow.is_some() {
            return;
        }
        let dt_hours = step.dt / 3600.0;
        for (index, ((opening, gate), settings)) in openings
            .iter_mut()
            .zip(&mut state.gates)
            .zip(&self.gates)
            .enumerate()
        {
            if let Some(flow) = gate.desired_flow
                && let Some(target) = (step.desired_opening)(
                    index,
                    flow,
                    *opening,
                    [settings.minimum, settings.maximum],
                )
            {
                gate.target = target.clamp(settings.minimum, settings.maximum);
            }
            *opening = gate.target.clamp(
                *opening - (gate.closing_rate * dt_hours) * 60.0,
                *opening + (gate.opening_rate * dt_hours) * 60.0,
            );
        }
    }
}

pub(crate) struct RuleStep<'a> {
    pub(crate) start: Instant,
    pub(crate) hour: f32,
    pub(crate) dt: f32,
    pub(crate) stages: &'a [f32],
    pub(crate) flows: &'a [f32],
    pub(crate) connection_sample: &'a dyn Fn(usize, ConnectionSource) -> f32,
    pub(crate) structure_discharge: &'a dyn Fn(usize, Option<f32>) -> f32,
    pub(crate) desired_opening: &'a dyn Fn(usize, f32, f32, [f32; 2]) -> Option<f32>,
}

impl RuleState {
    pub(crate) fn fixed_flow(&self) -> Option<f32> {
        self.fixed_flow
    }

    /// Target opening of the first gate, for a structure that has one gate.
    pub(crate) fn gate_target(&self) -> Option<f32> {
        self.gates.first().map(|gate| gate.target)
    }

    pub(crate) fn fixed_structure_flow(&self) -> Option<f32> {
        self.fixed_structure_flow
    }

    fn record(&mut self, row: usize, value: f32, operands: [f32; 4]) {
        self.variables[row] = value;
        self.trace[row][..3].copy_from_slice(&[value, value, 1.0]);
        self.trace[row][4..].copy_from_slice(&operands);
    }
}

impl Expression {
    fn value(self, variables: &[f32]) -> f32 {
        let scaled = self
            .variable
            .map_or(0.0, |index| variables[index] * self.coefficient);
        self.constant.map_or(scaled, |offset| scaled + offset)
    }
}

impl Comparison {
    fn evaluate(self, variables: &[f32]) -> (f32, f32, bool) {
        let left = self.lhs.value(variables);
        let right = self.rhs.value(variables);
        let pass = match self.code {
            1 => left < right,
            2 => left <= right,
            3 => left > right,
            4 => left >= right,
            5 => left == right,
            6 => left != right,
            _ => unreachable!("comparison was validated on input"),
        };
        (left, right, pass)
    }
}

struct GateInputs<'a> {
    inline_node: usize,
    inline: Vec<Gate>,
    scheduled: BTreeMap<usize, Vec<&'a str>>,
}

fn read_gates(text: &str) -> Result<GateInputs<'_>, Refusal> {
    let scope = || unsupported("requires a single inline rule-controlled gate location");
    let invalid = || Refusal::invalid("malformed rule-controlled gate settings");
    let mut lines = text.lines();
    lines
        .by_ref()
        .find(|line| line.trim() == HEADER)
        .ok_or_else(scope)?;
    let counts = lines
        .next()
        .ok_or_else(invalid)?
        .split_whitespace()
        .map(str::parse::<usize>)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| invalid())?;
    let [groups, samples, locations, other] = counts[..] else {
        return Err(invalid());
    };
    if groups == 0 || groups > text.len() / 24 || locations == 0 || locations > groups || other > 1
    {
        return Err(scope());
    }
    let mut inline_node = None;
    let mut inline = Vec::new();
    let mut scheduled = BTreeMap::new();
    let mut remaining_groups = groups;
    // HEC-RAS 6.6 leaves the total at zero, so its schedules are bounded by their own counts.
    let uncounted = samples == 0 && crate::structure_gate::written_by_6_6(text);
    let mut remaining_samples = if uncounted { text.len() / 16 } else { samples };
    for _ in 0..locations {
        let label = lines.next().ok_or_else(invalid)?;
        let mut mode = lines.next().ok_or_else(invalid)?.split_whitespace();
        let location = mode
            .next()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .ok_or_else(invalid)?;
        let count = mode
            .next()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0 && n <= remaining_groups)
            .ok_or_else(invalid)?;
        remaining_groups -= count;
        let is_inline = if label.starts_with("Rule Based Controlled Gate Data for:") {
            if inline_node.replace(location).is_some()
                || scheduled.contains_key(&(location - 1))
                || !mode.eq(["F", "F", "T"])
            {
                return Err(scope());
            }
            true
        } else {
            if inline_node == Some(location)
                || scheduled.contains_key(&(location - 1))
                || !label.starts_with("Time Series of Gate Opening Data for:")
                || !mode.eq(["T", "F", "F"])
            {
                return Err(scope());
            }
            false
        };
        let mut names = Vec::with_capacity(count);
        for _ in 0..count {
            let name = lines
                .next()
                .and_then(|line| line.strip_prefix("Gate:"))
                .map(str::trim)
                .filter(|name| !name.is_empty() && !names.contains(name))
                .ok_or_else(invalid)?;
            names.push(name);
            if is_inline {
                inline.push(read_gate_settings(name, lines.next().ok_or_else(invalid)?)?);
            } else {
                let mut ordinates = lines
                    .next()
                    .and_then(|line| line.trim().parse::<usize>().ok())
                    .filter(|&n| n > 0 && n <= remaining_samples)
                    .ok_or_else(invalid)?;
                remaining_samples -= ordinates;
                // The model reads the schedule values. Verify record boundaries here
                // so they cannot consume the next location or another input section.
                while ordinates > 0 {
                    let line = lines.next().ok_or_else(invalid)?;
                    let entries = line.len() / 16;
                    if !line.len().is_multiple_of(16) || entries == 0 || entries > ordinates {
                        return Err(invalid());
                    }
                    ordinates -= entries;
                }
            }
        }
        if !is_inline {
            scheduled.insert(location - 1, names);
        }
    }
    if other == 1 {
        if !lines
            .next()
            .is_some_and(|line| line.trim_start().starts_with("Navigation Dam Data for:"))
        {
            return Err(scope());
        }
        for _ in 0..7 {
            lines.next().ok_or_else(invalid)?;
        }
    }
    if inline.is_empty()
        || remaining_groups != 0
        || (remaining_samples != 0 && !uncounted)
        || !lines
            .next()
            .is_some_and(|line| line.trim() == "Breach Data")
    {
        return Err(scope());
    }
    Ok(GateInputs {
        inline_node: inline_node.ok_or_else(scope)?,
        inline,
        scheduled,
    })
}

fn read_gate_settings(name: &str, line: &str) -> Result<Gate, Refusal> {
    let invalid = || Refusal::invalid("malformed rule-controlled gate settings");
    let vals = line
        .split_whitespace()
        .map(|s| s.parse::<f32>().ok().filter(|v| v.is_finite()))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(invalid)?;
    let [opening_rate, closing_rate, maximum, minimum, initial] = vals[..] else {
        return Err(invalid());
    };
    if opening_rate <= 0.0
        || closing_rate <= 0.0
        || minimum < 0.0
        || minimum > initial
        || initial > maximum
    {
        return Err(invalid());
    }
    Ok(Gate {
        name: name.to_owned(),
        opening_rate,
        closing_rate,
        maximum,
        minimum,
        initial,
    })
}

fn source_fields(line: &str) -> Option<(&str, &str)> {
    Some((line.get(..64)?.trim(), line.get(64..128)?.trim()))
}

fn read_source<'a>(
    lines: &mut impl Iterator<Item = &'a str>,
    sections: &SectionIndex,
    scheduled: &BTreeMap<usize, Vec<&str>>,
    structure: Structure,
) -> Result<Source, Refusal> {
    let invalid = || Refusal::invalid("malformed operation-rule source");
    let line = lines.next().ok_or_else(invalid)?;
    let (kind, function) = source_fields(line).ok_or_else(invalid)?;
    let flags = lines
        .next()
        .ok_or_else(invalid)?
        .split_whitespace()
        .collect::<Vec<_>>();
    let (end, lookback) = match flags.as_slice() {
        ["T", "F", "F", "F", "F", "F", "F", "F"] => (false, None),
        ["F", "T", "F", "F", "F", "F", "F", "F"] => (true, None),
        ["F", "F", "F", "F", "T", "F", "F", "F", hours, "0"]
            if (kind, function) == ("Inline Structures", "Structure.Total Flow") =>
        {
            let hours = hours
                .parse::<f32>()
                .ok()
                .filter(|&value| value.is_finite() && value > 0.0)
                .ok_or_else(invalid)?;
            (false, Some(hours))
        }
        _ => return Err(unsupported("operation-rule source needs a step endpoint")),
    };
    match (kind, function) {
        ("Solution", "Time Step") if !end => Ok(Source::TimeStepHours),
        ("Time", function) => {
            let component = match function {
                "Hour of Day" => Clock::Hour,
                "Minute of Hour" => Clock::Minute,
                "Day of Month" => Clock::Day,
                _ => return Err(unsupported("unknown operation-rule clock component")),
            };
            Ok(Source::Time { component, end })
        }
        ("Cross Sections", function @ ("WS Elevation" | "Flow")) if !end => {
            let node = line
                .get(136..144)
                .and_then(|s| s.trim().parse().ok())
                .ok_or_else(invalid)?;
            let section = sections.section(node, "operation-rule source")?;
            Ok(if function == "WS Elevation" {
                Source::Stage(section)
            } else {
                Source::Discharge(section)
            })
        }
        ("Inline Structures", "Structure.Total Flow") if !end => {
            if line.get(128..136).is_none_or(|field| field.trim() != "0") {
                return Err(invalid());
            }
            let node = line
                .get(136..144)
                .and_then(|s| s.trim().parse::<usize>().ok())
                .filter(|&n| {
                    n > 0 && n <= sections.schematic_count() && !sections.is_section(n - 1)
                })
                .ok_or_else(invalid)?;
            Ok(Source::StructureDischarge { node, lookback })
        }
        ("Storage Area Connections", "Gate.Opening") | ("Storage Areas", "Net Inflow") if !end => {
            if line.get(128..136).is_none_or(|field| field.trim() != "0") {
                return Err(invalid());
            }
            let node = line
                .get(136..144)
                .and_then(|s| s.trim().parse::<usize>().ok())
                .and_then(|n| n.checked_sub(1))
                .filter(|&n| n < sections.schematic_count() && !sections.is_section(n))
                .ok_or_else(invalid)?;
            let name = line.get(144..).ok_or_else(invalid)?.trim();
            let kind = if function == "Gate.Opening" {
                if !scheduled
                    .get(&node)
                    .is_some_and(|names| names.as_slice() == [name])
                {
                    return Err(unsupported(
                        "rule source needs one matching prescribed gate",
                    ));
                }
                ConnectionSource::GateOpening
            } else {
                if !name.is_empty() {
                    return Err(invalid());
                }
                ConnectionSource::PoolInflow
            };
            Ok(Source::Connection { node, kind })
        }
        // The two sources below are read for pump-station rule sets only.
        ("Storage Areas", "WS Elevation") if !end && structure == Structure::Pump => {
            let node = line
                .get(136..144)
                .and_then(|s| s.trim().parse::<usize>().ok())
                .and_then(|n| n.checked_sub(1))
                .ok_or_else(invalid)?;
            Ok(Source::Connection {
                node,
                kind: ConnectionSource::PoolStage,
            })
        }
        ("Inline Structures", "Gate.Opening (target position)")
            if !end && structure == Structure::Pump =>
        {
            let node = line
                .get(136..144)
                .and_then(|s| s.trim().parse::<usize>().ok())
                .filter(|&n| {
                    n > 0 && n <= sections.schematic_count() && !sections.is_section(n - 1)
                })
                .ok_or_else(invalid)?;
            Ok(Source::Connection {
                node,
                kind: ConnectionSource::GateTarget,
            })
        }
        _ => Err(unsupported(&format!(
            "unqualified operation-rule source {kind:?}/{function:?}"
        ))),
    }
}

fn read_control<'a>(
    lines: &mut impl Iterator<Item = &'a str>,
    key: &str,
    structure: Structure,
    gates: &[Gate],
    index: usize,
) -> Result<(Operation, String), Refusal> {
    let invalid = || Refusal::invalid("malformed operation-rule control");
    let (kind, function) = source_fields(key).ok_or_else(invalid)?;
    if structure == Structure::Pump {
        return read_pump_control(lines, key, (kind, function), index);
    }
    if kind != structure.label() || key.get(128..144).is_none_or(|s| s.trim() != "0") {
        return Err(unsupported("rule action outside the local structure"));
    }
    let name = key.get(144..).ok_or_else(invalid)?.trim();
    if function == "Structure.Total Flow (Fixed)" && name.is_empty() {
        return Ok((
            Operation::FixedStructureFlow(read_optional_expression(lines, index)?),
            function.to_owned(),
        ));
    }
    if structure != Structure::Inline {
        return Err(unsupported("unqualified lateral structure action"));
    }
    let gate = if name.is_empty() && gates.len() == 1 {
        0
    } else {
        gates
            .iter()
            .position(|g| g.name == name)
            .ok_or_else(invalid)?
    };
    let action = match function {
        "Gate.Opening" => GateAction::Opening(read_expression(lines, index)?),
        "Gate.Flow (Fixed)" if gates.len() == 1 => {
            GateAction::FixedFlow(read_optional_expression(lines, index)?)
        }
        "Gate.Flow (Desired)" => GateAction::DesiredFlow(read_optional_expression(lines, index)?),
        "Gate.Opening Rate" => GateAction::OpeningRate(read_rate(lines, index)?),
        "Gate.Closing Rate" => GateAction::ClosingRate(read_rate(lines, index)?),
        _ => return Err(unsupported("unqualified inline gate action")),
    };
    let description = if name.is_empty() {
        function.to_owned()
    } else {
        format!("{function} {name}")
    };
    Ok((Operation::ControlGate { gate, action }, description))
}

/// One pump-station action row. Columns after the two names: an eight-wide zero, an empty
/// eight-wide field, the sixteen-wide group name and the pump name.
fn read_pump_control<'a>(
    lines: &mut impl Iterator<Item = &'a str>,
    key: &str,
    (kind, function): (&str, &str),
    index: usize,
) -> Result<(Operation, String), Refusal> {
    let invalid = || Refusal::invalid("malformed operation-rule control");
    if kind.is_empty() && function.is_empty() {
        if read_optional_expression(lines, index)?.is_some() {
            return Err(invalid());
        }
        let operation = Operation::Pump {
            group: String::new(),
            pump: String::new(),
            action: PumpAction::Nothing,
        };
        return Ok((operation, String::new()));
    }
    if kind != Structure::Pump.label() || key.get(128..144).is_none_or(|s| s.trim() != "0") {
        return Err(unsupported("rule action outside the pump station"));
    }
    let group = key.get(144..160).or_else(|| key.get(144..));
    let group = group.unwrap_or_default().trim().to_owned();
    let pump = key.get(160..).unwrap_or_default().trim().to_owned();
    let action = match function {
        "Turn Pump On" | "Turn Pump Off" => {
            if read_optional_expression(lines, index)?.is_some() {
                return Err(invalid());
            }
            if function == "Turn Pump On" {
                PumpAction::On
            } else {
                PumpAction::Off
            }
        }
        "WSEL On" => PumpAction::OnElevation(read_expression(lines, index)?),
        "Station.Pump Flow Maximum" => PumpAction::StationMaximum(read_expression(lines, index)?),
        _ => return Err(unsupported("unqualified pump action")),
    };
    // The row is described by the group name, not the pump name.
    let description = format!("{function} {group}").trim_end().to_owned();
    let operation = Operation::Pump {
        group,
        pump,
        action,
    };
    Ok((operation, description))
}

fn read_expression<'a>(
    lines: &mut impl Iterator<Item = &'a str>,
    index: usize,
) -> Result<Expression, Refusal> {
    read_optional_expression(lines, index)?
        .ok_or_else(|| unsupported("missing operation-rule expression"))
}

fn read_rate<'a>(lines: &mut impl Iterator<Item = &'a str>, index: usize) -> Result<f32, Refusal> {
    let expression = read_expression(lines, index)?;
    if let Expression {
        variable: None,
        constant: Some(rate),
        ..
    } = expression
        && rate > 0.0
    {
        Ok(rate)
    } else {
        Err(unsupported(
            "operation-rule gate rate requires a positive constant",
        ))
    }
}

fn read_optional_expression<'a>(
    lines: &mut impl Iterator<Item = &'a str>,
    index: usize,
) -> Result<Option<Expression>, Refusal> {
    let invalid = || Refusal::invalid("malformed operation-rule expression");
    let line = lines.next().ok_or_else(invalid)?;
    if !line.starts_with("Exprsn: ") || line.len() != 88 || !line.is_ascii() {
        return Err(invalid());
    }
    let field = |i: usize| line[8 * i..8 * (i + 1)].trim();
    let number = |i| {
        field(i)
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or_else(invalid)
    };
    let coefficient = match field(1) {
        "T" => number(2)?,
        "F" => 1.0,
        _ => return Err(invalid()),
    };
    let variable = match field(3) {
        "T" => Some(
            field(4)
                .parse::<usize>()
                .ok()
                .and_then(|n| n.checked_sub(1))
                .filter(|&n| n < index)
                .ok_or_else(invalid)?,
        ),
        "F" => None,
        _ => return Err(invalid()),
    };
    let constant = match field(9) {
        "T" => Some(number(10)?),
        "F" => None,
        _ => return Err(invalid()),
    };
    if field(5) != "F" || field(7) != "F" {
        return Err(unsupported(
            "unqualified operation-rule expression operands",
        ));
    }
    if constant.is_none() && variable.is_none() {
        return if field(1) == "F" {
            Ok(None)
        } else {
            Err(invalid())
        };
    }
    Ok(Some(Expression {
        variable,
        coefficient,
        constant,
    }))
}

fn read_comparison<'a>(
    lines: &mut impl Iterator<Item = &'a str>,
    index: usize,
) -> Result<Comparison, Refusal> {
    let lhs = read_expression(lines, index)?;
    let code = lines
        .next()
        .and_then(|row| row.split_whitespace().nth(1))
        .and_then(|code| code.parse().ok())
        .filter(|code| (1..=6).contains(code))
        .ok_or_else(|| unsupported("unknown operation-rule comparison code"))?;
    let rhs = read_expression(lines, index)?;
    Ok(Comparison { lhs, rhs, code })
}

fn read_calculation<'a>(
    lines: &mut impl Iterator<Item = &'a str>,
    index: usize,
) -> Result<Operation, Refusal> {
    let invalid = || Refusal::invalid("malformed operation-rule calculation");
    let (count, destination) = pair(lines.next().ok_or_else(invalid)?).ok_or_else(invalid)?;
    if !(1..=4).contains(&count) || destination > index {
        return Err(invalid());
    }
    let initial = read_expression(lines, index)?;
    let mut remaining = Vec::with_capacity(count - 1);
    for _ in 1..count {
        let card = lines.next().ok_or_else(invalid)?;
        let op = match card.split_whitespace().collect::<Vec<_>>().as_slice() {
            ["1"] | ["T", "F", "F", "F"] => Math::Add,
            ["2"] | ["F", "T", "F", "F"] => Math::Subtract,
            ["3"] | ["F", "F", "T", "F"] => Math::Multiply,
            ["4"] | ["F", "F", "F", "T"] => Math::Divide,
            ["F", "F", "F", "F"] => {
                if read_optional_expression(lines, index)?.is_some() {
                    return Err(invalid());
                }
                continue;
            }
            _ => return Err(unsupported("unknown operation-rule math code")),
        };
        remaining.push((op, read_expression(lines, index)?));
    }
    Ok(Operation::Calculate {
        destination: if destination == 0 {
            index
        } else {
            destination - 1
        },
        initial,
        remaining,
    })
}

fn read_table<'a>(
    lines: &mut impl Iterator<Item = &'a str>,
    index: usize,
    max_entries: usize,
) -> Result<Operation, Refusal> {
    let invalid = || Refusal::invalid("malformed operation-rule table");
    let config = lines.next().ok_or_else(invalid)?;
    let fields: Vec<_> = config.split_whitespace().collect();
    let (id, nx, ny, two_axes) = match fields.as_slice() {
        ["T", id, nx, ny, "0"] => (*id, *nx, *ny, true),
        ["F", id, nx, "1", "0"] => (*id, *nx, "1", false),
        _ => return Err(unsupported("unqualified operation-rule table layout")),
    };
    let positive_integer = |field: &str| {
        field
            .parse::<usize>()
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(invalid)
    };
    positive_integer(id)?;
    let (nx, ny) = (positive_integer(nx)?, positive_integer(ny)?);
    let count = nx
        .checked_mul(ny)
        .filter(|&count| count <= max_entries)
        .ok_or_else(invalid)?;
    let x = read_table_values(lines, "Table Data X", nx)?;
    let y = if two_axes {
        read_table_values(lines, "Table Data Y", ny)?
    } else {
        vec![0.0]
    };
    if x.windows(2)
        .chain(y.windows(2))
        .any(|pair| pair[0] >= pair[1])
    {
        return Err(invalid());
    }
    let values = read_table_values(lines, "Table Data Values (by column)", count)?;
    Ok(Operation::Table {
        table: Table { x, y, values },
        x: read_expression(lines, index)?,
        y: two_axes
            .then(|| read_expression(lines, index))
            .transpose()?,
    })
}

fn read_table_values<'a>(
    lines: &mut impl Iterator<Item = &'a str>,
    header: &str,
    count: usize,
) -> Result<Vec<f32>, Refusal> {
    let invalid = || Refusal::invalid("malformed operation-rule table values");
    if !lines.next().is_some_and(|line| line.trim() == header) {
        return Err(invalid());
    }
    let mut values = Vec::with_capacity(count);
    while values.len() < count {
        for token in lines.next().ok_or_else(invalid)?.split_whitespace() {
            if values.len() == count {
                return Err(invalid());
            }
            let value = token
                .parse::<f32>()
                .ok()
                .filter(|value| value.is_finite())
                .ok_or_else(invalid)?;
            values.push(value);
        }
    }
    Ok(values)
}

impl Table {
    fn value(&self, x: f32, y: f32) -> f32 {
        interpolate(&self.y, y, |row| {
            let start = row * self.x.len();
            interpolate(&self.x, x, |col| self.values[start + col])
        })
    }
}

fn interpolate(axis: &[f32], coordinate: f32, value: impl Fn(usize) -> f32) -> f32 {
    let high = axis.partition_point(|&point| point < coordinate);
    if high == axis.len() {
        return value(axis.len() - 1);
    }
    let high_value = value(high);
    if high == 0 || coordinate == axis[high] {
        return high_value;
    }
    let low = high - 1;
    high_value + ((axis[high] - coordinate) * (high_value - value(low))) / (axis[low] - axis[high])
}

pub(crate) fn initial_stage(
    text: &str,
    sections: &SectionIndex,
    upstream: usize,
) -> Result<Option<f32>, Refusal> {
    Ok(prescribed_stages(text)?
        .into_iter()
        .map(|(node, stage)| Ok((sections.section(node, "inline startup stage")?, stage)))
        .collect::<Result<Vec<_>, Refusal>>()?
        .into_iter()
        .find_map(|(node, stage)| (node == upstream).then_some(stage)))
}

pub(crate) fn prescribed_stages(text: &str) -> Result<Vec<(usize, f32)>, Refusal> {
    let mut lines = text
        .lines()
        .skip_while(|line| line.trim() != "Set WS Elevations");
    if lines.next().is_none() {
        return Ok(Vec::new());
    }
    let invalid = || Refusal::invalid("malformed prescribed startup stage for the rule structure");
    let mut stages = Vec::new();
    while let Some(node) = lines
        .next()
        .and_then(|row| row.trim().parse::<usize>().ok())
    {
        let row = lines.next().ok_or_else(invalid)?;
        let mut values = row.split_whitespace();
        let mode = values.next().ok_or_else(invalid)?;
        let stage = values
            .next()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|stage| stage.is_finite())
            .ok_or_else(invalid)?;
        if mode != "3" || values.next().is_some() || stages.iter().any(|&(id, _)| id == node) {
            return Err(unsupported(
                "unqualified prescribed start stage mode or node",
            ));
        }
        stages.push((node, stage));
    }
    if stages.is_empty() {
        return Err(invalid());
    }
    Ok(stages)
}

fn pair(line: &str) -> Option<(usize, usize)> {
    let mut fields = line.split_whitespace();
    let a = fields.next()?.parse().ok()?;
    let b = fields.next()?.parse().ok()?;
    fields.next().is_none().then_some((a, b))
}

#[cfg(test)]
mod tests {
    use super::{BTreeMap, SectionIndex, Structure, read_source};

    /// Reference lines and points can be admitted as output-only locations because no
    /// operation-rule source reads one, for any structure kind.
    #[test]
    fn a_rule_cannot_read_a_reference_line_or_point() {
        let Ok(sections) = SectionIndex::from_mapping(0, &[], &[]) else {
            panic!("an empty mapping is consistent");
        };
        for structure in [Structure::Inline, Structure::Lateral, Structure::Pump] {
            for kind in ["Reference Lines", "Reference Points"] {
                for function in ["WS Elevation", "Flow", "Velocity"] {
                    let line = format!("{kind:<64}{function:<64}");
                    let mut lines = [line.as_str(), "T F F F F F F F"].into_iter();
                    let source = read_source(&mut lines, &sections, &BTreeMap::new(), structure);
                    assert!(source.is_err(), "{structure:?} {kind} {function}");
                }
            }
        }
    }
}
