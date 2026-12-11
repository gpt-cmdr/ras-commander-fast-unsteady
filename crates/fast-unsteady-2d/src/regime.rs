//! Structured context for a structure leaving the regime an engine implements.
//!
//! Such an exit aborts the run mid-way, with no output, so the error is all the user gets: it
//! names the structure, the regime, the simulation time where the caller knows it, and the head
//! and the margin to the edge of the qualified range. The exit itself is unchanged.

use std::fmt;

/// A structure left a regime the engine implements.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RegimeExit {
    pub structure: String,
    /// The regime left, such as `free sluice` or `free ogee crest`.
    pub regime: &'static str,
    /// The head the structure saw, feet, when the exit has one.
    pub head_ft: Option<f32>,
    /// Distance inside the qualified range at the exit, feet: negative past the edge.
    pub margin_ft: Option<f32>,
    pub detail: String,
}

impl RegimeExit {
    pub(crate) fn new(structure: &str, regime: &'static str, detail: impl Into<String>) -> Self {
        Self {
            structure: structure.to_owned(),
            regime,
            head_ft: None,
            margin_ft: None,
            detail: detail.into(),
        }
    }

    pub(crate) fn head(mut self, feet: f32) -> Self {
        self.head_ft = Some(feet);
        self
    }

    pub(crate) fn margin(mut self, feet: f32) -> Self {
        self.margin_ft = Some(feet);
        self
    }

    /// The message with the simulation time, seconds, of the exit.
    pub(crate) fn at_seconds(&self, seconds: f64) -> String {
        format!("{self} at t = {seconds} s")
    }
}

impl fmt::Display for RegimeExit {
    /// `<structure>: left the <regime> regime (head <h> ft, margin <m> ft): <detail>`
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: left the {} regime", self.structure, self.regime)?;
        match (self.head_ft, self.margin_ft) {
            (Some(h), Some(m)) => write!(f, " (head {h} ft, margin {m} ft)")?,
            (Some(h), None) => write!(f, " (head {h} ft)")?,
            (None, Some(m)) => write!(f, " (margin {m} ft)")?,
            (None, None) => {}
        }
        write!(f, ": {}", self.detail)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn message_carries_structure_regime_time_head_and_margin() {
        let exit = RegimeExit::new("Spillway 1", "free ogee crest", "tailwater above the crest")
            .head(3.5)
            .margin(-0.25);
        assert_eq!(
            exit.to_string(),
            "Spillway 1: left the free ogee crest regime (head 3.5 ft, margin -0.25 ft): \
             tailwater above the crest"
        );
        assert!(exit.at_seconds(7200.0).ends_with("at t = 7200 s"));
        let bare = RegimeExit::new("G", "free sluice", "x");
        assert_eq!(bare.to_string(), "G: left the free sluice regime: x");
    }
}
