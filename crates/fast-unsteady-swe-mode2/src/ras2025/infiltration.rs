//! Optional in-solver losses. HEC-RAS 2025 0.1.0.5048-dev has no loss model.
//! The loader refuses loss inputs unless the caller supplies the separate grant.
//! The CLI binds the 2D reader and stepper here without linking the Mode 1 solver.

use super::load::{AREAS, bad};
use super::problem::{Problem, seconds};
use super::weather::Rain;
use fast_unsteady_bundle::hdf::H5;
use std::sync::Arc;

use crate::quarantine::Mode2Error;

/// Words that name a loss, in the names of groups, datasets and attributes.
const NAMES: [&str; 8] = [
    "infiltration",
    "curve number",
    "ampt",
    "deficit",
    "impervious",
    "initial abstraction",
    "hydraulic conductivity",
    "soil",
];

/// Fails when anything under these groups is named after a loss, by its path.
pub fn refuse(h: &H5, groups: &[&str]) -> Result<(), Mode2Error> {
    scan(h, groups, &[])
}

/// Only the two exact groups of a declared area can pass to the layer reader.
/// Keep looking for stray loss names everywhere else, including attributes.
pub(super) fn scan(h: &H5, groups: &[&str], areas: &[String]) -> Result<(), Mode2Error> {
    let mut open: Vec<String> = groups.iter().map(|g| (*g).to_string()).collect();
    let bad = Mode2Error::Input;
    while let Some(path) = open.pop() {
        if !h.exists(&path).map_err(bad)? {
            continue;
        }
        let mut names: Vec<String> = h.attrs(&path).map_err(bad)?.into_keys().collect();
        let (inside, datasets) = h.members(&path).map_err(bad)?;
        let mut descend = inside;
        if let Some(area) = path.strip_prefix("Geometry/2D Flow Areas/")
            && areas.iter().any(|a| a == area)
        {
            descend.retain(|name| !matches!(name.as_str(), "Infiltration" | "Percent Impervious"));
        }
        names.extend(descend.iter().chain(&datasets).cloned());
        for name in &names {
            let lower = name.to_ascii_lowercase();
            if NAMES.iter().any(|word| lower.contains(word)) {
                return Err(bad(format!(
                    "{path}/{name}: infiltration and other losses are not modelled, and HEC-RAS \
                     2025 0.1.0.5048-dev has none; give the rain less its losses instead"
                )));
            }
        }
        open.extend(descend.iter().map(|name| format!("{path}/{name}")));
    }
    Ok(())
}

/// This additional key never admits the physics itself.
pub const KEY: &str = "physics.ras2025_explicit.infiltration";

/// The only operations Mode 2b needs from the 2D loss implementation.
pub trait Model: std::fmt::Debug + Send + Sync {
    fn method(&self) -> &'static str;
    fn start(&self) -> Box<dyn State + '_>;
}

pub trait State: Send + Sync {
    /// Replace gross rates in ft/s by excess, starting from the last accepted state.
    fn route_trial(&mut self, dt: f64, rates: &mut [f64]) -> Result<(), String>;
    fn accept_trial(&mut self);
}

type ReadModel = fn(&H5, &str, usize) -> Result<Arc<dyn Model>, String>;

/// A distinct grant from the physics token. Only this reader can construct a Layer.
pub struct Extension(ReadModel);

impl Extension {
    pub fn from_allowed_features<'a>(
        mut keys: impl Iterator<Item = &'a str>,
        read: ReadModel,
    ) -> Option<Self> {
        keys.any(|k| k == KEY).then_some(Self(read))
    }

    pub fn read(&self, h: &H5, area: &str, cells: usize) -> Result<Layer, Mode2Error> {
        let base = format!("{AREAS}/{area}");
        let model = if h.exists(&format!("{base}/Infiltration")).map_err(bad)? {
            Some((self.0)(h, area, cells).map_err(bad)?)
        } else if h
            .exists(&format!("{base}/Percent Impervious"))
            .map_err(bad)?
        {
            return Err(bad(format!(
                "{base}: Percent Impervious requires Infiltration"
            )));
        } else {
            // Uncovered areas in a mixed plan still contribute gross rain to the ledger.
            None
        };
        Ok(Layer { model, cells })
    }
}

#[derive(Debug, Clone)]
pub struct Layer {
    model: Option<Arc<dyn Model>>,
    pub(super) cells: usize,
}

impl Layer {
    pub fn method(&self) -> &'static str {
        self.model.as_ref().map_or("none", |model| model.method())
    }
}

/// Whole-run volumes in ftÂ³. A soil reset never clears these counters.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Volumes {
    pub gross: f64,
    pub loss: f64,
    pub excess: f64,
    pub missed: f64,
}

// Compensate each independent sum, both across steps and across cells. In particular,
// preserve a small loss on a nearly impervious cell instead of subtracting two storm totals.
#[derive(Clone, Copy, Default)]
struct Sum {
    total: Volumes,
    error: Volumes,
}

impl Sum {
    fn add(&mut self, v: Volumes) {
        fn add(sum: &mut f64, error: &mut f64, value: f64) {
            let y = value - *error;
            let next = *sum + y;
            *error = (next - *sum) - y;
            *sum = next;
        }
        let (t, e) = (&mut self.total, &mut self.error);
        add(&mut t.gross, &mut e.gross, v.gross);
        add(&mut t.loss, &mut e.loss, v.loss);
        add(&mut t.excess, &mut e.excess, v.excess);
        add(&mut t.missed, &mut e.missed, v.missed);
    }
}

impl std::iter::Sum for Volumes {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        let mut sum = Sum::default();
        for v in iter {
            sum.add(v);
        }
        sum.total
    }
}

impl Volumes {
    pub(super) fn check(&self) -> Result<(), Mode2Error> {
        if ![self.gross, self.loss, self.excess, self.missed]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0)
            || (self.gross - (self.loss + self.excess)).abs() > 8.0 * f64::EPSILON * self.gross
            || self.missed > self.excess
        {
            return Err(Mode2Error::Solver(format!(
                "inconsistent rain volumes {self:?}"
            )));
        }
        Ok(())
    }
}

/// One transaction per proposed global step. All local levels and refinements use
/// the same proposal. A shorter retry replaces it without accepting it.
pub(super) struct Storm<'a> {
    state: Option<Box<dyn State + 'a>>,
    mean: Vec<f64>,
    pub excess: Vec<f64>,
    sums: Vec<Sum>,
}

impl<'a> Storm<'a> {
    pub fn new(p: &'a Problem) -> Option<Self> {
        let layer = p.infiltration.as_ref()?;
        Some(Self {
            state: layer.model.as_ref().map(|model| model.start()),
            mean: vec![],
            excess: vec![0.0; p.mesh.nc],
            sums: vec![Sum::default(); p.mesh.nc],
        })
    }

    pub fn trial(&mut self, rain: &Rain, now: i64, ticks: i64) -> Result<(), Mode2Error> {
        rain.mean(now, ticks, &mut self.mean);
        for (rate, &col) in self.excess.iter_mut().zip(&rain.column) {
            *rate = self.mean[col as usize];
        }
        if let Some(state) = &mut self.state {
            state
                .route_trial(seconds(ticks), &mut self.excess)
                .map_err(Mode2Error::Solver)?;
        }
        Ok(())
    }

    pub fn accept(&mut self, rain: &Rain, areas: &[f64], flow: &[f64], dt: f64) {
        if let Some(state) = &mut self.state {
            state.accept_trial();
        }
        for (c, sum) in self.sums.iter_mut().enumerate() {
            let gross = self.mean[rain.column[c] as usize];
            let excess = self.excess[c];
            let falls = excess * areas[c];
            sum.add(Volumes {
                gross: gross * areas[c] * dt,
                loss: (gross - excess) * areas[c] * dt,
                excess: falls * dt,
                missed: (falls - flow[c]) * dt,
            });
        }
    }

    pub fn finish(self) -> Vec<Volumes> {
        self.sums.into_iter().map(|sum| sum.total).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::super::problem::TICKS_PER_SECOND;
    use super::*;

    #[test]
    fn a_rejected_proposal_neither_spends_the_loss_nor_books_water() {
        // One foot of initial abstraction. Explicitly take a shorter retry
        // across a change in rate, then spend the rest of the abstraction.
        struct Bucket {
            remaining: f64,
            trial: f64,
        }
        impl State for Bucket {
            fn route_trial(&mut self, dt: f64, rates: &mut [f64]) -> Result<(), String> {
                let loss = (rates[0] * dt).min(self.remaining);
                self.trial = self.remaining - loss;
                rates[0] -= loss / dt;
                Ok(())
            }
            fn accept_trial(&mut self) {
                self.remaining = self.trial;
            }
        }
        let t = TICKS_PER_SECOND;
        let rain = Rain {
            column: vec![0],
            columns: 1,
            ticks: vec![0, t],
            rate: vec![21600., 43200.],
            ratio: 1.0,
        };
        let mut storm = Storm {
            state: Some(Box::new(Bucket {
                remaining: 1.,
                trial: 0.,
            })),
            mean: vec![],
            excess: vec![0.],
            sums: vec![Sum::default()],
        };
        storm.trial(&rain, 0, 2 * t).unwrap();
        assert_eq!(storm.excess, [0.25]);
        storm.trial(&rain, 0, t).unwrap();
        assert_eq!(storm.excess, [0.]);
        storm.accept(&rain, &[10.], &[0.], 1.);
        storm.trial(&rain, t, t).unwrap();
        assert_eq!(storm.excess, [0.5]);
        storm.accept(&rain, &[10.], &[0.], 1.);
        assert_eq!(
            storm.finish(),
            [Volumes {
                gross: 15.,
                loss: 10.,
                excess: 5.,
                missed: 5.
            }]
        );
    }

    #[test]
    fn independent_totals_keep_small_losses_and_reject_inconsistent_ledgers() {
        let large = Volumes {
            gross: 1e16,
            excess: 1e16,
            ..Volumes::default()
        };
        let small = Volumes {
            gross: 1.,
            loss: 1.,
            ..Volumes::default()
        };
        let v: Volumes = std::iter::once(large)
            .chain(std::iter::repeat_n(small, 1000))
            .sum();
        assert_eq!(v.gross, 1e16 + 1000.);
        assert_eq!(v.loss, 1000.);
        v.check().unwrap();
        for bad in [
            Volumes { loss: 0., ..v },
            Volumes { missed: 2e16, ..v },
            Volumes {
                gross: f64::NAN,
                ..v
            },
        ] {
            assert!(bad.check().is_err());
        }
    }
}
