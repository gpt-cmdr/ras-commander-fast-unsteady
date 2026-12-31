//! Constant hydrographs for one solve of a shared plan. Only the calling storm's
//! parsed lines change. The pooled geometry and input HDF stay immutable.

use super::{BoundaryKind, BoundaryLine, Hydrograph, InternalLine, Ordinates, read_with_reach};
use crate::geometry::Geometry;
use fast_unsteady_bundle::{
    Bundle, precipitation_hydrograph,
    units::{Quantity, UnitSystem},
};
use std::cell::RefCell;
use std::collections::BTreeMap;

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Flow,
    Outlet,
    Ambiguous,
}

/// The active 2D lines of the plan, checked once before any storm starts.
pub struct Lines {
    units: UnitSystem,
    names: BTreeMap<String, Kind>,
}

impl Lines {
    pub fn read(bundle: &Bundle) -> Result<Self, String> {
        let units = UnitSystem::of(&bundle.summary.units_system).ok_or("unknown plan units")?;
        let geometry = Geometry::from_bundle(bundle)?;
        // Use the model reader for face membership, line numbers and hydrograph checks.
        // Reading internal lines here identifies them. The solve still requires their grant.
        let mut internal = Vec::new();
        let external = read_with_reach(
            bundle,
            &geometry,
            true,
            precipitation_hydrograph::present(bundle)?,
            Some(&mut internal),
        )?;
        let mut names = BTreeMap::new();
        let mut add = |name, kind| {
            names
                .entry(name)
                .and_modify(|k| *k = Kind::Ambiguous)
                .or_insert(kind);
        };
        for line in external.into_iter().flatten() {
            add(
                line.name,
                match line.kind {
                    BoundaryKind::Flow { .. } => Kind::Flow,
                    BoundaryKind::NormalDepth { .. } | BoundaryKind::Stage { .. } => Kind::Outlet,
                },
            );
        }
        for line in internal.into_iter().flatten() {
            add(line.name, Kind::Flow);
        }
        Ok(Self { units, names })
    }

    /// Resolve names and round each ordinate as a float32 table in the plan's units.
    pub fn prepare(
        &self,
        flows: &BTreeMap<String, f64>,
        stages: &BTreeMap<String, f64>,
    ) -> Result<Constants, String> {
        let mut values = BTreeMap::new();
        for (map, want, quantity) in [
            (flows, Kind::Flow, Quantity::Volume),
            (stages, Kind::Outlet, Quantity::Length),
        ] {
            for (name, &value) in map {
                match self.names.get(name) {
                    None => {
                        let valid = self.names.keys().collect::<Vec<_>>();
                        return Err(format!(
                            "unknown 2D BC line {name:?}, valid names: {valid:?}"
                        ));
                    }
                    Some(Kind::Ambiguous) => return Err(format!("ambiguous 2D BC line {name:?}")),
                    Some(kind) if *kind == want => {}
                    Some(_) if want == Kind::Flow => {
                        return Err(format!(
                            "flows requires a Flow Hydrograph on BC line {name:?}"
                        ));
                    }
                    Some(_) => {
                        return Err(format!(
                            "stages requires an external Normal Depth or Stage Hydrograph on BC line {name:?}"
                        ));
                    }
                }
                let mut ordinate = value as f32;
                if self.units == UnitSystem::Si {
                    ordinate = quantity.to_us_f32(ordinate);
                }
                if !ordinate.is_finite()
                    || (value != 0.0 && ordinate == 0.0)
                    || (want == Kind::Flow && value < 0.0)
                {
                    return Err(format!(
                        "invalid hydrograph ordinate {value} for BC line {name:?}"
                    ));
                }
                values.insert(name.clone(), (want, ordinate));
            }
        }
        Ok(Constants(values))
    }
}

/// Prepared ordinates in solver units. A single table row holds at every time,
/// including before the first event step and during the initial-condition ramp.
#[derive(Clone)]
pub struct Constants(BTreeMap<String, (Kind, f32)>);

thread_local! {
    static CURRENT: RefCell<Option<Constants>> = const { RefCell::new(None) };
}

impl Constants {
    /// Scope the member to both admission and execution, including a worker reused after a panic.
    pub fn during<T>(&self, solve: impl FnOnce() -> T) -> T {
        struct Restore(Option<Constants>);
        impl Drop for Restore {
            fn drop(&mut self) {
                CURRENT.set(self.0.take());
            }
        }
        let _restore = Restore(CURRENT.replace(Some(self.clone())));
        solve()
    }
}

pub(super) fn apply(
    external: &mut [Vec<BoundaryLine>],
    internal: Option<&mut Vec<Vec<InternalLine>>>,
) -> Result<(), String> {
    CURRENT.with_borrow(|current| {
        let Some(Constants(values)) = current else {
            return Ok(());
        };
        let constant = |value| Hydrograph {
            origin_seconds: 0.0,
            times: vec![0.0],
            values: Ordinates::Table(vec![value]),
        };
        let mut applied = 0;
        for line in external.iter_mut().flatten() {
            let Some(&(kind, value)) = values.get(&line.name) else {
                continue;
            };
            match (&mut line.kind, kind) {
                (BoundaryKind::Flow { series, .. }, Kind::Flow)
                | (BoundaryKind::Stage { series, .. }, Kind::Outlet) => *series = constant(value),
                (BoundaryKind::NormalDepth { .. }, Kind::Outlet) => {
                    line.kind = BoundaryKind::Stage {
                        series: constant(value),
                        use_initial_stage: true,
                    };
                }
                _ => return Err(format!("BC line {:?} changed type", line.name)),
            }
            applied += 1;
        }
        if let Some(lines) = internal {
            for line in lines.iter_mut().flatten() {
                if let Some(&(Kind::Flow, value)) = values.get(&line.name) {
                    line.series = constant(value);
                    applied += 1;
                }
            }
        }
        if applied != values.len() {
            return Err("could not apply every requested 2D boundary override".into());
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn si_ordinates_round_in_plan_units_before_conversion() {
        let lines = Lines {
            units: UnitSystem::Si,
            names: BTreeMap::from([("In".into(), Kind::Flow), ("Out".into(), Kind::Outlet)]),
        };
        let values = lines
            .prepare(
                &BTreeMap::from([("In".into(), 130.7)]),
                &BTreeMap::from([("Out".into(), -2.3)]),
            )
            .unwrap();
        assert_eq!(values.0["In"].1, Quantity::Volume.to_us_f32(130.7));
        assert_eq!(values.0["Out"].1, Quantity::Length.to_us_f32(-2.3));
        assert!(
            lines
                .prepare(&BTreeMap::from([("In".into(), 1.0e38)]), &BTreeMap::new())
                .is_err()
        );
    }
}
