//! Weir-equation overflow of same-mesh connections on SWE-ELM (`Use 2D for Overflow = 0`).
//!
//! The connection faces carry the broad-crested weir flow of [`EquationOverflow`] between the
//! water surfaces of their two cells, in place of the momentum equation. As on the diffusion-wave
//! route the flow is held through one sweep, evaluated again at the stage the sweep gave, blended
//! with the flow held before (`gate_coupling`), and the step does not end while a connection's
//! flow still moves by more than the plan's 1D-2D flow tolerances. That coupling is an assumption
//! on SWE-ELM: no HEC-RAS value of a single sweep has been compared with it.

use crate::dw::Transfer;
use crate::gate_coupling::{FlowTolerance, relax};
use crate::same_mesh_link::SameMeshLink;
use crate::same_mesh_weir::EquationOverflow;
use std::collections::BTreeMap;

/// The flow a weir face holds through a sweep.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Held {
    /// From the face's first cell to its second, cfs.
    pub(super) discharge: f64,
    /// The section over the crest that carries it, ft2.
    pub(super) area: f64,
    /// The velocity the face keeps, ft/s: positive from the head water to the tail water of the
    /// connection whichever way the mesh face points. HEC-RAS 7.0.2 writes it so on all 540 wet
    /// face rows of Millstone p08 and the derived BaldEagle Sayers Dam, and the momentum of the
    /// cells beside the connection follows it (Millstone p08).
    pub(super) velocity: f64,
}

/// The weir-equation connections of an area and the flows of the present step.
#[derive(Debug, Clone)]
pub(super) struct WeirFaces {
    /// Each weir with the index of its connection.
    weirs: Vec<(usize, EquationOverflow)>,
    tolerance: FlowTolerance,
    /// The part of the flow a combined warm-up step moves.
    fraction: f32,
    held: Vec<Transfer>,
    faces: BTreeMap<usize, Held>,
    /// The stage of the last evaluation.
    used: Vec<f64>,
}

impl WeirFaces {
    /// `None` without a weir-equation connection.
    pub(super) fn of(
        links: &[SameMeshLink],
        tolerance: Option<FlowTolerance>,
    ) -> Result<Option<Self>, String> {
        let weirs: Vec<_> = links
            .iter()
            .enumerate()
            .filter_map(|(k, link)| Some((k, link.equation_overflow()?.clone())))
            .collect();
        if weirs.is_empty() {
            return Ok(None);
        }
        Ok(Some(Self::new(
            weirs,
            tolerance.ok_or("a same-mesh weir without flow tolerances")?,
        )))
    }

    fn new(weirs: Vec<(usize, EquationOverflow)>, tolerance: FlowTolerance) -> Self {
        Self {
            weirs,
            tolerance,
            fraction: 1.0,
            held: Vec::new(),
            faces: BTreeMap::new(),
            used: Vec::new(),
        }
    }

    pub(super) fn set_fraction(&mut self, fraction: f32) {
        self.fraction = fraction;
    }

    fn evaluate(&mut self, stage: &[f64]) -> Vec<Transfer> {
        self.used.clear();
        self.used.extend_from_slice(stage);
        let mut all = Vec::new();
        for (group, weir) in &self.weirs {
            all.extend(
                weir.transfers(stage)
                    .into_iter()
                    .map(|t| Transfer { group: *group, ..t }),
            );
        }
        if self.fraction != 1.0 {
            for t in &mut all {
                t.set_headwater_flow(self.fraction * t.headwater_flow());
                t.evaluated *= self.fraction;
            }
        }
        all
    }

    fn hold(&mut self, transfers: Vec<Transfer>, stage: &[f64]) {
        self.faces.clear();
        for (_, weir) in &self.weirs {
            for (face, area) in weir.velocity_sections(stage) {
                self.faces.insert(
                    face,
                    Held {
                        discharge: 0.0,
                        area,
                        velocity: 0.0,
                    },
                );
            }
        }
        for t in &transfers {
            let held = self.faces.get_mut(&t.face).expect("a weir face");
            held.discharge = t.sign * t.discharge;
            if held.area <= 0.0 {
                // A blended flow that outlasts its head keeps a section to pass through.
                held.area = held.discharge.abs();
            }
            if held.area > 0.0 {
                held.velocity = f64::from(t.headwater_flow()) / held.area;
            }
        }
        self.held = transfers;
    }

    /// Take the flows at the stage a step starts from.
    pub(super) fn begin_step(&mut self, stage: &[f64]) {
        let transfers = self.evaluate(stage);
        self.hold(transfers, stage);
    }

    /// Take the flows at the stage `sweep` sweeps gave. Returns whether a connection's flow still
    /// moves, so that the step cannot end.
    pub(super) fn after_sweep(&mut self, stage: &[f64], sweep: usize) -> Result<bool, String> {
        let mut transfers = self.evaluate(stage);
        let moving = relax(&mut transfers, &self.held, sweep, self.tolerance)?;
        self.hold(transfers, stage);
        Ok(moving)
    }

    pub(super) fn get(&self, face: usize) -> Option<Held> {
        self.faces.get(&face).copied()
    }

    /// Every weir face with the flow it holds.
    pub(super) fn iter(&self) -> impl Iterator<Item = (usize, Held)> + '_ {
        self.faces.iter().map(|(&face, &held)| (face, held))
    }

    /// The transfers of connection `link` as the last sweep took them.
    pub(super) fn taken(&self, link: usize) -> Vec<Transfer> {
        self.held
            .iter()
            .filter(|t| t.group == link)
            .copied()
            .collect()
    }

    /// The stage those transfers were evaluated at; empty before any step.
    pub(super) fn used(&self) -> &[f64] {
        &self.used
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOLERANCE: FlowTolerance = FlowTolerance {
        relative: 0.01,
        minimum: 0.1,
    };

    /// A 4 ft level crest at 100 ft with coefficient 3 on face 0, head water in cell 0.
    fn weirs() -> WeirFaces {
        WeirFaces::new(
            vec![(2, EquationOverflow::level(100.0, 1.0, true))],
            TOLERANCE,
        )
    }

    #[test]
    fn a_step_holds_the_flow_at_its_start_and_blends_the_next_ones() {
        let mut weirs = weirs();
        assert!(weirs.used().is_empty());
        weirs.begin_step(&[104.0, 100.0]);
        assert_eq!(
            weirs.get(0),
            Some(Held {
                discharge: 96.0,
                area: 16.0,
                velocity: 6.0
            })
        );
        assert_eq!(weirs.get(1), None);
        assert_eq!(weirs.taken(2).len(), 1);
        assert!(weirs.taken(0).is_empty());
        // The second sweep's flow is C L H^1.5 = 12 at a 1 ft head, blended with a tenth of the
        // flow held before; the change is far above both tolerances.
        assert!(weirs.after_sweep(&[101.0, 100.0], 1).unwrap());
        let held = weirs.get(0).unwrap();
        assert!((held.discharge - (0.9 * 12.0 + 0.1 * 96.0)).abs() < 1e-4);
        assert_eq!(held.area, 4.0);
        assert_eq!(weirs.used(), [101.0, 100.0]);
        // The same stage again: the flow as evaluated no longer moves, the blend settles.
        for sweep in 2..40 {
            weirs.after_sweep(&[101.0, 100.0], sweep).unwrap();
        }
        assert!(!weirs.after_sweep(&[101.0, 100.0], 40).unwrap());
    }

    #[test]
    fn a_warm_up_step_moves_its_part_and_reverse_flow_changes_sign() {
        let mut weirs = weirs();
        weirs.set_fraction(0.25);
        weirs.begin_step(&[104.0, 100.0]);
        assert_eq!(weirs.get(0).unwrap().discharge, 24.0);
        weirs.set_fraction(1.0);
        weirs.begin_step(&[100.0, 104.0]);
        assert_eq!(weirs.get(0).unwrap().discharge, -96.0);
    }

    #[test]
    fn a_blended_flow_above_a_dry_crest_keeps_a_section() {
        let mut weirs = weirs();
        weirs.begin_step(&[104.0, 100.0]);
        weirs.after_sweep(&[99.0, 98.0], 1).unwrap();
        let held = weirs.get(0).unwrap();
        assert!(held.discharge > 0.0);
        assert_eq!(held.area, held.discharge);
    }
}
