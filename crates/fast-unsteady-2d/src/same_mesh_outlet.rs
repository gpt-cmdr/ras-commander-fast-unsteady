//! The outlet rating curve of a same-mesh connection.
//!
//! HEC-RAS lets a connection carry, beside its gates, an outlet whose flow is a table of the
//! head-water stage (`Geometry/Structures/Outlet Rating Curves`). The rules below are read from
//! one-core HEC-RAS 7.0.2 results: a 2D flood model (121 rows, 12 ordinates, up to
//! 1,056 cfs) and five BaldEagle p06 plans with an added curve.
//!
//! - The stage is the reported head-water surface at the face point that starts the interval
//!   holding the curve's station, that is the mean of the two head-water cells beside that point
//!   (`point_stage`), wherever in the interval the station is, and not the stage of the interval's
//!   own cell. The tail water does not enter: the flow stays positive with the tail water above the
//!   head water.
//! - The flow is linear between the ordinates, and the last interval goes on above the table.
//! - The whole flow leaves the interval's head-water cell and enters its tail-water cell. The width
//!   HEC-RAS stores with the curve does not spread it.
//! - It is evaluated and relaxed with the gate openings of the structure (`gate_coupling`), and its
//!   relaxed value is the last column of `Structure Variables`.
//!
//! HEC-RAS 7.0.2 stops before the run when the first ordinate is below the head-water cell
//! ("has a rating curve with a starting flow elevation lower than the cell it is connected to"),
//! so such a curve is refused here too.

use crate::dw::{Transfer, TransferMode};
use crate::geometry::FlowArea;
use crate::mesh::Mesh;
use crate::same_mesh_layout::SameMeshLayout;
use crate::same_mesh_link::point_stage;
use crate::same_mesh_weir::WeirWater;
use fast_unsteady_bundle::hdf::H5;

const CURVES: &str = "Geometry/Structures/Outlet Rating Curves/Attributes";
const RANGES: &str = "Geometry/Structures/Outlet Rating Curves/Rating Curve Info";
const VALUES: &str = "Geometry/Structures/Outlet Rating Curves/Rating Curve Values";

/// One row of the outlet rating curve table.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CurveRecord {
    /// Row of the structure in `Geometry/Structures/Attributes`.
    pub(crate) structure: usize,
    pub(crate) station: f32,
    /// The curve is entered with the head-water flow, not its stage.
    pub(crate) by_flow: bool,
    /// (head-water stage, flow).
    pub(crate) curve: Vec<[f32; 2]>,
}

impl CurveRecord {
    /// Every curve of the plan, in table order.
    pub(crate) fn read_all(h: &H5) -> Result<Vec<Self>, String> {
        if h.shape(CURVES)?.is_none_or(|s| s.first() == Some(&0)) {
            return Ok(Vec::new());
        }
        let ids = h.compound_number(CURVES, "Structure ID")?;
        let flags = h.compound_number(CURVES, "Is Flow")?;
        let stations = h.compound_f32(CURVES, "Station")?;
        let (shape, ranges) = h.i32_array(RANGES)?;
        let (columns, values) = h.f32_array(VALUES)?;
        if shape != [ids.len() as u64, 2] || !matches!(columns.as_slice(), [_, 2]) {
            return Err(format!("{CURVES}: the curve tables do not fit the rows"));
        }
        let values = values.as_chunks::<2>().0;
        let mut out = Vec::with_capacity(ids.len());
        for (i, &[start, count]) in ranges.as_chunks::<2>().0.iter().enumerate() {
            let curve = usize::try_from(start)
                .ok()
                .zip(usize::try_from(count).ok())
                .and_then(|(start, count)| values.get(start..start.checked_add(count)?))
                .ok_or_else(|| format!("{RANGES}: row {i} is outside {VALUES}"))?;
            out.push(Self {
                structure: ids[i] as usize,
                station: stations[i],
                by_flow: flags[i] != 0.0,
                curve: curve.to_vec(),
            });
        }
        Ok(out)
    }

    /// What keeps this curve outside the form compared with HEC-RAS, apart from its connection.
    pub(crate) fn disqualifiers(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.by_flow {
            out.push("an outlet rating curve against flow (stage only)".to_owned());
        }
        let rises = self.curve.iter().flatten().all(|v| v.is_finite())
            && self.curve.windows(2).all(|w| w[0][0] < w[1][0]);
        if self.curve.len() < 2 || !rises || !self.station.is_finite() {
            out.push("an outlet rating curve without two ordinates of rising stage".to_owned());
        } else if self.curve[0][1] != 0.0 {
            // HEC-RAS 7.0.2 holds the first flow at every lower stage, a dry cell's included, and
            // takes that cell far below its bed (BaldEagle p06 with an added curve from 250 cfs).
            out.push(format!(
                "an outlet rating curve that starts at {} cfs (from zero only)",
                self.curve[0][1]
            ));
        } else if self.curve.windows(2).any(|w| w[0][1] > w[1][1]) {
            out.push("an outlet rating curve whose flow falls".to_owned());
        }
        out
    }
}

/// The outlet rating curve of one connection, bound to its face interval.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct OutletCurve {
    /// Position in `SameMeshLayout::faces` of the interval that holds the curve's station.
    pub(crate) interval: usize,
    pub(crate) face: usize,
    curve: Vec<[f32; 2]>,
}

impl OutletCurve {
    /// The curve of the connection `layout`, if it has one.
    pub(crate) fn read(
        h: &H5,
        area: &FlowArea,
        layout: &SameMeshLayout,
    ) -> Result<Option<Self>, String> {
        let mut own = CurveRecord::read_all(h)?
            .into_iter()
            .filter(|record| record.structure == layout.structure);
        let Some(record) = own.next() else {
            return Ok(None);
        };
        let refused = |reason: String| Err(format!("{}: {reason}", layout.name));
        if own.next().is_some() {
            return refused("more than one outlet rating curve".to_owned());
        }
        if let Some(reason) = record.disqualifiers().into_iter().next() {
            return refused(reason);
        }
        let outlet = Self::bind(record, layout);
        let cell = layout.headwater_cells[outlet.interval];
        let bed = area.mesh.cells[cell].minimum_elevation;
        let first = outlet.curve[0][0];
        if first < bed {
            return refused(format!(
                "the outlet rating curve starts at {first} ft, below its head-water cell {cell} \
                 ({bed} ft); HEC-RAS does not run such a plan"
            ));
        }
        Ok(Some(outlet))
    }

    pub(crate) fn bind(record: CurveRecord, layout: &SameMeshLayout) -> Self {
        let interval = layout.interval(record.station);
        Self {
            interval,
            face: layout.faces[interval],
            curve: record.curve,
        }
    }

    /// The flow at the head-water stage `stage`.
    fn at(&self, stage: f32) -> f32 {
        if stage <= self.curve[0][0] {
            return self.curve[0][1];
        }
        let above = self.curve.partition_point(|row| row[0] <= stage);
        let i = above.min(self.curve.len() - 1);
        let [[z0, q0], [z1, q1]] = [self.curve[i - 1], self.curve[i]];
        q0 + (stage - z0) / (z1 - z0) * (q1 - q0)
    }

    /// The flow from head water to tail water.
    pub(crate) fn flow(&self, layout: &SameMeshLayout, water: WeirWater) -> f32 {
        let cells = &layout.headwater_cells;
        self.at(point_stage(water.stage, cells, water.beds, self.interval))
    }

    /// The transfer of the curve, held through an outer iteration without a tangent like a gate's.
    /// It is given at zero flow too: relaxation needs the same transfers at every evaluation.
    pub(crate) fn transfer(
        &self,
        layout: &SameMeshLayout,
        mesh: &Mesh,
        water: WeirWater,
    ) -> Transfer {
        let flow = self.flow(layout, water);
        let cells = mesh.faces[self.face].cells;
        let headwater = layout.headwater_cells[self.interval];
        let toward = if cells[0] == headwater { 1.0 } else { -1.0 };
        Transfer {
            face: self.face,
            cell: headwater,
            sign: toward,
            discharge: f64::from(flow),
            slope: 0.0,
            toward,
            group: 0,
            mode: TransferMode::AddBetweenCells { cells },
            evaluated: flow,
            open_area: 0.0,
            submergence: 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A curve of 12 ordinates that starts at zero.
    fn curve_record() -> CurveRecord {
        let curve = [
            [101.5, 0.0],
            [102.5, 2600.0],
            [103.0, 4000.0],
            [103.5, 5300.0],
            [104.0, 6500.0],
            [104.5, 7600.0],
            [105.0, 8900.0],
            [105.5, 10100.0],
            [106.0, 11500.0],
            [106.5, 13000.0],
            [107.0, 14700.0],
            [108.0, 18200.0],
        ];
        CurveRecord {
            structure: 0,
            station: 53.5,
            by_flow: false,
            curve: curve.to_vec(),
        }
    }

    /// Two face intervals; the second holds the curve's station.
    fn layout() -> SameMeshLayout {
        SameMeshLayout {
            name: "Dam".into(),
            structure: 0,
            area: 0,
            node_pointer: 2,
            face_points: vec![10, 11, 12],
            stations: vec![8.6586, 48.4187, 107.24],
            faces: vec![5, 6],
            headwater_cells: vec![0, 1],
            tailwater_cells: vec![2, 3],
            crest: Vec::new(),
            gates: Vec::new(),
        }
    }

    #[test]
    fn the_curve_is_linear_and_goes_on_above_its_last_ordinate() {
        let outlet = OutletCurve::bind(curve_record(), &layout());
        assert_eq!((outlet.interval, outlet.face), (1, 6));
        for (stage, flow) in [
            (90.0, 0.0),
            (101.5, 0.0),
            (101.75, 650.0),
            (102.5, 2600.0),
            (102.75, 3300.0),
            (108.0, 18200.0),
            // BaldEagle p06 with an added curve: the last interval goes on, up to 12 ft above it.
            (110.0, 25200.0),
        ] {
            assert_eq!(outlet.at(stage), flow, "{stage}");
        }
    }

    #[test]
    fn a_curve_outside_the_compared_form_is_named() {
        let named = |change: &dyn Fn(&mut CurveRecord), text: &str| {
            let mut record = curve_record();
            change(&mut record);
            let found = record.disqualifiers();
            assert!(found.len() == 1 && found[0].contains(text), "{found:?}");
        };
        assert!(curve_record().disqualifiers().is_empty());
        named(&|r| r.by_flow = true, "against flow");
        named(&|r| r.curve.truncate(1), "two ordinates");
        named(&|r| r.curve[1][0] = 101.5, "rising stage");
        named(&|r| r.station = f32::NAN, "two ordinates");
        named(&|r| r.curve[2][1] = 100.0, "falls");
        named(&|r| r.curve[0][1] = 250.0, "starts at 250 cfs");
    }
}
