use crate::pool::HagerWeir;
use fast_unsteady_bundle::Bundle;
use fast_unsteady_results::{LateralPoolValues, LateralWeirSeries, ResultsTree};

pub(crate) struct PoolSample<'a> {
    pub headwater_stage_ft: &'a [f32],
    pub headwater_flow_cfs: [f32; 2],
    pub assembly_stage_ft: f32,
    pub previous_stage_ft: f32,
    pub accepted_stage_ft: f32,
    pub elapsed_days: f32,
}

pub(crate) struct PoolOutput {
    name: String,
    schematic_names: Vec<String>,
    area_acres: f32,
    datum_ft: f32,
    minimum: [f32; 2],
    maximum: [f32; 2],
    weir: [LateralWeirSeries; 3],
    assembly: [Vec<[f32; 6]>; 3],
    accepted: [Vec<f32>; 3],
}

impl PoolOutput {
    pub(crate) fn read(bundle: &Bundle) -> Result<Self, String> {
        const ATTRS: &str = "Geometry/Storage Areas/Attributes";
        let names = bundle.h5.compound_strings(ATTRS, &["Name"])?;
        let [name] = names.as_slice() else {
            return Err("Q1D lateral output requires one named storage area".into());
        };
        let areas = bundle.h5.compound_f32(ATTRS, "Avg Area")?;
        let elevations = bundle.h5.compound_f32(ATTRS, "Min Elev")?;
        let schematic_names = bundle
            .h5
            .compound_strings(
                "Geometry/GeomPreprocess/Node Info/Node Attributes",
                &["River", "Reach", "Station", "Name", "Type"],
            )?
            .into_iter()
            .map(|row| match row[4].as_str() {
                "Cross Section" => Ok(format!("{} {} {} XS", row[0], row[1], row[2])),
                "Lateral Struct" => Ok(format!("{} {} {} LS", row[0], row[1], row[2])),
                "Storage Area" => Ok(format!("{} SA", row[3])),
                kind => Err(format!(
                    "Q1D lateral output has unsupported schematic node {kind}"
                )),
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            name: name[0].clone(),
            schematic_names,
            area_acres: areas[0],
            datum_ft: elevations[0],
            minimum: [f32::INFINITY, 0.0],
            maximum: [f32::NEG_INFINITY, 0.0],
            weir: Default::default(),
            assembly: Default::default(),
            accepted: Default::default(),
        })
    }

    pub(crate) fn volume_acre_ft(&self, stage_ft: f32) -> f32 {
        (stage_ft - self.datum_ft).max(0.0) * self.area_acres
    }

    pub(crate) fn summary_volume_acre_ft(&self, stage_ft: f32) -> f64 {
        let volume_ft3 = (stage_ft - self.datum_ft) * (self.area_acres * 43_560.0);
        f64::from(volume_ft3 / 43_560.0)
    }

    pub(crate) fn record(
        &mut self,
        weir: &HagerWeir,
        sample: PoolSample<'_>,
        energy: &[f32],
        steady_pool_flow: f32,
        cadence: [bool; 3],
    ) {
        let accepted = sample.accepted_stage_ft;
        let days = sample.elapsed_days;
        if accepted < self.minimum[0] {
            self.minimum = [accepted, days];
        }
        if accepted > self.maximum[0] {
            self.maximum = [accepted, days];
        }
        let pool_stage = sample.previous_stage_ft;
        let volume = self.volume_acre_ft(pool_stage);
        for (i, save) in cadence.into_iter().enumerate() {
            if !save {
                continue;
            }
            let lateral = weir.record(
                &mut self.weir[i],
                sample.headwater_stage_ft,
                sample.headwater_flow_cfs,
                sample.assembly_stage_ft,
                energy,
            );
            let net_flow = if days == 0.0 {
                steady_pool_flow
            } else {
                lateral
            };
            self.assembly[i].push([
                pool_stage,
                net_flow,
                net_flow.max(0.0),
                (-net_flow).max(0.0),
                self.area_acres,
                volume,
            ]);
            self.accepted[i].push(accepted);
        }
    }

    pub(crate) fn write(&self, weir: &HagerWeir, tree: &mut ResultsTree) {
        LateralPoolValues {
            name: &self.name,
            schematic_names: &self.schematic_names,
            weir: weir.result(&self.weir),
            assembly: self.assembly.each_ref().map(Vec::as_slice),
            accepted_stage: self.accepted.each_ref().map(Vec::as_slice),
            minimum: self.minimum,
            maximum: self.maximum,
            last_iteration: 0,
            max_iteration: 0,
        }
        .write(tree);
    }
}
