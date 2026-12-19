//! FD-side binding for a single reach whose upstream or downstream end is attached directly to
//! a 2D area.

use crate::Refusal;
use fast_unsteady_bundle::hdf::H5;

/// The reach end that a 2D area is attached to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DirectEnd {
    /// The area feeds the reach's first section (compiled end type 5).
    Upstream,
    /// The reach's last section drains into the area (compiled end type 7).
    Downstream,
}

const STRUCTURES: &str = "Geometry/Structures/Attributes";
const AREAS: &str = "Geometry/2D Flow Areas/Attributes";
const POOLS: &str = "Geometry/Storage Areas/Attributes";
const REACHES: &str = "Geometry/GeomPreprocess/Reach Connections";
const STORAGE: &str = "Geometry/GeomPreprocess/Storage Areas";
const IBC: &str = "Geometry/GeomPreprocess/IBC_CON";

pub(super) struct DirectUpstream<'a> {
    pub(super) pool_rows: &'a [i32],
    pub(super) laterals: Vec<usize>,
}

impl<'a> DirectUpstream<'a> {
    pub(super) fn read(hdf: &H5, rows: &'a [i32], end: DirectEnd) -> Result<Self, Refusal> {
        let key = match end {
            DirectEnd::Upstream => "network.direct_upstream_mesh",
            DirectEnd::Downstream => "network.direct_downstream_mesh",
        };
        if hdf.exists("Plan Data/Breach Data")? {
            return Err(Refusal::unsupported(
                "plan.breach",
                "breach data in a direct-coupled FD qualification bundle",
                "P4C",
            ));
        }
        let unsupported = |detail| Refusal::unsupported(key, detail, "P4C");
        let areas = hdf.compound_strings(AREAS, &["Name"])?;
        let pools = if hdf.exists(POOLS)? {
            hdf.compound_strings(POOLS, &["Name"])?
        } else {
            Vec::new()
        };
        let centerlines = hdf.compound_strings(
            "Geometry/River Centerlines/Attributes",
            &["US Type", "US Name", "DS Type", "DS Name"],
        )?;
        let [area] = areas.as_slice() else {
            return Err(unsupported("expected one attached 2D flow area"));
        };
        let [reach] = centerlines.as_slice() else {
            return Err(unsupported("expected one finite-difference reach"));
        };
        let area_id = i32::try_from(pools.len() + 1)
            .map_err(|_| Refusal::invalid("too many storage elements"))?;
        let ints = |name| {
            hdf.i32_array(&format!("{REACHES}/{name}"))
                .map(|(_, data)| data)
        };
        let attached = match end {
            DirectEnd::Upstream => {
                reach[..3] == ["2D Flow Area", area[0].as_str(), "External"]
                    && ints("IUSTYP")? == [5]
                    && ints("IDSTYP")? == [0]
                    && ints("NNUCON")? == [1]
                    && ints("IRUCON")?.first() == Some(&-area_id)
                    && ints("NUCON")?.first() == Some(&area_id)
            }
            DirectEnd::Downstream => {
                reach[0] == "External"
                    && reach[2..] == ["2D Flow Area", area[0].as_str()]
                    && ints("IUSTYP")? == [0]
                    && ints("IDSTYP")? == [7]
                    && ints("NNDCON")? == [1]
                    && ints("NNUCON")? == [0]
                    && ints("IRDCON")?.first() == Some(&-area_id)
                    && ints("NDCON")?.first() == Some(&area_id)
            }
        };
        if !attached {
            return Err(unsupported(match end {
                DirectEnd::Upstream => {
                    "expected a type-5 upstream mesh and external downstream end"
                }
                DirectEnd::Downstream => {
                    "expected an external upstream end and a type-7 downstream mesh"
                }
            }));
        }
        let [pool_rows @ .., 0] = rows else {
            return Err(unsupported("mesh element must have a zero skyline row"));
        };
        if pool_rows.len() != pools.len() || pool_rows.iter().any(|&row| row <= 0) {
            return Err(unsupported("real storage areas need positive skyline rows"));
        }
        let (_, reach_counts) = hdf.i32_array(&format!("{STORAGE}/NSAC"))?;
        if reach_counts.len() != rows.len()
            || reach_counts
                .split_last()
                .is_none_or(|(&mesh, real)| mesh != 1 || real.iter().any(|&count| count != 0))
        {
            return Err(unsupported(
                "only the mesh element may connect to a reach end",
            ));
        }

        if !hdf.exists(STRUCTURES)? {
            if !pools.is_empty() || hdf.exists(&format!("{IBC}/IBCTYP"))? {
                return Err(unsupported(
                    "structure geometry is absent for a reach with internal boundaries or pools",
                ));
            }
            return Ok(Self {
                pool_rows,
                laterals: Vec::new(),
            });
        }
        let geometry = hdf.compound_strings(STRUCTURES, &["Type", "DS Type", "DS SA/2D"])?;
        let (_, kinds) = hdf.i32_array(&format!("{IBC}/IBCTYP"))?;
        let (_, receivers) = hdf.i32_array(&format!("{IBC}/NLSCON"))?;
        let (_, schematic_nodes) = hdf.i32_array(&format!("{IBC}/snet_node_pt"))?;
        let structure_nodes = hdf.compound_number(STRUCTURES, "SNN ID")?;
        if [
            kinds.len(),
            receivers.len(),
            schematic_nodes.len(),
            structure_nodes.len(),
        ]
        .into_iter()
        .any(|len| len != geometry.len())
        {
            return Err(Refusal::invalid(
                "inconsistent direct-coupled FD structure arrays",
            ));
        }
        let mut connected = vec![false; pools.len()];
        let mut laterals = Vec::new();
        for (id, row) in geometry.iter().enumerate() {
            if f64::from(schematic_nodes[id]) != structure_nodes[id] {
                return Err(Refusal::invalid(
                    "mismatched internal boundary schematic node",
                ));
            }
            match (row[0].as_str(), kinds[id]) {
                ("Bridge", 5) if receivers[id] == 0 => {}
                ("Lateral", 3) if row[1] == "SA" => {
                    let pool = pools.iter().position(|pool| pool[0] == row[2]);
                    let Some(pool) = pool.filter(|&pool| {
                        i32::try_from(pool + 1).ok() == receivers[id].checked_neg()
                    }) else {
                        return Err(Refusal::invalid("mismatched lateral storage receiver"));
                    };
                    if !fast_unsteady_bundle::lateral_weir::supported_at(hdf, id)? {
                        return Err(unsupported("unsupported 1D lateral weir to a storage area"));
                    }
                    connected[pool] = true;
                    laterals.push(id);
                }
                _ => {
                    return Err(unsupported(
                        "expected rated bridges and 1D laterals to storage areas",
                    ));
                }
            }
        }
        if connected.contains(&false) {
            return Err(unsupported(
                "a real storage area has no supported lateral connection",
            ));
        }
        Ok(Self {
            pool_rows,
            laterals,
        })
    }
}

impl crate::model::Model {
    /// What a direct-upstream model represents on the 1D side, in this order: lateral weirs,
    /// bridges and storage-area pools. The direct route accounts `Geometry/Structures` rows by
    /// lateral weirs plus bridges and `Geometry/Storage Areas` rows by pools. Mesh laterals are
    /// not counted: a plan that has them does not balance and keeps its structure refusal.
    pub fn direct_shape(&self) -> (u64, u64, u64) {
        (
            self.lateral_weirs().count() as u64,
            self.bridges.len() as u64,
            self.storage.len() as u64,
        )
    }
}

#[cfg(test)]
mod tests {
    use crate::engine::Engine;
    use crate::model::Model;
    use fast_unsteady_bundle::{Bundle, hdf::H5};
    use std::collections::HashMap;
    use std::path::PathBuf;

    /// One recorded row per printed series: the first sample that differs from native
    /// (`None` when the series is bit-equal) and the largest difference.
    type Baseline = HashMap<String, (Option<usize>, f32)>;

    /// Parse the baseline file: `label | first unequal sample or "none" | max difference`, one
    /// series per line; blank lines and lines starting with `#` are ignored.
    fn parse_baseline(text: &str) -> Baseline {
        text.lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with('#'))
            .map(|line| {
                let [label, first, maximum] = line.split(" | ").collect::<Vec<_>>()[..] else {
                    panic!("baseline line needs `label | first | maximum`: {line}");
                };
                let first = (first != "none").then(|| first.parse().unwrap());
                (label.to_owned(), (first, maximum.parse().unwrap()))
            })
            .collect()
    }

    /// The replay may match native for longer or differ by less than the baseline, never the
    /// reverse. A fix that does better tightens the baseline file in the same change.
    fn ratchet(baseline: &Baseline, label: &str, first: Option<usize>, maximum: f32) {
        let &(recorded_first, recorded_maximum) = baseline
            .get(label)
            .unwrap_or_else(|| panic!("the baseline has no row for `{label}`"));
        let not_earlier = match (first, recorded_first) {
            (None, _) => true,
            (Some(_), None) => false,
            (Some(now), Some(then)) => now >= then,
        };
        assert!(
            not_earlier,
            "{label}: first unequal sample {first:?} is earlier than the baseline {recorded_first:?}"
        );
        assert!(
            maximum <= recorded_maximum,
            "{label}: max difference {maximum} is larger than the baseline {recorded_maximum}"
        );
    }

    #[test]
    #[ignore = "requires the retained BE17b bundle and native result"]
    fn bald_eagle_p17_fd_component() {
        let root = PathBuf::from(std::env::var_os("FAST_UNSTEADY_BE17B").expect("BE17b directory"));
        let bundle = Bundle::open(&root.join("BaldEagleDamBrk.p17.tmp.hdf"), None).unwrap();
        let native = H5::open(&root.join("BaldEagleDamBrk.p17.hdf")).unwrap();
        let model = Model::from_direct_upstream_mesh_bundle(&bundle).unwrap();
        assert_eq!(model.net.nrow, 140);
        assert_eq!(model.bridges.len(), 6);
        assert_eq!(model.lateral_weirs().count(), 7);
        assert_eq!(model.storage.len(), 2);
        for (pool, (name, row, initial)) in model.storage.iter().zip([
            ("193", Some(139), 559.7_f32),
            ("LockHaven", Some(140), 550.0_f32),
        ]) {
            assert_eq!(
                (pool.name.as_str(), pool.row, pool.initial),
                (name, row, initial)
            );
        }
        let base = fast_unsteady_results::BASE_TS;
        let (_, native_wse) = native
            .f32_array(&format!("{base}/Cross Sections/Water Surface"))
            .unwrap();
        let (_, native_flow) = native
            .f32_array(&format!("{base}/Cross Sections/Flow"))
            .unwrap();
        let (_, native_storage) = native
            .f32_array(&format!("{base}/Storage Areas/Water Surface"))
            .unwrap();
        let dss = "Results/Unsteady/Output/Output Blocks/DSS Hydrograph Output/Unsteady Time Series/Cross Sections";
        let (shape, inflow) = native.f32_array(&format!("{dss}/Flow")).unwrap();
        let width = shape[1] as usize;
        assert_eq!(shape[0] as usize, model.steps + 1);
        // A recorded baseline (see `ratchet`) turns the printed table into assertions.
        let baseline = std::env::var_os("FAST_UNSTEADY_FD_REPLAY_BASELINE")
            .map(|path| parse_baseline(&std::fs::read_to_string(path).unwrap()));
        let report = |label: &str, actual: &[f32], expected: &[f32]| {
            assert_eq!(actual.len(), expected.len(), "{label}");
            let first = actual
                .iter()
                .zip(expected)
                .position(|(a, b)| a.to_bits() != b.to_bits());
            let (row, maximum) = actual
                .iter()
                .zip(expected)
                .enumerate()
                .map(|(i, (a, b))| (i, (a - b).abs()))
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .unwrap();
            eprintln!(
                "{label}: first unequal sample {:?}, max difference {maximum} at {row} ({} against {})",
                first.map(|i| (i, actual[i], expected[i])),
                actual[row],
                expected[row],
            );
            if let Some(baseline) = &baseline {
                ratchet(baseline, label, first, maximum);
            }
            maximum
        };
        assert_eq!(
            report(
                "initial WSE (ft)",
                &model.ic.z,
                &native_wse[..model.net.nodes]
            ),
            0.0,
        );
        assert_eq!(
            report(
                "initial flow (cfs)",
                &model.ic.q,
                &native_flow[..model.net.nodes]
            ),
            0.0,
        );
        let mut river = Engine::new(&model);
        let output = river
            .run_with_direct_mesh(|river, clock| {
                let step = clock.main_step.unwrap();
                river
                    .step_with_direct_mesh_inflow(clock, inflow[step * width])
                    .map_err(|e| crate::Refusal::invalid(format!("main step {step}: {e}")))
            })
            .unwrap();
        // Retry one step at the bridge's change in rating regime, with storage and crossings active.
        let with_retry = Engine::new(&model)
            .run_with_direct_mesh(|river, clock| {
                let step = clock.main_step.unwrap();
                let discharge = inflow[step * width];
                if step == 4974 {
                    let checkpoint = river.checkpoint_coupled_step()?;
                    let trial = river.step_with_direct_mesh_inflow(clock, discharge + 2_000.0)?;
                    assert!(river.qold[0] - discharge > 1_000.0);
                    river.retry_coupled_step(&checkpoint, trial)?;
                }
                river.step_with_direct_mesh_inflow(clock, discharge)
            })
            .unwrap();
        assert_eq!(output.wse, with_retry.wse);
        assert_eq!(output.flow, with_retry.flow);
        assert_eq!(output.crossings, with_retry.crossings);
        assert_eq!(output.pools.len(), with_retry.pools.len());
        for (ordinary, restored) in output.pools.iter().zip(&with_retry.pools) {
            assert_eq!(ordinary.end_stage, restored.end_stage);
        }
        assert_eq!(output.lateral_weirs.len(), with_retry.lateral_weirs.len());
        for (ordinary, restored) in output.lateral_weirs.iter().zip(&with_retry.lateral_weirs) {
            for (ordinary, restored) in ordinary.iter().zip(restored) {
                assert_eq!(ordinary.structure, restored.structure);
            }
        }
        report("river WSE (ft)", &output.wse, &native_wse);
        report("river flow (cfs)", &output.flow, &native_flow);
        assert!(
            output
                .flow
                .iter()
                .step_by(model.net.nodes)
                .zip(native_flow.iter().step_by(model.net.nodes))
                .all(|(actual, recorded)| actual.to_bits() == recorded.to_bits()),
            "the supplied end flow must reach the native output clock"
        );
        for (index, pool) in output.pools.iter().enumerate() {
            let stages = &pool.end_stage[0];
            let native: Vec<_> = native_storage
                .iter()
                .skip(index)
                .step_by(2)
                .copied()
                .collect();
            assert!(report(&format!("pool {index} WSE (ft)"), stages, &native) <= 0.01);
        }
        for (weir, series) in model.lateral_weirs().zip(&output.lateral_weirs) {
            let (_, rows) = native
                .f32_array(&format!(
                    "{base}/Lateral Structures/{}/Structure Variables",
                    weir.name
                ))
                .unwrap();
            let (rows, extra) = rows.as_chunks::<8>();
            assert!(extra.is_empty());
            let native: Vec<_> = rows.iter().map(|row| row[0]).collect();
            let calculated: Vec<_> = series[0].structure.iter().map(|row| row[0]).collect();
            report(&format!("{} flow (cfs)", weir.name), &calculated, &native);
        }
    }
}
