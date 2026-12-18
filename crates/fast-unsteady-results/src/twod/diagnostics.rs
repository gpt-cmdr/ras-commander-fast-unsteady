//! Native convergence records for accepted 2D computation steps.

use super::{DSS_HYDROGRAPH, ResultsTree, UNSTEADY};
use crate::BASE_TS;
use fast_unsteady_h5::build::{attr_str, attr_str_array, f32_dataset, i32_dataset};

const COMPUTATION: &str = "Results/Unsteady/Output/Output Blocks/Computation Block";

#[derive(Debug, Clone, Copy, Default)]
pub struct AreaIteration {
    pub inner: i32,
    pub outer: i32,
    pub residual: (f32, i32),
    pub correction: (f32, i32),
    /// Correction with the selected cell's stages floored at its invert.
    pub trimmed_correction: Option<f32>,
    pub status: i32,
    /// Iteration-limit status in the sampled area records.
    pub sampled_status: Option<i32>,
    pub percent_active: f32,
}

impl AreaIteration {
    fn total(self) -> i32 {
        self.inner + self.outer
    }

    fn computation_correction(&self) -> f32 {
        self.trimmed_correction.unwrap_or(self.correction.0)
    }
}

pub struct AreaIterations<'a> {
    pub name: &'a str,
    pub steps: &'a [AreaIteration],
}

pub fn add_iterations(
    tree: &mut ResultsTree,
    areas: &[AreaIterations<'_>],
    base_stride: usize,
    hydrograph_stride: usize,
) -> Result<(), String> {
    let rows = areas
        .first()
        .ok_or("missing 2D iteration areas")?
        .steps
        .len();
    if base_stride == 0 || hydrograph_stride == 0 {
        return Err("inconsistent 2D iteration axes".into());
    }
    let base: Vec<_> = (0..rows).step_by(base_stride).collect();
    let hydrograph: Vec<_> = (0..rows).step_by(hydrograph_stride).collect();
    add_iterations_at(tree, areas, &base, &[(DSS_HYDROGRAPH, &hydrograph)])
}

/// Write the computation-block records and sample them at the given computation rows: the
/// base-output rows, then each named hydrograph block with its rows.
pub fn add_iterations_at(
    tree: &mut ResultsTree,
    areas: &[AreaIterations<'_>],
    base_rows: &[usize],
    blocks: &[(&str, &[usize])],
) -> Result<(), String> {
    let rows = areas
        .first()
        .ok_or("missing 2D iteration areas")?
        .steps
        .len();
    if rows == 0
        || base_rows.is_empty()
        || areas.iter().any(|area| area.steps.len() != rows)
        || base_rows
            .iter()
            .chain(blocks.iter().flat_map(|b| b.1.iter()))
            .any(|&row| row >= rows)
    {
        return Err("inconsistent 2D iteration axes".into());
    }
    let names: Vec<_> = areas.iter().map(|area| area.name).collect();
    let mut global = Vec::with_capacity(rows * 3);
    let mut errors = Vec::with_capacity(rows);
    for row in 0..rows {
        let mut worst = (0, areas[0].steps[row]);
        for (index, area) in areas.iter().enumerate().skip(1) {
            let candidate = area.steps[row];
            if candidate.total() > worst.1.total() {
                worst = (index, candidate);
            }
        }
        let (area, summary) = worst;
        // The time-zero row reports the last warm-up solve when one ran (p4a). A step with no
        // correction cell (no outer iteration) reports no location (p4a, DW).
        if summary.correction.1 < 0 || (row == 0 && summary.total() == 0) {
            global.extend([0, 0, -1]);
            errors.push(0.0);
            continue;
        }
        global.extend([summary.total(), area as i32 + 1, summary.correction.1]);
        errors.push(if summary.status < 0 {
            summary.computation_correction()
        } else {
            0.0
        });
    }
    tree.datasets.push(i32_dataset(
        &format!("{COMPUTATION}/2D Global/2D Iterations"),
        &[rows as u64, 3],
        &global,
        vec![
            attr_str_array("2D Areas", 32, &[names.len() as u64], &names),
            attr_str_array(
                "Variables",
                32,
                &[3],
                &["Number of Iterations", "2D Area pointer", "Cell #"],
            ),
        ],
    ));
    tree.datasets.push(f32_dataset(
        &format!("{COMPUTATION}/2D Global/2D Iteration Error"),
        &[rows as u64],
        &errors,
        vec![attr_str("2D Iteration Error", "ft")],
    ));

    let every: Vec<_> = (0..rows).collect();
    for area in areas {
        let prefix = format!("2D Flow Areas/{}", area.name);
        write(
            tree,
            &format!("{COMPUTATION}/{prefix}"),
            area.steps,
            &every,
            false,
        );
        write(
            tree,
            &format!("{BASE_TS}/{prefix}/Computations"),
            area.steps,
            base_rows,
            true,
        );
        for (block, block_rows) in blocks {
            let dss = format!("{UNSTEADY}/Output/Output Blocks/{block}/Unsteady Time Series");
            write(
                tree,
                &format!("{dss}/{prefix}/Computations"),
                area.steps,
                block_rows,
                true,
            );
        }
    }
    Ok(())
}

fn write(
    tree: &mut ResultsTree,
    path: &str,
    steps: &[AreaIteration],
    selected: &[usize],
    sampled: bool,
) {
    let rows = [selected.len() as u64, 1];
    let integer = |name, description, pick: fn(&AreaIteration) -> i32| {
        let values: Vec<_> = selected.iter().map(|&row| pick(&steps[row])).collect();
        i32_dataset(
            &format!("{path}/{name}"),
            &rows,
            &values,
            vec![attr_str("Description", description)],
        )
    };
    let number = |name, description, units, pick: fn(&AreaIteration) -> f32| {
        let values: Vec<_> = selected.iter().map(|&row| pick(&steps[row])).collect();
        f32_dataset(
            &format!("{path}/{name}"),
            &rows,
            &values,
            vec![
                attr_str("Description", description),
                attr_str("Units", units),
            ],
        )
    };
    tree.datasets.extend([
        integer(
            "Inner Iteration Number",
            "Sum of inner-loop iterations over all outer-loop iterations",
            |s| s.inner,
        ),
        number(
            "Inner Max Volume Residual",
            "Max of inner-loop volume residual for last outer-loop iteration",
            "ft",
            |s| s.residual.0,
        ),
        integer(
            "Inner Max Volume Residual Cell",
            "Cell location of max volume residual for inner-loop during last outer-loop iteration",
            |s| s.residual.1,
        ),
        integer(
            "Outer Iteration Number",
            "Number of outer-loop iterations",
            |s| s.outer,
        ),
        number(
            "Outer Max Water Surface Correction",
            "Max water surface correction for last outer-loop iteration",
            "ft",
            if sampled {
                |s| s.correction.0
            } else {
                AreaIteration::computation_correction
            },
        ),
        integer(
            "Outer Max Water Surface Correction Cell",
            "Cell location of max water surface correction at last outer-loop iteration",
            |s| s.residual.1,
        ),
        integer(
            "Total Iteration Number",
            "Sum of inner and outer iterations",
            |s| s.total(),
        ),
    ]);
    if sampled {
        tree.datasets.extend([
            integer(
                "Outer Status",
                "1:ConvMax, 2:ConvRMS, 3:Stall, 4:Iter, 5:Small, -1:Max, -2:Div",
                |s| s.sampled_status.unwrap_or(s.status),
            ),
            number(
                "Percent Active Cells",
                "Percentage of active (wet) cells",
                "Percent by number of cells",
                |s| s.percent_active,
            ),
            number(
                "Volume Error",
                "Volume error for 2D area",
                "acre-ft",
                |_| 0.0,
            ),
        ]);
    }
}
