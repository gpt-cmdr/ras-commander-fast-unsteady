//! Two read-only counts on the saved states of a native HEC-RAS result.
//!
//! usage: m2_lts_diag --hdf <result.hdf> --rows <row>,<row>,... --out <record.json> [--label <text>]
//!
//! * **Storage floor.** The HEC-RAS preprocessor gives the lowest segment of many volume tables a
//!   storage area of 1 % of the cell. A cell whose water stands on that segment has next to no
//!   storage, and the wave limit of its step goes with the root of it. How many of the cells that
//!   hold the step down are such cells, and what would the least step be without them?
//! * **Bed steps.** A hydrostatic reconstruction underestimates the drive across a face whose bed
//!   step is at least the depth on its low side (Delestre et al. 2012, condition 9:
//!   `dz >= h- >= 0` or `-dz >= h+ >= 0`). How many wet faces are like that? `swe-sx` does not
//!   reconstruct this way; the count says what a scheme that does would meet on these meshes.

use std::path::Path;
use std::sync::Arc;

use fast_unsteady_swe_mode2::hecras;
use fast_unsteady_swe_mode2::kernels::face_area;
use fast_unsteady_swe_mode2::lts::{Look, LtsBackend, LtsConfig};
use fast_unsteady_swe_mode2::lts_real::{LtsLaunch, LtsOnCpu, state_at};
use fast_unsteady_swe_mode2::mesh::Mesh;
use fast_unsteady_swe_mode2::quarantine::{Mode2Error, PhysicsMode, UnqualifiedMode2Token};
use serde_json::{Value, json};

/// Feet of water that make a cell count as wet, and the share of the plan area the floor is.
const WET: f64 = 0.01;
const FLOOR: f64 = 0.01;
/// The step limits are quoted at the share of the limit the runs use.
const CFL: f64 = 0.85;

fn share(part: usize, whole: usize) -> f64 {
    100.0 * part as f64 / whole.max(1) as f64
}

/// Storage over plan area on the lowest segment of a cell's table, and the level it ends at.
fn first_segment(m: &Mesh, c: usize) -> Option<(f64, f64)> {
    let (lo, hi) = (m.ct_ptr[c] as usize, m.ct_ptr[c + 1] as usize);
    if hi - lo < 2 {
        return None;
    }
    let (z, v) = (&m.ct_z[lo..hi], &m.ct_v[lo..hi]);
    let rise = f64::from(z[1]) - f64::from(z[0]);
    (rise > 0.0).then(|| {
        (
            (f64::from(v[1]) - f64::from(v[0])) / rise / m.surf[c],
            f64::from(z[1]),
        )
    })
}

fn row(loaded: &hecras::Loaded, rows: &hecras::NativeRows, r: usize) -> Result<Value, Mode2Error> {
    let m = &loaded.mesh;
    let st = state_at(loaded, rows, r)?;
    let token = UnqualifiedMode2Token::i_accept_results_that_are_not_regulatory(PhysicsMode::SweSx);
    let cfg = LtsConfig::new(m.gravity);
    let mut d = LtsOnCpu.launch(&token, Arc::new(m.clone()), cfg, std::slice::from_ref(&st))?;
    let mut look = [Look::default()];
    d.be.look(&[true], None, &mut look)?;
    d.be.keep(&[true])?;
    let mut limit = vec![0.0; m.nc];
    d.be.read_limits(0, &mut limit)?;

    // Cells that hold more than the film, away from the imposed edge, with a finite limit.
    let wet: Vec<usize> = (0..m.nc)
        .filter(|&c| m.imp_index[c] < 0 && st.eta[c] - m.bed[c] > WET && limit[c] < 1.0e6)
        .collect();
    let table: Vec<bool> = (0..m.nc)
        .map(|c| first_segment(m, c).is_some_and(|(s, _)| (s / FLOOR - 1.0).abs() < 0.05))
        .collect();
    let low: Vec<bool> = (0..m.nc)
        .map(|c| first_segment(m, c).is_some_and(|(s, _)| s < 1.05 * FLOOR))
        .collect();
    let on: Vec<bool> = (0..m.nc)
        .map(|c| low[c] && first_segment(m, c).is_some_and(|(_, top)| st.eta[c] <= top))
        .collect();
    let count = |set: &[usize]| {
        let n = |flag: &[bool]| set.iter().filter(|&&c| flag[c]).count();
        json!({
            "cells": set.len(),
            "table_has_floor_pct": share(n(&table), set.len()),
            "table_at_or_below_floor_pct": share(n(&low), set.len()),
            "standing_on_floor": n(&on),
            "standing_on_floor_pct": share(n(&on), set.len()),
        })
    };
    let mut by_step = wet.clone();
    by_step.sort_by(|a, b| limit[*a].total_cmp(&limit[*b]));
    let bottom = &by_step[..wet.len().div_ceil(100)];
    let worst = &by_step[..wet.len().min(13)];
    let short: Vec<usize> = wet
        .iter()
        .copied()
        .filter(|&c| CFL * limit[c] < 5.0)
        .collect();
    let least = |skip: &dyn Fn(usize) -> bool| {
        wet.iter()
            .filter(|&&c| !skip(c))
            .fold(f64::INFINITY, |a, &c| a.min(CFL * limit[c]))
    };

    // Faces. The bed of a cell: its lowest point, or the mean bed its volume table stands for.
    let mean_bed: Vec<f64> = (0..m.nc)
        .map(|c| {
            let (lo, hi) = (m.ct_ptr[c] as usize, m.ct_ptr[c + 1] as usize);
            if hi == lo {
                return m.bed[c];
            }
            f64::from(m.ct_z[hi - 1]) - f64::from(m.ct_v[hi - 1]) / m.surf[c]
        })
        .collect();
    let area: Vec<f64> = (0..m.nf).map(|f| face_area(m, false, &st.eta, f)).collect();
    let open: Vec<usize> = (0..m.nf).filter(|&f| area[f] > 0.0).collect();
    let deep = |c: u32| st.eta[c as usize] - m.bed[c as usize] > WET;
    let both: Vec<usize> = open
        .iter()
        .copied()
        .filter(|&f| deep(m.ca[f]) && deep(m.cb[f]))
        .collect();
    let flow = |f: usize| (area[f] * st.u[f]).abs();
    let steps = |set: &[usize], bed: &[f64]| {
        let flagged: Vec<usize> = set
            .iter()
            .copied()
            .filter(|&f| {
                let (a, b) = (m.ca[f] as usize, m.cb[f] as usize);
                let dz = bed[b] - bed[a];
                let depth = |c: usize| (st.eta[c] - bed[c]).max(0.0);
                (dz > 0.0 && dz >= depth(a)) || (dz < 0.0 && -dz >= depth(b))
            })
            .collect();
        let all: f64 = set.iter().map(|&f| flow(f)).sum();
        let theirs: f64 = flagged.iter().map(|&f| flow(f)).sum();
        json!({
            "faces": set.len(), "flagged": flagged.len(), "flagged_pct": share(flagged.len(), set.len()),
            "flagged_flow_pct": 100.0 * theirs / all.max(1.0e-300),
        })
    };
    Ok(json!({
        "row": r, "time_s": rows.times[r], "wet_cells": wet.len(),
        "least_dt_s": least(&|_| false),
        "least_dt_without_floor_cells_s": least(&|c| on[c]),
        "p1_dt_s": bottom.last().map(|&c| CFL * limit[c]),
        "median_dt_s": by_step.get(wet.len() / 2).map(|&c| CFL * limit[c]),
        "floor": {
            "wet": count(&wet), "dt_under_5s": count(&short), "bottom_1pct": count(bottom), "worst_13": count(worst),
        },
        "bed_step": {
            "open_faces_lowest_bed": steps(&open, &m.bed), "open_faces_mean_bed": steps(&open, &mean_bed),
            "both_wet_lowest_bed": steps(&both, &m.bed), "both_wet_mean_bed": steps(&both, &mean_bed),
        },
    }))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let hdf = get("--hdf").expect("--hdf <result.hdf>");
    let out = get("--out").expect("--out <record.json>");
    let label = get("--label").unwrap_or_default();
    let loaded = hecras::load(Path::new(&hdf)).expect("a native result");
    let rows = loaded.rows(None).expect("saved rows");
    let picked: Vec<usize> = get("--rows")
        .unwrap_or_else(|| "0".into())
        .split(',')
        .map(|r| r.parse().expect("a row number"))
        .collect();
    let records: Vec<Value> = picked
        .iter()
        .map(|&r| row(&loaded, &rows, r).expect("a state"))
        .collect();
    let with_floor = (0..loaded.mesh.nc)
        .filter(|&c| {
            first_segment(&loaded.mesh, c).is_some_and(|(s, _)| (s / FLOOR - 1.0).abs() < 0.05)
        })
        .count();
    let record = json!({
        "label": label, "cells": loaded.mesh.nc, "faces": loaded.mesh.nf, "f_cfl": CFL,
        "table_has_floor_pct": share(with_floor, loaded.mesh.nc), "rows": records,
    });
    for r in record["rows"].as_array().into_iter().flatten() {
        let f = |p: &str| r.pointer(p).and_then(Value::as_f64).unwrap_or(f64::NAN);
        println!(
            "{label} t {:.0} s: wet {}, dt least {:.3} (off the floor {:.3}) p1 {:.3} median {:.2} s | on the floor: wet {:.2} %, dt<5s {:.2} % of {}, bottom 1% {:.1} %, worst 13 {:.0} % | bed steps: open faces {:.1} % (mean bed {:.1} %), both wet {:.1} % ({:.1} %), flow {:.1} %",
            f("/time_s"),
            r["wet_cells"],
            f("/least_dt_s"),
            f("/least_dt_without_floor_cells_s"),
            f("/p1_dt_s"),
            f("/median_dt_s"),
            f("/floor/wet/standing_on_floor_pct"),
            f("/floor/dt_under_5s/standing_on_floor_pct"),
            f("/floor/dt_under_5s/cells"),
            f("/floor/bottom_1pct/standing_on_floor_pct"),
            f("/floor/worst_13/standing_on_floor_pct"),
            f("/bed_step/open_faces_lowest_bed/flagged_pct"),
            f("/bed_step/open_faces_mean_bed/flagged_pct"),
            f("/bed_step/both_wet_lowest_bed/flagged_pct"),
            f("/bed_step/both_wet_mean_bed/flagged_pct"),
            f("/bed_step/open_faces_lowest_bed/flagged_flow_pct"),
        );
    }
    std::fs::write(&out, serde_json::to_string_pretty(&record).expect("json")).expect("a record");
}
