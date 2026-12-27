//! Output quantities beyond stage and flow: the `.b##` output controls, velocity flow
//! distribution, reach volumes for the volume accounting, and the DSS output blocks.
//!
//! Our own code: each rule is stated as an assumption and checked dataset by dataset against
//! HEC-RAS 7.0.2 results.
//!
//! - **Velocities** (`Velocity Channel`, `Velocity Total`, the channel-velocity envelopes) are
//!   the per-node values of the last assembly of a step (see `Assembler::vch`), not values at
//!   the step-end state.
//! - **Velocity flow distribution**: per cross section, the `Flow Normalized Velocity Factor`
//!   table row bracketing the step-end stage, times the step-end flow, interpolated between the
//!   two rows; envelopes over the steps from the simulation start.
//! - **Cumulative flow volume**: `vol += Q_end * (3600 * dt_hours)` in double, per step.
//! - **Reach volume**: per segment `(A1_i + A1_j) Lch + (A2_i + A2_j + S_i + S_j) Lob`
//!   in float32, summed, then `* 0.5 / 43560` (acre-ft).
//! - **Volume error**: built from separate upstream and downstream boundary accumulators,
//!   a float32 `(Q dt) / 43560` per main step and boundary node added in double; the reported
//!   fluxes are different double accumulators. See [`crate::report::volume_accounting`].

use crate::Refusal;
use crate::htab::XsTable;
use crate::structure_input::SectionIndex;
use fast_unsteady_bundle::{Bundle, ruleset::RuleSet};
use fast_unsteady_results::time;

/// Output controls read from the `.b##` job-control block.
#[derive(Debug, Clone, Default)]
pub struct OutputSpec {
    /// DSS hydrograph output nodes (zero-based, `.b##` "HYDROGRAPH LOCATIONS").
    pub hydro_nodes: Vec<usize>,
    /// Schematic pointers and identities of the hydrograph locations, as native writes them.
    pub hydro_pointers: Vec<i32>,
    pub hydro_sections: Vec<[String; 4]>,
    /// DSS hydrograph and profile output strides, in computation steps (`Hydrograph Interval`,
    /// `Instantaneous Profile`).
    pub hydro_stride: usize,
    pub profile_stride: usize,
    /// Per node: velocity flow-distribution table (empty when the geometry has none).
    pub fdist: Vec<FlowDist>,
    /// Number of flow-distribution slices (table width).
    pub slices: usize,
    /// River, reach, station and name of every schematic node (6.6 rule set; otherwise empty).
    pub node_names: Vec<[String; 4]>,
}

/// One cross section's velocity flow-distribution table.
#[derive(Debug, Clone, Default)]
pub struct FlowDist {
    /// Table stages (`Water Surface` column 1).
    pub ws: Vec<f32>,
    /// `Flow Normalized Velocity Factor`, rows x slices.
    pub fac: Vec<f32>,
    /// Cross-section invert (`ZMN`), the lower end of the first interval.
    pub zmn: f32,
    /// Slices this section uses (`Info` column 3); the rest of the envelope row is untouched.
    pub slices: usize,
}

impl FlowDist {
    /// Slice velocities at stage `z` and flow `q` into `out` (weight of the upper row from the
    /// unit-ordinate line through the bracketing stages, float32 order kept).
    pub fn velocities(&self, z: f32, q: f32, out: &mut [f32], lo_buf: &mut [f32]) {
        let ns = out.len();
        let x = &self.ws;
        let n = x.len();
        let r;
        if x[0] < z {
            // Bracketing row k (1-based): the last row when at or above the table top, else the
            // first row at or above z (ties give the same value either way).
            let k = if x[n - 1] <= z {
                n
            } else {
                let mut k = 2;
                while k < n && x[k - 1] < z {
                    k += 1;
                }
                k
            };
            r = row_weight(x[k - 1], x[k - 2], z);
            let (hi, lo) = (
                &self.fac[(k - 1) * ns..k * ns],
                &self.fac[(k - 2) * ns..(k - 1) * ns],
            );
            for j in 0..ns {
                out[j] = hi[j] * q;
                lo_buf[j] = lo[j] * q;
            }
        } else {
            for j in 0..ns {
                out[j] = self.fac[j] * q;
                lo_buf[j] = 0.0;
            }
            r = row_weight(x[0], self.zmn, z);
        }
        let w = 1.0 - r;
        for j in 0..ns {
            out[j] = lo_buf[j] * w + out[j] * r;
        }
    }
}

/// Linear interpolation of ordinates 1 at `x1` and 0 at `x2`: the weight of the `x1` row.
#[inline]
fn row_weight(x1: f32, x2: f32, x: f32) -> f32 {
    if x2 != x1 {
        ((0.0f32 - 1.0) * (x2 - x)) / (x1 - x2) + 0.0
    } else {
        (1.0f32 + 0.0) / 2.0
    }
}

const FD: &str = "Geometry/Cross Sections/Flow Distribution";

impl OutputSpec {
    /// Reads the output controls (`.b##`) and the flow-distribution tables.
    pub fn read(
        b: &Bundle,
        tables: &[XsTable],
        comp_s: i64,
        nodes: usize,
    ) -> Result<Self, Refusal> {
        let text = std::fs::read(&b.summary.boundary_sidecar.path)
            .map_err(|e| Refusal::invalid(format!("boundary sidecar: {e}")))?;
        let text = String::from_utf8_lossy(&text);
        let lines: Vec<&str> = text.lines().map(|l| l.trim_end_matches('\r')).collect();
        let key = |k: &str| -> Option<&str> {
            lines.iter().find_map(|l| {
                let t = l.trim_start();
                t.strip_prefix(k)
                    .and_then(|r| r.trim_start().strip_prefix('='))
                    .map(str::trim)
            })
        };
        let stride = |k: &str| -> Result<usize, Refusal> {
            let v = key(k).ok_or_else(|| Refusal::invalid(format!(".b##: no {k}")))?;
            let s = time::parse_interval(v)?;
            if s <= 0 || s % comp_s != 0 {
                return Err(Refusal::unsupported(
                    "plan.dss_output_interval",
                    format!("{k} = {v} is not a multiple of the computation interval"),
                    "P1",
                ));
            }
            Ok((s / comp_s) as usize)
        };
        let hydro_stride = stride("Hydrograph Interval")?;
        let profile_stride = stride("Instantaneous Profile")?;
        let sections = SectionIndex::read(b)?;
        let mut hydro_nodes = Vec::new();
        let mut hydro_pointers = Vec::new();
        let mut hydro_sections = Vec::new();
        if let Some(i) = lines
            .iter()
            .position(|l| l.trim() == "HYDROGRAPH LOCATIONS")
        {
            let count: usize = lines
                .get(i + 1)
                .and_then(|l| l.trim().parse().ok())
                .ok_or_else(|| Refusal::invalid(".b##: HYDROGRAPH LOCATIONS count"))?;
            let xs = b
                .cross_sections()
                .map_err(|e| Refusal::invalid(e.to_string()))?;
            let bridges = crate::structure_rating::read_river_boundaries(b)?;
            let schematic = if bridges.is_empty() {
                Vec::new()
            } else {
                b.h5.compound_strings(
                    "Geometry/GeomPreprocess/Node Info/Node Attributes",
                    &["River", "Reach", "Station"],
                )?
            };
            for l in &lines[i + 2..] {
                if hydro_nodes.len() >= count {
                    break;
                }
                for t in l.split_whitespace() {
                    let v: usize = t
                        .parse()
                        .map_err(|_| Refusal::invalid(".b##: HYDROGRAPH LOCATIONS entry"))?;
                    // A bridge location reports the accepted upstream section hydraulics
                    // using the bridge's schematic identity in the hydrograph block.
                    let bridge = bridges.iter().find(|bridge| bridge.schematic_node + 1 == v);
                    let (section, identity) = if let Some(bridge) = bridge {
                        let row = schematic.get(bridge.schematic_node).ok_or_else(|| {
                            Refusal::invalid("no schematic identity for hydrograph bridge")
                        })?;
                        (
                            bridge.upstream,
                            [
                                row[0].clone(),
                                row[1].clone(),
                                row[2].clone(),
                                String::new(),
                            ],
                        )
                    } else {
                        let section = sections.section(v, ".b##: HYDROGRAPH LOCATIONS")?;
                        (section, xs[section].clone())
                    };
                    hydro_nodes.push(section);
                    hydro_pointers.push(v as i32);
                    hydro_sections.push(identity);
                }
            }
            if hydro_nodes.len() != count {
                return Err(Refusal::invalid(".b##: HYDROGRAPH LOCATIONS length"));
            }
        }
        // Velocity flow-distribution tables.
        let h = &b.h5;
        let mut fdist = Vec::new();
        let mut slices = 0;
        if h.exists(&format!("{FD}/Info"))? {
            let (_, info) = h.i32_array(&format!("{FD}/Info"))?;
            let (wshape, ws) = h.f32_array(&format!("{FD}/Water Surface"))?;
            let (fshape, fac) = h.f32_array(&format!("{FD}/Flow Normalized Velocity Factor"))?;
            let wc = *wshape.get(1).unwrap_or(&1) as usize;
            slices = *fshape.get(1).unwrap_or(&0) as usize;
            if info.len() != 3 * nodes || slices == 0 {
                return Err(Refusal::invalid("flow distribution: Info shape"));
            }
            for (i, t) in tables.iter().enumerate() {
                let (st, cnt) = (info[3 * i] as usize, info[3 * i + 1] as usize);
                if cnt < 2 || (st + cnt) * slices > fac.len() || (st + cnt) * wc > ws.len() {
                    return Err(Refusal::invalid("flow distribution: table rows"));
                }
                fdist.push(FlowDist {
                    ws: (st..st + cnt).map(|r| ws[r * wc]).collect(),
                    fac: fac[st * slices..(st + cnt) * slices].to_vec(),
                    zmn: t.s.zmn,
                    slices: info[3 * i + 2].max(0) as usize,
                });
            }
        }
        let node_names = if b.summary.ruleset == Some(RuleSet::Hecras66) {
            b.h5.compound_strings(
                "Geometry/GeomPreprocess/Node Info/Node Attributes",
                &["River", "Reach", "Station", "Name"],
            )?
            .into_iter()
            .filter_map(|row| <[String; 4]>::try_from(row).ok())
            .collect()
        } else {
            Vec::new()
        };
        Ok(Self {
            node_names,
            hydro_nodes,
            hydro_pointers,
            hydro_sections,
            hydro_stride,
            profile_stride,
            fdist,
            slices,
        })
    }
}

/// Volume of one reach in acre-ft at stages `z` (float32).
pub fn reach_volume(
    tables: &[XsTable],
    len_ch: &[f32],
    len_ob: &[f32],
    first: usize,
    last: usize,
    z: &[f32],
) -> f32 {
    reach_volume_crossings(tables, len_ch, len_ob, first, last, z, |_| false)
}

/// Computes the reach volume without the spans occupied by rated structures.
pub fn reach_volume_crossings(
    tables: &[XsTable],
    len_ch: &[f32],
    len_ob: &[f32],
    first: usize,
    last: usize,
    z: &[f32],
    crosses_structure: impl Fn(usize) -> bool,
) -> f32 {
    let props = |i: usize| tables[i].eval(z[i]).unwrap_or_default();
    let mut sum = 0.0f32;
    let mut pi = props(first);
    for i in first..last {
        let pj = props(i + 1);
        // A crossing has its own continuity row, with no reach storage.
        if !crosses_structure(i) {
            sum = sum
                + (pi.a1 + pj.a1) * len_ch[i] * 1.0
                + (pi.a2 + pj.a2 + pi.stor + pj.stor) * len_ob[i] * 1.0;
        }
        pi = pj;
    }
    (sum * 0.5) / 43560.0
}
