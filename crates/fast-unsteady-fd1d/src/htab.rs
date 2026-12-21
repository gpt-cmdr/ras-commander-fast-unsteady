//! Cross-section hydraulic property tables (HTAB) and the property lookup at a stage.
//!
//! Source data: `Geometry/Cross Sections/Property Tables` (`XSEC Info`, `XSEC Value`, 23 float32
//! columns; spec P1-02 section 5) and `Geometry/GeomPreprocess/XSEC Properties` (per-section
//! table origin `ZSTRT`, spacing `ZINC`, invert `ZMN`, channel-bank elevation `ELV`, overbank
//! start `Z_OB_Store`, pilot-channel top and slot elevation).
//!
//! The lookup reproduces the HEC-RAS 7.0.2 single-precision property lookup (our own code; each
//! rule is stated as an assumption and checked against HEC-RAS results):
//! - the table is held as zone arrays: channel area and conveyance, overbank area and conveyance
//!   (left + right summed once per row), ineffective-flow storage area and top width;
//! - `s = (z - ZSTRT)/ZINC + 1`, `k = min(trunc(s), rows - 1)`, `r = s - k`, every value is
//!   `(hi - lo) * r + lo` and every slope `(hi - lo)/ZINC`;
//! - zone 2 (overbank) is active only above `ELV` (the bank elevation); its area is then
//!   `interp + 0.001`, otherwise exactly 0.001 with zero width and conveyance;
//! - the ineffective-flow storage term is active above `ELV`, and also in the band between
//!   `Z_OB_Store` and `ELV` (confirmed on the 3ReachUnsteady p02 captured matrix: storage
//!   width counts at nodes above both thresholds and not at nodes below both);
//! - above the last row every value keeps the last interval's line. In a table built with
//!   encroachments the conveyance of each subarea (left overbank, channel, right overbank)
//!   instead grows with its extended area to the 5/3 power, wetted perimeter held. That rule is
//!   fitted to one HEC-RAS 7.0.2 result (UnsteadyEncroachment p03, 0.0016 ft; the conveyance line
//!   gives 0.0140 ft, a growing perimeter 0.0021 ft, the two overbanks taken as one 0.0094 ft);
//!   the same river without encroachments (p02) is bitwise on the line;
//! - between `ZMN` and `ZSTRT` the first regular row is scaled by `(z - ZMN)/(ZSTRT - ZMN)`,
//!   with 0.001 added to areas and width and slopes taken as value / (z - ZMN).

use crate::Refusal;
use fast_unsteady_bundle::hdf::H5;

/// Column indices of `XSEC Value` (its `Variables` attribute).
pub mod col {
    pub const ELEV: usize = 0;
    pub const AREA_LOB: usize = 1;
    pub const AREA_CH: usize = 2;
    pub const AREA_ROB: usize = 3;
    pub const CONV_LOB: usize = 7;
    pub const CONV_CH: usize = 8;
    pub const CONV_ROB: usize = 9;
    pub const TOP_WIDTH: usize = 16;
    pub const ALPHA: usize = 20;
    pub const STORAGE: usize = 21;
    pub const N: usize = 23;
}

/// The overbank area floor added by the lookup.
pub const ZONE2_FLOOR: f32 = 0.001;
/// "Not set" sentinel of the preprocessor (pilot channel, slot).
pub const BIG: f32 = 3.4e38;

/// Properties of one cross section at one stage.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct XsProps {
    /// Channel area and its elevation slope.
    pub a1: f32,
    pub b1: f32,
    /// Overbank area (with the 0.001 floor) and its slope.
    pub a2: f32,
    pub b2: f32,
    /// Channel and overbank conveyance and their slopes.
    pub k1: f32,
    pub kp1: f32,
    pub k2: f32,
    pub kp2: f32,
    /// Ineffective-flow storage area and its slope.
    pub stor: f32,
    pub bstor: f32,
    pub top_width: f32,
    pub extension: Extension,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Extension {
    #[default]
    None,
    /// Between the invert (`ZMN`) and the first regular row.
    BelowFirstRow,
    /// Above the last row (see the module's lookup rules).
    AboveTop,
}

/// Per-section geometry scalars from `XSEC Properties`.
#[derive(Debug, Clone, Copy)]
pub struct XsScalars {
    pub zstrt: f32,
    pub zinc: f32,
    pub zmn: f32,
    pub elv: f32,
    pub z_ob_store: f32,
    pub pilot_top: f32,
    pub slot_elev: f32,
}

/// Fraction of the pilot band between the pilot-channel top and `ZSTRT` at stage `z`. Native
/// measures it down from `ZSTRT` and takes the complement; the direct ratio from the pilot top
/// rounds differently (Canal p01, Green reach 1 station 605250, captured solve 4).
fn pilot_fraction(z: f32, top: f32, zstrt: f32) -> f32 {
    1.0 - (zstrt - z) / (zstrt - top)
}

/// One subarea (left overbank, channel or right overbank) at the last two rows of the table.
#[derive(Debug, Clone, Copy)]
struct TopRow {
    area: f32,
    /// Area gained over the last interval.
    gain: f32,
    conveyance: f32,
}

impl TopRow {
    /// Conveyance and its elevation slope `rows` table intervals of `interval` above the last row.
    fn above(&self, rows: f32, interval: f32) -> [f32; 2] {
        let area = self.gain * rows + self.area;
        if self.conveyance <= 0.0 || self.area <= 0.0 || area <= 0.0 {
            return [0.0; 2];
        }
        let k = self.conveyance * crate::libm::powf(area / self.area, 5.0 / 3.0);
        [k, 5.0 / 3.0 * (k / area) * (self.gain / interval)]
    }
}

/// One cross section's zone tables. Index 0 is the invert row, 1 the first regular row.
#[derive(Debug, Clone)]
pub struct XsTable {
    a1: Vec<f32>,
    k1: Vec<f32>,
    a2: Vec<f32>,
    k2: Vec<f32>,
    stor: Vec<f32>,
    tw: Vec<f32>,
    alpha: Vec<f32>,
    /// Left overbank, channel and right overbank at the top of the table.
    top: [TopRow; 3],
    /// The table was built with encroachments: conveyance above it follows [`TopRow::above`].
    encroached: bool,
    /// Number of regular rows (rows above the invert row).
    count: usize,
    /// `FAST_UNSTEADY_PILOT_TIE_FIRST_ROW`: a stage exactly on the pilot channel's top takes the
    /// first-row scaling instead of the pilot band.
    pilot_tie_first_row: bool,
    /// `FAST_UNSTEADY_PILOT_BELOW_TOP_FROM_INVERT`: a stage below the pilot channel's top is
    /// scaled from the invert to the first regular row instead of stopping the run.
    pilot_below_top_from_invert: bool,
    pub s: XsScalars,
}

impl XsTable {
    pub fn new(rows: &[[f32; col::N]], s: XsScalars, xs: usize) -> Result<Self, Refusal> {
        if rows.len() < 3 {
            return Err(Refusal::invalid(format!(
                "XS {xs}: property table has {} rows",
                rows.len()
            )));
        }
        if s.pilot_top < BIG && (rows.len() < 4 || s.zmn >= s.pilot_top || s.pilot_top >= s.zstrt) {
            return Err(Refusal::invalid(format!(
                "XS {xs}: inconsistent pilot channel table"
            )));
        }
        if s.slot_elev < BIG {
            return Err(Refusal::unsupported(
                "geometry.preissmann_slot",
                format!("XS {xs}: Preissmann slot"),
                "P2",
            ));
        }
        if s.zinc.is_nan() || s.zinc <= 0.0 || s.zmn > s.zstrt {
            return Err(Refusal::invalid(format!("XS {xs}: bad table scalars")));
        }
        let col = |c: usize| rows.iter().map(|r| r[c]).collect::<Vec<f32>>();
        let (below, last) = (&rows[rows.len() - 2], &rows[rows.len() - 1]);
        let top = [
            (col::AREA_LOB, col::CONV_LOB),
            (col::AREA_CH, col::CONV_CH),
            (col::AREA_ROB, col::CONV_ROB),
        ]
        .map(|(area, conveyance)| TopRow {
            area: last[area],
            gain: last[area] - below[area],
            conveyance: last[conveyance],
        });
        Ok(Self {
            top,
            encroached: false,
            a1: col(col::AREA_CH),
            k1: col(col::CONV_CH),
            a2: rows
                .iter()
                .map(|r| r[col::AREA_LOB] + r[col::AREA_ROB])
                .collect(),
            k2: rows
                .iter()
                .map(|r| r[col::CONV_LOB] + r[col::CONV_ROB])
                .collect(),
            stor: col(col::STORAGE),
            tw: col(col::TOP_WIDTH),
            alpha: col(col::ALPHA),
            count: rows.len() - 1,
            pilot_tie_first_row: false,
            pilot_below_top_from_invert: false,
            s,
        })
    }

    pub(crate) fn set_encroached(&mut self, on: bool) {
        self.encroached = on;
    }

    pub(crate) fn set_pilot_tie_first_row(&mut self, on: bool) {
        self.pilot_tie_first_row = on;
    }

    pub(crate) fn set_pilot_below_top_from_invert(&mut self, on: bool) {
        self.pilot_below_top_from_invert = on;
    }

    /// Velocity head from the cross-section table used by the lateral structure. With
    /// `rebuild_above_table` (static-confirmed, ungraded) the velocity coefficient above the
    /// table top is not extrapolated: it is formed again from the two zones' areas and
    /// conveyances at the stage.
    pub(crate) fn energy_head(
        &self,
        z: f32,
        q: f32,
        gravity: f32,
        rebuild_above_table: bool,
    ) -> f32 {
        let sc = &self.s;
        let (area, alpha) = if sc.zstrt <= z {
            let s = (z - sc.zstrt) / sc.zinc + 1.0 + f32::from(u8::from(sc.pilot_top < BIG));
            let k = (s as usize).max(1).min(self.count - 1);
            let r = s - k as f32;
            let lerp = |t: &[f32]| (t[k + 1] - t[k]) * r + t[k];
            let a1 = lerp(&self.a1);
            let a2 = if sc.elv < z { lerp(&self.a2) } else { 0.0 };
            let mut alpha = lerp(&self.alpha);
            if rebuild_above_table && (self.count as f32) * sc.zinc + sc.zstrt < z {
                let zone2 = sc.elv < z;
                let k1 = lerp(&self.k1);
                let k2 = if zone2 { lerp(&self.k2) } else { 0.0 };
                let floored = if zone2 {
                    lerp(&self.a2) + ZONE2_FLOOR
                } else {
                    ZONE2_FLOOR
                };
                alpha = 1.0;
                if floored > 0.0 && a1 > 0.0 {
                    let sum = k2 + k1;
                    alpha = (k1 * k1 / a1 + k2 * k2 / floored) / (sum * sum / (a1 + floored));
                }
            }
            (a1 + a2, alpha)
        } else if sc.pilot_top < BIG
            && (!self.pilot_below_top_from_invert
                || (sc.pilot_top <= z && !(self.pilot_tie_first_row && z == sc.pilot_top)))
        {
            // Off by default, every stage below the first regular row takes the pilot band here.
            // With the switch, stages below the pilot top, and a tie when that switch is on,
            // take the invert scaling below (static-confirmed, ungraded).
            let r = pilot_fraction(z, sc.pilot_top, sc.zstrt);
            let lerp = |t: &[f32]| (t[2] - t[1]) * r + t[1];
            let a2 = if sc.elv < z { lerp(&self.a2) } else { 0.0 };
            (lerp(&self.a1) + a2, lerp(&self.alpha))
        } else {
            let f = (z - sc.zmn) / (sc.zstrt - sc.zmn);
            let a2 = if sc.elv < z { f * self.a2[1] } else { 0.0 };
            (self.a1[1] * f + a2, self.alpha[1] * f)
        };
        let v = q / area;
        z + (v * v * alpha) / (gravity + gravity)
    }

    /// The invert used by the bed clamp and the lowest valid stage (`ZMN`).
    pub fn invert(&self) -> f32 {
        self.s.zmn
    }

    /// Evaluates the table at stage `z`. Returns `None` below the invert (`ZMN`) and for NaN;
    /// the native extension-warning path there is not reproduced (the engine aborts).
    #[inline]
    pub fn eval(&self, z: f32) -> Option<XsProps> {
        let sc = &self.s;
        if z.is_nan() {
            return None;
        }
        let on_the_tie = self.pilot_tie_first_row && z == sc.pilot_top;
        if sc.zstrt <= z || (sc.pilot_top < BIG && sc.pilot_top <= z && !on_the_tie) {
            let s = (z - sc.zstrt) / sc.zinc + 1.0;
            let s = s + f32::from(u8::from(sc.pilot_top < BIG));
            let mut ext = Extension::None;
            if (self.count as f32) < s {
                ext = Extension::AboveTop;
            }
            let ki = s as i32; // truncation, as the native float-to-int conversion
            let (k, r, interval) = if z < sc.zstrt {
                let interval = sc.zstrt - sc.pilot_top;
                (1, pilot_fraction(z, sc.pilot_top, sc.zstrt), interval)
            } else {
                let k = (ki.max(1) as usize).min(self.count - 1);
                (k, s - k as f32, sc.zinc)
            };
            let lerp = |t: &[f32]| {
                let (lo, hi) = (t[k], t[k + 1]);
                ((hi - lo) * r + lo, (hi - lo) / interval)
            };
            let (a1, b1) = lerp(&self.a1);
            let (k1, kp1) = lerp(&self.k1);
            let (tw, _) = lerp(&self.tw);
            let mut p = XsProps {
                a1,
                b1,
                k1,
                kp1,
                top_width: tw,
                a2: ZONE2_FLOOR,
                extension: ext,
                ..Default::default()
            };
            if sc.elv < z {
                let (lo, hi) = (self.a2[k], self.a2[k + 1]);
                p.a2 = (hi - lo) * r + lo + ZONE2_FLOOR;
                p.b2 = (hi - lo) / interval;
                let (k2, kp2) = lerp(&self.k2);
                p.k2 = k2;
                p.kp2 = kp2;
                p.top_width = self.tw[k + 1];
                let (st, bst) = lerp(&self.stor);
                p.stor = st;
                p.bstor = bst;
            } else if sc.z_ob_store < z {
                let (lo, hi) = (self.stor[k], self.stor[k + 1]);
                p.stor = r * (hi - lo) + lo;
                p.bstor = (hi - lo) / interval;
            }
            if self.encroached && ext == Extension::AboveTop {
                let [left, channel, right] = self.top.map(|t| t.above(r - 1.0, sc.zinc));
                [p.k1, p.kp1] = channel;
                if sc.elv < z {
                    p.k2 = left[0] + right[0];
                    p.kp2 = left[1] + right[1];
                }
            }
            Some(p)
        } else {
            // Off by default, a stage below a pilot channel's top stops the run. With
            // `FAST_UNSTEADY_PILOT_BELOW_TOP_FROM_INVERT` the section is scaled from the invert
            // like any other stage the pilot band does not take (static-confirmed, ungraded).
            if sc.pilot_top < BIG && z < sc.pilot_top && !self.pilot_below_top_from_invert {
                return None;
            }
            let d = z - sc.zmn;
            if d < 0.0 {
                return None;
            }
            let f = d / (sc.zstrt - sc.zmn);
            let k1 = f * 1.0 * self.k1[1];
            let k2 = 1.0 * f * self.k2[1];
            let a1 = self.a1[1] * f + ZONE2_FLOOR;
            let a2 = self.a2[1] * f + ZONE2_FLOOR;
            Some(XsProps {
                a1,
                b1: a1 / d,
                a2,
                b2: a2 / d,
                k1,
                kp1: k1 / d,
                k2,
                kp2: k2 / d,
                stor: 0.0,
                bstor: 0.0,
                top_width: f * self.tw[1] + ZONE2_FLOOR,
                extension: Extension::BelowFirstRow,
            })
        }
    }
}

/// Reads a single cross-section property in geometry order.
pub fn read_xs_property(h: &H5, name: &str, nodes: usize) -> Result<Vec<f32>, Refusal> {
    let (_, values) = h.f32_array(&format!("Geometry/GeomPreprocess/XSEC Properties/{name}"))?;
    if values.len() != nodes {
        return Err(Refusal::invalid(format!("XSEC Properties/{name}: length")));
    }
    Ok(values)
}

/// Reads the cross-section hydraulic tables shared by the 1D output calculations.
pub fn read_xs_tables(h: &H5, nodes: usize) -> Result<Vec<XsTable>, Refusal> {
    const PT: &str = "Geometry/Cross Sections/Property Tables";
    let (ishape, info) = h.i32_array(&format!("{PT}/XSEC Info"))?;
    let (vshape, val) = h.f32_array(&format!("{PT}/XSEC Value"))?;
    if ishape != [nodes as u64, 3] || vshape.get(1) != Some(&(col::N as u64)) {
        return Err(Refusal::invalid(format!(
            "property tables: XSEC Info {ishape:?}, XSEC Value {vshape:?}"
        )));
    }
    let xp = |name| read_xs_property(h, name, nodes);
    let (zstrt, zinc, zmn) = (xp("ZSTRT")?, xp("ZINC")?, xp("ZMN")?);
    let (elv, zob) = (xp("ELV")?, xp("Z_OB_Store")?);
    let (pilot, slot) = (xp("Top of Pilot Channel")?, xp("Priessman Elevation")?);
    let encroached = h.exists(fast_unsteady_bundle::capability::ENCROACHMENT_TABLE_MARKER)?;
    let mut tables = Vec::with_capacity(nodes);
    for i in 0..nodes {
        let (st, cnt) = (info[3 * i] as usize, info[3 * i + 1] as usize);
        if st
            .checked_add(cnt)
            .is_none_or(|end| end > val.len() / col::N)
        {
            return Err(Refusal::invalid(format!(
                "cross section {} property rows",
                i + 1
            )));
        }
        let rows: Vec<[f32; col::N]> = (st..st + cnt)
            .map(|r| {
                let mut a = [0.0f32; col::N];
                a.copy_from_slice(&val[r * col::N..(r + 1) * col::N]);
                a
            })
            .collect();
        let sc = XsScalars {
            zstrt: zstrt[i],
            zinc: zinc[i],
            zmn: zmn[i],
            elv: elv[i],
            z_ob_store: zob[i],
            pilot_top: pilot[i],
            slot_elev: slot[i],
        };
        let mut table = XsTable::new(&rows, sc, i)?;
        table.set_encroached(encroached);
        tables.push(table);
    }
    Ok(tables)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(z: f32, ach: f32, kch: f32) -> [f32; col::N] {
        let mut r = [0.0; col::N];
        r[col::ELEV] = z;
        r[col::AREA_CH] = ach;
        r[col::CONV_CH] = kch;
        r
    }

    /// JunctionHydraulics g03 XS 101 rows 0-7 (from the native geometry HDF).
    fn jh101() -> XsTable {
        XsTable::new(
            &[
                row(74.53, 0.0, 0.0),
                row(75.03, 3.824997, 64.059105),
                row(76.03, 31.049984, 1267.4167),
                row(77.03, 65.24997, 4039.6064),
                row(78.03, 103.04997, 8065.014),
                row(79.03, 144.44997, 13287.786),
                row(80.03, 189.44998, 19703.795),
                row(81.03, 238.04999, 27331.27),
            ],
            XsScalars {
                zstrt: 75.03,
                zinc: 1.0,
                zmn: 74.54,
                elv: 82.03,
                z_ob_store: 82.53,
                pilot_top: BIG,
                slot_elev: BIG,
            },
            0,
        )
        .unwrap()
    }

    #[test]
    fn interpolates_in_table() {
        // Initial-condition stage of XS 101 in JH p04; the native Jacobian implies dA/dz =
        // 45.000015 (continuity coefficient 0.07500003 = B / 600 s).
        let p = jh101().eval(79.576355).unwrap();
        assert_eq!(p.b1, 45.000015);
        assert_eq!(p.a2, ZONE2_FLOOR);
        assert_eq!(p.k2, 0.0);
        assert_eq!(p.extension, Extension::None);
        assert!((p.a1 - 169.03601).abs() < 1e-4);
        assert!((p.k1 - 16793.213).abs() < 1e-2);
    }

    #[test]
    fn the_velocity_coefficient_is_rebuilt_only_above_the_table_with_the_switch() {
        let t = jh101();
        let (q, g) = (500.0f32, 32.174f32);
        // Seven regular rows 1 ft apart from 75.03 ft.
        for z in [79.5f32, 7.0 * 1.0 + 75.03] {
            let [off, on] = [false, true].map(|on| t.energy_head(z, q, g, on).to_bits());
            assert_eq!(off, on);
        }
        let z = 83.5f32;
        let p = t.eval(z).unwrap();
        // These rows hold no velocity coefficient and no overbank conveyance.
        assert_eq!(t.energy_head(z, q, g, false), z);
        let alpha = (p.k1 * p.k1 / p.a1) / (p.k1 * p.k1 / (p.a1 + ZONE2_FLOOR));
        let v = q / p.a1;
        assert_eq!(t.energy_head(z, q, g, true), z + (v * v * alpha) / (g + g));
    }

    #[test]
    fn a_stage_on_the_pilot_top_takes_the_first_row_only_with_the_switch() {
        let scalars = XsScalars {
            zstrt: 12.0,
            zinc: 1.0,
            zmn: 10.0,
            elv: 20.0,
            z_ob_store: 21.0,
            pilot_top: 11.0,
            slot_elev: BIG,
        };
        let rows = [
            row(10.0, 0.0, 0.0),
            row(11.0, 1.0, 10.0),
            row(12.0, 4.0, 60.0),
            row(13.0, 8.0, 140.0),
        ];
        let mut t = XsTable::new(&rows, scalars, 0).unwrap();
        let off = t.eval(11.0).unwrap();
        assert_eq!((off.a1, off.extension), (1.0, Extension::None));
        let above = t.eval(11.5).unwrap();
        t.set_pilot_tie_first_row(true);
        let tie = t.eval(11.0).unwrap();
        assert_eq!(tie.extension, Extension::BelowFirstRow);
        assert_eq!(tie.a1, 0.5 + ZONE2_FLOOR);
        assert_eq!(t.eval(11.5), Some(above));
        assert!(t.eval(10.5).is_none());
    }

    #[test]
    fn a_stage_below_the_pilot_top_is_scaled_from_the_invert_only_with_the_switch() {
        let scalars = XsScalars {
            zstrt: 12.0,
            zinc: 1.0,
            zmn: 10.0,
            elv: 20.0,
            z_ob_store: 21.0,
            pilot_top: 11.0,
            slot_elev: BIG,
        };
        let rows = [
            row(10.0, 0.0, 0.0),
            row(11.0, 1.0, 10.0),
            row(12.0, 4.0, 60.0),
            row(13.0, 8.0, 140.0),
        ];
        let mut t = XsTable::new(&rows, scalars, 0).unwrap();
        // Off by default, the stage stops the run.
        assert!(t.eval(10.5).is_none());
        t.set_pilot_below_top_from_invert(true);
        // A quarter of the way from the invert to the first regular elevation.
        let p = t.eval(10.5).unwrap();
        assert_eq!(p.extension, Extension::BelowFirstRow);
        assert_eq!((p.a1, p.k1), (0.25 + ZONE2_FLOOR, 2.5));
        assert!(t.eval(9.5).is_none());
        // These rows hold no velocity coefficient, so the head is the stage.
        assert_eq!(t.energy_head(10.5, 1.0, 32.174, false), 10.5);
    }

    /// Above the last row every value keeps the last interval's line, except that in an encroached
    /// table each subarea's conveyance follows its own area to the 5/3 power.
    #[test]
    fn conveyance_above_an_encroached_table_follows_each_subarea() {
        let mut rows = [
            row(10.0, 0.0, 0.0),
            row(11.0, 10.0, 100.0),
            row(12.0, 20.0, 400.0),
            row(13.0, 32.0, 900.0),
        ];
        // The left overbank grows; the right one stays dry.
        (rows[2][col::AREA_LOB], rows[2][col::CONV_LOB]) = (2.0, 10.0);
        (rows[3][col::AREA_LOB], rows[3][col::CONV_LOB]) = (8.0, 60.0);
        let scalars = XsScalars {
            zstrt: 11.0,
            zinc: 1.0,
            zmn: 10.0,
            elv: 11.5,
            z_ob_store: 11.5,
            pilot_top: BIG,
            slot_elev: BIG,
        };
        let mut t = XsTable::new(&rows, scalars, 0).unwrap();
        let line = t.eval(14.0).unwrap();
        assert_eq!(
            (line.k1, line.k2, line.kp1, line.kp2),
            (1400.0, 110.0, 500.0, 50.0)
        );
        t.set_encroached(true);
        let top = t.eval(13.0).unwrap();
        assert_eq!(
            (top.k1, top.k2, top.extension),
            (900.0, 60.0, Extension::None)
        );
        let p = t.eval(14.0).unwrap();
        assert_eq!(p.extension, Extension::AboveTop);
        assert_eq!((p.a1, p.a2), (44.0, 14.0 + ZONE2_FLOOR));
        let expect = |k: f32, a: f32, at: f32| k * (a / at).powf(5.0 / 3.0);
        assert!((p.k1 - expect(900.0, 44.0, 32.0)).abs() < 0.01, "{p:?}");
        assert!((p.k2 - expect(60.0, 14.0, 8.0)).abs() < 0.01, "{p:?}");
        // The slopes are those of the conveyance itself.
        let up = t.eval(14.01).unwrap();
        assert!((p.kp1 - (up.k1 - p.k1) / 0.01).abs() < 0.01 * p.kp1);
        assert!((p.kp2 - (up.k2 - p.k2) / 0.01).abs() < 0.02 * p.kp2);
    }

    #[test]
    fn extrapolates_above_and_scales_below() {
        let t = jh101();
        assert_eq!(t.eval(83.0).unwrap().extension, Extension::AboveTop);
        let b = t.eval(74.78).unwrap();
        assert_eq!(b.extension, Extension::BelowFirstRow);
        assert!(b.a1 > 0.0 && b.a1 < 3.83);
        assert!(t.eval(74.53).is_none());
    }
}
