//! Hand transcriptions of the Rattle-proved arithmetic kernels.
//!
//! Each function keeps the operations and their order of the proved crate it names (`fdonor`,
//! `fjury`, `fsecant`, `fhll`, `fktab`, `fcharge`) and of the C++ headers of the same kernels that
//! `swe_mode2_engine.cu` embeds. Rust never fuses a multiply and an add, so these give the bits
//! of the headers built with `-ffp-contract=off` and of the CUDA kernels, which call
//! `__dadd_rn` / `__dmul_rn`. The transcriptions are tested, not themselves proved.
//!
//! Do not reorder, fuse or reassociate anything here: the proofs are about these very sums.

/// `2^e` for an exponent in the normal range.
pub const fn pow2(e: i64) -> f64 {
    f64::from_bits(((1023 + e) as u64) << 52)
}

/// `fdonor`: a volume limiter that cannot leave a cell below zero in rounded arithmetic.
///
/// Proved for flows, volumes and `dt` from 0 to 2^300 and at most 2^20 faces per cell: the factor
/// is from 0 to 1 and exactly 1.0 when the cell can afford all its outflows; the new volume is an
/// ordinary number and not below 0; both cells of a face compute `exchange` from the same three
/// numbers, so what one loses the other gains, bit for bit.
pub mod donor {
    use super::pow2;

    pub const SHAVE: f64 = 1.0 - pow2(-48);
    pub const BACK: f64 = 1.0 - pow2(-30);

    #[inline(always)]
    pub fn exchange(flow: f64, factor: f64, dt: f64) -> f64 {
        dt * (factor * flow)
    }

    #[inline(always)]
    pub fn least(a: f64, b: f64) -> f64 {
        if b < a { b } else { a }
    }

    #[inline(always)]
    pub fn drawn(faces: usize, out: &impl Fn(usize) -> f64, factor: f64, dt: f64) -> f64 {
        let mut sum = 0.0;
        for k in 0..faces {
            sum += exchange(out(k), factor, dt);
        }
        sum
    }

    /// Pass 1: the share of its outflows a cell of `volume` can afford.
    #[inline(always)]
    pub fn donor_factor(volume: f64, faces: usize, out: &impl Fn(usize) -> f64, dt: f64) -> f64 {
        let all = drawn(faces, out, 1.0, dt);
        if all <= volume {
            return 1.0;
        }
        let near = volume / all * SHAVE;
        if drawn(faces, out, near, dt) <= volume {
            return near;
        }
        let less = near * BACK;
        if drawn(faces, out, less, dt) <= volume {
            return less;
        }
        0.0
    }

    /// Pass 2: the volume after the exchanges. `out(k)` and `inn(k)` are one-way flows, both
    /// `>= 0`; with a donor limiter `other(k)` is 1.0 and `theirs(k)` the neighbour's factor.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn new_volume(
        volume: f64,
        mine: f64,
        faces: usize,
        out: &impl Fn(usize) -> f64,
        other: &impl Fn(usize) -> f64,
        inn: &impl Fn(usize) -> f64,
        theirs: &impl Fn(usize) -> f64,
        dt: f64,
    ) -> f64 {
        let mut held = volume;
        let mut lost = 0.0;
        for k in 0..faces {
            held += exchange(inn(k), theirs(k), dt);
            lost += exchange(out(k), least(mine, other(k)), dt);
        }
        held + (-lost)
    }
}

/// The directed-rounding helpers `fjury` and `fcharge` share.
mod margin {
    use super::pow2;

    pub const LIMIT: f64 = pow2(332);
    pub const ROOM: f64 = pow2(830);
    pub const UNIT: f64 = pow2(-50);
    pub const HAIR: f64 = pow2(-960);

    #[inline(always)]
    pub fn within(v: f64, limit: f64) -> bool {
        -limit <= v && v <= limit
    }

    #[inline(always)]
    pub fn below(z: f64) -> f64 {
        z + -((if z < 0.0 { -z } else { z }) * UNIT + HAIR)
    }

    #[inline(always)]
    pub fn add_below(s: f64, a: f64, x: f64) -> f64 {
        below(s + below(a * x))
    }
}

/// `fjury`: the stability margin of an explicit cell.
pub mod jury {
    use super::margin::{LIMIT, ROOM, add_below, within};

    /// True only if `sum(w) <= theta (1 + gamma) storage` holds exactly for the gamma of every
    /// explicit face of the cell. False means "not shown": step the cell implicitly.
    #[inline(always)]
    pub fn stable(
        faces: usize,
        weight: &impl Fn(usize) -> f64,
        gamma: &impl Fn(usize) -> f64,
        storage: f64,
        theta: f64,
    ) -> bool {
        if !within(storage, LIMIT) || !within(theta, LIMIT) {
            return false;
        }
        let mut under = 0.0;
        let mut least = 1.0;
        for k in 0..faces {
            let w = weight(k);
            let g = gamma(k);
            if !within(w, LIMIT) || !within(g, LIMIT) || !(0.0 <= g) {
                return false;
            }
            under = add_below(under, -1.0, w);
            if !within(under, ROOM) {
                return false;
            }
            if g < least {
                least = g;
            }
        }
        let base = add_below(0.0, theta, storage);
        if !within(base, LIMIT) || !(0.0 <= base) {
            return false;
        }
        -under <= add_below(base, base, least)
    }
}

/// `fsecant`: the mean flow area of a face between two water levels.
pub mod secant {
    #[inline(always)]
    fn rising(
        low: f64,
        high: f64,
        k_low: f64,
        k_high: f64,
        a_low: f64,
        a_high: f64,
        straight: bool,
    ) -> f64 {
        let gap = high + -low;
        if !(0.0 < gap) {
            return a_low;
        }
        let mean = if straight {
            0.5 * (a_low + a_high)
        } else {
            (k_high + -k_low) / gap
        };
        if mean <= a_low {
            a_low
        } else if a_high <= mean {
            a_high
        } else {
            mean
        }
    }

    /// `(K(b) - K(a)) / (b - a)`, never outside the two areas, the same bits from either side of
    /// the face. `straight`: both levels are in one interval of the table.
    #[inline(always)]
    pub fn secant_area(
        a: f64,
        b: f64,
        k_a: f64,
        k_b: f64,
        area_a: f64,
        area_b: f64,
        straight: bool,
    ) -> f64 {
        if b < a {
            rising(b, a, k_b, k_a, area_b, area_a, straight)
        } else {
            rising(a, b, k_a, k_b, area_a, area_b, straight)
        }
    }
}

/// `fhll`: the flow through a face as what leaves each of its two cells (Harten, Lax, van Leer).
pub mod hll {
    use super::pow2;

    pub const STILL: f64 = pow2(-100);

    /// The slower backward wave, `speed - wave` on either side; `wave >= 0`.
    #[inline(always)]
    pub fn slowest(speed_a: f64, wave_a: f64, speed_b: f64, wave_b: f64) -> f64 {
        let a = speed_a + -wave_a;
        let b = speed_b + -wave_b;
        if b < a { b } else { a }
    }

    /// What leaves a cell. `speed`, `back` and `front` count away from the cell; `back <= speed`.
    #[inline(always)]
    pub fn outflow(area: f64, speed: f64, back: f64, front: f64) -> f64 {
        let ahead = if 0.0 < front { front } else { 0.0 };
        let behind = if back < 0.0 { -back } else { 0.0 };
        let spread = ahead + behind;
        if !(STILL < spread) {
            return 0.0;
        }
        area * (ahead * (speed + behind) / spread)
    }

    /// The flow to the right; its size is what `donor_factor` takes, for the cell it leaves.
    #[inline(always)]
    pub fn net(from_left: f64, from_right: f64) -> f64 {
        from_left + -from_right
    }

    /// `(from_left, from_right)` with the wave speeds of Davis.
    #[inline(always)]
    pub fn face(
        area_l: f64,
        u_l: f64,
        wave_l: f64,
        area_r: f64,
        u_r: f64,
        wave_r: f64,
    ) -> (f64, f64) {
        let back = slowest(u_l, wave_l, u_r, wave_r);
        let front = -slowest(-u_r, wave_r, -u_l, wave_l);
        (
            outflow(area_l, u_l, back, front),
            outflow(area_r, -u_r, -front, -back),
        )
    }
}

/// `fktab`: the flow area of a face and its integral over the water level, from the face's table.
pub mod ktab {
    /// The area and `K = int A dz` at a level, and the interval of the table the level is in
    /// (`-1` below the first row, `n - 1` at or above the last).
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct Pair {
        pub area: f64,
        pub k: f64,
        pub interval: i32,
    }

    #[inline(always)]
    pub fn under(k: f64, a0: f64, a: f64, x: f64) -> f64 {
        k + 0.5 * (a0 + a) * x
    }

    /// K at the upper row of an interval. A table starts with `K = 0`.
    #[inline(always)]
    pub fn knot(z0: f64, z1: f64, a0: f64, a1: f64, k0: f64) -> f64 {
        under(k0, a0, a1, z1 + -z0)
    }

    /// `z0 <= eta <= z1`, `a0 <= a1`: the area on the line between the rows, capped at `a1`.
    #[inline(always)]
    pub fn inside(z0: f64, z1: f64, a0: f64, a1: f64, k0: f64, eta: f64) -> (f64, f64) {
        let gap = z1 + -z0;
        let x = eta + -z0;
        let line = if 0.0 < gap {
            a0 + x / gap * (a1 + -a0)
        } else {
            a0
        };
        let a = if line < a1 { line } else { a1 };
        (a, under(k0, a0, a, x))
    }

    /// `eta >= z`, above the last row: the area grows with the face's width.
    #[inline(always)]
    pub fn above(z: f64, a: f64, k: f64, width: f64, eta: f64) -> (f64, f64) {
        let x = eta + -z;
        let top = a + width * x;
        (top, under(k, a, top, x))
    }

    /// The whole table of `n >= 1` rows: nothing below the first row. (`look` finds the interval
    /// and is not part of the proof.)
    #[inline(always)]
    pub fn look(z: &[f32], a: &[f32], k: &[f64], width: f64, eta: f64) -> Pair {
        let n = z.len();
        if !(z[0] as f64 <= eta) {
            return Pair {
                area: 0.0,
                k: 0.0,
                interval: -1,
            };
        }
        if z[n - 1] as f64 <= eta {
            let (area, kk) = above(z[n - 1] as f64, a[n - 1] as f64, k[n - 1], width, eta);
            return Pair {
                area,
                k: kk,
                interval: (n - 1) as i32,
            };
        }
        let mut i = 0usize;
        let mut end = n - 1;
        while end - i > 1 {
            let m = i + (end - i) / 2;
            if z[m] as f64 <= eta {
                i = m;
            } else {
                end = m;
            }
        }
        let (area, kk) = inside(
            z[i] as f64,
            z[i + 1] as f64,
            a[i] as f64,
            a[i + 1] as f64,
            k[i],
            eta,
        );
        Pair {
            area,
            k: kk,
            interval: i as i32,
        }
    }
}

/// `fcharge`: does a cell's storage carry the charge of its explicit faces,
/// `sum w (1 + price / own) <= 4 (1 - margin) storage`?
pub mod charge {
    use super::margin::{LIMIT, ROOM, add_below, within};

    /// True only if the bound holds exactly, and `own > 0`, `storage > 0`, `0 <= margin < 1`,
    /// every weight `>= 0` and every price `> 0`. False means "not shown": step the cell
    /// implicitly. The whole-mesh theorem also needs what one cell cannot see: both sides of a
    /// face use the same weight, and every explicit cell passes with the same prices.
    #[inline(always)]
    pub fn charged(
        faces: usize,
        weight: &impl Fn(usize) -> f64,
        price: &impl Fn(usize) -> f64,
        own: f64,
        storage: f64,
        margin: f64,
    ) -> bool {
        if !within(own, LIMIT) || !within(storage, LIMIT) || !within(margin, LIMIT) {
            return false;
        }
        if !(0.0 < own) || !(0.0 < storage) || !(0.0 <= margin) || !(margin < 1.0) {
            return false;
        }
        let mut under = 0.0;
        for k in 0..faces {
            let w = weight(k);
            let p = price(k);
            if !within(w, LIMIT) || !within(p, LIMIT) || !(0.0 <= w) || !(0.0 < p) {
                return false;
            }
            let half = add_below(under, -own, w);
            if !within(half, ROOM) {
                return false;
            }
            under = add_below(half, -p, w);
            if !within(under, ROOM) {
                return false;
            }
        }
        let base = add_below(0.0, storage, own);
        if !within(base, LIMIT) {
            return false;
        }
        let four = add_below(base, 3.0, base);
        if !within(four, LIMIT) {
            return false;
        }
        -under <= add_below(four, -margin, four)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small deterministic generator (SplitMix64): the tests need no dependency.
    pub(crate) struct Rng(pub u64);
    impl Rng {
        pub fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        pub fn unit(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    #[test]
    fn constants_are_the_headers() {
        assert_eq!(pow2(-48), 3.552713678800501e-15);
        assert_eq!(donor::SHAVE, 1.0 - 3.552713678800501e-15);
        assert_eq!(donor::BACK, 1.0 - 9.313225746154785e-10);
        assert_eq!(hll::STILL, 7.888609052210118e-31);
        assert_eq!(pow2(0), 1.0);
        assert_eq!(pow2(10), 1024.0);
    }

    #[test]
    fn donor_never_leaves_a_cell_below_zero() {
        let mut rng = Rng(7);
        for _ in 0..20000 {
            let faces = 1 + (rng.next() % 7) as usize;
            let scale = pow2((rng.next() % 80) as i64 - 40);
            let volume = rng.unit()
                * scale
                * if rng.next().is_multiple_of(5) {
                    0.0
                } else {
                    1.0
                };
            let out: Vec<f64> = (0..faces)
                .map(|_| {
                    if rng.next().is_multiple_of(3) {
                        0.0
                    } else {
                        rng.unit() * scale * 8.0
                    }
                })
                .collect();
            let inn: Vec<f64> = (0..faces).map(|_| rng.unit() * scale).collect();
            let theirs: Vec<f64> = (0..faces).map(|_| rng.unit()).collect();
            let dt = 0.01 + rng.unit() * 5.0;
            let f = donor::donor_factor(volume, faces, &|k| out[k], dt);
            assert!((0.0..=1.0).contains(&f));
            let v = donor::new_volume(
                volume,
                f,
                faces,
                &|k| out[k],
                &|_| 1.0,
                &|k| inn[k],
                &|k| theirs[k],
                dt,
            );
            assert!(v >= 0.0 && v.is_finite(), "{v} from {volume} {out:?}");
            if donor::drawn(faces, &|k| out[k], 1.0, dt) <= volume {
                assert_eq!(f, 1.0);
            }
        }
    }

    #[test]
    fn donor_exchange_is_the_same_bits_on_both_sides() {
        // Two cells and one face: what the donor loses is what the receiver gains.
        let (dt, flow) = (1.7, 0.3331);
        let donor_volume = 0.2;
        let f = donor::donor_factor(donor_volume, 1, &|_| flow, dt);
        assert!(f < 1.0);
        let left = donor::new_volume(
            donor_volume,
            f,
            1,
            &|_| flow,
            &|_| 1.0,
            &|_| 0.0,
            &|_| 1.0,
            dt,
        );
        let right = donor::new_volume(0.0, 1.0, 1, &|_| 0.0, &|_| 1.0, &|_| flow, &|_| f, dt);
        assert!(left >= 0.0);
        assert_eq!(right, donor::exchange(flow, f, dt));
        assert!(((donor_volume - left) - right).abs() <= 1e-17);
    }

    #[test]
    fn jury_is_strict_about_its_margin() {
        let w = [0.4, 0.3, 0.25];
        let g = [1.0, 0.9, 0.8];
        // sum w = 0.95 <= theta (1 + 0.8) storage
        assert!(jury::stable(3, &|k| w[k], &|k| g[k], 1.0, 0.6));
        assert!(!jury::stable(3, &|k| w[k], &|k| g[k], 1.0, 0.52));
        assert!(!jury::stable(3, &|k| w[k], &|_| f64::NAN, 1.0, 0.6));
        assert!(!jury::stable(3, &|k| w[k], &|_| -0.1, 1.0, 0.6));
        // The exact boundary is "not shown": the rounding margin is one-sided.
        assert!(!jury::stable(1, &|_| 2.0, &|_| 1.0, 1.0, 1.0));
        assert!(jury::stable(
            1,
            &|_| 2.0 * (1.0 - 1e-12),
            &|_| 1.0,
            1.0,
            1.0
        ));
    }

    #[test]
    fn charge_with_unit_prices_is_the_jury_bound() {
        let mut rng = Rng(11);
        for _ in 0..20000 {
            let faces = 1 + (rng.next() % 6) as usize;
            let w: Vec<f64> = (0..faces).map(|_| rng.unit()).collect();
            let gmin = rng.unit();
            let storage = 0.1 + rng.unit() * 3.0;
            let eps = 0.005;
            let margin = 1.0 - (1.0 + gmin) * (1.0 - eps) / 2.0;
            let c = charge::charged(faces, &|k| w[k], &|_| 1.0, 1.0, storage, margin);
            let sum: f64 = w.iter().sum();
            let bound = (1.0 + gmin) * (1.0 - eps) * storage;
            if sum < bound * (1.0 - 1e-9) {
                assert!(c);
            }
            if sum > bound * (1.0 + 1e-9) {
                assert!(!c);
            }
        }
        assert!(!charge::charged(1, &|_| 0.1, &|_| 0.0, 1.0, 1.0, 0.0));
        assert!(!charge::charged(1, &|_| 0.1, &|_| 1.0, 1.0, 0.0, 0.0));
        assert!(!charge::charged(1, &|_| 0.1, &|_| 1.0, 1.0, 1.0, 1.0));
        assert!(!charge::charged(1, &|_| -0.1, &|_| 1.0, 1.0, 1.0, 0.0));
    }

    #[test]
    fn charge_is_monotone_in_its_margin() {
        let mut rng = Rng(13);
        for _ in 0..20000 {
            let faces = 1 + (rng.next() % 6) as usize;
            let w: Vec<f64> = (0..faces).map(|_| rng.unit() * 2.0).collect();
            let p: Vec<f64> = (0..faces).map(|_| 0.01 + rng.unit() * 4.0).collect();
            let own = 0.01 + rng.unit() * 4.0;
            let storage = 0.1 + rng.unit() * 3.0;
            let (m0, m1) = (rng.unit() * 0.9, rng.unit() * 0.9);
            let (lo, hi) = if m0 < m1 { (m0, m1) } else { (m1, m0) };
            let tight = charge::charged(faces, &|k| w[k], &|k| p[k], own, storage, hi);
            let loose = charge::charged(faces, &|k| w[k], &|k| p[k], own, storage, lo);
            assert!(
                !tight || loose,
                "a pass at the larger margin is a pass at the smaller"
            );
        }
    }

    #[test]
    fn secant_area_stays_between_the_two_areas() {
        let mut rng = Rng(17);
        for _ in 0..20000 {
            let (a, b) = (rng.unit() * 10.0, rng.unit() * 10.0);
            // a rectangle of width 3 above level 2: A = 3 (z - 2)+, K = 1.5 (z - 2)+^2
            let area = |z: f64| if z > 2.0 { 3.0 * (z - 2.0) } else { 0.0 };
            let kk = |z: f64| {
                if z > 2.0 {
                    1.5 * (z - 2.0) * (z - 2.0)
                } else {
                    0.0
                }
            };
            let s = secant::secant_area(a, b, kk(a), kk(b), area(a), area(b), false);
            let (lo, hi) = if area(a) < area(b) {
                (area(a), area(b))
            } else {
                (area(b), area(a))
            };
            assert!(lo <= s && s <= hi);
            let t = secant::secant_area(b, a, kk(b), kk(a), area(b), area(a), false);
            assert_eq!(s.to_bits(), t.to_bits(), "the same bits from either side");
        }
        assert_eq!(secant::secant_area(1.0, 1.0, 5.0, 5.0, 2.0, 2.0, true), 2.0);
    }

    #[test]
    fn hll_net_is_area_times_speed_in_uniform_flow_and_zero_at_rest() {
        let (l, r) = hll::face(2.0, 0.0, 3.0, 2.0, 0.0, 3.0);
        assert_eq!(hll::net(l, r), 0.0);
        let (l, r) = hll::face(2.0, 1.5, 3.0, 2.0, 1.5, 3.0);
        assert!((hll::net(l, r) - 3.0).abs() < 1e-15);
        // supercritical to the right: everything comes from the left
        let (l, r) = hll::face(2.0, 5.0, 1.0, 7.0, 5.0, 1.0);
        assert_eq!(r, 0.0);
        assert!((l - 10.0).abs() < 1e-14);
        // still water with no waves at all
        let (l, r) = hll::face(2.0, 0.0, 0.0, 2.0, 0.0, 0.0);
        assert_eq!((l, r), (0.0, 0.0));
        // both one-way flows are never negative
        let mut rng = Rng(19);
        for _ in 0..20000 {
            let u = (rng.unit() - 0.5) * 20.0;
            let (wl, wr) = (rng.unit() * 6.0, rng.unit() * 6.0);
            let (l, r) = hll::face(rng.unit() * 9.0, u, wl, rng.unit() * 9.0, u, wr);
            assert!(l >= 0.0 && r >= 0.0);
        }
    }

    #[test]
    fn ktab_is_the_integral_of_its_area() {
        let z = [1.0f32, 2.0, 4.0];
        let a = [0.0f32, 3.0, 5.0];
        let mut k = [0.0f64; 3];
        for i in 1..3 {
            k[i] = ktab::knot(
                z[i - 1] as f64,
                z[i] as f64,
                a[i - 1] as f64,
                a[i] as f64,
                k[i - 1],
            );
        }
        assert_eq!(k, [0.0, 1.5, 9.5]);
        let p = ktab::look(&z, &a, &k, 2.0, 0.5);
        assert_eq!((p.area, p.k, p.interval), (0.0, 0.0, -1));
        let p = ktab::look(&z, &a, &k, 2.0, 1.5);
        assert_eq!((p.area, p.k, p.interval), (1.5, 0.375, 0));
        let p = ktab::look(&z, &a, &k, 2.0, 3.0);
        assert_eq!((p.area, p.k, p.interval), (4.0, 5.0, 1));
        let p = ktab::look(&z, &a, &k, 2.0, 5.0);
        assert_eq!((p.area, p.k, p.interval), (7.0, 15.5, 2));
        // one row: a rectangle above its crest
        let p = ktab::look(&z[..1], &a[..1], &k[..1], 4.0, 1.5);
        assert_eq!((p.area, p.k, p.interval), (2.0, 0.5, 0));
    }
}
