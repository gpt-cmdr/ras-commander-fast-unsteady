//! CI-runnable CPU-only verification of the P08 `wgpu` Fixed64 integer-transfer shaders:
//!
//! 1. Full WGSL parse + `naga` validation of all four compute shaders (`WGSL_FACE_FLUX`,
//!    `WGSL_CELL_LIMIT`, `WGSL_FACE_LIMIT`, `WGSL_CELL_UPDATE`) with `ValidationFlags::all()` and
//!    `Capabilities::empty()` (no `SHADER_F64` or optional extensions).
//! 2. Host-side differential tests mirroring the exact WGSL integer-transfer primitives
//!    (`f32_mag_to_u64`, signed `quantize` with sub-quantum carry, 64-iteration `mul_div_floor`
//!    on `(u32, u32)` pairs, and the 4-pass `face_flux -> cell_limit -> face_limit -> cell_update`
//!    sink-priority + boundary-ledger + clamp-counter pipeline) cross-checked against exact
//!    `u128`/`i128` arithmetic.
//!
//! This module has no `#[cfg(feature = "gpu-wgpu")]` gate so it executes on every CI runner
//! under `cargo test --workspace --locked` without requiring a GPU adapter.

use crate::layout::GHOST_CELL;
use crate::shaders::{WGSL_CELL_LIMIT, WGSL_CELL_UPDATE, WGSL_FACE_FLUX, WGSL_FACE_LIMIT};

type U64Pair = [u32; 2];

const MAX_TRANSFER_QUANTA: f32 = (1_u64 << 54) as f32; // 2^54

#[inline]
fn u64_to_pair(v: u64) -> U64Pair {
    [v as u32, (v >> 32) as u32]
}

#[inline]
fn pair_to_u64(a: U64Pair) -> u64 {
    (u64::from(a[1]) << 32) | u64::from(a[0])
}

#[inline]
fn pair_to_i64(a: U64Pair) -> i64 {
    pair_to_u64(a) as i64
}

#[inline]
fn u64_add(a: U64Pair, b: U64Pair) -> U64Pair {
    let lo = a[0].wrapping_add(b[0]);
    let carry = u32::from(lo < a[0]);
    let hi = a[1].wrapping_add(b[1]).wrapping_add(carry);
    [lo, hi]
}

#[inline]
fn u64_sub(a: U64Pair, b: U64Pair) -> U64Pair {
    let borrow = u32::from(a[0] < b[0]);
    let lo = a[0].wrapping_sub(b[0]);
    let hi = a[1].wrapping_sub(b[1]).wrapping_sub(borrow);
    [lo, hi]
}

#[inline]
fn u64_gt(a: U64Pair, b: U64Pair) -> bool {
    (a[1] > b[1]) || ((a[1] == b[1]) && (a[0] > b[0]))
}

#[inline]
fn u64_is_neg(a: U64Pair) -> bool {
    (a[1] & 0x8000_0000) != 0
}

#[inline]
fn u64_is_zero(a: U64Pair) -> bool {
    a[0] == 0 && a[1] == 0
}

/// Exact host mirror of WGSL `f32_mag_to_u64`.
fn wgsl_f32_mag_to_u64(mag_in: f32) -> U64Pair {
    let mag = mag_in.clamp(0.0, 1.8e19_f32);
    let hi_f = (mag * (1.0_f32 / 4_294_967_296.0_f32)).floor();
    let hi = hi_f as u32;
    let rem = mag - hi_f * 4_294_967_296.0_f32;
    let lo = rem.max(0.0_f32) as u32;
    [lo, hi]
}

/// Exact host mirror of WGSL `quantize`.
fn wgsl_quantize(rate: f32, scale: f32, carry: f32) -> (U64Pair, f32) {
    let mut x = rate * scale + carry;
    if (x.to_bits() & 0x7f80_0000) == 0x7f80_0000 {
        return ([0, 0], 0.0);
    }
    x = x.clamp(-MAX_TRANSFER_QUANTA, MAX_TRANSFER_QUANTA);
    let whole = x.trunc();
    let mut q = wgsl_f32_mag_to_u64(whole.abs());
    if whole < 0.0 {
        q = u64_sub([0, 0], q);
    }
    (q, x - whole)
}

/// Exact host mirror of WGSL `mul_div_floor` (64-iteration binary long mul/div on `vec2<u32>`).
fn wgsl_mul_div_floor(m: U64Pair, a: U64Pair, o: U64Pair) -> U64Pair {
    let mut quot = [0u32, 0u32];
    let mut rem = [0u32, 0u32];
    for n in 0u32..64u32 {
        let k = 63u32 - n;
        quot = u64_add(quot, quot);
        rem = u64_add(rem, rem);
        let word = if k >= 32 { m[1] } else { m[0] };
        if ((word >> (k & 31)) & 1) != 0 {
            rem = u64_add(rem, a);
        }
        if !u64_gt(o, rem) {
            rem = u64_sub(rem, o);
            quot = u64_add(quot, [1, 0]);
        }
        if !u64_gt(o, rem) {
            rem = u64_sub(rem, o);
            quot = u64_add(quot, [1, 0]);
        }
    }
    quot
}

#[derive(Clone, Copy)]
struct SimFace {
    cell_a: u32,
    cell_b: u32,
    is_boundary: bool,
    orient_neg: bool,
    bc_index: usize,
}

#[derive(Clone, Copy, Default)]
struct SimBudget {
    avail: U64Pair,
    out: U64Pair,
}

/// Host-side mirror of the 4-pass `face_flux -> cell_limit -> face_limit -> cell_update`
/// Fixed64 integer-transfer pipeline.
struct FourPassSim {
    cell_vol: Vec<U64Pair>,
    cell_source_carry: Vec<f32>,
    cell_source_total: Vec<U64Pair>,
    cell_budget: Vec<SimBudget>,
    cell_faces: Vec<Vec<u32>>,
    faces: Vec<SimFace>,
    face_dv: Vec<U64Pair>,
    face_carry: Vec<f32>,
    bc_in: Vec<U64Pair>,
    bc_out: Vec<U64Pair>,
    diag_clamp_count: U64Pair,
    diag_clamp_created: U64Pair,
}

impl FourPassSim {
    fn new(init_vol_quanta: &[u64], faces: Vec<SimFace>, n_bc_faces: usize) -> Self {
        let n_cells = init_vol_quanta.len();
        let n_faces = faces.len();
        let mut cell_faces = vec![Vec::new(); n_cells];
        for (f_idx, f) in faces.iter().enumerate() {
            if f.cell_a != GHOST_CELL {
                // sign_bit == 0 -> cell_a
                cell_faces[f.cell_a as usize].push((f_idx as u32) << 2);
            }
            if f.cell_b != GHOST_CELL {
                // sign_bit == 1 -> cell_b
                cell_faces[f.cell_b as usize].push(((f_idx as u32) << 2) | 1);
            }
        }
        Self {
            cell_vol: init_vol_quanta.iter().copied().map(u64_to_pair).collect(),
            cell_source_carry: vec![0.0; n_cells],
            cell_source_total: vec![[0, 0]; n_cells],
            cell_budget: vec![SimBudget::default(); n_cells],
            cell_faces,
            faces,
            face_dv: vec![[0, 0]; n_faces],
            face_carry: vec![0.0; n_faces],
            bc_in: vec![[0, 0]; n_bc_faces],
            bc_out: vec![[0, 0]; n_bc_faces],
            diag_clamp_count: [0, 0],
            diag_clamp_created: [0, 0],
        }
    }

    /// Execute one substep mirroring passes 1, 2a, 2b, and 3.
    fn step(
        &mut self,
        dt: f32,
        face_q: &[f32],
        cell_source: &[f32],
        enable_limiter: bool,
        record_bc_accum: bool,
        use_cell_budget: bool,
    ) {
        let scale = dt * 65_536.0_f32;

        // Pass 1 (WGSL_FACE_FLUX): quantize each face discharge once with sub-quantum carry.
        for (f, &q_rate) in face_q.iter().enumerate().take(self.faces.len()) {
            let (q, carry) = wgsl_quantize(q_rate, scale, self.face_carry[f]);
            self.face_dv[f] = q;
            self.face_carry[f] = carry;
        }

        // Pass 2a (WGSL_CELL_LIMIT): sink-priority source application + outgoing transfer sum.
        if use_cell_budget {
            for (i, &src) in cell_source.iter().enumerate().take(self.cell_vol.len()) {
                let volume = self.cell_vol[i];
                let mut avail = volume;
                if src != 0.0 {
                    let (q, carry) = wgsl_quantize(src, scale, self.cell_source_carry[i]);
                    self.cell_source_carry[i] = carry;
                    let mut realised = q;
                    if u64_is_neg(realised) {
                        let asked = u64_sub([0, 0], realised);
                        if u64_gt(asked, volume) {
                            realised = u64_sub([0, 0], volume);
                        }
                    }
                    avail = u64_add(volume, realised);
                    self.cell_source_total[i] = u64_add(self.cell_source_total[i], realised);
                }

                let mut outflow = [0u32, 0u32];
                for &packed in &self.cell_faces[i] {
                    let dv = self.face_dv[(packed >> 2) as usize];
                    if u64_is_zero(dv) {
                        continue;
                    }
                    let negative = u64_is_neg(dv);
                    if negative == ((packed & 1) != 0) {
                        let mag = if negative { u64_sub([0, 0], dv) } else { dv };
                        outflow = u64_add(outflow, mag);
                    }
                }
                self.cell_budget[i] = SimBudget {
                    avail,
                    out: outflow,
                };
            }
        }

        // Pass 2b (WGSL_FACE_LIMIT): integer donor-cell limiter + boundary ledger accumulation.
        for f in 0..self.faces.len() {
            let dv = self.face_dv[f];
            if u64_is_zero(dv) {
                continue;
            }
            let meta = self.faces[f];
            let negative = u64_is_neg(dv);
            let mut mag = if negative { u64_sub([0, 0], dv) } else { dv };

            if enable_limiter {
                let donor = if negative { meta.cell_b } else { meta.cell_a };
                if donor != GHOST_CELL {
                    let budget = self.cell_budget[donor as usize];
                    if u64_gt(budget.out, budget.avail) {
                        mag = if u64_is_zero(budget.avail) {
                            [0, 0]
                        } else {
                            wgsl_mul_div_floor(mag, budget.avail, budget.out)
                        };
                        self.face_dv[f] = if negative { u64_sub([0, 0], mag) } else { mag };
                    }
                }
            }

            if record_bc_accum && meta.is_boundary {
                if negative == meta.orient_neg {
                    self.bc_out[meta.bc_index] = u64_add(self.bc_out[meta.bc_index], mag);
                } else {
                    self.bc_in[meta.bc_index] = u64_add(self.bc_in[meta.bc_index], mag);
                }
            }
        }

        // Pass 3 (WGSL_CELL_UPDATE): atomic-free Fixed64 volume gather + clamp diagnostics.
        for i in 0..self.cell_vol.len() {
            let mut v_u64 = if use_cell_budget {
                self.cell_budget[i].avail
            } else {
                self.cell_vol[i]
            };
            for &packed in &self.cell_faces[i] {
                let f_idx = (packed >> 2) as usize;
                let sign_bit = packed & 1;
                if sign_bit == 0 {
                    v_u64 = u64_sub(v_u64, self.face_dv[f_idx]);
                } else {
                    v_u64 = u64_add(v_u64, self.face_dv[f_idx]);
                }
            }
            if u64_is_neg(v_u64) {
                self.diag_clamp_count = u64_add(self.diag_clamp_count, [1, 0]);
                self.diag_clamp_created = u64_add(self.diag_clamp_created, u64_sub([0, 0], v_u64));
                v_u64 = [0, 0];
            }
            self.cell_vol[i] = v_u64;
        }
    }

    fn total_volume_i128(&self) -> i128 {
        self.cell_vol
            .iter()
            .map(|&v| i128::from(pair_to_u64(v)))
            .sum()
    }

    fn total_source_i128(&self) -> i128 {
        self.cell_source_total
            .iter()
            .map(|&s| i128::from(pair_to_i64(s)))
            .sum()
    }

    fn total_bc_net_i128(&self) -> i128 {
        let bc_in: i128 = self.bc_in.iter().map(|&v| i128::from(pair_to_u64(v))).sum();
        let bc_out: i128 = self
            .bc_out
            .iter()
            .map(|&v| i128::from(pair_to_u64(v)))
            .sum();
        bc_in - bc_out
    }
}

#[test]
fn wgsl_all_four_compute_shaders_parse_and_validate_with_naga() {
    use naga::ShaderStage;
    use naga::front::wgsl;
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    let shaders = [
        ("WGSL_FACE_FLUX", WGSL_FACE_FLUX),
        ("WGSL_CELL_LIMIT", WGSL_CELL_LIMIT),
        ("WGSL_FACE_LIMIT", WGSL_FACE_LIMIT),
        ("WGSL_CELL_UPDATE", WGSL_CELL_UPDATE),
    ];

    for (name, source) in shaders {
        let module = wgsl::parse_str(source).unwrap_or_else(|err| {
            panic!(
                "WGSL parse error in {name}:\n{}",
                err.emit_to_string(source)
            )
        });
        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
        validator.validate(&module).unwrap_or_else(|err| {
            panic!(
                "naga validation failed for {name}:\n{}",
                err.emit_to_string(source)
            )
        });
        assert_eq!(
            module.entry_points.len(),
            1,
            "{name} should expose exactly one entry point"
        );
        let ep = &module.entry_points[0];
        assert_eq!(ep.name, "main", "{name} entry point name");
        assert_eq!(ep.stage, ShaderStage::Compute, "{name} stage");
        assert_eq!(
            ep.workgroup_size,
            [256, 1, 1],
            "{name} workgroup_size must be @workgroup_size(256)"
        );
    }
}

#[test]
fn mul_div_floor_matches_u128_across_overflow_and_boundary_cases() {
    // Explicit boundary cases where m * a overflows u64::MAX while a < o and 3 * o <= 2^64.
    let max_o = u64::MAX / 3;
    let p62_minus_1 = (1_u64 << 62) - 1;
    let explicit_cases = [
        // Classic small cases
        (1_u64, 1_u64, 2_u64),
        (7, 10, 11),
        (5, 10, 11),
        (1, 0, 5),
        // Crossing 2^32 word boundary
        ((1_u64 << 32) + 7, (1_u64 << 32) - 3, (1_u64 << 32) + 19),
        // Product m * a > u64::MAX near 2^62 bound
        (p62_minus_1, p62_minus_1 - 1, p62_minus_1),
        (p62_minus_1 - 12345, p62_minus_1 - 67890, p62_minus_1),
        ((1_u64 << 61) + 999, (1_u64 << 61) - 1, (1_u64 << 61) + 1000),
        // Tightest theoretical bound 3 * o <= 2^64
        (max_o, max_o - 1, max_o),
        (max_o - 1, max_o - 1, max_o),
        (max_o / 2 + 1, max_o - 7, max_o),
    ];

    for (m, a, o) in explicit_cases {
        assert!(a < o && u128::from(o) * 3 <= (1_u128 << 64));
        let got = pair_to_u64(wgsl_mul_div_floor(
            u64_to_pair(m),
            u64_to_pair(a),
            u64_to_pair(o),
        ));
        let expected = ((u128::from(m) * u128::from(a)) / u128::from(o)) as u64;
        assert_eq!(got, expected, "mul_div_floor({m}, {a}, {o})");
    }

    // Deterministic stress sweep specifically targeting m * a > u64::MAX.
    let mut state: u64 = 0x5EED_CAFE_BABE_1234;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut overflow_checked = 0_usize;
    for _ in 0..2_000 {
        let o = (1_u64 << 40) + (next_u64() % (max_o - (1_u64 << 40)));
        let a = 1 + (next_u64() % (o - 1));
        let m = 1 + (next_u64() % o);
        if u128::from(m) * u128::from(a) > u128::from(u64::MAX) {
            overflow_checked += 1;
        }
        let got = pair_to_u64(wgsl_mul_div_floor(
            u64_to_pair(m),
            u64_to_pair(a),
            u64_to_pair(o),
        ));
        let expected = ((u128::from(m) * u128::from(a)) / u128::from(o)) as u64;
        assert_eq!(got, expected, "mul_div_floor({m}, {a}, {o})");
    }
    assert!(
        overflow_checked > 1_500,
        "expected most stress cases to overflow u64::MAX"
    );

    // Sub-additivity guarantee: for any partition m_1 + ... + m_k = o, sum(floor(m_j * a / o)) <= a.
    let parts = [
        (1_u64 << 50) + 17,
        (1_u64 << 50) + 29,
        (1_u64 << 49) + 3,
        (1_u64 << 48) + 999_999,
    ];
    let o: u64 = parts.iter().sum();
    let a = o - 1;
    let scaled_sum: u128 = parts
        .iter()
        .map(|&m| {
            u128::from(pair_to_u64(wgsl_mul_div_floor(
                u64_to_pair(m),
                u64_to_pair(a),
                u64_to_pair(o),
            )))
        })
        .sum();
    assert!(scaled_sum <= u128::from(a));
    assert!(u128::from(a) - scaled_sum < parts.len() as u128);
}

#[test]
fn f32_mag_to_u64_and_quantize_edge_cases_match_exact_arithmetic() {
    // f32_mag_to_u64 across word boundaries and up to 2^54.
    let mags = [
        0.0_f32,
        1.0,
        65_536.0,
        4_294_967_040.0,
        4_294_967_296.0, // 2^32 exact
        4_294_967_296.0 * 17.0,
        1.0e12_f32,
        MAX_TRANSFER_QUANTA, // 2^54 exact
    ];
    for mag in mags {
        let got = pair_to_u64(wgsl_f32_mag_to_u64(mag));
        let expected = mag as u64;
        assert_eq!(got, expected, "f32_mag_to_u64({mag})");
    }

    // Non-finite inputs return zero transfer and zero carry.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let (q, carry) = wgsl_quantize(bad, 65_536.0, 0.25);
        assert_eq!(q, [0, 0]);
        assert_eq!(carry, 0.0);
    }

    // Clamping at +-2^54.
    let (q_pos, c_pos) = wgsl_quantize(1.0e30_f32, 65_536.0, 0.0);
    assert_eq!(pair_to_i64(q_pos), 1_i64 << 54);
    assert_eq!(c_pos, 0.0);
    let (q_neg, c_neg) = wgsl_quantize(-1.0e30_f32, 65_536.0, 0.0);
    assert_eq!(pair_to_i64(q_neg), -(1_i64 << 54));
    assert_eq!(c_neg, 0.0);

    // Negative signed two's complement quantization & remainder in (-1, 1).
    let (q, carry) = wgsl_quantize(-1.0_f32, 10.75_f32, -0.5_f32);
    // x = -11.25 -> whole = -11, carry = -0.25
    assert_eq!(pair_to_i64(q), -11);
    assert!((carry - (-0.25_f32)).abs() < 1e-6);
}

#[test]
fn multi_face_over_drain_conserves_quanta_exactly_with_zero_clamps() {
    // Case A: Exact PR #23 reproducer — donor cell 0 holds 10 quanta and two faces request 6 + 5
    // (total 11 > 10), plus an open boundary face requesting 4 more (total 15 > 10).
    let faces = vec![
        SimFace {
            cell_a: 0,
            cell_b: 1,
            is_boundary: false,
            orient_neg: false,
            bc_index: 0,
        },
        SimFace {
            cell_a: 0,
            cell_b: 2,
            is_boundary: false,
            orient_neg: false,
            bc_index: 0,
        },
        SimFace {
            cell_a: 0,
            cell_b: GHOST_CELL,
            is_boundary: true,
            orient_neg: false,
            bc_index: 0,
        },
    ];
    let init = [10_u64, 0, 0];
    let mut sim = FourPassSim::new(&init, faces, 1);

    // Choose dt = 1/65536 so rate == exact quanta per substep.
    let dt = 1.0_f32 / 65_536.0_f32;
    let face_q = [6.0_f32, 5.0_f32, 4.0_f32];
    let sources = [0.0_f32; 3];
    sim.step(dt, &face_q, &sources, true, true, true);

    assert_eq!(pair_to_u64(sim.diag_clamp_count), 0);
    assert_eq!(pair_to_u64(sim.diag_clamp_created), 0);

    // Exact expected floor scaling against u128: floor(m * 10 / 15) = [4, 3, 2], sum = 9 <= 10.
    let exp0 = ((6_u128 * 10) / 15) as u64;
    let exp1 = ((5_u128 * 10) / 15) as u64;
    let exp2 = ((4_u128 * 10) / 15) as u64;
    assert_eq!(pair_to_i64(sim.face_dv[0]), exp0 as i64);
    assert_eq!(pair_to_i64(sim.face_dv[1]), exp1 as i64);
    assert_eq!(pair_to_i64(sim.face_dv[2]), exp2 as i64);
    assert_eq!(pair_to_u64(sim.cell_vol[0]), 10 - (exp0 + exp1 + exp2));
    assert_eq!(pair_to_u64(sim.cell_vol[1]), exp0);
    assert_eq!(pair_to_u64(sim.cell_vol[2]), exp1);
    assert_eq!(pair_to_u64(sim.bc_out[0]), exp2);
    assert_eq!(pair_to_u64(sim.bc_in[0]), 0);

    // Exact global i128 ledger closure: V_final == V_init + sources + bc_in - bc_out.
    let init_total: i128 = init.iter().map(|&v| i128::from(v)).sum();
    assert_eq!(
        sim.total_volume_i128(),
        init_total + sim.total_source_i128() + sim.total_bc_net_i128()
    );

    // Case B: Large 64-bit multi-face over-drain where m * a > u64::MAX inside the limiter.
    let big_avail: u64 = (1_u64 << 40) + 12_345;
    let faces_big = vec![
        SimFace {
            cell_a: 0,
            cell_b: 1,
            is_boundary: false,
            orient_neg: false,
            bc_index: 0,
        },
        SimFace {
            cell_a: 2,
            cell_b: 0, // cell 0 is cell_b, so negative dv drains cell 0!
            is_boundary: false,
            orient_neg: false,
            bc_index: 0,
        },
        SimFace {
            cell_a: 0,
            cell_b: GHOST_CELL,
            is_boundary: true,
            orient_neg: false,
            bc_index: 0,
        },
    ];
    let mut sim_big = FourPassSim::new(&[big_avail, 100, 200], faces_big, 1);
    // dt = 1.0 -> scale = 65536; rate = 2^25 cfs -> transfer = 2^41 quanta per face.
    let q_req = (1_u32 << 25) as f32;
    sim_big.step(1.0, &[q_req, -q_req, q_req], &[0.0; 3], true, true, true);

    assert_eq!(pair_to_u64(sim_big.diag_clamp_count), 0);
    assert_eq!(pair_to_u64(sim_big.diag_clamp_created), 0);
    let m_req = 1_u128 << 41;
    let out_req = 3 * m_req;
    assert!(m_req * u128::from(big_avail) > u128::from(u64::MAX));
    let expected_each = ((m_req * u128::from(big_avail)) / out_req) as u64;
    assert_eq!(pair_to_i64(sim_big.face_dv[0]), expected_each as i64);
    assert_eq!(pair_to_i64(sim_big.face_dv[1]), -(expected_each as i64));
    assert_eq!(pair_to_i64(sim_big.face_dv[2]), expected_each as i64);
    assert_eq!(
        sim_big.total_volume_i128(),
        i128::from(big_avail) + 300 + sim_big.total_source_i128() + sim_big.total_bc_net_i128()
    );
}

#[test]
fn sink_exceeding_stored_volume_caps_at_stored_volume_and_closes_ledger() {
    // Cell 0 holds 50 quanta, sink asks for -200 quanta, AND face 0 simultaneously tries to
    // drain 30 quanta from cell 0 -> sink has priority, capping realised sink at -50, leaving
    // avail = 0, forcing face 0's outflow to 0, with zero clamp firings.
    // Cell 1 holds 0 quanta and sink asks for -100 -> realised sink = 0.
    let faces = vec![SimFace {
        cell_a: 0,
        cell_b: 1,
        is_boundary: false,
        orient_neg: false,
        bc_index: 0,
    }];
    let init = [50_u64, 0];
    let mut sim = FourPassSim::new(&init, faces, 0);

    let dt = 1.0_f32 / 65_536.0_f32;
    sim.step(
        dt,
        &[30.0_f32],
        &[-200.0_f32, -100.0_f32],
        true,
        false,
        true,
    );

    assert_eq!(pair_to_u64(sim.diag_clamp_count), 0);
    assert_eq!(pair_to_u64(sim.diag_clamp_created), 0);
    assert_eq!(pair_to_i64(sim.cell_source_total[0]), -50);
    assert_eq!(pair_to_i64(sim.cell_source_total[1]), 0);
    assert_eq!(pair_to_u64(sim.cell_budget[0].avail), 0);
    assert_eq!(pair_to_i64(sim.face_dv[0]), 0);
    assert_eq!(pair_to_u64(sim.cell_vol[0]), 0);
    assert_eq!(pair_to_u64(sim.cell_vol[1]), 0);

    let init_total: i128 = init.iter().map(|&v| i128::from(v)).sum();
    assert_eq!(
        sim.total_volume_i128(),
        init_total + sim.total_source_i128() + sim.total_bc_net_i128()
    );
}

#[test]
fn sub_quantum_trickle_accumulation_and_flow_reversal_with_signed_carry() {
    // Case A: PR #23 face trickle — 1e-4 cfs over 3,600 steps of 1.0 s.
    // Exact: 1e-4 * 65536 * 3600 = 23,592.96 quanta (old kernel moved only 21,600).
    let faces = vec![SimFace {
        cell_a: 0,
        cell_b: 1,
        is_boundary: false,
        orient_neg: false,
        bc_index: 0,
    }];
    let init_a = [1_000_000_u64, 0];
    let mut sim_a = FourPassSim::new(&init_a, faces.clone(), 0);
    for _ in 0..3_600 {
        sim_a.step(1.0_f32, &[1.0e-4_f32], &[0.0, 0.0], true, false, true);
    }
    let moved_a = pair_to_u64(sim_a.cell_vol[1]);
    let exact_a = 1.0e-4_f64 * 65_536.0 * 3_600.0;
    assert!(
        ((moved_a as f64 + f64::from(sim_a.face_carry[0])) - exact_a).abs() < 1.0,
        "face trickle drifted: moved={moved_a}, carry={}, exact={exact_a}",
        sim_a.face_carry[0]
    );
    assert_eq!(moved_a, 23_592);
    assert_eq!(sim_a.total_volume_i128(), 1_000_000);
    assert_eq!(pair_to_u64(sim_a.diag_clamp_count), 0);

    // Case B: PR #23 cell source trickle — 1e-4 cfs over 36,000 steps of 0.1 s.
    // Exact: 1e-4 * 65536 * 0.1 * 36000 = 23,592.96 quanta (old kernel added 0).
    let mut sim_b = FourPassSim::new(&[0_u64, 0], faces.clone(), 0);
    for _ in 0..36_000 {
        sim_b.step(0.1_f32, &[0.0], &[1.0e-4_f32, 0.0], true, false, true);
    }
    let added_b = pair_to_u64(sim_b.cell_vol[0]);
    let exact_b = 1.0e-4_f64 * 65_536.0 * 0.1 * 36_000.0;
    assert!(
        ((added_b as f64 + f64::from(sim_b.cell_source_carry[0])) - exact_b).abs() < 1.0,
        "source trickle drifted: added={added_b}, carry={}, exact={exact_b}",
        sim_b.cell_source_carry[0]
    );
    assert!(
        (added_b as i64 - 23_592).abs() <= 1,
        "expected ~23592 quanta added, got {added_b}"
    );
    assert_eq!(sim_b.total_volume_i128(), sim_b.total_source_i128());

    // Case C: Flow reversal with signed carry — 1,000 positive sub-quantum steps followed by
    // 1,000 equal negative sub-quantum steps returns to exact initial volumes with 0 drift.
    let mut sim_c = FourPassSim::new(&[50_000_u64, 50_000], faces, 0);
    let q_sub = 1.0_f32 / (65_536.0_f32 * 4.0); // exact 0.25 quanta per 1 s step
    for _ in 0..1_003 {
        sim_c.step(1.0_f32, &[q_sub], &[0.0, 0.0], true, false, true);
    }
    // 1003 * 0.25 = 250.75 -> 250 transferred, +0.75 carry.
    assert_eq!(pair_to_u64(sim_c.cell_vol[1]), 50_250);
    assert!((sim_c.face_carry[0] - 0.75_f32).abs() < 1e-6);

    // Reverse for 1,003 equal negative steps -> exact cancellation to 50,000 / 50,000 and 0 carry.
    for _ in 0..1_003 {
        sim_c.step(1.0_f32, &[-q_sub], &[0.0, 0.0], true, false, true);
    }
    assert_eq!(pair_to_u64(sim_c.cell_vol[0]), 50_000);
    assert_eq!(pair_to_u64(sim_c.cell_vol[1]), 50_000);
    assert_eq!(sim_c.face_carry[0], 0.0);
    assert_eq!(pair_to_u64(sim_c.diag_clamp_count), 0);

    // Push past zero into negative carry to confirm negative signed carry behavior.
    sim_c.step(1.0_f32, &[-q_sub], &[0.0, 0.0], true, false, true);
    assert_eq!(pair_to_i64(sim_c.face_dv[0]), 0);
    assert!((sim_c.face_carry[0] - (-0.25_f32)).abs() < 1e-6);
    for _ in 0..3 {
        sim_c.step(1.0_f32, &[-q_sub], &[0.0, 0.0], true, false, true);
    }
    assert_eq!(pair_to_i64(sim_c.face_dv[0]), -1);
    assert_eq!(sim_c.face_carry[0], 0.0);
    assert_eq!(pair_to_u64(sim_c.cell_vol[0]), 50_001);
    assert_eq!(pair_to_u64(sim_c.cell_vol[1]), 49_999);
}

#[test]
fn limiter_off_negative_volume_counts_clamp_firings_and_created_quanta() {
    // Two over-drawn cells with limiter disabled:
    // - Cell 0 holds 10 quanta, loses 17 quanta -> deficit_0 = 7 quanta
    // - Cell 1 holds 5 quanta, loses 2^33 + 5 quanta -> deficit_1 = 2^33 quanta (exercises
    //   64-bit carry into high word of diag_clamp_created)
    // - Cell 2 is the receiver (gains all outgoing quanta)
    let faces = vec![
        SimFace {
            cell_a: 0,
            cell_b: 2,
            is_boundary: false,
            orient_neg: false,
            bc_index: 0,
        },
        SimFace {
            cell_a: 1,
            cell_b: 2,
            is_boundary: false,
            orient_neg: false,
            bc_index: 0,
        },
    ];
    let init = [10_u64, 5, 0];
    let mut sim = FourPassSim::new(&init, faces, 0);

    // Step 1: small over-drain on cell 0 (deficit = 7 quanta) with dt = 1/65536.
    let dt_small = 1.0_f32 / 65_536.0_f32;
    sim.step(
        dt_small,
        &[17.0_f32, 0.0_f32],
        &[0.0; 3],
        false,
        false,
        false,
    );
    assert_eq!(pair_to_u64(sim.cell_vol[0]), 0);
    assert_eq!(pair_to_u64(sim.diag_clamp_count), 1);
    assert_eq!(pair_to_u64(sim.diag_clamp_created), 7);

    // Step 2: huge over-drain on cell 1 (2^33 quanta with dt = 1.0 -> rate = 2^17 cfs,
    // holding 5 quanta -> deficit = 2^33 - 5 quanta).
    let q_huge = (1_u32 << 17) as f32;
    sim.step(1.0_f32, &[0.0_f32, q_huge], &[0.0; 3], false, false, false);

    let deficit_0 = 7_u64;
    let deficit_1 = (1_u64 << 33) - 5;
    let expected_created = u128::from(deficit_0) + u128::from(deficit_1);

    assert_eq!(pair_to_u64(sim.cell_vol[0]), 0);
    assert_eq!(pair_to_u64(sim.cell_vol[1]), 0);
    assert_eq!(pair_to_u64(sim.diag_clamp_count), 2);
    assert_eq!(
        u128::from(pair_to_u64(sim.diag_clamp_created)),
        expected_created
    );

    // Exact accounting: water created by clamps equals final volume minus initial + net inflow.
    let init_total: i128 = init.iter().map(|&v| i128::from(v)).sum();
    let created_observed =
        sim.total_volume_i128() - (init_total + sim.total_source_i128() + sim.total_bc_net_i128());
    assert_eq!(created_observed, expected_created as i128);
}
