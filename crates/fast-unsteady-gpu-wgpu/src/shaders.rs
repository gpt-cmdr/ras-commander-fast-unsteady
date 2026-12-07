//! Pure-WGSL compute shaders for the `AoSoA-32` `Fixed64` explicit subgrid Local-Inertial engine.
//!
//! Zero `SHADER_F64` requirement: runs identically on Vulkan, DX12, Apple Metal, AMD, Intel, and
//! NVIDIA adapters with exact (`0.00e+00`) pairwise mass conservation via 64-bit fixed-point
//! (`vec2<u32>`, `2^-16 ft^3` quantum) volume accumulation and local-datum `f32` stage elevations.

/// Pass 1: Atomic-free interior + external-boundary Local-Inertial face discharge & velocity kernel.
pub const WGSL_FACE_FLUX: &str = r#"
struct Params {
    n_cells: u32,
    n_faces: u32,
    dt: f32,
    g: f32,
    theta_stab: f32,
    r_min: f32,
    flags: u32,
    n_bc_faces: u32,
}

struct FaceMeta {
    cell_a: u32,
    cell_b: u32,
    inv_dx: f32,
    length: f32,
    z_min_rel: f32,
    table_base: u32,
    table_len_flags: u32,
    bc_index: u32,
}

struct BcTermGpu {
    kind: u32,
    value: f32,
}

struct FaceSection {
    area: f32,
    rad: f32,
    n_eng: f32,
    hint: u32,
}

const GHOST_CELL: u32 = 0xFFFFFFFFu;
const PARAM_FLAG_USE_VEL: u32 = 1u;
const FACE_FLAG_AXIS_Y: u32 = 1u << 16u;
const FACE_FLAG_IS_BOUNDARY: u32 = 1u << 17u;
const FACE_FLAG_ORIENT_NEG: u32 = 1u << 18u;

const BC_CLOSED: u32 = 0u;
const BC_FLUX: u32 = 1u;
const BC_STAGE: u32 = 2u;
const BC_NORMAL_DEPTH: u32 = 3u;

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> face_meta: array<FaceMeta>;
@group(0) @binding(2) var<storage, read> cell_z: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> face_htab: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> bc_terms: array<BcTermGpu>;
@group(0) @binding(5) var<storage, read_write> face_qu: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> face_hint: array<u32>;
@group(0) @binding(7) var<storage, read> cell_vel: array<vec2<f32>>;

var<workgroup> sh_hints: array<u32, 256>;

fn wet_interior_face(za: f32, zb: f32, z_min_a: f32, z_min_b: f32, z_min_f: f32) -> bool {
    let a_wet = (za > z_min_a) && (za > z_min_f);
    let b_wet = (zb > z_min_b) && (zb > z_min_f);
    if (!a_wet && !b_wet) {
        return false;
    }
    if (a_wet && !b_wet && za <= zb) {
        return false;
    }
    if (!a_wet && b_wet && zb <= za) {
        return false;
    }
    return true;
}

fn interior_face_stage(za: f32, zb: f32, z_min_a: f32, z_min_b: f32, z_min_f: f32) -> f32 {
    if (za == zb) {
        return za;
    }
    let a_is_high = za >= zb;
    let upper = select(zb, za, a_is_high);
    let lower = select(za, zb, a_is_high);
    let inv_high = select(z_min_b, z_min_a, a_is_high);
    let inv_low = select(z_min_a, z_min_b, a_is_high);
    let bed_diff = inv_high - inv_low;
    let depth = upper - inv_high;
    let transition = bed_diff + bed_diff;
    if (bed_diff <= 0.0 || upper <= z_min_f || depth >= transition) {
        return upper;
    }
    let base = max(z_min_f, lower);
    let base_depth = base - inv_high;
    let limited = base + (depth * depth - base_depth * base_depth) / transition;
    let interp = select(
        limited,
        ((transition - depth) * limited + (depth - bed_diff) * upper) / bed_diff,
        depth > bed_diff,
    );
    return min(upper, interp);
}

fn eval_face_htab(base: u32, n_knots: u32, length: f32, dz_f: f32, h_in: u32) -> FaceSection {
    let max_seg = n_knots - 2u;
    var h: u32 = min(h_in, max_seg);

    let top = face_htab[base + ((n_knots - 1u) << 5u)];
    if (dz_f >= top.x) {
        let depth_above = dz_f - top.x;
        let area_f = top.y + depth_above * length;
        let rad_f = select(
            depth_above,
            top.z * (area_f / max(top.y, 1e-12)),
            top.z > 0.0 && top.y > 0.0,
        );
        return FaceSection(area_f, rad_f, top.w, max_seg);
    }

    var k0 = face_htab[base + (h << 5u)];
    var k1 = face_htab[base + ((h + 1u) << 5u)];
    if (!(dz_f >= k0.x && dz_f < k1.x)) {
        if (dz_f >= k1.x && h < max_seg && dz_f < face_htab[base + ((h + 2u) << 5u)].x) {
            h = h + 1u;
            k0 = k1;
            k1 = face_htab[base + ((h + 1u) << 5u)];
        } else if (dz_f < k0.x && h > 0u && dz_f >= face_htab[base + ((h - 1u) << 5u)].x) {
            h = h - 1u;
            k1 = k0;
            k0 = face_htab[base + (h << 5u)];
        } else {
            var lo: u32 = 0u;
            var hi: u32 = max_seg;
            while (lo < hi) {
                let mid = (lo + hi + 1u) >> 1u;
                if (face_htab[base + (mid << 5u)].x <= dz_f) {
                    lo = mid;
                } else {
                    hi = mid - 1u;
                }
            }
            h = lo;
            k0 = face_htab[base + (h << 5u)];
            k1 = face_htab[base + ((h + 1u) << 5u)];
        }
    }

    let t = clamp((dz_f - k0.x) / max(k1.x - k0.x, 1e-12), 0.0, 1.0);
    let area_f = mix(k0.y, k1.y, t);
    let rad_f = mix(k0.z, k1.z, t);
    let n_eng = mix(k0.w, k1.w, t);
    return FaceSection(area_f, rad_f, n_eng, h);
}

fn unified_manning_gamma(rad_f: f32, n_eng: f32, u_star_abs: f32, g_dt: f32) -> f32 {
    let r43 = rad_f * pow(rad_f, 0.33333334);
    let drag = g_dt * (n_eng * n_eng) * u_star_abs;
    let denom = r43 + sqrt(r43 * (r43 + 4.0 * drag));
    return select(0.0, (2.0 * r43) / denom, denom > 0.0);
}

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let f = gid.x;
    let lid = lid_v.x;
    var h_out: u32 = 0u;

    if (f < params.n_faces) {
        let m = face_meta[f];
        let word = face_hint[f >> 2u];
        let shift = (f & 3u) * 8u;
        let h_in: u32 = (word >> shift) & 0xFFu;
        h_out = h_in;

        let n_knots = m.table_len_flags & 0xFFFFu;
        let g_dt = params.g * params.dt;

        if ((m.table_len_flags & FACE_FLAG_IS_BOUNDARY) != 0u) {
            let bc = bc_terms[m.bc_index];
            let orient_neg = (m.table_len_flags & FACE_FLAG_ORIENT_NEG) != 0u;
            let phys_cell = select(m.cell_a, m.cell_b, orient_neg);
            let orient = select(1.0, -1.0, orient_neg);

            if (phys_cell == GHOST_CELL || bc.kind == BC_CLOSED) {
                face_qu[f] = vec2<f32>(0.0, 0.0);
            } else {
                let cz = cell_z[phys_cell];
                let z_c = cz.x;
                let z_min_c = cz.y;
                if (bc.kind == BC_FLUX) {
                    let q_bc = bc.value;
                    let dz_c = z_c - m.z_min_rel;
                    if (dz_c > 1e-6) {
                        let sec = eval_face_htab(m.table_base, n_knots, m.length, dz_c, h_in);
                        h_out = sec.hint;
                        let u_bc = select(0.0, q_bc / sec.area, sec.area > 1e-8);
                        face_qu[f] = vec2<f32>(q_bc, u_bc);
                    } else {
                        face_qu[f] = vec2<f32>(q_bc, 0.0);
                    }
                } else if (bc.kind == BC_NORMAL_DEPTH) {
                    let slope = bc.value;
                    if (slope > 1e-10 && z_c > z_min_c && z_c > m.z_min_rel) {
                        let sec = eval_face_htab(m.table_base, n_knots, m.length, z_c - m.z_min_rel, h_in);
                        h_out = sec.hint;
                        if (sec.area > 1e-8 && sec.rad > params.r_min && sec.n_eng > 0.0) {
                            let r13 = pow(sec.rad, 0.33333334);
                            let r23 = r13 * r13;
                            let conv = (r23 / sec.n_eng) * sec.area;
                            let q_signed = orient * conv * sqrt(slope);
                            face_qu[f] = vec2<f32>(q_signed, q_signed / sec.area);
                        } else {
                            face_qu[f] = vec2<f32>(0.0, 0.0);
                        }
                    } else {
                        face_qu[f] = vec2<f32>(0.0, 0.0);
                    }
                } else if (bc.kind == BC_STAGE) {
                    let z_g = bc.value;
                    let face_stage = max(z_c, z_g);
                    if (face_stage <= m.z_min_rel || (z_c <= z_min_c && (z_g <= m.z_min_rel || z_g <= z_c))) {
                        face_qu[f] = vec2<f32>(0.0, 0.0);
                    } else {
                        let sec = eval_face_htab(m.table_base, n_knots, m.length, face_stage - m.z_min_rel, h_in);
                        h_out = sec.hint;
                        if (sec.area > 1e-8 && sec.rad > params.r_min && sec.n_eng > 0.0) {
                            let z_c_eff = max(z_c, m.z_min_rel);
                            let z_g_eff = max(z_g, m.z_min_rel);
                            let dz_dir = orient * (z_c_eff - z_g_eff);
                            let u_old = face_qu[f].y;
                            let u_star = u_old + g_dt * m.inv_dx * dz_dir;
                            let u_new = select(
                                0.0,
                                unified_manning_gamma(sec.rad, sec.n_eng, abs(u_star), g_dt) * u_star,
                                u_star != 0.0,
                            );
                            face_qu[f] = vec2<f32>(sec.area * u_new, u_new);
                        } else {
                            face_qu[f] = vec2<f32>(0.0, 0.0);
                        }
                    }
                } else {
                    face_qu[f] = vec2<f32>(0.0, 0.0);
                }
            }
        } else {
            let ca = cell_z[m.cell_a];
            let cb = cell_z[m.cell_b];
            let za = ca.x;
            let z_min_a = ca.y;
            let zb = cb.x;
            let z_min_b = cb.y;

            if ((za <= m.z_min_rel && zb <= m.z_min_rel) || !wet_interior_face(za, zb, z_min_a, z_min_b, m.z_min_rel)) {
                face_qu[f] = vec2<f32>(0.0, 0.0);
            } else {
                let face_stage = interior_face_stage(za, zb, z_min_a, z_min_b, m.z_min_rel);
                let dz_f = face_stage - m.z_min_rel;
                if (dz_f <= 1e-6) {
                    face_qu[f] = vec2<f32>(0.0, 0.0);
                } else {
                    let sec = eval_face_htab(m.table_base, n_knots, m.length, dz_f, h_in);
                    h_out = sec.hint;
                    if (sec.rad <= params.r_min || sec.area <= 1e-8 || sec.n_eng <= 0.0) {
                        face_qu[f] = vec2<f32>(0.0, 0.0);
                    } else {
                        let u_old = face_qu[f].y;
                        var u_tilde = u_old;
                        if ((params.flags & PARAM_FLAG_USE_VEL) != 0u) {
                            let va = cell_vel[m.cell_a];
                            let vb = cell_vel[m.cell_b];
                            let is_y = (m.table_len_flags & FACE_FLAG_AXIS_Y) != 0u;
                            let u_bar = select(0.5 * (va.x + vb.x), 0.5 * (va.y + vb.y), is_y);
                            u_tilde = params.theta_stab * u_old + (1.0 - params.theta_stab) * u_bar;
                        }
                        let za_eff = max(za, m.z_min_rel);
                        let zb_eff = max(zb, m.z_min_rel);
                        let u_star = u_tilde + g_dt * m.inv_dx * (za_eff - zb_eff);
                        let u_new = select(
                            0.0,
                            unified_manning_gamma(sec.rad, sec.n_eng, abs(u_star), g_dt) * u_star,
                            u_star != 0.0,
                        );
                        face_qu[f] = vec2<f32>(sec.area * u_new, u_new);
                    }
                }
            }
        }
    }

    sh_hints[lid] = min(h_out, 255u);
    workgroupBarrier();
    if ((lid & 3u) == 0u) {
        let word_idx = f >> 2u;
        let max_words = (params.n_faces + 3u) >> 2u;
        if (word_idx < max_words) {
            face_hint[word_idx] = sh_hints[lid]
                | (sh_hints[lid + 1u] << 8u)
                | (sh_hints[lid + 2u] << 16u)
                | (sh_hints[lid + 3u] << 24u);
        }
    }
}
"#;

/// Pass 2a: Per-cell conservative positivity-preserving outflow limiter factor `alpha_i in [0, 1]`.
pub const WGSL_CELL_LIMIT: &str = r#"
struct Params {
    n_cells: u32,
    n_faces: u32,
    dt: f32,
    g: f32,
    theta_stab: f32,
    r_min: f32,
    flags: u32,
    n_bc_faces: u32,
}

struct CellMeta {
    z_min_rel: f32,
    a_surf: f32,
    face_offset: u32,
    face_count: u32,
    table_base: u32,
    table_len: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> cell_meta: array<CellMeta>;
@group(0) @binding(2) var<storage, read> cell_faces: array<u32>;
@group(0) @binding(3) var<storage, read> face_qu: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> cell_vol_u64: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read> cell_source: array<f32>;
@group(0) @binding(6) var<storage, read_write> cell_alpha: array<f32>;

fn u64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    let carry = select(0u, 1u, lo < a.x);
    let hi = a.y + b.y + carry;
    return vec2<u32>(lo, hi);
}

fn u64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let borrow = select(0u, 1u, a.x < b.x);
    let lo = a.x - b.x;
    let hi = a.y - b.y - borrow;
    return vec2<u32>(lo, hi);
}

fn u64_gt(a: vec2<u32>, b: vec2<u32>) -> bool {
    return (a.y > b.y) || ((a.y == b.y) && (a.x > b.x));
}

fn f32_mag_to_u64(mag_in: f32) -> vec2<u32> {
    let mag = clamp(mag_in, 0.0, 1.8e19);
    let hi_f = floor(mag * 2.3283064365386963e-10);
    let hi = u32(hi_f);
    let rem = mag - hi_f * 4294967296.0;
    let lo = u32(max(rem, 0.0));
    return vec2<u32>(lo, hi);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.n_cells) {
        return;
    }

    let m = cell_meta[i];
    let scale = params.dt * 65536.0;
    var avail = cell_vol_u64[i];

    let src = cell_source[i];
    if (src != 0.0) {
        let src_u64 = f32_mag_to_u64(floor(abs(src) * scale));
        if (src > 0.0) {
            avail = u64_add(avail, src_u64);
        } else if (u64_gt(avail, src_u64)) {
            avail = u64_sub(avail, src_u64);
        } else {
            avail = vec2<u32>(0u, 0u);
        }
    }

    var out_u64 = vec2<u32>(0u, 0u);
    let f_end = m.face_offset + m.face_count;
    for (var k: u32 = m.face_offset; k < f_end; k = k + 1u) {
        let packed = cell_faces[k];
        let f_idx = packed >> 2u;
        let sign_bit = packed & 1u;
        let q_f = face_qu[f_idx].x;
        // sign_bit == 0 -> cell_a (outflow when q_f > 0); sign_bit == 1 -> cell_b (outflow when q_f < 0).
        let is_outflow = select(q_f > 0.0, q_f < 0.0, sign_bit != 0u);
        if (is_outflow) {
            let q_u64 = f32_mag_to_u64(floor(abs(q_f) * scale));
            out_u64 = u64_add(out_u64, q_u64);
        }
    }

    if (!u64_gt(out_u64, avail)) {
        cell_alpha[i] = 1.0;
    } else if (avail.x == 0u && avail.y == 0u) {
        cell_alpha[i] = 0.0;
    } else {
        let avail_f = f32(avail.y) * 4294967296.0 + f32(avail.x);
        let out_f = f32(out_u64.y) * 4294967296.0 + f32(out_u64.x);
        cell_alpha[i] = clamp((avail_f / out_f) * 0.999999, 0.0, 1.0);
    }
}
"#;

/// Pass 2b: Apply donor-cell outflow limiter to `face_qu` and tally exact `Fixed64` boundary flux.
pub const WGSL_FACE_LIMIT: &str = r#"
struct Params {
    n_cells: u32,
    n_faces: u32,
    dt: f32,
    g: f32,
    theta_stab: f32,
    r_min: f32,
    flags: u32,
    n_bc_faces: u32,
}

struct FaceMeta {
    cell_a: u32,
    cell_b: u32,
    inv_dx: f32,
    length: f32,
    z_min_rel: f32,
    table_base: u32,
    table_len_flags: u32,
    bc_index: u32,
}

const GHOST_CELL: u32 = 0xFFFFFFFFu;
const PARAM_FLAG_ENABLE_LIMITER: u32 = 1u << 1u;
const PARAM_FLAG_RECORD_BC_ACCUM: u32 = 1u << 2u;
const FACE_FLAG_IS_BOUNDARY: u32 = 1u << 17u;
const FACE_FLAG_ORIENT_NEG: u32 = 1u << 18u;

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> face_meta: array<FaceMeta>;
@group(0) @binding(2) var<storage, read> cell_alpha: array<f32>;
@group(0) @binding(3) var<storage, read_write> face_qu: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> bc_accum: array<vec4<u32>>;

fn u64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    let carry = select(0u, 1u, lo < a.x);
    let hi = a.y + b.y + carry;
    return vec2<u32>(lo, hi);
}

fn f32_mag_to_u64(mag_in: f32) -> vec2<u32> {
    let mag = clamp(mag_in, 0.0, 1.8e19);
    let hi_f = floor(mag * 2.3283064365386963e-10);
    let hi = u32(hi_f);
    let rem = mag - hi_f * 4294967296.0;
    let lo = u32(max(rem, 0.0));
    return vec2<u32>(lo, hi);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let f = gid.x;
    if (f >= params.n_faces) {
        return;
    }

    let m = face_meta[f];
    var qu = face_qu[f];

    if ((params.flags & PARAM_FLAG_ENABLE_LIMITER) != 0u) {
        if (qu.x > 0.0 && m.cell_a != GHOST_CELL) {
            let alpha = cell_alpha[m.cell_a];
            if (alpha < 1.0) {
                qu = qu * alpha;
                face_qu[f] = qu;
            }
        } else if (qu.x < 0.0 && m.cell_b != GHOST_CELL) {
            let alpha = cell_alpha[m.cell_b];
            if (alpha < 1.0) {
                qu = qu * alpha;
                face_qu[f] = qu;
            }
        }
    }

    if ((params.flags & PARAM_FLAG_RECORD_BC_ACCUM) != 0u && (m.table_len_flags & FACE_FLAG_IS_BOUNDARY) != 0u) {
        let scale = params.dt * 65536.0;
        let q_u64 = f32_mag_to_u64(floor(abs(qu.x) * scale));
        let orient_neg = (m.table_len_flags & FACE_FLAG_ORIENT_NEG) != 0u;
        let is_outward = select(qu.x >= 0.0, qu.x <= 0.0, orient_neg);
        var acc = bc_accum[m.bc_index];
        if (is_outward) {
            let out_new = u64_add(vec2<u32>(acc.z, acc.w), q_u64);
            acc.z = out_new.x;
            acc.w = out_new.y;
        } else {
            let in_new = u64_add(vec2<u32>(acc.x, acc.y), q_u64);
            acc.x = in_new.x;
            acc.y = in_new.y;
        }
        bc_accum[m.bc_index] = acc;
    }
}
"#;

/// Pass 3: Atomic-free `Fixed64` volume gather + exact piecewise-linear `AoSoA-32` `V^{-1}(V)` stage inversion.
pub const WGSL_CELL_UPDATE: &str = r#"
struct Params {
    n_cells: u32,
    n_faces: u32,
    dt: f32,
    g: f32,
    theta_stab: f32,
    r_min: f32,
    flags: u32,
    n_bc_faces: u32,
}

struct CellMeta {
    z_min_rel: f32,
    a_surf: f32,
    face_offset: u32,
    face_count: u32,
    table_base: u32,
    table_len: u32,
    _pad0: u32,
    _pad1: u32,
}

const PARAM_FLAG_USE_VEL: u32 = 1u;

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> cell_meta: array<CellMeta>;
@group(0) @binding(2) var<storage, read> cell_faces: array<u32>;
@group(0) @binding(3) var<storage, read> face_qu: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> cell_htab: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> cell_source: array<f32>;
@group(0) @binding(6) var<storage, read_write> cell_vol_u64: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> cell_z: array<vec2<f32>>;
@group(0) @binding(8) var<storage, read_write> cell_hint: array<u32>;
@group(0) @binding(9) var<storage, read_write> cell_vel: array<vec2<f32>>;

var<workgroup> sh_hints: array<u32, 256>;

fn u64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    let carry = select(0u, 1u, lo < a.x);
    let hi = a.y + b.y + carry;
    return vec2<u32>(lo, hi);
}

fn u64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let borrow = select(0u, 1u, a.x < b.x);
    let lo = a.x - b.x;
    let hi = a.y - b.y - borrow;
    return vec2<u32>(lo, hi);
}

fn f32_mag_to_u64(mag_in: f32) -> vec2<u32> {
    let mag = clamp(mag_in, 0.0, 1.8e19);
    let hi_f = floor(mag * 2.3283064365386963e-10);
    let hi = u32(hi_f);
    let rem = mag - hi_f * 4294967296.0;
    let lo = u32(max(rem, 0.0));
    return vec2<u32>(lo, hi);
}

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let i = gid.x;
    let lid = lid_v.x;
    var h_out: u32 = 0u;

    if (i < params.n_cells) {
        let m = cell_meta[i];
        var v_u64 = cell_vol_u64[i];
        var ux_sum: f32 = 0.0;
        var uy_sum: f32 = 0.0;
        var nx_cnt: f32 = 0.0;
        var ny_cnt: f32 = 0.0;
        let scale = params.dt * 65536.0;

        let src = cell_source[i];
        if (src != 0.0) {
            let src_u64 = f32_mag_to_u64(floor(abs(src) * scale));
            if (src >= 0.0) {
                v_u64 = u64_add(v_u64, src_u64);
            } else {
                v_u64 = u64_sub(v_u64, src_u64);
            }
        }

        let f_end = m.face_offset + m.face_count;
        for (var k: u32 = m.face_offset; k < f_end; k = k + 1u) {
            let packed = cell_faces[k];
            let f_idx = packed >> 2u;
            let sign_bit = packed & 1u;
            let axis_bit = (packed >> 1u) & 1u;
            let qu = face_qu[f_idx];
            let q_f = qu.x;

            let dv_mag = floor(abs(q_f) * scale);
            let q_u64 = f32_mag_to_u64(dv_mag);
            // sign_bit == 0 -> cell_a (-dt * q_f); sign_bit == 1 -> cell_b (+dt * q_f)
            let is_add = (sign_bit != 0u) == (q_f >= 0.0);
            if (is_add) {
                v_u64 = u64_add(v_u64, q_u64);
            } else {
                v_u64 = u64_sub(v_u64, q_u64);
            }

            if ((params.flags & PARAM_FLAG_USE_VEL) != 0u) {
                if (axis_bit == 0u) {
                    ux_sum = ux_sum + qu.y;
                    nx_cnt = nx_cnt + 1.0;
                } else {
                    uy_sum = uy_sum + qu.y;
                    ny_cnt = ny_cnt + 1.0;
                }
            }
        }

        // Defensive two's-complement negative clamp (never triggered when limiter is active).
        if ((v_u64.y & 0x80000000u) != 0u) {
            v_u64 = vec2<u32>(0u, 0u);
        }
        cell_vol_u64[i] = v_u64;

        let word = cell_hint[i >> 2u];
        let shift = (i & 3u) * 8u;
        var h: u32 = (word >> shift) & 0xFFu;

        if (v_u64.x == 0u && v_u64.y == 0u) {
            cell_z[i] = vec2<f32>(m.z_min_rel, m.z_min_rel);
            h_out = 0u;
            if ((params.flags & PARAM_FLAG_USE_VEL) != 0u) {
                cell_vel[i] = vec2<f32>(0.0, 0.0);
            }
        } else {
            let v_f32 = (f32(v_u64.y) * 4294967296.0 + f32(v_u64.x)) * 1.52587890625e-5;
            let n_knots = m.table_len;
            let base = m.table_base;
            let max_seg = n_knots - 2u;
            if (h > max_seg) {
                h = max_seg;
            }

            let top_kv = cell_htab[base + ((n_knots - 1u) << 5u)];
            var dz_new: f32;
            if (v_f32 >= top_kv.y) {
                h = max_seg;
                dz_new = top_kv.x + (v_f32 - top_kv.y) / max(m.a_surf, 1e-12);
            } else {
                var kv0 = cell_htab[base + (h << 5u)];
                var kv1 = cell_htab[base + ((h + 1u) << 5u)];
                if (!(v_f32 >= kv0.y && v_f32 < kv1.y)) {
                    if (v_f32 >= kv1.y && h < max_seg && v_f32 < cell_htab[base + ((h + 2u) << 5u)].y) {
                        h = h + 1u;
                        kv0 = kv1;
                        kv1 = cell_htab[base + ((h + 1u) << 5u)];
                    } else if (v_f32 < kv0.y && h > 0u && v_f32 >= cell_htab[base + ((h - 1u) << 5u)].y) {
                        h = h - 1u;
                        kv1 = kv0;
                        kv0 = cell_htab[base + (h << 5u)];
                    } else {
                        var lo: u32 = 0u;
                        var hi: u32 = max_seg;
                        while (lo < hi) {
                            let mid = (lo + hi + 1u) >> 1u;
                            if (cell_htab[base + (mid << 5u)].y <= v_f32) {
                                lo = mid;
                            } else {
                                hi = mid - 1u;
                            }
                        }
                        h = lo;
                        kv0 = cell_htab[base + (h << 5u)];
                        kv1 = cell_htab[base + ((h + 1u) << 5u)];
                    }
                }
                let dv = kv1.y - kv0.y;
                let dz_seg = kv1.x - kv0.x;
                dz_new = select(
                    kv0.x,
                    kv0.x + max(v_f32 - kv0.y, 0.0) * (dz_seg / dv),
                    dv > 1e-12,
                );
            }
            cell_z[i] = vec2<f32>(m.z_min_rel + dz_new, m.z_min_rel);
            h_out = h;
            if ((params.flags & PARAM_FLAG_USE_VEL) != 0u) {
                let ux = select(0.0, ux_sum / nx_cnt, nx_cnt > 0.0);
                let uy = select(0.0, uy_sum / ny_cnt, ny_cnt > 0.0);
                cell_vel[i] = vec2<f32>(ux, uy);
            }
        }
    }

    sh_hints[lid] = min(h_out, 255u);
    workgroupBarrier();
    if ((lid & 3u) == 0u) {
        let word_idx = i >> 2u;
        let max_words = (params.n_cells + 3u) >> 2u;
        if (word_idx < max_words) {
            cell_hint[word_idx] = sh_hints[lid]
                | (sh_hints[lid + 1u] << 8u)
                | (sh_hints[lid + 2u] << 16u)
                | (sh_hints[lid + 3u] << 24u);
        }
    }
}
"#;
