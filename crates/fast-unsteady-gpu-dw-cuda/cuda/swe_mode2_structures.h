// swe_mode2_structures.h: flow that a law gives and not the momentum equation. Only swe_mode2_lts.cu
// includes it.
//
// The same operations, in the same order, as crates/fast-unsteady-swe-mode2/src/structures.rs, which
// says where the laws come from: when you change an expression here, change it there too.
#pragma once
#include "swe_mode2_math.h"

namespace fu_m2_engine {

const uint32_t KIND_STAGE = 0, KIND_FLOW = 1, KIND_SLOPE = 2, KIND_LINK = 3;
const uint32_t NO_FACE = 0xffffffffu;
const int GATE_VALUES = 6, PIECE_VALUES = 4, LINK_VALUES = 7, BREACH_VALUES = 6;

M2_HD D high(D a, D b) { return a < b ? b : a; }
M2_HD D low(D a, D b) { return a < b ? a : b; }

// Linear in a short table, held at both ends.
M2_HD D short_table(const double* xs, const double* ys, int n, D x) {
    if (!(x > xs[0])) return ys[0];
    for (int i = 1; i < n; ++i)
        if (x < xs[i]) {
            const D t = (x - D(xs[i - 1])) / (D(xs[i]) - D(xs[i - 1]));
            return D(ys[i - 1]) + t * (D(ys[i]) - D(ys[i - 1]));
        }
    return ys[n - 1];
}
M2_HD D ogee_ratio(D x) {
    const double xs[8] = {0.0, 0.04, 0.16, 0.31, 0.61, 1.0, 1.35, 1.6};
    const double ys[8] = {0.785, 0.8, 0.84, 0.88, 0.94, 1.0, 1.04, 1.07};
    return short_table(xs, ys, 8, x);
}
M2_HD D ogee_submergence(D x) {
    const double xs[8] = {0.0, 0.052, 0.086, 0.23, 0.34, 0.495, 0.705, 0.85};
    const double ys[8] = {0.0, 0.4, 0.6, 0.9, 0.94, 0.97, 0.99, 1.0};
    return short_table(xs, ys, 8, x);
}
M2_HD D broad_submergence(D ratio) {
    const double xs[10] = {0.76, 0.84, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 0.995, 1.0};
    const double ys[10] = {1.0, 0.985, 0.96, 0.93, 0.88, 0.82, 0.72, 0.575, 0.35, 0.0};
    return short_table(xs, ys, 10, ratio);
}
M2_HD D decayed(D factor, double times) {
    D f = factor;
    for (D k = 1.0; k < times; k = k + D(1.0)) f = f * factor;
    return f;
}

// The two sides of a law: the higher stage, the lower one, and whether the water goes back.
struct Sides {
    D up, down;
    bool back;
};
M2_HD Sides sides(D pool, D tail) {
    if (pool >= tail) return Sides{pool, tail, false};
    return Sides{tail, pool, true};
}
M2_HD D sent(const Sides& s, D q) { return s.back ? -q : q; }

// A flow, and how fast it follows its two stages: every part of it over that part's own fall.
struct Drawn {
    D q, rate;
    M2_HD void add(D part, D pool, D tail) {
        q = q + part;
        const D fall = pool - tail;
        if (part.v != 0.0 && fall.v != 0.0) rate = rate + part / fall;
    }
};

// Flow over a level crest piece.
M2_HD D crest_flow(const double* link, D z, D length, D pool, D tail) {
    const Sides s = sides(pool, tail);
    const D head = s.up - z;
    if (!(head > 0.0) || !(s.up > s.down)) return 0.0;
    D q = D(link[0]) * length * (head * dsqrt(head));
    if (s.down > z) {
        const D factor = link[1] > 0.0 ? ogee_submergence((s.up - s.down) / head) : broad_submergence((s.down - z) / head);
        q = q * decayed(factor, link[2]);
    }
    if (link[1] > 0.0) q = q * ogee_ratio(head / D(link[1]));
    return sent(s, q);
}

M2_HD D under_gate(D g, const double* gate, D open, D head, D fall, D sub) {
    const D area = D(gate[1]) * open;
    const D orifice = D(gate[4]) * area * dsqrt((g + g) * fall);
    if (sub < 0.67) return D(gate[3]) * area * dsqrt((g + g) * head);
    if (sub >= 0.8) return orifice;
    const D free = D(gate[3]) * area * dsqrt((g + g) * (D(3.0) * fall));
    return free + (sub - D(0.67)) / (D(0.8) - D(0.67)) * (orifice - free);
}

// Flow through one gate.
M2_HD D gate_flow(D g, const double* gate, D open, D pool, D tail) {
    const Sides s = sides(pool, tail);
    const D up = s.up - D(gate[0]), down = s.down - D(gate[0]);
    if (!(open > 0.0) || !(up > 0.0)) return 0.0;
    const D fall = up - down;
    if (down > 0.0 && fall <= 0.001) return 0.0;
    const D sub = high(down, 0.0) / up;
    const D full = D(1.25) * open;
    if (up >= full) return sent(s, under_gate(g, gate, open, up, fall, sub));
    const D weir = D(gate[5]) * broad_submergence(sub) * D(gate[1]) * (up * dsqrt(up));
    if (up <= open) return sent(s, weir);
    const D under = under_gate(g, gate, open, up, fall, sub);
    return sent(s, weir + (up - open) / (full - open) * (under - weir));
}

// Flow through a breach that is still a pipe.
M2_HD D pipe_flow(D g, const double* link, const double* o, D pool, D tail) {
    const Sides s = sides(pool, tail);
    const D width = o[1], bottom = o[2], top = o[5];
    const D depth = s.up - bottom;
    const D height = top - bottom;
    if (!(depth > 0.0) || !(s.up > s.down) || !(height > 0.0)) return 0.0;
    const D drop = high(s.up - high(D(0.5) * (bottom + top), s.down), 0.0);
    const D orifice = D(link[4]) * (width * height) * dsqrt((g + g) * drop);
    const D blend = low(high((depth / height - D(1.0)) / D(0.25), 0.0), 1.0);
    if (blend >= 1.0) return sent(s, orifice);
    D weir = D(link[5]) * width * (depth * dsqrt(depth));
    if (link[1] > 0.0) weir = weir * ogee_ratio(depth / D(link[1]));
    if (s.down > bottom) {
        const D factor =
            link[1] > 0.0 ? ogee_submergence((s.up - s.down) / depth) : broad_submergence((s.down - bottom) / depth);
        weir = weir * decayed(factor, link[2]);
    }
    return sent(s, weir + blend * (orifice - weir));
}

// Flow through the part of an open breach between two points (station, tail stage).
M2_HD Drawn open_flow(const double* link, const double* o, D pool, D from_x, D from_z, D to_x, D to_z) {
    const D width = o[1], bottom = o[2], rim = high(link[6], o[2]);
    const D half = D(0.5) * width;
    const D wing_left = D(o[3]) * (rim - bottom);
    const D wing_right = D(o[4]) * (rim - bottom);
    const D xs[4] = {
        D(link[3]) - (half + wing_left),
        D(link[3]) - half,
        D(link[3]) + half,
        D(link[3]) + (half + wing_right),
    };
    const D zs[4] = {rim, bottom, bottom, rim};
    Drawn sum = {D(0.0), D(0.0)};
    for (int i = 0; i < 3; ++i) {
        const D start = xs[i], end = xs[i + 1];
        D l = high(start, from_x);
        D r = low(end, to_x);
        if (!(r > l)) continue;
        const D grade = (zs[i + 1] - zs[i]) / (end - start);
        D zl = zs[i] + (l - start) * grade;
        D zr = zs[i] + (r - start) * grade;
        const D tl = from_z + (l - from_x) * (to_z - from_z) / (to_x - from_x);
        const D tr = from_z + (r - from_x) * (to_z - from_z) / (to_x - from_x);
        const D mean = D(0.5) * (tl + tr);
        const Sides s = sides(pool, mean);
        if (!(s.up > s.down)) continue;
        if (i != 1 && (zl > s.up || zr > s.up)) {
            const D edge = start + (s.up - zs[i]) / grade;
            if (zl > s.up) {
                l = high(l, edge);
                zl = s.up;
            } else {
                r = low(r, edge);
                zr = s.up;
            }
        }
        const D length = r - l;
        if (!(length > 0.0)) continue;
        const D dl = high(s.up - zl, 0.0), dr = high(s.up - zr, 0.0);
        const D depth = s.up - D(0.5) * (zl + zr);
        if (!(depth > 0.0)) continue;
        D q = 0.0;
        if (i == 1) q = dl * dsqrt(dl) * length * D(link[5]);
        else q = D(0.4) * D(link[5]) * (dl * dl * dsqrt(dl) - dr * dr * dsqrt(dr)) / grade;
        const D ratio = (s.up - s.down) / depth;
        if (ratio < 1.0) q = q * decayed(ogee_submergence(ratio), link[2]);
        if (link[1] > 0.0) q = q * ogee_ratio(depth / D(link[1]));
        sum.add(sent(s, q), pool, mean);
    }
    return sum;
}

// The velocity a flow gives its face: over the area at the inner stage, and not above critical.
M2_HD D face_velocity(D g, D width, D area, D q) {
    const D size = q < 0.0 ? -q : q;
    if (!(size > 0.0)) return 0.0;
    const D critical = cbrt_det(g * size / width);
    D u = critical;
    if (area > 0.0 && size < area * critical) u = size / area;
    return q < 0.0 ? -u : u;
}

}  // namespace fu_m2_engine
