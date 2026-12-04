//! Merge blocked-obstruction crests into the section ground before hydraulic integration.

use super::section_hydraulics::interp_linear;

/// Apply one rectangular block. Vertical faces remain in the station-elevation line.
pub(super) fn apply(x: &mut Vec<f32>, y: &mut Vec<f32>, [left, right, top]: [f32; 3]) {
    let mut points = Vec::with_capacity(x.len() + 6);
    let mut append = |station: f32, elevation: f32| {
        let p = (station, elevation);
        if points.last() != Some(&p) {
            points.push(p);
        }
    };
    for (x, y) in x.windows(2).zip(y.windows(2)) {
        let (a, b) = (x[0], x[1]);
        let (za, zb) = (y[0], y[1]);
        if a == b {
            let inside = left <= a && a <= right;
            append(a, if inside { za.max(top) } else { za });
            append(b, if inside { zb.max(top) } else { zb });
            continue;
        }
        if b <= left || right <= a || top <= za.min(zb) {
            append(a, za);
            append(b, zb);
            continue;
        }
        let lo = a.max(left);
        let hi = b.min(right);
        let zlo = if lo == a {
            za
        } else {
            interp_linear(a, b, lo, za, zb)
        };
        let zhi = if hi == b {
            zb
        } else {
            interp_linear(a, b, hi, za, zb)
        };
        if top <= zlo.min(zhi) {
            append(a, za);
            append(b, zb);
            continue;
        }
        if a < lo {
            append(a, za);
            append(lo, zlo);
        }
        append(lo, zlo.max(top));
        if (zlo < top && top < zhi) || (zhi < top && top < zlo) {
            append(interp_linear(za, zb, top, a, b), top);
        }
        append(hi, zhi.max(top));
        if hi < b {
            append(hi, zhi);
            append(b, zb);
        }
    }
    (*x, *y) = points.into_iter().unzip();
}
