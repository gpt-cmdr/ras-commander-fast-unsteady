//! Bracketed critical-depth search for sections with changes in effective geometry.

use super::section_hydraulics::{Hyd, XsSteady};
use super::step::{SteadyCtx, elevation_step_for_flow};

pub(super) fn incremental(ctx: &SteadyCtx, xs: &XsSteady, q: f32, breaks: &[f32]) -> Option<Hyd> {
    // The incremental search starts at the lowest effective ground plus the wet increment.
    let bottom = xs.lowest_effective_stage();
    let bank = xs
        .ground_at_station(xs.bank_left)
        .0
        .max(xs.right_elevation(xs.bank_right));
    let bank_range = (bank - bottom) * 1.5;
    let mut top = bottom + elevation_step_for_flow(q, xs.zmax - bottom);
    if let Some(&highest) = breaks.last() {
        top = top.max(highest + 0.1);
    }
    let mut best: Option<Hyd> = None;
    let mut lower = bottom;
    for upper in breaks.iter().copied().filter(|&z| z > bottom).chain([top]) {
        let transition = bank_range + bottom;
        let is_low_band = 0.0 < bank_range && bank_range < top - bottom;
        let split =
            is_low_band && lower < bank_range * 0.8 + bottom && bank_range * 1.2 + bottom < upper;
        let first_end = if split { transition } else { upper };
        let count = if !is_low_band {
            ((80.0 * (upper - lower) / (top - bottom)) as usize).clamp(15, 80)
        } else if split || upper <= bank_range * 1.2 + bottom {
            (((first_end - lower) * 35.0 / (transition - bottom)) as usize).clamp(20, 35)
        } else {
            (((upper - lower) * 5.0 / (top - transition)) as usize).clamp(15, 30)
        };
        let mut previous: Option<Hyd> = None;
        let mut middle: Option<Hyd> = None;
        let first = (1..=count).map(|i| (i as f32 / count as f32) * (first_end - lower) + lower);
        let tail_count = (((upper - transition) * 5.0 / (top - transition)) as usize).clamp(15, 30);
        let tail = (1..=if split { tail_count } else { 0 })
            .map(|i| (i as f32 / tail_count as f32) * (upper - transition) + transition);
        for stage in first.chain(tail) {
            let next = ctx.hyd(xs, stage, q);
            if let Some(center) = middle {
                let left = previous.unwrap_or_else(|| ctx.hyd(xs, lower + 0.01, q));
                if center.eg < left.eg && center.eg <= next.eg {
                    let h = refine(ctx, xs, q, left.ws, center.ws, next.ws);
                    if h.eg.is_finite() && best.is_none_or(|b| h.eg < b.eg) {
                        best = Some(h);
                    }
                }
            }
            previous = middle;
            middle = Some(next);
            // Specific energy is stage plus a nonnegative velocity head. Once the
            // lower end of every later bracket exceeds the best energy, it cannot win.
            if let (Some(h), Some(lower)) = (best, previous)
                && h.eg < lower.ws
            {
                return Some(h);
            }
        }
        lower = upper;
    }
    best.or_else(|| {
        // An ineffective-flow transition can place the minimum just above the break.
        // The interior search brackets each side independently and skips this right limit.
        breaks
            .iter()
            .filter_map(|&stage| {
                let right = ctx.hyd(xs, stage.next_up(), q);
                let left = ctx.hyd(xs, stage, q);
                let next = ctx.hyd(xs, stage + 0.01, q);
                (right.eg.is_finite() && right.eg <= left.eg && right.eg <= next.eg)
                    .then_some(right)
            })
            .min_by(|a, b| a.eg.total_cmp(&b.eg))
    })
}

fn slope(ctx: &SteadyCtx, xs: &XsSteady, q: f32, stage: f32, probe: f32) -> (Hyd, f32) {
    let other = ctx.hyd(xs, probe, q);
    let base = ctx.hyd(xs, stage, q);
    let delta = other.eg - base.eg;
    let slope = if delta == 0.0 {
        0.0
    } else {
        let magnitude = ((probe - stage) / delta).abs();
        if (probe > stage && delta < 0.0) || (probe < stage && delta > 0.0) {
            -magnitude
        } else {
            magnitude
        }
    };
    (base, slope)
}

fn refine(ctx: &SteadyCtx, xs: &XsSteady, q: f32, mut lo: f32, mid: f32, mut hi: f32) -> Hyd {
    if hi - lo < ctx.tol * 2.0 {
        return ctx.hyd(xs, (lo + hi) * 0.5, q);
    }
    let (_, lo_slope) = slope(ctx, xs, q, lo, lo + 0.01);
    let (mut best, mid_slope) = slope(ctx, xs, q, mid, mid + 0.01);
    let (_, hi_slope) = slope(ctx, xs, q, hi, hi + 0.01);
    if mid_slope == 0.0 {
        return subdivide(ctx, xs, q, lo, hi);
    }
    let (mut old_stage, mut old_slope) = (mid, mid_slope);
    let (other_stage, other_slope) = if mid_slope < 0.0 {
        lo = mid;
        (hi, hi_slope)
    } else {
        hi = mid;
        (lo, lo_slope)
    };
    let mut stage = if mid_slope == other_slope {
        (hi + lo) * 0.5
    } else {
        mid - ((mid - other_stage) / (mid_slope - other_slope)) * mid_slope
    };
    for _ in 0..10 {
        stage = inside(stage, lo, hi);
        if (stage - old_stage).abs() < ctx.tol * 0.95 {
            let sign = if old_stage < stage { 1.0 } else { -1.0 };
            stage = inside(sign * ctx.tol + old_stage, lo, hi);
        }
        let sign = if old_stage < stage { 1.0 } else { -1.0 };
        let mut probe = sign * 0.01 + stage;
        if probe < xs.zmin01 + 0.01 {
            probe = stage + 0.01;
        }
        let (hyd, grad) = slope(ctx, xs, q, stage, probe);
        if grad == 0.0 {
            return subdivide(ctx, xs, q, lo, hi);
        }
        if grad < 0.0 {
            lo = stage;
        } else {
            hi = stage;
        }
        if hyd.eg < best.eg {
            best = hyd;
        }
        if hi - lo <= ctx.tol {
            break;
        }
        let previous = stage;
        stage = if grad == old_slope {
            (hi + lo) * 0.5
        } else {
            stage - ((stage - old_stage) / (grad - old_slope)) * grad
        };
        old_stage = previous;
        old_slope = grad;
    }
    best
}

fn inside(mut z: f32, lo: f32, hi: f32) -> f32 {
    if hi <= z {
        z = (hi - lo) * 0.25 + lo;
    }
    if z <= lo {
        z = (hi - lo) * 0.75 + lo;
    }
    z
}

fn subdivide(ctx: &SteadyCtx, xs: &XsSteady, q: f32, mut lo: f32, mut hi: f32) -> Hyd {
    let mut left = ctx.hyd(xs, lo, q);
    let mut right = ctx.hyd(xs, hi, q);
    let mut center = left;
    for _ in 0..15 {
        center = ctx.hyd(xs, (lo + hi) * 0.5, q);
        if hi - lo <= ctx.tol * 2.0 || (left.eg == center.eg && center.eg == right.eg) {
            break;
        }
        let a = ctx.hyd(xs, (lo + center.ws) * 0.5, q);
        let b = ctx.hyd(xs, (center.ws + hi) * 0.5, q);
        if left.eg < a.eg {
            hi = a.ws;
            right = a;
        } else if a.eg < center.eg {
            hi = center.ws;
            right = center;
        } else if center.eg < b.eg {
            (lo, hi) = (a.ws, b.ws);
            (left, right) = (a, b);
        } else if right.eg < b.eg {
            lo = b.ws;
            left = b;
        } else if b.eg < right.eg {
            lo = center.ws;
            left = center;
        }
    }
    center
}
