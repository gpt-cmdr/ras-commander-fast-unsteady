//! One steady standard step (first trial, energy balance, head loss, discharge-weighted reach
//! length, friction slope, trial error and convergence check), critical depth and normal depth.
//!
//! Our own code: each rule is stated as an assumption and checked against HEC-RAS results; see
//! the module docs of [`super`] for the evidence. Every quantity is float32 in a fixed operation
//! order. A few values carry over between calls (the previous step's friction slope seeds the
//! next first trial; the previous critical depth seeds the next critical search; the secant keeps
//! the previous error). [`SteadyState`] carries them, and the caller must thread one instance
//! through the calls in profile order.

use super::hydpar::{Hyd, XsSteady, powf};
use crate::Refusal;

const E38: f32 = 1e38;
/// Iteration limit of the critical-depth search in the unsteady startup.
const CRIT_MAX_ITER: i32 = 40;
const NBIG: f32 = -3.4e38;
const BIG: f32 = 3.4e38;

/// State carried between steady standard-step calls.
#[derive(Debug, Clone, Copy, Default)]
pub struct SteadyState {
    /// Average friction slope of the last step.
    pub prev_sf: f32,
    /// Error of the previous trial.
    err_prev: f32,
    /// Next trial.
    next: f32,
    /// Critical depth of the last critical search.
    pub crit_depth: f32,
    /// Counter of the critical checks after convergence.
    conv_checks: i32,
}

impl SteadyState {
    /// A fresh state with the previous-step friction slope seed set.
    pub fn with_prev_sf(prev_sf: f32) -> Self {
        Self {
            prev_sf,
            ..Self::default()
        }
    }
}

/// Fixed options of the steady computation.
#[derive(Debug, Clone, Copy)]
pub struct SteadyCtx {
    /// Plan gravity.
    pub g: f32,
    /// Water-surface tolerance of the standard step (0.01).
    pub tol: f32,
    /// Maximum standard-step iterations (20).
    pub max_iter: i32,
    /// Friction slope method 1..=4 (the plan's, as for the unsteady matrix).
    pub friction: u8,
}

/// How the first trial and the losses of a step are set up.
#[derive(Debug, Clone, Copy, Default)]
pub struct StepOpts {
    /// Start from this water surface instead of the native first-trial rule.
    pub known_ws: Option<f32>,
    /// Junction step: contraction/expansion loss scaled by `min(Q)/max(Q)` (native method 6).
    pub junction_ratio: Option<f32>,
}

/// Result of one standard step.
#[derive(Debug, Clone, Copy)]
pub struct StepResult {
    pub hyd: Hyd,
    /// Index of the last iteration.
    pub iterations: i32,
    pub converged: bool,
    /// Error of the accepted water surface.
    pub error: f32,
    /// Total head loss of the last energy evaluation.
    pub head_loss: f32,
    /// Critical water surface and its energy, when the step computed them.
    pub critical: Option<(f32, f32)>,
}

/// Critical-depth record of one step: stage, energy, depth.
#[derive(Debug, Clone, Copy)]
struct Crit {
    ws: f32,
    eg: f32,
    depth: f32,
}

fn unsupported(what: &str) -> Refusal {
    Refusal::unsupported(
        "steady.branch",
        format!("steady standard step reached an unimplemented branch: {what}"),
        "P1",
    )
}

/// Raises `cur` to the flow-dependent elevation step.
pub(super) fn elevation_step(q: f32, cur: f32) -> f32 {
    const T: [(f32, f32); 8] = [
        (500_000.0, 200.0),
        (100_000.0, 50.0),
        (50_000.0, 25.0),
        (10_000.0, 10.0),
        (1_000.0, 5.0),
        (100.0, 3.0),
        (10.0, 1.0),
        (1.0, 0.3),
    ];
    for (lim, thr) in T {
        if q > lim && !(thr <= cur) {
            return thr;
        }
    }
    if !(0.1 <= cur) {
        return 0.1;
    }
    cur
}

struct Trial {
    t0: f32,
    t1: f32,
    t2: f32,
    best: f32,
    best_err: f32,
    t5: f32,
    egdn: f32,
    t7: f32,
    up: f32,
    lo: f32,
    f11: bool,
    f12: bool,
    f13: bool,
    critical_ratio: f32,
}

struct Iter {
    k: i32,
    crit: Option<Crit>,
    sf: f32,
    hl: f32,
    direction: Direction,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Direction {
    Subcritical,
    Supercritical,
}

impl Direction {
    fn sign(self) -> f32 {
        match self {
            Self::Subcritical => 1.0,
            Self::Supercritical => -1.0,
        }
    }
}

impl SteadyCtx {
    #[inline]
    pub fn hyd(&self, xs: &XsSteady, ws: f32, q: f32) -> Hyd {
        xs.hydpar(ws, q, self.g)
    }

    /// Total head loss between `dn` and `up`: flow-weighted reach length and friction slope.
    fn head_loss(
        &self,
        coef: f32,
        dn: &Hyd,
        up: &Hyd,
        len: [f32; 3],
        jr: Option<f32>,
        it: &mut Iter,
    ) {
        const C3: f32 = 3e38;
        let mut s = 0.0f32;
        for i in 1..4 {
            if dn.q[i] < C3 {
                s += len[i - 1] * dn.q[i];
            }
            if up.q[i] < C3 {
                s += up.q[i] * len[i - 1];
            }
        }
        let l = if dn.q[0] != 0.0 || dn.q[1] != 0.0 {
            let l = if E38 < dn.q[0] || E38 < up.q[0] {
                len[1]
            } else {
                s / (dn.q[0] + up.q[0])
            };
            if l.is_nan() { len[1] } else { l }
        } else {
            len[1]
        };
        let a = dn.q[0] / dn.k[0];
        let sf1 = a * a + 0.0;
        let b = up.q[0] / up.k[0];
        let sf2 = b * b + 0.0;
        let sf = match self.friction {
            1 => {
                let t = (dn.q[0] + up.q[0]) / (dn.k[0] + up.k[0]);
                t * t
            }
            3 => powf(sf1 * sf2, 0.5),
            4 => (2.0 * sf1 * sf2) / (sf1 + sf2),
            _ => (sf1 + sf2) / 2.0,
        };
        it.sf = sf;
        let hf = l * sf;
        let g2 = self.g * 2.0;
        let ce = ((dn.v[0] * dn.v[0] * dn.alpha) / g2 - (up.v[0] * up.v[0] * up.alpha) / g2).abs()
            * coef;
        it.hl = match jr {
            Some(r) => hf + r * ce,
            None => hf + ce,
        };
    }

    /// One standard step from the known downstream section `dn` to `xs` carrying flow `q`.
    pub fn step(
        &self,
        st: &mut SteadyState,
        xs: &XsSteady,
        q: f32,
        dn: &Hyd,
        opts: StepOpts,
    ) -> Result<StepResult, Refusal> {
        self.standard_step(st, xs, q, dn, xs.len, opts, Direction::Subcritical, None)
    }

    pub(super) fn initial_step(
        &self,
        st: &mut SteadyState,
        xs: &XsSteady,
        q: f32,
        downstream: &Hyd,
        opts: StepOpts,
    ) -> Result<StepResult, Refusal> {
        if opts.known_ws.is_none()
            && let Some(found) = self.step_by_level(st, xs, q, downstream, opts)?
        {
            return Ok(found);
        }
        let critical = self.crit_of(st, xs, q)?;
        self.standard_step(
            st,
            xs,
            q,
            downstream,
            xs.len,
            opts,
            Direction::Subcritical,
            Some(critical),
        )
    }

    /// HEC-RAS 6.6 solves a section with ineffective areas once for each range between their
    /// levels, lowest first, with the areas fixed as they are in that range. A solution counts
    /// when it lies in its range; the highest one is taken, and the friction slope of a solution
    /// that counts starts the next solve. `None` when there is nothing to choose from.
    fn step_by_level(
        &self,
        st: &mut SteadyState,
        xs: &XsSteady,
        q: f32,
        downstream: &Hyd,
        opts: StepOpts,
    ) -> Result<Option<StepResult>, Refusal> {
        let levels = xs.flow_levels();
        let mut found = None;
        for k in 0..=levels.len() {
            if levels.is_empty() {
                break;
            }
            let floor = k.checked_sub(1).map(|i| levels[i]);
            let fixed = xs.between_levels(floor);
            let mut trial = *st;
            let Ok(step) = self.initial_step(&mut trial, &fixed, q, downstream, opts) else {
                continue;
            };
            let ws = step.hyd.ws;
            if floor.is_none_or(|z| z < ws) && levels.get(k).is_none_or(|&z| ws <= z) {
                *st = trial;
                if step.converged {
                    found = Some(step);
                }
            }
        }
        Ok(found)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_supercritical(
        &self,
        st: &mut SteadyState,
        xs: &XsSteady,
        q: f32,
        upstream: &Hyd,
        len: [f32; 3],
        critical: Hyd,
        junction_ratio: Option<f32>,
    ) -> Result<StepResult, Refusal> {
        self.standard_step(
            st,
            xs,
            q,
            upstream,
            len,
            StepOpts {
                known_ws: None,
                junction_ratio,
            },
            Direction::Supercritical,
            Some(Crit {
                ws: critical.ws,
                eg: critical.eg,
                depth: critical.ws - xs.zmin_ch,
            }),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn standard_step(
        &self,
        st: &mut SteadyState,
        xs: &XsSteady,
        q: f32,
        known: &Hyd,
        len: [f32; 3],
        opts: StepOpts,
        direction: Direction,
        critical: Option<Crit>,
    ) -> Result<StepResult, Refusal> {
        let subcritical = direction == Direction::Subcritical;
        let dn = known;
        let mut t = Trial {
            t0: 0.0,
            t1: 0.0,
            t2: 0.0,
            best: BIG,
            best_err: BIG,
            t5: 0.0,
            egdn: dn.eg,
            t7: 0.0,
            up: BIG,
            lo: NBIG,
            f11: false,
            f12: false,
            f13: false,
            critical_ratio: 1.0,
        };
        // First trial stage.
        let mut f2 = match opts.known_ws {
            Some(w) => w,
            None => {
                let f2 = (direction.sign() * st.prev_sf) * len[1] + dn.ws;
                let f3 = xs.zmin + dn.depth;
                if !xs.pilot_channel && f2 <= f3 {
                    f3
                } else {
                    f2
                }
            }
        };
        t.t0 = f2;
        let mut lim = elevation_step(q, 0.0);
        let vh = dn.vh;
        if 0.1 <= vh {
            if vh < 1.0 {
                lim *= 100.0;
            }
        } else {
            lim *= 1000.0;
        }
        if 10.0 * lim + xs.zmin01 < t.t0 {
            t.t0 = xs.zmin01 + lim * 10.0;
        }
        let mut lim = elevation_step(q, 0.0);
        if 1.0 < vh {
            lim /= 3.0;
        }
        f2 = lim / 10.0 + xs.zmin01;
        if t.t0 < f2 {
            t.t0 = xs.zmin01 + lim / 10.0;
        }
        let mut h = self.hyd(xs, t.t0, q);
        let mut it = Iter {
            k: 0,
            crit: critical,
            sf: 0.0,
            hl: 0.0,
            direction,
        };
        if !subcritical || 1.5 <= h.froude {
            if it.crit.is_none() {
                it.crit = Some(self.crit_of(st, xs, q)?);
            }
        } else if 1.0 <= h.froude {
            t.t5 = t.t0;
            t.f11 = true;
        }
        if let Some(c) = it.crit {
            if subcritical {
                let f3 = 1.05 * c.depth + xs.zmin;
                if !(f3 <= t.t0) {
                    t.t0 = f3;
                }
            } else if c.ws < t.t0 {
                t.t0 = 0.9 * c.depth + xs.zmin;
            }
            if t.t0 != h.ws {
                h = self.hyd(xs, t.t0, q);
            }
        }
        let mut crit_moves = 0;
        let mut converged = false;
        let mut iterations = 0;
        for k in 0..=self.max_iter {
            it.k = k;
            iterations = k;
            // Energy balance.
            let expansion = if subcritical {
                h.vh > dn.vh
            } else {
                h.vh < dn.vh
            };
            let coef = if expansion {
                xs.expansion
            } else {
                xs.contraction
            };
            self.head_loss(coef, dn, &h, len, opts.junction_ratio, &mut it);
            if xs.minor_loss != 0.0 {
                // The section's minor loss `K V^2/2g` acts over the reach to `dn`.
                it.hl += crate::minor_loss::steady_head(xs.minor_loss, &h);
            }
            let projected_stage = (dn.ws + dn.vh) - h.vh;
            t.t1 = if subcritical {
                projected_stage + it.hl
            } else {
                projected_stage - it.hl
            };
            t.t7 = h.eg;
            if k == 1 {
                st.conv_checks = 0;
            }
            let mut conv = self.balance_error(st, xs, dn, &mut t, &mut it, q)?;
            // Convergence check, subcritical.
            let fr = h.froude;
            if !subcritical {
                if !conv {
                    if t.t0 < xs.zmin01 + 0.01 {
                        t.t0 = (t.t2 - xs.zmin01) * 1.1 + xs.zmin01;
                    }
                    if let Some(c) = it.crit {
                        t.t0 = t.t0.min(c.ws);
                    }
                }
            } else if conv {
                st.conv_checks += 1;
                if it.crit.is_some() || 0.9 <= fr {
                    if it.crit.is_none() {
                        it.crit = Some(self.crit_of(st, xs, q)?);
                    }
                    let c = it.crit.expect("set above");
                    if c.ws > t.t0 || c.ws > t.t1 {
                        conv = false;
                        let f5 = powf(3.0, (st.conv_checks - 1) as f32);
                        t.t0 = c.ws + f5 * self.tol;
                    }
                }
            } else if let Some(c) = it.crit {
                if t.t0 <= c.ws {
                    let n = crit_moves;
                    crit_moves += 1;
                    t.t0 = c.ws;
                    let f = match n {
                        2 => Some(0.2f32),
                        3 => Some(0.4f32),
                        _ => None,
                    };
                    if let Some(f) = f {
                        t.t0 = c.ws + f * c.depth;
                        t.f12 = true;
                    }
                }
            } else {
                let mut b4 = t.f11;
                let f5;
                if fr < 0.85 {
                    f5 = t.t5;
                } else if !t.f11 {
                    t.f11 = true;
                    t.t5 = t.t2;
                    b4 = true;
                    f5 = t.t2;
                } else {
                    if t.t5 < t.t2 {
                        t.t5 = t.t2;
                    }
                    f5 = t.t5;
                }
                if (b4 && t.t0 <= f5) || 0.93 <= fr || t.t0 <= xs.zmin01 {
                    let c = self.crit_of(st, xs, q)?;
                    it.crit = Some(c);
                    if t.t0 < c.ws {
                        t.t0 = c.ws;
                    }
                }
            }
            if conv {
                converged = true;
                break;
            }
            if 5 < crit_moves {
                if let Some(c) = it.crit {
                    t.best = c.ws;
                }
                break;
            }
            h = self.hyd(xs, t.t0, q);
        }
        if E38 <= t.best {
            let c = match it.crit {
                Some(c) => c,
                None => self.crit_of(st, xs, q)?,
            };
            it.crit = Some(c);
            t.best = c.ws;
        }
        // The hydraulics are a pure function of (stage, flow): reuse the last evaluation.
        let hf = if h.ws.to_bits() == t.best.to_bits() {
            h
        } else {
            self.hyd(xs, t.best, q)
        };
        st.prev_sf = it.sf;
        Ok(StepResult {
            hyd: hf,
            iterations,
            converged,
            error: t.best_err,
            head_loss: it.hl,
            critical: it.crit.map(|c| (c.ws, c.eg)),
        })
    }

    /// Energy-balance error test and next trial stage. Returns `true` on convergence.
    fn balance_error(
        &self,
        st: &mut SteadyState,
        xs: &XsSteady,
        dn: &Hyd,
        t: &mut Trial,
        it: &mut Iter,
        q: f32,
    ) -> Result<bool, Refusal> {
        let k = it.k;
        if k == 0 {
            st.err_prev = 0.0;
        }
        let f8 = st.err_prev;
        let f16 = t.t2;
        let f12 = t.t0;
        let f17 = t.t1;
        let f18 = (st.err_prev - f17) + f12;
        t.t2 = f12;
        let f13 = f17 - f12;
        let subcritical = it.direction == Direction::Subcritical;
        if let Some(c) = it.crit {
            if subcritical {
                if c.ws <= f12 && f17 < f12 && f12 <= t.up {
                    t.up = f12;
                } else if c.ws <= f12 && f12 <= f17 && t.lo <= f12 {
                    t.lo = f12;
                }
            } else if f17 < f12 {
                t.lo = t.lo.max(f12);
            } else {
                t.up = t.up.min(f12);
            }
        }
        let f11 = f13.abs();
        let tol = self.tol;
        let f15 = t.best_err;
        let f19 = t.egdn;
        let f14 = xs.zmin01;
        let f1 = t.t7;
        let mut f15b = f15;
        let sign = it.direction.sign();
        if f11 < f15 && f14 < f17 && (0.0 + f19) * sign <= (tol / 2.0 + f1) * sign && !t.f13 {
            t.best_err = f11;
            t.best = f17;
            f15b = f11;
        }
        let i6 = self.max_iter;
        let i9 = i6 / 2;
        let mut f20 = tol;
        let hl = it.hl.abs();
        if k < i9 && hl <= tol {
            f20 = hl;
        }
        if !t.f13 {
            if f11 < f20 {
                t.f13 = true;
                if f17 <= t.up && t.lo <= f17 {
                    t.t0 = f17;
                    return Ok(false);
                }
                t.best_err = f11;
                t.best = f12;
                return Ok(true);
            }
        } else {
            if f11 < f20 && f19 * sign <= f1 * sign {
                t.best_err = f11;
                t.best = f12;
                return Ok(true);
            }
            t.f13 = false;
        }
        if k == 0 {
            let f17b = 0.2 * dn.depth;
            let f16b = if f11 < f17b { f11 } else { f17b };
            let mut f17c = 5.0f32;
            if f16b < 5.0 {
                f17c = f16b.abs();
            }
            if f13 < 0.0 {
                f17c = -f17c;
            }
            st.next = f12 + f17c * 0.7;
        } else {
            if f11 < tol && i6 - 4 <= k && f1 * sign < f19 * sign {
                t.t0 = f12 + (sign * tol) / 4.0;
                return Ok(false);
            }
            let (f10, f20) = (t.lo, t.up);
            if k <= i9 || (k / 2) as f32 != k as f32 / 2.0 || f10 <= -E38 || E38 <= f20 {
                if f17 < f14 && k < 4 {
                    st.next = f16 * 0.7 + 0.3 * f12;
                } else {
                    let f19b = f18.abs();
                    if f19b <= 0.01 || 10.0 <= f19b || t.f12 {
                        st.next = 0.3 * f12 + f17 * 0.7;
                    } else {
                        st.next = f16 - (f8 * (f16 - f12)) / f18;
                        let hi = 1.5 * (f16 - f14) + f14;
                        let lo = (f16 - f14) * 0.5 + f14;
                        if hi < st.next {
                            st.next = hi;
                        }
                        if st.next < lo {
                            st.next = lo;
                        }
                    }
                }
            } else {
                st.next = (f20 + f10) * 0.5;
            }
        }
        if !subcritical {
            let c = it
                .crit
                .expect("supercritical step evaluates critical depth first");
            if k > 0 && c.ws <= f12 && c.ws <= st.next {
                if 0.1 <= t.critical_ratio {
                    t.critical_ratio -= 0.05;
                }
                st.next = t.critical_ratio * c.depth + f14;
            }
            st.err_prev = f13;
            if t.lo > -E38 && t.up < E38 {
                if !(t.lo < st.next && st.next < t.up) && !(f11 <= f15b * 4.0 && k <= i9) {
                    st.next = (t.up + t.lo) * 0.5;
                }
            } else if !(f11 <= f15b * 4.0 && k < i9) {
                if t.lo < -E38 {
                    st.next = st.next * 0.7 + f14.min(st.next) * 0.3;
                } else if E38 < t.up {
                    st.next = (st.next.max(t.lo) + c.ws) * 0.5;
                }
            }
            t.t0 = st.next;
            t.f12 = false;
            return Ok(false);
        }
        // Subcritical: choose the next trial stage from the lower and upper bounds found so far.
        let (f20, f10) = (t.up, t.lo);
        if f10 <= -E38 || E38 <= f20 {
            if f11 <= f15b * 4.0 {
                st.err_prev = f13;
                if k < i9 {
                    t.t0 = st.next;
                    t.f12 = false;
                    return Ok(false);
                }
            }
            if f10 < -E38 {
                st.err_prev = f13;
                let c = match it.crit {
                    Some(c) => c,
                    None => {
                        let c = self.crit_of(st, xs, q)?;
                        it.crit = Some(c);
                        c
                    }
                };
                if t.up <= st.next {
                    st.next = t.up;
                }
                st.next = (st.next + c.ws) * 0.5;
                t.t0 = st.next;
                t.f12 = false;
                return Ok(false);
            }
            st.err_prev = f13;
            if f20 <= E38 {
                t.t0 = st.next;
                t.f12 = false;
                return Ok(false);
            }
            let f16 = if f10 <= st.next { st.next } else { f10 };
            let step = if 1.0 <= f16 - f14 { 1.0 } else { f16 - f14 };
            st.next += step * 0.1;
        } else {
            if f10 < st.next {
                st.err_prev = f13;
                if st.next < f20 {
                    t.t0 = st.next;
                    t.f12 = false;
                    return Ok(false);
                }
            }
            st.next = (f20 + f10) * 0.5;
            st.err_prev = f13;
        }
        t.t0 = st.next;
        t.f12 = false;
        Ok(false)
    }

    fn crit_of(&self, st: &mut SteadyState, xs: &XsSteady, q: f32) -> Result<Crit, Refusal> {
        let (ws, h, depth) = self.critical(st, xs, q)?;
        Ok(Crit {
            ws,
            eg: h.eg,
            depth,
        })
    }

    /// Critical water surface, its hydraulics and critical depth.
    pub fn critical(
        &self,
        st: &mut SteadyState,
        xs: &XsSteady,
        q: f32,
    ) -> Result<(f32, Hyd, f32), Refusal> {
        let breaks = xs.stage_breaks();
        if breaks.is_empty()
            && let Ok(h) = self.critical_parabolic(st, xs, q, None)
        {
            return Ok(h);
        }
        let h = super::critical::incremental(self, xs, q, breaks)
            .ok_or_else(|| unsupported("could not bracket critical depth"))?;
        Ok((h.ws, h, h.ws - xs.zmin_ch))
    }

    /// The parabolic search can be seeded from the same section's previous critical stage.
    pub(super) fn critical_with_prior(
        &self,
        st: &mut SteadyState,
        xs: &XsSteady,
        q: f32,
        prior: Option<(f32, f32)>,
    ) -> Result<(f32, Hyd, f32), Refusal> {
        if let Some((previous_q, previous_ws)) = prior
            && (previous_q - q).abs() <= q * 0.1
            && xs.stage_breaks().is_empty()
            && let Ok(result) = self.critical_parabolic(st, xs, q, Some(previous_ws))
        {
            return Ok(result);
        }
        self.critical(st, xs, q)
    }

    fn critical_parabolic(
        &self,
        st: &mut SteadyState,
        xs: &XsSteady,
        q: f32,
        previous_ws: Option<f32>,
    ) -> Result<(f32, Hyd, f32), Refusal> {
        let b2c = xs.zmin01;
        let mut b28 = xs.zmax;
        let yl = xs.ground_at(xs.bank_left).0;
        let yr = xs.right_elevation(xs.bank_right);
        let f10 = if yl < yr { yl } else { yr };
        let mut aec = (f10 - xs.zmin) * 2.0;
        aec = elevation_step(q, aec);
        aec /= 2.0;
        let mut af0 = st.crit_depth;
        if af0 < 0.2 * aec {
            af0 = 0.2 * aec;
        }
        if 0.9 * aec < af0 {
            af0 = 0.9 * aec;
        }
        if let Some(ws) = previous_ws {
            let prior = (ws.min(xs.zmax) - xs.zmin) * 2.0;
            let scaled = elevation_step(q, prior);
            af0 = scaled * 0.5 - 0.05 * scaled;
        }
        if b28 < b2c + aec {
            b28 += aec;
        }
        let mut b24 = af0 + xs.zmin01;
        if b24 <= 1.0 + b2c || b28 <= b24 {
            b24 = (b28 + b2c) / 2.0;
        }
        let (mut ad8, mut ad4) = (1i32, 1i32);
        let (mut b18, mut b1c, mut b20) = (0.0f32, 0.0f32, 0.0f32);
        let (mut b0c, mut b08, mut b04) = (0.0f32, 0.0f32, 0.0f32);
        let tol2 = self.tol * 2.0;
        let max_iter = CRIT_MAX_ITER;
        loop {
            let mut done = false;
            let u9;
            match ad8 {
                1 => {
                    b18 = (b24 - b2c) * 0.05;
                    let b14 = b18 * 2.0 + 0.01;
                    if b28 < b24 + b14 {
                        b24 = b28 - b14;
                    }
                    u9 = 1;
                    b1c = b24;
                }
                2 => {
                    b08 = b0c;
                    b18 = (b1c - b2c) * 0.05;
                    b24 = b18 + b1c;
                    u9 = 2;
                }
                3 => {
                    b04 = b0c;
                    b24 += b18;
                    u9 = 3;
                }
                4 => {
                    let b14 = (b1c - b2c) * 1.5 + b2c;
                    let f13 = b0c - b04;
                    let f12 = b04 - b08;
                    let b10 = (b1c - b2c) * 0.5 + b2c;
                    u9 = 4;
                    if f13 == 0.0 && f12 == 0.0 {
                        done = true;
                    } else if f13 - f12 <= 0.0 {
                        b24 = if f12 < 0.0 { b14 } else { b10 };
                    } else {
                        b24 = (b1c + b18 * 0.5) - (b18 * f12) / (f13 - f12);
                        b18 = (b20 - b2c) * 0.05;
                        if b24 < b14 {
                            if b24 < b10 {
                                b24 = b10;
                            }
                        } else {
                            b24 = b14;
                        }
                    }
                }
                _ => {
                    let mut u = ad8;
                    let b14 = (b24 - b1c).abs();
                    let b10 = tol2;
                    if b14 <= b10 && b0c <= b08 + 0.01 {
                        done = true;
                    } else {
                        if b14 <= b10 || (b10 < b14 && b08 < b0c) {
                            b24 = b24 * 0.3 + b1c * 0.7;
                        }
                        if b0c <= b08 || 14 < ad8 {
                            ad4 -= 1;
                            u = 1;
                            b1c = b24;
                        }
                    }
                    u9 = u;
                }
            }
            if done {
                break;
            }
            ad4 += 1;
            if ad4 >= max_iter {
                return Err(unsupported(&format!(
                    "critical depth search did not converge (q {q}, zmin {}, b24 {b24}, eg {b0c})",
                    xs.zmin
                )));
            }
            ad8 = u9 + 1;
            b0c = self.hyd(xs, b24, q).eg;
            b20 = b24;
        }
        if !(0.01 + b24 < xs.zmax) {
            return Err(unsupported("critical depth at the top of the section"));
        }
        st.crit_depth = b24 - xs.zmin_ch;
        let mut crit = b24;
        if crit == xs.zmin01 {
            crit = xs.zmin01 + 0.01;
        }
        let h = self.hyd(xs, crit, q);
        Ok((crit, h, crit - xs.zmin_ch))
    }

    /// Slope control, subcritical: normal depth for friction slope `slope`, bracketed between
    /// the critical water surface and the top of the section.
    pub fn normal_depth(
        &self,
        xs: &XsSteady,
        q: f32,
        slope: f32,
        crit: f32,
        crit_depth: f32,
        guess: f32,
    ) -> Result<Hyd, Refusal> {
        let mut lo = crit;
        let t = 2.0 * crit_depth + xs.zmin01;
        let mut hi = if xs.zmax <= t { t } else { xs.zmax };
        let rs = powf(slope, 0.5);
        let mut f6 = rs * self.hyd(xs, hi, q).k[0];
        let mut fh = f6 / q - 1.0;
        let f7 = rs * self.hyd(xs, lo, q).k[0];
        let mut fl = f7 / q - 1.0;
        if q < f7 {
            return Err(unsupported("normal depth below critical depth"));
        }
        for _ in 0..4 {
            if f6 < q {
                hi *= 2.0;
                f6 = rs * self.hyd(xs, hi, q).k[0];
                fh = f6 / q - 1.0;
            }
        }
        if f6 < q {
            return Err(unsupported("normal depth above the bracket"));
        }
        let mut ws = guess;
        if ws < lo || hi < ws {
            ws = (hi + lo) / 2.0;
        }
        for _ in 0..100 {
            let h = self.hyd(xs, ws, q);
            let f = (rs * h.k[0]) / q - 1.0;
            if f.abs() < 0.001 {
                return Ok(h);
            }
            let fv;
            if f <= 0.0 {
                fl = f;
                fv = fh;
                lo = ws;
            } else {
                fv = f;
                hi = ws;
            }
            ws = if f.abs() <= 0.5 {
                hi - (hi - lo) * (fv / (fv - fl))
            } else {
                (hi + lo) / 2.0
            };
            fh = fv;
        }
        Err(unsupported("normal depth did not converge"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::steady::xgeom::{Ineffective, XsNode};

    /// A channel between two overbanks whose ineffective areas end at stage 5.
    fn compound(by_level: bool) -> XsSteady {
        let area = |x_left, x_right| Ineffective {
            x_left,
            x_right,
            elev: 5.0,
            permanent: false,
        };
        XsSteady::new(&XsNode {
            reach: "River Reach".into(),
            station: "100".into(),
            len: [500.0; 3],
            x: vec![0.0, 1.0, 400.0, 410.0, 440.0, 450.0, 849.0, 850.0],
            y: vec![20.0, 3.0, 3.0, 0.0, 0.0, 3.0, 3.0, 20.0],
            n_sta: vec![0.0, 400.0, 450.0],
            n_val: vec![0.08, 0.03, 0.08],
            subdivided: false,
            by_level,
            vertical_n: None,
            bank_left: 400.0,
            bank_right: 450.0,
            contraction: 0.1,
            expansion: 0.3,
            minor_loss: 0.0,
            ineffective: vec![area(0.0, 400.0), area(450.0, 850.0)],
            pilot_channel: false,
            levees: Default::default(),
        })
    }

    #[test]
    fn the_start_profile_takes_the_highest_range_that_holds_its_own_solution() {
        let ctx = SteadyCtx {
            g: 32.174,
            tol: 0.01,
            max_iter: 20,
            friction: 1,
        };
        let (plain, ranged) = (compound(false), compound(true));
        assert!(plain.flow_levels().is_empty());
        assert_eq!(ranged.flow_levels(), [5.0]);
        let solve = |xs: &XsSteady, stage: f32| {
            let downstream = xs.hydpar(stage, 300.0, ctx.g);
            let mut state = SteadyState::with_prev_sf(1e-3);
            ctx.initial_step(&mut state, xs, 300.0, &downstream, StepOpts::default())
                .unwrap()
                .hyd
                .ws
        };
        let (mut low, mut high) = (0, 0);
        // Away from the level, where the first friction slope of a solve does not decide.
        for tenth in (35..45).chain(55..75) {
            let stage = tenth as f32 * 0.1;
            // The areas hold no flow in the lower range and carry flow in the upper one.
            let below = solve(&ranged.between_levels(None), stage);
            let above = solve(&ranged.between_levels(Some(5.0)), stage);
            let taken = solve(&ranged, stage);
            if above > 5.0 {
                assert!((taken - above).abs() < 0.01, "{stage}: {taken} {above}");
                high += 1;
            } else if below <= 5.0 {
                assert_eq!(taken, below, "{stage}");
                low += 1;
            }
        }
        assert!(low > 5 && high > 5, "{low} {high}");
    }
}
