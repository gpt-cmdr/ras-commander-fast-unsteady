// Matrix-free, symmetrically scaled Chronopoulos-Gear CG. No scatter reductions.
// The two vector kernels surround one fixed-order block-partial reduction. Host
// polling is batched, but a converged iterate is frozen on the device immediately.
struct CgSums {
    double rr, rw, rho, lift;
    __device__ void add(CgSums b) {
        rr += b.rr;
        rw += b.rw;
        rho = fmax(rho, b.rho);
        lift = fmax(lift, b.lift);
    }
};

struct CgControl {
    double rr, alpha, beta;
    double initial_rr, best_rr;
    int bad, stale; // FP32 burst only
    int steps, status; // 0 running, 1 check true residual, 2 certified, -1 fallback
    int rejected, tiles;
    static constexpr int retry_exact = 3; // frozen before a borderline stop
};

struct Cg {
    double *r, *p, *w, *s, *x, *sc, *walk, *inv_sc;
    uint8_t* sliver;
    CgSums* sums;
    CgControl* ctl;
    // Dense sweeps can omit whole blocks of disconnected zero corrections.
    // Slots in sums[] always use the original block ID, irrespective of scheduling.
    int* packed;
    static constexpr uint8_t idle_row = 2; // neither a regular row (0) nor a sliver (1)

    __device__ int index(SweList cells) const {
        if (!packed) return cells.index();
        if (blockIdx.x >= ctl->tiles) return -1;
        int i = packed[blockIdx.x] * BLOCK + threadIdx.x;
        return i < cells.size && sliver[i] != idle_row ? i : -1;
    }
};

__device__ CgSums block_sum(CgSums v) {
    __shared__ CgSums values[BLOCK];
    int t = threadIdx.x;
    values[t] = v;
    __syncthreads();
    for (int stride = BLOCK / 2; stride >= 32; stride /= 2) {
        if (t < stride) values[t].add(values[t + stride]);
        __syncthreads();
    }
    // Only lane zero consumes the result. Keep the same power-of-two pairings.
    if (t < 32) {
        v = values[t];
        for (int d = 16; d; d /= 2) {
            v.add({__shfl_down_sync(0xffffffff, v.rr, d), __shfl_down_sync(0xffffffff, v.rw, d),
                   __shfl_down_sync(0xffffffff, v.rho, d), __shfl_down_sync(0xffffffff, v.lift, d)});
        }
    }
    return v;
}

__global__ void k_cg_start(Pressure a, SweList cells, Cg g) {
    int i = cells.index();
    if (g.packed) {
        // Each hydraulic term is nonnegative. With zero sum there is no
        // incident coupling, even for a pair represented by multiple faces.
        // Never skip an uncovered row or a row with a nonzero rain/source term.
        bool idle = i >= 0 && a.hyd[i] == 0.0 && a.rhs[i] == 0.0 &&
                    (a.cand[i] || (a.inv[i] > 0.0 && isfinite(a.inv[i])));
        if (idle) {
            g.x[i] = 0.0;
            g.sliver[i] = Cg::idle_row;
        }
        int live = __syncthreads_or(i >= 0 && !idle);
        if (!threadIdx.x) {
            if (live) g.packed[atomicAdd(&g.ctl->tiles, 1)] = blockIdx.x;
            else g.sums[blockIdx.x] = {};
        }
        if (idle) return;
    }
    if (i < 0 || !a.active(i)) return;
    double sc = 1.0 / sqrt(a.diag[i]);
    g.sc[i] = sc;
    g.inv_sc[i] = __drcp_ru(sc);
    g.x[i] = 0.0;
    g.r[i] = a.rhs[i] * sc;
    double walk = 0.0;
    bool keep = a.cand[i];
    double key = a.inv[i] < 0.0 ? DBL_MAX : a.inv[i];
    a.neighbours(i, [&](int j, double v) {
        walk = __dadd_ru(walk, -v);
        if (keep && a.cand[j]) {
            double other = a.inv[j] < 0.0 ? DBL_MAX : a.inv[j];
            if (other > key || (other == key && j < i)) keep = false;
        }
    });
    g.walk[i] = __ddiv_ru(walk, a.diag[i]);
    g.sliver[i] = keep;
}

// Directed rounding encloses the residual of the *stored physical correction*.
// This is independent of accumulated CG error and the rounded symmetric scaling.
__global__ void k_true_residual(Pressure a, SweList cells, Cg g) {
    if (g.ctl->status != 1) return;
    int i = g.index(cells);
    if (i < 0 || !a.active(i)) return;
    double lo = __dsub_rd(a.rhs[i], __dmul_ru(a.diag[i], g.x[i]));
    double hi = __dsub_ru(a.rhs[i], __dmul_rd(a.diag[i], g.x[i]));
    double margin = a.diag[i];
    a.neighbours(i, [&](int j, double v) {
        lo = __dsub_rd(lo, __dmul_ru(v, g.x[j]));
        hi = __dsub_ru(hi, __dmul_rd(v, g.x[j]));
        margin = __dadd_rd(margin, v);
    });
    g.walk[i] = isfinite(lo) && isfinite(hi) ? fmax(fabs(lo), fabs(hi)) : __longlong_as_double(0x7ff0000000000000LL);
    if (!g.sliver[i]) {
        // Keep the strict storage-margin rejection even if a boundary adds slack.
        if (a.inv[i] < 0.0 || !(margin > 0.0)) a.inv[i] = -1.0;
        else a.inv[i] = fmax(a.inv[i], __drcp_ru(margin));
    }
}

template <bool Verify, bool First = false>
__global__ void k_spmv_dots(Pressure a, Cg g, const int* tiles, double walk_limit = 0.0) {
    if (g.ctl->status != (Verify ? 1 : 0)) return;
    if (g.packed && blockIdx.x >= g.ctl->tiles) return;
    const int tile = tiles ? tiles[blockIdx.x] : blockIdx.x;
    const int i = tile * BLOCK + threadIdx.x;
    CgSums v{};
    if (i < a.m.P && a.active(i) && (!g.packed || g.sliver[i] != Cg::idle_row)) {
        const double r = g.r[i];
        double y = r;
        [[maybe_unused]] double walk = 0.0;
        const bool sliver = g.sliver[i];
        // Only the provisional stopping bound uses the reciprocal. Retain
        // exact division for slivers and their neighbours, which have extra
        // directed operations. Verification still uses the physical residual.
        bool fast = !Verify && g.inv_sc && !sliver;
        double err = Verify ? g.walk[i] : 0.0;
        if (!Verify) {
            if (fast) {
                err = __dmul_ru(fabs(r), g.inv_sc[i]);
                fast = (err == 0.0 || err >= 2.0 * DBL_MIN) && isfinite(err);
            }
            if (!fast) err = fabs(r) / g.sc[i];
        }
        a.neighbours(i, [&](int j, double off) {
            if constexpr (First) walk = __dadd_ru(walk, __dmul_ru(-off, g.walk[j]));
            if (!Verify) {
                // The two ends use the very same rounded coefficient.
                double cij = i < j ? (off * g.sc[i]) * g.sc[j] : (off * g.sc[j]) * g.sc[i];
                y += cij * g.r[j];
            }
            if (!sliver && g.sliver[j]) {
                if (fast) {
                    err = fabs(r) / g.sc[i];
                    fast = false;
                }
                double ej = Verify ? g.walk[j] : fabs(g.r[j]) / g.sc[j];
                err = __dadd_ru(err, __dmul_ru(-off, __ddiv_ru(ej, a.diag[j])));
            }
        });
        // The first product already visits every neighbour in walk order.
        // Reject before the first update, leaving the original RHS for AMG.
        if constexpr (First) {
            if (!(__ddiv_ru(walk, a.diag[i]) <= walk_limit)) atomicExch(&g.ctl->rejected, 1);
        }
        if (!Verify) {
            g.w[i] = y;
            v.rr = r * r;
            v.rw = r * y;
        }
        if (!isfinite(err)) v.rho = __longlong_as_double(0x7ff0000000000000LL);
        else if (sliver) v.lift = __ddiv_ru(err, a.diag[i]);
        else v.rho = a.inv[i] < 0.0 ? __longlong_as_double(0x7ff0000000000000LL) : __dmul_ru(err, a.inv[i]);
    }
    CgSums total = block_sum(v);
    if (!threadIdx.x) g.sums[tile] = total;
}

template <bool Verify>
__global__ void k_cg_reduce(Cg g, int blocks, double tol, int cap) {
    if (g.ctl->status != (Verify ? 1 : 0)) return;
    CgSums v{};
    for (int k = threadIdx.x; k < blocks; k += BLOCK) v.add(g.sums[k]);
    v = block_sum(v);
    if (threadIdx.x) return;
    CgControl& c = *g.ctl;
    if (c.rejected) { c.status = -1; return; }
    const double bound = __dadd_ru(v.rho, v.lift);
    if (Verify) { c.status = bound < tol ? 2 : -1; return; }
    if (bound < tol) { c.status = 1; return; }
    // An upward reciprocal and product can only delay a check. For normal
    // quotients the two roundings, the weight and final sum differ from the
    // original bound by less than 16 epsilons. Re-evaluate a close call with
    // division before advancing CG, including the subnormal tolerance range.
    if (g.inv_sc && (tol < 4.0 * DBL_MIN || bound <= __dmul_ru(tol, 1.0 + 16.0 * DBL_EPSILON))) {
        c.status = CgControl::retry_exact;
        return;
    }
    if (c.steps >= cap || !(v.rr > 0.0) || !isfinite(v.rr)) { c.status = -1; return; }
    double beta = c.steps ? v.rr / c.rr : 0.0;
    double denom = c.steps ? v.rw - beta * v.rr / c.alpha : v.rw;
    double alpha = v.rr / denom;
    if (!(alpha > 0.0) || !isfinite(alpha) || !isfinite(beta)) { c.status = -1; return; }
    c.rr = v.rr;
    c.alpha = alpha;
    c.beta = beta;
    ++c.steps;
}

__global__ void k_cg_update(Pressure a, SweList cells, Cg g) {
    if (g.ctl->status) return;
    int i = g.index(cells);
    if (i < 0 || !a.active(i)) return;
    // The first update has zero history. Avoid writing and rereading two zero vectors.
    const bool first = g.ctl->steps == 1;
    double p = g.r[i] + (first ? 0.0 : g.ctl->beta * g.p[i]);
    double s = g.w[i] + (first ? 0.0 : g.ctl->beta * g.s[i]);
    g.p[i] = p;
    g.s[i] = s;
    g.x[i] += (g.ctl->alpha * p) * g.sc[i];
    g.r[i] -= g.ctl->alpha * s;
}
