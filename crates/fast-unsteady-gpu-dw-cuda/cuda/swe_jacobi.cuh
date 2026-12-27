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
    int steps, status; // 0 running, 1 check true residual, 2 certified, -1 fallback
};

struct Cg {
    double *r, *p, *w, *s, *x, *sc, *walk;
    uint8_t* sliver;
    CgSums* sums;
    CgControl* ctl;
};

__device__ CgSums block_sum(CgSums v) {
    __shared__ CgSums values[BLOCK];
    int t = threadIdx.x;
    values[t] = v;
    __syncthreads();
    for (int stride = BLOCK / 2; stride; stride /= 2) {
        if (t < stride) values[t].add(values[t + stride]);
        __syncthreads();
    }
    return values[0];
}

__global__ void k_cg_start(Pressure a, SweList cells, Cg g) {
    int i = cells.index();
    if (i < 0 || !a.active(i)) return;
    double sc = 1.0 / sqrt(a.diag[i]);
    g.sc[i] = sc;
    g.x[i] = g.p[i] = g.s[i] = 0.0;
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

// First iteration only. The two-step bound is an upper bound on rho(P)^2.
__global__ void k_cg_walk(Pressure a, SweList cells, Cg g, double* metric) {
    int i = cells.index();
    if (i < 0) return;
    if (!a.active(i)) { metric[i] = -1.0; return; }
    double walk = 0.0;
    a.neighbours(i, [&](int j, double v) {
        walk = __dadd_ru(walk, __dmul_ru(-v, g.walk[j]));
    });
    metric[i] = __ddiv_ru(walk, a.diag[i]);
}

// Directed rounding encloses the residual of the *stored physical correction*.
// This is independent of accumulated CG error and the rounded symmetric scaling.
__global__ void k_true_residual(Pressure a, SweList cells, Cg g) {
    if (g.ctl->status != 1) return;
    int i = cells.index();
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

template <bool Verify>
__global__ void k_spmv_dots(Pressure a, Cg g, const int* tiles) {
    if (g.ctl->status != (Verify ? 1 : 0)) return;
    const int tile = tiles ? tiles[blockIdx.x] : blockIdx.x;
    const int i = tile * BLOCK + threadIdx.x;
    CgSums v{};
    if (i < a.m.P && a.active(i)) {
        const double r = g.r[i];
        double y = r;
        double err = Verify ? g.walk[i] : fabs(r) / g.sc[i];
        bool sliver = g.sliver[i];
        a.neighbours(i, [&](int j, double off) {
            if (!Verify) {
                // The two ends use the very same rounded coefficient.
                double cij = i < j ? (off * g.sc[i]) * g.sc[j] : (off * g.sc[j]) * g.sc[i];
                y += cij * g.r[j];
            }
            if (!sliver && g.sliver[j]) {
                double ej = Verify ? g.walk[j] : fabs(g.r[j]) / g.sc[j];
                err = __dadd_ru(err, __dmul_ru(-off, __ddiv_ru(ej, a.diag[j])));
            }
        });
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
    const double bound = __dadd_ru(v.rho, v.lift);
    if (Verify) { c.status = bound < tol ? 2 : -1; return; }
    if (bound < tol) { c.status = 1; return; }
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
    int i = cells.index();
    if (i < 0 || !a.active(i)) return;
    double p = g.r[i] + g.ctl->beta * g.p[i];
    double s = g.w[i] + g.ctl->beta * g.s[i];
    g.p[i] = p;
    g.s[i] = s;
    g.x[i] += (g.ctl->alpha * p) * g.sc[i];
    g.r[i] -= g.ctl->alpha * s;
}
