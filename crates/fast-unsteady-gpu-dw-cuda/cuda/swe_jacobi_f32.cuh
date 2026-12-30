// Optional defect correction inside the existing two-step walk gate. Only the
// inner work vectors and the symmetric edge cache are single precision. The
// pressure rows, RHS, physical correction and fixed-order dot sums stay FP64.
struct IrCg {
    float *r, *p, *w, *s, *dx, *off;

    // sm_80 ptxas can synthesize literal strides with HFMA2.MMA even
    // with -fmad=false. Pass the compact index and FP64 strides explicitly.
    int id_bytes = sizeof(int), value_bytes = sizeof(double);
    __device__ int id(const int* ids, int k) const {
        if (!ids) return k;
        const char* base = reinterpret_cast<const char*>(ids);
        return *reinterpret_cast<const int*>(base + int64_t(k) * id_bytes);
    }
    __device__ double& value(double* p, int i) const {
        char* base = reinterpret_cast<char*>(p);
        return *reinterpret_cast<double*>(base + int64_t(i) * value_bytes);
    }
    __device__ int index(SweList cells, Cg g) const {
        if (g.packed) {
            if (blockIdx.x >= g.ctl->tiles) return -1;
            int i = id(g.packed, blockIdx.x) * BLOCK + threadIdx.x;
            return i < cells.size && g.sliver[i] != Cg::idle_row ? i : -1;
        }
        int k = blockIdx.x * BLOCK + threadIdx.x;
        return k < cells.size ? id(cells.ids, k) : -1;
    }
};

enum IrReject { IR_RANGE = 1, IR_STALL = 2, IR_CAP = 3 };

// Do not turn a nonzero defect or coupling into zero on conversion. Do not
// poll a flag written by other blocks until the following kernel boundary.
__device__ float ir_cast(double x, CgControl* ctl) {
    if (!isfinite(x) || fabs(x) > FLT_MAX || (x != 0.0 && fabs(x) < FLT_MIN)) {
        atomicExch(&ctl->bad, int(IR_RANGE));
        return 0.0f;
    }
    return static_cast<float>(x);
}

__global__ void k_ir_start(Pressure a, SweList cells, Cg g, IrCg f, bool first) {
    int i = f.index(cells, g);
    if (i < 0 || !a.active(i)) return;
    // The first iterate is exactly zero. On pass two explicitly form the
    // defect with the original (unscaled, unrounded) face weights.
    double r = a.rhs[i];
    if (first) {
        // k_true_residual may tighten the margin. Keep this private to IR.
        g.w[i] = a.inv[i];
        if (!isfinite(g.sc[i]) || !(g.sc[i] > 0.0) || !(g.walk[i] <= 1.0 + 1e-12) ||
            (a.cand[i] && !(a.diag[i] - a.hyd[i] > 32.0 * FLT_EPSILON * a.diag[i])))
            atomicExch(&g.ctl->bad, int(IR_RANGE));
        // Cache one value per original upper slot. In particular, accumulate
        // multiple faces of the same pair once, in owner order, in binary64.
        for (int k = a.m.upper_row_ptr[i] + 1; k < a.m.upper_row_ptr[i + 1]; ++k) {
            double v = a.edge(i, k);
            float scaled = 0.0f;
            if (v != 0.0) {
                int j = a.m.upper_col[k];
                bool balanced = a.diag[i] >= 1e-12 * a.diag[j] && a.diag[j] >= 1e-12 * a.diag[i];
                scaled = ir_cast((v * g.sc[i]) * g.sc[j], g.ctl);
                if (!(balanced && scaled > -1.0f && scaled < 0.0f))
                    atomicExch(&g.ctl->bad, int(IR_RANGE));
            }
            f.off[k] = scaled;
        }
    } else {
        r -= a.diag[i] * g.x[i];
        a.neighbours(i, [&](int j, double v) { r -= v * g.x[j]; });
    }
    f.r[i] = ir_cast(r * g.sc[i], g.ctl);
    if (r != 0.0 && f.r[i] == 0.0f) atomicExch(&g.ctl->bad, int(IR_RANGE));
    f.dx[i] = f.p[i] = f.s[i] = 0.0f;
}

// Only the two dot products enter an inner iteration. Keep the same
// pairings as block_sum without shuffling unused certificate fields.
__device__ CgSums ir_block_sum(CgSums v) {
    __shared__ double rr[BLOCK], rw[BLOCK];
    int t = threadIdx.x;
    rr[t] = v.rr;
    rw[t] = v.rw;
    __syncthreads();
    for (int d = BLOCK / 2; d > 0; d /= 2) {
        if (t < d) {
            rr[t] += rr[t + d];
            rw[t] += rw[t + d];
        }
        __syncthreads();
    }
    return {rr[t], rw[t], 0.0, 0.0};
}

// The diagonal is one. The opposite row uses exactly the same cached float.
// A masked-out earlier row owns no live edges and may have stale cache slots.
__global__ void k_ir_dots(Pressure a, Cg g, IrCg f, const int* tiles) {
    if (g.ctl->status) return;
    if (g.packed && blockIdx.x >= g.ctl->tiles) return;
    const int tile = f.id(tiles, blockIdx.x);
    const int i = tile * BLOCK + threadIdx.x;
    CgSums v{};
    if (i < a.m.P && a.active(i) && (!g.packed || g.sliver[i] != Cg::idle_row)) {
        const float r = f.r[i];
        float y = r;
        for (int k = a.m.upper_row_ptr[i] + 1; k < a.m.upper_row_ptr[i + 1]; ++k) {
            float c = f.off[k];
            if (c != 0.0f) y += c * f.r[f.id(a.m.upper_col, k)];
        }
        for (int k = a.m.lower_ptr[i]; k < a.m.lower_ptr[i + 1]; ++k) {
            int j = f.id(a.m.lower_row, k);
            if (a.active(j) && (!g.packed || g.sliver[j] != Cg::idle_row)) y += f.off[f.id(a.m.lower_slot, k)] * f.r[j];
        }
        f.w[i] = ir_cast(y, g.ctl);
        v.rr = double(r) * r;
        v.rw = double(r) * y;
    }
    CgSums total = ir_block_sum(v);
    if (!threadIdx.x) g.sums[tile] = total;
}

// A small recurrence residual ends a burst, never the solve. Keep the
// Chronopoulos-Gear scalar recurrence in FP64 like the dot products.
__global__ void k_ir_reduce(Cg g, int blocks, int cap) {
    if (g.ctl->status) return;
    CgSums v{};
    for (int k = threadIdx.x; k < blocks; k += BLOCK) v.add(g.sums[k]);
    v = ir_block_sum(v);
    if (threadIdx.x) return;
    auto& c = *g.ctl;
    if (!isfinite(v.rr) || !isfinite(v.rw)) c.bad = IR_RANGE;
    if (c.bad) { c.status = -1; return; }
    if (!c.steps) c.initial_rr = c.best_rr = v.rr;
    if (v.rr <= 1e-12 * c.initial_rr) { c.status = 1; return; }
    if (c.steps >= cap) { c.bad = IR_CAP; c.status = -1; return; }
    if (v.rr < 0.99 * c.best_rr) { c.best_rr = v.rr; c.stale = 0; }
    if (++c.stale > 8 || v.rr > 100.0 * c.initial_rr) {
        c.bad = IR_STALL; c.status = -1; return;
    }
    double beta = c.steps ? v.rr * trial_reciprocal(c.rr) : 0.0;
    double denom = c.steps ? v.rw - beta * v.rr * trial_reciprocal(c.alpha) : v.rw;
    double alpha = v.rr * trial_reciprocal(denom);
    if (!(alpha > 0.0) || !isfinite(alpha) || !isfinite(beta)) {
        c.bad = IR_STALL; c.status = -1; return;
    }
    ir_cast(alpha, &c);
    ir_cast(beta, &c);
    if (c.bad) { c.status = -1; return; }
    c.rr = v.rr;
    c.alpha = alpha;
    c.beta = beta;
    ++c.steps;
}

__global__ void k_ir_update(Pressure a, SweList cells, Cg g, IrCg f) {
    if (g.ctl->status) return;
    int i = f.index(cells, g);
    if (i < 0 || !a.active(i)) return;
    float alpha = float(g.ctl->alpha), beta = float(g.ctl->beta);
    float p = f.r[i] + beta * f.p[i];
    float s = f.w[i] + beta * f.s[i];
    f.p[i] = ir_cast(p, g.ctl);
    f.s[i] = ir_cast(s, g.ctl);
    f.dx[i] = ir_cast(f.dx[i] + alpha * p, g.ctl);
    f.r[i] = ir_cast(f.r[i] - alpha * s, g.ctl);
}

__global__ void k_ir_accumulate(Pressure a, SweList cells, Cg g, IrCg f) {
    int i = f.index(cells, g);
    if (i < 0 || !a.active(i)) return;
    f.value(g.x, i) += double(f.dx[i]) * f.value(g.sc, i);
}
