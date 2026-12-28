// Included inside swe_vram_engine.cu's anonymous namespace, compiled with -fmad=false.
// The upper pattern fixes native accumulation order. Only the diagonal is per cell.
// Face weights stay at their source. A pair with multiple faces is accumulated in
// the lower-ID owner's ring order, identically from either end of the pair.
struct Pressure {
    DevMesh m;
    const double *weight, *known, *prev, *frozen, *rain;
    const uint8_t *face_mask, *selected;
    const FuGpuSweBoundaryFace* bnd;
    const int *entries;
    int nb;
    double seconds;
    double *target, *hyd, *diag, *rhs, *inv;
    uint8_t* cand;

    __device__ bool active(int i) const { return !selected || selected[i]; }
    __device__ bool open(int f) const { return !face_mask || face_mask[f]; }

    __device__ double edge(int owner, int slot) const {
        int f = m.slot_face[slot];
        if (f >= 0) return open(f) ? 0.0 - weight[f] : 0.0;
        double v = 0.0;
        if (f == -2) {
            for (int k = m.ring_ptr[owner]; k < m.ring_ptr[owner + 1]; ++k) {
                int j = m.ring_face[k];
                if (m.face_slot[j] == slot && open(j)) v -= weight[j];
            }
        }
        return v;
    }

    template <class Fn>
    __device__ void neighbours(int i, Fn fn) const {
        for (int k = m.upper_row_ptr[i] + 1; k < m.upper_row_ptr[i + 1]; ++k) {
            double a = edge(i, k);
            if (a != 0.0) fn(m.upper_col[k], a);
        }
        for (int k = m.lower_ptr[i]; k < m.lower_ptr[i + 1]; ++k) {
            int j = m.lower_row[k];
            double a = edge(j, m.lower_slot[k]);
            if (a != 0.0) fn(j, a);
        }
    }

    __device__ void prepare(int i) const {
        double t, slope;
        storage_of(m, i, prev[i], t, slope);
        double diagonal = 0.0;
        bool boundary = false;
        for (int k = m.ring_ptr[i]; k < m.ring_ptr[i + 1]; ++k) {
            int f = m.ring_face[k], sign;
            if (boundary_cell(m, f, sign) >= 0) { boundary = true; continue; }
            double orient = static_cast<double>(m.ring_orient[k]);
            if (open(f)) {
                t -= orient * known[f];
                diagonal += weight[f];
            } else {
                t -= (orient * frozen[f]) * seconds;
            }
        }
        // Stable host ordering retains boundary-line order within a row. Apply rain last.
        if (boundary && nb) {
            int lo = 0, hi = nb;
            while (lo < hi) {
                int mid = lo + (hi - lo) / 2;
                if (bnd[entries[mid]].cell < i) lo = mid + 1;
                else hi = mid;
            }
            for (int k = lo; k < nb; ++k) {
                const auto& b = bnd[entries[k]];
                if (b.cell != i) break;
                if (!open(b.face)) continue;
                double sign = static_cast<double>(b.outward_sign);
                if (b.kind == FU_GPU_SWE_BC_STAGE) {
                    diagonal += weight[b.face];
                    t = (t - sign * known[b.face]) + weight[b.face] * b.elevation;
                } else {
                    t -= (sign * b.discharge) * seconds;
                }
            }
        }
        if (rain) t += rain[i];
        target[i] = t;
        hyd[i] = diagonal;
    }
};

// Only the legacy solver and AMG fallback consume an assembled matrix.
__global__ void k_materialize(Pressure a, double* values) {
    int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= a.m.P) return;
    int d = a.m.upper_row_ptr[i];
    bool live = a.active(i);
    values[d] = live ? a.diag[i] : 1.0;
    for (int k = d + 1; k < a.m.upper_row_ptr[i + 1]; ++k)
        values[k] = live ? a.edge(i, k) : 0.0;
    if (!live) {
        a.rhs[i] = 0.0;
        if (a.inv) a.inv[i] = 1.0;
        if (a.cand) a.cand[i] = 0;
    }
}
