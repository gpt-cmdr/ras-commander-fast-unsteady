// MIT License — Device kernels and the host pairing loop of the hierarchy rebuild.
//
// Included by `agmg_plugin.cu` inside its anonymous namespace.
//
// A rebuild on the device gives exactly the hierarchy `build_agmg_hierarchy` gives: the same
// aggregates with the same numbers, the same patterns and source maps, and the same bits in every
// value. The split between the two sides follows from that:
//
//  - The greedy pairing depends on its own order (each pair moves its neighbors between buckets, and
//    the next row comes from the front of the lowest one), so one host thread runs it. It no longer
//    reads the matrix. The device decides beforehand everything that does not depend on the order:
//    which neighbors couple strongly, which pairs pass the quality bound, and which candidate each
//    row prefers over which other. The host receives 4 bytes per strong coupling and 8 per row.
//  - Matrix products, source maps, inverse diagonals and values are formed on the device. Sums run
//    in the order of `build_galerkin_boolean` (aggregate members, then row entries), which is
//    ascending order of the fine entry, so no result depends on the order in which threads finish.
//    The only atomics add integers.

// One row of the pairing: where its strong couplings start, how many it has, and how many rows
// couple strongly to it. A row without a negative off-diagonal has `start` = -1.
struct PairRec {
    int32_t start;
    uint16_t cnt;
    uint16_t deg;
};

// A strong coupling is `column << 4 | code`. Codes 0..12 are the place of the column among the
// candidates of its row, best first.
static constexpr int PAIR_CODE_BITS = 4;
static constexpr int PAIR_MAX_RANKED = 13;
static constexpr uint32_t PAIR_SCAN_MUTUAL = 13; // no order found; coupling strong for both rows
static constexpr uint32_t PAIR_SCAN = 14;        // no order found; strong for this row only
static constexpr uint32_t PAIR_REFUSED = 15;     // fails the quality bound; only lowers degrees
static constexpr int32_t PAIR_MAX_ROWS = int32_t{1} << (32 - PAIR_CODE_BITS);

// Flags the kernels below raise in `d_setup_flags`.
enum SetupFlag {
    SETUP_BAD_VALUE = 0,   // a fine value the host path refuses
    SETUP_NOT_M = 1,       // a positive off-diagonal or a vanishing diagonal
    SETUP_TOO_WIDE = 2,    // a row beyond the 16-bit counts
    SETUP_SCAN_ROWS = 3,   // some rows carry PAIR_SCAN codes
    SETUP_FLAGS = 4
};

// Row sum and strength threshold of every row, summed in row order as in `single_pairwise_pass`, and
// the checks of `populate_csr_diags`. `strong` is negative on rows without a negative off-diagonal.
__global__ void pair_stats_kernel(int n, double beta,
                                  const int32_t* __restrict__ row_ptr,
                                  const int32_t* __restrict__ col_idx,
                                  const double* __restrict__ val,
                                  const double* __restrict__ diag,
                                  double* __restrict__ strong,
                                  double* __restrict__ row_sum,
                                  int32_t* __restrict__ flags) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double mo = 0.0, rs = 0.0;
    bool finite = true, is_m = true;
    for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
        const double v = val[k];
        rs += v;
        if (!isfinite(v)) finite = false;
        if (col_idx[k] != i) {
            if (-v > mo) mo = -v;
            if (v > 0.0) is_m = false;
        }
    }
    const double d = diag[i];
    if (!finite || !(d > 0.0)) flags[SETUP_BAD_VALUE] = 1;
    if (!is_m || !(d > 1e-300)) flags[SETUP_NOT_M] = 1;
    strong[i] = (mo <= 0.0) ? -1.0 : beta * mo;
    row_sum[i] = (rs > 0.0) ? rs : 0.0;
}

// Strong couplings per row, and per column how many rows couple strongly to it.
__global__ void pair_count_kernel(int n,
                                  const int32_t* __restrict__ row_ptr,
                                  const int32_t* __restrict__ col_idx,
                                  const double* __restrict__ val,
                                  const double* __restrict__ strong,
                                  int32_t* __restrict__ cnt,
                                  int32_t* __restrict__ deg) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double si = strong[i];
    int c = 0;
    if (si >= 0.0) {
        for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
            const int j = col_idx[k];
            if (j == i || !(-val[k] >= si) || !(strong[j] >= 0.0)) continue;
            ++c;
            atomicAdd(&deg[j], 1);
        }
    }
    cnt[i] = c;
}

// The pair quality of `single_pairwise_pass`.
__device__ __forceinline__ double pair_quality(double ai, double aj, double si, double sj,
                                               double w) {
    const double s_harm = (si + sj > 0.0) ? (si * sj / (si + sj)) : 0.0;
    const double a_harm = (ai + aj > 0.0) ? (ai * aj / (ai + aj)) : 0.0;
    const double denom = w + s_harm;
    return (denom > 1e-300) ? (a_harm / denom) : 1e30;
}

// Whether the pairing replaces its best candidate `a` by the later candidate `b` of the same row.
__host__ __device__ __forceinline__ bool pair_replaces(int prio_b, double mu_b, double w_b,
                                                       int prio_a, double mu_a, double w_a) {
    return prio_b > prio_a ||
           (prio_b == prio_a &&
            (mu_b < mu_a - 1e-12 || (fabs(mu_b - mu_a) <= 1e-12 && w_b > w_a)));
}

// Writes the strong couplings of every row in row order, each with its place among the candidates.
//
// The pairing scans the candidates still free in row order and keeps the best so far. That rule has
// a tolerance, so it is not an order in general. For each two candidates it does name a winner. If
// the numbers of losses of the candidates are all different, the winners form one order, and the
// scan of any subset ends at its first in that order. Otherwise the host repeats the scan.
__global__ void pair_rank_kernel(int n, double mu_max,
                                 const int32_t* __restrict__ row_ptr,
                                 const int32_t* __restrict__ col_idx,
                                 const double* __restrict__ val,
                                 const double* __restrict__ diag,
                                 const double* __restrict__ row_sum,
                                 const double* __restrict__ strong,
                                 const int32_t* __restrict__ start,
                                 const int32_t* __restrict__ deg,
                                 uint32_t* __restrict__ entries,
                                 PairRec* __restrict__ rec,
                                 int32_t* __restrict__ flags) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double s = strong[i];
    if (!(s >= 0.0)) {
        rec[i] = PairRec{-1, 0, 0};
        return;
    }
    const int begin = start[i];
    const int cnt = start[i + 1] - begin;
    const int dg = deg[i];
    if (cnt > 65535 || dg > 65534) flags[SETUP_TOO_WIDE] = 1;
    rec[i] = PairRec{begin, static_cast<uint16_t>(cnt), static_cast<uint16_t>(dg)};

    double mu[PAIR_MAX_RANKED], w[PAIR_MAX_RANKED];
    int at[PAIR_MAX_RANKED], prio[PAIR_MAX_RANKED];
    int m = 0;
    int e = begin;
    for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
        const int j = col_idx[k];
        if (j == i) continue;
        const double wk = -val[k];
        if (!(wk >= s)) continue;
        const double sj = strong[j];
        if (!(sj >= 0.0)) continue;
        const double q = pair_quality(diag[i], diag[j], row_sum[i], row_sum[j], wk);
        uint32_t code = PAIR_REFUSED;
        if (!(q > mu_max)) {
            const bool mutual = wk >= sj;
            code = mutual ? PAIR_SCAN_MUTUAL : PAIR_SCAN;
            if (m < PAIR_MAX_RANKED) {
                mu[m] = q;
                w[m] = wk;
                at[m] = e;
                prio[m] = mutual ? 2 : 1;
            }
            ++m;
        }
        entries[e++] = (static_cast<uint32_t>(j) << PAIR_CODE_BITS) | code;
    }
    if (m > PAIR_MAX_RANKED) {
        flags[SETUP_SCAN_ROWS] = 1;
        return;
    }
    uint32_t places = 0;
    int losses[PAIR_MAX_RANKED];
    for (int b = 0; b < m; ++b) losses[b] = 0;
    for (int b = 1; b < m; ++b) {
        for (int a = 0; a < b; ++a) {
            if (pair_replaces(prio[b], mu[b], w[b], prio[a], mu[a], w[a])) ++losses[a];
            else ++losses[b];
        }
    }
    for (int b = 0; b < m; ++b) places |= 1u << losses[b];
    if (places != (1u << m) - 1u) {
        flags[SETUP_SCAN_ROWS] = 1;
        return;
    }
    for (int b = 0; b < m; ++b) {
        entries[at[b]] = (entries[at[b]] & ~((1u << PAIR_CODE_BITS) - 1u)) |
                         static_cast<uint32_t>(losses[b]);
    }
}

// Quality and weight of every strong coupling, for the rows the host has to scan.
__global__ void pair_scan_values_kernel(int n,
                                        const int32_t* __restrict__ row_ptr,
                                        const int32_t* __restrict__ col_idx,
                                        const double* __restrict__ val,
                                        const double* __restrict__ diag,
                                        const double* __restrict__ row_sum,
                                        const double* __restrict__ strong,
                                        const int32_t* __restrict__ start,
                                        double* __restrict__ mu_w) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !(strong[i] >= 0.0)) return;
    int e = start[i];
    for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
        const int j = col_idx[k];
        const double w = -val[k];
        if (j == i || !(w >= strong[i]) || !(strong[j] >= 0.0)) continue;
        mu_w[2 * e] = pair_quality(diag[i], diag[j], row_sum[i], row_sum[j], w);
        mu_w[2 * e + 1] = w;
        ++e;
    }
}

// State of one row in the host pairing.
struct PairNode {
    int32_t prev, next; // neighbors in the bucket of rows with this `deg`
    int32_t start;
    uint16_t cnt;
    uint16_t deg;       // PAIR_TAKEN once the row has its aggregate
};
static constexpr uint16_t PAIR_TAKEN = 0xFFFF;

// The greedy loop of `single_pairwise_pass` on the device's lists. `mu_w` is needed only when some
// rows carry PAIR_SCAN codes. Writes the pair number of every row (-1 without one) to `agg` and
// returns how many there are.
static int32_t pair_rows_from_lists(int32_t n, const PairRec* rec, const uint32_t* entries,
                                    const double* mu_w, std::vector<PairNode>& nodes,
                                    int32_t* agg) {
    if (nodes.size() < static_cast<size_t>(n)) nodes.resize(static_cast<size_t>(n));
    PairNode* const row = nodes.data();
    int32_t max_deg = 0;
    std::vector<int32_t> head(64, -1);
    for (int32_t i = n - 1; i >= 0; --i) {
        const PairRec r = rec[i];
        if (r.start < 0) {
            row[i] = PairNode{-1, -1, 0, 0, PAIR_TAKEN};
            agg[i] = -1;
            continue;
        }
        const int32_t d = r.deg;
        if (d > max_deg) {
            max_deg = d;
            if (static_cast<size_t>(d) >= head.size()) head.resize(static_cast<size_t>(d) * 2, -1);
        }
        const int32_t h = head[d];
        row[i] = PairNode{-1, h, r.start, r.cnt, r.deg};
        if (h >= 0) row[h].prev = i;
        head[d] = i;
    }

    int32_t* const first = head.data();
    int32_t n_agg = 0, low = 0;
    auto remove = [&](int32_t u) {
        const int32_t p = row[u].prev, nx = row[u].next;
        if (p >= 0) row[p].next = nx;
        else first[row[u].deg] = nx;
        if (nx >= 0) row[nx].prev = p;
    };
    // Row `u` has its aggregate: every free row it couples to loses one, and moves to the front of
    // the next lower bucket.
    auto release_neighbors = [&](int32_t u) {
        const uint32_t* e = entries + row[u].start;
        for (const uint32_t* const end = e + row[u].cnt; e < end; ++e) {
            const int32_t v = static_cast<int32_t>(*e >> PAIR_CODE_BITS);
            const uint16_t d = row[v].deg;
            if (d == PAIR_TAKEN || d == 0) continue;
            remove(v);
            const int32_t h = first[d - 1];
            row[v].deg = static_cast<uint16_t>(d - 1);
            row[v].prev = -1;
            row[v].next = h;
            if (h >= 0) row[h].prev = v;
            first[d - 1] = v;
            if (d - 1 < low) low = d - 1;
        }
    };

    while (true) {
        while (low <= max_deg && first[low] < 0) ++low;
        if (low > max_deg) break;
        const int32_t i = first[low];
        remove(i);

        const uint32_t* const e0 = entries + row[i].start;
        const int32_t cnt = row[i].cnt;
        int32_t best = -1;
        uint32_t best_code = PAIR_SCAN_MUTUAL;
        int best_prio = 0;
        double best_mu = 1e30, best_w = -1.0;
        for (int32_t c = 0; c < cnt; ++c) {
            const uint32_t code = e0[c] & ((1u << PAIR_CODE_BITS) - 1u);
            const int32_t j = static_cast<int32_t>(e0[c] >> PAIR_CODE_BITS);
            if (code == PAIR_REFUSED || row[j].deg == PAIR_TAKEN) continue;
            if (code < PAIR_SCAN_MUTUAL) {
                if (code < best_code) {
                    best_code = code;
                    best = j;
                }
                continue;
            }
            const double* const q = mu_w + 2 * (static_cast<size_t>(row[i].start) + c);
            const int prio = (code == PAIR_SCAN_MUTUAL) ? 2 : 1;
            if (pair_replaces(prio, q[0], q[1], best_prio, best_mu, best_w)) {
                best_prio = prio;
                best_mu = q[0];
                best_w = q[1];
                best = j;
            }
        }

        row[i].deg = PAIR_TAKEN;
        agg[i] = n_agg;
        if (best >= 0) {
            remove(best);
            row[best].deg = PAIR_TAKEN;
            agg[best] = n_agg;
            release_neighbors(i);
            release_neighbors(best);
        } else {
            release_neighbors(i);
        }
        ++n_agg;
    }
    return n_agg;
}

// ---- Exclusive prefix sum over int32 counts -----------------------------------------------------

static constexpr int SCAN_CHUNK = 256;

__global__ void scan_chunk_sums_kernel(int n, const int32_t* __restrict__ in,
                                       int32_t* __restrict__ sums) {
    __shared__ int32_t warp_sum[SCAN_CHUNK / 32];
    const int i = blockIdx.x * SCAN_CHUNK + threadIdx.x;
    int32_t v = (i < n) ? in[i] : 0;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) warp_sum[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t t = 0;
        for (int w = 0; w < SCAN_CHUNK / 32; ++w) t += warp_sum[w];
        sums[blockIdx.x] = t;
    }
}

// out[i] = offsets[chunk] + in[chunk start .. i); `in` may be `out`.
__global__ void scan_chunks_kernel(int n, const int32_t* in, const int32_t* offsets, int32_t* out) {
    __shared__ int32_t a[2][SCAN_CHUNK];
    const int t = threadIdx.x;
    const int i = blockIdx.x * SCAN_CHUNK + t;
    a[0][t] = (t > 0 && i - 1 < n) ? in[i - 1] : 0;
    __syncthreads();
    int src = 0;
    for (int o = 1; o < SCAN_CHUNK; o <<= 1) {
        a[1 - src][t] = a[src][t] + ((t >= o) ? a[src][t - o] : 0);
        src = 1 - src;
        __syncthreads();
    }
    if (i < n) out[i] = a[src][t] + (offsets ? offsets[blockIdx.x] : 0);
}

// ---- Aggregate lists and coarse products ----------------------------------------------------------

__global__ void count_members_kernel(int n, const int32_t* __restrict__ agg,
                                     int32_t* __restrict__ cnt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && agg[i] >= 0) atomicAdd(&cnt[agg[i]], 1);
}

// Members land in any order here; `sort_members_kernel` puts them in ascending order.
__global__ void place_members_kernel(int n, const int32_t* __restrict__ agg,
                                     const int32_t* __restrict__ agg_ptr,
                                     int32_t* __restrict__ cursor,
                                     int32_t* __restrict__ members) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || agg[i] < 0) return;
    members[agg_ptr[agg[i]] + atomicAdd(&cursor[agg[i]], 1)] = i;
}

// Fine entries of a coarse row that the kernels below keep in thread-local arrays. A longer row
// works in ROOM_WORDS 8-byte words of `room` per entry.
static constexpr int PRODUCT_LOCAL = 40;
static constexpr int ROOM_WORDS = 2;

// Sorts each member list and gives the words of `room` its coarse row needs (0 for most).
__global__ void sort_members_kernel(int n_c, const int32_t* __restrict__ agg_ptr,
                                    const int32_t* __restrict__ row_ptr,
                                    int32_t* __restrict__ members,
                                    int32_t* __restrict__ room,
                                    int32_t* __restrict__ flags) {
    const int I = blockIdx.x * blockDim.x + threadIdx.x;
    if (I >= n_c) return;
    const int b = agg_ptr[I], e = agg_ptr[I + 1];
    for (int p = b + 1; p < e; ++p) {
        const int32_t m = members[p];
        int q = p;
        for (; q > b && members[q - 1] > m; --q) members[q] = members[q - 1];
        members[q] = m;
    }
    int len = 0;
    for (int p = b; p < e; ++p) len += row_ptr[members[p] + 1] - row_ptr[members[p]];
    if (len > 65535) flags[SETUP_TOO_WIDE] = 1;
    room[I] = (len > PRODUCT_LOCAL) ? ROOM_WORDS * len : 0;
}

// The matrix a product reads and the aggregates it adds over.
struct ProductIn {
    const int32_t* agg_ptr;
    const int32_t* members;
    const int32_t* row_ptr;
    const int32_t* col_idx;
    const int32_t* agg;
};

// Place of column `J` among the `u` columns met so far, or a new one at the end. `fresh` says which.
__device__ __forceinline__ int column_slot(uint32_t* cols, int& u, uint32_t J, bool& fresh) {
    int s = 0;
    while (s < u && cols[s] != J) ++s;
    fresh = s == u;
    if (fresh) cols[u++] = J;
    return s;
}

// The slots in ascending order of their columns.
__device__ __forceinline__ void order_columns(const uint32_t* cols, int u, uint16_t* order) {
    for (int a = 0; a < u; ++a) {
        int q = a;
        for (; q > 0 && cols[order[q - 1]] > cols[a]; --q) order[q] = order[q - 1];
        order[q] = static_cast<uint16_t>(a);
    }
}

// Columns of coarse row `I` in the order they are met, with the sum behind each. The visit is that of
// `build_galerkin_boolean`: members ascending, then the entries of the row.
__device__ __forceinline__ int sum_row(const ProductIn& A, int I, const double* val, uint32_t* cols,
                                       double* sum) {
    int u = 0;
    for (int p = A.agg_ptr[I]; p < A.agg_ptr[I + 1]; ++p) {
        const int i = A.members[p];
        for (int k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
            const int J = A.agg[A.col_idx[k]];
            if (J < 0) continue;
            bool fresh;
            const int s = column_slot(cols, u, static_cast<uint32_t>(J), fresh);
            if (fresh) sum[s] = val[k];
            else sum[s] += val[k];
        }
    }
    return u;
}

// Entries per row of the half-way matrix between two pairings. An off-diagonal entry that adds up
// to zero is left out, as `build_galerkin_boolean` does without a source map.
__global__ void half_count_kernel(int n_c, ProductIn A, const double* __restrict__ val,
                                  const int32_t* __restrict__ room_ptr, uint64_t* room,
                                  int32_t* __restrict__ row_cnt) {
    const int I = blockIdx.x * blockDim.x + threadIdx.x;
    if (I >= n_c) return;
    double l_sum[PRODUCT_LOCAL];
    uint32_t l_cols[PRODUCT_LOCAL];
    const int len = (room_ptr[I + 1] - room_ptr[I]) / ROOM_WORDS;
    double* sum = len ? reinterpret_cast<double*>(room + room_ptr[I]) : l_sum;
    uint32_t* cols = len ? reinterpret_cast<uint32_t*>(room + room_ptr[I] + len) : l_cols;
    const int u = sum_row(A, I, val, cols, sum);
    int kept = 0;
    for (int s = 0; s < u; ++s) kept += (cols[s] == static_cast<uint32_t>(I) || sum[s] != 0.0);
    row_cnt[I] = kept;
}

// Pattern, values and diagonal of the half-way matrix.
__global__ void half_values_kernel(int n_c, ProductIn A, const double* __restrict__ val,
                                   const int32_t* __restrict__ room_ptr, uint64_t* room,
                                   const int32_t* __restrict__ c_row_ptr,
                                   int32_t* __restrict__ c_col_idx,
                                   double* __restrict__ c_val,
                                   double* __restrict__ c_diag) {
    const int I = blockIdx.x * blockDim.x + threadIdx.x;
    if (I >= n_c) return;
    double l_sum[PRODUCT_LOCAL];
    uint32_t l_cols[PRODUCT_LOCAL];
    uint16_t l_order[PRODUCT_LOCAL];
    const int len = (room_ptr[I + 1] - room_ptr[I]) / ROOM_WORDS;
    double* sum = len ? reinterpret_cast<double*>(room + room_ptr[I]) : l_sum;
    uint32_t* cols = len ? reinterpret_cast<uint32_t*>(room + room_ptr[I] + len) : l_cols;
    uint16_t* order = len ? reinterpret_cast<uint16_t*>(cols + len) : l_order;
    const int u = sum_row(A, I, val, cols, sum);
    order_columns(cols, u, order);
    int at = c_row_ptr[I];
    double d = 1.0;
    for (int a = 0; a < u; ++a) {
        const int s = order[a];
        if (cols[s] == static_cast<uint32_t>(I)) d = sum[s];
        else if (sum[s] == 0.0) continue;
        c_col_idx[at] = static_cast<int32_t>(cols[s]);
        c_val[at] = sum[s];
        ++at;
    }
    c_diag[I] = d;
}

// Entries of every row of the next level, and the fine entries behind them.
__global__ void map_count_kernel(int n_c, ProductIn A,
                                 const int32_t* __restrict__ room_ptr, uint64_t* room,
                                 int32_t* __restrict__ row_cnt, int32_t* __restrict__ src_cnt) {
    const int I = blockIdx.x * blockDim.x + threadIdx.x;
    if (I >= n_c) return;
    uint32_t l_cols[PRODUCT_LOCAL];
    uint32_t* cols = (room_ptr[I + 1] > room_ptr[I])
                         ? reinterpret_cast<uint32_t*>(room + room_ptr[I]) : l_cols;
    int u = 0, m = 0;
    for (int p = A.agg_ptr[I]; p < A.agg_ptr[I + 1]; ++p) {
        const int i = A.members[p];
        for (int k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
            const int J = A.agg[A.col_idx[k]];
            if (J < 0) continue;
            bool fresh;
            column_slot(cols, u, static_cast<uint32_t>(J), fresh);
            ++m;
        }
    }
    row_cnt[I] = u;
    src_cnt[I] = m;
}

// The next level: its pattern, diagonal positions and source map. `refresh_coarse_galerkin_kernel`
// computes the values from the map, now and at every later refresh.
__global__ void map_fill_kernel(int n_c, ProductIn A,
                                const int32_t* __restrict__ room_ptr, uint64_t* room,
                                const int32_t* __restrict__ c_row_ptr,
                                const int32_t* __restrict__ c_src_begin,
                                int32_t* __restrict__ c_col_idx,
                                int32_t* __restrict__ c_diag_pos,
                                int32_t* __restrict__ src_ptr,
                                int32_t* __restrict__ src_idx) {
    const int I = blockIdx.x * blockDim.x + threadIdx.x;
    if (I >= n_c) return;
    uint32_t l_cols[PRODUCT_LOCAL], l_entry[PRODUCT_LOCAL];
    uint16_t l_order[PRODUCT_LOCAL], l_slot[PRODUCT_LOCAL], l_count[PRODUCT_LOCAL];
    const int len = (room_ptr[I + 1] - room_ptr[I]) / ROOM_WORDS;
    uint32_t* cols = len ? reinterpret_cast<uint32_t*>(room + room_ptr[I]) : l_cols;
    uint32_t* entry = len ? cols + len : l_entry;
    uint16_t* order = len ? reinterpret_cast<uint16_t*>(entry + len) : l_order;
    uint16_t* slot = len ? order + len : l_slot;
    uint16_t* count = len ? slot + len : l_count; // entries of a slot, then its next free place
    int u = 0, m = 0;
    for (int p = A.agg_ptr[I]; p < A.agg_ptr[I + 1]; ++p) {
        const int i = A.members[p];
        for (int k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
            const int J = A.agg[A.col_idx[k]];
            if (J < 0) continue;
            bool fresh;
            const int s = column_slot(cols, u, static_cast<uint32_t>(J), fresh);
            count[s] = fresh ? 1 : count[s] + 1;
            slot[m] = static_cast<uint16_t>(s);
            entry[m++] = static_cast<uint32_t>(k);
        }
    }
    order_columns(cols, u, order);
    const int base = c_src_begin[I];
    int at = c_row_ptr[I], placed = 0;
    int32_t dpos = at;
    for (int a = 0; a < u; ++a, ++at) {
        const int s = order[a];
        const int c = count[s];
        if (cols[s] == static_cast<uint32_t>(I)) dpos = at;
        c_col_idx[at] = static_cast<int32_t>(cols[s]);
        count[s] = static_cast<uint16_t>(placed);
        placed += c;
        src_ptr[at + 1] = base + placed;
    }
    c_diag_pos[I] = dpos;
    // Entries were met in ascending order, and each column keeps that order.
    for (int e = 0; e < m; ++e) src_idx[base + count[slot[e]]++] = static_cast<int32_t>(entry[e]);
}

// agg2[agg1[i]], in place.
__global__ void compose_aggregates_kernel(int n, const int32_t* __restrict__ agg2,
                                          int32_t* __restrict__ agg) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && agg[i] >= 0) agg[i] = agg2[agg[i]];
}
