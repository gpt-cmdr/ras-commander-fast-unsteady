/*
 * MIT License — Exact host factor of a partial-grid system for the VRAM diffusion-wave engine.
 *
 * Free of CUDA, so it is tested on its own (`test_pg_host_cholesky.cpp`).
 *
 * `PgHostCholesky` factors `A = L L^T` of a compact partial-grid system (SPD, upper CSR with the
 * diagonal first), in envelope storage under a reverse Cuthill-McKee order of each connected
 * component, components in order of their lowest row. It backs the Tier 3 AGMG solve of
 * `solve_pg_linear` (`dw_vram_engine.cu`) when that solve misses its relative tolerance: a local
 * grid of a nearly dry mesh can hold many uncoupled dry rows next to clusters of cells joined by
 * face conductances some 1e8 times their storage, whose near-null modes the Krylov iteration
 * resolves slowly in any preconditioner precision, while a direct factorization (as the CPU
 * engines use for every pressure solve) is exact to rounding. The order and all arithmetic are
 * fixed, so the result is deterministic.
 */

#ifndef FAST_UNSTEADY_PG_HOST_CHOLESKY_H
#define FAST_UNSTEADY_PG_HOST_CHOLESKY_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace fu_pg {

// Most envelope entries (doubles) the exact partial-grid fallback factors: 256 MiB of factor.
static constexpr int64_t PG_HOST_CHOLESKY_MAX_ENTRIES = int64_t{32} << 20;

struct PgHostCholesky {
    int32_t n = 0;
    std::vector<int32_t> perm;  // new row -> compact row
    std::vector<int32_t> first; // first column of each new row's envelope
    std::vector<int64_t> start; // offset of each new row's envelope (columns first..row)
    std::vector<double> l;
    std::vector<double> work;

    // Returns false, with `why`, when the matrix is not positive definite or its envelope
    // exceeds `max_entries`.
    bool factor(int32_t len, const std::vector<int32_t>& rp, const std::vector<int32_t>& ci,
                const std::vector<double>& val, int64_t max_entries, std::string& why) {
        n = 0;
        if (len <= 0 || static_cast<int32_t>(rp.size()) != len + 1) {
            why = "invalid partial grid system";
            return false;
        }
        // Symmetric adjacency without the diagonal.
        std::vector<int32_t> deg(static_cast<size_t>(len), 0);
        for (int32_t r = 0; r < len; ++r) {
            for (int32_t k = rp[r]; k < rp[r + 1]; ++k) {
                const int32_t c = ci[k];
                if (c != r) {
                    ++deg[r];
                    ++deg[c];
                }
            }
        }
        std::vector<int32_t> adj_ptr(static_cast<size_t>(len) + 1, 0);
        for (int32_t r = 0; r < len; ++r) adj_ptr[r + 1] = adj_ptr[r] + deg[r];
        std::vector<int32_t> adj(static_cast<size_t>(adj_ptr[len]));
        std::vector<int32_t> fill(adj_ptr.begin(), adj_ptr.end() - 1);
        for (int32_t r = 0; r < len; ++r) {
            for (int32_t k = rp[r]; k < rp[r + 1]; ++k) {
                const int32_t c = ci[k];
                if (c != r) {
                    adj[fill[r]++] = c;
                    adj[fill[c]++] = r;
                }
            }
        }
        // Neighbors by rising degree, then index: the Cuthill-McKee visiting order.
        for (int32_t r = 0; r < len; ++r) {
            std::sort(adj.begin() + adj_ptr[r], adj.begin() + adj_ptr[r + 1], [&](int32_t a, int32_t b) {
                return deg[a] != deg[b] ? deg[a] < deg[b] : a < b;
            });
        }
        perm.clear();
        perm.reserve(static_cast<size_t>(len));
        std::vector<uint8_t> seen(static_cast<size_t>(len), 0);
        std::vector<int32_t> lvl(static_cast<size_t>(len), -1);
        auto bfs = [&](int32_t root, std::vector<int32_t>& order) {
            // Breadth-first order of `root`'s component, marked in `seen`.
            order.clear();
            order.push_back(root);
            seen[root] = 1;
            for (size_t h = 0; h < order.size(); ++h) {
                const int32_t u = order[h];
                for (int32_t k = adj_ptr[u]; k < adj_ptr[u + 1]; ++k) {
                    const int32_t v = adj[k];
                    if (!seen[v]) {
                        seen[v] = 1;
                        order.push_back(v);
                    }
                }
            }
        };
        std::vector<int32_t> order;
        for (int32_t s = 0; s < len; ++s) {
            if (seen[s]) continue;
            // A pseudo-peripheral start: the lowest-degree row of the last level of a breadth-first
            // search from the component's lowest row.
            bfs(s, order);
            int32_t root = s;
            if (order.size() > 1) {
                // Levels by a pass over `order` (it is already breadth-first).
                lvl[s] = 0;
                int32_t last = 0;
                for (const int32_t u : order) {
                    for (int32_t k = adj_ptr[u]; k < adj_ptr[u + 1]; ++k) {
                        const int32_t v = adj[k];
                        if (lvl[v] < 0) lvl[v] = lvl[u] + 1;
                    }
                    last = std::max(last, lvl[u]);
                }
                root = -1;
                for (const int32_t u : order) {
                    if (lvl[u] == last && (root < 0 || deg[u] < deg[root] || (deg[u] == deg[root] && u < root))) {
                        root = u;
                    }
                }
                for (const int32_t u : order) seen[u] = 0;
                bfs(root, order);
            }
            perm.insert(perm.end(), order.rbegin(), order.rend());
        }
        std::vector<int32_t> iperm(static_cast<size_t>(len));
        for (int32_t i = 0; i < len; ++i) iperm[perm[i]] = i;
        first.assign(static_cast<size_t>(len), 0);
        start.assign(static_cast<size_t>(len) + 1, 0);
        for (int32_t i = 0; i < len; ++i) {
            const int32_t o = perm[i];
            int32_t f = i;
            for (int32_t k = adj_ptr[o]; k < adj_ptr[o + 1]; ++k) f = std::min(f, iperm[adj[k]]);
            first[i] = f;
            start[i + 1] = start[i] + (i - f + 1);
        }
        if (start[len] > max_entries) {
            why = "partial grid envelope of " + std::to_string(start[len]) + " entries exceeds the host factor limit";
            return false;
        }
        l.assign(static_cast<size_t>(start[len]), 0.0);
        for (int32_t r = 0; r < len; ++r) {
            for (int32_t k = rp[r]; k < rp[r + 1]; ++k) {
                const int32_t a = iperm[r], b = iperm[ci[k]];
                const int32_t row = std::max(a, b), col = std::min(a, b);
                l[static_cast<size_t>(start[row] + (col - first[row]))] = val[k];
            }
        }
        for (int32_t i = 0; i < len; ++i) {
            double* li = &l[static_cast<size_t>(start[i])];
            const int32_t fi = first[i];
            for (int32_t j = fi; j < i; ++j) {
                const double* lj = &l[static_cast<size_t>(start[j])];
                const int32_t k0 = std::max(fi, first[j]);
                double s = li[j - fi];
                for (int32_t k = k0; k < j; ++k) s -= li[k - fi] * lj[k - first[j]];
                li[j - fi] = s / lj[j - first[j]];
            }
            double d = li[i - fi];
            for (int32_t k = fi; k < i; ++k) d -= li[k - fi] * li[k - fi];
            if (!(d > 0.0) || !std::isfinite(d)) {
                why = "partial grid matrix is not positive definite (host pivot " + std::to_string(d) + ")";
                return false;
            }
            li[i - fi] = std::sqrt(d);
        }
        n = len;
        return true;
    }

    // x = A^-1 b on the compact rows.
    void solve(const double* b, double* x) {
        work.resize(static_cast<size_t>(n));
        for (int32_t i = 0; i < n; ++i) {
            const double* li = &l[static_cast<size_t>(start[i])];
            const int32_t fi = first[i];
            double s = b[perm[i]];
            for (int32_t k = fi; k < i; ++k) s -= li[k - fi] * work[k];
            work[i] = s / li[i - fi];
        }
        for (int32_t i = n - 1; i >= 0; --i) {
            const double* li = &l[static_cast<size_t>(start[i])];
            const int32_t fi = first[i];
            const double xi = work[i] / li[i - fi];
            work[i] = xi;
            for (int32_t k = fi; k < i; ++k) work[k] -= li[k - fi] * xi;
        }
        for (int32_t i = 0; i < n; ++i) x[perm[i]] = work[i];
    }
};

}  // namespace fu_pg

#endif  // FAST_UNSTEADY_PG_HOST_CHOLESKY_H
