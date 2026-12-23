/*
 * MIT License — Tests of the exact host partial-grid factor (`pg_host_cholesky.h`, no CUDA needed).
 */

#include "pg_host_cholesky.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <utility>
#include <vector>

using fu_pg::PG_HOST_CHOLESKY_MAX_ENTRIES;
using fu_pg::PgHostCholesky;

static int g_failures = 0;

static void check(bool pass, const std::string& what) {
    std::printf("  [%s] %s\n", pass ? "PASS" : "FAIL", what.c_str());
    if (!pass) ++g_failures;
}

// A symmetric system built from storage on the diagonal and conductances between rows, stored as
// the engine stores a partial grid: upper CSR, diagonal first, then the upper columns ascending.
struct System {
    int32_t n = 0;
    std::vector<double> storage;
    std::map<std::pair<int32_t, int32_t>, double> conductance;  // (low, high) -> k > 0

    void link(int32_t a, int32_t b, double k) {
        if (a > b) std::swap(a, b);
        conductance[{a, b}] += k;
    }
    void upper(std::vector<int32_t>& rp, std::vector<int32_t>& ci, std::vector<double>& val) const {
        std::vector<double> diag(storage);
        std::vector<std::vector<std::pair<int32_t, double>>> rows(static_cast<size_t>(n));
        for (const auto& e : conductance) {
            diag[e.first.first] += e.second;
            diag[e.first.second] += e.second;
            rows[e.first.first].push_back({e.first.second, -e.second});
        }
        rp.assign(1, 0);
        ci.clear();
        val.clear();
        for (int32_t r = 0; r < n; ++r) {
            ci.push_back(r);
            val.push_back(diag[r]);
            for (const auto& c : rows[r]) {  // the map gives ascending columns
                ci.push_back(c.first);
                val.push_back(c.second);
            }
            rp.push_back(static_cast<int32_t>(ci.size()));
        }
    }
    std::vector<double> apply(const std::vector<double>& x) const {
        std::vector<double> y(static_cast<size_t>(n));
        for (int32_t r = 0; r < n; ++r) y[r] = storage[r] * x[r];
        for (const auto& e : conductance) {
            const int32_t a = e.first.first, b = e.first.second;
            const double q = e.second * (x[a] - x[b]);
            y[a] += q;
            y[b] -= q;
        }
        return y;
    }
};

static uint64_t g_lcg = 0x2545F4914F6CDD1DULL;
static double unit() {  // deterministic, in [0, 1)
    g_lcg = g_lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(g_lcg >> 11) * (1.0 / 9007199254740992.0);
}

static double rel_residual(const System& s, const std::vector<double>& b, const std::vector<double>& x) {
    const std::vector<double> ax = s.apply(x);
    double rr = 0.0, bb = 0.0;
    for (int32_t i = 0; i < s.n; ++i) {
        rr += (b[i] - ax[i]) * (b[i] - ax[i]);
        bb += b[i] * b[i];
    }
    return std::sqrt(rr / bb);
}

// Normwise backward error ||b - A x|| / (||A|| ||x|| + ||b||) in the infinity norm: what a
// backward-stable direct solve guarantees (a small multiple of the unit roundoff). The relative
// residual ||b - A x|| / ||b|| can be far larger when the conductances dwarf the storage: about
// eps ||A|| ||x|| / ||b||, which no binary64 solve, direct or Krylov, gets below for every such
// system.
static double backward_error(const System& s, const std::vector<double>& b, const std::vector<double>& x) {
    const std::vector<double> ax = s.apply(x);
    std::vector<double> row_abs(s.storage);
    for (const auto& e : s.conductance) {
        row_abs[e.first.first] += 2.0 * e.second;
        row_abs[e.first.second] += 2.0 * e.second;
    }
    double r = 0.0, a = 0.0, xn = 0.0, bn = 0.0;
    for (int32_t i = 0; i < s.n; ++i) {
        r = std::max(r, std::fabs(b[i] - ax[i]));
        a = std::max(a, row_abs[i]);
        xn = std::max(xn, std::fabs(x[i]));
        bn = std::max(bn, std::fabs(b[i]));
    }
    return r / (a * xn + bn);
}

// A local grid like the one Kalamazoo p44's warm-up gave the AGMG solver: mostly uncoupled dry
// rows whose storage spans eleven decades, next to floating clusters (no storage-free path to a
// fixed stage) of cells joined by conductances 1e8 times their storage, rows shuffled.
static System kalamazoo_like(int32_t singletons, int32_t clusters, int32_t side) {
    System s;
    s.n = singletons + clusters * side * side;
    std::vector<int32_t> slot(static_cast<size_t>(s.n));
    for (int32_t i = 0; i < s.n; ++i) slot[i] = i;
    for (int32_t i = s.n - 1; i > 0; --i) std::swap(slot[i], slot[static_cast<int32_t>(unit() * (i + 1))]);
    s.storage.assign(static_cast<size_t>(s.n), 0.0);
    int32_t next = 0;
    for (int32_t i = 0; i < singletons; ++i) s.storage[slot[next++]] = 0.54 * std::pow(10.0, 11.5 * unit());
    for (int32_t c = 0; c < clusters; ++c) {
        const int32_t base = next;
        for (int32_t j = 0; j < side * side; ++j) s.storage[slot[next++]] = 4.0e2 + 2.0e2 * unit();
        for (int32_t y = 0; y < side; ++y) {
            for (int32_t x = 0; x < side; ++x) {
                const int32_t a = slot[base + y * side + x];
                if (x + 1 < side) s.link(a, slot[base + y * side + x + 1], 6.0e10 * (0.5 + unit()));
                if (y + 1 < side) s.link(a, slot[base + (y + 1) * side + x], 6.0e10 * (0.5 + unit()));
            }
        }
    }
    return s;
}

int main() {
    std::printf("=== exact host partial-grid factor ===\n");

    {
        System s = kalamazoo_like(2000, 12, 12);
        std::vector<int32_t> rp, ci;
        std::vector<double> val;
        s.upper(rp, ci, val);
        std::vector<double> b(static_cast<size_t>(s.n));
        for (double& v : b) v = 2.0 * unit() - 1.0;
        PgHostCholesky f;
        std::string why;
        const bool ok = f.factor(s.n, rp, ci, val, PG_HOST_CHOLESKY_MAX_ENTRIES, why);
        check(ok, "a Kalamazoo-like grid (2,000 dry rows, 12 floating 12x12 clusters) factors" +
                      (ok ? std::string() : ": " + why));
        std::vector<double> x(static_cast<size_t>(s.n), 0.0);
        if (ok) f.solve(b.data(), x.data());
        const double eta = backward_error(s, b, x);
        std::printf("    backward error %.3e, relative residual %.3e, envelope %lld entries for %d rows\n", eta,
                    rel_residual(s, b, x), static_cast<long long>(ok ? f.start[s.n] : -1), s.n);
        check(eta < 1e-15, "its solve is backward stable (normwise backward error below 1e-15)");
        // Each 12x12 cluster in reverse Cuthill-McKee order has a bandwidth of about 12.
        check(ok && f.start[s.n] <= 2000 + 12 * 144 * 14, "the shuffled clusters keep a narrow envelope");

        PgHostCholesky g;
        std::vector<double> x2(static_cast<size_t>(s.n), 0.0);
        if (g.factor(s.n, rp, ci, val, PG_HOST_CHOLESKY_MAX_ENTRIES, why)) g.solve(b.data(), x2.data());
        bool same = true;
        for (int32_t i = 0; i < s.n; ++i) same = same && x[i] == x2[i];
        check(same, "a second factor and solve give the same bits");

        // The factor serves later solves of the same matrix.
        std::vector<double> b3(static_cast<size_t>(s.n));
        for (double& v : b3) v = 2.0 * unit() - 1.0;
        std::vector<double> x3(static_cast<size_t>(s.n), 0.0);
        if (ok) f.solve(b3.data(), x3.data());
        check(backward_error(s, b3, x3) < 1e-15, "a kept factor solves a new right-hand side");
    }

    {
        // A chain of 500 rows with storage only at one end: a stiff one-dimensional problem.
        System s;
        s.n = 500;
        s.storage.assign(500, 0.0);
        s.storage[0] = 1.0;
        for (int32_t i = 0; i + 1 < 500; ++i) s.link(i, i + 1, 1.0e3);
        std::vector<int32_t> rp, ci;
        std::vector<double> val;
        s.upper(rp, ci, val);
        std::vector<double> xt(500), b;
        for (int32_t i = 0; i < 500; ++i) xt[i] = std::sin(0.01 * i) + 2.0;
        b = s.apply(xt);
        PgHostCholesky f;
        std::string why;
        std::vector<double> x(500, 0.0);
        const bool ok = f.factor(500, rp, ci, val, PG_HOST_CHOLESKY_MAX_ENTRIES, why);
        if (ok) f.solve(b.data(), x.data());
        double err = 0.0;
        for (int32_t i = 0; i < 500; ++i) err = std::max(err, std::fabs(x[i] - xt[i]));
        std::printf("    chain: max error %.3e, envelope %lld\n", err, static_cast<long long>(ok ? f.start[500] : -1));
        check(ok && err < 1e-8, "a 500-row chain anchored at one end is solved to its known stages");
        check(ok && f.start[500] == 2 * 500 - 1, "the chain's envelope is its two diagonals");
    }

    {
        // Refusals: the engine then reports the AGMG error with the reason.
        System s = kalamazoo_like(50, 2, 8);
        std::vector<int32_t> rp, ci;
        std::vector<double> val;
        s.upper(rp, ci, val);
        PgHostCholesky f;
        std::string why;
        bool ok = f.factor(s.n, rp, ci, val, 60, why);
        check(!ok && why.find("exceeds") != std::string::npos && f.n == 0,
              "an envelope over the limit is refused: " + why);
        std::vector<double> bad = val;
        bad[static_cast<size_t>(rp[7])] = -1.0;  // row 7's diagonal
        why.clear();
        ok = f.factor(s.n, rp, ci, bad, PG_HOST_CHOLESKY_MAX_ENTRIES, why);
        check(!ok && why.find("not positive definite") != std::string::npos && f.n == 0,
              "a matrix that is not positive definite is refused: " + why);
        why.clear();
        std::vector<int32_t> short_rp(rp.begin(), rp.end() - 1);
        ok = f.factor(s.n, short_rp, ci, val, PG_HOST_CHOLESKY_MAX_ENTRIES, why);
        check(!ok && f.n == 0, "a malformed system is refused: " + why);
    }

    std::printf("=== Summary: %s (failures=%d) ===\n", g_failures == 0 ? "ALL PASSED" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
