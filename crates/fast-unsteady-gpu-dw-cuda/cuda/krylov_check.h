/*
 * MIT License — When a Krylov loop on the device checks its convergence on the host.
 *
 * A check is a sync, and an iteration of a multigrid solve costs far more than one, so the first
 * check of a solve aims at the iteration the solve before it needed and the later ones follow every
 * 2 iterations.
 *
 * The residual norms of a batch are kept, so a solve that stops on its norm knows the iteration it
 * needed. The certificate reads the residual of the batch's last iteration only: a solve that
 * stops on it knows the iteration it stopped at and the last one seen to fail. Aiming the next
 * solve at the stop kept every such solve at the length of its first batch, 8 iterations, where 3
 * to 5 would do. The next check therefore steps down by 2 until one fails.
 *
 * Host code without CUDA (`test_krylov_check.cpp`). Only the iteration counts of one handle enter,
 * never a time or another session, so a storm decides the same alone and in an ensemble.
 */

#ifndef FAST_UNSTEADY_GPU_KRYLOV_CHECK_H
#define FAST_UNSTEADY_GPU_KRYLOV_CHECK_H

#include <algorithm>

struct KrylovCheck {
    // Most iterations between two checks, and the first batch without an earlier solve.
    static constexpr int EVERY = 8;

    // The iteration the next solve aims its check at; 0 without an earlier solve.
    int aim = 0;

    // Iterations to run before the next check, `done` of this solve being behind it.
    int batch(int done) const {
        if (aim <= 0) return EVERY;
        const int ahead = aim - done;
        if (ahead <= 0) return done <= 1 ? 1 : 2;
        return std::min(ahead, EVERY);
    }

    // A solve that needed exactly `iters` iterations.
    void needed(int iters) { aim = iters; }

    // A solve that stopped at `iters`, the last check before it having failed at iteration
    // `failed_at` (0: there was none). It may have needed any count between the two.
    void stopped(int iters, int failed_at) {
        if (iters - failed_at <= 1) {
            aim = iters;
        } else if (failed_at > 0 && iters - failed_at == 2) {
            aim = iters; // one iteration at most to gain, for a second check
        } else {
            aim = std::max(iters - 2, failed_at + 1);
        }
    }
};

#endif // FAST_UNSTEADY_GPU_KRYLOV_CHECK_H
