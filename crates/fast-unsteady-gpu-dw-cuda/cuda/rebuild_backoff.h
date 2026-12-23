/*
 * MIT License — Back-off of the hierarchy rebuilds that slow solves ask for.
 *
 * The frozen AMG hierarchy is rebuilt on the host when a solve takes many more iterations than the
 * first one after the last build. That helps when the hierarchy has gone stale. When the operator
 * itself is hard, the new hierarchy is no faster, the next slow solve asks again, and every step
 * pays a rebuild.
 *
 * An epoch is the solves between two refreshes of the hierarchy. The epoch after a rebuild for slow
 * solves judges it: when its slowest solve still takes more than GAIN of the iterations that asked
 * for the rebuild, the slow-solve rules rest for `hold_len` refreshes, twice as many each time in a
 * row (2, 4, ... HOLD_MAX). The rest ends early when a solve reaches twice the judged count. A
 * rebuild that helped, and one for wetting or the time step, start the count over.
 *
 * Host code without CUDA (`test_rebuild_backoff.cpp`). Only the iteration counts of one handle
 * enter, never a time or another session, so a storm decides the same alone and in an ensemble.
 */

#ifndef FAST_UNSTEADY_GPU_REBUILD_BACKOFF_H
#define FAST_UNSTEADY_GPU_REBUILD_BACKOFF_H

#include <algorithm>
#include <cstdint>

struct RebuildBackoff {
    static constexpr double GAIN = 0.85;
    static constexpr int32_t HOLD_MAX = 64;

    bool enabled = true;

    // Record one solve of the running epoch.
    void note_solve(int32_t iters) { epoch_iters_ = std::max(epoch_iters_, iters); }

    // Close the epoch at a refresh, before the rebuild rules are read.
    void close_epoch() {
        const int32_t seen = epoch_iters_;
        epoch_iters_ = 0;
        if (!enabled || seen == 0) return;
        if (judging_) {
            judging_ = false;
            if (static_cast<double>(seen) > GAIN * static_cast<double>(asked_iters_)) {
                hold_len_ = std::min(std::max(2, 2 * hold_len_), HOLD_MAX);
                hold_left_ = hold_len_;
                hold_ref_ = std::max(seen, asked_iters_);
            } else {
                hold_len_ = 0;
                hold_left_ = 0;
            }
        } else if (hold_left_ > 0) {
            --hold_left_;
            if (seen > 2 * hold_ref_) {
                hold_len_ = 0;
                hold_left_ = 0;
            }
        }
        last_iters_ = seen;
    }

    // Whether the slow-solve rules rest at this refresh.
    bool holding() const { return enabled && hold_left_ > 0; }

    // A rebuild for slow solves follows: the next epoch judges it.
    void rebuilt_for_slow_solves() {
        if (!enabled) return;
        judging_ = true;
        asked_iters_ = last_iters_;
    }

    // The operator changed (wetting, time step): earlier judgements no longer apply.
    void clear() {
        judging_ = false;
        hold_len_ = 0;
        hold_left_ = 0;
    }

private:
    bool judging_ = false;
    int32_t epoch_iters_ = 0;  // most iterations of one solve since the last refresh
    int32_t last_iters_ = 0;   // the same of the last closed epoch
    int32_t asked_iters_ = 0;  // the count that asked for the rebuild being judged
    int32_t hold_ref_ = 0;     // the count an unhelpful rebuild left
    int32_t hold_len_ = 0;
    int32_t hold_left_ = 0;
};

#endif /* FAST_UNSTEADY_GPU_REBUILD_BACKOFF_H */
