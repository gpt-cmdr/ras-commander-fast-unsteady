// Rules shared with the host-only policy tests. Bounds are relative to the
// last *full* coarse update, never to the previous fine-only trial.
#pragma once

namespace fu_selective {
inline bool reuse(double drift) { return drift >= 0.0 && drift < 1e-3; }
inline bool retry(bool certified, int iters, int baseline) {
    return !certified || baseline <= 0 || iters > baseline + (baseline < 8 ? 4 : baseline / 2);
}
} // namespace fu_selective
