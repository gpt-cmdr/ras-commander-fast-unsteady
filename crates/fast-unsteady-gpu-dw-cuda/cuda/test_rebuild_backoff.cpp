// MIT License — Host unit test of the rebuild back-off (`rebuild_backoff.h`). No CUDA.
#include "rebuild_backoff.h"

#include <cstdio>
#include <functional>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

// Runs `epochs` refreshes of a solver whose slowest solve of an epoch takes `iters(age)`
// iterations, `age` counting the refreshes since the last rebuild, and which asks for a rebuild
// after an epoch above 60. Returns the rebuild count.
int run(RebuildBackoff& b, int epochs, const std::function<int(int)>& iters) {
    int rebuilds = 0, age = 0, last = 0;
    for (int e = 0; e < epochs; ++e) {
        b.close_epoch();
        if (last > 60 && !b.holding()) {
            b.rebuilt_for_slow_solves();
            ++rebuilds;
            age = 0;
        }
        last = iters(age);
        b.note_solve(5);
        b.note_solve(last);
        b.note_solve(7);
        ++age;
    }
    return rebuilds;
}

}  // namespace

int main() {
    {
        RebuildBackoff b;
        b.enabled = false;
        check(run(b, 200, [](int) { return 100; }) == 199, "off: every slow epoch rebuilds");
    }
    {
        // Rebuilds at refreshes 1, 4, 9, 18, 35, 68, 133, 198: one epoch judges, then the rest.
        RebuildBackoff b;
        const int n = run(b, 200, [](int) { return 100; });
        check(n == 8, "a hard operator: rebuilds thin out as the rest doubles");
    }
    {
        // A rebuild halves the count and staleness brings it back: every request is served.
        RebuildBackoff b;
        const int n = run(b, 200, [](int age) { return age == 0 ? 50 : 100; });
        RebuildBackoff off;
        off.enabled = false;
        const int plain = run(off, 200, [](int age) { return age == 0 ? 50 : 100; });
        check(n == plain && n == 99, "a rebuild that helps is never held back");
    }
    {
        RebuildBackoff b;
        run(b, 40, [](int) { return 100; });
        b.note_solve(100);
        b.close_epoch();
        check(b.holding(), "resting before the surge");
        b.note_solve(201);
        b.close_epoch();
        check(!b.holding(), "a solve at twice the judged count ends the rest");
    }
    {
        RebuildBackoff b;
        run(b, 40, [](int) { return 100; });
        b.note_solve(100);
        b.close_epoch();
        check(b.holding(), "resting before the operator changes");
        b.clear();
        check(!b.holding(), "wetting or a new time step ends the rest");
    }
    {
        RebuildBackoff b;
        b.note_solve(100);
        b.close_epoch();
        b.rebuilt_for_slow_solves();
        b.close_epoch();
        check(!b.holding(), "an epoch without a solve judges nothing");
        b.note_solve(86);
        b.close_epoch();
        check(b.holding(), "86 of 100 iterations is not a gain");
    }
    {
        RebuildBackoff b;
        b.note_solve(100);
        b.close_epoch();
        b.rebuilt_for_slow_solves();
        b.note_solve(85);
        b.close_epoch();
        check(!b.holding(), "85 of 100 iterations is a gain");
    }
    std::printf("test_rebuild_backoff: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
