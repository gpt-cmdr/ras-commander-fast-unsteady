// MIT License — Host unit test of the convergence-check schedule (`krylov_check.h`). No CUDA.
#include "krylov_check.h"

#include <cstdio>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

struct Run {
    int iters, checks;
};

// A solve whose test passes from iteration `need` on and is read at the checks only.
Run certified(KrylovCheck& k, int need) {
    int done = 0, failed_at = 0, checks = 0;
    for (;;) {
        done += k.batch(done);
        ++checks;
        if (done >= need) break;
        failed_at = done;
    }
    k.stopped(done, failed_at);
    return {done, checks};
}

} // namespace

int main() {
    {
        KrylovCheck k;
        check(k.batch(0) == 8 && k.batch(8) == 8, "without an earlier solve: every 8");
    }
    {
        KrylovCheck k;
        k.needed(11);
        check(k.batch(0) == 8 && k.batch(8) == 3 && k.batch(11) == 2, "aims at the last count");
    }
    for (int need = 1; need <= 12; ++need) {
        KrylovCheck k;
        for (int i = 0; i < 8; ++i) certified(k, need);
        int iters = 0, checks = 0;
        for (int i = 0; i < 100; ++i) {
            const Run r = certified(k, need);
            iters += r.iters;
            checks += r.checks;
        }
        char what[96];
        std::snprintf(what, sizeof what, "need %d: %.2f iterations and %.2f checks per solve", need,
                      iters / 100.0, checks / 100.0);
        check(iters <= 100 * (need + 1) && checks <= 250, what);
    }
    {
        KrylovCheck k;
        for (int i = 0; i < 8; ++i) certified(k, 3);
        const Run up = certified(k, 9);
        check(up.iters <= 10, "a harder solve overshoots by one iteration at most");
        certified(k, 9);
        for (int i = 0; i < 6; ++i) certified(k, 3);
        check(certified(k, 3).iters <= 4, "and an easier one steps down again");
    }
    std::printf("test_krylov_check: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
