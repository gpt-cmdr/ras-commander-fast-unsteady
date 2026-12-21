/*
 * MIT License — Tests of the session placement policy with simulated devices (no CUDA needed).
 */

#include "session_scheduler.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using fu_sched::Offer;
using fu_sched::Placement;
using fu_sched::SessionScheduler;

static int g_failures = 0;

static void check(bool pass, const std::string& what) {
    std::printf("  [%s] %s\n", pass ? "PASS" : "FAIL", what.c_str());
    if (!pass) ++g_failures;
}

// Devices with a fixed amount of memory. A session allocates `fixed` plus, when it is the only one
// on its device, the `shared` arrays; later it allocates its reservation.
struct Devices {
    std::mutex mutex;
    std::map<int, uint64_t> free_bytes;
    std::map<int, int> holders;
    std::map<int, int> most_holders;
    std::set<int> broken;
    uint64_t shared = 0;
    uint64_t fixed = 0;
    uint64_t reserve = 0;
    bool overcommitted = false;

    std::function<bool(int, Offer&)> probe() {
        return [this](int d, Offer& offer) {
            std::lock_guard<std::mutex> lock(mutex);
            if (broken.count(d)) return false;
            offer.free_bytes = free_bytes[d];
            offer.need_bytes = fixed + reserve + (holders[d] > 0 ? 0 : shared);
            return true;
        };
    }
    void take(int d, uint64_t bytes) {
        std::lock_guard<std::mutex> lock(mutex);
        if (bytes > free_bytes[d]) overcommitted = true;
        free_bytes[d] -= bytes;
    }
    void create(int d) {
        uint64_t bytes = fixed;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (holders[d]++ == 0) bytes += shared;
            most_holders[d] = std::max(most_holders[d], holders[d]);
        }
        take(d, bytes);
    }
    void destroy(int d, uint64_t allocated_later) {
        std::lock_guard<std::mutex> lock(mutex);
        free_bytes[d] += fixed + allocated_later;
        if (--holders[d] == 0) free_bytes[d] += shared;
    }
};

// Places a session and creates it.
static Placement start(SessionScheduler& s, Devices& dev, const std::vector<int>& list) {
    Placement p = s.place(list, dev.reserve, dev.probe());
    if (p.fits) {
        dev.create(p.device);
        s.created(p.device);
    }
    return p;
}

static void test_choice() {
    std::printf("\n--- Which device a session goes to ---\n");
    {
        SessionScheduler s;
        Devices dev;
        dev.free_bytes = {{0, 1000}, {1, 1000}, {2, 1000}};
        dev.fixed = 10;
        std::vector<int> order;
        for (int k = 0; k < 6; ++k) order.push_back(start(s, dev, {0, 1, 2}).device);
        check(order == std::vector<int>({0, 1, 2, 0, 1, 2}),
              "equal devices take turns, the first listed first");
        s.finished(1, 0);
        dev.destroy(1, 0);
        check(start(s, dev, {0, 1, 2}).device == 1, "the device with the fewest sessions is next");
    }
    {
        SessionScheduler s;
        Devices dev;
        dev.free_bytes = {{0, 500}, {1, 2000}, {2, 900}};
        dev.fixed = 100;
        std::vector<int> order;
        for (int k = 0; k < 4; ++k) order.push_back(start(s, dev, {0, 1, 2}).device);
        check(order == std::vector<int>({1, 2, 0, 1}),
              "between equally loaded devices the one with the most free memory is first");
    }
    {
        SessionScheduler s;
        Devices dev;
        dev.free_bytes = {{0, 150}, {1, 1000}};
        dev.fixed = 100;
        start(s, dev, {0, 1});
        start(s, dev, {0, 1});
        start(s, dev, {0, 1});
        const auto c0 = s.counters(0), c1 = s.counters(1);
        check(c0.live == 1 && c1.live == 2 && c1.live_peak == 2 && c1.admitted == 2,
              "a full device is passed over for a busier one with room");
        check(start(s, dev, {1}).device == 1, "a device that is not listed is not used");
    }
    {
        SessionScheduler s;
        Devices dev;
        dev.free_bytes = {{0, 700}, {1, 700}};
        dev.shared = 500;
        dev.fixed = 100;
        std::vector<int> order;
        for (int k = 0; k < 4; ++k) order.push_back(start(s, dev, {0, 1}).device);
        check(order == std::vector<int>({0, 1, 0, 1}),
              "a second session on a device needs no room for the shared arrays");
    }
}

static void test_refusal() {
    std::printf("\n--- A session no device can take ---\n");
    SessionScheduler s;
    Devices dev;
    dev.free_bytes = {{0, 300}, {1, 400}};
    dev.fixed = 500;
    Placement p = start(s, dev, {0, 1});
    check(!p.fits && p.device == 1 && p.offer.free_bytes == 400 && p.offer.need_bytes == 500,
          "with nothing live it is refused, naming the device with the most free memory");
    check(s.counters(0).live == 0 && s.counters(1).live == 0 && s.counters(1).admitted == 0,
          "a refused session is not counted");
    dev.fixed = 100;
    dev.broken = {0};
    check(start(s, dev, {0, 1}).device == 1, "a device that cannot be asked is left out");
    s.finished(1, 0);
    dev.broken = {0, 1};
    p = start(s, dev, {0, 1});
    check(!p.fits && p.device == -1, "with every device ruled out none is named");
}

static bool settled(std::future<Placement>& f) {
    return f.wait_for(std::chrono::milliseconds(100)) == std::future_status::ready;
}

static void test_waiting() {
    std::printf("\n--- Waiting for room ---\n");
    SessionScheduler s;
    Devices dev;
    dev.free_bytes = {{0, 1000}, {1, 1000}};
    dev.fixed = 300;
    dev.reserve = 250;
    const std::vector<int> both = {0, 1};
    start(s, dev, both);
    start(s, dev, both);
    // A session needs 550 and 700 are free on both, but 250 of them are spoken for.
    auto third = std::async(std::launch::async, [&] { return start(s, dev, both); });
    check(!settled(third), "memory reserved for a live session is not given away");
    // Device 1's session allocates what it reserved: 450 stay free, too little.
    dev.take(1, dev.reserve);
    s.release(1, dev.reserve);
    check(!settled(third), "a session waits while it fits on no device");
    dev.destroy(1, dev.reserve);
    s.finished(1, 0);
    const Placement p = third.get();
    check(p.fits && p.waited && p.device == 1, "it goes to whichever device makes room");
    check(s.counters(0).live == 1 && s.counters(1).live == 1 && s.counters(1).live_peak == 1,
          "the counters follow");
}

static void test_creation() {
    std::printf("\n--- Sessions being created ---\n");
    SessionScheduler s;
    Devices dev;
    dev.free_bytes = {{0, 1000}, {1, 1000}};
    dev.fixed = 100;
    dev.reserve = 50;
    const Placement a = s.place({0, 1}, dev.reserve, dev.probe());
    const Placement b = s.place({0, 1}, dev.reserve, dev.probe());
    check(a.device == 0 && b.device == 1 && !b.waited,
          "creations on different devices overlap");
    auto c = std::async(std::launch::async,
                        [&] { return s.place({0, 1}, dev.reserve, dev.probe()); });
    check(!settled(c), "a device takes one creation at a time");
    s.abandon(1, dev.reserve);
    const Placement got = c.get();
    check(got.device == 1 && got.fits, "a failed creation frees its place");
    s.created(1);
    s.created(0);
    check(s.counters(1).live == 1 && s.counters(1).admitted == 1 && s.counters(1).reserved == 50,
          "a failed creation is not counted and gives its reservation back");
    // Device 1 has fewer sessions but is busy: the next one waits for it rather than joining 0.
    start(s, dev, {0});
    s.finished(1, 50);
    const Placement d = s.place({0, 1}, dev.reserve, dev.probe());
    auto e = std::async(std::launch::async, [&] { return start(s, dev, {0, 1}); });
    check(d.device == 1 && !settled(e), "a lightly loaded device is waited for");
    s.created(1);
    check(e.get().device == 1, "and then used");
}

// Many storms on devices of different sizes: no device is ever overcommitted, one session is
// created at a time on each, every storm runs, and each device takes its part.
static void test_many_storms() {
    std::printf("\n--- 32 storms at once on three devices ---\n");
    SessionScheduler s;
    Devices dev;
    dev.free_bytes = {{0, 2400}, {1, 1300}, {2, 5000}};
    const std::map<int, uint64_t> before = dev.free_bytes;
    dev.shared = 600;
    dev.fixed = 150;
    dev.reserve = 250;
    std::map<int, std::atomic<int>> creating;
    for (int d : {0, 1, 2}) creating[d] = 0;
    std::atomic<int> finished{0}, waited{0}, overlaps{0};
    std::vector<std::thread> threads;
    for (int k = 0; k < 32; ++k) {
        threads.emplace_back([&, k] {
            const Placement p = s.place({0, 1, 2}, dev.reserve, dev.probe());
            if (!p.fits) return;
            if (p.waited) ++waited;
            if (++creating[p.device] != 1) ++overlaps;
            dev.create(p.device);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            --creating[p.device];
            s.created(p.device);
            std::this_thread::sleep_for(std::chrono::milliseconds(1 + k % 5));
            // Some storms end before they ever allocate what they reserved.
            uint64_t held = 0, owed = dev.reserve;
            if (k % 4 != 0) {
                dev.take(p.device, dev.reserve);
                s.release(p.device, dev.reserve);
                held = dev.reserve;
                owed = 0;
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            dev.destroy(p.device, held);
            s.finished(p.device, owed);
            ++finished;
        });
    }
    for (auto& t : threads) t.join();
    check(finished == 32, "every storm ran");
    check(!dev.overcommitted, "no device was overcommitted");
    check(overlaps == 0, "sessions were created one at a time on each device");
    check(waited > 0, "storms had to wait");
    check(dev.free_bytes == before, "all memory came back");
    uint64_t admitted = 0;
    bool idle = true, used = true;
    for (int d : {0, 1, 2}) {
        const auto c = s.counters(d);
        std::printf("  device %d: %llu storms, at most %d at once\n", d,
                    static_cast<unsigned long long>(c.admitted), c.live_peak);
        admitted += c.admitted;
        idle = idle && c.live == 0 && c.reserved == 0;
        used = used && c.admitted > 0;
    }
    check(admitted == 32 && used, "each device took its part");
    check(idle, "nothing stays booked");
    // Not the scheduler's count: a storm frees its memory before it reports that it finished.
    check(dev.most_holders[0] <= 4 && dev.most_holders[1] <= 1 && dev.most_holders[2] <= 11,
          "no device held more storms than fit");
}

int main() {
    std::printf("=== Session scheduler ===\n");
    test_choice();
    test_refusal();
    test_waiting();
    test_creation();
    test_many_storms();
    std::printf("\n=== Summary: %s (failures=%d) ===\n", g_failures == 0 ? "ALL PASSED" : "FAILED",
                g_failures);
    return g_failures == 0 ? 0 : 1;
}
