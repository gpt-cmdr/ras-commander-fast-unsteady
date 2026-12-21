/*
 * MIT License — Places concurrent storm sessions on the devices they may run on.
 *
 * Free of CUDA: what a device can take is asked through a callback, so the policy is tested with
 * simulated devices (`test_session_scheduler.cpp`).
 *
 * A session goes to the device with the fewest live sessions; between equally loaded devices, to
 * the one with the most free memory, then to the one listed first. Each session reserves the
 * memory it will allocate after it was created, so a later session is not admitted into memory an
 * earlier one still needs. A session that fits nowhere waits until a session ends, or gives its
 * reservation back, on any device. One session at a time is created on a device; creations on
 * different devices overlap.
 */

#ifndef FAST_UNSTEADY_SESSION_SCHEDULER_H
#define FAST_UNSTEADY_SESSION_SCHEDULER_H

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <vector>

namespace fu_sched {

/* What a device has free, and what the session would add to it. */
struct Offer {
    uint64_t free_bytes = 0;
    uint64_t need_bytes = 0;
};

struct DeviceCounters {
    int32_t live = 0;          /* sessions on the device now */
    int32_t live_peak = 0;     /* most at once */
    uint64_t admitted = 0;     /* sessions placed there so far */
    uint64_t reserved = 0;     /* bytes live sessions have yet to allocate */
};

struct Placement {
    int device = -1;
    bool fits = false;         /* false: nothing is live and the session fits no device */
    Offer offer;
    bool waited = false;
};

class SessionScheduler {
public:
    /*
     * Choose one of `devices` (not empty) for a session that will reserve `reserve` bytes, waiting
     * while it fits nowhere but a live session may still make room. `probe(device, offer)` fills
     * the offer and returns true, or returns false to rule the device out; it is called with the
     * scheduler locked and never for a device on which a session is being created.
     *
     * With `fits`, the session counts as live, its reservation is booked, and the device is closed
     * to other creations until `created` or `abandon`. Without it nothing is booked, and the
     * placement names the device with the most free memory (-1 if every device was ruled out).
     */
    template <class Probe>
    Placement place(const std::vector<int>& devices, uint64_t reserve, Probe&& probe) {
        std::unique_lock<std::mutex> lock(mutex_);
        Placement result;
        for (;;) {
            if (choose(devices, probe, result)) {
                State& s = state_[result.device];
                s.creating = true;
                s.counters.reserved += reserve;
                s.counters.live_peak = std::max(s.counters.live_peak, ++s.counters.live);
                ++s.counters.admitted;
                return result;
            }
            const bool more_room_may_come =
                std::any_of(devices.begin(), devices.end(),
                            [&](int d) { return state_[d].counters.live > 0; });
            if (!more_room_may_come) return result;
            result.waited = true;
            changed_.wait(lock);
        }
    }

    /* The session placed on `device` is up. */
    void created(int device) { update(device, 0, [](State& s) { s.creating = false; }); }

    /* The session placed on `device` could not be created. */
    void abandon(int device, uint64_t reserve) {
        update(device, reserve, [](State& s) {
            s.creating = false;
            --s.counters.live;
            --s.counters.admitted;
        });
    }

    /* A live session allocated what it had reserved. */
    void release(int device, uint64_t reserve) { update(device, reserve, [](State&) {}); }

    /* A live session ended and freed its memory. */
    void finished(int device, uint64_t reserve) {
        update(device, reserve, [](State& s) { --s.counters.live; });
    }

    DeviceCounters counters(int device) {
        std::lock_guard<std::mutex> lock(mutex_);
        return state_[device].counters;
    }

private:
    struct State {
        DeviceCounters counters;
        bool creating = false;
    };

    template <class Change>
    void update(int device, uint64_t reserve, Change&& change) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            State& s = state_[device];
            s.counters.reserved -= reserve;
            change(s);
        }
        changed_.notify_all();
    }

    /* One look at the devices, the least loaded first. True when `out` names one that fits. */
    template <class Probe>
    bool choose(const std::vector<int>& devices, Probe&& probe, Placement& out) {
        struct Candidate {
            int device;
            Offer offer;
        };
        out.device = -1;
        out.fits = false;
        out.offer = Offer();
        std::vector<int32_t> loads;
        for (int d : devices) loads.push_back(state_[d].counters.live);
        std::sort(loads.begin(), loads.end());
        loads.erase(std::unique(loads.begin(), loads.end()), loads.end());
        for (int32_t load : loads) {
            std::vector<Candidate> open;
            bool closed = false;
            for (int d : devices) {
                const State& s = state_[d];
                if (s.counters.live != load) continue;
                Offer offer;
                if (s.creating) closed = true;
                else if (probe(d, offer)) open.push_back({d, offer});
            }
            std::stable_sort(open.begin(), open.end(), [](const Candidate& a, const Candidate& b) {
                return a.offer.free_bytes > b.offer.free_bytes;
            });
            for (const Candidate& c : open) {
                if (out.device < 0 || c.offer.free_bytes > out.offer.free_bytes) {
                    out.device = c.device;
                    out.offer = c.offer;
                }
                const uint64_t spoken_for = state_[c.device].counters.reserved;
                if (c.offer.need_bytes <= c.offer.free_bytes &&
                    spoken_for <= c.offer.free_bytes - c.offer.need_bytes) {
                    out.device = c.device;
                    out.offer = c.offer;
                    out.fits = true;
                    return true;
                }
            }
            /* A device this lightly loaded will soon say what it has left: do not pile onto a
             * busier one in the meantime. */
            if (closed) return false;
        }
        return false;
    }

    std::mutex mutex_;
    std::condition_variable changed_;
    std::map<int, State> state_;
};

} // namespace fu_sched

#endif /* FAST_UNSTEADY_SESSION_SCHEDULER_H */
