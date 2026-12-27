// MIT License — Host unit test of the device scope (`device_scope.h`) on a fake with two devices.
#include "device_scope.h"

#include <cstdio>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

int current = 0;
int sets = 0;
bool get_fails = false;

struct FakeApi {
    using Error = int;
    static constexpr int Ok = 0;
    static int get(int* device) {
        if (get_fails) return 3;
        *device = current;
        return Ok;
    }
    static int set(int device) {
        ++sets;
        if (device < 0 || device > 1) return 101;
        current = device;
        return Ok;
    }
};

using Scope = BasicDeviceScope<FakeApi>;

int entry_point(int handle_device, bool early_return) {
    const Scope scope(handle_device);
    if (scope.status() != FakeApi::Ok) return -1;
    if (early_return) return current;
    {
        // A nested entry point of a handle on the other device.
        const Scope inner(1 - handle_device);
        if (current != 1 - handle_device) return -2;
    }
    return current;
}

}  // namespace

int main() {
    current = 0;
    check(entry_point(1, false) == 1 && current == 0, "a handle on device 1 runs there; the caller keeps device 0");
    current = 1;
    check(entry_point(0, true) == 0 && current == 1, "an early return gives the caller's device back too");
    current = 1;
    sets = 0;
    check(entry_point(1, true) == 1 && current == 1 && sets == 0, "nothing is set when the device is already current");
    current = 1;
    check(entry_point(7, true) == -1 && current == 1, "a device that cannot be selected is reported");
    get_fails = true;
    sets = 0;
    check(entry_point(0, true) == -1 && sets == 0, "an unknown current device is reported and nothing is changed");
    std::printf("%s (%d failing)\n", failures == 0 ? "ALL PASS" : "FAILURES", failures);
    return failures == 0 ? 0 : 1;
}
