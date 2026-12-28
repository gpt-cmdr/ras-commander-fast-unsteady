// MIT License — Host unit test of the plugin's settings grammar (`env_settings.h`). No CUDA.
#include "env_settings.h"

#include <cstdio>
#include <cstring>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

// One variable, X, with this value (null = unset).
const char* g_value = nullptr;
const char* one_variable(const char* name) { return std::strcmp(name, "X") == 0 ? g_value : nullptr; }

fu_env::Reader with(const char* value) {
    g_value = value;
    return fu_env::Reader(one_variable);
}

// 1, 0, or -1 for a refused value. `preset` is the default the variable overrides.
int flag(const char* value, bool preset) {
    fu_env::Reader env = with(value);
    bool out = preset;
    env.flag("X", out);
    return env.ok() ? (out ? 1 : 0) : -1;
}

}  // namespace

int main() {
    {
        bool on = true, off = true, bad = true;
        for (const char* v : {"1", "true", "on", "yes", "TRUE", "On", " yes\t"}) on = on && flag(v, false) == 1;
        for (const char* v : {"0", "false", "off", "no", "FALSE", "OFF", " No\n"}) off = off && flag(v, true) == 0;
        for (const char* v : {"", " ", "2", "enabled", "o n", "-1", "1.0"}) {
            bad = bad && flag(v, false) == -1 && flag(v, true) == -1;
        }
        check(on, "the four words for on, in any case and with blanks");
        check(off, "the four words for off, in any case and with blanks (OFF is not on)");
        check(bad, "an empty value and any other word are refused");
        check(flag(nullptr, true) == 1 && flag(nullptr, false) == 0, "an unset switch keeps its default");
    }
    {
        auto integer = [](const char* value, int base) {
            fu_env::Reader env = with(value);
            int out = -7;
            env.integer("X", 8, 512, out, base);
            return env.ok() ? out : -1;
        };
        check(integer("8", 10) == 8 && integer(" 512 ", 10) == 512, "the ends of an integer range are in it");
        check(integer("7", 10) == -1 && integer("513", 10) == -1, "an integer outside its range is refused");
        check(integer("64abc", 10) == -1 && integer("64.0", 10) == -1 && integer("", 10) == -1 &&
                  integer("99999999999999999999", 10) == -1 && integer("0x20", 10) == -1,
              "an integer is read whole");
        check(integer("0x20", 0) == 32, "a mask may be hexadecimal");
        check(integer(nullptr, 10) == -7, "an unset integer keeps its default");
    }
    {
        auto real = [](const char* value, fu_env::Low low) {
            fu_env::Reader env = with(value);
            double out = -7.0;
            env.real("X", low, 0.0, 1.95, out);
            return env.ok() ? out : -1.0;
        };
        using fu_env::Low;
        check(real("1.95", Low::Excluded) == 1.95 && real("1e-9", Low::Excluded) == 1e-9, "a number in its range");
        check(real("0", Low::Included) == 0.0 && real("0", Low::Excluded) == -1.0, "an open and a closed lower end");
        check(real("nan", Low::Included) == -1.0 && real("inf", Low::Included) == -1.0 &&
                  real("1.0x", Low::Included) == -1.0 && real("0x1p-1", Low::Included) == -1.0 &&
                  real("", Low::Included) == -1.0 && real("2", Low::Included) == -1.0,
              "a number is finite, decimal, whole and in its range");
    }
    {
        fu_env::Reader env = with("maybe");
        bool out = false;
        env.flag("X", out);
        double r = 0.0;
        env.real("X", fu_env::Low::Included, 0.0, 1.0, r);
        check(env.error().find("X=\"maybe\"") != std::string::npos && env.error().find("one of 1") != std::string::npos,
              "the message names the variable, its value and what is expected, for the first error");
    }
    std::printf("%s (%d failing)\n", failures == 0 ? "ALL PASS" : "FAILURES", failures);
    return failures == 0 ? 0 : 1;
}
