// MIT License — the one reading of the plugin's environment settings. Host only, no CUDA.
//
// The grammar is that of the Rust side (`fast_unsteady_linalg::settings`): a value is trimmed and
// its case ignored; a switch is 1, true, on, yes, 0, false, off or no; a number is read whole and
// must lie in its range. A variable that is set to anything else, an empty value included, is an
// error that names it, and the handle that reads it is not created.
#ifndef FAST_UNSTEADY_ENV_SETTINGS_H
#define FAST_UNSTEADY_ENV_SETTINGS_H

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace fu_env {

using Lookup = const char* (*)(const char*);

inline const char* process_env(const char* name) { return std::getenv(name); }

inline std::string normalized(const char* value) {
    std::string v(value);
    const char* blanks = " \t\r\n\v\f";
    const size_t first = v.find_first_not_of(blanks);
    if (first == std::string::npos) return std::string();
    v = v.substr(first, v.find_last_not_of(blanks) - first + 1);
    for (char& c : v) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return v;
}

// `v` is normalized text.
inline bool parse_flag(const std::string& v, bool& out) {
    if (v == "1" || v == "true" || v == "on" || v == "yes") {
        out = true;
        return true;
    }
    if (v == "0" || v == "false" || v == "off" || v == "no") {
        out = false;
        return true;
    }
    return false;
}

inline bool is_off(const std::string& v) {
    bool on = true;
    return parse_flag(v, on) && !on;
}

inline bool is_on(const std::string& v) {
    bool on = false;
    return parse_flag(v, on) && on;
}

// A decimal integer, or with `base` 0 also 0x... and 0... .
inline bool parse_integer(const std::string& v, long long& out, int base = 10) {
    if (v.empty() || v.front() == ' ') return false;
    char* end = nullptr;
    errno = 0;
    const long long t = std::strtoll(v.c_str(), &end, base);
    if (errno == ERANGE || end == v.c_str() || *end != '\0') return false;
    out = t;
    return true;
}

// A finite decimal number.
inline bool parse_real(const std::string& v, double& out) {
    if (v.empty() || v.find('x') != std::string::npos) return false;
    char* end = nullptr;
    const double t = std::strtod(v.c_str(), &end);
    if (end == v.c_str() || *end != '\0' || !std::isfinite(t)) return false;
    out = t;
    return true;
}

enum class Low { Included, Excluded };

// Reads settings into variables that already hold their defaults: an unset variable changes
// nothing. The first unusable value is kept as `error()`, later reads still run.
class Reader {
  public:
    explicit Reader(Lookup get = process_env) : get_(get) {}

    bool ok() const { return error_.empty(); }
    const std::string& error() const { return error_; }

    // The normalized text of a variable, false when it is unset. For values that are words; the
    // caller reports an unknown word with `refuse`.
    bool text(const char* name, std::string& out) const {
        const char* raw = get_(name);
        if (!raw) return false;
        out = normalized(raw);
        return true;
    }

    void refuse(const char* name, const char* expected) {
        if (!error_.empty()) return;
        const char* raw = get_(name);
        error_ = std::string(name) + "=\"" + (raw ? raw : "") + "\" cannot be used: expected " + expected +
                 "; unset it to use the default";
    }

    void flag(const char* name, bool& out) {
        std::string v;
        if (text(name, v) && !parse_flag(v, out)) refuse(name, "one of 1, true, on, yes, 0, false, off, no");
    }

    template <class T>
    void integer(const char* name, long long lo, long long hi, T& out, int base = 10) {
        std::string v;
        if (!text(name, v)) return;
        long long t = 0;
        if (parse_integer(v, t, base) && t >= lo && t <= hi) {
            out = static_cast<T>(t);
            return;
        }
        char expected[96];
        std::snprintf(expected, sizeof(expected), "an integer from %lld to %lld", lo, hi);
        refuse(name, expected);
    }

    void real(const char* name, Low low, double lo, double hi, double& out) {
        std::string v;
        if (!text(name, v)) return;
        double t = 0.0;
        if (parse_real(v, t) && (low == Low::Included ? t >= lo : t > lo) && t <= hi) {
            out = t;
            return;
        }
        char expected[96];
        const char* relation = low == Low::Included ? "of at least" : "above";
        if (hi < 1e300) {
            std::snprintf(expected, sizeof(expected), "a number %s %g and at most %g", relation, lo, hi);
        } else {
            std::snprintf(expected, sizeof(expected), "a finite number %s %g", relation, lo);
        }
        refuse(name, expected);
    }

  private:
    Lookup get_;
    std::string error_;
};

// A switch read outside handle creation (statistics printed at the end of a run). Creation has
// already refused an unusable value, so one is off here.
inline bool flag_on(const char* name) {
    bool on = false;
    Reader().flag(name, on);
    return on;
}

}  // namespace fu_env

#endif  // FAST_UNSTEADY_ENV_SETTINGS_H
