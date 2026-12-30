// Prints the numbers that `the_transcriptions_give_the_bits_of_the_headers`
// (crates/fast-unsteady-swe-mode2/src/proved.rs) compares with: the result bits of the headers in
// mode2_proved/ over the inputs that test draws. Needs no GPU:
//   g++ -std=c++17 -O2 -ffp-contract=off test_proved_copies.cpp -o t && ./t
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "mode2_proved/donor_limiter.h"
#include "mode2_proved/edge_charge.h"
#include "mode2_proved/face_table.h"
#include "mode2_proved/hll_flux.h"
#include "mode2_proved/mode2_checks.h"

struct Rng {
    uint64_t s;
    uint64_t next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double unit() { return static_cast<double>(next() >> 11) / 9007199254740992.0; }
    int few(uint64_t n) { return static_cast<int>(next() % n); }
};
struct Digest {
    uint64_t h = 0;
    void add(uint64_t v) { h = (h ^ v) * 0x9E3779B97F4A7C15ull; h ^= h >> 32; }
    void f(double v) { uint64_t b; std::memcpy(&b, &v, 8); add(b); }
    void print(const char* name) const { std::printf("(\"%s\", 0x%016llx),\n", name, static_cast<unsigned long long>(h)); }
};

int main() {
    const int N = 20000;
    {
        Rng r{1}; Digest d;
        for (int i = 0; i < N; ++i) {
            const int faces = 1 + r.few(7);
            const double scale = std::ldexp(1.0, r.few(80) - 40);
            const bool dry = r.few(5) == 0;
            const double volume = r.unit() * scale * (dry ? 0.0 : 1.0);
            const double dt = 0.01 + r.unit() * 5.0;
            double out[7], in[7], theirs[7], other[7];
            for (int k = 0; k < faces; ++k) {
                const bool closed = r.few(3) == 0;
                out[k] = r.unit() * scale * (closed ? 0.0 : 0.5);
                in[k] = r.unit() * scale;
                theirs[k] = r.unit();
                other[k] = r.unit();
            }
            auto at = [](const double* p) { return [p](int k) { return p[k]; }; };
            const double f = fu_donor::donor_factor(volume, faces, at(out), dt);
            d.f(f);
            d.f(fu_donor::new_volume(volume, f, faces, at(out), at(other), at(in), at(theirs), dt));
        }
        d.print("fdonor");
    }
    {
        Rng r{2}; Digest d;
        for (int i = 0; i < N; ++i) {
            const int faces = 1 + r.few(6);
            const double theta = 0.5 + r.unit() * 0.5;
            double w[6], g[6], sum = 0.0, least = 1.0;
            for (int k = 0; k < faces; ++k) {
                w[k] = r.unit();
                g[k] = r.unit();
                sum += w[k];
                least = g[k] < least ? g[k] : least;
            }
            const double nudge = 1.0 + (r.few(81) - 40.0) * 0x1p-50;
            const double storage = sum / (theta * (1.0 + least)) * nudge;
            d.add(fu_mode2::stable(faces, [&](int k) { return w[k]; }, [&](int k) { return g[k]; }, storage, theta));
        }
        d.print("fjury");
    }
    {
        Rng r{3}; Digest d;
        for (int i = 0; i < N; ++i) {
            const double a = r.unit() * 10.0;
            const bool level = r.few(8) == 0;
            const double far = r.unit() * 10.0, b = level ? a : far;
            const bool straight = r.few(2) == 0;
            const double xa = a > 2.0 ? a - 2.0 : 0.0, xb = b > 2.0 ? b - 2.0 : 0.0;
            d.f(fu_mode2::secant_area(a, b, 1.7 * xa * xa, 1.7 * xb * xb, 3.4 * xa, 3.4 * xb, straight));
        }
        d.print("fsecant");
    }
    {
        Rng r{4}; Digest d;
        for (int i = 0; i < N; ++i) {
            double area[2], u[2], wave[2];
            for (int s = 0; s < 2; ++s) {
                area[s] = r.unit() * 9.0;
                u[s] = (r.unit() - 0.5) * 20.0;
                const bool still = r.few(4) == 0;
                wave[s] = r.unit() * (still ? 0.0 : 6.0);
            }
            const fu_hll::Face f = fu_hll::face(area[0], u[0], wave[0], area[1], u[1], wave[1]);
            d.f(f.from_left);
            d.f(f.from_right);
            d.f(fu_hll::net(f.from_left, f.from_right));
        }
        d.print("fhll");
    }
    {
        Rng r{5}; Digest d;
        for (int i = 0; i < N; ++i) {
            const int n = 1 + r.few(12);
            float z[12] = {}, a[12] = {};
            double k[12] = {};
            z[0] = static_cast<float>(r.unit() * 100.0);
            for (int j = 1; j < n; ++j) {
                const bool twice = r.few(9) == 0;
                const double rise = r.unit() * (twice ? 0.0 : 2.0);
                z[j] = static_cast<float>(double(z[j - 1]) + rise);
                a[j] = static_cast<float>(double(a[j - 1]) + r.unit() * 30.0);
                k[j] = fu_face::knot(z[j - 1], z[j], a[j - 1], a[j], k[j - 1]);
            }
            const double width = r.unit() * 50.0, low = z[0], high = z[n - 1];
            const double eta = low - 1.0 + r.unit() * (high - low + 2.0);
            const fu_face::Pair p = fu_face::look(z, a, k, n, width, eta);
            d.f(p.area);
            d.f(p.k);
        }
        d.print("fktab");
    }
    {
        Rng r{6}; Digest d;
        for (int i = 0; i < N; ++i) {
            const int faces = 1 + r.few(6);
            const double own = 0.01 + r.unit() * 4.0, margin = r.unit() * 0.9;
            double w[6], p[6], sum = 0.0;
            for (int k = 0; k < faces; ++k) {
                w[k] = r.unit() * 2.0;
                p[k] = 0.01 + r.unit() * 4.0;
                sum += w[k] * (1.0 + p[k] / own);
            }
            const double nudge = 1.0 + (r.few(161) - 80.0) * 0x1p-50;
            const double storage = sum / (4.0 * (1.0 - margin)) * nudge;
            d.add(fu_charge::charged(faces, [&](int k) { return w[k]; }, [&](int k) { return p[k]; }, own, storage, margin));
        }
        d.print("fcharge");
    }
}
