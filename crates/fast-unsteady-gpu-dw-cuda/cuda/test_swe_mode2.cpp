// test_swe_mode2.cpp: C++ tests of the Mode 2 engine library (fu_gpu_m2_*).
//
//   test_swe_mode2 [--require-device] [--device N]
//
// Every problem runs twice: on the CUDA device and on the library's host reference (the same
// kernel bodies compiled for the host). The two must agree in every bit of the state, and the
// volume limiter must keep its promises (no cell below zero, volume conserved to rounding, a lake
// at rest stays at rest). Without a device the device half is skipped, unless --require-device.
//
// The comparison of the Rust CPU engine with the device is the `m2_gpu` example of
// crates/fast-unsteady-swe-mode2; this file tests the library on its own.

#include "swe_mode2_engine.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int checks = 0, failures = 0;

void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::printf("FAIL  %s\n", what.c_str());
    }
}

// A strip of n cells along x, each `dx` long and `wide` across, with flat beds `bed[i]`, walls at
// both ends. Cells and faces are prisms: one-row tables.
struct Strip {
    uint32_t n;
    std::vector<uint32_t> ca, cb, ft_off, ft_cnt, cf_ptr, cf_face, ct_ptr, bfaces;
    std::vector<double> nx, ny, width, inv_dist, crest, rax, ray, rbx, rby, beta_a, beta_b, ft_k, surf, bed;
    std::vector<float> ft_z, ft_a, ft_r, ft_n, ct_z, ct_v;
    std::vector<int32_t> imp_index;
    fu_gpu_m2_mesh raw;

    Strip(const std::vector<double>& beds, const std::vector<double>& dx, double wide, float manning) {
        n = (uint32_t)beds.size();
        bed = beds;
        const uint32_t nf = n - 1;
        cf_ptr.assign(n + 1, 0);
        for (uint32_t i = 0; i < n; ++i) {
            surf.push_back(dx[i] * wide);
            ct_ptr.push_back(i);
            ct_z.push_back((float)beds[i]);
            ct_v.push_back(0.0f);
            imp_index.push_back(-1);
        }
        ct_ptr.push_back(n);
        for (uint32_t f = 0; f < nf; ++f) {
            ca.push_back(f);
            cb.push_back(f + 1);
            nx.push_back(1.0);
            ny.push_back(0.0);
            width.push_back(wide);
            inv_dist.push_back(1.0 / (0.5 * (dx[f] + dx[f + 1])));
            const double top = beds[f] > beds[f + 1] ? beds[f] : beds[f + 1];
            crest.push_back(top);
            rax.push_back(0.5);
            ray.push_back(0.0);
            rbx.push_back(0.5);
            rby.push_back(0.0);
            beta_a.push_back(0.5);
            beta_b.push_back(0.5);
            ft_off.push_back(f);
            ft_cnt.push_back(1);
            ft_z.push_back((float)top);
            ft_a.push_back(0.0f);
            ft_r.push_back(0.0f);
            ft_n.push_back(manning);
            ft_k.push_back(0.0);
            cf_ptr[f + 1] += 1;
            cf_ptr[f + 2] += 1;
        }
        for (uint32_t i = 0; i < n; ++i) cf_ptr[i + 1] += cf_ptr[i];
        cf_face.assign(2 * (size_t)nf, 0);
        std::vector<uint32_t> fill(cf_ptr.begin(), cf_ptr.end() - 1);
        for (uint32_t f = 0; f < nf; ++f) {
            cf_face[fill[f]++] = f << 1;
            cf_face[fill[f + 1]++] = (f << 1) | 1u;
        }
        std::memset(&raw, 0, sizeof(raw));
        raw.nc = n;
        raw.nf = nf;
        raw.face_rows = nf;
        raw.cell_rows = n;
        raw.cf_len = 2 * (uint64_t)nf;
        raw.ca = ca.data();
        raw.cb = cb.data();
        raw.nx = nx.data();
        raw.ny = ny.data();
        raw.width = width.data();
        raw.inv_dist = inv_dist.data();
        raw.crest = crest.data();
        raw.rax = rax.data();
        raw.ray = ray.data();
        raw.rbx = rbx.data();
        raw.rby = rby.data();
        raw.beta_a = beta_a.data();
        raw.beta_b = beta_b.data();
        raw.ft_off = ft_off.data();
        raw.ft_cnt = ft_cnt.data();
        raw.ft_z = ft_z.data();
        raw.ft_a = ft_a.data();
        raw.ft_r = ft_r.data();
        raw.ft_n = ft_n.data();
        raw.ft_k = ft_k.data();
        raw.cf_ptr = cf_ptr.data();
        raw.cf_face = cf_face.data();
        raw.ct_ptr = ct_ptr.data();
        raw.ct_z = ct_z.data();
        raw.ct_v = ct_v.data();
        raw.surf = surf.data();
        raw.bed = bed.data();
        raw.imp_index = imp_index.data();
        raw.bfaces = bfaces.data();
    }
};

struct State {
    std::vector<double> vol, eta, eta_prev, s_area, u, qlag;
    std::vector<uint8_t> flags;
    State(const Strip& m, const std::vector<double>& stage) {
        const size_t nf = m.n - 1;
        eta = stage;
        for (uint32_t i = 0; i < m.n; ++i) {
            const double depth = stage[i] > m.bed[i] ? stage[i] - m.bed[i] : 0.0;
            if (!(depth > 0.0)) eta[i] = m.bed[i];
            vol.push_back(depth * m.surf[i]);
            s_area.push_back(m.surf[i]);
        }
        eta_prev = eta;
        u.assign(nf, 0.0);
        qlag.assign(nf, 0.0);
        flags.assign(m.n, 0);
    }
    bool same_bits(const State& o) const {
        const auto eq = [](const std::vector<double>& a, const std::vector<double>& b) {
            return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
        };
        return eq(vol, o.vol) && eq(eta, o.eta) && eq(eta_prev, o.eta_prev) && eq(s_area, o.s_area) && eq(u, o.u) &&
               eq(qlag, o.qlag) && flags == o.flags;
    }
    double total() const {
        double s = 0.0;
        for (double v : vol) s += v;
        return s;
    }
};

fu_gpu_m2_config config(bool explicit_hll, double g) {
    fu_gpu_m2_config c;
    std::memset(&c, 0, sizeof(c));
    c.gravity = g;
    c.eps = 0.005;
    c.r_hi = 0.9;
    c.r_lo = 0.6;
    c.froude_cap = 10.0;
    c.thrust = explicit_hll;
    c.hll = explicit_hll;
    c.tilt = explicit_hll;
    c.advect = 1;
    c.semi = !explicit_hll;
    return c;
}

struct Run {
    State state;
    uint64_t limited = 0, flagged = 0;
    double rate = 0.0;
    bool ok = true;
};

// Marches `steps` steps without island solves (the islands are host code of the Rust engine).
Run march(const Strip& m, const fu_gpu_m2_config& c, const State& start, int device, int steps, double courant) {
    Run out{start};
    char err[256] = "";
    void* e = fu_gpu_m2_create(&m.raw, &c, device, err, sizeof(err));
    if (!e) {
        std::printf("create(device %d): %s\n", device, err);
        out.ok = false;
        return out;
    }
    State& s = out.state;
    out.ok = fu_gpu_m2_write_state(e, s.vol.data(), s.eta.data(), s.eta_prev.data(), s.s_area.data(), s.u.data(),
                                   s.qlag.data(), s.flags.data()) == 0;
    double rate = 0.0;
    out.ok = out.ok && fu_gpu_m2_probe_rate(e, &rate) == 0;
    for (int k = 0; k < steps && out.ok; ++k) {
        const double dt = rate > 0.0 ? courant / rate : 1.0;
        uint64_t flagged = 0, wet = 0, limited = 0;
        double boundary = 0.0;
        out.ok = fu_gpu_m2_begin(e, dt, &flagged, &wet) == 0 && fu_gpu_m2_finish(e, dt, &rate, &boundary, &limited) == 0;
        out.flagged += flagged;
        out.limited += limited;
    }
    out.rate = rate;
    out.ok = out.ok && fu_gpu_m2_read_state(e, s.vol.data(), s.eta.data(), s.eta_prev.data(), s.s_area.data(),
                                            s.u.data(), s.qlag.data(), s.flags.data()) == 0;
    if (!out.ok) std::printf("engine error: %s\n", fu_gpu_m2_last_error(e));
    fu_gpu_m2_destroy(e);
    return out;
}

void problem(const char* name, const Strip& m, const fu_gpu_m2_config& c, const State& start, int steps, double courant,
             bool have_device, int device, bool at_rest) {
    const Run host = march(m, c, start, -1, steps, courant);
    check(host.ok, std::string(name) + ": host reference runs");
    const double v0 = start.total(), v1 = host.state.total();
    bool nonneg = true, finite = true;
    for (double v : host.state.vol) {
        nonneg = nonneg && v >= 0.0;
        finite = finite && std::isfinite(v);
    }
    for (double v : host.state.u) finite = finite && std::isfinite(v);
    check(nonneg, std::string(name) + ": no cell below zero");
    check(finite, std::string(name) + ": the state is finite");
    check(std::fabs(v1 - v0) <= 1e-13 * v0, std::string(name) + ": volume is conserved to rounding");
    if (at_rest) check(host.state.same_bits(start), std::string(name) + ": a lake at rest keeps every bit");
    if (have_device) {
        const Run dev = march(m, c, start, device, steps, courant);
        check(dev.ok, std::string(name) + ": device runs");
        check(dev.state.same_bits(host.state), std::string(name) + ": device and host agree in every bit");
        check(dev.limited == host.limited && dev.flagged == host.flagged && dev.rate == host.rate,
              std::string(name) + ": device and host agree on the counts and the wave rate");
    }
    std::printf("      %-46s steps %4d  limited %6llu  flagged %6llu  dV/V %.2e\n", name, steps,
                (unsigned long long)host.limited, (unsigned long long)host.flagged, (v1 - v0) / v0);
}

}  // namespace

int main(int argc, char** argv) {
    bool require = false;
    int device = 0;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--require-device")) require = true;
        else if (!std::strcmp(argv[i], "--device") && i + 1 < argc) device = std::atoi(argv[++i]);
    }
    check(fu_gpu_m2_abi_version() == FU_GPU_M2_ABI_VERSION, "the library speaks the header's ABI");
    std::printf("library built with -fmad=%s\n", fu_gpu_m2_built_with_fmad() ? "true" : "false");

    const int n = 400;
    std::vector<double> flat(n, 0.0), dx(n, 2.5), stage(n);
    for (int i = 0; i < n; ++i) stage[i] = i < n / 2 ? 10.0 : 2.0;
    const Strip strip(flat, dx, 40.0, 0.0f);
    const Strip rough(flat, dx, 40.0, 0.02f);

    // Is there a device?
    char err[256] = "";
    const fu_gpu_m2_config hll = config(true, 32.174), sx = config(false, 32.174);
    void* probe = fu_gpu_m2_create(&strip.raw, &hll, device, err, sizeof(err));
    const bool have_device = probe != nullptr;
    if (probe) {
        char name[128] = "";
        uint64_t bytes = 0, free_b = 0, total_b = 0;
        check(fu_gpu_m2_device_name(probe, name, sizeof(name)) == 0, "device name");
        check(fu_gpu_m2_memory(probe, &bytes, &free_b, &total_b) == 0 && bytes > 0 && total_b >= free_b, "device memory");
        check(fu_gpu_m2_on_device(probe) == 1, "the engine says it is on the device");
        std::printf("device %d: %s, %.0f MiB total\n", device, name, total_b / 1048576.0);
        fu_gpu_m2_destroy(probe);
    } else {
        std::printf("no CUDA device (%s): device half %s\n", err, require ? "REQUIRED" : "skipped");
        check(!require, "a CUDA device is required");
    }

    // Refusals.
    check(fu_gpu_m2_create(nullptr, &hll, -1, err, sizeof(err)) == nullptr && err[0] != 0, "no mesh is refused with a reason");
    {
        void* e = fu_gpu_m2_create(&strip.raw, &sx, -1, err, sizeof(err));
        check(e != nullptr, "host reference is created");
        if (e) {
            uint64_t a = 0, b = 0;
            const uint32_t bad = 1u << 30;
            double four[4];
            check(fu_gpu_m2_on_device(e) == 0, "the host reference says it is not on a device");
            check(fu_gpu_m2_begin(e, 0.1, nullptr, &b) != 0, "begin without a place for its counts is refused");
            check(fu_gpu_m2_gather_faces(e, &bad, 1, four) != 0, "a gather of a face that is not there is refused");
            check(fu_gpu_m2_set_source(e, nullptr) != 0, "a missing source is refused");
            check(std::strlen(fu_gpu_m2_last_error(e)) > 0, "a refusal leaves its reason");
            // Gather, write back, gather again.
            const State s(strip, stage);
            check(fu_gpu_m2_write_state(e, s.vol.data(), s.eta.data(), s.eta_prev.data(), s.s_area.data(), s.u.data(),
                                        s.qlag.data(), s.flags.data()) == 0, "write_state");
            check(fu_gpu_m2_begin(e, 0.01, &a, &b) == 0 && b == (uint64_t)n, "begin counts the wet cells");
            const uint32_t idx[2] = {(uint32_t)n / 2 - 1, 3};
            double got[8], back[4] = {1.25, -0.5, 7.0, 0.125}, again[8];
            check(fu_gpu_m2_gather_faces(e, idx, 2, got) == 0 && got[1] > 0.0, "gather_faces gives the open face its area");
            check(fu_gpu_m2_scatter_faces(e, idx, 2, back) == 0, "scatter_faces");
            check(fu_gpu_m2_gather_faces(e, idx, 2, again) == 0 && again[3] == 1.25 && again[7] == 7.0 &&
                  again[0] == got[0] && again[1] == got[1], "a write-back replaces the flux and nothing else gathered");
            double cells[8];
            check(fu_gpu_m2_gather_cells(e, idx, 2, cells) == 0 && cells[0] == s.vol[idx[0]] && cells[5] == s.eta[idx[1]],
                  "gather_cells gives volume and stage");
            fu_gpu_m2_destroy(e);
        }
    }

    // Stoker's dam break, both physics, with and without friction.
    const State dam(strip, stage);
    problem("dam break swe-hll-tsg", strip, hll, dam, 300, 0.3, have_device, device, false);
    problem("dam break swe-sx (explicit faces)", strip, sx, dam, 300, 0.3, have_device, device, false);
    problem("dam break swe-hll-tsg, Manning 0.02", rough, hll, dam, 300, 0.3, have_device, device, false);
    problem("dam break swe-sx, Manning 0.02", rough, sx, dam, 300, 0.3, have_device, device, false);

    // Dam break onto a dry bed over steps in the bed: wetting, drying and the limiter at work.
    {
        std::vector<double> beds(n), st(n);
        for (int i = 0; i < n; ++i) {
            beds[i] = 0.37 * ((i * 7) % 5) + (i > 300 ? 1.5 : 0.0);
            st[i] = i < 100 ? 9.3 : beds[i];
        }
        const Strip bumpy(beds, dx, 40.0, 0.03f);
        const State wetting(bumpy, st);
        problem("dry-bed dam break over steps swe-hll-tsg", bumpy, hll, wetting, 600, 0.3, have_device, device, false);
        problem("dry-bed dam break over steps swe-sx", bumpy, sx, wetting, 600, 0.3, have_device, device, false);
        // Far too large a step: the scheme is unstable, and still no cell may go below zero.
        problem("the same at 20 times the stable step", bumpy, hll, wetting, 200, 6.0, have_device, device, false);
    }

    // Ten ponds at rest, each at its own level, behind sills that stay dry. (Elevations that a
    // float holds exactly, so the tables and the stages agree; the Rust tests use awkward ones.)
    {
        std::vector<double> beds(n), st(n);
        for (int i = 0; i < n; ++i) {
            const int k = i % 40;
            beds[i] = 0.125 * (k < 20 ? 20 - k : k - 20) + 0.375;
            const double pond = 1.375 + 0.0625 * (i / 40);
            st[i] = pond > beds[i] ? pond : beds[i];
        }
        const Strip ponds(beds, dx, 7.3, 0.0f);
        const State rest(ponds, st);
        problem("ponds at rest swe-hll-tsg", ponds, hll, rest, 400, 0.3, have_device, device, true);
        problem("ponds at rest swe-sx", ponds, sx, rest, 400, 0.3, have_device, device, true);
    }

    // Stiff cells: a few short cells in the strip make swe-sx flag cells for its islands.
    {
        std::vector<double> lens(n, 2.5);
        for (int i = 220; i < 226; ++i) lens[i] = 0.05;
        const Strip stiff(flat, lens, 40.0, 0.0f);
        const State s(stiff, stage);
        void* e = fu_gpu_m2_create(&stiff.raw, &sx, -1, err, sizeof(err));
        check(e != nullptr, "stiff strip on the host reference");
        if (e) {
            uint64_t flagged = 0, wet = 0;
            std::vector<uint8_t> flags(n, 9);
            check(fu_gpu_m2_write_state(e, s.vol.data(), s.eta.data(), s.eta_prev.data(), s.s_area.data(), s.u.data(),
                                        s.qlag.data(), s.flags.data()) == 0, "write_state (stiff)");
            check(fu_gpu_m2_begin(e, 0.04, &flagged, &wet) == 0 && fu_gpu_m2_read_flags(e, flags.data()) == 0, "begin (stiff)");
            uint64_t counted = 0;
            for (uint8_t f : flags) counted += f != 0;
            check(flagged > 0 && flagged < 40 && counted == flagged, "the short cells are flagged, and only a few cells are");
            std::printf("      stiff strip: %llu of %d cells flagged at dt 0.04 s\n", (unsigned long long)flagged, n);
            fu_gpu_m2_destroy(e);
        }
        if (have_device) {
            void* g = fu_gpu_m2_create(&stiff.raw, &sx, device, err, sizeof(err));
            void* h = fu_gpu_m2_create(&stiff.raw, &sx, -1, err, sizeof(err));
            check(g && h, "stiff strip on both");
            if (g && h) {
                uint64_t fg = 0, wg = 0, fh = 0, wh = 0;
                std::vector<uint8_t> a(n), b(n);
                for (void* e2 : {g, h})
                    fu_gpu_m2_write_state(e2, s.vol.data(), s.eta.data(), s.eta_prev.data(), s.s_area.data(), s.u.data(),
                                          s.qlag.data(), s.flags.data());
                const bool ran = fu_gpu_m2_begin(g, 0.04, &fg, &wg) == 0 && fu_gpu_m2_begin(h, 0.04, &fh, &wh) == 0 &&
                                 fu_gpu_m2_read_flags(g, a.data()) == 0 && fu_gpu_m2_read_flags(h, b.data()) == 0;
                check(ran && fg == fh && wg == wh && a == b, "device and host flag the same cells");
            }
            if (g) fu_gpu_m2_destroy(g);
            if (h) fu_gpu_m2_destroy(h);
        }
    }

    std::printf("%s  %d checks, %d failed%s\n", failures == 0 ? "PASS" : "FAIL", checks, failures,
                have_device ? "" : " (host reference only)");
    return failures == 0 ? 0 : 1;
}
