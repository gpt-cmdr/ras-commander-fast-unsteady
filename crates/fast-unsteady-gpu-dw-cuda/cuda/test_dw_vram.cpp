// MIT License — Live Verification & 500k Benchmark for Full VRAM-Resident P06 2D DW Engine
//
// Tests:
//   1. Exact HEC-RAS 7.0.2 2D DW Parity Test (30x30 = 900 cells, 12 steps):
//      - Nonlinear subgrid cell-volume HTABs + face area/perimeter/Manning HTABs
//      - Exact dw_gradient least-squares tangential stencils
//      - Wetting front across dry upland + incised channel + Flux + Stage + NormalDepth BCs + Rain
//      - Compares VRAM-resident `fu_gpu_dw_step` against exact FP64 CPU 7.0.2 DW reference:
//        verifies max |WSE_vram - WSE_cpu| < 1e-5 ft and relative volume conservation < 1e-12.
//   0. Golden vectors written by the Rust engine (`dw_golden_vectors.h`): the table and face-stage
//      rules of the CPU reference in this file bit for bit, and eight steps of a 20-cell valley on
//      the reference (no GPU needed) and on the device.
//   1c. Per-step device water-surface envelope equals a host envelope sampled every step.
//   1d. Per-step device face-velocity envelope: refusal before start, the solved-flag rule,
//       inflow faces recorded, finite records, restart.
//   1e. Device dry-step rule: dry and unfed steps left unsolved, fed steps solved, rule off.
//   2. `MemoryBudget` enforcement on `fu_gpu_dw_create`.
//   3. Full 500,000-cell (800x625, 1,001,425 faces) 10-Step Wetting-Front 2D DW Benchmark
//      with 30-knot CSR HTABs, 2-3 Casulli inner Newton iters/step, tol=1e-6 and tol=1e-9.
//   4. Step levers (opt-in front-local collapse and outer-2 skip; the default certified Krylov
//      stop, and that stop at 1e-5 ft) on the same wetting front: every step succeeds within
//      0.02 ft of the lever-free stages, and a malformed lever setting is refused at create.

#include "agmg_plugin.h"
#include "dw_golden_vectors.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <utility>
#include <vector>

static constexpr double MANNING_ENGLISH_SCALE = 0.6729843849755062;
static constexpr double GRADIENT_ROOT_FLOOR = 1e-6;
static constexpr double MINIMUM_FACE_RADIUS_FT = 1e-6;
static constexpr double MINIMUM_NORMAL_SLOPE = 1e-10;
static constexpr double RESIDUAL_AREA_FRACTION = 0.1;

struct DwTestMesh {
    int32_t nx = 0, ny = 0;
    int32_t num_cells = 0;
    int32_t num_faces = 0;
    double dx = 50.0;

    std::vector<float> cell_min_elev;
    std::vector<float> cell_own_bed;  // empty: no lowered bed
    std::vector<float> cell_surface_area;
    std::vector<double> initial_stage;

    std::vector<int32_t> upper_row_ptr;
    std::vector<int32_t> upper_col_idx;

    std::vector<int32_t> face_cell_a;
    std::vector<int32_t> face_cell_b;
    std::vector<float> face_length;
    std::vector<float> face_min_elev;
    std::vector<double> face_inv_dist;
    std::vector<double> face_output_inv_dist;
    std::vector<int32_t> face_upper_slot;
    std::vector<uint8_t> face_is_boundary;
    std::vector<int8_t> face_boundary_sign;
    std::vector<uint8_t> face_type;

    std::vector<uint32_t> cell_face_offsets;
    std::vector<uint32_t> cell_face_entries;

    std::vector<int32_t> grad_row_ptr;
    std::vector<int32_t> grad_nbr_face;
    std::vector<double> grad_weight;

    std::vector<uint32_t> cell_htab_offsets;
    std::vector<float> cell_htab_elev;
    std::vector<float> cell_htab_vol;

    std::vector<uint32_t> face_htab_offsets;
    std::vector<float> face_htab_elev;
    std::vector<float> face_htab_area;
    std::vector<float> face_htab_perim;
    std::vector<float> face_htab_manning_n;

    std::vector<int32_t> west_faces;
    std::vector<int32_t> east_faces;

    FuGpuDwMeshDesc desc() const {
        FuGpuDwMeshDesc d{};
        d.abi_version = FU_GPU_DW_ABI_VERSION;
        d.num_cells = num_cells;
        d.num_faces = num_faces;
        d.upper_nnz = static_cast<int32_t>(upper_col_idx.size());
        d.cell_min_elev = cell_min_elev.data();
        d.cell_own_bed = cell_own_bed.empty() ? nullptr : cell_own_bed.data();
        d.cell_surface_area = cell_surface_area.data();
        d.initial_stage = initial_stage.data();
        d.upper_row_ptr = upper_row_ptr.data();
        d.upper_col_idx = upper_col_idx.data();
        d.face_cell_a = face_cell_a.data();
        d.face_cell_b = face_cell_b.data();
        d.face_length = face_length.data();
        d.face_min_elev = face_min_elev.data();
        d.face_inv_dist = face_inv_dist.data();
        d.face_output_inv_dist = face_output_inv_dist.data();
        d.face_upper_slot = face_upper_slot.data();
        d.face_is_boundary = face_is_boundary.data();
        d.face_boundary_sign = face_boundary_sign.data();
        d.face_type = face_type.data();
        d.cell_face_offsets = cell_face_offsets.data();
        d.cell_face_entries = cell_face_entries.data();
        d.grad_row_ptr = grad_row_ptr.data();
        d.grad_nbr_face = grad_nbr_face.data();
        d.grad_weight = grad_weight.data();
        d.cell_htab_offsets = cell_htab_offsets.data();
        d.cell_htab_elev = cell_htab_elev.data();
        d.cell_htab_vol = cell_htab_vol.data();
        d.face_htab_offsets = face_htab_offsets.data();
        d.face_htab_elev = face_htab_elev.data();
        d.face_htab_area = face_htab_area.data();
        d.face_htab_perim = face_htab_perim.data();
        d.face_htab_manning_n = face_htab_manning_n.data();
        return d;
    }
};

// Build a synthetic rectangular 2D flow area matching HEC-RAS 7.0.2 conventions:
// - Sloping valley from west to east with meandering incised central channel
// - Nonlinear piecewise-linear subgrid cell-volume curves (`num_knots` knots)
// - Nonlinear subgrid face area/wetted-perimeter/Manning-n curves (`num_knots` knots)
// - Exact 7.0.2 least-squares `dw_gradient` tangential stencils from CCW cell face rings
static DwTestMesh build_synthetic_dw_mesh(int32_t nx, int32_t ny, double dx, int32_t num_knots,
                                          bool include_ns_boundaries) {
    DwTestMesh m;
    m.nx = nx;
    m.ny = ny;
    m.dx = dx;
    m.num_cells = nx * ny;
    const int32_t n = m.num_cells;
    const float cell_area = static_cast<float>(dx * dx);

    m.cell_min_elev.resize(static_cast<size_t>(n));
    m.cell_surface_area.assign(static_cast<size_t>(n), cell_area);
    m.initial_stage.resize(static_cast<size_t>(n));

    for (int32_t y = 0; y < ny; ++y) {
        double cy = (static_cast<double>(y) + 0.5) / static_cast<double>(ny);
        for (int32_t x = 0; x < nx; ++x) {
            double cx = (static_cast<double>(x) + 0.5) / static_cast<double>(nx);
            int32_t id = y * nx + x;
            double slope = 104.0 - 4.0 * cx;
            double chan_center = 0.5 + 0.08 * std::sin(2.0 * 3.141592653589793 * cx);
            double bank = (std::fabs(cy - chan_center) < 0.14) ? 0.0 : 3.0;
            float z0 = static_cast<float>(slope + bank);
            m.cell_min_elev[static_cast<size_t>(id)] = z0;
            m.initial_stage[static_cast<size_t>(id)] = static_cast<double>(z0);
        }
    }

    // Build faces:
    //   interior x-faces: ny * (nx - 1), normal (+1, 0)
    //   interior y-faces: (ny - 1) * nx, normal (0, +1)
    //   west boundary: ny, normal (-1, 0)
    //   east boundary: ny, normal (+1, 0)
    //   optional south/north boundaries: 2 * nx
    int32_t int_x_cnt = ny * (nx - 1);
    int32_t int_y_cnt = (ny - 1) * nx;
    int32_t bnd_cnt = 2 * ny + (include_ns_boundaries ? 2 * nx : 0);
    int32_t nf = int_x_cnt + int_y_cnt + bnd_cnt;
    m.num_faces = nf;

    m.face_cell_a.resize(static_cast<size_t>(nf));
    m.face_cell_b.resize(static_cast<size_t>(nf));
    m.face_length.assign(static_cast<size_t>(nf), static_cast<float>(dx));
    m.face_min_elev.resize(static_cast<size_t>(nf));
    m.face_inv_dist.assign(static_cast<size_t>(nf), 1.0 / dx);
    m.face_output_inv_dist.assign(static_cast<size_t>(nf), 1.0 / dx);
    m.face_upper_slot.assign(static_cast<size_t>(nf), -1);
    m.face_is_boundary.assign(static_cast<size_t>(nf), 0);
    m.face_boundary_sign.assign(static_cast<size_t>(nf), 0);
    m.face_type.assign(static_cast<size_t>(nf), 0);

    std::vector<double> fnx(static_cast<size_t>(nf), 0.0), fny(static_cast<size_t>(nf), 0.0);

    auto int_x_id = [&](int32_t x, int32_t y) -> int32_t { return y * (nx - 1) + x; };
    auto int_y_id = [&](int32_t x, int32_t y) -> int32_t { return int_x_cnt + y * nx + x; };
    int32_t west_base = int_x_cnt + int_y_cnt;
    int32_t east_base = west_base + ny;
    int32_t south_base = east_base + ny;
    int32_t north_base = south_base + nx;

    for (int32_t y = 0; y < ny; ++y) {
        for (int32_t x = 0; x < nx - 1; ++x) {
            int32_t f = int_x_id(x, y);
            int32_t a = y * nx + x, b = a + 1;
            m.face_cell_a[static_cast<size_t>(f)] = a;
            m.face_cell_b[static_cast<size_t>(f)] = b;
            m.face_min_elev[static_cast<size_t>(f)] = std::max(m.cell_min_elev[a], m.cell_min_elev[b]);
            fnx[static_cast<size_t>(f)] = 1.0;
            fny[static_cast<size_t>(f)] = 0.0;
        }
    }
    for (int32_t y = 0; y < ny - 1; ++y) {
        for (int32_t x = 0; x < nx; ++x) {
            int32_t f = int_y_id(x, y);
            int32_t a = y * nx + x, b = a + nx;
            m.face_cell_a[static_cast<size_t>(f)] = a;
            m.face_cell_b[static_cast<size_t>(f)] = b;
            m.face_min_elev[static_cast<size_t>(f)] = std::max(m.cell_min_elev[a], m.cell_min_elev[b]);
            fnx[static_cast<size_t>(f)] = 0.0;
            fny[static_cast<size_t>(f)] = 1.0;
        }
    }
    m.west_faces.resize(static_cast<size_t>(ny));
    m.east_faces.resize(static_cast<size_t>(ny));
    for (int32_t y = 0; y < ny; ++y) {
        int32_t fw = west_base + y;
        int32_t cw = y * nx;
        m.west_faces[static_cast<size_t>(y)] = fw;
        m.face_cell_a[static_cast<size_t>(fw)] = cw;
        m.face_cell_b[static_cast<size_t>(fw)] = n + y;
        m.face_min_elev[static_cast<size_t>(fw)] = m.cell_min_elev[cw];
        m.face_is_boundary[static_cast<size_t>(fw)] = 1;
        m.face_boundary_sign[static_cast<size_t>(fw)] = 1;
        m.face_type[static_cast<size_t>(fw)] = 1;
        fnx[static_cast<size_t>(fw)] = -1.0;

        int32_t fe = east_base + y;
        int32_t ce = y * nx + (nx - 1);
        m.east_faces[static_cast<size_t>(y)] = fe;
        m.face_cell_a[static_cast<size_t>(fe)] = ce;
        m.face_cell_b[static_cast<size_t>(fe)] = n + ny + y;
        m.face_min_elev[static_cast<size_t>(fe)] = m.cell_min_elev[ce];
        m.face_is_boundary[static_cast<size_t>(fe)] = 1;
        m.face_boundary_sign[static_cast<size_t>(fe)] = 1;
        m.face_type[static_cast<size_t>(fe)] = 1;
        fnx[static_cast<size_t>(fe)] = 1.0;
    }
    if (include_ns_boundaries) {
        for (int32_t x = 0; x < nx; ++x) {
            int32_t fs = south_base + x;
            int32_t cs = x;
            m.face_cell_a[static_cast<size_t>(fs)] = cs;
            m.face_cell_b[static_cast<size_t>(fs)] = n + 2 * ny + x;
            m.face_min_elev[static_cast<size_t>(fs)] = m.cell_min_elev[cs];
            m.face_is_boundary[static_cast<size_t>(fs)] = 1;
            m.face_boundary_sign[static_cast<size_t>(fs)] = 1;
            m.face_type[static_cast<size_t>(fs)] = 1;
            fny[static_cast<size_t>(fs)] = -1.0;

            int32_t fn = north_base + x;
            int32_t cn = (ny - 1) * nx + x;
            m.face_cell_a[static_cast<size_t>(fn)] = cn;
            m.face_cell_b[static_cast<size_t>(fn)] = n + 2 * ny + nx + x;
            m.face_min_elev[static_cast<size_t>(fn)] = m.cell_min_elev[cn];
            m.face_is_boundary[static_cast<size_t>(fn)] = 1;
            m.face_boundary_sign[static_cast<size_t>(fn)] = 1;
            m.face_type[static_cast<size_t>(fn)] = 1;
            fny[static_cast<size_t>(fn)] = 1.0;
        }
    }

    // Build CCW cell-face CSR adjacency (South, East, North, West around each quad cell).
    m.cell_face_offsets.assign(static_cast<size_t>(n) + 1, 0u);
    m.cell_face_entries.reserve(static_cast<size_t>(n) * 4);
    auto pack_cf = [](int32_t f, int8_t orient) -> uint32_t {
        return static_cast<uint32_t>(f) | ((orient < 0) ? 0x80000000u : 0u);
    };
    for (int32_t y = 0; y < ny; ++y) {
        for (int32_t x = 0; x < nx; ++x) {
            int32_t c = y * nx + x;
            if (y > 0) m.cell_face_entries.push_back(pack_cf(int_y_id(x, y - 1), -1));
            else if (include_ns_boundaries) m.cell_face_entries.push_back(pack_cf(south_base + x, 1));
            if (x + 1 < nx) m.cell_face_entries.push_back(pack_cf(int_x_id(x, y), 1));
            else m.cell_face_entries.push_back(pack_cf(east_base + y, 1));
            if (y + 1 < ny) m.cell_face_entries.push_back(pack_cf(int_y_id(x, y), 1));
            else if (include_ns_boundaries) m.cell_face_entries.push_back(pack_cf(north_base + x, 1));
            if (x > 0) m.cell_face_entries.push_back(pack_cf(int_x_id(x - 1, y), -1));
            else m.cell_face_entries.push_back(pack_cf(west_base + y, 1));
            m.cell_face_offsets[static_cast<size_t>(c + 1)] = static_cast<uint32_t>(m.cell_face_entries.size());
        }
    }

    // Build upper-triangle CSR (diagonal first per row, strictly ascending columns).
    m.upper_row_ptr.assign(static_cast<size_t>(n) + 1, 0);
    m.upper_col_idx.reserve(static_cast<size_t>(n) * 3);
    for (int32_t y = 0; y < ny; ++y) {
        for (int32_t x = 0; x < nx; ++x) {
            int32_t c = y * nx + x;
            m.upper_col_idx.push_back(c);
            if (x + 1 < nx) {
                int32_t f = int_x_id(x, y);
                m.face_upper_slot[static_cast<size_t>(f)] = static_cast<int32_t>(m.upper_col_idx.size());
                m.upper_col_idx.push_back(c + 1);
            }
            if (y + 1 < ny) {
                int32_t f = int_y_id(x, y);
                m.face_upper_slot[static_cast<size_t>(f)] = static_cast<int32_t>(m.upper_col_idx.size());
                m.upper_col_idx.push_back(c + nx);
            }
            m.upper_row_ptr[static_cast<size_t>(c + 1)] = static_cast<int32_t>(m.upper_col_idx.size());
        }
    }

    // Build exact HEC-RAS 7.0.2 `dw_gradient.rs` least-squares tangential stencil CSR.
    std::vector<std::vector<std::pair<int32_t, double>>> tangents(static_cast<size_t>(nf));
    for (int32_t cell = 0; cell < n; ++cell) {
        uint32_t fs = m.cell_face_offsets[static_cast<size_t>(cell)];
        uint32_t fe = m.cell_face_offsets[static_cast<size_t>(cell + 1)];
        int32_t deg = static_cast<int32_t>(fe - fs);
        if (deg < 3) continue;
        for (int32_t i = 0; i < deg; ++i) {
            int32_t f0 = static_cast<int32_t>(m.cell_face_entries[fs + ((i + deg - 1) % deg)] & 0x7FFFFFFFu);
            int32_t f1 = static_cast<int32_t>(m.cell_face_entries[fs + i] & 0x7FFFFFFFu);
            int32_t f2 = static_cast<int32_t>(m.cell_face_entries[fs + ((i + 1) % deg)] & 0x7FFFFFFFu);
            int32_t nbr[3] = {f0, f1, f2};
            double nx0 = fnx[f0], ny0 = fny[f0];
            double nx1 = fnx[f1], ny1 = fny[f1];
            double nx2 = fnx[f2], ny2 = fny[f2];
            double xx = (nx0 * nx0 + nx1 * nx1) + nx2 * nx2;
            double xy = (nx0 * ny0 + nx1 * ny1) + nx2 * ny2;
            double yy = (ny0 * ny0 + ny1 * ny1) + ny2 * ny2;
            double det = xx * yy - xy * xy;
            if (std::fabs(det) < 1e-10) continue;
            double inv = 1.0 / det;
            double vx = nx1, vy = ny1;
            double x_coef = (-vx * xy - yy * vy) * inv;
            double y_coef = (xx * vx + xy * vy) * inv;
            double nxs[3] = {nx0, nx1, nx2}, nys[3] = {ny0, ny1, ny2};
            auto& tan = tangents[static_cast<size_t>(f1)];
            for (int t = 0; t < 3; ++t) {
                double coeff = nxs[t] * x_coef + nys[t] * y_coef;
                if (std::fabs(coeff) <= 1e-15) continue;
                double w = 0.5 * coeff;
                bool found = false;
                for (auto& kv : tan) {
                    if (kv.first == nbr[t]) { kv.second += w; found = true; break; }
                }
                if (!found) tan.push_back({nbr[t], w});
            }
        }
    }
    m.grad_row_ptr.assign(static_cast<size_t>(nf) + 1, 0);
    for (int32_t f = 0; f < nf; ++f) {
        auto& tan = tangents[static_cast<size_t>(f)];
        std::sort(tan.begin(), tan.end());
        for (const auto& kv : tan) {
            m.grad_nbr_face.push_back(kv.first);
            m.grad_weight.push_back(kv.second);
        }
        m.grad_row_ptr[static_cast<size_t>(f + 1)] = static_cast<int32_t>(m.grad_nbr_face.size());
    }

    // Build nonlinear subgrid cell-volume HTABs (`num_knots` knots per cell).
    m.cell_htab_offsets.assign(static_cast<size_t>(n) + 1, 0u);
    m.cell_htab_elev.resize(static_cast<size_t>(n) * static_cast<size_t>(num_knots));
    m.cell_htab_vol.resize(static_cast<size_t>(n) * static_cast<size_t>(num_knots));
    for (int32_t c = 0; c < n; ++c) {
        size_t base = static_cast<size_t>(c) * static_cast<size_t>(num_knots);
        double z0 = static_cast<double>(m.cell_min_elev[c]);
        double vol = 0.0;
        double prev_d = 0.0;
        for (int32_t k = 0; k < num_knots; ++k) {
            double frac = static_cast<double>(k) / static_cast<double>(num_knots - 1);
            double depth = 12.0 * frac * frac; // denser near bed for subgrid realism
            if (k > 0) {
                double mid_d = 0.5 * (prev_d + depth);
                // Smoothly growing wetted area fraction from 12% in trough to 100% above 2.5 ft
                double a_frac = std::min(1.0, 0.12 + 0.88 * std::pow(std::min(mid_d / 2.5, 1.0), 1.3));
                vol += a_frac * static_cast<double>(cell_area) * (depth - prev_d);
            }
            m.cell_htab_elev[base + static_cast<size_t>(k)] = static_cast<float>(z0 + depth);
            m.cell_htab_vol[base + static_cast<size_t>(k)] = static_cast<float>(vol);
            prev_d = depth;
        }
        m.cell_htab_offsets[static_cast<size_t>(c + 1)] = static_cast<uint32_t>(base + static_cast<size_t>(num_knots));
    }

    // Build nonlinear subgrid face hydraulics HTABs (`num_knots` knots per face).
    m.face_htab_offsets.assign(static_cast<size_t>(nf) + 1, 0u);
    size_t ftotal = static_cast<size_t>(nf) * static_cast<size_t>(num_knots);
    m.face_htab_elev.resize(ftotal);
    m.face_htab_area.resize(ftotal);
    m.face_htab_perim.resize(ftotal);
    m.face_htab_manning_n.resize(ftotal);
    for (int32_t f = 0; f < nf; ++f) {
        size_t base = static_cast<size_t>(f) * static_cast<size_t>(num_knots);
        double z0 = static_cast<double>(m.face_min_elev[f]);
        double area = 0.0;
        double prev_d = 0.0;
        for (int32_t k = 0; k < num_knots; ++k) {
            double frac = static_cast<double>(k) / static_cast<double>(num_knots - 1);
            double depth = 12.0 * frac * frac;
            double width_frac = (k == 0) ? 0.0 : std::min(1.0, 0.25 + 0.75 * std::min(depth / 2.0, 1.0));
            if (k > 0) {
                double mid_wf = std::min(1.0, 0.25 + 0.75 * std::min(0.5 * (prev_d + depth) / 2.0, 1.0));
                area += (mid_wf * dx) * (depth - prev_d);
            }
            double perim = (k == 0) ? 0.0 : (width_frac * dx + 2.0 * depth);
            double manning = (depth < 1.5) ? 0.032 : 0.042;
            m.face_htab_elev[base + static_cast<size_t>(k)] = static_cast<float>(z0 + depth);
            m.face_htab_area[base + static_cast<size_t>(k)] = static_cast<float>(area);
            m.face_htab_perim[base + static_cast<size_t>(k)] = static_cast<float>(perim);
            m.face_htab_manning_n[base + static_cast<size_t>(k)] = static_cast<float>(manning);
            prev_d = depth;
        }
        m.face_htab_offsets[static_cast<size_t>(f + 1)] = static_cast<uint32_t>(base + static_cast<size_t>(num_knots));
    }

    return m;
}

// ============================================================================
// Independent Exact FP64 CPU Reference Implementation of HEC-RAS 7.0.2 DW
// ============================================================================

static std::pair<double, double> cpu_cell_storage(const DwTestMesh& m, int32_t c, double z) {
    uint32_t s = m.cell_htab_offsets[c], e = m.cell_htab_offsets[c + 1];
    int32_t len = static_cast<int32_t>(e - s);
    if (len == 0 || std::isnan(z)) return {0.0, 0.0};
    int32_t lo = 0, hi = len;
    while (lo < hi) {
        int32_t mid = (lo + hi) >> 1;
        if (static_cast<double>(m.cell_htab_elev[s + mid]) < z) lo = mid + 1;
        else hi = mid;
    }
    int32_t upper = std::max(lo, 1);
    double lz = static_cast<double>(m.cell_htab_elev[s + upper - 1]);
    double lv = static_cast<double>(m.cell_htab_vol[s + upper - 1]);
    double slope = (upper < len)
        ? ((static_cast<double>(m.cell_htab_vol[s + upper]) - lv) /
           (static_cast<double>(m.cell_htab_elev[s + upper]) - lz))
        : static_cast<double>(m.cell_surface_area[c]);
    double vol = (z <= static_cast<double>(m.cell_htab_elev[s])) ? 0.0 : (lv + (z - lz) * slope);
    return {vol, slope};
}

static void cpu_face_section(const DwTestMesh& m, int32_t f, double z,
                             double& area_out, double& n_out, double& r_out) {
    uint32_t s = m.face_htab_offsets[f], e = m.face_htab_offsets[f + 1];
    int32_t len = static_cast<int32_t>(e - s);
    if (len == 0 || std::isnan(z)) { area_out = n_out = r_out = 0.0; return; }
    auto hr = [](float a, float p) -> double { return (p > 0.0f) ? static_cast<double>(a / p) : 0.0; };
    auto rough = [](double raw) -> double { return static_cast<double>(static_cast<float>(raw * MANNING_ENGLISH_SCALE)); };
    if (z <= static_cast<double>(m.face_htab_elev[s])) {
        area_out = static_cast<double>(m.face_htab_area[s]);
        n_out = rough(static_cast<double>(m.face_htab_manning_n[s]));
        r_out = hr(m.face_htab_area[s], m.face_htab_perim[s]);
        return;
    }
    int32_t lo = 0, hi = len;
    while (lo < hi) {
        int32_t mid = (lo + hi) >> 1;
        if (static_cast<double>(m.face_htab_elev[s + mid]) < z) lo = mid + 1;
        else hi = mid;
    }
    int32_t upper = lo;
    uint32_t li = s + upper - 1;
    double lz = static_cast<double>(m.face_htab_elev[li]);
    double la = static_cast<double>(m.face_htab_area[li]);
    double lr = hr(m.face_htab_area[li], m.face_htab_perim[li]);
    if (upper < len) {
        uint32_t ui = s + upper;
        double hz = static_cast<double>(m.face_htab_elev[ui]);
        double ha = static_cast<double>(m.face_htab_area[ui]);
        double frac = (hz - z) / (lz - hz);
        double hrad = hr(m.face_htab_area[ui], m.face_htab_perim[ui]);
        double ln = rough(static_cast<double>(m.face_htab_manning_n[li]));
        double hn = rough(static_cast<double>(m.face_htab_manning_n[ui]));
        area_out = ha + (ha - la) * frac;
        n_out = hn + (hn - ln) * frac;
        r_out = hrad + (hrad - lr) * frac;
        return;
    }
    double da = z - lz;
    double area = la + da * static_cast<double>(m.face_length[f]);
    area_out = area;
    n_out = rough(static_cast<double>(m.face_htab_manning_n[li]));
    r_out = (lr > 0.0) ? (lr * area / la) : da;
}

static double cpu_interior_face_stage(double sa, double sb, double inv_a, double inv_b,
                                      double own_a, double own_b, double finv) {
    if (sa == sb) return sa;
    double upper = (sa >= sb) ? sa : sb;
    double lower = (sa >= sb) ? sb : sa;
    double inv_hi = (sa >= sb) ? inv_a : inv_b;
    double bed_diff = (sa >= sb) ? own_a - own_b : own_b - own_a;
    double depth = upper - inv_hi;
    double transition = bed_diff + bed_diff;
    if (bed_diff <= 0.0 || upper <= finv || depth >= transition) return upper;
    double base = std::max(finv, lower);
    double base_depth = base - inv_hi;
    double limited = base + (depth * depth - base_depth * base_depth) / transition;
    double interp = (depth > bed_diff)
        ? (((transition - depth) * limited + (depth - bed_diff) * upper) / bed_diff)
        : limited;
    return std::min(upper, interp);
}

// Exact dense Cholesky for 900-cell CPU reference (machine precision ~1e-15).
static void cpu_dense_cholesky_solve(int32_t n,
                                     const std::vector<int32_t>& rp,
                                     const std::vector<int32_t>& ci,
                                     const std::vector<double>& val,
                                     const std::vector<double>& rhs,
                                     std::vector<double>& x) {
    // Use banded Cholesky (bandwidth = nx for 30x30 grid -> ~30x30*900 = 810k flops, < 0.2 ms!)
    int32_t bw = 0;
    for (int32_t i = 0; i < n; ++i) {
        for (int32_t k = rp[i]; k < rp[i + 1]; ++k) {
            bw = std::max(bw, ci[k] - i);
        }
    }
    int32_t stride = bw + 1;
    std::vector<double> L(static_cast<size_t>(n) * static_cast<size_t>(stride), 0.0);
    // Store lower band: L[row * stride + (row - col)] for col <= row
    for (int32_t i = 0; i < n; ++i) {
        for (int32_t k = rp[i]; k < rp[i + 1]; ++k) {
            int32_t j = ci[k]; // j >= i
            L[static_cast<size_t>(j) * stride + (j - i)] = val[k];
        }
    }
    for (int32_t j = 0; j < n; ++j) {
        double sum = L[static_cast<size_t>(j) * stride];
        for (int32_t off = 1; off <= std::min(j, bw); ++off) {
            double v = L[static_cast<size_t>(j) * stride + off];
            sum -= v * v;
        }
        double d = std::sqrt(std::max(sum, 1e-300));
        L[static_cast<size_t>(j) * stride] = d;
        int32_t i_max = std::min(n - 1, j + bw);
        for (int32_t i = j + 1; i <= i_max; ++i) {
            double s = L[static_cast<size_t>(i) * stride + (i - j)];
            int32_t k_min = std::max(0, i - bw);
            for (int32_t k = k_min; k < j; ++k) {
                s -= L[static_cast<size_t>(i) * stride + (i - k)] *
                     L[static_cast<size_t>(j) * stride + (j - k)];
            }
            L[static_cast<size_t>(i) * stride + (i - j)] = s / d;
        }
    }
    x = rhs;
    for (int32_t i = 0; i < n; ++i) {
        double s = x[i];
        for (int32_t off = 1; off <= std::min(i, bw); ++off) {
            s -= L[static_cast<size_t>(i) * stride + off] * x[i - off];
        }
        x[i] = s / L[static_cast<size_t>(i) * stride];
    }
    for (int32_t i = n - 1; i >= 0; --i) {
        double s = x[i];
        int32_t k_max = std::min(n - 1, i + bw);
        for (int32_t k = i + 1; k <= k_max; ++k) {
            s -= L[static_cast<size_t>(k) * stride + (k - i)] * x[k];
        }
        x[i] = s / L[static_cast<size_t>(i) * stride];
    }
}

static void cpu_reference_dw_step(const DwTestMesh& m,
                                  const FuGpuDwStepInput& in,
                                  std::vector<double>& stage,
                                  std::vector<double>& discharge,
                                  int32_t& iters_out) {
    const int32_t n = m.num_cells;
    const int32_t nf = m.num_faces;
    const double dt = in.dt;
    const double implicit_dt = in.theta * dt;
    const double explicit_dt = (1.0 - in.theta) * dt;

    std::vector<uint8_t> ftype(nf, FU_GPU_DW_FACE_CLOSED);
    std::vector<double> fng(nf, 0.0), fconv(nf, 0.0), fcorr(nf, 0.0), fbc(nf, 0.0);
    std::vector<double> fcond(nf, 0.0), fw(nf, 0.0), fow(nf, 0.0);

    for (int32_t f = 0; f < nf; ++f) {
        if (m.face_is_boundary[f]) continue;
        int32_t a = m.face_cell_a[f], b = m.face_cell_b[f];
        const std::vector<float>& own = m.cell_own_bed.empty() ? m.cell_min_elev : m.cell_own_bed;
        double fz = cpu_interior_face_stage(stage[a], stage[b], m.cell_min_elev[a], m.cell_min_elev[b],
                                            own[a], own[b], m.face_min_elev[f]);
        double area, mn, r;
        cpu_face_section(m, f, fz, area, mn, r);
        if (r > MINIMUM_FACE_RADIUS_FT) {
            double r23 = std::pow(r, 2.0 / 3.0);
            fng[f] = (stage[b] - stage[a]) * m.face_inv_dist[f];
            fconv[f] = (area > 0.0 && mn > 0.0) ? ((r23 / mn) * area) : 0.0;
            ftype[f] = FU_GPU_DW_FACE_INTERIOR;
        }
    }
    for (int32_t k = 0; k < in.num_stage_faces; ++k) {
        const auto& bc = in.stage_faces[k];
        int32_t f = bc.face;
        int32_t a = m.face_cell_a[f], b = m.face_cell_b[f];
        int32_t cell = (a < n) ? a : b;
        double sign = static_cast<double>(m.face_boundary_sign[f]);
        double area, mn, r;
        cpu_face_section(m, f, bc.elevation, area, mn, r);
        ftype[f] = FU_GPU_DW_FACE_STAGE;
        fbc[f] = bc.elevation;
        if (r > MINIMUM_FACE_RADIUS_FT) {
            double r23 = std::pow(r, 2.0 / 3.0);
            fng[f] = sign * ((bc.elevation - stage[cell]) * m.face_inv_dist[f]);
            fconv[f] = (area > 0.0 && mn > 0.0) ? ((r23 / mn) * area) : 0.0;
            fcorr[f] = (fconv[f] > 0.0) ? ((r23 * area) / mn) : 0.0;
        }
    }
    for (int32_t k = 0; k < in.num_flux_faces; ++k) {
        const auto& bc = in.flux_faces[k];
        int32_t f = bc.face;
        ftype[f] = FU_GPU_DW_FACE_FLUX;
        fbc[f] = bc.discharge;
        double inv = static_cast<double>(m.face_min_elev[f]);
        if (std::isfinite(bc.face_stage) && bc.face_stage > inv) {
            int32_t a = m.face_cell_a[f], b = m.face_cell_b[f];
            bool ap = (a < n);
            double cs = stage[ap ? a : b];
            double g = std::max(cs, inv);
            fng[f] = ((ap ? g : cs) - (ap ? cs : g)) * m.face_inv_dist[f];
        }
    }
    for (int32_t k = 0; k < in.num_normal_depth_faces; ++k) {
        const auto& bc = in.normal_depth_faces[k];
        int32_t f = bc.face;
        int32_t a = m.face_cell_a[f], b = m.face_cell_b[f];
        int32_t cell = (a < n) ? a : b;
        double sign = static_cast<double>(m.face_boundary_sign[f]);
        double area, mn, r;
        cpu_face_section(m, f, stage[cell], area, mn, r);
        double conv = (area > 0.0 && r > 0.0 && mn > 0.0) ? ((std::pow(r, 2.0 / 3.0) / mn) * area) : 0.0;
        ftype[f] = FU_GPU_DW_FACE_FLUX;
        fbc[f] = (bc.energy_slope > MINIMUM_NORMAL_SLOPE)
            ? (sign * (conv * bc.energy_slope / std::sqrt(bc.energy_slope)))
            : 0.0;
    }
    for (int32_t f = 0; f < nf; ++f) {
        if ((ftype[f] == FU_GPU_DW_FACE_INTERIOR || ftype[f] == FU_GPU_DW_FACE_STAGE) && fconv[f] > 0.0) {
            double par = 0.0;
            for (int32_t k = m.grad_row_ptr[f]; k < m.grad_row_ptr[f + 1]; ++k) {
                par += m.grad_weight[k] * fng[m.grad_nbr_face[k]];
            }
            double perp = fng[f];
            double root = std::max(std::sqrt(std::sqrt(perp * perp + par * par)), GRADIENT_ROOT_FLOOR);
            double gf = 1.0 / root;
            fw[f] = (fconv[f] * implicit_dt) * gf * m.face_inv_dist[f];
            fow[f] = (fcorr[f] * implicit_dt) * gf * m.face_inv_dist[f];
            fcond[f] = (fconv[f] * gf) * m.face_inv_dist[f];
        }
    }

    std::vector<double> uval(m.upper_col_idx.size(), 0.0);
    std::vector<double> csum(n, 0.0), target(n, 0.0);
    for (int32_t i = 0; i < n; ++i) {
        target[i] = cpu_cell_storage(m, i, stage[i]).first + (in.source_rates ? dt * in.source_rates[i] : 0.0);
    }
    struct SFace { int32_t f, cell; double elev; };
    std::vector<SFace> sfaces;
    for (int32_t f = 0; f < nf; ++f) {
        int32_t a = m.face_cell_a[f], b = m.face_cell_b[f];
        if (ftype[f] == FU_GPU_DW_FACE_INTERIOR) {
            uval[m.face_upper_slot[f]] -= fw[f];
            csum[a] += fw[f];
            csum[b] += fw[f];
            if (explicit_dt != 0.0) {
                double vol = explicit_dt * fcond[f] * (stage[a] - stage[b]);
                target[a] -= vol;
                target[b] += vol;
            }
        } else if (ftype[f] == FU_GPU_DW_FACE_STAGE) {
            int32_t cell = (a < n) ? a : b;
            if (explicit_dt != 0.0) target[cell] -= explicit_dt * fcond[f] * (stage[cell] - fbc[f]);
            sfaces.push_back({f, cell, fbc[f]});
        } else if (ftype[f] == FU_GPU_DW_FACE_FLUX) {
            int32_t cell = (a < n) ? a : b;
            target[cell] -= dt * static_cast<double>(m.face_boundary_sign[f]) * fbc[f];
        }
    }

    std::vector<double> outer_stage = stage;
    std::vector<double> rhs(n), delta(n), pdiag(n), tgt_s(n), res_area(n);
    int32_t outer = 1, inner = 0, iters = 0;
    bool has_acc = false;
    while (true) {
        pdiag = csum;
        tgt_s = target;
        for (const auto& sf : sfaces) {
            double w = (outer > 1) ? fow[sf.f] : fw[sf.f];
            pdiag[sf.cell] += w;
            tgt_s[sf.cell] += w * sf.elev;
        }
        for (int32_t i = 0; i < n; ++i) {
            auto [vol, surf] = cpu_cell_storage(m, i, stage[i]);
            rhs[i] = tgt_s[i] - vol;
            double d = surf + pdiag[i];
            if (d == 0.0) d = static_cast<double>(m.cell_surface_area[i]);
            uval[m.upper_row_ptr[i]] = d;
            res_area[i] = std::max(surf, RESIDUAL_AREA_FRACTION * static_cast<double>(m.cell_surface_area[i]));
        }
        std::vector<double> pz(n, 0.0);
        for (int32_t i = 0; i < n; ++i) {
            int32_t s0 = m.upper_row_ptr[i], e0 = m.upper_row_ptr[i + 1];
            pz[i] += pdiag[i] * stage[i];
            for (int32_t k = s0 + 1; k < e0; ++k) {
                int32_t j = m.upper_col_idx[k];
                pz[i] += uval[k] * stage[j];
                pz[j] += uval[k] * stage[i];
            }
        }
        double max_vol = 0.0, max_rd = 0.0, max_corr = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            rhs[i] -= pz[i];
            double ar = std::fabs(rhs[i]);
            max_vol = std::max(max_vol, ar);
            if (stage[i] > static_cast<double>(m.cell_min_elev[i])) {
                max_rd = std::max(max_rd, ar / res_area[i]);
                max_corr = std::max(max_corr, std::fabs(stage[i] - outer_stage[i]));
            }
        }
        bool acc = has_acc;
        has_acc = false;
        if (acc || ((inner > 0 || max_vol == 0.0) && max_rd < in.volume_tolerance)) {
            if (max_corr < in.stage_tolerance || outer == in.max_iterations) break;
            outer_stage = stage;
            outer++;
            inner = 0;
            continue;
        }
        if (inner == in.max_iterations) break;
        if (inner == 0 && max_rd < in.volume_tolerance) has_acc = true;
        cpu_dense_cholesky_solve(n, m.upper_row_ptr, m.upper_col_idx, uval, rhs, delta);
        for (int32_t i = 0; i < n; ++i) stage[i] += delta[i];
        inner++;
        iters++;
    }

    discharge.assign(nf, 0.0);
    for (int32_t f = 0; f < nf; ++f) {
        int32_t a = m.face_cell_a[f], b = m.face_cell_b[f];
        if (ftype[f] == FU_GPU_DW_FACE_INTERIOR) discharge[f] = fcond[f] * (stage[a] - stage[b]);
        else if (ftype[f] == FU_GPU_DW_FACE_STAGE) {
            int32_t cell = (a < n) ? a : b;
            discharge[f] = fcond[f] * (stage[cell] - fbc[f]) * static_cast<double>(m.face_boundary_sign[f]);
        } else if (ftype[f] == FU_GPU_DW_FACE_FLUX) discharge[f] = fbc[f];
    }
    for (int32_t i = 0; i < n; ++i) {
        stage[i] = std::max(stage[i], static_cast<double>(m.cell_min_elev[i]));
    }
    iters_out = iters;
}

static FuGpuDwConfig default_dw_cfg(double tol) {
    FuGpuDwConfig cfg{};
    cfg.abi_version = FU_GPU_DW_ABI_VERSION;
    cfg.agmg.abi_version = FU_GPU_AGMG_ABI_VERSION;
    cfg.agmg.device_id = 0;
    cfg.agmg.max_vram_bytes = 0;
    cfg.agmg.tol = tol;
    cfg.agmg.max_iters = 120;
    cfg.agmg.cycle_mode = FU_GPU_AGMG_CYCLE_ADAPTIVE;
    cfg.agmg.precision_mode = FU_GPU_AGMG_PREC_MP_SAFE_F32_ALL;
    cfg.agmg.adaptive_switch_iters = 16;
    cfg.agmg.use_cuda_graph = 1;
    cfg.agmg.coarsest_max = 64;
    cfg.agmg.fuse_threshold = 512;
    cfg.agmg.freeze_steps = 20;
    cfg.agmg.beta = 0.25;
    cfg.agmg.mu_max = 4.0;
    cfg.manning_scale = MANNING_ENGLISH_SCALE;
    cfg.gradient_root_floor = GRADIENT_ROOT_FLOOR;
    cfg.min_face_radius_ft = MINIMUM_FACE_RADIUS_FT;
    cfg.residual_area_fraction = RESIDUAL_AREA_FRACTION;
    return cfg;
}

// ---- Golden vectors of the Rust engine ----------------------------------------------------------

static double golden_double(uint64_t bits) {
    double v;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

template <size_t N>
static std::vector<double> golden_values(const uint64_t (&bits)[N]) {
    std::vector<double> v(N);
    for (size_t i = 0; i < N; ++i) v[i] = golden_double(bits[i]);
    return v;
}

template <size_t N>
static std::vector<float> golden_values(const uint32_t (&bits)[N]) {
    std::vector<float> v(N);
    std::memcpy(v.data(), bits, sizeof(bits));
    return v;
}

template <class T, size_t N>
static std::vector<T> golden_ints(const T (&a)[N]) {
    return std::vector<T>(a, a + N);
}

static DwTestMesh golden_mesh() {
    namespace g = dw_golden;
    DwTestMesh m;
    m.num_cells = g::CELLS;
    m.num_faces = g::FACES;
    m.cell_min_elev = golden_values(g::CELL_MIN_ELEV);
    m.cell_surface_area = golden_values(g::CELL_SURFACE_AREA);
    m.initial_stage = golden_values(g::INITIAL_STAGE);
    m.upper_row_ptr = golden_ints(g::UPPER_ROW_PTR);
    m.upper_col_idx = golden_ints(g::UPPER_COL_IDX);
    m.face_cell_a = golden_ints(g::FACE_CELL_A);
    m.face_cell_b = golden_ints(g::FACE_CELL_B);
    m.face_length = golden_values(g::FACE_LENGTH);
    m.face_min_elev = golden_values(g::FACE_MIN_ELEV);
    m.face_inv_dist = golden_values(g::FACE_INV_DIST);
    m.face_output_inv_dist = golden_values(g::FACE_OUTPUT_INV_DIST);
    m.face_upper_slot = golden_ints(g::FACE_UPPER_SLOT);
    m.face_is_boundary = golden_ints(g::FACE_IS_BOUNDARY);
    m.face_boundary_sign = golden_ints(g::FACE_BOUNDARY_SIGN);
    m.face_type = golden_ints(g::FACE_TYPE);
    m.cell_face_offsets = golden_ints(g::CELL_FACE_OFFSETS);
    m.cell_face_entries = golden_ints(g::CELL_FACE_ENTRIES);
    m.grad_row_ptr = golden_ints(g::GRAD_ROW_PTR);
    m.grad_nbr_face = golden_ints(g::GRAD_NBR_FACE);
    m.grad_weight = golden_values(g::GRAD_WEIGHT);
    m.cell_htab_offsets = golden_ints(g::CELL_HTAB_OFFSETS);
    m.cell_htab_elev = golden_values(g::CELL_HTAB_ELEV);
    m.cell_htab_vol = golden_values(g::CELL_HTAB_VOL);
    m.face_htab_offsets = golden_ints(g::FACE_HTAB_OFFSETS);
    m.face_htab_elev = golden_values(g::FACE_HTAB_ELEV);
    m.face_htab_area = golden_values(g::FACE_HTAB_AREA);
    m.face_htab_perim = golden_values(g::FACE_HTAB_PERIM);
    m.face_htab_manning_n = golden_values(g::FACE_HTAB_MANNING_N);
    return m;
}

// The rules of the CPU reference against the Rust functions: equal bits, no tolerance.
static int run_golden_rules_test() {
    namespace g = dw_golden;
    const DwTestMesh m = golden_mesh();
    int differ = 0;
    auto same = [&](double have, double want, const char* what, size_t row) {
        if (std::memcmp(&have, &want, sizeof(double)) == 0) return;
        ++differ;
        std::fprintf(stderr, "  %s, row %zu: %.17g, the Rust engine gives %.17g\n", what, row, have, want);
    };
    const std::vector<double> sections = golden_values(g::RULE_SECTION);
    for (size_t row = 0; row * 6 < sections.size(); ++row) {
        const double* v = &sections[row * 6];
        const auto storage = cpu_cell_storage(m, 0, v[0]);
        double area, n, radius;
        cpu_face_section(m, 0, v[0], area, n, radius);
        same(storage.first, v[1], "cell volume", row);
        same(storage.second, v[2], "wetted area", row);
        same(area, v[3], "flow area", row);
        same(n, v[4], "Manning's n", row);
        same(radius, v[5], "hydraulic radius", row);
    }
    const std::vector<double> stages = golden_values(g::RULE_FACE_STAGE);
    for (size_t row = 0; row * 6 < stages.size(); ++row) {
        const double* v = &stages[row * 6];
        same(cpu_interior_face_stage(v[0], v[1], v[2], v[3], v[2], v[3], v[4]), v[5], "face stage", row);
    }
    std::printf("  [%s] table and face-stage rules equal the Rust functions bit for bit (%zu elevations, "
                "%zu stage pairs)\n",
                differ == 0 ? "PASS" : "FAIL", sections.size() / 6, stages.size() / 6);
    return differ == 0 ? 0 : 1;
}

// Eight steps of the valley, on the CPU reference or on the device, each from the state before it.
// The Rust steps are converged to 1e-9 ft, so a difference above the tolerance is one of physics.
static int run_golden_steps_test(bool device) {
    namespace g = dw_golden;
    constexpr double STAGE_FT = 1e-6;
    constexpr double FLOW_CFS = 1e-3;
    const char* const name = device ? "device" : "CPU reference";
    const DwTestMesh m = golden_mesh();
    FuGpuDwHandle* h = nullptr;
    if (device) {
        const FuGpuDwMeshDesc desc = m.desc();
        const FuGpuDwConfig cfg = default_dw_cfg(1e-13);
        const int32_t rc = fu_gpu_dw_create(&desc, &cfg, &h);
        if (rc != FU_GPU_AGMG_OK) {
            std::fprintf(stderr, "  [FAIL] golden vectors, create rc=%d: %s\n", rc, fu_gpu_dw_last_error(nullptr));
            return 1;
        }
    }
    const std::vector<double> flux = golden_values(g::FLUX_ROWS), level = golden_values(g::STAGE_ROWS);
    const std::vector<double> depth = golden_values(g::NORMAL_DEPTH_ROWS), rain = golden_values(g::RAIN);
    const std::vector<double> want_stage = golden_values(g::STAGE), want_flow = golden_values(g::DISCHARGE);
    std::vector<double> stage = m.initial_stage, flow(static_cast<size_t>(m.num_faces), 0.0);
    double worst_stage = 0.0, worst_flow = 0.0;
    for (int32_t step = 0; step < g::STEPS; ++step) {
        const size_t s = static_cast<size_t>(step);
        const size_t nq = flux.size() / 4 / g::STEPS, nz = level.size() / 2 / g::STEPS;
        const size_t nd = depth.size() / 2 / g::STEPS;
        std::vector<FuGpuDwFluxBc> fluxes;
        for (size_t k = s * nq; k < (s + 1) * nq; ++k) {
            fluxes.push_back({static_cast<int32_t>(flux[4 * k]), 0, flux[4 * k + 1], flux[4 * k + 2], flux[4 * k + 3]});
        }
        std::vector<FuGpuDwStageBc> levels;
        for (size_t k = s * nz; k < (s + 1) * nz; ++k) {
            levels.push_back({static_cast<int32_t>(level[2 * k]), 0, level[2 * k + 1], -1.0});
        }
        std::vector<FuGpuDwNormalDepthBc> depths;
        for (size_t k = s * nd; k < (s + 1) * nd; ++k) {
            depths.push_back({static_cast<int32_t>(depth[2 * k]), 0, depth[2 * k + 1]});
        }
        FuGpuDwStepInput in{};
        in.uniform_rain_rate = -1.0;
        in.dt = g::SECONDS;
        in.theta = 1.0;
        in.stage_tolerance = 1e-9;
        in.volume_tolerance = 1e-9;
        in.max_iterations = 60;
        in.num_stage_faces = static_cast<int32_t>(levels.size());
        in.num_flux_faces = static_cast<int32_t>(fluxes.size());
        in.num_normal_depth_faces = static_cast<int32_t>(depths.size());
        in.stage_faces = levels.data();
        in.flux_faces = fluxes.data();
        in.normal_depth_faces = depths.data();
        in.source_rates = step < g::STEPS / 2 ? nullptr : rain.data();
        if (device) {
            FuGpuDwStepOutput out{};
            int32_t rc = fu_gpu_dw_step(h, &in, &out);
            if (rc == FU_GPU_AGMG_OK) rc = fu_gpu_dw_read_state(h, stage.data(), flow.data());
            if (rc != FU_GPU_AGMG_OK) {
                std::fprintf(stderr, "  [FAIL] golden vectors, step %d rc=%d: %s\n", step, rc, fu_gpu_dw_last_error(h));
                fu_gpu_dw_destroy(h);
                return 1;
            }
        } else {
            int32_t iterations = 0;
            cpu_reference_dw_step(m, in, stage, flow, iterations);
        }
        for (size_t c = 0; c < stage.size(); ++c) {
            const double d = std::fabs(stage[c] - want_stage[s * stage.size() + c]);
            if (!(d <= worst_stage)) worst_stage = d;
        }
        for (size_t f = 0; f < flow.size(); ++f) {
            const double d = std::fabs(flow[f] - want_flow[s * flow.size() + f]);
            if (!(d <= worst_flow)) worst_flow = d;
        }
    }
    fu_gpu_dw_destroy(h);
    const bool pass = worst_stage <= STAGE_FT && worst_flow <= FLOW_CFS;
    std::printf("  [%s] %d steps of the %s against the Rust engine: stage within %.3e ft (limit %.0e), "
                "discharge within %.3e cfs (limit %.0e)\n",
                pass ? "PASS" : "FAIL", g::STEPS, name, worst_stage, STAGE_FT, worst_flow, FLOW_CFS);
    return pass ? 0 : 1;
}

// `lowered`: every third column of cells was lowered by half a foot by a connection crest.
static int run_parity_test_30x30(double theta, bool lowered = false) {
    std::printf("\n--- Test 1: Exact 7.0.2 DW Parity Test (30x30 = 900 cells, 12 steps, Wetting Front, theta %.1f%s) ---\n",
                theta, lowered ? ", lowered beds" : "");
    DwTestMesh mesh = build_synthetic_dw_mesh(30, 30, 50.0, 12, false);
    if (lowered) {
        mesh.cell_own_bed = mesh.cell_min_elev;
        for (int32_t i = 1; i < mesh.num_cells; i += 3) mesh.cell_own_bed[i] += 0.5f;
    }
    // Seed shallow pond at west channel inlet (y=13..16, x=0)
    for (int32_t y = 13; y < 17; ++y) {
        int32_t c = y * 30;
        mesh.initial_stage[c] += 2.5;
    }

    FuGpuDwMeshDesc mdesc = mesh.desc();
    FuGpuDwConfig cfg = default_dw_cfg(1e-11);
    FuGpuDwHandle* h = nullptr;
    int32_t rc = fu_gpu_dw_create(&mdesc, &cfg, &h);
    if (rc != FU_GPU_AGMG_OK) {
        std::fprintf(stderr, "  [FAIL] fu_gpu_dw_create rc=%d: %s\n", rc, fu_gpu_dw_last_error(nullptr));
        return 1;
    }

    std::vector<double> cpu_stage = mesh.initial_stage;
    std::vector<double> cpu_q(mesh.num_faces, 0.0);
    std::vector<double> gpu_stage(mesh.num_cells, 0.0);
    std::vector<double> gpu_q(mesh.num_faces, 0.0);

    double initial_vol = 0.0;
    for (int32_t i = 0; i < mesh.num_cells; ++i) {
        initial_vol += cpu_cell_storage(mesh, i, mesh.initial_stage[i]).first;
    }

    double max_wse_diff = 0.0;
    double l2_wse_diff = 0.0;
    double max_q_diff = 0.0;
    double max_rel_vol_err = 0.0;
    double cum_net_inflow = 0.0;
    double max_prev_stage_diff = 0.0;
    double cum_device_bnd_net = 0.0;
    double cum_host_bnd_net = 0.0;
    bool report_sane = true;
    std::vector<double> gpu_prev_stage(mesh.num_cells, 0.0);

    for (int step = 0; step < 12; ++step) {
        std::vector<FuGpuDwFluxBc> flux_bcs;
        double inflow_q = 400.0 + 150.0 * static_cast<double>(step);
        for (int32_t y = 13; y < 17; ++y) {
            int32_t f = mesh.west_faces[y];
            // West face normal points out (-1, 0), sign = +1, so discharge = -inflow_q is inflow!
            flux_bcs.push_back({f, 0, -inflow_q, static_cast<double>(mesh.face_min_elev[f]) + 2.0});
        }
        std::vector<FuGpuDwStageBc> stage_bcs;
        for (int32_t y = 13; y < 15; ++y) {
            int32_t f = mesh.east_faces[y];
            double elev = static_cast<double>(mesh.face_min_elev[f]) + 0.6;
            stage_bcs.push_back({f, 0, elev, -1.0});
        }
        std::vector<FuGpuDwNormalDepthBc> nd_bcs;
        for (int32_t y = 15; y < 17; ++y) {
            nd_bcs.push_back({mesh.east_faces[y], 0, 0.002});
        }
        std::vector<double> sources(mesh.num_cells, 0.0);
        bool has_rain = (step >= 5);
        if (has_rain) {
            for (int32_t y = 2; y < 6; ++y) {
                for (int32_t x = 22; x < 26; ++x) {
                    sources[y * 30 + x] = 80.0;
                }
            }
        }

        FuGpuDwStepInput in{};
        in.uniform_rain_rate = -1.0;
        in.dt = 15.0;
        in.theta = theta;
        in.stage_tolerance = 0.005;
        in.volume_tolerance = 0.005;
        in.max_iterations = 20;
        in.num_stage_faces = static_cast<int32_t>(stage_bcs.size());
        in.num_flux_faces = static_cast<int32_t>(flux_bcs.size());
        in.num_normal_depth_faces = static_cast<int32_t>(nd_bcs.size());
        in.stage_faces = stage_bcs.data();
        in.flux_faces = flux_bcs.data();
        in.normal_depth_faces = nd_bcs.data();
        in.source_rates = has_rain ? sources.data() : nullptr;

        FuGpuDwStepOutput out{};
        rc = fu_gpu_dw_step(h, &in, &out);
        if (rc != FU_GPU_AGMG_OK) {
            std::fprintf(stderr, "  [FAIL] step %d fu_gpu_dw_step rc=%d: %s\n", step, rc, fu_gpu_dw_last_error(h));
            fu_gpu_dw_destroy(h);
            return 1;
        }
        rc = fu_gpu_dw_read_state(h, gpu_stage.data(), gpu_q.data());
        if (rc != FU_GPU_AGMG_OK) {
            std::fprintf(stderr, "  [FAIL] step %d read_state rc=%d\n", step, rc);
            fu_gpu_dw_destroy(h);
            return 1;
        }
        // Per-step report: prev-stage snapshot, max Courant and boundary volumes.
        rc = fu_gpu_dw_read_prev_stage(h, gpu_prev_stage.data());
        if (rc != FU_GPU_AGMG_OK) {
            std::fprintf(stderr, "  [FAIL] step %d read_prev_stage rc=%d\n", step, rc);
            fu_gpu_dw_destroy(h);
            return 1;
        }
        for (int32_t i = 0; i < mesh.num_cells; ++i) {
            max_prev_stage_diff =
                std::max(max_prev_stage_diff, std::fabs(gpu_prev_stage[i] - cpu_stage[i]));
        }
        if (!std::isfinite(out.max_courant) || out.max_courant < 0.0 ||
            (step >= 1 && out.max_courant <= 0.0) ||
            out.max_courant_face < -1 || out.max_courant_face >= mesh.num_faces ||
            !std::isfinite(out.boundary_vol_in) || out.boundary_vol_in < 0.0 ||
            !std::isfinite(out.boundary_vol_out) || out.boundary_vol_out < 0.0) {
            report_sane = false;
        }
        cum_device_bnd_net += (out.boundary_vol_in - out.boundary_vol_out);
        for (int32_t y = 13; y < 17; ++y) {
            int32_t f = mesh.east_faces[y];
            cum_host_bnd_net -=
                in.dt * static_cast<double>(mesh.face_boundary_sign[f]) * gpu_q[f];
        }

        int32_t cpu_it = 0;
        cpu_reference_dw_step(mesh, in, cpu_stage, cpu_q, cpu_it);

        double sq = 0.0;
        for (int32_t i = 0; i < mesh.num_cells; ++i) {
            double d = std::fabs(gpu_stage[i] - cpu_stage[i]);
            max_wse_diff = std::max(max_wse_diff, d);
            sq += d * d;
        }
        l2_wse_diff = std::max(l2_wse_diff, std::sqrt(sq / static_cast<double>(mesh.num_cells)));
        for (int32_t f = 0; f < mesh.num_faces; ++f) {
            max_q_diff = std::max(max_q_diff, std::fabs(gpu_q[f] - cpu_q[f]));
        }

        // Check exact volume conservation on GPU state:
        // V(t+dt) - V(t) == dt * (sum sources - sum outward boundary discharges)
        double step_src_vol = 0.0;
        if (has_rain) {
            for (double s : sources) step_src_vol += in.dt * s;
        }
        double step_bnd_out = 0.0;
        for (int32_t f = 0; f < mesh.num_faces; ++f) {
            if (mesh.face_is_boundary[f]) {
                step_bnd_out += in.dt * static_cast<double>(mesh.face_boundary_sign[f]) * gpu_q[f];
            }
        }
        cum_net_inflow += (step_src_vol - step_bnd_out);
        double cur_vol = 0.0;
        for (int32_t i = 0; i < mesh.num_cells; ++i) {
            cur_vol += cpu_cell_storage(mesh, i, gpu_stage[i]).first;
        }
        double vol_err = std::fabs((cur_vol - initial_vol) - cum_net_inflow);
        double rel_vol_err = vol_err / std::max(cur_vol, 1.0);
        max_rel_vol_err = std::max(max_rel_vol_err, rel_vol_err);
    }

    int32_t wet_cells = 0;
    for (int32_t i = 0; i < mesh.num_cells; ++i) {
        if (gpu_stage[i] > static_cast<double>(mesh.cell_min_elev[i]) + 1e-4) wet_cells++;
    }
    fu_gpu_dw_destroy(h);

    // Note: Casulli inner loop stops at volume_tolerance = 0.005 ft -> max_vol_res can be up to
    // ~0.005 * A_cell per step unless solved to tighter volume_tolerance! Let's also run a tight
    // volume-conservation check at volume_tolerance = 1e-11 below.
    std::printf("  30x30 12-step Wetting-Front Parity (wet_cells=%d): max|WSE_vram - WSE_cpu| = %.3e ft, "
                "L2 = %.3e ft, max|Q_diff| = %.3e cfs, step_tol_rel_vol = %.3e\n",
                wet_cells, max_wse_diff, l2_wse_diff, max_q_diff, max_rel_vol_err);

    // Tight volume-conservation test (vol_tol = 1e-12, stage_tol = 1e-12, agmg_tol = 1e-13)
    double strict_rel_vol = 0.0;
    double strict_vs_ref = 0.0;
    {
        FuGpuDwConfig cfg_strict = default_dw_cfg(1e-13);
        FuGpuDwHandle* hs = nullptr;
        rc = fu_gpu_dw_create(&mdesc, &cfg_strict, &hs);
        if (rc != FU_GPU_AGMG_OK) {
            std::fprintf(stderr, "  [FAIL] strict create rc=%d\n", rc);
            return 1;
        }
        double cum_in = 0.0;
        std::vector<double> st(mesh.num_cells), qf(mesh.num_faces);
        std::vector<double> ref_st = mesh.initial_stage, ref_q(mesh.num_faces);
        for (int step = 0; step < 5; ++step) {
            std::vector<FuGpuDwFluxBc> fb;
            for (int32_t y = 13; y < 17; ++y) {
                int32_t f = mesh.west_faces[y];
                fb.push_back({f, 0, -(400.0 + 100.0 * step), static_cast<double>(mesh.face_min_elev[f]) + 2.0});
            }
            FuGpuDwStepInput in{};
            in.uniform_rain_rate = -1.0;
            in.dt = 15.0;
            in.theta = theta;
            in.stage_tolerance = 1e-11;
            in.volume_tolerance = 1e-11;
            in.max_iterations = 40;
            in.num_flux_faces = static_cast<int32_t>(fb.size());
            in.flux_faces = fb.data();
            FuGpuDwStepOutput out{};
            rc = fu_gpu_dw_step(hs, &in, &out);
            if (rc != FU_GPU_AGMG_OK) {
                std::fprintf(stderr, "  [FAIL] strict step %d rc=%d: %s\n", step, rc, fu_gpu_dw_last_error(hs));
                fu_gpu_dw_destroy(hs);
                return 1;
            }
            fu_gpu_dw_read_state(hs, st.data(), qf.data());
            for (int32_t f = 0; f < mesh.num_faces; ++f) {
                if (mesh.face_is_boundary[f]) {
                    cum_in -= in.dt * static_cast<double>(mesh.face_boundary_sign[f]) * qf[f];
                }
            }
            double v = 0.0;
            for (int32_t i = 0; i < mesh.num_cells; ++i) v += cpu_cell_storage(mesh, i, st[i]).first;
            const double err = ((v - initial_vol) - cum_in) / std::max(v, 1.0);
            strict_rel_vol = std::max(strict_rel_vol, std::fabs(err));
            // The reference takes in the same prescribed flows, so `cum_in` holds for it too.
            int32_t ref_it = 0;
            cpu_reference_dw_step(mesh, in, ref_st, ref_q, ref_it);
            double ref_v = 0.0;
            for (int32_t i = 0; i < mesh.num_cells; ++i) ref_v += cpu_cell_storage(mesh, i, ref_st[i]).first;
            const double ref_err = ((ref_v - initial_vol) - cum_in) / std::max(ref_v, 1.0);
            strict_vs_ref = std::max(strict_vs_ref, std::fabs(err - ref_err));
        }
        fu_gpu_dw_destroy(hs);
        std::printf("  30x30 Strict Volume Conservation (tol=1e-11): max rel volume error = %.3e, "
                    "off the reference by %.3e\n", strict_rel_vol, strict_vs_ref);
    }

    // The lowered beds must move the water, or the variant tests nothing.
    static std::vector<double> plain;
    bool own_beds_count = true;
    if (!lowered) {
        plain = gpu_stage;
    } else {
        double moved = 0.0;
        for (int32_t i = 0; i < mesh.num_cells; ++i) moved = std::max(moved, std::fabs(gpu_stage[i] - plain[i]));
        own_beds_count = moved > 1e-3;
        std::printf("  own beds move the stage by up to %.3e ft\n", moved);
    }

    double bnd_net_diff = std::fabs(cum_device_bnd_net - cum_host_bnd_net) /
                            std::max(std::fabs(cum_host_bnd_net), 1.0);
    std::printf("  Per-step report: max|prev_stage - cpu_start_stage| = %.3e ft, "
                "boundary net (device %.3e vs host %.3e ft^3, rel diff %.3e)\n",
                max_prev_stage_diff, cum_device_bnd_net, cum_host_bnd_net, bnd_net_diff);
    // Below theta = 1 the explicit share can drain a cell below its bed. The stopping rule reads wet
    // cells only, so the residual of such a cell stays in the balance, of the reference as well:
    // there the device has to repeat the reference's error, not to have none.
    const bool volume_ok = theta == 1.0 ? strict_rel_vol < 1e-12 : strict_vs_ref < 1e-9;
    if (max_wse_diff >= 1e-5 || !volume_ok || wet_cells <= 30 ||
        max_prev_stage_diff >= 1e-5 || !report_sane ||
        !own_beds_count ||
        // Below theta = 1 the report also weighs the previous discharge, which `gpu_q` does not.
        (theta == 1.0 && bnd_net_diff >= 1e-4)) {
        std::fprintf(stderr, "  [FAIL] Parity/conservation gate failed!\n");
        return 1;
    }
    std::printf("  [PASS] Exact 7.0.2 DW parity (< 1e-5 ft) and volume conservation (%s)!\n",
                theta == 1.0 ? "< 1e-12" : "the reference's, within 1e-9");
    return 0;
}

// Split the interior face `f` in two: each half has half its area and wetted perimeter (the same
// hydraulic radius), so the pair carries what `f` did. Both halves join the same two cells and
// share one matrix entry, as in HEC-RAS meshes whose cells touch along a bent edge.
static void split_face(DwTestMesh& m, int32_t f) {
    const size_t i = static_cast<size_t>(f);
    const int32_t twin = m.num_faces++;
    m.face_cell_a.push_back(m.face_cell_a[i]);
    m.face_cell_b.push_back(m.face_cell_b[i]);
    m.face_length[i] *= 0.5f;
    m.face_length.push_back(m.face_length[i]);
    m.face_min_elev.push_back(m.face_min_elev[i]);
    m.face_inv_dist.push_back(m.face_inv_dist[i]);
    m.face_output_inv_dist.push_back(m.face_output_inv_dist[i]);
    m.face_upper_slot.push_back(m.face_upper_slot[i]);
    m.face_is_boundary.push_back(m.face_is_boundary[i]);
    m.face_boundary_sign.push_back(m.face_boundary_sign[i]);
    m.face_type.push_back(m.face_type[i]);
    for (uint32_t k = m.face_htab_offsets[i]; k < m.face_htab_offsets[i + 1]; ++k) {
        m.face_htab_area[k] *= 0.5f;
        m.face_htab_perim[k] *= 0.5f;
        m.face_htab_elev.push_back(m.face_htab_elev[k]);
        m.face_htab_area.push_back(m.face_htab_area[k]);
        m.face_htab_perim.push_back(m.face_htab_perim[k]);
        m.face_htab_manning_n.push_back(m.face_htab_manning_n[k]);
    }
    m.face_htab_offsets.push_back(static_cast<uint32_t>(m.face_htab_elev.size()));
    // The halves have the same stage gradient, so the twin's stencil is that of `f`.
    for (int32_t k = m.grad_row_ptr[i]; k < m.grad_row_ptr[i + 1]; ++k) {
        m.grad_nbr_face.push_back(m.grad_nbr_face[static_cast<size_t>(k)]);
        m.grad_weight.push_back(m.grad_weight[static_cast<size_t>(k)]);
    }
    m.grad_row_ptr.push_back(static_cast<int32_t>(m.grad_nbr_face.size()));
    // The twin follows `f` in the ring of each of its cells.
    std::vector<uint32_t> offsets{0u}, entries;
    for (int32_t c = 0; c < m.num_cells; ++c) {
        for (uint32_t k = m.cell_face_offsets[static_cast<size_t>(c)];
             k < m.cell_face_offsets[static_cast<size_t>(c) + 1]; ++k) {
            const uint32_t e = m.cell_face_entries[k];
            entries.push_back(e);
            if (static_cast<int32_t>(e & 0x7FFFFFFFu) == f) {
                entries.push_back((e & 0x80000000u) | static_cast<uint32_t>(twin));
            }
        }
        offsets.push_back(static_cast<uint32_t>(entries.size()));
    }
    m.cell_face_offsets = std::move(offsets);
    m.cell_face_entries = std::move(entries);
}

// Faces split in two equal halves must step like the whole faces, also in the partial-grid
// iterations, where a cell's diagonal is rebuilt from the entries its faces share.
static int run_twin_face_test() {
    std::printf("\n--- Test 1f: Two faces between the same cells (30x30, 12 steps) ---\n");
    DwTestMesh whole = build_synthetic_dw_mesh(30, 30, 50.0, 12, false);
    for (int32_t y = 13; y < 17; ++y) whole.initial_stage[y * 30] += 2.5;
    DwTestMesh split = whole;
    for (int32_t y = 11; y < 19; ++y) {
        for (int32_t x = y % 2; x < 29; x += 2) split_face(split, y * 29 + x);
    }
    std::vector<double> stages[2];
    int32_t iterations[2] = {0, 0};
    const DwTestMesh* meshes[2] = {&whole, &split};
    for (int k = 0; k < 2; ++k) {
        const DwTestMesh& mesh = *meshes[k];
        FuGpuDwMeshDesc mdesc = mesh.desc();
        FuGpuDwConfig cfg = default_dw_cfg(1e-13);
        FuGpuDwHandle* h = nullptr;
        if (fu_gpu_dw_create(&mdesc, &cfg, &h) != FU_GPU_AGMG_OK) {
            std::fprintf(stderr, "  [FAIL] create: %s\n", fu_gpu_dw_last_error(nullptr));
            return 1;
        }
        for (int step = 0; step < 12; ++step) {
            std::vector<FuGpuDwFluxBc> flux_bcs;
            std::vector<FuGpuDwNormalDepthBc> nd_bcs;
            for (int32_t y = 13; y < 17; ++y) {
                const int32_t f = mesh.west_faces[y];
                flux_bcs.push_back({f, 0, -(400.0 + 150.0 * step),
                                    static_cast<double>(mesh.face_min_elev[f]) + 2.0});
                nd_bcs.push_back({mesh.east_faces[y], 0, 0.002});
            }
            FuGpuDwStepInput in{};
            in.uniform_rain_rate = -1.0;
            in.dt = 15.0;
            in.theta = 1.0;
            in.stage_tolerance = 1e-9;
            in.volume_tolerance = 1e-9;
            in.max_iterations = 60;
            in.num_flux_faces = static_cast<int32_t>(flux_bcs.size());
            in.num_normal_depth_faces = static_cast<int32_t>(nd_bcs.size());
            in.flux_faces = flux_bcs.data();
            in.normal_depth_faces = nd_bcs.data();
            FuGpuDwStepOutput out{};
            if (fu_gpu_dw_step(h, &in, &out) != FU_GPU_AGMG_OK) {
                std::fprintf(stderr, "  [FAIL] %s step %d: %s\n", k ? "split" : "whole", step,
                             fu_gpu_dw_last_error(h));
                fu_gpu_dw_destroy(h);
                return 1;
            }
            iterations[k] += out.iterations;
        }
        stages[k].assign(static_cast<size_t>(mesh.num_cells), 0.0);
        std::vector<double> flow(static_cast<size_t>(mesh.num_faces), 0.0);
        const int32_t rc = fu_gpu_dw_read_state(h, stages[k].data(), flow.data());
        fu_gpu_dw_destroy(h);
        if (rc != FU_GPU_AGMG_OK) return 1;
    }
    double worst = 0.0;
    for (size_t i = 0; i < stages[0].size(); ++i) {
        worst = std::max(worst, std::fabs(stages[0][i] - stages[1][i]));
    }
    const bool ok = worst < 1e-6 && iterations[1] <= iterations[0] + 12;
    std::printf("  [%s] split faces step like whole ones: max|dWSE| = %.3e ft, iterations %d and %d\n",
                ok ? "PASS" : "FAIL", worst, iterations[0], iterations[1]);
    return ok ? 0 : 1;
}

// Device uniform rain must match the same forcing uploaded as per-cell source rates, and
// the region-face readback must return the step's face flows.
static int run_device_rain_region_test() {
    std::printf("\n--- Test 1b: Device Uniform Rain and Region-Face Readback (30x30) ---\n");
    DwTestMesh mesh = build_synthetic_dw_mesh(30, 30, 50.0, 12, false);
    for (int32_t y = 13; y < 17; ++y) mesh.initial_stage[y * 30] += 2.5;

    FuGpuDwMeshDesc mdesc = mesh.desc();
    FuGpuDwConfig cfg = default_dw_cfg(1e-11);
    FuGpuDwHandle* hd = nullptr; // device rain
    FuGpuDwHandle* hu = nullptr; // uploaded source rates
    auto fail = [&](const char* what, FuGpuDwHandle* h) -> int {
        std::fprintf(stderr, "  [FAIL] %s: %s\n", what, fu_gpu_dw_last_error(h));
        fu_gpu_dw_destroy(hd);
        fu_gpu_dw_destroy(hu);
        return 1;
    };
    if (fu_gpu_dw_create(&mdesc, &cfg, &hd) != FU_GPU_AGMG_OK) return fail("create", nullptr);
    if (fu_gpu_dw_create(&mdesc, &cfg, &hu) != FU_GPU_AGMG_OK) return fail("create", nullptr);

    // The all-cell balance runs on one session only, so equal stages also show it changes nothing.
    FuGpuDwVolumeAudit audit{};
    if (fu_gpu_dw_read_volume_audit(hd, &audit) == FU_GPU_AGMG_OK) return fail("audit read while off", hd);
    if (fu_gpu_dw_set_volume_audit(hd, 1) != FU_GPU_AGMG_OK) return fail("set_volume_audit", hd);

    std::vector<int32_t> region_faces;
    for (int32_t f = 0; f < mesh.num_faces; f += 7) region_faces.push_back(f);
    for (int32_t y = 13; y < 17; ++y) region_faces.push_back(mesh.west_faces[y]);
    const int32_t count = static_cast<int32_t>(region_faces.size());
    if (fu_gpu_dw_set_region_faces(hd, count, region_faces.data()) != FU_GPU_AGMG_OK) {
        return fail("set_region_faces", hd);
    }

    const double rain_rate = 1.0e-4; // ft/s
    std::vector<double> sources(mesh.num_cells, 0.0);
    double expected_vol_rate = 0.0;

    std::vector<double> sd(mesh.num_cells), su(mesh.num_cells), sv(mesh.num_cells);
    std::vector<double> qd(mesh.num_faces), qu(mesh.num_faces), rf(region_faces.size());
    double max_wse = 0.0, max_q = 0.0, max_region = 0.0, max_vol = 0.0;
    for (int step = 0; step < 8; ++step) {
        std::vector<FuGpuDwFluxBc> fb;
        for (int32_t y = 13; y < 17; ++y) {
            int32_t f = mesh.west_faces[y];
            fb.push_back({f, 0, -(400.0 + 100.0 * step), static_cast<double>(mesh.face_min_elev[f]) + 2.0});
        }
        FuGpuDwStepInput in{};
        in.dt = 15.0;
        in.theta = 1.0;
        in.stage_tolerance = 0.005;
        in.volume_tolerance = 0.005;
        in.max_iterations = 20;
        in.num_flux_faces = static_cast<int32_t>(fb.size());
        in.flux_faces = fb.data();

        FuGpuDwStepOutput od{}, ou{};
        // Alternate uniform and nonuniform inputs on the same session. The
        // gridded branch must reproduce the serial cell-order volume exactly.
        // Both upload paths must clear the source on dry steps before and after a storm.
        const double rate = step >= 2 && step < 6 ? rain_rate : 0.0;
        std::vector<double> gross(mesh.num_cells, rate);
        expected_vol_rate = 0.0;
        for (int32_t i = 0; i < mesh.num_cells; ++i) {
            if (step % 2) gross[i] *= (i % 13) * 0.1;
            sources[i] = gross[i] * static_cast<double>(mesh.cell_surface_area[i]);
            expected_vol_rate += sources[i];
        }
        if (step % 2) {
            in.uniform_rain_rate = -1.0;
            in.source_rates = gross.data();
            if (fu_gpu_dw_step_gridded(hd, &in, &od) != FU_GPU_AGMG_OK)
                return fail("gridded-rain step", hd);
            if (od.source_vol != expected_vol_rate * in.dt)
                return fail("ordered gridded volume", hd);
        } else {
            in.uniform_rain_rate = rate;
            if (fu_gpu_dw_step(hd, &in, &od) != FU_GPU_AGMG_OK) return fail("device-rain step", hd);
        }
        in.uniform_rain_rate = -1.0;
        in.source_rates = sources.data();
        if (fu_gpu_dw_step(hu, &in, &ou) != FU_GPU_AGMG_OK) return fail("uploaded-rate step", hu);

        if (fu_gpu_dw_read_state(hd, sd.data(), qd.data()) != FU_GPU_AGMG_OK) return fail("read_state", hd);
        if (fu_gpu_dw_read_state(hu, su.data(), qu.data()) != FU_GPU_AGMG_OK) return fail("read_state", hu);
        if (fu_gpu_dw_read_region_flows(hd, rf.data(), count) != FU_GPU_AGMG_OK) {
            return fail("read_region_flows", hd);
        }
        if (fu_gpu_dw_read_volume_stage(hd, sv.data()) != FU_GPU_AGMG_OK) return fail("read_volume_stage", hd);

        for (int32_t i = 0; i < mesh.num_cells; ++i) {
            max_wse = std::max(max_wse, std::fabs(sd[i] - su[i]));
            if (!std::isfinite(sv[i])) return fail("volume stage not finite", hd);
        }
        for (int32_t f = 0; f < mesh.num_faces; ++f) max_q = std::max(max_q, std::fabs(qd[f] - qu[f]));
        for (int32_t k = 0; k < count; ++k) {
            const int32_t f = region_faces[k];
            bool compare = true;
            if (!mesh.face_is_boundary[f]) {
                const int32_t a = mesh.face_cell_a[f], b = mesh.face_cell_b[f];
                compare = sd[a] > static_cast<double>(mesh.cell_min_elev[a]) + 1e-3 &&
                          sd[b] > static_cast<double>(mesh.cell_min_elev[b]) + 1e-3;
            }
            if (compare) {
                max_region = std::max(max_region, std::fabs(rf[k] - qd[f]) / std::max(std::fabs(qd[f]), 1.0));
            }
        }
        if (rate == 0.0) {
            if (od.source_vol != 0.0 || ou.source_vol != 0.0) return fail("dry step source volume", hd);
        } else {
            max_vol = std::max(max_vol, std::fabs(od.source_vol - in.dt * expected_vol_rate) /
                                            (in.dt * expected_vol_rate));
        }
    }
    if (fu_gpu_dw_read_volume_audit(hd, &audit) != FU_GPU_AGMG_OK) return fail("read_volume_audit", hd);
    // 30,000 ft^3 or more enter in a step; every cell passes the volume tolerance (ft^3).
    const double allowed = 0.005 * mesh.num_cells;
    const bool balanced = audit.steps == 8 && audit.storage > 0.0 && audit.worst_error <= allowed &&
                          std::fabs(audit.cumulative_error) <= 8 * audit.worst_error &&
                          std::fabs(audit.last_error) <= audit.worst_error;
    std::printf("  [%s] all-cell balance of 8 storm and dry steps: worst %.3e ft^3, cumulative %.3e ft^3 of %.6e ft^3\n",
                balanced ? "PASS" : "FAIL", audit.worst_error, audit.cumulative_error, audit.storage);
    if (!balanced) return fail("volume audit", hd);

    // Device rain and uploaded rates are mutually exclusive.
    FuGpuDwStepInput bad{};
    bad.dt = 15.0;
    bad.theta = 1.0;
    bad.stage_tolerance = 0.005;
    bad.volume_tolerance = 0.005;
    bad.max_iterations = 20;
    bad.uniform_rain_rate = rain_rate;
    bad.source_rates = sources.data();
    FuGpuDwStepOutput bad_out{};
    const bool refused = fu_gpu_dw_step(hd, &bad, &bad_out) == FU_GPU_AGMG_ERR_INVALID_ARG &&
                         fu_gpu_dw_step_gridded(hd, &bad, &bad_out) == FU_GPU_AGMG_ERR_INVALID_ARG;

    fu_gpu_dw_destroy(hd);
    fu_gpu_dw_destroy(hu);
    std::printf("  max|WSE diff| = %.3e ft, max|Q diff| = %.3e cfs, region rel diff = %.3e, "
                "rain volume rel diff = %.3e\n", max_wse, max_q, max_region, max_vol);
    if (max_wse >= 1e-8 || max_q >= 1e-6 || max_region >= 1e-6 || max_vol >= 1e-12 || !refused) {
        std::fprintf(stderr, "  [FAIL] device rain / region readback gate failed\n");
        return 1;
    }
    std::printf("  [PASS] device uniform rain and region-face readback\n");
    return 0;
}

// The device water-surface envelope must equal a host envelope sampled after every step
// (binary32 values, earliest day on ties), and must catch a peak that falls between the
// sparse readbacks an output schedule makes.
static int run_envelope_test() {
    std::printf("\n--- Test 1c: Per-Step Device Water-Surface Envelope (30x30 flood pulse) ---\n");
    DwTestMesh mesh = build_synthetic_dw_mesh(30, 30, 50.0, 12, false);
    for (int32_t y = 13; y < 17; ++y) mesh.initial_stage[y * 30] += 2.5;
    const int32_t n = mesh.num_cells;

    FuGpuDwMeshDesc mdesc = mesh.desc();
    FuGpuDwConfig cfg = default_dw_cfg(1e-11);
    FuGpuDwHandle* h = nullptr;
    if (fu_gpu_dw_create(&mdesc, &cfg, &h) != FU_GPU_AGMG_OK) {
        std::fprintf(stderr, "  [FAIL] create: %s\n", fu_gpu_dw_last_error(nullptr));
        return 1;
    }
    auto fail = [&](const char* what) {
        std::fprintf(stderr, "  [FAIL] %s: %s\n", what, fu_gpu_dw_last_error(h));
        fu_gpu_dw_destroy(h);
        return 1;
    };
    // Updating or reading before the envelope starts is refused.
    std::vector<double> dmax(n), dmin(n);
    std::vector<float> dmax_days(n), dmin_days(n);
    if (fu_gpu_dw_envelope_update(h, 0.0f) != FU_GPU_AGMG_ERR_INVALID_ARG ||
        fu_gpu_dw_read_envelope(h, dmax.data(), dmax_days.data(), dmin.data(), dmin_days.data()) !=
            FU_GPU_AGMG_ERR_INVALID_ARG) {
        return fail("envelope use before start was not refused");
    }
    if (fu_gpu_dw_envelope_start(h, 0.0f) != FU_GPU_AGMG_OK) return fail("envelope_start");

    std::vector<double> stage(n), q(mesh.num_faces);
    std::vector<double> hmax(n), hmin(n, DBL_MAX), smax(n);
    std::vector<float> hmax_days(n, 0.0f), hmin_days(n, 0.0f);
    for (int32_t i = 0; i < n; ++i) {
        hmax[i] = static_cast<double>(static_cast<float>(mesh.initial_stage[i]));
        smax[i] = hmax[i];
    }
    const int steps = 16;
    const double dt = 15.0;
    for (int step = 0; step < steps; ++step) {
        // A flood pulse: strong inflow for six steps, then none, draining through the east stage line.
        std::vector<FuGpuDwFluxBc> flux_bcs;
        const double inflow_q = step < 6 ? 1500.0 : 0.0;
        for (int32_t y = 13; y < 17; ++y) {
            int32_t f = mesh.west_faces[y];
            flux_bcs.push_back({f, 0, -inflow_q, static_cast<double>(mesh.face_min_elev[f]) + 2.0});
        }
        std::vector<FuGpuDwStageBc> stage_bcs;
        for (int32_t y = 10; y < 20; ++y) {
            int32_t f = mesh.east_faces[y];
            stage_bcs.push_back({f, 0, static_cast<double>(mesh.face_min_elev[f]) + 0.3, -1.0});
        }
        FuGpuDwStepInput in{};
        in.uniform_rain_rate = -1.0;
        in.dt = dt;
        in.theta = 1.0;
        in.stage_tolerance = 0.005;
        in.volume_tolerance = 0.005;
        in.max_iterations = 20;
        in.num_stage_faces = static_cast<int32_t>(stage_bcs.size());
        in.num_flux_faces = static_cast<int32_t>(flux_bcs.size());
        in.stage_faces = stage_bcs.data();
        in.flux_faces = flux_bcs.data();
        FuGpuDwStepOutput out{};
        if (fu_gpu_dw_step(h, &in, &out) != FU_GPU_AGMG_OK) return fail("step");
        const float days = static_cast<float>(((step + 1) * dt) / 3600.0) / 24.0f;
        if (fu_gpu_dw_envelope_update(h, days) != FU_GPU_AGMG_OK) return fail("envelope_update");
        if (fu_gpu_dw_read_state(h, stage.data(), q.data()) != FU_GPU_AGMG_OK) return fail("read_state");
        const bool sampled = (step + 1) % 8 == 0;  // a sparse output schedule
        for (int32_t i = 0; i < n; ++i) {
            const double v = static_cast<double>(static_cast<float>(stage[i]));
            if (v > hmax[i]) { hmax[i] = v; hmax_days[i] = days; }
            if (v < hmin[i]) { hmin[i] = v; hmin_days[i] = days; }
            if (sampled && v > smax[i]) smax[i] = v;
        }
    }
    if (fu_gpu_dw_read_envelope(h, dmax.data(), dmax_days.data(), dmin.data(), dmin_days.data()) !=
        FU_GPU_AGMG_OK) {
        return fail("read_envelope");
    }
    int32_t mismatches = 0;
    int32_t missed = 0;
    double worst_missed = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        if (dmax[i] != hmax[i] || dmax_days[i] != hmax_days[i] || dmin[i] != hmin[i] ||
            dmin_days[i] != hmin_days[i]) {
            ++mismatches;
        }
        if (hmax[i] > smax[i]) {
            ++missed;
            worst_missed = std::max(worst_missed, hmax[i] - smax[i]);
        }
    }
    // Restarting re-seeds the maximum from the current stage.
    if (fu_gpu_dw_envelope_start(h, 1.0f) != FU_GPU_AGMG_OK) return fail("envelope restart");
    if (fu_gpu_dw_read_envelope(h, dmax.data(), dmax_days.data(), dmin.data(), dmin_days.data()) !=
        FU_GPU_AGMG_OK) {
        return fail("read_envelope after restart");
    }
    bool restarted = true;
    for (int32_t i = 0; i < n; ++i) {
        if (dmax[i] != static_cast<double>(static_cast<float>(stage[i])) || dmax_days[i] != 1.0f ||
            dmin[i] != DBL_MAX) {
            restarted = false;
        }
    }
    fu_gpu_dw_destroy(h);
    std::printf("  device vs per-step host envelope mismatches = %d / %d cells; sparse sampling "
                "misses the peak of %d cells (worst %.4f ft)\n",
                mismatches, n, missed, worst_missed);
    if (mismatches != 0 || missed == 0 || !restarted) {
        std::fprintf(stderr, "  [FAIL] water-surface envelope gate failed\n");
        return 1;
    }
    std::printf("  [PASS] per-step device water-surface envelope\n");
    return 0;
}

// The device face-velocity envelope folds every accepted step: use before start is refused;
// the Maximum record does not depend on the `solved` flag while the Minimum is set only by
// solved steps; the inflow faces start and record a nonzero maximum after their first nonzero
// sample; every record is finite; and a restart clears the records. (The exact per-step parity
// with the host output velocity is graded end to end by the VRAM drivers' envelope check.)
static int run_velocity_envelope_test() {
    std::printf("\n--- Test 1d: Per-Step Device Face-Velocity Envelope (30x30 flood pulse) ---\n");
    DwTestMesh mesh = build_synthetic_dw_mesh(30, 30, 50.0, 12, false);
    for (int32_t y = 13; y < 17; ++y) mesh.initial_stage[y * 30] += 2.5;
    const int32_t nf = mesh.num_faces;

    FuGpuDwMeshDesc mdesc = mesh.desc();
    FuGpuDwConfig cfg = default_dw_cfg(1e-11);
    FuGpuDwHandle* ha = nullptr;  // solved flag from each step's correction cell
    FuGpuDwHandle* hb = nullptr;  // solved flag always 0
    auto fail = [&](const char* what, FuGpuDwHandle* h) -> int {
        std::fprintf(stderr, "  [FAIL] %s: %s\n", what, fu_gpu_dw_last_error(h));
        fu_gpu_dw_destroy(ha);
        fu_gpu_dw_destroy(hb);
        return 1;
    };
    if (fu_gpu_dw_create(&mdesc, &cfg, &ha) != FU_GPU_AGMG_OK) return fail("create", nullptr);
    if (fu_gpu_dw_create(&mdesc, &cfg, &hb) != FU_GPU_AGMG_OK) return fail("create", nullptr);

    std::vector<float> amax(nf), amax_days(nf), amin(nf), amin_days(nf);
    std::vector<float> bmax(nf), bmax_days(nf), bmin(nf), bmin_days(nf);
    std::vector<uint8_t> astarted(nf), bstarted(nf);
    if (fu_gpu_dw_velocity_envelope_update(ha, 0.0f, 1) != FU_GPU_AGMG_ERR_INVALID_ARG ||
        fu_gpu_dw_read_velocity_envelope(ha, amax.data(), amax_days.data(), amin.data(),
                                         amin_days.data(), astarted.data()) !=
            FU_GPU_AGMG_ERR_INVALID_ARG) {
        return fail("velocity envelope use before start was not refused", ha);
    }
    if (fu_gpu_dw_velocity_envelope_start(ha, 0.0f) != FU_GPU_AGMG_OK) return fail("start", ha);
    if (fu_gpu_dw_velocity_envelope_start(hb, 0.0f) != FU_GPU_AGMG_OK) return fail("start", hb);

    const int steps = 16;
    const double dt = 15.0;
    int32_t solved_steps = 0;
    for (int step = 0; step < steps; ++step) {
        std::vector<FuGpuDwFluxBc> flux_bcs;
        const double inflow_q = step < 6 ? 1500.0 : 0.0;
        for (int32_t y = 13; y < 17; ++y) {
            int32_t f = mesh.west_faces[y];
            // The face flow area the host forcing distributes with: the output velocity of an
            // imposed-flow face is its discharge over this area.
            flux_bcs.push_back(
                {f, 0, -inflow_q, static_cast<double>(mesh.face_min_elev[f]) + 2.0, 40.0});
        }
        std::vector<FuGpuDwStageBc> stage_bcs;
        for (int32_t y = 10; y < 20; ++y) {
            int32_t f = mesh.east_faces[y];
            stage_bcs.push_back({f, 0, static_cast<double>(mesh.face_min_elev[f]) + 0.3, -1.0});
        }
        FuGpuDwStepInput in{};
        in.uniform_rain_rate = -1.0;
        in.dt = dt;
        in.theta = 1.0;
        in.stage_tolerance = 0.005;
        in.volume_tolerance = 0.005;
        in.max_iterations = 20;
        in.num_stage_faces = static_cast<int32_t>(stage_bcs.size());
        in.num_flux_faces = static_cast<int32_t>(flux_bcs.size());
        in.stage_faces = stage_bcs.data();
        in.flux_faces = flux_bcs.data();
        FuGpuDwStepOutput oa{}, ob{};
        if (fu_gpu_dw_step(ha, &in, &oa) != FU_GPU_AGMG_OK) return fail("step", ha);
        if (fu_gpu_dw_step(hb, &in, &ob) != FU_GPU_AGMG_OK) return fail("step", hb);
        const float days = static_cast<float>(((step + 1) * dt) / 3600.0) / 24.0f;
        const int32_t solved = oa.max_corr_cell >= 0 ? 1 : 0;
        solved_steps += solved;
        if (fu_gpu_dw_velocity_envelope_update(ha, days, solved) != FU_GPU_AGMG_OK) {
            return fail("update", ha);
        }
        if (fu_gpu_dw_velocity_envelope_update(hb, days, 0) != FU_GPU_AGMG_OK) {
            return fail("update", hb);
        }
    }
    if (fu_gpu_dw_read_velocity_envelope(ha, amax.data(), amax_days.data(), amin.data(),
                                         amin_days.data(), astarted.data()) != FU_GPU_AGMG_OK) {
        return fail("read", ha);
    }
    if (fu_gpu_dw_read_velocity_envelope(hb, bmax.data(), bmax_days.data(), bmin.data(),
                                         bmin_days.data(), bstarted.data()) != FU_GPU_AGMG_OK) {
        return fail("read", hb);
    }
    const float first_day = static_cast<float>(dt / 3600.0) / 24.0f;
    const float last_day = static_cast<float>((steps * dt) / 3600.0) / 24.0f;
    int32_t max_differ = 0, b_min_touched = 0, a_min_set = 0, not_finite = 0, bad_day = 0;
    int32_t moving = 0;
    for (int32_t f = 0; f < nf; ++f) {
        if (amax[f] != bmax[f] || amax_days[f] != bmax_days[f] || astarted[f] != bstarted[f]) {
            ++max_differ;
        }
        if (bmin[f] != 3.4e38f || bmin_days[f] != 0.0f) ++b_min_touched;
        if (amin[f] != 3.4e38f) ++a_min_set;
        if (!std::isfinite(amax[f]) || !std::isfinite(amin[f])) ++not_finite;
        if (amax[f] != 0.0f) {
            ++moving;
            if (!(amax_days[f] > first_day && amax_days[f] <= last_day)) ++bad_day;
        }
    }
    int32_t inflow_missing = 0;
    for (int32_t y = 13; y < 17; ++y) {
        const int32_t f = mesh.west_faces[y];
        if (!astarted[f] || amax[f] == 0.0f) ++inflow_missing;
    }
    // A restart clears the records.
    if (fu_gpu_dw_velocity_envelope_start(ha, 1.0f) != FU_GPU_AGMG_OK) return fail("restart", ha);
    if (fu_gpu_dw_read_velocity_envelope(ha, amax.data(), amax_days.data(), amin.data(),
                                         amin_days.data(), astarted.data()) != FU_GPU_AGMG_OK) {
        return fail("read after restart", ha);
    }
    bool restarted = true;
    for (int32_t f = 0; f < nf; ++f) {
        if (amax[f] != 0.0f || amax_days[f] != 1.0f || amin[f] != 3.4e38f || amin_days[f] != 1.0f ||
            astarted[f] != 0) {
            restarted = false;
        }
    }
    fu_gpu_dw_destroy(ha);
    fu_gpu_dw_destroy(hb);
    std::printf("  faces=%d moving=%d solved_steps=%d/%d; maximum differs with the solved flag on "
                "%d faces; unsolved minimum touched on %d faces; solved minimum set on %d faces; "
                "non-finite %d; maximum day outside (first, last] %d; inflow faces unrecorded %d\n",
                nf, moving, solved_steps, steps, max_differ, b_min_touched, a_min_set, not_finite,
                bad_day, inflow_missing);
    if (max_differ != 0 || b_min_touched != 0 || (solved_steps > 0 && a_min_set == 0) ||
        not_finite != 0 || bad_day != 0 || inflow_missing != 0 || moving == 0 || !restarted) {
        std::fprintf(stderr, "  [FAIL] face-velocity envelope gate failed\n");
        return 1;
    }
    std::printf("  [PASS] per-step device face-velocity envelope\n");
    return 0;
}

// The dry-step rule on the device: a step that starts with every cell at its minimum elevation,
// no source, no prescribed inflow and no imposed stage above its cell is left unsolved (refresh
// kind -1, no iteration, no correction cell, the stages kept, only the prescribed flows on their
// faces); inflow, an imposed stage above the cell or rain makes the step solved; with the rule
// off a dry step is solved.
static int run_dry_step_test() {
    std::printf("\n--- Test 1e: Device Dry-Step Rule (10x10 dry mesh) ---\n");
    DwTestMesh mesh = build_synthetic_dw_mesh(10, 10, 50.0, 12, false);
    const int32_t n = mesh.num_cells;
    const int32_t nf = mesh.num_faces;
    for (int32_t i = 0; i < n; ++i) mesh.initial_stage[i] = static_cast<double>(mesh.cell_min_elev[i]);

    FuGpuDwMeshDesc mdesc = mesh.desc();
    FuGpuDwConfig cfg = default_dw_cfg(1e-11);
    FuGpuDwHandle* h = nullptr;
    auto fail = [&](const char* what) -> int {
        std::fprintf(stderr, "  [FAIL] %s: %s\n", what, fu_gpu_dw_last_error(h));
        fu_gpu_dw_destroy(h);
        return 1;
    };
    if (fu_gpu_dw_create(&mdesc, &cfg, &h) != FU_GPU_AGMG_OK) return fail("create");
    if (fu_gpu_dw_set_dry_step_skip(h, 1) != FU_GPU_AGMG_OK) return fail("set_dry_step_skip");

    std::vector<double> stage(n), q(nf);
    auto base_input = [&]() {
        FuGpuDwStepInput in{};
        in.uniform_rain_rate = -1.0;
        in.dt = 15.0;
        in.theta = 1.0;
        in.stage_tolerance = 0.005;
        in.volume_tolerance = 0.005;
        in.max_iterations = 20;
        return in;
    };
    auto skipped = [](const FuGpuDwStepOutput& o) {
        return o.refresh_kind == -1 && o.iterations == 0 && o.max_corr_cell == -1 &&
               o.max_res_cell == -1 && o.converged == 1;
    };
    auto stages_kept = [&]() {
        for (int32_t i = 0; i < n; ++i) {
            if (stage[i] != mesh.initial_stage[i]) return false;
        }
        return true;
    };
    int32_t failures = 0;

    // 1. Nothing feeds the dry mesh: skipped, stages kept, no discharge.
    FuGpuDwStepInput in = base_input();
    FuGpuDwStepOutput out{};
    if (fu_gpu_dw_step(h, &in, &out) != FU_GPU_AGMG_OK) return fail("dry step");
    if (fu_gpu_dw_read_state(h, stage.data(), q.data()) != FU_GPU_AGMG_OK) return fail("read_state");
    bool zero_q = std::all_of(q.begin(), q.end(), [](double v) { return v == 0.0; });
    std::printf("  unfed dry step: skipped=%d stages kept=%d zero discharge=%d\n", skipped(out),
                stages_kept(), zero_q);
    if (!skipped(out) || !stages_kept() || !zero_q) ++failures;

    // 2. A withdrawal on the west line does not feed the mesh: skipped, the prescribed flow kept.
    std::vector<FuGpuDwFluxBc> withdraw;
    for (int32_t y = 3; y < 7; ++y) {
        const int32_t f = mesh.west_faces[y];
        withdraw.push_back({f, 0, 25.0, std::nan("")});
    }
    in = base_input();
    in.num_flux_faces = static_cast<int32_t>(withdraw.size());
    in.flux_faces = withdraw.data();
    if (fu_gpu_dw_step(h, &in, &out) != FU_GPU_AGMG_OK) return fail("withdrawal step");
    if (fu_gpu_dw_read_state(h, stage.data(), q.data()) != FU_GPU_AGMG_OK) return fail("read_state");
    bool prescribed = true;
    for (const auto& bc : withdraw) prescribed = prescribed && q[bc.face] == bc.discharge;
    std::printf("  withdrawal-only dry step: skipped=%d stages kept=%d prescribed flow kept=%d\n",
                skipped(out), stages_kept(), prescribed);
    if (!skipped(out) || !stages_kept() || !prescribed) ++failures;

    // 3. An imposed stage above its cell feeds the mesh: solved.
    std::vector<FuGpuDwStageBc> high;
    for (int32_t y = 3; y < 7; ++y) {
        const int32_t f = mesh.east_faces[y];
        high.push_back({f, 0, static_cast<double>(mesh.face_min_elev[f]) + 1.0, -1.0});
    }
    FuGpuDwHandle* hs = nullptr;
    if (fu_gpu_dw_create(&mdesc, &cfg, &hs) != FU_GPU_AGMG_OK) return fail("create stage");
    if (fu_gpu_dw_set_dry_step_skip(hs, 1) != FU_GPU_AGMG_OK) return fail("set_dry_step_skip");
    in = base_input();
    in.num_stage_faces = static_cast<int32_t>(high.size());
    in.stage_faces = high.data();
    FuGpuDwStepOutput os{};
    const int32_t rc_stage = fu_gpu_dw_step(hs, &in, &os);
    fu_gpu_dw_destroy(hs);
    std::printf("  imposed stage above the cell: rc=%d solved=%d\n", rc_stage, !skipped(os));
    if (rc_stage != FU_GPU_AGMG_OK || skipped(os)) ++failures;

    // 4. Rain feeds the mesh: solved.
    FuGpuDwHandle* hr = nullptr;
    if (fu_gpu_dw_create(&mdesc, &cfg, &hr) != FU_GPU_AGMG_OK) return fail("create rain");
    if (fu_gpu_dw_set_dry_step_skip(hr, 1) != FU_GPU_AGMG_OK) return fail("set_dry_step_skip");
    in = base_input();
    in.uniform_rain_rate = 1.0e-4;
    FuGpuDwStepOutput orain{};
    const int32_t rc_rain = fu_gpu_dw_step(hr, &in, &orain);
    fu_gpu_dw_destroy(hr);
    std::printf("  rain on the dry mesh: rc=%d solved=%d source_vol=%.3e\n", rc_rain,
                !skipped(orain), orain.source_vol);
    if (rc_rain != FU_GPU_AGMG_OK || skipped(orain) || !(orain.source_vol > 0.0)) ++failures;

    // 5. Inflow on the west line feeds the mesh: solved, and the mesh wets.
    std::vector<FuGpuDwFluxBc> inflow;
    for (int32_t y = 3; y < 7; ++y) {
        const int32_t f = mesh.west_faces[y];
        inflow.push_back({f, 0, -200.0, static_cast<double>(mesh.face_min_elev[f]) + 1.0});
    }
    in = base_input();
    in.num_flux_faces = static_cast<int32_t>(inflow.size());
    in.flux_faces = inflow.data();
    if (fu_gpu_dw_step(h, &in, &out) != FU_GPU_AGMG_OK) return fail("inflow step");
    if (fu_gpu_dw_read_state(h, stage.data(), q.data()) != FU_GPU_AGMG_OK) return fail("read_state");
    std::printf("  inflow on the dry mesh: solved=%d wetted=%d\n", !skipped(out), !stages_kept());
    if (skipped(out) || stages_kept()) ++failures;
    fu_gpu_dw_destroy(h);
    h = nullptr;

    // 6. The rule off: a dry, unfed step is solved.
    if (fu_gpu_dw_create(&mdesc, &cfg, &h) != FU_GPU_AGMG_OK) return fail("create off");
    if (fu_gpu_dw_set_dry_step_skip(h, 0) != FU_GPU_AGMG_OK) return fail("set_dry_step_skip off");
    in = base_input();
    const int32_t rc_off = fu_gpu_dw_step(h, &in, &out);
    std::printf("  rule off: rc=%d solved=%d\n", rc_off, out.refresh_kind != -1);
    if (rc_off != FU_GPU_AGMG_OK || out.refresh_kind == -1) ++failures;
    fu_gpu_dw_destroy(h);

    if (failures != 0) {
        std::fprintf(stderr, "  [FAIL] dry-step rule gate failed (%d checks)\n", failures);
        return 1;
    }
    std::printf("  [PASS] device dry-step rule\n");
    return 0;
}

// The step-start active grid (fu_gpu_dw_set_active_seeds) against a host search over the same
// mesh: a pond alone, a dry boundary cell besides (one hop out), a dry structure cell (at the
// distance of a wet one), one cell in both lists, and a grid above the limit.
static int run_active_grid_test() {
    std::printf("\n--- Test 1f: Step-Start Active Grid (40x40 mesh) ---\n");
    const int32_t nx = 40, ny = 40;
    int32_t failures = 0;
    struct Case { const char* name; int32_t pond; bool boundary, structure; };
    for (const Case& c : {Case{"pond", 2, false, false}, Case{"pond and boundary", 2, true, false},
                          Case{"pond and structure", 2, false, true},
                          Case{"pond, structure and boundary", 2, true, true},
                          Case{"wide pond", 20, true, false}}) {
        DwTestMesh mesh = build_synthetic_dw_mesh(nx, ny, 50.0, 12, false);
        const int32_t n = mesh.num_cells, nf = mesh.num_faces;
        for (int32_t i = 0; i < n; ++i) mesh.initial_stage[i] = static_cast<double>(mesh.cell_min_elev[i]);
        for (int32_t y = 18; y < 18 + c.pond && y < ny; ++y) {
            for (int32_t x = 18; x < 18 + c.pond && x < nx; ++x) mesh.initial_stage[y * nx + x] += 0.5;
        }
        // Dry cells on the west edge.
        std::vector<int32_t> boundary, structure;
        if (c.boundary) boundary.push_back(3 * nx);
        if (c.structure) structure = {3 * nx, 36 * nx};
        // Host search over physical and ghost cells.
        int32_t cells = n;
        for (int32_t f = 0; f < nf; ++f) {
            cells = std::max(cells, std::max(mesh.face_cell_a[f], mesh.face_cell_b[f]) + 1);
        }
        std::vector<int32_t> level(static_cast<size_t>(cells), 99);
        for (int32_t s : boundary) level[s] = 1;
        for (int32_t s : structure) level[s] = 0;
        for (int32_t i = 0; i < n; ++i) {
            if (mesh.initial_stage[i] > static_cast<double>(mesh.cell_min_elev[i])) level[i] = 0;
        }
        for (int32_t hop = 0; hop < 5; ++hop) {
            for (int32_t f = 0; f < nf; ++f) {
                const int32_t a = mesh.face_cell_a[f], b = mesh.face_cell_b[f];
                if (a >= n || b >= n) continue;
                if (level[a] == hop && level[b] == 99) level[b] = hop + 1;
                if (level[b] == hop && level[a] == 99) level[a] = hop + 1;
            }
        }
        int32_t want = 0;
        for (int32_t i = 0; i < n; ++i) want += level[i] != 99;
        std::vector<uint8_t> ghost(static_cast<size_t>(cells), 0);
        for (int32_t f = 0; f < nf; ++f) {
            const int32_t a = mesh.face_cell_a[f], b = mesh.face_cell_b[f];
            if (a < n && b >= n && level[a] != 99) ghost[b] = 1;
            if (b < n && a >= n && level[b] != 99) ghost[a] = 1;
        }
        int32_t total = want;
        for (uint8_t g : ghost) total += g;
        if (total > static_cast<int32_t>(cells * 0.3)) want = 0;

        FuGpuDwMeshDesc mdesc = mesh.desc();
        FuGpuDwConfig cfg = default_dw_cfg(1e-11);
        FuGpuDwHandle* h = nullptr;
        FuGpuDwStepInput in{};
        in.uniform_rain_rate = -1.0;
        in.dt = 1.0;
        in.theta = 1.0;
        in.stage_tolerance = 100.0;  // the first outer iteration ends the step: no local grid
        in.volume_tolerance = 0.005;
        in.max_iterations = 20;
        FuGpuDwStepOutput out{};
        const bool ran = fu_gpu_dw_create(&mdesc, &cfg, &h) == FU_GPU_AGMG_OK &&
                         fu_gpu_dw_set_active_seeds(
                             h, static_cast<int32_t>(structure.size()), structure.data(),
                             static_cast<int32_t>(boundary.size()), boundary.data()) ==
                             FU_GPU_AGMG_OK &&
                         fu_gpu_dw_step(h, &in, &out) == FU_GPU_AGMG_OK;
        const bool ok = ran && out.active_cells == want;
        std::printf("  [%s] %s: %d active cells, host search %d (%d with ghosts, of %d)\n",
                    ok ? "PASS" : "FAIL", c.name, out.active_cells, want, total, cells);
        if (!ran) std::fprintf(stderr, "  %s\n", fu_gpu_dw_last_error(h));
        fu_gpu_dw_destroy(h);
        failures += ok ? 0 : 1;
    }
    return failures;
}

static int run_500k_benchmark(double agmg_tol, const DwTestMesh& mesh) {
    FuGpuDwMeshDesc mdesc = mesh.desc();
    FuGpuDwConfig cfg = default_dw_cfg(agmg_tol);
    cfg.agmg.freeze_steps = 20;

    auto t_create0 = std::chrono::steady_clock::now();
    FuGpuDwHandle* h = nullptr;
    int32_t rc = fu_gpu_dw_create(&mdesc, &cfg, &h);
    auto t_create1 = std::chrono::steady_clock::now();
    if (rc != FU_GPU_AGMG_OK) {
        std::fprintf(stderr, "  [FAIL] 500k create (tol=%.0e) rc=%d: %s\n", agmg_tol, rc, fu_gpu_dw_last_error(nullptr));
        return 1;
    }
    double create_ms = std::chrono::duration<double, std::milli>(t_create1 - t_create0).count();

    // Wetting-front inflow along west channel + downstream stage/normal-depth BCs on east.
    std::vector<FuGpuDwFluxBc> flux_bcs;
    std::vector<FuGpuDwStageBc> stage_bcs;
    std::vector<FuGpuDwNormalDepthBc> nd_bcs;
    for (int32_t y = 260; y < 365; ++y) {
        int32_t fw = mesh.west_faces[y];
        flux_bcs.push_back({fw, 0, -1800.0, static_cast<double>(mesh.face_min_elev[fw]) + 4.0});
    }
    for (int32_t y = 260; y < 312; ++y) {
        int32_t fe = mesh.east_faces[y];
        stage_bcs.push_back({fe, 0, static_cast<double>(mesh.face_min_elev[fe]) + 1.2, -1.0});
    }
    for (int32_t y = 312; y < 365; ++y) {
        nd_bcs.push_back({mesh.east_faces[y], 0, 0.0015});
    }

    // Warmup/cold step (builds initial AGMG hierarchy once)
    FuGpuDwStepOutput cold_out{};
    double cold_wall_ms = 0.0;
    {
        FuGpuDwStepInput in{};
        in.uniform_rain_rate = -1.0;
        in.dt = 10.0;
        in.theta = 1.0;
        in.stage_tolerance = 0.005;
        in.volume_tolerance = 0.005;
        in.max_iterations = 20;
        in.num_stage_faces = static_cast<int32_t>(stage_bcs.size());
        in.num_flux_faces = static_cast<int32_t>(flux_bcs.size());
        in.num_normal_depth_faces = static_cast<int32_t>(nd_bcs.size());
        in.stage_faces = stage_bcs.data();
        in.flux_faces = flux_bcs.data();
        in.normal_depth_faces = nd_bcs.data();
        auto t0 = std::chrono::steady_clock::now();
        rc = fu_gpu_dw_step(h, &in, &cold_out);
        auto t1 = std::chrono::steady_clock::now();
        cold_wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (rc != FU_GPU_AGMG_OK) {
            std::fprintf(stderr, "  [FAIL] 500k cold step rc=%d: %s\n", rc, fu_gpu_dw_last_error(h));
            fu_gpu_dw_destroy(h);
            return 1;
        }
    }

    // 10 steady-state wetting-front steps (100% VRAM resident, zero full-mesh PCIe copies!)
    std::vector<double> f_ms, a_ms, ref_ms, r_ms, s_ms, fin_ms, tot_ms;
    int sum_newton = 0, sum_krylov = 0, gal_steps = 0;
    uint64_t peak_vram = cold_out.vram_used_bytes;

    for (int step = 1; step <= 10; ++step) {
        // Ramp inflow hydrograph so every step drives active wetting & nonlinear Casulli iterations
        double q_step = 1800.0 + 350.0 * static_cast<double>(step);
        for (auto& fb : flux_bcs) fb.discharge = -q_step;

        FuGpuDwStepInput in{};
        in.uniform_rain_rate = -1.0;
        in.dt = 10.0;
        in.theta = 1.0;
        in.stage_tolerance = 0.005;
        in.volume_tolerance = 0.005;
        in.max_iterations = 20;
        in.num_stage_faces = static_cast<int32_t>(stage_bcs.size());
        in.num_flux_faces = static_cast<int32_t>(flux_bcs.size());
        in.num_normal_depth_faces = static_cast<int32_t>(nd_bcs.size());
        in.stage_faces = stage_bcs.data();
        in.flux_faces = flux_bcs.data();
        in.normal_depth_faces = nd_bcs.data();

        FuGpuDwStepOutput out{};
        auto t0 = std::chrono::steady_clock::now();
        rc = fu_gpu_dw_step(h, &in, &out);
        auto t1 = std::chrono::steady_clock::now();
        double wall = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (rc != FU_GPU_AGMG_OK) {
            std::fprintf(stderr, "  [FAIL] 500k step %d rc=%d: %s\n", step, rc, fu_gpu_dw_last_error(h));
            fu_gpu_dw_destroy(h);
            return 1;
        }
        f_ms.push_back(out.forcing_ms);
        a_ms.push_back(out.assemble_ms);
        ref_ms.push_back(out.refresh_ms);
        r_ms.push_back(out.rows_spmv_ms);
        s_ms.push_back(out.solve_ms);
        fin_ms.push_back(out.finish_ms);
        tot_ms.push_back(wall);
        sum_newton += out.iterations;
        sum_krylov += out.total_krylov_iters;
        if (out.refresh_kind == 3) gal_steps++;
        peak_vram = std::max(peak_vram, out.vram_used_bytes);
    }

    auto med = [](std::vector<double> v) -> double {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    double m_f = med(f_ms), m_a = med(a_ms), m_ref = med(ref_ms);
    double m_r = med(r_ms), m_s = med(s_ms), m_fin = med(fin_ms), m_tot = med(tot_ms);
    double vram_mib = static_cast<double>(peak_vram) / (1024.0 * 1024.0);

    std::printf("\n  === 500,000-cell (1,001,425-face, 30-knot CSR) Full VRAM DW [tol=%.0e] ===\n", agmg_tol);
    std::printf("    Startup upload: %.1f ms | Cold step 0: %.1f ms (Newton=%d, Krylov=%d) | Peak VRAM: %.1f MiB\n",
                create_ms, cold_wall_ms, cold_out.iterations, cold_out.total_krylov_iters, vram_mib);
    std::printf("    10-Step Median Breakdown (Galerkin-reused %d/10, avg %.2f Newton iters, %.1f Krylov iters/step):\n",
                gal_steps, static_cast<double>(sum_newton) / 10.0, static_cast<double>(sum_krylov) / 10.0);
    std::printf("      gpu_forcing_ms          = %7.3f ms\n", m_f);
    std::printf("      gpu_assemble_ms         = %7.3f ms\n", m_a);
    std::printf("      gpu_galerkin_refresh_ms = %7.3f ms  (step Galerkin + inner O(N) diag refresh)\n", m_ref);
    std::printf("      gpu_rows_spmv_ms        = %7.3f ms  (all Casulli iters combined)\n", m_r);
    std::printf("      gpu_solve_ms            = %7.3f ms  (all AGMG Krylov solves combined)\n", m_s);
    std::printf("      gpu_finish_ms           = %7.3f ms\n", m_fin);
    std::printf("      TOTAL wall ms/step      = %7.3f ms/step\n", m_tot);
    std::printf("    Speedups on GTX 1660 Ti (288 GB/s):\n");
    std::printf("      vs. 8-core CPU DW (2,813 ms/step):  %5.1fx\n", 2813.0 / m_tot);
    std::printf("      vs. 4-core HEC-RAS 7.0.2 (~430 ms): %5.1fx\n", 430.0 / m_tot);
    std::printf("      vs. Hybrid P06 (150 ms/step):       %5.2fx\n", 150.0 / m_tot);
    std::printf("    Bandwidth-Scaled Projections:\n");
    std::printf("      NVIDIA A100 SXM (2,039 GB/s, 7.08x): ~%5.2f ms/step (~%.0fx vs 8c CPU, ~%.0fx vs HEC-RAS 7.0.2)\n",
                m_tot / 7.08, 2813.0 / (m_tot / 7.08), 430.0 / (m_tot / 7.08));
    std::printf("      NVIDIA H100 SXM (3,350 GB/s, 11.6x): ~%5.2f ms/step (~%.0fx vs 8c CPU, ~%.0fx vs HEC-RAS 7.0.2)\n",
                m_tot / 11.63, 2813.0 / (m_tot / 11.63), 430.0 / (m_tot / 11.63));

    fu_gpu_dw_destroy(h);
    return 0;
}

static void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

// Step levers on the 500k wetting front: each lever must run every step and stay within
// 0.02 ft of the lever-free stages (twice the 0.005 ft volume/stage tolerances plus margin), and
// a malformed lever setting must be refused at create.
static int run_lever_regression(const DwTestMesh& mesh) {
    std::printf("\n--- Test 4: Step levers (front-local collapse, outer-2 skip, certified stop) ---\n");
    const char* names[] = {"FAST_UNSTEADY_GPU_DW_ASPIN", "FAST_UNSTEADY_GPU_DW_OUTER2_SKIP",
                           "FAST_UNSTEADY_GPU_DW_CERT_TOL"};
    struct Lever {
        const char* label;
        const char* values[3];
    };
    const Lever levers[] = {
        {"base", {nullptr, nullptr, "off"}},
        {"aspin", {"1", nullptr, "off"}},
        {"outer2-skip", {nullptr, "1", "off"}},
        {"cert-default", {nullptr, nullptr, nullptr}},
        {"cert-1e-5", {nullptr, nullptr, "1e-5"}},
        {"all", {"1", "1", nullptr}},
    };
    FuGpuDwMeshDesc mdesc = mesh.desc();
    std::vector<double> base_stage;
    int failures = 0;
    for (const Lever& lv : levers) {
        for (int k = 0; k < 3; ++k) set_env_var(names[k], lv.values[k]);
        FuGpuDwConfig cfg = default_dw_cfg(1e-9);
        cfg.agmg.freeze_steps = 20;
        FuGpuDwHandle* h = nullptr;
        if (fu_gpu_dw_create(&mdesc, &cfg, &h) != FU_GPU_AGMG_OK) {
            std::fprintf(stderr, "  [FAIL] lever %s create: %s\n", lv.label, fu_gpu_dw_last_error(nullptr));
            failures++;
            continue;
        }
        std::vector<FuGpuDwFluxBc> flux_bcs;
        std::vector<FuGpuDwStageBc> stage_bcs;
        std::vector<FuGpuDwNormalDepthBc> nd_bcs;
        for (int32_t y = 260; y < 365; ++y) {
            int32_t fw = mesh.west_faces[y];
            flux_bcs.push_back({fw, 0, -1800.0, static_cast<double>(mesh.face_min_elev[fw]) + 4.0});
        }
        for (int32_t y = 260; y < 312; ++y) {
            int32_t fe = mesh.east_faces[y];
            stage_bcs.push_back({fe, 0, static_cast<double>(mesh.face_min_elev[fe]) + 1.2, -1.0});
        }
        for (int32_t y = 312; y < 365; ++y) {
            nd_bcs.push_back({mesh.east_faces[y], 0, 0.0015});
        }
        int solves = 0, krylov = 0;
        bool ok = true;
        for (int step = 0; step <= 10 && ok; ++step) {
            double q_step = 1800.0 + 350.0 * static_cast<double>(step);
            for (auto& fb : flux_bcs) fb.discharge = -q_step;
            FuGpuDwStepInput in{};
            in.uniform_rain_rate = -1.0;
            in.dt = 10.0;
            in.theta = 1.0;
            in.stage_tolerance = 0.005;
            in.volume_tolerance = 0.005;
            in.max_iterations = 20;
            in.num_stage_faces = static_cast<int32_t>(stage_bcs.size());
            in.num_flux_faces = static_cast<int32_t>(flux_bcs.size());
            in.num_normal_depth_faces = static_cast<int32_t>(nd_bcs.size());
            in.stage_faces = stage_bcs.data();
            in.flux_faces = flux_bcs.data();
            in.normal_depth_faces = nd_bcs.data();
            FuGpuDwStepOutput out{};
            if (fu_gpu_dw_step(h, &in, &out) != FU_GPU_AGMG_OK) {
                std::fprintf(stderr, "  [FAIL] lever %s step %d: %s\n", lv.label, step, fu_gpu_dw_last_error(h));
                ok = false;
                break;
            }
            solves += out.iterations;
            krylov += out.total_krylov_iters;
        }
        std::vector<double> stage(static_cast<size_t>(mesh.num_cells), 0.0);
        if (ok && fu_gpu_dw_read_state(h, stage.data(), nullptr) != FU_GPU_AGMG_OK) ok = false;
        fu_gpu_dw_destroy(h);
        if (!ok) {
            failures++;
            continue;
        }
        double max_diff = 0.0;
        bool finite = true;
        for (size_t i = 0; i < stage.size(); ++i) {
            if (!std::isfinite(stage[i])) finite = false;
            if (!base_stage.empty()) max_diff = std::max(max_diff, std::fabs(stage[i] - base_stage[i]));
        }
        if (base_stage.empty()) base_stage = stage;
        const bool pass = finite && max_diff <= 0.02;
        std::printf("  [%s] lever %-12s solves=%d krylov=%d max|dstage| vs base=%.3e ft\n",
                    pass ? "PASS" : "FAIL", lv.label, solves, krylov, max_diff);
        if (!pass) failures++;
    }
    // A malformed lever setting is refused, not ignored.
    set_env_var(names[0], "maybe");
    set_env_var(names[1], nullptr);
    set_env_var(names[2], nullptr);
    {
        FuGpuDwConfig cfg = default_dw_cfg(1e-9);
        FuGpuDwHandle* h = nullptr;
        int32_t rc = fu_gpu_dw_create(&mdesc, &cfg, &h);
        if (rc == FU_GPU_AGMG_ERR_INVALID_ARG) {
            std::printf("  [PASS] lever malformed setting refused: %s\n", fu_gpu_dw_last_error(nullptr));
        } else {
            std::fprintf(stderr, "  [FAIL] lever malformed setting accepted (rc=%d)\n", rc);
            fu_gpu_dw_destroy(h);
            failures++;
        }
    }
    set_env_var(names[0], nullptr);
    return failures;
}

// One storm on `mesh`: ten steps with the inflow scaled by `scale`. The freeze length of 4 makes
// the hierarchy rebuild several times. Returns false, with the message in `error`, on any failure.
// `device`, when given, receives the device the session ran on.
static bool run_storm(const DwTestMesh& mesh, double scale, std::vector<double>& state,
                      std::string& error, int32_t* device = nullptr) {
    FuGpuDwMeshDesc mdesc = mesh.desc();
    FuGpuDwConfig cfg = default_dw_cfg(1e-9);
    cfg.agmg.freeze_steps = 4;
    cfg.agmg.use_cuda_graph = 0;
    FuGpuDwHandle* h = nullptr;
    if (fu_gpu_dw_create(&mdesc, &cfg, &h) != FU_GPU_AGMG_OK) {
        error = fu_gpu_dw_last_error(nullptr);
        return false;
    }
    if (device) *device = fu_gpu_dw_session_device(h);
    std::vector<FuGpuDwFluxBc> flux_bcs;
    std::vector<FuGpuDwNormalDepthBc> nd_bcs;
    for (int32_t y = 260; y < 365; ++y) {
        const int32_t fw = mesh.west_faces[y];
        flux_bcs.push_back({fw, 0, 0.0, static_cast<double>(mesh.face_min_elev[fw]) + 4.0});
        nd_bcs.push_back({mesh.east_faces[y], 0, 0.0015});
    }
    bool ok = true;
    for (int step = 0; step < 10 && ok; ++step) {
        for (auto& fb : flux_bcs) fb.discharge = -scale * (1800.0 + 350.0 * step);
        FuGpuDwStepInput in{};
        in.uniform_rain_rate = -1.0;
        in.dt = 10.0;
        in.theta = 1.0;
        in.stage_tolerance = 0.005;
        in.volume_tolerance = 0.005;
        in.max_iterations = 20;
        in.num_flux_faces = static_cast<int32_t>(flux_bcs.size());
        in.num_normal_depth_faces = static_cast<int32_t>(nd_bcs.size());
        in.flux_faces = flux_bcs.data();
        in.normal_depth_faces = nd_bcs.data();
        FuGpuDwStepOutput out{};
        ok = fu_gpu_dw_step(h, &in, &out) == FU_GPU_AGMG_OK;
    }
    const size_t n = static_cast<size_t>(mesh.num_cells);
    state.assign(n + static_cast<size_t>(mesh.num_faces), 0.0);
    ok = ok && fu_gpu_dw_read_state(h, state.data(), state.data() + n) == FU_GPU_AGMG_OK;
    if (!ok) error = fu_gpu_dw_last_error(h);
    fu_gpu_dw_destroy(h);
    return ok;
}

// Storms that run at the same time and share the static arrays must end bit for bit as they do
// alone, for any number of rebuild threads, and the pool must be empty afterwards.
static int run_shared_session_test(const DwTestMesh& mesh) {
    std::printf("\n--- Test 5: Concurrent storms on shared static arrays ---\n");
    const std::vector<double> scales = {1.0, 0.8, 1.25};
    auto same = [](const std::vector<double>& a, const std::vector<double>& b) {
        return a.size() == b.size() && !a.empty() &&
               std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
    };
    int failures = 0;
    auto check = [&](bool pass, const char* what) {
        std::printf("  [%s] %s\n", pass ? "PASS" : "FAIL", what);
        if (!pass) failures++;
    };

    std::vector<std::vector<double>> solo(scales.size()), shared(scales.size());
    std::vector<std::string> errors(scales.size());
    fu_gpu_dw_set_shared_sessions(0);
    // The storms alone rebuild their hierarchies on the host, the shared ones below on the device.
    set_env_var("FAST_UNSTEADY_GPU_AMG_SETUP", "host");
    set_env_var("FAST_UNSTEADY_GPU_AMG_HOST_THREADS", "1");
    for (size_t s = 0; s < scales.size(); ++s) {
        if (!run_storm(mesh, scales[s], solo[s], errors[s])) {
            std::fprintf(stderr, "  [FAIL] solo storm %zu: %s\n", s, errors[s].c_str());
            return failures + 1;
        }
    }
    check(!same(solo[0], solo[1]) && !same(solo[0], solo[2]), "the storms differ from each other");
    set_env_var("FAST_UNSTEADY_GPU_AMG_HOST_THREADS", "5");
    std::vector<double> threaded;
    check(run_storm(mesh, scales[0], threaded, errors[0]) && same(solo[0], threaded),
          "five rebuild threads reproduce one thread bit for bit");
    set_env_var("FAST_UNSTEADY_GPU_AMG_HOST_THREADS", nullptr);
    set_env_var("FAST_UNSTEADY_GPU_AMG_SETUP", "device");
    std::vector<double> on_device;
    check(run_storm(mesh, scales[0], on_device, errors[0]) && same(solo[0], on_device),
          "rebuilds on the device reproduce the host's bit for bit");

    // Another mesh: same patterns, other bed elevations. It must not receive this mesh's arrays.
    DwTestMesh other = mesh;
    for (float& z : other.cell_min_elev) z -= 0.125f;
    std::vector<double> other_solo, other_shared;
    if (!run_storm(other, 1.0, other_solo, errors[0])) {
        std::fprintf(stderr, "  [FAIL] other mesh: %s\n", errors[0].c_str());
        return failures + 1;
    }

    fu_gpu_dw_set_shared_sessions(1);
    // A session that outlives the storms shows how much the pool saves.
    FuGpuDwMeshDesc mdesc = mesh.desc();
    FuGpuDwConfig cfg = default_dw_cfg(1e-9);
    cfg.agmg.use_cuda_graph = 0;
    FuGpuDwHandle *first = nullptr, *second = nullptr;
    uint64_t resident = 0, saved = 0;
    check(fu_gpu_dw_create(&mdesc, &cfg, &first) == FU_GPU_AGMG_OK, "create the first session");
    fu_gpu_dw_shared_stats(&resident, &saved);
    const uint64_t one = resident;
    check(resident > 0, "the first session fills the pool");
    check(fu_gpu_dw_create(&mdesc, &cfg, &second) == FU_GPU_AGMG_OK, "create the second session");
    fu_gpu_dw_shared_stats(&resident, &saved);
    std::printf("  pool: %.1f MiB resident, %.1f MiB saved by the second session\n",
                static_cast<double>(resident) / (1024.0 * 1024.0),
                static_cast<double>(saved) / (1024.0 * 1024.0));
    check(resident == one && saved >= one, "the second session adds no static array");
    fu_gpu_dw_destroy(first);
    fu_gpu_dw_destroy(second);

    bool other_ok = false;
    std::vector<uint8_t> ok(scales.size(), 0);
    {
        std::vector<std::thread> threads;
        for (size_t s = 0; s < scales.size(); ++s) {
            threads.emplace_back(
                [&, s] { ok[s] = run_storm(mesh, scales[s], shared[s], errors[s]) ? 1 : 0; });
        }
        std::string other_error;
        threads.emplace_back([&] { other_ok = run_storm(other, 1.0, other_shared, other_error); });
        for (auto& t : threads) t.join();
    }
    for (size_t s = 0; s < scales.size(); ++s) {
        if (!ok[s]) std::fprintf(stderr, "  storm %zu: %s\n", s, errors[s].c_str());
        check(ok[s] && same(solo[s], shared[s]), "concurrent storm is bitwise identical to solo");
    }
    check(other_ok && same(other_solo, other_shared),
          "a storm on another mesh at the same time is bitwise identical to solo");
    fu_gpu_dw_shared_stats(&resident, &saved);
    check(resident == 0 && saved == 0, "the pool is empty after the last session");
    uint64_t resident_peak = 0, saved_peak = 0;
    fu_gpu_dw_shared_peak(&resident_peak, &saved_peak);
    check(resident_peak >= one && saved_peak >= one, "the pool peaks outlive the sessions");
    fu_gpu_dw_set_shared_sessions(0);
    set_env_var("FAST_UNSTEADY_GPU_AMG_SETUP", nullptr);
    return failures;
}

// Storms placed over every visible device end bit for bit as on device 0 alone (between cards of
// one model), each device counts its own, and all memory comes back. With one card this covers the
// same code with a list of one; `test_session_scheduler` covers the choice between several.
static int run_device_placement_test(const DwTestMesh& mesh) {
    std::printf("\n--- Test 6: Storms placed on devices ---\n");
    int failures = 0;
    auto check = [&](bool pass, const char* what) {
        std::printf("  [%s] %s\n", pass ? "PASS" : "FAIL", what);
        if (!pass) failures++;
    };
    int32_t visible = 0;
    check(fu_gpu_dw_device_count(&visible) == FU_GPU_AGMG_OK && visible > 0, "devices are counted");
    const int32_t missing[] = {0, visible}, twice[] = {0, 0}, negative[] = {-1};
    check(fu_gpu_dw_set_devices(missing, nullptr, 2) == FU_GPU_AGMG_ERR_NO_DEVICE,
          "a device that is not there is refused");
    check(fu_gpu_dw_set_devices(twice, nullptr, 2) == FU_GPU_AGMG_ERR_INVALID_ARG,
          "a device listed twice is refused");
    check(fu_gpu_dw_set_devices(negative, nullptr, 1) == FU_GPU_AGMG_ERR_NO_DEVICE,
          "a negative device is refused");

    const std::vector<double> scales = {1.0, 0.8, 1.25, 0.9, 1.1};
    const size_t storms = scales.size();
    std::vector<std::vector<double>> solo(storms), placed(storms);
    std::vector<std::string> errors(storms);
    fu_gpu_dw_set_shared_sessions(0);
    for (size_t s = 0; s < storms; ++s) {
        if (!run_storm(mesh, scales[s], solo[s], errors[s])) {
            std::fprintf(stderr, "  [FAIL] solo storm %zu: %s\n", s, errors[s].c_str());
            return failures + 1;
        }
    }

    std::vector<int32_t> ids;
    std::vector<FuGpuDwDeviceStats> before(static_cast<size_t>(visible));
    std::vector<FuGpuAgmgDeviceInfo> free_before(static_cast<size_t>(visible));
    bool one_model = true;
    for (int32_t d = 0; d < visible; ++d) {
        ids.push_back(d);
        fu_gpu_dw_device_stats(d, &before[static_cast<size_t>(d)]);
        FuGpuAgmgDeviceInfo& info = free_before[static_cast<size_t>(d)];
        info.device_id = d;
        if (fu_gpu_agmg_probe(&info) != FU_GPU_AGMG_OK) {
            std::fprintf(stderr, "  [FAIL] probe %d: %s\n", d, fu_gpu_agmg_last_error(nullptr));
            return failures + 1;
        }
        one_model = one_model && std::strcmp(info.name, free_before[0].name) == 0;
    }

    // A cap that one session exceeds rules its device out.
    const std::vector<uint64_t> tiny(ids.size(), 64ULL << 20);
    check(fu_gpu_dw_set_devices(ids.data(), tiny.data(), visible) == FU_GPU_AGMG_OK,
          "a cap per device is taken");
    std::vector<double> none;
    std::string refused;
    check(!run_storm(mesh, 1.0, none, refused) &&
              refused.find("budget exceeded") != std::string::npos,
          "a storm over every device's cap is refused");

    check(fu_gpu_dw_set_devices(ids.data(), nullptr, visible) == FU_GPU_AGMG_OK,
          "every visible device is listed");
    fu_gpu_dw_set_shared_sessions(1);
    std::vector<uint8_t> ok(storms, 0);
    std::vector<int32_t> device(storms, -1);
    {
        std::vector<std::thread> threads;
        for (size_t s = 0; s < storms; ++s) {
            threads.emplace_back([&, s] {
                ok[s] = run_storm(mesh, scales[s], placed[s], errors[s], &device[s]) ? 1 : 0;
            });
        }
        for (auto& t : threads) t.join();
    }
    std::vector<uint64_t> per_device(static_cast<size_t>(visible), 0);
    for (size_t s = 0; s < storms; ++s) {
        if (!ok[s]) std::fprintf(stderr, "  storm %zu: %s\n", s, errors[s].c_str());
        const bool listed = device[s] >= 0 && device[s] < visible;
        if (listed) per_device[static_cast<size_t>(device[s])]++;
        const bool same = solo[s].size() == placed[s].size() && !solo[s].empty() &&
                          std::memcmp(solo[s].data(), placed[s].data(),
                                      solo[s].size() * sizeof(double)) == 0;
        check(ok[s] && listed && (same || !one_model), "placed storm is bitwise identical to solo");
    }
    for (int32_t d = 0; d < visible; ++d) {
        const size_t k = static_cast<size_t>(d);
        FuGpuDwDeviceStats after{};
        fu_gpu_dw_device_stats(d, &after);
        std::printf("  device %d: %llu storms, at most %d at once, shared %.1f MiB, saved %.1f MiB\n",
                    d, static_cast<unsigned long long>(after.sessions - before[k].sessions),
                    after.live_peak, static_cast<double>(after.shared_peak_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(after.saved_peak_bytes) / (1024.0 * 1024.0));
        check(after.sessions - before[k].sessions == per_device[k] && per_device[k] > 0,
              "the device counts its storms, and had some");
        check(after.live == 0 && after.reserved_bytes == 0 && after.shared_bytes == 0 &&
                  after.saved_bytes == 0,
              "nothing stays booked on the device");
    }

    // A listed device serves sessions that do not run at once as well.
    fu_gpu_dw_set_shared_sessions(0);
    std::vector<double> alone;
    int32_t alone_on = -1;
    check(run_storm(mesh, scales[0], alone, errors[0], &alone_on) && alone_on >= 0 &&
              (!one_model || (alone.size() == solo[0].size() &&
                              std::memcmp(alone.data(), solo[0].data(),
                                          alone.size() * sizeof(double)) == 0)),
          "a storm alone on the list is bitwise identical to solo");
    check(fu_gpu_dw_set_devices(nullptr, nullptr, 0) == FU_GPU_AGMG_OK, "the list is cleared");
    return failures;
}

// The structure flows of one linked run: a flow law Q = q0 + k (z_a - z_b) from cell_a to cell_b.
struct TestLink {
    FuGpuDwTransfer transfer{};
    double q0 = 0.0;
    double k = 0.0;
    bool tangent = false;
    int32_t returned = 1;
    int32_t calls = 0;
    int32_t restless_calls = 0;  // calls that report a moving flow whatever the flow did
    double last_flow = std::numeric_limits<double>::infinity();
    FuGpuDwTransfer full{};
};

// The watched cells are {cell_a, cell_b}.
static int32_t test_link_flow(void* user, int32_t phase, int32_t, const double* stage,
                              FuGpuDwTransfer* out, int32_t* moving) {
    TestLink& link = *static_cast<TestLink*>(user);
    ++link.calls;
    if (link.returned != 1) return link.returned;
    if (phase == FU_GPU_DW_LINK_RESUME) {
        out[0] = link.full;
        return 1;
    }
    FuGpuDwTransfer t = link.transfer;
    t.flow = link.q0 + link.k * (stage[0] - stage[1]);
    t.slope_a = link.tangent ? link.k : 0.0;
    t.slope_b = link.tangent ? -link.k : 0.0;
    t.entry_a = stage[0];
    t.entry_b = stage[1];
    *moving = (!link.tangent && std::fabs(t.flow - link.last_flow) > 1e-7) ||
              link.calls <= link.restless_calls;
    link.last_flow = t.flow;
    if (phase == FU_GPU_DW_LINK_FULL || phase == FU_GPU_DW_LINK_START) link.full = t;
    out[0] = t;
    return 1;
}

// Same-mesh structures on a closed, ponded 30x30 mesh: flows between cells, flows in place of a
// face, cut sections and lowered beds against runs that need none of them.
static int run_structure_test() {
    std::printf("\n--- Test 1g: Same-mesh structures (30x30 closed pond, 6 steps) ---\n");
    DwTestMesh mesh = build_synthetic_dw_mesh(30, 30, 50.0, 12, false);
    for (double& z : mesh.initial_stage) z += 2.5;
    const FuGpuDwMeshDesc mdesc = mesh.desc();
    const FuGpuDwConfig cfg = default_dw_cfg(1e-13);
    const int32_t cell_a = 10 * 30 + 15, cell_b = 20 * 30 + 15;
    const int32_t face = 15 * 29 + 14;  // between cells 15 * 30 + 14 and the next
    const int32_t left = mesh.face_cell_a[face], right = mesh.face_cell_b[face];
    int32_t failures = 0;

    struct Run {
        std::vector<double> stage, flow;
        bool ok = false;
    };
    auto run = [&](const char* name, TestLink* link, const FuGpuDwSections* sections, const double* sources) {
        Run r;
        r.stage.assign(static_cast<size_t>(mesh.num_cells), 0.0);
        r.flow.assign(static_cast<size_t>(mesh.num_faces), 0.0);
        FuGpuDwHandle* h = nullptr;
        int32_t rc = fu_gpu_dw_create(&mdesc, &cfg, &h);
        if (rc == FU_GPU_AGMG_OK && link) {
            const int32_t watched[2] = {link->transfer.cell_a, link->transfer.cell_b};
            rc = fu_gpu_dw_set_watch(h, 2, watched, 0, nullptr);
        }
        if (rc == FU_GPU_AGMG_OK && sections) rc = fu_gpu_dw_set_sections(h, sections);
        for (int step = 0; rc == FU_GPU_AGMG_OK && step < 6; ++step) {
            FuGpuDwStepInput in{};
            in.uniform_rain_rate = -1.0;
            in.dt = 15.0;
            in.theta = 1.0;
            in.stage_tolerance = 1e-9;
            in.volume_tolerance = 1e-9;
            in.max_iterations = 60;
            in.source_rates = sources;
            FuGpuDwStepOutput out{};
            if (link) {
                link->last_flow = std::numeric_limits<double>::infinity();
                const FuGpuDwLinks links{test_link_flow, link, 1, 0};
                rc = fu_gpu_dw_step_linked(h, &in, &out, &links);
            } else {
                rc = fu_gpu_dw_step(h, &in, &out);
            }
        }
        if (rc == FU_GPU_AGMG_OK) rc = fu_gpu_dw_read_state(h, r.stage.data(), r.flow.data());
        r.ok = rc == FU_GPU_AGMG_OK;
        if (!r.ok) {
            std::fprintf(stderr, "  [FAIL] %s rc=%d: %s\n", name, rc, fu_gpu_dw_last_error(h));
            ++failures;
        }
        fu_gpu_dw_destroy(h);
        return r;
    };
    auto worst = [](const std::vector<double>& a, const std::vector<double>& b) {
        double d = 0.0;
        for (size_t i = 0; i < a.size(); ++i) d = std::max(d, std::fabs(a[i] - b[i]));
        return d;
    };
    auto check = [&](const char* name, bool ok, double value, const char* unit) {
        std::printf("  [%s] %s: %.3e %s\n", ok ? "PASS" : "FAIL", name, value, unit);
        if (!ok) ++failures;
    };
    auto volume = [&](const std::vector<double>& stage, int32_t cell, double drop) {
        double v = 0.0;
        for (int32_t i = 0; i < mesh.num_cells; ++i) {
            v += cpu_cell_storage(mesh, i, stage[i] + (i == cell ? drop : 0.0)).first;
        }
        return v;
    };
    auto between = [&](int32_t a, int32_t b, int32_t on) {
        TestLink link;
        link.transfer.cell_a = a;
        link.transfer.cell_b = b;
        link.transfer.face = on;
        return link;
    };

    const Run plain = run("plain", nullptr, nullptr, nullptr);

    // A step no structure adds to is the plain step.
    TestLink none = between(cell_a, cell_b, -1);
    none.returned = 0;
    const Run idle = run("no flows", &none, nullptr, nullptr);
    check("no structure flow is the plain step",
          idle.stage == plain.stage && idle.flow == plain.flow && none.calls > 0,
          worst(idle.stage, plain.stage), "ft");

    // A held flow is a source at one cell and a sink at the other.
    TestLink held = between(cell_a, cell_b, -1);
    held.q0 = 60.0;
    const Run carried = run("held flow", &held, nullptr, nullptr);
    std::vector<double> sources(static_cast<size_t>(mesh.num_cells), 0.0);
    sources[cell_a] = -60.0;
    sources[cell_b] = 60.0;
    const Run sourced = run("sources", nullptr, nullptr, sources.data());
    double d = worst(carried.stage, sourced.stage);
    check("a flow between cells is a source and a sink", d < 1e-6, d, "ft");
    d = worst(carried.stage, plain.stage);
    check("and moves the water", d > 0.05, d, "ft");

    // The tangent changes the path to the solution, not the solution.
    TestLink fixed = between(cell_a, cell_b, -1);
    fixed.k = 12.0;
    TestLink tangent = fixed;
    tangent.tangent = true;
    const Run by_fixed = run("fixed point", &fixed, nullptr, nullptr);
    const Run by_tangent = run("tangent", &tangent, nullptr, nullptr);
    d = worst(by_fixed.stage, by_tangent.stage);
    check("a tangent reaches the fixed point", d < 1e-6, d, "ft");
    d = worst(by_tangent.stage, plain.stage);
    check("and its flow is not zero", d > 1e-3, d, "ft");

    // A listed face that reads its own table, or a cut equal to it, changes nothing.
    const uint32_t k0 = mesh.face_htab_offsets[face];
    const uint32_t rows = mesh.face_htab_offsets[face + 1] - k0;
    const uint8_t own_kind = FU_GPU_DW_SECTION_OWN, cut_kind = FU_GPU_DW_SECTION_CUT;
    const uint32_t no_rows[2] = {0u, 0u};
    const uint32_t all_rows[2] = {0u, rows};
    FuGpuDwSections own{};
    own.num_faces = 1;
    own.faces = &face;
    own.kinds = &own_kind;
    own.row_offsets = no_rows;
    const Run same = run("own section", nullptr, &own, nullptr);
    check("a face listed at its own section", same.stage == plain.stage && same.flow == plain.flow,
          worst(same.stage, plain.stage), "ft");
    FuGpuDwSections cut = own;
    cut.kinds = &cut_kind;
    cut.row_offsets = all_rows;
    cut.num_rows = static_cast<int32_t>(rows);
    cut.elevation = &mesh.face_htab_elev[k0];
    cut.area = &mesh.face_htab_area[k0];
    cut.perimeter = &mesh.face_htab_perim[k0];
    cut.manning_n = &mesh.face_htab_manning_n[k0];
    const Run equal = run("equal cut", nullptr, &cut, nullptr);
    d = worst(equal.stage, plain.stage);
    check("a cut equal to the face's own table", d < 1e-6, d, "ft");

    // A deeper cut in a lowered bed carries more and still conserves the water.
    std::vector<float> deep(cut.elevation, cut.elevation + rows);
    for (float& z : deep) z -= 1.5f;
    const float bed = mesh.cell_min_elev[right] - 1.5f;
    const double drop = static_cast<double>(mesh.cell_min_elev[right]) - static_cast<double>(bed);
    FuGpuDwSections breach = cut;
    breach.elevation = deep.data();
    breach.num_cells = 1;
    breach.cells = &right;
    breach.beds = &bed;
    breach.drops = &drop;
    const Run open = run("breach", nullptr, &breach, nullptr);
    const double before = volume(mesh.initial_stage, right, drop);
    double error = std::fabs(volume(open.stage, right, drop) - before) / before;
    check("a cut in a lowered bed keeps the volume", error < 1e-9, error, "relative");
    check("and carries more flow",
          std::fabs(open.flow[face]) > std::fabs(plain.flow[face]) + 1.0,
          std::fabs(open.flow[face]) - std::fabs(plain.flow[face]), "cfs");

    // A prescribed face carries the structure flow and no other.
    const uint8_t weir_kind = FU_GPU_DW_SECTION_PRESCRIBED;
    FuGpuDwSections weir = own;
    weir.kinds = &weir_kind;
    TestLink over = between(left, right, face);
    over.q0 = 75.0;
    const Run crest = run("prescribed", &over, &weir, nullptr);
    d = std::fabs(crest.flow[face] - 75.0);
    check("a prescribed face carries the structure flow", d < 1e-9, d, "cfs");
    const double start = volume(mesh.initial_stage, -1, 0.0);
    error = std::fabs(volume(crest.stage, -1, 0.0) - start) / start;
    check("and keeps the volume", error < 1e-9, error, "relative");

    // HEC-RAS 6.6 rule: with nothing left to seed a local grid, a flow that still moves holds a 7.0
    // step open and ends a 6.6 step at the third outer iteration.
    FuGpuDwStepOutput ended[2]{};
    std::vector<double> reached[2];
    TestLink restless[2] = {between(cell_a, cell_b, -1), between(cell_a, cell_b, -1)};
    for (int on = 0; on < 2; ++on) {
        FuGpuDwHandle* h66 = nullptr;
        const int32_t cells[2] = {cell_a, cell_b};
        restless[on].q0 = 1.0;
        restless[on].restless_calls = 8;
        FuGpuDwStepInput loose{};
        loose.uniform_rain_rate = -1.0;
        loose.dt = 15.0;
        loose.theta = 1.0;
        loose.stage_tolerance = 0.5;
        loose.volume_tolerance = 0.5;
        loose.max_iterations = 60;
        const FuGpuDwLinks moving{test_link_flow, &restless[on], 1, 0};
        reached[on].assign(static_cast<size_t>(mesh.num_cells), 0.0);
        const bool ran =
            fu_gpu_dw_create(&mdesc, &cfg, &h66) == FU_GPU_AGMG_OK &&
            fu_gpu_dw_set_watch(h66, 2, cells, 0, nullptr) == FU_GPU_AGMG_OK &&
            fu_gpu_dw_set_empty_grid_rule(h66, on) == FU_GPU_AGMG_OK &&
            fu_gpu_dw_step_linked(h66, &loose, &ended[on], &moving) == FU_GPU_AGMG_OK &&
            fu_gpu_dw_read_state(h66, reached[on].data(), nullptr) == FU_GPU_AGMG_OK;
        if (!ran) {
            std::fprintf(stderr, "  [FAIL] empty-grid rule %d: %s\n", on, fu_gpu_dw_last_error(h66));
            ++failures;
        }
        fu_gpu_dw_destroy(h66);
    }
    check("7.0: a moving flow holds the step open",
          ended[0].active_cells >= 0 && ended[0].outer_iterations >= 6,
          ended[0].outer_iterations, "outer iterations");
    check("6.6: an empty local grid ends it",
          ended[1].active_cells == -1 && ended[1].outer_iterations == 3 && ended[1].converged,
          ended[1].outer_iterations, "outer iterations");
    d = worst(reached[0], reached[1]);
    check("6.6: at a stage inside the tolerance", d < 0.5 && restless[1].calls < restless[0].calls, d,
          "ft");

    // What the engine cannot take is refused.
    FuGpuDwHandle* h = nullptr;
    if (fu_gpu_dw_create(&mdesc, &cfg, &h) != FU_GPU_AGMG_OK) return failures + 1;
    TestLink link = between(cell_a, cell_b, -1);
    const FuGpuDwLinks links{test_link_flow, &link, 1, 0};
    FuGpuDwStepInput in{};
    in.uniform_rain_rate = -1.0;
    in.dt = 15.0;
    in.theta = 1.0;
    in.stage_tolerance = 0.005;
    in.volume_tolerance = 0.005;
    in.max_iterations = 20;
    FuGpuDwStepOutput out{};
    const bool unwatched = fu_gpu_dw_step_linked(h, &in, &out, &links) == FU_GPU_AGMG_ERR_INVALID_ARG;
    const int32_t watched[2] = {cell_a, cell_b};
    fu_gpu_dw_set_watch(h, 2, watched, 0, nullptr);
    link.returned = 2;
    const bool crowded = fu_gpu_dw_step_linked(h, &in, &out, &links) == FU_GPU_AGMG_ERR_INVALID_ARG;
    link.returned = -1;
    const bool stopped = fu_gpu_dw_step_linked(h, &in, &out, &links) == FU_GPU_AGMG_ERR_INVALID_ARG;
    const uint8_t kind = FU_GPU_DW_SECTION_OWN;
    const uint32_t offsets[2] = {0u, 0u};
    FuGpuDwSections edge{};
    edge.num_faces = 1;
    edge.faces = &mesh.west_faces[0];
    edge.kinds = &kind;
    edge.row_offsets = offsets;
    const bool boundary = fu_gpu_dw_set_sections(h, &edge) == FU_GPU_AGMG_ERR_INVALID_ARG;
    fu_gpu_dw_destroy(h);
    const bool refused = unwatched && crowded && stopped && boundary;
    std::printf("  [%s] refused: no watched cells=%d, too many flows=%d, host stop=%d, boundary face=%d\n",
                refused ? "PASS" : "FAIL", unwatched, crowded, stopped, boundary);
    if (!refused) ++failures;
    return failures == 0 ? 0 : 1;
}

int main() {
    std::printf("=== Full VRAM-Resident P06 2D Diffusion Wave Live Verification ===\n");
    int failures = 0;

    // 0. The CPU reference of this file against the Rust engine; no device is needed.
    std::printf("\n--- Test 0: Golden vectors of the Rust engine ---\n");
    failures += run_golden_rules_test();
    failures += run_golden_steps_test(false);

    FuGpuAgmgDeviceInfo dev{};
    dev.device_id = 0;
    if (fu_gpu_agmg_probe(&dev) != FU_GPU_AGMG_OK) {
        std::fprintf(stderr, "[FAIL] probe: %s\n", fu_gpu_agmg_last_error(nullptr));
        return 1;
    }
    std::printf("Device: %s (SM %d.%d, %d SMs, VRAM %.0f/%.0f MiB free, %.0f GB/s)\n",
                dev.name, dev.sm_major, dev.sm_minor, dev.multiprocessor_count,
                static_cast<double>(dev.free_vram_bytes) / (1024.0 * 1024.0),
                static_cast<double>(dev.total_vram_bytes) / (1024.0 * 1024.0),
                dev.peak_bandwidth_gb_s);

    failures += run_golden_steps_test(true);

    // A breach override belongs to one handle. Check it between two default handles.
    {
        const DwTestMesh m = golden_mesh();
        const FuGpuDwMeshDesc desc = m.desc();
        int32_t normal = -1;
        for (int i = 0; i < 3; ++i) {
            FuGpuDwConfig cfg = default_dw_cfg(1e-13);
            cfg.breach_cert = i == 1;
            FuGpuDwHandle* h = nullptr;
            FuGpuDwSolverStats stats{};
            if (fu_gpu_dw_create(&desc, &cfg, &h) != FU_GPU_AGMG_OK ||
                fu_gpu_dw_solver_stats(h, &stats) != FU_GPU_AGMG_OK ||
                (i == 1 && normal >= 0 && stats.cert_mode != FU_GPU_DW_CERT_SCHUR_COLLATZ) ||
                (i == 2 && stats.cert_mode != normal)) {
                std::fprintf(stderr, "[FAIL] per-session breach certified stop\n");
                ++failures;
            }
            if (i == 0) normal = stats.cert_mode;
            fu_gpu_dw_destroy(h);
        }
    }

    // 1. Exact 7.0.2 DW 30x30 parity & volume conservation test
    failures += run_parity_test_30x30(1.0);
    failures += run_parity_test_30x30(0.6);
    failures += run_parity_test_30x30(0.6, true);
    failures += run_twin_face_test();
    failures += run_device_rain_region_test();
    failures += run_envelope_test();
    failures += run_velocity_envelope_test();
    failures += run_dry_step_test();
    failures += run_active_grid_test();
    failures += run_structure_test();

    // 2. Build 500,000-cell (800x625 = 500,000 cells, 1,001,425 faces) 30-knot wetting-front mesh
    std::printf("\n--- Building 500,000-cell (800x625) 30-knot 7.0.2 DW Mesh ---\n");
    DwTestMesh mesh500k = build_synthetic_dw_mesh(800, 625, 50.0, 30, true);
    std::printf("  Mesh ready: cells=%d, faces=%d, upper_nnz=%zu, grad_nnz=%zu\n",
                mesh500k.num_cells, mesh500k.num_faces, mesh500k.upper_col_idx.size(),
                mesh500k.grad_nbr_face.size());
    // Seed initial wet channel + shallow ponding across ~65% of valley so step 0 builds a rich
    // multi-level hierarchy while leaving dry overbanks for the advancing wetting front!
    for (int32_t y = 0; y < 625; ++y) {
        double cy = (static_cast<double>(y) + 0.5) / 625.0;
        for (int32_t x = 0; x < 800; ++x) {
            double cx = (static_cast<double>(x) + 0.5) / 800.0;
            int32_t id = y * 800 + x;
            double chan_c = 0.5 + 0.08 * std::sin(2.0 * 3.141592653589793 * cx);
            if (std::fabs(cy - chan_c) < 0.14) {
                mesh500k.initial_stage[id] += 2.2;
            } else if (std::fabs(cy - chan_c) < 0.34 && x < 500) {
                mesh500k.initial_stage[id] += 0.35;
            }
        }
    }

    // 3. MemoryBudget Enforcement on 500k VRAM DW engine
    std::printf("\n--- Test 2: MemoryBudget Enforcement on 500k VRAM DW ---\n");
    {
        FuGpuDwMeshDesc mdesc = mesh500k.desc();
        FuGpuDwConfig cfg = default_dw_cfg(1e-9);
        cfg.agmg.max_vram_bytes = 64ULL * 1024ULL * 1024ULL; // 64 MiB cap (500k 30-knot needs ~900 MiB)
        FuGpuDwHandle* h = nullptr;
        int32_t rc = fu_gpu_dw_create(&mdesc, &cfg, &h);
        if (rc == FU_GPU_AGMG_ERR_BUDGET_EXCEEDED) {
            std::printf("  [PASS] MemoryBudget rejected 500k DW under 64 MiB cap: %s\n",
                        fu_gpu_dw_last_error(nullptr));
        } else {
            std::fprintf(stderr, "  [FAIL] expected FU_GPU_AGMG_ERR_BUDGET_EXCEEDED (-4), got %d\n", rc);
            fu_gpu_dw_destroy(h);
            failures++;
        }
    }

    // 4. Full 500k 10-step Wetting-Front Benchmark (tol=1e-6 and tol=1e-9)
    std::printf("\n--- Test 3: Full 500,000-cell 10-Step Wetting-Front 2D DW Benchmark ---\n");
    failures += run_500k_benchmark(1e-6, mesh500k);
    failures += run_500k_benchmark(1e-9, mesh500k);
    failures += run_lever_regression(mesh500k);
    failures += run_shared_session_test(mesh500k);
    failures += run_device_placement_test(mesh500k);

    std::printf("\n=== Summary: %s (failures=%d) ===\n", failures == 0 ? "ALL PASSED" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}
