#!/usr/bin/env python3
"""
KT-0B Matrix Generator: Synthetic 500k-cell eBFE 2D Diffusive Wave SPD Casulli M-Matrix.

Constructs A = D(z) + T matching HEC-RAS 7.0.2 / fast-unsteady dw.rs properties:
  - 500,000 cells (800 x 625) unstructured-style 2D graph
  - 10^10x face conductance contrast (incised channel + 1000:1 breakline slivers + shallow wet fringe)
  - 10% isolated dry cells (decoupled 1x1 diagonal floor A_cell, matching dw.rs:317-319)
  - kappa(A) ~ 10^10 - 10^11
  - Secondary diagonal vector D_next simulating a Casulli inner iteration wetting-slope change
  - Known ground-truth increment dx_true (ft) so AmgX accuracy & +5280 ft NAVD88 datum safety are exact

Binary CSR format (.bin):
  magic[4] = b"KT0B", int32 n, int32 nnz,
  int32 row_ptr[n+1], int32 col_idx[nnz], float64 val[nnz],
  float64 rhs[n], float64 x_true[n], float64 diag_next[n]
"""

import argparse
import struct
import time
from pathlib import Path

import numpy as np
import scipy.io
import scipy.sparse as sp


def generate_ebfe_dw_matrix(nx: int, ny: int, seed: int = 42):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n = nx * ny
    yy, xx = np.mgrid[0:ny, 0:nx]
    x_norm = xx / float(nx)
    y_norm = yy / float(ny)

    # 1. Realistic watershed zones:
    #    - Meandering main channel (deep, high conductance)
    #    - 1000:1 breakline sliver corridor along road/levee embankment
    #    - Floodplain wet cells + ~10% isolated dry fringe cells
    chan_center = 0.50 + 0.14 * np.sin(2.0 * np.pi * x_norm * 1.5)
    dist_chan = np.abs(y_norm - chan_center)
    is_channel = dist_chan < 0.025

    # Breakline sliver corridor parallel to y = 0.30 and x = 0.60
    is_sliver_h = np.abs(y_norm - 0.30) < 0.008
    is_sliver_v = np.abs(x_norm - 0.60) < 0.008
    is_sliver = is_sliver_h | is_sliver_v

    # ~10% dry upland boundary cells (isolated diagonal rows matching dw.rs:317-319)
    is_dry = (y_norm < 0.05) | (y_norm > 0.95)

    # Cell plan/storage surface area D_ii = A_i(z_i) (ft^2)
    # Normal cells ~ 2,500 ft^2; sliver cells ~ 25 ft^2; pond cells ~ 25,000 ft^2
    cell_area = np.full((ny, nx), 2500.0, dtype=np.float64)
    cell_area *= np.exp(rng.normal(0.0, 0.25, size=(ny, nx)))
    cell_area[is_sliver] = 25.0 * rng.uniform(0.5, 2.0, size=np.count_nonzero(is_sliver))
    cell_area[is_channel] = 1200.0 * rng.uniform(0.8, 1.5, size=np.count_nonzero(is_channel))
    # Shallow wet transition cells have tiny subgrid dV/dz ~ 1e-3 - 10 ft^2 (tip-of-wetting storage slope)
    is_fringe = (y_norm >= 0.05) & (y_norm < 0.12) | (y_norm > 0.88) & (y_norm <= 0.95)
    cell_area[is_fringe] = np.power(10.0, rng.uniform(-3.0, 1.0, size=np.count_nonzero(is_fringe)))
    # Dry cells get full plan area diagonal floor A_cell > 0 (dw.rs:317-319)
    cell_area[is_dry] = 2500.0

    # 2. Horizontal (x) and Vertical (y) face conductances w_k >= 0 (10^10x contrast!)
    # Base floodplain conductance ~ 1e2 - 1e4 ft^2/s
    wx = np.power(10.0, rng.uniform(1.5, 3.5, size=(ny, nx - 1)))
    wy = np.power(10.0, rng.uniform(1.5, 3.5, size=(ny - 1, nx)))

    # Main channel: very high conductance ~ 1e6 - 1e7 ft^2/s
    ch_x = is_channel[:, :-1] & is_channel[:, 1:]
    ch_y = is_channel[:-1, :] & is_channel[1:, :]
    wx[ch_x] = np.power(10.0, rng.uniform(6.0, 7.2, size=np.count_nonzero(ch_x)))
    wy[ch_y] = np.power(10.0, rng.uniform(6.0, 7.2, size=np.count_nonzero(ch_y)))

    # Breakline sliver anisotropy (1000:1 aspect ratio -> strong across short axis, weak along long axis)
    sl_h_y = is_sliver_h[:-1, :] | is_sliver_h[1:, :]
    wy[sl_h_y] = np.power(10.0, rng.uniform(6.8, 7.8, size=np.count_nonzero(sl_h_y)))
    sl_v_x = is_sliver_v[:, :-1] | is_sliver_v[:, 1:]
    wx[sl_v_x] = np.power(10.0, rng.uniform(6.8, 7.8, size=np.count_nonzero(sl_v_x)))

    # Shallow wet fringe: ultra-weak conductance ~ 1e-3 - 1e-1 (achieving ~10^10x contrast!)
    fr_x = is_fringe[:, :-1] | is_fringe[:, 1:]
    fr_y = is_fringe[:-1, :] | is_fringe[1:, :]
    wx[fr_x] = np.power(10.0, rng.uniform(-3.0, -1.0, size=np.count_nonzero(fr_x)))
    wy[fr_y] = np.power(10.0, rng.uniform(-3.0, -1.0, size=np.count_nonzero(fr_y)))

    # Dry cells have strictly zero incident face conductance (exact M-matrix decoupling)
    dry_x = is_dry[:, :-1] | is_dry[:, 1:]
    dry_y = is_dry[:-1, :] | is_dry[1:, :]
    wx[dry_x] = 0.0
    wy[dry_y] = 0.0

    # 3. Assemble symmetric CSR M-matrix A = D + T
    idx = np.arange(n, dtype=np.int32).reshape(ny, nx)

    # Filter nonzero faces
    mask_x = wx > 0.0
    ax = idx[:, :-1][mask_x]
    bx = idx[:, 1:][mask_x]
    vx = wx[mask_x]

    mask_y = wy > 0.0
    ay = idx[:-1, :][mask_y]
    by = idx[1:, :][mask_y]
    vy = wy[mask_y]

    u = np.concatenate([ax, ay])
    v = np.concatenate([bx, by])
    w = np.concatenate([vx, vy])

    diag = cell_area.ravel().copy()
    np.add.at(diag, u, w)
    np.add.at(diag, v, w)

    # Build full symmetric CSR (with sorted column indices per row, as required by AmgX)
    rows = np.concatenate([np.arange(n, dtype=np.int32), u, v])
    cols = np.concatenate([np.arange(n, dtype=np.int32), v, u])
    vals = np.concatenate([diag, -w, -w])

    A = sp.coo_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64).tocsr()
    A.sort_indices()
    A.sum_duplicates()

    # Secondary diagonal simulating Casulli inner iteration wetting-slope update on ~5% wet cells
    diag_next = diag.copy()
    wet_ids = np.flatnonzero(~is_dry.ravel())
    changed = rng.choice(wet_ids, size=max(1, len(wet_ids) // 20), replace=False)
    diag_next[changed] += cell_area.ravel()[changed] * rng.uniform(0.5, 4.0, size=len(changed))

    # Realistic stage increment solution x_true (ft) + exact RHS r = A * x_true
    x_true = (
        0.15 * np.sin(2.0 * np.pi * x_norm.ravel()) * np.cos(np.pi * y_norm.ravel())
        + 0.05 * rng.normal(0.0, 1.0, size=n)
    )
    x_true[is_dry.ravel()] = 0.0
    rhs = A @ x_true

    # Diagnostics
    w_min = float(w.min())
    w_max = float(w.max())
    contrast = w_max / w_min
    d_min = float(diag.min())
    d_max = float(diag.max())

    # Estimate lambda_max (Gershgorin / 20-step power iteration) and rough lambda_min (inverse/Rayleigh smooth mode)
    q = rng.normal(size=n)
    q /= np.linalg.norm(q)
    for _ in range(25):
        q = A @ q
        lam_max = float(np.linalg.norm(q))
        q /= lam_max

    # Smooth constant-like wet mode Rayleigh quotient gives upper bound on lambda_min -> lower bound on kappa
    wet_vec = (~is_dry.ravel()).astype(np.float64)
    wet_vec /= np.linalg.norm(wet_vec)
    rayleigh_const = float(wet_vec @ (A @ wet_vec))
    # Localized fringe mode Rayleigh quotient (tighter upper bound on lambda_min!)
    fringe_vec = is_fringe.ravel().astype(np.float64)
    fringe_vec /= max(np.linalg.norm(fringe_vec), 1.0)
    rayleigh_fringe = float(fringe_vec @ (A @ fringe_vec))
    lam_min_upper = min(rayleigh_const, rayleigh_fringe, d_min)
    kappa_lower_bound = lam_max / max(lam_min_upper, 1e-30)

    # Also check Jacobi-equilibrated A_hat = D^{-1/2} A D^{-1/2} off-diagonal dynamic range
    inv_sqrt_d = 1.0 / np.sqrt(diag)
    w_eq = w * inv_sqrt_d[u] * inv_sqrt_d[v]

    dt_gen = time.perf_counter() - t0
    stats = {
        "n": n,
        "nnz": int(A.nnz),
        "n_dry": int(np.count_nonzero(is_dry)),
        "n_wet_faces": int(len(w)),
        "w_min": w_min,
        "w_max": w_max,
        "conductance_contrast": contrast,
        "diag_min": d_min,
        "diag_max": d_max,
        "lam_max": lam_max,
        "lam_min_upper": lam_min_upper,
        "kappa_est_lower": kappa_lower_bound,
        "eq_offdiag_min": float(w_eq.min()),
        "eq_offdiag_max": float(w_eq.max()),
        "gen_sec": dt_gen,
    }
    return A, rhs, x_true, diag_next, stats


def write_binary_csr(path: Path, A: sp.csr_matrix, rhs: np.ndarray, x_true: np.ndarray, diag_next: np.ndarray):
    n = A.shape[0]
    nnz = A.nnz
    with open(path, "wb") as f:
        f.write(b"KT0B")
        f.write(struct.pack("<ii", n, nnz))
        np.asarray(A.indptr, dtype="<i4").tofile(f)
        np.asarray(A.indices, dtype="<i4").tofile(f)
        np.asarray(A.data, dtype="<f8").tofile(f)
        np.asarray(rhs, dtype="<f8").tofile(f)
        np.asarray(x_true, dtype="<f8").tofile(f)
        np.asarray(diag_next, dtype="<f8").tofile(f)


def main():
    ap = argparse.ArgumentParser(description="Generate synthetic 500k eBFE DW SPD matrix for KT-0B AmgX benchmark")
    ap.add_argument("--nx", type=int, default=800)
    ap.add_argument("--ny", type=int, default=625)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("dw_500k.bin"))
    ap.add_argument("--mtx", action="store_true", help="Also write MatrixMarket .mtx (symmetric) + .rhs.txt")
    ap.add_argument("--no-write", action="store_true", help="Verify matrix diagnostics in memory without writing files")
    args = ap.parse_args()

    A, rhs, x_true, diag_next, st = generate_ebfe_dw_matrix(args.nx, args.ny, args.seed)
    sym_err = float(np.abs(A - A.T).max())
    print("=== KT-0B eBFE DW SPD Matrix Diagnostics ===")
    print(f"  Grid:                 {args.nx} x {args.ny} = {st['n']:,} cells")
    print(f"  CSR nnz:              {st['nnz']:,} (avg {st['nnz']/st['n']:.2f} nnz/row)")
    print(f"  Dry cells (1x1 diag): {st['n_dry']:,} ({100.0*st['n_dry']/st['n']:.1f}%)")
    print(f"  Active wet faces:     {st['n_wet_faces']:,}")
    print(f"  Symmetry max|A-A^T|:  {sym_err:.3e}")
    print(f"  Face conductance w_k: [{st['w_min']:.3e}, {st['w_max']:.3e}] -> contrast = {st['conductance_contrast']:.2e}x")
    print(f"  Diagonal A_ii:        [{st['diag_min']:.3e}, {st['diag_max']:.3e}]")
    print(f"  Equilibrated |a_ij|:  [{st['eq_offdiag_min']:.3e}, {st['eq_offdiag_max']:.6f}]")
    print(f"  Est. lambda_max:      {st['lam_max']:.3e}")
    print(f"  Upper bound lam_min:  {st['lam_min_upper']:.3e}")
    print(f"  Condition kappa(A) >= {st['kappa_est_lower']:.2e}")
    print(f"  Generation time:      {st['gen_sec']:.2f} s")

    if not args.no_write:
        t1 = time.perf_counter()
        write_binary_csr(args.out, A, rhs, x_true, diag_next)
        sz_mb = args.out.stat().st_size / (1024.0 * 1024.0)
        print(f"  Wrote binary CSR:     {args.out} ({sz_mb:.1f} MiB in {time.perf_counter()-t1:.2f} s)")
        if args.mtx:
            mtx_path = args.out.with_suffix(".mtx")
            scipy.io.mmwrite(str(mtx_path), sp.tril(A), symmetry="symmetric")
            np.savetxt(str(args.out.with_suffix(".rhs.txt")), rhs)
            print(f"  Wrote MatrixMarket:   {mtx_path}")


if __name__ == "__main__":
    main()
