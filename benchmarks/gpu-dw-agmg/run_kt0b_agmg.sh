#!/usr/bin/env bash
set -euo pipefail

if command -v module >/dev/null 2>&1; then
    module load cuda 2>/dev/null || true
fi
for d in "${CUDA_HOME:-}/bin" /usr/local/cuda/bin; do
    if [ -n "$d" ] && [ -x "$d/nvcc" ] && ! command -v nvcc >/dev/null 2>&1; then
        export PATH="$d:$PATH"
    fi
done
if ! command -v nvcc >/dev/null 2>&1; then
    echo "ERROR: nvcc not found." >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

SM_ARCH="sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '. \r\n')"
echo "=== GPU & Toolchain ==="
nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.free,driver_version --format=csv
nvcc --version | tail -n 2
echo "Detected CUDA arch: ${SM_ARCH}"

# glibc >= 2.41 C23 cospi/sinpi noexcept compatibility shim for CUDA 12.x
NVCC_EXTRA=()
GLIBC_VER="$(ldd --version 2>/dev/null | head -n1 | grep -oE '[0-9]+\.[0-9]+$' || true)"
if [ -n "${GLIBC_VER}" ]; then
    GLIBC_MAJ="${GLIBC_VER%%.*}"
    GLIBC_MIN="${GLIBC_VER#*.}"
    if [ "${GLIBC_MAJ}" -gt 2 ] || { [ "${GLIBC_MAJ}" -eq 2 ] && [ "${GLIBC_MIN}" -ge 41 ]; }; then
        FIX_HDR="$(mktemp /tmp/cuda_glibc241_fix_XXXXXX.h)"
        trap 'rm -f "${FIX_HDR}"' EXIT
        printf '#ifdef __CUDACC__\n#include <math.h>\n#endif\n' > "${FIX_HDR}"
        NVCC_EXTRA=(-diag-suppress 541 -Xcompiler -include -Xcompiler "${FIX_HDR}")
        echo "Applied glibc ${GLIBC_VER} CUDA 12.x header compatibility shim"
    fi
fi

echo "=== Compiling kt0b_cuda_agmg.cu ==="
nvcc -O3 -std=c++17 -arch="${SM_ARCH}" "${NVCC_EXTRA[@]}" kt0b_cuda_agmg.cu -o kt0b_cuda_agmg

MAT="${1:-./dw_500k.bin}"
if [ ! -f "${MAT}" ]; then
    echo "Matrix not found at ${MAT}; generating deterministically via gen_dw_matrix.py..."
    python3 gen_dw_matrix.py --nx 800 --ny 625 --seed 42 --out "$MAT"
fi

echo ""
echo "=== 1. Smoother Comparison on dw_500k.bin (K-top2 0x6, MP-SafeF32-All, FCG(1), tol=1e-6) ==="
./kt0b_cuda_agmg --matrix "${MAT}" --kmask 0x6 --smoother l1jacobi --prec mp_safe_all --krylov fcg1 --tol 1e-6 --graph 1 --bench-spmv --runs 5
./kt0b_cuda_agmg --matrix "${MAT}" --kmask 0x6 --smoother jacobi   --prec mp_safe_all --krylov fcg1 --tol 1e-6 --graph 1 --runs 5
./kt0b_cuda_agmg --matrix "${MAT}" --kmask 0x6 --smoother cheb2    --prec mp_safe_all --krylov fcg1 --tol 1e-6 --graph 1 --runs 5
./kt0b_cuda_agmg --matrix "${MAT}" --kmask 0x6 --smoother cheb4k2  --prec mp_safe_all --krylov fcg1 --tol 1e-6 --graph 1 --runs 5
./kt0b_cuda_agmg --matrix "${MAT}" --kmask 0x6 --smoother cheb4k3  --prec mp_safe_all --krylov fcg1 --tol 1e-6 --graph 1 --runs 5

echo ""
echo "=== 2. Cycle, CUDA Graph & Krylov Ablation on dw_500k.bin (cheb2, MP-SafeF32-All, tol=1e-6) ==="
./kt0b_cuda_agmg --matrix "${MAT}" --cycle v     --smoother cheb2 --prec mp_safe_all --krylov pcg  --tol 1e-6 --graph 1 --runs 5
./kt0b_cuda_agmg --matrix "${MAT}" --cycle ktop1 --smoother cheb2 --prec mp_safe_all --krylov fcg1 --tol 1e-6 --graph 1 --runs 5
./kt0b_cuda_agmg --matrix "${MAT}" --cycle ktop2 --smoother cheb2 --prec mp_safe_all --krylov fcg1 --tol 1e-6 --graph 0 --runs 5
./kt0b_cuda_agmg --matrix "${MAT}" --cycle ktop2 --smoother cheb2 --prec mp_safe_all --krylov fcg4 --tol 1e-6 --graph 1 --runs 5
./kt0b_cuda_agmg --matrix "${MAT}" --cycle k2    --smoother cheb2 --prec mp_safe_all --krylov fcg1 --tol 1e-6 --graph 1 --runs 5
./kt0b_cuda_agmg --matrix "${MAT}" --cycle k     --smoother cheb2 --prec mp_safe_all --krylov fcg1 --tol 1e-6 --graph 1 --runs 5

echo ""
echo "=== 3. Precision Ablation on dw_500k.bin (K-top2 0x6, cheb4k3 & cheb2, tol=1e-6 & 1e-10) ==="
./kt0b_cuda_agmg --matrix "${MAT}" --kmask 0x6 --smoother cheb2   --prec fp64        --krylov fcg1 --tol 1e-6  --graph 1 --test-refresh --runs 5
./kt0b_cuda_agmg --matrix "${MAT}" --kmask 0x6 --smoother cheb2   --prec mp_safe     --krylov fcg1 --tol 1e-6  --graph 1 --runs 5
./kt0b_cuda_agmg --matrix "${MAT}" --kmask 0x6 --smoother cheb2   --prec mp_safe_all --krylov fcg1 --tol 1e-6  --graph 1 --test-refresh --runs 5
./kt0b_cuda_agmg --matrix "${MAT}" --kmask 0x6 --smoother cheb2   --prec mp_raw      --krylov fcg1 --tol 1e-6  --graph 1 --runs 5
./kt0b_cuda_agmg --matrix "${MAT}" --kmask 0x6 --smoother cheb2   --prec mp_raw_all  --krylov fcg1 --tol 1e-6  --graph 1 --runs 5
./kt0b_cuda_agmg --matrix "${MAT}" --kmask 0x6 --smoother cheb4k3 --prec fp64        --krylov fcg1 --tol 1e-6  --graph 1 --test-refresh --runs 5
./kt0b_cuda_agmg --matrix "${MAT}" --kmask 0x6 --smoother cheb4k3 --prec mp_safe_all --krylov fcg1 --tol 1e-6  --graph 1 --test-refresh --runs 5

echo ""
echo "=== 4. Tolerance Sweep (1e-6, 1e-8, 1e-10) on dw_500k.bin (K-top2 0x6, cheb4k3) ==="
./kt0b_cuda_agmg --matrix "${MAT}" --kmask 0x6 --smoother cheb4k3 --prec fp64        --krylov fcg1 --tol 1e-8  --graph 1 --runs 5
./kt0b_cuda_agmg --matrix "${MAT}" --kmask 0x6 --smoother cheb4k3 --prec fp64        --krylov fcg1 --tol 1e-10 --graph 1 --runs 5
./kt0b_cuda_agmg --matrix "${MAT}" --kmask 0x6 --smoother cheb4k3 --prec mp_safe_all --krylov fcg1 --tol 1e-8  --graph 1 --runs 5
./kt0b_cuda_agmg --matrix "${MAT}" --kmask 0x6 --smoother cheb4k3 --prec mp_safe_all --krylov fcg1 --tol 1e-10 --graph 1 --runs 5
./kt0b_cuda_agmg --matrix "${MAT}" --kmask 0x6 --smoother cheb4k3 --prec mp_raw_all  --krylov fcg1 --tol 1e-10 --graph 1 --runs 5

echo ""
echo "=== 5. Standard 2D DW Scaling (100k, 500k, 1M) — Cold + GPU Diag-Refresh + Warm-Start ==="
for DIMS in "320 313" "800 625" "1000 1000"; do
    echo "--- Grid ${DIMS} (V-cycle + PCG + cheb2 + MP-SafeF32-All) ---"
    ./kt0b_cuda_agmg --gen-std ${DIMS} --cycle v     --smoother cheb2 --prec mp_safe_all --krylov pcg  --tol 1e-6 --graph 1 --test-refresh --runs 5
    echo "--- Grid ${DIMS} (K-top2 + FCG1 + cheb2 + MP-SafeF32-All) ---"
    ./kt0b_cuda_agmg --gen-std ${DIMS} --cycle ktop2 --smoother cheb2 --prec mp_safe_all --krylov fcg1 --tol 1e-6 --graph 1 --test-refresh --runs 5
    echo "--- Grid ${DIMS} (K-top2 + FCG1 + cheb2 + Pure FP64) ---"
    ./kt0b_cuda_agmg --gen-std ${DIMS} --cycle ktop2 --smoother cheb2 --prec fp64        --krylov fcg1 --tol 1e-6 --graph 1 --test-refresh --runs 5
done
