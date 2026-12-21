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
    echo "ERROR: nvcc not found. Install CUDA 12.x toolkit or set CUDA_HOME." >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

if [ -n "${CUDA_ARCH:-}" ]; then
    SM_ARCH="${CUDA_ARCH}"
else
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        echo "ERROR: nvidia-smi not found and CUDA_ARCH is not set (e.g. CUDA_ARCH=sm_75)." >&2
        exit 1
    fi
    SM_ARCH="sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '. \r\n')"
fi

# CUDA_ARCH=release builds the ready-built file: the card list in release_archs.txt (machine code
# per card, PTX for the newest). CUDA_ARCH=dual builds one fatbin for the two lab cards
# (Pascal sm_61 + Turing sm_75 machine code, compute_75 PTX). Any other value is one
# architecture (sm_75): its machine code and PTX.
GENCODE=()
if [ "${SM_ARCH}" = "release" ]; then
    while IFS= read -r line || [ -n "${line}" ]; do
        line="${line%$'\r'}"
        case "${line}" in ''|'#'*) continue ;; esac
        for tok in ${line}; do
            case "${tok}" in
                sm_[0-9]*)      GENCODE+=("-gencode=arch=compute_${tok#sm_},code=${tok}") ;;
                compute_[0-9]*) GENCODE+=("-gencode=arch=${tok},code=${tok}") ;;
                *) echo "ERROR: release_archs.txt: unknown entry '${tok}'" >&2; exit 1 ;;
            esac
        done
    done < release_archs.txt
    if [ "${#GENCODE[@]}" -eq 0 ]; then
        echo "ERROR: release_archs.txt lists no architecture" >&2
        exit 1
    fi
elif [ "${SM_ARCH}" = "dual" ]; then
    GENCODE=("-gencode=arch=compute_61,code=sm_61" "-gencode=arch=compute_75,code=sm_75" "-gencode=arch=compute_75,code=compute_75")
else
    GENCODE=("-arch=${SM_ARCH}")
fi

echo "=== Building libfast_unsteady_gpu_agmg.so ==="
echo "nvcc: $(nvcc --version | tail -n 1)"
echo "arch: ${SM_ARCH} (${GENCODE[*]})"

# Debian 13 glibc >= 2.41 C23 cospi/sinpi noexcept compatibility shim for CUDA 12.x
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

# The SWE engine reproduces the CPU's binary64 arithmetic operation by operation, so its file is
# compiled on its own without multiply-add contraction (-fmad=false); the other files keep theirs.
SWE_OBJ="$(mktemp /tmp/swe_vram_engine_XXXXXX.o)"
trap 'rm -f "${SWE_OBJ}" "${FIX_HDR:-}"' EXIT
nvcc -O3 -std=c++17 "${GENCODE[@]}" "${NVCC_EXTRA[@]}" -fmad=false \
    -Xcompiler -fPIC -Xcompiler -ffp-contract=off -c swe_vram_engine.cu -o "${SWE_OBJ}"
nvcc -O3 -std=c++17 "${GENCODE[@]}" "${NVCC_EXTRA[@]}" \
    -Xcompiler -fPIC -shared \
    agmg_plugin.cu dw_vram_engine.cu ensemble_agmg.cu "${SWE_OBJ}" -o libfast_unsteady_gpu_agmg.so

echo "Built: ${SCRIPT_DIR}/libfast_unsteady_gpu_agmg.so"

if command -v g++ >/dev/null 2>&1 && [ -f test_c_abi.cpp ]; then
    g++ -O3 -std=c++17 test_c_abi.cpp \
        -L"${SCRIPT_DIR}" -lfast_unsteady_gpu_agmg \
        -Wl,-rpath,'$ORIGIN' \
        -o test_c_abi
    echo "Built: ${SCRIPT_DIR}/test_c_abi"
fi

if [ -f test_cert_rtz.cu ]; then
    # Includes agmg_plugin.cu to drive its RTZ and certificate kernels directly.
    nvcc -O3 -std=c++17 "${GENCODE[@]}" "${NVCC_EXTRA[@]}" test_cert_rtz.cu -o test_cert_rtz
    echo "Built: ${SCRIPT_DIR}/test_cert_rtz"
fi

if command -v g++ >/dev/null 2>&1 && [ -f test_dw_vram.cpp ]; then
    g++ -O3 -std=c++17 test_dw_vram.cpp \
        -L"${SCRIPT_DIR}" -lfast_unsteady_gpu_agmg \
        -Wl,-rpath,'$ORIGIN' \
        -o test_dw_vram
    echo "Built: ${SCRIPT_DIR}/test_dw_vram"
fi

if command -v g++ >/dev/null 2>&1 && [ -f test_session_scheduler.cpp ]; then
    g++ -O2 -std=c++17 -pthread test_session_scheduler.cpp -o test_session_scheduler
    echo "Built: ${SCRIPT_DIR}/test_session_scheduler"
fi

if command -v g++ >/dev/null 2>&1 && [ -f test_swe_vram.cpp ]; then
    g++ -O3 -std=c++17 test_swe_vram.cpp \
        -L"${SCRIPT_DIR}" -lfast_unsteady_gpu_agmg \
        -Wl,-rpath,'$ORIGIN' \
        -o test_swe_vram
    echo "Built: ${SCRIPT_DIR}/test_swe_vram"
fi
