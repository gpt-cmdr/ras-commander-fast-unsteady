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

# CUDA_ARCH selects the cards the file carries code for:
#   release  the ready-built file: the card list in release_archs.txt (machine code per card, PTX
#            for the newest)
#   dual     the two lab cards: Pascal sm_61 + Turing sm_75 machine code, compute_75 PTX
#   cloud    the lab cards and the common cloud cards: sm_61, sm_75, Ampere sm_80 (A100) and sm_86
#            (A10, RTX 30xx), Ada sm_89 (L4, L40S, RTX 40xx) and Hopper sm_90 (H100) machine code,
#            compute_89 PTX for newer cards
#   a list   entries in release_archs.txt syntax, separated by spaces or commas
#            ("sm_75,sm_86,compute_86")
#   sm_NN    one architecture: its machine code and PTX
# Every entry is checked against the architectures this nvcc can build, so an unsupported one stops
# the build with its name instead of an nvcc error.
GENCODE=()
add_entries() {  # entries... -> GENCODE
    local tok
    for tok in "$@"; do
        case "${tok}" in
            sm_[0-9]*)      GENCODE+=("-gencode=arch=compute_${tok#sm_},code=${tok}") ;;
            compute_[0-9]*) GENCODE+=("-gencode=arch=${tok},code=${tok}") ;;
            *) echo "ERROR: unknown architecture entry '${tok}' (want sm_NN or compute_NN)" >&2; exit 1 ;;
        esac
    done
}
case "${SM_ARCH}" in
    release)
        while IFS= read -r line || [ -n "${line}" ]; do
            line="${line%$'\r'}"
            case "${line}" in ''|'#'*) continue ;; esac
            # shellcheck disable=SC2086
            add_entries ${line}
        done < release_archs.txt ;;
    dual)  add_entries sm_61 sm_75 compute_75 ;;
    cloud) add_entries sm_61 sm_75 sm_80 sm_86 sm_89 sm_90 compute_89 ;;
    *[\ ,]*)
        # shellcheck disable=SC2086
        add_entries ${SM_ARCH//,/ } ;;
    *)     GENCODE=("-arch=${SM_ARCH}") ;;
esac
if [ "${#GENCODE[@]}" -eq 0 ]; then
    echo "ERROR: CUDA_ARCH=${SM_ARCH} names no architecture" >&2
    exit 1
fi
# The architectures this nvcc builds (CUDA 11.0 and later list them; older ones skip the check).
if KNOWN_CODE="$(nvcc --list-gpu-code 2>/dev/null)" && KNOWN_ARCH="$(nvcc --list-gpu-arch 2>/dev/null)"; then
    KNOWN=" $(echo ${KNOWN_CODE} ${KNOWN_ARCH}) "
    for g in "${GENCODE[@]}"; do
        case "${g}" in
            -gencode=*)
                code="${g##*code=}"
                virt="${g#-gencode=arch=}"; virt="${virt%%,*}"
                for want in "${code}" "${virt}"; do
                    case "${KNOWN}" in
                        *" ${want} "*) ;;
                        *)
                            echo "ERROR: this nvcc ($(nvcc --version | tail -n 1)) cannot build ${want}." >&2
                            echo "It builds: $(echo ${KNOWN_CODE})" >&2
                            exit 1 ;;
                    esac
                done ;;
        esac
    done
fi

if [ "${1:-}" = "--ras2025-only" ]; then
    echo "=== Building libfast_unsteady_gpu_ras2025.so ==="
else
    echo "=== Building CUDA plugins ==="
fi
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

# Mode 2b (`ras2025-explicit`), on the same terms again: a translation unit and a library of its
# own (fu_gpu_r25_*), compiled on its own without multiply-add contraction (-fmad=false) — the
# strict 0-FMA rule of the CPU engine it must match bit for bit. It exports exactly the functions
# ras2025_lts.h declares.
if [ -f ras2025_lts.cu ]; then
    nvcc -O3 -std=c++17 "${GENCODE[@]}" "${NVCC_EXTRA[@]}" -fmad=false \
        -Xcompiler -fPIC -Xcompiler -ffp-contract=off -Xcompiler -fvisibility=hidden -shared \
        ras2025_lts.cu -o libfast_unsteady_gpu_ras2025.so
    echo "Built: ${SCRIPT_DIR}/libfast_unsteady_gpu_ras2025.so"
    if command -v nm >/dev/null 2>&1; then
        declared="$(grep -oE '\bfu_gpu_r25_[a-z0-9_]+\(' ras2025_lts.h | tr -d '(' | sort -u)"
        exported="$(nm -D --defined-only libfast_unsteady_gpu_ras2025.so | grep -oE '\bfu_gpu_r25_[a-z0-9_]+$' | sort -u)"
        if [ "${declared}" != "${exported}" ]; then
            echo "ERROR: the ras2025 exports differ from ras2025_lts.h (< declared, > exported):" >&2
            diff <(echo "${declared}") <(echo "${exported}") >&2 || true
            exit 1
        fi
        echo "ras2025 exports: $(echo "${exported}" | wc -l) functions, as declared in ras2025_lts.h"
    fi
    # Counted in the PTX, not the SASS: a double division lowers to a SASS sequence with its own
    # fused steps whether or not the source contracted anything, while an `fma.rn.f64` in the PTX
    # is a contraction the compiler chose.
    if command -v cuobjdump >/dev/null 2>&1; then
        fma="$(cuobjdump -ptx libfast_unsteady_gpu_ras2025.so | grep -c 'fma\.rn\.f64' || true)"
        if [ "${fma}" != "0" ]; then
            echo "ERROR: libfast_unsteady_gpu_ras2025.so holds ${fma} contracted fma.rn.f64; -fmad=false is required" >&2
            exit 1
        fi
        echo "ras2025 PTX: 0 contracted fma.rn.f64"
    fi
fi

# Standalone Mode 2b builds need no other solver or test binaries.
if [ "${1:-}" = "--ras2025-only" ]; then
    test -f ras2025_lts.cu || exit 1
    exit 0
fi

# ALL CUDA kernels — DW (agmg_plugin, dw_vram_engine, ensemble_agmg), SWE (swe_vram_engine),
# I/O (gpu_io_stream), and Mode 2 — enforce `-fmad=false` and host `-ffp-contract=off` so every
# binary64/binary32 multiply-add is an individually rounded multiply followed by an add (0 FMA).
SWE_OBJ="$(mktemp /tmp/swe_vram_engine_XXXXXX.o)"
IO_OBJ="$(mktemp /tmp/gpu_io_stream_XXXXXX.o)"
DRIFT_OBJ="$(mktemp /tmp/selective_refresh_XXXXXX.o)"
trap 'rm -f "${DRIFT_OBJ}" "${SWE_OBJ}" "${IO_OBJ}" "${FIX_HDR:-}"' EXIT
nvcc -O3 -std=c++17 "${GENCODE[@]}" "${NVCC_EXTRA[@]}" -fmad=false \
    -Xcompiler -fPIC -Xcompiler -ffp-contract=off -c selective_refresh.cu -o "${DRIFT_OBJ}"
nvcc -O3 -std=c++17 "${GENCODE[@]}" "${NVCC_EXTRA[@]}" -fmad=false \
    -Xcompiler -fPIC -Xcompiler -ffp-contract=off -c swe_vram_engine.cu -o "${SWE_OBJ}"
nvcc -O3 -std=c++17 "${GENCODE[@]}" "${NVCC_EXTRA[@]}" -fmad=false \
    -Xcompiler -fPIC -Xcompiler -ffp-contract=off -c gpu_io_stream.cu -o "${IO_OBJ}"
nvcc -O3 -std=c++17 "${GENCODE[@]}" "${NVCC_EXTRA[@]}" -fmad=false \
    -Xcompiler -fPIC -Xcompiler -ffp-contract=off -shared \
    agmg_plugin.cu dw_vram_engine.cu ensemble_agmg.cu "${DRIFT_OBJ}" "${SWE_OBJ}" "${IO_OBJ}" -o libfast_unsteady_gpu_agmg.so

echo "Built: ${SCRIPT_DIR}/libfast_unsteady_gpu_agmg.so"

# Verify 0 user-kernel FMA instructions in the compiled plugin when cuobjdump is available.
if command -v cuobjdump >/dev/null 2>&1; then
    CHECK_FMA="${SCRIPT_DIR}/../../../scripts/check-cuda-no-fma.py"
    if command -v python3 >/dev/null 2>&1 && [ -f "${CHECK_FMA}" ]; then
        python3 -I "${CHECK_FMA}" "${SCRIPT_DIR}/libfast_unsteady_gpu_agmg.so"
    else
        fma_lines="$(cuobjdump --dump-ptx "${SCRIPT_DIR}/libfast_unsteady_gpu_agmg.so" | awk '
            /^[[:space:]]*(\.visible[[:space:]]+)?\.(entry|func)[[:space:]]/ { fn = $0 }
            /\b(fma|mad)\.(rn|rz|rm|rp)\.(f32|f64|f16|f16x2)\b/ && fn !~ /__internal_|__nv_/ { n++ }
            END { print n + 0 }
        ')"
        echo "CUDA 0-FMA check libfast_unsteady_gpu_agmg.so: user_ptx_fma=${fma_lines}"
        if [ "${fma_lines}" != "0" ]; then
            echo "ERROR: found ${fma_lines} user-kernel PTX FMA instructions in libfast_unsteady_gpu_agmg.so" >&2
            exit 1
        fi
    fi
fi

# The file exports exactly the functions agmg_plugin.h declares.
if command -v nm >/dev/null 2>&1; then
    declared="$(grep -oE '\bfu_gpu_[a-z0-9_]+\(' agmg_plugin.h | tr -d '(' | sort -u)"
    exported="$(nm -D --defined-only libfast_unsteady_gpu_agmg.so | grep -oE '\bfu_gpu_[a-z0-9_]+$' | sort -u)"
    if [ "${declared}" != "${exported}" ]; then
        echo "ERROR: the exports differ from agmg_plugin.h (< declared, > exported):" >&2
        diff <(echo "${declared}") <(echo "${exported}") >&2 || true
        exit 1
    fi
    echo "Exports: $(echo "${exported}" | wc -l) functions, as declared in agmg_plugin.h"
fi

if command -v g++ >/dev/null 2>&1 && [ -f test_c_abi.cpp ]; then
    g++ -O3 -std=c++17 -ffp-contract=off test_c_abi.cpp \
        -L"${SCRIPT_DIR}" -lfast_unsteady_gpu_agmg \
        -Wl,-rpath,'$ORIGIN' \
        -o test_c_abi
    echo "Built: ${SCRIPT_DIR}/test_c_abi"
fi

if [ -f test_cert_rtz.cu ]; then
    # Includes agmg_plugin.cu to drive its RTZ and certificate kernels directly.
    nvcc -O3 -std=c++17 "${GENCODE[@]}" "${NVCC_EXTRA[@]}" -fmad=false -Xcompiler -ffp-contract=off test_cert_rtz.cu "${DRIFT_OBJ}" -o test_cert_rtz
    echo "Built: ${SCRIPT_DIR}/test_cert_rtz"
fi

if [ -f test_device_setup.cu ]; then
    # Includes agmg_plugin.cu to compare its host and device hierarchy builders.
    nvcc -O3 -std=c++17 "${GENCODE[@]}" "${NVCC_EXTRA[@]}" -fmad=false -Xcompiler -ffp-contract=off test_device_setup.cu "${DRIFT_OBJ}" -o test_device_setup
    echo "Built: ${SCRIPT_DIR}/test_device_setup"
fi

if command -v g++ >/dev/null 2>&1 && [ -f test_dw_vram.cpp ]; then
    g++ -O3 -std=c++17 -ffp-contract=off test_dw_vram.cpp \
        -L"${SCRIPT_DIR}" -lfast_unsteady_gpu_agmg \
        -Wl,-rpath,'$ORIGIN' \
        -o test_dw_vram
    echo "Built: ${SCRIPT_DIR}/test_dw_vram"
fi

if [ -f test_gpu_io_stream.cu ]; then
    # Compiles gpu_io_stream.cu in, as an engine library of its own would.
    nvcc -O3 -std=c++17 "${GENCODE[@]}" "${NVCC_EXTRA[@]}" -fmad=false -Xcompiler -ffp-contract=off test_gpu_io_stream.cu -o test_gpu_io_stream
    echo "Built: ${SCRIPT_DIR}/test_gpu_io_stream"
fi

if command -v g++ >/dev/null 2>&1 && [ -f test_session_scheduler.cpp ]; then
    g++ -O2 -std=c++17 -ffp-contract=off -pthread test_session_scheduler.cpp -o test_session_scheduler
    echo "Built: ${SCRIPT_DIR}/test_session_scheduler"
fi

if command -v g++ >/dev/null 2>&1 && [ -f test_pg_host_cholesky.cpp ]; then
    g++ -O3 -std=c++17 -ffp-contract=off test_pg_host_cholesky.cpp -o test_pg_host_cholesky
    echo "Built: ${SCRIPT_DIR}/test_pg_host_cholesky"
fi

# Host-only unit tests.
if command -v g++ >/dev/null 2>&1; then
    for t in test_rebuild_backoff test_krylov_check test_env_settings test_device_scope test_ir_host; do
        g++ -O2 -std=c++17 -ffp-contract=off "${t}.cpp" -o "${t}"
        echo "Built: ${SCRIPT_DIR}/${t}"
    done
fi

# Mode 2 (opt-in, non-parity physics) is quarantined from the files above: its own translation unit,
# its own C ABI prefix (fu_gpu_m2_*) and its own library. It shares no header with them, and it is
# compiled on its own without multiply-add contraction (-fmad=false).
if [ -f swe_mode2_engine.cu ]; then
    nvcc -O3 -std=c++17 "${GENCODE[@]}" "${NVCC_EXTRA[@]}" -fmad=false \
        -Xcompiler -fPIC -Xcompiler -ffp-contract=off -Xcompiler -fvisibility=hidden -shared \
        swe_mode2_engine.cu -o libfast_unsteady_gpu_mode2.so
    echo "Built: ${SCRIPT_DIR}/libfast_unsteady_gpu_mode2.so"
    if command -v g++ >/dev/null 2>&1 && [ -f test_swe_mode2.cpp ]; then
        g++ -O2 -std=c++17 -ffp-contract=off test_swe_mode2.cpp \
            -L"${SCRIPT_DIR}" -lfast_unsteady_gpu_mode2 \
            -Wl,-rpath,'$ORIGIN' \
            -o test_swe_mode2
        echo "Built: ${SCRIPT_DIR}/test_swe_mode2"
    fi
fi

# The local-time-stepping engine of Mode 2, on the same terms: a library of its own (fu_gpu_m2_lts_*).
if [ -f swe_mode2_lts.cu ]; then
    nvcc -O3 -std=c++17 "${GENCODE[@]}" "${NVCC_EXTRA[@]}" -fmad=false \
        -Xcompiler -fPIC -Xcompiler -ffp-contract=off -Xcompiler -fvisibility=hidden -shared \
        swe_mode2_lts.cu -o libfast_unsteady_gpu_mode2_lts.so
    echo "Built: ${SCRIPT_DIR}/libfast_unsteady_gpu_mode2_lts.so"
fi
