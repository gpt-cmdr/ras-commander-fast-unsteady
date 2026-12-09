# GPU 2D Diffusive Wave Linear Solver Benchmarks (KT-0B / AGMG)

Self-contained reproducibility harness for the GPU linear solver experiments reported in **Paper 1** (`docs/paper/fast_unsteady_gpu_semi_implicit.tex`):

- **Table 7 (`tab:kt0b_gpu`)**: 500k-cell `dw_500k.bin` torture matrix (`N = 500,000`, `nnz = 2,295,676`, `10.1%` isolated dry cells, `6.31e10x` face conductance contrast, `kappa(A) >= 4.89e10`) comparing `cuSPARSE` baselines (Raw CG, Equilibrated Jacobi-PCG, Equilibrated IC(0)-PCG) against the zero-dependency CUDA AGMG-FCG/PCG solver across smoothers, cycles, precision modes (`FP64`, `MP-SafeF32-All`, `MP-RawF32-*`), and tolerances (`1e-6`, `1e-8`, `1e-10`).
- **Table 8 (`tab:gpu_std_scaling`)**: Standard 2D Diffusive Wave mesh-independent scaling across `100k` (`320 x 313`), `500k` (`800 x 625`), and `1M` (`1000 x 1000`) cells with cold solves, `O(N)` GPU coarse-diagonal refresh, and warm-started inner Newton solves.

> **No binary blobs checked in:** No `.bin` matrix files are committed to this repository. `dw_500k.bin` (~41 MiB) is generated deterministically on demand by `gen_dw_matrix.py` with `--nx 800 --ny 625 --seed 42`.

## Files

| File | Purpose |
| --- | --- |
| `gen_dw_matrix.py` | Deterministic generator for the 500k-cell synthetic eBFE 2D DW SPD Casulli M-matrix (`dw_500k.bin`, `KT0B` binary CSR format). |
| `kt0b_cusparse_pcg.cu` | `cuSPARSE` / `cuBLAS` baseline benchmark: FP64 & FP32 SpMV roofline, Equilibrated Jacobi-PCG, Raw CG, and Equilibrated IC(0)-PCG (Table 7 baselines). |
| `kt0b_cuda_agmg.cu` | Zero-external-dependency CUDA AGMG-FCG/PCG benchmark driver (only `cudart`): smoother, cycle, CUDA Graph, precision, tolerance, diagonal-refresh, and 100k/500k/1M scaling sweeps (Tables 7 & 8). |
| `run_kt0b_agmg.sh` | End-to-end compilation and sweep runner for `kt0b_cuda_agmg.cu`; auto-generates `./dw_500k.bin` if absent. |

## Prerequisites

- **Python 3** with `numpy` and `scipy` (for `gen_dw_matrix.py`)
- **NVIDIA GPU + CUDA Toolkit** (`nvcc`, `nvidia-smi`, `cudart`, and `cusparse`/`cublas` for the baseline driver)

## 1. Generate `dw_500k.bin`

```bash
cd benchmarks/gpu-dw-agmg
python3 gen_dw_matrix.py --nx 800 --ny 625 --seed 42 --out dw_500k.bin
```

Pass `--no-write` to inspect matrix diagnostics in memory without writing to disk, or `--mtx` to also export MatrixMarket `.mtx` and `.rhs.txt` files.

## 2. Compile the CUDA Drivers

Detect the local GPU compute capability and compile both drivers:

```bash
SM_ARCH="sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '. \r\n')"

# cuSPARSE / cuBLAS baseline driver (Table 7 baselines)
nvcc -O3 -std=c++17 -arch="${SM_ARCH}" kt0b_cusparse_pcg.cu -lcusparse -lcublas -o kt0b_cusparse_pcg

# Zero-dependency CUDA AGMG driver (Tables 7 & 8)
nvcc -O3 -std=c++17 -arch="${SM_ARCH}" kt0b_cuda_agmg.cu -o kt0b_cuda_agmg
```

On Linux distributions with `glibc >= 2.41` and CUDA 12.x, `run_kt0b_agmg.sh` automatically applies a small header compatibility shim (`<math.h>` pre-include) when invoking `nvcc`.

## 3. Run the Benchmarks

### cuSPARSE / cuBLAS Baselines (Table 7)

```bash
./kt0b_cusparse_pcg --matrix dw_500k.bin --tol 1e-6 --max-iters-jac 2000 --max-iters-ic0 500
```

### Full CUDA AGMG Sweep (Tables 7 & 8)

```bash
bash run_kt0b_agmg.sh
# Or point at an existing matrix path:
bash run_kt0b_agmg.sh /path/to/dw_500k.bin
```

If `./dw_500k.bin` does not exist, `run_kt0b_agmg.sh` generates it automatically via `python3 gen_dw_matrix.py --nx 800 --ny 625 --seed 42 --out "$MAT"`.

### Using `dw_500k.bin` with the C ABI Verification Harness

The C ABI test harness (`crates/fast-unsteady-gpu-dw-cuda/cuda/test_c_abi.cpp`) also exercises `dw_500k.bin` when provided via command-line argument or the `FAST_UNSTEADY_DW_500K_BIN` environment variable (and skips gracefully when absent):

```bash
FAST_UNSTEADY_DW_500K_BIN=benchmarks/gpu-dw-agmg/dw_500k.bin \
  LD_LIBRARY_PATH=crates/fast-unsteady-gpu-dw-cuda/cuda ./test_c_abi
```

## Reproducibility Notes

- Matrix structure (`N`, `nnz`, dry-cell fraction, conductance contrast, condition-number lower bound), AGMG hierarchy complexity (`C_op`, `C_grid`, level counts), iteration counts, and solution accuracy reproduce deterministically from `--nx 800 --ny 625 --seed 42`.
- Absolute wall-clock solve times and VRAM bandwidth numbers reported in Paper 1 Tables 7 & 8 were measured on a 6 GB NVIDIA GeForce GTX 1660 Ti (`288 GB/s` peak, CUDA 12.9) and will scale with the memory bandwidth and launch latency of your GPU.
