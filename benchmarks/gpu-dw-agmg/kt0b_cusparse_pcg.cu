// KT-0B cuSPARSE / cuBLAS Baseline Kill-Test for 500k-cell eBFE DW SPD Matrix
// Benchmarks SpMV roofline (FP64 & FP32), Equilibrated FP64 Jacobi-PCG,
// Raw FP64 CG, and Equilibrated FP64 IC(0)-PCG (cusparseDcsric02 + cusparseSpSV).
// Build: nvcc -O3 -std=c++17 -arch=sm_XX kt0b_cusparse_pcg.cu -lcusparse -lcublas -o kt0b_cusparse_pcg
#include <cuda_runtime.h>
#include <cusparse.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                                   \
    do {                                                                                   \
        cudaError_t err__ = (call);                                                        \
        if (err__ != cudaSuccess) {                                                        \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,             \
                         cudaGetErrorString(err__));                                       \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

#define CUSPARSE_CHECK(call)                                                               \
    do {                                                                                   \
        cusparseStatus_t st__ = (call);                                                    \
        if (st__ != CUSPARSE_STATUS_SUCCESS) {                                             \
            std::fprintf(stderr, "cuSPARSE error %s:%d: %d\n", __FILE__, __LINE__,         \
                         static_cast<int>(st__));                                          \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

#define CUBLAS_CHECK(call)                                                                 \
    do {                                                                                   \
        cublasStatus_t st__ = (call);                                                      \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                               \
            std::fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__,           \
                         static_cast<int>(st__));                                          \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

struct CsrSystem {
    int32_t n = 0;
    int32_t nnz = 0;
    std::vector<int32_t> row_ptr;
    std::vector<int32_t> col_idx;
    std::vector<double> val;
    std::vector<double> rhs;
    std::vector<double> x_true;
    std::vector<double> diag_next;
};

static CsrSystem load_binary_csr(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "Failed to open %s\n", path.c_str());
        std::exit(1);
    }
    char magic[4] = {};
    in.read(magic, 4);
    if (std::memcmp(magic, "KT0B", 4) != 0) {
        std::fprintf(stderr, "Invalid magic header in %s\n", path.c_str());
        std::exit(1);
    }
    CsrSystem sys;
    in.read(reinterpret_cast<char*>(&sys.n), sizeof(int32_t));
    in.read(reinterpret_cast<char*>(&sys.nnz), sizeof(int32_t));
    sys.row_ptr.resize(sys.n + 1);
    sys.col_idx.resize(sys.nnz);
    sys.val.resize(sys.nnz);
    sys.rhs.resize(sys.n);
    sys.x_true.resize(sys.n);
    sys.diag_next.resize(sys.n);
    in.read(reinterpret_cast<char*>(sys.row_ptr.data()), (sys.n + 1) * sizeof(int32_t));
    in.read(reinterpret_cast<char*>(sys.col_idx.data()), sys.nnz * sizeof(int32_t));
    in.read(reinterpret_cast<char*>(sys.val.data()), sys.nnz * sizeof(double));
    in.read(reinterpret_cast<char*>(sys.rhs.data()), sys.n * sizeof(double));
    in.read(reinterpret_cast<char*>(sys.x_true.data()), sys.n * sizeof(double));
    in.read(reinterpret_cast<char*>(sys.diag_next.data()), sys.n * sizeof(double));
    return sys;
}

static double spmv_rel_residual(const CsrSystem& sys, const std::vector<double>& x) {
    double r_norm2 = 0.0, b_norm2 = 0.0;
    for (int i = 0; i < sys.n; ++i) {
        double ax = 0.0;
        for (int k = sys.row_ptr[i]; k < sys.row_ptr[i + 1]; ++k) {
            ax += sys.val[k] * x[sys.col_idx[k]];
        }
        double r = sys.rhs[i] - ax;
        r_norm2 += r * r;
        b_norm2 += sys.rhs[i] * sys.rhs[i];
    }
    return std::sqrt(r_norm2) / std::max(std::sqrt(b_norm2), 1e-30);
}

__global__ void axpby_kernel(int n, double a, const double* __restrict__ x,
                             double b, double* __restrict__ y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + b * y[i];
}

int main(int argc, char** argv) {
    std::string mat_path = "dw_500k.bin";
    int max_iters_jac = 2000;
    int max_iters_ic0 = 500;
    double tol = 1e-6;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--matrix") && i + 1 < argc) mat_path = argv[++i];
        else if (!std::strcmp(argv[i], "--max-iters-jac") && i + 1 < argc) max_iters_jac = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--max-iters-ic0") && i + 1 < argc) max_iters_ic0 = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--tol") && i + 1 < argc) tol = std::strtod(argv[++i], nullptr);
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int mem_clock_khz = 0, mem_bus_bits = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, 0));
    CUDA_CHECK(cudaDeviceGetAttribute(&mem_bus_bits, cudaDevAttrGlobalMemoryBusWidth, 0));
    double peak_bw_gbs = 2.0 * mem_clock_khz * (mem_bus_bits / 8.0) / 1e6;
    std::printf("Device: %s (SM %d.%d, %.1f GiB VRAM, ~%.0f GB/s theoretical BW)\n",
                prop.name, prop.major, prop.minor, prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0), peak_bw_gbs);

    CsrSystem sys = load_binary_csr(mat_path);
    int n = sys.n, nnz = sys.nnz;
    std::printf("Loaded %s: N=%d, nnz=%d (%.2f nnz/row), tol=%.1e\n",
                mat_path.c_str(), n, nnz, static_cast<double>(nnz) / n, tol);

    // Build FP64 Jacobi equilibration A_hat = D^{-1/2} A D^{-1/2}
    std::vector<double> inv_sqrt_d(n, 1.0);
    for (int i = 0; i < n; ++i) {
        for (int k = sys.row_ptr[i]; k < sys.row_ptr[i + 1]; ++k) {
            if (sys.col_idx[k] == i) {
                inv_sqrt_d[i] = 1.0 / std::sqrt(std::max(sys.val[k], 1e-30));
                break;
            }
        }
    }
    std::vector<double> val_eq(nnz), rhs_eq(n);
    std::vector<float> val_eq_f32(nnz), rhs_eq_f32(n);
    for (int i = 0; i < n; ++i) {
        rhs_eq[i] = sys.rhs[i] * inv_sqrt_d[i];
        rhs_eq_f32[i] = static_cast<float>(rhs_eq[i]);
        for (int k = sys.row_ptr[i]; k < sys.row_ptr[i + 1]; ++k) {
            double v = sys.val[k] * inv_sqrt_d[i] * inv_sqrt_d[sys.col_idx[k]];
            val_eq[k] = v;
            val_eq_f32[k] = static_cast<float>(v);
        }
    }

    // Extract lower triangle of equilibrated A_hat for IC(0)
    std::vector<int32_t> l_row_ptr(n + 1, 0);
    std::vector<int32_t> l_col_idx;
    std::vector<double> l_val;
    l_col_idx.reserve((nnz + n) / 2);
    l_val.reserve((nnz + n) / 2);
    for (int i = 0; i < n; ++i) {
        for (int k = sys.row_ptr[i]; k < sys.row_ptr[i + 1]; ++k) {
            if (sys.col_idx[k] <= i) {
                l_col_idx.push_back(sys.col_idx[k]);
                l_val.push_back(val_eq[k]);
            }
        }
        l_row_ptr[i + 1] = static_cast<int32_t>(l_col_idx.size());
    }
    int l_nnz = static_cast<int>(l_col_idx.size());

    cusparseHandle_t sp_handle;
    cublasHandle_t blas_handle;
    CUSPARSE_CHECK(cusparseCreate(&sp_handle));
    CUBLAS_CHECK(cublasCreate(&blas_handle));

    size_t free_base = 0, total_vram = 0;
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemGetInfo(&free_base, &total_vram));

    int32_t *d_row_ptr, *d_col_idx;
    double *d_val, *d_b, *d_x, *d_r, *d_p, *d_Ap, *d_z;
    CUDA_CHECK(cudaMalloc(&d_row_ptr, (n + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_col_idx, nnz * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_val, nnz * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_b, n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_x, n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_r, n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_p, n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_Ap, n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_z, n * sizeof(double)));

    CUDA_CHECK(cudaMemcpy(d_row_ptr, sys.row_ptr.data(), (n + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_col_idx, sys.col_idx.data(), nnz * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_val, val_eq.data(), nnz * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, rhs_eq.data(), n * sizeof(double), cudaMemcpyHostToDevice));

    // Create SpMV descriptors (FP64)
    cusparseSpMatDescr_t matA;
    cusparseDnVecDescr_t vecP, vecAp;
    CUSPARSE_CHECK(cusparseCreateCsr(&matA, n, n, nnz, d_row_ptr, d_col_idx, d_val,
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
    CUSPARSE_CHECK(cusparseCreateDnVec(&vecP, n, d_p, CUDA_R_64F));
    CUSPARSE_CHECK(cusparseCreateDnVec(&vecAp, n, d_Ap, CUDA_R_64F));

    double one = 1.0, zero = 0.0;
    size_t spmv_buf_sz = 0;
    CUSPARSE_CHECK(cusparseSpMV_bufferSize(sp_handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                           &one, matA, vecP, &zero, vecAp,
                                           CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, &spmv_buf_sz));
    void* d_spmv_buf = nullptr;
    if (spmv_buf_sz > 0) CUDA_CHECK(cudaMalloc(&d_spmv_buf, spmv_buf_sz));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    // === TEST 0: SpMV Roofline (FP64 & FP32) ===
    CUDA_CHECK(cudaMemcpy(d_p, d_b, n * sizeof(double), cudaMemcpyDeviceToDevice));
    for (int w = 0; w < 10; ++w) {
        CUSPARSE_CHECK(cusparseSpMV(sp_handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                    &one, matA, vecP, &zero, vecAp,
                                    CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, d_spmv_buf));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int it = 0; it < 100; ++it) {
        CUSPARSE_CHECK(cusparseSpMV(sp_handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                    &one, matA, vecP, &zero, vecAp,
                                    CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, d_spmv_buf));
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float spmv64_ms_100 = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&spmv64_ms_100, ev0, ev1));
    double spmv64_ms = spmv64_ms_100 / 100.0;
    // Minimum CSR SpMV traffic: val(8B*nnz) + col(4B*nnz) + rowptr(4B*n) + x_read(8B*n) + y_write(8B*n)
    double spmv64_bytes = 12.0 * nnz + 20.0 * n;
    double spmv64_bw = (spmv64_bytes / (spmv64_ms * 1e-3)) / 1e9;

    // FP32 SpMV check
    float *d_val32, *d_p32, *d_Ap32;
    CUDA_CHECK(cudaMalloc(&d_val32, nnz * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_p32, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Ap32, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_val32, val_eq_f32.data(), nnz * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_p32, rhs_eq_f32.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    cusparseSpMatDescr_t matA32;
    cusparseDnVecDescr_t vecP32, vecAp32;
    CUSPARSE_CHECK(cusparseCreateCsr(&matA32, n, n, nnz, d_row_ptr, d_col_idx, d_val32,
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    CUSPARSE_CHECK(cusparseCreateDnVec(&vecP32, n, d_p32, CUDA_R_32F));
    CUSPARSE_CHECK(cusparseCreateDnVec(&vecAp32, n, d_Ap32, CUDA_R_32F));
    float one32 = 1.0f, zero32 = 0.0f;
    size_t spmv32_buf_sz = 0;
    CUSPARSE_CHECK(cusparseSpMV_bufferSize(sp_handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                           &one32, matA32, vecP32, &zero32, vecAp32,
                                           CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, &spmv32_buf_sz));
    void* d_spmv32_buf = nullptr;
    if (spmv32_buf_sz > 0) CUDA_CHECK(cudaMalloc(&d_spmv32_buf, spmv32_buf_sz));
    for (int w = 0; w < 10; ++w) {
        CUSPARSE_CHECK(cusparseSpMV(sp_handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                    &one32, matA32, vecP32, &zero32, vecAp32,
                                    CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, d_spmv32_buf));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int it = 0; it < 100; ++it) {
        CUSPARSE_CHECK(cusparseSpMV(sp_handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                    &one32, matA32, vecP32, &zero32, vecAp32,
                                    CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, d_spmv32_buf));
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float spmv32_ms_100 = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&spmv32_ms_100, ev0, ev1));
    double spmv32_ms = spmv32_ms_100 / 100.0;
    double spmv32_bytes = 8.0 * nnz + 12.0 * n;
    double spmv32_bw = (spmv32_bytes / (spmv32_ms * 1e-3)) / 1e9;

    std::printf("\n=== Test 0: cuSPARSE SpMV Roofline on 500k eBFE DW Matrix ===\n");
    std::printf("  FP64 SpMV: %.3f ms/call (%.1f GB/s = %.1f%% of peak)\n",
                spmv64_ms, spmv64_bw, 100.0 * spmv64_bw / peak_bw_gbs);
    std::printf("  FP32 SpMV: %.3f ms/call (%.1f GB/s = %.1f%% of peak)\n",
                spmv32_ms, spmv32_bw, 100.0 * spmv32_bw / peak_bw_gbs);

    CUSPARSE_CHECK(cusparseDestroySpMat(matA32));
    CUSPARSE_CHECK(cusparseDestroyDnVec(vecP32));
    CUSPARSE_CHECK(cusparseDestroyDnVec(vecAp32));
    CUDA_CHECK(cudaFree(d_val32));
    CUDA_CHECK(cudaFree(d_p32));
    CUDA_CHECK(cudaFree(d_Ap32));
    if (d_spmv32_buf) CUDA_CHECK(cudaFree(d_spmv32_buf));

    int threads = 256;
    int blocks = (n + threads - 1) / threads;

    // Helper lambda: run CG on current (d_val, d_b)
    auto run_jacobi_cg = [&](const char* label, bool equilibrate, int max_iters) {
        if (equilibrate) {
            CUDA_CHECK(cudaMemcpy(d_val, val_eq.data(), nnz * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_b, rhs_eq.data(), n * sizeof(double), cudaMemcpyHostToDevice));
        } else {
            CUDA_CHECK(cudaMemcpy(d_val, sys.val.data(), nnz * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_b, sys.rhs.data(), n * sizeof(double), cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMemset(d_x, 0, n * sizeof(double)));
        CUDA_CHECK(cudaMemcpy(d_r, d_b, n * sizeof(double), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_p, d_r, n * sizeof(double), cudaMemcpyDeviceToDevice));

        double rr = 0.0, b_norm = 0.0;
        CUBLAS_CHECK(cublasDnrm2(blas_handle, n, d_b, 1, &b_norm));
        CUBLAS_CHECK(cublasDdot(blas_handle, n, d_r, 1, d_r, 1, &rr));
        double target = tol * b_norm;
        double target2 = target * target;

        size_t free_now = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_now, &total_vram));
        double vram_mb = static_cast<double>(free_base - free_now) / (1024.0 * 1024.0);

        CUDA_CHECK(cudaEventRecord(ev0));
        int it = 0;
        bool converged = false;
        for (it = 1; it <= max_iters; ++it) {
            CUSPARSE_CHECK(cusparseSpMV(sp_handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                        &one, matA, vecP, &zero, vecAp,
                                        CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, d_spmv_buf));
            double pAp = 0.0;
            CUBLAS_CHECK(cublasDdot(blas_handle, n, d_p, 1, d_Ap, 1, &pAp));
            if (pAp <= 0.0 || !std::isfinite(pAp)) break;
            double alpha = rr / pAp;
            CUBLAS_CHECK(cublasDaxpy(blas_handle, n, &alpha, d_p, 1, d_x, 1));
            double neg_alpha = -alpha;
            CUBLAS_CHECK(cublasDaxpy(blas_handle, n, &neg_alpha, d_Ap, 1, d_r, 1));
            double rr_new = 0.0;
            CUBLAS_CHECK(cublasDdot(blas_handle, n, d_r, 1, d_r, 1, &rr_new));
            if (rr_new <= target2) {
                rr = rr_new;
                converged = true;
                break;
            }
            double beta = rr_new / rr;
            axpby_kernel<<<blocks, threads>>>(n, 1.0, d_r, beta, d_p);
            rr = rr_new;
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float solve_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&solve_ms, ev0, ev1));

        std::vector<double> x_sol(n);
        CUDA_CHECK(cudaMemcpy(x_sol.data(), d_x, n * sizeof(double), cudaMemcpyDeviceToHost));
        if (equilibrate) {
            for (int i = 0; i < n; ++i) x_sol[i] *= inv_sqrt_d[i];
        }
        double true_rel = spmv_rel_residual(sys, x_sol);
        double max_err = 0.0;
        for (int i = 0; i < n; ++i) max_err = std::max(max_err, std::fabs(x_sol[i] - sys.x_true[i]));

        std::printf("\n=== %s ===\n", label);
        std::printf("  Status:                  %s\n", converged ? "CONVERGED" : "MAX_ITERS/STAGNATED");
        std::printf("  Iterations:              %d (max %d)\n", std::min(it, max_iters), max_iters);
        std::printf("  Total solve time:        %.2f ms (%.3f ms/iter)\n", solve_ms, solve_ms / std::max(1, std::min(it, max_iters)));
        std::printf("  VRAM allocated:          %.1f MiB\n", vram_mb);
        std::printf("  Precond rel ||r||/||b||: %.3e\n", std::sqrt(std::max(rr, 0.0)) / std::max(b_norm, 1e-30));
        std::printf("  True FP64 ||r||/||b||:   %.3e\n", true_rel);
        std::printf("  Max |dx - dx_true| (ft): %.3e\n", max_err);
    };

    run_jacobi_cg("Test 1: cuSPARSE FP64 Jacobi-PCG (Equilibrated A_hat)", true, max_iters_jac);
    run_jacobi_cg("Test 2: cuSPARSE FP64 Unpreconditioned CG (Raw A, kappa >= 4.89e10)", false, max_iters_jac);

    // === TEST 3: cuSPARSE FP64 IC(0)-PCG on Equilibrated A_hat ===
    CUDA_CHECK(cudaMemcpy(d_val, val_eq.data(), nnz * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, rhs_eq.data(), n * sizeof(double), cudaMemcpyHostToDevice));

    int32_t *d_l_row_ptr, *d_l_col_idx;
    double *d_l_val, *d_tmp;
    CUDA_CHECK(cudaMalloc(&d_l_row_ptr, (n + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_l_col_idx, l_nnz * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_l_val, l_nnz * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_tmp, n * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_l_row_ptr, l_row_ptr.data(), (n + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_l_col_idx, l_col_idx.data(), l_nnz * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_l_val, l_val.data(), l_nnz * sizeof(double), cudaMemcpyHostToDevice));

    cusparseMatDescr_t descrL;
    CUSPARSE_CHECK(cusparseCreateMatDescr(&descrL));
    CUSPARSE_CHECK(cusparseSetMatType(descrL, CUSPARSE_MATRIX_TYPE_GENERAL));
    CUSPARSE_CHECK(cusparseSetMatIndexBase(descrL, CUSPARSE_INDEX_BASE_ZERO));
    CUSPARSE_CHECK(cusparseSetMatFillMode(descrL, CUSPARSE_FILL_MODE_LOWER));
    CUSPARSE_CHECK(cusparseSetMatDiagType(descrL, CUSPARSE_DIAG_TYPE_NON_UNIT));

    csric02Info_t infoIC0;
    CUSPARSE_CHECK(cusparseCreateCsric02Info(&infoIC0));
    int ic0_buf_sz = 0;
    CUSPARSE_CHECK(cusparseDcsric02_bufferSize(sp_handle, n, l_nnz, descrL, d_l_val,
                                               d_l_row_ptr, d_l_col_idx, infoIC0, &ic0_buf_sz));
    void* d_ic0_buf = nullptr;
    if (ic0_buf_sz > 0) CUDA_CHECK(cudaMalloc(&d_ic0_buf, ic0_buf_sz));

    CUDA_CHECK(cudaEventRecord(ev0));
    CUSPARSE_CHECK(cusparseDcsric02_analysis(sp_handle, n, l_nnz, descrL, d_l_val,
                                             d_l_row_ptr, d_l_col_idx, infoIC0,
                                             CUSPARSE_SOLVE_POLICY_USE_LEVEL, d_ic0_buf));
    int struct_zero = -1;
    cusparseStatus_t st_zero = cusparseXcsric02_zeroPivot(sp_handle, infoIC0, &struct_zero);
    CUSPARSE_CHECK(cusparseDcsric02(sp_handle, n, l_nnz, descrL, d_l_val,
                                    d_l_row_ptr, d_l_col_idx, infoIC0,
                                    CUSPARSE_SOLVE_POLICY_USE_LEVEL, d_ic0_buf));
    int num_zero = -1;
    cusparseStatus_t st_num = cusparseXcsric02_zeroPivot(sp_handle, infoIC0, &num_zero);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ic0_setup_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ic0_setup_ms, ev0, ev1));

    std::printf("\n=== Test 3: cuSPARSE FP64 IC(0)-PCG (Equilibrated A_hat) ===\n");
    std::printf("  IC(0) analysis+factor:   %.2f ms (struct_zero=%d, num_zero=%d)\n",
                ic0_setup_ms, (st_zero == CUSPARSE_STATUS_ZERO_PIVOT) ? struct_zero : -1,
                (st_num == CUSPARSE_STATUS_ZERO_PIVOT) ? num_zero : -1);

    if (st_zero != CUSPARSE_STATUS_ZERO_PIVOT && st_num != CUSPARSE_STATUS_ZERO_PIVOT) {
        // Set up SpSV for L * tmp = r and L^T * z = tmp
        cusparseSpMatDescr_t matL;
        CUSPARSE_CHECK(cusparseCreateCsr(&matL, n, n, l_nnz, d_l_row_ptr, d_l_col_idx, d_l_val,
                                         CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                         CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
        cusparseFillMode_t fm = CUSPARSE_FILL_MODE_LOWER;
        cusparseDiagType_t dt = CUSPARSE_DIAG_TYPE_NON_UNIT;
        CUSPARSE_CHECK(cusparseSpMatSetAttribute(matL, CUSPARSE_SPMAT_FILL_MODE, &fm, sizeof(fm)));
        CUSPARSE_CHECK(cusparseSpMatSetAttribute(matL, CUSPARSE_SPMAT_DIAG_TYPE, &dt, sizeof(dt)));

        cusparseDnVecDescr_t vecR, vecTmp, vecZ;
        CUSPARSE_CHECK(cusparseCreateDnVec(&vecR, n, d_r, CUDA_R_64F));
        CUSPARSE_CHECK(cusparseCreateDnVec(&vecTmp, n, d_tmp, CUDA_R_64F));
        CUSPARSE_CHECK(cusparseCreateDnVec(&vecZ, n, d_z, CUDA_R_64F));

        cusparseSpSVDescr_t spsvL, spsvLT;
        CUSPARSE_CHECK(cusparseSpSV_createDescr(&spsvL));
        CUSPARSE_CHECK(cusparseSpSV_createDescr(&spsvLT));
        size_t bufL_sz = 0, bufLT_sz = 0;
        CUSPARSE_CHECK(cusparseSpSV_bufferSize(sp_handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL,
                                               vecR, vecTmp, CUDA_R_64F, CUSPARSE_SPSV_ALG_DEFAULT, spsvL, &bufL_sz));
        CUSPARSE_CHECK(cusparseSpSV_bufferSize(sp_handle, CUSPARSE_OPERATION_TRANSPOSE, &one, matL,
                                               vecTmp, vecZ, CUDA_R_64F, CUSPARSE_SPSV_ALG_DEFAULT, spsvLT, &bufLT_sz));
        void *d_bufL = nullptr, *d_bufLT = nullptr;
        if (bufL_sz > 0) CUDA_CHECK(cudaMalloc(&d_bufL, bufL_sz));
        if (bufLT_sz > 0) CUDA_CHECK(cudaMalloc(&d_bufLT, bufLT_sz));

        CUDA_CHECK(cudaEventRecord(ev0));
        CUSPARSE_CHECK(cusparseSpSV_analysis(sp_handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL,
                                             vecR, vecTmp, CUDA_R_64F, CUSPARSE_SPSV_ALG_DEFAULT, spsvL, d_bufL));
        CUSPARSE_CHECK(cusparseSpSV_analysis(sp_handle, CUSPARSE_OPERATION_TRANSPOSE, &one, matL,
                                             vecTmp, vecZ, CUDA_R_64F, CUSPARSE_SPSV_ALG_DEFAULT, spsvLT, d_bufLT));
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float spsv_ana_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&spsv_ana_ms, ev0, ev1));

        size_t free_ic0 = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_ic0, &total_vram));
        double vram_ic0_mb = static_cast<double>(free_base - free_ic0) / (1024.0 * 1024.0);

        CUDA_CHECK(cudaMemset(d_x, 0, n * sizeof(double)));
        CUDA_CHECK(cudaMemcpy(d_r, d_b, n * sizeof(double), cudaMemcpyDeviceToDevice));
        double b_norm = 0.0;
        CUBLAS_CHECK(cublasDnrm2(blas_handle, n, d_b, 1, &b_norm));
        double target = tol * b_norm;
        double target2 = target * target;

        CUDA_CHECK(cudaEventRecord(ev0));
        CUSPARSE_CHECK(cusparseSpSV_solve(sp_handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL,
                                          vecR, vecTmp, CUDA_R_64F, CUSPARSE_SPSV_ALG_DEFAULT, spsvL));
        CUSPARSE_CHECK(cusparseSpSV_solve(sp_handle, CUSPARSE_OPERATION_TRANSPOSE, &one, matL,
                                          vecTmp, vecZ, CUDA_R_64F, CUSPARSE_SPSV_ALG_DEFAULT, spsvLT));
        CUDA_CHECK(cudaMemcpy(d_p, d_z, n * sizeof(double), cudaMemcpyDeviceToDevice));
        double rz = 0.0;
        CUBLAS_CHECK(cublasDdot(blas_handle, n, d_r, 1, d_z, 1, &rz));

        int it = 0;
        bool converged = false;
        double rr = b_norm * b_norm;
        for (it = 1; it <= max_iters_ic0; ++it) {
            CUSPARSE_CHECK(cusparseSpMV(sp_handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                        &one, matA, vecP, &zero, vecAp,
                                        CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, d_spmv_buf));
            double pAp = 0.0;
            CUBLAS_CHECK(cublasDdot(blas_handle, n, d_p, 1, d_Ap, 1, &pAp));
            if (pAp <= 0.0 || !std::isfinite(pAp)) break;
            double alpha = rz / pAp;
            CUBLAS_CHECK(cublasDaxpy(blas_handle, n, &alpha, d_p, 1, d_x, 1));
            double neg_alpha = -alpha;
            CUBLAS_CHECK(cublasDaxpy(blas_handle, n, &neg_alpha, d_Ap, 1, d_r, 1));
            CUBLAS_CHECK(cublasDdot(blas_handle, n, d_r, 1, d_r, 1, &rr));
            if (rr <= target2) {
                converged = true;
                break;
            }
            CUSPARSE_CHECK(cusparseSpSV_solve(sp_handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matL,
                                              vecR, vecTmp, CUDA_R_64F, CUSPARSE_SPSV_ALG_DEFAULT, spsvL));
            CUSPARSE_CHECK(cusparseSpSV_solve(sp_handle, CUSPARSE_OPERATION_TRANSPOSE, &one, matL,
                                              vecTmp, vecZ, CUDA_R_64F, CUSPARSE_SPSV_ALG_DEFAULT, spsvLT));
            double rz_new = 0.0;
            CUBLAS_CHECK(cublasDdot(blas_handle, n, d_r, 1, d_z, 1, &rz_new));
            if (rz_new <= 0.0 || !std::isfinite(rz_new)) break;
            double beta = rz_new / rz;
            axpby_kernel<<<blocks, threads>>>(n, 1.0, d_z, beta, d_p);
            rz = rz_new;
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ic0_solve_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ic0_solve_ms, ev0, ev1));

        std::vector<double> x_sol(n);
        CUDA_CHECK(cudaMemcpy(x_sol.data(), d_x, n * sizeof(double), cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; ++i) x_sol[i] *= inv_sqrt_d[i];
        double true_rel = spmv_rel_residual(sys, x_sol);
        double max_err = 0.0;
        for (int i = 0; i < n; ++i) max_err = std::max(max_err, std::fabs(x_sol[i] - sys.x_true[i]));

        std::printf("  SpSV analysis:           %.2f ms\n", spsv_ana_ms);
        std::printf("  Status:                  %s\n", converged ? "CONVERGED" : "MAX_ITERS/STAGNATED");
        std::printf("  Iterations:              %d (max %d)\n", std::min(it, max_iters_ic0), max_iters_ic0);
        std::printf("  Total solve time:        %.2f ms (%.3f ms/iter)\n",
                    ic0_solve_ms, ic0_solve_ms / std::max(1, std::min(it, max_iters_ic0)));
        std::printf("  Peak VRAM allocated:     %.1f MiB\n", vram_ic0_mb);
        std::printf("  Precond rel ||r||/||b||: %.3e\n", std::sqrt(std::max(rr, 0.0)) / std::max(b_norm, 1e-30));
        std::printf("  True FP64 ||r||/||b||:   %.3e\n", true_rel);
        std::printf("  Max |dx - dx_true| (ft): %.3e\n", max_err);
    } else {
        std::printf("  Status:                  IC(0) ZERO PIVOT BREAKDOWN\n");
    }

    return 0;
}
