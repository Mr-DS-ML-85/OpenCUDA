// libocblas — OpenCUDA replacement for the cuBLAS *Ex GEMM family.
//
// Clean-room: written from the PUBLISHED cuBLAS API surface (column-major
// semantics, cublasOperation_t, cudaDataType) and public CUDA/PTX docs.
// No decompiled code, no copied tables, no borrowed constants.
//
// Why this exists (evidence: spec/cublas-arch-gate.md):
//   cuBLAS 11.5 ships no sm_35 SASS for its *Ex kernel family and no JIT-able
//   PTX for it either (all 224 PTX blobs are .target sm_80), so every *Ex call
//   returns CUBLAS_STATUS_ARCH_MISMATCH on Kepler, while the legacy
//   cublasSgemm family still works. Rather than fight a closed binary, we
//   supply the missing entry points.
//
// Semantics: C = alpha * op(A) * op(B) + beta * C   (column-major, as cuBLAS)
// Build:     nvcc -ccbin g++-10 -arch=sm_35 -shared -Xcompiler -fPIC \
//                  -o libocblas.so ocblas.cu -lcublas

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <stdint.h>

// ---------------------------------------------------------------------------
// device helpers
// ---------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ float ldcol(const void *p, int row, int col, int ldv) {
    return (float)((const T *)p)[(int64_t)row + (int64_t)col * ldv];
}

// Tiled GEMM, column-major; transpose folded into the shared-memory loads.
// C[m x n] = alpha * op(A)[m x k] * op(B)[k x n] + beta * C
template <typename TA, typename TB>
__global__ void oc_gemm_kernel(const void *__restrict__ A, const void *__restrict__ B,
                               void *__restrict__ C, int m, int n, int k,
                               int lda, int ldb, int ldc,
                               int ta, int tb, float alpha, float beta) {
    const int T = 16;
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];

    const int row = blockIdx.y * T + threadIdx.y;
    const int col = blockIdx.x * T + threadIdx.x;
    float acc = 0.0f;

    for (int t = 0; t < k; t += T) {
        const int ai = row, ak = t + threadIdx.x;
        As[threadIdx.y][threadIdx.x] =
            (ai < m && ak < k) ? (ta == 0 ? ldcol<TA>(A, ai, ak, lda) : ldcol<TA>(A, ak, ai, lda))
                               : 0.0f;
        const int bk = t + threadIdx.y, bj = col;
        Bs[threadIdx.y][threadIdx.x] =
            (bk < k && bj < n) ? (tb == 0 ? ldcol<TB>(B, bk, bj, ldb) : ldcol<TB>(B, bj, bk, ldb))
                               : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int u = 0; u < T; ++u) acc += As[threadIdx.y][u] * Bs[u][threadIdx.x];
        __syncthreads();
    }

    if (row < m && col < n) {
        float *c = (float *)C;
        float *dst = &c[(int64_t)row + (int64_t)col * ldc];
        *dst = alpha * acc + (beta == 0.0f ? 0.0f : beta * (*dst));
    }
}

// ---------------------------------------------------------------------------
// core dispatcher (no cuBLAS involved)
// ---------------------------------------------------------------------------
static cublasStatus_t oc_gemm(const void *A, int ta, const void *B, int tb, void *C,
                              int m, int n, int k, int lda, int ldb, int ldc,
                              const void *alpha, const void *beta,
                              cudaDataType at, cudaDataType bt, cudaStream_t s) {
    if (m <= 0 || n <= 0 || k <= 0) return CUBLAS_STATUS_SUCCESS;
    const float a = *(const float *)alpha;
    const float b = *(const float *)beta;

    dim3 blk(16, 16);
    dim3 grd((n + 15) / 16, (m + 15) / 16);

    const bool a32 = (at == CUDA_R_32F), b32 = (bt == CUDA_R_32F);
    if (a32 && b32)
        oc_gemm_kernel<float, float><<<grd, blk, 0, s>>>(A, B, C, m, n, k, lda, ldb, ldc, ta, tb, a, b);
    else if (!a32 && !b32)
        oc_gemm_kernel<__half, __half><<<grd, blk, 0, s>>>(A, B, C, m, n, k, lda, ldb, ldc, ta, tb, a, b);
    else if (a32 && !b32)
        oc_gemm_kernel<float, __half><<<grd, blk, 0, s>>>(A, B, C, m, n, k, lda, ldb, ldc, ta, tb, a, b);
    else
        oc_gemm_kernel<__half, float><<<grd, blk, 0, s>>>(A, B, C, m, n, k, lda, ldb, ldc, ta, tb, a, b);

    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        fprintf(stderr, "[libocblas] kernel launch failed: %s\n", cudaGetErrorString(e));
        return CUBLAS_STATUS_EXECUTION_FAILED;
    }
    return CUBLAS_STATUS_SUCCESS;
}

// ---------------------------------------------------------------------------
// cuBLAS-compatible entry points (drop-in)
// ---------------------------------------------------------------------------
extern "C" {

cublasStatus_t cublasGemmEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
                            int m, int n, int k, const void *alpha,
                            const void *A, cudaDataType at, int lda,
                            const void *B, cudaDataType bt, int ldb,
                            const void *beta, void *C, cudaDataType ct, int ldc,
                            cublasComputeType_t comp, cublasGemmAlgo_t algo) {
    (void)h; (void)ct; (void)comp; (void)algo;
    return oc_gemm(A, (int)ta, B, (int)tb, C, m, n, k, lda, ldb, ldc, alpha, beta, at, bt, 0);
}

cublasStatus_t cublasGemmBatchedEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
                                   int m, int n, int k, const void *alpha,
                                   const void *const Aarray[], cudaDataType at, int lda,
                                   const void *const Barray[], cudaDataType bt, int ldb,
                                   const void *beta, void *const Carray[], cudaDataType ct,
                                   int ldc, int batch, cublasComputeType_t comp,
                                   cublasGemmAlgo_t algo) {
    (void)h; (void)ct; (void)comp; (void)algo;
    for (int i = 0; i < batch; ++i) {
        cublasStatus_t r = oc_gemm(Aarray[i], (int)ta, Barray[i], (int)tb, Carray[i],
                                   m, n, k, lda, ldb, ldc, alpha, beta, at, bt, 0);
        if (r != CUBLAS_STATUS_SUCCESS) return r;
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGemmStridedBatchedEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
                                          int m, int n, int k, const void *alpha,
                                          const void *A, cudaDataType at, int lda, long long strideA,
                                          const void *B, cudaDataType bt, int ldb, long long strideB,
                                          const void *beta, void *C, cudaDataType ct,
                                          int ldc, long long strideC, int batch,
                                          cublasComputeType_t comp, cublasGemmAlgo_t algo) {
    (void)h; (void)ct; (void)comp; (void)algo;
    for (int i = 0; i < batch; ++i) {
        cublasStatus_t r = oc_gemm((const char *)A + (int64_t)i * strideA, (int)ta,
                                   (const char *)B + (int64_t)i * strideB, (int)tb,
                                   (char *)C + (int64_t)i * strideC,
                                   m, n, k, lda, ldb, ldc, alpha, beta, at, bt, 0);
        if (r != CUBLAS_STATUS_SUCCESS) return r;
    }
    return CUBLAS_STATUS_SUCCESS;
}

// self-description so callers can tell they are on OpenCUDA, not cuBLAS
const char *ocblas_version(void) { return "libocblas 0.1 (OpenCUDA, clean-room)"; }

} // extern "C"
