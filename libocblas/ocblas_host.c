// ocblas_host.c — cuBLAS v2 surface, implemented on our own runtime.
//
// Drop-in rules this file obeys:
//   * every exported name and signature matches the vendor ABI (ocabi.h)
//   * handles and streams are real objects, not ignored pointers
//   * errors are reported through cublasStatus_t, never through exit() or abort
//   * unsupported dtype combinations return CUBLAS_STATUS_NOT_SUPPORTED rather
//     than computing something wrong quietly
//
// Links against libopen_furylibcuda only: no libcudart, no libcublas.
#include "ocabi.h"
#include "ocrt.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define OCBLAS_MAGIC 0x4f43424cu  // "OCBL"

struct ocblas_handle {
    uint32_t magic;
    cudaStream_t stream;
    cublasPointerMode_t pointer_mode;
    cublasMath_t math_mode;
    void *workspace;
    size_t workspace_bytes;
};

// ---- module/PTX plumbing (implemented in ocblas_launch.c) ----
int ocblas_dispatch(const void *A, int ta, const void *B, int tb, void *C,
                    int m, int n, int k, int lda, int ldb, int ldc,
                    float alpha, float beta, int dtype_a, int dtype_b);
int ocblas_trsm(const void *A, void *B, int m, int n, float alpha, int lda, int ldb,
                int batch, long long bstride, int lower, int unit_diag, int transpose);
int ocblas_ready(void);

static int ocblas_init_once(void) {
    static int state;  // 0 unknown, 1 ok, -1 failed
    if (state == 0) state = (oc_init() == 0 && ocblas_ready() == 0) ? 1 : -1;
    return state == 1 ? 0 : 1;
}

// alpha/beta live in host or device memory depending on pointer mode.
static int read_scalar(cublasHandle_t h, const void *p, float *out) {
    if (!p) { *out = 1.0f; return 0; }
    if (h && h->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        // The value sits in device memory: pull four bytes back instead of
        // dereferencing a device address on the CPU (which would fault).
        if (oc_d2h(out, (oc_devptr)(uintptr_t)p, sizeof(float))) return 1;
        return 0;
    }
    *out = *(const float *)p;
    return 0;
}

// ---------------------------------------------------------------- lifecycle
cublasStatus_t cublasCreate_v2(cublasHandle_t *out) {
    if (!out) return CUBLAS_STATUS_INVALID_VALUE;
    if (ocblas_init_once()) return CUBLAS_STATUS_NOT_INITIALIZED;
    struct ocblas_handle *h = (struct ocblas_handle *)calloc(1, sizeof *h);
    if (!h) return CUBLAS_STATUS_ALLOC_FAILED;
    h->magic = OCBLAS_MAGIC;
    h->pointer_mode = CUBLAS_POINTER_MODE_HOST;
    h->math_mode = CUBLAS_DEFAULT_MATH;
    *out = h;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasDestroy_v2(cublasHandle_t h) {
    if (!h) return CUBLAS_STATUS_INVALID_VALUE;
    if (h->magic != OCBLAS_MAGIC) return CUBLAS_STATUS_INVALID_VALUE;
    h->magic = 0;
    free(h);
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t check(cublasHandle_t h) {
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (h->magic != OCBLAS_MAGIC) return CUBLAS_STATUS_INVALID_VALUE;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSetStream_v2(cublasHandle_t h, cudaStream_t s) {
    cublasStatus_t r = check(h);
    if (r != CUBLAS_STATUS_SUCCESS) return r;
    h->stream = s;   // stored, not silently dropped
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGetStream_v2(cublasHandle_t h, cudaStream_t *s) {
    cublasStatus_t r = check(h);
    if (r != CUBLAS_STATUS_SUCCESS) return r;
    if (!s) return CUBLAS_STATUS_INVALID_VALUE;
    *s = h->stream;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSetWorkspace_v2(cublasHandle_t h, void *ws, size_t bytes) {
    cublasStatus_t r = check(h);
    if (r != CUBLAS_STATUS_SUCCESS) return r;
    h->workspace = ws;
    h->workspace_bytes = bytes;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSetPointerMode_v2(cublasHandle_t h, cublasPointerMode_t m) {
    cublasStatus_t r = check(h);
    if (r != CUBLAS_STATUS_SUCCESS) return r;
    h->pointer_mode = m;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGetPointerMode_v2(cublasHandle_t h, cublasPointerMode_t *m) {
    cublasStatus_t r = check(h);
    if (r != CUBLAS_STATUS_SUCCESS) return r;
    if (!m) return CUBLAS_STATUS_INVALID_VALUE;
    *m = h->pointer_mode;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSetMathMode(cublasHandle_t h, cublasMath_t m) {
    cublasStatus_t r = check(h);
    if (r != CUBLAS_STATUS_SUCCESS) return r;
    h->math_mode = m;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGetMathMode(cublasHandle_t h, cublasMath_t *m) {
    cublasStatus_t r = check(h);
    if (r != CUBLAS_STATUS_SUCCESS) return r;
    if (!m) return CUBLAS_STATUS_INVALID_VALUE;
    *m = h->math_mode;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGetVersion_v2(cublasHandle_t h, int *v) {
    cublasStatus_t r = check(h);
    if (r != CUBLAS_STATUS_SUCCESS) return r;
    if (!v) return CUBLAS_STATUS_INVALID_VALUE;
    *v = 11000;   // ABI level we implement, not a vendor build number
    return CUBLAS_STATUS_SUCCESS;
}

const char *cublasGetStatusString(cublasStatus_t s) {
    switch (s) {
        case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
        case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
        case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
        case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
        case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
        case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
        case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
        case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
        case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
        case CUBLAS_STATUS_LICENSE_ERROR: return "CUBLAS_STATUS_LICENSE_ERROR";
    }
    return "CUBLAS_STATUS_UNKNOWN";
}

const char *cublasGetErrorString(cublasStatus_t s, const char **out) {
    const char *m = cublasGetStatusString(s);
    if (out) *out = m;
    return m;
}

// ---------------------------------------------------------------- GEMM core
static cublasStatus_t gemm_common(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
                                  int m, int n, int k, const void *alpha,
                                  const void *A, int at, int lda,
                                  const void *B, int bt, int ldb,
                                  const void *beta, void *C, int ldc) {
    cublasStatus_t r = check(h);
    if (r != CUBLAS_STATUS_SUCCESS) return r;
    if (m < 0 || n < 0 || k < 0 || lda <= 0 || ldb <= 0 || ldc <= 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0 || k == 0) return CUBLAS_STATUS_SUCCESS;   // cuBLAS treats these as no-ops
    if (ocblas_init_once()) return CUBLAS_STATUS_NOT_INITIALIZED;

    float a, b;
    if (read_scalar(h, alpha, &a) || read_scalar(h, beta, &b)) return CUBLAS_STATUS_MAPPING_ERROR;

    int rc = ocblas_dispatch(A, (int)ta, B, (int)tb, C, m, n, k, lda, ldb, ldc,
                             a, b, at, bt);
    if (rc == 2) return CUBLAS_STATUS_NOT_SUPPORTED;   // dtype we refuse to fake
    return rc ? CUBLAS_STATUS_EXECUTION_FAILED : CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSgemm_v2(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
                              int m, int n, int k, const float *alpha,
                              const float *A, int lda, const float *B, int ldb,
                              const float *beta, float *C, int ldc) {
    return gemm_common(h, ta, tb, m, n, k, alpha, A, CUDA_R_32F, lda, B, CUDA_R_32F, ldb, beta, C, ldc);
}

cublasStatus_t cublasSgemmBatched(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
                                  int m, int n, int k, const float *alpha,
                                  const float *const Aarray[], int lda,
                                  const float *const Barray[], int ldb,
                                  const float *beta, float *const Carray[], int ldc, int batch) {
    cublasStatus_t r = check(h);
    if (r != CUBLAS_STATUS_SUCCESS) return r;
    if (batch < 0) return CUBLAS_STATUS_INVALID_VALUE;
    for (int i = 0; i < batch; ++i) {
        r = gemm_common(h, ta, tb, m, n, k, alpha, Aarray[i], CUDA_R_32F, lda,
                        Barray[i], CUDA_R_32F, ldb, beta, Carray[i], ldc);
        if (r != CUBLAS_STATUS_SUCCESS) return r;
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSgemmStridedBatched(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
                                         int m, int n, int k, const float *alpha,
                                         const float *A, int lda, long long sA,
                                         const float *B, int ldb, long long sB,
                                         const float *beta, float *C, int ldc, long long sC,
                                         int batch) {
    cublasStatus_t r = check(h);
    if (r != CUBLAS_STATUS_SUCCESS) return r;
    if (batch < 0) return CUBLAS_STATUS_INVALID_VALUE;
    for (int i = 0; i < batch; ++i) {
        r = gemm_common(h, ta, tb, m, n, k, alpha,
                        (const char *)A + (long long)i * sA, CUDA_R_32F, lda,
                        (const char *)B + (long long)i * sB, CUDA_R_32F, ldb,
                        beta, (char *)C + (long long)i * sC, ldc);
        if (r != CUBLAS_STATUS_SUCCESS) return r;
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGemmEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
                            int m, int n, int k, const void *alpha,
                            const void *A, cudaDataType at, int lda,
                            const void *B, cudaDataType bt, int ldb,
                            const void *beta, void *C, cudaDataType ct, int ldc,
                            cublasComputeType_t comp, cublasGemmAlgo_t algo) {
    (void)comp; (void)algo;
    // We write C as f32. Accepting a non-f32 C and then storing f32 would hand the
    // caller corrupted memory, so refuse instead.
    if (ct != CUDA_R_32F) return CUBLAS_STATUS_NOT_SUPPORTED;
    return gemm_common(h, ta, tb, m, n, k, alpha, A, (int)at, lda, B, (int)bt, ldb, beta, C, ldc);
}

cublasStatus_t cublasGemmBatchedEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
                                   int m, int n, int k, const void *alpha,
                                   const void *const Aarray[], cudaDataType at, int lda,
                                   const void *const Barray[], cudaDataType bt, int ldb,
                                   const void *beta, void *const Carray[], cudaDataType ct,
                                   int ldc, int batch, cublasComputeType_t comp,
                                   cublasGemmAlgo_t algo) {
    if (ct != CUDA_R_32F) return CUBLAS_STATUS_NOT_SUPPORTED;
    cublasStatus_t r = check(h);
    if (r != CUBLAS_STATUS_SUCCESS) return r;
    if (batch < 0) return CUBLAS_STATUS_INVALID_VALUE;
    for (int i = 0; i < batch; ++i) {
        r = gemm_common(h, ta, tb, m, n, k, alpha, Aarray[i], (int)at, lda,
                        Barray[i], (int)bt, ldb, beta, Carray[i], ldc);
        (void)comp; (void)algo;
        if (r != CUBLAS_STATUS_SUCCESS) return r;
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGemmStridedBatchedEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
                                          int m, int n, int k, const void *alpha,
                                          const void *A, cudaDataType at, int lda, long long sA,
                                          const void *B, cudaDataType bt, int ldb, long long sB,
                                          const void *beta, void *C, cudaDataType ct, int ldc,
                                          long long sC, int batch, cublasComputeType_t comp,
                                          cublasGemmAlgo_t algo) {
    (void)comp; (void)algo;
    if (ct != CUDA_R_32F) return CUBLAS_STATUS_NOT_SUPPORTED;
    cublasStatus_t r = check(h);
    if (r != CUBLAS_STATUS_SUCCESS) return r;
    if (batch < 0) return CUBLAS_STATUS_INVALID_VALUE;
    for (int i = 0; i < batch; ++i) {
        r = gemm_common(h, ta, tb, m, n, k, alpha,
                        (const char *)A + (long long)i * sA, (int)at, lda,
                        (const char *)B + (long long)i * sB, (int)bt, ldb,
                        beta, (char *)C + (long long)i * sC, ldc);
        if (r != CUBLAS_STATUS_SUCCESS) return r;
    }
    return CUBLAS_STATUS_SUCCESS;
}

// ---------------------------------------------------------------- triangular
cublasStatus_t cublasStrsmBatched(cublasHandle_t h, cublasSideMode_t side, cublasFillMode_t uplo,
                                  cublasOperation_t trans, cublasDiagType_t diag,
                                  int m, int n, const float *alpha,
                                  const float *const A[], int lda, float *const B[], int ldb,
                                  int batch) {
    cublasStatus_t r = check(h);
    if (r != CUBLAS_STATUS_SUCCESS) return r;
    if (side != CUBLAS_SIDE_LEFT) return CUBLAS_STATUS_NOT_SUPPORTED;  // only A*X = aB
    if (batch < 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (ocblas_init_once()) return CUBLAS_STATUS_NOT_INITIALIZED;
    float a;
    if (read_scalar(h, alpha, &a)) return CUBLAS_STATUS_MAPPING_ERROR;
    for (int i = 0; i < batch; ++i) {
        int rc = ocblas_trsm(A[i], B[i], m, n, a, lda, ldb, 1, 0,
                             uplo == CUBLAS_FILL_MODE_LOWER,
                             diag == CUBLAS_DIAG_UNIT,
                             trans != CUBLAS_OP_N);
        if (rc) return CUBLAS_STATUS_EXECUTION_FAILED;
    }
    return CUBLAS_STATUS_SUCCESS;
}

// ---------------------------------------------------------------- plain aliases
// Same entry points under the unsuffixed names that older callers reference.
cublasStatus_t cublasCreate(cublasHandle_t *h) { return cublasCreate_v2(h); }
cublasStatus_t cublasDestroy(cublasHandle_t h) { return cublasDestroy_v2(h); }
cublasStatus_t cublasSetStream(cublasHandle_t h, cudaStream_t s) { return cublasSetStream_v2(h, s); }
cublasStatus_t cublasGetStream(cublasHandle_t h, cudaStream_t *s) { return cublasGetStream_v2(h, s); }
cublasStatus_t cublasSetWorkspace(cublasHandle_t h, void *ws, size_t b) { return cublasSetWorkspace_v2(h, ws, b); }
cublasStatus_t cublasSetPointerMode(cublasHandle_t h, cublasPointerMode_t m) { return cublasSetPointerMode_v2(h, m); }
cublasStatus_t cublasGetPointerMode(cublasHandle_t h, cublasPointerMode_t *m) { return cublasGetPointerMode_v2(h, m); }
cublasStatus_t cublasGetVersion(cublasHandle_t h, int *v) { return cublasGetVersion_v2(h, v); }
cublasStatus_t cublasSgemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
                           int m, int n, int k, const float *alpha,
                           const float *A, int lda, const float *B, int ldb,
                           const float *beta, float *C, int ldc) {
    return cublasSgemm_v2(h, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
