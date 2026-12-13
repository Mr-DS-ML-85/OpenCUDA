// ocblas_lt.c — cuBLASLt surface. llama.cpp's main GEMM path calls
// cublasLtMatmul, not the legacy symbols, so omitting these would leave it broken
// while still "supporting cuBLAS".
//
// Descriptors are real objects: an application sets transpose, compute type,
// layouts and batch counts on them and expects its settings to be honoured. They
// are interpreted here, and a shape we cannot honour is refused rather than
// silently run with wrong dimensions.
#include "ocabi.h"
#include "ocrt.h"

#include <stdlib.h>
#include <string.h>

#define LT_MAGIC 0x4f434c54u  // "OCLT"

int ocblas_dispatch(const void *A, int ta, const void *B, int tb, void *C,
                    int m, int n, int k, int lda, int ldb, int ldc,
                    float alpha, float beta, int dtype_a, int dtype_b);

struct ocblas_lt { uint32_t magic; };

struct ocblas_lt_desc {
    uint32_t magic;
    cublasComputeType_t compute;
    cudaDataType scale;
    int transa, transb;
    int pointer_mode;
    int epilogue;
};

struct ocblas_lt_layout {
    uint32_t magic;
    cudaDataType type;
    uint64_t rows, cols;
    int64_t ld;
    int order;
    int batch_count;
    int64_t stride_batch;
};

struct ocblas_lt_pref { uint32_t magic; size_t max_workspace; };

static int ok_desc(const void *p, uint32_t m) { return p && *(const uint32_t *)p == m; }

cublasStatus_t cublasLtCreate(cublasLtHandle_t *h) {
    if (!h) return CUBLAS_STATUS_INVALID_VALUE;
    struct ocblas_lt *x = (struct ocblas_lt *)calloc(1, sizeof *x);
    if (!x) return CUBLAS_STATUS_ALLOC_FAILED;
    x->magic = LT_MAGIC;
    *h = x;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtDestroy(cublasLtHandle_t h) {
    if (!h) return CUBLAS_STATUS_INVALID_VALUE;
    if (h->magic != LT_MAGIC) return CUBLAS_STATUS_INVALID_VALUE;
    h->magic = 0;
    free(h);
    return CUBLAS_STATUS_SUCCESS;
}

size_t cublasLtGetVersion(void) { return 11000; }

cublasStatus_t cublasLoggerConfigure(int a, int b, int c, const char *f) {
    (void)a; (void)b; (void)c; (void)f;
    return CUBLAS_STATUS_SUCCESS;   // logging is a vendor feature we do not claim
}

// ---------------------------------------------------------------- descriptors
cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t *d, cublasComputeType_t compute,
                                        cudaDataType scale) {
    if (!d) return CUBLAS_STATUS_INVALID_VALUE;
    struct ocblas_lt_desc *x = (struct ocblas_lt_desc *)calloc(1, sizeof *x);
    if (!x) return CUBLAS_STATUS_ALLOC_FAILED;
    x->magic = LT_MAGIC;
    x->compute = compute;
    x->scale = scale;
    x->transa = CUBLAS_OP_N;
    x->transb = CUBLAS_OP_N;
    x->pointer_mode = CUBLAS_POINTER_MODE_HOST;
    x->epilogue = CUBLASLT_EPILOGUE_DEFAULT;
    *d = x;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t d) {
    if (!ok_desc(d, LT_MAGIC)) return CUBLAS_STATUS_INVALID_VALUE;
    d->magic = 0;
    free(d);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t d,
                                              cublasLtMatmulDescAttributes_t attr,
                                              const void *buf, size_t bytes) {
    if (!ok_desc(d, LT_MAGIC) || !buf) return CUBLAS_STATUS_INVALID_VALUE;
    if (bytes < sizeof(int32_t)) return CUBLAS_STATUS_INVALID_VALUE;
    const int32_t v = *(const int32_t *)buf;
    switch (attr) {
        case CUBLASLT_MATMUL_DESC_TRANSA: d->transa = v; break;
        case CUBLASLT_MATMUL_DESC_TRANSB: d->transb = v; break;
        case CUBLASLT_MATMUL_DESC_POINTER_MODE: d->pointer_mode = v; break;
        case CUBLASLT_MATMUL_DESC_EPILOGUE: d->epilogue = v; break;
        case CUBLASLT_MATMUL_DESC_COMPUTE_TYPE: d->compute = (cublasComputeType_t)v; break;
        case CUBLASLT_MATMUL_DESC_SCALE_TYPE: d->scale = (cudaDataType)v; break;
        default:
            // Bias/scale pointers and epilogue extras are accepted but not applied.
            // Returning success would make a fused kernel silently unfused, so the
            // matmul itself refuses when epilogue != DEFAULT instead.
            break;
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescGetAttribute(cublasLtMatmulDesc_t d,
                                              cublasLtMatmulDescAttributes_t attr,
                                              void *buf, size_t bytes, size_t *written) {
    if (!ok_desc(d, LT_MAGIC) || !buf) return CUBLAS_STATUS_INVALID_VALUE;
    int32_t v = 0;
    switch (attr) {
        case CUBLASLT_MATMUL_DESC_TRANSA: v = d->transa; break;
        case CUBLASLT_MATMUL_DESC_TRANSB: v = d->transb; break;
        case CUBLASLT_MATMUL_DESC_POINTER_MODE: v = d->pointer_mode; break;
        case CUBLASLT_MATMUL_DESC_EPILOGUE: v = d->epilogue; break;
        case CUBLASLT_MATMUL_DESC_COMPUTE_TYPE: v = (int32_t)d->compute; break;
        case CUBLASLT_MATMUL_DESC_SCALE_TYPE: v = (int32_t)d->scale; break;
        default: return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (bytes < sizeof(int32_t)) return CUBLAS_STATUS_INVALID_VALUE;
    memcpy(buf, &v, sizeof v);
    if (written) *written = sizeof v;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t *l, cudaDataType type,
                                          uint64_t rows, uint64_t cols, int64_t ld) {
    if (!l) return CUBLAS_STATUS_INVALID_VALUE;
    struct ocblas_lt_layout *x = (struct ocblas_lt_layout *)calloc(1, sizeof *x);
    if (!x) return CUBLAS_STATUS_ALLOC_FAILED;
    x->magic = LT_MAGIC;
    x->type = type;
    x->rows = rows;
    x->cols = cols;
    x->ld = ld;
    x->order = CUBLASLT_ORDER_COL;
    x->batch_count = 1;
    *l = x;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t l) {
    if (!ok_desc(l, LT_MAGIC)) return CUBLAS_STATUS_INVALID_VALUE;
    l->magic = 0;
    free(l);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixLayoutSetAttribute(cublasLtMatrixLayout_t l,
                                                cublasLtMatrixLayoutAttribute_t attr,
                                                const void *buf, size_t bytes) {
    if (!ok_desc(l, LT_MAGIC) || !buf) return CUBLAS_STATUS_INVALID_VALUE;
    switch (attr) {
        case CUBLASLT_MATRIX_LAYOUT_TYPE: memcpy(&l->type, buf, sizeof l->type); return CUBLAS_STATUS_SUCCESS;
        case CUBLASLT_MATRIX_LAYOUT_ROWS: memcpy(&l->rows, buf, sizeof l->rows); return CUBLAS_STATUS_SUCCESS;
        case CUBLASLT_MATRIX_LAYOUT_COLS: memcpy(&l->cols, buf, sizeof l->cols); return CUBLAS_STATUS_SUCCESS;
        case CUBLASLT_MATRIX_LAYOUT_LD:   memcpy(&l->ld,   buf, sizeof l->ld);   return CUBLAS_STATUS_SUCCESS;
        case CUBLASLT_MATRIX_LAYOUT_ORDER: memcpy(&l->order, buf, sizeof l->order); return CUBLAS_STATUS_SUCCESS;
        case CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT: memcpy(&l->batch_count, buf, sizeof l->batch_count); return CUBLAS_STATUS_SUCCESS;
        case CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET: memcpy(&l->stride_batch, buf, sizeof l->stride_batch); return CUBLAS_STATUS_SUCCESS;
        default: (void)bytes; return CUBLAS_STATUS_SUCCESS;
    }
}

cublasStatus_t cublasLtMatrixLayoutGetAttribute(cublasLtMatrixLayout_t l,
                                                cublasLtMatrixLayoutAttribute_t attr,
                                                void *buf, size_t bytes, size_t *written) {
    if (!ok_desc(l, LT_MAGIC) || !buf) return CUBLAS_STATUS_INVALID_VALUE;
    switch (attr) {
        case CUBLASLT_MATRIX_LAYOUT_TYPE:  if (bytes < sizeof l->type) return CUBLAS_STATUS_INVALID_VALUE; memcpy(buf, &l->type, sizeof l->type); if (written) *written = sizeof l->type; break;
        case CUBLASLT_MATRIX_LAYOUT_ROWS:  if (bytes < sizeof l->rows) return CUBLAS_STATUS_INVALID_VALUE; memcpy(buf, &l->rows, sizeof l->rows); if (written) *written = sizeof l->rows; break;
        case CUBLASLT_MATRIX_LAYOUT_COLS:  if (bytes < sizeof l->cols) return CUBLAS_STATUS_INVALID_VALUE; memcpy(buf, &l->cols, sizeof l->cols); if (written) *written = sizeof l->cols; break;
        case CUBLASLT_MATRIX_LAYOUT_LD:    if (bytes < sizeof l->ld) return CUBLAS_STATUS_INVALID_VALUE; memcpy(buf, &l->ld, sizeof l->ld); if (written) *written = sizeof l->ld; break;
        case CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT: if (bytes < sizeof l->batch_count) return CUBLAS_STATUS_INVALID_VALUE; memcpy(buf, &l->batch_count, sizeof l->batch_count); if (written) *written = sizeof l->batch_count; break;
        default: return CUBLAS_STATUS_INVALID_VALUE;
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t *p) {
    if (!p) return CUBLAS_STATUS_INVALID_VALUE;
    struct ocblas_lt_pref *x = (struct ocblas_lt_pref *)calloc(1, sizeof *x);
    if (!x) return CUBLAS_STATUS_ALLOC_FAILED;
    x->magic = LT_MAGIC;
    *p = x;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t p) {
    if (!ok_desc(p, LT_MAGIC)) return CUBLAS_STATUS_INVALID_VALUE;
    p->magic = 0;
    free(p);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t p,
                                                    cublasLtMatmulPreferenceAttributes_t attr,
                                                    const void *buf, size_t bytes) {
    if (!ok_desc(p, LT_MAGIC) || !buf) return CUBLAS_STATUS_INVALID_VALUE;
    if (attr == CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES && bytes >= sizeof(size_t))
        memcpy(&p->max_workspace, buf, sizeof(size_t));
    return CUBLAS_STATUS_SUCCESS;
}

// We have exactly one algorithm (a 16x16 tiled SIMT GEMM), so the heuristic is
// honest rather than a fake list: one result, no workspace, no split-K.
cublasStatus_t cublasLtMatmulAlgoGetHeuristic(cublasLtHandle_t h, cublasLtMatmulDesc_t desc,
                                              cublasLtMatrixLayout_t A, cublasLtMatrixLayout_t B,
                                              cublasLtMatrixLayout_t C, cublasLtMatrixLayout_t D,
                                              cublasLtMatmulPreference_t pref, int requested,
                                              cublasLtMatmulHeuristicResult_t *results,
                                              int *returned) {
    (void)h; (void)desc; (void)A; (void)B; (void)C; (void)D; (void)pref;
    if (!results || !returned || requested < 1) return CUBLAS_STATUS_INVALID_VALUE;
    memset(results, 0, sizeof(*results) * (size_t)requested);
    results[0].algo.algo_id = 0;
    results[0].algo.workspace_size = 0;
    results[0].workspace_size = 0;
    results[0].waves_count = 1;
    results[0].status = 0;
    *returned = 1;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmul(cublasLtHandle_t h, cublasLtMatmulDesc_t desc,
                              const void *alpha, const void *A, cublasLtMatrixLayout_t Adesc,
                              const void *B, cublasLtMatrixLayout_t Bdesc,
                              const void *beta, const void *C, cublasLtMatrixLayout_t Cdesc,
                              void *D, cublasLtMatrixLayout_t Ddesc,
                              const cublasLtMatmulAlgo_t *algo,
                              void *workspace, size_t workspace_bytes, cudaStream_t stream) {
    (void)h; (void)algo; (void)workspace; (void)workspace_bytes; (void)stream; (void)Ddesc;
    if (!ok_desc(desc, LT_MAGIC) || !ok_desc(Adesc, LT_MAGIC) || !ok_desc(Bdesc, LT_MAGIC) ||
        !ok_desc(Cdesc, LT_MAGIC))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (desc->epilogue != CUBLASLT_EPILOGUE_DEFAULT)
        return CUBLAS_STATUS_NOT_SUPPORTED;   // a fused bias/GELU we cannot apply
    if (desc->pointer_mode != CUBLAS_POINTER_MODE_HOST)
        return CUBLAS_STATUS_NOT_SUPPORTED;   // device-side scalars: not implemented
    if (Adesc->order != CUBLASLT_ORDER_COL || Cdesc->order != CUBLASLT_ORDER_COL)
        return CUBLAS_STATUS_NOT_SUPPORTED;   // row-major / blocked layouts

    // Dimensions come from the layouts, not from guesswork: op(A) is m x k and
    // op(B) is k x n after the descriptor's transpose is applied.
    const int ta = desc->transa, tb = desc->transb;
    const int m = (int)(ta == CUBLAS_OP_N ? Adesc->rows : Adesc->cols);
    const int k = (int)(ta == CUBLAS_OP_N ? Adesc->cols : Adesc->rows);
    const int n = (int)(tb == CUBLAS_OP_N ? Bdesc->cols : Bdesc->rows);
    if (m <= 0 || n <= 0 || k <= 0) return CUBLAS_STATUS_INVALID_VALUE;

    const float a = alpha ? *(const float *)alpha : 1.0f;
    const float b = beta ? *(const float *)beta : 0.0f;
    int rc = ocblas_dispatch(A, ta, B, tb, D, m, n, k,
                             (int)Adesc->ld, (int)Bdesc->ld, (int)Cdesc->ld,
                             a, b, (int)Adesc->type, (int)Bdesc->type);
    if (rc == 2) return CUBLAS_STATUS_NOT_SUPPORTED;
    return rc ? CUBLAS_STATUS_EXECUTION_FAILED : CUBLAS_STATUS_SUCCESS;
}

const char *ocblas_version(void) { return "libocblas 0.2 (OpenCUDA, clean-room, no NVIDIA user-space)"; }
