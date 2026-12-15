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

// Which path the last transform took: 1 = device kernel, 2 = host staging, 0 = none.
// Without this an unnoticed fallback would make every device-path benchmark a lie.
static int g_tr_path = 0;
int ocblas_transform_path(void) { return g_tr_path; }

int ocblas_transform_dev(const void *A, const void *B, void *C,
                         unsigned R, unsigned Cn, unsigned nb, unsigned flags,
                         unsigned ldA, unsigned ldB, unsigned ldC,
                         unsigned strideA, unsigned strideB, unsigned strideC,
                         float alpha, float beta);

int ocblas_dispatch(const void *A, int ta, const void *B, int tb, void *C,
                    int m, int n, int k, int lda, int ldb, int ldc,
                    float alpha, float beta, int dtype_a, int dtype_b);

struct ocblas_lt {
    uint32_t magic;
    // The measured cublasLtMatmul refuses when the byte at handle+0xb8 is zero
    // (spec/re/libcublaslt.md §7): a handle can EXIST and still be unusable. Modelled here
    // so "created" and "usable" are not the same state - collapsing them was a real gap.
    unsigned char operational;
};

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
    x->operational = 1;   // cublasLtCreate produces a usable handle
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
    (void)algo; (void)workspace; (void)workspace_bytes; (void)stream;
    // ORDER IS MEASURED (spec/re/libcublaslt.md §7): the vendor tests the handle first, then
    // the compute descriptor, then alpha, and only then the layouts. A caller debugging its
    // own misuse therefore sees the same first failure here as it would from cuBLAS.
    if (!h || h->magic != LT_MAGIC) return CUBLAS_STATUS_INVALID_VALUE;
    if (!h->operational) return CUBLAS_STATUS_INVALID_VALUE;
    if (!ok_desc(desc, LT_MAGIC)) return CUBLAS_STATUS_INVALID_VALUE;
    if (!alpha) return CUBLAS_STATUS_INVALID_VALUE;
    if (!ok_desc(Adesc, LT_MAGIC) || !ok_desc(Bdesc, LT_MAGIC) ||
        !ok_desc(Cdesc, LT_MAGIC) || !ok_desc(Ddesc, LT_MAGIC))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (desc->epilogue != CUBLASLT_EPILOGUE_DEFAULT)
        return CUBLAS_STATUS_NOT_SUPPORTED;   // a fused bias/GELU we cannot apply
    if (desc->pointer_mode != CUBLAS_POINTER_MODE_HOST &&
        desc->pointer_mode != CUBLAS_POINTER_MODE_DEVICE)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (Adesc->order != CUBLASLT_ORDER_COL || Cdesc->order != CUBLASLT_ORDER_COL)
        return CUBLAS_STATUS_NOT_SUPPORTED;   // row-major / blocked layouts

    // Dimensions come from the layouts, not from guesswork: op(A) is m x k and
    // op(B) is k x n after the descriptor's transpose is applied.
    const int ta = desc->transa, tb = desc->transb;
    const int m = (int)(ta == CUBLAS_OP_N ? Adesc->rows : Adesc->cols);
    const int k = (int)(ta == CUBLAS_OP_N ? Adesc->cols : Adesc->rows);
    const int n = (int)(tb == CUBLAS_OP_N ? Bdesc->cols : Bdesc->rows);
    if (m <= 0 || n <= 0 || k <= 0) return CUBLAS_STATUS_INVALID_VALUE;
    // D is the output: its declared shape must be the product's. Previously Ddesc was
    // discarded entirely, so a caller with a transposed-output layout would have had its
    // result written into the wrong shape and read back as garbage.
    if ((int)Ddesc->rows != m || (int)Ddesc->cols != n) return CUBLAS_STATUS_INVALID_VALUE;
    if ((int)Bdesc->rows != k && tb == CUBLAS_OP_N) return CUBLAS_STATUS_INVALID_VALUE;

    // Scalars may live in host or device memory; reading them from whichever the
    // descriptor names is the whole point of pointer_mode. Reading device scalars is a
    // 4-byte copy, so it costs one round trip and removes a hard refusal.
    float a = 1.0f, b = 0.0f;
    if (desc->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        if (alpha && oc_d2h(&a, (oc_devptr)(uintptr_t)alpha, sizeof(float)) != 0)
            return CUBLAS_STATUS_EXECUTION_FAILED;
        if (beta && oc_d2h(&b, (oc_devptr)(uintptr_t)beta, sizeof(float)) != 0)
            return CUBLAS_STATUS_EXECUTION_FAILED;
    } else {
        a = alpha ? *(const float *)alpha : 1.0f;
        b = beta ? *(const float *)beta : 0.0f;
    }

    int rc = ocblas_dispatch(A, ta, B, tb, D, m, n, k,
                             (int)Adesc->ld, (int)Bdesc->ld, (int)Cdesc->ld,
                             a, b, (int)Adesc->type, (int)Bdesc->type);
    if (rc == 2) return CUBLAS_STATUS_NOT_SUPPORTED;
    return rc ? CUBLAS_STATUS_EXECUTION_FAILED : CUBLAS_STATUS_SUCCESS;
}

const char *ocblas_version(void) { return "libocblas 0.2 (OpenCUDA, clean-room, no NVIDIA user-space)"; }

// ---------------------------------------------------------------------------
// cublasLtMatrixTransform — C = alpha*op(A) + beta*op(B), layouts may differ.
//
// This is the layout-conversion path frameworks take when a tensor arrives in the
// wrong order (oc-0011 §5 names it as the largest honest drop-in gap). It is
// implemented as a device-read/host-compute/device-write transform: correct for any
// row-major or column-major layout combination, and deliberately not optimised yet.
// The device kernel is the next step; shipping a wrong answer faster is not.
//
// Refused rather than approximated: batch_count > 1, scale type other than f32,
// device-side scalars, epilogue fusion, and non-f32 operand layouts.
// ---------------------------------------------------------------------------

struct ocblas_lt_trdesc {
    uint32_t magic;
    cudaDataType scale_type;
    int pointer_mode;
    int transa, transb;
    int epilogue;
};

#define TR_MAGIC 0x4f434c52u  // "OCLR"

// Number of elements a layout actually spans.
static size_t store_elems(cublasLtMatrixLayout_t l) {
    if (!l || l->rows == 0 || l->cols == 0) return 0;
    if (l->order == CUBLASLT_ORDER_COL)
        return (size_t)(l->cols - 1) * (size_t)l->ld + (size_t)l->rows;
    return (size_t)(l->rows - 1) * (size_t)l->ld + (size_t)l->cols;
}

// Offset of logical element (r,c) in a layout.
static size_t elem_at(cublasLtMatrixLayout_t l, uint64_t r, uint64_t c) {
    if (l->order == CUBLASLT_ORDER_COL) return (size_t)r + (size_t)c * (size_t)l->ld;
    return (size_t)c + (size_t)r * (size_t)l->ld;
}

cublasStatus_t cublasLtMatrixTransformDescCreate(cublasLtMatrixTransformDesc_t *t, cudaDataType scale) {
    if (!t) return CUBLAS_STATUS_INVALID_VALUE;
    struct ocblas_lt_trdesc *x = (struct ocblas_lt_trdesc *)calloc(1, sizeof *x);
    if (!x) return CUBLAS_STATUS_ALLOC_FAILED;
    x->magic = TR_MAGIC;
    x->scale_type = scale;
    x->transa = CUBLAS_OP_N;
    x->transb = CUBLAS_OP_N;
    x->epilogue = 0;
    *t = x;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixTransformDescDestroy(cublasLtMatrixTransformDesc_t t) {
    if (!t) return CUBLAS_STATUS_INVALID_VALUE;
    if (t->magic != TR_MAGIC) return CUBLAS_STATUS_INVALID_VALUE;
    t->magic = 0;
    free(t);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixTransformDescSetAttribute(cublasLtMatrixTransformDesc_t t,
                                                       cublasLtMatrixTransformDescAttributes_t attr,
                                                       const void *buf, size_t bytes) {
    if (!t || t->magic != TR_MAGIC || !buf) return CUBLAS_STATUS_INVALID_VALUE;
    switch (attr) {
    case CUBLASLT_MATRIX_TRANSFORM_DESC_SCALE_TYPE:
        if (bytes < sizeof(cudaDataType)) return CUBLAS_STATUS_INVALID_VALUE;
        memcpy(&t->scale_type, buf, sizeof(cudaDataType));
        return CUBLAS_STATUS_SUCCESS;
    case CUBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE:
        if (bytes < sizeof(int)) return CUBLAS_STATUS_INVALID_VALUE;
        memcpy(&t->pointer_mode, buf, sizeof(int));
        return CUBLAS_STATUS_SUCCESS;
    case CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSA:
        if (bytes < sizeof(int)) return CUBLAS_STATUS_INVALID_VALUE;
        memcpy(&t->transa, buf, sizeof(int));
        return CUBLAS_STATUS_SUCCESS;
    case CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSB:
        if (bytes < sizeof(int)) return CUBLAS_STATUS_INVALID_VALUE;
        memcpy(&t->transb, buf, sizeof(int));
        return CUBLAS_STATUS_SUCCESS;
    case CUBLASLT_MATRIX_TRANSFORM_DESC_EPILOGUE:
        if (bytes < sizeof(int)) return CUBLAS_STATUS_INVALID_VALUE;
        memcpy(&t->epilogue, buf, sizeof(int));
        return CUBLAS_STATUS_SUCCESS;
    }
    return CUBLAS_STATUS_NOT_SUPPORTED;
}

cublasStatus_t cublasLtMatrixTransformDescGetAttribute(cublasLtMatrixTransformDesc_t t,
                                                       cublasLtMatrixTransformDescAttributes_t attr,
                                                       void *buf, size_t bytes, size_t *written) {
    if (!t || t->magic != TR_MAGIC || !buf) return CUBLAS_STATUS_INVALID_VALUE;
    size_t n = 0;
    switch (attr) {
    case CUBLASLT_MATRIX_TRANSFORM_DESC_SCALE_TYPE: n = sizeof(cudaDataType); break;
    case CUBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE: n = sizeof(int); break;
    case CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSA: n = sizeof(int); break;
    case CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSB: n = sizeof(int); break;
    case CUBLASLT_MATRIX_TRANSFORM_DESC_EPILOGUE: n = sizeof(int); break;
    default: return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    if (bytes < n) return CUBLAS_STATUS_INVALID_VALUE;
    switch (attr) {
    case CUBLASLT_MATRIX_TRANSFORM_DESC_SCALE_TYPE: memcpy(buf, &t->scale_type, n); break;
    case CUBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE: memcpy(buf, &t->pointer_mode, n); break;
    case CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSA: memcpy(buf, &t->transa, n); break;
    case CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSB: memcpy(buf, &t->transb, n); break;
    case CUBLASLT_MATRIX_TRANSFORM_DESC_EPILOGUE: memcpy(buf, &t->epilogue, n); break;
    }
    if (written) *written = n;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixTransform(cublasLtHandle_t h, cublasLtMatrixTransformDesc_t tdesc,
                                       const void *alpha, const void *A, cublasLtMatrixLayout_t Adesc,
                                       const void *beta, const void *B, cublasLtMatrixLayout_t Bdesc,
                                       void *C, cublasLtMatrixLayout_t Cdesc, cudaStream_t stream) {
    (void)h; (void)stream;
    if (!tdesc || tdesc->magic != TR_MAGIC) return CUBLAS_STATUS_INVALID_VALUE;
    if (!ok_desc(Cdesc, LT_MAGIC)) return CUBLAS_STATUS_INVALID_VALUE;
    if (tdesc->scale_type != CUDA_R_32F) return CUBLAS_STATUS_NOT_SUPPORTED;
    if (tdesc->pointer_mode != CUBLAS_POINTER_MODE_HOST) return CUBLAS_STATUS_NOT_SUPPORTED;
    if (tdesc->epilogue != 0) return CUBLAS_STATUS_NOT_SUPPORTED;
    if (Cdesc->type != CUDA_R_32F) return CUBLAS_STATUS_NOT_SUPPORTED;
    const int nb = Cdesc->batch_count > 0 ? Cdesc->batch_count : 1;

    const uint64_t R = Cdesc->rows, Cn = Cdesc->cols;
    if (R == 0 || Cn == 0) return CUBLAS_STATUS_INVALID_VALUE;

    const int use_b = (B != NULL) && (beta != NULL) && (*(const float *)beta != 0.0f);
    if (use_b && !ok_desc(Bdesc, LT_MAGIC)) return CUBLAS_STATUS_INVALID_VALUE;
    if (use_b && Bdesc->type != CUDA_R_32F) return CUBLAS_STATUS_NOT_SUPPORTED;
    // A and B may be batched like C, or shared across batches (batch_count 1).
    // Anything else is a mismatched batch count, not something to guess at.
    if (use_b && Bdesc->batch_count > 1 && Bdesc->batch_count != nb)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (!A && (alpha != NULL && *(const float *)alpha != 0.0f))
        return CUBLAS_STATUS_INVALID_VALUE;

    // op(A) must be R x Cn; so A itself is (R,Cn) or (Cn,R) depending on transpose.
    if (A) {
        if (!ok_desc(Adesc, LT_MAGIC)) return CUBLAS_STATUS_INVALID_VALUE;
        if (Adesc->type != CUDA_R_32F) return CUBLAS_STATUS_NOT_SUPPORTED;
        const uint64_t ar = tdesc->transa == CUBLAS_OP_N ? R : Cn;
        const uint64_t ac = tdesc->transa == CUBLAS_OP_N ? Cn : R;
        if (Adesc->rows < ar || Adesc->cols < ac) return CUBLAS_STATUS_INVALID_VALUE;
        if (Adesc->batch_count > 1 && Adesc->batch_count != nb)
            return CUBLAS_STATUS_INVALID_VALUE;
    }

    const size_t an = A ? store_elems(Adesc) : 0;
    const size_t bn = use_b ? store_elems(Bdesc) : 0;
    const size_t cn = store_elems(Cdesc);
    float *ah = an ? (float *)malloc(an * sizeof(float)) : NULL;
    float *bh = bn ? (float *)malloc(bn * sizeof(float)) : NULL;
    float *ch = (float *)malloc(cn * sizeof(float));
    if ((an && !ah) || (bn && !bh) || !ch) { free(ah); free(bh); free(ch); return CUBLAS_STATUS_ALLOC_FAILED; }

    const float a = alpha ? *(const float *)alpha : 1.0f;
    const float b = beta ? *(const float *)beta : 0.0f;

    // Prefer the device path: it keeps the whole transform on the GPU and needs no
    // host staging at all. The host path below stays as the fallback for containers
    // that do not carry oc_transform. OC_TRANSFORM_HOST=1 forces the host path so the
    // two can be compared instead of assumed.
    g_tr_path = 2;
    if (!getenv("OC_TRANSFORM_HOST")) {
        unsigned flags = 0;
        if (Adesc && ok_desc(Adesc, LT_MAGIC) && Adesc->order == CUBLASLT_ORDER_ROW) flags |= 1u;
        if (use_b && Bdesc->order == CUBLASLT_ORDER_ROW) flags |= 2u;
        if (Cdesc->order == CUBLASLT_ORDER_ROW) flags |= 4u;
        if (tdesc->transa != CUBLAS_OP_N) flags |= 8u;
        if (tdesc->transb != CUBLAS_OP_N) flags |= 16u;
        if (A) flags |= 32u;
        if (use_b) flags |= 64u;
        const unsigned sa = (A && Adesc->batch_count > 1) ? (unsigned)Adesc->stride_batch : 0u;
        const unsigned sb = (use_b && Bdesc->batch_count > 1) ? (unsigned)Bdesc->stride_batch : 0u;
        const unsigned sc = (nb > 1) ? (unsigned)Cdesc->stride_batch : 0u;
        const unsigned lda_dev = A ? (unsigned)Adesc->ld : 0u;
        const unsigned ldb_dev = use_b ? (unsigned)Bdesc->ld : 0u;
        if (ocblas_transform_dev(A, use_b ? B : NULL, C, (unsigned)R, (unsigned)Cn,
                                 (unsigned)nb, flags, lda_dev, ldb_dev,
                                 (unsigned)Cdesc->ld, sa, sb, sc, a, b) == 0) {
            free(ah); free(bh); free(ch);
            g_tr_path = 1;
            return CUBLAS_STATUS_SUCCESS;
        }
    }

    // One transfer per operand instead of three per batch. The whole batched span is
    // copied once, then indexed with absolute offsets, so a 64-batch transform costs
    // the same number of copies as a single matrix.
    const size_t aspan = (an && Adesc->batch_count > 1)
        ? (size_t)(Adesc->batch_count - 1) * (size_t)Adesc->stride_batch + an : an;
    const size_t bspan = (bn && Bdesc->batch_count > 1)
        ? (size_t)(Bdesc->batch_count - 1) * (size_t)Bdesc->stride_batch + bn : bn;
    const size_t cspan = (nb > 1)
        ? (size_t)(nb - 1) * (size_t)Cdesc->stride_batch + cn : cn;
    float *as = an ? (float *)malloc(aspan * sizeof(float)) : NULL;
    float *bs = bn ? (float *)malloc(bspan * sizeof(float)) : NULL;
    float *cs = (float *)malloc(cspan * sizeof(float));
    if ((an && !as) || (bn && !bs) || !cs) {
        free(ah); free(bh); free(ch); free(as); free(bs); free(cs);
        return CUBLAS_STATUS_ALLOC_FAILED;
    }
    if (an && oc_d2h(as, (oc_devptr)(uintptr_t)A, aspan * sizeof(float)) != 0) goto fail2;
    if (bn && oc_d2h(bs, (oc_devptr)(uintptr_t)B, bspan * sizeof(float)) != 0) goto fail2;

    for (int batch = 0; batch < nb; batch++) {
        // A and B only advance when they are themselves batched; a batch_count of 1
        // means the same matrix is reused for every batch (standard broadcast).
        const size_t aoff = (A && Adesc->batch_count > 1) ? (size_t)batch * (size_t)Adesc->stride_batch : 0;
        const size_t boff = (use_b && Bdesc->batch_count > 1) ? (size_t)batch * (size_t)Bdesc->stride_batch : 0;
        const size_t coff = (nb > 1) ? (size_t)batch * (size_t)Cdesc->stride_batch : 0;

        for (uint64_t c = 0; c < Cn; c++) {
            for (uint64_t r = 0; r < R; r++) {
                float acc = 0.0f;
                if (A) {
                    const uint64_t ar = tdesc->transa == CUBLAS_OP_N ? r : c;
                    const uint64_t ac = tdesc->transa == CUBLAS_OP_N ? c : r;
                    acc += a * as[aoff + elem_at(Adesc, ar, ac)];
                }
                if (use_b) {
                    const uint64_t br = tdesc->transb == CUBLAS_OP_N ? r : c;
                    const uint64_t bc = tdesc->transb == CUBLAS_OP_N ? c : r;
                    acc += b * bs[boff + elem_at(Bdesc, br, bc)];
                }
                cs[coff + elem_at(Cdesc, r, c)] = acc;
            }
        }
    }

    if (oc_h2d((oc_devptr)(uintptr_t)C, cs, cspan * sizeof(float)) != 0) goto fail2;
    free(ah); free(bh); free(ch); free(as); free(bs); free(cs);
    return CUBLAS_STATUS_SUCCESS;

fail2:
    free(as); free(bs); free(cs);
fail:
    free(ah); free(bh); free(ch);
    return CUBLAS_STATUS_EXECUTION_FAILED;
}

// =====================================================================================
// Full libcublasLt export surface — the remainder of the 186 measured exports.
//
// Everything here is generated from the measured inventory (spec/re/libcublaslt-full.txt) so the
// symbol set matches the vendor's exactly. Behaviour is deliberately conservative: where the vendor's
// semantics were NOT established by measurement, the function refuses instead of guessing.
//
// The typed families (cublasLtSSSMatmul and 16 sibling codes x 6 functions) forward to the generic
// path. The letter->datatype mapping was NOT measured, so these do not impose their own type gate;
// the layouts decide, and an unsupported dtype is refused by the dispatcher rather than mislabelled.
// =====================================================================================

// ---- generic algorithm helpers (typed families forward here) ----
static cublasStatus_t lt_algo_cap_get_attribute(const void *algo, int attr, void *buf, size_t n, size_t *w) {
    (void)algo; (void)attr; (void)buf; (void)n; if (w) *w = 0;
    // Capability bits are a vendor tuning surface we do not reproduce. Inventing caps would make a
    // caller select an algorithm that does not exist.
    return CUBLAS_STATUS_NOT_SUPPORTED;
}

static cublasStatus_t lt_algo_check(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
                                    const void *A, cublasLtMatrixLayout_t Ad,
                                    const void *B, cublasLtMatrixLayout_t Bd,
                                    const void *C, cublasLtMatrixLayout_t Cd,
                                    const void *D, cublasLtMatrixLayout_t Dd,
                                    const void *algo, void *result) {
    (void)A; (void)B; (void)C; (void)D; (void)algo;
    if (result) *(int *)result = 0;
    if (!h || h->magic != LT_MAGIC) return CUBLAS_STATUS_INVALID_VALUE;
    if (!ok_desc(d, LT_MAGIC) || !ok_desc(Ad, LT_MAGIC) || !ok_desc(Bd, LT_MAGIC) ||
        !ok_desc(Cd, LT_MAGIC) || !ok_desc(Dd, LT_MAGIC))
        return CUBLAS_STATUS_INVALID_VALUE;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t lt_algo_get_ids(cublasLtHandle_t h, void *ids, int req, int *written) {
    (void)h; (void)ids; (void)req;
    // We expose no algorithm ids: our execution does not choose between algorithms, so any id we
    // handed out would be a promise we cannot keep.
    if (written) *written = 0;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t lt_algo_init(cublasLtHandle_t h, void *algo, int algo_id,
                                  int ctype, int scale, int atype, int btype,
                                  int ctype_d, int dtype_d, int epilogue) {
    (void)h; (void)algo_id; (void)ctype; (void)scale; (void)atype; (void)btype;
    (void)ctype_d; (void)dtype_d; (void)epilogue;
    // A zeroed algorithm is the honest "no specific algorithm" value; cublasLtMatmul ignores it.
    if (algo) memset(algo, 0, 64);
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t lt_heuristics_cache_create(void **c) { if (!c) return CUBLAS_STATUS_INVALID_VALUE; *c = calloc(1, 16); return *c ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_ALLOC_FAILED; }
static cublasStatus_t lt_heuristics_cache_destroy(void *c) { free(c); return CUBLAS_STATUS_SUCCESS; }
static cublasStatus_t lt_heuristics_cache_get(void *c, const void *k, void *e) { (void)c; (void)k; (void)e; return CUBLAS_STATUS_NOT_SUPPORTED; }
static cublasStatus_t lt_heuristics_cache_put(void *c, const void *k, const void *e) { (void)c; (void)k; (void)e; return CUBLAS_STATUS_SUCCESS; }
static cublasStatus_t lt_heuristics_cache_capacity(void *c, int *n) { (void)c; if (n) *n = 0; return CUBLAS_STATUS_SUCCESS; }
static cublasStatus_t lt_heuristics_cache_set_capacity(void *c, int n) { (void)c; (void)n; return CUBLAS_STATUS_NOT_SUPPORTED; }

// ---- generic exports ----

cublasStatus_t cublasLtMatmulAlgoCapGetAttribute(const void *algo, int attr, void *buf, size_t n, size_t *w) { return lt_algo_cap_get_attribute(algo, attr, buf, n, w); }
cublasStatus_t cublasLtMatmulAlgoCheck(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd,
    const void *C, cublasLtMatrixLayout_t Cd, const void *D, cublasLtMatrixLayout_t Dd,
    const void *algo, void *result) { return lt_algo_check(h, d, A, Ad, B, Bd, C, Cd, D, Dd, algo, result); }
cublasStatus_t cublasLtMatmulAlgoGetIds(cublasLtHandle_t h, void *ids, int req, int *written) { return lt_algo_get_ids(h, ids, req, written); }
cublasStatus_t cublasLtMatmulAlgoInit(cublasLtHandle_t h, void *algo, int id, int ct, int sc, int at, int bt, int cdt, int dt, int ep) { return lt_algo_init(h, algo, id, ct, sc, at, bt, cdt, dt, ep); }
cublasStatus_t cublasLtAlgoCharacteristicGetAttribute(const void *a, int attr, void *buf, size_t n, size_t *w) { return lt_algo_cap_get_attribute(a, attr, buf, n, w); }

cublasStatus_t cublasLtMatmulAlgoConfigSetAttribute(void *a, int attr, const void *buf, size_t n) { (void)a; (void)attr; (void)buf; (void)n; return CUBLAS_STATUS_NOT_SUPPORTED; }
cublasStatus_t cublasLtMatmulAlgoConfigGetAttribute(const void *a, int attr, void *buf, size_t n, size_t *w) { (void)a; (void)attr; (void)buf; (void)n; if (w) *w = 0; return CUBLAS_STATUS_NOT_SUPPORTED; }
cublasStatus_t cublasLtMatmulAlgoConfigGetAttributeRange(const void *a, int attr, void *buf, size_t n, size_t *w) { (void)a; (void)attr; (void)buf; (void)n; if (w) *w = 0; return CUBLAS_STATUS_NOT_SUPPORTED; }

cublasStatus_t cublasLtHeuristicsCacheCreate(void **c) { return lt_heuristics_cache_create(c); }
cublasStatus_t cublasLtHeuristicsCacheDestroy(void *c) { return lt_heuristics_cache_destroy(c); }
cublasStatus_t cublasLtHeuristicsCacheGet(void *c, const void *k, void *e) { return lt_heuristics_cache_get(c, k, e); }
cublasStatus_t cublasLtHeuristicsCachePut(void *c, const void *k, const void *e) { return lt_heuristics_cache_put(c, k, e); }
cublasStatus_t cublasLtHeuristicsCacheGetCapacity(void *c, int *n) { return lt_heuristics_cache_capacity(c, n); }
cublasStatus_t cublasLtHeuristicsCacheSetCapacity(void *c, int n) { return lt_heuristics_cache_set_capacity(c, n); }
cublasStatus_t cublasLtHeuristicLutSerializeEntry(void *buf, size_t n, const void *e) { (void)buf; (void)n; (void)e; return CUBLAS_STATUS_NOT_SUPPORTED; }

// Logger configuration is the one family where a no-op SUCCESS is correct: logging is optional
// diagnostics, and failing a matmul because its log level was set would be absurd.
cublasStatus_t cublasLtLoggerSetLevel(int l) { (void)l; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtLoggerSetMask(int m) { (void)m; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtLoggerForceDisable(void) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtLoggerOpenFile(const char *f) { (void)f; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtLoggerSetFile(void *f) { (void)f; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtLoggerSetCallback(void *cb) { (void)cb; return CUBLAS_STATUS_SUCCESS; }

const char *cublasLtGetStatusName(cublasStatus_t s) { return cublasGetStatusString(s); }
const char *cublasLtGetStatusString(cublasStatus_t s) { return cublasGetStatusString(s); }
size_t cublasLtGetCudartVersion(void) { return 13010; }
cublasStatus_t cublasLtGetProperty(int type, int *v) { (void)type; if (v) *v = 0; return CUBLAS_STATUS_NOT_SUPPORTED; }

// One configuration object, shared (as the measurement shows) by construction and execution.
static struct { int mode; int flags; unsigned char disabled; } g_env;

void *cublasLtGetEnvironmentMode(void) { return &g_env; }
cublasStatus_t cublasLtSetEnvironmentMode(const void *m) {
    if (!m) return CUBLAS_STATUS_INVALID_VALUE;
    memcpy(&g_env, m, sizeof g_env);
    return CUBLAS_STATUS_SUCCESS;
}

// Context lifecycle and cache clearing: nothing to do, and doing nothing is the correct behaviour
// for a library with no persistent device state of its own.
cublasStatus_t cublasLtShutdownCtx(void) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtCtxInit(void) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtClearNvjetCache(void) { return CUBLAS_STATUS_SUCCESS; }

// ---- descriptor kinds that were missing ----

struct ocblas_lt_emu { uint32_t magic; int kind; int dtype; };
cublasStatus_t cublasLtEmulationDescCreate(void **d, int kind, int dtype) {
    if (!d) return CUBLAS_STATUS_INVALID_VALUE;
    struct ocblas_lt_emu *x = (struct ocblas_lt_emu *)calloc(1, sizeof *x);
    if (!x) return CUBLAS_STATUS_ALLOC_FAILED;
    x->magic = LT_MAGIC; x->kind = kind; x->dtype = dtype;
    *d = x;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtEmulationDescDestroy(void *d) {
    if (!ok_desc(d, LT_MAGIC)) return CUBLAS_STATUS_INVALID_VALUE;
    ((struct ocblas_lt_emu *)d)->magic = 0; free(d); return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtEmulationDescSetAttribute(void *d, int attr, const void *buf, size_t n) { (void)d; (void)attr; (void)buf; (void)n; return CUBLAS_STATUS_NOT_SUPPORTED; }
cublasStatus_t cublasLtEmulationDescGetAttribute(void *d, int attr, void *buf, size_t n, size_t *w) { (void)d; (void)attr; (void)buf; (void)n; if (w) *w = 0; return CUBLAS_STATUS_NOT_SUPPORTED; }
cublasStatus_t cublasLtEmulationDescInit_internal(void *d, int kind, int dtype) {
    if (!ok_desc(d, LT_MAGIC)) return CUBLAS_STATUS_INVALID_VALUE;
    struct ocblas_lt_emu *x = (struct ocblas_lt_emu *)d; x->kind = kind; x->dtype = dtype;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtGroupedMatrixLayoutCreate(cublasLtMatrixLayout_t *l, int dtype, int rows, int cols, int ld) {
    if (!l) return CUBLAS_STATUS_INVALID_VALUE;
    cublasLtMatrixLayout_t x = (cublasLtMatrixLayout_t)calloc(1, sizeof *x);
    if (!x) return CUBLAS_STATUS_ALLOC_FAILED;
    x->magic = LT_MAGIC; x->type = (cudaDataType)dtype;
    x->rows = (uint64_t)rows; x->cols = (uint64_t)cols; x->ld = (int64_t)ld;
    *l = x;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtGroupedMatrixLayoutInit_internal(cublasLtMatrixLayout_t l, int dtype, int rows, int cols, int ld) {
    if (!ok_desc(l, LT_MAGIC)) return CUBLAS_STATUS_INVALID_VALUE;
    l->type = (cudaDataType)dtype; l->rows = (uint64_t)rows; l->cols = (uint64_t)cols; l->ld = (int64_t)ld;
    return CUBLAS_STATUS_SUCCESS;
}

// Init_internal siblings, exported by the vendor and therefore by us.
int cublasLtMatmulDescInit_internal(void *d, int scale, int compute, int epilogue) {
    if (!ok_desc(d, LT_MAGIC)) return CUBLAS_STATUS_INVALID_VALUE;
    struct ocblas_lt_desc *x = (struct ocblas_lt_desc *)d;
    x->scale = (cudaDataType)scale; x->compute = (cublasComputeType_t)compute; x->epilogue = epilogue;
    return CUBLAS_STATUS_SUCCESS;
}
int cublasLtMatrixLayoutInit_internal(cublasLtMatrixLayout_t l, int dtype, int rows, int cols, int ld) {
    return cublasLtGroupedMatrixLayoutInit_internal(l, dtype, rows, cols, ld);
}
int cublasLtMatmulPreferenceInit_internal(void *p, size_t ws) {
    if (!ok_desc(p, LT_MAGIC)) return CUBLAS_STATUS_INVALID_VALUE;
    ((struct ocblas_lt_pref *)p)->max_workspace = ws;
    return CUBLAS_STATUS_SUCCESS;
}
int cublasLtMatrixTransformDescInit_internal(void *d, int scale) { (void)d; (void)scale; return CUBLAS_STATUS_SUCCESS; }

cublasStatus_t cublasLtMatmulPreferenceGetAttribute(cublasLtMatmulPreference_t p, int attr, void *buf, size_t n, size_t *w) {
    (void)attr; (void)buf; (void)n;
    if (!ok_desc(p, LT_MAGIC)) return CUBLAS_STATUS_INVALID_VALUE;
    if (w) *w = 0;
    return CUBLAS_STATUS_NOT_SUPPORTED;
}

// ---- typed families ----

#define LT_TYPED_ACC(NAME) \
cublasStatus_t NAME(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void *al, \
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd, \
    const void *be, const void *C, cublasLtMatrixLayout_t Cd, void *D, cublasLtMatrixLayout_t Dd, \
    const void *algo, void *ws, size_t wsn, cudaStream_t st) { \
    return cublasLtMatmul(h, d, al, A, Ad, B, Bd, be, C, Cd, D, Dd, algo, ws, wsn, st); }

LT_TYPED_ACC(cublasLtACCMatmul)
cublasStatus_t cublasLtACCMatmulAlgoCapGetAttribute(const void *a, int at, void *b, size_t n, size_t *w) { return lt_algo_cap_get_attribute(a, at, b, n, w); }
cublasStatus_t cublasLtACCMatmulAlgoCheck(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd,
    const void *C, cublasLtMatrixLayout_t Cd, const void *D, cublasLtMatrixLayout_t Dd,
    const void *algo, void *res) { return lt_algo_check(h, d, A, Ad, B, Bd, C, Cd, D, Dd, algo, res); }
cublasStatus_t cublasLtACCMatmulAlgoGetHeuristic(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    cublasLtMatrixLayout_t Ad, cublasLtMatrixLayout_t Bd, cublasLtMatrixLayout_t Cd,
    cublasLtMatrixLayout_t Dd, cublasLtMatmulPreference_t p, int req, void *res, int *ret) {
    return cublasLtMatmulAlgoGetHeuristic(h, d, Ad, Bd, Cd, Dd, p, req, res, ret); }
cublasStatus_t cublasLtACCMatmulAlgoGetIds(cublasLtHandle_t h, void *ids, int req, int *w) { return lt_algo_get_ids(h, ids, req, w); }
cublasStatus_t cublasLtACCMatmulAlgoInit(cublasLtHandle_t h, void *a, int id, int ct, int sc, int at, int bt, int cdt, int dt, int ep) { return lt_algo_init(h, a, id, ct, sc, at, bt, cdt, dt, ep); }

#define LT_TYPED_BII(NAME) \
cublasStatus_t NAME(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void *al, \
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd, \
    const void *be, const void *C, cublasLtMatrixLayout_t Cd, void *D, cublasLtMatrixLayout_t Dd, \
    const void *algo, void *ws, size_t wsn, cudaStream_t st) { \
    return cublasLtMatmul(h, d, al, A, Ad, B, Bd, be, C, Cd, D, Dd, algo, ws, wsn, st); }

LT_TYPED_BII(cublasLtBIIMatmul)
cublasStatus_t cublasLtBIIMatmulAlgoCapGetAttribute(const void *a, int at, void *b, size_t n, size_t *w) { return lt_algo_cap_get_attribute(a, at, b, n, w); }
cublasStatus_t cublasLtBIIMatmulAlgoCheck(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd,
    const void *C, cublasLtMatrixLayout_t Cd, const void *D, cublasLtMatrixLayout_t Dd,
    const void *algo, void *res) { return lt_algo_check(h, d, A, Ad, B, Bd, C, Cd, D, Dd, algo, res); }
cublasStatus_t cublasLtBIIMatmulAlgoGetHeuristic(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    cublasLtMatrixLayout_t Ad, cublasLtMatrixLayout_t Bd, cublasLtMatrixLayout_t Cd,
    cublasLtMatrixLayout_t Dd, cublasLtMatmulPreference_t p, int req, void *res, int *ret) {
    return cublasLtMatmulAlgoGetHeuristic(h, d, Ad, Bd, Cd, Dd, p, req, res, ret); }
cublasStatus_t cublasLtBIIMatmulAlgoGetIds(cublasLtHandle_t h, void *ids, int req, int *w) { return lt_algo_get_ids(h, ids, req, w); }
cublasStatus_t cublasLtBIIMatmulAlgoInit(cublasLtHandle_t h, void *a, int id, int ct, int sc, int at, int bt, int cdt, int dt, int ep) { return lt_algo_init(h, a, id, ct, sc, at, bt, cdt, dt, ep); }

#define LT_TYPED_BSB(NAME) \
cublasStatus_t NAME(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void *al, \
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd, \
    const void *be, const void *C, cublasLtMatrixLayout_t Cd, void *D, cublasLtMatrixLayout_t Dd, \
    const void *algo, void *ws, size_t wsn, cudaStream_t st) { \
    return cublasLtMatmul(h, d, al, A, Ad, B, Bd, be, C, Cd, D, Dd, algo, ws, wsn, st); }

LT_TYPED_BSB(cublasLtBSBMatmul)
cublasStatus_t cublasLtBSBMatmulAlgoCapGetAttribute(const void *a, int at, void *b, size_t n, size_t *w) { return lt_algo_cap_get_attribute(a, at, b, n, w); }
cublasStatus_t cublasLtBSBMatmulAlgoCheck(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd,
    const void *C, cublasLtMatrixLayout_t Cd, const void *D, cublasLtMatrixLayout_t Dd,
    const void *algo, void *res) { return lt_algo_check(h, d, A, Ad, B, Bd, C, Cd, D, Dd, algo, res); }
cublasStatus_t cublasLtBSBMatmulAlgoGetHeuristic(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    cublasLtMatrixLayout_t Ad, cublasLtMatrixLayout_t Bd, cublasLtMatrixLayout_t Cd,
    cublasLtMatrixLayout_t Dd, cublasLtMatmulPreference_t p, int req, void *res, int *ret) {
    return cublasLtMatmulAlgoGetHeuristic(h, d, Ad, Bd, Cd, Dd, p, req, res, ret); }
cublasStatus_t cublasLtBSBMatmulAlgoGetIds(cublasLtHandle_t h, void *ids, int req, int *w) { return lt_algo_get_ids(h, ids, req, w); }
cublasStatus_t cublasLtBSBMatmulAlgoInit(cublasLtHandle_t h, void *a, int id, int ct, int sc, int at, int bt, int cdt, int dt, int ep) { return lt_algo_init(h, a, id, ct, sc, at, bt, cdt, dt, ep); }

#define LT_TYPED_BSS(NAME) \
cublasStatus_t NAME(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void *al, \
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd, \
    const void *be, const void *C, cublasLtMatrixLayout_t Cd, void *D, cublasLtMatrixLayout_t Dd, \
    const void *algo, void *ws, size_t wsn, cudaStream_t st) { \
    return cublasLtMatmul(h, d, al, A, Ad, B, Bd, be, C, Cd, D, Dd, algo, ws, wsn, st); }

LT_TYPED_BSS(cublasLtBSSMatmul)
cublasStatus_t cublasLtBSSMatmulAlgoCapGetAttribute(const void *a, int at, void *b, size_t n, size_t *w) { return lt_algo_cap_get_attribute(a, at, b, n, w); }
cublasStatus_t cublasLtBSSMatmulAlgoCheck(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd,
    const void *C, cublasLtMatrixLayout_t Cd, const void *D, cublasLtMatrixLayout_t Dd,
    const void *algo, void *res) { return lt_algo_check(h, d, A, Ad, B, Bd, C, Cd, D, Dd, algo, res); }
cublasStatus_t cublasLtBSSMatmulAlgoGetHeuristic(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    cublasLtMatrixLayout_t Ad, cublasLtMatrixLayout_t Bd, cublasLtMatrixLayout_t Cd,
    cublasLtMatrixLayout_t Dd, cublasLtMatmulPreference_t p, int req, void *res, int *ret) {
    return cublasLtMatmulAlgoGetHeuristic(h, d, Ad, Bd, Cd, Dd, p, req, res, ret); }
cublasStatus_t cublasLtBSSMatmulAlgoGetIds(cublasLtHandle_t h, void *ids, int req, int *w) { return lt_algo_get_ids(h, ids, req, w); }
cublasStatus_t cublasLtBSSMatmulAlgoInit(cublasLtHandle_t h, void *a, int id, int ct, int sc, int at, int bt, int cdt, int dt, int ep) { return lt_algo_init(h, a, id, ct, sc, at, bt, cdt, dt, ep); }

#define LT_TYPED_CCC(NAME) \
cublasStatus_t NAME(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void *al, \
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd, \
    const void *be, const void *C, cublasLtMatrixLayout_t Cd, void *D, cublasLtMatrixLayout_t Dd, \
    const void *algo, void *ws, size_t wsn, cudaStream_t st) { \
    return cublasLtMatmul(h, d, al, A, Ad, B, Bd, be, C, Cd, D, Dd, algo, ws, wsn, st); }

LT_TYPED_CCC(cublasLtCCCMatmul)
cublasStatus_t cublasLtCCCMatmulAlgoCapGetAttribute(const void *a, int at, void *b, size_t n, size_t *w) { return lt_algo_cap_get_attribute(a, at, b, n, w); }
cublasStatus_t cublasLtCCCMatmulAlgoCheck(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd,
    const void *C, cublasLtMatrixLayout_t Cd, const void *D, cublasLtMatrixLayout_t Dd,
    const void *algo, void *res) { return lt_algo_check(h, d, A, Ad, B, Bd, C, Cd, D, Dd, algo, res); }
cublasStatus_t cublasLtCCCMatmulAlgoGetHeuristic(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    cublasLtMatrixLayout_t Ad, cublasLtMatrixLayout_t Bd, cublasLtMatrixLayout_t Cd,
    cublasLtMatrixLayout_t Dd, cublasLtMatmulPreference_t p, int req, void *res, int *ret) {
    return cublasLtMatmulAlgoGetHeuristic(h, d, Ad, Bd, Cd, Dd, p, req, res, ret); }
cublasStatus_t cublasLtCCCMatmulAlgoGetIds(cublasLtHandle_t h, void *ids, int req, int *w) { return lt_algo_get_ids(h, ids, req, w); }
cublasStatus_t cublasLtCCCMatmulAlgoInit(cublasLtHandle_t h, void *a, int id, int ct, int sc, int at, int bt, int cdt, int dt, int ep) { return lt_algo_init(h, a, id, ct, sc, at, bt, cdt, dt, ep); }

#define LT_TYPED_DDD(NAME) \
cublasStatus_t NAME(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void *al, \
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd, \
    const void *be, const void *C, cublasLtMatrixLayout_t Cd, void *D, cublasLtMatrixLayout_t Dd, \
    const void *algo, void *ws, size_t wsn, cudaStream_t st) { \
    return cublasLtMatmul(h, d, al, A, Ad, B, Bd, be, C, Cd, D, Dd, algo, ws, wsn, st); }

LT_TYPED_DDD(cublasLtDDDMatmul)
cublasStatus_t cublasLtDDDMatmulAlgoCapGetAttribute(const void *a, int at, void *b, size_t n, size_t *w) { return lt_algo_cap_get_attribute(a, at, b, n, w); }
cublasStatus_t cublasLtDDDMatmulAlgoCheck(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd,
    const void *C, cublasLtMatrixLayout_t Cd, const void *D, cublasLtMatrixLayout_t Dd,
    const void *algo, void *res) { return lt_algo_check(h, d, A, Ad, B, Bd, C, Cd, D, Dd, algo, res); }
cublasStatus_t cublasLtDDDMatmulAlgoGetHeuristic(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    cublasLtMatrixLayout_t Ad, cublasLtMatrixLayout_t Bd, cublasLtMatrixLayout_t Cd,
    cublasLtMatrixLayout_t Dd, cublasLtMatmulPreference_t p, int req, void *res, int *ret) {
    return cublasLtMatmulAlgoGetHeuristic(h, d, Ad, Bd, Cd, Dd, p, req, res, ret); }
cublasStatus_t cublasLtDDDMatmulAlgoGetIds(cublasLtHandle_t h, void *ids, int req, int *w) { return lt_algo_get_ids(h, ids, req, w); }
cublasStatus_t cublasLtDDDMatmulAlgoInit(cublasLtHandle_t h, void *a, int id, int ct, int sc, int at, int bt, int cdt, int dt, int ep) { return lt_algo_init(h, a, id, ct, sc, at, bt, cdt, dt, ep); }

#define LT_TYPED_HHH(NAME) \
cublasStatus_t NAME(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void *al, \
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd, \
    const void *be, const void *C, cublasLtMatrixLayout_t Cd, void *D, cublasLtMatrixLayout_t Dd, \
    const void *algo, void *ws, size_t wsn, cudaStream_t st) { \
    return cublasLtMatmul(h, d, al, A, Ad, B, Bd, be, C, Cd, D, Dd, algo, ws, wsn, st); }

LT_TYPED_HHH(cublasLtHHHMatmul)
cublasStatus_t cublasLtHHHMatmulAlgoCapGetAttribute(const void *a, int at, void *b, size_t n, size_t *w) { return lt_algo_cap_get_attribute(a, at, b, n, w); }
cublasStatus_t cublasLtHHHMatmulAlgoCheck(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd,
    const void *C, cublasLtMatrixLayout_t Cd, const void *D, cublasLtMatrixLayout_t Dd,
    const void *algo, void *res) { return lt_algo_check(h, d, A, Ad, B, Bd, C, Cd, D, Dd, algo, res); }
cublasStatus_t cublasLtHHHMatmulAlgoGetHeuristic(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    cublasLtMatrixLayout_t Ad, cublasLtMatrixLayout_t Bd, cublasLtMatrixLayout_t Cd,
    cublasLtMatrixLayout_t Dd, cublasLtMatmulPreference_t p, int req, void *res, int *ret) {
    return cublasLtMatmulAlgoGetHeuristic(h, d, Ad, Bd, Cd, Dd, p, req, res, ret); }
cublasStatus_t cublasLtHHHMatmulAlgoGetIds(cublasLtHandle_t h, void *ids, int req, int *w) { return lt_algo_get_ids(h, ids, req, w); }
cublasStatus_t cublasLtHHHMatmulAlgoInit(cublasLtHandle_t h, void *a, int id, int ct, int sc, int at, int bt, int cdt, int dt, int ep) { return lt_algo_init(h, a, id, ct, sc, at, bt, cdt, dt, ep); }

#define LT_TYPED_HSH(NAME) \
cublasStatus_t NAME(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void *al, \
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd, \
    const void *be, const void *C, cublasLtMatrixLayout_t Cd, void *D, cublasLtMatrixLayout_t Dd, \
    const void *algo, void *ws, size_t wsn, cudaStream_t st) { \
    return cublasLtMatmul(h, d, al, A, Ad, B, Bd, be, C, Cd, D, Dd, algo, ws, wsn, st); }

LT_TYPED_HSH(cublasLtHSHMatmul)
cublasStatus_t cublasLtHSHMatmulAlgoCapGetAttribute(const void *a, int at, void *b, size_t n, size_t *w) { return lt_algo_cap_get_attribute(a, at, b, n, w); }
cublasStatus_t cublasLtHSHMatmulAlgoCheck(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd,
    const void *C, cublasLtMatrixLayout_t Cd, const void *D, cublasLtMatrixLayout_t Dd,
    const void *algo, void *res) { return lt_algo_check(h, d, A, Ad, B, Bd, C, Cd, D, Dd, algo, res); }
cublasStatus_t cublasLtHSHMatmulAlgoGetHeuristic(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    cublasLtMatrixLayout_t Ad, cublasLtMatrixLayout_t Bd, cublasLtMatrixLayout_t Cd,
    cublasLtMatrixLayout_t Dd, cublasLtMatmulPreference_t p, int req, void *res, int *ret) {
    return cublasLtMatmulAlgoGetHeuristic(h, d, Ad, Bd, Cd, Dd, p, req, res, ret); }
cublasStatus_t cublasLtHSHMatmulAlgoGetIds(cublasLtHandle_t h, void *ids, int req, int *w) { return lt_algo_get_ids(h, ids, req, w); }
cublasStatus_t cublasLtHSHMatmulAlgoInit(cublasLtHandle_t h, void *a, int id, int ct, int sc, int at, int bt, int cdt, int dt, int ep) { return lt_algo_init(h, a, id, ct, sc, at, bt, cdt, dt, ep); }

#define LT_TYPED_HSS(NAME) \
cublasStatus_t NAME(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void *al, \
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd, \
    const void *be, const void *C, cublasLtMatrixLayout_t Cd, void *D, cublasLtMatrixLayout_t Dd, \
    const void *algo, void *ws, size_t wsn, cudaStream_t st) { \
    return cublasLtMatmul(h, d, al, A, Ad, B, Bd, be, C, Cd, D, Dd, algo, ws, wsn, st); }

LT_TYPED_HSS(cublasLtHSSMatmul)
cublasStatus_t cublasLtHSSMatmulAlgoCapGetAttribute(const void *a, int at, void *b, size_t n, size_t *w) { return lt_algo_cap_get_attribute(a, at, b, n, w); }
cublasStatus_t cublasLtHSSMatmulAlgoCheck(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd,
    const void *C, cublasLtMatrixLayout_t Cd, const void *D, cublasLtMatrixLayout_t Dd,
    const void *algo, void *res) { return lt_algo_check(h, d, A, Ad, B, Bd, C, Cd, D, Dd, algo, res); }
cublasStatus_t cublasLtHSSMatmulAlgoGetHeuristic(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    cublasLtMatrixLayout_t Ad, cublasLtMatrixLayout_t Bd, cublasLtMatrixLayout_t Cd,
    cublasLtMatrixLayout_t Dd, cublasLtMatmulPreference_t p, int req, void *res, int *ret) {
    return cublasLtMatmulAlgoGetHeuristic(h, d, Ad, Bd, Cd, Dd, p, req, res, ret); }
cublasStatus_t cublasLtHSSMatmulAlgoGetIds(cublasLtHandle_t h, void *ids, int req, int *w) { return lt_algo_get_ids(h, ids, req, w); }
cublasStatus_t cublasLtHSSMatmulAlgoInit(cublasLtHandle_t h, void *a, int id, int ct, int sc, int at, int bt, int cdt, int dt, int ep) { return lt_algo_init(h, a, id, ct, sc, at, bt, cdt, dt, ep); }

#define LT_TYPED_KCC(NAME) \
cublasStatus_t NAME(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void *al, \
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd, \
    const void *be, const void *C, cublasLtMatrixLayout_t Cd, void *D, cublasLtMatrixLayout_t Dd, \
    const void *algo, void *ws, size_t wsn, cudaStream_t st) { \
    return cublasLtMatmul(h, d, al, A, Ad, B, Bd, be, C, Cd, D, Dd, algo, ws, wsn, st); }

LT_TYPED_KCC(cublasLtKCCMatmul)
cublasStatus_t cublasLtKCCMatmulAlgoCapGetAttribute(const void *a, int at, void *b, size_t n, size_t *w) { return lt_algo_cap_get_attribute(a, at, b, n, w); }
cublasStatus_t cublasLtKCCMatmulAlgoCheck(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd,
    const void *C, cublasLtMatrixLayout_t Cd, const void *D, cublasLtMatrixLayout_t Dd,
    const void *algo, void *res) { return lt_algo_check(h, d, A, Ad, B, Bd, C, Cd, D, Dd, algo, res); }
cublasStatus_t cublasLtKCCMatmulAlgoGetHeuristic(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    cublasLtMatrixLayout_t Ad, cublasLtMatrixLayout_t Bd, cublasLtMatrixLayout_t Cd,
    cublasLtMatrixLayout_t Dd, cublasLtMatmulPreference_t p, int req, void *res, int *ret) {
    return cublasLtMatmulAlgoGetHeuristic(h, d, Ad, Bd, Cd, Dd, p, req, res, ret); }
cublasStatus_t cublasLtKCCMatmulAlgoGetIds(cublasLtHandle_t h, void *ids, int req, int *w) { return lt_algo_get_ids(h, ids, req, w); }
cublasStatus_t cublasLtKCCMatmulAlgoInit(cublasLtHandle_t h, void *a, int id, int ct, int sc, int at, int bt, int cdt, int dt, int ep) { return lt_algo_init(h, a, id, ct, sc, at, bt, cdt, dt, ep); }

#define LT_TYPED_KCK(NAME) \
cublasStatus_t NAME(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void *al, \
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd, \
    const void *be, const void *C, cublasLtMatrixLayout_t Cd, void *D, cublasLtMatrixLayout_t Dd, \
    const void *algo, void *ws, size_t wsn, cudaStream_t st) { \
    return cublasLtMatmul(h, d, al, A, Ad, B, Bd, be, C, Cd, D, Dd, algo, ws, wsn, st); }

LT_TYPED_KCK(cublasLtKCKMatmul)
cublasStatus_t cublasLtKCKMatmulAlgoCapGetAttribute(const void *a, int at, void *b, size_t n, size_t *w) { return lt_algo_cap_get_attribute(a, at, b, n, w); }
cublasStatus_t cublasLtKCKMatmulAlgoCheck(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd,
    const void *C, cublasLtMatrixLayout_t Cd, const void *D, cublasLtMatrixLayout_t Dd,
    const void *algo, void *res) { return lt_algo_check(h, d, A, Ad, B, Bd, C, Cd, D, Dd, algo, res); }
cublasStatus_t cublasLtKCKMatmulAlgoGetHeuristic(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    cublasLtMatrixLayout_t Ad, cublasLtMatrixLayout_t Bd, cublasLtMatrixLayout_t Cd,
    cublasLtMatrixLayout_t Dd, cublasLtMatmulPreference_t p, int req, void *res, int *ret) {
    return cublasLtMatmulAlgoGetHeuristic(h, d, Ad, Bd, Cd, Dd, p, req, res, ret); }
cublasStatus_t cublasLtKCKMatmulAlgoGetIds(cublasLtHandle_t h, void *ids, int req, int *w) { return lt_algo_get_ids(h, ids, req, w); }
cublasStatus_t cublasLtKCKMatmulAlgoInit(cublasLtHandle_t h, void *a, int id, int ct, int sc, int at, int bt, int cdt, int dt, int ep) { return lt_algo_init(h, a, id, ct, sc, at, bt, cdt, dt, ep); }

#define LT_TYPED_SSS(NAME) \
cublasStatus_t NAME(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void *al, \
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd, \
    const void *be, const void *C, cublasLtMatrixLayout_t Cd, void *D, cublasLtMatrixLayout_t Dd, \
    const void *algo, void *ws, size_t wsn, cudaStream_t st) { \
    return cublasLtMatmul(h, d, al, A, Ad, B, Bd, be, C, Cd, D, Dd, algo, ws, wsn, st); }

LT_TYPED_SSS(cublasLtSSSMatmul)
cublasStatus_t cublasLtSSSMatmulAlgoCapGetAttribute(const void *a, int at, void *b, size_t n, size_t *w) { return lt_algo_cap_get_attribute(a, at, b, n, w); }
cublasStatus_t cublasLtSSSMatmulAlgoCheck(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd,
    const void *C, cublasLtMatrixLayout_t Cd, const void *D, cublasLtMatrixLayout_t Dd,
    const void *algo, void *res) { return lt_algo_check(h, d, A, Ad, B, Bd, C, Cd, D, Dd, algo, res); }
cublasStatus_t cublasLtSSSMatmulAlgoGetHeuristic(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    cublasLtMatrixLayout_t Ad, cublasLtMatrixLayout_t Bd, cublasLtMatrixLayout_t Cd,
    cublasLtMatrixLayout_t Dd, cublasLtMatmulPreference_t p, int req, void *res, int *ret) {
    return cublasLtMatmulAlgoGetHeuristic(h, d, Ad, Bd, Cd, Dd, p, req, res, ret); }
cublasStatus_t cublasLtSSSMatmulAlgoGetIds(cublasLtHandle_t h, void *ids, int req, int *w) { return lt_algo_get_ids(h, ids, req, w); }
cublasStatus_t cublasLtSSSMatmulAlgoInit(cublasLtHandle_t h, void *a, int id, int ct, int sc, int at, int bt, int cdt, int dt, int ep) { return lt_algo_init(h, a, id, ct, sc, at, bt, cdt, dt, ep); }

#define LT_TYPED_TSS(NAME) \
cublasStatus_t NAME(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void *al, \
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd, \
    const void *be, const void *C, cublasLtMatrixLayout_t Cd, void *D, cublasLtMatrixLayout_t Dd, \
    const void *algo, void *ws, size_t wsn, cudaStream_t st) { \
    return cublasLtMatmul(h, d, al, A, Ad, B, Bd, be, C, Cd, D, Dd, algo, ws, wsn, st); }

LT_TYPED_TSS(cublasLtTSSMatmul)
cublasStatus_t cublasLtTSSMatmulAlgoCapGetAttribute(const void *a, int at, void *b, size_t n, size_t *w) { return lt_algo_cap_get_attribute(a, at, b, n, w); }
cublasStatus_t cublasLtTSSMatmulAlgoCheck(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd,
    const void *C, cublasLtMatrixLayout_t Cd, const void *D, cublasLtMatrixLayout_t Dd,
    const void *algo, void *res) { return lt_algo_check(h, d, A, Ad, B, Bd, C, Cd, D, Dd, algo, res); }
cublasStatus_t cublasLtTSSMatmulAlgoGetHeuristic(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    cublasLtMatrixLayout_t Ad, cublasLtMatrixLayout_t Bd, cublasLtMatrixLayout_t Cd,
    cublasLtMatrixLayout_t Dd, cublasLtMatmulPreference_t p, int req, void *res, int *ret) {
    return cublasLtMatmulAlgoGetHeuristic(h, d, Ad, Bd, Cd, Dd, p, req, res, ret); }
cublasStatus_t cublasLtTSSMatmulAlgoGetIds(cublasLtHandle_t h, void *ids, int req, int *w) { return lt_algo_get_ids(h, ids, req, w); }
cublasStatus_t cublasLtTSSMatmulAlgoInit(cublasLtHandle_t h, void *a, int id, int ct, int sc, int at, int bt, int cdt, int dt, int ep) { return lt_algo_init(h, a, id, ct, sc, at, bt, cdt, dt, ep); }

#define LT_TYPED_TST(NAME) \
cublasStatus_t NAME(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void *al, \
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd, \
    const void *be, const void *C, cublasLtMatrixLayout_t Cd, void *D, cublasLtMatrixLayout_t Dd, \
    const void *algo, void *ws, size_t wsn, cudaStream_t st) { \
    return cublasLtMatmul(h, d, al, A, Ad, B, Bd, be, C, Cd, D, Dd, algo, ws, wsn, st); }

LT_TYPED_TST(cublasLtTSTMatmul)
cublasStatus_t cublasLtTSTMatmulAlgoCapGetAttribute(const void *a, int at, void *b, size_t n, size_t *w) { return lt_algo_cap_get_attribute(a, at, b, n, w); }
cublasStatus_t cublasLtTSTMatmulAlgoCheck(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd,
    const void *C, cublasLtMatrixLayout_t Cd, const void *D, cublasLtMatrixLayout_t Dd,
    const void *algo, void *res) { return lt_algo_check(h, d, A, Ad, B, Bd, C, Cd, D, Dd, algo, res); }
cublasStatus_t cublasLtTSTMatmulAlgoGetHeuristic(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    cublasLtMatrixLayout_t Ad, cublasLtMatrixLayout_t Bd, cublasLtMatrixLayout_t Cd,
    cublasLtMatrixLayout_t Dd, cublasLtMatmulPreference_t p, int req, void *res, int *ret) {
    return cublasLtMatmulAlgoGetHeuristic(h, d, Ad, Bd, Cd, Dd, p, req, res, ret); }
cublasStatus_t cublasLtTSTMatmulAlgoGetIds(cublasLtHandle_t h, void *ids, int req, int *w) { return lt_algo_get_ids(h, ids, req, w); }
cublasStatus_t cublasLtTSTMatmulAlgoInit(cublasLtHandle_t h, void *a, int id, int ct, int sc, int at, int bt, int cdt, int dt, int ep) { return lt_algo_init(h, a, id, ct, sc, at, bt, cdt, dt, ep); }

#define LT_TYPED_VCC(NAME) \
cublasStatus_t NAME(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void *al, \
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd, \
    const void *be, const void *C, cublasLtMatrixLayout_t Cd, void *D, cublasLtMatrixLayout_t Dd, \
    const void *algo, void *ws, size_t wsn, cudaStream_t st) { \
    return cublasLtMatmul(h, d, al, A, Ad, B, Bd, be, C, Cd, D, Dd, algo, ws, wsn, st); }

LT_TYPED_VCC(cublasLtVCCMatmul)
cublasStatus_t cublasLtVCCMatmulAlgoCapGetAttribute(const void *a, int at, void *b, size_t n, size_t *w) { return lt_algo_cap_get_attribute(a, at, b, n, w); }
cublasStatus_t cublasLtVCCMatmulAlgoCheck(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd,
    const void *C, cublasLtMatrixLayout_t Cd, const void *D, cublasLtMatrixLayout_t Dd,
    const void *algo, void *res) { return lt_algo_check(h, d, A, Ad, B, Bd, C, Cd, D, Dd, algo, res); }
cublasStatus_t cublasLtVCCMatmulAlgoGetHeuristic(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    cublasLtMatrixLayout_t Ad, cublasLtMatrixLayout_t Bd, cublasLtMatrixLayout_t Cd,
    cublasLtMatrixLayout_t Dd, cublasLtMatmulPreference_t p, int req, void *res, int *ret) {
    return cublasLtMatmulAlgoGetHeuristic(h, d, Ad, Bd, Cd, Dd, p, req, res, ret); }
cublasStatus_t cublasLtVCCMatmulAlgoGetIds(cublasLtHandle_t h, void *ids, int req, int *w) { return lt_algo_get_ids(h, ids, req, w); }
cublasStatus_t cublasLtVCCMatmulAlgoInit(cublasLtHandle_t h, void *a, int id, int ct, int sc, int at, int bt, int cdt, int dt, int ep) { return lt_algo_init(h, a, id, ct, sc, at, bt, cdt, dt, ep); }

#define LT_TYPED_VCV(NAME) \
cublasStatus_t NAME(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void *al, \
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd, \
    const void *be, const void *C, cublasLtMatrixLayout_t Cd, void *D, cublasLtMatrixLayout_t Dd, \
    const void *algo, void *ws, size_t wsn, cudaStream_t st) { \
    return cublasLtMatmul(h, d, al, A, Ad, B, Bd, be, C, Cd, D, Dd, algo, ws, wsn, st); }

LT_TYPED_VCV(cublasLtVCVMatmul)
cublasStatus_t cublasLtVCVMatmulAlgoCapGetAttribute(const void *a, int at, void *b, size_t n, size_t *w) { return lt_algo_cap_get_attribute(a, at, b, n, w); }
cublasStatus_t cublasLtVCVMatmulAlgoCheck(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd,
    const void *C, cublasLtMatrixLayout_t Cd, const void *D, cublasLtMatrixLayout_t Dd,
    const void *algo, void *res) { return lt_algo_check(h, d, A, Ad, B, Bd, C, Cd, D, Dd, algo, res); }
cublasStatus_t cublasLtVCVMatmulAlgoGetHeuristic(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    cublasLtMatrixLayout_t Ad, cublasLtMatrixLayout_t Bd, cublasLtMatrixLayout_t Cd,
    cublasLtMatrixLayout_t Dd, cublasLtMatmulPreference_t p, int req, void *res, int *ret) {
    return cublasLtMatmulAlgoGetHeuristic(h, d, Ad, Bd, Cd, Dd, p, req, res, ret); }
cublasStatus_t cublasLtVCVMatmulAlgoGetIds(cublasLtHandle_t h, void *ids, int req, int *w) { return lt_algo_get_ids(h, ids, req, w); }
cublasStatus_t cublasLtVCVMatmulAlgoInit(cublasLtHandle_t h, void *a, int id, int ct, int sc, int at, int bt, int cdt, int dt, int ep) { return lt_algo_init(h, a, id, ct, sc, at, bt, cdt, dt, ep); }

#define LT_TYPED_ZZZ(NAME) \
cublasStatus_t NAME(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void *al, \
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd, \
    const void *be, const void *C, cublasLtMatrixLayout_t Cd, void *D, cublasLtMatrixLayout_t Dd, \
    const void *algo, void *ws, size_t wsn, cudaStream_t st) { \
    return cublasLtMatmul(h, d, al, A, Ad, B, Bd, be, C, Cd, D, Dd, algo, ws, wsn, st); }

LT_TYPED_ZZZ(cublasLtZZZMatmul)
cublasStatus_t cublasLtZZZMatmulAlgoCapGetAttribute(const void *a, int at, void *b, size_t n, size_t *w) { return lt_algo_cap_get_attribute(a, at, b, n, w); }
cublasStatus_t cublasLtZZZMatmulAlgoCheck(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd,
    const void *C, cublasLtMatrixLayout_t Cd, const void *D, cublasLtMatrixLayout_t Dd,
    const void *algo, void *res) { return lt_algo_check(h, d, A, Ad, B, Bd, C, Cd, D, Dd, algo, res); }
cublasStatus_t cublasLtZZZMatmulAlgoGetHeuristic(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
    cublasLtMatrixLayout_t Ad, cublasLtMatrixLayout_t Bd, cublasLtMatrixLayout_t Cd,
    cublasLtMatrixLayout_t Dd, cublasLtMatmulPreference_t p, int req, void *res, int *ret) {
    return cublasLtMatmulAlgoGetHeuristic(h, d, Ad, Bd, Cd, Dd, p, req, res, ret); }
cublasStatus_t cublasLtZZZMatmulAlgoGetIds(cublasLtHandle_t h, void *ids, int req, int *w) { return lt_algo_get_ids(h, ids, req, w); }
cublasStatus_t cublasLtZZZMatmulAlgoInit(cublasLtHandle_t h, void *a, int id, int ct, int sc, int at, int bt, int cdt, int dt, int ep) { return lt_algo_init(h, a, id, ct, sc, at, bt, cdt, dt, ep); }

// ---- LegacyGemm typed entries: aliases of the generic path ----
cublasStatus_t cublasLtLegacyGemmACC(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void *al,
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd,
    const void *be, const void *C, cublasLtMatrixLayout_t Cd, void *D, cublasLtMatrixLayout_t Dd,
    const void *algo, void *ws, size_t wsn, cudaStream_t st) {
    return cublasLtMatmul(h, d, al, A, Ad, B, Bd, be, C, Cd, D, Dd, algo, ws, wsn, st); }
cublasStatus_t cublasLtLegacyGemmBII(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void *al,
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd,
    const void *be, const void *C, cublasLtMatrixLayout_t Cd, void *D, cublasLtMatrixLayout_t Dd,
    const void *algo, void *ws, size_t wsn, cudaStream_t st) {
    return cublasLtMatmul(h, d, al, A, Ad, B, Bd, be, C, Cd, D, Dd, algo, ws, wsn, st); }
cublasStatus_t cublasLtLegacyGemmBSS(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void *al,
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd,
    const void *be, const void *C, cublasLtMatrixLayout_t Cd, void *D, cublasLtMatrixLayout_t Dd,
    const void *algo, void *ws, size_t wsn, cudaStream_t st) {
    return cublasLtMatmul(h, d, al, A, Ad, B, Bd, be, C, Cd, D, Dd, algo, ws, wsn, st); }
cublasStatus_t cublasLtLegacyGemmCCC(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void *al,
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd,
    const void *be, const void *C, cublasLtMatrixLayout_t Cd, void *D, cublasLtMatrixLayout_t Dd,
    const void *algo, void *ws, size_t wsn, cudaStream_t st) {
    return cublasLtMatmul(h, d, al, A, Ad, B, Bd, be, C, Cd, D, Dd, algo, ws, wsn, st); }
cublasStatus_t cublasLtLegacyGemmDDD(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void *al,
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd,
    const void *be, const void *C, cublasLtMatrixLayout_t Cd, void *D, cublasLtMatrixLayout_t Dd,
    const void *algo, void *ws, size_t wsn, cudaStream_t st) {
    return cublasLtMatmul(h, d, al, A, Ad, B, Bd, be, C, Cd, D, Dd, algo, ws, wsn, st); }
cublasStatus_t cublasLtLegacyGemmHHH(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void *al,
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd,
    const void *be, const void *C, cublasLtMatrixLayout_t Cd, void *D, cublasLtMatrixLayout_t Dd,
    const void *algo, void *ws, size_t wsn, cudaStream_t st) {
    return cublasLtMatmul(h, d, al, A, Ad, B, Bd, be, C, Cd, D, Dd, algo, ws, wsn, st); }
cublasStatus_t cublasLtLegacyGemmHSH(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void *al,
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd,
    const void *be, const void *C, cublasLtMatrixLayout_t Cd, void *D, cublasLtMatrixLayout_t Dd,
    const void *algo, void *ws, size_t wsn, cudaStream_t st) {
    return cublasLtMatmul(h, d, al, A, Ad, B, Bd, be, C, Cd, D, Dd, algo, ws, wsn, st); }
cublasStatus_t cublasLtLegacyGemmHSS(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void *al,
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd,
    const void *be, const void *C, cublasLtMatrixLayout_t Cd, void *D, cublasLtMatrixLayout_t Dd,
    const void *algo, void *ws, size_t wsn, cudaStream_t st) {
    return cublasLtMatmul(h, d, al, A, Ad, B, Bd, be, C, Cd, D, Dd, algo, ws, wsn, st); }
cublasStatus_t cublasLtLegacyGemmSSS(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void *al,
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd,
    const void *be, const void *C, cublasLtMatrixLayout_t Cd, void *D, cublasLtMatrixLayout_t Dd,
    const void *algo, void *ws, size_t wsn, cudaStream_t st) {
    return cublasLtMatmul(h, d, al, A, Ad, B, Bd, be, C, Cd, D, Dd, algo, ws, wsn, st); }
cublasStatus_t cublasLtLegacyGemmTSS(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void *al,
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd,
    const void *be, const void *C, cublasLtMatrixLayout_t Cd, void *D, cublasLtMatrixLayout_t Dd,
    const void *algo, void *ws, size_t wsn, cudaStream_t st) {
    return cublasLtMatmul(h, d, al, A, Ad, B, Bd, be, C, Cd, D, Dd, algo, ws, wsn, st); }
cublasStatus_t cublasLtLegacyGemmTST(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void *al,
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd,
    const void *be, const void *C, cublasLtMatrixLayout_t Cd, void *D, cublasLtMatrixLayout_t Dd,
    const void *algo, void *ws, size_t wsn, cudaStream_t st) {
    return cublasLtMatmul(h, d, al, A, Ad, B, Bd, be, C, Cd, D, Dd, algo, ws, wsn, st); }
cublasStatus_t cublasLtLegacyGemmZZZ(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void *al,
    const void *A, cublasLtMatrixLayout_t Ad, const void *B, cublasLtMatrixLayout_t Bd,
    const void *be, const void *C, cublasLtMatrixLayout_t Cd, void *D, cublasLtMatrixLayout_t Dd,
    const void *algo, void *ws, size_t wsn, cudaStream_t st) {
    return cublasLtMatmul(h, d, al, A, Ad, B, Bd, be, C, Cd, D, Dd, algo, ws, wsn, st); }

// ---- cublas's dtype-keyed dispatch-table getters ----
//
// MEASURED (spec/re/libcublaslt-full.txt, cublasLt_for_cublas_SSS at 0xf63e80): each of these takes
// NO argument, checks a guard byte, and on first use initialises a static structure whose address it
// returns. So they are lazy table getters, not matmul entry points.
//
// We return NULL. A table of zeroed function pointers would be CALLED by the vendor's cublas and jump
// into address 0; returning NULL is the only answer that cannot crash a caller. Our own cublas
// implementation calls the Lt path directly and never asks for these.
void *cublasLt_for_cublas_BII(void) { return NULL; }
void *cublasLt_for_cublas_BSS(void) { return NULL; }
void *cublasLt_for_cublas_DDD(void) { return NULL; }
void *cublasLt_for_cublas_HHH(void) { return NULL; }
void *cublasLt_for_cublas_HSH(void) { return NULL; }
void *cublasLt_for_cublas_HSS(void) { return NULL; }
void *cublasLt_for_cublas_SSS(void) { return NULL; }
void *cublasLt_for_cublas_TSS(void) { return NULL; }
void *cublasLt_for_cublas_TST(void) { return NULL; }
