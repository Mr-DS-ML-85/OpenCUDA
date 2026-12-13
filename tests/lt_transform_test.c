// cublasLtMatrixTransform: layout conversion with transpose, alpha and beta.
// Before this existed the call returned NOT_SUPPORTED, so any framework handing us a
// row-major tensor was refused outright. Now: verify against a CPU reference.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "ocabi.h"
#include "ocrt.h"

int main(void) {
    if (oc_init() != 0) { printf("oc_init failed\n"); return 1; }

    // A: 3 rows x 4 cols, ROW major (ld=4). op(A) with TRANS = 4 x 3.
    // B: 4 x 3 COL major (ld=4).
    // C: 4 x 3 COL major (ld=4).
    const int ar = 3, ac = 4, R = 4, Cn = 3;
    const int ldA = 4, ldB = 4, ldC = 4;
    float hA[16], hB[16], hC[16], ref[16];
    for (int i = 0; i < ar * ac; i++) hA[i] = (float)(i + 1);            // 1..12 row-major
    for (int i = 0; i < R * Cn; i++) hB[i] = (float)((i % 7) - 3) * 0.5f;
    for (int i = 0; i < R * Cn; i++) hC[i] = 99.0f;

    const float alpha = 2.0f, beta = -1.5f;

    // reference: C(r,c) = alpha * A(c,r) + beta * B(r,c)   [A row-major, B/C col-major]
    for (int c = 0; c < Cn; c++)
        for (int r = 0; r < R; r++)
            ref[r + c * ldC] = alpha * hA[c * ldA + r] + beta * hB[r + c * ldB];

    oc_devptr dA, dB, dC;
    oc_alloc(&dA, sizeof hA); oc_alloc(&dB, sizeof hB); oc_alloc(&dC, sizeof hC);
    oc_h2d(dA, hA, sizeof hA); oc_h2d(dB, hB, sizeof hB); oc_h2d(dC, hC, sizeof hC);

    cublasLtHandle_t h; cublasLtMatrixTransformDesc_t td;
    cublasLtMatrixLayout_t Ad, Bd, Cd;
    if (cublasLtCreate(&h) != CUBLAS_STATUS_SUCCESS) { printf("create failed\n"); return 1; }
    if (cublasLtMatrixTransformDescCreate(&td, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return 1;
    int opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatrixTransformDescSetAttribute(td, CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSA, &opT, sizeof opT);
    cublasLtMatrixTransformDescSetAttribute(td, CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSB, &opN, sizeof opN);

    cublasLtMatrixLayoutCreate(&Ad, CUDA_R_32F, (uint64_t)ar, (uint64_t)ac, ldA);
    cublasLtMatrixLayoutSetAttribute(Ad, CUBLASLT_MATRIX_LAYOUT_ORDER, &(int){CUBLASLT_ORDER_ROW}, sizeof(int));
    cublasLtMatrixLayoutCreate(&Bd, CUDA_R_32F, (uint64_t)R, (uint64_t)Cn, ldB);
    cublasLtMatrixLayoutCreate(&Cd, CUDA_R_32F, (uint64_t)R, (uint64_t)Cn, ldC);

    cublasStatus_t st = cublasLtMatrixTransform(h, td, &alpha, (const void *)(uintptr_t)dA, Ad,
                                                &beta, (const void *)(uintptr_t)dB, Bd,
                                                (void *)(uintptr_t)dC, Cd, NULL);
    printf("status = %d (%s)\n", (int)st, cublasGetStatusString(st));
    if (st != CUBLAS_STATUS_SUCCESS) return 1;

    oc_d2h(hC, dC, sizeof hC);
    int bad = 0; double worst = 0;
    for (int i = 0; i < R * Cn; i++) {
        double d = fabs((double)hC[i] - (double)ref[i]);
        if (d > worst) worst = d;
        if (d > 1e-5) bad++;
    }
    printf("row-major A, TRANS, alpha=2.0 beta=-1.5: %d of %d wrong, worst %.3e\n", bad, R * Cn, worst);

    int ret = 0;
    if (bad) ret = 1;
    // Refusals must be refusals, not silent wrong answers.
    cublasLtMatrixTransformDescSetAttribute(td, CUBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE,
                                            &(int){CUBLAS_POINTER_MODE_DEVICE}, sizeof(int));
    st = cublasLtMatrixTransform(h, td, &alpha, (const void *)(uintptr_t)dA, Ad,
                                 &beta, (const void *)(uintptr_t)dB, Bd,
                                 (void *)(uintptr_t)dC, Cd, NULL);
    printf("device-scale refusal: status = %d (expect %d)\n", (int)st, (int)CUBLAS_STATUS_NOT_SUPPORTED);
    if (st != CUBLAS_STATUS_NOT_SUPPORTED) ret = 1;

    cublasLtMatrixLayoutDestroy(Ad); cublasLtMatrixLayoutDestroy(Bd); cublasLtMatrixLayoutDestroy(Cd);
    cublasLtMatrixTransformDescDestroy(td); cublasLtDestroy(h);
    printf(ret ? "FAIL\n" : "PASS\n");
    return ret;
}
