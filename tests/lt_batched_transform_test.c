// Batched cublasLtMatrixTransform: A and C batched, B shared across batches.
// Previously ANY batch_count > 1 was refused, which is most real framework usage.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "ocabi.h"
#include "ocrt.h"

int main(void) {
    if (oc_init() != 0) { printf("oc_init failed\n"); return 1; }
    const int R = 3, Cn = 4, NB = 3;
    const int aelems = R * Cn, celems = R * Cn;

    float *hA = (float *)malloc(sizeof(float) * aelems * NB);
    float hB[16], *hC = (float *)malloc(sizeof(float) * celems * NB);
    float *ref = (float *)malloc(sizeof(float) * celems * NB);
    for (int i = 0; i < aelems * NB; i++) hA[i] = (float)(i + 1);
    for (int i = 0; i < celems; i++) hB[i] = (float)(i % 5) - 2.0f;
    for (int i = 0; i < celems * NB; i++) hC[i] = 0.0f;

    const float alpha = 1.0f, beta = 2.0f;
    for (int b = 0; b < NB; b++)
        for (int c = 0; c < Cn; c++)
            for (int r = 0; r < R; r++)
                ref[b * celems + r + c * R] = alpha * hA[b * aelems + r + c * R] + beta * hB[r + c * R];

    oc_devptr dA, dB, dC;
    oc_alloc(&dA, sizeof(float) * aelems * NB);
    oc_alloc(&dB, sizeof hB);
    oc_alloc(&dC, sizeof(float) * celems * NB);
    oc_h2d(dA, hA, sizeof(float) * aelems * NB);
    oc_h2d(dB, hB, sizeof hB);
    oc_h2d(dC, hC, sizeof(float) * celems * NB);

    cublasLtHandle_t h; cublasLtMatrixTransformDesc_t td;
    cublasLtMatrixLayout_t Ad, Bd, Cd;
    cublasLtCreate(&h);
    cublasLtMatrixTransformDescCreate(&td, CUDA_R_32F);
    int opN = CUBLAS_OP_N;
    cublasLtMatrixTransformDescSetAttribute(td, CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSA, &opN, sizeof opN);
    cublasLtMatrixTransformDescSetAttribute(td, CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSB, &opN, sizeof opN);

    // STRIDED_BATCH_OFFSET is int64_t in the real ABI; passing an int made the setter
    // read 8 bytes from a 4-byte variable and the pointer walked off the allocation.
    long long strideA = aelems, strideC = celems;
    cublasLtMatrixLayoutCreate(&Ad, CUDA_R_32F, R, Cn, R);
    cublasLtMatrixLayoutSetAttribute(Ad, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &NB, sizeof NB);
    cublasLtMatrixLayoutSetAttribute(Ad, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideA, sizeof strideA);
    cublasLtMatrixLayoutCreate(&Bd, CUDA_R_32F, R, Cn, R);          // shared: batch_count 1
    cublasLtMatrixLayoutCreate(&Cd, CUDA_R_32F, R, Cn, R);
    cublasLtMatrixLayoutSetAttribute(Cd, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &NB, sizeof NB);
    cublasLtMatrixLayoutSetAttribute(Cd, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideC, sizeof strideC);

    cublasStatus_t st = cublasLtMatrixTransform(h, td, &alpha, (const void *)(uintptr_t)dA, Ad,
                                                &beta, (const void *)(uintptr_t)dB, Bd,
                                                (void *)(uintptr_t)dC, Cd, NULL);
    printf("batched transform status = %d (%s)\n", (int)st, cublasGetStatusString(st));
    if (st != CUBLAS_STATUS_SUCCESS) return 1;

    oc_d2h(hC, dC, sizeof(float) * celems * NB);
    int bad = 0; double worst = 0;
    for (int i = 0; i < celems * NB; i++) {
        double e = fabs((double)hC[i] - (double)ref[i]);
        if (e > worst) worst = e;
        if (e > 1e-5) bad++;
    }
    printf("%d batches, A batched + B broadcast: %d of %d wrong, worst %.3e\n",
           NB, bad, celems * NB, worst);
    printf(bad ? "FAIL\n" : "PASS\n");
    return bad ? 1 : 0;
}
