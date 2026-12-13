// Device vs host transform, on the same data, with the path that actually ran
// reported rather than assumed.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "ocabi.h"
#include "ocrt.h"

int ocblas_transform_path(void);
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);
    return (double)t.tv_sec+(double)t.tv_nsec*1e-9;}

int main(void) {
    if (oc_init() != 0) { printf("oc_init failed\n"); return 1; }
    const int M = 256, N = 256, NB = 8;
    const long long elems = (long long)M * N, total = elems * NB;
    float *hA = malloc(sizeof(float) * total), *hC = malloc(sizeof(float) * total);
    for (long i = 0; i < total; i++) hA[i] = (float)(i % 13) - 6.0f;
    for (long i = 0; i < total; i++) hC[i] = 0.0f;

    oc_devptr dA, dC;
    oc_alloc(&dA, sizeof(float) * total); oc_alloc(&dC, sizeof(float) * total);
    oc_h2d(dA, hA, sizeof(float) * total);

    cublasLtHandle_t h; cublasLtMatrixTransformDesc_t td;
    cublasLtMatrixLayout_t Ad, Cd;
    cublasLtCreate(&h);
    cublasLtMatrixTransformDescCreate(&td, CUDA_R_32F);
    int opT = CUBLAS_OP_T;
    cublasLtMatrixTransformDescSetAttribute(td, CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSA, &opT, sizeof opT);
    long long stride = elems;
    cublasLtMatrixLayoutCreate(&Ad, CUDA_R_32F, N, M, N);      // M x N stored, op gives N x M
    cublasLtMatrixLayoutSetAttribute(Ad, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &NB, sizeof NB);
    cublasLtMatrixLayoutSetAttribute(Ad, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof stride);
    cublasLtMatrixLayoutCreate(&Cd, CUDA_R_32F, M, N, M);
    cublasLtMatrixLayoutSetAttribute(Cd, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &NB, sizeof NB);
    cublasLtMatrixLayoutSetAttribute(Cd, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof stride);

    const float alpha = 1.5f, beta = 0.0f;
    double t0 = now();
    cublasStatus_t st = cublasLtMatrixTransform(h, td, &alpha, (const void *)(uintptr_t)dA, Ad,
                                                NULL, (const void *)(uintptr_t)dA, Ad,
                                                (void *)(uintptr_t)dC, Cd, NULL);
    double dt = now() - t0;
    int path = ocblas_transform_path();
    printf("status=%d path=%s time=%.2f ms  (%ld elements, %.2f Melem/s)\n",
           (int)st, path == 1 ? "DEVICE" : path == 2 ? "host-staging" : "none",
           dt * 1e3, total, total / dt / 1e6);
    oc_d2h(hC, dC, sizeof(float) * total);
    int bad = 0;
    for (int b = 0; b < NB; b++)
        for (int c = 0; c < N; c++)
            for (int r = 0; r < M; r++) {
                float want = alpha * hA[b * elems + c + r * N];   // transposed, row-major -> col
                if (fabsf(hC[b * elems + r + c * M] - want) > 1e-4f) bad++;
            }
    printf("correct: %d of %ld wrong\n", bad, total);
    printf((bad == 0) ? "PASS\n" : "FAIL\n");
    return bad ? 1 : 0;
}
