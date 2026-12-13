// cublasLtMatmul with alpha/beta in DEVICE memory. llama.cpp always passes host
// scalars, but a framework that keeps its scales on the device got NOT_SUPPORTED
// before this. Same geometry, same expected product, scalars read from the GPU.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "ocabi.h"
#include "ocrt.h"

int main(void) {
    if (oc_init() != 0) { printf("oc_init failed\n"); return 1; }
    const int M = 16, N = 16, K = 16;
    float A[256], B[256], C[256], ref[256];
    for (int i = 0; i < K * M; i++) A[i] = (float)((i % 5) - 2) * 0.5f;
    for (int i = 0; i < K * N; i++) B[i] = (float)((i % 7) - 3) * 0.25f;
    for (int i = 0; i < M * N; i++) C[i] = 0.0f;
    for (int c = 0; c < N; c++)
        for (int r = 0; r < M; r++) {
            float s = 0;
            for (int t = 0; t < K; t++) s += A[r + t * K] * B[t + c * K];
            ref[r + c * N] = 2.5f * s;          // alpha = 2.5, beta = 0
        }

    oc_devptr dA, dB, dC, dalpha, dbeta;
    oc_alloc(&dA, sizeof A); oc_alloc(&dB, sizeof B); oc_alloc(&dC, sizeof C);
    oc_alloc(&dalpha, sizeof(float)); oc_alloc(&dbeta, sizeof(float));
    oc_h2d(dA, A, sizeof A); oc_h2d(dB, B, sizeof B); oc_h2d(dC, C, sizeof C);
    float ha = 2.5f, hb = 0.0f;
    oc_h2d(dalpha, &ha, sizeof ha); oc_h2d(dbeta, &hb, sizeof hb);

    cublasLtHandle_t h; cublasLtMatmulDesc_t d;
    cublasLtMatrixLayout_t lA, lB, lC;
    cublasLtCreate(&h);
    cublasLtMatmulDescCreate(&d, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    int pm = CUBLAS_POINTER_MODE_DEVICE;
    cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof pm);
    cublasLtMatrixLayoutCreate(&lA, CUDA_R_32F, M, K, M);
    cublasLtMatrixLayoutCreate(&lB, CUDA_R_32F, K, N, K);
    cublasLtMatrixLayoutCreate(&lC, CUDA_R_32F, M, N, M);

    cublasStatus_t st = cublasLtMatmul(h, d, (const void *)(uintptr_t)dalpha,
                                       (const void *)(uintptr_t)dA, lA,
                                       (const void *)(uintptr_t)dB, lB,
                                       (const void *)(uintptr_t)dbeta,
                                       (const void *)(uintptr_t)dC, lC,
                                       (void *)(uintptr_t)dC, lC, NULL, NULL, 0, NULL);
    printf("device-scalar matmul status = %d (%s)\n", (int)st, cublasGetStatusString(st));
    if (st != CUBLAS_STATUS_SUCCESS) return 1;

    oc_d2h(C, dC, sizeof C);
    int bad = 0; double worst = 0;
    for (int i = 0; i < M * N; i++) {
        double e = fabs((double)C[i] - (double)ref[i]);
        if (e > worst) worst = e;
        if (e > 1e-4) bad++;
    }
    printf("alpha=2.5 read from DEVICE memory: %d of %d wrong, worst %.3e\n", bad, M * N, worst);
    printf(bad ? "FAIL\n" : "PASS\n");
    return bad ? 1 : 0;
}
