// Exercises the cuBLAS ABI through OUR header and OUR runtime.
// No NVIDIA headers, no libcudart, no libcublas in the link line.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "ocabi.h"
#include "ocrt.h"

static int fails;
static void chk(int cond, const char *what) {
    printf("  %-44s %s\n", what, cond ? "ok" : "FAIL");
    if (!cond) fails++;
}

int main(void) {
    printf("implementation : %s\n", ocblas_version());
    const int m = 64, n = 48, k = 32;
    const size_t aN = (size_t)m * k, bN = (size_t)k * n, cN = (size_t)m * n;

    float *hA = malloc(aN * 4), *hB = malloc(bN * 4);
    float *hC = calloc(cN, 4), *ref = calloc(cN, 4);
    for (size_t i = 0; i < aN; i++) hA[i] = (float)((int)(i % 17) - 8) * 0.125f;
    for (size_t i = 0; i < bN; i++) hB[i] = (float)((int)(i % 11) - 5) * 0.25f;
    for (int c = 0; c < n; c++)
        for (int r = 0; r < m; r++) {
            float s = 0;
            for (int t = 0; t < k; t++) s += hA[r + t * m] * hB[t + c * k];
            ref[r + c * m] = s;
        }

    oc_devptr dA, dB, dC;
    oc_alloc(&dA, aN * 4);
    oc_alloc(&dB, bN * 4);
    oc_alloc(&dC, cN * 4);
    oc_h2d(dA, hA, aN * 4);
    oc_h2d(dB, hB, bN * 4);
    oc_memset(dC, 0, cN * 4);

    cublasHandle_t h;
    chk(cublasCreate(&h) == CUBLAS_STATUS_SUCCESS, "cublasCreate");
    chk(cublasSetStream(h, 0) == CUBLAS_STATUS_SUCCESS, "cublasSetStream");
    chk(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH) == CUBLAS_STATUS_SUCCESS, "cublasSetMathMode");
    int v = 0;
    chk(cublasGetVersion(h, &v) == CUBLAS_STATUS_SUCCESS && v > 0, "cublasGetVersion");

    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t r = cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
                                   (const float *)(uintptr_t)dA, m,
                                   (const float *)(uintptr_t)dB, k, &beta,
                                   (float *)(uintptr_t)dC, m);
    chk(r == CUBLAS_STATUS_SUCCESS, "cublasSgemm");

    oc_d2h(hC, dC, cN * 4);
    double worst = 0;
    for (size_t i = 0; i < cN; i++) {
        double d = fabs((double)hC[i] - (double)ref[i]);
        if (d > worst) worst = d;
    }
    printf("    worst abs error %.3e\n", worst);
    chk(worst < 1e-4, "cublasSgemm matches CPU reference");

    // alpha/beta must be honoured, not ignored
    oc_memset(dC, 0, cN * 4);
    float a2 = 2.0f;
    cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &a2,
                (const float *)(uintptr_t)dA, m, (const float *)(uintptr_t)dB, k,
                &beta, (float *)(uintptr_t)dC, m);
    oc_d2h(hC, dC, cN * 4);
    double worst2 = 0;
    for (size_t i = 0; i < cN; i++) {
        double d = fabs((double)hC[i] - 2.0 * (double)ref[i]);
        if (d > worst2) worst2 = d;
    }
    chk(worst2 < 1e-4, "alpha is applied");

    chk(cublasDestroy(h) == CUBLAS_STATUS_SUCCESS, "cublasDestroy");
    free(hA); free(hB); free(hC); free(ref);
    oc_free(dA); oc_free(dB); oc_free(dC);
    printf("\nRESULT: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
