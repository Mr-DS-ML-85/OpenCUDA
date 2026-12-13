// Throughput of our own GEMM, plus a long run so utilisation can be sampled.
#include <stdio.h>
#include <stdlib.h>
#include "ocabi.h"
#include "ocrt.h"

int main(int argc, char **argv) {
    const int N = argc > 1 ? atoi(argv[1]) : 256;
    const int iters = argc > 2 ? atoi(argv[2]) : 20;
    const double flops = 2.0 * N * N * N * iters;

    float *hA = malloc((size_t)N * N * 4), *hB = malloc((size_t)N * N * 4);
    for (size_t i = 0; i < (size_t)N * N; i++) { hA[i] = 0.5f; hB[i] = 0.25f; }

    oc_devptr dA, dB, dC;
    oc_alloc(&dA, (size_t)N * N * 4);
    oc_alloc(&dB, (size_t)N * N * 4);
    oc_alloc(&dC, (size_t)N * N * 4);
    oc_h2d(dA, hA, (size_t)N * N * 4);
    oc_h2d(dB, hB, (size_t)N * N * 4);
    oc_memset(dC, 0, (size_t)N * N * 4);

    cublasHandle_t h;
    cublasCreate(&h);
    float alpha = 1.0f, beta = 0.0f;
    cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha,
                (const float *)(uintptr_t)dA, N, (const float *)(uintptr_t)dB, N,
                &beta, (float *)(uintptr_t)dC, N);   // warm up

    // cuBLAS semantics are ASYNCHRONOUS: a call returns once the work is queued.
    // Timing the launch loop without a sync measures submission overhead and
    // reports numbers like 263 TFLOP/s on a 2 GB Kepler card. Sync first.
    oc_sync();
    double t0 = oc_now_ms();
    for (int i = 0; i < iters; i++) {
        cublasStatus_t st = cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha,
                        (const float *)(uintptr_t)dA, N, (const float *)(uintptr_t)dB, N,
                        &beta, (float *)(uintptr_t)dC, N);
        if (st != CUBLAS_STATUS_SUCCESS) {   // never report a timing for a refused call
            printf("  gemm %dx%dx%d: status %s\n", N, N, N, cublasGetStatusString(st));
            return 1;
        }
    }
    oc_sync();                      // <- the line whose absence made the numbers fiction
    double ms = oc_now_ms() - t0;

    float *out = malloc((size_t)N * N * 4);
    oc_d2h(out, dC, (size_t)N * N * 4);
    printf("  kernel: %s\n", ocblas_gemm_kernel());
    printf("  gemm %dx%dx%d x %d iters : %.2f ms  -> %.2f GFLOP/s\n",
           N, N, N, iters, ms, flops / (ms * 1e6));
    printf("  C[0]=%.3f  C[N*N-1]=%.3f  (expect %.3f)\n", out[0], out[(size_t)N * N - 1],
           (double)N * 0.5 * 0.25);
    free(hA); free(hB); free(out);
    return 0;
}
