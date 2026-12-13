// Baseline: the vendor's own cuBLAS SGEMM, same sizes, same machine.
// Host-only, so g++ is enough. This is the number any claim must be measured
// against; comparing against theory instead would be dishonest.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cublas_v2.h>

int main(int argc, char **argv) {
    const int N = argc > 1 ? atoi(argv[1]) : 1024;
    const int iters = argc > 2 ? atoi(argv[2]) : 20;
    float *dA, *dB, *dC;
    cudaMalloc(&dA, (size_t)N * N * 4);
    cudaMalloc(&dB, (size_t)N * N * 4);
    cudaMalloc(&dC, (size_t)N * N * 4);
    cudaMemset(dA, 0, (size_t)N * N * 4);
    cudaMemset(dB, 0, (size_t)N * N * 4);
    cudaMemset(dC, 0, (size_t)N * N * 4);

    cublasHandle_t h;
    cublasCreate(&h);
    float alpha = 1.0f, beta = 0.0f;
    cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, dA, N, dB, N, &beta, dC, N);
    cudaDeviceSynchronize();

    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < iters; i++)
        cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, dA, N, dB, N, &beta, dC, N);
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms = 0; cudaEventElapsedTime(&ms, a, b); ms /= iters;

    printf("  vendor cuBLAS sgemm %dx%dx%d : %.2f ms -> %.2f GFLOP/s\n",
           N, N, N, ms, 2.0 * N * N * N / (ms * 1e6));
    return 0;
}
