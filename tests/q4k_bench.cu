// Q4_K GEMV throughput vs an fp32 GEMV over the same matrix.
// A GEMV is bandwidth-bound, so the Q4_K version should win purely on traffic:
// 4.5 bits/weight vs 32 bits/weight is 7.1x less data for the same result.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include "ocquant.h"

extern "C" int oc_q4k_matvec(const void *W, const float *x, float *y, int rows, int nb, int threads);

__global__ void fp32_matvec(const float *W, const float *x, float *y, int rows, int cols) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const float *wr = W + (size_t)row * cols;
    float acc = 0.f;
    for (int i = tid; i < cols; i += blockDim.x) acc += wr[i] * x[i];
    __shared__ float red[256];
    red[tid] = acc; __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid + s]; __syncthreads(); }
    if (tid == 0) y[row] = red[0];
}

int main(void) {
    const int rows = 4096, nb = 16, cols = nb * OC_QK_K;   // 4096 x 4096 weights
    const size_t nblk = (size_t)rows * nb;
    const double wbytes = (double)nblk * sizeof(oc_q4k_block);
    const double fbytes = (double)rows * cols * sizeof(float);

    oc_q4k_block *hW = (oc_q4k_block *)malloc(nblk * sizeof(oc_q4k_block));
    for (size_t i = 0; i < nblk; i++) {
        hW[i].d = 0x2c00; hW[i].dmin = 0x2400;
        for (int j = 0; j < 12; j++) hW[i].scales[j] = (uint8_t)((i * 7 + j) & 0xFF);
        for (int j = 0; j < 128; j++) hW[i].qs[j] = (uint8_t)((i + j * 13) & 0xFF);
    }
    float *x = (float *)malloc(cols * sizeof(float));
    for (int i = 0; i < cols; i++) x[i] = 0.001f * (float)(i % 97);

    oc_q4k_block *dW; float *dx, *dy, *dWf;
    cudaMalloc(&dW, nblk * sizeof(oc_q4k_block));
    cudaMalloc(&dx, cols * sizeof(float));
    cudaMalloc(&dy, rows * sizeof(float));
    cudaMalloc(&dWf, (size_t)rows * cols * sizeof(float));
    cudaMemset(dWf, 0, (size_t)rows * cols * sizeof(float));
    cudaMemcpy(dW, hW, nblk * sizeof(oc_q4k_block), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x, cols * sizeof(float), cudaMemcpyHostToDevice);

    const int iters = 20;
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);

    oc_q4k_matvec(dW, dx, dy, rows, nb, 256);           // warm up
    cudaEventRecord(a);
    for (int i = 0; i < iters; i++) oc_q4k_matvec(dW, dx, dy, rows, nb, 256);
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms_q = 0; cudaEventElapsedTime(&ms_q, a, b); ms_q /= iters;

    float *out = (float *)malloc(rows * sizeof(float));
    cudaMemcpy(out, dy, rows * sizeof(float), cudaMemcpyDeviceToHost);
    double checksum_q = 0; for (int r = 0; r < rows; r++) checksum_q += out[r];

    fp32_matvec<<<rows, 256>>>(dWf, dx, dy, rows, cols);  // warm up
    cudaEventRecord(a);
    for (int i = 0; i < iters; i++) fp32_matvec<<<rows, 256>>>(dWf, dx, dy, rows, cols);
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms_f = 0; cudaEventElapsedTime(&ms_f, a, b); ms_f /= iters;

    printf("  matrix      : %d x %d (%zu Q4_K blocks)\n", rows, cols, nblk);
    printf("  Q4_K weights: %.2f MB   fp32 weights: %.2f MB   ratio %.2fx\n",
           wbytes / 1e6, fbytes / 1e6, fbytes / wbytes);
    printf("  q4_k matvec : %.3f ms  -> %.2f GB/s effective\n", ms_q, wbytes / (ms_q * 1e6));
    printf("  fp32 matvec : %.3f ms  -> %.2f GB/s effective\n", ms_f, fbytes / (ms_f * 1e6));
    printf("  speedup     : %.2fx\n", ms_f / ms_q);
    printf("  q4_k checksum: %.6f\n", checksum_q);

    free(hW); free(x); free(out);
    cudaFree(dW); cudaFree(dx); cudaFree(dy); cudaFree(dWf);
    return 0;
}
