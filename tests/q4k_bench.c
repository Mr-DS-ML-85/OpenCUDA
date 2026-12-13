// Q4_K GEMV throughput vs an fp32 GEMV, using our runtime only.
#include <stdio.h>
#include <stdlib.h>
#include "ocrt.h"
#include "ocquant.h"

int oc_q4k_matvec(uint64_t W, uint64_t x, uint64_t y, int rows, int nb, int threads);
// fp32 reference kernel, also launched through our runtime
int oc_fp32_matvec(uint64_t W, uint64_t x, uint64_t y, int rows, int cols);

int main(void) {
    const int rows = 4096, nb = 16, cols = nb * OC_QK_K;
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

    if (oc_init()) { printf("runtime: %s\n", oc_last_error()); return 1; }
    oc_devptr dW, dx, dy, dWf;
    oc_alloc(&dW, nblk * sizeof(oc_q4k_block));
    oc_alloc(&dx, cols * sizeof(float));
    oc_alloc(&dy, rows * sizeof(float));
    if (oc_alloc(&dWf, (size_t)rows * cols * sizeof(float))) {
        printf("alloc of fp32 weights failed: %s\n", oc_last_error());
        return 1;
    }
    oc_memset(dWf, 0, (size_t)rows * cols * sizeof(float));
    oc_h2d(dW, hW, nblk * sizeof(oc_q4k_block));
    oc_h2d(dx, x, cols * sizeof(float));

    const int iters = 20;
    if (oc_q4k_matvec(dW, dx, dy, rows, nb, 256)) {    // warm up + error path
        printf("q4_k launch failed: %s\n", oc_last_error());
        return 1;
    }
    double t0 = oc_now_ms();
    for (int i = 0; i < iters; i++)
        if (oc_q4k_matvec(dW, dx, dy, rows, nb, 256)) { printf("q4_k mid-loop: %s\n", oc_last_error()); return 1; }
    double ms_q = (oc_now_ms() - t0) / iters;

    float *out = (float *)malloc(rows * sizeof(float));
    oc_d2h(out, dy, rows * sizeof(float));
    double cs = 0; for (int r = 0; r < rows; r++) cs += out[r];

    if (oc_fp32_matvec(dWf, dx, dy, rows, cols)) {     // warm up + error path
        printf("fp32 launch failed: %s\n", oc_last_error());
        return 1;
    }
    t0 = oc_now_ms();
    for (int i = 0; i < iters; i++) oc_fp32_matvec(dWf, dx, dy, rows, cols);
    double ms_f = (oc_now_ms() - t0) / iters;

    printf("  matrix      : %d x %d (%zu Q4_K blocks)\n", rows, cols, nblk);
    printf("  Q4_K weights: %.2f MB   fp32 weights: %.2f MB   ratio %.2fx\n",
           wbytes / 1e6, fbytes / 1e6, fbytes / wbytes);
    printf("  q4_k matvec : %.3f ms  -> %.2f GB/s effective\n", ms_q, wbytes / (ms_q * 1e6));
    printf("  fp32 matvec : %.3f ms  -> %.2f GB/s effective\n", ms_f, fbytes / (ms_f * 1e6));
    printf("  speedup     : %.2fx\n", ms_f / ms_q);
    printf("  q4_k checksum: %.3f\n", cs);

    free(hW); free(x); free(out);
    oc_free(dW); oc_free(dx); oc_free(dy); oc_free(dWf);
    return 0;
}
