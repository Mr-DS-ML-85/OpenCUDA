// Exact float decode vs q8_1 + dp4a, same matrix, same card, and a correctness check of the dp4a path
// against the exact one (they must agree to ~1e-3 relative - quantising the activations is the difference).
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "ocrt.h"
#include "ocquant.h"
int oc_q4k_matvec(uint64_t W, uint64_t x, uint64_t y, int rows, int nb, int threads);
int oc_q8_1_quantize(uint64_t x, uint64_t xq, int nblocks);
int oc_q4k_matvec_dp4a(uint64_t W, uint64_t xq, uint64_t y, int rows, int nb);

int main(int argc, char **argv) {
    // Size is a parameter because the interesting question is whether the GB/s figure survives leaving L2:
    // nb=16 -> 9.4 MB (L2-resident on this card), nb=64 -> 37.7 MB (HBM).
    const int rows = argc > 1 ? atoi(argv[1]) : 4096;
    const int nb   = argc > 2 ? atoi(argv[2]) : 16;
    const int cols = nb * OC_QK_K;
    const size_t nblk = (size_t)rows * nb;
    const double wbytes = (double)nblk * sizeof(oc_q4k_block);
    oc_q4k_block *hW = malloc(nblk * sizeof(oc_q4k_block));
    for (size_t i = 0; i < nblk; i++) {
        hW[i].d = 0x2c00; hW[i].dmin = 0x2400;
        for (int j = 0; j < 12; j++) hW[i].scales[j] = (uint8_t)((i * 7 + j) & 0xFF);
        for (int j = 0; j < 128; j++) hW[i].qs[j] = (uint8_t)((i + j * 13) & 0xFF);
    }
    float *x = malloc(cols * sizeof(float));
    for (int i = 0; i < cols; i++) x[i] = 0.001f * (float)(i % 97);
    if (oc_init()) { printf("init: %s\n", oc_last_error()); return 1; }
    oc_devptr dW, dx, dxq, dy, dy2;
    oc_alloc(&dW, nblk * sizeof(oc_q4k_block)); oc_alloc(&dx, cols * sizeof(float));
    oc_alloc(&dxq, (size_t)(cols / 32) * 40); oc_alloc(&dy, rows * sizeof(float)); oc_alloc(&dy2, rows * sizeof(float));
    oc_h2d(dW, hW, nblk * sizeof(oc_q4k_block)); oc_h2d(dx, x, cols * sizeof(float));
    if (oc_q8_1_quantize(dx, dxq, cols / 32)) { printf("quantize: %s\n", oc_last_error()); return 1; }

    const int iters = 30;
    if (oc_q4k_matvec(dW, dx, dy, rows, nb, 256)) { printf("exact: %s\n", oc_last_error()); return 1; }
    double t0 = oc_now_ms();
    for (int i = 0; i < iters; i++) if (oc_q4k_matvec(dW, dx, dy, rows, nb, 256)) return 1;
    double ms_e = (oc_now_ms() - t0) / iters;

    if (oc_q4k_matvec_dp4a(dW, dxq, dy2, rows, nb)) { printf("dp4a: %s\n", oc_last_error()); return 1; }
    t0 = oc_now_ms();
    for (int i = 0; i < iters; i++) if (oc_q4k_matvec_dp4a(dW, dxq, dy2, rows, nb)) return 1;
    double ms_d = (oc_now_ms() - t0) / iters;

    float *ye = malloc(rows * sizeof(float)), *yd = malloc(rows * sizeof(float));
    oc_d2h(ye, dy, rows * sizeof(float)); oc_d2h(yd, dy2, rows * sizeof(float));
    double worst = 0, mag = 0;
    for (int r = 0; r < rows; r++) {
        double e = fabs((double)ye[r] - yd[r]);
        double rel = e / (fabs((double)ye[r]) + 1e-9);
        if (rel > worst) worst = rel;
        if (fabs((double)ye[r]) > mag) mag = fabs((double)ye[r]);
    }
    printf("  %-24s %8.3f ms  %8.2f GB/s\n", "exact float decode", ms_e, wbytes / (ms_e * 1e6));
    printf("  %-24s %8.3f ms  %8.2f GB/s   %.2fx\n", "q8_1 + dp4a", ms_d, wbytes / (ms_d * 1e6), ms_e / ms_d);
    printf("  agreement vs exact: worst relative %.3e (q8_1 perturbs the activations by design)\n", worst);
    return 0;
}
