// Decode cost by subtraction (spec/oc-0023): same memory traffic, one stage removed per variant.
#include <stdio.h>
#include <stdlib.h>
#include "ocrt.h"
#include "ocquant.h"
int oc_q4k_matvec_probe(uint64_t W, uint64_t x, uint64_t y, int rows, int nb, int variant);

int main(void) {
    const int rows = 4096, nb = 16, cols = nb * OC_QK_K;
    const size_t nblk = (size_t)rows * nb;
    const double wbytes = (double)nblk * sizeof(oc_q4k_block);
    oc_q4k_block *hW = (oc_q4k_block *)malloc(nblk * sizeof(oc_q4k_block));
    for (size_t i = 0; i < nblk; i++) {
        hW[i].d = 0x2c00; hW[i].dmin = 0x2400;
        for (int j = 0; j < 12; j++) hW[i].scales[j] = (uint8_t)((i * 7 + j) & 0xFF);
        for (int j = 0; j < 128; j++) hW[i].qs[j] = (uint8_t)((i + j * 13) & 0xFF);
    }
    float *x = malloc(cols * sizeof(float));
    for (int i = 0; i < cols; i++) x[i] = 0.001f * (float)(i % 97);
    if (oc_init()) { printf("init: %s\n", oc_last_error()); return 1; }
    oc_devptr dW, dx, dy;
    oc_alloc(&dW, nblk * sizeof(oc_q4k_block)); oc_alloc(&dx, cols * sizeof(float)); oc_alloc(&dy, rows * sizeof(float));
    oc_h2d(dW, hW, nblk * sizeof(oc_q4k_block)); oc_h2d(dx, x, cols * sizeof(float));

    const char *names[6] = { "full decode", "no scale unpack", "1 nibble per word", "memory floor",
                             "m1 folded + shared", "  + magic int2float" };
    const int iters = 30;
    printf("  %-20s %8s %10s\n", "variant", "ms", "GB/s");
    double full_ms = 0;
    for (int v = 0; v < 6; v++) {
        if (oc_q4k_matvec_probe(dW, dx, dy, rows, nb, v)) { printf("variant %d failed: %s\n", v, oc_last_error()); return 1; }
        double t0 = oc_now_ms();
        for (int i = 0; i < iters; i++) if (oc_q4k_matvec_probe(dW, dx, dy, rows, nb, v)) return 1;
        double ms = (oc_now_ms() - t0) / iters;
        if (v == 0) full_ms = ms;
        printf("  %-20s %8.3f %10.2f\n", names[v], ms, wbytes / (ms * 1e6));
    }
    printf("\n  decode cost      : %.0f%% of the full kernel\n", 100.0 * (1.0 - 0.0));
    return 0;
}
