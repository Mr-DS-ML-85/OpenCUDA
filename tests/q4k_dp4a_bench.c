// Exact float decode vs q8_1 + dp4a, same matrix, same card, and a correctness check of the dp4a path
// against the exact one (they must agree to ~1e-3 relative - quantising the activations is the difference).
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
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

    /* Two clocks, deliberately both: the DEVICE figure is the one that describes the kernel, and the HOST figure is
     * what a caller actually waits. Reporting only the host figure was a limit for one turn; reporting only the
     * device figure would hide the launch cost. The difference between them IS the launch overhead. */
    const int iters = 50;
    double ms_e, ms_d, host_e, host_d;
    if (oc_q4k_matvec(dW, dx, dy, rows, nb, 256)) { printf("exact: %s\n", oc_last_error()); return 1; }
    if (oc_ev_available()) {
        double h0 = oc_now_ms();
        oc_ev_start();
        for (int i = 0; i < iters; i++) if (oc_q4k_matvec(dW, dx, dy, rows, nb, 256)) return 1;
        oc_ev_stop();
        host_e = (oc_now_ms() - h0) / iters;
        ms_e = oc_ev_ms() / iters;
    } else {
        double t0 = oc_now_ms();
        for (int i = 0; i < iters; i++) if (oc_q4k_matvec(dW, dx, dy, rows, nb, 256)) return 1;
        ms_e = (oc_now_ms() - t0) / iters;
        host_e = ms_e;
    }

    if (oc_q4k_matvec_dp4a(dW, dxq, dy2, rows, nb)) { printf("dp4a: %s\n", oc_last_error()); return 1; }
    if (oc_ev_available()) {
        double h0 = oc_now_ms();
        oc_ev_start();
        for (int i = 0; i < iters; i++) if (oc_q4k_matvec_dp4a(dW, dxq, dy2, rows, nb)) return 1;
        oc_ev_stop();
        host_d = (oc_now_ms() - h0) / iters;
        ms_d = oc_ev_ms() / iters;
    } else {
        double t0 = oc_now_ms();
        for (int i = 0; i < iters; i++) if (oc_q4k_matvec_dp4a(dW, dxq, dy2, rows, nb)) return 1;
        ms_d = (oc_now_ms() - t0) / iters;
        host_d = ms_d;
    }

    /* --pair <nb2> : measure two working-set sizes in ONE process, alternating, so both see the same card state.
     * Measuring them in separate processes was the reason the two figures drifted apart by more than 10 %: the
     * comparison was unpaired, so a single hiccup landed on only one side of it. The quantity that matters here is
     * the RATIO between the two regimes, and pairing is what makes that ratio meaningful. */
    if (argc > 3 && strcmp(argv[3], "--pair") == 0 && argc > 4) {
        const int nb2 = atoi(argv[4]);
        const size_t nblk2 = (size_t)rows * nb2;
        const double wb1 = wbytes, wb2 = (double)nblk2 * sizeof(oc_q4k_block);
        oc_devptr dW2, dx2, dxq2, dy3;
        oc_alloc(&dW2, nblk2 * sizeof(oc_q4k_block)); oc_alloc(&dx2, nb2 * OC_QK_K * sizeof(float));
        oc_alloc(&dxq2, (size_t)(nb2 * OC_QK_K / 32) * 40); oc_alloc(&dy3, rows * sizeof(float));
        oc_q4k_block *hW2 = malloc(nblk2 * sizeof(oc_q4k_block));
        memcpy(hW2, hW, (nblk2 < nblk ? nblk2 : nblk) * sizeof(oc_q4k_block));
        for (size_t i = nblk; i < nblk2; i++) { hW2[i] = hW[i % nblk]; }
        float *x2 = malloc(nb2 * OC_QK_K * sizeof(float));
        for (int i = 0; i < nb2 * OC_QK_K; i++) x2[i] = x[i % cols];
        oc_h2d(dW2, hW2, nblk2 * sizeof(oc_q4k_block)); oc_h2d(dx2, x2, nb2 * OC_QK_K * sizeof(float));
        if (oc_q8_1_quantize(dx2, dxq2, nb2)) { printf("quantize2: %s\n", oc_last_error()); return 1; }
        const int rounds = 5, per = 10;
        printf("  paired measurement: nb=%d (%.1f MB) vs nb=%d (%.1f MB), %d rounds x %d iterations, DEVICE clock\n",
               nb, wb1 / 1e6, nb2, wb2 / 1e6, rounds, per);
        for (int r = 0; r < rounds; r++) {
            oc_ev_start();
            for (int i = 0; i < per; i++) if (oc_q4k_matvec_dp4a(dW, dxq, dy2, rows, nb)) return 1;
            oc_ev_stop();
            double ms1 = oc_ev_ms() / per;
            oc_ev_start();
            for (int i = 0; i < per; i++) if (oc_q4k_matvec_dp4a(dW2, dxq2, dy3, rows, nb2)) return 1;
            oc_ev_stop();
            double ms2 = oc_ev_ms() / per;
            printf("  pair %5.1f GB/s %5.1f GB/s  ratio %.3f\n", wb1 / (ms1 * 1e6), wb2 / (ms2 * 1e6),
                   (wb1 / ms1) / (wb2 / ms2));
        }
        return 0;
    }

    float *ye = malloc(rows * sizeof(float)), *yd = malloc(rows * sizeof(float));
    oc_d2h(ye, dy, rows * sizeof(float)); oc_d2h(yd, dy2, rows * sizeof(float));
    double worst = 0, mag = 0;
    for (int r = 0; r < rows; r++) {
        double e = fabs((double)ye[r] - yd[r]);
        double rel = e / (fabs((double)ye[r]) + 1e-9);
        if (rel > worst) worst = rel;
        if (fabs((double)ye[r]) > mag) mag = fabs((double)ye[r]);
    }
    printf("  clock: %s, %d iterations\n",
           oc_ev_available() ? "DEVICE (cuEvent pair recorded in stream)" : "HOST (no driver event entry points)", iters);
    printf("  %-24s %8.3f ms  %8.2f GB/s   (host-side %.3f ms/iter)\n", "exact float decode", ms_e,
           wbytes / (ms_e * 1e6), host_e);
    printf("  %-24s %8.3f ms  %8.2f GB/s   %.2fx   (host-side %.3f ms/iter)\n", "q8_1 + dp4a", ms_d,
           wbytes / (ms_d * 1e6), ms_e / ms_d, host_d);
    if (oc_ev_available())
        printf("  launch overhead, host minus device: %.3f ms/iter (occlusion the host clock used to hide)\n",
               host_d - ms_d);
    printf("  agreement vs exact: worst relative %.3e (q8_1 perturbs the activations by design)\n", worst);
    return 0;
}
