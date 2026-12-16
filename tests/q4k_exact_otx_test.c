// Exact (float) Q4_K matvec: our .otx kernel against the nvcc reference, same data, same expression order.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "ocrt.h"
#include "ocquant.h"

int main(int argc, char **argv) {
    if (argc < 2) { printf("usage: %s <ptx>\n", argv[0]); return 1; }
    if (oc_init()) { printf("init: %s\n", oc_last_error()); return 1; }
    const int rows = (argc > 2) ? atoi(argv[2]) : 4096;
    const int nb   = (argc > 3) ? atoi(argv[3]) : 16;
    const int cols = nb * OC_QK_K;

    oc_q4k_block *hW = calloc((size_t)rows * nb, sizeof(oc_q4k_block));
    for (size_t i = 0; i < (size_t)rows * nb; i++) {
        hW[i].d = 0x2c00; hW[i].dmin = 0x2400;
        // scales MUST be set: left as calloc zeros, d1 and m1 are 0 and the whole product is zero, which
        // reads exactly like a broken kernel. This cost one debugging round.
        for (int j = 0; j < 12; j++)  hW[i].scales[j] = (uint8_t)((i * 3 + j * 17) & 0xFF);
        for (int j = 0; j < 128; j++) hW[i].qs[j] = (uint8_t)((i * 7 + j * 13) & 0xFF);
    }
    float *x = calloc(cols, 4);
    for (int i = 0; i < cols; i++) x[i] = (float)((i * 37 % 101) - 50) / 64.0f;

    oc_devptr dW, dx, y_otx;
    if (oc_alloc(&dW, (size_t)rows * nb * 144) || oc_alloc(&dx, cols * 4) ||
        oc_alloc(&y_otx, rows * 4)) {
        printf("alloc: %s\n", oc_last_error()); return 1;
    }
    oc_h2d(dW, hW, (size_t)rows * nb * 144);
    oc_h2d(dx, x, cols * 4);

    // Reference: the CPU dequantiser in ocquant.h, our own code, double precision. No NVIDIA toolchain and
    // no GPU kernel is involved, so an agreement here is not a kernel compared with itself.
    double *ref = calloc((size_t)rows, sizeof(double));
    float *tmp = malloc(OC_QK_K * sizeof(float));
    for (int r = 0; r < rows; r++) {
        for (int b = 0; b < nb; b++) {
            oc_q4k_dequant(&hW[r * nb + b], tmp);
            for (int i = 0; i < OC_QK_K; i++) ref[r] += (double)tmp[i] * (double)x[b * OC_QK_K + i];
        }
    }
    free(tmp);

    FILE *f = fopen(argv[1], "rb");
    if (!f) { printf("open %s failed\n", argv[1]); return 1; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *ptx = malloc((size_t)n + 1);
    if (fread(ptx, 1, (size_t)n, f) != (size_t)n) return 1;
    ptx[n] = 0; fclose(f);
    oc_module *m = oc_module_load(ptx, (size_t)n);
    if (!m) { printf("module load: %s\n", oc_last_error()); return 1; }
    void *fn = oc_module_fn(m, "oc_q4k_matvec_exact_otx");
    if (!fn) { printf("entry missing\n"); return 1; }
    int ri = rows, nbi = nb;
    void *args[] = { &dW, &dx, &y_otx, &ri, &nbi };
    if (oc_run(fn, (unsigned)((rows + 7) / 8), 256u, 0, args)) { printf("run: %s\n", oc_last_error()); return 1; }
    if (oc_sync()) { printf("sync: %s\n", oc_last_error()); return 1; }

    float *b = malloc(rows * 4);

    if (oc_d2h(b, y_otx, rows * 4)) { printf("d2h otx: %s\n", oc_last_error()); return 1; }

    // A comparison of two zero arrays is not a comparison: require real magnitudes first.
    double mag = 0;
    for (int i = 0; i < rows; i++) mag += fabs(ref[i]);
    if (mag < 1.0) { printf("REFUSED: reference is ~zero (|sum| = %g)\n", mag); return 2; }

    int bad = 0; double worst = 0;
    for (int i = 0; i < rows; i++) {
        const double d = fabs((double)b[i] - ref[i]);
        const double rel = d / (fabs(ref[i]) + 1e-12);
        if (rel > worst) worst = rel;
        if (rel > 1e-5) bad++;
    }
    printf("  exact .otx vs CPU oracle (rows=%d nb=%d): %d of %d rows differ by >1e-5, worst relative %.3e\n", rows, nb, bad, rows, worst);
    printf("  cpu[0]=%.6f  otx[0]=%.6f   cpu[1000]=%.6f  otx[1000]=%.6f\n",
           ref[0], b[0], ref[1000], b[1000]);

    const int iters = 20;
    double t0 = oc_now_ms();
    for (int i = 0; i < iters; i++) oc_run(fn, (unsigned)((rows + 7) / 8), 256u, 0, args);
    oc_sync();
    const double ms = (oc_now_ms() - t0) / iters;
    const double wbytes = (double)rows * nb * 144;
    printf("  .otx   : %.3f ms  %.1f GB/s\n", ms, wbytes / (ms * 1e6));
    printf("%s\n", bad == 0 ? "PASS" : "FAIL");
    return bad != 0;
}
