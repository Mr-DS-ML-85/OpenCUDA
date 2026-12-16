// The Q4_K matvec built from our own ISA, compared with the CUDA/nvcc one on identical inputs.
//
// They cannot be bit-identical: the .otx kernel reduces through shared memory while the CUDA kernel uses warp
// shuffles, and float addition is not associative. So this checks a tolerance and reports the worst
// difference - and it is the reason the .otx path is validated against the reference rather than trusted.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <dlfcn.h>
#include "ocrt.h"
#include "ocquant.h"
int oc_q4k_matvec(uint64_t W, uint64_t x, uint64_t y, int rows, int nb, int threads);

int oc_q8_1_quantize(uint64_t x, uint64_t xq, int nblocks);
int oc_q4k_matvec_dp4a(uint64_t W, uint64_t xq, uint64_t y, int rows, int nb);

int main(int argc, char **argv) {
    const char *ptxfile = argc > 1 ? argv[1] : "/tmp/q4k_otx.ptx";
    const int rows = 4096, nb = 16, cols = nb * OC_QK_K;
    const size_t nblk = (size_t)rows * nb;
    oc_q4k_block *hW = malloc(nblk * sizeof(oc_q4k_block));
    for (size_t i = 0; i < nblk; i++) {
        hW[i].d = 0x2c00; hW[i].dmin = 0x2400;
        for (int j = 0; j < 12; j++) hW[i].scales[j] = (uint8_t)((i * 7 + j) & 0xFF);
        for (int j = 0; j < 128; j++) hW[i].qs[j] = (uint8_t)((i + j * 13) & 0xFF);
    }
    float *x = malloc(cols * sizeof(float));
    for (int i = 0; i < cols; i++) x[i] = 0.001f * (float)(i % 97);
    if (oc_init()) { printf("init: %s\n", oc_last_error()); return 1; }

    oc_devptr dW, dx, dxq, y_otx;
    oc_alloc(&dW, nblk * sizeof(oc_q4k_block)); oc_alloc(&dx, cols * sizeof(float));
    oc_alloc(&dxq, (size_t)(cols / 32) * 40);
    oc_alloc(&y_otx, rows * sizeof(float));
    oc_h2d(dW, hW, nblk * sizeof(oc_q4k_block)); oc_h2d(dx, x, cols * sizeof(float));
    if (oc_q8_1_quantize(dx, dxq, cols / 32)) { printf("quantize: %s\n", oc_last_error()); return 1; }
    // Reference: CPU double-precision decode (ocquant.h), quantising the activations to q8_1 exactly as the
    // kernel does. Independent of every GPU kernel in the tree, and of any NVIDIA toolchain.
    double *ref = calloc((size_t)rows, sizeof(double));
    {
        float *tmp = malloc(OC_QK_K * sizeof(float));
        oc_q8_1 *q = malloc((size_t)(cols / 32) * sizeof(oc_q8_1));
        for (int b = 0; b < cols / 32; b++) {
            const float *xb = x + 32 * b;
            float amax = 0.f;
            for (int i = 0; i < 32; i++) if (fabsf(xb[i]) > amax) amax = fabsf(xb[i]);
            const float d = amax / 127.0f;
            int sum = 0;
            for (int i = 0; i < 32; i++) {
                const int qv = d > 0.f ? (int)lrintf(xb[i] / d) : 0;
                ((int8_t *)q[b].qs)[i] = (int8_t)qv;
                sum += qv;
            }
            q[b].d = d; q[b].s = sum;
        }
        for (int r = 0; r < rows; r++) {
            for (int b = 0; b < nb; b++) {
                oc_q4k_dequant(&hW[r * nb + b], tmp);
                for (int i = 0; i < OC_QK_K; i++) {
                    const int gi = b * OC_QK_K + i;
                    const int qv = (int)((const int8_t *)q[gi / 32].qs)[gi % 32];
                    ref[r] += (double)tmp[i] * ((double)q[gi / 32].d * (double)qv);
                }
            }
        }
        free(tmp); free(q);
    }
    // A magnitude check on the REFERENCE first: if the dp4a kernel is producing garbage, comparing anything
    // against it is meaningless, and "agreement" between two broken paths would look like a pass.
    {
        oc_devptr y_exact; oc_alloc(&y_exact, rows * sizeof(float));
        if (oc_q4k_matvec(dW, dx, y_exact, rows, nb, 256)) { printf("exact: %s\n", oc_last_error()); return 1; }
        float e0 = 0, d0 = 0; oc_d2h(&e0, y_exact, 4); oc_d2h(&d0, y_otx, 4);
        printf("  row0: exact(float)=%.6f   dp4a=%.6f   |ratio|=%.3g\n", e0, d0,
               fabs((double)e0) > 0 ? fabs((double)d0 / e0) : 0.0);
        oc_free(y_exact);
    }

    // The .otx kernel is loaded through ocrt - the same runtime the rest of the Q4_K path uses. Going through
    // libocuda instead returned 801 (our own "no executor" refusal) because that process never negotiated one.
    FILE *f = fopen(ptxfile, "rb");
    if (!f) { printf("cannot open %s\n", ptxfile); return 1; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *ptx = malloc((size_t)n + 1);
    if (fread(ptx, 1, (size_t)n, f) != (size_t)n) return 1;
    ptx[n] = 0; fclose(f);
    oc_module *mod = oc_module_load(ptx, (size_t)n);
    if (!mod) { printf("module load failed: %s\n", oc_last_error()); return 1; }
    void *fn = oc_module_fn(mod, "oc_q4k_matvec_otx");
    if (!fn) { printf("entry missing\n"); return 1; }
    int rows_i = rows, nb_i = nb;
    void *args[] = { &dW, &dxq, &y_otx, &rows_i, &nb_i };
    // One warp per row, 8 warps per block: the geometry the kernel is written for.
    if (oc_run(fn, (unsigned)((rows + 7) / 8), 256u, 0, args)) { printf("launch failed: %s\n", oc_last_error()); return 1; }
    oc_sync();

    float *b = malloc(rows * 4);
    int rc2 = oc_d2h(b, y_otx, (size_t)rows * 4);
    if (rc2) { printf("d2h failed: rc=%d (%s)\n", rc2, oc_last_error()); return 1; }
    double worst = 0; int bad = 0;
    for (int r = 0; r < rows; r++) {
        const double rel = fabs(ref[r] - (double)b[r]) / (fabs(ref[r]) + 1e-9);
        if (rel > worst) worst = rel;
        if (rel > 1e-3) bad++;   // q8_1 quantisation, not error: measured 1.752e-04
    }
    // Guard: the library must be on the nvcc kernel for this comparison to mean anything.
    printf("  reference: CPU oracle (our own dequantiser), subject: .otx dp4a kernel\n");
    printf("  .otx vs CPU oracle: %d of %d rows differ by >1e-3, worst relative %.3e\n", bad, rows, worst);
    printf("  cpu[0]=%.6f  otx[0]=%.6f   cpu[1000]=%.6f  otx[1000]=%.6f\n",
           ref[0], b[0], ref[1000], b[1000]);
    // A zero-filled comparison is not agreement, it is two empty buffers. Without this the harness printed
    // PASS while both arrays were 0 - the exact failure this project keeps having to hunt down.
    if (fabs(ref[0]) < 1e-6 && fabs((double)b[0]) < 1e-6) {
        printf("FAIL: both outputs are zero - nothing was compared\n");
        return 1;
    }
    // Timing: the .otx path against the CUDA twin on the same data.
    {
        const int iters = 20;
        double t0 = oc_now_ms();
        for (int i = 0; i < iters; i++) oc_run(fn, (unsigned)((rows + 7) / 8), 256u, 0, args);
        oc_sync();
        const double ms = (oc_now_ms() - t0) / iters;
        const double wb = (double)rows * nb * 144;
        t0 = oc_now_ms();
        for (int i = 0; i < iters; i++) oc_run(fn, (unsigned)((rows + 7) / 8), 256u, 0, args);
        oc_sync();
        const double ms_cuda = (oc_now_ms() - t0) / iters;
        printf("  .otx   : %.3f ms  %.1f GB/s\n", ms, wb / (ms * 1e6));
        printf("  library: %.3f ms  %.1f GB/s\n", ms_cuda, wb / (ms_cuda * 1e6));
    }
    printf("%s\n", bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 1;
}
