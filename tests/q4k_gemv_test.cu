// GPU Q4_K matvec vs a CPU reference that uses the SAME decoder.
// Checks the kernel (nibble order, sub-block indexing, reduction), while
// tests/q4k_oracle.c independently checks the decoder itself against ggml.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#include "ocquant.h"

extern "C" int oc_q4k_matvec(const void *W, const float *x, float *y,
                             int rows, int nb, int threads);

static uint32_t s = 0xC0FFEEu;
static uint32_t rnd(void) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
static float frnd(void) { return ((int)(rnd() % 2001) - 1000) / 1000.0f; }

int main(void) {
    const int rows = 8, nb = 4, cols = nb * OC_QK_K;
    const size_t nblk = (size_t)rows * nb;

    oc_q4k_block *hW = (oc_q4k_block *)malloc(nblk * sizeof(oc_q4k_block));
    for (size_t i = 0; i < nblk; i++) {
        hW[i].d    = (uint16_t)(0x2c00 + (rnd() % 0x300));  // small positive f16 scales
        hW[i].dmin = (uint16_t)(0x2400 + (rnd() % 0x200));
        for (int j = 0; j < 12; j++)  hW[i].scales[j] = (uint8_t)(rnd() & 0xFF);
        for (int j = 0; j < 128; j++) hW[i].qs[j]     = (uint8_t)(rnd() & 0xFF);
    }
    float *x = (float *)malloc(cols * sizeof(float));
    for (int i = 0; i < cols; i++) x[i] = frnd();

    // ---- CPU reference (double accumulation) ----
    double *ref = (double *)calloc(rows, sizeof(double));
    float *tmp = (float *)malloc(OC_QK_K * sizeof(float));
    for (int r = 0; r < rows; r++) {
        for (int b = 0; b < nb; b++) {
            oc_q4k_dequant(&hW[r * nb + b], tmp);
            for (int i = 0; i < OC_QK_K; i++) ref[r] += (double)tmp[i] * (double)x[b * OC_QK_K + i];
        }
    }

    // ---- GPU ----
    oc_q4k_block *dW = NULL; float *dx = NULL, *dy = NULL;
    cudaMalloc(&dW, nblk * sizeof(oc_q4k_block));
    cudaMalloc(&dx, cols * sizeof(float));
    cudaMalloc(&dy, rows * sizeof(float));
    cudaMemcpy(dW, hW, nblk * sizeof(oc_q4k_block), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x, cols * sizeof(float), cudaMemcpyHostToDevice);
    int rc = oc_q4k_matvec(dW, dx, dy, rows, nb, 256);
    float *got = (float *)malloc(rows * sizeof(float));
    cudaMemcpy(got, dy, rows * sizeof(float), cudaMemcpyDeviceToHost);

    int bad = 0;
    double worst = 0.0;
    for (int r = 0; r < rows; r++) {
        double denom = fabs(ref[r]) > 1e-12 ? fabs(ref[r]) : 1.0;
        double err = fabs((double)got[r] - ref[r]) / denom;
        if (err > worst) worst = err;
        if (err > 1e-5) { bad++; printf("  row %d: gpu %.8f  ref %.8f  rel %.3e\n", r, got[r], ref[r], err); }
    }
    printf("  rows=%d cols=%d blocks=%zu\n", rows, cols, nblk);
    printf("  gpu[0]=%.8f  cpu[0]=%.8f\n", got[0], ref[0]);
    printf("  worst relative error: %.3e\n", worst);
    printf("\nRESULT: %s\n", (rc == 0 && bad == 0) ? "PASS (Q4_K matvec matches CPU reference)" : "FAIL");

    free(hW); free(x); free(ref); free(tmp); free(got);
    cudaFree(dW); cudaFree(dx); cudaFree(dy);
    return bad == 0 && rc == 0 ? 0 : 1;
}
