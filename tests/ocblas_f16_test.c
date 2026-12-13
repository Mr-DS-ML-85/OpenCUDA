// Half-precision-input GEMM through cublasGemmEx (oc_gemm_hh/_fh/_hf):
// A/B may be f16, accumulation and C are f32. Exact dyadic test values, so the
// CPU reference is exact in f32 and any error above 1e-4 is a real defect.
// Also asserts bf16 is still refused, not silently computed.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "ocabi.h"
#include "ocrt.h"

static int fails;
static void chk(int cond, const char *what) {
    printf("  %-44s %s\n", what, cond ? "ok" : "FAIL");
    if (!cond) fails++;
}

// IEEE 754 binary16 encode (round-to-nearest-even) and decode, written here
// from the format definition. Test values are exactly representable, so the
// encode is lossless for them; the decode is the reference the GPU must match.
static uint16_t f32_to_f16(float x) {
    uint32_t bits;
    memcpy(&bits, &x, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    int exp = (int)((bits >> 23) & 0xff) - 112;      // rebias 127 -> 15
    uint32_t frac = bits & 0x7fffffu;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u | (frac ? 0x200u : 0));
    if (exp <= 0) {                                  // subnormal or zero
        if (exp < -10) return (uint16_t)sign;
        frac |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half = frac >> shift;
        uint32_t rem = frac & ((1u << shift) - 1);
        uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half & 1))) half++;
        return (uint16_t)(sign | half);
    }
    uint32_t half = sign | ((uint32_t)exp << 10) | (frac >> 13);
    uint32_t rem = frac & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1))) half++;
    return (uint16_t)half;
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (h & 0x8000u) ? 0x80000000u : 0;
    int exp = (h >> 10) & 0x1f;
    uint32_t frac = h & 0x3ffu;
    uint32_t bits;
    if (exp == 31) bits = sign | 0x7fc00000u | (frac << 13);
    else if (exp == 0) {
        if (!frac) { bits = sign; }
        else {  // subnormal: normalise
            exp = -14;
            while (!(frac & 0x400u)) { frac <<= 1; exp--; }
            frac &= 0x3ffu;
            bits = sign | ((uint32_t)(exp + 127) << 23) | (frac << 13);
        }
    } else bits = sign | ((uint32_t)(exp - 15 + 127) << 23) | (frac << 13);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static void run_case(cublasHandle_t h, int m, int n, int k, int a16, int b16, const char *name) {
    printf("case %s m=%d n=%d k=%d:\n", name, m, n, k);
    const size_t aN = (size_t)m * k, bN = (size_t)k * n, cN = (size_t)m * n;

    float *hAf = malloc(aN * 4), *hBf = malloc(bN * 4);
    float *hC0 = malloc(cN * 4), *hC = malloc(cN * 4), *ref = malloc(cN * 4);
    uint16_t *hAh = malloc(aN * 2), *hBh = malloc(bN * 2);
    for (size_t i = 0; i < aN; i++) { hAf[i] = (float)((int)(i % 13) - 6) * 0.5f; hAh[i] = f32_to_f16(hAf[i]); }
    for (size_t i = 0; i < bN; i++) { hBf[i] = (float)((int)(i % 7) - 3) * 0.25f; hBh[i] = f32_to_f16(hBf[i]); }
    for (size_t i = 0; i < cN; i++) hC0[i] = (float)((int)(i % 5) - 2) * 0.125f;

    const float alpha = 1.5f, beta = 0.25f;
    for (int c = 0; c < n; c++)
        for (int r = 0; r < m; r++) {
            float s = 0;
            for (int t = 0; t < k; t++) {
                float av = a16 ? f16_to_f32(hAh[r + t * m]) : hAf[r + t * m];
                float bv = b16 ? f16_to_f32(hBh[t + c * k]) : hBf[t + c * k];
                s += av * bv;
            }
            ref[r + c * m] = alpha * s + beta * hC0[r + c * m];
        }

    oc_devptr dA, dB, dC;
    oc_alloc(&dA, (a16 ? aN * 2 : aN * 4));
    oc_alloc(&dB, (b16 ? bN * 2 : bN * 4));
    oc_alloc(&dC, cN * 4);
    oc_h2d(dA, a16 ? (void *)hAh : (void *)hAf, a16 ? aN * 2 : aN * 4);
    oc_h2d(dB, b16 ? (void *)hBh : (void *)hBf, b16 ? bN * 2 : bN * 4);
    oc_h2d(dC, hC0, cN * 4);

    cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
                                     (const void *)(uintptr_t)dA, a16 ? CUDA_R_16F : CUDA_R_32F, m,
                                     (const void *)(uintptr_t)dB, b16 ? CUDA_R_16F : CUDA_R_32F, k,
                                     &beta, (void *)(uintptr_t)dC, CUDA_R_32F, m,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    chk(st == CUBLAS_STATUS_SUCCESS, "cublasGemmEx status");
    oc_d2h(hC, dC, cN * 4);

    double worst = 0;
    int shown = 0;
    for (size_t i = 0; i < cN; i++) {
        double d = fabs((double)hC[i] - (double)ref[i]);
        if (d > worst) worst = d;
        if (d > 1e-4 && shown < 6) {
            printf("    mismatch r=%zu c=%zu got %.4f want %.4f\n", i % (size_t)m, i / (size_t)m, hC[i], ref[i]);
            shown++;
        }
    }
    printf("    worst abs error %.3e\n", worst);
    chk(worst < 1e-4, "matches f32 CPU reference");

    free(hAf); free(hBf); free(hC0); free(hC); free(ref); free(hAh); free(hBh);
    oc_free(dA); oc_free(dB); oc_free(dC);
}

int main(void) {
    printf("implementation : %s\n", ocblas_version());
    cublasHandle_t h;
    chk(cublasCreate(&h) == CUBLAS_STATUS_SUCCESS, "cublasCreate");

    run_case(h, 64, 48, 32, 1, 1, "hh");
    run_case(h, 64, 48, 32, 0, 1, "fh");
    run_case(h, 64, 48, 32, 1, 0, "hf");
    run_case(h, 37, 29, 17, 1, 1, "hh odd-shape");

    // bf16 has no kernel: must be refused, never computed through the f16 path.
    {
        float alpha = 1.f, beta = 0.f;
        uint16_t dummy[16] = {0};
        oc_devptr dA, dB, dC;
        oc_alloc(&dA, sizeof dummy); oc_alloc(&dB, sizeof dummy); oc_alloc(&dC, sizeof dummy);
        cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, &alpha,
                                         (const void *)(uintptr_t)dA, CUDA_R_16BF, 4,
                                         (const void *)(uintptr_t)dB, CUDA_R_16BF, 4,
                                         &beta, (void *)(uintptr_t)dC, CUDA_R_32F, 4,
                                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        chk(st == CUBLAS_STATUS_NOT_SUPPORTED, "bf16 refused NOT_SUPPORTED");
        oc_free(dA); oc_free(dB); oc_free(dC);
    }

    chk(cublasDestroy(h) == CUBLAS_STATUS_SUCCESS, "cublasDestroy");
    printf("\nRESULT: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
