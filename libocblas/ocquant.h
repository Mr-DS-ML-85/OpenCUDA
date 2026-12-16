// Q4_K dequantisation — written from spec/oc-0004-q4k-format.md.
// Host and device share this code, so the CPU path is the reference the GPU path is checked against.
#pragma once
#include <stdint.h>

#ifdef __CUDACC__
#define OC_HD __host__ __device__
#else
#define OC_HD
#endif

#define OC_QK_K 256
#define OC_Q4K_BLOCK_BYTES 144

typedef struct {
    uint16_t d;             // f16 super-block scale for the quantised weights
    uint16_t dmin;          // f16 super-block scale for the quantised offsets
    uint8_t  scales[12];    // 8 pairs of 6-bit (scale, min)
    uint8_t  qs[128];       // 256 nibbles
} oc_q4k_block;

static_assert(sizeof(oc_q4k_block) == OC_Q4K_BLOCK_BYTES, "q4_K block must be 144 bytes");

// IEEE half -> float, without any dependency.
static inline OC_HD float oc_fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;                                  // signed zero
        } else {
            // subnormal half: renormalise into a normal float
            int e = -1;
            do { mant <<= 1; e++; } while ((mant & 0x400) == 0);
            mant &= 0x3FF;
            bits = sign | ((uint32_t)(127 - 15 - e) << 23) | (mant << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (mant << 13);          // inf / nan
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    __builtin_memcpy(&f, &bits, 4);
    return f;
}

// Unpack the 6-bit scale/min pair for sub-block j (0..7). See spec §2.
static inline OC_HD void oc_q4k_scale_min(const oc_q4k_block *b, int j, int *sc, int *mn) {
    const uint8_t *k = b->scales;
    if (j < 4) {
        *sc = k[j] & 0x3F;
        *mn = k[j + 4] & 0x3F;
    } else {
        *sc = (k[j + 4] & 0x0F) | ((k[j - 4] >> 6) << 4);
        *mn = (k[j + 4] >> 4)   | ((k[j]     >> 6) << 4);
    }
}

// Dequantise one 256-weight block into y[0..255].
static inline OC_HD void oc_q4k_dequant(const oc_q4k_block *b, float *y) {
    const float d    = oc_fp16_to_fp32(b->d);
    const float dmin = oc_fp16_to_fp32(b->dmin);
    for (int j = 0; j < 8; j++) {
        int sc, mn;
        oc_q4k_scale_min(b, j, &sc, &mn);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)mn;
        const uint8_t *q = b->qs + 32 * (j / 2);           // two sub-blocks share 32 bytes
        float *out = y + 32 * j;
        if ((j & 1) == 0) {
            for (int l = 0; l < 32; l++) out[l] = d1 * (float)(q[l] & 0x0F) - m1;   // low nibbles
        } else {
            for (int l = 0; l < 32; l++) out[l] = d1 * (float)(q[l] >> 4)   - m1;   // high nibbles
        }
    }
}

// ---- q8_1 activations for the dp4a path (spec/oc-0023) ----
// llama.cpp quantises the activation vector once per token and reuses it across every matrix in the layer.
// The same shape here: quantise x, then run as many matvecs as you like against the quantised form.
typedef struct { float d; int s; unsigned int qs[8]; } oc_q8_1;   // 32 int8 + scale + their sum
