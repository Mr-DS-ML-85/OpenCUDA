// Q4_K matvec — DEVICE CODE ONLY.
//
// No includes from NVIDIA. __global__ and threadIdx are compiler builtins, not
// library types, so a kernel definition needs no header at all. This file is
// compiled to PTX by nvcc acting purely as an assembler (see tests/build_q4k.sh);
// the host side loads that PTX through our own runtime and never links libcudart.
//
// The entries are `extern "C"`: nvcc compiles this file as C++, and a mangled
// symbol name cannot be found by oc_module_fn(), which looks up a plain string.
//
// Written from spec/oc-0004-q4k-format.md; decoder verified bit-exactly against a
// black-box oracle, kernel verified against a CPU reference.
#include "ocquant.h"

extern "C" __global__ void oc_q4k_matvec_kernel(const oc_q4k_block *__restrict__ W,
                                     const float *__restrict__ x,
                                     float *__restrict__ y,
                                     int rows, int nb) {
    const int row = blockIdx.x;
    const oc_q4k_block *wr = W + (size_t)row * nb;
    const int tid = threadIdx.x;

    // Work is split into 16-weight chunks, not whole blocks. A 32-weight sub-block
    // spans two chunks, so with 16 blocks per row (4096 weights) there are 256
    // chunks — exactly one per thread. Splitting by block instead leaves 240 of 256
    // threads idle and was measured 2.3x slower.
    const int nchunk = nb * 16;
    float acc = 0.f;

    for (int c = tid; c < nchunk; c += blockDim.x) {
        const int b    = c >> 4;          // which 256-weight block
        const int h    = c & 15;          // which 16-weight chunk inside it
        const int j    = h >> 1;          // sub-block 0..7 (two chunks each)
        const int half = h & 1;           // first or second 16 weights of the sub-block
        // Two INDEPENDENT bit indices, which is easy to conflate:
        //   `half` picks the byte range inside the 64-weight window (words 0-3 or 4-7)
        //   `j&1`  picks which nibble of those bytes holds this sub-block's weights
        const int nib_hi = j & 1;
        const oc_q4k_block *blk = wr + b;

        int sc, mn;
        oc_q4k_scale_min(blk, j, &sc, &mn);
        const float d1 = oc_fp16_to_fp32(blk->d)    * (float)sc;
        const float m1 = oc_fp16_to_fp32(blk->dmin) * (float)mn;

        const uint32_t *q32 = (const uint32_t *)blk->qs + 8 * (j >> 1) + (half ? 4 : 0);
        const float *x0 = x + (size_t)b * OC_QK_K + 32 * j + (half ? 16 : 0);
        float p = 0.f;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint32_t v = q32[t];                    // 4 bytes = 4 weights
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t byte = (v >> (8 * u)) & 0xFFu;
                const int nib = nib_hi ? (int)(byte >> 4) : (int)(byte & 0x0Fu);
                p += (d1 * (float)nib - m1) * x0[4 * t + u];
            }
        }
        acc += p;
    }

    __shared__ float red[256];
    red[tid] = acc;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    if (tid == 0) y[row] = red[0];
}


// ---- one WARP per row, 8 rows per block (spec/oc-0023) ----
//
// The block-per-row version allocates 256 threads for 16 MACs each and then spends ~8 barriers on a shared
// tree reduction; measured 14 us per block and 3.9 GB/s on a 272 GB/s card. Here a warp owns a row, the
// reduction is five shuffles with no shared memory and no block-wide barrier, and the grid is 8x smaller.
// The decode body is IDENTICAL to the version verified bit-exactly against the CPU reference - only the
// chunk stride and the reduction changed.
extern "C" __global__ void oc_q4k_matvec_warp_kernel(const oc_q4k_block *__restrict__ W,
                                     const float *__restrict__ x,
                                     float *__restrict__ y,
                                     int rows, int nb) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const int nchunk = nb * 16;
    const oc_q4k_block *wr = W + (size_t)row * nb;
    float acc = 0.f;

    for (int c = lane; c < nchunk; c += 32) {
        const int b    = c >> 4;
        const int h    = c & 15;
        const int j    = h >> 1;
        const int half = h & 1;
        const int nib_hi = j & 1;
        const oc_q4k_block *blk = wr + b;

        int sc, mn;
        oc_q4k_scale_min(blk, j, &sc, &mn);
        const float d1 = oc_fp16_to_fp32(blk->d)    * (float)sc;
        const float m1 = oc_fp16_to_fp32(blk->dmin) * (float)mn;

        const uint32_t *q32 = (const uint32_t *)blk->qs + 8 * (j >> 1) + (half ? 4 : 0);
        const float *x0 = x + (size_t)b * OC_QK_K + 32 * j + (half ? 16 : 0);
        float p = 0.f;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint32_t v = q32[t];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t byte = (v >> (8 * u)) & 0xFFu;
                const int nib = nib_hi ? (int)(byte >> 4) : (int)(byte & 0x0Fu);
                p += (d1 * (float)nib - m1) * x0[4 * t + u];
            }
        }
        acc += p;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

// ---- PROBE: the same kernel with one stage removed at a time (spec/oc-0023) ----
//
// Guessing which part dominates has been wrong four times. This kernel exists so the decode can be measured
// BY SUBTRACTION instead: identical memory traffic, identical loop shape, one piece replaced.
//
//   variant 0  full decode (identical to the production kernel)
//   variant 1  scale/min forced to a constant     -> cost of oc_q4k_scale_min + fp16 conversion
//   variant 2  one nibble per 32-bit word instead of four -> cost of the nibble extraction
//   variant 3  no float decode at all, sum the raw bytes  -> pure memory floor
//   variant 4  the m1 term folded out: d1*sum(nib*x) - m1*sum(x), with sum(x) per chunk taken from shared
//   variant 5  variant 4 plus a magic-constant int->float (no I2F instruction)
//
// `variant` is uniform across the block, so the branch is free.
extern "C" __global__ void oc_q4k_matvec_probe_kernel(const oc_q4k_block *__restrict__ W,
                                     const float *__restrict__ x,
                                     float *__restrict__ y,
                                     int rows, int nb, int variant) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const int nchunk = nb * 16;
    const oc_q4k_block *wr = W + (size_t)row * nb;
    float acc = 0.f;

    // sum(x) per 16-weight chunk, computed ONCE per block because x is shared by all 8 rows. This is what
    // makes variant 4 cheap: the m1 term leaves the inner loop entirely. Max nchunk is nb*16 for nb<=16.
    __shared__ float sx[256];
    if (variant >= 4) {
        for (int c = threadIdx.x; c < nchunk && c < 256; c += blockDim.x) {
            const int b = c >> 4, h = c & 15, j = h >> 1, half = h & 1;
            const float *xx = x + (size_t)b * OC_QK_K + 32 * j + (half ? 16 : 0);
            float t = 0.f;
#pragma unroll
            for (int i = 0; i < 16; ++i) t += xx[i];
            sx[c] = t;
        }
        __syncthreads();
    }

    for (int c = lane; c < nchunk; c += 32) {
        const int b = c >> 4, h = c & 15, j = h >> 1, half = h & 1;
        const int nib_hi = j & 1;
        const oc_q4k_block *blk = wr + b;
        const uint32_t *q32 = (const uint32_t *)blk->qs + 8 * (j >> 1) + (half ? 4 : 0);
        const float *x0 = x + (size_t)b * OC_QK_K + 32 * j + (half ? 16 : 0);

        if (variant == 3) {                       // memory floor: touch every quant word
            acc += (float)(q32[0] & 0xFFu) + (float)(q32[1] & 0xFFu)
                 + (float)(q32[2] & 0xFFu) + (float)(q32[3] & 0xFFu);
            continue;
        }
        float d1, m1;
        if (variant == 1) {                       // no scale unpacking, no fp16 conversion
            d1 = 0.5f; m1 = 0.25f;
        } else {
            int sc, mn;
            oc_q4k_scale_min(blk, j, &sc, &mn);
            d1 = oc_fp16_to_fp32(blk->d)    * (float)sc;
            m1 = oc_fp16_to_fp32(blk->dmin) * (float)mn;
        }
        float p = 0.f;
        if (variant >= 4) {
            // d1*sum(nib*x) - m1*sum(x): the inner loop is a convert and an FMA, nothing else.
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const uint32_t v = q32[t];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const uint32_t byte = (v >> (8 * u)) & 0xFFu;
                    const uint32_t nib = nib_hi ? (byte >> 4) : (byte & 0x0Fu);
                    const float f = (variant == 5)
                        ? __uint_as_float(0x4B000000u | nib) - 8388608.0f   // magic: no I2F
                        : (float)nib;
                    p += f * x0[4 * t + u];
                }
            }
            acc += d1 * p - m1 * sx[c];
            continue;
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint32_t v = q32[t];
            if (variant == 2) {                   // one nibble per word instead of four
                const uint32_t byte = v & 0xFFu;
                const int nib = nib_hi ? (int)(byte >> 4) : (int)(byte & 0x0Fu);
                p += (d1 * (float)nib - m1) * x0[4 * t];
            } else {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const uint32_t byte = (v >> (8 * u)) & 0xFFu;
                    const int nib = nib_hi ? (int)(byte >> 4) : (int)(byte & 0x0Fu);
                    p += (d1 * (float)nib - m1) * x0[4 * t + u];
                }
            }
        }
        acc += p;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

// ---- q8_1 activations + dp4a (the RE finding; spec/oc-0023) ----
//
// llama.cpp does NOT dot floats against decoded nibbles. It quantises the activations to q8_1 and runs
// `__dp4a`, which multiplies-and-accumulates FOUR int8 pairs per instruction. That is why its decode is
// ~4x ours: we spend ~7 instructions per weight, it spends ~1.6.
//
// Sources: ggml discussion #1288 ("in CUDA there is an instruction __dp4a for per-byte dot products") and
// ggml/src/ggml-cuda/mmvq.cu (GGML_TYPE_Q4_K -> vec_dot_q4_K_q8_1).
//
// NUMERIC CONTRACT CHANGE, stated plainly: quantising the activations perturbs the result by ~1e-3 relative.
// llama.cpp accepts that; our float kernel is exact to 1e-6 and stays the default. This path exists because
// it is what the ecosystem actually runs.
// oc_q8_1 comes from ocquant.h, which is the single definition (a second copy here failed the build).

extern "C" __global__ void oc_q8_1_quantize_kernel(const float *__restrict__ x, oc_q8_1 *__restrict__ y,
                                                  int nblocks) {
    const int b = blockIdx.x;
    if (b >= nblocks) return;
    const int lane = threadIdx.x & 31;
    const float *xb = x + 32 * b;
    float v = xb[lane];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, amax, off);
        amax = fmaxf(amax, o);
    }
    const float d = amax / 127.0f;
    const int q = d > 0.f ? (int)lrintf(v / d) : 0;
    // pack four lanes' bytes into one word
    uint32_t w = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int o = __shfl_sync(0xffffffffu, q, (lane & ~3) + k);
        w |= ((uint32_t)(o & 0xFF)) << (8 * k);
    }
    if ((lane & 3) == 0) y[b].qs[lane >> 2] = w;
    int sq = q;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if (lane == 0) { y[b].d = d; y[b].s = sq; }
}

// Q4_K x q8_1. One warp per row; each sub-block is 8 dp4a instructions for 32 weights.
extern "C" __global__ void oc_q4k_matvec_dp4a_kernel(const oc_q4k_block *__restrict__ W,
                                    const oc_q8_1 *__restrict__ xq,
                                    float *__restrict__ y,
                                    int rows, int nb) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const int nsub = nb * 8;
    const oc_q4k_block *wr = W + (size_t)row * nb;
    float acc = 0.f;

    for (int s = lane; s < nsub; s += 32) {
        const int b = s >> 3;
        const int j = s & 7;
        const oc_q4k_block *blk = wr + b;
        const oc_q8_1 *xblk = xq + b * 8 + j;

        int sc, mn;
        oc_q4k_scale_min(blk, j, &sc, &mn);
        const float d1 = oc_fp16_to_fp32(blk->d) * (float)sc;
        const float m1 = oc_fp16_to_fp32(blk->dmin) * (float)mn;

        const uint32_t *q32 = (const uint32_t *)blk->qs + 4 * (j & ~1);
        const int nib_hi = j & 1;
        int isum = 0;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t q = q32[t];
            const uint32_t nib = nib_hi ? ((q >> 4) & 0x0F0F0F0Fu) : (q & 0x0F0F0F0Fu);
            isum = __dp4a((int)nib, (int)xblk->qs[t], isum);   // FOUR multiply-adds per instruction
        }
        // d1 * isum * dq - m1 * (sum of the int8 activations) * dq
        acc += xblk->d * (d1 * (float)isum - m1 * (float)xblk->s);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

// fp32 counterpart with the same warp reduction, so the benchmark compares like with like.
extern "C" __global__ void oc_fp32_matvec_warp_kernel(const float *__restrict__ W, const float *__restrict__ x,
                                      float *__restrict__ y, int rows, int cols) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const float *wr = W + (size_t)row * cols;
    float acc = 0.f;
    for (int i = lane; i < cols; i += 32) acc += wr[i] * x[i];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

// fp32 reference for the benchmark: same reduction, no decode work.
extern "C" __global__ void oc_fp32_matvec_kernel(const float *__restrict__ W, const float *__restrict__ x,
                                      float *__restrict__ y, int rows, int cols) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const float *wr = W + (size_t)row * cols;
    float acc = 0.f;
    for (int i = tid; i < cols; i += blockDim.x) acc += wr[i] * x[i];
    __shared__ float red[256];
    red[tid] = acc;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    if (tid == 0) y[row] = red[0];
}
