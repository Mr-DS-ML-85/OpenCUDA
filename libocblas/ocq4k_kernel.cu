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
