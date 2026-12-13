// Q4_K quantised matrix-vector product — the op that dominates batch-1 LLM decode.
//
//   y[row] = sum_i dequant(W[row][i]) * x[i]
//
// The weights never get dequantised into a temporary buffer: each 32-weight
// sub-block is unpacked straight into the dot product, so peak working set is a
// register, not a 256-float array (which would spill to local memory on sm_35).
//
// Written from spec/oc-0004-q4k-format.md; decoder verified bit-exactly against a
// black-box oracle (tests/q4k_oracle.c), and this kernel is checked against a CPU
// reference in tests/q4k_gemv_test.cu.
#include "ocquant.h"
#include <cuda_runtime.h>

__global__ void oc_q4k_matvec_kernel(const oc_q4k_block *__restrict__ W,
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

// C ABI, matching the libocblas style: plain pointers, int status.
extern "C" int oc_q4k_matvec(const void *W, const float *x, float *y,
                             int rows, int nb, int threads) {
    if (!W || !x || !y || rows <= 0 || nb <= 0) return 1;
    if (threads <= 0 || threads > 256) threads = 256;
    oc_q4k_matvec_kernel<<<rows, threads>>>((const oc_q4k_block *)W, x, y, rows, nb);
    return (int)cudaDeviceSynchronize();
}
