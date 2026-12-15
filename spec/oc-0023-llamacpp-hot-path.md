# The path llama.cpp actually uses is not the one we optimised

`spec/oc-0022` took SGEMM from 46× off cuBLAS to 1.07×. That work is real, and it is also **not what
llama.cpp spends its time on**. A token decode is dominated by quantised mat**vec** (batch 1): Q4_K weights,
one row of activations. Square SGEMM at 1024³ is an inference-prefill shape, not a decode shape.

So this document measures the decode path instead. It is short, and the result is uncomfortable.

## Measurement

`tests/build_q4k.sh` + `tests/q4k_bench.c`, RTX 4060, 4096×4096 Q4_K matrix (16 blocks/row, 9.44 MB of
weights), 20 iterations, checksum verified non-zero so a refused launch cannot read as speed:

```
matrix      : 4096 x 4096 (65536 Q4_K blocks)
Q4_K weights: 9.44 MB   fp32 weights: 67.11 MB   ratio 7.11x
q4_k matvec : 2.426 ms  -> 3.89 GB/s effective
fp32 matvec : 2.581 ms  -> 26.00 GB/s effective
speedup     : 1.06x
```

Correctness is not the problem: `q4k_gemv_test` reports **worst relative error 1.400e-06** against the CPU
reference, PASS.

Performance is. This card sustains **272 GB/s**; the kernel achieves **3.9 GB/s — 1.4 % of bandwidth**. The
fp32 matvec reaches only 26 GB/s (9.5 %), so the defect is not specific to Q4_K decoding.

## Diagnosis: the reduction, not the memory

Launch geometry: grid = `rows` (4096 blocks), block = 256 threads. Each thread decodes **one 16-weight
chunk** — 16 multiply-adds — and then all 256 threads run a **shared-memory tree reduction with 8 barriers**.

```
4096 blocks / 24 SMs          ≈ 170 blocks per SM, serialised
2.43 ms / 170                 ≈ 14 µs per block
14 µs for 256 threads × 16 MACs
```

Fourteen microseconds for 4096 multiply-adds is three orders of magnitude off arithmetic cost. Per block the
work is: 16 MACs per thread, then ~8 `bar.sync` steps. The barriers dominate completely.

The reference shape (ggml-cuda's `dequantize_mul_mat_vec`, and the same idea in cuBLAS's tall-skinny paths) is
the opposite: **one warp per row, 4–8 rows per block, reduction by warp shuffle** — no shared memory, no
block-wide barriers, and 32× fewer blocks.

## What this changes about the project's priorities

| path | state | GFLOP/s or GB/s | vs achievable |
|---|---|---|---|
| SGEMM 1024³ | exact, default | 7976 GFLOP/s | 94 % of cuBLAS |
| Q4_K matvec 4096² | exact, **not shipped in libocblas** | 3.89 GB/s | **1.4 % of bandwidth** |

The Q4_K matvec is also only built by `nvcc` (`tests/build_q4k.sh`), so it is not even part of the library
that a llama.cpp user would link. Both facts point the same way: the next work is to make the decode path
fast and to build it through our own toolchain, not to keep polishing SGEMM.

## Reproducing the build on CUDA 13.1

Two host facts broke this script before it would run at all, and both are now defaults in the file:

* `sm_35` was **dropped** by CUDA 13.1 — the default arch is now `sm_89`, still overridable with `OC_ARCH`;
* `g++-10` no longer exists here and nvcc fails its property probe — the script now probes for whichever
  `g++` is present, still overridable with `OC_CXXBIN`.

## Next

1. Rewrite `oc_q4k_matvec_kernel` to one warp per row with shuffle reduction, 8 rows per block; verify with
   `tests/q4k_gemv_test.c` **before** timing (bit-exactness is already available as the oracle).
2. Port that kernel to `.otx` so the decode path ships in `libocblas` without `nvcc`, as every other kernel
   in the container already does.
3. Target: 200+ GB/s, i.e. ~0.05 ms for a 4096² matvec instead of 2.4 ms.
