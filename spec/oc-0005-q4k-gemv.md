# Spec oc-0005 — Q4_K matvec: correctness and measured performance

**Hardware:** GeForce GT 710 (GK208B, `sm_35`, 1 SM, 2 GB, driver 470.256.02, CUDA 11.4)
**Build:** `nvcc -O3 -arch=sm_35 -ccbin g++-10`
**Matrix:** 4096 × 4096 = 16.78 M weights, 65 536 Q4_K blocks
**Date:** 2026-12

## 1. Two independent proofs of correctness

A packed-format kernel can be wrong in ways that still look plausible, so it is checked twice:

| check | what it proves | result |
|---|---|---|
| our decoder vs ggml as a black-box oracle (`tests/q4k_oracle.c`) | the **format** is understood correctly — scale packing, nibble order, f16 decode | **1024 / 1024 values bit-identical** |
| GPU kernel vs CPU reference using the same decoder (`tests/q4k_gemv_test.cu`) | the **kernel** is right — sub-block indexing, chunk mapping, reduction | **worst relative error 1.4e-06** |

Neither check subsumes the other. The oracle catches a reversed nibble order; the kernel test catches a
broken thread mapping. Both bit-level checks are required because either failure alone still produces
float output that looks reasonable in a printout.

## 2. Performance: three versions, two wrong

The kernel was measured after each design, and the first two designs were both **slower than the
plain fp32 version they were meant to beat**. The numbers, not the intentions:

| version | design | time | vs fp32 | correct? |
|---|---|---:|---:|---|
| v1 | one thread per 256-weight block, scalar nibble extraction | 30.47 ms | **0.17x** | ✅ |
| v2 | 32-bit loads, 2 interleaved accumulators, one thread per block | 13.03 ms | **0.41x** | ✅ |
| v3 | 16-weight chunk per thread — word base by `half`, nibble by `j&1` | **4.90 ms** | **1.08x** | ✅ |
| fp32 reference | plain `float` GEMV (same reduction) | 5.27 ms | 1.00x | ✅ |

### What was actually wrong

- **v1 → v2 (2.3x):** the inner loop fetched one byte per weight. Loading 4 bytes at a time and
  running two accumulator chains (`low` nibble → weight `l`, `high` nibble → weight `l+32`) cut the
  load count 4x and gave the schedulers independent FMA chains.
- **v2 → v3 (2.7x):** the real bug was the **thread mapping**, not the arithmetic. With 16 blocks per
  row and `blockDim = 256`, the loop `for (b = tid; b < nb; b += blockDim.x)` let only **16 of 256
  threads** touch data — 94 % of the block sat idle and then took part in the 256-way reduction.
  Splitting work into 16-weight chunks gives `nb*16 = 256` chunks for a 4096-wide row: one per thread.

Bugs like that do not show up as wrong answers, only as a suspiciously round 16/256 ratio. The first
version *passed every correctness test* while wasting 15/16 of the machine.

### One bug caught before it shipped

While introducing v3 the nibble selector and the byte-range selector were driven by the same flag.
They are independent: `half = h & 1` selects words 0-3 vs 4-7 of the 64-weight window, while
`j & 1` selects which nibble of those bytes belongs to sub-block `j`. Collapsing them gave
**worst relative error 3.8** — a total failure, caught immediately because the CPU reference runs on
every build. Had only the "looks about right" test existed, the numbers would have been plausible.

## 3. What the result means, and what it does not

Measured, in weight terms:

| path | weight throughput | bytes moved for the whole matrix |
|---|---:|---:|
| Q4_K matvec | **3.42 G weights/s** | 9.44 MB |
| fp32 matvec | 3.18 G weights/s | 67.11 MB |

So on this GPU the quantised path is **1.08x faster while reading 7.1x fewer bytes**.

**What it does not mean:** that 4.5-bit weights give a 7x speedup. The kernel is not bandwidth-bound
here — it reaches only **1.93 GB/s** against a ~14 GB/s part, because the decode work (nibble extract,
int→float convert, FMA) saturates the single SM's ALU long before memory saturates. fp32 hits
12.7 GB/s precisely *because* it has almost no decode work.

The honest statement: **on a 1-SM Kepler part the format's compression advantage is spent on decode
ALU, and comes out roughly a wash in time while saving 7x in memory footprint.** The memory saving is
what matters for models that would otherwise not fit; the time saving would appear on a GPU with
spare ALU (more SMs), where the kernel becomes bandwidth-bound and the 7.1x traffic reduction
should turn into something much closer to 7x.

## 4. Reproduce

```bash
# on the GT 710 box, CUDA 11.4, g++-10
g++ -O2 -I. -o q4k_gen tests/q4k_gen.c && ./q4k_gen /tmp/blk.bin > ours.txt
gcc -O2 -Istubinc -I$GGML/include -I$GGML/src -o q4k_oracle tests/q4k_oracle.c $GGML/src/ggml-quants.c -lm
./q4k_oracle /tmp/blk.bin > oracle.txt && diff ours.txt oracle.txt   # must be empty
nvcc -O3 -arch=sm_35 -ccbin g++-10 -I. -o q4k_gemv_test tests/q4k_gemv_test.cu libocblas/ocq4k.cu && ./q4k_gemv_test
nvcc -O3 -arch=sm_35 -ccbin g++-10 -I. -o q4k_bench tests/q4k_bench.cu libocblas/ocq4k.cu && ./q4k_bench
```

## 5. Not done

- **Q6_K** (6.5 bits/weight, 256-weight super-blocks with 8-bit scales) — same shape, different packing.
- **Batched GEMM** (`Y = W · X` with `batch > 1`) — decode work is amortised across columns, which is
  where the format should win by close to its compression ratio. Batched 1 is the case measured here.
- **Fused dequant + fp16 accumulate** — not available on `sm_35`.
- **Precompute a 16-entry nibble LUT per sub-block in shared memory** — would trade the per-weight
  int→float convert for a shared load; untested, and the shared-memory pressure may cost more than it
  saves on one SM.
