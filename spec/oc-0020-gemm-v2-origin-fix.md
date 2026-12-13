# Spec oc-0020 — gemm_v2 tile-origin fix (measured)

The 32x32 shared-memory SGEMM (`libocblas/gemm_v2.otx`) produced wrong results
in every block: 26/4096 correct at 64x64x64 on an RTX 4060, worst error 8.7.
Cause found and fixed; the kernel is now exact and reachable behind
`OC_GEMM_TILED=1`. All evidence below was produced with our own tools only
(`ocgen`, `gcc`, `cargo`, a stdlib-Python `.otx` simulator) — no NVIDIA
toolchain, libraries, or drivers in the build or the tests.

## 1. The defect

The fills used each thread's **own C-tile origin** (`row0 = ctaid.y*32 + ty*4`,
`col0 = ctaid.x*32 + tx*4`) as the base for the shared-tile fill, instead of
the **block origin** (`brow = ctaid.y*32`, `bcol = ctaid.x*32`). Every thread
with `ty != 0` filled A rows shifted by `ty*4`; every thread with `tx != 0`
filled B columns shifted by `tx*4`. Threads in row/column 0 of the block
filled correctly, so the merged tiles were a patchwork of correctly and
incorrectly placed rows/columns — wrong in every block, including a
single-block 1x1 grid.

This is why the earlier probes could not see it: `tests/tiledump.otx` has no
`row0`/`col0` at all (it fills block origin directly) and runs at grid 1, and
the accumulate/store probes read tiles that were already filled. The
accumulate FMA block, the `kk` bound, and the `one` register — the ranked
suspects in the handoff — were all verified correct by inspection of the
generated PTX and by the tile-dump evidence below.

## 2. Evidence (before the fix)

A bug-for-bug Python simulator of the `.otx` semantics (per-thread PCs,
per-block shared memory, `bar.sync` parking, extra operands ignored exactly
as `ocgen`'s parser ignores them) reproduced the GPU numbers exactly:

| case | GPU (RTX 4060) | simulator |
|---|---|---|
| 32x32x32 | 12/1024, C[0,0]=1.8125 (want 2.3125) | 12/1024, C[0,0]=1.8125 |
| 32x32x64 | 3/1024, C[0,0]=3.1875 (want 3.1562) | 3/1024, C[0,0]=3.1875 |
| 64x64x64 | 26/4096, C[0,0]=1.625 (want 0.875) | 26/4096, C[0,0]=1.625 |

Dumping the simulated shared tiles after the first fill (block 0,0):
`As` 871/1024 cells wrong, `Bs` 856/1024 wrong. Recomputing the accumulators
from those dumped tiles reproduced the kernel's accumulators exactly, which
eliminates accumulate/store and isolates the fills. The wrong cells decode
directly: e.g. `As[k=1][row=0]` held `A[row=4][k=1]` — the value thread
`ty=1` wrote using its own `row0=4` instead of block row 0.

## 3. The fix

`tests/gen_gemm_v2_otx.py` (the generator; `gemm_v2.otx` is regenerated from
it byte-identically) now declares `brow`/`bcol`; the fills take their bounds
predicates and global addresses from `brow`/`bcol`, and `row0`/`col0` are
used only by the accumulate tile mapping and the C store, where they belong.
Dead instructions the hand edits had left behind (a three-operand
`add.u32 idx, ty, r` whose third operand the parser discards, a
`mul.u32 tmp, 0`) are gone. The shipped kernel `gemm.otx` was not touched.

## 4. Shape gate

`gemm_v2` has no store bounds checks and its `.v4` global fills must not
cross a matrix edge or be misaligned, so a direct launch is only defined for
`m%32==0 && n%32==0 && k%32==0 && lda%4==0 && ldb%4==0`. `ocblas_dispatch`
enforces exactly that gate behind `OC_GEMM_TILED=1`; shapes outside it fall
through to the register-blocked kernel (clean refusal of v2, exact result).
The direct kernel test refuses non-multiples the same way, without launching.

## 5. Verification (RTX 4060, driver 620.73.04)

```
$ /tmp/oc-blas-build/gemm_v2_blocks_test            # 64x64x64, per-block
  total: 4096/4096 correct
PASS
$ /tmp/oc-blas-build/gemm_v2_blocks_test 128 128 128
  total: 16384/16384 correct
PASS
$ /tmp/oc-blas-build/gemm_v2_blocks_test 100 76 50
REFUSED (clean): direct gemm_v2 launch requires m,n,k multiples of 32 ...
$ OC_GEMM_TILED=1 /tmp/oc-blas-build/ocblas_abi_test   # via libocblas dispatch
case m=64 n=64 k=32:     worst abs error 0.000e+00   (v2)
case m=64 n=48 k=32:     worst abs error 0.000e+00   (fallback)
case m=100 n=76 k=50:    worst abs error 0.000e+00   (fallback)
RESULT: PASS
```

All correct-cell counts above have worst error exactly 0.000e+00 against the
CPU reference, not merely within tolerance.

## 6. Performance (same card, our kernels only)

`tests/ocblas_bench.c` through `libocblas` (no vendor library involved):

| size | register-blocked `gemm.otx` | tiled v2 (`OC_GEMM_TILED=1`) |
|---|---|---|
| 1024^3 | 182.65 GFLOP/s | 3410 / 2974 GFLOP/s (two runs) |
| 2048^3 | 397.32 GFLOP/s | 3631.10 GFLOP/s |

The tiled kernel is ~17-19x the register-blocked kernel at 1024^3. The
vendor cuBLAS figure of 8730 GFLOP/s on this card cited in the gemm-v2
handoff was **not** re-measured for this spec (vendor software was not used);
against that cited number the remaining gap is ~2.6x, down from ~46x.
Next suspects for that gap, in order: scalar shared loads in accumulate
(no `.v4` LDS is possible at stride 33 for Bs), no double-buffering of the
k-blocks, and no register double-buffering of operands.

## 7. Not verified

- GT 710 (sm_35, remote host): not run for this fix. The kernel targets
  sm_35 and the driver JITs it on the 4060 (sm_89), but Kepler execution of
  the fixed kernel is unproven here.
- Shapes outside the gate through v2 itself: refused by design (see §4);
  exactness there rests on the fallback kernel, covered by the abi test.
- Transposed (`ta`/`tb != 0`), batched-strided, and f16 paths: unchanged,
  not exercised by this fix.
