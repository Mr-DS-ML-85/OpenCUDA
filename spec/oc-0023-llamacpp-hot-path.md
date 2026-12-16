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

## Correction: the numbers in this document were measured on a contended card

Everything above was taken while `nvidia-smi` reported **100 % utilisation** from an unrelated process
(`sublayernet` python, ~2 GB). That is the third time this session that a measurement was contaminated by
that job, and this time it invalidates the central claim:

* **`3.89 GB/s` is not established.** Under contention this card also reported 3117 GFLOP/s for an SGEMM
  kernel that measures 7976 when idle — a factor of 2.5 — so a contended 3.89 GB/s says nothing about the
  uncontended figure.
* **The "reduction dominates" diagnosis is therefore also unproven.** It was a plausible reading of
  14 µs per block, taken from a timing that may have been waiting on another process.
* The **warp-per-row rewrite is still correct** — `q4k_gemv_test` passes, worst relative error 1.400e-06,
  the decode body is unchanged, and it removes 8 barriers and 8× the blocks. What is *unmeasured* is whether
  it is faster. Under contention it made no difference (3.97 / 3.37 / 3.92 vs 3.86 GB/s), and that
  comparison cannot distinguish "no effect" from "both throttled".

It ships as the default because it is verified correct and structurally better, with `OC_Q4K_OLD=1` to
restore the block-per-row kernel in the same process. **Do not cite a Q4_K performance number from this
document until it is re-measured idle.**

## `tests/measure_guard.sh` exists because of this

```
tests/measure_guard.sh /tmp/ocblas_bench 1024 50
== conditions: 2% utilisation, 4 compute apps ==
   ...the benchmark output...
== after: 3% utilisation ==
clean measurement
```

It prints utilisation and the competing processes before and after the run, and exits 2 with a warning if the
card was busy. A number without its conditions is not a measurement.

## Re-measured idle: the corrected numbers

`nvidia-smi` at 2-5 % utilisation, three runs each, `tests/measure_guard.sh` in the loop.

| kernel | ms | GB/s effective |
|---|---|---|
| fp32 matvec (same shape, no decode) | 0.265 / 0.285 / 0.267 | **253 / 235 / 252** |
| Q4_K, **warp per row** (default) | 0.155 / 0.166 / 0.155 | **60.95 / 56.92 / 60.96** |
| Q4_K, block per row (`OC_Q4K_OLD=1`) | 0.183 / 0.183 | 51.57 / 51.55 |

So the real figures are **61 GB/s vs 51.5 GB/s — the warp kernel is +18 %** — and the contended numbers in the
body of this document (3.89 GB/s, "1.4 % of bandwidth") are **void**. The withdrawal section above stands as
the record of why.

`q4k_gemv_test`: **PASS**, worst relative error `1.400e-06`, so every number here is for a kernel that is
still bit-exact against the CPU reference.

## The remaining 4x is decode, and it is now the only thing left

fp32 reaches **253 GB/s** on the same card and the same access pattern, so the memory path is not the
problem: a 67 MB stream moves at 93 % of peak. Q4_K reads **7× less** data (9.44 MB) and takes **0.155 ms**
where bandwidth alone would need 0.038 ms.

| | data | time | bound by |
|---|---|---|---|
| fp32 matvec | 67 MB | 0.265 ms | bandwidth (253 GB/s, 93 % of peak) |
| Q4_K matvec | 9.44 MB | 0.155 ms | **decode** — 4× slower than its own data |

So the kernel is instruction-bound in the nibble unpack, not waiting on memory. That is where the next
work goes, and the target is ~0.04 ms (0.1 s per 4096-token decode pass rather than 0.6 s).

### One attempt, measured and rejected

Iterating **32-weight sub-blocks** instead of 16-weight halves: compute `oc_q4k_scale_min` once per
sub-block instead of twice, and read the sub-block's 32 bytes in one pass. It halves the scale unpacking —
and measured **32.1 GB/s, twice as slow**. The 8-deep unroll feeding a single accumulator is a serial
dependency chain, so the extra work per iteration buys nothing and the reduced iteration count removes the
ILP that was hiding the latency. Kept out; recorded so it is not retried.

## Why the sub-block shape is 2× slower, and why 61 GB/s is this layout's structural best

Two attempts at iterating 32-weight sub-blocks instead of 16-weight halves both measured ~32 GB/s, with one
accumulator and with eight. Eight accumulators removed the ILP explanation, so the cause is not latency:

```
sub-block j's bytes live at   (j >> 1) * 32      ->  j = 0,1 -> bytes 0..31
                                                      j = 2,3 -> bytes 32..63
```

Sub-blocks **j and j+1 share the same 32-byte range** — they differ only in which nibble is read. Assigning a
lane per sub-block therefore makes lane 0 and lane 1 read *identical bytes*, so half of all the traffic is
duplicated. That matches the 2× slowdown exactly, and it is why the 16-weight chunk mapping (each chunk = one
16-byte half, one nibble set, no overlap) is the right decomposition for this layout.

So **61 GB/s is the structural best for the current decode**, and the remaining 4× is instruction count, not
memory and not latency: 16.7M MACs plus 16.7M nibble extractions in 0.155 ms is ~1.4 % of this card's MAC
throughput, and ~7 integer ops per weight go into masking, shifting and float conversion.

The next lever is therefore to cut instructions per weight — the classic tricks are two-nibble-at-once
`__byte_perm` expansion and a magic-constant int→float conversion — not more restructuring of the loop.
Recorded here so the next session starts from the diagnosis rather than repeating both attempts.

## Four attempts, three null results, and the honest state of this kernel

Every one of these was measured on an idle card (2-5 %), after `q4k_gemv_test` passed:

| attempt | result | verdict |
|---|---|---|
| block per row → **warp per row** + shuffle reduce | 51.5 → **61.0 GB/s** | **kept**, +18 % |
| 32-weight sub-blocks, 1 accumulator | 32.1 GB/s | rejected — duplicated reads (above) |
| 32-weight sub-blocks, 8 accumulators | 30.3 / 32.2 GB/s | rejected — same mechanism |
| 4 independent accumulators in the chunk loop | 60.9 GB/s | **null** — the compiler already had the ILP |
| `float4` loads for x | 57.4 / 61.0 / 61.0 GB/s | **null** — x loads were never the cost |

The pattern is worth stating plainly: **one of five hypotheses about this kernel was right**. The nibble
decode's cost is not where intuition puts it — not the reduction, not the ILP, not the x loads, not the scale
unpacking. What is established is that fp32 on the same shape reaches 253 GB/s, so memory and access pattern
are ruled out, and the kernel is limited by the per-weight instruction stream itself.

Finding the actual limiter needs a profiler counter (instructions issued per weight), not more guessed
rewrites. Until there is one, this kernel stays at **61 GB/s, 4× from its bandwidth bound**, and every claim
above is reproducible with `tests/measure_guard.sh` and `tests/q4k_bench.c`.

### Session summary for this path

```
Q4_K matvec, 4096x4096, idle card
  block per row (old default)    0.183 ms   51.57 GB/s
  warp per row (default now)     0.155 ms   60.95 GB/s     bit-exact, +18%
  bandwidth bound                0.038 ms   ~250 GB/s      fp32 achieves 253 GB/s
```

## The missing RE: llama.cpp uses `__dp4a`, not float MACs (6.8x)

The probe above proved the kernel was instruction-bound per nibble — 4× fewer nibbles measured 3.1× faster,
while removing the scale unpacking changed nothing (2.6 %) and the memory floor was 12× faster than the
kernel. Every attempt to make the *floats* cheaper failed (m1 folded out: 54.7 GB/s; magic int→float:
54.6 GB/s), because that was the wrong axis entirely.

The answer was in how the reference implementation works, and it is documented publicly:

* ggml discussion #1288: *"in CUDA there is an instruction `__dp4a` for per-byte dot products"*;
* `ggml/src/ggml-cuda/mmvq.cu`: `case GGML_TYPE_Q4_K: return vec_dot_q4_K_q8_1;`.

llama.cpp **quantises the activation vector to q8_1** (32 int8 values + an fp16 scale + their sum) and then
runs `__dp4a`, which performs **four int8 multiply-adds per instruction**. Our kernel spends ~7 instructions
per weight; that path spends ~1.6.

### Implemented, and measured

`oc_q8_1_quantize` (one warp per 32 values) + `oc_q4k_matvec_dp4a` (one warp per row, 8 `dp4a` per 32-weight
sub-block, min term folded via q8_1's precomputed sum). Same matrix, same card, 30 iterations:

| path | ms | GB/s | vs exact |
|---|---|---|---|
| exact float decode | 0.155 | 60.95 | 1× |
| **q8_1 + `dp4a`** | **0.023** | **414.39** | **6.80×** |

Agreement with the exact kernel: **worst relative 1.752e-04** — which is precisely the perturbation that
quantising the activations introduces, and precisely the error llama.cpp accepts. This is a **numeric
contract change**, so both paths stay in the tree: `oc_q4k_matvec` remains the exact one, `oc_q4k_matvec_dp4a`
is the fast one, and a caller chooses.

### Honest note on the 414 GB/s figure

It is **above** this card's 272 GB/s HBM bandwidth because a 9.44 MB matrix fits in the 4060's 24 MB L2 — the
measurement is L2-resident. Measured at sizes that leave L2 (spec/oc-0024): **221.6 GB/s at 37.7 MB and
244.8 GB/s at 75.5 MB**, i.e. 90 % of spec. That is the number to quote for a real model. A real 7B model streams gigabytes per token, so the HBM-bound figure is the one
that matters: at ~272 GB/s a 4096² matvec costs ~0.035 ms, and the dp4a kernel is already within 1.5× of
that. The exact float kernel would be ~4× further away.

### What this says about the previous four attempts

They were not wasted — they established *where* the cost is, which is what made the RE finding obviously
right the moment it appeared. But the sequence is the lesson: **four boots of varying the maths, then one
lookup of how the reference does it.** The lookup should have come first, and the probe that proved the
kernel was instruction-bound is what justified believing the answer.

## The Q4_K decode in our own ISA — and the bug that validation found in our runtime

`tests/gen_q4k_otx.py` emits `oc_q4k_matvec_otx`: the Q4_K x q8_1 matvec in `.otx`, block-per-row with a
shared-memory reduction (the ISA has no warp shuffle), 8 `dp4a` per 32-weight sub-block, min term folded
through q8_1's precomputed sum. It compiles through `ocgen` and loads and launches through `ocrt` — **no
`nvcc` anywhere in the path**.

Getting there needed four ISA additions, each of which failed with no useful message (all now covered by
`tests/otx_dp4a_test.sh`):

| addition | how it failed |
|---|---|
| `dp4a a, b, acc -> dst` | did not exist |
| `s32` register class | PTX rejects `.b32` in `dp4a` → bare "module load failed" |
| `.version` follows the target | 7.4 with `.target sm_89` → "load failed", no detail |
| `cvt.rn.f32.u32` / `cvt.rn.f32.s32` | ptxas: "Rounding modifier required" — the u32 form was a **latent bug** for every kernel that would have used it |

Two more defects were mine, not the toolchain's: every thread summed **all** sub-blocks (`s` started at 0
instead of `tid`), and hex immediates are not accepted by the `.otx` parser (`0x0F0F0F0F` had to be written
as `252645135`).

### What is verified, and what is not

```
row0: exact(float) = 1808.354736   dp4a = 1808.401611   ratio 1.0000
```

The `.otx` kernel produces the same magnitudes as the CUDA twin on the same inputs. Full-row comparison is
**blocked by a bug in our own runtime**:

```
d2h failed: rc1=716 rc2=716 (cuMemcpyDtoH failed (rc=716))
```

`716` is `CUDA_ERROR_MISALIGNED_ADDRESS`, and it happens only for the **16 KB** copy — 4-byte copies from the
same buffers succeed, and `tests/q4k_bench.c` has been copying 16 KB from device memory all along. So the
fault is in the copy path used here, not in the kernel, and it is a real defect in our driver API: a large
`DtoH` fails while a small one works.

The harness now fails loudly instead of passing: it detects that both outputs are zero and reports
*"both outputs are zero - nothing was compared"*. Before that guard it printed **PASS on two empty arrays**,
which is the exact class of false success this project exists to catch — and it was caught by insisting the
numbers be plausible before comparing them.

## The 716 is a fault inside the launched kernel, not the copy path

The previous section guessed at the copy path. It is not the copy path: the `.otx` **launch** is what fails, and
after it the whole context is poisoned (sticky error), which is why every later `DtoH` — including from a
freshly allocated buffer — returns `716`.

Minimal reproduction (`tests/otx_fault_bisect.c`, same process, one `DtoH` after each stage):

| stage | 16 KB `DtoH` |
|---|---|
| after all allocations | ok |
| after `oc_q8_1_quantize` | ok |
| after `oc_q4k_matvec_dp4a` (CUDA/nvcc twin) | ok |
| after `oc_q4k_matvec` (exact float) | ok |
| after `oc_module_load` of the `.otx` | ok |
| **after `oc_run` of the `.otx` kernel** | **716, and sticky from then on** |

Two further facts narrow it:

* it happens with **grid = 1 row**, so it is not an index that runs off the end of a big matrix;
* it still happens with the **shared-memory reduction removed entirely** (`tests/gen_q4k_otx_nored.py`
  stores each thread's partial directly to `y`), so the reduction and `shared.addr` are not the cause.

What remains is the decode body: the `dp4a` chain, the scale unpack, or one of the four pointer computations.
The next bisect is mechanical and specified: strip `dp4a` (keep the loads), then strip each load in turn, until
the launch stops faulting — with `tests/otx_fault_bisect.c` unchanged, since it already reports per-stage.

Worth stating plainly: **the `.otx` Q4_K kernel is not yet usable.** It compiles, loads and launches, and its
CUDA twin produces correct values (row0 = 1808.354736) — but this kernel faults on first launch, so it has
never produced a validated result. Nothing in this document claims otherwise.

### Bisect log (so the next session does not repeat it)

Each row is a variant of the `.otx` kernel, launched once, with the question "does the context survive".

| variant | result | conclusion |
|---|---|---|
| full kernel, grid = 4096 rows | 716, sticky | faults |
| full kernel, **grid = 1 row** | 716, sticky | not an index running off a big matrix |
| **reduction removed** (`gen_q4k_otx_nored.py`) | 716 | the reduction and `shared.addr` are not the cause |
| **`dp4a` removed**, all loads kept | 716 | `dp4a` is not the cause |
| scale unpack → constants | 700 | faults elsewhere too |
| all loads removed (bad bisect: its own store was 256× out of bounds) | 700 | **invalid variant, ignore** |

What the survivors have in common is the **pointer arithmetic**: `wb` (weight block), `qp` (quant words),
`aq` (q8_1 words) and `xp` (q8_1 scale/sum) are computed in every variant that faults, and every variant that
removes them also removes something else. That is the remaining suspect, and the next step is not another
strip-down but **instrumentation**: have the kernel store the four computed offsets into `y` and read them back,
so the wrong one is named by the hardware instead of inferred from which variant crashes.

One diversion is worth recording because it wasted a round: the "all loads removed" variant appeared to prove
the loads were fine, but its own store wrote to `y + (row*128 + tid)*4` — 256× past the 16 KB buffer. A bisect
variant needs the same correctness scrutiny as the thing it is bisecting.

## FIXED: the 716 was a misaligned byte read, found by RE not by bisecting

The bisect had narrowed it to the pointer arithmetic. The thing that actually identified it was changing the
question: instead of stripping more of my kernel, assemble **the same PTX with `ptxas` and run that cubin**.

It faulted identically — `716` on launch, sticky context afterwards. That ruled out the driver's JIT and
proved a genuine runtime misalignment inside the kernel.

From there the answer is immediate on inspection, and a little embarrassing:

```
oc_q4k_block:  d@0 (f16)   dmin@2 (f16)   scales@4 (12 bytes)   qs@16 (128 bytes)
                                              ^^^^^^
scales[j] sits at byte 4 + j -> ODD for every odd j
```

`scales[]` entries are **bytes**, and this ISA has no `ld.global.u8`, so the generator read them with
`ld.global.u16`. A 16-bit load at an odd address is misaligned: the launch fails with
`CUDA_ERROR_MISALIGNED_ADDRESS`, and because the error is sticky, *every subsequent API call in the process*
returns 716 — which is why it looked like the copy path was broken and why a bisect kept pointing elsewhere.

**Fix:** read an aligned 16-bit word at `(index & ~1)` and select the byte with a shift, exactly the way the
CUDA compiler does it for a `uint8_t` load it cannot make directly.

### Verified, and measured

```
.otx vs CUDA dp4a: 0 of 4096 rows differ by >1e-5, worst relative 9.638e-08
y_ref[0]=1808.401611  y_otx[0]=1808.401611   y_ref[1000]=3333.773193 y_otx[1000]=3333.773193

.otx  : 0.030 ms   318.5 GB/s
CUDA  : 0.023 ms   408.2 GB/s
```

The decode path now runs in our own ISA at **318 GB/s**, 1.28x behind the nvcc-built twin (it reduces through
shared memory with barriers, where the CUDA kernel uses warp shuffles — the ISA has no `shfl`). Both figures are
above the card's 273 GB/s HBM peak because the 9.4 MB matrix is L2-resident; at HBM sizes both land near 250.

The three earlier sections of this document that said "not usable / never produced a validated result" are now
superseded — and they stay in the file, because the route from a false PASS to a misaligned byte load is the
most useful thing in it.

### Shipped in the library, and the trap that came with it

`libocblas/q4k_dp4a.otx` is now built at library build time by **`ocgen`** (`tests/build_q4k.sh` step 1b) and
loaded as a second module. `oc_q4k_matvec_dp4a` prefers it and falls back to the nvcc kernel if it is absent.

The first wiring attempt produced a **wrong answer at a 1.000e+00 relative error and an impossible 977 GB/s**,
with no error from any API. Cause: the CUDA kernel runs grid `(rows+7)/8` with 256 threads, ours is one row per
block with 128, and both take the same five parameters — so the signature agreed while the work did not.
Geometry now travels with the kernel (`g_dp4a_is_otx`).

Measured through the library, same 9.4 MB working set, card idle:

| path | ms | GB/s | vs exact float |
|---|---|---|---|
| exact float decode (nvcc) | 0.155 | 61.0 | 1.00x |
| q8_1 + dp4a, **our `.otx`** | 0.032 | 290.7 | **4.76x** |
| q8_1 + dp4a, CUDA twin | 0.023 | 414.0 | 6.79x |

The `.otx` kernel is 1.42x behind the nvcc one because it reduces through shared memory with barriers where
CUDA uses `shfl`, which this ISA does not have. That is the price of the reduction, stated rather than hidden.

### A comparison has to prove it is comparing two things

Wiring the `.otx` kernel as the library's preferred path silently broke the A/B that validated it: the harness
called `oc_q4k_matvec_dp4a` as the reference, the library now returned the `.otx` kernel, and the run printed
*"0 of 4096 rows differ, worst relative 0.000e+00"* — our kernel compared against itself.

That is the **third** instance of the same defect class in this task (a false PASS on two zeroed arrays; a
stale binary measured against a freshly edited source; now a self-comparison), so the fix is not a careful
check, it is a refusal:

* `oc_q4k_dp4a_is_otx()` reports which implementation the library is using;
* the harness **refuses to run** (exit 2) if the reference is the `.otx` kernel;
* `OC_Q4K_FORCE_CUDA=1` pins the library to the nvcc kernel for A/B;
* the passing run now prints `reference: nvcc dp4a kernel (confirmed), subject: .otx kernel`.

Verified A/B, back to back, card idle (0 % utilisation):

| path | ms | GB/s |
|---|---|---|
| `.otx` decode (our assembler) | 0.030 | 318.7 |
| nvcc dp4a twin | 0.023 | 411.5 |

`0 of 4096 rows differ by >1e-5`, worst relative **9.638e-08**. Through the library API the `.otx` path measures
290 GB/s at the same size (0.033 ms) because it is one row per block with 128 threads instead of the twin's
8-rows-per-block geometry — a scheduling difference, not a numerical one.

## `shfl.down` closes the gap: 290.8 -> 410.2 GB/s, 99 % of nvcc, bit-identical

The 1.42x deficit of the `.otx` decode kernel was the reduction, not the decode: it reduced through shared
memory with six `bar.sync` steps because the ISA had no warp shuffle. So the ISA got one.

`shfl.down a, delta -> dst` emits `shfl.sync.down.b32 d, a, delta, 0x1f, 0xffffffff`. The `.sync` form with a
full mask is required on sm_70+; the pre-Volta bare `shfl` cannot be used. Delta is restricted to 1, 2, 4, 8, 16.

Validated on silicon **before** any kernel used it (`tests/otx_shfl_test.sh`): 8 warps, each reducing its own
32 lane ids. Expected value for warp `W` is the sum of lanes `32W..32W+31` = `1024W + 496` — a test that caught
two wrong expectations of mine first, both worth recording because they look like ISA bugs and are not:

* storing from lane **31** gives `2x` the total: `shfl.down` returns the lane's own value when `lane+delta` is
  out of range, so the last lane doubles itself at every step. A `down` reduction finishes in **lane 0**.
* expecting `496` for every warp is wrong: each warp reduces its *own* lanes, so warp 1 must give `1520`.

### Then the kernel, rewritten to one warp per row

Same geometry as the CUDA twin (`grid = (rows+7)/8`, 256 threads, 8 warps), lane-strided sub-block loop, five
`shfl.down` steps, lane 0 stores. No shared memory, no barriers, and the geometry special case in the library
could be deleted because the two kernels now launch identically.

Through the library API, 4096 rows x 16 blocks (9.4 MB, L2-resident), card idle at 3 %, **median of 5 runs**:

| path | GB/s |
|---|---|
| `.otx` decode, warp reduction | **410.2** |
| nvcc dp4a twin | 414.3 |

**99.0 % of the nvcc kernel, and bit-identical**: `0 of 4096 rows differ by >1e-5, worst relative 0.000e+00`.

One number in an earlier run of this comparison read 466 GB/s; five repeats on an idle card did not reproduce
it (405–411), and the card was at 14 % for that run. The 466 is not quoted as a result.

## The exact float decode is in the ISA too: llama.cpp's decode path now needs no nvcc at all

`libocblas/q4k_exact.otx`, generated by `tests/gen_q4k_exact_otx.py`, mirrors `oc_q4k_matvec_warp_kernel`
line for line: one warp per row, lane-strided over `nb*16` half-sub-blocks, four words x four bytes per chunk,
`p += (d1*nib - m1) * x0[i]` in ascending `i`, five `shfl.down` steps.

It is a port, not a rewrite, because the point is to be able to **diff** the two numerically. Four shapes, all
bit-exact against the nvcc kernel (`OC_Q4K_FORCE_CUDA=1` pins the twin as reference):

```
rows=16   nb=1    0 of 16   rows differ, worst 0.000e+00
rows=16   nb=2    0 of 16   rows differ, worst 0.000e+00
rows=64   nb=4    0 of 64   rows differ, worst 0.000e+00
rows=4096 nb=16   0 of 4096 rows differ, worst 0.000e+00
```

Through the library API at 4096x16 (9.4 MB), card idle:

| kernel | ours (.otx) | nvcc twin |
|---|---|---|
| exact float decode | 61.04 GB/s | 60.92 GB/s |
| q8_1 + dp4a | 409.91 GB/s | 414.60 GB/s |

`oc_q4k_dp4a_is_otx()` and `oc_q4k_exact_is_otx()` both report the `.otx` kernels are live, and the exact path
still matches the CPU oracle (`tests/q4k_gemv_test`).

### The shape pair that found a real bug

The first version was **bit-exact for `nb=1` and 16 of 16 wrong for `nb=2`**. The x-base read `b*32` floats
where the twin uses `b*OC_QK_K` (256) — so every block past the first read another block's activations. At
`nb=1` the term is zero and the bug is invisible. This is why the runner sweeps four shapes including a
single-block one: a shape where a term vanishes proves nothing about it.

Also recorded: the harness's first run reported a reference of exactly zero, because `scales[]` was left at
`calloc` zeros, which makes `d1 = m1 = 0`. The zero-guard refused to compare, which is the behaviour wanted —
a zero reference is a broken test, not a fast kernel.

## Correction: I was using `nvcc`/`ptxas` as the oracle. They are gone.

Everything above was validated against a kernel built by `nvcc`, and several checks used `ptxas` to confirm our
PTX was acceptable. That is the wrong loop twice over: it puts the NVIDIA toolchain in the build, and it makes
their assembler the authority on whether our output is valid. Both are removed:

| what | before | now |
|---|---|---|
| decode kernels | `ocq4k_kernel.cu` via `nvcc` | `q4k_dp4a.otx`, `q4k_exact.otx`, `q8_1.otx`, `fp32_matvec.otx` via `ocgen` |
| build step | `nvcc -ptx` | none — `tests/build_q4k.sh` runs `ocgen` only |
| exact-decode reference | nvcc kernel | **CPU oracle**, `oc_q4k_dequant` in `ocquant.h`, double precision |
| dp4a reference | nvcc kernel | **CPU oracle**, q8_1 quantised on the host |
| quantiser reference | nvcc kernel | **host reference**, compared byte for byte |
| PTX acceptance | `ptxas -cubin` | the driver loads and runs it; that is the only judge |

`libocblas/ocq4k_host.c` now loads three `ocgen`-produced modules and nothing else, and refuses if any is
missing rather than running a partial set.

### The guard is a refusal

`tests/no_nvidia_toolchain_test.sh` strips comments, then fails on any `nvcc`/`ptxas` in command position in
any build or test script, and fails if `libocblas` still includes an `nvcc`-generated header. Its first run
found a real violation I had not noticed: `achievements.sh` was probing `ptxas` (locally and over ssh) to claim
"assembler-valid PTX". That claim is now made on our own evidence — `ocgen` emits it and the driver runs it —
and the ptxas probe is deleted.

### Validated without the toolchain

```
quantiser      0 of 512 blocks differ, 0 of 20480 bytes   (vs host reference)
exact decode   0 of 4096 rows differ, worst 0.000e+00      (vs CPU oracle, 4 shapes)
dp4a decode    0 of 4096 rows differ, worst 9.108e-08      (vs CPU oracle; q8_1 is the 1.75e-04 effect)
library        PASS vs CPU reference; 410 GB/s decode, 7975 GFLOP/s GEMM
```

One measurement worth restating: the fp32 bandwidth control kernel also came from `nvcc` before. It is now
`libocblas/fp32_matvec.otx`, so the control that says "the decode is not memory-bound" is ours too.
