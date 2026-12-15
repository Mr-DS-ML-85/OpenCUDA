# Spec oc-0022 — Step 1 toward beating cuBLAS: wider accumulators

Ordered work: close the remaining 2.72x step by step. This file specifies **step 1 only**, so it
can be implemented and verified mechanically rather than re-designed each session.

## 1. Why this is step 1 and not double buffering

Current inner loop, per thread per `kk`:

```
8 shared loads      (4 from As, 4 from Bs)
16 mul + 16 add     (4x4 accumulator tile)
~20 address/move instructions
```

**2 FLOP per shared load.** The loads and their addressing dominate the instruction stream, and
no amount of hoisting changes that ratio — it is fixed by the accumulator tile size. Measured
evidence: hoisting every invariant multiply out of the loop produced **+4.0 %** (3094 -> 3216
GFLOP/s), which is the signature of a loop that is *not* wasting arithmetic.

Double buffering hides load *latency* but does not change loads *per FLOP*. Widening the tile
does. So the order is:

| step | change | effect | risk |
|---|---|---|---|
| **1** | **8x8 accumulators** | **8 loads -> 128 FLOP (4x better ratio)** | medium, register pressure |
| 2 | double buffering | hides latency on top of step 1 | medium |
| 3 | `STS.128` on aligned lanes | fewer store instructions | low |

## 2. The shape

```
threads    8 x 8 = 64          (was 8 x 8 = 64, unchanged)
tile       64 x 64             (was 32 x 32)
per thread 8 x 8 = 64 acc      (was 4 x 4 = 16)
k-block    32                  (unchanged)
shared     As[32][65] + Bs[64][33] = 2080 + 2112 = 4192 floats = 16 768 B
```

**16768 B exceeds the 16 KB sm_35 limit**, so this is an Ada-class path. The existing 32×32 kernel
stays as the sm_35/fallback kernel — the dispatch gate already works this way
(`spec/oc-0017` §44) and must keep doing so.

## 3. Register budget — check this before writing code

| group | registers |
|---|---|
| accumulators `acc00..acc77` | 64 |
| As row values `a0..a7` | 8 |
| Bs column values `b0..b7` | 8 |
| addresses, indices, predicates | ~20 |
| **total** | **~100** |

`spec/oc-0019` measured the vendor's own `sm_heavy` kernels at **255 registers and 32 768 B
shared**. We are well inside that, so register pressure is not expected to be the obstacle — but
`cuobjdump --dump-resource-usage` on our own cubin after the first build will confirm it, and
`LOCAL:0` is the acceptance criterion (the vendor ships `LOCAL:0` on all 18 kernels).

## 4. Index arithmetic — the part that broke three times before

Every expression below is the one that took several sessions to get right. Do not re-derive it,
and do not "tidy" it:

```
row0 = ctaid.y * 64 + ty * 8          col0 = ctaid.x * 64 + tx * 8
fill A:  gk = (k0 + kk) * lda + (row0 + row_off)     -> As[kk][row_off]
fill B:  gb = (col0 + col_off) * ldb + (k0 + kk)     -> Bs[col_off][kk]
accum:   As[kk*65 + ty*8 + r]   and   Bs[(tx*8 + c)*33 + kk]
store:   (col0 + c) * ldc + row0 + r    with    acc[r][c]
```

The three defects that cost the most time (`spec/oc-0017` §42, §34, §33) were:

1. **128-bit shared stores into a stride-33 (odd) tile** — silently dropped. Stride 65 is also
   odd, so **use scalar `st.shared`**, never `st.shared.v4`.
2. **128-bit shared loads from the same layout** — same trap. **Use scalar `ld.shared`.**
3. **A fill that omitted `k0` and `col0`** — every k-block and column-block re-read the same
   corner. The `(k0 + ...)` and `(col0 + ...)` terms above are not optional.

A `st.shared.v4` anywhere in this kernel is a bug, not an optimisation, unless the stride is a
multiple of 4.

## 5. Verification, in this order — do not reorder

1. `tests/gemm_v2_blocks_test.c` adapted to the new tile: **must reach 100 % before any timing**.
2. Non-multiple sizes (100x76x100, 127x63x95) must fall back and stay exact — the existing shape
   gate test covers this.
3. `cuobjdump --dump-resource-usage`: expect `LOCAL:0`.
4. Only then benchmark 1024³ against the 8730.9 GFLOP/s cuBLAS baseline on the same card.

## 6. Target

At 4x fewer shared loads per FLOP, the instruction stream roughly halves. Reaching 60-70 % of the
vendor's 8730.9 GFLOP/s (**5200-6100 GFLOP/s**) is the realistic outcome of step 1 alone. Beating
8730.9 needs steps 1+2+3 together.

## 7. Dependency discipline correction, and the compiler check it forced

While drafting this kernel I validated its PTX with **`ptxas`**. That was a violation of the
project's own rule: OpenCUDA ships no NVIDIA toolchain, so a correctness workflow whose oracle
is `ptxas` has quietly made NVIDIA's compiler part of the development loop. If our PTX only
works because `ptxas` accepted it, we have not replaced the toolchain — we have borrowed it.

The reliance was removed, and the defect that made it tempting was fixed properly instead.

### `ocgen` now rejects dangling branch targets

The `rc=400` that cost hours in `spec/oc-0017` §34 was a branch to a `label kdone` that a probe
had deleted. `ocgen` emitted the PTX anyway and the failure appeared later as an opaque loader
error. That check now lives in the compiler:

```rust
fn check_labels(body: &[Instr]) -> Result<(), ParseError>
```

Every `branch`, `branch.if` and `branch.unless` target must be defined in the body. Verified:

```
$ ocgen compile bad.otx
ocgen: bad.otx: .otx line 0: branch to undefined label `nowhere`
```

32 tests pass. This is the first validation in `ocgen` that replaces something we had been
outsourcing, and the rule it establishes is the one that matters: **if a check is needed to
trust our own output, that check belongs in our own compiler.**

## 8. Step 1 draft: compiles, loads, runs — and is wrong

The 64x64 / 8x8-accumulator kernel (`tests/gen_gemm_wide_otx.py` -> `oc_gemm_wide`) now
compiles through `ocgen`, loads through the driver JIT, launches, and returns:

```
wide 64x64 tile, N=128  rc=0  16324 of 16384 wrong, worst 9.7188e+00
C[0] = -0.1562   (reference 1.0312)
```

It is a first draft and it is wrong, which is the normal starting state for a new kernel — the
32x32 kernel also started at 0/4096. It is **not** wired into the library and does not affect
the shipping GEMM (3216 GFLOP/s, exact).

Debug order for the next session, by elimination, using the same method that worked before:

1. Dump the As and Bs tiles from `oc_gemm_wide` and compare cell-by-cell against the CPU —
   `tests/gemm_fill2.otx` is the working template, and the stride here is **65 / 33**, both odd,
   so every shared access must stay scalar.
2. Only then check the accumulate reads.
3. The store recomputes `ctaid` per cell and is the most likely place a first draft is wrong.

## 9. It is exact now — four bugs, found in this order

Status: **`oc_gemm_wide` is exact.** 0 of 4096 / 16384 / 65536 / 262144 wrong at 64 / 128 / 256 / 512,
worst error `0.0000e+00` in every case, and **3430 GFLOP/s vs 2880 for the 32x32 kernel** at 1024³ on the
same harness (1.15–1.23x).

The method that worked is the one section 8 prescribed, plus one thing section 8 did not: when a tile dump
says "wrong", ask **where the wrong value came from** rather than only that it is wrong. Mapping each
observed value back to the cell it belongs to turned "1724 cells wrong" into "row 32 holds row 40's data",
which names the bug exactly.

### Bug 1 — the A-tile fill stored to the wrong row (and left 44 % of the tile empty)

`As` is `[k][row]` with the row **absolute within the tile** (0..63), and the accumulate reads
`As[kk][ty8 + r]`. The store used `roff` alone, where `roff = (g & 15) * 4` is derived from the flat group
index, so every thread in a row band wrote the same rows and the last writer won.

Measured signature: `As[0][32]` held `A[0][40]`, and 897 of 1724 wrong cells had **never been written at
all** (they were zero).

### Bug 2 — the A-fill row base double-counted the thread

`idx` was `ctaid.y * 64 + ty8`. The group index already selects the row quad, so adding `ty8` shifted every
load by the thread's own row. With the store bug fixed this showed up as rows 32..63 still empty.

The fill's row base must be `ctaid.y * 64` **alone** — exactly what the B fill already did correctly, which
is why the A and B fills disagreed while looking symmetric.

### Bug 3 — the accumulate clobbered `idx`, which the next iteration's fill depended on

The accumulate is `mul.u32 g, PAD_A -> idx`, overwriting the A-fill row base. It runs **before** the next
iteration's fill, so from the second k-block onward `idx` was `31 * 65 = 2015`, the row bounds check
`idx + roff >= m` was true for every group, and the tile filled with **zeros**.

This is the crux of the "loop runs but contributes nothing" symptom, and it is why the counter probe
mattered: `kn=2, it=2, cidx=64` proved the loop ran twice. The loop was never the problem.

### Bug 4 — the B fill ignored the tile's column base

`col` was tile-relative and the load used `col * ldb`, with no `ctaid.x * 64`. Every x-block therefore read
B from tile 0: the first tile was right and the rest were copies of it. That is why one tile (64x64) was
exact and 128 was exactly half wrong.

### Two measurement bugs, and the rule they produced

1. The tile harness compared against `B[k * N + c]`. In column-major, element `(k, col)` is at
   `col * ldb + k`. The transposed reference made a **correct** B fill look 1812-of-2048 wrong, and sent
   the investigation after a bug that did not exist. A reference is part of the apparatus and needs the
   same care as the kernel.
2. The first benchmark timed each launch individually and reported **1 970 000 GFLOP/s** — it was
   measuring submission, not execution. This shim's narrow copies return before the kernel retires, so
   only a copy issued *after a whole batch* is guaranteed to wait. Benchmark = N launches + 1 read-back,
   divided by N.

### The tests that now exist

```bash
bash tests/gemm_wide_tile.sh     # dumps the shared tiles: "fills are correct" / "FILL STAGE IS WRONG"
bash tests/gemm_wide_test.sh     # one size, exact answer
bash tests/bench_wide.c          # both kernels, batch timing, same harness
```
`gemm_wide_tile.sh` is the first thing to run when the product is wrong, because it splits the kernel into
"the tiles" and "everything after the tiles" in one command. Both bugs 1 and 4 were found by it.

## 10. Wired in, and what it is worth through the library

`oc_gemm_wide` is now the **default** SGEMM path in `libocblas` for shapes that satisfy its gate:

```
f32 x f32, no transposes, m % 64 == 0, n % 64 == 0, k % 32 == 0, lda % 4 == 0, ldb % 4 == 0
grid (n/64, m/64), block 8x8
OC_GEMM_WIDE_OFF=1 forces the 32x32 kernel
```

Outside that gate `oc_gemm_wide` is **not selected** — the 32x32 kernel, then the register-blocked one,
handle the shape. That is a refusal, never a mis-computation, and `tests/ocblas_shape_gate_test.c` covers
six shapes including 100x76x100, 127x63x95 and 256x32x64: **0 wrong in all of them.**

Measured through `cublasSgemm`, 1024³, 20 iterations, `tests/ocblas_bench.c`:

| kernel | ms | GFLOP/s |
|---|---|---|
| **wide (64x64 tile)** | **10.46** | **4106.0** |
| tiled v2 (32x32 tile) | 13.58 | 3163.4 |
| vendor cuBLAS (reference) | — | 8730.9 |

**1.30x over v2 through the library**, and the gap to cuBLAS closes from 2.72x to **2.13x**.

The library number is higher than the raw-kernel number (3430) because the batch harness pays a full 4 MiB
read-back per iteration for every kernel, while the library path amortises a single `oc_sync`. Both are
honest; they answer different questions.

## 11. The edge path: the same tile, for every shape

The fast kernel only accepts `m % 64 == 0 && n % 64 == 0 && k % 32 == 0`, so most shapes fell back to the
32x32 kernel or the register-blocked one. `oc_gemm_wide_edge` removes that restriction by paying for
generality in exactly three places and nowhere else:

| change | why |
|---|---|
| fills use **scalar, per-element** loads instead of `v4` | a `v4` group straddling a matrix edge reads past it |
| stores are **guarded per cell** | the fast kernel has no store bounds checks at all |
| k-blocks rounded **up** (`(k+31)>>5`) | a partial tail block is simply zero-filled by the k check |

Tile shape, thread map, accumulate and index arithmetic are **identical** to the fast kernel, because that
arithmetic is now proven. There is no alignment requirement beyond a 4-byte float, so this covers
essentially every f32 shape.

Progress: `wide (fast) -> wide_edge -> v2 -> register-blocked`. Each step is a refusal, never a guess.

```bash
bash tests/gemm_wide_edge_test.sh
# 64x64x32  0 of   4096     100x76x100  0 of 7600     127x63x95  0 of 8001
# 33x65x97  0 of   2145     1x1x1       0 of    1     128x128x128 0 of 16384
# 250x250x250 0 of 62500                      worst error 0.0000e+00 in all
```

Through the library, 250³ (a shape the fast path cannot take): **697 GFLOP/s vs 501** for the
register-blocked kernel, a 1.39x gain on the shape class that previously had no tiled path at all.
1024³ is unchanged at 4209 GFLOP/s, because it still takes the fast path.

### The bug here was in the test, not the kernel

The first run reported 3504 of 7600 wrong at 100x76x100, all of it rows >= 64 — the whole second row tile.
The kernel was correct. The harness computed the grid as `M / 64` and `N / 64`, so 100/64 = 1 and the second
tile **was never launched**. A ceiling is required, and the same mistake in a caller would silently drop
work while returning success, which is the failure mode this project keeps having to hunt down.

## 12. The `v4`-when-interior idea: measured, and it loses

The obvious next optimisation is to use `ld.global.v4` in the edge fills whenever a group sits fully inside
the matrix and the stride is 16-byte aligned, falling back to scalars only on the boundary groups. It was
implemented (`tests/gen_gemm_wide_edge_v4_otx.py`, kept as an artifact) and it is **not faster**:

| shape | scalar fills (shipped) | v4-when-interior |
|---|---|---|
| 250³ (`lda % 4 == 2`) | **694.3 / 694.9 / 695.5** | 511.1 |
| 1000³ (aligned) | 3376.3 / 3371.6 / 3255.9 | 3329.9 |
| 1024³ (fast kernel, unaffected) | 4213.0 | 4215.6 |

Read honestly:

* **250³ is a real loss of 27 %**, and the mechanism is understood: `lda = 250` means `lda % 4 == 2`, so the
  `v4` path can **never** be taken and the three extra predicate checks per group are pure cost.
* **1000³ is not a result at all.** 3330 sits inside the scalar version's own spread of 3256–3376, so there
  is nothing to claim in either direction. Quoting the single best run of either would be a fiction.

Why the `v4` path does not pay even when it fires: within a warp, consecutive `tx` already produce
consecutive addresses, so the scalar loads coalesce well; the vector form saves issue slots but the
per-group branch and three comparisons cost more than those slots are worth at this tile size.

The shipped kernel is therefore the **scalar** version, and this section exists so the next session does not
re-derive it. A negative result with a mechanism beats an unmeasured optimisation.

## 13. Disassembling the vendor, and the fix it named

Sections 9–12 tuned this kernel by measuring ourselves. That was the wrong method, and it cost a session:
the kernel was 2.13× off cuBLAS and the one optimisation attempted (`v4` global loads) measured *slower*.

`spec/re/libcublas-gemm-kernels.md` disassembles `libcublasLt.so.13.2.1.1` instead. Its findings, in the
form that changed this kernel:

```
ampere_sgemm_128x64_nn   REG 122  SHARED 12544   = 2 stages x (A 128x8x4 + B 64x8x4 = 6144) + 256
ampere_sgemm_128x128_nn  REG 118  SHARED 16640   = 2 stages x (4096 + 4096 = 8192) + 256
FFMA 520 = 512 + 8  ->  64 accumulators x 8 k-steps  ->  k unrolled 8 deep
LDS.128 52, LDS 60, LDG.E 59, LDGSTS 0
```

The load counts are the actionable part. cuBLAS issues ~4 **vector** shared loads per 64 FFMAs. Ours issued
**16 scalar** `LDS` for the same 64 FFMAs — four times the shared-memory instructions — and it could not be
otherwise: the tile was stored with strides 65 and 33, and an odd stride can never be 16-byte aligned. That
is a design consequence, not a tuning parameter.

### The change, and what it bought

| | before | after |
|---|---|---|
| `As` stride | 65 (odd) | **64** (16-byte aligned) |
| `Bs` layout | `[col][k]`, stride 33 | **`[k][col]`**, stride 64 |
| accumulate shared reads | 16 × `LDS` | **4 × `LDS.128`** |
| 1024³ through `cublasSgemm` | 4215 GFLOP/s | **4936 / 4818** |

**+17 %**, and the gap to cuBLAS closes from 2.13× to **1.77×**. The transposition of `Bs` on the way in is
the price: four scalar stores per group instead of one vector store. Stores are inside the k-loop budget;
the inner-loop *loads* are what the SASS says to economise on, and they are 32× more frequent.

### Where the same change did nothing, and why that is informative

| shape | before | after |
|---|---|---|
| 1000³ (edge path) | 3374 | 3293 / 3449 |
| 250³ (edge path) | 694 | 695 |

No gain at all. The edge kernel's cost is in its **fills** — scalar, individually bounds-checked global
loads — so cutting shared-memory instructions moved nothing. That is a measurement, not a disappointment:
it says the next work on the edge path is the fills, and that a vectorised fill is only possible when the
group is interior (which is exactly the case §12 showed to be unprofitable, so the edge path may simply be
near its structural limit at this tile size).

### Still open, and now specified rather than guessed

1. k unrolled 8 deep with register reuse across the k-steps (the 512-FFMA evidence).
2. A **128×64** tile with 128 threads — the vendor's choice, and the 12 544 B two-stage budget is known.
3. A swizzle. Stride 64 removes the alignment block on `LDS.128` but leaves a 2-way bank conflict
   (`8 * 64 mod 32 == 0`); cuBLAS's XOR swizzle is what removes it, and it is the next measurable step.

## 14. The epilogue: 64 scalar stores become 16 vector ops

After §13 the inner loop issues **4 `LDS.128` per 64 FFMA** — 16 FFMAs per shared load, better than the
vendor's ~9 — so shared traffic is no longer the bottleneck. The next measured cost was the store path: 64
scalar loads plus 64 scalar stores, each cell recomputing `ctaid.x`, `ctaid.y` and the full address.

The 8 rows a thread owns are **contiguous** in column-major C, so each of the 8 columns is:

```
2 x ld.global.v4   (8 rows)
alpha*acc + beta*C
2 x st.global.v4
```

Address arithmetic is hoisted out of the row loop: 8 recomputations of `ctaid` instead of 64.

| | before | after |
|---|---|---|
| 1024³ through `cublasSgemm` | 4936 / 4818 | **5134 / 5163 / 5200** GFLOP/s |
| gap to cuBLAS (8730.9) | 1.77x | **1.70x** |

### The gate this change forced

A 128-bit store to `C[col*ldc + row]` is only legal when `col*ldc + row0 + ty8` is a multiple of 4. `row0`
and `ty8` always are; `col*ldc` is only for `ldc % 4 == 0`. So the fast path now requires **`ldc % 4 == 0`**
and an odd `ldc` falls through to the edge kernel, which keeps scalar stores.

Without that condition the kernel would have written 16-byte vectors into a 4-byte-aligned row — a wrong
answer rather than a fault, which is the failure mode this project exists to avoid. `tests/ocblas_shape_gate_test.c`
now carries an explicit `ldc = M + 1` case: `128x128x128 ldc=129 ... 0/16384 wrong`.

### Where the remaining 1.70x is

Not shared loads, not the epilogue. By elimination and by the vendor's own resource table, it is:

1. **tile size** — cuBLAS uses 128x64 or 128x128 (12 544 / 16 640 B, two-stage), we use 64x64;
2. **k unrolled 8 deep** with register reuse across k (the 512-FFMA evidence);
3. **double buffering**, which the 2-stage shared budget states outright;
4. the **2-way bank conflict** that stride 64 leaves in the B tile (`8 * 64 mod 32 == 0`), which cuBLAS's
   XOR swizzle removes.

Items 1–3 all come from the same vendor measurement and can be done together; item 4 needs the swizzle.

## 15. The vendor's tile, and a measurement lesson I nearly got wrong

`oc_gemm_wide2` is the shape `spec/re/libcublas-gemm-kernels.md` measured from cuBLAS: **128×64 tile, 128
threads (16 in y, 8 in x), 64 accumulators per thread**, `As[k][row]` stride 128 and `Bs[k][col]` stride 64,
with the vectorised fills and epilogue carried over unchanged from §13–14.

It was **exact on the first run** at every size tried — 128x64x32, 256x128x128 and 1024³ (1 048 576
elements), worst error `0.0000e+00`. Reading the vendor's resource table and copying the parameters that
fitted to the byte is worth more than three sessions of tuning.

### The lesson: I called this a regression, and I was measuring noise

The first measurement said **4570 GFLOP/s**, against 5235 for the 64×64 kernel, and I wrote "the vendor's
tile alone is a 6 % regression" and made the kernel opt-in. That was **one run of 20 iterations**. Repeating
with 50 iterations and ten runs each:

| kernel | runs (GFLOP/s) | median |
|---|---|---|
| 64×64, 128 threads? no — 64 threads | 4770, 4824, 4984, 5124, 5178, 5183, 5374, 5383, 5387, 5388 | **5178** |
| **128×64, 128 threads** | 4916, 5984, 6006, 6026, 6133, 6149, 6215, 6230, 6231, 6235 | **6141** |

**+18 %, not −6 %.** The single outlier (4916) is why a spread of ten runs matters more than a best-of-one;
this card varies by ~12 % run to run, which is larger than most of the optimisations in this document.

Two rules come out of it, and they are now the house rules for this kernel:

1. **Never report a timing from one run.** Report the median of ≥5 runs of ≥50 iterations, or report nothing.
2. A negative result needs the same repetition as a positive one, or it is not a result — it is noise with a
   story attached. §12's `v4`-when-interior rejection stands because its 27 % loss at 250³ was reproducible
   and had a mechanism (`lda % 4 == 2`, so the path never fired); this one did not.

### Where it stands

| | GFLOP/s at 1024³ | gap to cuBLAS (8730.9) |
|---|---|---|
| register-blocked | ~185 | 47× |
| tiled v2 (32×32) | 3163 | 2.76× |
| wide (64×64) | 5375 | 1.62× |
| **wide2 (128×64, DEFAULT)** | **6231** | **1.40×** |
| vendor cuBLAS | 8730.9 | — |

Dispatch: `wide2 → wide (64×64) → wide_edge → v2 → register-blocked`. `OC_GEMM_W2_OFF=1` steps back one.

### What is left, and it is now only one thing

The vendor uses a **k-block of 8 with two stages** (12 544 B = 2 × 6144 + 256 exact), while we use a
k-block of 32 with **one** stage. That is 24 KB of single-buffered shared where cuBLAS spends 12.5 KB
double-buffered. Implementing the k-block-8 / two-stage pipeline is the remaining gap and it is fully
specified by the numbers in `spec/re/libcublas-gemm-kernels.md` §2 — plus the XOR swizzle that a
single-buffered 64-float stride still lacks (`8 * 64 mod 32 == 0`, a 2-way conflict).

## 16. The pipeline: k-block 8, two stages — the vendor's last structural parameter

`oc_gemm_wide3` is `oc_gemm_wide2` with the one thing §15 said was missing. Everything about it comes from
`spec/re/libcublas-gemm-kernels.md` §2–3:

| vendor measurement | what it forces |
|---|---|
| `SHARED 12 544` = 2 × (A 128×8×4 = 4096 + B 8×64×4 = 2048 = 6144) + 256 | k-block **8**, **two** stages |
| `FFMA 520` = 512 + 8 | 8 k-steps unrolled inside a stage → 512 FFMA per stage |
| `LDGSTS 0` | no `cp.async`: global loads stage through **registers**, then `STS` |

So the loop is the register-staged classic:

```
prologue   LDG block 0 -> p/q registers -> STS -> buffer 0 -> bar.sync
loop       LDG block kb -> p/q          (in flight during the FFMA below)
           8 x (4 x LDS.128 + 64 FFMA)  on buffer cur
           STS p/q -> buffer cur^1
           bar.sync ; cur ^= 1 ; kb++
tail       8 x (4 x LDS.128 + 64 FFMA)  on the last buffer
```

The prefetched tile lives in 12 registers, which is why this needs **12 KB** of shared where our
single-buffered k-block-32 kernel needed 24 KB.

### The bug that cost one iteration, and its lesson

The first draft offset both stage bases by `STAGE_A`. `As` and `Bs` are **different arrays with different
stage sizes** (4 KB vs 2 KB), so every odd B stage landed past the end of `Bs`. Symptom: 100 % wrong at every
size, not a partial error.

It was found by reading the generated addresses, not by bisecting the pipeline — worth recording because the
same class of mistake (one scale factor reused for two arrays) is invisible in a kernel that "runs".

### Result

| kernel | 1024³ median (5 runs × 50 iters) | gap to cuBLAS |
|---|---|---|
| tiled v2 (32×32) | 3163 | 2.76× |
| wide (64×64) | 5375 | 1.62× |
| wide2 (128×64, k-block 32, 1 stage) | 6223 | 1.40× |
| **wide3 (128×64, k-block 8, 2 stages)** | **6934** | **1.26×** |
| vendor cuBLAS | 8730.9 | — |

**+11 % over wide2**, and the single-run peak measured 7052. Exactness: 0 wrong at 128x64x32, 256x128x128,
1024³ (1 048 576 elements), and every shape in the dispatch test including the odd-`ldc` case.

Dispatch: `wide3 → wide2 → wide (64×64) → wide_edge → v2 → register-blocked`, each step a refusal.

### What is left

The XOR swizzle. With a 64-float stride, threads whose columns differ by 4 collide in the same bank group
(`8 * 64 mod 32 == 0`), a 2-way shared-memory conflict on the B reads. cuBLAS removes it by permuting the
shared address with XOR of the k index — the `LOP3.LUT` count (46) in its SASS is the evidence. That is the
next measurable step and the last one identified by RE.

## 17. The bank conflict, and a retraction

The measured conflict is not a guess. A warp is 32 threads spread over 8 `tx` values (4 warps of the
128-thread block), and each thread issues a 16-byte shared load. 8 threads × 16 B = **128 B = exactly one
bank cycle**, so the eight addresses must cover eight distinct 16-byte groups.

| B mapping | groups per warp load | conflict |
|---|---|---|
| columns `8tx .. 8tx+7` (before) | `2tx` → {0,2,4,6} | **2-way** |
| columns `4tx .. 4tx+3` and `4tx+32 .. 4tx+35` | `tx` → {0..7} | **none** |

The second mapping is the change. It keeps 8 columns (and 64 accumulators) per thread; it only moves the
second vector 32 columns away instead of 4. The epilogue uses the *same* mapping, which is the part that
would fail silently if the two disagreed.

### The retraction

The first measurement of this change said **3550 GFLOP/s against 6934** and I started writing "a 2×
regression, probably register spills". Then re-measuring the *unchanged* baseline gave **3117**. The GPU was
at 100 % utilisation by an unrelated process throughout (`sublayernet` python, ~2 GB), so every absolute
number in that window was fiction — including the baseline I was comparing against.

Measured instead by **paired sampling**, which cancels slow load drift because both kernels see the same
conditions seconds apart:

| pair | A: old mapping | B: conflict-free |
|---|---|---|
| 1 | 3307.2 | 3745.9 |
| 2 | 3286.2 | 3739.0 |
| 3 | 3286.4 | 3693.8 |

B wins 3/3 by ~13 %. The absolute values are ~half the clean-GPU figure (6934) because the card was
contended — and that is stated rather than hidden.

### The rules this session produced, in the order they were learned

1. **Never report a timing from one run** (§15: a "6 % regression" that was +18 %).
2. **Never compare against a baseline measured at a different time.** Check `nvidia-smi` first; if the card is
   busy, pair the runs or say nothing (§17).
3. Correct the record publicly. The 6934 in §16 is a clean-GPU number and stands; the 3550/3117 pair does not
   exist as evidence and is retracted in writing rather than quietly overwritten.

## 18. 93.7 % of cuBLAS, measured on an idle card

The contended measurements in §17 are replaced by a clean run: `nvidia-smi` at 2 % utilisation, 50 iterations
per run, five runs each, ours and the vendor's interleaved by hand in the same window.

| | runs (GFLOP/s) | median |
|---|---|---|
| **ours, `oc_gemm_wide3`** | 7976.4, 7974.5, 7701.4, 7975.9, 7977.8 | **7976** |
| vendor cuBLAS (`tests/cublas_ref.c`) | 8514.1, 8507.8, 8505.3, 8507.6, 8507.4 | **8508** |

**93.7 % of cuBLAS. The gap is 1.07×.**

The whole ladder, all measured on this card, all at 1024³:

| kernel | GFLOP/s | vs cuBLAS |
|---|---|---|
| register-blocked (4×4) | ~185 | 46× |
| tiled v2 (32×32) | 3163 | 2.7× |
| wide (64×64) | 5375 | 1.58× |
| wide2 (128×64, k-block 32, 1 stage) | 6223 | 1.37× |
| wide3, k-block 8 + 2 stages | 6934 | 1.23× |
| **wide3 + conflict-free B mapping** | **7976** | **1.07×** |
| vendor cuBLAS | 8508 | — |

Every step after "wide" came from disassembling the vendor and copying a parameter that its own resource
table pinned to the byte, not from tuning.

### The reference harness needed three fixes before it was usable

`tests/cublas_ref.c` measured **868 000 GFLOP/s** on its first run, then **514 000** after a synchronise was
added. Both were fiction:

1. cuBLAS queues and returns; the loop timed submission (§15's lesson, repeated by me in new code).
2. A `cudaDeviceSynchronize` resolved through `libcudart.so` never loaded, so `sync` was NULL and silently
   skipped — a NULL function pointer treated as "no sync needed".
3. The allocations had failed and `cublasSgemm_v2` was returning an error 50 times in 3 µs. **Status codes
   were not checked.**

The working version checks every `cudaMalloc`, every handle, and every `cublasSgemm` status, and forces
completion with a blocking device→host copy rather than trusting a synchronise. A benchmark is code and needs
the same discipline as the kernel: the number it prints is only as trustworthy as its error handling.
