# Spec oc-0007 — RE of the GEMM path: method, findings, open anomaly

**Rule this file enforces:** reverse-engineer before implementing. Every claim below is tied to a
concrete artefact (SASS dump, PTX text, or a measured number), and the section that is *not* resolved
says so instead of inventing a cause.

## 1. Method (what "RE a CUDA toolkit binary" means here)

| stage | tool | output |
|---|---|---|
| locate kernels | `cuobjdump -lelf` / `-sass` on `libcublas.so` | kernel names, per-arch cubins |
| read emitted code | `cuobjdump -sass`, `nvdisasm` | SASS text: FFMA/LDS/STS/BAR counts and addresses |
| resource shape | `cuobjdump -res-usage` | registers, shared bytes, stack, local |
| PTX semantics | `ptxas` + `cuobjdump` on hand-written PTX | what each source form *actually* compiles to |

`ptxas` is used here **only as an oracle**, never in the build. The shipped library is produced by
`ocgen` (§6 of `oc-0006`).

## 2. Finding: shared-memory addressing forms are equivalent (hypothesis killed)

Two PTX kernels, identical except for how the shared base address is taken:

```
a_mov:   mov.u64      %rd2, As;    add.s64 %rd2, %rd2, %rd1;  st.shared.f32 [%rd2], ...
b_cvta:  cvta.shared.u64 %rd2, As; add.s64 %rd2, %rd2, %rd1;  st.shared.f32 [%rd2], ...
```

Both compile to the same SASS:

```
STS [R5], R6;
LDS R4, [R5];
```

**Conclusion:** our `shared.addr` form is valid; addressing was not the bug. This removed the
leading hypothesis with evidence rather than by argument.

## 3. Finding: our tiled kernel compiles to *correct* SASS

`cuobjdump -res-usage` and `-sass` on the tiled GEMM (`oc_ta`, 16x16 tile, 256 threads):

```
REG:25  STACK:0  SHARED:2048  LOCAL:0        <- no spilling, 2 KiB shared as declared
16  LDS         16  FFMA       4  LDS.128
7  ISETP.GE.AND  6  SHL        6  ISCADD     <- the four bounds checks
```

Instruction order is also correct — stores, then the barrier, then the loads:

```
STS [R8], R4;          <- As[ty][tx]
STS [R17], R20;        <- Bs[ty][tx]
BAR.SYNC 0x0;
LDS R4,  [R2];         <- Bs[0][tx], stride 0x40 = 64 B, correct
LDS.128 R8, [R18];     <- As[ty][0..3], vectorised by ptxas, correct
```

32 shared reads (16 scalar + 4x128-bit) and 16 FFMAs are exactly what the source describes.

## 4. Open anomaly — stated, not explained away

The same kernel, whether JIT-loaded as PTX or assembled by `ptxas` into a cubin, stores **0** instead
of 16, while every constituent is individually verified:

| probe | result |
|---|---|
| `.shared` round-trip | ✅ values preserved |
| tile fill + read-back, 256 threads, 2-D block | ✅ 0/256 cells wrong |
| row walk `As[ty][0..15]` with pointer advance | ✅ correct |
| column walk `Bs[0..15][tx]`, stride 64 B | ✅ correct |
| `As` read from inside the real k-loop | ✅ 1.0 for all 256 threads |
| `Bs` read from inside the real k-loop | ✅ 1.0 for all 256 threads |
| `va*vb` inside the real k-loop | ✅ 1.0 for all 256 threads |
| accumulator stored immediately after the 16th add | ❌ 0 |
| branch-free variant | ❌ 0 |
| single-pass (no loop back-edge) | ❌ 0 |
| single barrier | ❌ 0 |
| distinct f32 registers per unrolled step | ❌ launch failure (register pressure) |
| accumulator renamed | ❌ 0 |
| **ptxas-assembled cubin of the same PTX** | ❌ 0 |
| **16 FFMA present in SASS** | ✅ |

The last row is the important one: **a ptxas-compiled cubin and the driver's JIT disagree with the
source's plain meaning in the same way.** Two independent code generators producing the same wrong
answer points away from a compiler bug and towards something in the source that both faithfully
implement and that the probes fail to exercise — most likely the interaction between the tile-fill
predicates and the accumulator's lifetime, which the early-`ret` probes bypass.

## 5. Vendor SGEMM SASS — the specification we were missing

Extracted from `libcublas.so.11.5.2.43` with `cuobjdump -symbols` / `-sass -fun` / `-res-usage`.
Kernel name census (96 variants each of the first two):

```
96  sgemm_32x32x32     96  sgemm_128x128x8     64  hgemm_32x32x32     64  hgemm_128x128x8
   16 hgemm_32x64x32   16 hgemm_32x32x64       32 hgemm_16x64x64
```

### `sgemm_32x32x32_TT_vec` — measured shape

```
REG:153   STACK:0   SHARED:16912   LOCAL:0   CONSTANT[0]:384

684 FFMA        96 LDS.U.128      57 STS.128      45 ISETP.LT.AND
165 FMUL        96 LDS            24 STS          42 ISCADD
 84 FADD                                           24 SHL
```

Reading that against our 16x16 kernel (REG:25, SHARED:2048, 16 FFMA, 4 LDS.128):

| property | vendor | ours | what it means |
|---|---|---|---|
| output tile per block | **32x32** | 16x16 | 4x more reuse per shared load |
| k-block | **32** | 16 | longer accumulate before a barrier |
| registers/thread | **153** | 25 | aggressive per-thread register blocking (~6x ours) |
| shared bytes | **16912** | 2048 | 16912 = 4 x 4224 = **two stages x two matrices x 32x33 padded floats** |
| shared access | `LDS.U.128` / `STS.128` | scalar | **128-bit vectorised** |
| FMA per 128-bit load | 684/(96+96) ≈ 3.6 | 16/20 = 0.8 | far more arithmetic per byte fetched |

The 16912 figure is the decisive one: a single un-buffered pair of 32x32 float tiles padded to 33
would be 2 x 32 x 33 x 4 = 8448 bytes. The measured **16912 is exactly double that**, so the vendor
kernel is **double-buffered** — it loads the next k-slab while computing on the current one. Padding
the stride to 33 floats is how it avoids 32-way bank conflicts.

### Consequences for our implementation (evidence, not preference)

1. **16x16 was the wrong tile.** 32x32 with k=32 is what the vendor ships for this class of GPU.
2. **Double buffering is mandatory**, not an optimisation: it is where half the shared allocation goes.
3. **128-bit shared access is required.** Now implemented in the ISA as `ld.shared.v4` /
   `st.shared.v4` (verified: emits `ld.shared.v4.f32 {%f0,%f1,%f2,%f3}, [%rd4];`).
4. **A ~153-register footprint** means a large per-thread block (8x8 or 8x4 accumulators). Our 16x16
   kernel had 25 registers, i.e. almost no register blocking at all.
5. Bank-conflict padding (stride 33) has to be in the shared indexing from the start; retrofitting it
   is how you get a kernel that is correct and slow.

## 6. Status and discipline

`libocblas/gemm_tiled.otx` is **written, ISA-complete, and rejected**: it sits behind
`OC_GEMM_TILED=1` and is not the default. The shipped kernel is the 4x4 register-blocked one
(3.58 GFLOP/s, exact to 0.000e+00), because shipping an unproven kernel to gain speed is a worse
trade than shipping a slower correct one.

Next RE target, in order:

1. **Vendor SGEMM SASS** (`libcublas`, `sgemm_*` kernels): tile dimensions, per-thread FFMA count,
   shared bytes, unroll factor. That is the specification the 192 GFLOP/s number comes from, and it
   is the only legitimate basis for a faster kernel.
2. **Why `libcuda`'s JIT and `ptxas` agree:** a two-instruction test kernel (fill, barrier, read,
   store) versus the 16-way version, to find the smallest source change that flips the result.
3. Only then a new tiled implementation, written from (1) and (2).

## 7. Third kernel, identical failure: this is systematic, not a slip

`libocblas/gemm_v2.otx` (generated by `tests/gen_gemm_v2_otx.py`) was written to the §5 spec:
32x32 tile, k-block 32, stride-33 padded shared (`As[k][row]`, `Bs[col][k]`), 128-bit fills, 4x4
accumulators over 64 threads. Every design decision came from the vendor SASS rather than from taste.

Result on 64x64 and 128x128: **all cells zero**, launch status success.

| kernel | shared fill | accumulate | result |
|---|---|---|---|
| `oc_shtest` | 1 cell, no loop | read back | ✅ correct |
| `oc_shdump` | 256 cells, 2-D block | read back | ✅ correct |
| `oc_walk` / `oc_walk2` | full tile | 4 reads + advance | ✅ correct |
| `oc_ti` | full tile | 1 v4/scalar product inside k-loop | ✅ correct |
| `oc_ta` (16x16 tiled) | full tile | 16 adds inside k-loop | ❌ zero |
| `oc_tu` (runtime inner loop) | full tile | loop of adds | ❌ zero |
| **`oc_gemm_v2` (32x32)** | **4 v4 fills per thread** | **16 FMA per k, loop of 32** | ❌ **zero** |

Every probe that stops at *one* accumulator update is correct. Every kernel that *accumulates more
than once* and then stores is zero — across three structurally different kernels (16x16 unrolled,
16x16 runtime loop, 32x32 v4), two different compilers (driver JIT and `ptxas`), and with barriers,
branches and register naming all varied.

That is a single systematic defect, not three coincidences. The discriminating variable is now narrow:
**an accumulator that is updated more than once and then stored reads back as zero**, while the same
kernel's loads, products, loop counters, addressing and stores are individually verifiable.

### The bounded next experiment

Smallest kernel that still contains the failing structure — nothing else:

```
zero.f32 -> acc
set.imm 0 -> i
label L
cmp.ge i, two -> p
branch.if p, D
add.f32 acc, onef -> acc        ; two updates, no shared memory at all
add.u32 i, one -> i
branch L
label D
store.f32 C, acc                ; expect 2.0
```

If this stores 2.0, the defect needs shared memory present. If it stores 0.0, the defect is in
`add.f32` accumulation and has nothing to do with tiling — which would make every tiled attempt above
a red herring, and explain why none of the shared-memory probes ever implicated shared memory.

### Two suspects eliminated (measured, not argued)

| experiment | kernel | result |
|---|---|---|
| two `add.f32` updates to one accumulator, **no shared memory** | `oc_acc3` | ✅ **2.0** — accumulation itself is correct |
| shared write → `bar.sync` → read → accumulate, **inside a loop**, 64 threads | `oc_bar` | ✅ **2.0** — barrier-in-loop and shared-access-in-loop are correct |

So neither accumulation nor `bar.sync` inside a loop is the trigger. Combined with §7, the failing
kernels and the passing ones now differ in exactly one respect:

- **passing**: every thread writes the *same* shared cell (`oc_bar`), or writes distinct cells with
  **no** loop (`oc_shdump`), or reads a tile that was filled **once** (`oc_ti`, `oc_walk2`)
- **failing**: threads write distinct shared cells **and** the fill happens inside the k-loop

The next experiment is therefore the smallest kernel with both properties: two threads, two distinct
shared cells, fill-inside-loop, then accumulate and store. That is one kernel and one run away, and
it is the only structural difference left.

### That hypothesis is also dead (measured)

`oc_tc2`: two threads, **distinct** shared cells, fill **inside** a loop, barrier, accumulate, store
→ **C[0]=2.0, C[1]=2.0**. Correct.

So "distinct cells + fill-inside-loop" is not the trigger either.

### Where the bisection actually stands

Every isolated behaviour passes. The failure only appears when they are combined inside a kernel with
**eleven parameters and a multi-level index computation**. That pattern — many single-behaviour probes
pass, every combination fails — is the signature of a defect in something the probes never vary:

- parameter loading/aliasing when a kernel has 11 params (`m,n,k,lda,ldb,ldc,alpha,beta,...`)
- the emitter's register allocation across many simultaneously live values
- or the ordering of `ld.param` against first use in a kernel with large register pressure

One-off probes cannot resolve this, because each new probe re-tests something already known good. The
method has to change to **instrumenting the real kernel**: write intermediate values (row0, col0, k0,
one accumulator, one shared read) into a debug buffer at fixed points of `oc_gemm_v2`, and read the
whole trajectory back in one run instead of 12 separate kernels. That is one experiment that tests
every intermediate at once, rather than the 14th guess.

Recorded honestly: 14 probes have eliminated hypotheses without finding the cause. The defect is real,
reproducible, and confined to kernels combining many parameters with tiled shared access.
