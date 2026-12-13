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

## 5. Status and discipline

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
