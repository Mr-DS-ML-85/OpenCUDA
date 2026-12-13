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
