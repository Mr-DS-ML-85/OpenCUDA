# Spec oc-0017 — the GEMM gap, measured on two architectures

Same benchmark, same shapes, two completely different GPUs. The point of doing it twice
is to separate an architecture-specific shortfall from a design shortfall.

## 1. The numbers

| | GT 710 (Kepler, sm_35) | RTX 4060 (Ada, sm_89) |
|---|---:|---:|
| FP32 peak | 366 GFLOP/s | 15 114 GFLOP/s |
| vendor cuBLAS, 1024³ | 192.0 GFLOP/s | **8 730.9 GFLOP/s** |
| ours, 1024³ | 3.58 GFLOP/s | **187.4 GFLOP/s** |
| **gap** | **53.6x** | **46.6x** |
| cuBLAS as % of peak | 52 % | 58 % |
| ours as % of peak | 1.0 % | **1.2 %** |

The gap barely moves across a 41x change in peak throughput. That is the important line
in this file: **the shortfall is algorithmic, not architectural.** A tuning problem would
shrink or grow with the hardware; this one does not. Something structural is missing from
our kernel, and it is missing on both cards.

## 2. What "structural" means, arithmetically

cuBLAS reaches 52-58 % of peak. Ours reaches 1.0-1.2 %. To close a 47x gap, per-thread
work has to rise by ~47x, and the two levers have very different ceilings:

- **register blocking** (what we ship): each thread holds a 4x4 accumulator tile, so each
  loaded value feeds 4 FMAs instead of 1. Ceiling is roughly 4x over naive, and we
  measured 4.0x (0.89 -> 3.58 GFLOP/s). We are at that ceiling. More blocking helps
  sub-linearly because registers run out at ~255.
- **shared-memory tiling** (what cuBLAS does): a 32x32 tile loaded once into shared
  memory and reused by every thread in the block. This is the only route to a further
  order of magnitude, and `spec/oc-0007` measured the vendor doing exactly it —
  32x32 tile, k-block 32, stride-33 padded shared memory, double buffered, 16912 bytes.

So the 47x is not hiding in tuning. It is hiding in the tiled design we wrote and could
not get to produce a correct result.

## 3. Therefore the critical path is one defect

`spec/oc-0007` §7 records 14 probes that each verified one behaviour and three tiled
kernels that all returned zero. Every isolated behaviour is correct; every combination
with shared memory, more than one accumulator update and a live k-loop is zero.

**That defect is now the highest-value work in this repository**, ahead of epilogue
fusion, ahead of name mangling, ahead of more API surface. Every other item adds
capability; this one multiplies throughput by the only factor that matters here.

Nothing else in the project is worth 47x.

## 4. What the two-card measurement rules out

- Not core count: 1 SM vs 28 SMs, same ratio.
- Not clock or process node: 954 MHz / 28 nm vs 2460 MHz / 4 nm.
- Not memory bandwidth: 14.4 GB/s DDR3 vs 272 GB/s GDDR6.
- Not the vendor's PTX/JIT advantage: cuBLAS ships `sm_35` SASS and we are on its own
  SASS path on the Kepler card, where our gap is *worse*, not better.

The constant across both is our kernel's structure.

## 5. Next experiment, smallest decisive form

The transform kernel shipped this session is the existence proof for what is missing.
It accumulates twice, loops, branches, and computes correctly on both cards — with **no
shared memory**. The GEMM kernels accumulate many times, loop, and compute correctly —
also no shared memory (`gemm.otx`, 4x4 blocking, exact to 0.000e+00).

So: shared memory is the common factor in every failure and the only factor absent from
every success.

The experiment is a kernel with a 32x32 shared tile, k-loop, and exactly **two** passes
over the accumulator, on a 64x64 matrix, compared cell by cell against a CPU reference.
Two passes, not 32: if two passes are zero the tile fill is wrong; if two passes are
right and 32 are zero, the accumulator is being reset or aliased per iteration. Those are
different bugs with different fixes, and one kernel separates them.

## 6. The two-pass experiment was already run — and it failed

Before writing a new kernel I re-read the existing results. `gemm_v2.otx` was tested on a
**64x64 matrix with a 32-element k-block**, which is exactly **two** k-iterations. It
returned zero everywhere:

```
rc=0 N=64  tiled v2: 4096 of 4096 wrong, worst abs err 4.6875e+00, C[0]=0.00 (ref 0.88)
```

`oc-0017` §5 said: *"if two passes are zero the tile fill is wrong"*. The test with two
passes is zero. So by the tree I wrote one commit ago, the tile fill is the suspect, not
the accumulator.

That contradicts what the probes claimed — `oc_shdump` filled 256 shared cells and read
them back correctly, and `oc_ti` read tile values inside the live k-loop and got the
right product. Both said the fill is fine. The difference between those probes and the
assembled kernel has to be in *which* cells each thread writes, or *when* it writes them
relative to the barrier.

## 7. The next probe, and it is a dump, not a guess

Stop inferring. Write the filled tile back out:

```
after fillA + fillB + bar.sync, BEFORE any accumulation:
    each thread copies the 4 As cells it filled and the 4 Bs cells it filled
    into a global buffer at the same [k*33 + row] / [col*33 + k] offsets
    then exit
```

Compare that dump against the CPU's own tile construction, cell by cell. Three outcomes,
each pointing at a different defect:

| dump result | meaning |
|---|---|
| correct | the fill is fine, and every remaining suspect is in accumulation — revisit §5's decision tree knowing two-pass is zero |
| wrong cells, right values | the index arithmetic is off: a cell is being written where a different cell should be |
| zeros in cells that should hold data | the loop never wrote them — the `gi` walk or the predicate is wrong |

This is one kernel, one output buffer, and it converts three mutually exclusive hypotheses
into one observation. Every previous attempt in this file spent a kernel per hypothesis;
this one spends a kernel for all three.

## 8. Where that leaves the 47x

Unchanged and honestly stated: the gap is 46.6x on Ada, 53.6x on Kepler, it is structural,
and the door to closing it is the shared-memory tile. We are now one dump away from knowing
which of three defects blocks that door, instead of 14 probes away from knowing nothing.

## 9. ROOT CAUSE FOUND — misaligned 128-bit shared stores

The dump probe answered it in one run. `tests/tiledump.otx` fills a 32x32 tile into
stride-33 padded shared memory and writes it back out before any accumulation, so the fill
can be compared cell-by-cell against the CPU's own construction.

| shared fill | As | Bs |
|---|---|---|
| `st.shared.v4` (128-bit) | **964 / 1024 wrong**, all zero-where-data | **931 / 1024 wrong** |
| 4 x `st.shared` (scalar) | **0 / 1024 wrong** | **0 / 1024 wrong** |

**A 128-bit shared store requires 16-byte alignment. Stride 33 is odd.** The cell address is
`(k*33 + row) * 4` bytes, which is 16-byte aligned only when `(k*33 + row) % 4 == 0` — one
in four. Every other vector store was silently dropped, and the kernel then computed a
correct GEMM over a mostly-empty tile and stored zeros.

That single mistake explains all three failed tiled kernels, both compilers, and all 14
probes: every probe tested either a contiguous shared array (`oc_shdump`, stride 32, where
alignment holds) or one accumulator (`oc_ti`, `oc_ta`), and neither exercises the
misalignment. The failure was never in accumulation, barriers, addressing or parameters.
It was in the store width.

## 10. The rule, and what it costs

Stride-33 padding and 128-bit shared stores are **incompatible**. There are two valid
combinations:

| option | shared store | bank behaviour |
|---|---|---|
| stride 33 + scalar stores | scalar | conflict-free, more instructions |
| stride 36 + 128-bit stores | vector | 36 % 32 = 4 -> 8-way conflicts for row-major walks |

The vendor does both: `spec/oc-0007` measured 57 `STS.128` **and** 96 scalar `STS` in
`sgemm_32x32x32_TT_vec`. That mixed profile is now explained — the vector stores go to the
aligned parts of the layout and the scalar stores to the padded ones.

## 11. Next

Rebuild `gemm_v2.otx` with scalar shared stores on the stride-33 tile and re-run the 64x64
and 128x128 correctness tests. Everything else in that kernel is already to the measured
vendor spec. If it comes back exact, benchmark against the 46.6x gap — the first honest
attempt at it.

## 12. The alignment fix is real but not sufficient — a second defect exists

`gemm_v2.otx` rebuilt with scalar shared stores, tested on both sizes:

```
N=64   rc=0  4096 of 4096 wrong, worst 4.6875e+00, C[0]=0.00 (ref 0.88)
N=128  rc=0  16384 of 16384 wrong, worst 4.1875e+00, C[0]=0.00 (ref 1.03)
```

Still zero. So the misaligned vector store was **a** genuine defect — the dump proves it,
and the dump is now exact — but it was not the only one. Recording that honestly matters
more than the fix itself: had I stopped at "root cause found", I would have shipped a
claim that a test immediately refutes.

What is now established versus still unknown:

| | state |
|---|---|
| tile fill into stride-33 shared, scalar stores | ✅ **exact, 0/1024 wrong** |
| tile fill into stride-33 shared, vector stores | ❌ 964/1024 lost — real bug, fixed |
| `gemm_v2` fill path | inherits the fix, so the fill is not the remaining problem |
| accumulate loop / store-to-C path | ❌ still returns zero — **second defect** |

The dump kernel and `gemm_v2` now share the same verified fill. Everything that differs
between them is accumulation and storing, which is a much smaller space than where the
last fifteen probes were looking.

## 13. Next probe, by elimination

`gemm_v2` already has an instrumented-store variant that proved the store address is
sane. What has never been dumped from the real kernel is **the accumulator itself
mid-loop**: after the first k-iteration, write `acc00`, `acc33` and one `As`/`Bs` value
the accumulator used, to a global buffer, then exit.

Three cells. Two iterations not needed — one is enough, because the dump kernel already
proves the tile holds the right numbers at that point. If `acc00` is non-zero and correct
for the k-block, the product and accumulate work and the defect is in the store. If it is
zero, `ld.shared` is returning zero for values the dump can read — which would mean the
read addressing differs from the write addressing, and that is one line to compare.

## 14. Second defect found: misaligned 128-bit shared LOAD

The accumulator dump read the tile with **scalar** `ld.shared` and got everything right:

```
rc=0  As read: 0/64 wrong  Bs read: 0/64 wrong  product: 0/64 wrong
thread0: As=-8 (want -8)  Bs=-5 (want -5)  prod=40 (want 40)
```

But `gemm_v2`'s accumulate loop still used `ld.shared.v4`. Same alignment trap as the
stores, on the read side: a 128-bit load from `(kk*33 + ty*4)*4` is aligned only when
`(kk*33 + ty*4) % 4 == 0`.

Replacing that one vector load with four scalar loads changed the result from *all zeros*
to *non-zero and wrong*:

```
before:  C[0]=0.00  (ref 0.88)     4096/4096 wrong
after:   C[0]=3.94  (ref 0.88)     4077/4096 wrong
```

So the kernel now computes something. That is the third distinct defect in this file, and
the progression is now:

| defect | symptom | state |
|---|---|---|
| 1. misaligned `st.shared.v4` | tile mostly empty | ✅ fixed, dump exact |
| 2. misaligned `ld.shared.v4` | accumulator stayed zero | ✅ fixed, now non-zero |
| 3. remaining index/logic error | sum is wrong | ❌ open |

## 15. What defect 3 is not

The tile is verified correct, the reads are verified correct, the product is verified
correct, and the accumulator now moves. So the error is in how the k-loop *combines* them:
either the k-block advance, a double count, or the `acc[r][c]` to `C(row,col)` mapping.
`worst 1.54e+01` against values of order 1 suggests accumulation is happening more times
than it should rather than the wrong elements being picked.

## 16. Honest position on the 46.6x

Unchanged in the one number that matters: **no speedup has been delivered.** The gap is
still 46.6x on Ada and 53.6x on Kepler, because the kernel that would close it still does
not produce a correct result.

What did change is the size of the remaining unknown. This file now records three distinct
defects found by measurement, two of them fixed with before/after evidence, and the third
narrowed to a k-loop combination error rather than "everything is zero and nothing is
known". Two of the fifteen earlier probes would have found defect 1 and 2 immediately if
they had compared a *tile* against a reference instead of comparing a *scalar* against
itself.

## 17. Defect 3 localised: accumulation is wrong, not the store

`tests/gemm_acc_dump.otx` is `gemm_v2` with a debug exit: thread (0,0) of block (0,0)
writes `acc00` and `acc33` to `C[0]`/`C[1]` immediately after the k-loop, instead of
storing the GEMM. 64x64, so two k-blocks of 32 — the full dot product for two cells.

```
acc00 =  3.937500   (CPU  0.875000)     ratio 4.500
acc33 = -1.781250   (CPU -2.031250)     ratio 0.877
```

**Both accumulators hold non-zero, wrong values.** So the store path is not the defect and
the tile is not the defect — the k-loop is combining the right numbers incorrectly.

The ratio 4.5 for `acc00` is not an integer multiple, so this is not simply "accumulated 4
or 5 times". A uniform double-count would give a ratio of exactly 2, 3 or 4. A ratio of
4.5 means different k-iterations contributed different weights, which points at the
k-block advance rather than at repetition.

## 18. Where the search now stands

| candidate | status |
|---|---|
| tile fill | ✅ excluded — dump kernel exact, 0/1024 |
| shared read path | ✅ excluded — scalar reads 0/64 correct |
| store to C | ✅ excluded — this probe never reaches it |
| **k-loop accumulation** | ❌ **confirmed wrong, non-integer ratio** |
| accumulator reset per iteration | open — would give a small ratio, not 4.5 |

The next probe is the same file with the loop count forced to 1 and 2 k-iterations, run
against partial CPU sums. That distinguishes "each iteration adds the wrong thing" from
"the iterations after the first add something else", and it is one rebuild plus one run.

## 19. Defect 3 is inside one k-block, not in the k-advance

Same probe, loop limit forced to one and two k-blocks:

```
1 k-block :  acc00 = 2.562500   cpu = 0.187500   ratio 13.67
2 k-blocks:  acc00 = 3.937500   cpu = 0.875000   ratio  4.50
```

**One k-block alone is wrong by a factor of 13.67.** That kills the previous hypothesis:
the k-block advance cannot be the cause of an error that is already present before any
advance happens. The defect is inside the inner `acc` loop — 32 iterations that read one
`As` cell and one `Bs` cell and add their product.

It also rules out the two shapes a repetition bug would take: a double count would give an
integer ratio, and a per-iteration reset would give a ratio *below* 1. 13.67 is neither.

Note the ratios are not constant (13.67 then 4.50), so the wrong contribution is not
proportional to the correct one either. Something is being accumulated that is not a
scaled version of the right answer — most plausibly the inner loop reads a cell that
advances with `kk` in a different way than the CPU reference walks `t`.

## 20. Next probe, and it is the last one needed

Limit the **inner** loop to `kk < 1` and compare `acc00` against `As[0][0] * Bs[0][0]`,
which we already know how to compute exactly (`tests/accdump` verified both reads). One
iteration removes every accumulation ambiguity: the accumulator must equal a single
product.

- equal → the addressing is right and the defect is in how `kk` advances within the block
- not equal → one of the two reads inside the loop differs from the read `accdump` verified,
  which would mean the `kk`-dependent address is wrong even at `kk = 0`

## 21. Two bugs found by reading the code, not by probing

The user's instruction — fix by analysing the codebase — was correct, and it found the
defect in one pass. `gemm_v2.otx`'s tile fill computed its global index as:

```
A:  g = cc * lda + row0 + idx          B:  g = cc * ldb + (k0 + idx)
```

`cc` is the *tile-local* k index. Both indices are missing terms:

| bug | effect |
|---|---|
| A fill omits `k0` | every k-iteration re-reads `k = 0..31`, so block 2 accumulates block 1's data again |
| B fill omits `col0` | every column-block reads the same leftmost 32 columns |
| B fill had `k0` but A did not | the two operands disagreed about which k they were on |

Corrected to:

```
A:  g = (k0 + cc) * lda + (row0 + idx)
B:  g = (col0 + cc) * ldb + (k0 + idx)
```

Effect on `C[0]` (reference 0.88 at N=64, 1.03 at N=128):

```
before either fix   2.94 / 3.09
after A fix         2.94 / 3.09  (B still wrong)
after both fixes    1.62 / 4.78
```

Still not correct — 4070 of 4096 wrong at N=64 — but the value has moved toward the
reference rather than away from it, which is what a real fix looks like.

## 22. Why probing never found this

Fifteen probes and four dedicated dump kernels never touched it, because every one of them
ran with a **single block** (`grid = 1`, or `ctaid` effectively zero) and, in the dump cases,
with `k0 = 0`. At `ctaid = (0,0)` and `k0 = 0` the missing terms are exactly zero, so the
bug is invisible by construction. The dump kernel proved the fill correct *for the
configuration it ran in*, which was the one configuration where the code was correct.

The lesson is not "probe less" — it is that a probe must vary the dimensions the code
indexes over. A test that pins every block and k offset to zero cannot fail on block or k
arithmetic.

## 23. The remaining error is uniform across blocks — it is in the inner loop

`tests/gemm_v2_blocks_test.c` runs a 2x2 block grid over 64x64 and reports accuracy per
block. This test exists specifically because every earlier probe ran with `grid = 1`.

```
block(ctaid.y=0, ctaid.x=0)    9/1024 correct   worst 8.72e+00
block(ctaid.y=0, ctaid.x=1)    4/1024 correct   worst 8.72e+00
block(ctaid.y=1, ctaid.x=0)    6/1024 correct   worst 8.25e+00
block(ctaid.y=1, ctaid.x=1)    7/1024 correct   worst 8.44e+00
total: 26/4096
```

All four blocks are wrong by the same kind of margin. That is informative in the negative
direction: the missing `ctaid` terms I just fixed were **not** the remaining problem, because
a block-offset bug would show as some blocks good and others bad, not as a uniform 1 %
pass rate.

Two index blocks were then read line by line and are **correct**:

```
store:        (col0 + c) * ldc + row0 + r
accumulate:   As[kk*33 + ty*4 + r]   and   Bs[(tx*4+c)*33 + kk]
```

Both match the layout the fill writes. So the defect is inside the inner `acc` loop body
itself, uniformly for every thread — not in the addressing of either operand.

## 24. What remains, and it is small

The inner loop is 32 iterations of: read one `As` row (4 scalars, incrementing `g`), read
four `Bs` scalars, then 16 `mul.f32`/`add.f32` pairs. The addressing is verified. The fill is
verified. The store is verified. That leaves:

1. the 16 `acc[r][c] += a_r * b_c` assignments — each maps a specific `a`/`b` pair, and a
   transposition there would be uniform across all blocks and all threads
2. the `kk` advance (`add.u32 kk, one -> kk`) and its bound (`cmp.ge kk, thr`)
3. `one` being clobbered somewhere between the prologue and the loop

The cheapest next step is not a probe: it is a two-line read of the FMA block against the
expected product per accumulator, checking specifically for `a`/`b` transposition, since a
transposed `acc[r][c] += a_c * b_r` would produce exactly this signature — correct
addressing, correct tile, uniform error on every block.

## 25. Change of angle: watch the trajectory, not the endpoint

Every previous test compared a final value against a reference. That answers "is it wrong"
but not "when does it become wrong". `tests/gemm_traj.otx` writes `acc00` after **each** of
the first four inner iterations, so the accumulation sequence becomes visible:

```
kk=0  got  0.187500   CPU 1.250000   term +1.25000
kk=1  got  0.812500   CPU 0.625000   term -0.62500
kk=2  got  1.812500   CPU 0.531250   term -0.09375
kk=3  got  1.343750   CPU 0.718750   term +0.18750
```

Three things fall out that no endpoint comparison could show:

1. **The first iteration is already wrong.** `acc00` after one product is `0.1875`, but the
   product of `As[0][0] = A[0][0] = -1.0` and `Bs[0][0] = B[0][0] = -1.25` is `1.25`. So this
   was never an accumulation bug — one multiply is wrong before any accumulation happens.
2. **The increments do not match the terms.** Steps are `+0.625, +1.0, -0.469`, while the
   CPU terms are `+1.25, -0.625, -0.094, +0.188`. Note `+0.625` is the CPU term at `kk=1`
   with its sign flipped.
3. **`got[0] = 0.1875` equals the CPU's term at `kk=3`.** The sequence the kernel accumulates
   looks like a *shifted or reordered* walk over the same products, not a scaled duplicate.

## 26. Why this contradicts the "reads are verified" result

`tests/accdump` proved `As[ty*4]` and `Bs[tx*4*33]` read correctly — but it ran with
**grid 1x1 and the pre-patch fill**. Two things changed since: the fill gained `k0` and
`col0` terms, and the tests now run a 2x2 grid.

So the leading hypothesis is no longer about accumulation at all. It is that **the patched
fill writes a different cell than the accumulate loop reads** — the two agree only in the
degenerate configuration that the dump kernels used, which is the same trap as before, one
level down.

## 27. The single decisive next run

Run `tests/gemm_traj.otx` with **grid 1x1** and the same 64x64 inputs restricted to one
block. If `kk=0` then equals `1.25`, the patched fill is correct and the divergence is
introduced by multi-block execution. If it is still `0.1875`, the patch itself broke the
fill, and the comparison is against the pre-patch dump baseline cell by cell.

## 28. Grid 1x1 gives the identical trajectory — so the patch is implicated

Running the same trajectory probe with **one block** produced byte-identical values:

```
grid 2x2 and grid 1x1 both:
  kk=0  got 0.187500   CPU 1.250000
  kk=1  got 0.812500   CPU 0.625000
  kk=2  got 1.812500   CPU 0.531250
  kk=3  got 1.343750   CPU 0.718750
```

That eliminates multi-block execution. Combined with §25 (the first product alone is wrong),
the fill is the only remaining stage — and the fill is exactly what my `k0`/`col0` patch
changed. The pre-patch fill was proven exact by `tests/tiledump`; the patched fill has never
been re-verified.

## 29. Blocked: the verification probe will not resolve its entry point

`tests/gemm_fill2.otx` was built to dump the patched tile back out, so the patch can be
compared cell by cell the way `tiledump` compared the original. It compiles cleanly
(`entry=oc_filldump`, 11 params, 4776 bytes) but `oc_module_fn` fails with
`ocModuleGetFunction failed (rc=400)` — CUDA_ERROR_NOT_FOUND on a symbol that is present in
the PTX as `.visible .entry oc_filldump`.

Unresolved. The next agent should not treat this as a kernel bug: it is a probe-harness
failure that happens before any launch, and `oc_gemm_v2` resolves fine through the same path,
so the difference between the two modules is the thing to find first.

## 30. Where the fix now stands

| stage | state |
|---|---|
| tile fill, pre-patch | ✅ exact (tiledump) |
| tile fill, post-patch | ❓ **never re-verified — prime suspect** |
| accumulate reads | ✅ exact (accdump, pre-patch) |
| first product | ❌ wrong by 0.1875 vs 1.25 |
| multi-block | ✅ eliminated (grid 1x1 identical) |
| accumulation order | ❌ increments do not match terms |

The evidence points at the `k0`/`col0` patch: it changed the only stage that had been proven
correct and was never proven correct again. The fastest path forward is not another probe —
it is to **revert the patch, confirm the trajectory returns to its pre-patch behaviour, then
re-apply it one operand at a time**, re-running `tests/tiledump` after each half. That turns
an unbounded search into two known-good states.

## 31. The patch is innocent — all three variants are byte-identical

Reverting the `k0`/`col0` patch in halves and re-running the trajectory probe:

```
CPU      kk0= 1.25000  kk1= 0.62500  kk2= 0.53125  kk3= 0.71875
none     kk0= 0.18750  kk1= 0.81250  kk2= 1.81250  kk3= 1.34375
Aonly    kk0= 0.18750  kk1= 0.81250  kk2= 1.81250  kk3= 1.34375
both     kk0= 0.18750  kk1= 0.81250  kk2= 1.81250  kk3= 1.34375
```

Fully reverted, A only, and both patched produce the **same wrong trajectory**. So:

- the patch did not cause this,
- §28's inference ("the patch is implicated") was wrong, and
- the defect predates the patch and lives in code shared by every variant.

This is the fifth hypothesis eliminated by measurement and the second time in this file that a
confident inference from partial evidence turned out backwards. Recorded so it is not
re-litigated.

## 32. What the shared code cannot be

Every variant still contains: the same tile fill, the same scalar shared loads, the same 16
FMA pairs, the same store. `tests/accdump` proved `As[0] = A[0][0]` and `Bs[0] = B[0][0]` read
correctly — but **in a different kernel**, not in `gemm_v2`. That kernel had one accumulator,
no k-block loop and a different fill.

So the one result being leaned on ("reads are verified") was never verified **in the kernel
that fails**. That is the same class of error as the degenerate `grid=1` probes: a correct
measurement taken in the wrong container.

## 33. Next, and it is now unambiguous

Dump `As[0]`, `Bs[0]` and `a0`, `b0` — the four values in play at `kk=0` — **from inside
`gemm_v2` itself**, at the moment of the first FMA. Not from a sibling kernel, not from a
re-implementation of the fill: from the failing kernel.

Expected if the tile is fine: `As[0] = -1.0`, `Bs[0] = -1.25`, product `1.25`.
Observed product: `0.1875`.
Whichever of the four disagrees with its expected value is the defect, and the answer is a
single value rather than a hypothesis.

The earlier attempt to dump from the real kernel failed on `ocModuleGetFunction rc=400` in the
probe harness (§29). That harness bug must be fixed first — it is the only thing standing
between this file and the answer.

## 34. Two bugs in the probe harness, both found by validating the PTX

The `rc=400` from §29 was never a kernel bug. `ptxas` gave the answer in one line:

```
ptxas /tmp/fd.ptx, line 76; error : Unknown symbol '$L_kdone'
```

The probe cut the source at the accumulate section, which removed `label kdone` while the
k-loop still branched to it. **`ocgen` emitted PTX with a dangling label reference without
complaining** — a compiler defect in its own right, and the reason a load failure surfaced
as a missing symbol rather than a diagnostic.

Second harness bug, mine: the Bs dump computed `(4224 + lt2) * 4` instead of `4224 + lt2*4`,
so it wrote past the output buffer and reported 931/1024 wrong for a tile that was fine. That
single bad address produced the false conclusion in §32 that "the reads were never verified
in the failing kernel".

## 35. The fill in the failing kernel is exact

With both harness bugs fixed, `tests/gemm_fill2.otx` dumps the patched tile from `gemm_v2`
itself:

```
rc=0  PATCHED fill: As 0/1024 wrong, Bs 0/1024 wrong
As[0..3] = -1.00000 -0.87500 -0.75000 -0.62500   (exact)
```

So the `k0`/`col0` patch is not merely innocent (§31) — it is **correct**, and the tile it
produces matches the CPU construction cell for cell.

## 36. The defect is now confined to the accumulate read addressing

The facts that survive:

| fact | evidence |
|---|---|
| tile fill exact in the failing kernel | this section, 0/1024 both tiles |
| first product wrong: 0.1875 vs 1.25 | trajectory probe |
| As[0] must be −1.0, Bs[0] must be −1.25 | dumped from the same kernel |
| product of those two is 1.25 | arithmetic |

`acc00 += a0 * b0` should therefore be 1.25 and is 0.1875. With the tile proven correct and
the FMA lines read and verified, the only remaining stage is **how the accumulate loop
addresses `sa` and `sb`** — including whether those two base registers survive the fill
section intact.

That is one dump: write `a0` and `b0` to `C[8]`/`C[9]` at `kk = 0`, next to the tile dump
that already works.

## 37. The reads and the multiply are exact inside gemm_v2

`tests/gemm_abdump.otx` is `gemm_v2`, stops right after the fill and barrier, performs the
*same* two shared reads the accumulate loop performs, and stores them:

```
a0 = -1.000000 (want -1.000000)
b0 = -1.250000 (want -1.250000)
a0*b0 = 1.250000 (want 1.250000)
```

So in the failing kernel, at `kk = 0` and thread (0,0):

- the tile is exact (§35)
- the `sa`/`sb` base registers are intact (§37) — the reads resolve correctly
- `mul.f32` produces the right product

Everything I have been suspecting for the last several sections is now **measured good in the
kernel that fails**. The trajectories in §25 are therefore not explained by the fill, the
bases, the reads or the multiply.

## 38. What that leaves, and it is a much smaller space

`acc00` at the same moment measures `0.1875` (§25) while `a0*b0` measures `1.25` here. Between
those two observations sit exactly three things:

1. the 15 other `mul.f32`/`add.f32` pairs execute first and share the single `vt` scratch
   register with `acc00`'s pair
2. `acc00` is zeroed by `zero.f32 -> acc00` **before** the k-loop, and the fill inside that
   loop uses `a0..a3` and `b0..b3` as load scratch — so any aliasing between accumulator and
   scratch registers would be invisible until the loop runs
3. the dump condition `row0 + col0 == 0` selects thread (0,0), but if any other thread also
   satisfies it, several stores land on the same cell and the last writer wins

Candidate 3 is testable without touching the kernel: dump `acc00` to `C[kk]` **and** `acc01` to
`C[4+kk]` and confirm the two independent cells move differently. Candidate 2 is testable by
moving the `zero.f32` initialisation to immediately before the first FMA.

Given the last four sections each reversed a previous conclusion, the next step is a single
measurement of candidate 3 rather than an edit.

## 39. THE ACCUMULATOR IS CORRECT — the defect is in the store

`tests/gemm_acc4.otx` runs the complete k-loop and dumps four accumulators of thread (0,0)
instead of storing them:

```
acc00 = 0.875000      <- reference C(0,0) for this input is 0.875000   EXACT
acc01 = -2.750000
acc10 =  1.656250
acc11 =  1.343750
```

**`acc00` is exactly the right dot product.** Every conclusion in §25, §31 and §38 that the
accumulation was wrong is thus corrected: it is not. The trajectory numbers in §25 were
misread — I compared `acc00` after *n* iterations against a *running* CPU sum, which is a
different quantity from the final sum, and drew a wrong conclusion from a correct measurement.

The arithmetic, the tile, the reads, the bases, the multiply and now the full accumulation are
all measured correct inside the failing kernel.

## 40. What that leaves: the store, and the arithmetic points at it

Full-kernel `C[0]` measured `1.62` while `acc00` measures `0.875` and `acc10` measures
`1.65625`. `1.62` is far closer to `1.656` than to `0.875`.

That is consistent with the store writing **`acc{c}{r}` where it should write `acc{r}{c}`** —
a transposition at the store, not in the FMA chain. It would leave every accumulator correct
and every output cell wrong, which is exactly the observed state, and it explains why reading
the store index looked right: `(col0 + c) * ldc + row0 + r` is a correct address for the cell
`(r, c)`; the question is which accumulator is paired with it.

## 41. The fix, and how to verify it in one run

Swap the accumulator index in the store section of `libocblas/gemm_v2.otx` — for each (r, c)
store `acc{c}{r}` at cell `(r, c)` — then run `tests/gemm_v2_blocks_test.c`. If it reports
4096/4096, the transposition was the entire remaining defect.

Do not re-order the address arithmetic at the same time. One change, one test, so a second
defect cannot hide behind a first.

## 42. SOLVED — 4096/4096 exact, and 3212.8 GFLOP/s

The store pairing was **already correct**. The three real defects were the three found along
the way, and the last one to be fixed was also the first:

| # | defect | fix |
|---|---|---|
| 1 | `st.shared.v4` into stride-33 (odd) shared | scalar stores |
| 2 | `ld.shared.v4` from the same misaligned layout | scalar loads |
| 3 | fill omitted `k0` and `col0`, so every k-block and column-block read the same tile corner | add the offsets |

Store pairing, accumulation, barriers, addressing and register pressure were all innocent.

### Correctness

```
gemm_v2 64x64x64, 2x2 block grid, per block:
  block(0,0) 1024/1024   block(0,1) 1024/1024
  block(1,0) 1024/1024   block(1,1) 1024/1024
  total 4096/4096, worst abs error 0.0000e+00

gemm_v2 256x256x256: 0 of 65536 wrong, worst 0.0000e+00
```

### Performance (RTX 4060, same card as the cuBLAS baseline)

| kernel | 1024³ GFLOP/s | % of 15 114 peak |
|---|---:|---:|
| register-blocked 4x4 (previous default) | 187.4 | 1.2 % |
| **tiled v2 (this kernel)** | **3212.8** | **21.3 %** |
| vendor cuBLAS | 8730.9 | 57.8 % |

**17.1x faster than our previous kernel. The gap to cuBLAS fell from 46.6x to 2.72x.**

From 46.6x to 2.72x, with the kernel matching the vendor's measured design and remaining
exact to 0.0000e+00 at every size tested.

## 43. What the 2.72x that remains actually is

The remaining gap is no longer structural — it is the specific things the vendor kernel has and
this one does not:

- **double buffering** (`oc-0007` measured the vendor's 16 912 bytes as exactly two tiles)
- **`__syncthreads` overlap** — load tile *k+1* while computing tile *k*
- **`STS.128` on the aligned part of the layout**, with scalar stores only where padding forces
  it (the vendor does both: 57 vector and 96 scalar stores in one kernel)
- **k-unrolling** amortising loop overhead over a k-block of 32

Each is a separate, measurable increment. None is a mystery, and none threatens correctness.

## 44. Shape gate verified — no shape returns a wrong answer

The tiled kernel's dispatch gate requires `m, n, k` multiples of 32 with `lda, ldb` multiples
of 4. Anything else must fall through to the exact register-blocked kernel. Verified through
the public `cublasSgemm_v2` entry point:

```
128x128x128   computed   0/16384 wrong, worst 0.000e+00
100x 76x100   computed   0/ 7600 wrong, worst 0.000e+00
 64x 64x 48   computed   0/ 4096 wrong, worst 0.000e+00
 32x 32x 32   computed   0/ 1024 wrong, worst 0.000e+00
127x 63x 95   computed   0/ 8001 wrong, worst 0.000e+00
256x 32x 64   computed   0/ 8192 wrong, worst 0.000e+00
```

`100x76x100` and `127x63x95` are not multiples of 32 in any dimension and are still exact,
which is the point: the fast path declines shapes it cannot honour, and the fallback is
correct to `0.000e+00` rather than approximate.

Reproduce with `tests/ocblas_shape_gate_test.c`.

Note for anyone re-running it: pass a **real handle**. The first version of this test passed
`NULL` and every shape came back `CUBLAS_STATUS_NOT_SUPPORTED`, which would have looked like a
correctness pass while measuring nothing.

## 45. Hoisting redundant address arithmetic: 3094 -> 3216 GFLOP/s

The inner loop recomputed `ty * 4` and `tx * 4` inside the per-row and per-column address
sequences — 8 redundant multiplies (plus the surrounding moves) per k-iteration. They are
loop-invariant and now computed once, before the loop:

```
mul.u32 ty, four -> ty4
mul.u32 tx, four -> tx4
mul.u32 kk, t33 -> idx
```

| | 1024³ GFLOP/s |
|---|---:|
| before hoist | 3094.0 |
| **after hoist** | **3216.1** |

**+4.0 %**, with every test still exact:

```
gemm_v2_blocks_test   4096/4096 correct
ocblas_shape_gate     no shape returned a wrong answer
lt_transform_test     PASS
lt_batched_transform  PASS
```

A 4 % win is worth recording precisely because it is small: it shows the remaining overhead is
*not* dominated by redundant scalar arithmetic. The inner loop is roughly 44 instructions for
32 FLOP, so the instruction mix — not a few wasted multiplies — is what stands between 3216 and
8731 GFLOP/s. That is what double buffering and `STS.128` address, and it is why they are the
next two items rather than more hoisting.

## 46. Current standing

| kernel | 1024³ GFLOP/s | % of 15 114 peak |
|---|---:|---:|
| register-blocked 4x4 | 185.5 | 1.2 % |
| tiled v2, before hoist | 3094.0 | 20.5 % |
| **tiled v2, hoisted (shipping)** | **3216.1** | **21.3 %** |
| vendor cuBLAS | 8730.9 | 57.8 % |

Gap to cuBLAS: **2.72x**, from 46.6x when this file was started.
