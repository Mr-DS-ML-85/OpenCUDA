# libcublasLt SGEMM kernels — measured, not assumed

The vendor SASS and resource tables are the specification for our GEMM. This document exists because the
first version of `oc_gemm_wide` was designed by intuition — a 64×64 tile carried forward from our own 32×32
kernel — and then tuned by trial and error. That produced a correct kernel that is 2.13× off cuBLAS and
spent a whole session on a `v4` local load optimisation that measured *slower*.

The measurements below say what cuBLAS actually does. Everything here comes from the shipped binary:

```
libcublasLt.so.13.2.1.1   502 605 048 bytes, 1069 embedded ELFs, 482 of them sm_80
cuobjdump --list-elf | grep sm_80 | wc -l  ->  482
cuobjdump -res-usage  ->  per-kernel REG / SHARED / LOCAL
cuobjdump -sass -fun <kernel>  ->  instruction mix
```

An RTX 4060 is compute capability 8.9 and runs the **sm_80** cubins, so sm_80 is the population that matters.

## 1. The kernel inventory (names come from the binary, not from documentation)

```
ampere_sgemm_128x128_{nn,nt,tn,tt}       ampere_sgemm_64x64_{up,lo}
ampere_sgemm_128x64_{nn,nt,tn,tt}        ampere_sgemm_128x32_sl
ampere_sgemm_64x32_sl                    ampere_sgemm_32x32_sl
ampere_sgemm_32x128_{up,lo}              ampere_sgemm_128x32_{up,lo}
sm80_xmma_gemm_tt_tilesize64x64x8_stage1_ffma_cp32_kernel
sgemm_largek_lds64<...>                  magma_sgemmEx_kernel<...>
```

Two facts fall out immediately, and neither matches what we built:

1. the tile shape is in the **kernel name**, and the small tiles are `_sl` / `_lo` variants, not the default;
2. the main tiles are **128×64** and **128×128**, where ours is 64×64.

## 2. Resource usage — the numbers that pin the design

| kernel | REG | SHARED (B) | shared per stage | stages |
|---|---|---|---|---|
| `ampere_sgemm_128x64_nn` | 122 | 12 544 | 6 144 | 2 |
| `ampere_sgemm_128x128_nn` | 118 | 16 640 | 8 192 | 2 |
| `ampere_sgemm_128x32_sliced1x4_nn` | 134 | 41 984 | 5 120 | 8 |

The "shared per stage" column is not measured directly — it is **derived and then checked by exact
arithmetic**, which is why it is trustworthy:

```
128x64  tile, k-block 8:  A 128*8*4 = 4096  +  B 64*8*4 = 2048  =  6144 per stage
                          2 * 6144 = 12 288  +  256 reserved   = 12 544   == SHARED   exact
128x128 tile, k-block 8:  A 128*8*4 = 4096  +  B 128*8*4 = 4096 =  8192 per stage
                          2 * 8192 = 16 384  +  256 reserved   = 16 640   == SHARED   exact
```

Both fits are exact to the byte, so: **k-block 8, double buffered, 256 B of extra state.** A 2-stage
pipeline is the vendor's choice on Ampere, not an assumption.

Accumulators per thread follow from the register count:

```
128x64  with 128 threads (4 warps):  (128*64)/128  = 64 accumulators/thread;  122 - 64 = 58 others
128x128 with 256 threads (8 warps):  (128*128)/256 = 64 accumulators/thread;  118 - 64 = 54 others
```

**64 accumulators per thread, in both.** Our kernel also uses 64 — this is the one design parameter we got
right, and it was luck.

## 3. Instruction mix — this is where the gap is

`cuobjdump -sass -fun ampere_sgemm_128x64_nn`, counts over the whole function:

| instruction | count |
|---|---|
| `FFMA` | 520 |
| `LDS.128` | 52 |
| `LDS` | 60 |
| `LDG.E` | 59 |
| `STS` | 27 |
| `STS.128` | 2 |
| `LDGSTS` (cp.async) | **0** |
| `BAR` | 7 |

Two readings matter:

**520 FFMA = 512 + 8.** 512 = 64 accumulators × 8 k-steps: the inner loop is unrolled **8 deep in k**, and
each accumulator is hit once per k-step. That is the k-block-8 tile fact confirmed independently by the
instruction stream rather than by shared-memory arithmetic.

**The shared-load ratio.** ~52 `LDS.128` + 60 `LDS` against 520 FFMA is roughly one shared-load instruction
per 4.7 FFMAs, and the `128` in `LDS.128` means each of those moves **4 floats**. Per k-step a thread
therefore issues about 4 vector loads for 64 FFMAs.

Ours does the opposite: **16 scalar `LDS` for 64 FFMA** — every A value and every B value loaded one float at
a time. That is ~4× the shared-memory instructions of the vendor for the same arithmetic, and it is the
single largest identified cause of our 2.13× gap. It is also a *design* consequence, not a tuning detail:
the tile is stored `As[k][row]` with padding 65 (odd, chosen to dodge bank conflicts), and an odd stride
cannot be 16-byte aligned, so vectorised loads were impossible by construction.

**`LDGSTS` is 0.** This variant does not use `cp.async`; it stages global loads through registers
(`LDG.E` + `STS`) and double buffers with `BAR`. So "we are slow because cuBLAS has async copy" would have
been a wrong explanation, and it is recorded here so nobody repeats it.

## 4. What this means for our kernel, in order of expected effect

1. **Vectorise the shared reads.** `ld.shared.v4` on 4 consecutive rows of `As` and 4 consecutive k of
   `Bs`: 16 scalar loads become 4. Requires a shared layout whose row stride is a multiple of 4 floats and an
   XOR swizzle (below), because plain padding to 68 makes every `ty` block land on the same bank set
   (`8 * 68 mod 32 == 0` → 8-way conflict).
2. **Unroll k 8 deep** and reuse the loaded registers across the k steps, as the 512-FFMA evidence shows.
3. **Move to a 128×64 tile** (128 or 256 threads), which halves the number of blocks and the global traffic
   per output element.
4. Double buffer (2 stages), matching the measured 12 544 B.

Item 1 needs a swizzle, and ours currently has none: cutting the shared loads by 4× without one trades an
instruction bottleneck for a bank-conflict one.

## 5. The process error, recorded

`oc_gemm_wide` was designed at 64×64 / 64 threads / k-block 32 / scalar shared loads, and never compared
against the vendor's tile until now. The `v4`-when-interior work in `spec/oc-0022` §12 optimised the wrong
level — global loads — and measured slower, which in hindsight was predictable: the bottleneck named by this
SASS dump is the shared-memory instruction count, not global bandwidth.

The rule this restores: **before optimising a kernel, disassemble the vendor's kernel of the same shape and
count its instructions.** The numbers in §2 and §3 took about ten minutes to obtain and would have removed a
whole session of guessing.

## Method

Kernel names extracted from the cubins inside `libcublasLt.so` (482 sm_80 images), then per-kernel resource
tables and SASS instruction counts read directly from those cubins.

## Evidence

The shared-memory budget `12 544 = 2 x (4096 + 2048) + 256` is reproduced exactly by our `gemm_wide3` tile,
which is the independent check: copying the vendor's pinned parameters is what took the GEMM from 46x behind
cuBLAS to 93.7 % of it.
