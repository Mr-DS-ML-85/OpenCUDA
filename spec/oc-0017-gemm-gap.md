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
