# RE campaign plan — the remaining binaries

**Short answer to "when will you analyse the rest of the hundreds":** not soon, and analysing all of
them is the wrong target. The metric that matters is *what fraction of a real program's dynamic imports
our libraries satisfy*, not how many ELF files we opened. This document says which binaries come next,
why, and what each one costs.

## What is actually done

| binary | size | exports | depth |
|---|---:|---:|---|
| `libcudart.so.13.1.80` | 757 KB | 445 | 44/44 llama.cpp symbols mapped; state architecture, ops-table routing, per-API state offsets |
| `libcublas.so.13.2.1.1` | 54 MB | 757 | 756/757 exports mapped; 175-row wrapper graph; forwarder patterns; state constructor |
| `libcuda.so.620.73.04` | 101 MB | 766 | 740/766 exports mapped; stub→static-pointer-table architecture; 105 error codes; 5628 internals |

Three binaries, ~156 MB read, which is roughly 6 % of the toolkit by file count and most of it by bytes.

## Why file count is the wrong unit

The toolkit is 2587 entry points across 141 files, but a llama.cpp run touches **90 distinct symbols**
and a minimal kernel run touches **17 driver entry points**. We satisfy 108 entry points today — 4.2 %
of the toolkit and **100 % of the measured GEMM requirement**.

Counting finished binaries would reward opening `libcufft.so` (361 MB, 58 exports) over the 40 exports
of `libcublasLt` that llama.cpp actually calls. Priority therefore follows dependency closure.

## Tier 1 — needed for a real llama.cpp run (do these next)

| binary | why | est. cost |
|---|---|---|
| `libcublasLt.so` (subset) | `cublasLtMatmul` is the path modern llama.cpp takes, not `cublasSgemm`. We have the transform + Lt ABI but not the matmul descriptor walk. | 3–4 sessions |
| `libnvrtc.so` | only if a caller compiles `.cu` at runtime. We have `ocgen`/`otxas`, so the useful part is the API shape, not the compiler. | 1–2 |
| `ptxjitcompiler` / `libnvidia-compiler` | sm_35 JIT, for the GT 710 path where only PTX ships. **Blocked**: needs the closed driver to load results. | blocked |

## Tier 2 — ecosystem, not llama.cpp

`libcusolver` (940 exports), `libcufft` (58), `libcurand` (28), `libcusparse`. Large, mostly
self-contained numerics. Worth doing only when a target program imports them; each is 1–2 sessions for
its **export map**, more for bodies.

## Tier 3 — not worth reversing

`libnvidia-cbl` (770 KB binary-load helper), `libnvidia-ptxjitcompiler` halves already covered, the
`libnvJitLink` family, and the 100+ test/sample `.so` files in the toolkit that no program imports.

## Measured throughput, so estimates are honest

| task | measured |
|---|---|
| symbol census (`nm -D`) | instant, exact |
| export map of a 54 MB library | one session (`libcublas-exports.txt`, 756 rows) |
| wrapper/forwarder graph | one session (175 rows / 230 edges) |
| body-level read of one function | 5–15 minutes |
| full state-machine of one library | 2–3 sessions |

So: **Tier 1 ≈ 5 sessions to a llama.cpp that runs without NVIDIA user-space.** All 141 files ≈ 30+
sessions, and most of that would be spent on libraries nothing in scope imports.

## The gating problem that dominates all of it

Every binary above is user-space. None of it makes a kernel *execute*: submission needs an open kernel
driver, and both available hosts run closed ones (`nvidia-drm` on the RTX 4060, `nvidia` 470 on the
GT 710), with `nouveau` refusing the getparam needed to proceed. Until that changes, further RE raises
API fidelity but cannot be verified end-to-end on real hardware — which is why every milestone above is
measured by contract tests against the vendor's own ABI rules rather than by running a kernel.

## Method

This is a planning document, not a measurement: the rate behind each estimate is import coverage, counted
from the symbol tables of the binaries already analysed.

## Evidence

The coverage figures here are re-derivable with the census files in this directory; the claim that matters
- 100 % of llama.cpp's measured GEMM need - is checked by the implementation passing its gates.
