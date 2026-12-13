# OpenCUDA — component status (the honest table)

**Read this before the README.** "Implemented" and "verified" are different claims. Each row states
exactly what has been proven, on what hardware, and what is still a placeholder.

Legend: ✅ verified on hardware · 🔨 real but unverified on this target · 🧱 interface only / stub ·
⬜ not started

---

## Components

| component | claim | evidence | honest status |
|---|---|---|---|
| `libocblas` | replaces cuBLAS `*Ex` GEMM on `sm_35` | 7/7 previously-`ARCH_MISMATCH` calls returned OK on GT 710 with `LD_PRELOAD` | 🔨 **correct but naive**: 16×16 tiled SIMT kernel, no quantised path, no tuning, ~1 GFLOP/s class. It fixes *availability*, not *speed*. |
| `ocgen` | emits PTX from `.otx`, **and compiles a defined `.cu` subset** | `.cu -> .otx -> PTX -> .oc -> GPU` verified: `vadd.cu` computed `c[10]=30.0` correctly on RTX 4060 | 🔨 **defined subset**: pointers/float/int params, `threadIdx.x + blockIdx.x*blockDim.x`, `if`, `for`, array load/store, `+ - *`. No shared memory, vectors, atomics, float subtraction, or reg-reg integer multiply. `.ptx` is one backend, not the format. |
| `ocmc` | `.oc` container with integrity | round-trip + CRC corruption detection, 3 tests | ✅ container works. 🧱 manifest is informational only; no signature/provenance verification. |
| `open-furylibcuda` | CUDA driver API runtime | device enumerate, ctx create, alloc, memcpy H2D/D2H/D2D, module load, function, launch, sync all return success; kernel result verified | 🔨 **single backend** (`libcuda` via dlopen). Errors not fully mapped, no streams/events/graphs, no error-string API. |
| `ocring` | user-space submission ring | 5 tests; measured 2.1 ns push / 3.5 ns submit | 🧱 **doorbell is a mock atomic store.** Real MMIO doorbell and device consumer require L10a/L10b. Do not quote 338× as a real result. |
| `ocbench` | persistent-kernel dispatch (ocsched) | one launch served 200 dispatches, 0 timeouts, latency p50 **1110 ns** vs launch **1174 ns** → tie | 🔨 mechanism proven; **not faster** because the doorbell is in host memory over PCIe. See `spec/oc-0003-persistent-dispatch.md` |
| `ocdrm` | direct DRM UAPI probe | enumerated `amdgpu` + `nvidia-drm` nodes, caps, nouveau param rejection | ✅ read-only probe only. |
| `ocbench` | measures driver dispatch behaviour | flat in arg count (1143→1203 ns for 0→16 args); rises with block count (1118 ns at 1 block → 17 µs at 16384); sync adds ~2.8 µs | ✅ measurement tool; results in `spec/oc-0002-driver-dispatch.md` |

## Reverse engineering coverage

| subsystem | RE depth | note |
|---|---|---|
| `cuBLAS` / `cuBLASLt` | **deep** | arch gate, SASS/PTX censuses, dispatch behaviour, interposition experiment with positive control |
| `libcuda.so` | **behavioural** | dispatch cost measured as a function of arg count and grid size (`spec/oc-0002-driver-dispatch.md`); internals not reverse-engineered |
| `libnvidia-gpucomp` (130 MB) | none | the real PTX→SASS compiler; the largest target and untouched |
| `nvcuvid`, `encode`, `glcore`, `eglcore`, `glvkspirv`, NVML, `nvidiactl` ABI | none | see `spec/ecosystem-re-coverage.md` (~6 % overall) |

## What is NOT built

- quantised GEMM (Q4_K/Q6_K/TQ) — the only thing that matters for real LLM speed
- any performance work; no benchmark against cuBLAS exists yet
- streams, events, graphs, streams-ordered allocator
- persistent kernels (`ocsched`), slab allocator (`ocalloc`), fence sync (`ocstream`) — **specified only**
- nouveau or `nvidiactl` backend (L10a / L10b)
- SASS encoder (L11)

| `py/oc` | Python authoring frontend emitting `.otx` | `python3 -m oc vadd` → `ocgen` → GPU **PASS** (`c[10]=30.0`) | 🔨 two kernels; emitter only, not a compiler. `py/selftest.py` gates it. |

|  Q4_K | quantised matvec (4.5 bits/weight) | **bit-exact** vs ggml oracle (1024/1024); GPU worst rel err **1.4e-06** on GT 710; **4.90 ms vs 5.27 ms fp32** carrying **7.1x less data** | 🔨 GEMV only (batch 1). Decode is ALU-bound on a 1-SM part (1.93 of ~14 GB/s), so this is a memory win, not a 7x speed win.  |

## Vendor-API audit (2026-12)

Every `.cu`/`.c` file was audited for NVIDIA includes and runtime calls. Two files still used the
vendor stack; one is now clean and verified.

| file | before | after | verified |
|---|---|---|---|
| `libocblas/ocq4k_kernel.cu` | `#include <cuda_runtime.h>` + `<<<>>>` | device-only, **zero includes** (`__global__` is a compiler builtin, not a library type) | ✅ |
| `libocblas/ocq4k_host.c` | (was inside the .cu) | loads embedded PTX via `ocrt`, launches with `oc_run` | ✅ |
| `tests/q4k_*` | `cudaMalloc`/`cudaMemcpy`/`cudaEvent` | `oc_alloc`/`oc_h2d`/`oc_now_ms` | ✅ `ldd`: no libcudart |
| `libocblas/ocblas.cu` | `cuda_runtime.h`, `cuda_fp16.h`, `cublas_v2.h` | **not yet converted** | ❌ open |

nvcc survives in exactly one role: `-ptx`, turning device code into PTX text, the same way an
assembler is used. Everything a *program* links against is ours.

## Formats

| format | role | status |
|---|---|---|
| **`.otx`** | our own ISA — the source of record | ✅ parser, serializer, round-trip test |
| **`.ptx`** | one optional backend (NVIDIA driver JITs it) | ✅ emitted; `ptxas` accepts |
| **`.cu`** | CUDA C input, compiled by our own frontend | ✅ defined subset, verified on hardware |
| **`.oc`** | container carrying all of the above | ✅ |

None of these requires clang, LLVM, nvcc or cicc.

## Rule

A component moves from 🧱 to 🔨 only when a test on real hardware passes, and from 🔨 to ✅ only when
its *performance* is measured against the vendor equivalent. No component is ✅ today except the
container format and the DRM probe.
