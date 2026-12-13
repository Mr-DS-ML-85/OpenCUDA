# Spec oc-0008 — CUDA toolkit binary inventory (RE pass)

**Purpose:** before implementing any replacement, know exactly what is being replaced. Every number
below was measured on the GT 710 box (CUDA 11.4.48, driver 470.256.02) with `stat`, `nm -D`,
`cuobjdump -lelf` and `cuobjdump -lptx`.

## 1. The libraries

| binary | size | exported syms | cubins | PTX targets |
|---|---:|---:|---:|---|
| `libcublas.so.11.5.2.43` | 276 MB | ~1.2 k | 260 (`sm_35` incl.) | **`sm_80` only** |
| `libcublasLt.so.11.5.2.43` | 276 MB | — | many | `sm_80` only |
| `libcusolver.so.11.2.0.43` | 219 MB | 940 (927 `cu*`) | 2174 | `sm_86` only |
| `libcufft.so.10.5.0.43` | 361 MB | 58 | 45 | `sm_80` only |
| `libcurand.so.10.2.5.43` | 83 MB | 28 (27 `cu*`) | 110 | `sm_86` only |
| `libnvrtc.so.11.4.50` | 45 MB | 19 | 0 | **none** (compiler, emits PTX) |
| `libnvidia-compiler.so.470.256.02` | 56 MB | — | — | driver JIT backend |
| `libnvidia-cbl.so.470.256.02` | 770 KB | — | — | binary-load helper |
| `libnvidia-cfg.so.470.256.02` | 222 KB | — | — | device config |

## 2. The tools

| tool | size | role |
|---|---:|---|
| `nvcc` | 5.8 MB | driver for the whole compile pipeline |
| `cicc` | (in `nvvm`) | C++ → NVVM IR |
| `ptxas` | 9.9 MB | PTX → SASS assembler |
| `nvlink` | 10.2 MB | links cubins across TUs |
| `fatbinary` | 278 KB | embeds cubins/PTX into the host object |
| `nvdisasm` | 33.7 MB | SASS disassembler |
| `cuobjdump` | 241 KB | ELF/PTX extractor from fat binaries |

## 3. The finding that matters (and it is toolkit-wide)

Look at the PTX columns. **Every math library ships cubins for a wide architecture range but PTX for
exactly one recent architecture.** Concretely:

- `libcublas` has 260 `sm_35` cubins — but its 224 PTX blobs are all `.target sm_80`.
- `libcufft`: 45 cubins, PTX `sm_80` only.
- `libcurand`: 110 cubins, PTX `sm_86` only.
- `libcusolver`: 2174 cubins, PTX `sm_86` only.

This turns our original `cublasGemmEx → ARCH_MISMATCH` observation (`spec/cublas-arch-gate.md`) from
a cuBLAS quirk into **a property of the entire toolkit**: below `sm_80` there is no JIT-able PTX for
the newer kernel families, so a Kepler card can only run what was pre-compiled. Anything the vendor
stopped shipping as `sm_35` SASS is unreachable — not slow, *unreachable*.

Two consequences, both load-bearing for this project:

1. **Why `libocblas` works where cuBLAS fails.** We emit PTX ourselves, and the *driver's* JIT still
   accepts `sm_35`. We are not beating the vendor at its own game; we are using a path it abandoned.
2. **Why an own PTX→SASS compiler is the real unlock (L13).** For `sm_35` there is no other route to
   maximum performance, and the vendor's own route is `libnvidia-gpucomp` (130 MB, 0 % RE).

## 4. Replacement matrix — what OpenCUDA covers today

| vendor binary | size replaced | our component | state |
|---|---:|---|---|
| `libcublas` (`*Ex` family) | 276 MB | `libocblas` | ✅ 7/7 `*Ex` calls on `sm_35`; SGEMM exact; **3.58 vs 192.0 GFLOP/s** |
| `nvcc` + `cicc` + `nvrtc` | 51 MB | `ocgen` (`.otx`, `.cu` subset) | ✅ emits PTX, no LLVM |
| `ptxas` (for our own output) | 9.9 MB | **driver JIT** | ✅ verified on two GPUs |
| `libcuda` (driver API) | — | `open-furylibcuda` | 🔨 14 entry points, vendor backend |
| `cuda_runtime` (`libcudart`) | — | `ocrt` | ✅ no `libcudart` in the link line |
| `libcufft` | 361 MB | — | ❌ not started |
| `libcusolver` | 219 MB | — | ❌ not started |
| `libcurand` | 83 MB | — | ❌ not started |
| `libnvidia-compiler` / `gpucomp` | 186 MB | — | ❌ blocked (RE)

## 5. What this inventory changes about the plan

The sizes make the priority obvious, and it is not the same order as "biggest file first":

1. **`libcublas`** — already replaced functionally; the remaining work is performance, and that work
   is specified by RE of its own SASS (`spec/oc-0007` §5), not by guesswork.
2. **The compiler path** — `nvcc`+`cicc`+`nvrtc`+`ptxas`+`nvlink`+`fabinary` is ~60 MB of tooling
   for `.cu`→PTX; `ocgen` already covers the subset we need and is the reason the toolkit is
   nvcc-free.
3. **`libcufft`/`libcusolver`/`libcurand`** — 663 MB between them, but nothing in this project needs
   them yet. Replacing them before they are needed would be exactly the "implement blindly" failure
   mode this spec exists to prevent.
