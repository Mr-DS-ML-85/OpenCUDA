# CUDA toolkit → OpenCUDA replacement map

Scope: replace **every** user-visible CUDA toolkit component, including `nvcc` and `nsys`.
Method: each row states what the vendor tool does, what already-open technology covers it, and
what (if anything) has to be written from scratch.

Legend: ✅ works today · 🔨 ours, in progress · ⚙️ existing open project we depend on ·
⛔ genuinely hard (no open equivalent)

---

## 1. Compiler chain — `nvcc` and friends

| vendor | what it does | replacement | status |
|---|---|---|---|
| `nvcc` | driver that splits host/device code, orchestrates compile | **`ocmc build`** (ours) | 🔨 |
| `cicc` | NVVM IR → PTX | **LLVM NVPTX backend** | ⚙️ LLVM (Apache-2.0) |
| CUDA C++ frontend | parses `__global__`, `<<<>>>`, launch syntax | **`clang++ -x cuda`** | ⚙️ Clang (Apache-2.0) |
| `ptxas` | PTX → SASS (machine code) | dependent build tool; **our SASS backend** long-term | ⚙️ for now / ⛔ later |
| `nvdisasm` | SASS → disassembly | **envytools `nvdisasm`**, `nv_isa_solver` (Hopper/Ada encodings) | ⚙️ |
| `cuobjdump` | fatbin inspector | **`ocmc inspect`** + objcopy | ✅ (ours) |
| `cu++filt` | mangled name demangling | `c++filt` / LLVM `demangle` | ⚙️ |

**Key point:** `nvcc` is *not* the hard part. Clang has a first-class CUDA frontend and the LLVM
NVPTX backend is open. The only closed-link piece is `ptxas`. For `sm_35` we simply depend on the
CUDA 11.4 `ptxas` as a build input — the same way every project depends on a linker.

## 2. Runtime & driver

| vendor | what it does | replacement | status |
|---|---|---|---|
| `libcuda.so` (driver API) | `cuInit`/`cuMemAlloc`/`cuModuleLoadData`/`cuLaunchKernel` | **`open-furylibcuda`** | ✅ running (RTX 4060: cc 8.9, 24 SMs) |
| `libcudart` (runtime API) | `cudaMalloc`/kernel launch sugar | `open-furylibcuda` thin wrapper | 🔨 |
| `nvidia.ko` (kernel driver) | PCIe/MMIO hardware access | `nouveau` (Kepler), `nvdriver` (Maxwell+) | ⚙️ |
| `.oc` container | — (no vendor equivalent) | **`ocmc`** | ✅ pack / put / inspect |

## 3. Math libraries

| vendor | replacement | status |
|---|---|---|
| `cuBLAS` | **`libocblas`** (our GEMM, all quant types) | ✅ `*Ex` family working on `sm_35` |
| `cuBLASLt` | `libocblas` + algo heuristics | 🔨 |
| `cuFFT` | FFTW3 / VkFFT | ⚙️ |
| `cuRAND` | own PCG/Philox | 🔨 |
| `cuSPARSE` | own CSR kernels | 🔨 |
| `cuSOLVER` | LAPACK-on-GPU | 🔨 |
| `cuDNN` | own kernels + oneDNN | 🔨 |
| `Thrust` / `CUB` | already open (Apache-2.0, NVIDIA-owned) | ⚙️ |
| `NVTX` | already header-only on GitHub (MIT) | ⚙️ |

## 4. Profiling & debugging — `nsys`, `ncu`, `compute-sanitizer`, `cuda-gdb`

This is where "replace everything" meets physics.

| vendor | what it does | replacement | status |
|---|---|---|---|
| `nsys` (Nsight Systems) | CPU/GPU timeline, API traces, CUPTI events | **`ocprof`**: kernel-timeline from public event timing (we own the launch path, so every launch is already instrumented) | 🔨 feasible |
| `ncu` (Nsight Compute) | per-kernel SM/DRAM **hardware counters** | SM counters require privileged perf-counter MMIO; nouveau exposes some, `nvidia.ko` does not | ⛔ partially impossible on closed driver |
| `compute-sanitizer` | racecheck / memcheck / initcheck | **`ocsan`**: can be built black-box (guard pages via UM, access logging via JIT-instrumented PTX) | 🔨 feasible |
| `cuda-gdb` | device debugging | `gdb` + clang `-g` debug info + our launch path | 🔨 feasible |
| `nvprof`, `nvvp` | deprecated by NVIDIA | not needed | — |

**Honest split:** *timeline profiling* is ours to win because we own the launch path — every
`ocLaunch` becomes a timestamp, no CUPTI needed. *Counter-level profiling* is bounded by what the
driver exposes; a fully open `ncu` equivalent needs hardware counter access NVIDIA does not give
the open driver. Any project claiming otherwise is lying.

## 5. What this means in practice

```
open-furylibcuda  (driver API)        ← replaces libcuda.so        ✅
libocblas (GEMM)              ← replaces cuBLAS *Ex        ✅
ocmc      (compiler + .oc)    ← replaces nvcc/container    🔨
clang -x cuda + LLVM NVPTX    ← replaces cicc/NVVM         ⚙️
ptxas                         ← PTX→SASS                   ⚙️ dependency (⛔ to replace)
nouveau / nvdriver            ← replaces nvidia.ko         ⚙️
ocprof    (timeline)          ← replaces nsys (timeline)   🔨
ocsan     (memory checking)   ← replaces compute-sanitizer 🔨
ncu-equivalent (counters)     ← ⛔ bounded by driver access
```

Every row is either done, in progress, an existing open dependency, or explicitly impossible-with-a
-reason. That last category is the useful one: it tells you where to spend the next year.
