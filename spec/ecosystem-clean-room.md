# Clean-room plan — the full NVIDIA ecosystem

Scope: **every** NVIDIA software component a Linux machine actually runs — kernel driver, CUDA
toolkit, math libraries, profilers, graphics stack, management tools, firmware interfaces.

Method: clean-room reimplementation. A **dirty team** reverse-engineers and writes specifications;
a **clean team** implements from those specifications only. Observations and interface facts are
legitimate input (*Google v. Oracle* on interfaces, Software Directive Art. 6 on interoperability).
Decompiled code, copied tables and algorithm text are not.

---

## 0. The strategic finding, before any table

**The clean-room NVIDIA ecosystem already exists — as disconnected fragments.** The work is not to
start over; it is to *unify*. Anyone who starts from zero on "clean-room NVIDIA" is redoing 20 years
of other people's progress.

| fragment | covers | licence | maturity |
|---|---|---|---|
| `nouveau` / `nvkm` | kernel driver **+ a clean-room Resource Manager** | GPL | 20 yrs, Kepler→Ada |
| `NVK` (Mesa) | Vulkan | MIT | shipping |
| `envytools` | ISA docs, `nvdisasm`, register maps (Maxwell and earlier) | MIT | reference-grade |
| `nv_isa_solver` | Hopper/Ada instruction encodings | open | the only source for those ISAs |
| `SCALE` (Spectral Compute) | CUDA **compiler**, clean-room, LLVM-based | commercial | 7 yrs |
| `ZLUDA` | CUDA API surface on ROCm | Apache/MIT | works |
| `nvdriver` (QuixiAI) | `nvidia.ko` replacement, Rust, AI-RE'd | open | v0.1, experimental |
| **`libocblas`** (ours) | `cuBLAS` `*Ex` GEMM | GPL | ✅ working, sm_35 |
| **`open-furylibcuda`** (ours) | `libcuda` driver API + `.oc` | GPL | ✅ working |
| **`ocmc`** (ours) | `nvcc` driver + `.oc` container | GPL | ✅ working |

A unified OpenCUDA is: *our three components + clang/LLVM + nouveau + the envytools knowledge base*,
under one build and one container format. That is achievable. "Rewrite the ecosystem from scratch" is
not.

---

## 1. Full inventory, tiered by feasibility

### Tier A — already open, we only integrate ⚙️

| component | vendor form | open source |
|---|---|---|
| kernel driver + RM | `nvidia.ko`, GSP-RM firmware | `nouveau`/`nvkm` |
| Vulkan | NVIDIA proprietary ICD | `NVK` |
| OpenGL/EGL/GLX | proprietary | `Mesa` nouveau |
| CUDA compiler frontend | `nvcc`/`cicc` | `clang -x cuda` + LLVM NVPTX |
| ISA documentation | none published | `envytools`, `nv_isa_solver` |
| Primitives | `Thrust`, `CUB`, `CUTLASS`, `NVTX` | already Apache-2.0/MIT by NVIDIA |
| comms | `NCCL` | open (BSD) |

### Tier B — ours, reimplemented clean-room 🔨

| component | vendor form | our replacement | state |
|---|---|---|---|
| GEMM | `cuBLAS`, `cuBLASLt` | `libocblas` | ✅ `*Ex` on sm_35 |
| driver API | `libcuda.so` | `open-furylibcuda` | ✅ launch verified |
| compiler driver + container | `nvcc`, fatbin | `ocmc`, `.oc` | ✅ pack/put/inspect |
| runtime API | `libcudart` | `open-furylibcudart` (thin over driver) | next |
| RNG | `cuRAND` | own PCG/Philox | small |
| FFT | `cuFFT` | FFTW3 / VkFFT | integration |
| sparse/solver | `cuSPARSE`, `cuSOLVER` | own CSR/GMRES | medium |
| DNN | `cuDNN` | own kernels + oneDNN | large |
| vision/codec | `NPP`, `nvJPEG`, `cuvid` | ffmpeg + own kernels | medium |
| timeline profiler | `nsys` | `ocprof` — **we own the launch path, so timing is free** | feasible |
| memory checker | `compute-sanitizer` | `ocsan` (guard pages + instrumented PTX) | feasible |
| device debugger | `cuda-gdb` | `gdb` + clang debug info | feasible |
| management | `NVML`, `nvidia-smi` | `ocml` over DRM/sysfs | small |

### Tier C — hard, needs reverse engineering we do not yet have ⛔*

| component | why hard | what would unlock it |
|---|---|---|
| `ptxas` (PTX→SASS) | SASS encodings unpublished for recent archs | `kepleras`/`maxas` exist for old archs; `nv_isa_solver` for Ada/Hopper — a writing effort, not a discovery effort |
| counter profiler (`ncu`) | SM/DRAM hardware counters need privileged MMIO | only whatever nouveau exposes; **bounded by driver access, not effort** |
| video encode/decode engines | NVDEC/NVENC microcode is signed firmware | cannot be reimplemented; must be driven as a black box (nouveau does this) |

`⛔*` = not impossible, but the binding constraint is NVIDIA's signed firmware or undocumented
silicon, not our time.

### Tier D — legally impossible to replace ⛔

| item | why |
|---|---|
| GPU firmware (FECS/GPCCS/PMU/Booter/GSP) | signed by NVIDIA; cannot be written or redistributed. `nouveau` requires the user to supply it — this is the correct pattern for us too. |
| `ptxas` redistribution | NVIDIA licence forbids shipping it; we may only *depend* on a user-installed copy |

---

## 2. The clean-room process, applied at ecosystem scale

For **each** Tier B component:

```
   ┌──────────── dirty team ────────────┐        ┌──────── clean team ────────┐
   │  REA / revula / Ghidra / objdump   │        │  implements from spec ONLY │
   │  on the vendor binary              │        │  never opens a disassembler│
   │  output: spec/<component>.md       │───────▶│  output: src/              │
   │  (ABI, layouts, error codes,       │  spec  │                            │
   │   observable behaviour, tolerances)│  only  │                            │
   └────────────────────────────────────┘        └────────────────────────────┘
```

Rules enforced per component:

1. Specs state **what was observed**, never **how it was implemented**.
2. Every claim carries its evidence: command, binary SHA-256, output.
3. Runtime behaviour is confirmed by experiment (e.g. `LD_PRELOAD` interposition with a positive
   control), not by reading code.
4. The clean team's commit history must not contain vendor bytes.

### Evidence ledger — what we already hold

| id | component | finding | evidence |
|---|---|---|---|
| `oc-0001` | `cuBLAS` | `*Ex` family has no `sm_35` SASS; all 224 PTX blobs are `.target sm_80`; 260 `sm_35` cubins exist for the legacy families only | `spec/cublas-arch-gate.md` §3–6 |
| `oc-0001` | `cuBLAS` | rejection happens **inside `libcublas`, before any cuBLASLt setup** | `LD_PRELOAD` shims + positive control, §8 |
| `oc-0001` | `cuBLAS` | `libcublas` `DT_NEEDED libcublasLt`; `cublasGemmEx` is a dispatcher | `readelf -d`, §6a |
| `oc-0001` | `cuBLAS` | device cc arrives via **dlsym'd** `cuDeviceGetAttribute`; no static CUDA imports | `nm -D`, §6b |
| `oc-0002` | `cuBLAS` | replacement works: 6/6 `*Ex` calls pass on GT 710 with `libocblas` | `probe` run on hardware |

Every entry is a behaviour or an interface fact. None contains vendor code. That is the standard the
rest of the ecosystem work must meet.

---

## 3. Unified build target

One repository, one container, one toolchain:

```
                 ┌──────────────── opencuda ────────────────┐
  .cu/.c/.cpp ──▶│ ocmc  →  .oc                              │
  .rs/.py      ──▶│          (clang/LLVM NVPTX for lowering) │
                 └──────────────────┬───────────────────────┘
                                    ▼
                 ┌──────────── open-furylibcuda ────────────────────┐
                 │ backend: nouveau│nvidia-libcuda│mock      │
                 │ + ocprof (timeline)  + ocsan (checking)  │
                 └──────────────────┬───────────────────────┘
                                    ▼
                 nouveau.ko (GPL)  ──or──  nvidia.ko
                                    ▼
                                 GPU silicon
```

`libocblas`, `open-furylibcudart`, `libocrand`, `libocfft` all sit beside `libocblas` as `.oc`-packaged
kernel sets behind a C ABI.

---

## 4. Order of work (highest value per unit effort)

| # | step | why first |
|---|---|---|
| 1 | `open-furylibcuda` **nouveau backend** | makes the GT 710 stack open end-to-end instead of leaning on `nvidia.ko`; nothing else can be called "open" until this exists |
| 2 | `ocmc build` (clang → PTX → `.oc`) | that is the `nvcc` replacement; everything else consumes it |
| 3 | `ocprof` (timeline) | we own launches, so this is cheap and immediately useful |
| 4 | `open-furylibcudart` + `libocrand` | closes the "portable app" gap |
| 5 | `ocsan` | replaces `compute-sanitizer` at real value |
| 6 | `ptxas` alternative | the one genuinely large compiler project; only attempt with `nv_isa_solver`+`kepleras` in hand |

Tier D is excluded from all planning. Anything that requires signing firmware or redistributing
`ptxas` is out.

---

## 5. Honest size estimate

The full matrix is ~4-6 engineer-years, dominated by (6) and cuDNN-class libraries. A useful open
stack for local LLM + graphics work is steps 1-4: **3-5 months of focused work**, and steps 1-2 are
weeks each.

That is the real answer to "clean-room the whole ecosystem": not impossible, not quick, and the
first fortnight is two well-defined components — both of which we have already started.
