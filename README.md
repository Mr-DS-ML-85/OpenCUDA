# OpenCUDA — open toolkit + open driver for NVIDIA GPUs

> **Read [`STATUS.md`](STATUS.md) first.** It states exactly what is verified on hardware, what is
> naive-but-working, and what is a stub. "Implemented" and "verified" are different claims and this
> repo does not blur them.

**Honest summary:** one component is hardware-verified for correctness (not speed), two more are
real and run kernels, and the reverse-engineering coverage of the wider NVIDIA stack is ~6 %.
See [`spec/ecosystem-re-coverage.md`](spec/ecosystem-re-coverage.md).

---

## 0. Proven so far (not theory)

A clean-room replacement for the cuBLAS `*Ex` GEMM family was built and run on a **GeForce GT 710
(GK208B, sm_35, driver 470.256.02)**:

| call | real cuBLAS 11.5 | libocblas 0.1 |
|---|---|---|
| `cublasSgemm` | OK | OK |
| `cublasGemmEx` (DEFAULT) | `ARCH_MISMATCH` | **OK** |
| `cublasGemmEx` (TENSOR_OP) | `ARCH_MISMATCH` | **OK** |
| `cublasGemmBatchedEx` n=1 | `ARCH_MISMATCH` | **OK** |
| `cublasGemmBatchedEx` n=2 | `ARCH_MISMATCH` | **OK** |
| `cublasGemmStridedBatchedEx` | `ARCH_MISMATCH` | **OK** |
| `cublasGemmEx` F16→F32 | `ARCH_MISMATCH` | **OK** |

`libocblas.so` (800 KB, `sm_35`, built with nvcc 11.4 + g++-10) exports the real cuBLAS symbols, so
it works via `LD_PRELOAD` with **zero application changes**. The cause and the RE evidence are in
`spec/cublas-arch-gate.md`.

---

## 1. Why three layers, and which one is yours

A "CUDA on Linux" stack is three separate things. Conflating them is why this project looks
impossible.

| # | Layer | Vendor artifact | Open replacement | Maturity |
|---|---|---|---|---|
| 3 | Math libraries | `libcublas`, `libcudnn` (closed SASS) | **`libocblas` (this repo)** | ✅ working, Kepler-verified |
| 2 | User-space CUDA | `libcuda.so` (driver API) + `libcudart` (runtime) | `open-furylibcuda` | 🔨 designed, not built |
| 1 | Kernel driver | `nvidia.ko` (closed) | `nvdriver` / `nouveau` | 🚧 third-party |

**Layers 2 and 3 only speak to layer 1 through ioctls.** So OpenCUDA can be a *user-space* project
that runs on top of whichever kernel driver you choose. You do **not** have to reimplement a kernel
driver to ship a CUDA toolkit.

---

## 2. The kernel driver decision (per architecture)

| target | kernel driver | why |
|---|---|---|
| **Kepler** (GT 710, GK208) | **`nouveau`** | NVIDIA's `open-gpu-kernel-modules` is **Turing+ only** — it excludes Kepler entirely. `nvdriver` targets Maxwell+. Nouveau is the only mature open driver for GK208, and its UAPI (DRM ioctls) is public. |
| Maxwell → Ada/Rubin | `nvdriver` (QuixiAI, Rust) *or* nouveau | NVDRIVER v0.1 is AI-agent-reverse-engineered from NVIDIA's 580-series driver, 43-arch table, drop-in with NVIDIA user-space libs. Experimental, not a finished `nvidia.ko`. |
| Turing+ | `open-gpu-kernel-modules` | officially open, GPL/MIT dual |

**So for the GT 710 the open stack is:**

```
libocblas  (this repo)      GEMM kernels, sm_35, no cuBLAS
    ↓  same ABI as cuBLAS
application  (llama.cpp etc.)
    ↓  driver API: cuInit / cuMemAlloc / cuLaunchKernel
open-furylibcuda   (to build)       translates driver API → nouveau DRM ioctls
    ↓  /dev/dri/renderD128
nouveau.ko (existing, GPL)  real hardware access
    ↓
GK208 silicon
```

That is a genuinely open stack end-to-end, and it is legal: nouveau is GPL, the DRM UAPI is
documented, and layer 2/3 are written from public interface specifications.

---

## 3. `.oc` container format

The toolkit's interchange unit. **Not a language** — a container. See
`../opencuda-oc-format.md` for the full byte layout.

```
.oc = header(32B) + section table + sections
sections: .manifest  .ir (LLVM bitcode, authoritative)
          optional caches: .ptx  .cubin  .spirv
          optional: .launcher (C ABI thunks)  .sig  .prov
```

Pipeline:

```
.oc → .ir → LLVM NVPTX → PTX (compute_35) → ptxas 11.4 → sm_35 cubin → cuModuleLoadData
                                          ↑ user-installed, never redistributed
```

**Key legal shortcut:** `ptxas` in CUDA 11.4 still emits `sm_35`. The single hardest piece of a CUDA
clone (a hand-written PTX→SASS assembler, where SCALE spent seven years) is therefore *not* on our
critical path for this target. We depend on it as a build tool, exactly as every framework does.

---

## 4. Language roles (Rust + Python, as required)

| language | role | why not the other way round |
|---|---|---|
| **Rust** | `ocmc` compiler driver, `.oc` reader/writer, `open-furylibcuda` runtime | no GC in device-adjacent code; ownership models device-allocation lifetimes; clean `extern "C"` for the cuBLAS ABI; single static binary |
| **Python** | authoring frontend + orchestration (`@oc.kernel`) | where ML users already are; must not be kernel-of-record |
| **C ABI** | boundary | so llama.cpp / PyTorch can call in without either language winning |
| ~~new syntax~~ | not needed | Rust (`rust-gpu`-style) and Python (Numba/Triton-style) both emit LLVM IR already |

---

## 5. Clean-room process (the part that keeps it shippable)

Two teams, hard wall, one-way handoff:

- **Dirty team** (REA / revula / Ghidra / objdump) inspects CUDA binaries. Output is
  `spec/*.md` — ABI, struct layouts, error codes, observed behaviour, numeric tolerances.
  **Never** decompiled listings, copied constants, or algorithm text.
- **Clean team** implements only from `spec/`. Never opens a disassembler.

Observed behaviour and interface facts are legitimate; implementations are not. That distinction is
the whole legal basis (*Google v. Oracle* on interfaces; Software Directive Art. 6 on interop).

`spec/cublas-arch-gate.md` demonstrates the standard: it records that `cublasGemmEx` returns
`ARCH_MISMATCH` before any cuBLASLt setup call, verified by `LD_PRELOAD` interposition with a
positive control — a behavioural fact, containing no vendor code.

---

## 6. Layout & status

```
opencuda/
├── README.md                 this file
├── spec/
│   └── cublas-arch-gate.md   RE output (dirty team) → clean-room input
├── libocblas/
│   └── ocblas.cu             ✅ built, hardware-verified, 6/6 *Ex calls fixed
├── open-furylibcuda/                 🔨 driver-API shim (cuInit..cuLaunchKernel) → nouveau
├── ocgen/                    ✅ pure-Rust PTX emitter (replaces nvcc/clang/LLVM)
├── ocmc/                     ✅ .oc toolchain in Rust (pack/put/inspect, 3 tests green)
├── spec/toolkit-map.md       full CUDA-toolkit replacement matrix (incl. nvcc, nsys)
└── driver/                   📋 nouveau integration notes + required ioctls
```

| milestone | state |
|---|---|
| M0 `.oc` round-trip in Rust | ✅ **done** — pack/inspect work for `.cu` `.c` `.cpp` `.rs` `.py` `.bc`/`.ll`; CRC-32 per section; corruption detected |
| M1 libocblas GEMM for pre-Volta | ✅ **done, verified on GT 710** |
| M2 `open-furylibcuda` driver API + `.oc` load + kernel launch | ✅ **done** — verified on RTX 4060, `c[10]=30.0` correct (vendor `libcuda` backend; nouveau backend pending) |
| M3 Python frontend emitting `.oc` | not started |
| M4 numeric parity harness (ULP bounds, golden inputs) | not started |

M1 is the milestone that fixes a real, reproducible bug — and it is done.

### M0 in action

```
$ ocmc pack rmsnorm.cu          # .cu, .c, .cpp, .rs, .py all accepted
packed rmsnorm.cu (cu, 109 bytes source) -> rmsnorm.oc (369 bytes container)
  backend for cu: clang++ -x cuda (LLVM NVPTX)

$ ocmc inspect rmsnorm.oc
rmsnorm.oc: valid .oc v1, flags=0x0
  .manifest       181 bytes  crc32=0x281975df
  .src            109 bytes  crc32=0x556c79a6
```

The language is recorded in the manifest with its lowering backend, so one container format
serves CUDA, C, C++, Rust and Python frontends without the loader caring which produced it.
Sources are stored in `.src`; once lowered, LLVM bitcode lands in `.ir`, which is authoritative.

### M1 + M2 in action (hardware-verified)

```
$ LD_PRELOAD=libocblas.so ./probe        # GT 710, sm_35
cublasGemmEx  F32 DEFAULT      : OK      # was ARCH_MISMATCH with real cuBLAS
cublasGemmBatchedEx F32 n=2    : OK

$ ocmc put vadd.oc .ptx=vadd.ptx         # pack a real PTX payload
$ ./oclaunch vadd.oc                     # RTX 4060
runtime  : open-furylibcuda 0.1 (OpenCUDA, clean-room)
ocModuleLoad(.oc)=0   ocLaunch=0   ocSync=0
RESULT: PASS  (c[10]=30.000000, expected 30.000000)
```

---

## 7. Zero third-party OSS — dependency policy

Hard rule: **no C/C++ third-party project is a dependency.** No clang, no LLVM, no CUTLASS, no
FFTW, no nouveau, no CUDA toolkit. Everything we ship is Rust (kernel frontends may be Python for
authoring only).

### What that changed

| was going to depend on | replaced by | why it was droppable |
|---|---|---|
| `clang -x cuda` + LLVM NVPTX | **`ocgen`** — native Rust PTX emitter | PTX is a *documented textual assembly*; a compiler is not needed to emit it |
| `ptxas` (PTX→SASS) | **nothing** — the driver JITs our PTX directly | we only needed `ptxas` for ahead-of-time SASS; JIT removes it |
| `cicc` / `nvcc` | `ocgen` + `ocmc` | same reason |
| CUDA toolkit headers | not needed | we emit PTX text, we do not compile C against CUDA headers |
| CUTLASS | own tiled GEMM in `libocblas` | already done |
| nouveau (C, GPL) | **pending**: own Rust `no_std` kernel module | the only remaining C dependency, and it is on the driver tier only |

### Current dependency surface

```
ocmc             1 package in Cargo.lock (itself), 0 external
ocgen            1 package in Cargo.lock (itself), 0 external
open-furylibcuda 1 package in Cargo.lock (itself), 0 external
libocblas        no crates; compiles to sm_35 with a C++ compiler free of third-party libs
linked           libc.so.6, libgcc_s.so.1   (from Rust std — unavoidable on Linux)
runtime          libcuda.so.1               (vendor binary interface, NOT open source)
```

`libcuda.so.1` is the one non-OSS item. It is a *binary driver interface*, not a third-party OSS
project — and removing it is precisely what the Rust kernel-driver work in
`spec/ecosystem-clean-room.md` §4 step 1 targets.

### Verified zero-dep run

```
$ ocgen vadd -a sm_80 -o our-vadd.ptx     # 732 bytes, emitted by our Rust
$ ocmc put our-vadd.oc .ptx=our-vadd.ptx  # our container
$ oclaunch our-vadd.oc                    # our runtime
RESULT: PASS  (c[10]=30.000000, expected 30.000000)
```

---

## 8. The WireGuard rule — a hard code budget

WireGuard beats OpenVPN because it is ~4k lines instead of ~600k: smaller attack surface, auditable
in an afternoon, no configuration maze. OpenCUDA follows the same discipline as a **hard rule**, not
an aspiration.

### Budget (enforced, not advisory)

| component | budget | current | note |
|---|---|---|---|
| `ocgen` (.otx + PTX backend) | 900 lines | 720 | parser + emitter, no LLVM |
| `ocmc` (.oc container + CLI) | 600 lines | 443 | one format, one CRC, no deps |
| `open-furylibcuda` (driver API) | 900 lines | 444 | one backend trait |
| `libocblas` (GEMM) | 600 lines | 152 | tiled SIMT, no CUTLASS |
| **total** | **3000 lines** | **1759** | vs 136 MB of cuBLAS binary |

A change that would exceed a component's budget must first *remove* something. No exceptions.

### Rules that follow from it

1. **Zero crates.** Every `Cargo.lock` contains exactly one package: itself.
2. **No C/C++ third-party.** No clang, no LLVM, no CUTLASS, no FFTW, no nouveau.
3. **One format.** `.otx` is the source of record; PTX is one optional backend, not the model.
4. **No configuration surface.** If it needs a config file, it is doing too much.
5. **Any subsystem that cannot be described in a page of spec does not get implemented.**

### Why this list is short enough to trust

`libocblas` is **152 lines** replacing a 136 MB binary's `*Ex` family, and it passes 6/6 calls the
binary refuses. That ratio is the whole argument: most of cuBLAS's size is kernel *variants*
accumulated over ten architectures, not essential capability.

## 9. RE coverage — honest number

See `spec/ecosystem-re-coverage.md`. Measured on this machine: **341 MB across 14 NVIDIA libraries**,
of which **1 of ~17 subsystems has been deeply reverse-engineered (~6%)**.

The three findings that shape the plan:

1. The largest RE target is not CUDA — it is `libnvidia-gpucomp.so` (**130 MB**), the PTX→SASS
   compiler. Everything else we build stops at PTX until that has an open equivalent.
2. On this box `nvidia.ko` is already the **open** 620 module — the driver tier needs no RE for
   Turing+. RE is only needed for Kepler/Maxwell, where `nouveau` and `nvdriver` already exist.
3. Video/FECS/GSP firmware is **legally** closed, not technically hard. No RE produces a
   redistributable replacement.
