# NVIDIA ecosystem — RE coverage ledger

Measured on **this workstation**: RTX 4060, driver `620.73.04`, kernel module
`/lib/modules/7.0.0-48-generic/kernel/nvidia-620-open/nvidia.ko`.

This document exists because the claim "clean-room the full NVIDIA ecosystem" is worthless without a
coverage count. Here is the real inventory and how much of it we have actually reverse-engineered.

---

## 1. The measured surface

| artifact | size | purpose | RE status |
|---|---|---|---|
| `libnvidia-gpucomp.so.620.73.04` | **129,779,248 B** | the real PTX→SASS compiler + JIT (this is what `ptxas` is in the toolkit) | ⛔ **0%** |
| `libcuda.so.620.73.04` | **100,993,416 B** | driver API: context, memory, module, launch | 🔨 **~5%** (interface used, not RE'd) |
| `libnvidia-glcore.so` | 35,770,764 B | OpenGL core | ⛔ 0% (Mesa/NVK covers) |
| `libnvidia-eglcore.so` | 33,248,816 B | EGL | ⛔ 0% (Mesa covers) |
| `libnvcuvid.so` | 27,659,848 B | video decode engine driver | ⛔ 0% (signed microcode) |
| `libnvidia-glvkspirv.so` | 10,641,936 B | GL→SPIR-V, shader compiler | ⛔ 0% (NAK/Mesa covers) |
| `libnvidia-api.so.1` | 828,712 B | internal API bridge | ⛔ 0% |
| `libnvidia-glsi.so` | 603,080 B | GL state | ⛔ 0% |
| `libnvidia-fmdrv.so` | 444,496 B | fabric manager (MIG) | ⛔ 0% |
| `libnvidia-cfg.so` | 426,944 B | device config | ⛔ 0% |
| `libnvidia-fbc.so` | 360,240 B | framebuffer capture | ⛔ 0% |
| `libnvidia-encode.so` | 305,944 B | NVENC | ⛔ 0% (signed microcode) |
| `libnvidia-allocator.so` | 152,872 B | buffer allocation | ⛔ 0% |
| `libnvidia-egl-{wayland,xcb,xlib,gbm}` | ~241 KB | EGL platform glue | ⛔ 0% |
| `nvidia.ko` (620-open) | — | kernel driver | ✅ **source available — no RE needed** |
| `/lib/firmware/nvidia/620.73.04/` | — | GSP / FECS / booter firmware | ⛔ **signed, legally unreplaceable** |
| `cuBLAS` / `cuBLASLt` | 136 MB + 276 MB | GEMM | ✅ **deeply RE'd** (see `cublas-arch-gate.md`) |
| `cudnn`, `cufft`, `curand`, `cusparse`, `cusolver` | n/a on this box | math libs | not measured |

**Total measured user-space binary: ≈ 341 MB across 14 libraries.**

## 2. Honest coverage

| tier | components | deeply RE'd | interface-wired only | untouched |
|---|---|---|---|---|
| driver/kernel | 2 | 0 | 1 (`nvidia.ko` — open source) | 1 (firmware) |
| CUDA user-space | 3 | **1 (cuBLAS)** | 1 (`libcuda`) | 1 (`gpucomp`) |
| graphics | 6 | 0 | 0 | 6 |
| video/encode | 2 | 0 | 0 | 2 |
| management | 4 | 0 | 0 | 4 |

**Coverage: 1 of ~17 subsystems deeply RE'd (~6%).** Any statement that the ecosystem has been
"fully reverse engineered" is false. What we have is one component done to a defensible standard and
a specification pipeline that demonstrably works.

## 3. Three findings that change the plan

**Finding 1 — the largest RE target is not CUDA, it is `libnvidia-gpucomp` (130 MB).**
It contains the PTX→SASS compiler and JIT. Everything above it (our `.otx`, PTX, `.oc`) is
translation; this binary is the only thing that turns portable code into silicon instructions.
Until there is an open equivalent, every open stack either depends on it (via the driver) or stays
stuck at PTX. This is the real Tier C wall — bigger than cuBLAS by an order of magnitude.

**Finding 2 — on this machine the kernel driver is already open.**
`nvidia.ko` comes from `nvidia-620-open`. So for Turing+ the driver tier needs **no reverse
engineering at all** — the source exists. The RE question is only about Kepler/Maxwell, where
`nouveau` (GPL) and `nvdriver` (Rust) already occupy the space.

**Finding 3 — two subsystems are legally closed, not technically hard.**
`nvidia.ko` for Kepler must load signed NVDEC/FECS/GSP firmware. No amount of RE produces a
redistributable replacement. Any plan that includes "fully open video decode" is describing a
licence change, not an engineering project.

## 4. What "fully RE" would actually require

| queue | target | method | effort |
|---|---|---|---|
| 1 | `libcuda.so` interface + ioctl ABI | headers are public; RE only undocumented behaviour | weeks |
| 2 | `libnvidia-gpucomp` SASS encoding | `nv_isa_solver` (Ada/Hopper), envytools (≤Maxwell), differential probing | **months–years** |
| 3 | `libnvcuvid` command submission | black-box only; microcode opaque | bounded by firmware |
| 4 | NVML/management | small, mostly public API + sysfs | days |
| 5 | graphics | unnecessary — Mesa/NVK already open | — |

The useful conclusion: **items 1 and 4 are the only ones worth our time**, item 2 is a research
programme, and items 3/5 are already solved or impossible. That is a better plan than "RE
everything", and it is what the current `opencuda/` tree is actually shaped for.

## 5. Method used so far (repeatable, per component)

1. Inventory the artifact: size, ELF type, exported symbols, `DT_NEEDED`, PTX/cubin census
   (`cuobjdump --list-elf`, `strings -a | grep '.target'`).
2. Probe behaviour on real hardware with a minimal program one API family at a time.
3. Confirm causality with `LD_PRELOAD` interposition **plus a positive control**.
4. Record only observations and interface facts in `spec/`. Never vendor code.
5. Implement from the spec alone; verify numerically on hardware.

Steps 1-5 produced both `cublas-arch-gate.md` and a working `libocblas`. The same five steps apply
unchanged to `libcuda` and NVML.
