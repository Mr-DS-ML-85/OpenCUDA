# Interop spec — cuBLAS Kepler (`sm_35`) GEMM gate

**Spec ID:** `spec/oc-0001`
**Team:** dirty team output (observations only — contains no implementation code, no decompiled listings)
**Date:** 2026-12-13
**Purpose:** determine *why* cuBLAS rejects `sm_35`, so a clean-room replacement can be scoped correctly.

> Clean-room rule: this document may contain observed behaviour and static facts. It must never
> contain decompiled code, copied constants, or algorithm text. The clean team implements only from
> §3 and §4.

---

## 1. Target identity

| Field | Value |
|---|---|
| File | `libcublas.so.11.5.2.43` |
| Origin | miniconda `cuda-11.4` package set, host `homecloud` |
| Size | 136,174,248 bytes |
| SHA-256 | `0971f1542e7c97d02ccc323e7099cd2cab28d73365f517905d7d32f78a4abe5d` |
| ELF | ELF64, `DYN` (shared object), x86-64 |
| Exported symbols | 490 (all versioned `@libcublas.so.11`) |
| Test device | GeForce GT 710, GK208B, compute capability **3.5**, driver 470.256.02 |

## 2. Method

- **Black-box** — a 16×16 float GEMM probe compiled `nvcc -arch=sm_35`, linked against this exact
  library, executed on the target device. One API family per run.
- **Static** — `cuobjdump --list-elf` arch census and `strings -a` PTX target scan. No
  disassembly, no decompilation.

## 3. Observations (black-box, reproducible)

Each row is one independent call on the GT 710, matrices 16×16 F32:

| # | API call | Result |
|---|---|---|
| 1 | `cublasSgemm` (legacy) | **SUCCESS** |
| 2 | `cublasGemmEx` F32/F32 compute, `GEMM_DEFAULT` | `CUBLAS_STATUS_ARCH_MISMATCH` |
| 3 | `cublasGemmEx` F32/F32 compute, `GEMM_DEFAULT_TENSOR_OP` | `CUBLAS_STATUS_ARCH_MISMATCH` |
| 4 | `cublasGemmBatchedEx` F32, `GEMM_DEFAULT`, n=1 | `CUBLAS_STATUS_ARCH_MISMATCH` |
| 5 | `cublasGemmBatchedEx` F32, `GEMM_DEFAULT`, n=2 | `CUBLAS_STATUS_ARCH_MISMATCH` |
| 6 | `cublasGemmStridedBatchedEx` F32, `GEMM_DEFAULT`, n=2 | `CUBLAS_STATUS_ARCH_MISMATCH` |
| 7 | `cublasGemmEx` F16 in / F32 compute, `GEMM_DEFAULT` | `CUBLAS_STATUS_ARCH_MISMATCH` |

**Observation 3.1** — the failure is independent of GEMM algorithm. `CUBLAS_GEMM_DEFAULT` and
`CUBLAS_GEMM_DEFAULT_TENSOR_OP` both fail.

**Observation 3.2** — the failure is independent of arithmetic type. Plain F32 (no tensor cores
required, no fp16 anywhere) fails identically to F16.

**Observation 3.3** — the failure is independent of batching shape. n=1 batched fails like n=2.

**Observation 3.4** — the failure is confined to the `*Ex` API family. Exactly one legacy entry
point (`cublasSgemm`) succeeds.

⇒ Any hypothesis involving tensor-core absence, fp16 capability, or the chosen algorithm is
excluded by 3.1–3.3.

## 4. Observations (static)

**Observation 4.1** — embedded SASS cubin census (1,840 cubins total):

| arch | cubins | | arch | cubins |
|---|---|---|---|---|
| sm_35 | 260 | | sm_70 | 225 |
| sm_50 | 226 | | sm_75 | 225 |
| sm_60 | 227 | | sm_80 | 225 |
| sm_61 | 227 | | sm_86 | 225 |

**Observation 4.2** — Kepler SASS is present and is *not* the sparsest set (260 cubins, the
largest group). "NVIDIA shipped no Kepler code" is false.

**Observation 4.3** — embedded PTX census: **224 PTX blobs, every one `.target sm_80`.** No PTX
exists for any other architecture.

**Observation 4.4** — the status string `CUBLAS_STATUS_ARCH_MISMATCH` is a single rodata string at
file offset `13291787`.

**Observation 4.5** — exported symbols include both families side by side:
`cublasSgemm_v2`, `cublasSgemmEx`, `cublasGemmEx`, `cublasGemmBatchedEx`,
`cublasGemmStridedBatchedEx`, `cublasHgemm`, etc. — all versioned `@libcublas.so.11`.

## 5. Inferences (not observed facts)

**Inference 5.1** — the `*Ex` generic GEMM kernel family has **no `sm_35` SASS**. The 260 `sm_35`
cubins belong to the legacy families reached by `cublasSgemm` and friends.

**Inference 5.2** — JIT compilation cannot rescue this. Embedding PTX only for `sm_80` (4.3) means
there is no PTX that could be JIT-ed *down* to `sm_35` — PTX can only target an architecture at or
below the device.

**Inference 5.3** — therefore the arch rejection is a **dispatch/availability** decision, not a
driver, clock, power, or silicon-capability condition. It is reachable only after argument and
device validation, since identical arguments succeed on `cublasSgemm`.

**Inference 5.4** — `ARCH_MISMATCH` is the wrong status name for this condition. The truthful
status would be *"no implementation shipped for this device"* (`NOT_SUPPORTED`). The chosen name
implies the hardware is incapable, which 4.2 and §3 disprove.

## 6. Design consequences for OpenCUDA (`.oc`)

1. **Never call cuBLAS on pre-Volta.** Scope M1 as: `libocblas` supplies GEMM for `cc < 5.0`;
   cuBLAS is used only where it actually has kernels. This removes the entire failure class.
2. **Do not rely on vendor JIT.** `.oc` carries its own arch-neutral IR and compiles ahead-of-time
   per target, so no device ever depends on vendor-embedded PTX covering it.
3. **Status codes must be honest.** `.oc` returns *"implementation absent for sm_XX"*, reserving
   "unsupported" for conditions the hardware genuinely cannot meet.
4. **Kernel availability is per-symbol, not per-library.** The observations show the same library
   can be both available and unavailable on one device. Any compatibility claim must be made per
   entry point and tested on hardware.

## 6a. Addendum — 2026-12-13, deeper static pass (MCP path)

**Observation 6a.1** — `libcublas.so.11.5.2.43` has `DT_NEEDED libcublasLt.so.11`. The exported
`cublasGemmEx` is a *thin dispatcher*, not an implementation: it validates arguments and hands the
GEMM to cuBLASLt. Any arch gate is therefore reached through Lt, not through libcublas itself.

**Observation 6a.2** — `libcublasLt.so.11.5.2.43` (276,112,080 bytes) exports 161 symbols.
Resolved addresses:

| symbol | address |
|---|---|
| `cublasLtCreate` | `0x2c1ab0` |
| `cublasLtMatmulDescCreate` | `0x5a9300` |
| `cublasLtMatmul` | `0x5ed3c0` |
| `cublasLtMatmulAlgoGetHeuristic` | `0x5ef880` |

**Observation 6a.3** — prologue of `cublasLtMatmul` (20 instructions from `0x5ed3c0`) is
structurally identical to `cublasGemmEx` at `0xb7bc90` in libcublas: six callee-saved pushes, a
`sub rsp, 0xd8` frame, arguments spilled to the frame, then two successive lazy-init/feature-flag
guards of the form `movzx eax, byte ptr [rip+imm]; test al,al; je <cold-path>` followed by
`lea rbx,[rip+imm]; movzx ecx,[rbx]; test cl,cl; je <cold-path>`.

⇒ The two libraries share a generated dispatcher skeleton. The arch decision is therefore not in
the public entry point — it is reached after lazy initialisation, inside the Lt implementation
selection path. Consistent with Inference 5.3.

**Observation 6a.4 (tooling, blocking)** — the revula MCP `offset` parameter is a **no-op**:
`revula_hexdump` and `revula_disassemble` return `offset: 0` (the ELF header) for requested
offsets 4096, 100000 and 6214592 on `libcublasLt`. File-offset analysis is therefore impossible
through that tool; only `hex_bytes` works. `revula_decompile` cannot be used on these libraries at
all: Ghidra import + decompile of a 136–276 MB ELF exceeds the MCP's fixed 60 s request ceiling.
Workaround used: slice the bytes externally, disassemble via `hex_bytes`.

## 6b. Addendum — PTX census per library (corrects Inference 5.2)

| library | PTX blobs by target | `CUBLAS_STATUS_ARCH_MISMATCH` string |
|---|---|---|
| `libcublas.so.11.5.2.43` | **224 × sm_80**, nothing else | **present** (offset `0x cacd0b`) |
| `libcublasLt.so.11.5.2.43` | sm_30 ×10, sm_70 ×1, sm_75 ×1, sm_80 ×85 | **absent** |

**Observation 6b.1** — only `libcublas` carries the `ARCH_MISMATCH` status name, so the rejection of
the `*Ex` family is **generated in libcublas**, not returned from cuBLASLt. The Lt detour is a
dead end for this question: Lt's own message is the different string *"Unsupported operation under
current compute capability"* (offset `0x1f22ca8`, referenced only from a status→string table, no
inline `lea` in `.text`).

**Correction to Inference 5.2** — "no PTX at all for sm_35, JIT impossible" is too strong.
`libcublasLt` does ship 10 PTX modules at `.target sm_30`, and `compute_30` PTX **is** JIT-able
upward to `sm_35`. The accurate statement is: *85 Lt kernels are sm_80-only and therefore
unreachable on Kepler, 10 legacy kernels are JIT-able, and `libcublas` itself ships no JIT-able PTX
for its `*Ex` kernels (all 224 blobs are `sm_80`).* The observed behaviour (every `*Ex` entry point
failing, `cublasSgemm` working) is unchanged.

**Observation 6b.2** — neither library has static CUDA imports. cuBLASLt **dlsym**s the driver at
runtime; resolved names include `cuDeviceGetAttribute`, `cuDeviceGet`, `cuDeviceGetCount`,
`cuCtxGetDevice`, `cuCtxGetLimit`. Device compute capability therefore reaches cuBLAS through
`cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_*)`, resolved dynamically — which is
why no static import reveals the gate.

## 7. Unknowns

- The exact predicate inside `libcublas` that emits `ARCH_MISMATCH` for `*Ex` while allowing
  `cublasSgemm`. Known so far: it is reached after two lazy-init flag guards in the shared
  dispatcher skeleton (`movzx eax,[rip+imm]; test al,al; je`), and the status name is local to
  `libcublas`. Not yet resolved to a comparison instruction.
- Tooling limits hit while trying: REA/Hopper timed out at startup on the 136 MB ELF (left a 4.0 GB
  orphan); revula's Ghidra path exceeds the fixed 60 s MCP ceiling; revula's `offset` parameter is a
  no-op so file-offset disassembly is impossible through it. A bare Ghidra 12.2 headless run does
  work locally (`JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64`, project dir must pre-exist, single
  instance only) but full auto-analysis of these libraries is a long-running job.
- Whether `libcublas`'s `*Ex` kernels are absent from conda's package only, or absent from NVIDIA's
  own CUDA 11.4 debs too. Not tested; §6.1 is unaffected.

## 8. Experiment performed — the gate is inside libcublas (RESOLVED)

An `LD_PRELOAD` interposer over `cublasLtCreate`, `cublasLtMatmulDescCreate` and
`cublasLtMatmulAlgoGetHeuristic` was run around the existing probe on the GT 710.

**Observation 8.1** — not one shim fired before `cublasGemmEx` returned `ARCH_MISMATCH`.
`libcublas` rejects the call **before any cuBLASLt setup occurs**.

**Observation 8.2 (positive control)** — a second interposer over `cublasGemmEx` itself fired on
every probe call (`[SHIM] cublasGemmEx called`), proving symbol interposition is live in this
process and that Observation 8.1 is a genuine negative, not a broken measurement.

**Conclusion** — the `sm_35` rejection is decided inside `libcublas`, prior to Lt handle or
heuristic creation, after the lazy-init guards observed at `0xb7bc90`/`0x5ed3c0`. No further static
archaeology is required to explain or work around the bug. This closes the last open question in
§7 that mattered.

## 9. Remaining unknown (non-blocking)

The literal comparison instruction and threshold are still unidentified. This is academic: §6.1
(never call cuBLAS below cc 5.0) is the correct engineering response regardless of which operand the
predicate tests.
- Whether the conda packaging mirrors NVIDIA's own `cuda-11.4` debs here, or whether the Ex-family
  kernels are missing only from this build. Not tested; the design consequence (§6.1) is
  unaffected either way.
- Actual throughput of any replacement path on this device. Must be measured, not assumed — the
  card is bandwidth-starved (~13.8 GB/s D2D measured) and may lose to the host CPU.
