# Spec oc-0009 — exported API surface per library, and our coverage of it

Measured with `nm -D --defined-only` on CUDA 11.4.48. This is the list a drop-in
replacement has to answer to, and the honest denominator for every "we replaced cuBLAS"
claim in this repo.

## 1. The surface

| library | exports | prefix | what it is |
|---|---:|---|---|
| `libcublas.so.11.5.2.43` | **490** | `cublas*` (489) | BLAS levels 1–3, `*Ex` family, legacy + v2 names |
| `libcublasLt.so.11.5.2.43` | **162** | `cublasLt*` (161) | descriptor-based GEMM, the path modern frameworks use |
| `libcudart.so.11.4.43` | **374** | `cuda*` (373) | CUDA runtime: memory, streams, events, graphs, launch |
| `libnvrtc.so.11.4.50` | **18** | `nvrtc*` (17) | runtime compile of CUDA C to PTX |

Total: **1044 exported entry points** across the four libraries an application normally links.

## 2. Our coverage, counted

| library | exported by us | coverage |
|---|---:|---:|
| `libcublas` | 35 (`Gemm*`, `Sgemm*`, `StrsmBatched`, handle/stream/workspace/math/pointer-mode, version, status strings) | **7 %** |
| `libcublasLt` | 20 (create/destroy, matmul desc, matrix layout, preference, algo heuristic, matmul, logger) | **12 %** |
| `libcudart` | 0 — deliberately: `ocrt` replaces it with a different API, not an ABI clone | **0 %** |
| `libnvrtc` | 0 — `ocgen` compiles `.otx`/`.cu` offline instead | **0 %** |

So the correct statement is: **`libocblas` replaces the cuBLAS entry points that a measured
consumer actually calls, which is 7 % of the library and 100 % of llama.cpp's requirement
set.** Any claim of "replaced cuBLAS" without that denominator is inflated.

## 3. Why not implement all 490

Because the remaining 455 are dominated by families nothing in scope calls:

- `cublas{C,Z,D,S}{gemm,gemv,ger,dot,axpy,scal,nrm2,...}` in four precisions × legacy and v2 names
  is already ~300 of the 490 by itself. A complex-double GEMV is not on anyone's critical path
  here.
- The `*Ex` family is what matters for mixed precision, and it is done.

Implementing all 490 blindly is exactly the failure mode this project is trying to avoid: 300
functions of untested surface, no consumer, no way to know if they are right. The rule that
follows is in `CONTRIBUTING.md`: **an entry point is implemented when a named consumer calls it,
and verified by a test that consumer's shape exercises.**

## 4. The consumer sets that decide the order

| consumer | what it needs | our state |
|---|---|---|
| llama.cpp CUDA backend (measured) | `cublasCreate/Destroy/SetStream/SetWorkspace`, `cublasSgemm{,Batched,StridedBatched}`, `cublasGemmEx`, `cublasGemmBatchedEx`, `cublasStrsmBatched`, `cublasGetVersion`, `cublasGetStatusString`, and the full `cublasLt*` descriptor path | ✅ all present, GEMM verified exact |
| PyTorch / cuDNN-style inference | `cublasLtMatmul` with epilogue fusion (bias, GELU, ReLU) | 🔨 epilogue returns `NOT_SUPPORTED` rather than computing unfused |
| Generic BLAS users | `cublasSaxpy`, `cublasSdot`, `cublasSnrm2`, `cublasSscal` | ❌ not started (trivial, untested consumer) |
| Mixed precision training | `cublasGemmEx` with `CUBLAS_COMPUTE_32F_FAST_TF32`, fp16 accumulate | 🔨 f16 kernels not built; refuses with `NOT_SUPPORTED` |

## 5. What this changes about priorities

The 374 `cuda*` runtime exports and the 18 `nvrtc*` exports are **not** gaps we should fill by
cloning. `ocrt` and `ocgen` cover the same *capability* with a smaller, auditable API, and both are
verified on hardware. Cloning `libcudart` symbol-for-symbol would add 374 untested entry points to
gain nothing the toolkit does not already have.

The real gaps, in order of who is blocked:

1. **cuBLASLt epilogue fusion** — blocks PyTorch-class consumers, and is a small, testable addition.
2. **f16 GEMM** — the ISA can already express it once `f16` load/store exist in `.otx`; blocks
   mixed-precision paths that are currently refused honestly.
3. **BLAS level 1/2** — cheap, but no consumer in this repo; wait for a test that needs it.

## 6. Method note

Every number here came from a command, not from documentation:

```
nm -D --defined-only libcublas.so.11.5.2.43 | awk '{print $3}' | grep -vE '^_' | wc -l   -> 490
```

`spec/oc-0008` holds sizes and cubin/PTX targets; this file holds the callable surface. Together
they are the map that any further implementation must be justified against.
