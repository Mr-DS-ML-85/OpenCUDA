# Spec oc-0006 — cuBLAS-compatible GEMM with no NVIDIA toolchain

**Goal:** any CUDA application (llama.cpp included) can run against libocblas instead of cuBLAS,
without recompilation or source changes, and without NVIDIA's compiler, runtime or math libraries in
the shipped object.

## 1. What replaced what

| was | now | proof |
|---|---|---|
| `nvcc -arch=sm_35` on a `.cu` kernel | **`ocgen compile gemm.otx`** — our ISA → PTX | `build_ocblas.sh` never invokes nvcc |
| `<<<grid, block>>>` | `oc_run3(fn, gx, gy, gz, bx, by, bz, ...)` | kernel launched via our runtime |
| `cudaMalloc` / `cudaMemcpy` / `cudaEvent` | `oc_alloc` / `oc_h2d` / `oc_now_ms` | `ldd`: no `libcudart` |
| `<cublas_v2.h>` / `<cublasLt.h>` | `ocabi.h` — declared by us | 54 enumerators checked against the vendor headers at compile time |
| `<cuda_runtime.h>` in device code | **nothing** — `__global__` and `threadIdx` are compiler builtins | `ocq4k_kernel.cu`, `gemm.otx` |

The shipped `libocblas.so` links exactly two objects: `libc.so.6` and `libopen_furylibcuda.so` (ours).

## 2. ABI surface

Both symbol spellings are exported, because binaries reference either:

- handles: `cublasCreate[_v2]`, `cublasDestroy[_v2]`, `cublasSetStream[_v2]`, `cublasGetStream[_v2]`,
  `cublasSetWorkspace[_v2]`, `cublasSetPointerMode[_v2]`, `cublasGetPointerMode[_v2]`,
  `cublasSetMathMode`, `cublasGetMathMode`, `cublasGetVersion[_v2]`, `cublasGetStatusString`
- GEMM: `cublasSgemm[_v2]`, `cublasSgemmBatched`, `cublasSgemmStridedBatched`, `cublasGemmEx`,
  `cublasGemmBatchedEx`, `cublasGemmStridedBatchedEx`
- triangular: `cublasStrsmBatched` (left side only; other shapes return `NOT_SUPPORTED`)
- cuBLASLt: `cublasLtCreate/Destroy`, `MatmulDesc*`, `MatrixLayout*`, `MatmulPreference*`,
  `MatmulAlgoGetHeuristic`, `Matmul`, `LoggerConfigure`

Handles are real objects. A descriptor's transpose, layouts and batch stride are **interpreted**; a
shape we cannot honour returns `CUBLAS_STATUS_NOT_SUPPORTED` instead of computing something wrong.

## 3. Measured performance — and it is slower than the CPU

GT 710 (GK208B, 1 SM), `sm_35`, driver 470.256.02, timing synced:

| kernel | size | time | throughput | vs naive |
|---|---|---:|---:|---:|
| naive (1 thread / output) | 256³ | 380 ms | 0.88 GFLOP/s | — |
| naive | 1024³ | 7276 ms | 0.89 GFLOP/s | — |
| **4x4 register-blocked** | 256³ | 121 ms | **2.78 GFLOP/s** | 3.2x |
| **4x4 register-blocked** | 1024³ | 1800 ms | **3.58 GFLOP/s** | 4.0x |

Register blocking does exactly what the arithmetic predicts: 16 outputs per 8 loads instead of 1
output per 2 loads, so global traffic falls 4x, and the measured gain on the large case is **4.0x**.
Correctness is unchanged and still exact (`worst abs error 0.000e+00`) on 64x48x32, whose dimensions
are deliberately not multiples of 4 to exercise the edge-tile clamp.

**Flat at 0.89 GFLOP/s regardless of size** — the signature of a memory-bound kernel with no data
reuse. Each output element independently re-reads a full column of A and row of B from global memory,
so traffic is O(N³) instead of O(N²) per tile. On this part the CPU wins easily.

That is the honest state: **correct, complete enough to be a drop-in, and slow.**

## 4. Bugs found on the way (all caught by measurement, none by inspection)

| symptom | cause |
|---|---|
| every result exactly 0 | 13 kernel arguments passed to an 11-parameter kernel: `alpha` landed in `ta`'s slot, so everything multiplied by zero |
| neat 3/2/1 gradient with ones-matrices | `B` advanced by `ldb` per k-step, but `B(t,col) = B[t + col*ldb]` moves **one** element. Reading past the end of B |
| kernel did nothing at all | emitter wrote `mov.u32` into `%rd` registers; PTX is typed and the JIT rejected the module |
| GPU "263 TFLOP/s" | timed the launch loop without `oc_sync` — cuBLAS is asynchronous, so that was submission cost, not execution |
| `n > 1024` silently produced zeros | guard returned `NOT_SUPPORTED` and the benchmark ignored the status. Now the grid blocks columns via `%ctaid.y` |

## 5. What would make it fast

The kernel has no shared memory and no register blocking, which is the entire reason it is slow.
Both need ISA work, in this order:

1. **Register blocking** — each thread computes a 4x4 tile of C, cutting global traffic 4x. Needs no
   new ISA features: `row = ctaid.x*4 + k`, `col = tid.x*4` are expressible today.
2. **Shared-memory tiling** — needs new `.otx` primitives: `.shared <name> <bytes>`, `ld.shared`,
   `st.shared`, `bar.sync`, and `tid.y`. Expected to be the order-of-magnitude change; register
   blocking alone will not fix a bandwidth wall.

Until then the number in §3 stands, and quoting anything better would be measuring launch overhead
again.
