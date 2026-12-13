# Spec oc-0013 — libcudart: 373 exports, and the 45 a real consumer uses

`libcudart.so.11.4.43`, CUDA 11.4.48. Measured with `nm -D`, then intersected with the symbols
`llama.cpp` actually references at source level.

## 1. Census

| family | exports |
|---|---:|
| `cudaGraph*` | **89** |
| `cudaMem*` | 75 |
| `cudaStream*` | 36 |
| `cudaDevice*` | 25 |
| `cudaGet*` | 22 |
| `cudaMalloc*` | 12 |
| `cudaEvent*` | 11 |
| `cudaThread*` | 7 |
| `cudaLaunch*` | 7 |
| `cudaFree*` | 6 |
| everything else (Ipc, Host, Func, Symbol, ExternalSemaphore, …) | 83 |
| **total** | **373** |

**The graph API is a quarter of the runtime.** 89 of 373 exports build, update, clone, exec and
free graph objects. That is the largest single family and it did not exist in CUDA 9.

## 2. The measured consumer set

```
grep -rohE "\bcuda[A-Z][A-Za-z0-9]+" --include=*.cu --include=*.cuh --include=*.cpp ggml/src/ggml-cuda/
  | sort -u  ->  45 symbols that are real libcudart exports
```

45 of 373 = **12 %**. That is the surface a drop-in for this workload must provide, and it is the
only defensible denominator for "we replaced the CUDA runtime".

What those 45 say about priorities, which guessing would have got wrong:

- **Graphs are used.** `cudaStreamBeginCapture`, `cudaStreamEndCapture`, `cudaStreamIsCapturing`,
  `cudaGraphExecUpdate`, `cudaGraphGetNodes`, `cudaGraphDestroy`, `cudaGraphExecDestroy`. Graphs
  are not a speculative future feature to skip; they are on the path llama.cpp takes. Deferring
  them is a real gap, not a tidy scope cut.
- **Cooperative launch is used.** `cudaLaunchCooperativeKernel` and `cudaLaunchHostFunc`.
- **Pinned host memory is used.** `cudaHostAlloc`, `cudaHostRegister`, `cudaHostGetDevicePointer`,
  `cudaHostUnregister`, `cudaFreeHost` — matching the driver-level finding in `oc-0012` §6.
- **Unified memory is used.** `cudaMallocManaged`, `cudaMemAdvise`, `cudaPointerGetAttributes`.
- **Peer copy is used.** `cudaMemcpyPeerAsync`.
- **Occupancy query is used.** `cudaOccupancyMaxActiveBlocksPerMultiprocessor` — the host computes
  grid size from it, so a wrong answer silently changes launch geometry.

## 3. The `_ptsz` twin-symbol rule

`cudaLaunchKernel` and `cudaLaunchKernel_ptsz` are both exported and differ only in which default
stream they use: the legacy default stream or the per-thread one, selected by a compile flag. Seven
`cudaLaunch*` exports collapse to four capabilities:

```
cudaLaunchKernel / _ptsz
cudaLaunchCooperativeKernel / _ptsz / MultiDevice
cudaLaunchHostFunc / _ptsz
```

Any faithful replacement exports both spellings and routes them to the same code with a stream
default. Exporting one and not the other is the `oc-0012` §3 trap again, one layer up.

## 4. What ocrt covers

| capability | ocrt | cudart ABI |
|---|---|---|
| allocate / free | `oc_alloc`, `oc_free` | `cudaMalloc`, `cudaFree`, `cudaMallocManaged`, `cudaMallocHost` |
| copy | `oc_h2d`, `oc_d2h`, `oc_d2d` | `cudaMemcpyAsync`, `cudaMemcpy2DAsync`, `cudaMemcpyPeerAsync`, … |
| launch | `oc_run3` | `cudaLaunchKernel`, `_ptsz`, cooperative |
| synchronise | `oc_sync` | `cudaStreamSynchronize`, `cudaDeviceSynchronize` |
| module | `oc_module_load`, `oc_module_fn` | *(driver-level, not cudart)* |
| graphs | **none** | 89 exports |
| events | **none** | 11 exports |
| occupancy | **none** | 4 exports |

So: **0 of 373 ABI, ~5 of 45 capabilities by a different API.** `ocrt` is a capability replacement
by design (no `libcudart` in `ldd`), and that is the point — but it means the 45-function set above
is genuinely not covered for anyone who wants to link an unmodified binary.

## 5. Implementation order, from the measured set

1. **Events** (5 of the 45: create-with-flags, destroy, record, synchronise, elapsed) — cheapest,
   and nothing else can be timed correctly without them.
2. **Occupancy query** — one function that silently changes launch geometry when wrong.
3. **Stream graph capture** (6 of the 45) — on the real path, not optional.
4. **Pinned host memory and unified memory** (8 of the 45).
5. Everything else in the 45.

The remaining 328 exports stay unimplemented until a named consumer calls them, per the rule in
`oc-0009` §3.
