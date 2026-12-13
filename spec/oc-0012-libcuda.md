# Spec oc-0012 — libcuda (the driver ABI): the one boundary that cannot be replaced

`/usr/lib/x86_64-linux-gnu/libcuda.so.1`, driver 470.256.02, **22 045 960 bytes**, **550 exports**.
Measured with `nm -D` on the GT 710 host.

This is the bottom of the user-space stack. Everything above it (`libcudart`, `libcublas`,
`libcublasLt`, `libnvrtc`, `libcufft`) is a consumer of this interface and can be replaced.
This one cannot, because below it is `/dev/nvidia*` and a kernel module we do not have.

## 1. Where the bulk of the 550 goes

| family | exports | relevance to compute |
|---|---:|---|
| `cuMem*` | 156 | partly — allocation and copies |
| `cuGraph*` | 85 | no — capture/replay API |
| `cuStream*` | 50 | partly |
| `cuTex*` | 36 | no — texture objects |
| `cuDevice*` | 32 | partly |
| `cuCtx*` | 28 | partly |
| `cuGL*` | 16 | no — OpenGL interop |
| `cuArray*` | 11 | no |
| `cuModule*` | 10 | **yes** |
| `cuLaunch*` | 10 | **yes** |
| `cuEvent*` | 10 | partly |
| `cuLink*` | 8 | no — device linker (`nvJitLink`) |
| `cuFunc*` | 7 | yes — attributes, cache config |
| `cuSurf*`, `cuMipmap*`, `cuVDPAU*`, `cuD3D*` | 15 | no |

Graphics, video, peer-access and graph surfaces are the majority of the ABI and none of it matters
to a compute-only replacement.

## 2. The whole kernel-execution path is 11 functions

```
cuInit                    cuModuleLoadData
cuDeviceGet               cuModuleGetFunction
cuCtxCreate_v2            cuLaunchKernel
cuCtxSetCurrent           cuCtxSynchronize
cuMemAlloc_v2             cuMemcpyHtoD_v2 / cuMemcpyDtoH_v2
cuCtxDestroy_v2
```

Eleven entry points out of 550 carry the entire "load and run a kernel" capability. That is the
real size of the interface we are standing on, and it is why replacing the layer above it is
tractable while replacing this one is a kernel-driver project.

## 3. Two ABI traps in the names themselves

**`_v2` versioning.** `cuMemAlloc` and `cuMemAlloc_v2` are both exported and are not the same
function: the `_v2` forms take 64-bit sizes after the `size_t` change. An implementation that
exports the plain name and ignores the versioned one gets called with mismatched arguments on
64-bit systems. Same for `cuCtxCreate` vs `cuCtxCreate_v2` vs `cuCtxCreate_v3`, and
`cuModuleGetGlobal` vs `_v2`.

**`cuGetProcAddress` + `cuGetExportTable`.** Modern runtimes do not link against these symbols
directly; they resolve them at run time by version tag. A replacement that only exports the
static symbol table will return NULL for everything the caller resolves dynamically — a failure
that looks like "your library is missing functions" while every symbol is present.

## 4. Why this layer is the instrumentation point, not the replacement target

`libopen_furylibcuda.so` exports `cu*` and forwards to the real `libcuda.so.1`. That position is
exactly between the application and the driver, so every driver call a real workload makes can be
**recorded**. The sequence from one `llama.cpp` run — which allocations, in what order, with what
alignments, and the exact launch parameters — is the specification an own driver would have to
satisfy, obtained by measurement rather than by guessing at the ioctl ABI.

That converts L10b from "reverse-engineer `/dev/nvidiactl`" into "record the call sequence a named
workload actually issues, then implement against the recording".

## 5. Consequences

1. The claim "OpenCUDA replaces the CUDA stack" has a precise ceiling: **11 of 550 driver entry
   points are the floor**, and everything above it is replaceable. The repo now states the floor.
2. `cuGetProcAddress` support is a higher priority than any missing compute family, because it is
   how callers discover everything else.
3. `_v2`/`_v3` spellings must be exported explicitly, with tests that call both.
4. The next measurable artefact is a call recording from a real llama.cpp run on the GT 710.

## 6. Measured call sequence (not estimated)

Method with no code change and no extra tooling: `LD_DEBUG=bindings` makes glibc print each lazy
symbol binding at its *first call*, so the binding order is the call order.

```
LD_DEBUG=bindings LD_LIBRARY_PATH=$RT /tmp/tc2 2>&1 \
  | grep -oE "symbol \`cu[A-Za-z_0-9]+." | sed "s/symbol .//;s/.$//" | uniq
```

Result for one real kernel run (alloc, upload, load module, launch, sync, download, free):

```
cuInit            cuModuleLoadData       cuMemAlloc_v2
cuDeviceGetCount  cuModuleGetFunction    cuMemcpyHtoD_v2
cuDeviceGetName   cuLaunchKernel         cuMemcpyDtoH_v2
cuDeviceGetAttribute                     cuMemcpyDtoD_v2
cuCtxCreate_v2    cuCtxSynchronize       cuMemHostAlloc
                                         cuMemHostGetDevicePointer_v2
cuMemFree_v2                             cuMemFreeHost
```

**17 distinct entry points**, in this order, for the smallest complete workload. The §2 prediction
of 11 core functions was low: the extras are device enumeration (`GetCount`/`GetName`/
`GetAttribute`), pinned host memory (`MemHostAlloc`, `MemHostGetDevicePointer_v2`, `MemFreeHost`)
and device-to-device copy.

That 17 is the measurement-derived floor for an own driver. Any implementation that does not
provide these seventeen in that order cannot run the workload that produced this list.
