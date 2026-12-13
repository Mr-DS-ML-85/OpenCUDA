# RE — libcublas

**Dirty-team document.** Surface and measured facts only. No implementation code.

| field | value |
|---|---|
| target | `libcublas.so.13.2.1.1` |
| size | **54 190 264 bytes** |
| dynamic symbols | **757** |
| note | `binary_overview` **timed out at 60 s** on this file (`spec/oc-0024`) — work per-symbol, never whole-binary |

## 1. The plain `cublasSgemm` is a wrapper around `cublasSgemm_v2`

```
182ac0 <cublasSgemm>:
  182b2b: call 16fd50        context/init helper
  182c02: call 12d980        <-- cublasSgemm_v2
  182c0d: call 16ffa0        error helper
  182c6d: call *%rax         one indirect call
  182c6f: jmp  182b2b        loop
```

Two measured facts:

1. **`cublasSgemm` forwards to `cublasSgemm_v2`.** The unversioned name is a compatibility wrapper, not
   a second implementation. This matters because `spec/oc-0012` established that in `libcuda` the `_v2`
   twins take **different argument widths** — here the relationship is different: the plain symbol is a
   *forwarder*, so implementing `_v2` correctly and forwarding the plain name is faithful, not a
   shortcut.
2. **The two symbols are 0x55 000 bytes apart** (`0x182ac0` vs `0x12d980`). Unlike `libcudart`, whose
   44 consumer symbols all sit in one contiguous `0x4cea0`–`0x81ff0` region (§18), `libcublas` is
   **spatially disjoint**. A per-symbol campaign is the only workable approach at this size.

## 2. `cublasSgemm_v2` selects a mode from its own context

```
12d9cc: mov 0x4(%rax),%edx
12d9d3: cmp $0x1,%edx        <-- mode field at +0x4 of the context
12d9e0: call 166090          logger/init helper
12da21: call 2ceb40
12da30: call 6ab40           (the same helper cublasSgemm calls)
12dae7: jmp  12d9be          loop back
```

**A 32-bit field at `+0x4` of the context is compared against `1`.** Compare `libcudart`, where the
dispatch tables were at `+0xf8`/`+0x100` and state at `+0x108` — the two libraries do **not** share a
context layout, so nothing from §24 transfers. Recorded explicitly because assuming a shared layout
would be a plausible and wrong inference.

The meaning of the `cmp $0x1` is **not** established. It gates which path runs, but whether it is a
logging mode, a pointer mode (`CUBLAS_POINTER_MODE_DEVICE`), or an internal dispatch choice is not
measurable from this call site alone.

## 3. Exported family, measured

| symbol | address |
|---|---|
| `cublasSgemm` | `0x182ac0` |
| `cublasSgemm_v2` | `0x12d980` |
| `cublasSgemmBatched` | `0x128080` |
| `cublasSgemmBatched_64` | `0x128560` |
| `cublasSgemmEx` | `0x128a30` |
| `cublasSgemmEx_64` | `0x128f50` |
| `cublasSgemmGroupedBatched` | `0x129470` |
| `cublasSgemmGroupedBatched_64` | `0x12ad10` |
| `cublasSgemmStridedBatched` | `0x12cee0` |

`cublasGemm*` (Ex-family) count: **8**.

The `_64` suffix appears on batched variants only — that is the `int64` dimension variant, and it is a
**separate symbol**, not a template instantiation visible to the linker. `spec/oc-0012`'s note that
`_v2` twins differ in argument width applies here as `_64` twins differing in *dimension width*.

## 4. Status

| measure | value |
|---|---|
| symbols profiled | **9 of 757** |
| functions body-level | 2 (`cublasSgemm`, `cublasSgemm_v2` — partial) |
| context layout | **different from `libcudart`; not yet mapped** |

Nothing in this file has been handed to the clean team yet: `libocblas` already implements
`cublasSgemm`/`cublasSgemmEx` families against the public ABI, and these RE facts are being gathered to
cheque that implementation against the vendor's *structure* rather than only its output.

## 5. Next measurements

1. `cmp $0x1` meaning — find a second site reading `+0x4` and compare the constants it tests.
2. Whether `cublasSgemmEx` also forwards to a `_v2`-style implementation or is self-contained.
3. Whether `libcublas` also resolves `libcuda` through `dlsym`, as `libcudart` does (§17). If it does,
   the drop-in requirement is identical: export names, and they will be resolved dynamically.

## 6. `libcublas` resolves the driver dynamically too — 507 `dlsym` sites

| measure | value |
|---|---:|
| `dlsym@plt` call sites in `libcublas` | **507** |
| `dlopen@plt` call sites | **78** |
| driver library name found in strings | **`libcuda.so.1`** |

This confirms and generalises §17's finding for `libcudart`: **the vendor's own libraries do not link
the driver, they open it at run time.**

### Why this matters for what "dependency-free" has to mean

The usual reading of "no NVIDIA dependency" is "do not link against them". That is already true of the
vendor's libraries — `libcublas` links no `libcuda` either. It still cannot run without it.

So the honest statement of the dependency is:

> `libcublas` needs `libcuda.so.1` at **run time**, resolved through 507 `dlsym` calls, and it fails
> with a `dlsym`-NULL error rather than a link error if it is absent.

That has two consequences:

1. **Our `libocblas` resolving `libcuda` through `dlopen` matches the vendor's architecture** — it is
   inherited, not a shortcut we invented. But it is still a dependency, and the whole point of
   `openlibcuda` is to remove it.
2. **A drop-in replacement's failure mode is "symbol not found at run time"**, not "link error". Any
   symbol we omit fails late and quietly. That is the "silent drop-in gap" class from `spec/oc-0010`,
   and with 507 dynamic resolutions in one library the exposure is large.

### The measurement that would close it

Count which `libcuda` entry points `libcublas` actually resolves — the distinct `dlsym` string
arguments. That number bounds what a native backend must provide, the same way §12 bounded the driver
surface at 17 entry points for a minimal kernel run.

## 7. `libcublas` names **495** driver entry points

Distinct `cu*` strings recovered from the binary (the arguments a `dlsym` would use):

| family | count |
|---|---:|
| `cuGraph*` | **88** |
| `cuStream*` | 59 |
| `cuMem*` | 53 |
| `cuMemcpy*` | 50 |
| `cuDevice*` | 29 |
| `cuCtx*` | 25 |
| `cuGraphics*` | 17 |
| other `cu*` | ~174 |
| **total distinct names** | **495** |

Both `_v2` and unversioned spellings appear side by side (`cuArray3DCreate` and
`cuArray3DCreate_v2`, `cuArrayGetDescriptor` and `cuArrayGetDescriptor_v2`), which is the `_v2` hazard
from `spec/oc-0012` visible in the *string table* rather than inferred from the export list.

### This is not a contradiction of the earlier 17 — it is a different question

| measurement | what it answers |
|---|---|
| **17** (`spec/oc-0012` §6) | how many driver entry points a **minimal kernel run** binds — measured by `LD_DEBUG=bindings` |
| **495** (here) | how many the **whole GEMM library** may name anywhere, including paths a small workload never walks |

Both are correct. The gap between them is the real scope of a native backend: a backend that serves
`llama.cpp`'s GEMM workload needs far fewer than 495, but the library will attempt resolutions across
the whole set, and each missing name is a late, quiet failure (§6).

### Bearing on the dependency-free goal

This is the number that makes the ambition concrete. "Replace `libcuda`" is not 17 functions — for
`libcublas` alone it is up to 495 names, of which the measured hot path uses a handful.

Honest ordering for `openlibcuda`:

1. Provide the **17** measured bindings — enough for a minimal kernel run to work.
2. Add the families the GEMM path actually walks (`cuMem*`, `cuMemcpy*`, `cuStream*`, `cuModule*`).
3. Treat `cuGraph*` (88) as the largest remaining block, and note `spec/oc-0013` already measured that
   graphs are on `llama.cpp`'s real path, not speculative.
4. `cuGraphics*` (17) is interop with D3D/OpenGL/Vulkan and is **not** used by `llama.cpp` — lowest
   priority, and plausibly never required.

### Status

| measure | value |
|---|---|
| symbols profiled | 9 of 757 |
| driver names bounded | **495** |
| of which on the measured minimal path | 17 |
