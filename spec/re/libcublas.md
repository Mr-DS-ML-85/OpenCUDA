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

## 8. Complete structural profile — all 757 exports

Method: `objdump -d --no-show-raw-insn` over the whole binary (1 406 517 lines), split on **objdump's own
`<label>:` lines**, never on fixed windows (`spec/re/libcudart.md` §23 records why windows are unsound).

| measure | value |
|---|---:|
| dynamic symbols | **757** |
| matched to an objdump label | **756** (1 has no body — data/alias) |
| labelled functions total (incl. internal) | **1063** |
| export→export calls at a symbol boundary | **230** edges |
| calls landing **inside** a label (`label+0xN`) | **65 803** |

### The shape: thin exports over a large internal body

**65 803 of 66 033 calls target internal code**, not another export. Exports are entry points; the
library's work is done by 1063−756 ≈ **307 internal functions** that are never exported. That is the
same architecture `libcudart` showed in §23 ("every exported entry point is a thin body"), at 250× the
scale.

### The real wrapper graph (`spec/re/libcublas-graph.txt`, 175 rows)

Most-forwarded-to exports, **exact symbol-boundary calls only**:

| target | forwarders |
|---|---:|
| `cublasSetStream_v2` | **12** |
| `cublasGetMathMode` | 6 |
| `cublasCgemm_v2` / `cublasDgemm_v2` / `cublasZgemm_v2` | 4 each |
| `cublasSgemm_v2` | 3 |
| `cublasGetPointerMode_v2` | 3 |
| `cublasCreate_v2` | 2 |

This is the substitution pattern, measured: **[plain] → _v2**, **[_64] → _v2**, **[Ex] → _v2**. The
`_v2` symbol is the implementation and every other spelling is a forwarder — exactly as §1 found for
`cublasSgemm`.

`cublasSetStream_v2` being the top target is the second finding: stream association is the most
cross-cutting operation in the library, ahead of any GEMM.

### An analysis bug I made and fixed, recorded

My first pass reported `cublasZtrttp` as receiving **751** forwarders. That is an artifact: objdump
labels a call into an unexported region as `<nearest_preceding_export+0xN>`, and `cublasZtrttp`
(`0x56f2d0`) is the **last export by address**, so it absorbs every internal region after it.

A second bug compounded it: I split the target on `@@` **before** testing for `+`, so
`label@@ver+0x1a40` was classified as an exact call. Fixing that dropped the count from 751 to the
correct graph (175 rows, 230 edges).

Both bugs are the §23 failure mode in a new disguise: **attribution by adjacency**. The guard is the
same — resolve what actually contains the target, do not infer it from distance.

### Caveat on the "internal calls" ranking

A ranking like "`cublasUint8gemmBias` makes 10 160 internal calls" is **not** a statement about that
function. It means its label is followed by the largest unlabelled region. The `internal_calls` column
in `spec/re/libcublas-exports.txt` is therefore a proxy for *region size*, not activity, and is
labelled as such rather than presented as a hot-path measure.

## 9. Status — binary #2 structurally complete

| item | value |
|---|---|
| exports mapped with address + size + call counts | **756 / 757** |
| export→export graph | **175 rows, 230 edges** (`spec/re/libcublas-graph.txt`) |
| driver entry points named | **495** (§7) |
| `dlsym` / `dlopen` sites | **507 / 78** (§6) |
| families | `Sgemm` 11, `Cgemm` 9, `Dgemm` 9, `Gemm` 8, `Cgemv` 7, `Dgemv` 7, `Sgemv` 7, `Zgemm` 7, `Zgemv` 7, `Hgemm` 6 … |
| functions body-read in full | 2 (`cublasSgemm`, `cublasSgemm_v2` partial) |

**Structurally complete; semantically shallow.** Every export now has an address, an instruction count
and a call profile, and the wrapper graph is known. What is *not* known is the arithmetic inside any
kernel — that lives in the 307 internal functions and the embedded SASS.

That is the correct stopping point for this binary, and the boundary is stated rather than blurred:
`libocblas` already implements the public ABI and is verified exact against a ggml oracle, so these RE
facts serve to check its *structure* (forwarding graph, stream centrality, `_v2` substitution) rather
than to derive kernels that are already proven correct by measurement.

### Next measurements, ordered

1. `cublasShutdown`/`cublasGetError` were called by 153/150 functions in the **bogus** first pass, but
   in the corrected pass they do not appear in the top targets — worth confirming whether they are
   genuine per-call helpers or another adjacency artifact.
2. Map the internal functions by finding their true entry points (the `+0xN` targets), which is the
   only way to recover the real call graph beneath the export layer.
3. The `cmp $0x1, 0x4(%rax)` selector from §2: find a second site reading `+0x4` to determine whether
   the constant is a mode or a flag.

## 10. Confirmed: `cublasShutdown`/`cublasGetError` receive **zero** real forwarders

The §9 question is answered by looking at the actual call text rather than counting:

```
16fdf7: call 16fd50 <cublasShutdown@@libcublas.so.13+0x1e0>
16ffab: call 16fd50 <cublasShutdown@@libcublas.so.13+0x1e0>
170872: call 1703a0 <cublasGetError@@libcublas.so.13+0x1f0>
```

`cublasShutdown` is at `0x16fb70`; the call targets are `0x16fd50` and beyond — **`+0x1e0` past it**.
`cublasGetError` is at `0x16fdb0`; those calls land `+0x1f0` past it. Both are calls into **unnamed
internal code** that objdump attributes to the nearest preceding export.

| export | real forwarders |
|---|---:|
| `cublasShutdown` | **0** |
| `cublasGetError` | **0** |
| `cublasGetLoggerCallback` | **0** |
| `cublasSetStream_v2` | **12** (genuine) |

So the §8 graph (175 rows) is clean, and the bogus 153/150 figures were pure adjacency artifacts.

### The real finding underneath the artifact

Two unnamed internal functions are each called by **~220 and ~150 sites** respectively:

| internal entry | call sites |
|---|---:|
| `0x16fd50` | **220** |
| `0x1703a0` | **150** |

That is the most-called pair in the library, and they sit immediately after `cublasShutdown` and
`cublasGetError` — strongly suggesting a **context get/set pair** (the shape that every API would call
on entry and exit). Recorded as a strong inference from call-site density and adjacency, **not** as
established: nothing measured yet proves what either function does.

That is the natural next target for this binary: `0x16fd50` and `0x1703a0` are where every one of the
757 exports converges, so reading them once explains the entry protocol for the whole library.

## 11. Binary #2 — closed at the structural level

| claim | value | evidence |
|---|---|---|
| exports mapped | **756 / 757** | `spec/re/libcublas-exports.txt` |
| export→export graph | **175 rows, 230 edges** | `spec/re/libcublas-graph.txt` |
| real hubs | `cublasSetStream_v2` (12), `GetMathMode` (6), `{C,D,Z,S}gemm_v2` (3–4) | §8 |
| driver names | **495** | §7 |
| `dlsym` / `dlopen` sites | **507 / 78** | §6 |
| forwarder pattern | plain, `_64`, `Ex` → `_v2` | §1, §8 |
| hottest internal entries | `0x16fd50` (220), `0x1703a0` (150) | §10 |
| corrects | 2 analysis bugs (adjacency, `@@`-before-`+`) | §8, §10 |

**Not closed:** the semantics of the 307 internal functions, including the two hottest. Binary #2 is
complete as a *map*, not as an *understanding*, and this document says which.
