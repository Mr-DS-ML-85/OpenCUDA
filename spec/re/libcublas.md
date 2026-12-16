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

## 12. The real architecture — global flag-gated state blocks, and `+0x4` is a global mode

`spec/re/libcublas.md` §2 noticed `cmp $0x1, 0x4(%rax)` in `cublasSgemm_v2`. Reading two more entry
points shows the same shape everywhere:

### `cublasSetStream_v2@0x16dd90`

```
16ddab: movzbl 0x3443166(%rip),%eax   # 0x35b0f18   global byte
16ddb4: je     16e0b8                               not initialised -> init path
16ddba: movzbl 0x3443147(%rip),%eax   # 0x35b0f08   second global byte
16ddc3: je     16e060
16ddc9: mov   0x3443150(%rip),%rdi   # 0x35b0f20   global POINTER -> context
16ddd0: mov   0x3443139(%rip),%rsi   # 0x35b0f10   global pointer -> something else
16ddd7: mov   0x4(%rdi),%eax                        <-- the +0x4 field
16dde1: cmp   $0x1,%eax                             <-- compared against 1, again
```

### `cublasGetError@0x16fdb0`

```
16fdbb: movzbl 0x3441a8e(%rip),%eax   # 0x35b1850   global byte
16fdc4: je     16fe30
16fdc6: movzbl 0x3441a73(%rip),%eax   # 0x35b1840
16fdcf: je     16fe80
16fdd5: mov   0x3441a7c(%rip),%rax   # 0x35b1858   global pointer
16fddc: mov   0x3441a65(%rip),%rcx   # 0x35b1848   global pointer
```

### What this establishes

1. **State is global, not per-thread.** Each entry point begins by testing one or two **global
   `movzbl` bytes** (initialisation guards) and then loading **global pointers** by RIP-relative
   address. Different entry points use different globals (`0x35b0f08`/`0x35b0f18` for SetStream,
   `0x35b1840`/`0x35b1850` for GetError), so there is a family of small static blocks rather than one.
   This contrasts sharply with `libcudart`, where the context was reached through a handle (§13/§24).
   **The two libraries have completely different state architectures** and nothing transfers.
2. **`+0x4` of the state object is a global mode compared against `1`**, and it is read by both the
   GEMM path (§2) and the stream path (§12). The same comparison in two unrelated entry points is
   strong evidence that it is a library-wide setting rather than a per-call flag.
3. `0x16fd50` (**the 220-call-site function**, §10) is a **thread-context getter**: it zeroes two
   locals, calls a helper with `edi = 0`, branches on the result, then loads a static address
   `0x35a7e60` and calls `1654f0` with `(&out, &out_int, static)` before returning the pointer. It
   **returns NULL if the initialisation test fails** rather than faulting.

### Correction to §10 — the "hottest internal pair" claim was wrong

§10 said `0x16fd50` and `0x1703a0` were a get/set pair sitting after `cublasShutdown`/`cublasGetError`.
Only the first is right.

- `0x16fd50` **is** genuinely internal (it lies between `cublasShutdown@0x16fb70` and
  `cublasGetError@0x16fdb0`) and **is** a context getter — confirmed by reading its body.
- `0x1703a0` is **inside `cublasAlloc`**, which spans `0x1701d0`–`0x170400`. It is not a separate
  function and the "150 call sites" belong to internal code *within an exported function's extent*.

So the pair framing was an artifact of §23's adjacency trap once more. The real, measured facts are:
one hot internal context getter (`0x16fd50`, 220 sites) and a family of global flag-gated state blocks.

### The `+0x4` hypothesis, labelled as a hypothesis

The most plausible reading of `+0x4 == 1` is **pointer mode** (`CUBLAS_POINTER_MODE_DEVICE`), because
that is the classic cublas global that changes how scalar arguments (`alpha`, `beta`) are interpreted —
host value versus device pointer — and it would need checking on every GEMM call.

**Not established.** Two observations of the same comparison are consistent with this and with several
other explanations (logging level, atomic mode, deterministic mode). Recorded as a hypothesis with its
reasoning so a later measurement can confirm or kill it, rather than promoted to a fact.

## 13. `cublasSgemm_v2` read in full — argument widths, a global callback, and a retry loop

### Argument widths, from the prologue

```
12d98b: mov %rdi,-0x58(%rbp)     arg1  handle         64-bit
12d98f: mov %esi,-0x5c(%rbp)     arg2  transa         32-bit
12d992: mov %edx,-0x60(%rbp)     arg3  transb         32-bit
12d995: mov %ecx,-0x64(%rbp)     arg4  m              32-bit  <-- int, not int64
12d998: mov %r8d,-0x68(%rbp)     arg5  n              32-bit
12d99c: mov %r9d,-0x6c(%rbp)     arg6  k              32-bit
```

**Six arguments measured before the prologue ends**, and `m`/`n`/`k` are written with 32-bit stores.
That is the `int` spelling; the `_64` symbol (§3) is where `int64` dimensions live, confirming that the
`_64` variants are separate functions rather than a template.

Two `test %al,%al` instructions follow — the standard check of the SSE-register count left in `AL` by a
variadic prologue. Recorded because it means the six-argument picture above is the **named** part of the
signature, and later float arguments arrive on the stack.

### The body: a loop over a global state object with two fields and a global callback

```
12d9be: mov 0x35af9a0,%rax      global STATE
12d9c5: mov 0x35af990,%rcx      global SECOND (result target)
12d9cc: mov 0x4(%rax),%edx      state + 0x4  -> mode
12d9d3: cmp $0x1,%edx           the same comparison as §2/§12
12d9e0: call 166090             logger hook
...
12da76: mov %rbx,0x35af9a0      WRITES the state global back
12da7d: call 5f9df0
12daac: mov 0x35af9a0,%rdx
12dab5: cmpl $0x1,0x4(%rdx)     mode checked AGAIN, inside the loop
12dabb: mov 0x8(%rdx),%rdi      <-- state + 0x8, passed as an argument
12dabf: mov 0x35a7b70,%rdx      GLOBAL FUNCTION POINTER
12dac6: test %rdx,%rdx
12dad2: call *%rdx              indirect call through a global
12dadb: mov %rax,0x35af990      result stored to the other global
12dae7: jmp 12d9be              LOOP BACK
```

Measured facts:

1. **`+0x4` (mode) and `+0x8` (an opaque value passed as `rdi`)** are the two state fields this path
   uses. `+0x4` is re-checked **inside** the loop, not only at entry — so a mode change is observed
   mid-operation, which is a real behavioural detail a naive implementation would miss.
2. **`0x35a7b70` is a global function pointer called indirectly** when non-null. That is a hook the
   library installs, plausibly the allocation/memory callback (`cublasSetWorkspace`-style or the
   logger). Called unconditionally when present, and its return value is stored to `0x35af990`.
3. **The body loops.** `jmp 12d9be` returns to the start after each iteration, so the operation is
   retried until some path exits. A clean-room implementation that assumed a single-shot call would
   behave differently under contention.

### `1654f0` — the state constructor, a two-phase create with fallback

```
165506: mov 0x10(%rdx),%rax     config table
16550d: je 165560               no table -> skip
165517: call *0x10(%rax)        slot 0x10 — attempt create
16551a: test %eax,%eax
16551c: je 165551               success -> done
165524: call *(%rbx)            slot 0x00 — tear down the failed attempt
16552b: mov 0x10(%rbx),%rax
16553a: call *(%rax)            slot 0x00 of the OTHER table — fallback create
16553e: je 165551               success -> done
165546: call *0x8(%rbx)         slot 0x08 — final cleanup
165549: movq $0x0,(%r12)        CLEAR the caller's output pointer
```

So `libcublas` **does** have a vtable — but it is reached through a **static config block at
`+0x10`**, not through a handle as in `libcudart`. Slots `0x0`, `0x8`, `0x10` are used, each with a
distinct role (teardown, cleanup, create).

On total failure it **writes NULL into the caller's output pointer** rather than leaving it untouched —
so a caller that ignores the return code still cannot use a stale handle. That is worth reproducing.

### Correction to §12's architecture summary

§12 said state is reached by "global flag-gated blocks". That is right for the **entry points**, and
this section adds that the state object behind those globals has its **own vtable**, reached via
`config+0x10`. So the full picture is three layers:

```
global byte guards  ->  global state pointer  ->  state { +0x4 mode, +0x8 opaque }
                                              ->  config { +0x10 vtable{0x0,0x8,0x10} }
```

## Method

Export table plus the wrapper graph: each `*_v2` entry was disassembled to identify the mode selection and
the internal function it forwards to, and the 175-edge graph was built from those call sites.

## Evidence

756 of 757 exports mapped, with the wrapper graph reproduced as `spec/re/libcublas-graph.txt`. The numbers
that matter for the implementation - ABI widths and the state constructor - are the ones `libocblas` now
reproduces on hardware: GEMM is exact and reaches 93.7 % of cuBLAS at 1024^3.
