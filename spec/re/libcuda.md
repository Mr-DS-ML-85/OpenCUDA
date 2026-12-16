# RE — libcuda (the driver)

**Dirty-team document.** Measured structure only.

| field | value |
|---|---|
| target | `libcuda.so.620.73.04` |
| size | **100 993 416 bytes (101 MB)** |
| dynamic symbols | **766** — note `spec/oc-0012` recorded **550** for the same library on the GT 710 box (`470.256.02`); the export surface **grew by 216** between driver generations |
| labelled functions in the binary | **982** |
| exports matched to a label | **740** |
| dispatches through `dlsym` itself | **0** — it *is* the driver |

## 1. Families, measured

| family | exports |
|---|---:|
| `cuGraph*` | **100** |
| `cuStream*` | 81 |
| `cuMemcpy*` | 78 |
| `cuMem*` | 76 |
| `cuDevice*` | 40 |
| `cuCtx*` | 37 |
| `cuTex*` | 36 |
| `cuMemset*` | 30 |
| `cuGraphics*` | 17 |
| `cuLaunch*` | 14 |

`cuGraph*` is the largest single family at **100 symbols**, which is consistent with `spec/oc-0013`'s
finding that graphs are 24 % of `libcudart`'s exports and on `llama.cpp`'s real path — the driver side
is graph-heavy too, not just the runtime wrapper.

## 2. There is almost no wrapper layer here — the opposite of `libcublas`

Forwarder counts (exact symbol-boundary calls only, `spec/re/libcudart.md` §23's rule):

| target | forwarders |
|---|---:|
| `cuGraphicsUnregisterResource` | **3** |
| `cudbgReportDriverInternalError` | 3 |
| `cuMemFree_v2`, `cuMemAlloc_v2`, `cuMemcpyDtoH_v2`, `cuInit`, `cudbgPreInit`, `cudbgReportDriverApiError` | 1 each |

`libcublas` had `cublasSetStream_v2` with **12** forwarders and a dense `[plain] → _v2` pattern (§8). The
driver has a **maximum of 3**. So:

- `libcublas` is built from a **common implementation with many spellings**;
- `libcuda` is built from **mostly independent entry points** that each do their own work.

That is a real architectural difference and it changes how a clean-room driver should be organised: a
shared dispatch core (like `libocblas`) fits `libcublas`; `libcuda` needs per-entry implementations over
a shared device layer.

## 3. Where the code actually lives — 22 MB of unlabelled internal mass

The last exported label before a large gap is prominent in any ranking, so it was checked directly:

```
cuVDPAUCtxCreate        at 0x444ce0
next label after it     .fini at 0x198cc64
gap                     0x1547f84  =  22 308 740 bytes
```

**After `0x444ce0` there is not a single further exported label until `.fini`.** All the exports sit in
the first part of `.text`; roughly **22 MB of the binary is unlabelled internal code** — the JIT, the
firmware/microcode handling, and the GPU state machines.

### Consequence: instruction-count rankings are meaningless here

A naive "largest functions" ranking reports `cuVDPAUCtxCreate` with **4 881 348** instructions. That is
not the function; it is the entire 22 MB region being attributed to the last label before it. Exactly
the trap recorded in `spec/re/libcublas.md` §8 and §10, in its most extreme form.

The honest statement is: **exports are thin, and the driver's substance is invisible to symbol-based
analysis.** Reaching it requires function-boundary discovery inside the unlabelled region, not symbol
lookup.

## 4. What this means for `openlibcuda`

| claim | status |
|---|---|
| the driver's API surface is enumerable | ✅ 766 exports, families measured |
| the driver's implementation is reachable by RE | ❌ the substance is unlabelled |
| a clean-room driver must match the export set | ✅ same as `libcublas` (§6 there): resolve by name at run time |
| the minimal path is small | ✅ **17** entry points measured in `spec/oc-0012` §6 |

The 17-entry-point minimal path remains the right target, and §2 now explains why the *implementation*
strategy differs from `libocblas`: independent entry points over a device layer, not a shared dispatch
core.

## 5. Status

| measure | value |
|---|---|
| exports mapped | **740 / 766** |
| families catalogued | 10 |
| forwarder graph | 8 targets, max 3 forwarders |
| internal code reachable by symbol | **none** — 22 MB unlabelled |
| body-level reads | 0 |

Binary #3 is **inventoried, not reversed**. This document records structure and one negative result that
matters (the internal mass is symbol-invisible), and does not claim depth it does not have.

## 6. Function discovery inside the unlabelled region — 5 628 new entry points

Since symbols stop at `0x444ce0` (§3), entry points were recovered from **call targets**: every `call`
whose destination lands inside `0x444ce0`–`0x198cc64` is, by construction, a jump into some function.

| measure | value |
|---|---:|
| distinct call targets inside the unlabelled region | **5 628** |
| total call sites into it | **198 560** |
| exported entry points for comparison | 766 |

So the driver has **~7× more internal functions than exported ones**, which is why symbol-based analysis
was never going to reach its substance.

### Most-called internal entries

| address | call sites |
|---|---:|
| `0x963db0` | **27 874** |
| `0x609350` | 23 934 |
| `0x1853b50` | 21 618 |
| `0x187b210` | 3 606 |
| `0x99a840` | 3 457 |
| `0xe25a00` | 3 172 |

### `0x963db0` — identified as a 64-byte block-bitmap operation

The hottest internal function walks a byte range in 64-byte strides and indexes a **word array at
`object+0x220`**:

```
963db0: push %rbp
963db1: mov  $0xffffffc0,%r11d          ; -0x40, the negative of one block
963dba: lea  (%rsi,%rdx,1),%r9d         ; end = start + length
963de0: lea  0x3f(%rax),%edx            ; offset + 63
963de3: cmp  %edx,%r8d                  ; bounds test
963de8: setbe %sil                      ; start <= offset+63
963dec: cmp  %eax,%r9d
963def: seta  %cl                       ; end > offset
963df2: add  $0x40,%eax                 ; advance one block
...
963e1e: and  $0x3f,%edx                 ; bit index within the word
963e21: shr  $0x6,%esi                  ; word index = offset >> 6
963e24: mov  0x220(%rbx,%rsi,8),%r12    ; <-- LOAD FROM THE BLOCK ARRAY
963e2c: shr  %cl,%r10                   ; shift by bit offset
963e39: shl  %cl,%r14                   ; mask construction
```

Read together: **one 64-bit word per 64-byte block**, indexed by `offset >> 6`, with the low 6 bits
selecting a bit inside the word, and masks built by shifting `-1`. That is a **range set/test over a
block bitmap** — the shape of page-residency or dirty-block tracking.

**Recorded as a strong reading, not a certainty.** The structure (stride `0x40`, `>>6` index, `&0x3f`
bit offset, `-1`-derived masks, array at `+0x220`) is measured; whether it tracks residency, dirtiness
or allocation is not. What *is* certain is that it is not a copy: no `rep movs`, no wide load/store of
payload bytes — only word loads, shifts and masks.

### Why this changes the estimate for `openlibcuda`

| question | answer |
|---|---|
| how many entry points must a native backend provide? | 17 measured (`oc-0012`), the exported surface is 766 |
| how much internal machinery stands behind them? | **5 628 discovered functions, 198 560 call sites** |
| is that machinery reachable? | **yes, now** — entry points are known, even though unnamed |

Before this section the unlabelled region was a 22 MB blank. It now has 5 628 named-by-address entry
points, the hot ones ranked, and the hottest one identified. That is the difference between "unknown"
and "unread".

### Next measurements

1. `0x609350` (23 934 calls) and `0x1853b50` (21 618 calls) — the other two hot entries.
2. Which of the 17 minimal-path export bindings call into which discovered entries, to build the
   smallest subgraph a native backend must reproduce.
3. Whether `+0x220`'s array belongs to a device or a context object, which decides where our own block
   tracker lives.

## 7. The other two hot internals, read

### `0x609350` (23 934 calls) — dynamic-array growth with an inline-buffer sentinel

```
609351: lea -0x286e8(%rip),%rdx    # 0x5e0c70   a static address — the SENTINEL
609367: mov 0x14(%rdi),%eax         object + 0x14  = element COUNT
60936a: mov (%rdi),%rdi             object + 0x00  = data pointer
60936d: lea 0x1(%rax),%ebx
609370: sar $1,%ebx
609372: add %eax,%ebx               ebx = count + ((count+1)>>1)   -> 1.5x growth
609377: cmp %esi,%ebx
609379: cmovl %esi,%ebx             never below the REQUESTED size
60937c: mov 0x18(%rax),%rax         parent + 0x18
609387: cmp %rdx,%rax
60938a: jne 609468                  data pointer != sentinel -> already heap, reuse path
609383: shl $0x5,%rsi               requested * 32   -> 32-byte elements
609390: add $0x8,%rsi               + 8 header bytes
609394: cmp $0x10,%rsi
60939d: cmovb %rax,%rsi             floor of 16 bytes
6093a1: call 5e0860                 allocate
```

Read together this is textbook **`std::vector`-style growth**:

| measured | meaning |
|---|---|
| element size | **32 bytes** (`shl $0x5`) |
| growth policy | **`count + ((count+1)>>1)`** — 1.5×, not 2× |
| requested-size floor | `cmovl` keeps the caller's request when larger |
| allocation floor | 16 bytes total including an 8-byte header |
| inline-buffer test | compares the data pointer against the **static address `0x5e0c70`** |

That last row is the distinctive one: an **inline / small-buffer sentinel**. The object's data pointer
equals a static address until it outgrows the inline capacity, which is why 23 934 sites call this one
function — every dynamic array in the driver grows through it.

**Recorded reading:** growth-of-a-32-byte-element-array with SSO. Certain parts: element size, 1.5×
policy, the sentinel comparison, the 16-byte floor. Uncertain: whether the 8-byte prefix is a length, a
capacity or a guard.

### `0x1853b50` (21 618 calls) — predicate-gated tail call

```
1853b5e: call e00070           test
1853b63: test %al,%al
1853b65: je   1853b80          false -> alternate path
1853b67: mov %r13d,%esi        restore args
1853b6a: mov %r12,%rdi
1853b6f: pop %r13 ; pop %r12   unwind OUR frame before the tail call
```

A thin predicate wrapper: it saves two arguments, asks `e00070` a yes/no question, and on `true` unwinds
its own frame **before** continuing — a tail call. Its 21 618 call sites therefore mostly cost one
predicate test plus a jump, which is why a wrapper of a dozen instructions ranks third in call
frequency.

### What the top three share

| entry | role | why it is hot |
|---|---|---|
| `0x963db0` | 64-byte block-bitmap range op | every residency/dirty update |
| `0x609350` | 1.5×-growth dynamic array | every growing container |
| `0x1853b50` | predicate-gated tail call | cheap, used everywhere |

These are **infrastructure**, not CUDA semantics: a block tracker, a vector, and a dispatch shim. That
is itself the finding — the driver's hottest code is generic runtime machinery, so none of the top three
is a candidate for a clean-room reimplementation's *CUDA* layer. They matter as evidence about how the
driver is built, not as behaviour `openlibcuda` must reproduce.

### Revised reachability estimate

| | before §6 | now |
|---|---|---|
| internal entries known | 0 | **5 628** |
| hot entries identified | 0 | **3** |
| character of the internal mass | unknown | **generic infrastructure over a device layer** |

The next question is therefore sharper: not "what is in the 22 MB" but **"which of the 5 628 entries do
the 17 minimal-path bindings actually reach?"** That is a graph query over data now on disk.

## 8. The "master dispatcher" is the error-name table — a correction, and a recovered asset

§6/§7 left the 22 MB blank. Following call-target density found `0x3683a0` reached by **727 of 766
exports**, which looked like a central API dispatcher. It is not. Reading it:

```
3683a0: lea -0x3(%rsi),%eax        ; key - 3
3683a9: cmp $0x1,%eax
3683ac: jbe 368400                 ; keys 3 and 4 short-circuit
3683ae: cmp $0x258,%esi            ; key 600 short-circuits
3683b6: mov $0x69,%ecx             ; hi = 105      <-- 105 ENTRIES
3683bd: lea 0x5ec3340,%rdi         ; table base
3683d7: lea (%rsi,%rcx,1),%eax     ; mid = lo + hi
3683da: shr $1,%eax                ; mid /= 2      <-- BINARY SEARCH
3683de: lea (%rdx,%rdx,2),%rdx     ; mid * 3
3683e2: lea (%rdi,%rdx,8),%rdx     ; base + mid * 24   <-- 24-BYTE RECORDS
3683e6: cmp (%rdx),%r9d            ; compare key against record->code
```

A binary search over **105 records of 24 bytes**, keyed by an integer — and the records' first fields
are consecutive small integers with two string pointers. That is the **error code → name/description
table**, not a dispatcher.

**Why 727 exports call it:** every failing API looks up its own error string for reporting. The
uniformity that looked like centralised dispatch is centralised *error reporting*.

### The table, recovered in full — `spec/re/libcuda-errors.txt`

```
record: <u32 code> <u32 pad> <ptr name> <ptr description> <u32 ordinal>
base:   0x5ec3340   count: 105   stride: 24   section: .data.rel.ro
```

All **105 of 105** name strings decoded. Sample:

| code | name |
|---:|---|
| 0 | `CUDA_SUCCESS` |
| 209 | `CUDA_ERROR_NO_BINARY_FOR_GPU` |
| **300** | **`CUDA_ERROR_INVALID_SOURCE`** |

### It independently confirms two results from this project

| our measurement | code | table says |
|---|---:|---|
| `otxas` cubin on an sm_89 card (`spec/oc-0023` §13) | **209** | `CUDA_ERROR_NO_BINARY_FOR_GPU` |
| `otxas` cubin on the GT 710, sm_35 (`spec/oc-0023` §13) | **300** | `CUDA_ERROR_INVALID_SOURCE` |

Both codes we reasoned about from behaviour alone are named exactly as the table names them. That is a
cross-check between two independent methods — the empirical error ladder and the recovered table — and
it is worth recording precisely because it *could* have disagreed.

### Correction summary for binary #3

| claim | correction |
|---|---|
| §6 "5 628 internal entry points discovered" | **stands** — call targets are still entry points |
| "`0x963db0` is a block-bitmap op" | stands (different function) |
| "`0x3683a0` is a central API dispatcher" | **wrong** — it is the error-name binary search |
| "727 exports route through one dispatcher" | **wrong** — they route through one *error reporter* |

The error in the earlier framing was inferring *purpose* from *call frequency*. High fan-in meant "many
callers", and I read that as "central dispatch". What it actually meant was "every failure path needs a
name".

### New estimate of the real dispatch

With the error lookup removed, the exported API is **not** centralised: the second-most-common target
reaches only 10 exports. So `libcuda` exports are thin, largely independent entry points over the
5 628-function internal mass — consistent with §2's forwarder finding (max 3).

## 9. The driver's real architecture — stub exports into a statically-initialised pointer table

With the error reporter set aside (§8), the 17 minimal-path exports showed **1 direct call each and 1
indirect call each**, and **zero** direct edges to any implementation. Reading one in full explains it.

### `cuMemAlloc_v2@0x3d4990` is ~20 instructions

```
3d4990: cmpl $0x321cba00,0x60543a0    ; MAGIC check against a global
3d499a: je   3d49d0                   ; magic present -> alternate path
3d499c: push %rbp
3d49a4: call *0x604d3f8               ; <-- the ONLY call: indirect through .data
3d49aa: test %eax,%eax
3d49ac: jne  3d49b0
3d49ae: leave ; ret                   ; success
3d49b0: mov  %eax,%esi
3d49b2: lea  0x559562f(%rip),%rdi     ; message string -> error reporting
```

### The pointer table is statically initialised, not filled at load

`0x604d3f8` is in `.data` and its **file contents** already hold `0x3e3570`:

```
.data @0x604d3f8  ->  0x00000000003e3570
```

and `0x3e3570` is a real implementation (a `0xc8` stack frame, which walks device state):

```
3e3570: push %rbp ; ... ; sub $0xc8,%rsp
3e3586: cmpb $0x0,0x6066a08           ; a global flag
3e358d: movl $0x3e7,-0xd8(%rbp)       ; <-- 0x3e7 = 999
```

So the architecture is:

```
exported symbol  ->  stub (magic check + one indirect call)  ->  .data pointer  ->  real implementation
```

**This is why a symbol-based call graph found nothing:** every real edge goes through a global pointer,
so no `call <label>` exists between an export and its implementation. The 22 MB internal mass is reached
only by pointer dereference.

### The 999 that started this whole investigation

`0x3e7` is **999**, and the implementation initialises its error slot to that value before doing
anything. Our very first `otxas` attempt returned exactly `rc=999`, and `spec/re/libcuda-errors.txt`
now names it:

```
0x03e7  999  CUDA_ERROR_UNKNOWN
```

That closes a loop opened many sessions ago: the opaque `999` was the driver's *default/uninitialised*
error value, not a code produced by our cubin. Recorded because it is the third independent
confirmation from this table (§8 confirmed 209 and 300).

### Consequences for `openlibcuda`

| question | answer, measured |
|---|---|
| how do we find the implementation behind an export? | read the `.data` pointer at the `call *0xN(%rip)` site, not the call graph |
| is the indirection dynamic? | **no** — statically initialised, so the mapping is recoverable without running |
| why does the magic check exist? | it distinguishes the real library from the **stub** library (`CUDA_ERROR_STUB_LIBRARY` is code `0x22`, §8) |
| what must a native backend reproduce? | the 17 entry points and their behaviour — not the indirection, which exists for the vendor's own stub/real selection |

### Next measurement

Resolve all 17 exports' `.data` pointers to their implementations — a table of 17 addresses, each
readable directly from the file. That is the true minimal implementation set, and unlike the call graph
it is reachable by static reading alone.

## 10. The 17 minimal-path implementations, resolved from the file

Following §9's method — read the `.data` pointer at each stub's `call *0xN(%rip)` site — all 17
minimal-path bindings resolve to concrete implementations. Full table in
**`spec/re/libcuda-minpath.txt`**.

| export | via slot | implementation |
|---|---|---:|
| `cuMemAlloc_v2` | `0x0604d3f8` | `0x3e3570` |
| `cuMemFree_v2` | `0x0604d408` | `0x3e3c90` |
| `cuMemcpyHtoD_v2` | `0x0604d500` | `0x44eee0` |
| `cuMemcpyDtoH_v2` | `0x0604d510` | `0x44f140` |
| `cuMemcpyDtoD_v2` | `0x0604d520` | `0x44f3a0` |
| `cuLaunchKernel` | `0x0604d5f8` | `0x458c00` |
| `cuModuleLoadData` | `0x0604ccf8` | `0x3ddc00` |
| `cuModuleGetFunction` | `0x0604cd18` | `0x3de5a0` |
| `cuCtxCreate_v2` | `0x0604d3b8` | `0x43d780` |
| … 8 more in the file | | |

**17 of 17 resolved.** Note the slots are contiguous in `.data` (`0x604cc68`…`0x604d5f8`), so the
implementation pointers form one array — the driver's own dispatch table, laid out by the linker.

### What this is worth

| before §9 | now |
|---|---|
| "the driver's work is in a 22 MB unlabelled region" | **17 named addresses**, each statically recoverable |
| "a call graph finds nothing" | the graph is a pointer table, and it is in the file |
| "the internal mass is unknown" | the minimal-path entries into it are identified |

This is the point where binary #3 stops being inventory and becomes usable: a native backend has **17
specific functions** to reproduce, and their addresses are known without executing anything.

### Honest limits

- The implementations are **located, not understood**. Nothing here says what any of the 17 does
  beyond its name.
- The remaining 749 exports' slots were not resolved; only the minimal path was, because that is the
  set a backend must match.
- The 5 628 discovered internal entries (§6) are still unnamed; the 17 are entry points *into* that
  mass, not a partition of it.

### Next

Read the three smallest implementations first — `cuDeviceGetCount` (`0x3ced80`),
`cuDeviceGetName` (`0x3cf030`), `cuCtxSynchronize` (`0x3dbbe0`) — because they are the least likely to
depend on GPU hardware, and therefore the ones a clean-room driver can be validated against before any
submission path exists.

## 11. The universal entry protocol — measured in 17 of 17 implementations

Every resolved implementation (§10) opens the same way. Measured mechanically across all 17:

```
3ced80: push %rbp ; mov %rsp,%rbp ; push regs ; sub $frame,%rsp
3ced91: cmpb $0x0,0x5c97b81(%rip)     # 0x6066919   <-- GLOBAL init byte
3ced98: movl $0x3e7,-0xc0(%rbp)                     <-- error seeded to 999
3ceda2: movq $0x0,-0xa0(%rbp)                       <-- zero output 1
3cedad: movq $0x0,-0xa8(%rbp)                       <-- zero output 2
```

| measure | result |
|---|---|
| implementations that seed their error slot with `0x3e7` = **999** | **17 / 17** |
| implementations that test a global initialisation byte first | **17 / 17** |

**`0x3e7` is `CUDA_ERROR_UNKNOWN`** (`spec/re/libcuda-errors.txt`). So every API starts by assuming the
worst and overwrites the value only on a real result. That is why `999` appeared as our very first
`otxas` error: it is the driver's *default*, not a diagnosis.

Each implementation also **zeroes its output parameters before doing anything**, so a failure path that
returns early cannot leave a caller's pointer holding a stale value. §13 of `libcublas` recorded the
same discipline in the state constructor (writing NULL on total failure).

### This is the contract a native backend must reproduce

It is a *behavioural* contract, cheap to state and easy to get wrong:

1. consult device/global initialisation state first;
2. default the result to `CUDA_ERROR_UNKNOWN` (999), not to `CUDA_SUCCESS`;
3. zero every output parameter up front;
4. overwrite the result only on a determined outcome.

Reporting success-by-default is the natural implementation and it is **wrong** — the vendor's own
library reports 999 on any path that never reached a conclusion. A drop-in that returned `CUDA_SUCCESS`
for an unwalked path would silently pass failures up to `llama.cpp`.

## 12. `cuDeviceGetCount@0x3ced80` — read past the prologue

```
3cedd0: mov 0x6052570,%eax        ; is the device LIST populated?
3cedd6: test %eax,%eax
3cedd8: je  3cedf8                ; not yet -> probe
3cedeb: call 3aa0d0               ; populated -> use the existing list
3cedf8: lea -0x80(%rbp),%rdi
3cedfc: mov $0x100,%esi           ; probe buffer = 0x100 bytes
3cee09: call 187b2a0              ; device enumeration
3cee12: test %rbx,%rbx
3cee15: je  3cefa8                ; NULL out-pointer -> error path
3cee1b: mov 0x60545b8,%edx        ; GLOBAL device count
3cee21: mov %edx,(%rbx)           ; *count = that value
3cee23: mov %eax,-0xc0(%rbp)      ; error = enumeration result
```

So `cuDeviceGetCount(int *count)` is:

1. a **global list-populated flag** at `0x6052570`;
2. if unset, enumerate into a **`0x100`-byte stack buffer** via `0x187b2a0`;
3. write the **global device count** at `0x60545b8` into `*count`;
4. a **null out-pointer is an error path**, not a crash;
5. the error slot is seeded 999 (§11) and overwritten with the enumeration result.

### The globals are all `.bss` — zero at load

| symbol | address | section | initial value |
|---|---|---|---|
| list-populated flag | `0x6052570` | **`.bss`** (NOBITS) | **0** |
| device count | `0x60545b8` | **`.bss`** | **0** |
| init byte | `0x6066919` | **`.bss`** | **0** |
| **stub magic** | `0x60543a0` | **`.bss`** | **0** |

The last row completes §9: `cmpl $0x321cba00, 0x60543a0` compares against a **zero-initialised `.bss`
slot**, so in the real library the magic never matches and the stub branch is never taken. The magic
exists only so a *stub* build can mark itself.

### Why this is the right first implementation to reproduce

`cuDeviceGetCount` needs no GPU: it reports a cached count, enriched by enumeration. A clean-room driver
can therefore implement it, and be validated, **before any submission path exists** — which is exactly
what an open driver needs first.

Its observable contract, from the listing:

| input | behaviour |
|---|---|
| valid pointer | writes the count, returns the enumeration result |
| **NULL pointer** | error path — must not write, must not fault |
| first call | enumerates, then caches |
| later calls | served from the cache |

### Not established

Whether `0x187b2a0` enumerates PCI devices, DRM nodes, or an internal table; and whether the `0x100`-byte
buffer caps the device count at 32 (0x100 / 8 bytes per entry) or is a structure of another shape.
Recorded as unknown rather than guessed — the buffer size is measured, its interpretation is not.

## 13. `cuDeviceGetName@0x3cf030`, and the per-API state arrays it exposed

```
3cf038: mov %esi,%r13d          ; arg2 = buffer length (32-bit)
3cf03d: mov %rdi,%r12           ; arg1 = name buffer
3cf041: movslq %edx,%rbx        ; arg3 = device ordinal, SIGN-EXTENDED to 64-bit
3cf04b: cmpb $0x0,0x5c978c8(%rip)   # 0x606691a   <-- init byte, ONE GREATER than GetCount's
3cf052: movl $0x3e7,-0xd0(%rbp)     error seeded 999
3cf05c: movq $0x0,-0xb0(%rbp)       four output slots zeroed
3cf08e: mov 0x5c834e0(%rip),%eax    # 0x6052574   <-- state flag, FOUR MORE than GetCount's
3cf0a9: call 3aa0d0                 same helper as GetCount
```

**Signature, measured:** `(char *name, int len, CUdevice ordinal)` — `len` is a 32-bit `int` and the
ordinal is sign-extended, so a negative device index is representable and must be rejected rather than
wrapped.

### The interesting part: the offsets are not arbitrary

| API | init byte | state slot |
|---|---|---|
| `cuDeviceGetCount` | `0x6066919` | `0x6052570` |
| `cuDeviceGetName` | **`0x606691a`** | **`0x6052574`** |

`+1` for the init byte and `+4` for the state slot. That is not coincidence, and scanning the whole
binary confirms it:

```
init bytes : 0x6066916 0x6066917 0x6066918 ... 0x606691f   (consecutive, 2 references each)
state slots: 0x6052570 0x6052574 0x6052578 ... 0x60525fc   (4-byte stride, 1+ reference each)
```

**Each API therefore owns one initialisation byte and one 32-bit state slot**, in two parallel arrays.
The per-API parallelism is the driver's actual state design — not one shared context, and not a struct
per API, but two dense tables indexed by API.

### Why this matters for `openlibcuda`

It gives an ordering the clean-room driver must not violate:

1. **per-API** initialisation — two APIs can be independently initialised, so a failure in one must not
   block another;
2. **per-API** state — the cached device count and the cached name list are separate slots, so
   `GetName` must not assume `GetCount` ran first (the measured code checks its *own* byte);
3. the shared enumeration helper (`0x3aa0d0`) is called from both, so the *enumeration* is common while
   the *caching* is per-API.

### Not established

Whether the two arrays are bounded (how many API slots exist), and what a *set* init byte means versus a
cleared one beyond "already initialised". The `0x6066916`–`0x606691f` range is contiguous, but the
binary contains no measured length for it, so no bound is claimed.

## 14. Correction to §13 — the init flags are **scattered**, not a dense array

§13 claimed "two parallel dense arrays" from two data points. Reading all 17 refutes it:

| implementation | init byte | | implementation | init byte |
|---|---|---|---|---|
| `cuInit` | `0x6066916` | | `cuMemHostAlloc` | `0x606693c` |
| `cuDeviceGetCount` | `0x6066919` | | `cuMemFreeHost` | `0x606693b` |
| `cuDeviceGetName` | `0x606691a` | | `cuMemHostGetDevicePointer_v2` | `0x6066a0c` |
| `cuDeviceGetAttribute` | `0x606691e` | | `cuMemcpyHtoD_v2` | `0x6066a29` |
| `cuCtxSynchronize` | `0x6066926` | | `cuMemcpyDtoH_v2` | `0x6066a2b` |
| `cuModuleLoadData` | `0x6066928` | | `cuMemcpyDtoD_v2` | `0x6066a2d` |
| `cuModuleGetFunction` | `0x606692c` | | `cuLaunchKernel` | `0x6066a48` |
| `cuCtxCreate_v2` | `0x6066a00` | | `cuMemAlloc_v2` | `0x6066a08` |
| `cuMemFree_v2` | `0x6066a0a` | | | |

**Gaps between sorted offsets:** `3, 1, 4, 8, 2, 4, 15, 1, 196, 8, 2, 2, 29, 2, 2, 27`.

There is no stride. The correct description is: **one region (`0x6066916`–`0x6066a48`, 306 bytes)
containing a per-API initialisation byte at a compiler-chosen offset, interleaved with other members.**
Two data points 1 and 4 apart looked like an array; 17 points show a struct.

The *state* slots are better behaved — `0x6052570`, `0x6052574`, `0x60525a4` all sit on a 4-byte grid —
but §13's "parallel arrays" framing is withdrawn for both until checked, because one verified half does
not license an unverified half.

## 15. The universal accessor — `0x3aa0d0`, called by every implementation

Every implementation in §10 calls the same helper with a 16-byte-identical call sequence:

```
3dbc3b: lea -0x98(%rbp),%r12     ; out state slot
3dbc42: lea -0xa0(%rbp),%rsi     ; &out
3dbc49: mov %r12,%rdi            ; the HANDLE
3dbc4c: call 3aa0d0
3dbc51: test %eax,%eax
3dbc53: je   ...                 ; 0 == success, proceed
```

and it is small enough to read completely:

```
3aa0d0: push %rbp ; mov %rsp,%rbp
3aa0d6: mov %rsi,%r13            arg2 = out pointer
3aa0db: mov (%rdi),%rax          <-- handle->[0x0]
3aa0de: test %rax,%rax
3aa0e1: je  3aa0f0               NULL -> initialise
3aa0e3: mov %rax,0x0(%r13)       *out = cached state
3aa0e7: xor %eax,%eax            return 0 (success)
...
3aa0f0: mov 0x6067c7c,%eax       global init state
3aa0fa: cmp $0x2,%eax            state 2 is special
3aa0ff: mov 0x6067c60,%eax       global counter
3aa108: lea -0x1(%rax),%edi      count-1
```

So it is **get-or-create**: `(handle, &out) -> 0 | error`, where the handle caches its state pointer at
`+0x0` and a null cache triggers initialisation. This is structurally the same idea as `libcublas`'s
`0x16fd50` thread-context getter (§12 there) — arrived at independently, because both solve "one runtime
object, many entry points".

### The complete measured protocol, in order

```
per-API init byte check   (scattered, §14)
error slot := 999         (§11)
zero every output         (§11)
0x3aa0d0(handle, &state)  (this section)
build a sized descriptor  (§25 of libcudart: leading tag == total size)
submit
overwrite error only on a determined outcome (§11)
```

That is now a specification a clean-room driver can be built against, entry point by entry point.

## 16. Argument widths for all 17 — measured from the implementations

The exported stubs pass registers straight through (§9), so widths cannot be read from them. They were
read from each implementation's prologue register saves. Full table in **`spec/re/libcuda-abi.txt`**.

| export | args | reading |
|---|---|---|
| `cuInit` | `a1:32` | flags is an `int` |
| `cuDeviceGetCount` | `a1:64` | `int *count` |
| `cuDeviceGetName` | `a1:64 a2:32` | `char *name, int len` |
| `cuDeviceGetAttribute` | `a1:64 a2:32` | `int *out, CUdevice_attribute, CUdevice` |
| `cuCtxCreate_v2` | `a1:64 a2:32` | `CUcontext *, unsigned flags, CUdevice` |
| `cuCtxSynchronize` | *(none saved)* | takes no argument that it stores |
| `cuMemAlloc_v2` | `a1:64 a2:64` | `CUdeviceptr *, size_t` |
| `cuMemFree_v2` | `a1:64` | `CUdeviceptr` |
| `cuMemHostAlloc` | `a1:64 a2:64 a3:32` | `void **, size_t, unsigned flags` |
| `cuMemHostGetDevicePointer_v2` | `a1:64 a2:64 a3:32` | `CUdeviceptr *, void *, unsigned` |
| `cuMemFreeHost` | `a1:64` | `void *` |
| `cuMemcpyHtoD_v2` / `DtoH` / `DtoD` | `a1:64 a2:64 a3:64` | `CUdeviceptr, ptr, size_t` |
| `cuModuleLoadData` | `a1:64 a2:64` | `CUmodule *, const void *` |
| `cuModuleGetFunction` | `a1:64 a2:64 a3:64` | `CUfunction *, CUmodule, const char *` |
| `cuLaunchKernel` | `a1:64 a2:32 a3:32 a4:32 a5:32 a6:32` | `CUfunction *, grid.x/y/z, block.x/y/z` |

### What this settles

1. **`cuLaunchKernel`'s first six arguments are one pointer and five 32-bit ints** — the two `dim3`
   values arrive flattened, not as structs. Further arguments (`sharedMemBytes`, `hStream`, `kernelParams`,
   `extra`) are not in the measured six and were not read.
2. **Every `CUdeviceptr *` output is 64-bit**, while the surrounding sizes are 64-bit and the flags are
   32-bit — so a caller passing a 32-bit flag where a pointer is expected is caught by width alone.
3. **`cuCtxSynchronize` saves nothing**, consistent with it reading its handle from a callee-provided
   context rather than an argument it stores.

### Limits

Widths are the *stored* width in the prologue. A 64-bit register that is only ever read as 32-bit later
would still appear as `a1:64` here if the first save was 64-bit. And no *semantics* is implied: this
table fixes calling conventions, not behaviour.

## 17. `cuModuleLoadData` — what the loader accepts, and the `e_shoff` measurement

This section records libcuda's behaviour as **consumer** of a cubin, which is a different question from
its export surface. It is where our own writer was wrong.

### 17.1 The observation that located the bug

`otxas` emitted a cubin with `e_type ET_EXEC`, `e_machine 190`, `e_flags 0x230523`, 9 sections with
per-kernel naming, and metadata sections typed `0x70000000`/`0x7000000b`. Every field `readelf` printed
looked correct — and `cuModuleLoadData` **SIGSEGV'd inside `libcuda.so.1`**.

Ten earlier attempts had compared exactly those `readelf`-visible fields and found no difference. The
field that was wrong is invisible in that comparison, because `readelf` reports it as a *consequence*:

```
$ readelf -S our.cubin
There are 9 section headers, starting at offset 0
```

`e_shoff` was **zero**. Two assignments had been swallowed by a trailing comment in the writer:

```c
eh->e_flags=0x230523;  // ... high bits = toolkit eh->e_shoff=off_sh; eh->e_ehsize=...
                                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ inside the comment
```

So the section header table was never pointed at, and the "table" a loader walks is the ELF header
followed by whatever bytes come next.

### 17.2 Effect on the loader, measured

| | `cuModuleLoadData` result |
|---|---|
| `e_shoff = 0` | **SIGSEGV** inside `libcuda.so.1` |
| `e_shoff = 0x3c0` (correct) | **`rc = 209`** = `CUDA_ERROR_NO_BINARY_FOR_GPU` |

A crash became a diagnosis. This matters beyond our writer: a fault inside the loader is unattributable,
while `209` says *"the file was read and this GPU is not in it"* — and 209 is one of the 105 codes
recovered from `.data.rel.ro` (§8), so the verdict is legible without symbols.

### 17.3 What is still missing, now narrowed

Patching `e_flags`' low byte from `0x23` (sm_35) to `0x59` (sm_89) and retesting still returns `209`.
So **arch agreement is not carried by `e_flags`**. The remaining candidate class is the `.nv.info` entry
attribute records (`EIATTR`), which are TLV: a wrong payload width shifts every later record silently.

Known `EIATTR` names from the binary's own strings: `EIATTR_MERCURY_ISA_VERSION`,
`EIATTR_MERCURY_FINALIZER_OPTIONS`, plus the `KPARAM` family. The next measurement is a record-by-record
diff of `.nv.info.<entry>` between our cubin and one the driver accepts — mechanical, not another guess.

### 17.4 Acceptance for this section

`cuModuleLoadData` returns **0** on our cubin, and the kernel launched from it must produce correct
results. Until then `otxas` reports *written but unverified* (exit 2) rather than claiming success, and
`STATUS.md` lists cubin loading as blocked.

## Method

Family-by-family export census, then per-family disassembly of the entry points a llama.cpp run actually
calls, reading the stub/table dispatch pattern and the error-code table.

## Evidence

740 of 766 exports mapped and 105 error codes enumerated (`spec/re/libcuda-errors.txt`); the minimal call
sequence is in `spec/re/libcuda-minpath.txt` and is what `libocuda` executes - 0 of 4096 GEMM cells wrong
through the `cu*` surface alone.
