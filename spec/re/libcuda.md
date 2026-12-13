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
