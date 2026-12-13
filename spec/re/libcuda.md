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
