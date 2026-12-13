# Spec oc-0011 — libcublasLt structure (161 exports, layer model)

`libcublasLt.so.11.5.2.43`. Measured with `nm -D`. This is the library modern frameworks
actually call, so its organisation decides what a drop-in must imitate and what it may ignore.

## 1. Three layers, visible in the symbol names

```
public generic API          cublasLtMatmul, *Desc{Create,Destroy,Get,Set}Attribute,
(§2, ~40 exports)           *MatrixLayout*, *Preference*, *Algo*, Logger*, ShutdownCtx

typed engine families       cublasLt{TSS,TST,SSS,VCC,VCV,ZZZ}Matmul
(6 families x 6 = 36)         + MatmulAlgoCapGetAttribute, AlgoCheck,
                              AlgoGetHeuristic, AlgoGetIds, AlgoInit

legacy bridge               cublasLtLegacyGemm{SSS,HSS,HSH,HHH,DDD,ZZZ,CCC,
(15 exports)                  TSS,TST,BSS,BII,ACC}
                            + LegacyGemmUtilization{CCC,DDD,ZZZ}
```

`cublasLtMatmul` is a **dispatcher**, not an implementation. The work happens in the typed
families, each of which carries its own algo enumeration, capability query, validation and
heuristic — five supporting entry points per matmul entry point.

## 2. The typed naming decays to operand precision

The three-letter infix names the A/B/C element types. Decoded from `LegacyGemm` names, where
the same letters combine with unambiguous ones:

| letter | type | evidence |
|---|---|---|
| `S` | float | `LegacyGemmSSS` |
| `D` | double | `LegacyGemmDDD` |
| `C` | complex float | `LegacyGemmCCC` |
| `Z` | complex double | `LegacyGemmZZZ` |
| `H` | fp16 | `LegacyGemmHHH`, `HSS`, `HSH` (mixed half/float) |
| `T` | tf32 | `LegacyGemmTSS`, `TST` |
| `B` | bf16 | `LegacyGemmBSS`, `BII` |
| `I` | int8 | `LegacyGemmBII` |
| `A` | int32 accumulate? | `LegacyGemmACC` — **inferred, unconfirmed** |
| `V` | unknown | appears only as `VCC`/`VCV`; **not confirmed** |

So precision is not a runtime parameter in this library; it selects a *function family* at
lookup time. `cublasLtMatmul` reads the descriptor types and calls the matching family.

## 3. The finding that matters: Lt is not independent of cuBLAS

`cublasLtLegacyGemm*` means **libcublasLt carries its own copies of the legacy GEMM kernels**,
not that it calls into libcublas. Two consequences:

1. `libcublas.so` and `libcublasLt.so` ship the *same* kernel families twice. That is why the
   toolkit is bloated in bytes — consistent with `spec/oc-0007` and `oc-0008`.
2. **One implementation serving both entry surfaces matches the vendor architecture**, not a
   shortcut. `libocblas` exporting both `cublasSgemm*` and `cublasLtMatmul` from one kernel is the
   same layering NVIDIA ships, with the duplicate copy removed.

## 4. Hidden global state

`cublasLtShutdownCtx` takes no handle — the library owns a process-global context. Any faithful
implementation must therefore be safe to call before any `cublasLtMatmulDescCreate` and to tear
down once. Ours has no such global, which is a difference worth stating rather than hiding.

## 5. Our coverage, against the measured set

| group | vendor | ours |
|---|---:|---:|
| `MatmulDesc*` | 4 | 4 |
| `MatrixLayout*` | 4 | 4 |
| `Preference*` | 4 | 4 |
| `Matmul` (dispatcher) | 1 | 1 |
| `MatmulAlgoGetHeuristic` / `AlgoCheck` / `AlgoCapGetAttribute` | 3 | 3 |
| Logger* | 6 | 2 |
| `MatrixTransform` + desc | 5 | 0 |
| `ShutdownCtx` | 1 | 0 |
| typed engine families | 36 | 0 (the dispatcher serves every type it supports) |
| `LegacyGemm*` bridge | 15 | 0 |
| **total** | **161** | **20** |

The 51 typed/bridge exports are internal routing that a single dispatcher subsumes; a consumer
that calls `cublasLtTSSMatmul` directly would break, and that is a real, stated limit. The gaps
that matter for honest drop-in are `cublasLtMatrixTransform` (5 exports) and `ShutdownCtx`.

## 6. Revised implementation order, from this census

1. `cublasLtMatrixTransform` — 5 exports of layout conversion, used by frameworks when a tensor
   arrives in the wrong order. Small, testable, and currently a hard `NOT_SUPPORTED`.
2. Epilogue fusion on the dispatcher (`oc-0009` §5) — still the #1 consumer blocker.
3. Logger completion (4 exports) — trivial, and makes the other two debuggable.
4. Typed families — **only if a named consumer calls them directly.** Emulating the routing layer
   with no consumer is the blind-implementation failure mode.
