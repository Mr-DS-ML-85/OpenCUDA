# libcublasLt.so.13.2.1.1 — RE notes

`502 605 048 B`, sha256 `a171fffeac32be8f…`, **187 defined dynamic symbols, all `cublasLt*`**.
The largest file in the toolkit and the smallest export surface of the three libraries read so far —
which is why size was the wrong measure of effort.

## §1 — export census (`spec/re/libcublaslt-exports.txt`)

| family | count |
|---|---:|
| descriptor (`*Desc*`, `*MatrixLayout*`, `*Algo*`, `*Preference*`) | **103** |
| other | 28 |
| utility (`Transform`, `Copy`, `Set`, `Get`) | 18 |
| matmul (`*Matmul*`) | 18 |
| lifecycle (`Create`, `Destroy`, `_v2`) | 15 |
| selection (`*Heuristic*`, `*AlgoCheck*`, `*AlgoGet*`) | 5 |

The descriptor family is more than half the library. That is the first thing worth knowing: the work is
in handle plumbing, not in arithmetic.

## §2 — six `_internal` init functions back the whole descriptor family

The dynamic symbol table leaks internal names, which gives semantics without guessing:

| internal | address |
|---|---|
| `cublasLtMatrixLayoutInit_internal` | `0xf42430` |
| `cublasLtGroupedMatrixLayoutInit_internal` | `0xf429f0` |
| `cublasLtMatmulDescInit_internal` | `0xf46f50` |
| `cublasLtEmulationDescInit_internal` | `0xf47c30` |
| `cublasLtMatmulPreferenceInit_internal` | `0xf47df0` |
| `cublasLtMatrixTransformDescInit_internal` | `0x1b8fcc0` |

So the 103 descriptor exports are **not** 103 implementations. There is one init per descriptor *kind*,
and the `Create` exports are allocator + init + handle-store wrappers around them.

## §3 — measured signatures

```
cublasLtMatmulDescCreate(cublasLtMatmulDesc_t *out, cublasComputeType_t computeType,
                         cudaDataType scaleType, cublasLtEpilogue_t epilogue)
    rdi=out  esi=computeType  edx=scaleType  (prologue: mov %rsi,%r13d; mov %rdi,%r12; mov %edx,-0x54)

cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t desc, cublasLtMatmulDescAttributes_t attr,
                               const void *buf, size_t size)
    rdi=desc  esi=attr  rdx=buf  rcx=size
```

Widths are the *stored* widths in the prologue; `computeType`, `attr`, `scaleType` and `epilogue` are all
32-bit, `out`/`buf` are 64-bit, `size` is 64-bit.

`cublasLtMatmulDescCreate` spans `0xf477c0`–`0xf47c30` (1136 bytes) before
`cublasLtEmulationDescInit_internal`, so it is a real body, not a forwarder.

## §4 — per-API init guard table with a **uniform 0x40 stride**

Every export checks two guard bytes before doing anything:

| export | guard pair |
|---|---|
| `cublasLtMatmulDescCreate` | `0x17a0ac88`, `0x17a0ac78` |
| `cublasLtMatmulDescSetAttribute` | `0x17a0ac48`, `0x17a0ac38` |

Difference between the pairs: **`0x40`**. Difference within a pair: **`0x10`**. So this library lays its
per-API init state out as a **regular table**, stride `0x40`, two flags `0x10` apart.

This is the third distinct design across three libraries, and none of them transfers:

| library | init-state design |
|---|---|
| `libcudart` | one state object per handle, `.bss` flags at scattered offsets |
| `libcublas` | two global init-guard bytes, then a global pointer |
| `libcuda` | per-API init bytes at compiler-chosen offsets, gaps 3,1,4,8,2,4,15,1,196,… |
| `libcublasLt` | **per-API guards on a uniform `0x40` grid** |

The lesson repeats: read the layout out of each library, never carry it over from the last one.

## §5 — `computeType` dispatches through a 16-entry jump table

After the guards, `cublasLtMatmulDescCreate` does:

```
lea -0x40(%r13),%eax        ; computeType - 0x40
cmp $0xf,%eax
ja  <error path>            ; anything outside 64..79 rejected
lea 0x59f53ef(%rip),%rdx    ; jump table @0x693cc58
movslq (%rdx,%rax,4),%rax
add %rdx,%rax
jmp *%rax                   ; 16 targets
```

So `computeType` is validated to the range **64..79** and then dispatched by a 16-entry relative jump
table at `0x693cc58`. An out-of-range value does not silently default — it takes the error path.

## §6 — `cublasLtGetEnvironmentMode` gates behaviour

Both exports call `cublasLtGetEnvironmentMode` (`0xd71ee0`) and then inspect three fields of the returned
struct: `0x40` (a mode, compared against `4`), `0x44` (a flag bitmask, tested with `& 0x10`) and `0x48`
(a byte). A configuration struct therefore changes descriptor behaviour, so it is part of the observable
contract rather than an optimisation detail.
