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

## §4 — per-API init guard table (CORRECTED: the stride is NOT uniform)

Every export checks two guard bytes before doing anything. Measured offsets:

| export | primary guard | secondary guard |
|---|---|---|
| `cublasLtMatmul` | `0x17a0aa50` | `0x17a0aa40` |
| `cublasLtMatmulDescSetAttribute` | `0x17a0ac48` | `0x17a0ac38` |
| `cublasLtMatmulDescCreate` | `0x17a0ac88` | `0x17a0ac78` |

**The pair gap is `0x10` — 3 of 3.**

**The stride between APIs is `0x1f8` then `0x40`** — `0x1f8` is not a multiple of `0x40`.

> **Correction (kept, not deleted).** An earlier version of this section claimed a "uniform `0x40`
> grid". That came from **two** data points, `MatmulDescCreate` and `MatmulDescSetAttribute`, which do
> happen to be exactly `0x40` apart. A third measurement (`cublasLtMatmul`) broke it immediately:
> `0x1f8`. This is the same failure as the "uniform 16-byte record table" in `libcuda` (§25 there) —
> two points describe a line, not a layout. The guards are at **compiler-chosen offsets**, exactly
> like `libcuda`, and a table of measured offsets is the only safe model.

That leaves the four-library comparison as:

| library | init-state design |
|---|---|
| `libcudart` | one state object per handle, `.bss` flags at scattered offsets |
| `libcublas` | two global init-guard bytes, then a global pointer |
| `libcuda` | per-API init bytes at compiler-chosen offsets, gaps 3,1,4,8,2,4,15,1,196,… |
| `libcublasLt` | per-API guard **pairs** (gap `0x10`) at compiler-chosen offsets |

The pair-of-two-guards shape is genuinely different from the others and is what survives measurement.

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

## §7 — `cublasLtMatmul` (`0xf3fb50`): 16 arguments, 6 in registers

The prologue spills the register arguments immediately, which fixes the whole entry ABI:

```
rdi -> %rbx              lightHandle
rsi -> %r13              computeDesc
rdx -> -0x358(%rbp)      alpha
rcx -> -0x348(%rbp)      A
r8  -> %r12              Adesc
r9  -> %r14              B
[stack] 0x10(%rbp) ...   Bdesc, beta, C, Cdesc, D, Ddesc, algo, workspace, workspaceSize, stream
sub $0x348,%rsp          (840 bytes of frame + 0x48 pushed)
```

That matches the public 16-argument signature with the SysV split: **6 in registers, 10 on the stack**,
all pointers 64-bit.

### Validation order, measured

```
test %rbx,%rbx              lightHandle NULL -> status 1
cmpb $0x0,0xb8(%rbx)        byte at handle+0xb8 must be non-zero -> status 1
test %r12,%r12              Adesc NULL
sete %dl / cmpq $0x0,0x10(%rbp)   Bdesc (first stack arg) NULL
...
```

Two facts worth keeping:

1. **The handle carries an operational byte at `+0xb8`** and the matmul refuses when it is zero. So a
   handle can exist yet not be usable — a state distinction the simpler libraries do not have.
2. **Guards are checked before the argument nulls**, and arguments are checked before any descriptor
   is dereferenced.

`cublasLtGetEnvironmentMode` (`0xd71ee0`) is consulted again, reading `+0x40` (mode vs `4`), `+0x44`
(`& 0x10`) and `+0x48` (byte) — the same three fields as `MatmulDescCreate`, so the environment struct
gates both construction and execution.
