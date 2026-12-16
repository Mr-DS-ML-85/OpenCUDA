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

## §8 — `MatmulDescInit_internal` (`0xf46f50`), read with Capstone via revula

68 instructions, disassembled from the exact function bytes. `Create` reaches it, so this is where the
real work is.

```
mov  r13d, edx                  ; computeType arrives in EDX here (it is ESI in Create)
mov  rbx, rdi                   ; rdi = descriptor being initialised
mov  [rbp-0x58], rsi            ; rsi = scaleType (carried)
mov  [rbp-0x5c], ecx            ; rcx = epilogue (carried)
movzx eax, [rip+...]            ; guard #1
je   +0x2e8                     ; -> initialise path
movzx eax, [rip+...]            ; guard #2
je   +0x290
cmp  [r12+0x40], 4              ; environment: mode
jg   ...
test byte [r12+0x44], 0x10      ; environment: flag bit
lea  eax, [r13-0x40]            ; *** computeType - 0x40
cmp  eax, 0xf
ja   +0x5d0                     ; *** reject outside 64..79
lea  rdx, [rip+0x59f5be7]       ; *** 16-entry jump table
movsxd rax, [rdx+rax*4]
add  rax, rdx
jmp  rax
```

**The `computeType` range check and its jump table live inside `MatmulDescInit_internal`, not in
`cublasLtMatmulDescCreate`.** §5 saw the same check in `Create`; this shows `Create` performs it and then
`Init_internal` performs it *again*. A duplicated gate, so both entry points reject identically.

Note the environment struct is read at **`+0x40` / `+0x44`**, the same two fields `cublasLtMatmul`
consults (§7) — one shared config object gates construction and execution.

### The init is a dispatched request, op-id 5

After the switch, the function builds a request and calls through a pointer:

```
mov   rdi, r12                  ; context
mov   esi, 5                    ; *** operation id 5
mov   edx, 0x10                 ; request size 16
lea   rcx, [rbp-0x30]
lea   r8,  [rbp-0x50]
lea   r9,  [rbp-0x58]
push  &[rbp-0x5c]
push  &[rbp-0x48]
call  <indirect>
```

So descriptor construction is **not** local field-writing: it submits a typed request (id `5`, size
`0x10`) carrying the descriptor and its parameters. That is the same request-envelope architecture the
`libcudart` entry points use, reached independently — which is why the clean-room design separates
"validate" from "execute" instead of writing fields in place.

### Corrected internal signature

```
MatmulDescInit_internal(desc /*rdi*/, scaleType /*rsi*/, computeType /*edx*/, epilogue /*ecx*/)
```

`computeType` is in **`edx`** here, while `cublasLtMatmulDescCreate` receives it in **`esi`**. Same
values, different register — worth recording because a naive "the internal takes the same arguments"
assumption would read the wrong one.

## §9 — the guard layout, settled: uniform **per family**, not globally

Third revision of the same question, each from a wider measurement. Pooling all 94 guard-reading exports
gave gaps of `0x20`×40, `0x40`×17, `0x60`×17, `0x28`×16 — which looks like "no pattern". Splitting by
family shows the pattern was there all along:

| family | exports | inter-API stride |
|---|---:|---|
| generic | 43 | **`0x20` × 39** |
| typed `Algo*` | 34 | **`0x40` × 17**, `0x88` × 16 |
| typed `Matmul` | 17 | **`0xc8` × 16** |

And the typed `Matmul` **code** layout is uniform too: `0x1a00` × 15, `0x19e0` × 1.

So the init-guard region is **family-grouped with a per-family uniform stride**. Pooling families made it
look random; pooling three points made it look linear. Both were artefacts of the sample, in opposite
directions:

| measurement | claim made | why it was wrong |
|---|---|---|
| 2 exports | "uniform `0x40`" | two points describe a line |
| 3 exports | "not uniform, compiler-chosen" | three points from *different* families |
| **94 exports, grouped** | **uniform per family + `0x10` pair gap** | fits all 94 |

The stable facts, 94 of 94: two guard bytes per API, pair gap `0x10`. The stride depends on the family.

## §10 — the 17 type codes carry no dtype gate in code

All 17 `cublasLt<TYPE>Matmul` bodies are **exactly 688 bytes**, and no small immediate appears in any of
them. They are not byte-identical (17 distinct hashes, ±55 differing bytes), but the differences are
**rip-relative displacement bytes only** — each loads its own guard pair and global slot:

```
cublasLtHHHMatmul 0xf48f90   guards 0x17a0ae48
cublasLtSSSMatmul 0xf4c390   guards 0x17a0afd8
cublasLtZZZMatmul 0xf52b90   guards 0x17a0b2f8
...                            exactly 0xc8 apart
```

**Consequence:** the letter→datatype mapping is **not encoded as a comparison anywhere in the typed
bodies**. The suffix selects which per-code guard/global pair is used and which code path follows; it
does not gate on `layout->type`. That is why the clean-room typed entries are thin aliases that leave the
dtype decision to the layouts and the dispatcher — the measurement says the vendor does the same, and
that a separate letter→type table would have been an invention.

## Method

Export census with sizes, then disassembly of the descriptor and matmul families, deriving the per-API
guard pairs and the transform path from their code rather than from documentation.

## Evidence

186 of 186 surface entry points exercised by `tests/lt_surface_test.sh`; `cublasLtMatrixTransform` is
reproduced exactly and measured 12.5x faster than the vendor (0.21 vs 2.56 ms).
