# The `.cu` subset ocgen accepts: declared, enforced, and bounded on both sides

## Artifact

The frontend under test is `ocgen/src/cu.rs` (lexer → parser → `.otx` lowering), reached through
`libonvrtc.so` exactly as an application would reach it. The specification of "what nvcc accepts" is nvcc's own
behaviour on the CUDA sources in this repository; the specification of "what this subset accepts" is the parser,
which is the only authority that matters here.

Gate, two halves: `tests/cu_subset_test.sh` (**33 constructs**: 20 accepted with the PTX they must produce, 13
refused by name) and `tests/intrinsics_test.sh` (**runs on hardware and compares against a CPU reference** — compile
success is not the claim).

## Method

Two tables, and the gate fails if either is wrong in either direction:

* **accepted** — each construct must compile *and* the PTX must contain the instruction it is supposed to lower to.
  "It returned 0" is not evidence: a wrong lowering also returns 0.
* **refused** — each construct nvcc accepts and this subset does not must fail with a message that **names the
  construct**. A bare parse error at the next `;` tells the caller nothing.

This is the pattern the project uses everywhere: a claim is worth what its failure mode is worth.

## What the subset is

| category | accepted |
|---|---|
| types | `float`, `int`, `unsigned`, `void`, pointers to them (one or two levels) |
| declarations | `T x;`, `T x = expr;` |
| assignment | `x = expr;`, `a[i] = expr;` |
| arithmetic | `+ - *` on float and integer |
| comparisons | `< > <= >= == !=` |
| control | `if`, `while`, `for` with `i++` / `i--` / `i += n` / `i -= n` |
| blocks | `{ ... }` |
| literals | integers (`[0-9]`, `u`/`U` suffix), **floats with fraction, exponent and `f`/`F` suffix** |
| barrier | `__syncthreads();` → `bar.sync 0` |
| shared memory | `__shared__ float s[N];`, `__shared__ int t[N];` → `.shared` + `ld.shared.f32/u32` |
| vectors | `float4 *`, `float4 v = a[i];`, `c[i] = v;` → `ld.global.v4.f32` / `st.global.v4.f32`, **16-byte stride** |
| atomics | `atomicAdd(ptr, v)` → `atom.global.add.u32` (a call as a statement is supported for atomicAdd) |
| templates | `template <...>` with any number of parameters; `-DT=int` picks the instantiation, `-DN=32` supplies a non-type |
| **multiple functions** | any number of `__device__` helpers plus one `__global__` kernel; helpers are **inlined** at each call site with alpha-renamed locals; a helper may call a helper; `return` carries the value |
| arithmetic | `+ - * / %` on float and integer (float `%` is fmod, built from `cvt.rzi.f32.f32`) |
| atomics | `atomicAdd` (u32/f32), `atomicExch`, `atomicMax`, `atomicMin`, `atomicCAS` |
| vectors | `float4 v; v.x = ...;`, component arithmetic, `float4` loads/stores |
| thread index | isolated `threadIdx.x`, `blockIdx.x`, `blockDim.x` → `%tid.x`, `%ctaid.x`, `%ntid.x` |
| intrinsics | `__dp4a(a,b,c)` → `dp4a`, `__shfl_down_sync(mask,v,delta)` → `shfl.sync.down.b32` |
| kernel idiom | `threadIdx.x + blockIdx.x * blockDim.x` as one composite expression |

## What it refuses, and why the refusal is explicit

`else`, `switch`, `do/while`, `break`, `continue`, `goto`, `struct`, `union`, `typedef`, `static`, `extern`,
any intrinsic not listed above (`__ballot_sync`, …), bitwise `& | ^`, shifts `<< >>`, `do/while`, `struct`,
`union`, `typedef`, `goto`, `static`, `extern`, and compound assignment outside a for-loop step. casts `(float)x`, division `/`, modulo `%`, bitwise `& | ^`, shifts
`<< >>`, compound assignment outside a for-step.

Each returns an error of the form `unsupported in this subset: <construct> - <what to do instead>`, and the gate
asserts the construct is named.

## Findings that changed the code

**1. Float literals were not lexed.** `1.5f` lexed as `Num(1)`, `Punct('.')`, `Ident("5f")`, so the parser
reported `expected ';', found Punct('.')` at the dot — a confusing error for a construct nvcc accepts. The lexer
took `[0-9uU]` only. Now fraction, exponent and suffix are lexed, and the literal lowers to a typed `F32` register
through a new `SetFImm` IR instruction, so `1.5f + a[i]` takes the float arithmetic path and not an integer one.

*Measured:* `1.5f` → `0f3FC00000`, `0.25f` → `0f3E800000`, `2e-3f` → `0f3B03126F`, `1.0` → `0f3F800000`. The gate
pins all three forms.

**2. `x += 1` used to report `unexpected token Punct('=')`.** The additive loop consumed the `+` and then failed on
the `=`; the compound-assignment refusal implemented earlier never ran because the parser had already left the
statement behind. Caught by the refusal table, not by reading the code. The check now sits **where `+` is consumed**.

**3. `int *a` never worked: every load was `ld.global.f32`.** The pointer's element type was parsed and then
dropped, so all loads and stores were emitted in the float class regardless of the source's type. It went unnoticed
because the float kernels — the only ones exercised — are correct either way. It surfaced when `__dp4a` received
`%f0, %f1, %f2`: `dp4a.u32.u32` with float registers is invalid PTX and would have been rejected at load time.
The element type now travels from the parameter list into codegen, and `int *` emits `ld.global.u32` /
`st.global.u32` into `.b32` registers.

*Measured:* `c[i] = __dp4a(a[i], b[i], c[i])` with `int *a,b,c` now emits
`ld.global.u32 %r1 … dp4a.u32.u32 %r4, %r1, %r2, %r3 … st.global.u32`.

**4. `ShAddr` emitted `mov.u64 %r, s;` - a 64-bit move into a 32-bit register.** The JIT rejected the whole module
with `218 INVALID_PTX` for both shared kernels. A shared address is a 32-bit offset within the block's window; the
instruction was right and the width was wrong. `mov.u32` fixed it.

**5. `float4` needed a 16-byte stride, and the first version would have used 4.** Address arithmetic had the scalar
stride baked in (`MulWide imm: 4`). With 4, `a[i]` of a `float4 *` reads the second quarter of element *i-1* - a
wrong answer rather than a fault. The stride is now a parameter of the address helper. Proven by copy: 0 of 256
floats wrong, where a 4-byte stride would scramble them.

**6. `atomicAdd(n, 1);` was refused by the *statement* path, not the intrinsic path.** A call with no assignment was
reported as "the intrinsic `atomicAdd` (used as a statement)" - my own new check caught a construct I had just
added. Calls with side effects now have a statement form, and only `atomicAdd` uses it.

**7. A vector value is not a scalar, and the assignment path evaluated it as one.** `float4 v = a[i];` then
`c[i] = v;` failed with "unknown variable `v`" because the right-hand side was evaluated before the target was
examined. The vector case is now handled **before** the scalar evaluation.

**8. `threadIdx.x` alone is refused, deliberately.** The only `.otx` opcode for thread indexing (`Tidx`) materialises
the *composite* `blockIdx.x*blockDim.x + threadIdx.x`. Emitting it for an isolated `blockIdx.x` would compute a
different value than the source asks for. Refusing is the only honest option until an isolated-index opcode exists.

## Evidence

33 of 33 constructs behave as the tables state, in one run of `tests/cu_subset_test.sh`. The three intrinsics are
proven a second time by execution: `tests/intrinsics_test.sh` compiles each kernel, loads it, launches it on the RTX
4060 and compares 256 results against a CPU reference — **0 of 256 wrong for `__dp4a`, `__shfl_down_sync` and
`__syncthreads()`**. The barrier case prints its own limit: it shows a barrier mid-kernel does not disturb the
arithmetic; it cannot observe the synchronisation, because nothing in that kernel reads a cross-thread ordering. The accepted side is checked
against PTX fragments (`add.f32`, `sub.f32`, `mul.f32`, `setp.lt`, `setp.ne`, `bra`, `ld.global.f32`, `st.global.f32`,
`0f3FC00000`, …), so a construct that compiled but lowered to nothing would fail.

Downstream: the same frontend compiles the kernels in `libocblas` and the reproduction scripts under `tests/`, and
`cargo test -p ocgen` (34 tests) plus `tests/pipeline_test.sh` stay green after the float-literal change.

## Refutations

* **"The subset is whatever compiles."** It was not: `/`, `%`, `&`, `^`, casts, `else` and `switch` all *looked*
  like ordinary syntax and all failed with unrelated parse errors. A subset that is not declared cannot be tested,
  and one that is not tested drifts.
* **"A parse error is a refusal."** It is not: `unsupported in this subset: division `/`` tells a caller what to do.
  `expected ';', found Punct('.')` does not.

## Open — the honest boundary of B1

The four items the roadmap listed for B1 are now implemented and gated (`__shared__`, `float4`, atomics,
templates). What remains outside the subset is stated here rather than left for a caller to discover:

* **Templates are macros, not instantiations.** `template <typename T>` substitutes `float` for `T`. A second
  instantiation needs `-DT=...`, and a template with two parameters or a non-type parameter is refused by name.
  This frontend resolves types while parsing, so there is nothing for a type parameter to bind to — the limitation
  is structural and is documented as such.
* **One atomic op.** `atom.global.add.u32` only; `atomicExch`, `atomicMax`, `atomicCAS` and the 64-bit forms are
  absent. Each would need its own `.otx` instruction.
* **`float4` arithmetic is not supported** — only load, store and whole-value moves. `v.x + v.y` is refused.
* Division and modulo are absent, so integer kernel code that uses them cannot be written in this subset at all.
  `/` would need a real lowering (`div.rn.f32` for float, `div` + `rem` for integer) before it can be accepted.
* The subset has no `else`, so every guard is written as two `if`s. This is a limitation of the *IR* (a single
  conditional body), not of the parser, and it is the next thing to add if kernel sources in the wild need it.
* Coverage of real-world `.cu` files is not measured here. The honest statement is: this subset compiles the kernels
  in this repository, and nothing is claimed about sources it has never seen.

## Round: enum types, `switch`, ternaries, casts, maths (measured, not guessed)

The scope of this round was decided by `tests/llamacpp_compile_probe.py`, not by reading the headers.
The probe compiles each real `ggml-cuda` file through `libonvrtc` and classifies the **first** error, so the
work order is whatever the files stop on. That order was, this round:

`type enum ggml_op` (33 files) → `construct switch` (33) → `expected ';'` at `return a != b;` (33) →
`expected ';'` at a ternary (33) → `expected ')'` at `(const int32_t *)` (33) → `expected ';'` at
`((cast))[i]` → `expected ';'` on the next construct.

| added | lowering | evidence |
|---|---|---|
| `enum` tags and typedef aliases resolve by value as 32-bit | none needed; the name only had to resolve | 33 files moved past the type error |
| `switch` / `case` / `default` | compare chain + per-group label, natural fall-through | runtime: `10 20 40 40`, 0 of 256 wrong |
| comparison as a value (`return a != b;`) | `cmp` → `selp.b32 d, 1, 0, p` | 256 booleans match C |
| `c ? a : b` | predicate + branch, result register written in both arms | `bra`, verified in the gate |
| `(float)x`, `(int)x`, `(const int32_t *)p`, `((cast))[i]` | `cvt.rn.f32.s32` / `cvt.rni.s32.f32` / no instruction (registers already agree) | PTX asserted per cast |
| `sqrtf`, `fabsf`, `expf`, `logf` | `sqrt.rn.f32`, `abs.f32`, `ex2(x*log2 e)`, `lg2(x)*ln2` | compiles to those exact opcodes |
| `NULL` | predefined macro `0` | the view-src helper now compiles |

### Two defects found by the `switch` runtime gate

1. **The parser grouped statements per statement instead of per case label.** A `break` after a case body
   became an arm of its own, which no test ever branched to, so the fall-through ran every later arm.
   Now one group per *run of labels*, statements appended to the current group.
2. **The case test was inverted.** `setp.ne` gives `p = (subject != case)`, so the body must be entered
   when `p` is **false**; the first version also emitted a branch-around, which made a *matching* case skip
   its own body. The observed output was `20 10 10 10` where `10 20 40 40` was expected — a wrong answer,
   not a crash. `BranchUnless` alone is the whole test.

### Still refused, by name

`template` without a parameter list (7 files). `goto` (0 uses in 305 files, so it costs nothing).
Everything the frontend does not understand is **dropped and recorded** in `Program.notes`, never silently.

## Round: real files compile (first ever), and the R16 corpus decision

`tests/llamacpp_compile_probe.py` on 40 real `ggml-cuda` files: **4 build end to end** (acc, arange, argmax, fill).
Before this round the number was 0. The first file to pass was `argmax.cu`, whose kernel walks 265 kB of expanded
source; the process below is what it took, and each item was the *measured* first error at the time.

| added | what it means | lowering / evidence |
|---|---|---|
| `switch` fall-through forms, `?:` after a comparison inside parens | control flow complete enough for real code | runtime `10 20 40 40`, 0/256 wrong |
| `&&` / `||` in condition, value and parenthesised positions | `or.pred` / `and.pred`, `selp` to 0/1 | gate: `(a == b && c)` parses |
| value comparisons, casts `(T)x` and `(const T *)p`, `((cast))[i]` | `selp`, `cvt.rn.f32.s32`, `cvt.rni.s32.f32`, no instruction for ptr↔int | PTX asserted per form |
| `floorf ceilf truncf rintf fminf fmaxf sqrtf fabsf expf logf` | `cvt.{rmi,rpi,rzi,rni}.f32.f32`, `min.f32`, `max.f32`, `sqrt.rn.f32`, `ex2(x·log2e)`, `lg2(x)·ln2` | compiles to those opcodes |
| unions and small structs as registers; `&local` + `memcpy(&a,&b,4)` punning | `mov.b32` between register classes | `fp32_from_bits` / `bf16` paths compile |
| struct-by-value params and returns ≤ 8 bytes | one register, member map for `h.bits` | refused by name above 8 bytes, with the size |
| local arrays (`int idxs[32]`) | a register per element, **constant index only** | non-constant index refused by name: no local memory in the ISA |
| `++`/`--` prefix and postfix, all compound assignments, `for`-step forms (`++i`, `off >>= 1`, `x *= 2`) | normalised to `v = v op e` | token trail found the additive tier eating the `+` of `x++` |
| hex literals to 64 bits, `<cfloat>`/`<stdint.h>` constants (`FLT_MAX`, `UINT32_C`) | lexer and predefined macros | `0xff000000000000ff` was a `bad hex literal` |
| `shfl.sync.bfly.b32` with the lane mask in a **register** | the reduction loops pass `offset` as a variable | `ggml_cuda_shfl_xor` maps to the instruction its wrapper inlines |
| unparseable non-kernel helpers | skipped **and recorded**, kernel errors stay fatal | `std::initializer_list<…>` params no longer stop a unit |

### Defect found by the token trail

`x++` failed as `unexpected token Punct('+')`. The new diagnostic prints the seven tokens preceding a failed atom,
which showed `Ident(ue4m3_exp) Punct('+') Punct('+')`: the additive tier had consumed the first `+` as a binary
operator. The guard is one token of lookahead — the same guard the multiplicative tier already had.

### R16 and the corpus: the settled rule

Vendor **headers and source** never enter this tree (they are refused before they are read, by identity: a path
under a vendor installation, or NVIDIA's own copyright line — never by file name, because llama.cpp ships its own
`ggml-cuda/vendors/cuda.h`). Vendor **images** (cubins) are permitted for one purpose only: read-only RE input in
`.cache/vendor-cubins/`, gitignored, never committed and never a build or test dependency — every gate that wants
one refuses with exit 3 and says so, and `tests/make_own_cubin.sh` can build a corpus from this tree alone.
`tests/no_nvidia_headers_test.sh` enforces all four parts.

## Round: 4 -> 8 of 40, and a cast bug that broke every parenthesised product

Measured with `tests/llamacpp_compile_probe.py` (40 real `ggml-cuda` files). Added this round:

| added | lowering / evidence |
|---|---|
| a `.cu` file with **no kernel** is a host-only unit, not an error | an empty module with a note (llama.cpp's `sum.cu` is host plumbing) |
| CUDA vector types `uint2/uint3/uint4/int2/3/4/float2/3/4/dim3/short2/uchar2/3/4` | defined **by us** from their documented layout — their `vector_types.h` is never read |
| by-value aggregate parameters of any size (`conv_params` 128 B, `arg` 184 B) | `.param .align 4 .b8 name[N]`, members read with `ld.param.u32 [name+off]` |
| explicit template-call syntax `f<T,...>(args)` | arguments are erased by our inlining, so the call is what matters; recognised only when `<...>` is balanced and followed by `(` |
| C++ reference parameters `int64_t & out` | a pointer at the ABI level; inlined helpers have no other representation |
| `__umulhi` | `mul.hi.u32` |
| arithmetic in a condition (`if (n % 2)`) | truthiness test; only real comparisons go through the compare arm |
| variadic helpers (`ggml_unused_vars_impl(int, ...)`) | extras are evaluated and dropped **and recorded** |

### The bug: `(ne0 * ne1)` parsed as a cast

`resolve_type` answers "pointer" for any unknown word with one star, so the cast detector accepted `(ne0 * ne1)`
as a cast to type `ne0 *` and swallowed the closing parenthesis. Every parenthesised product failed, with either a
stray `)` or a stray `;` far from the cause. The fix requires the **base** of a cast to be a type the frontend
actually knows before the stars are considered. This was my own regression from the cast work, found by testing a
two-line expression after three files failed the same way.

### The word `template` in a comment

`expand_templates` scanned the preprocessed text for the word `template` and demanded `<` immediately after it. ggml
writes "Row reduction kernel template - compute sum (norm=false) or mean (norm=true)" in a comment, and that comment
made `mean.cu` fail with "`template` without a parameter list" while every real template in the file was fine. The
scanner now copies `//`, `/* */` and string literals through untouched before looking for declarations. A text-level
pass has to know what is text and what is code; this one did not.

## Round: 8 -> 16 of 40, and the one-kernel limit removed

`tests/llamacpp_compile_probe.py` over 40 real files: **16 build end to end (40 %)**, up from 8. Every item below was
the measured first error of some file at the time it was fixed.

| added | why it mattered |
|---|---|
| **several `__global__` kernels per module** | a second kernel used to be a hard error. Each kernel is lowered into its own `Program` and `to_ptx` splices the `.entry` blocks into one module; `tests/two_kernels_test.sh` proves on hardware that **both** resolve and **both** run. |
| explicit instantiation declarations `template void f<T>(…)` | bookkeeping with no code in it; refusing stopped six files |
| `template <class T>` | same as `typename`; ggml uses both |
| `enum class` / `enum struct` | the class-key was read as the enum's tag, so constants never got collected |
| qualified names `A::f()`, `A<T>::f()`, `enum::VALUE` | the last name is the function; a qualified constant resolves by its last name |
| named constants as values | `o[0] = V;` said "unknown variable V" because only the *folding* pass could see the table |
| file-scope `static const int W = 32;` | recorded, so `int s[W]` and `i < W` both fold |
| `blockIdx.y/z`, `threadIdx.y/z`, `blockDim.y/z`, `gridDim.*` | plain reads of the hardware registers |
| `(void)(N);` | the unused-value idiom: three files died on a line that exists to silence a warning |
| a void helper used as a value | yields 0 and records it, instead of failing |

### Two substitution bugs, both caught by reading the expansion

1. **Templates matched inside comments.** ggml writes "Row reduction kernel **template** — …"; the text-level
   scanner demanded `<` after every occurrence. It now copies comments and string literals through untouched.
2. **A non-type template parameter rewritten inside a call target.** `dequantize_mxfp4(vx, ib, iqs, v)` became
   `0(vx, ib, iqs, v)` because the parameter name was bound to 0 file-wide. Substitution now refuses to rename a
   callee (a name followed by `(`), because a callee is a function, not a value.

### Limits still standing (measured, not guessed)

- C++ **partial specialisations** keyed on a template value (`block_reduce_policy<SUM,T>`), `if constexpr`, packs.
- local arrays whose length is a template **value** (`float state[head_size]`) — the array is a register file and
  the length must fold.
- nested aggregate members (`__fastdiv_c2.fastdiv_values.x`) — one level of member offsets is modelled, not two.

### Aggregates: nested members, and two halves that used to be one

- **nested member paths** `d0.fastdiv_values.y` are resolved by walking the member tables to one absolute offset;
  `tests/aggregate_param_test.sh` runs a kernel proving `v.x*100 + v.y == 102` on hardware.
- **an 8-byte aggregate in one register**: `.y` is the HIGH half. The old code returned the whole `%rd` as a 32-bit
  value, i.e. the LOW half - a wrong answer with no error. `mov.b64 {lo,hi}, src` splits it, `mov.b64 dst, {lo,hi}`
  joins it (`make_uint2`).
- **by-value aggregate parameters are materialised into one register per member** at function entry, because a
  parameter has no register of its own and an inlined call needs something bindable. The member tables follow the
  rename prefix, which is why the error used to name a variable that appears nowhere in the source
  (`__fastdiv_c2_fastdiv_values`).
- **struct locals keep every member, with offsets.** Filtering to offset 0 (correct for a union) silently deleted
  `uint2.y`.

### A 12-byte aggregate, and the bug that only running it could find

`uint3` (12 bytes) used to be outside the model: a helper could not return one and a local could not hold one.
Now every aggregate has **one register per member** — parameters are materialised at entry, locals at declaration,
and a returned aggregate is copied member by member through a temporary that carries the same member names.

**The bug this round would have shipped.** `DeclUnion` computed its size as the LARGEST member, which is correct
for a union and wrong for a struct: `uint3 v;` therefore looked 4 bytes wide, got a single register, and its three
writes overwrote each other. The kernel **compiled without complaint** and returned 0 instead of 507. The size is
now carried by the declaration (a struct's size is the sum, a union's the largest), and
`tests/aggregate_param_test.sh` runs a kernel that computes `t.x*100 + t.z` and checks it equals **507**.

Two more found the same way:
- the aggregate **write** path (`v.x = a;`) still targeted a single register, so writes into a per-member aggregate
  went nowhere;
- `return v;` for an aggregate went through `expr()`, which has no representation for a value with no register.

And a regression I caused and caught: seeding `float4` into the type table shadowed its own lowering (four
registers, 16-byte stride) and broke every float4 kernel. `float4` is now deliberately not seeded, with the reason
written next to the list.

## Round 3: state spaces, half precision, overloads — 194 of 209 real files (92.8 %)

Every construct below was added because a real `ggml-cuda` file stopped on it, and each was then exercised: a
compiled-and-run kernel on the GPU where the answer is checkable, or a gate in `tests/`.

### The local state space

A local array used to be a register file with a **constant index only**. It is now a frame in the LOCAL state space:

| fact | how it was established |
|---|---|
| a `.local` declaration must precede the body's instructions | emitted mid-body it assembled and read **zeros** |
| `cvta.local.u64` assembles, then faults (CUDA error 700) on driver 620.73.04 | hand-written PTX, three variants |
| `mov.u64 %rd, symbol` gives an address `ld.local`/`st.local` accept | the same three variants |

`tests/local_array_test.sh` runs `for (i<5) t[i] = i*i;` then sums and requires **30** on hardware.

A local array **passed to a helper** keeps its space: the parameter is marked as a local pointer for the duration of
the inlining, so the callee indexes it with `ld.local`. Verified: `f(a, 3.0f)` over a frame of ones returns **12**.

A **shared pointer** (`float * s = smem + blockDim.x;`) is 32-bit arithmetic into the shared window plus shared
loads — a different address space from both of the above, and tracked separately for that reason.

### Half precision

`half`, `__half` and `half2` are 16-bit types (`FType::U16`, stride 2). `__float2half` is `cvt.rn.f16.f32`,
`__half2float` is `cvt.f32.f16`, and a half store is `st.global.u16`. Measured on the GPU: 1.5 and 2.25 round-trip
through both conversions exactly.

### Overloads

`warp_reduce_sum` is declared three times — `(int)`, `(float)`, `(float2)`. Keeping one body per name inlined the
**wrong** one, which surfaced far away as "`__warp_reduce_sum_c1_a` has no member `x`". Every overload is now kept and
the call site picks by argument count and first-parameter type.

### Template parameters

- a **default value** is a value: `template<int width = 32>` binds 32, not "unknown". Binding 0 made `width/2` a
  zero-length loop — a reduction that summed nothing.
- a **default type** (`typename T_add = float`) is accepted.
- a function template with an unresolved value parameter and **no instantiation in the unit** emits **no code** and
  says so, which is what nvcc does. Inventing 0 would have compiled the file and run a kernel that does nothing.

### Whole-syntax classes closed this round

| construct | lowering |
|---|---|
| `static_cast<T>(x)`, `reinterpret_cast`, `const_cast` | a cast, like `(T)x` |
| C++ references `T & r = e;`, `(float4 &)(x)` | a pointer at the ABI level |
| `auto x = e;` | a declaration typed by its initialiser (llama.cpp's `CUDA_CHECK` is built on it) |
| `{a, b, c}` initialisers | member by member into a struct local, a struct in memory, or a local array |
| `__shared__ float a[8], b[8], c[8];` | one window per array |
| `constexpr int n = 16/4; float x[n];` | the length folds through the constant table |
| `sizeof(T)` | folded at the text level, so array lengths and constant expressions both fold |
| `18446744073709551615` | a u64 literal reinterpreted as the same 64 bits |
| `1.` | a float literal (the dot needs no trailing digit) |
| `*p = v;`, `*p /= n;`, `p[i] *= k;` | a store through a computed address; the value's type picks the width |
| `c += a == b;` | the compound right-hand side is parsed as a comparison |
| `if (0 && 0) { … }` | folded away (this is how the CUDA headers' dead conversion branches disappeared) |
| `std::is_same_v<A,B>` | folded at the text level, so `if constexpr` is an ordinary `if` |
| `__ldg(&x)`, `__ldg(p + i)` | the load itself; the cache hint is not the answer, the pointer's element type is |
| unary `*` (`*ptr`, `*(const int *)p`) | index 0 of the pointer |
| `__reduce_add_sync` | `redux.sync.add.s32` |
| `ggml_cuda_shfl_up`, `__shfl_up_sync` | `shfl.up.b32` |
| `__restrict__`, stray `#` from stringification | dropped in the lexer |
| host functions | skipped: nvcc's device pass never sees them |

### The boundaries that remain (measured, not guessed)

| file(s) | construct | why it is not lowered yet |
|---|---|---|
| `upscale.cu` | C++ **lambda** (`auto f = [](float x){…};`) | a lambda is a closure: it needs a callee value, and a call through one is an indirect call |
| `unary.cu`, `getrows.cu`, `lightning-indexer.cu` | **indirect calls** through a function pointer | the ISA has no call instruction at all; a callee known only at run time cannot be inlined |
| `cpy.cu` | **multi-dimensional `__shared__`** (`tile[2][N][N+1]`) | flattening needs an index chain the shared path does not build |
| `allreduce.cu` | a local array whose length comes from a **kernel parameter** | the size is not known at compile time, and nvcc rejects the same code |
| `conv2d.cu`, `convert.cu` | remaining `:` / `char2` member paths | one construct each, still being measured |

This is why B1 is not ticked: a tick means zero limits, and five constructs are still named above.

## Round 4: the measured end state — 198 of 209 real files (94.7 %)

| | files |
|---|---|
| compile end to end | **198** |
| still refused, with the construct named | 11 |

Every one of the eleven is a *named* construct, and three classes account for six of them:

| file(s) | construct | why it cannot be lowered by this frontend today |
|---|---|---|
| `unary.cu`, `getrows.cu`, `lightning-indexer.cu` | a call through a **function-pointer value** (`op(x)`, `dequantize_kq(...)` where the callee is a template parameter or a `constexpr` function pointer) | the ISA has no call instruction. A callee known only at run time cannot be inlined, and inlining is the only call mechanism we have. This is the architecture, not a missing feature. |
| `upscale.cu` | a C++ **lambda** (`auto f = [](float x){…};`) | a lambda is a closure value whose call is an indirect call, for the same reason. |
| `allreduce.cu` | `constexpr int n = device_fn() / sizeof(T); float x[n];` | the length needs a `constexpr` evaluation of a *device function call*. nvcc's front end evaluates it; ours does not, so the length is genuinely unknown here. |
| `cpy.cu` | **multi-dimensional `__shared__`** (`tile[2][N][N+1]`) | the shared path builds one flat index; a two- or three-level index chain needs a flattened stride table it does not keep. |
| `batch-copy.cu` | `const auto copy = copies[i];` where the element is a **struct** | the aggregate-from-element path is written but does not reach codegen for this shape yet. |
| `top-k-mask.cu` | `const int4 fill4 = *(const int4 *) fill;` (vector loaded from a *local array*) | the aggregate-from-memory path works for a pointer; the local-array base is not yet wired to it. |
| `cumsum.cu` | `float * s = smem + blockDim.x;` inside an inlined helper | the shared-pointer alias is recorded in the caller, and one helper nesting still loses it. |
| `conv2d.cu` | a `:` in a declaration position | not yet identified beyond the position; the byte is recorded by `tests/probe_one.py`. |
| `convert.cu` | a `*` in a declaration position | same. |

**What the 198 do cover**, each verified by a gate rather than by inspection: multiple kernels per module, aggregates of
any size by value and by return, runtime-indexed local arrays in the local state space, half precision, shared memory
with aliases, vector types and references into three address spaces, overload selection, constant folding through
`sizeof` and `constexpr` locals, and every reachable control-flow form.

B1 is **not ticked**: a tick means zero limits, and the table above is nine limits (eleven files) long.

## Round 5: the measured end state — 201 of 209 real files (96.2 %)

Measured with `python3 tests/llamacpp_compile_probe.py /run/media/irfan/models/build/llama.cpp/ggml/src/ggml-cuda --limit 305`.

| | files |
|---|---|
| compile end to end | **201** |
| still refused, with the construct named | 8 |

### What moved since Round 4, and the bug behind each

| file | construct | what was actually wrong |
|---|---|---|
| `cumsum.cu` | `extern __shared__ float smem[];` then `float * a = smem; float * b = smem + blockDim.x;` | **Two bugs, both caught by running.** (1) `extern` was consumed as a leading qualifier, so the declaration was parsed as a plain local and the array never entered the shared table ("unknown variable `smem`"); it is now handled before the qualifier loop. (2) The address of a shared array is a **32-bit window offset**, and the dereference path sent it through the 64-bit pointer arithmetic: `add.s64 %rd2, %r3, %rd1` is invalid PTX and the driver refused the whole module with **218**. `shared_off()` now does that arithmetic in 32 bits. `tests/dynamic_shared_test.sh` requires **7 = 3 + 4** through two aliased shared pointers on hardware. |
| `cumsum.cu` | the same file's `*s_carry` | a dereference through a variable that *holds* a shared address (`float * s = smem + …`) had no `Elem` arm: only `elem` (a declared pointer) and direct `shared_ty` names were handled. |
| `top-k-mask.cu` | `((int4 *) dst_row)[i] = fill4;` | an **aggregate value stored into memory**: evaluating `fill4` as a single value has nothing to give, because an aggregate has no single register. It is now stored member by member at their own offsets. |
| `upscale.cu` (partly) | `__device__ const float a = -0.75f;` | a file-scope **float** constant was never recorded: `0.75f` lexes as a number and a separate `f`, and every declaration path missed it. A dedicated pre-pass now collects them, and `a + 2` inside a device helper is a float add — aliasing it as `U32` produced `add.u32 %r1, %f0, %r0`, invalid PTX. Verified on hardware: the bicubic weight at `x = 0.5` is **0.59375**, exactly the CPU value. |
| `conv2d.cu` (params) | `int64_t & n` in a device signature | a C++ **reference parameter** is a pointer at the ABI level; the parameter loop now consumes `&` as one star. |
| `batch-copy.cu` (partly) | `const auto copy = copies[i];` | a bare-name index arrives as `Expr::Index`, not `Expr::Elem` — that one difference kept the aggregate path from ever running. It now runs, but the file still needs a **64-bit member** to survive the copy (see the limits below). |

Also in this round: `using ns::name;` is a no-op statement instead of a parse error.

### The eight that remain (B1 is still not ticked)

| file(s) | construct | why it cannot be lowered here today |
|---|---|---|
| `getrows.cu`, `lightning-indexer.cu` | a call through a **function-pointer value** (a template parameter, a `constexpr` function pointer) | the ISA has no call instruction; a callee known only at run time cannot be inlined, and inlining is our only call mechanism |
| `upscale.cu` | a **capturing** lambda (`auto load = [=](int x, int y) -> float { … };`) | a closure needs an object to hold the captures, which this subset has none of. Non-capturing lambdas *are* supported and become ordinary inlinable helpers |
| `allreduce.cu` | `constexpr int n = device_fn() / sizeof(T); float x[n];` | the length needs a `constexpr` evaluation of a device function call |
| `cpy.cu` | multi-dimensional `__shared__` (`tile[2][N][N+1]`) | the shared path builds one flat index; a two- or three-level chain needs a stride table it does not keep |
| `batch-copy.cu` | `const auto copy = copies[i];` where the struct has **64-bit members** (`const void * src`) | the member needs a 64-bit register and a 64-bit copy; until that is proven on hardware the shape stays a **refusal by name** rather than an aggregate whose upper half is silently lost |
| `conv2d.cu`, `convert.cu` | one construct each, at a recorded byte offset (`tests/probe_one.py`) | still being identified |

**Guard on the aggregate-from-element path:** it is taken only when every member fits one 32-bit register. A 64-bit
member would need a 64-bit register and a 64-bit move, and a copy that silently drops the upper half is exactly the
class of wrongness this project treats as worse than a refusal.

## Round 6: the measured end state — 203 of 209 real files (97.1 %)

| | files |
|---|---|
| compile end to end | **203** |
| still refused, with the construct named | 6 |

### Bugs this round, each found by running or by the probe's first error

| construct | what was actually wrong |
|---|---|
| `long * c = (long *) p; c[1] = 7;` | **The element type of a LOCAL pointer was never recorded** — only parameters had one. `c[i]` therefore strode by 4 bytes, and a `long` store became `st.global.u32 [d], %rd` (a 64-bit value in a 32-bit store), which is invalid PTX: the module failed to load with **218**. `table.elems` now carries the element type of every local pointer, and the store width follows the value when the element type is unknown. |
| `unsigned int imat = ...;` | **multi-word types**: only the first word was taken as the type, so the name was read as part of it and the declaration demanded a `;` where the name was. `unsigned int`, `long long`, `unsigned long long` are now assembled. |
| `const block_q4_0 * x = ...;` | the declaration branch resolved the type against a **default** `TypeTable` instead of the unit's, so a typedef'd struct never resolved and the `*` was an "expected identifier" error. |
| `int4 * __restrict__ dst_row = ...;` | the struct-local branch took `int4` as a struct and asked for a name where the `*` was. A declaration with a star after the type is now a POINTER declaration. |
| `struct alignas(4*4) cvt_vec4 { ... };` | the alignment attribute was read as the tag, so the struct was never collected and its members were unknown everywhere. `alignas(...)` / `__align__(...)` are skipped. |
| `struct { float v[4]; } c;` and `c.v[i]` | a struct with an **array member** cannot live in a register. It now gets a **LOCAL frame**, `c.v[i]` becomes `frame + member offset + i*element` with `ld.local`/`st.local`, and a partial index (`tile[0][1]` as a pointer) is a plain address. Verified on hardware: `c.v[2] = 1.5f` reads back 1.5, and a four-word sum with a runtime index gives **10** (`tests/local_struct_array_test.sh`). |
| `__shared__ float tile[2][N][N+1];` | **multi-dimensional shared memory**: only the first extent was read and the second `[` was a parse error. The extents are kept as strides and the index chain is flattened in the 32-bit shared window. Verified: `tile[0][1][2]` plus a partial-index pointer gives **2.5** (`tests/shared_multidim_test.sh`). |
| a macro call split across lines | the preprocessor expanded **one line at a time**, so `ggml_unused_vars_impl(a, b,\n c);` became `... b, )` — a construct refused for a reason that did not exist. Lines are joined while the parentheses are open, with `//` comments stripped first (joining a comment swallowed the next line). |
| `sizeof(struct T)` | the class-key is not part of the type's name. |
| `struct L { static __device__ void f(...) {...} };` called as `L::f(...)` | a static member function is a free function in disguise. Members carrying `static` and a body are **hoisted** to file scope as `L_f` and `L::f` is rewritten to `L_f`. Only `static` members: without that gate a member with a brace initialiser was taken for a method and its tokens were swallowed. |

### The six that remain (B1 is still not ticked)

| file(s) | construct | why it cannot be lowered here today |
|---|---|---|
| `conv2d.cu`, `conv2d-dw.cu` | `Layout::unpack_indices(...)` where `Layout` is a **template parameter** | the type parameter is bound to a placeholder in the text pass, so the qualifier is not a known struct and the method cannot be resolved to a hoisted helper. A *concrete* `Struct::method` call does work (Round 6 above) |
| `convert.cu` | `template <typename T> struct alignas(sizeof(T)*4) cvt_vec4 { T v[4]; }` — a **class template** | only *function* templates are instantiated; a class template's body is never specialised for `T` |
| `lightning-indexer.cu` | a parameter whose type is a **template-id** (`dequantize_kq_t<dst_t> dequantize_kq`) | the parameter type is a template-id whose arguments are already substituted; resolving it needs class-template instantiation again |
| `allreduce.cu` | `constexpr int n = device_fn() / sizeof(T); float x[n];` | the length needs a `constexpr` evaluation of a device function call |
| `upscale.cu` | a **capturing** lambda (`auto load = [=](int x, int y) -> float { ... };`) | a closure needs an object to hold the captures, which this subset has none of. Non-capturing lambdas are supported and become ordinary helpers |

Two of the six are the same missing feature: **class-template instantiation**. That is the next real step, not a parser tweak.

### Correction to Round 6 (kept, not overwritten - R9)

The first line of the table says a type parameter used as a qualifier is left alone. That is now true in **both**
substitution sites: the placeholder rewrite in `pp_replace_word` (used for a template's own body) had the same bug as
the whole-file pass, and it was the one that produced `float::unpack_indices` in `conv2d.cu`. With both fixed the
qualifier survives as `Layout::unpack_indices`, which is the *right* next problem: the qualifier is a template
parameter, so it cannot be matched to a struct until the launch site binds it. `conv2d.cu` and `conv2d-dw.cu` stay
refused for that reason, and the count is unchanged at 203 of 209.
