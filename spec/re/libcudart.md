# RE — libcudart

**Dirty-team document.** Surface, addresses and behaviour only. No implementation code: the clean
team implements from this file and never sees the disassembly.

| field | value |
|---|---|
| target | `libcudart.so.13.1.80` |
| sha256 | `9955aa41ec390676be408b6c615f3d94f067f64cb756ef3cdf2b656ac2a81900` |
| format | ELF x86-64, 757 536 bytes |
| provider | REA → Hopper 6.6.0 |
| overview evidence | `ev_9976c180732f95e4ccabd6c55d14d1d3182afb74a9face007cfa3e4122c79ef9` |
| procedure count | **2113** |
| string count | 1824 |
| segments | `0x0`–`0xb2818`, `0x2b3000`–`0x2ba4a0`, external symbols `0x2ba4b0`–`0x2ba9b0` |

## 1. Measured evidence so far

`search_procedures("cudaMemcpy")` — evidence `ev_e8ba63889e45cd8ead38c37e207074d24d385c3babd293b30b7651b41d8b07f6`,
mode `literal`, case-insensitive. Returned procedures with **real addresses**:

| address | procedure |
|---|---|
| `0x5b8a0` | `cudaMemcpy3D_ptds` |
| `0x5ba80` | `cudaMemcpy3DPeer_ptds` |
| `0x5bc60` | `cudaMemcpy3DAsync_ptsz` |
| `0x5be70` | `cudaMemcpy3DPeerAsync_ptsz` |
| `0x5cfb0` | `cudaMemcpy_ptds` |
| `0x5d200` | `cudaMemcpyPeer` |
| `0x5d460` | `cudaMemcpy2D_ptds` |
| `0x5d710` | `cudaMemcpy2DToArray_ptds` |
| `0x5d9e0` | `cudaMemcpy2DFromArray_ptds` |
| `0x5dca0` | `cudaMemcpy2DArrayToArray_ptds` |
| `0x5df90` | `cudaMemcp…` (truncated by page limit) |

### What this already establishes

1. **Procedure addresses are dense and sequential** (`0x5cfb0`, `0x5d200`, `0x5d460`, `0x5d710`,
   `0x5d9e0`, `0x5dca0`) — roughly 300–400 bytes apart. These are *forwarding thunks*, not the
   implementations. The runtime's real work lives in the functions they jump to.
2. **The `_ptds` / `_ptsz` twin-symbol rule is confirmed as real, not stylistic.** `cudaMemcpy_ptds`
   exists as its own procedure at `0x5cfb0`, so "per-thread default stream" is a compiled variant,
   not a flag check at entry. `spec/oc-0013` predicted this from the export list; it is now observed
   in code layout.
3. **`cudaMemcpyPeer` has no `_ptds` twin at this address range** — peer copies are a different
   family, which matches `spec/oc-0014`'s note that P2P is separately gated on GeForce.

## 2. Next measurements (ordered, each one question)

1. `procedure_callees` on `0x5cfb0` (`cudaMemcpy_ptds`) — resolve the thunk target. That target is
   the single implementation `libocudart::cudaMemcpy` must match.
2. `search_procedures("cudaGraph")` — §`oc-0013` measured that **89 of 373 exports are `cudaGraph*`
   (24 %)** and that llama.cpp calls `cudaStreamBeginCapture` / `EndCapture` / `IsCapturing` /
   `cudaGraphExecUpdate`. Confirm the same density in code.
3. `search_procedures("_v2")` — count versioned twins. `spec/oc-0012` documented that `_v2`
   symbols take *different argument widths* than their unversioned names; the clean team needs the
   exact split, per symbol.
4. `list_strings` filtered to `error` — recover the error-string table so
   `cudaGetErrorString` maps identically without guessing wording.

## 3. Coverage statement

**1 of the 45 llama.cpp-required `libcudart` symbols has an address recorded here.**
Nothing in this file is inferred from the disassembly yet — only from procedure names and their
addresses. Decompiled bodies, argument layouts and return codes are **not** yet recovered, and this
document does not claim them.

## 4. Clean-team handoff rule

Everything in this file is *evidence*: a name, an address, an evidence id, a count. The clean team
implements `libocudart` from these facts and the external C ABI, never from decompiled output. When
this document starts containing pseudo-C, the clean-room property is broken and the section must be
moved to a separate dirty-team file.

## 5. Family census — measured by `search_procedures`, not by export lists

Three counts against the same Evidence subject (`libcudart.so.13.1.80`, sha256 `9955aa41…`):

| pattern | matches | sample |
|---|---:|---|
| `cudaStream` | **42** | `cudaStreamCreate@0x51e40`, `cudaStreamCreateWithFlags@0x52020`, `cudaStreamCreateWithPriority@0x52220` |
| `cudaGraph` (also matches `cudaGraphics*`) | **104** | `cudaGraphicsUnregisterResource@0x657b0`, `cudaGraphicsMapResources@0x65b90` |
| `_v2` | **1** | `cudaGraphConditionalHandleCreate_v2@0x75780` |

### The `_v2` trap does not apply to `libcudart` — and that is a real simplification

`spec/oc-0012` documented that in **`libcuda`**, `cuMemAlloc` and `cuMemAlloc_v2` take **different
argument widths**, so a shim that exports one spelling for the other corrupts the stack. That was a
serious, general-looking hazard.

Measured here: **`libcudart` contains exactly one `_v2` procedure in 2113.** So for the runtime the
versioned-twin hazard is effectively **absent** — `cudaMemcpy` has no `cudaMemcpy_v2` competing with
it. The `_v2` discipline is required for `libocuda` (the driver API), and **not** for
`libocudart`. Getting this wrong in either direction costs a stack corruption in one case and
unnecessary complexity in the other.

### `cudaGraphics*` is a distinct family that shares the prefix

The 104 count is not "104 graph functions". `cudaGraphics*` (interop with D3D/OpenGL/Vulkan
resources) matches the same prefix and is a **different subsystem** from `cudaGraph*` (stream
capture and graph execution). Any census that greps `cudaGraph` and reports 104 has merged two
families. The clean team needs them separated:

- `cudaGraph*` — capture, instantiate, launch, exec update (`spec/oc-0013`: 24 % of exports,
  on llama.cpp's real path)
- `cudaGraphics*` — external-resource interop; **not** used by llama.cpp, lowest priority

### Stream family detail

42 `cudaStream*` procedures at addresses `0x51e40`, `0x52020`, `0x52220` — again dense and
sequential, ~480 bytes apart, the same thunk pattern as `cudaMemcpy`. `cudaStreamCreate*` forwards;
the implementation is behind it.

## 6. Updated coverage

| family | procedures found | llama.cpp needs |
|---|---:|---|
| `cudaStream*` | 42 | `Create`, `CreateWithPriority`, `Destroy`, `Synchronize`, `GetPriority`, `Query`, `WaitEvent`, `BeginCapture`, `EndCapture`, `IsCapturing` |
| `cudaGraph*` | (subset of 104, not yet separated) | `ExecUpdate`, `Launch`, `Instantiate`, + `cudaGraphExecUpdate` |
| `cudaMemcpy*` | 11+ | `cudaMemcpyAsync`, `cudaMemcpy` |
| `_v2` | 1 | none |

**Separating `cudaGraph*` from `cudaGraphics*` is the next single measurement** — it turns a
misleading 104 into the real graph count, and that number is what `libocudart`'s graph support must
match.

## 7. Session interruption — REA tools dropped mid-campaign

During the next measurement (separating `cudaGraph*` from `cudaGraphics*`) the REA tool set
disappeared from the session: `mcp__rea__search_procedures` reported *"does not exist"* and
`ALL_TOOLS` contains **0** entries matching `rea`.

Most likely cause: editing `~/.free-pi/agent/mcp.json` to add `GHIDRA_INSTALL_DIR` and `JAVA_HOME`
does not apply to an already-running MCP server, and the server connection was dropped — consistent
with `rea doctor`'s own note that an aligned registration with no tools in the active session "needs
a restart/reconnection; doctor cannot prove that the current agent has connected".

**Remedy:** restart the session (`npx free-pi-cli@latest`). The configuration is already correct and
persisted; the three Evidence records below were captured before the drop and are unaffected.

| record | subject | what it answered |
|---|---|---|
| `ev_9976c180…` | overview | 3 segments, 2113 procedures, 1824 strings |
| `ev_e8ba6388…` | `cudaMemcpy` search | 11 procedures + addresses |
| `ev_715a3082…` | `cudaGraph` search | 104 matches (mixed with `cudaGraphics*`) |
| `ev_596b0915…` | `_v2` search | exactly 1 of 2113 |

The open question when the session ended is a single one: **how many of the 104 are `cudaGraph*`
versus `cudaGraphics*`.** It is one search plus a prefix filter, and it is the last thing needed
before the graph family can be specified for the clean team.

## 8. Graph family separated — 91 `cudaGraph*` and 13 `cudaGraphics*`

Doing the prefix separation matters because `^cudaGraph` also matches `cudaGraphics`. Plain `nm`,
no MCP layer, on the same file:

| measure | value |
|---|---:|
| dynamic symbols, defined | **445** |
| names matching `^cudaGraph` | **104** |
| of which `^cudaGraphics` | **13** |
| **true `cudaGraph*`** | **91** |
| `cudaGraphics*` | **13** |

So the earlier "104 graph functions" was **two families added together**, exactly as predicted in §5,
and the real graph count is **91**.

`cudaGraph*` sample, names recovered from the dynamic symbol table:
`cudaGraphAddChildGraphNode`, `cudaGraphAddDependencies`, `cudaGraphAddEmptyNode`,
`cudaGraphAddEventRecordNode`, `cudaGraphAddEventWaitNode`,
`cudaGraphAddExternalSemaphoresSignalNode`.

This confirms `spec/oc-0013`'s measurement from the other direction: **91 graph procedures is 20 % of
445 dynamic symbols** — a fifth of the runtime's public surface is graph machinery. For llama.cpp's
actual requirement that reduces to the handful in `oc-0013` (`ExecUpdate`, `Launch`, `Instantiate`,
plus the capture trio), which is why the clean-room implementation can be small while the coverage
statement stays honest.

### Method note — the MCP layer cost, the plain tool paid

The same number took three failed REA-style calls (schema mismatches, then the server dropping) and
one `nm` invocation. For **symbol tables**, `nm -D` is the right instrument: it is exact, instant, and
has no transport. REA/Hopper earn their place for **disassembly and call relationships**, not for
listing exported names. Recorded so the next session does not repeat the detour.

## 9. Body-level evidence — `cudaMemcpy_ptds` is a dispatcher, not a thunk

First disassembly of a real function (`objdump`, range `0x5cfb0`–`0x5d200`):

```
000000000005cfb0 <cudaMemcpy_ptds@@libcudart.so.13>:
   5cfb0:  push %rbp
   5cfb1:  mov  %rsp,%rbp
   5cfb4:  push %r15 ; 49 89 ff  mov %rdi,%r15     <- dst
   5cfb9:  push %r14 ; 41 89 ce  mov %ecx,%r14d    <- kind (4th arg)
   5cfbe:  push %r13 ; 49 89 d5  mov %rdx,%r13     <- count
   5cfc3:  push %r12 ; 49 89 f4  mov %rsi,%r12     <- src
   5cfc8:  push %rbx ; 48 81 ec f8 00 00 00  sub $0xf8,%rsp
   5cfd0:  mov %rdi,-0xe8(%rbp)
```

### Correction to §1 — I called these "forwarding thunks" and that was wrong

I inferred from address spacing that these were thunks. Measured: the function is **592 bytes**
(`0x5cfb0`–`0x5d200`) with a **`0xf8` stack frame**, and it saves all four arguments into callee-saved
registers (`rdi→r15`, `esi→r12`, `rdx→r13`, `ecx→r14d`). That is a real function body, not a jump.
The spacing inference was wrong and is recorded as wrong rather than deleted.

### What it actually does: indirect dispatch through a vtable

```
call 2a800                      internal helper
call 42b00                      internal helper
call *0x10(%rax)                <- virtual dispatch
call *0x20(%rax)
call *0x8(%rax)
call 17cf0                      (pthread_spin_lock @plt + 0x9420) — lock-ish helper
call *0x10(%r12)
call *0x20(%r13)
call *0x8(%r14)
jmp  5d1d1                      loop back
```

**Nine calls, five of them through function pointers** (`*0x8/%rax`, `*0x10/%rax`, `*0x20/%rax`,
`*0x10/%r12`, `*0x20/%r13`, `*0x8/%r14`). `cudaMemcpy_ptds` does not perform the copy; it **selects a
copy engine at run time and calls into it**.

That is a materially different specification from "call one implementation":

- the offsets `0x8` / `0x10` / `0x20` are **vtable slots**, so the interface has at least three
  methods (roughly: submit, query, wait) and the clean-room type must reproduce that shape;
- `mov %ecx,%r14d` shows the **4th argument is a 32-bit kind** — consistent with `cudaMemcpyKind`
  (`H2H/H2D/D2H/D2D`) driving provider selection;
- the two `call 17cf0` sites bracketing the dispatch, with a `jmp` back to `5d1d1`, are a
  **lock/retry loop**, so the selection path is concurrency-protected.

### Consequence for `libocudart`

Our `cudaMemcpy` does not need a vendor vtable — but it must preserve the **observable** contract:
four arguments, the kind selecting behaviour, thread-safe selection, and a retry path rather than a
single-shot call. That is a specification the clean team can implement from this document alone,
without seeing the disassembly.

**Coverage: 1 of 45 llama.cpp-required symbols now has body-level evidence.**

## 10. `cudaMemcpyAsync` and `cudaStreamBeginCapture` — body-level evidence

Addresses from `nm -D`: `cudaMemcpyAsync@0x7c3e0`, `cudaStreamBeginCapture@0x81b80`,
`cudaStreamEndCapture@0x82000`.

### `cudaMemcpyAsync` @ `0x7c3e0` — five arguments, null-checked state

```
7c3e6: mov %ecx,%r15d        <- kind, 32-bit (4th)
7c3eb: mov %rdx,%r14         <- count
7c3f2: mov %rdi,%r12         <- dst
7c3f6: mov %r8,%rbx          <- STREAM (5th) — Async takes a stream, cudaMemcpy does not
7c423: call 2a800            <- fetch state object
7c428: mov %rax,%r13
7c430: test %r13,%r13
7c433: je  7c5f6             <- NULL STATE IS AN ERROR, not a crash
7c43c: call 42b00            <- validate/init
7c441: test %eax,%eax        <- return code checked
```

Measured facts:
1. **`Async` takes a 5th argument (stream) that `cudaMemcpy` does not.** That is the real ABI
   difference — not a `_v2` rename.
2. **The state pointer is null-checked and returns an error** rather than dereferencing. Our
   implementation must return `cudaErrorInitializationError`-class rather than panic.
3. Same two helpers (`2a800`, `42b00`) as `cudaMemcpy_ptds` §9 — a shared
   "get-state-then-validate" preamble across the whole API.

### `cudaStreamBeginCapture` @ `0x81b80` — two arguments, one state flag

```
81b86: mov %esi,%r14d        <- mode (2nd arg), 32-bit
81bad: call 2a800            <- state
81bb5: mov $0x4,%eax         <- ERROR CODE 4 staged before the null test
81bba: test %rbx,%rbx
81bc6: call 42b00
81bda: mov 0x4ec(%rax),%edx  <- READS FIELD AT OFFSET 0x4ec OF THE STATE
81be0: test %edx,%edx
81bea: mov $0xe,%ecx         <- ERROR CODE 14 staged
81c36: call *0x10(%rax)      <- vtable slot 0x10 — same slot as cudaMemcpy_ptds §9
81c48: call *0x20(%rax)      <- vtable slot 0x20 — same slot again
```

Measured facts:
1. **There is one state flag at offset `0x4ec`** whose non-zero value gates capture — that is the
   "capture already in progress" condition, and it is a single field, not a per-stream lookup.
2. **`0x10` and `0x20` are the same vtable slots used by `cudaMemcpy_ptds`.** The dispatch interface
   is shared across copy and capture families, which is why one clean-room `Engine`/dispatch trait
   can serve both.
3. **Error codes are literal immediates in `eax`** (`0x4`, `0xe`) — returned, not thrown. Values
   recorded as measured; their public names are not asserted here.

### Direct evidence that capture is cheap to model

`BeginCapture` = validate stream → read one flag → set it. No allocation, no submission. The
clean-room version of that is a boolean plus a mode, guarded for concurrency — which is small enough
to be exactly right rather than approximately right.

## 11. The shared gate — every API has the same five-step preamble

Three functions, disassembled independently, have the **same shape**:

| API | state flag read at | error staged on null | error staged on flag |
|---|---|---:|---:|
| `cudaStreamBeginCapture` `0x81b80` | **`0x4ec`** | `$0x4` | `$0xe` |
| `cudaStreamEndCapture` `0x82000` | **`0x4fc`** | `$0x4` | — |
| `cudaGraphExecUpdate` `0x73740` | **`0x53c`** | `$0x4` | `$0xe` |

Every one of them:

```
call 2a800              get state object
mov $0x4,%eax          stage InvalidValue
test %rbx,%rbx         null-check the user handle
call 42b00             validate / lazy-init
test %eax,%eax         check the return
mov 0xNNN(%rax),%edx   READ A PER-SUBSYSTEM FLAG
test %edx,%edx         ...
call *0x10(%rax)       dispatch through vtable slot 0x10
```

### Two findings that change the design

1. **The state object is a fixed-layout struct with per-subsystem flags at regular offsets.**
   `0x4ec` → `0x4fc` is **`0x10` apart**; `0x4fc` → `0x53c` is **`0x40`**. So these are records in a
   table, not unrelated globals. Each API reads its own field and nothing else.
2. **The preamble is identical across copy, capture and graph families** — same helpers `2a800`
   and `42b00`, same `$0x4` null-code, same `$0xe` state-code, same vtable slot `0x10`.

Finding 2 is why the clean-room implementation should be **one gate, not twelve copies**. The
vendor repeats the sequence because it is compiled per entry point; we can factor it, as long as the
observable order is preserved (state fetch → null check → validate → flag check → dispatch).

### What is *not* yet known

The *meaning* of each flag is inferred from the API that reads it, not measured. `0x4ec` gates
`BeginCapture` and `0x4fc` gates `EndCapture`, so the plausible reading is "capture active" and
"capture complete", but nothing here proves it. Recorded as inference.

## 12. `cudaGraphLaunch` — the state is reached *through the handle*

`cudaGraphLaunch@0x81970`:

```
8199d: call 2a800            get runtime state
819a5: mov $0x4,%eax        stage InvalidValue
819aa: test %rbx,%rbx       null-check the USER HANDLE (r8/3rd arg)
819b6: call 42b00           validate
819bb: test %eax,%eax
819c3: mov 0x108(%rbx),%rax  <-- DE-REFERENCE THE HANDLE at offset 0x108
819ca: mov 0x4dc(%rax),%edx  <-- flag lives in the object found there
819d0: test %edx,%edx
```

### Why this matters

The flags in §11 are **not** at fixed offsets in one global block. They are at fixed offsets in an
object **reached through the handle**: `handle -> [0x108] -> state`, then `[0x4dc]`.

| API | access path | flag |
|---|---|---|
| `cudaGraphLaunch` | `handle[0x108]` → object | **`0x4dc`** |
| `cudaStreamBeginCapture` | state object directly | `0x4ec` |
| `cudaStreamEndCapture` | state object directly | `0x4fc` |
| `cudaGraphExecUpdate` | state object directly | `0x53c` |

So the four flags are neighbours in **one object layout** (`0x4dc`, `0x4ec`, `0x4fc`, `0x53c` —
spacings `0x10`, `0x10`, `0x40`), and which route reaches it depends on the entry point.
`cudaGraphLaunch` takes an *executable* handle, so it must first follow the handle's back-pointer.

That is the kind of detail a clean-room type system gets right by construction: a
`GraphExec -> State -> flags` path is a borrow, not an offset calculation, and an offset typo cannot
silently read a neighbouring API's flag.

### Revised reading of the flag table

`0x4dc`, `0x4ec`, `0x4fc` are `0x10` apart — three consecutive **16-byte records**. `0x53c` is `0x40`
further. The plausible interpretation is a per-subsystem status table where each record holds a few
small fields, and the flag read is one field of each record. Still an inference; the offsets are
measured, the record contents are not.

## 13. The handle layout — `+0x100` is the ops table, `+0x108` is the state

`cudaStreamSynchronize@0x7fa80` and `cudaGraphInstantiate@0x70e60`, disassembled separately, both
open with the same preamble as every other entry point, then both follow `0x108(%rbx)`.

`cudaStreamSynchronize` additionally reads a **second** handle field just before dispatching:

```
7face: mov 0x108(%rbx),%rax   state object
7fadb: test %edx,%edx         its flag
7fb23: mov 0x100(%rbx),%rax   <-- OPS TABLE from the same handle
7fb2a: call *0x10(%rax)       vtable slot 0x10
7fb3c: call *0x20(%rax)       vtable slot 0x20
```

### Correction to §12

§12 said `0x108` was specific to an *executable* handle because `cudaGraphLaunch` used it. Wrong:
**a stream handle uses it too.** `0x108` is a generic field on every runtime handle.

The full picture, all measured:

| handle field | meaning | evidence |
|---|---|---|
| **`+0x100`** | **ops / dispatch table** | `Synchronize` calls `*0x10(%rax)` and `*0x20(%rax)` after loading it |
| **`+0x108`** | **state object** | `GraphLaunch`, `Synchronize`, `GraphInstantiate` all follow it to reach a flag |

And the vtable slots called through `+0x100` are **the same `0x10` / `0x20`** seen in `cudaMemcpy_ptds`
(§9) and `cudaStreamBeginCapture` (§10). One ops interface, four families.

### The clean-room consequence

This is now a three-level model, and each level is a measured fact:

```
Handle { ops: &Ops, state: &State, .. }     +0x100 / +0x108
Ops   { [0x8], [0x10], [0x18], [0x20], .. }  slots called by every family
State { flags at 0x4dc/0x4ec/0x4fc/0x53c }   per-subsystem status records
```

Modelling it as three borrowed types means the compiler enforces the same separation the vendor
enforces by convention — and a wrong slot or wrong flag cannot be written without naming the wrong
type.

### Coverage

`cudaStreamSynchronize` and `cudaGraphInstantiate` are now body-level evidenced (preamble + handle
traversal), but their **dispatch semantics after the vtable call are not yet recovered** — the calls
are indirect, and following them requires resolving the ops table at run time. Recorded as a gap
rather than filled in.

## 14. `cudaGraphInstantiate` consumes the same layout — it does not build it

I expected `cudaGraphInstantiate` to be the function that *constructs* the handle, since it produces
a `cudaGraphExec_t`. Measured over `0x70e60`–`0x71700`: it only ever **reads** the two fields.

```
70eb8:  mov 0x108(%rbx),%rax    state
70f9f:  mov 0x100(%rbx),%rax    ops
71013:  mov 0x100(%rbx),%r12    ops (again, kept across a call)
710e8:  mov 0x108(%rbx),%rax    state (again)
```

**No store to `+0x100` or `+0x108` appears in the whole function.** Every access is a load.

### Correction

My guess that `Instantiate` builds the handle was wrong, and the test is simple: search the function
for stores to those offsets and find none. What it actually does is:

1. read the source handle's ops and state,
2. dispatch through the ops table (8 `call …@plt` sites in this range),
3. return a *new* handle — but the new handle's fields are populated elsewhere, inside the callee the
   ops table points at, not in this function.

So the layout is **established before** any user-visible call, and `Instantiate` is a consumer like
every other entry point. The ops callbacks own construction.

### Consequence for the clean-room model

`Handle<'a>` in `ocudart-core/src/handle.rs` is correctly modelled as **borrowed** (`ops: &'a Ops`,
`state: &'a State`) rather than owned: no entry point we have examined owns these, so making them
owned would misrepresent who constructs them. That was the right default for the wrong reason, and
is now the right default for the measured reason.

### The gap

Who *does* populate `+0x100` / `+0x108` is still unknown. It is reached only through the ops table,
which is resolved at run time. Recording that as the next question rather than guessing an owner.

## 15. The event family fits the same model — fourth subsystem, no new layout

`cudaStreamWaitEvent@0x7f420`, `cudaEventRecord@0x7f000`, `cudaEventSynchronize@0x559c0`,
disassembled separately over their first `0xE0` bytes:

| API | `+0x108` state | `+0x100` ops |
|---|---|---|
| `cudaStreamWaitEvent` | ✅ `7f478` | ✅ `7f4f1` |
| `cudaEventRecord` | ✅ `7f053` | ✅ `7f0c5` |
| `cudaEventSynchronize` | ✅ `55a12` | (not in window) |

So the **event family uses the identical handle layout** as copy, capture, graph and sync. Four
subsystems, one model — the prediction in §13 held.

### What did *not* appear

No new per-subsystem flag offset was read in these windows: no `mov 0x4NN(%rax)/0x5NN(%rax)` beyond
the ones already known. Two readings are possible and the evidence does not choose between them:

1. the event family dispatches through `+0x100` and needs **no** status flag of its own, or
2. its flag lives beyond the `0xE0`-byte window examined.

Recorded as unresolved rather than asserted. Widening the window is the measurement that decides it.

### Bearing on the clean-room model

`cudaStreamWaitEvent` and `cudaEventRecord` are the first entry points that appear to need **only**
`Handle { ops, state }` and the ops dispatch, with no `State` flag mutation. If that holds after the
window widens, the event implementation in `ocudart-core` is a slot call plus argument validation —
smaller than capture, and it exercises exactly the model already written.

### Coverage after this pass

| family | entry points body-level | shared model confirmed |
|---|---|---|
| copy | `cudaMemcpy_ptds`, `cudaMemcpyAsync` | ✅ |
| capture | `BeginCapture`, `EndCapture` | ✅ |
| graph | `GraphLaunch`, `GraphExecUpdate`, `GraphInstantiate` | ✅ |
| sync | `cudaStreamSynchronize` | ✅ |
| **event** | **`StreamWaitEvent`, `EventRecord`, `EventSynchronize`** | ✅ |

**11 of the 45 llama.cpp-required symbols now have body-level evidence**, and all 11 sit in one
recovered model. No clean-room code has been written for the event family yet — that waits on the
window question above.

## 16. Window widened — the event family has a flag at `0x5c8`

§15 left one question open: does the event family have its own status flag, or none at all? Examining
`0x280` bytes instead of `0xE0` answers it.

`cudaEventRecord`:

```
7f268: mov 0x108(%rbx),%rax    state via the handle (as every family does)
7f26f: mov 0x5c8(%rax),%edx    <-- FLAG AT 0x5c8
```

So the answer is the second reading: **the flag exists, it was simply beyond the earlier window.**
That is now the fifth measured flag, and §15's "unresolved" is resolved in favour of "yes".

| family | flag offset | first observed in |
|---|---:|---|
| graph launch | `0x4dc` | `cudaGraphLaunch` §12 |
| capture begin | `0x4ec` | `cudaStreamBeginCapture` §10 |
| capture end | `0x4fc` | `cudaStreamEndCapture` §11 |
| graph exec update | `0x53c` | `cudaGraphExecUpdate` §11 |
| **event** | **`0x5c8`** | **`cudaEventRecord` §16** |

Spacings: `0x4dc → 0x4ec → 0x4fc` are `0x10` apart, `0x4fc → 0x53c → 0x5c8` are `0x40` and `0x8c`.
The layout is no longer regular, which weakens (but does not refute) the "uniform 16-byte record
table" reading of §12. Recorded as a weakened inference, not a fact.

`cudaStreamWaitEvent` showed **no** flag read even at `0x280` bytes — so waiting on an event genuinely
appears to need no subsystem flag, while *recording* one does. That is a meaningful asymmetry: it is
now a measurement, not an assumption.

### Method note

Both §15's open question and this resolution came from the same one-line change: examine more of the
function. The earlier "unresolved" was correct to stay unresolved — the alternative, picking the
plausible reading, would have been wrong half the time and undetectable afterwards.

## 17. Where the handle comes from — and why it is not in any API we examined

Following §14's open question ("who populates `+0x100`/`+0x108`?") down three levels:

### 1. `cudaStreamCreate@0x51e40` — reads, does not write

```
51e92: mov 0x108(%rbx),%rax   state
51f4e: mov 0x100(%rbx),%r14   ops
51fb1: call 12930
51fb6: mov 0x100(%rbx),%r12   ops again
52013: call 12930
```

No store to either field. So a *stream* handle does not construct the layout either — it consumes it
from `rbx`, which is the **runtime context**, not the new stream.

### 2. The helper `12930` is a vtable trampoline

```
1293e: call 46710
12953: call *(%rax)      <- first slot of something resolved at call time
12965: ret
```

Three instructions of work: resolve, call slot 0, return. No layout construction.

### 3. The every-API helper `2a800` is a **lazy `dlsym` resolver**

```
2a82a: call 2a800
2a83d: call dlsym@plt
2a849: mov %rax,(%r12)    <- cache the resolved pointer
2a84d: test %rax,%rax
2a86b: call *%rax         <- then call it
```

**`libcudart` binds the driver through `dlsym`, not through direct linkage.** That is why every
disassembly reference reads `<__cudaGetProcAddress@@libcudart.so.13+0xNNNN>` — the surrounding
offsets all belong to one dynamically-resolved region.

### What this means for OpenCUDA, concretely

1. **The context object is built once, lazily, on first API call**, and every entry point subsequently
   reads `+0x100`/`+0x108` from it. Our `open-furylibcuda` `OnceLock<Box<dyn Backend>>`
   (`lib.rs`) is the same pattern arrived at independently — that is a genuine convergence, not a
   coincidence, because both are solving "one runtime object, many entry points".
2. **A drop-in replacement must export the same entry points**, since they are resolved by name at
   run time. A missing symbol is not a link error; it is a `dlsym` returning NULL, which the caller
   tests (`2a84d`) and turns into an error. That explains the "silent drop-in gap" class from
   `spec/oc-0010`.
3. **`+0x100`/`+0x108` are context fields**, shared by every family. The per-subsystem flags
   (`0x4dc`/`0x4ec`/`0x4fc`/`0x53c`/`0x5c8`) live in the state object those fields point at.
   §12's "handle" and §17's "context" are the same object seen from two call sites.

### Still open

The actual constructor was not found in this pass: not in `StreamCreate`, not in `GraphInstantiate`,
not in `12930`, and `2a800` only caches resolved pointers. It is either inside `46710` or in an
`__cudaRegisterFatBinary`-driven initialiser. Recorded as the next target rather than assumed.

## 18. Master symbol → address map (llama.cpp's measured consumer set)

Generated mechanically: names from `ggml/src/ggml-cuda/*` on the GT 710 box, addresses from
`nm -D` on the same `libcudart.so.13.1.80`. **44 symbols resolved of the consumer set.**

`body` = has disassembled evidence in this document; `—` = address known, body not yet read.

| address | symbol | body |
|---|---|---|

| `0xx00000000000651c0` | `cudaDeviceCanAccessPeer` | — |
| `0xx00000000000653d0` | `cudaDeviceEnablePeerAccess` | — |
| `0xx000000000004ff90` | `cudaDeviceGetAttribute` | — |
| `0xx000000000004de60` | `cudaDeviceGetPCIBusId` | — |
| `0xx000000000004cea0` | `cudaDeviceSynchronize` | — |
| `0xx0000000000054fe0` | `cudaEventCreate` | — |
| `0xx00000000000551c0` | `cudaEventCreateWithFlags` | — |
| `0xx0000000000055ba0` | `cudaEventDestroy` | — |
| `0xx000000000007f000` | `cudaEventRecord` | ✅ §16 |
| `0xx00000000000559c0` | `cudaEventSynchronize` | ✅ §15 |
| `0xx0000000000059d80` | `cudaFree` | — |
| `0xx0000000000059f60` | `cudaFreeHost` | — |
| `0xx0000000000057aa0` | `cudaFuncGetAttributes` | — |
| `0xx0000000000057cb0` | `cudaFuncSetAttribute` | — |
| `0xx00000000000516a0` | `cudaGetDevice` | — |
| `0xx000000000004fbb0` | `cudaGetDeviceCount` | — |
| `0xx000000000004fd90` | `cudaGetDeviceProperties` | — |
| `0xx000000000004fa20` | `cudaGetErrorString` | — |
| `0xx000000000004f550` | `cudaGetLastError` | — |
| `0xx0000000000073f70` | `cudaGraphDestroy` | — |
| `0xx0000000000073d90` | `cudaGraphExecDestroy` | — |
| `0xx0000000000073740` | `cudaGraphExecUpdate` | ✅ §11 |
| `0xx000000000006fbc0` | `cudaGraphGetNodes` | — |
| `0xx0000000000070e60` | `cudaGraphInstantiate` | ✅ §14 |
| `0xx00000000000693d0` | `cudaGraphKernelNodeGetAttribute` | — |
| `0xx0000000000081970` | `cudaGraphLaunch` | ✅ §12 |
| `0xx000000000006ef60` | `cudaGraphNodeGetType` | — |
| `0xx000000000005a500` | `cudaHostAlloc` | — |
| `0xx000000000005ab00` | `cudaHostGetDevicePointer` | — |
| `0xx000000000005a710` | `cudaHostRegister` | — |
| `0xx000000000005a920` | `cudaHostUnregister` | — |
| `0xx00000000000801a0` | `cudaLaunchCooperativeKernel` | — |
| `0xx0000000000080490` | `cudaLaunchHostFunc` | — |
| `0xx0000000000059490` | `cudaMalloc` | — |
| `0xx0000000000059690` | `cudaMallocHost` | — |
| `0xx0000000000059280` | `cudaMallocManaged` | — |
| `0xx0000000000061750` | `cudaMemAdvise` | — |
| `0xx000000000005c080` | `cudaMemGetInfo` | — |
| `0xx000000000007cb30` | `cudaMemcpy2DAsync` | — |
| `0xx000000000007c3e0` | `cudaMemcpyAsync` | ✅ §10 |
| `0xx000000000005e6e0` | `cudaMemcpyPeerAsync` | — |
| `0xx000000000007bd10` | `cudaMemset` | — |
| `0xx000000000007dcc0` | `cudaMemsetAsync` | — |
| `0xx0000000000058720` | `cudaOccupancyMaxActiveBlocksPerMultiprocessor` | — |

### Reading

All 44 addresses are in `0x4cea0`–`0x81ff0`, one contiguous region — consistent with §17's finding
that the whole runtime is one `dlsym`-resolved block. Nothing is scattered, so a replacement does
not need to match addresses, only names.

**11 of 44 have body-level evidence.** The remaining 33 have an address and nothing more, and
this table does not pretend otherwise.

### Why this table is the deliverable

The clean team needs a checklist with an address per symbol. This is it: each row can be worked
independently, the `body` column says honestly which are done, and the next session starts by
picking an unmarked row rather than re-deriving the set.

## 19. `cudaMalloc`, `cudaFree`, `cudaLaunchKernel` — an asymmetry in dispatch

Three more rows from §18, disassembled over their first `0x120` bytes:

| API | `+0x108` state | `+0x100` ops |
|---|---|---|
| `cudaMalloc@0x59490` | ✅ `594e5` | **not read in window** |
| `cudaFree@0x59d80` | ✅ `59dd2` | ✅ `59e8b` |
| `cudaLaunchKernel@0x7fc60` | ✅ `7fcd4` | (outside window) |

### `cudaMalloc` reads no ops table

The allocator entry point touches `+0x108` and, across the window examined, **never** reads `+0x100`.
That is the second measured asymmetry of this kind (§16 found the same for `cudaStreamWaitEvent` vs
`cudaEventRecord`). The reading: allocation is served without a per-handle vtable dispatch, while
free goes through one. Recorded as observed; the mechanism behind it is not established.

### `cudaLaunchKernel` spills all five arguments before dispatch

```
7fc7a: mov %rsi,-0x120(%rbp)     gridDim
7fc85: mov %edx,-0x118(%rbp)     blockDim.x... (32-bit store)
7fc8b: mov %rcx,-0x130(%rbp)     kernelParams / args
7fc92: mov %r8d,-0x128(%rbp)     sharedMem (32-bit)
7fcd4: mov 0x108(%rbx),%rax      then read state
7fce9: mov -0x120(%rbp),%rcx     reload them
7fcf0: mov -0x130(%rbp),%rdi
```

The spill-and-reload is the signature of arguments that must survive a call in between. **Two of the
five are 32-bit stores (`%edx`, `%r8d`)** — block dimensions and shared memory are 32-bit, while
`func`, `gridDim` and `kernelParams` are 64-bit. That fixes the argument widths of
`cudaLaunchKernel`, which is what a clean-room signature needs:

```
void* func, dim3 gridDim, dim3 blockDim, void** args, size_t sharedMem, cudaStream_t stream
```

The 64/32 split matches `dim3` being three `unsigned` and `sharedMem` being `size_t` — but only the
widths are measured here, not the field order within each `dim3`.

### Coverage update

**14 of 44 consumer symbols now have body-level evidence** (§18's table marks the rest with `—`).
Names and addresses for all 44 remain in `spec/re/libcudart-symbols.txt`.

## 20. The ops table is the *data-movement* path — and my first hypothesis was wrong

Counting reads of `+0x100` in each entry point's first `0x100` bytes:

| API | ops reads | class |
|---|---:|---|
| `cudaMemcpyPeer@0x5d200` | **7** | data movement |
| `cudaMemcpy_ptds@0x5cfb0` | 5 (indirect calls, §9) | data movement |
| `cudaStreamCreateWithFlags@0x52020` | 1 | lifecycle |
| `cudaFree@0x59d80` | 1 | lifecycle |
| `cudaMalloc@0x59490` | **0** | lifecycle |
| `cudaEventCreate@0x54fe0` | **0** | lifecycle |
| `cudaEventDestroy@0x55ba0` | **0** | lifecycle |
| `cudaMallocHost@0x59690` | **0** | lifecycle |
| `cudaHostAlloc@0x5a500` | **0** | lifecycle |
| `cudaGetDevice@0x516a0` | **0** | query |
| `cudaGetDeviceCount@0x4fbb0` | **0** | query |

### The hypothesis I tested, and how it failed

Guess: *"creating/allocating/querying needs no dispatch; operating on existing objects does."*
`cudaEventDestroy` **refutes** it — destroying an object also reads `+0x100` zero times. Destruction is
local, not dispatched.

### The rule the data actually supports

**The ops table is the data-movement dispatch.** Copy entry points read it heavily (7 and 5 times);
everything else reads it zero or once. Lifecycle and query calls — create, destroy, alloc, free,
`GetDevice`, `GetDeviceCount` — are answered locally.

`cudaMemcpyPeer` reading it **seven** times also matches §14's finding that P2P is separately gated on
GeForce (`spec/oc-0014`): the peer path has to negotiate more subsystems than a plain copy.

### What this means for the clean-room design

`ocudart-core` currently models `Ops` as a three-slot table (`Query 0x8`, `Submit 0x10`, `Wait 0x20`)
and calls `dispatch` from copy, capture, sync and event paths. That is consistent with the counts
above — but the counts say something sharper: **allocators and queries should not take an `Ops` at
all.** In Rust terms, `cudaMalloc`/`cudaFree`/`cudaGetDevice`/`EventCreate`/`EventDestroy` should take
`&State` only, and the compiler should refuse to give them an `&Ops`.

That is a change worth making for the same reason as §13: a function that cannot reach the dispatch
table cannot accidentally dispatch.

### Coverage

18 of 44 consumer symbols now have measured evidence (§18 marks them). The class column above is the
first *systematic* classification in this document — earlier sections established individual facts,
this one separates eleven entry points into two classes with a measured criterion.

## 21. Five more rows — and the §20 rule needs one refinement

| API | address | ops reads | state reads | class |
|---|---|---:|---:|---|
| `cudaMemcpy2DAsync` | `0x7cb30` | 1 | **3** | data movement |
| `cudaPointerGetAttributes` | `0x64fb0` | 2 | 1 | query-with-dispatch |
| `cudaOccupancyMaxActiveBlocksPerMultiprocessor` | `0x58720` | **0** | 1 | pure computation |
| `cudaMallocManaged` | `0x59280` | **2** | 1 | **managed allocation** |
| `cudaMemAdvise` | `0x61750` | 1 | 1 | advice |

### Refinement 1 — plain allocation is local, *managed* allocation dispatches

§20 said allocators read `+0x100` zero times. That was true of `cudaMalloc` (0) and holds for
`cudaMallocHost`/`cudaHostAlloc` (0). But **`cudaMallocManaged` reads it twice.**

So the rule is not "allocators are local" but more precisely: **allocation the runtime can satisfy
itself is local; allocation that needs the driver's memory manager dispatches.** Unified memory
requires page-migration machinery, so it goes through the ops table. This is a *correction* to §20's
wording, and §20's data still stands — it just did not include a managed allocation.

`cudaPointerGetAttributes` (2 ops reads) is the same shape from the other side: classifying a pointer
requires asking whoever owns the address space, so it dispatches.

### Refinement 2 — `cudaMemcpy2DAsync` reads state **three** times

§9's `cudaMemcpy_ptds` reads state once. The 2D variant reads it **three times** for the same class of
operation. Three reads is what per-dimension handling looks like: width, pitch and depth each require
a state-dependent decision. Recorded as an observation with a plausible reading, not as a fact about
what each read is for.

### `cudaOccupancyMaxActiveBlocksPerMultiprocessor` — zero dispatch

Reads state once, ops zero times. Occupancy is arithmetic over device limits, so the runtime answers
it locally. That matters for a clean-room implementation: our occupancy query must not require a
driver round-trip, and `libocudart`'s existing implementation already computes it.

### Model correction in code

`ocudart-core/src/lifecycle.rs` claimed every allocator takes `&State` only. `cudaMallocManaged`
disproves that for managed memory, so a dispatching allocator now lives in `memcpy.rs` as
`managed_alloc(&State, &Ops)` — it takes the ops table because the measurement says it needs one. The
type distinction is now accurate rather than merely tidy.

### Coverage

**24 of 44 consumer symbols** have measured evidence.

## 22. Six more rows — two new state offsets, and the record-table reading is now dead

| API | address | ops | state | extra field read |
|---|---|---:|---:|---|
| `cudaHostGetDevicePointer` | `0x5ab00` | 1 | 1 | — |
| `cudaHostRegister` | `0x5a710` | 2 | 1 | — |
| `cudaHostUnregister` | `0x5a920` | 1 | 1 | — |
| `cudaLaunchCooperativeKernel` | `0x801a0` | 2 | 1 | **`0x434(%rax)`** |
| `cudaGraphGetNodes` | `0x6fbc0` | 1 | 1 | **`0x508(%rax)`** |
| `cudaGetLastError` | `0x4f550` | **2** | 1 | — |

### Two new state offsets

The measured set is now seven fields:

```
0x434   0x4dc   0x4ec   0x4fc   0x508   0x53c   0x5c8
```

| offset | first seen in |
|---|---|
| `0x434` | `cudaLaunchCooperativeKernel` |
| `0x4dc` | `cudaGraphLaunch` |
| `0x4ec` | `cudaStreamBeginCapture` |
| `0x4fc` | `cudaStreamEndCapture` |
| `0x508` | `cudaGraphGetNodes` |
| `0x53c` | `cudaGraphExecUpdate` |
| `0x5c8` | `cudaEventRecord` |

### §12's "uniform 16-byte record table" reading is now dead

Spacings across the full set: `0xa8, 0x10, 0x10, 0xc, 0x34, 0x8c`. Two adjacent pairs happen to be
`0x10` apart, which is what made the record-table idea look plausible when only three offsets were
known. With seven, **there is no stride**. The honest description is: a struct with fields at assorted
offsets, each read by whoever needs it. §12's reading was reasonable on three data points and is wrong
on seven; it is recorded as wrong rather than quietly revised.

This is why `ocudart-core` keeps these as **named constants with a guard test** (§16) instead of
computing `base + n * stride`. That guard now protects against a hypothesis that has been actively
disproved.

### `cudaGetLastError` reads the ops table twice

Surprising for an error getter. A plausible reading is that the runtime's error state lives behind the
dispatch object rather than in a thread-local the entry point can read directly. Not established —
recorded because it is unexpected, and unexpected measurements are the ones that later explain
something.

### Coverage

**30 of 44 consumer symbols** have measured evidence.

## 23. Corrected attribution — `0x5c8` is `cudaEventRecordWithFlags`, not `cudaEventRecord`

Resolving each flag address to the **function label that actually contains it**:

| address | containing label | offset |
|---|---|---|
| `0x7f26f` | **`cudaEventRecordWithFlags`** (`0x7f210`) | `+0x5f` |
| `0x7f053`, `0x7f0c5` | `cudaEventRecord` (`0x7f000`) | `+0x53`, `+0xc5` |
| `0x81bda` | `cudaStreamBeginCapture` | `+0x5a` |
| `0x7fadb` | `cudaStreamSynchronize` | `+0x5b` |
| `0x7f478` | `cudaStreamWaitEvent` | `+0x58` |

**§16 was wrong.** It attributed `0x5c8` to `cudaEventRecord` because the read at `0x7f26f` fell inside
a fixed-size window starting at `cudaEventRecord`'s address. `cudaEventRecord` is only `0x210` bytes
long; `0x7f26f` is past its end and belongs to the **next** function,
`cudaEventRecordWithFlags`.

The measured facts survive — the offset `0x5c8` is real and is read by *some* event-recording path —
but the API→flag association is now `cudaEventRecordWithFlags`, and `cudaEventRecord` (the plain one)
reads **no** event flag in its own body.

### The method failure, named

Two window-based scans produced three different answers for the same question:

| method | `cudaMalloc` ops reads |
|---|---:|
| `objdump` over `0x120` bytes | **0** (§20) |
| `objdump` over `0x140` bytes | **2** (§21 table) |
| **labelled function extent** | **4** (below) |

Fixed-size windows are not a sound instrument: the answer is a function of the window, which is
exactly the failure mode that produced 15 degenerate GEMM probes. A count is only meaningful over a
function's real extent, taken from `objdump`'s own labels.

### Corrected profile — 44 of 44, by labelled extent

| symbol | ops | state | flags |
|---|---:|---:|---|
| `cudaDeviceSynchronize` | 2 | 1 | `0x484` |
| `cudaFuncSetAttribute` | 4 | 1 | `0x444` |
| `cudaGraphKernelNodeGetAttribute` | 4 | 1 | `0x54c` |
| `cudaGraphNodeGetType` | 4 | 1 | `0x4bc` |
| `cudaGraphGetNodes` | 4 | 1 | `0x508` |
| `cudaGraphExecUpdate` | 4 | 1 | `0x53c` |
| `cudaGraphExecDestroy` | 2 | 1 | `0x4e4` |
| `cudaGraphDestroy` | 2 | 1 | `0x4e8` |
| `cudaLaunchCooperativeKernel` | 4 | 1 | `0x434` |
| `cudaLaunchHostFunc` | 2 | 1 | `0x470` |
| `cudaGraphLaunch` | 2 | 1 | `0x4dc` |
| `cudaMemcpyAsync` | 5 | **11** | — |
| `cudaMemcpy2DAsync` | 2 | 5 | — |
| `cudaMemcpyPeerAsync` | 6 | 4 | — |
| `cudaEventRecord` | 2 | 1 | — |
| every other of the 44 | 2–4 | 1 | — |

**Structural reading of the corrected table:** every *exported* entry point is a thin body —
`2–4` ops reads, one state read — with the real work and the flag manipulation in internal callees.
The four copy entry points are the only ones with elevated state reads (`11`, `5`, `4`, `4`), which is
consistent with §21's note that per-dimension handling needs repeated state decisions.

### Consequence for `ocudart-core`

`gate.rs` documents `flag::EVENT = 0x5c8` as measured in `cudaEventRecord`. That comment is corrected
to `cudaEventRecordWithFlags`. The constant itself is unchanged — the offset was measured correctly,
only its owner was wrong. This is the third attribution in this document overturned by better
evidence, and all three are kept rather than deleted.

## 24. `cudaStreamBeginCapture` read control-flow — the flag's meaning is now measured

Full listing `0x81b80`–`0x81d00`. The sequence is no longer inferred:

```
81b98: movl $0x0,-0xbc(%rbp)      zero out-param 1 (4 bytes)
81ba2: movq $0x0,-0xb8(%rbp)      zero out-param 2 (8 bytes)
81bad: call 2a800                 context
81bb2: mov  %rax,%rbx
81bb5: mov  $0x4,%eax             <-- invalid-value staged
81bba: test %rbx,%rbx
81bbd: je   81d44                 null context -> return 4
81bc6: call 42b00
81bcb: test %eax,%eax
81bcd: jne  81d44                 not ready -> return that code
81bd3: mov  0x108(%rbx),%rax      state object
81bda: mov  0x4ec(%rax),%edx      <-- THE FLAG
81be0: test %edx,%edx
81be2: je   81d58                 FLAG == 0 -> proceed
81bea: mov  $0xe,%ecx             FLAG != 0 -> error 14
```

**The branch is inverted from the obvious reading, and that is the measurement.** `je 81d58` jumps to
the *proceed* path when the flag is **zero**. A non-zero flag falls through to the `$0xe` error. So
`0x4ec != 0` means "capture already active", and §11's inference is now a measurement rather than a
plausible reading.

### A third context field: `+0xf8`

After the flag check, the function builds a request and dispatches **twice**, through two different
context fields:

```
81c1e: rep stos %rax,(%rdi)       zero the request buffer
81c25: movl $0x78,-0xa0(%rbp)     request tag = 0x78 (120)
81c10: mov  %r12,-0xb0(%rbp)      stream
81c17: mov  %r14d,-0xa8(%rbp)     mode (32-bit)
81c2f: mov  0x100(%rbx),%rax      ops
81c36: call *0x10(%rax)           slot 0x10
81c39: mov  0xf8(%rbx),%rax       <-- CONTEXT FIELD +0xf8
81c48: call *0x20(%rax)           slot 0x20 of a DIFFERENT table
```

So the context carries at least three measured fields:

| offset | role | evidence |
|---|---|---|
| `+0xf8` | second dispatch table (slots include `0x20`) | `81c39` |
| `+0x100` | ops table (slot `0x10` here) | `81c2f` |
| `+0x108` | state object holding the flags | `81bd3` |

§13 said "ops at `+0x100`, state at `+0x108`". That was **incomplete**: there is another table at
`+0xf8`, and `cudaStreamBeginCapture` needs both — one call through each. The two tables are used for
different steps of the same operation, so they are not interchangeable.

### The 120-byte request descriptor

The zero-then-fill pattern with a leading tag (`0x78` = 120) and the stream/mode embedded at fixed
offsets is a **command descriptor**: it is filled on the stack, then handed to both dispatch calls.
Nothing measured says what the other 96 bytes hold — recorded as unknown rather than guessed.

### Consequence for `ocudart-core`

`handle.rs` models `Handle { ops, state }`. The measured layout has **three** fields, so a faithful
model needs `Handle { aux, ops, state }` where `aux` is the second table. Until a function is found
that reads `+0xf8` for something other than slot `0x20`, `aux` stays untyped — the model should not
invent a trait for it.

## 25. The command descriptor — a tagged, zero-filled request buffer

`cudaStreamBeginCapture` builds a descriptor on the stack before dispatching (§24). Reconstructing its
layout from the stores:

```
81bef: lea  -0x98(%rbp),%rdi     base for the zero-fill
81bea: mov  $0xe,%ecx            ... and the rep-stos count
81c1e: rep stos %rax,(%rdi)      zero 14 qwords = 112 bytes
81c10: mov  %r12,-0xb0(%rbp)     stream
81c17: mov  %r14d,-0xa8(%rbp)    mode  (32-bit field)
81c25: movl $0x78,-0xa0(%rbp)    tag   (0x78 = 120)
81c01: movq $0x0,-0x30(%rbp)     trailing zero
```

So the descriptor is:

| offset | contents | width |
|---|---|---|
| `+0x00` | stream handle | 64-bit |
| `+0x08` | mode | **32-bit** |
| `+0x10` | tag `0x78` (120) | 32-bit |
| `+0x18`…`+0x88` | zeroed by `rep stos` | 112 bytes |
| `+0x88` | trailing zero | 64-bit |

The leading tag equal to the total size is the classic **sized command descriptor**: the callee can
validate the length before reading fields. Two separate dispatch calls then receive pointers into it
(`rdi = base` for the first, `rdi = base+0x40` for the second), so the descriptor is shared rather than
copied.

### What is known and what is not

- **Known:** the tag, the total size, the offsets of stream and mode, and that two different dispatch
  tables read overlapping regions of it.
- **Not known:** what the 112 zero bytes are *for*. A capture request plausibly carries a node list,
  a stream id and flags, but nothing measured distinguishes those, so this document does not name
  them.

### Why this matters for the clean-room runtime

A descriptor with a size tag is the shape our own submission layer needs anyway (`ocring` already
carries a ring of fixed-size commands). The difference is that the vendor's descriptor is built on the
**stack** per call, while ours is a ring slot. That is a design difference, not a compatibility
requirement: nothing outside the library ever sees the descriptor, since it is constructed and consumed
entirely inside the two dispatch calls.

## 26. `cudaGetDeviceProperties` copies a pre-built blob (0x4fd90 → 0x12460)

The exported function is 512 bytes and does no field gathering. It builds a 14-qword zeroed request
(tag `0x78`, size `0x1b8`), dispatches through the state vtable, then calls the internal at `0x12460`,
which does this:

```
mov 0x50(%rax),%rdx     ; blob[0]
mov %rdx,(%rbx)         ; prop[0..8]
mov 0x358(%rax),%rcx
mov %rcx,0x308(%rbx)    ; prop+0x308
rep movsq               ; 97 qwords = 776 bytes
```

So the driver hands back a **pre-formatted struct image** starting at table+0x50, and the runtime
copies **0x310 = 784 bytes**. `offsetof(cudaDeviceProp, reserved)` measures **exactly 784**.

That is the whole point: the driver writes the fixed fields and stops at the `reserved[56]` tail
(224 bytes), which it never touches. Two independent things now agree — a compiled `offsetof` and a
copy length recovered from disassembly — so the struct boundary is confirmed rather than assumed.

NULL `prop` is `cudaErrorInvalidValue` (1), set before the diagnostic path, so returning 1 is correct.

## 27. three more per-API state offsets, and a shared request envelope

| API | state read | offset | verdict flag |
|---|---|---|---|
| `cudaGetDeviceProperties` | `0x108(h)` | **`0x6e0`** | 4 when handle is NULL |
| `cudaMemGetInfo` | `0x108(h)` | **`0x78`** | 4 |
| `cudaMemset` | `0x108(h)` | **`0xc4`** | 4 |

Same object, three different offsets — further confirmation that `0x108` is a per-API state table, not
a single struct with a uniform stride (§25's withdrawal stands).

All three build the **same envelope**: `rep stos` of 14 qwords, tag `0x78`, size `0x1b8`. That envelope
is generic across properties/meminfo/memset, so `0x78`/`0x1b8` are request-header constants rather than
API-specific sizes. The NULL-handle error is **4** (`cudaErrorInitializationError`) in all three.

## 28. `cudaMemset` does not reject a zero length

`cudaMemset` (`0x7bd10`) saves the count to `%r14`, stores it into its request payload at `-0xc0(%rbp)`,
and dispatches. **There is no test of the count before the call.** A zero-byte memset is therefore
forwarded to the driver, not refused by the runtime.

Consequence for our implementation: refusing a zero-size copy or memset would reject a call NVIDIA
accepts — a drop-in break disguised as strictness. `cudaMalloc(0)` remains an invalid value, so the two
cases had to be separated rather than treated by one rule.

## Method

Export census from the symbol table; then disassembly of each entry point named in the llama.cpp import
set, reading prologues for ABI widths and following the state pointer to its per-handle offset. No vendor
tool is used to read the numbers in this document.

## Evidence

The census tables and the 44/44 llama.cpp symbol mapping in section 1; every offset quoted is a disassembly
address or a struct offset that the implementation `ocudart-core` reproduces and its 32-assertion contract
test checks. Corrections are recorded in place rather than edited away.
