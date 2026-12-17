# The local state space, as this driver actually implements it

## Method

Emit PTX by hand (no toolchain, no library) and load it with `cuModuleLoadData`, run it, read the
result back. Three variants of the same kernel, differing only in how the frame's address is obtained. Every
number below is from a run on the local machine: RTX 4060 (sm_89), driver **620.73.04**, CUDA 13.1.

## Evidence

| PTX | result |
|---|---|
| `.local` at MODULE scope, `cvta.local.u64 %rd, sym` | `cuCtxSynchronize` → **700** (illegal address) |
| `.local` at MODULE scope, `mov.u64 %rd, sym` | module load **fails (218)**: a module-scope `.local` with no `.entry`-local use is rejected |
| `.local` in the ENTRY BODY, `cvta.local.u64 %rd, sym` | `cuCtxSynchronize` → **700** |
| `.local` in the ENTRY BODY, `mov.u64 %rd, sym` | **correct**: a store of 5 and a load back return 5 |

So on this driver `cvta.local.u64` is not a usable way to reach a `.local` symbol from a module we assemble
ourselves: it assembles (the module loads) and then faults at run time. `mov.u64 %rd, symbol` produces an address
that `st.local` / `ld.local` accept and that reads and writes the right bytes. Our emitter therefore uses
`mov.u64`.

**What this changes.** A local array was previously a register file with a *constant index only* — a stated
limitation ("`x[...]` needs a constant index: the ISA has no local memory"). With a real frame in the local state
space, `for (int i = 0; i < 5; ++i) t[i] = ...;` is ordinary code. `tests/local_array_test.sh` runs exactly that
and requires **30** (0+1+4+9+16) on hardware.

**Two things this cost, both recorded because both were silent:**

1. A `.local` declaration emitted *where the declaration statement sits* — after `ld.param`, which every kernel
   begins with — assembled and produced **zeros**, because a declaration must precede the instructions of the body.
   It is now emitted with the other declarations.
2. `st.global.f32 [ptr], %r5` with a `.b32` source (an `unsigned` value stored through a `float *`) assembled and
   wrote garbage. The frontend was storing without the implicit `int → float` conversion the language requires.
   Both were found by running the kernel, not by compiling it.

**Not claimed.** This says nothing about `sm_35`, where the local state space has its own base register; the sm_35
path has not been exercised with a frame.
