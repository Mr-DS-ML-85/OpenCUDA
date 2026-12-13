# Contributing to OpenCUDA

## The one rule that matters: clean room

OpenCUDA reimplements NVIDIA interfaces from **observed behaviour and published interfaces**, never
from decompiled code. This is not bureaucracy — it is the difference between a project that can be
published and one that cannot.

### Two roles, one wall

| role | may do | must never do |
|---|---|---|
| **dirty team** (RE) | run REA/revula/Ghidra/objdump on vendor binaries; probe behaviour on hardware; write `spec/*.md` | write implementation code |
| **clean team** (impl) | implement from `spec/*.md` only | open a disassembler, read decompiler output, copy vendor constants |

The handoff is one-way: **specifications cross the wall, code never does.**

### What a specification may contain

✅ May contain:
- observable behaviour: inputs → outputs, error codes, timing class
- interface facts: function signatures, struct sizes/ordering, calling conventions
- measured facts: byte counts, cenus counts, probe results
- experiments and their controls

❌ Must not contain:
- decompiled listings or pseudocode
- copied constants, tables, or magic values lifted from a binary
- algorithm text transcribed from disassembly

A good example is `spec/cublas-arch-gate.md`: it states that `cublasGemmEx` returns
`ARCH_MISMATCH` before any cuBLASLt setup call, verified by `LD_PRELOAD` interposition with a
positive control. That is a behavioural fact. It contains no NVIDIA code.

## Evidence standard for a bug report

Every claim of the form "cuBLAS does X" needs:

1. a minimal reproduction (one API family per program),
2. hardware + driver + version recorded,
3. a **control**, so a negative result is not just a broken measurement.

The `LD_PRELOAD` positive control in `spec/cublas-arch-gate.md` §8 exists for this reason. Without it
"the shim never fired" is indistinguishable from "the shim never loaded".

## Code rules

1. **Zero dependencies.** A pull request that adds a crate needs to first remove more than it adds.
2. **No third-party C/C++.** No clang, LLVM, CUTLASS, FFTW, nouveau linkage.
3. **Respect the budget** in `README.md` §8. Exceeding a component's line budget requires deleting
   something in the same PR.
4. **Tests or it did not happen.** Any new instruction in `ocgen`, any new op in `ocring`, any new
   container field needs a unit test.
5. **State verification honestly** in `STATUS.md`. 🔨 is not ✅. Performance claims need numbers.

## Adding a new `.otx` instruction

1. add the opcode to the parser in `ocgen/src/otx.rs`
2. add the PTX lowering
3. add a parser test **and** a lowering test asserting the emitted PTX contains the right op
4. if it needs a register class, update the allocator
5. run `ptxas` on the emitted PTX for at least `sm_80` before claiming it works

## Reporting a vendor behaviour

Open an issue with the template:

```
target      : <binary> <version> <sha256>
hardware    : <gpu> <cc> <driver>
observed    : <what happens>
expected    : <what should happen>
repro       : <minimal program>
control     : <how you proved the measurement works>
```

## License

Contributions are GPL-3.0-or-later. By submitting you confirm you wrote the code and did not derive
it from vendor binaries.
