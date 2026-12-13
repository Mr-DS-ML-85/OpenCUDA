# Spec oc-0016 — measured Kepler (sm_35) SASS encodings

`spec/oc-0015` found that the Kepler encoding is documented in public research
(KeplerAs, MIT) rather than locked inside `libnvidia-gpucomp`. Documentation is not
measurement, so this file records encodings **harvested from a cubin built by the
vendor `ptxas` on our own hardware** — ground truth for an encoder we write ourselves.

Tool: `tests/harvest_sass.py` (cuobjdump + regex, no third-party libraries).
Source cubin: `/tmp/b_cvta.cubin`, a 14-instruction probe kernel, sm_35, driver 470.

## 1. Instruction width is confirmed: 64-bit words

Every harvested word is 16 hex digits:

```
MOV       0x64c03c00089c0006
EXIT      0x18000000001c003c
```

That is the documented model holding on real hardware: one instruction is **one 64-bit
word**, with control/guard bits inside the same word rather than as separate slots.
A full `.text` bytes / instruction-count check is still pending (the section-size parse
failed and I did not substitute a guess for it).

## 2. Measured encodings — the seed set for our encoder

| mnemonic | encoding (64-bit) | what it does in our kernels |
|---|---|---|
| `MOV` | `0x64c03c00089c0006` | register move |
| `MOV32I` | `0x741fc000001fc01a` | 32-bit immediate load |
| `S2R` | `0x86400000109c0002` | read special register (`%tid`, `%ctaid`) |
| `ISCADD` | `0x60c00800041c0016` | index arithmetic (`a + b*imm`) |
| `IMAD.HI.X` | `0x93180c00289c000e` | high half of a 64-bit address multiply |
| `STS` | `0x7ae00000001c141a` | store to shared memory |
| `LDS` | `0x7a600000001c1412` | load from shared memory |
| `ST.E` | `0xe4800000001c0810` | store to global memory |
| `BAR.SYNC` | `0x8540dc00001c0002` | block barrier |
| `BRA` | `0x12007ffffc1c003c` | branch |
| `EXIT` | `0x18000000001c003c` | kernel exit |
| `NOP` | `0x85800000001c3c02` | no-op / scheduling slot |

These twelve are exactly the instruction classes our `.otx` ISA emits, which means a
minimal kernel from this project can be encoded end-to-end using only measured words.

## 3. Why this matters more than the documentation

The Perl table in KeplerAs is a third-party interpretation. These words came out of the
vendor assembler running on the same card our kernels run on. If the two ever disagree,
these win.

It also means the round-trip test is now cheap to state precisely:

> take the 14-instruction cubin, decode it to `.otx`, compile that with `ocgen`, encode
> the result with our own encoder, and require the `.text` section to be byte-identical.

Every instruction needed for that comparison is in the table above or is a
straightforward variant of one.

## 4. Status, honestly

- ✅ 64-bit word width: confirmed by vendor output on our hardware
- ✅ 12 core encodings: measured, reproducible via `tests/harvest_sass.py`
- 🔨 operand bit-layouts: not yet decoded — the samples show whole words, not fields
- 🧱 our own encoder: not written
- 🧱 the round-trip proof: not run

The next step is the smallest useful one: decode the operand fields of `MOV` and `MOV32I`
(the two simplest), re-encode them, and check they reproduce the exact words above. If
that holds, extend one instruction at a time. That is the same discipline that made the
tiled-GEMM detour expensive to skip.
