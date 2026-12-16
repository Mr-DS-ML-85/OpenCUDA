# `spec/re/sm80-sass-encoding.md` — the sm_80 instruction format, measured so far

**Artifact:** `.text.<kernel>` of an sm_80 cubin (`e_flags 0x500550`, 117 sections, 1 169 256 bytes) from
`libcublasLt.so.11.5.2.43`.

**Why:** `otxas` can write a container and load it, but only Kepler code. Ampere/Ada code needs its own encoder,
and an encoder needs the format.

## Method

Everything here is counted over **56 568 instructions from 27 unrelated kernels**
(`tests/sass80_survey.sh`, `tests/sass80_fields.py`, `tests/sass80_anchors.py`). No disassembler was available
to us (our tooling covers x86/ARM/MIPS/RISC-V/PPC, no CUDA SASS) and the vendor's own is not used, so the format
is derived from structure and refutation.

## Established

| property | value | evidence |
|---|---|---|
| instruction size | **16 bytes (128 bits)** | all 27 `.text` sizes divisible by 16 |
| control word | **bits 96–127** | 6 120 instructions carry only **258** distinct top words; **486** of the 4 166 distinct low-96-bit patterns appear with more than one top word → independent of the operation |
| opcode field | **bits 8–15** | **98** distinct values over 56 568 instructions; `(word1, word2)` takes **2 298** shapes inside opcode `0x72`, so operands vary freely beneath it |
| destination register | bits 0–7 | within one opcode only **7–28** distinct values, max `0xc3` |
| sources / immediates | bits 16–47 | up to 244 distinct values, all ≤ `0xff` |
| reserved/predicate | bits 48–55 | top value `0x00` at **92.6 %** |
| **`EXIT`** | `0x00007918 00000000 00000000 000fc000` | **one distinct final instruction across all 27 sections** |

`EXIT` is therefore `opcode 0x79` with `word0` low 16 bits `0x7918`. It is the same milestone
`spec/oc-0023` reached for Kepler: one instruction whose encoding is known exactly, verified across every
kernel in a shipped library rather than inferred from a single sample.

## Frequency census

| opcode | count | | opcode | count |
|---|---:|---|---|---:|
| `0x72` | 17 400 | | `0x79` | 5 677 |
| `0x78` | 11 204 | | `0x7c` | 3 581 |
| `0x7a` | 9 385 | | `0x73` | 2 338 |

## Anchors: instructions whose semantics are forced by ubiquity

| instruction | kernels containing it |
|---|---|
| `00007918 00000000 00000000 000fc000` | **27 of 27** (`EXIT`) |
| `0000794d 00000000 03800000 000fea00` | **27 of 27** |
| `00007947 fffffff0 0383ffff 000fc000` | **27 of 27** |
| `000a7805 …`, `001c7805 …`, `001e7805 …` | 22–25 of 27 |

An instruction present in every unrelated kernel can only be doing what every kernel must do — return, sync, or
read a parameter. Those are the next anchors to name.

## Refutations performed

* **"the opcode is 12 bits, so bits 0–3 belong to it"** — refuted: bits 0–3 take **9 to 14 of their 16**
  values *inside* a single opcode byte, for each of `0x72`, `0x78`, `0x7a`, `0x79`. They are operand bits.
* **"bits 8–15 might be a length or a flag"** — refuted: `(word1, word2)` takes 2 298 distinct shapes under one
  value of that byte, so it does not constrain the operands.

## Not known, and not guessed

The opcode → mnemonic mapping beyond `EXIT`, the register-class encoding (GPR vs uniform vs predicate),
immediate and constant-bank forms, and the control-word subfields. Naming any of them needs a pattern paired
with an effect observed on hardware — the method that produced `EXIT` and the Kepler table.

See `docs/ROADMAP.md` step A1/A1a for the current state of that campaign.

## Method

Counted over 56 568 instructions from 27 unrelated kernels in one shipped cubin, with hypotheses refuted
where the data could refute them (`tests/sass80_*.py`).

## Evidence

The control word is independent of the operation (486 of 4 166 low-96 patterns share it), the opcode field is
not 12 bits (bits 0-3 take 9-14 of 16 values inside one opcode), and `EXIT` is one distinct final instruction
across all 27 sections.
