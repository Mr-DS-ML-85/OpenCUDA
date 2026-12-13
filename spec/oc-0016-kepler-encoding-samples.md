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

## 5. Operand field positions — measured, not taken from the table

`tests/sass_fields.py` decodes the same cubin and cross-checks each documented field
against the operand text `cuobjdump` prints for that instruction. Result:

```
addr  instruction                        bits2-9  bits10-17  bits23-30  bits28-35
0008  MOV R1, c[0x0][0x44]                   1        0         17         0
0010  S2R R0, SR_TID.X                       0        0         33         1
0018  MOV32I R6, 0x3f800000                  6      240          0         0
0020  MOV32I R3, 0x4                         3      240          4         0
0028  ISCADD R5, R0, c[0x0][0x20], 0x2       5        0          8         0
0030  ISCADD R2.CC, R0, c[0x0][0x140], 0x2   2        0         80         2
0038  STS [R5], R6                           6        5          0         0
0048  IMAD.HI.X R3, R0, R3, c[0x0][0x144]    3        0         81         2
0050  BAR.SYNC 0x0                           0        0          0         0
0058  LDS R4, [R5]                           4        5          0         0
0060  ST.E [R2], R4                          4        2          0         0
0068  EXIT                                  15        0          0         0
0070  BRA 0x70                              15        0        248       255
0078  NOP                                   15→0      15         0         0
```

Two hypotheses confirmed against vendor output:

| field | bits | evidence |
|---|---|---|
| destination register | **2–9** | 8 of 8 instructions with an `R<n>` destination match, 0 mismatches |
| second source / address register | **10–17** | `STS [R5], R6`→5, `LDS R4, [R5]`→5, `ST.E [R2], R4`→2: 3 of 3 |

Incidental observations, recorded as observations rather than conclusions:

- `MOV32I` puts **240 (0xF0)** in bits 10–17, marking the immediate form where a register
  would otherwise sit.
- `EXIT`, `BRA` and `NOP` show **15 (0xF)** in bits 2–9 — not a register number, so for
  those formats the low field belongs to the opcode, not to an operand. Any encoder must
  know which format it is emitting before it can assume a register lives there.
- `ISCADD R2.CC` and `IMAD.HI.X` both carry **2** at bit 28, alongside their `carry`
  semantics — a flag field, not an operand.
- `BRA` carries **255 (0xFF)** at bit 28, the same zig-zag seen for `RZ` at bit-level
  elsewhere.

## 6. Next, unchanged and smallest

Re-encode `MOV` and `MOV32I` using only the two confirmed fields plus the measured base
word, and require exact reproduction of:

```
MOV    R1, c[0x0][0x44]     -> 0x64c03c00089c0006
MOV32I R6, 0x3f800000       -> (whichever word cuobjdump printed for addr 0018)
```

Everything else in those words is fixed bits from the base opcode, so if the destination
field reproduces, the encoder works for those formats. One instruction at a time after
that.

## 7. MOV32I encodes — verified by reproduction, not by inspection

The immediate field position was derived, not guessed. XOR of the two `MOV32I` words in
the cubin differs in bit ranges `2, 4, 25, 46-52`. Reading those against the operands:

- destination differs `R6` vs `R3` → bits 2 and 4 (6=0b110, 3=0b011)
- immediate `0x4` has bit 2 set → word bit **25**
- immediate `0x3f800000` has bits 23-29 set → word bits **46-52**

Bit 25 = 2 + 23 and bit 46 = 23 + 23, so the immediate is a **32-bit field at bit 23**.

Re-encoding with `word = base | (dst << 2) | (imm << 23)`:

```
0018  MOV32I R6, 0x3f800000   measured 0x741fc000001fc01a   re-encoded 0x741fc000001fc01a   OK
0020  MOV32I R3, 0x4          measured 0x74000000021fc00e   re-encoded 0x74000000021fc00e   OK

distinct bases across both instances: 0x74000000001fc002  -> CONSISTENT
```

**`MOV32I dst, imm  ==  0x74000000001fc002 | (dst << 2) | (imm << 23)`** reproduces both
vendor words bit-for-bit.

The consistency line is the part that matters. A single successful re-encode proves
nothing — with a mask you can always reconstruct the word you masked. Two instances
producing the *same* base constant is what shows the field split is the machine's, not
an artifact of the sample.

Reproduce with `tests/sass_encode.py`.

## 8. Status after this

| item | state |
|---|---|
| 64-bit word width | ✅ measured |
| 12 opcode encodings | ✅ measured |
| dst at bits 2-9 | ✅ measured, 8/8 cross-checked against operand text |
| second operand at bits 10-17 | ✅ measured, 3/3 |
| **MOV32I full encoder** | ✅ **reproduces vendor words exactly** |
| MOV with a constant-bank source | 🔨 one sample only, no base-consistency check possible |
| remaining formats (`LDG`, `FFMA`, `IMAD`, control codes) | 🧱 not decoded |
| full 14-instruction round trip | 🧱 not run |

One instruction format is now genuinely encoded. Eleven are not, and a single format is
not an assembler.

## 9. Clean-room implementation: `ocgen/src/sass.rs`

The measured facts above are now an implementation, under the discipline this project
requires: the **dirty** side produced `spec/oc-0016` (harvesting and field verification);
the **clean** side wrote `ocgen/src/sass.rs` from the spec alone. No vendor binary is
linked, disassembled or consulted at build or run time — the vendor words appear only as
test vectors.

```rust
pub const DST_BIT: u32 = 2;            // verified 8/8 against operand text
pub const MOV32I_IMM_BIT: u32 = 23;    // derived from the XOR of two instances
pub const MOV32I_BASE: Word = 0x7400_0000_001f_c002;

pub fn mov32i(dst: u8, imm: u32) -> Word
pub fn decode_mov32i(word: Word) -> Option<(u8, u32)>
```

Four tests, all green (16 in the crate now):

| test | asserts |
|---|---|
| `reproduces_vendor_words_exactly` | `mov32i(6,0x3f800000) == 0x741fc000001fc01a` and `mov32i(3,4) == 0x74000000021fc00e` |
| `base_is_shared_across_instances` | both vendor words strip to the same `MOV32I_BASE` — the property that makes the split real rather than a masked identity |
| `round_trips` | encode/decode over 48 dst/imm combinations |
| `refuses_to_decode_other_formats` | `MOV` and `EXIT` words return `None` instead of being misread |

The last test matters as much as the others. An encoder that silently accepts a word it
does not understand is how a compiler produces plausible, wrong SASS — the same class of
silent failure that `spec/oc-0017` records three times in the GEMM work.

## 10. Scope, stated plainly

One format of twelve. `MOV32I` is the easiest instruction in the set — no predication, no
constant bank, no control bits. What is proven is the **method**: harvest a vendor word,
verify a field against operand text, require two instances to share a base, implement, and
keep the vendor word as the test vector. Eleven formats remain, and the control/scheduling
bits that Kepler packs into every eighth slot are not encoded at all yet.

An `.otx` kernel cannot be emitted as SASS by this file today. What it can do is encode
one instruction, correctly, reproducibly, and refuse the rest.

## 11. Format 2: `S2R`, and how an ambiguous bit position was resolved

A dedicated probe (`/tmp/probe_s2r.ptx`, four `S2R` with distinct destination *and*
distinct special register) gave the samples needed for a base-consistency check:

| instruction | vendor word |
|---|---|
| `S2R R4, SR_TID.X` | `0x86400000109c0012` |
| `S2R R5, SR_CTAID.X` | `0x86400000129c0016` |
| `S2R R6, SR_CTAID.Y` | `0x86400000131c001a` |
| `S2R R7, SR_CTAID.Z` | `0x86400000139c001e` |

Searching every candidate selector field from bit 16 to 31 with widths 9-12 produced
**five** positions that all yield a constant base and four distinct values: bits 20, 21, 22
and 23 — plus wider variants of each. Self-consistency alone cannot choose between them.

The tie was broken by a fact outside the samples: only **bit 23, width 9** yields selectors
`0x21, 0x25, 0x26, 0x27`, which is the documented SASS special-register numbering for
`TID.X`, `CTAID.X`, `CTAID.Y`, `CTAID.Z`. A field position that agrees with an independent
source is worth more than one that only agrees with itself.

```
S2R dst, sr  ==  0x86400000001c0002 | (dst << 2) | (sr << 23)
```

Three tests: all four vendor words reproduced, base shared across all four, round-trip over
35 combinations, and cross-format refusal (a `MOV32I` word does not decode as `S2R` and
vice versa).

## 12. Running total

| format | state |
|---|---|
| `MOV32I` | ✅ encodes, vendor-exact |
| `S2R` | ✅ encodes, vendor-exact |
| `MOV` (constant-bank source) | 🔨 samples only, operand field not decoded |
| `ISCADD`, `IMAD.HI.X`, `LDS`, `STS`, `ST.E`, `BAR.SYNC`, `BRA`, `EXIT`, `NOP` | 🧱 words known, fields not decoded |
| Kepler control/scheduling bits (every 8th slot) | 🧱 not started |

## 13. Formats 3-5: `BAR.SYNC`, `EXIT`, `NOP`

Probe `/tmp/probe_bar.ptx` emitted three barriers with ids 0, 1, 2:

| instruction | vendor word |
|---|---|
| `BAR.SYNC 0x0` | `0x8540dc00001c0002` |
| `BAR.SYNC 0x1` | `0x8540dc00001c0402` |
| `BAR.SYNC 0x2` | `0x8540dc00001c0802` |

The differences are exactly `0x400` each time, so the barrier id is a field at **bit 10**
with a uniform step. That is a stronger check than a constant base: an off-by-one in the
bit position would leave the base constant and still move the value, so only the
*increment* being uniform pins the position down.

```
BAR.SYNC id  ==  0x8540dc00001c0002 | (id << 10)
EXIT         ==  0x18000000001c003c
NOP          ==  0x85800000001c3c02
```

`EXIT` and `NOP` have no operands and are plain constants, checked directly against the
measured words.

## 14. Formats 1-5 complete

| format | operands | verified by |
|---|---|---|
| `MOV32I` | dst, 32-bit imm | two-instance base consistency + exact reproduction |
| `S2R` | dst, sr id | four-instance base consistency + external SR numbering |
| `BAR.SYNC` | barrier id | **uniform increment** across three samples |
| `EXIT` | none | exact match |
| `NOP` | none | exact match |

Five of the twelve formats our `.otx` ISA emits now encode bit-for-bit, all vendor-exact,
22 tests passing. Remaining: `MOV` (constant-bank operand), `ISCADD`, `IMAD.HI.X`, `LDS`,
`STS`, `ST.E`, `BRA`, plus the packed control/scheduling bits.
