# The same kernel on three ISAs: sm_70 vs sm_75 vs sm_80

## Artifact

Extracted vendor cubins `cubin_sm70_97_543720B.bin`, `cubin_sm75_97_536680B.bin`, `cubin_sm80_97_539624B.bin`
(each 97 sections, from `libcublas`). **27 kernels appear in all three**, built from identical source for Volta,
Turing and Ampere. That is a controlled experiment nobody had to set up: one variable changes, the rest does not.

Tool: `tests/crossarch_census.py`. Reproduction: `python3 tests/crossarch_census.py`.

## Method

For each of the 27 shared kernels, take every non-empty `.text.<kernel>` section and count instructions and the
opcode field (bits 8–15 of the low word — the field measured in `sm80-sass-encoding.md`). Compare the *sets* of
opcodes per ISA, not just the counts, because a count can match while the instruction mix differs.

The trap this method avoids: comparing cubins by section size. Sizes differ by 1–10 % between ISAs for reasons that
have nothing to do with the instruction set (scheduling, padding), so a size comparison answers nothing.

## Findings

| ISA | instructions over the 27 kernels | distinct opcodes |
|---|---:|---:|
| sm_70 (Volta) | 29 992 | 69 |
| sm_75 (Turing) | 29 576 | 71 |
| sm_80 (Ampere) | 29 760 | 68 |

**63 of the 76 opcodes used across the three (83 %) are present in every ISA.** The per-ISA deltas are small and
specific:

| comparison | only in the older ISA | only in the newer ISA |
|---|---|---|
| sm_70 vs sm_75 | `0xa3 0xb3 0xc3 0xf3` | `0x0c 0x32 0x7c 0x7d 0xac 0xb4` |
| sm_75 vs sm_80 | `0x32 0x83 0x93 0xb4` | `0x7e` |
| sm_70 vs sm_80 | `0x83 0x93 0xa3 0xb3 0xc3 0xf3` | `0x0c 0x7c 0x7d 0x7e 0xac` |

Three observations worth acting on:

1. **The `x3` family (`0xa3 0xb3 0xc3 0xf3`) is used by the Volta build and not by the Ampere build of the same
   kernel**, while `tests/sass80_fuzz.py` shows `x3` *decodes* on this sm_89 device with a zero operand pattern
   (all sixteen `x3` values are in its accepted set). So "present in the code" and "accepted by the hardware" are
   different questions, and a census of one cannot answer the other.
2. **`0x83` and `0x93` exist in sm_70 and sm_75 but not in the sm_80 build**, and `0x7c/0x7d/0x7e` appear only from
   sm_75/sm_80. The instruction mix shifts generation to generation even though 83 % of it is stable, which is the
   reason a disassembler must be per-architecture rather than "close enough".
3. **The word-count delta between ISAs is up to 10 %** on the same source. Any claim of the form "our kernel is X %
   smaller than the vendor's" is therefore meaningless unless the comparison fixes the ISA.

## Evidence

*Population, not sample:* all 27 kernels that exist in all three ISAs, 89 328 instructions in total, and opcode
*sets* rather than totals. The tool prints the counts it used so the arithmetic can be checked.

Corroboration from an independent direction: `sm80-sass-encoding.md` measured 98 distinct opcodes over 56 568
instructions on the larger xmma cubin, and the family sizes there (`0x72` 17 400×, `0x78` 11 204×, `0x7a` 9 385×)
have the same ordering as here in all three ISAs.

## Refutations

* **"The ISA changes little between generations, so one decoder covers all three."** Refuted by the deltas above:
  17 % of the opcodes are architecture-specific, and two of them (`0x83`, `0x93`) exist in *both* of the older ISAs
  and in neither newer one.
* **"An opcode absent from the code is unsupported by the hardware."** Refuted by the `x3` family, which no Ampere
  build uses and this sm_89 device accepts.

## Open

* These are cubins compiled for *Volta/Turing/Ampere* being analysed on an *Ada* device. What the device accepts is
  measured (`sass80_fuzz.py`); what each architecture *means* is not.
* The three deltas above are candidates for the first per-architecture instruction set split in the encoder. Which of
  them is a new instruction and which is a re-encoding of an old one is unknown, and the cross-arch diff does not
  answer it: the same source producing `0x83` on one ISA and something else on another needs a *semantic* comparison,
  not an opcode one.
