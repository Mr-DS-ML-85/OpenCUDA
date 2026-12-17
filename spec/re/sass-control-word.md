# The SASS control word: a vocabulary, and three methods that produce one

**Artifact.** The 128-bit instruction word of sm_70 and later: the 23-bit control code that the warp scheduler
reads, plus the scheduling tables NVIDIA ships inside `nvdisasm`.

**Why this document exists.** `A1`/`A2` need to *name* control-word fields, and `C2` (last 6 % of cuBLAS) is a
scheduling problem: our GEMM is instruction-bound at 93.7 % of cuBLAS. The control word is where the remaining
distance probably lives. Until now this project had bits 14 and 15 of our own terminator and nothing else.

## Method

Read what independent reverse-engineering has published, keep only the claims that come with a stated probe, and
record them as *external observations to be reproduced here*, not as facts of this tree. Nothing in this document
was measured by us unless the row says so. Where a published field position can be checked against something this
project already measured (the terminator control word), that cross-check is stated rather than assumed.

## 1. Field map, as published

`jonpry/sass_fma` (`CONTROL_SIGNALS.md`, sm_70/sm_80) and `tmc/lib` (`nvidia/x/isa/sass/dependency.go`, calibrated on
sm_121a by flipping each of the 128 bits and sweeping a 16-way `(yield, bits[124:122])` matrix over 4,301 words)
agree on the layout. Bits are quoted inside `h2` (the high 64-bit half), so word bit = 64 + h2 bit.

| h2 bits | word bits | field | published meaning |
|---|---|---|---|
| 41–44 | 105–108 | stall | cycles the scheduler waits before issuing the *next* instruction (0–15) |
| 45 | 109 | yield | hint that another warp may issue now |
| 46–48 | 110–112 | write barrier | scoreboard this instruction sets on completion; **7 = none** |
| 49–51 | 113–115 | read barrier | scoreboard released once sources are read; **7 = none** |
| 52–57 | 116–121 | wait mask | one bit per barrier; the instruction blocks until those clear |
| 58–61 | 122–125 | reuse / batch | source-operand reuse hints when `yield=1`, otherwise `batch_t` |
| 125 | 125 | (ignored) | `tmc/lib` reports nvdisasm ignores it: same-PC flip gives byte-identical output, 4,301/4,301 |
| 126–127 | 126–127 | (unobserved) | no observed effect on any instruction probed |

**Consistency with our own measurement.** We found that our sm_80 terminator needs `0x000fea00` and that bits 14
and 15 of the *control* word must be 1 while bit 16 must be 0, or the driver answers `719 LAUNCH_FAILED`. In the
published map those positions are inside the barrier/reuse fields, so both statements are about the same 23 bits.
That is corroboration of the *existence* of the layout, not of the values.

**Confidence.** Layout: corroborated by two independent sources with stated probes. Field semantics: as published;
not reproduced here. The six "no observed effect" values are the most valuable rows for `A1`, because a field with no
effect on decode is a field whose meaning is only in the hardware.

## 2. A field that nvcc never emits

`arXiv:2611.24437` (Wang et al., *Dissecting an Unexplored SASS Control-Code Field: Barrier Exemption and
Programmable Warp Priority*) reports a 3-bit field that appears **over 500,000 times in cuBLAS and cuDNN** and that
nvcc never produces. Two mechanisms sit behind it: **barrier exemption** (instructions blocked by a pending barrier
may issue early) and **programmable warp priority** (`start`, `tile`, `end` move a warp across three scheduler
levels). They report up to 31.9 % on representative kernels, and **up to 5.4 % on llama.cpp kernels** from a
post-compilation binary optimizer.

**What this means for us, stated carefully.** We have not reproduced any of it: no number in that sentence was
measured here. But it is directly relevant to two open items, and it changes what `A1` is for:

- **`C2` (GEMM at 93.7 % of cuBLAS):** if cuBLAS's advantage is partly warp priority, matching its instruction
  count will never close the gap. The measurable question is whether the field is present in the cuBLAS kernels we
  already have (`libocblas` comparison path) and absent from ours.
- **`A1` (naming sm_80 opcodes):** the same field is a *third* axis of the instruction besides opcode and operands,
  so an "opcode census" that ignores it will keep mis-modelling scheduling.

**The cheap first experiment, and it does not need their tooling.** The claim is falsifiable against artifacts we
already hold: count, in a cuBLAS `.text` we have, how often the 3-bit field at word bits 122–124 is non-zero with
`yield=1`; then do the same for a kernel ptxas built from the same source. If the cuBLAS ratio is far higher, the
claim is corroborated locally.

### Measured here: `tests/control_field_census.py`

Run over `cubin_sm80_97_539624B.bin` (97 kernels of cuBLAS, 29 760 instruction words, every 16-byte word whose
control code is not all zero):

| field | count | share |
|---|---:|---:|
| yield set (bit 109) | 16 424 | 55.2 % |
| bits 122–124 non-zero | 735 | 2.5 % |
| … of which with yield set | 735 | 2.5 % (all of them) |
| writes a dependency barrier (bits 110–112 ≠ 7) | 2 864 | 9.6 % |
| waits on a barrier (bits 116–121 ≠ 0) | 3 888 | 13.1 % |
| mean stall | 4.13 cycles | — |

**What this does and does not show.** The field is non-zero in cuBLAS at all — 735 words — and every one of those has
yield set, which is exactly the published rule that bits 122–124 mean *reuse flags* only when `yield=1`. **The census
cannot yet separate reuse flags from `batch_t` from the priority field**: they share the same three bits and the same
`yield` gate, and the discriminator is per-instruction class (does the opcode have reuse slots), which this pass does
not model. So the number is a ceiling on the priority field's frequency, not a count of it, and the "never emitted by
nvcc" half of the claim is untested here because every image in the corpus is ptxas output.

The next pass needs an opcode→slots table, which is the same table `A1` is building. That is a good coupling: the
opcode naming work pays for the control-field measurement twice. That is one pass over bytes we already have — no NVIDIA binary needs to be run.

## 3. The machine description is inside their tool

`0xD0GF00D/DocumentSASS` states the method plainly: `nvdisasm` carries an extensive description of SASS instructions
**and latencies** in two encrypted, LZ4-compressed strings; the extractor hooks the tool's own decryption routines
with `LD_PRELOAD`, captures the cipher state and payload, recovers the S-box and LCG stream from the ELF, and
unpacks the text buffer. Everything needed to *schedule* instructions — minimum latencies per opcode — is in there.

**Why we have not done it.** It requires running `nvdisasm`. `R1` forbids that in this tree's loop, and `R16` forbids
vendor code and headers. This is the "machine-description decision" the roadmap has been deferring, and it should be
taken deliberately rather than slipped in: the *method* (find the tables, decrypt with the tool's own keys, decompress)
is legitimate RE of an artifact, but executing the tool is exactly what we have refused until now.

**What we can do without it.** The same information is derivable by microbenchmark — issue two dependent instructions
of a known class and vary the stall field until the result is stable — which is slow but entirely ours. That is the
honest route for `A1`, and it also produces a *verification* for any table we later obtain.

## 4. What this changes in the plan

1. **`C2`** gets a new measuring stick: presence and values of word bits 116–124 in a cuBLAS kernel versus ours.
   This is a byte count over artifacts we hold, so it can be done now.
2. **`A1`** gains a vocabulary, and a warning: a census of opcodes alone is not a model of the machine.
3. **The machine-description decision** is now written down with its cost: running `nvdisasm`, or microbenchmarking
   every latency. It must be chosen, not drifted into.

## Evidence and reproduction

- `tests/sass80_family_census.py` already counts a field position across every `.text` in a corpus; the census for
  word bits 116–124 is the same shape and can reuse its reader.
- Our own control-word finding (bits 14/15 must be 1, bit 16 must be 0, else `719 LAUNCH_FAILED`) is in
  `spec/re/cubin-elf-format.md` and `tests/sm80_terminator_form_test.sh`.

## Sources

- `jonpry/sass_fma`, `CONTROL_SIGNALS.md` — field map for sm_70/sm_80, derived while writing an FFMA→FMUL+FADD
  rewriter.
- `tmc/lib`, `nvidia/x/isa/sass/dependency.go` — the same map, calibrated per-architecture by bit-flip and a 16-way
  sweep; explicitly refuses any architecture it was not calibrated against.
- `Wang, Luo, Li, Liu, Wang, Chen`, *Dissecting an Unexplored SASS Control-Code Field: Barrier Exemption and
  Programmable Warp Priority*, arXiv:2611.24437 — the 3-bit field, its presence in cuBLAS/cuDNN, and the reported
  gains.
- `0xD0GF00D/DocumentSASS` — the encrypted instruction and latency tables inside `nvdisasm`, and the extraction
  method.
- `crucible-notes/ptxas` (ptxas 13.0.88 notes) — the same 23 bits described from the compiler's side, including the
  six-barrier hardware limit and the `Ori` control-word fields.
