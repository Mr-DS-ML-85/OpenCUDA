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

## CORRECTION: the word we called `EXIT` is padding. The terminator is `0x794d`

This project carried `EXIT = 0x00007918 00000000 00000000 000fc000` for months, taken from the observation that
**all 27 kernels end with it**. That observation is true and the conclusion drawn from it was false.

The method that caught it was a probe, not a survey. Take a kernel that **faults** — half the kernels in a cubin
dereference parameters the harness passes zeroed, so they answer `700 ILLEGAL_ADDRESS`. Write the candidate word
as instruction 0:

* if it is a real terminator, the kernel ends before touching memory and `synchronize` returns **0**,
* if it is not, execution continues into the rest of the kernel and the fault stays **700**.

| word written first | synchronize | conclusion |
|---|---|---|
| `0x00007918` (what we called EXIT) | **700** | execution continued — **it is padding** |
| `0x0000794d 00000000 00008003 000fea00` | **0** | the kernel terminated before the fault |

and on **six of six** faulting kernels, `0x794d` flips `700` → `0`. `tests/sm80_exit_silicon_test.sh` asserts both
directions, so the wrong word cannot come back.

**Why frequency misled us:** the real terminator is followed by one or more padding words, so the *last* word of a
kernel is usually padding. Being last is evidence of position, not of behaviour — and a population survey over
positions cannot tell them apart. One behavioural probe can.

The same correction applies to the "warp-specialisation explains `715`" reading from earlier: the `715`s were
often the padding words themselves, which are not valid instructions anywhere but at the end of a section.

## The earlier, superseded reading (kept, as R9 requires)

`EXIT` was the one instruction this project claims to encode, taken from the last 16 bytes of all 27 kernels.
It had never been *run*. It has now, and the method is the interesting part because three earlier readings of
the same fault were wrong.

Run on the RTX 4060 (`tests/sm80_exit_silicon_test.sh` asserts every row):

| what is in the entry slot | result |
|---|---|
| the vendor kernel, untouched | sync **0** on 16 of its 27 kernels |
| our `EXIT` word, first instruction | sync **0** |
| `0xff` × 16, same slot | sync **715** ILLEGAL_INSTRUCTION |

The control matters: without the `0xff` row, "sync 0" could mean the patch never took effect (R3). The `715`
proves the slot we write is the code the hardware fetches.

**The `700` seen earlier was a misdiagnosis.** A kernel patched to `EXIT`-only still reported
`700 ILLEGAL_ADDRESS`, which looked like our instruction faulting. It is not: **16 of 27 kernels in this cubin
synchronise cleanly**, and the 11 that do not are the ones that dereference their parameters — which the harness
passes zeroed, so their first global read is through a NULL pointer. The fault is the *kernel's* behaviour under
the harness's inputs, not the instruction stream's validity. The population count is what separated the two, a
single sample never could (R5).

Two other hypotheses were killed on the way, both by a run:

* **the relocation block**: zeroing `.nv.rel.action` entirely changed nothing (`700` before and after), so the
  fault is not a mistranslated relocation. A follow-up showed the section's *presence* is load-critical (removing
  it gives `200 INVALID_IMAGE`) while its *content* is not, at least for a module this simple.
* **the instruction's position or count**: our `EXIT` as the first instruction, as the only instruction, with one
  to sixteen copies, and at every block size 1/32/64/128, all behave identically.

Also corrected here: kernel names must be read from the **symbol** string table (`.symtab`'s `sh_link`), not from
`.shstrtab`. Using the section-name table yields mangled *suffixes*, every `cuModuleGetFunction` then answers
`500 NOT_FOUND`, and it is easy to mistake that for a container problem.

### A byte-order bug that cost a whole round: `EXIT` written in word order

The measured instruction is `0x00007918 00000000 00000000 000fc000`. The bytes **in the image** are little-endian
within each word, so the literal has to be written already reversed:

```
correct:   18 79 00 00 | 00 00 00 00 | 00 00 00 00 | 00 c0 0f 00
our first: 00 00 79 18 | 00 00 00 00 | 00 00 00 00 | 00 0f c0 00
```

The first entry slot was correct in both cases (it was supplied separately), but the *padding* used the reversed
literal, so a module with one good instruction was followed by 63 illegal ones. The symptom was
`715 ILLEGAL_INSTRUCTION` for a section whose first instruction was provably fine.

**The lesson is about the fault, not the fix: the driver validates the whole `.text`, not just the entry.** A
single correct instruction cannot make an image legal. Confirm it against the vendor's own last 16 bytes before
trusting any hand-written literal (`xxd` on an extracted cubin is enough), and keep the `assert len(EXIT) == 16`
in the builder.

## Classifying opcodes by observed behaviour (first pass, 40 opcodes)

`tests/sass80_effect_probe.sh` + `tests/sass80_harvest_words.py`. Method: harvest **one real 16-byte word per
opcode from `.text` sections only**, then write each as instruction 0 of a kernel that faults on its zeroed
parameters.

| outcome | meaning |
|---|---|
| `0` | control flow changed — the faulting body was never reached |
| `700` | execution ran into the body: not a control transfer |
| `715` | not a valid instruction in that slot |
| `HANG` | execution never returned: a loop or a self-branch |

Results on `cubin_sm80_117_1169256B.bin` (40 opcodes, frequencies included so the sample can be judged):

| opcode | freq | outcome | observed word |
|---:|---:|---|---|
| `0x72` | 17 400 | no-op-like | `9072000000000000e000000000000000` |
| `0x78` | 11 204 | no-op-like | `82780500ffffffff0000000000e40f00` |
| `0x7a` | 9 385 | no-op-like | `0c7a00ff00a400007052f00300e20f00` |
| `0x79` | 5 678 | no-op-like* | `c0790100000000000404000000041000` |
| `0x7c` | 3 581 | no-op-like | `827c0400050000000000000800e40f00` |
| `0xa9` | 60 | **CONTROL** | `4da90000000000000000800300f40f00` |
| `0xb9` | 65 | **HANG** | `47b90000d00000000000800300ea0f01` |

\* the `0x79` word harvested first is *not* the `0x794d` terminator — the family contains several instructions, so
"the first word with this opcode" says nothing about the opcode as a class. That is why the table is a census of
*words*, not of *opcodes*, and why each instruction has to be observed on its own.

### Findings

1. **`0xa9` changes control flow** where 38 other words do not. Its shape `4da9 0000 0000 0000 8003 00f40f00` is
   one field away from the terminator `0x794d ... 00008003 00fe0a00`, which is consistent with a conditional
   member of the same family rather than a separate mechanism.
2. **`0xb9` hangs**, and its control word ends `...0f01` where the branch-like words end `...0fea`. A single bit
   in the control word separates "finishes" from "never returns" for this shape — a hypothesis to test, not a
   finding.
3. **The `0x?9` family** (`0x49`, `0x69`, `0x89`, `0xa9`, `0xc9`, `0xd9`) all carry `00008003` in bits 64–95 and
   `00ea0f00` or `00f40f00` in the control word, with a 32-bit field in bits 16–47 that is small for the words
   that do not hang. Same layout, different condition: a *family*, and naming its members is the next job.

### Refuted immediately

The first harvest scanned every `SHT_PROGBITS` section, which includes `.nv.constant0`. A constant bank is data,
so most of its words came back `715 invalid` and the table classified nothing. Harvesting must be restricted to
`.text.` sections **by name**, and the script now does that.

### Limit of this method, and the channel that lifts part of it

It cannot name an arithmetic effect. "No-op-like" means only "does not transfer control"; the word may add, load,
or shuffle registers and this probe cannot tell.

The write channel now exists (`build/launch_params … --buf N`, gate `tests/write_channel_test.sh`): a device
buffer is filled, passed as every parameter slot, and copied back after the launch. Two measured details make the
difference between it working and appearing to fail:

* **every** slot must point at the buffer — these kernels take a struct of pointers, and one null neighbour faults
  before anything is written;
* the fill must be the buffer's **own address**, not `0xCD` — with `0xCD` every pointer the kernel reads out of the
  buffer is a garbage address, so every kernel answered `700` and the fill, not the kernel, was at fault.

What remains unproven is the case that matters for the encoder: **a kernel writing a value of our choosing**. That
needs a store instruction we cannot encode yet, and the library kernels available here need real tensor
descriptors rather than pointers into a scratch buffer. `tests/write_channel_test.sh` prints that boundary as
`OPEN` rather than implying it is done.

## Substitution sweep with a device buffer: what it found, including that it found no store

`tests/sass80_write_probe.py` substitutes a candidate word at several positions in a kernel that **completes**
(`synchronize 0`) and leaves a device buffer untouched, then re-runs with the buffer passed as every parameter and
reads it back. One word differs between runs; the buffer is the observation.

40 opcodes × positions 0, 8, 16 on `cubin_sm80_97_539624B.bin`:

| opcode | pos 0 | pos 8 | pos 16 |
|---|---|---|---|
| 37 of 40 opcodes | `0` / unchanged | `0` / unchanged | `0` / unchanged |
| `0x09` | `0` / unchanged | **`700`** | `0` / unchanged |
| `0x79` | **`700`** | **`700`** | **`700`** |
| `0x89` | **`700`** | `0` / unchanged | **`700`** |

**No word wrote to the buffer.** That is the result, not a hiccup, and the reason is structural: the observation
kernel's own code never writes to the buffer either, and at the substituted positions the registers rarely hold a
live address that an unknown word would use. A store substituted at instruction 0 has nothing to store *through*,
so it faults rather than writing — which is exactly what `700` at position 0 looks like.

### What the sweep did establish

1. **A word's verdict is not a property of the word.** `0x09` is harmless at positions 0 and 16 and faults at
   position 8; `0x89` faults at 0 and 16 and is harmless at 8. Any table of "opcode behaviour" that fixes one
   position is measuring that position, not the opcode.
2. **`715` does not mean "undecodable".** In the earlier position sweep the same `0x79` word gave `715` at five
   positions and `0` at one. A control transfer that lands on data decodes fine and still fails, so the error code
   cannot be read as a verdict on the encoding. This corrects the earlier table's gloss of `715`.
3. **37 of 40 words leave the observable contract untouched**, which is consistent with them being arithmetic or
   moves on registers the kernel does not later depend on — a statement about what they *did not* break, and no
   statement at all about what they do.

### The next measurement this points to

The probe needs an observation kernel that **writes**. Two ways to get one, in order of cost:

* a kernel from a library whose parameters are a plain pointer pair rather than a tensor descriptor — this cubin's
  kernels all take `SparseTensorsParams` and fault with any scratch buffer we can give them;
* our own module, once a store can be encoded — which is the circularity the encoder work has to break, and why
  the write channel was built first: the channel is now ready and waiting for the first store.

## Walking a kernel's LIVE path, and the branch encodings that walk exposed

`tests/sass80_unguard.py`. The problem: a library kernel returns immediately when its parameters are not what it
expects, so a probe sees "it completed" and learns nothing about the code behind the guard.

Method, and it is a measurement at every step: corrupt one instruction with `0xFF...`; if the kernel answers `715`
that instruction **executed**. That turns "which code runs" into a bisect, not a guess.

### Findings

| word | what the walk established |
|---|---|
| `0x7919` | **conditional branch.** Its jump offset sits in **bits 64–95** — the *third* word of the instruction, not the second. Reading bits 16–47 gives zero and makes a guard-scanning heuristic miss every guard. |
| `0x7918` | the padding word: writing it over a guard removes the guard and changes nothing else, which is what makes it usable as a no-op |
| `0x094d` (opcode `0x09`) | a branch too: neutralising it sends execution *into* code that is only valid when jumped over, and the kernel answers `715`. So `0x09` transfers control with an offset in bits 64–95. |

The guard chain found by walking `_ZN4cask24compressSparseTensor_2_1IjLb0ELb0EEEvNS_19SparseTensorsParamsE` is
instructions **1, 13, 15, 34**, all `0x7919`. After neutralising all four, execution still stops before instruction
37 — because **instruction 36 is itself a branch** (`0x094d`). So instructions 0–36 are the *entire fast path* of
this kernel under our parameters, and the fast path does no work: it branches to the epilogue.

### What this does and does not break

It breaks the "we cannot tell which code runs" limitation completely: the executed region is now a measurement, and
guards can be identified and removed one at a time with the effect of each removal visible.

It does **not** get a write out of this kernel, and the reason is a property of the kernel rather than of the
method: the fast path it takes with scratch-buffer parameters does nothing, and the working path is behind guards
that test fields of a real tensor descriptor. Getting past **those** guards means supplying a valid descriptor,
which is a different piece of work from neutralising a branch.

Recorded as a negative with its mechanism, because it narrows the next step: the next observation kernel must be
one whose guards test *pointers and sizes we can satisfy*, not descriptor magic.

## The control-transfer families, measured over 181 656 instructions

A population count over every `.text` section in all extracted cubins, looking at the four opcodes that behaved
like control transfers in the behaviour probe. "Third word" is bits 64–95, the field that carries an offset.

| opcode | occurrences | share | third word zero | distinct non-zero values | reading |
|---|---:|---:|---:|---:|---|
| `0x09` | 2 216 | 1.22 % | **0 of 2 216** | **18** | always carries a target; very few distinct targets |
| `0x79` | 14 249 | 7.84 % | 1 180 (the padding word) | 78 | carries a target except when it is `0x7918` padding |
| `0x89` | 1 603 | 0.88 % | 0 of 1 603 | **16** | always carries a target; few distinct targets |
| `0xb9` | 494 | 0.27 % | 3 of 494 | 10 | same shape, rare |

Three findings, and each one corrects something this project had written down:

1. **The offset field is the third word for the whole family**, not a quirk of `0x7919`. `0x09`, `0x79`, `0x89`
   and `0xb9` all carry a 32-bit value there, and for `0x09`/`0x89` it is non-zero in **100 %** of occurrences.
2. **`0x7918` is padding and it is not rare**: 1 180 occurrences have a zero third word and the same control word,
   which is the word that safely replaces a guard (measured earlier). Padding is a large fraction of what a naive
   opcode census would call "a branch".
3. **A branch is not an end-of-kernel construct.** The positions are spread across the section (median at 52 % of
   the way through, only 9–13 % of them in the last tenth), so these are loops and joins, not epilogues. My earlier
   reading of `0x094d` as "the branch to the epilogue" was wrong, and the population is what shows it.

The distinct-target counts are the interesting number: **18 targets for 2 216 `0x09` branches** is what an
unconditional branch to a small set of join points looks like, while **78 targets for 13 069 real `0x79` branches**
is what a conditional branch looks like. That is a hypothesis with a shape, not a proof, and it is testable: an
unconditional branch should be skippable in a module of ours regardless of predicate state, while a conditional one
should not be.

### A negative with its mechanism: our own module cannot test a conditional branch yet

Built as `[branch with offset O] [0xFF…FF] [terminator]` and swept `O` over 0, 1, 2, 4, 16, 32, 0x100, 0x2100 for
both `0x7919` and `0x094d`: **every run answered `715`**, meaning no offset skipped the bad word. The branch was
never taken. At kernel entry no predicate has been established, so a predicated branch cannot be exercised this way
— the test needs a preceding instruction that sets the predicate, which means encoding a compare first. Recorded
because it names the prerequisite rather than leaving "it did not work" as the result.

## What sits around a branch, and the opcode that is not a general ALU instruction

Two censuses, both cheap, both productive. They were run to find the *compare* that sets the predicate a
conditional branch tests; they did not find it, and the negative is recorded below with the measurements that
surround it.

### The instruction before a branch (13 069 real `0x79` branches)

| opcode before | count | share |
|---|---:|---:|
| `0x79` | 2 887 | 22.1 % |
| `0x7a` | 2 775 | 21.2 % |
| `0x78` | 2 184 | 16.7 % |
| `0x72` | 1 948 | 14.9 % |
| `0x73` | 1 329 | 10.2 % |
| `0x76` | 443 | 3.4 % |
| `0x7c` | 433 | 3.3 % |
| `0x09` | 330 | 2.5 % |

**There is no dedicated compare opcode dominating the slot before a branch.** The distribution mirrors the general
instruction mix, so a comparison is either folded into the ordinary ALU opcodes with a predicate destination, or it
is not adjacent to the branch at all. The second row is the useful one: 22 % of branches are preceded by another
branch, i.e. if/else chains are common in this code.

### `0x7b` writes almost nothing but one destination

A predicate-setting instruction should write a low destination almost every time. The mirror test — which opcodes
write a destination in 0–7 — put `0x7b` far ahead at **75.4 %** of its occurrences (2 178 of 2 889), so its full
destination histogram was taken:

| destination | count |
|---:|---:|
| 6 | 2 178 |
| 29 | 579 |
| 16 | 34 |
| 130 | 98 |

**Four values in 2 889 occurrences.** A general ALU instruction on a real register file would spread across dozens
of destinations, so `0x7b` is a fixed-purpose instruction whose operand field is not a register number at all. Its
dominant form is `06 7b <a> <b> <c> <00 00> 00 90 20 00 00 22 0e 00`, which is a shape consistent with a
synchronisation or control-warp operation rather than arithmetic.

### Negative with its mechanism: ten predicate candidates, five offsets, no branch taken

Built `[0x7b word] [0x7919 with offset O] [0xFF…FF] [terminator ×48]` for all ten distinct low-destination `0x7b`
words and `O ∈ {1, 2, 4, 8, 16}`: **every run answered `715`**, meaning the poisoned instruction always executed and
the branch never skipped it.

So either `0x7b` does not set the predicate that `0x7919` tests, or `0x7919` does not test a value predicate at all
— a scoreboard or barrier condition would explain a branch that never fires in a one-warp kernel that synchronises
nothing. Recorded because it removes a hypothesis with a measurement instead of leaving it standing, and because it
names what would settle it: a harness that can *observe a predicate*, which means first encoding a data-producing
comparison in our own module.

## CORRECTION: I had been reading hex BYTES as if they were WORD values

Two ways of writing the same instruction crept into this project's notes:

* as **bytes in the image**: `4d 79 00 00 | 00 00 00 00 | 00 00 80 03 | 00 ea 0f 00`
* as **word values**: `word0 = 0x0000794d, word1 = 0, word2 = 0x03800000, control = 0x000fea00`

Writing "`0x094d`" mixes them: it is the first two *bytes* `4d 79` read as a word, which is nothing. The same string
also appeared in one place as an "opcode 0x09" instruction. **Both were my labelling, and both were wrong; the bytes
were right.** The opcode of the terminator is `(0x0000794d >> 8) & 0xff = 0x79`, and its low byte `0x4d` is a
destination field.

Every table in this document that names an opcode reads it as bits 8–15 of `word0`, which is the measurement; the
mistake was only in prose and in test arguments, and `tests/sm80_terminator_form_test.sh` now pins the form so it
cannot drift again.

## The terminator's exact form, and which fields are required

The probe is `[candidate] [0xFF…FF]`: `synchronize 0` means the kernel ended before the bad word, `715` means
execution reached it. Against that probe, the terminator is pinned to:

```
word0 = 0x0000794d      word1 = 0      word2 = 0x03800000      control = 0x000fea00
```

| variation | result | what it establishes |
|---|---|---|
| the form above | **0** | it terminates |
| `word2 = 0` | `715` | **word2 is required**; it is not an offset and not padding |
| `0x00007918` (padding) | `715` | padding does not terminate, confirming the earlier finding |
| `0x00007919` (branch) | `715` | the same opcode with a different destination byte is a branch |
| control `0x000fc000` | **0** | more than one control word works |

### Which control bits matter

Flipping each of the 32 bits of the control word, one at a time, from a **working** baseline:

* **30 of 32 bits are ignored** — every flip still terminates;
* **bit 15 cleared, or bit 16 set, breaks it**;
* equivalently: bits **14 and 15 must be 1** and bit **16 must be 0**.

Control words that violate this do not merely fail to terminate, they make the *launch* fail with `719
LAUNCH_FAILED` (`0x000e2400`, `0x000e2200`, `0x00000000`), while control `0x000fc000` and `0x000fc400` terminate
normally. So the field gates whether the instruction is accepted at launch at all.

**The earlier version of this experiment was worthless and is retracted.** It flipped bits from a baseline of
`word2 = 0` — a form that never terminates — so every variant "failing" proved nothing about the control word. A
probe whose baseline does not work cannot detect what breaks it, which is R3 applied to a probe rather than to a
comparison.

## Methods taken from the literature (read, not used as dependencies)

The instruction-set work here follows the same shape as published approaches, and three of them are better than
what this project was doing ad hoc:

| method | source | what this project can take from it |
|---|---|---|
| probe instruction encodings automatically rather than transcribe them | CuAssembler (cloudcores) — <https://github.com/cloudcores/CuAssembler> | confirms the "harvest a real word, then test its effect" loop that `sass80_effect_probe.sh` already uses |
| extract the **machine description embedded in the vendor tooling** — an encrypted, compressed blob per architecture — instead of guessing the encoding | nvdisasm-re — <https://github.com/edmcman/nvdisasm-re>, DocumentSASS — <https://github.com/0xD0GF00D/DocumentSASS> | the encodings are *data*, not a secret; reading that data out of a shipped binary is RE of an artefact, which is what this project already does for error tables and cubin layouts |
| generate encodings, execute them on real hardware by binary patching, and classify by behaviour at scale (instruction fuzzing) | EoSS, ASPLOS '27 — <https://engineering.purdue.edu/tgrogers/publication/avalos-asplos-2027/avalos-asplos-2027.pdf> | this is exactly the method used here (patch a section, launch, classify), and it validates scaling it up |
| the 128-bit control word carries stall, yield, barrier and reuse fields | Citadel microbenchmarking (Jia et al., arXiv 1804.06826 / 1903.07486), used by maxas, TuringAs, CuAssembler | explains why bits 14–16 gate acceptance and gives the vocabulary for naming the rest |

**What this project will not do**, per R1: invoke any of those tools to produce or validate our output. The
machine-description route is the most valuable and it is *reading*, not invoking — it is recorded here as the
planned next method, with the decision to be made explicitly rather than slipped in.

### Plan this unlocks

1. **Fuzz by opcode** in our own module: one valid terminator after a candidate word, classify every word as
   `term` / `no-op` / `fault` / `reject-at-launch`. That is cheap, parallel in principle, and it produces the
   validity table the encoder needs.
2. **Extract the embedded machine description** as an artefact (decision required), which would answer the opcode
   table directly instead of one fuzz sample at a time.
3. **Name the control-word fields** by the same bit-flip method, now that a valid baseline exists for each
   instruction form worth mapping.

## Fuzz by execution: a validity table the encoder can use

`tests/sass80_fuzz.py`. Each candidate opcode is written as `[candidate][terminator]` in a module we build, launched,
and classified: `0` accepted and fell through, `715` rejected as an instruction, `719` the module was refused at
launch, no result = it branched or looped. This is the EoSS method applied as a field census rather than to one
instruction at a time.

Three samples, differing only in the operand pattern (all three with control `0x000fea00`):

| operands | accepted | low nibbles of accepted opcodes |
|---|---:|---|
| all zero | **48** | `0x3 0x9 0xb` |
| destination 1, rest zero | **64** | `0x3 0x8 0x9 0xb` |
| dense (`0x00ff00ff`) | **0** | none |

Accepted with all-zero operands: `0x03 0x09 0x0b 0x13 0x19 0x1b 0x23 0x29 0x2b … 0xf3 0xf9 0xfb` — **3 of every 16**,
with the high nibble free. The second sample adds exactly the `x8` family and nothing else (`0x08 0x18 0x28 …`).

### Findings

1. **With zero operands, validity is a property of the low nibble alone**: `3`, `9` and `b` decode, the other
   thirteen do not, for every one of the sixteen high nibbles. 48 = 16 × 3, which is a structural shape rather than
   a sampling accident.
2. **The `x8` family needs a non-zero destination.** Adding `dest = 1` admits `0x08 0x18 0x28 0x38 …` and nothing
   else, taking the set from 48 to 64. So "is this opcode valid" is not answerable without the operands, for at
   least one family.
3. **A dense operand pattern rejects all 256.** Operand fields are validated, not ignored — the same conclusion the
   control-word experiment reached independently.
4. **Nothing was refused at launch** in any of the three samples: every rejection happened inside the kernel, which
   means the driver accepted every module and the hardware did the refusing. That is what makes these numbers
   statements about instructions rather than about containers.

### Why this matters for the encoder

A2 needs an admission test per instruction: "does this encoding decode on this GPU, and does it do what I think".
The first half is now a table, produced in 256 launches per operand pattern and reproducible in one command. The
second half still needs an observation channel that works — the write channel exists (`build/launch_params --buf`)
and an observation kernel that writes is still the missing piece.

> **CORRECTION (later, and better evidence).** The line "opcode bits 8–15, dest bits 0–7" in this document is
> wrong about the low byte. A kernel whose source we wrote, compiled by the driver and read out of
> `~/.nv/ComputeCache`, shows `79 4d` = EXIT, `79 18` = NOP, `79 47` = BRA and `79 86` = STG: they share bits 8–15
> and differ in bits 0–7, and `0x86` is not a register number. The discriminator is 16 bits (`w0 & 0xffff`) and the
> destination register is elsewhere. See `spec/re/sass-ground-truth-compute-cache.md`, which also proves the store
> by patching it out of a live kernel. The original text is kept above, per R9.
