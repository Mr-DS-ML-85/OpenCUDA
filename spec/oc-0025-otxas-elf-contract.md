# oc-0025 — the cubin ELF contract, measured, and `otxas` loading for real

`ocgen` emits PTX, which the driver JITs. `otxas` emits a **cubin**: ELF64 with our SASS in `.text`, which the
driver loads directly with no compiler in the path. It was written earlier from vendor measurements and then
stalled with `CUDA_ERROR_INVALID_IMAGE`. This document records what was actually wrong and how it was found.

## The method: extract genuine cubins, use no vendor tool

Every CUDA library is a fatbin container holding one cubin per supported arch. Extracting them is pure parsing:

1. scan the library for `\x7fELF`;
2. parse the ELF header, keep it if `e_machine == 190` (`EM_CUDA`);
3. the image ends at `max(section ends, e_phoff + e_phnum*e_phentsize)` — **the program header table sits
   *after* the section data**, and forgetting that truncates every extraction (it did, on the first attempt).

Source used: `libcublasLt.so.11.5.2.43` (CUDA 11.5, which still shipped Kepler). The same method on the same
file yields one distinct cubin per arch:

| arch | `e_flags` | arch | `e_flags` |
|---|---|---|---|
| sm_35 | `0x230523` | sm_70 | `0x460546` |
| sm_50 | `0x320532` | sm_75 | `0x4b054b` |
| sm_60 | `0x3c053c` | sm_80 | `0x500550` |
| sm_61 | `0x3d053d` | sm_86 | `0x560556` |

All eight fit `(sm << 16) | 0x0500 | sm` with `sm` in decimal. `sm_89` is therefore `0x590059` — **derived from
the rule, not measured**: CUDA 12+ libraries keep their cubins compressed and nothing reachable without a
vendor tool contains a plain sm_89 image.

## What was wrong in our cubin

Every field below was measured from the extracted sm_35 cubin (`e_flags 0x230523`, 952 bytes, 5 sections) and
cross-checked against an sm_70 kernel cubin (24 sections) for the section types Kepler's small cubin lacks.

| field | ours (wrong) | genuine sm_35 | consequence |
|---|---|---|---|
| `e_ident[EI_OSABI]` | 0 | **51** | |
| `e_ident[EI_ABIVERSION]` | 0 | **7** | |
| `e_version` | 1 | **0x72** (114) | version marker, not `EV_CURRENT` |
| `e_phoff` / `e_phnum` | 0 / **0** | 0x310 / **3** | no program headers at all |
| `sh_type` on every section | **0** (`SHT_NULL`) | 3,3,2,`0x70000000`,… | the driver saw a section table with no content |
| `sh_name` on every section | **0** | real offsets into `.shstrtab` | unnamed sections |
| `.text.*` `sh_flags` | 0x006 | **0x100006** | missing the CUDA `0x100000` marker |
| `.text.*` `sh_addralign` | 0x40 | **128** | |
| `.nv.constant0.*` `sh_addr` | 0x7000005 | **0** | |

Section types, measured: `.nv.info` and `.nv.info.<entry>` = `0x70000000`; `.nv.rel.action` = `0x7000000b`;
`.nv.constant0.*` = `SHT_PROGBITS` with `SHF_ALLOC`; `.text.*` = `SHT_PROGBITS` with flags `0x100006`.

Program headers, measured: `ph[0]` `PT_PHDR` flags `R|X` at the table's own offset with `filesz = 3*56`;
`ph[1]` `PT_LOAD` `R|X` empty; `ph[2]` `PT_LOAD` `R|W` empty.

## Result — on hardware, both cards, one file

```
GT 710   (sm_35)  cuModuleLoadData 0 CUDA_SUCCESS
                  cuModuleGetFunction 0, cuLaunchKernel 0, cuCtxSynchronize 0
                  PASS: our own cubin was loaded and executed by the driver
RTX 4060 (sm_89)  cuModuleLoadData 209 NO_BINARY_FOR_GPU
```

The 4060's answer is **correct, not a failure**: the image is Kepler SASS. The 4060 runs our PTX instead —
`ocgen` → `.ptx` → driver JIT — which is the shipping path and measures 410 GB/s on the Q4_K decode.

## What "support for both cards" means, precisely

| card | path | state |
|---|---|---|
| GT 710 `sm_35` | `otxas --arch sm_35` → cubin | **loads and executes**, verified on the hardware |
| RTX 4060 `sm_89` | `ocgen` → PTX → driver JIT | **runs**, 410 GB/s decode, 7975 GFLOP/s GEMM |

`otxas --arch sm_89` **refuses** (exit 3) and names the working path. Ampere/Ada use 128-bit instruction words
with a different encoding; `ocgen/src/sass.rs` encodes Kepler's 64-bit words only, so emitting Kepler words
under an sm_89 flag would produce an image that loads structurally and then faults — a fake success, which is
the one thing this project does not ship. The next real step for a native sm_89 cubin is an encoder for the
128-bit encoding, and that is an RE campaign of its own, not a flag.

## Reproduce

```sh
python3 tests/fatbin_extract.py /path/to/libcublasLt.so.11.5.2.43 /tmp/cubins   # genuine cubins, no toolchain
bash tests/otxas_arch_test.sh                                                    # structure + refusal + both cards
```

## The container path works for both arches through our own runtime

`tests/ocrt_cubin_test.sh` loads a genuine cubin through `ocrt` -> `cuModuleLoadData` on whatever GPU is
present, trying the extracted images largest-first and letting the driver decide which one this card can run.
On the RTX 4060 it loads the 1 169 256-byte sm_80 kernel image; on the GT 710 it loads ours. So the toolkit's
container path is arch-agnostic; the open question is only who *produces* the sm_80+ image.

## What is not done, stated plainly

A native sm_80/sm_89 image from `otxas` is **not** done and was not attempted here. Ampere and Ada use 128-bit
instruction words with an encoding unrelated to Kepler's, and nothing in our toolchain can decode them: the
disassembler available to us (revula → capstone/r2/objdump) covers x86, ARM, MIPS, RISC-V and PPC, with no CUDA
SASS backend, and the vendor's own disassembler is exactly what this project does not use.

Starting that campaign needs, in order:

1. instruction size and boundary determination for an extracted sm_80 kernel (128-bit words, scheduling control
   bits in the high word) — measurable from the extracted `.text` alone;
2. a decode table built by pairing repeated byte patterns with effects observed on hardware, not by guesswork;
3. a round-trip test: re-encode each decoded instruction and require the bytes to match the vendor image
   **bit-for-bit**, exactly as `oc-0023` did for Kepler's `EXIT`/`NOP`.

Until then the RTX 4060 is served by the PTX path, which is not a workaround: it is 410 GB/s on the decode and
7975 GFLOP/s on the GEMM, and it runs our generated code, not theirs.

## Step 1 of the sm_80+ encoder: what can be measured before any decoding

`tests/sass80_survey.py` parses an extracted sm_80 kernel cubin (27 `.text` sections, 1 169 256 bytes) and
answers the questions an encoder has to start with. All of it is measurement of a vendor artefact.

| question | answer | how |
|---|---|---|
| instruction size | **16 bytes (128 bits)** | every one of 27 `.text` sizes is divisible by 16 |
| where does the operation end and scheduling begin? | **bits 96–127 are the control word** | 6 120 instructions carry only **258** distinct top words, and **486** of the 4 166 distinct low-96-bit patterns appear with more than one top word — so the top word is independent of the operation |
| most common control words | `0x000fe400` (1734×), `0x000fe200` (1660×), `0x000fc400` (412×) | the middle byte carries the stall/interlock field; bits 23–16 are `0x0f` in the five most common |
| **the EXIT encoding** | `0x00007918 00000000 00000000 000fc000` | **one distinct final instruction across all 27 sections** |
| tail padding | `0x00007918 …` repeated | the last three instructions of a real kernel are EXIT, EXIT, EXIT |

The EXIT result is the same milestone `oc-0023` reached for Kepler: an instruction whose encoding is known
exactly, verified across every kernel in a shipped library rather than inferred from one sample. An encoder
can be grown from here one instruction at a time, each with a bit-for-bit round-trip against the vendor image.

What is *not* known yet, and is not guessed at in this document: the opcode field layout, the register operand
encoding, and the immediate/constant-bank forms. Those need the step-2 pairing of byte patterns with effects
observed on hardware.

```
python3 tests/sass80_survey.py /tmp/cubins/cubin_sm80_*.bin
```

## Step 2: the sm_80 container is ours — measured two ways

Before encoding a single Ampere instruction it is worth knowing whether we can *write the container* one would
live in. `tests/sm80_reserialize.py` parses a cubin into a description (sections with names, types, flags,
links, infos, alignments, payloads, program headers) and lays the file out again from that description.

| claim | result |
|---|---|
| round-trip is exact | **20 of 20** extracted cubins re-emit **byte-identically** — sm_35 through sm_86, 5 to 117 sections, up to 1 169 256 bytes |
| identical bytes prove only that we can copy a file | so the emit was re-run with **+16 bytes of padding before every section** |

The re-laid-out image is a different size (1 169 256 → 1 173 624), has different offsets, and the driver
**loads it and resolves a real kernel entry** on the RTX 4060:

```
  ok   re-laid out: 1169256 -> 1173624 bytes, offsets differ, structure identical
  ok   driver loaded OUR layout and resolved the entry
```

So the container layer for sm_80+ is complete and verified on the hardware that runs it. What remains is
purely the instruction bytes: an encoder for the 128-bit encoding, starting from the `EXIT` measured above.

Two facts recorded because they cost time:
* `STO_CUDA_ENTRY` is **0x10** on sm_70+ cubins, not `0x8` (that is Kepler). Looking for 0x8 in an sm_80
  image finds no kernel symbols at all, and "no entry found" reads like a broken image when it is not.
* a writer must reserve the section header table before packing into it; writing 64 bytes per section into a
  buffer that has not grown yet is a crash in the writer, not a defect in the format.

```
bash tests/sm80_container_test.sh
```

## Step 3: the sm_80 instruction layout, measured and refuted where it could be

All counts below are over **56 568 instructions from 27 unrelated kernels** in one shipped cuBLAS cubin
(`tests/sass80_anchors.py`, `tests/sass80_fields.py`). Nothing here is a guess; each claim has the count that
supports it and, where possible, the test that could have refuted it.

### Anchors first: instructions whose semantics are forced by ubiquity

| instruction | kernels containing it |
|---|---|
| `00007918 00000000 00000000 000fc000` | **27 of 27** — this is `EXIT`, already measured |
| `0000794d 00000000 03800000 000fea00` | **27 of 27** |
| `00007947 fffffff0 0383ffff 000fc000` | **27 of 27** |
| `000a7805 …`, `001c7805 …`, `001e7805 …` | 22–25 of 27 |

An instruction present in every unrelated kernel can only be doing something every kernel must do: return,
sync, or read a parameter. Those are the next anchors to name.

### Field layout

| bits | what | evidence |
|---|---|---|
| 0–7 | destination register | within one opcode only **7–28 distinct** values, max `0xc3` |
| **8–15** | **opcode** | **98 distinct** values across 56 568 instructions; `(word1,word2)` takes **2 298** different shapes inside opcode `0x72`, so operands vary freely under it |
| 16–23, 24–31, 32–39, 40–47 | source registers / immediates | up to 244 distinct values, all ≤ `0xff` |
| 48–55 | reserved/predicate | top value `0x00` at **92.6 %** |
| 96–127 | scheduling control | 258 distinct top words, independent of the operation (step 1) |

Most frequent opcodes: `0x72` 17 400×, `0x78` 11 204×, `0x7a` 9 385×, `0x79` 5 677×, `0x7c` 3 581×.

### Refutations performed, not skipped

* **Is the opcode 12 bits rather than 8?** If bits 0–3 belonged to the opcode, at most 16 values could occur
  *inside* one opcode byte. Measured: bits 0–3 take **9 to 14 of the 16** values within each of opcodes
  `0x72`, `0x78`, `0x7a`, `0x79`. They are operand bits. Hypotheses refuted, not merely uncorroborated.
* **Could bits 8–15 be something else, like a length or a flag?** Then `(word1,word2)` would be constrained
  under it. It is not: 2 298 distinct shapes under one value.

### What is still unknown

Which opcode is which instruction. That needs the pairing of a pattern with an effect observed on hardware,
which is the next step, and it starts from two certainties: `EXIT = 0x7918` in bits 0–15, and the three
all-kernel anchors above. Until an opcode is named by an observed effect it does not enter the encoder.

## A1 attempt: the harness needs our own kernel metadata, not a patched vendor kernel

To *name* an opcode you have to run one and observe its effect, so the first job was a harness: a container the
driver accepts, containing an instruction we chose. The plan was to patch one `.text` of the shipped cuBLAS
cubin and leave everything else (`.nv.info`, symbols, constant bank) as the vendor shipped it, so the only
variable is the instruction (`tests/sm80_patch_text.py`).

What happened, in order:

| step | result |
|---|---|
| container round-trip, unchanged | **byte-identical, 20/20** — the container is not the problem |
| vendor `.text`, zeroed 1 KB parameter block, launched on the 4060 | launch 0, sync **700 ILLEGAL_ADDRESS** — so the code really did execute and faulted on a null pointer |
| our `.text` = `EXIT` × 248, same container, same launch | launch 0, sync **715 LAUNCH_OUT_OF_RESOURCES** |
| the same substitution tried on **all 27 kernels** of the image | **0** reached a clean exit |

`715` for strictly *less* work is the informative part. These are warp-specialised kernels: they use barriers
and producer/consumer warp roles, and a warp that simply exits can leave a barrier that the rest of the block
is still waiting on, which the driver reports at the launch/resource level rather than as a fault. Patching the
code while keeping metadata that describes a warp-specialised, high-shared-memory kernel produces an
inconsistent kernel, and the driver's answer is honest.

**Conclusion for the roadmap:** the harness cannot come from a patched vendor kernel. It has to be **our own
minimal kernel**, which means writing a correct sm_80 `.nv.info` from measurement — the EIATTR records that
describe register count, block limits, barrier use and parameter layout. That is now A1a, and it is a smaller
job than it sounds because every record can be measured from the vendor kernels we already parse (the same way
`otxas` learned the sm_35 record set).

Two defects found in our own tooling while trying, both fixed:
* `tests/sm80_reserialize.py` executed its command line on *import*, so any tool importing it died inside the
  module instead of doing its own work. The CLI is now under `if __name__ == "__main__"`.
* the patch tool's `EXIT` constant was 17 bytes from a miscounted hex string; the assertion caught it before it
  could produce a misleading result.

## A1a unlocking: the `.nv.info` record grammar, measured

The harness needs our own kernel metadata, so the metadata format had to be read. It is a TLV whose header
meaning depends on its **first byte**:

```
header:  [0] fmt   [1] attr   [2..3] word
fmt 0x01 -> no payload at all                      (record is 4 bytes)
fmt 0x03 -> `word` IS the value                    (record is 4 bytes)   <-- not a length
fmt 0x04 -> `word` is a size, payload follows      (record is 4 + size bytes)
```

This was found the hard way. The obvious reading — "`word` is always a size" — dies four records into an
80-byte section, because `fmt 0x03` puts a *value* where a length would be (`EIATTR_REGCOUNT` = `0x01f8` read as
a 504-byte payload). With the grammar above:

**27 of 27 kernel `.nv.info` sections parse exactly to their end.** That is the population check, not a sample:
a wrong grammar virtually never lands byte-exactly on the end of every section.

A real attribute decoded from a warp-specialised xmma kernel:

| attr | fmt | value | reading |
|---|---|---|---|
| `0x04` MAX_THREADS | `0x04` | `{128, 0, 0}` | **max block = 128 threads** |
| `0x0a` KPARAM_INFO | `0x04` | `{5, 0x01f80160}` | parameter layout |
| `0x19` | `0x03` | `0x01f8` | 504 |
| `0x1b` REGCOUNT | `0x03` | `255` | register allocation |
| `0x1c` | `0x04` | `{0xe50, 0xe70}` | 3664 / 3696 |
| `0x04` MAX_THREADS | `0x04` | `{128}` | earlier refuses 256 with `INVALID_VALUE` — this is why |

That last row closes a loop opened in the same session: block 256 and 512 were refused with
`CUDA_ERROR_INVALID_VALUE` while 128 was accepted, and the attribute says exactly 128. A refusal that looked
like a mystery was the metadata talking.

`tests/nvinfo_decode.py` implements the grammar and `--all` prints the population check. The 715 for an
`EXIT`-only `.text` is still unexplained, and remains unexplained rather than guessed.
