# `spec/re/cubin-elf-format.md` — the cubin container, measured

**Artifact:** any `*.cubin` extracted from a CUDA library. Pinned examples:
`libcublasLt.so.11.5.2.43` → sm_35 `0x230523` (952 bytes, 5 sections) and sm_80 `0x500550`
(1 169 256 bytes, 117 sections).

**Why this file exists:** `otxas` (our cubin writer) was rejected with `CUDA_ERROR_INVALID_IMAGE` for a long
time, and the earlier notes blamed `EIATTR` payloads. That was wrong. Every field below was measured, and the
six that were wrong are listed with their before/after values.

## Method (no vendor tool)

`tests/fatbin_extract.py` scans a library for `\x7fELF`, keeps images whose `e_machine == 190` (`EM_CUDA`), and
cuts the image at `max(section ends, e_phoff + e_phnum * e_phentsize)`.

**Trap, and it is not obvious:** the program header table lies **after** the section data, so an image cut at
the end of the last section loses its phdrs. The first extraction attempt did exactly that and produced images
that looked truncated for no visible reason.

`tests/sm80_reserialize.py` then parses to a description and re-emits it; `tests/elfdump.py`-style dumping is
what produced the tables below.

## ELF header

| field | value | note |
|---|---|---|
| `EI_CLASS`, `EI_DATA` | 2, 1 | ELF64, little-endian |
| `EI_OSABI` | **51** | not 0 |
| `EI_ABIVERSION` | **7** | not 0 |
| `e_type` | 2 | `ET_EXEC`, not `ET_REL` |
| `e_machine` | 190 | `EM_CUDA` |
| `e_version` | **0x72** (114) | toolkit marker: 0x71 = 11.3, 0x72 = 11.4; **not** `EV_CURRENT` |
| `e_flags` | see below | encodes the SM |
| `e_phoff` / `e_phnum` | after the shdrs / **3** | a cubin with `e_phnum = 0` is refused |

### `e_flags` for an SM, measured on eight arches

| sm | e_flags | sm | e_flags |
|---|---|---|---|
| 35 | `0x230523` | 70 | `0x460546` |
| 50 | `0x320532` | 75 | `0x4b054b` |
| 60 | `0x3c053c` | 80 | `0x500550` |
| 61 | `0x3d053d` | 86 | `0x560556` |

All eight fit **`(sm << 16) | 0x0500 | sm`** with `sm` in decimal. `sm_89` is therefore `0x590059` —
*derived from the rule, not measured*, because CUDA 12+ keeps its cubins compressed and no plain sm_89 image is
reachable without a vendor tool. Say so wherever it is used.

## Section types and flags

| section | `sh_type` | `sh_flags` | other |
|---|---|---|---|
| `.shstrtab`, `.strtab` | 3 (`STRTAB`) | 0 | |
| `.symtab` | 2 (`SYMTAB`) | 0 | `sh_link` → `.strtab`, `sh_info` = first non-local index |
| `.nv.info` | **`0x70000000`** | 0 | module-level records |
| `.nv.info.<kernel>` | **`0x70000000`** | 0 | `sh_link` → `.symtab`, `sh_info` = kernel symbol index |
| `.nv.rel.action` | **`0x7000000b`** | 0 | `sh_entsize` 8 |
| `.nv.constant0.<kernel>` | 1 (`PROGBITS`) | `0x002` | `sh_addr = 0` |
| `.text.<kernel>` | 1 (`PROGBITS`) | **`0x100006`** | `sh_addralign` **128** |
| `.nv.shared.<kernel>` | 8 (`NOBITS`) | `0x003` | no file bytes |
| `.rel.*` | 9 (`REL`) | 0 | `sh_entsize` 16 |

Writing `sh_type = 0` (`SHT_NULL`) and `sh_name = 0` for every section — which is what we did — hands the
driver a section table with no named or typed content.

## Program headers (exactly three)

```
ph[0]  PT_PHDR (6)   flags R|X   p_offset = <the phdr table itself>   p_filesz = 3*56   p_align 8
ph[1]  PT_LOAD (1)   flags R|X   empty
ph[2]  PT_LOAD (1)   flags R|W   empty
```

## `sh_info` on the allocated sections (measured, and not obvious)

| section | `sh_info` | meaning |
|---|---|---|
| `.text.<kernel>` | `(register_count << 24) \| kernel_symbol_index` | vendor values: `0x1e000001`, `0x50000027`, `0x68000006`, `0xa8000053`, `0xff000057`. The high byte tracks each kernel's register usage — 30, 80, 104, 168, 255 — and the low 24 bits are its symbol index. Writing a bare symbol index gives the driver no register count. |
| `.nv.info.<kernel>`, `.nv.constant0.<kernel>`, `.nv.shared.<kernel>` | kernel symbol index | plain |

The `<< 24` field was found by tabulating all 27 kernels': a single kernel per register count is what shows the
high byte is per-kernel data and not an arch tag.

## Symbols

* section symbols: `STT_SECTION`, `st_shndx` = the section they describe;
* kernel symbol: `STT_FUNC`, `st_size` = `.text` size, and **`st_other = 0x10` on sm_70+** for
  `STO_CUDA_ENTRY`.

**The `0x8` trap:** Kepler uses `st_other = 0x8` for a CUDA entry. Searching an sm_80 cubin for `0x8` finds no
kernel symbols at all, and "no entry found" then reads like a broken image when the image is fine. This cost a
debugging round and is recorded so it costs no more.

## Evidence — what proves the tables

| check | result |
|---|---|
| `otxas` sm_35 image on a GT 710 (driver 470) | `cuModuleLoadData` 0 → `cuModuleGetFunction` 0 → `cuLaunchKernel` 0 → `cuCtxSynchronize` 0 |
| the same image on an RTX 4060 (sm_89) | `209 NO_BINARY_FOR_GPU` — correct, the code is Kepler |
| `tests/sm80_container_test.sh` round-trip | **20 of 20** cubins re-emitted byte-identically |
| the same, re-laid out at new offsets | 1 169 256 → 1 173 624 bytes, driver **loads it and resolves a kernel entry** |

The last two matter together: identical bytes alone would only prove we can copy a file.

## Refuted on the way

* "the fault is in the `EIATTR` payloads" — wrong; the ELF header and section table were the cause, and the
  `EIATTR` grammar is separate (`nvinfo-eiattr.md`).
* "`e_version` should be `EV_CURRENT` (1)" — no genuine cubin has that.
* "`.text` flags `0x006`" — short by the `0x100000` CUDA marker.

## Per-kernel section grouping (measured, and it is load-bearing)

Every kernel contributes a **quad** of sections that share a grouping value in `sh_info`:

| section | `sh_info` | verified how |
|---|---|---|
| `.nv.info.<kernel>` | **the `.text` section index** | vendor kernel's `.text` is section **63** and all three sibling sections carry `info = 0x3f = 63` |
| `.nv.constant0.<kernel>` | same | idem |
| `.nv.shared.<kernel>` | same | idem |
| `.text.<kernel>` | `(register_count << 24) \| kernel_symbol_index` | `0x2e000001` for a kernel with `NUM_REGS = 46` whose function symbol is index 1 |

The register-count field is **confirmed on hardware**: setting `.text` `sh_info` to `0x2e000003` makes the driver
report `cuFuncGetAttribute(NUM_REGS) = 46` and derive `MAX_THREADS_PER_BLOCK = 256` from it. So the high byte is
not metadata we can invent — the driver uses it to size the launch.

### The symbol order matters too

The vendor's symbol table puts the **kernel function symbol at index 1**, immediately after the null symbol, with
`st_other = 0x10` and `st_shndx` = its `.text` section. `.text`'s `sh_info` low 24 bits point at that index.

**The kernel symbol is `STB_LOCAL`, not global.** Measured: `sym[1] bind=0 type=2 other=0x10 shndx=63` — and the
whole symbol table is local, because `.symtab`'s `sh_info` is **103 of 104 symbols**, i.e. it points past the end.
Binding the kernel symbol `STB_GLOBAL` (the natural reading, and what this project did first) is not what the
vendor ships. Changing it does not by itself make the driver read our `.nv.info`, so this is filed as a
corrected field rather than a fix.

### Where our own module stands

`tests/sm80_minkernel.py` builds a module from these rules and reaches:

```
module load       0 SUCCESS
get function      0 SUCCESS
launch          701 LAUNCH_OUT_OF_RESOURCES
```

`701` is a real resource refusal, not a malformed image, and `cuFuncGetAttribute` reports nothing wrong
(`NUM_REGS 24`, `SHARED_SIZE_BYTES 0`, `LOCAL_SIZE_BYTES 0`, `CONST_SIZE_BYTES 0`). The vendor's equivalent
kernel reports `CONST_SIZE_BYTES = 256`, so **our constant bank is not being associated with the kernel** —
that is the live suspect, and it is measurable: the `0x0a`/`0x19` records in the kernel's `.nv.info` carry
`{cbank, offset}` pairs and are the obvious next candidate.

Switching the grouping to the `.text` section index — which is what the vendor does — currently breaks function
resolution in our module (`get function 200 INVALID_IMAGE`), so the tool keeps the loading configuration as its
default and exposes the experiment as a knob. That inconsistency is recorded as open rather than papered over.

### Correction: the error numbers were wrong in earlier notes

`spec/re/libcuda-errors.txt` (our own census) says **701 = LAUNCH_OUT_OF_RESOURCES** and
**715 = ILLEGAL_INSTRUCTION**. Earlier entries in this project described `715` as an out-of-resources error,
because a throwaway loader's error table had the same mistake; the conclusions drawn from it in `oc-0025`
about warp specialisation are therefore about an *illegal instruction*, not a resource limit. The name is
corrected here and in the tool; the earlier text is left in place and marked.

## The kernel `.nv.info` association — CONFIRMED by degrading a working image

The method that settled this: instead of building our module up until the driver honours its attributes, patch
one field in a **vendor image that already works** and watch whether the attributes are still honoured. Every
step is then decisive: the field either matters or it does not.

`tests/sm80_association_test.sh` asserts all four rows on hardware:

| what is patched in the vendor image | `MAX_THREADS_PER_BLOCK` | conclusion |
|---|---|---|
| nothing (baseline) | **128** | its metadata is honoured |
| its own `MAX_THREADS` record (`attr 0x05`) 128 → 64 | **64** | the `.nv.info` payload **is** read |
| `.nv.info` `sh_info` 63 → 62, 64, 9, 90 or 6 | **1024** (the default) | the pointer is the association key |
| `.nv.info` `sh_info` back to **63** (its `.text` section) | **128** | 63 is right because it is the `.text` index |

So: **`.nv.info.<kernel>.sh_info` must be the section index of that kernel's `.text.<kernel>` section.**

Two properties of this rule are worth more than the rule:

1. **A wrong value fails silently.** The module loads, the function resolves, and the attributes quietly become
   defaults — `1024` threads, `CONST_SIZE_BYTES 0`. Nothing returns an error. An implementation with the wrong
   pointer looks healthy and is wrong, which is why this needed a marker test rather than a smoke test.
2. **The siblings share it exactly.** A full-population check over all **27 of 27** kernels (R5) shows
   `.nv.info.<k>`, `.nv.constant0.<k>` and `.nv.shared.<k>` each carry **their kernel's `.text` section index** —
   63, 64, 65 … in file order. Only `.text` itself carries `(register_count << 24) | symbol_index`.

   **Refuted, kept:** an earlier entry here claimed the siblings carry a *symbol* index (`0x59` = 89), because a
   bin diff printed `89` next to a kernel whose `.text` is at 63. That 89 was a **different kernel's** `.text`
   index: the diff had paired section 62 (another kernel's `.nv.constant0`) with the kernel under test. The
   population check is what caught it, which is precisely why R5 exists — two points can always be paired wrongly.

### What else is load-critical, measured the same way

| field, on the vendor's `.nv.info.<kernel>` | effect of breaking it |
|---|---|
| section **name** (`.nv.info.<mangled>`) | module loads, but the kernel no longer resolves (`500 NOT_FOUND`) — **registration keys on this name** |
| `.nv.text.<kernel>` section name | module load fails `200 INVALID_IMAGE` — the pair is validated |
| `sh_link` (→ symtab) | no effect on attributes |
| `sh_flags`, `sh_type`, `sh_align` | no effect |

### The kernel's callable name

`cuModuleGetFunction` wants the mangled name **without** the `.text.` prefix. That is not a cosmetic detail: the
entry symbol in a vendor cubin is named `.text.<mangled>`, carries `STO_CUDA_ENTRY` and is sized to the whole
section, and the driver derives the callable name by stripping the prefix. Symbol 1 of the vendor cubin is such a
symbol, and `.text`'s `sh_info` low 24 bits point at it.

### Which records are actually required — a bisect, not a guess

The vendor's accepted kernel `.nv.info` is 80 bytes and nine records. Dropping **one record at a time** and
re-running the load gives:

| record omitted | `get function` | `MAX_THREADS_PER_BLOCK` |
|---|---|---|
| any of `0x37`, `0x35`, `0x0a`, `0x19`, `0x17`, `0x1b`, `0x1c`, `0x04` | 0 SUCCESS | **128** |
| **`0x05`** (MAX_THREADS) | 0 SUCCESS | **1024** (the default) |

So **only `0x05` is load-bearing**, and the minimum viable kernel record set is those 16 bytes. Everything else
in the vendor's 80 bytes is optional decoration.

### The cause of our `200 INVALID_IMAGE`: a record's wire FORM

With the minimal set, our module's metadata is honoured. With our previous 32-byte set it answered
`200 INVALID_IMAGE`. The difference is a **format mismatch on an optional record**: the vendor's `0x37` is
`fmt 0x04` with a 4-byte payload (`113`), while ours was emitted as `fmt 0x03` carrying the value in the header
word. An *optional* record does not have to be present — but if it is present in the wrong form, the image is
rejected outright. `tests/sm80_minkernel_test.sh` asserts both halves of this so the mistake cannot return.

### Where our own module stands now

```
tests/sm80_minkernel_test.sh
  PASS  our module resolves (get function 0)
  PASS  MAX_THREADS_PER_BLOCK = 128 read from OUR .nv.info (default would be 1024)
  PASS  launch still refused 701 LAUNCH_OUT_OF_RESOURCES (asserted, not hidden)
  PASS  our FULL record set is rejected 200 INVALID_IMAGE (the 0x37 wire form matters)
```

**The association problem is solved and the driver now reads our metadata.** Ruled out for the remaining `701`,
each by a run: register count (8 / 16 / 24 / 255), shared memory (present and absent), block size (1 / 32 / 64 /
128), `.text` size (16 / 32 / 128 / 256 bytes), the param-size records `0x0a`/`0x19`, the module-level
`0x11`/`0x12` pairs, the constant-bank/section-symbol pointer targets, an explicit `REGCOUNT` record, the
`.nv.rel.action` content (the section must exist — without it the load fails `200` — but a zeroed or minimal
header behaves identically), and every section *kind* the vendor has that we lack (`.debug_frame`,
`.rel.debug_frame`, `.nv.constant2.<k>`; none of them is launch-critical).

What remains is therefore not the metadata and not the instructions — our `EXIT` is proven to execute to
completion on this GPU inside a vendor container (`tests/sm80_exit_silicon_test.sh`) — but something a working
vendor kernel carries that a hand-built one does not. The next step is the **opposite direction**: build a
one-kernel container out of a vendor image by subtraction, until it stops launching.

What is left is what a launch needs beyond the metadata, and the sharpest clue is a comparison already measured:
placing our `EXIT` word into a **vendor** container launches (0) but synchronises `700 ILLEGAL_ADDRESS`, while
garbage words in the same place give `715 ILLEGAL_INSTRUCTION`. So our instruction word *executes* in their
container and the fault arises after it, which means a per-kernel runtime structure (a stack or local-memory
declaration, or the relocation block whose records reference the vendor's section numbering) is still missing
from ours.

## Earlier state, kept because it recorded the wrong guesses

### The kernel `.nv.info` association: measured state, and what is ruled out

Our module loads and resolves, but the driver behaves as if the kernel's `.nv.info.<entry>` section is not
there. The evidence is a marker test, not an argument:

| observation | what it rules out |
|---|---|
| `cuFuncGetAttribute(MAX_THREADS_PER_BLOCK)` = **1024** (the default) although the kernel `.nv.info` says `{128,1,1}` | the driver does not read our `EIATTR` 0x05 |
| adding the vendor's constant-bank records (`0x0a {5,0x160,0x1f8}` and `0x19 = 0x1f8`) changes **nothing**: `CONST_SIZE_BYTES` stays **0** where the vendor's kernel reports **256** | the driver does not read our kernel `.nv.info` at all, for any record |
| `NUM_REGS` **does** track `.text`'s `sh_info` high byte (24 → 46 → 255 as that byte changes) | the `.text` section header *is* read; only the attribute section is not |
| copying the vendor's kernel `.nv.info` byte for byte into our container changes nothing either | the problem is the **link between sections**, not the record contents |

So the remaining unknown is exactly one thing: **how the driver decides which `.nv.info.<name>` belongs to which
kernel.** Copying the vendor's records does not help, so it is not the payload; it is a header field or an
ordering property this project has not yet identified.

Ruled out so far, each by a run rather than by reasoning:

1. `sh_info` = kernel symbol index (our original choice) → module loads, attributes ignored.
2. `sh_info` = `.text` section index (what the vendor's own layout shows: `.text` at 63, siblings at `0x3f`) →
   `cuModuleGetFunction` returns `200 INVALID_IMAGE`.
3. symbol order matching the vendor (kernel function symbol at index 1, `st_other = 0x10`) → same as 1.
4. the payload: vendor's own `.nv.info` bytes → no effect.

The next experiment is a property this document does not answer, and it is written down as such rather than
guessed: the vendor's module `.nv.info` carries **27 records of attr `0x2f`**, one per kernel, of the form
`{.nv.shared section index, shared bytes}`. Our module carries exactly one such record. It is the only
structural difference left between a module whose attributes are honoured and one whose are not, so the
candidate to test is whether that table is what the driver walks in order to *find* each kernel's sections.

## A single-kernel module we assemble ourselves: loads, resolves, launches, syncs 0

`tests/sm80_extract_kernel.py` cuts one kernel's quad out of a vendor image and re-emits a complete cubin — our
own ELF header, section table, symbol table, filtered and rebased module `.nv.info`, relocation block and the
kernel sections. The driver accepts it end to end:

```
module load 0 SUCCESS   get function 0 SUCCESS   launch 0 SUCCESS   synchronize 0 SUCCESS
```

and writing **our** `EXIT` word into its entry slot keeps `sync 0`, so our instruction runs to completion inside a
module our tooling built (`tests/sm80_onekernel_test.sh`).

### Two bugs this found in our own builder

1. **`.nv.constant0.<k>.sh_info` defaulted to the symbol index.** The measured rule is that it carries its
   kernel's `.text` **section** index, like `.nv.info` and `.nv.shared`. With the wrong pointer the launch was
   refused `701 LAUNCH_OUT_OF_RESOURCES`; with the right one it proceeds to `launch 0`. This was the last field
   standing between our container and a launch.
2. **The padding instructions were byte-reversed** (see `sm80-sass-encoding.md`), which produced `715` for a
   module whose first instruction was valid.

### Resolved: the difference was the instruction, not the layout

The four layout differences listed below were tested one at a time by giving the builder a `--vendorlayout` mode
that reproduces them exactly — no null section, no `.nv.shared`, `.nv.rel.action` before the kernel `.nv.info`, a
larger module `.nv.info`. **None of them changed the result**; the module answered `715` in every layout.

The cause was the instruction. `0x7918`, which this project called `EXIT`, does not terminate a kernel — the
correction and the probe that found it are in `sm80-sass-encoding.md`. With the real terminator `0x794d`, our own
hand-built module runs in either layout:

```
module load 0 SUCCESS   get function 0 SUCCESS
MAX_THREADS_PER_BLOCK 128 (from our own .nv.info)   launch 0 SUCCESS   synchronize 0 SUCCESS
```

The layout table below is kept because it records what was tested and eliminated.

### What had been open (superseded, kept for the record)

Our hand-written section **layout** still answers `715` for the same instruction that runs inside the extracted
container. Every other candidate has been eliminated by a run — metadata pointers, record sets, register count,
shared memory, `.text` size (16 … 8192 bytes), block size, the relocation block's content, the entry symbol's
binding, and the instruction bytes themselves (identical in both).

The remaining differences are structural and few, which is why this is now a small job rather than a hunt:

| | extracted container (works) | hand-built (715) |
|---|---|---|
| section 0 | `.shstrtab` — **no null section** | null section present |
| `.nv.shared` | **absent** for this kernel | present, size 0 |
| section order | `shstrtab, strtab, symtab, .nv.info, .nv.rel.action, .nv.info.<k>, .nv.constant0.<k>, .text.<k>` | `.nv.rel.action` comes *after* `.nv.info.<k>` |
| module `.nv.info` | 24 bytes | 12 bytes |

The next step is to make the hand-built layout match that table exactly, one row at a time, each verified by
`tests/sm80_onekernel_test.sh` which already asserts both halves (works there, still open here).
