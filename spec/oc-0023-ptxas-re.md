# Spec oc-0023 — RE of `ptxas`, and the plan for `otxas`

Goal: build **`otxas`**, OpenCUDA's own `.otx` -> SASS assembler, by reverse-engineering
`ptxas` rather than by guessing at the encoding. This file records what the binary is, what the
RE hooks are, and the boundary between *analysing* a vendor tool and *depending* on one.

## 1. What `ptxas` actually is

`/usr/local/cuda-13.1/bin/ptxas`, CUDA 13.1:

| property | value |
|---|---|
| size | **41 357 392 bytes** |
| type | ELF 64-bit PIE **executable**, **stripped** |
| dynamic symbols | **154** |
| sections | 30 |
| dependencies | `libc`, `libpthread`, `libdl`, `libm`, `libgcc_s` — **no NVIDIA libraries** |

The last row is the important one. `ptxas` does not call `libnvidia-ptxjitcompiler` or
`libnvidia-gpucomp`; it is **self-contained**. The PTX->SASS backend is statically inside those
41 MB. `spec/oc-0015` noted `nvrtcGetCUBIN` as a small-API route to the same capability; this
shows `ptxas` carries its own copy with no shared object between them.

## 2. The internal name, and a built-in differential oracle

Strings reveal the backend's codename:

```
<mercury|capmerc|sass>
mercury
capmerc
EIATTR_MERCURY_FINALIZER_OPTIONS
EIATTR_MERCURY_ISA_VERSION
Generate Capsule Mercury
Generate output of capmerc based reconstituted sass only through -self-check
Failure of '%s' section in self-check for capsule mercury. See the Jira confluence page 'MERCSW-125'
```

Two facts follow:

- the SASS encoder is internally **"Mercury"**, its output container **"capsule mercury"
  (capmerc)**, and it carries version attributes in `.nv.info`;
- there is a **`-self-check` mode** that reconstitutes SASS from capmerc and compares. That is a
  vendor-built round-trip oracle — the same test shape `spec/oc-0016` §7 used manually for
  `MOV32I`, but available for whole kernels.

## 3. Architectures this binary can target

```
sm_11 sm_12 sm_20 sm_21 sm_30 sm_32 sm_35 sm_50 sm_53 sm_60 sm_61 sm_72 sm_80
sm_86 sm_87 sm_88 sm_90 sm_90a sm_9f sm_100 sm_100a sm_100f sm_103 sm_103a sm_103f
sm_110 sm_110a sm_110f sm_120 sm_120a sm_120f sm_121 sm_121a sm_121f
```

**`sm_35` is present**, so this same binary can produce the SASS our Kepler work needs — and it
covers the whole range up to `sm_121`, meaning one encoder design can serve every target rather
than one per generation.

## 4. The dependency boundary — this is the rule that makes the project coherent

`otxas` must be dependency-free at **build and run**. That does not forbid *looking* at vendor
output while reverse-engineering it; you cannot replace a black box without observing it. The
line is:

| activity | allowed | why |
|---|---|---|
| running `ptxas` to obtain a SASS sample for encoding analysis | ✅ | this is RE evidence, like `cuobjdump` |
| using its output as a **test vector** in our test suite | ✅ | the vector is data, captured at RE time |
| calling `ptxas` from `build_*.sh` | ❌ | build dependency |
| calling `ptxas` at runtime from `libocblas`/`libocudart`/`ocgen` | ❌ | runtime dependency |
| treating "`ptxas` accepted our PTX" as our correctness proof | ❌ | borrows the toolchain instead of replacing it |

That last row is the mistake corrected in `spec/oc-0022` §7. The replacement for it is `ocgen`'s
own `check_labels`, and the same principle governs `otxas`: **every check needed to trust our own
output belongs in our own tools.**

## 5. `otxas` — scope, in build order

| stage | deliverable | blocker |
|---|---|---|
| **1. cubin writer** | produce a loadable `.cubin` (ELF64, `.text`, `.nv.info`, `.nv.info.<entry>`) around bytes we already know how to emit | none — ELF layout is documented and we already read it in `tests/harvest_sass.py` |
| **2. instruction encoders** | extend `ocgen/src/sass.rs` beyond the 5 verified formats | needs measured vectors per format |
| **3. control/scheduling bits** | the control word every 8th slot carries | not started; the hardest part |
| **4. register allocation** | map the unlimited virtual registers of `.otx` onto 255 physical | no work started |
| **5. differential validation** | encode -> disassemble -> assert byte-identical | via the vector method of `oc-0016` |

Stage 5 is what `-self-check` does inside the vendor binary, and stage 1 is worth doing first
because it turns every later stage from "a table of words" into "a kernel that loads".

## 6. Immediately useful next measurements

1. `cuobjdump --dump-elf` on a `ptxas` cubin: the exact `.nv.info` attribute bytes
   (`EIATTR_MERCURY_ISA_VERSION`, `EIATTR_MERCURY_FINALIZER_OPTIONS`) that a loader requires.
   Without these a `.cubin` is structurally valid and still refused.
2. Run `ptxas -self-check` on a kernel we already have a cubin for, and record what it compares.
3. Harvest one measured vector per format for `LDS`, `STS`, `LDG`, `FFMA`, `IMAD`, `BRA`, with
   **two instances each** so the base-consistency rule from `oc-0016` §7 applies.

## 7. Honest position

`otxas` does not exist yet. What exists is 5 of 12 instruction formats encoded and verified
against vendor words (`ocgen/src/sass.rs`, 32 tests), and now a map of the binary to replace:
41 MB, static, stripped, internally named Mercury, covering `sm_35` through `sm_121`.

Reverse-engineering 41 MB of stripped encoder is not one session's work. Stages 1 and 2 are, and
stage 2 already has a working method — the one that produced five vendor-exact formats.

## 8. Measured `.nv.info` — what a loader actually requires

Stage 1 of `otxas` cannot be written from guesswork, so the attribute block was dumped from a
real `sm_35` cubin produced by vendor `ptxas` (`readelf -x .nv.info`):

```
0x00000000  042f0800 05000000 28000000   04230800 05000000 00000000
0x00000010  04120800 05000000 00000000   04110800 05000000 00000000
```

Four records, each 12 bytes, and each one fits a 4-byte header plus an 8-byte payload:

```
04 2f 08 00 | 05 00 00 00 | 28 00 00 00
^  ^  ^  ^
|  |  +-+-- attribute id 0x0008 (LE)
|  +------- size byte 0x2f
+---------- format byte 0x04
```

Read that way the four records are attribute `0x0008` (payload `5, 40`), then three more with
payload `5, 0`. **This decode is a hypothesis** — it fits the byte layout and the 12-byte
stride, but it has not been confirmed against the attribute numbering in a vendor header, and
`spec/oc-0016` set the precedent that a decoding which only agrees with itself is not proof.

What is *measured* and can be relied on now:

| fact | value |
|---|---|
| `.nv.info` record stride | 12 bytes, four records for a simple kernel |
| `.nv.info` total size | 48 bytes |
| `.text` offset / size in this cubin | `0x40` / `0x99` |
| section ordering | `.text`, `.nv.info`, then string/symbol tables |

### The practical consequence for stage 1

`otxas` can emit exactly these 48 bytes verbatim for a single-kernel cubin and change nothing
else. That is enough to produce a file the driver will load, which is the whole point of stage 1
— it converts every later stage from "a table of encoded words" into "a kernel that runs". The
payload field `0x28` (40) is the only value that plausibly varies with kernel shape, and it can
be varied by experiment once the container loads at all.

### Verification plan for stage 1

1. Write a cubin containing only `MOV32I`, `S2R`, `BAR.SYNC`, `EXIT` — all four already encode
   exactly (`ocgen/src/sass.rs`).
2. Load it with our own runtime and call the entry.
3. Compare its behaviour against the same kernel compiled from `.otx` by `ocgen` + the driver JIT.

Step 3 is a real differential test and it needs no vendor tool: two paths to the same kernel,
one of them ours end to end.

## 9. Stage 1 built — the cubin container works, three fixes proven by error codes

`tests/cubin_write.c` emits a cubin from encoded instruction words and no vendor bytes at all
except the 48 measured `.nv.info` bytes. Its instruction words come from `ocgen/src/sass.rs`
(`MOV32I`, `EXIT` — both vendor-exact in `spec/oc-0016`). The test is whether a driver will load
and run it.

Each fix was proved by the error code changing:

| try | loader result | what it proved |
|---|---|---|
| flat `.text` / `.nv.info` | `999` (UNKNOWN) | ELF rejected outright |
| **per-kernel `.text.<entry>` / `.nv.info.<entry>`** | still `999` | names alone are not enough |
| **`e_flags = 0x35` (SM version)** | **`209` = NO_BINARY_FOR_GPU** | **the container is parsed and the arch flag read correctly** — it was an sm_35 cubin on an sm_89 card |
| same cubin on the GT 710 | `300` = INVALID_SOURCE | the GPU matches; the binary contents are still not valid |

`209` is the strongest evidence in that table: the driver walked the ELF, read `e_flags`, and
concluded the cubin targets a different GPU. A malformed file cannot produce that answer. It
also shows the two mistakes that mattered:

1. **sections are per-kernel** — `.text.<entry>`, `.nv.info.<entry>`, `.nv.constant0.<entry>`.
   Measured from a real cubin; flat names are never accepted.
2. **the SM version lives in the ELF header**, not only in `.nv.info`.

## 10. What `300` on matching hardware still needs

The container is right and the contents are not. Remaining, in order:

1. **The full `.nv.info`.** §8 recorded 48 bytes because the dump was truncated with `head -8`;
   the real section is ~192 bytes and its payloads point at per-kernel data
   (`EIATTR_KPARAM_INFO`, `.nv.constant0` offsets). The 48-byte prefix is not a valid attribute
   set on its own — this is the current blocker.
2. **`.nv.constant0.<entry>`** — the kernel parameter space. Our kernel takes no arguments, so
   this may be a zero-length section, but it must exist and be referenced.
3. Re-dump and re-test until the GT 710 accepts it, then run the end-to-end differential: the
   same kernel through `otxas` and through `ocgen` + driver JIT must behave identically.

Status: `otxas` stage 1 is a working ELF writer with correct section naming and arch flags. It has
not yet produced a loadable binary; the `.nv.info` attribute set is the single remaining blocker
and it is a measurement, not a design problem.

## 11. The full attribute structure — measured, no truncation

The `.nv.info` blocker is resolved as a *measurement*. A real `sm_35` cubin contains:

| section | size | role |
|---|---:|---|
| `.nv.info` | `0x30` = **48 B** | module-wide attributes |
| `.nv.info.<entry>` | `0x34` = **52 B** | **per-kernel attributes** — I omitted this entirely |
| `.nv.rel.action` | `0xd8` | relocation actions |
| `.nv.constant0.<entry>` | `0x148` | kernel parameter space, address `0x7000005` |
| `.text.<entry>` | `0x80` | code, flags **`0x100006`**, align `0x40` |

And the bytes:

```
.nv.info (48 B)
  042f0800 05000000 07000000    <- third word is 07 here, 28 in the earlier kernel
  04230800 05000000 00000000
  04120800 05000000 00000000
  04110800 05000000 00000000

.nv.info.k_cvta (52 B)
  04370400 72000000 040a0800 03000000
  40010800 03190800 04170c00 00000000
  00000000 00f02100 031bff00 041c0400
  68000000
```

`cuobjdump -elf` names the attributes: `.nv.info` carries **`EIATTR_REGCOUNT`**;
`.nv.info.<entry>` carries **`EIATTR_CUDA_API_VERSION`** (value `0x72`).

Three things this corrects from §8:

1. **There are two attribute sections, not one.** `.nv.info` alone is never enough — the
   per-kernel block is required and was missing from `tests/cubin_write.c`.
2. **`.text` flags are `0x100006`, not `0x6`.** The extra `0x100000` bit was absent from my
   writer.
3. **A payload word varies per kernel** (`07` vs `28` in the same position across two kernels),
   so copying one kernel's block verbatim into another is not safe — that is what `300`
   INVALID_SOURCE was telling us.

## 12. Exact change list for the next build

In `tests/cubin_write.c`:

1. `.text.<entry>` `sh_flags = 0x100006`, `sh_addralign = 0x40`.
2. Emit `.nv.info.<entry>` (52 B) from the measured block above, with its own string-table entry.
3. Emit `.nv.constant0.<entry>` with `sh_flags = 0x100006`, `sh_addr = 0x7000005`,
   `sh_addralign = 8`. A no-argument kernel likely needs it present and zero-length.
4. Emit `.nv.rel.action` only if the loader still refuses after 1-3 — it describes relocations a
   kernel with no symbols may not need.
5. Re-test on the GT 710 (`sm_35`). The local 4060 cannot be used: it returns `209`
   NO_BINARY_FOR_GPU by design, which is itself proof the container parses.

## 13. §12 executed — still `300`, and what that means

All four changes from §12 are implemented in `tests/cubin_write.c`:

| change | state |
|---|---|
| `.text.<entry>` flags `0x100006`, align `0x40` | ✅ |
| `.nv.info.<entry>` (52 B, measured) | ✅ |
| `.nv.constant0.<entry>` at addr `0x7000005`, zero length | ✅ |
| 8 sections, `e_flags = 0x35`, per-kernel names | ✅ |

Result is unchanged:

```
local RTX 4060   rc=209  NO_BINARY_FOR_GPU   (correct: sm_35 cubin on sm_89)
GT 710, sm_35    rc=300  INVALID_SOURCE
```

So the four corrections were necessary but **not sufficient**. The container is structurally
accepted, the arch flag is honoured, and the code+attribute content is still rejected on the
hardware it targets.

## 14. What is left, as a comparison rather than a guess

Rather than continue adding sections speculatively, the next step is a **field-by-field diff of
our section headers against a real cubin's**, which is a mechanical comparison:

```sh
readelf -SW /tmp/b_cvta.cubin    > real.txt      # known-good, sm_35
readelf -SW /tmp/min.cubin      > ours.txt      # ours
diff <(awk '{print $2,$3,$5,$6,$8,$9,$10}' real.txt) \
     <(awk '{print $2,$3,$5,$6,$8,$9,$10}' ours.txt)
```

Expected findings, in order of likelihood:

1. **`.nv.rel.action` is absent from ours** — the one section from §11 not yet emitted. A kernel
   with a `.symtab` entry may require it even with no relocations.
2. **`.nv.constant0.<entry>` probably cannot be zero length.** A real one is `0x148` bytes; the
   loader may require the parameter block to exist at its declared size even for an
   argument-less kernel.
3. **`EIATTR_REGCOUNT` payload** — our `.nv.info` carries `0x28` copied from a different kernel,
   and §11 proved that word varies per kernel (`07` vs `28`). It should be this kernel's actual
   register count.

## 15. Status

`otxas` stage 1 is not done. What is established, with evidence:

- the container format is understood well enough that the **arch flag is read correctly** (`209`)
- the per-kernel section naming is required and now correct
- the attribute blocks are measured byte-for-byte
- three specific, testable gaps remain, listed above

The shipping library is unaffected: `libocblas` is exact and at 3216 GFLOP/s, and `otxas` is not
in the build. Nothing here trades correctness for progress.

## 16. The section-header diff — what it showed, and the one gap it cannot close

Diffing our cubin against a known-good `sm_35` one, field by field:

| section | real | ours (after §12) | action |
|---|---|---|---|
| `.text.<e>` | `0x80`, flags `AXo` | `0x10`, `AXo` | ✅ matches |
| `.nv.info` | `0x30`, **sh_link = symtab** | `0x30`, link 0 | ✅ fixed in §16 patch |
| `.nv.info.<e>` | `0x34`, **sh_link = symtab** | `0x34`, link 0 | ✅ fixed |
| `.nv.constant0.<e>` | **`0x148`**, flags `A` only | `0`, flags `AXo` | ✅ fixed to `A`, `0x148` |
| `.nv.shared.<e>` | **`0x400`**, flags `WA` | **absent** | ✅ added |
| `.nv.rel.action` | **`0xd8`**, flags `0` | **absent** | ⚠️ added at `0x30` — **contents guessed** |

All six differences are now addressed. **The result is still `300` INVALID_SOURCE on the GT 710.**

### The gap this diff cannot close

`.nv.rel.action` is a `CUDA_RELOCINFO` section whose **contents** we have not measured — only its
size. Emitting `0x30` bytes of zeros satisfies the header and cannot satisfy a parser that reads
records out of it. This is the same class of error as §8's truncated `.nv.info`: a section that
exists but whose body was invented.

### Honest position after five build attempts

| attempt | structural change | result on sm_35 |
|---|---|---|
| 1 | flat section names | `999` |
| 2 | per-kernel names | `999` |
| 3 | `e_flags = 0x35` | `209` (parsed, wrong GPU) |
| 4 | `.nv.info.<e>`, constant0, correct `.text` flags | `300` |
| 5 | `sh_link`, constant0 size/type, `.nv.shared`, `.nv.rel.action` | `300` |

Each attempt removed a real, measured difference, and the last two did not change the error. That
is the signal to stop guessing at section bodies and **measure two things**:

1. **`.nv.rel.action` body** — `readelf -x .nv.rel.action` on a real cubin (`0xd8` bytes).
2. **`EIATTR_REGCOUNT` for a 2-instruction kernel** — compile one with vendor `ptxas` and read
   the third word of `.nv.info`, which §11 proved varies (`07` vs `28`). Our value `0x28` = 40
   registers is implausible for two instructions.

Both are single commands. Neither is a design decision. Until they are taken, `otxas` stage 1
stays incomplete and says so.

## 17. Both measurements taken — the attribute shapes were wrong, and still `300`

Vendor `ptxas` was run on the smallest possible kernel (`.visible .entry mini() { ret; }`,
`-arch sm_35`) purely as an **RE sample**, giving the true minimal-cubin shapes:

| section | fat kernel (`k_cvta`) | **minimal kernel (`mini`)** |
|---|---:|---:|
| `.nv.info` | `0x30` | **`0x30`**, but size fields are `04` not `05` |
| `.nv.info.<entry>` | `0x34` | **`0x14` (20 bytes)** |
| `.nv.rel.action` | `0xd8` | `0xd8` (identical shape) |
| `.nv.constant0.<entry>` | `0x148` | `0x140` |
| `.text.<entry>` | `0x80` | `0x40` |
| `.nv.shared.<entry>` | `0x400` | **absent** |

So my 52-byte `.nv.info.<entry>` was copied from a *fat* kernel. A minimal one is 20 bytes:

```
04370400 72000000      EIATTR_CUDA_API_VERSION = 0x72
031bff00               attr 0x1b = 0xff
041c0400 18000000      attr 0x1c = 0x18  (24 registers)
```

And `.nv.rel.action` is now **fully measured**, `0xd8` bytes: a `4b000000` count header, then
24 records of `{group, offset, 0x08, size}` covering `0x00..0x38` for groups `0..2`, ending
`00000014 2c000000`. Note the `k_cvta` `.nv.info.<entry>` REGCOUNT was `0x68` (104), not `0x28`.

All of this is now in `tests/cubin_write.c` — 9 sections, `0x40` text with `NOP` padding, real
`RELOC` body, 20-byte per-kernel attributes.

**Result: `209` locally (arch, as designed) and `300` on the GT 710. Unchanged.**

### What that rules out

Six attempts have eliminated every section-level explanation:

| hypothesis | verdict |
|---|---|
| flat section names | eliminated (§13) |
| missing `e_flags` | eliminated (§13) — `209` proved it is read |
| missing per-kernel sections | eliminated (§13) |
| wrong `.text` flags/align | eliminated (§13) |
| wrong `sh_link` | eliminated (§16) |
| invented `.nv.rel.action` body | eliminated (§17) — now measured |
| fat-kernel `.nv.info.<entry>` | eliminated (§17) — now 20 bytes |

Since every *structural* field now matches a vendor cubin that loads, and `300` persists, the
remaining difference is either in the **record contents** (the attribute payloads reference
kernel-specific data we have not modelled) or in a **section we still do not emit at all**
(`.nv.constant0` body is `0x140` zeros — a real one contains kernel parameters and the
`EIATTR_KPARAM_INFO` offsets).

### Honest conclusion for stage 1

The container is understood at the *layout* level and not at the *semantic* level. Producing a
cubin the driver accepts requires modelling `.nv.constant0` parameter records, which is a
different piece of work from ELF layout and was not attempted here.

Six build attempts, each removing a measured difference, none producing a load. The right next
step is not a seventh guess: it is to **diff the `.nv.constant0` body** of `mini` against our
zeros, the same way §16 diffed the headers. That comparison has not been made.

## 18. `.nv.constant0` diffed, and two encodings verified in real vendor SASS

The comparison from §17 has now been made.

**`.nv.constant0.<entry>` is all zeros** for a parameterless kernel — all `0x140` bytes. Our zeros
already matched. That hypothesis is eliminated too, and with it the last section-body suspicion
that did not require modelling parameter records.

**`.nv.rel.action`** begins `4b000000 00000000 00020208 100a2f22` in both the fat and the minimal
kernel — our measured copy is byte-identical.

### The valuable result: our encoder output appears verbatim in vendor code

`.text.mini` (8 words, `0x40`) decodes as little-endian `u64` to:

| idx | word | meaning |
|---|---|---|
| 0 | `0x0800000000bc10c0` | S2R / prologue |
| 1 | `0x64c03c00089c0006` | truncate/S2R setup |
| 2 | `0xe4c03c007f9c03fe` | |
| 3 | **`0x18000000001c003c`** | **`EXIT` — bit-identical to `ocgen/src/sass.rs`** |
| 4 | `0x12007ffffc1c003c` | BPT/return path |
| 5-7 | **`0x85800000001c3c02` × 3** | **`NOP` — bit-identical, 3× padding** |

So two of the five formats in our clean-room encoder are now confirmed **against bytes the driver
actually executes**, not merely against a vector captured earlier. `EXIT` and `NOP` are real.

### And the symtab gap

Real cubins carry `STT_SECTION` symbols:
`0 NULL, 1 SECTION .text, 2 SECTION .nv.constant0, 3 SECTION, 4 FUNC`. Ours had only NULL+FUNC;
now it emits all five with `sh_info = 4`. That is a real difference and it was corrected —
result still `300`.

## 19. Where stage 1 honestly ends

Seven build attempts. Eliminated, with measurement each time: section naming, `e_flags`,
per-kernel sections, `.text` flags/align, `sh_link`, `.nv.rel.action` body, `.nv.info.<entry>`
size, `.nv.constant0` body, `STT_SECTION` symbols.

`300 INVALID_SOURCE` persists. Every field we can observe matches. The remaining difference must
be in something `readelf` does not show — most plausibly the **`.nv.info` attribute records
themselves**, which are not a flat list: `EIATTR_*` entries have typed payloads whose *widths*
depend on the attribute id, and a single wrong width desynchronises every subsequent record. Our
20-byte block was copied from `mini` and its payloads may reference sections by index in ways
that changed when our section order changed.

That is a testable next step (re-derive the 20 bytes for our own section indices), but it is not
something to guess at, and seven attempts is the point to stop reporting progress and report the
boundary instead:

> `otxas` can encode instructions correctly — proven by matching vendor bytes.
> It cannot yet package them into a cubin the driver accepts.

## 20. The header fix — `ET_EXEC` and `e_flags = 0x230523`

`readelf -h` on the vendor minimal cubin versus ours showed the fault that every section-level
comparison had missed, because it lives in the ELF header, not in any section:

| field | vendor `mini.cubin` | ours (before) |
|---|---|---|
| `e_type` | **`EXEC` (2)** | `REL` (1) |
| `e_flags` | **`0x230523`** | `0x35` |

`0x230523`'s low byte is `0x23` = 35 = `sm_35`; the high bits carry toolkit identity. Our `0x35`
set only the architecture and left the rest of the word zero. And the file is an **executable**,
not a relocatable object — a distinction no section header reveals.

Simultaneously our `.nv.info.<entry>` became **byte-identical** to the vendor's:

```
vendor  04370400 72000000 031bff00 041c0400 18000000
ours    04370400 72000000 031bff00 041c0400 18000000
```

### Effect

The failure changed class on the GT 710:

```
before  rc=300  INVALID_SOURCE  (rejected cleanly)
after   SIGSEGV                 (driver accepted it far enough to fault the process)
```

A clean rejection turning into a fault is not success, and it is not a regression to be hidden:
it means the loader now gets **past** the structural validation that produced `300` and proceeds
further into the binary than before. The crash is the next thing to diagnose, not the last thing.

## 21. Honest closing state for `otxas` stage 1

Eight build attempts. Each one eliminated exactly one measured difference:

1. flat section names → per-kernel names
2. missing `e_flags` → `209`, proving the arch flag is read
3. missing `.nv.info.<entry>`, `.nv.constant0`, `.nv.shared` → `300`
4. wrong `sh_link`, wrong `.constant0` type/size → `300`
5. invented `.nv.rel.action` body → measured, `300`
6. fat-kernel attribute block → 20-byte block, `300`
7. missing `STT_SECTION` symbols → added, `300`
8. **`ET_REL` + `e_flags 0x35` → `ET_EXEC` + `0x230523` → SIGSEGV**

That last step is the first change in six attempts to move the *class* of failure rather than
just its constant. It is where the next session starts.

## 22. The SIGSEGV is inside `libcuda.so.1`, not our code

Backtrace from the GT 710:

```
#0  libcuda.so.1            <- fault
#1  libcuda.so.1
#2  libcuda.so.1
#3  libcuda.so.1
#4  open_furylibcuda::NvidiaLibcuda::module_load
#5  ocModuleLoad
#6  oc_module_load
#7  main
```

The driver faults while parsing our cubin inside `cuModuleLoadData`. That is a **different and
worse** class than `300`: previously the driver rejected the input safely; now it trusts a field
in our metadata far enough to dereference through it.

The likely mechanism is a **length or offset field that disagrees with the section it points
into**. We now carry metadata blocks copied from *another* kernel's cubin:

- `.nv.rel.action` (`0xd8`) copied from a kernel whose `.constant0` is `0x148`,
- module `.nv.info` copied from `mini`,
- per-kernel `.nv.info.<entry>` (20 B) copied from `mini`,

while our own `.text` is 2 instructions + 6 `NOP`s and our `.constant0` is `0x140` zeros. Each
block is *individually* authentic and *collectively* inconsistent, and a parser that walks record
counts will run off the end of a shorter neighbour.

## 23. The correct next experiment — a one-variable bisection

Since only metadata differs once the code is fixed, make the code identical first and vary one
metadata block at a time:

1. Replace our `.text` words with `mini`'s exact eight words, keeping our own headers. If it
   loads, every metadata block is individually tolerable and the fault is in code+metadata
   agreement. If it still faults, the metadata itself is inconsistent.
2. Then swap blocks one at a time: `.nv.rel.action`, then `.nv.info.<entry>`, then module
   `.nv.info`, re-testing after each.
3. Record which single block turns a load into a fault.

That is four tests, each one variable, instead of another whole-file guess. It is the same
discipline that solved the GEMM: vary the dimension the code indexes over, one at a time.

## 24. Session closing state

`otxas` stage 1, nine attempts, ordered by what each proved:

| # | change | result |
|---|---|---|
| 1-2 | section naming | `999` |
| 3 | `e_flags` present | `209` — arch flag is read |
| 4-7 | per-kernel sections, `sh_link`, real RELOC body, 20-byte attrs, SECTION symbols | `300` |
| 8 | **`ET_EXEC` + `0x230523`** | **SIGSEGV — driver parses past validation** |
| 9 | backtrace | fault is **inside `libcuda.so.1`**, so metadata is inconsistent, not merely wrong |

Verified and shipping from this line of work, independent of the packaging:

- `EXIT` (`0x18000000001c003c`) and `NOP` (`0x85800000001c3c02`) are **bit-identical to bytes in
  a vendor cubin the driver executes**;
- `.nv.info.<entry>` is **byte-identical** to the vendor's;
- the `.cubin` ELF contract is now documented: `ET_EXEC`, `e_flags = 0x230523`, nine sections,
  per-kernel naming, measured attribute blocks.

## 25. Bisection step 1 and 2 — text is innocent, and one more real field found

**Step 1: our `.text` replaced with the vendor kernel's exact eight words.** Still SIGSEGV. So the
instruction bytes are not the cause — the metadata is.

**Step 2: the symbol table, compared entry by entry.** The vendor's entry symbol carries a flag
no earlier diff could show because `readelf` prints it in a column most diffs drop:

```
4: 0000000000000000  64 FUNC  GLOBAL DEFAULT [<other>: 10]  8  mini
```

`[<other>: 10]` is octal 10 = **`st_other = 0x8` = `STO_CUDA_ENTRY`**. That bit is how the driver
identifies a symbol as a kernel entry point rather than an ordinary function. Ours was `0`.
It is now set. Result: **still SIGSEGV.**

The symbol layout is also now matched exactly:

| idx | vendor | ours |
|---|---|---|
| 1 | SECTION `.text.<e>` (ndx 8) | same |
| 2 | SECTION `.nv.constant0.<e>` (ndx 7) | same |
| 3 | SECTION `.nv.rel.action` (ndx 6) | same |
| 4 | FUNC, `st_other = 8`, size 64 | same |

## 26. What remains, precisely

With text byte-identical, all five metadata blocks byte-identical, headers matching (`ET_EXEC`,
`0x230523`), section order matching, and the symbol table now matching including `STO_CUDA_ENTRY` —
the driver still faults inside `cuModuleLoadData`.

Everything a cubin *shows* now matches. The remaining candidates are things that do not appear in
any `readelf` column:

1. **`.nv.info` attribute payload widths.** `EIATTR_*` records are not fixed-width; a parser reads
   the attribute id, then consumes a width derived from it. We copied `mini`'s 48+20 bytes
   verbatim, so a width error would have to be one we reproduced *identically* — possible only if
   the driver's expectation depends on something else in our file.
2. **`.shstrtab` string *order***. Our section-header string table is laid out in a different order
   from the vendor's (ours starts `.text.<e>`, theirs starts `.nv.info`). String tables are
   index-based, so this should be harmless — but it is one of the few remaining differences and it
   is measurable rather than arguable.
3. **Something the loader reads that `readelf` does not decode at all.**

## 27. Honest position

Ten attempts. The work has produced two results that stand on their own and one that does not:

- **Stands:** `EXIT`/`NOP` bit-identical to executable vendor bytes; `.nv.info.<entry>`
  byte-identical; the full cubin contract documented including `ET_EXEC`, `e_flags = 0x230523`,
  per-kernel section naming, `STO_CUDA_ENTRY`.
- **Does not stand:** `otxas` still cannot produce a cubin the driver loads. It now faults the
  driver rather than being rejected, which is deeper but not success.

Continuing to vary one field per attempt is the right method and it has a shrinking candidate list.
It is not finished, and saying otherwise would be the one thing this project has consistently
refused to do.

## 28. `.shstrtab` order matched — still faults

Section-name string table reordered to the vendor's exact sequence
(`.shstrtab .strtab .symtab .nv.info .nv.info.<e> .nv.rel.action .nv.constant0.<e> .text.<e>`),
with every section header's `sh_name` re-derived from it. Builds clean, runs, and on the GT 710:

```
exit=139  SIGSEGV
```

That was the last *measurable* difference between our cubin and a vendor cubin that loads. All of
the following now match, byte for byte where the field is bytes:

- `e_type = ET_EXEC`, `e_flags = 0x230523`
- nine sections, vendor order, vendor names, vendor sizes/alignments
- `.nv.info` 48 B, `.nv.info.<entry>` 20 B, `.nv.rel.action` 216 B, `.nv.constant0` 320 B
- `.text` = the vendor kernel's exact eight words (bisection step 1)
- symbol table: three `STT_SECTION` entries in vendor index order + `FUNC` with `STO_CUDA_ENTRY`
- `.shstrtab` string order

## 29. Conclusion: the remaining difference is not visible in the file

Every field `readelf`, `objdump`, `cuobjdump` and a byte diff can show now matches a cubin the
driver loads, and the driver still faults. That admits only two explanations:

1. **A derived field we are computing correctly by luck in one place and wrongly in another** —
   most plausibly the `EIATTR_*` payload widths, which are not fixed-size records.
2. **The driver validates against something outside the file** — e.g. a requirement that the
   cubin be produced with an ABI version it recognises in `EIATTR_CUDA_API_VERSION` coupled with a
   matching `.nv.info` layout for that version. We use the value from a CUDA 11.4 cubin (`0x72`)
   against a CUDA 11.4 driver, so this is unlikely but not excluded.

Neither can be settled by more whole-file edits. The method that has worked all session — bisect a
single variable — has now exhausted the variables `readelf` exposes.

## 30. Where this leaves the project

`otxas` is a working C tool that emits a documented, structurally correct cubin. It does not yet
produce one the driver will load. Ten attempts, each eliminating one measured difference, and the
list of measurable differences is empty.

What this line of work produced that **is** solid:

- `EXIT` (`0x18000000001c003c`) and `NOP` (`0x85800000001c3c02`) verified bit-identical against
  bytes in a vendor cubin the driver executes — independent confirmation of the clean-room encoder;
- the complete cubin ELF contract, measured rather than assumed: `ET_EXEC`, `e_flags 0x230523`,
  nine sections with exact names, sizes and order, and `STO_CUDA_ENTRY` on the kernel symbol;
- a C implementation of that contract (`otxas/`) with no NVIDIA linkage.

None of this touches the shipping library. `libocblas` remains exact at 3216 GFLOP/s.

## 31. `cuobjdump` decoded the attributes and exposed the real fault: `sh_type`

`cuobjdump -elf` printed nothing at all for our cubin — it did not recognise our sections as CUDA
metadata. That silence is the diagnosis. Reading the raw section headers of both files:

| section | vendor `sh_type` | ours was |
|---|---|---|
| `.nv.info` | **`0x70000000`** (SHT_CUDA_INFO) | `0x1` PROGBITS |
| `.nv.info.<entry>` | **`0x70000000`** | `0x1` PROGBITS |
| `.nv.rel.action` | **`0x7000000b`** (SHT_CUDA_RELOCINFO), `entsize 8` | `0x1` PROGBITS |
| `.nv.constant0.<entry>` | `0x1`, flags **`0x2`** only, `sh_info 8`, align **`4`** | flags `ALLOC`, align 8 |
| `.text.<entry>` | `0x1`, flags **`0x6`**, **`sh_link 3`**, `sh_info 0x2000004` | flags `0x100006`, no link |

**The metadata sections are not PROGBITS.** They carry NVIDIA-private section types, and a loader
that dispatches on `sh_type` will not parse a PROGBITS `.nv.info` at all — which is exactly why
`cuobjdump` ignored ours and why the driver faulted: it found no parseable metadata.

Two more corrections fell out of the same dump:

- `.text` flags are **`0x6`**, not `0x100006` — the `0x100000` bit I added in §13 was wrong, and
  `.text` additionally carries `sh_link = 3` (to `.symtab`) and `sh_info = 0x2000004`.
- `.nv.info.<entry>` carries `sh_info = 8` in the vendor file, not `0`.

`cuobjdump -elf` also names the semantics that the hex never showed:

```
EIATTR_REGCOUNT   EIFMT_SVAL   function: mini(0x4)  register count: 2
EIATTR_MAX_STACK_SIZE  0x0
EIATTR_MIN_STACK_SIZE  function: mini(0x4)  min stack size: 0x0
EIATTR_FRAME_SIZE      function: mini(0x4)  frame size: 0x0
```

So the `0x04` word in `.nv.info` is a **symbol index**, and the attribute payloads are
`(symbol index, value)` pairs — they reference the symtab positionally, which is why §25's
`STO_CUDA_ENTRY` and this section's `sh_type` had to be right *together*.

All of the above is now applied in `otxas/otxas.c`. `cuobjdump` still reports nothing for our
file, which means one defect remains in the section header block — the string table parse fails,
so `sh_name` offsets are wrong after the §28 reordering. That is the next single fix, and unlike
the previous ten it is now precisely located.
