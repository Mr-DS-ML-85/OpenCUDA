# OpenCUDA — roadmap to the full NVIDIA CUDA and software ecosystem

**Read this first after any context loss.** It is the durable plan: what is done, what is next, in what order,
and what would have to be true for each step to count as finished. `STATUS.md` says what works today;
this file says what to do next and why in that order.

Last updated: step 3 of the sm_80 encoder campaign (see §Current state).

---

## How to use this document

1. Read §Rules — they are non-negotiable and are the reason the project is credible.
2. Read §Current state — never rebuild something listed as done, never trust something listed as unproven.
3. Pick the **lowest-numbered unfinished step whose dependencies are met**. Steps are ordered by dependency,
   not by taste.
4. Every step has a **gate**: a command whose failure is unambiguous. A step is not done because code was
   written; it is done when its gate passes and is committed.
5. Update `STATUS.md` and this file when a gate passes or a claim is refuted. **Retractions stay in the file.**

---


## Completion ledger — what is done, what is not, and why

Read this before claiming anything about the project. A ✓ means a gate passes on hardware and is in CI. A ✗ means
no gate exists, and no claim is made. Nothing here is aspirational.

### Layer by layer

| phase | step | state | gate |
|---|---|---|---|
| A | A1a our own sm_80 module runs | **✓ DONE** | `tests/sm80_minkernel_test.sh` |
| A | A1 name opcodes by observed effect | **▶ in progress — 6 named** | NOP `79 18`, EXIT `79 4d`, BRA `79 47`, **STG `79 86`**, MOV-imm-f32 `74 24`/`78 02`, param load `76 24`, address arithmetic `7a 02`/`7a b9`. Ground truth is the driver's compute cache for kernels **we wrote** (`tests/sass_from_compute_cache.py`); the store is proven by patching it out of a live kernel (`spec/re/sass-ground-truth-compute-cache.md`). The synthetic sweep still stands as the field-shape census (`tests/sass80_fuzz.py`: 48 of 256, low nibble 3/9/b) |
| A | A2 grow the encoder | **▶ started** | the store is **identified and proven**: `79 86` is STG, established by three patch experiments on a live kernel, and the 6 named encodings above are the encoder's first real instruction set. Remaining: the **operand fields** (which bits carry the address register) — that is what encoding a store from our own assembler needs. The synthetic sweep (`tests/sass80_write_probe.py`) found no writer in 256 opcodes at 3 positions, which is why the source changed to ground truth |
| A | A3 native backend submission | **✗ blocked** | needs `nvidia_rs.ko` and a real `MemWrite` — the public `launchprobe/` work (hand-built QMD/command segments, cubin launched from userspace) is the shape that adapter must have (see `spec/re/sass-re-methods-2026.md`) |
| A | A4 bare-metal cubin load through our driver | **✗ not started** | — |
| B | B1 ocgen CUDA C subset | **▶ NOT TICKED** — **201 of 209 real `ggml-cuda` .cu files compile (96.2 %)** and 58 constructs are proven by gate. Limits that remain, each measured and named: a call through a **function-pointer value** (`getrows.cu`, `lightning-indexer.cu` — the ISA has no call instruction and inlining is our only call mechanism); a **capturing** lambda (`upscale.cu`); a `constexpr` length from a **device function call** (`allreduce.cu`); **multi-dimensional `__shared__`** (`cpy.cu`); a 64-bit member in an aggregate-from-element copy (`batch-copy.cu`, refused by name rather than silently truncated); one construct each in `conv2d.cu` and `convert.cu`, at a recorded byte offset. Added this session: dynamic shared memory (`.extern .shared`, with the 32-bit window arithmetic a shared address requires — the 64-bit path emitted `add.s64 %rd2, %r3, %rd1`, invalid PTX, module refused 218); shared pointers across helper nesting; reference parameters; an aggregate value stored into memory member by member; file-scope **float** constants (`__device__ const float a = -0.75f;` → bicubic weight 0.59375 exactly on hardware); `auto x = p[i]` where the element is a struct; `using ns::name;`. A tick needs zero limits, so there is none. | `tests/cu_subset_test.sh`, `tests/intrinsics_test.sh`, `tests/local_array_test.sh`, `tests/dynamic_shared_test.sh`, `tests/llamacpp_compile_probe.py` |
| B | B2 our own disassembler | **Kepler ✓ DONE, sm_80 ✗** | `tests/sass35_disasm_test.sh` |
| B | B3 onvrtc surface | **✓ DONE** | `tests/onvrtc_options_test.sh` — every option changes the output or is refused by name |
| B | B4 profiler | **✓ DONE** | `tests/profiler_test.sh` — device clock, paired: 380.9 GB/s L2-resident vs 247.2 GB/s HBM-bound |
| C | C1 cuBLASLt | **✓ DONE** | 186/186 surface, transform 12.5× faster than cuBLAS |
| C | C2 cuBLAS | **✓ 93.7 % of cuBLAS** at 1024³, exact | `tests/ocblas_shape_gate.sh`, benchmark |
| C | C3–C9 (cuDNN, cuRAND, cuSPARSE, cuFFT, cuSOLVER, NCCL, TensorRT) | **✗ not started** | — |
| D | D1 llama.cpp end to end | decode path is ours and bit-exact; the rest still expects CUDA headers | `tests/q4k_otx_test.sh` |
| D | D2 PyTorch, D3 JAX/ORT | **✗ blocked on C** | — |
| E | ecosystem | **✗** | — |

### What "completing the roadmap" would actually take

Phases C3–C9 and D2–D3 are *libraries and integrations*, not experiments: each is the size of the cuBLAS work
alone, and cuBLAS took this project from 185 to 7 977 GFLOP/s across five measured iterations. Nothing in this
document should be read as saying they are close.

What **is** complete, and gated on hardware: the decode path llama.cpp actually uses (bit-exact, no vendor
toolchain), a cuBLAS-compatible GEMM at 93.7 % of the vendor, cuBLASLt's full surface, and our own `sm_80` module
that loads, resolves, launches and synchronises. The encoder — the piece that would make the rest ours — has a
measured validity table, one pinned instruction form, and a control-word field map. That is a foundation, not a
finish.

### The rule this ledger exists to enforce

R2: never report success for work that did not run. A ledger with ✗ in it is worth more than an optimistic summary,
because the ✗ rows are exactly where the next agent should spend its first hour.

## Rules (these have cost real time to learn; do not relax them)

| # | rule | why it exists |
|---|---|---|
| R1 | **No NVIDIA toolchain** in the build or test loop: no `nvcc`, no `ptxas`, no `nvdisasm`. `tests/no_nvidia_toolchain_test.sh` fails if one appears. | It makes their compiler the authority on our output, and it hides gaps in our own. |
| R2 | **Never report success for work that did not run.** A refused call beats a fake success. | Every serious defect in this project has been a claim that outran the evidence. |
| R3 | **A comparison must prove it is comparing two different things.** Zero arrays, stale binaries and self-comparisons have each produced a "PASS". | Three separate incidents; guards are now refusals. |
| R4 | **One run is not a measurement.** Median of ≥5 runs of ≥50 iterations; check `nvidia-smi` first; if the card is busy, pair the runs or say nothing. | A "6 % regression" turned out to be +18 %. |
| R5 | **Sample ≠ population.** Verify across the whole extracted set (all 20 cubins, all 27 kernels), not 2–3. | Four claims were wrong on 2–3 points. |
| R6 | **Clean-room discipline.** The RE team writes `spec/*.md` only; implementation reads the spec. | Keeps the project legally and technically defensible. |
| R7 | **Zero third-party OSS dependencies.** No LLVM, no CUTLASS, no FFTW. Rust std or C + `-lm`. | The point is that it is ours. |
| R8 | **A GB/s above the datasheet peak is a cache-resident working set**, not a discovery. State the size. | Prevents the most common self-deception in GPU work. |
| R9 | **Correct the record in writing.** Superseded claims stay, marked superseded. | The route to a bug is the most valuable artifact. |
| R10 | **Port, don't rewrite, when replacing a vendor kernel**: mirror the expression order so the two can be diffed numerically. | It is what made the Q4_K port bit-exact. |
| R11 | **Everything is reproducible and every file explains itself.** No file ships without a header comment stating what it is and how to run it; `docs/REPRODUCIBILITY.md` is generated from the tree and checked in CI. | A result nobody can re-run is a story, not a result. A stale index is worse than none, so it is generated, never typed. |
| R14 | **Use the mechanisms below, in this order.** They are the difference between a measurement and a story; every one of them has already produced a result that guessing did not. | The sm_80 container, the `sh_info` register field and the EIATTR grammar were all found by them, and all four earlier wrong conclusions were made without them. |
| R15 | **Never trust an error code from memory or from a throwaway tool.** Look it up in `spec/re/libcuda-errors.txt`, which is our own census of the driver's table. | A loader of mine said `715` was out-of-resources. It is ILLEGAL_INSTRUCTION, and several rounds of reasoning were built on the wrong name. |
| R13 | **Every RE finding gets its own `spec/re/*.md`**, indexed in `spec/re/README.md`, with sections for artifact, method, findings, evidence and refutations — and a confidence per row where a value is matched rather than corroborated. `tests/spec_re_index_test.sh` fails otherwise. | The dirty/clean split only works if the dirty team writes the specification down; an unpublished measurement is not a specification. |
| R16 | **NOT A SINGLE PIECE OF NVIDIA CODE OR HEADER IN THE BUILD.** No vendor header (`cuda.h`, `cuda_fp16.h`, `cuda_runtime.h`, `mma.h`, `cublas*.h`, `nvrtc.h`, …), no vendor source, no vendored copy, no `-I` into `/usr/local/cuda`, in the tree or in any compile path. Constructs come from `spec/` and from measurement. Angle-bracket includes in third-party sources are dropped and recorded, never opened; a quoted include resolving to NVIDIA's own file is **refused by name before it is read** (`vendor_dir` + `nvidia_source` in `ocgen/src/cu.rs`). Vendor **images** (cubins) are allowed for exactly one purpose — read-only RE input in `.cache/vendor-cubins/`, gitignored, never committed, **never a build or test dependency**: every gate that wants one REFUSES (exit 3) without it and says so, and `tests/make_own_cubin.sh` builds a corpus from this tree when ours is enough. `tests/no_nvidia_headers_test.sh` enforces all of it. | Their headers are implementation, not interface: reading one makes the derived code theirs. Their *images* are evidence, not a dependency — the difference is whether the tree still works when the file is gone. Identity, not file name, decides refusal: llama.cpp's own `ggml-cuda/vendors/cuda.h` is still accepted. |
| R12 | **A negative result is a result.** A refuted hypothesis, a refusal or a "this cannot work because X, measured" is recorded with the same care as a success, and it usually narrows the next step. | The `715` that killed one harness produced the EIATTR grammar that unblocked the next. |

---


| R17 | **A published RE claim is a hypothesis until it is counted here.** When outside work states a field, a bit position or a mechanism, record it in `spec/re/` with its source and confidence, then falsify it against artifacts we hold — normally one pass over bytes, no vendor tool. State the ceiling: a count that cannot separate two meanings of the same bits is a ceiling, not a measurement of either. | `spec/re/sass-control-word.md` was written from three published sources and immediately produced a local number (2.5 % of cuBLAS instruction words carry bits 122–124) plus the reason it is only an upper bound. Without the rule the number would have become "cuBLAS uses the priority field". |

---


## Mechanisms — what an agent must actually do

These are the tools and methods in this repo. Each row says what it answers and where it lives. Use them in
this order; each one is cheap and each one has already replaced a wrong guess with a measurement.

### 1. Extract the artefact, never reason about it from memory

`tests/fatbin_extract.py <library> <outdir>` — pulls genuine cubins out of any CUDA `.so` by parsing the
container. No vendor tool. **The size rule is `max(section ends, e_phoff + e_phnum * phentsize)`**; cubins keep
their program headers *after* the section data, and cutting at the last section silently truncates.

### 2. Structural bin diff — compare the fields the *consumer* reads

`tests/cubin_bindiff.py <ours> <vendor> <kernel-substr>` — prints, for the same kernel, every field the driver
parses: section `type/flags/addr/size/link/info/align/entsize`, the kernel symbol, the module `.nv.info`, the
relocation block. **A raw byte diff is useless** once names and sizes legitimately differ; a field diff is not.

What it found on first use: `.text` flags `0x100006` vs `0x200006`, `.text` `sh_info` `0x21000003` vs
`0xff000062`, and that three sibling sections point at the `.text` **section index** rather than the symbol.

### 3. Marker tests — make the consumer tell you which source won

Set two distinctive, different values in the two places that could supply a value, then ask the consumer what it
got. Example: `--regs 200` in `.nv.info` and `--textregs 33` in `.text`'s `sh_info`; `cuFuncGetAttribute` then
reported `NUM_REGS = 33`, proving `.nv.info` was not being read at all and the `.text` field was authoritative.

A marker test beats an argument: it cannot be misread.

### 4. Interrogate the consumer about its own state

`cuFuncGetAttribute` after `cuModuleGetFunction`, for every attribute id. This is what showed
`MAX_THREADS_PER_BLOCK = 1024` (a default, so our metadata was ignored) and `CONST_SIZE_BYTES = 0` where the
vendor's kernel reports `256`. **Ask what the driver thinks before theorising about why it refuses.**

### 5. Population checks, not samples

"27 of 27 kernel `.nv.info` sections parse exactly to their end" is a test; "it parsed this one" is not. A wrong
grammar essentially never lands byte-exactly on the end of every section. Apply the same standard to any format
claim (R5).

### 6. Error codes from our own census

`spec/re/libcuda-errors.txt`. `701 = LAUNCH_OUT_OF_RESOURCES`, `715 = ILLEGAL_INSTRUCTION`,
`716 = MISALIGNED_ADDRESS`, `200 = INVALID_IMAGE`, `209 = NO_BINARY_FOR_GPU`. Get the name **before** forming a
theory, and if a tool of ours disagrees with the census, the tool is wrong (R15).

### 7. Keep a known-good configuration, vary one thing at a time

When a working configuration exists (module loads) and a broken one does not, the default in the tool stays at
the working one and every experiment is a **knob** (`--textinfo`, `--regs`, `--modinfo`, `--kerninfo`,
`--reloc`, `--shared`, `--cbank`). An experiment that replaces the default silently loses the baseline.

### 8. Negative results are recorded with their mechanism

A refusal or a dead end goes into the spec with the exact measurement that produced it, because it narrows the
next step: "patched vendor `.text` answers 715 ILLEGAL_INSTRUCTION on all 27 kernels, so a patched kernel cannot
be the harness" is what redirected the work to building our own module.

### 9. The write channel — observe memory, not just return codes

`build/launch_params <cubin> <kernel> --buf <bytes>` allocates a device buffer, fills it, passes its address as
**every** parameter slot, launches, and copies the buffer back:

```
write channel   4096-byte device buffer at 0x1000a400000, filled with its own address
synchronize       0 SUCCESS
buffer         unchanged (matches the fill pattern)
readback[0..31] 00 00 40 0a 00 01 00 00 ...
```

Two details are the whole value of it. **Fill every slot**, because these kernels take a *struct of pointers* and a
null neighbour faults before anything is written. And **fill with the buffer's own address**, because filling with
`0xCD` makes every pointer the kernel reads out of the buffer a garbage address — the first version did that and
every kernel faulted `700`, which looked like the kernel refusing to run rather than the fill being wrong.

Why it exists: a probe that only sees "did the kernel return" cannot tell an add from a load from a no-op. This
makes "what did this instruction do to memory" a measurement instead of an inference. `--fill cd` is still the
clearest way to see whether anything was written at all.

Gate: `tests/write_channel_test.sh`. It asserts the round trip and **does not** assert that a kernel wrote
anything: no store instruction can be encoded yet, and the library kernels here need real tensor descriptors
rather than pointers into a scratch buffer. That boundary is printed by the gate itself.

### The tools, by question

| question | tool |
|---|---|
| what is inside a CUDA library? | `tests/fatbin_extract.py` |
| what does this cubin's ELF say? | `tests/elfdump.py`-style dumping, `tests/cubin_bindiff.py` |
| can we re-emit this cubin exactly? | `tests/sm80_reserialize.py` (and `--shift` for a re-layout) |
| what does the metadata mean? | `tests/nvinfo_decode.py` (`--all` = population check) |
| what is the instruction format? | `tests/sass80_survey.sh`, `sass80_fields.py`, `sass80_anchors.py` |
| will the driver load it? | `tests/cubin_load.c`, `/tmp/launch_params.c` pattern (load → resolve → attributes → launch) |
| build our own module | `tests/sm80_minkernel.py` (sm_80), `otxas/` (sm_35) |
| did a kernel write to memory? | `build/launch_params … --buf N` (the write channel) |
| what does a word do? | `tests/sass80_effect_probe.sh` (behaviour, not frequency) |

## Current state (verified, with the command that proves it)

| area | state | gate |
|---|---|---|
| Decode path (llama.cpp hot path) | **no NVIDIA toolchain**; dp4a **410 GB/s**, exact **61 GB/s**, quantiser byte-identical | `tests/q4k_otx_test.sh`, `tests/q4k_exact_otx_test.sh`, `tests/q8_1_otx_test.sh` |
| SGEMM | **7977 GFLOP/s** at 1024³ = **93.7 %** of cuBLAS (8508), exact at every gate | `ocblas_bench`, `tests/ocblas_shape_gate.sh` |
| Driver API (`libocuda`, 21 exports) | executes real GEMM through `cu*` only, **0 of 4096 wrong** | `tests/libocuda_gemm.sh` |
| Runtime API (`libocudart`, 46 exports) | zero NVIDIA entries in `ldd`, contract 32 assertions | `libocudart/build_native.sh` |
| `otxas` (cubin writer) | **loads and executes on sm_35** (GT 710); refuses sm_89 with exit 3 | `tests/otxas_arch_test.sh` |
| sm_80+ container | **round-trip exact, 20 of 20**; re-laid-out image loads and resolves on the 4060 | `tests/sm80_container_test.sh` |
| sm_80 instruction format | stride 16, control bits 96–127, **opcode bits 8–15**, dest bits 0–7, `EXIT = 0x7918…` | `tests/sass80_survey.sh`, `tests/sass80_anchors.py` |
| Kernel driver (`nvdriver` fork) | `UserdSubmit` + `MemWrite` injection, 19 tests, patch applies clean | `cargo test --lib opencuda` in the clone |
| RE coverage | 141 binaries hashed; **108 of 2587** CUDA entry points (4.2 %) but **100 %** of llama.cpp's GEMM need | `spec/re/campaign-plan.md` |

**Not done, and not to be implied:** native sm_80+ SASS from `otxas` (opcodes unnamed beyond `EXIT`); native
backend submission on hardware; cuDNN / cuFFT / cuSPARSE / cuRAND / NCCL / TensorRT; a real profiler.

---

## The layer map

Work proceeds bottom-up because every layer's gate is written against the one below it.

```
L7  Frameworks        PyTorch, JAX/XLA, TensorFlow, llama.cpp, ONNX Runtime
L6  Domain libraries  cuDNN, cuFFT, cuSPARSE, cuSOLVER, cuRAND, NCCL, NPP, TensorRT
L5  Core libraries    cuBLAS/cuBLASLt (done 93.7 %), cuDART (done), cuBLASLt transforms (done 12.5x)
L4  Toolchain         ocgen (CUDA C subset -> PTX), onvrtc, otxas, our own disassembler, profiler
L3  Runtime + driver  libocuda, libocudart, submission, memory manager, contexts, streams
L2  Kernel driver     nvdriver fork: USERD doorbell, channel, VM, allocations
L1  Code formats      .otx (our ISA), .ptx, .cu subset, .oc container, cubin (SASS)
L0  Measurement       specs, guards, extraction tooling, the rules above
```

Nothing above a layer can be claimed while the layer below has an unproven gate.

---

## Phase A — finish the native code paths (L1–L2)

**A1a. Build our own minimal sm_80 kernel with correct `.nv.info`. ✅ DONE**
Gate: `tests/sm80_minkernel_test.sh` — **PASS**: our own ELF header, section table, symbol table, `.nv.info`
records, instruction and layout give `module load 0`, `get function 0`, `MAX_THREADS_PER_BLOCK 128` **from our
own record**, `launch 0`, `synchronize 0` on the RTX 4060.

What the gap actually was, after many wrong guesses, and only two of them were ours:

| finding | how it was found |
|---|---|
| `.nv.info.<k>.sh_info` must be the kernel's `.text` **section index** | degrading a working vendor image: 62/64/9/90 → silent fallback to `MAX_THREADS 1024`, 63 → honoured |
| `.nv.constant0.<k>` and `.nv.shared.<k>` carry the **same** pointer | 27 of 27 kernels, population check — an earlier claim that they carry a *symbol* index was refuted |
| only the `0x05` MAX_THREADS record is load-bearing | dropping each of the vendor's nine records in turn |
| our `0x37` record invalidated the image (`fmt 0x03` vs the vendor's `fmt 0x04`) | the difference between a `200` and a working module |
| the word we called `EXIT` (`0x7918`) is **padding**; the terminator is **`0x794d`** | a faulting kernel as probe: write the candidate as instruction 0 and see whether the fault disappears |
| the four layout differences (null section, `.nv.shared`, section order, module `.nv.info` size) | reproduced with `--vendorlayout`; **none of them mattered** |

**A1. Name the next sm_80 opcodes by observed effect. ▶ STARTED (probe built and run)**
`tests/sass80_effect_probe.sh` writes a candidate word as instruction 0 of a kernel that **faults** on its zeroed
parameters, so the outcome classifies the word:

| outcome | meaning |
|---|---|
| `0` | control flow changed — the fault never happened |
| `700` | execution ran into the body, so the word is not a control transfer |
| `715` | not a valid instruction in that slot |
| `HANG` | stayed in the kernel: a loop or a self-branch |

First run over 40 opcodes harvested from `.text` only (`tests/sass80_harvest_words.py`, so the words are real
encodings, not inventions): `0xa9` is the only word that **changed control flow**, `0xb9` **hangs**, and the rest
ran into the body. The `0x?9` family (`0x49`, `0x69`, `0x89`, `0xa9`, `0xc9`, `0xd9`) share the shape
`[dest] [imm] 00008003 00ea0f00` and look like one control-transfer family with different condition bits —
hypothesis, not finding, until each is observed individually.

**Refuted on the first attempt:** the harvest originally scanned every `SHT_PROGBITS` section, which includes
`.nv.constant0`. A constant bank is data, so most of its "instructions" came back `715` and the table measured
nothing. Instruction words must be harvested from `.text.` sections by name.

What this probe cannot do: name an *arithmetic* effect. The observation channel now exists (mechanism 9) and was
used to substitute words into a kernel that completes and read the buffer back:
`tests/sass80_write_probe.py`. Result, over 40 opcodes at three positions: **no word wrote**, and only `0x09`,
`0x79` and `0x89` disturbed the kernel at all. Two findings came out of it that change how the table must be read:
**a word's verdict depends on where it is substituted** (`0x09` faults at position 8 and nowhere else; `0x89` at 0
and 16 but not 8), and **`715` does not mean "undecodable"** — the same word gave `715` at five positions and `0`
at one, which is a control transfer landing on data. The next measurement needs an observation kernel that writes.

**The live-path walk** (`tests/sass80_unguard.py`) now maps which instructions actually execute: corrupt one word
with `0xFF…` and a `715` answer proves that instruction ran, so the executed region is a bisect rather than a
guess. It established three encodings on the way — `0x7919` is a conditional branch with its offset in **bits
64–95**, `0x7918` is the padding word that safely replaces a guard, and `0x094d` (opcode `0x09`) is a branch as
well. On the kernel walked, the guard chain is instructions 1, 13, 15, 34 and instruction 36 is itself a branch, so
instructions 0–36 are the whole fast path and it does no work. Getting further needs a kernel whose guards test
pointers and sizes we can satisfy, rather than descriptor fields we cannot.

**Population measurement of the control-transfer families** (181 656 instructions, all cubins): `0x09` (2 216×) and
`0x89` (1 603×) carry a non-zero third word in **100 %** of occurrences and have only **18** and **16 distinct
targets**, while `0x79` (14 249×) has 78 — the shape of unconditional versus conditional branches to small join
sets. `0x7918` padding accounts for **1 180** of the `0x79` occurrences, and branches sit uniformly through a
section (median 52 %), so they are loops and joins, not epilogues.

**Around a branch, measured:** the instruction before a positive-offset `0x79` branch is an ordinary ALU opcode —
`0x79` 22 %, `0x7a` 21 %, `0x78` 17 %, `0x72` 15 % — so **no dedicated compare opcode sits there**; comparisons are
either folded into the ALU ops with a predicate destination or are not adjacent to the branch. `0x7b` writes a
destination in the predicate range **75.4 %** of the time, but its destination takes only **four values in 2 889
occurrences** (6 → 2 178), so it is a fixed-purpose instruction, not general arithmetic.

**Terminator form pinned** (`tests/sm80_terminator_form_test.sh`): `word0 0x0000794d`, `word1 0`, `word2
0x03800000`, control `0x000fea00` — with `word2 = 0` it does **not** terminate, so that field is required and is not
an offset. Flipping control bits one at a time from a working baseline shows **30 of 32 bits are ignored** and only
bits 14–15 (must be 1) and 16 (must be 0) gate acceptance; violating them gives `719 LAUNCH_FAILED` rather than a
wrong result.

**Correction recorded**: this project wrote hex *bytes* and read them as *word values*, which produced the
nonexistent instruction name "`0x094d`". The terminator is `0x0000794d` — opcode `0x79`, destination byte `0x4d`.

**New methods from the literature** (read, not invoked): CuAssembler's probe-it-automatically loop, EoSS's
generate-encode-execute fuzzing at scale, Citadel's control-word field vocabulary, and nvdisasm-re's route — the
encodings are *data* embedded in the vendor tooling, extractable as an artefact. The last is the most valuable and
is flagged as a decision (reading an artefact, never invoking a tool) rather than adopted silently.

**Negative with its mechanism:** our own module cannot yet test a *conditional* branch. Built as
`[branch][0xFF…][terminator]` and swept over eight offsets, every run answered `715`: no offset skipped the bad
word, because at kernel entry no predicate exists to make a predicated branch fire. The prerequisite is a compare
instruction, not a cleverer test.
Gate: `tests/sass80_encode_test.sh` — a 2-instruction kernel (`MOV`-equivalent + `EXIT`) that writes a known
value to a buffer, run on the 4060, read back correct, encoded entirely by us.

**A2. Grow the encoder to the instruction set our kernels actually need.**
Order of need, from the decode path's instruction census: global load/store, `IMAD`/`IADD3` for addressing,
`LOP3`/`SHF` for the nibble unpack, `F2F`/`I2F` conversions, `FFMA`/`FMUL`/`FADD`, `S2R`, `BAR`, `BRA`,
`LDS`/`STS`, `HMMA`/`FMNMX`, `SHFL`.
Gate for each: bit-for-bit round-trip against the vendor bytes **and** a hardware run whose numeric output
matches the PTX path within 0 (integer) or 1 ULP (float).

**A3. Native backend submission on hardware (L2).**
What is missing: a `MemWrite` implementation over the channel's USERD page (the driver already maps it), plus
a machine running `nvidia_rs.ko`.
Gate: `tests/libocuda_gemm.sh` passes with `OC_VENDOR_DRIVER` **unset** on the GT 710.

**A4. Bare-metal cubin load through our own driver.** `cuModuleLoadData` in `libocuda` against the open
driver, using an `otxas`-produced sm_35 image.
Gate: a kernel assembled by `otxas`, loaded by our driver, executed, result read back correct.

---

## Phase B — toolchain completeness (L4)

**B1. `ocgen` CUDA C subset. ▶ NOT TICKED — limitations remain, and a ticked module must have none.** — `tests/cu_subset_test.sh` (58 constructs) + `tests/intrinsics_test.sh` (runs on hardware against a CPU reference) + `tests/local_array_test.sh` (a runtime-indexed local array) + `tests/llamacpp_compile_probe.py` (the measurement that decides the order of work: **201 of 209** real `ggml-cuda` files build, up from 0). The limits that remain are named in the table above and in `spec/re/ocgen-cu-subset.md` Round 5; each is a construct, not a guess.
Every item the roadmap listed is implemented and proven **by execution**, not by compiling:

| feature | lowers to | hardware result |
|---|---|---|
| `__syncthreads()` | `bar.sync 0` | 0 of 256 wrong |
| `__shfl_down_sync` | `shfl.sync.down.b32` | 0 of 256 wrong |
| `__dp4a` | `dp4a.u32.u32` | 0 of 256 wrong |
| `__shared__ float/int` | `.shared` + `ld/st.shared.f32/u32` | 0 of 256 wrong |
| `float4` | `ld/st.global.v4.f32`, 16-byte stride | 0 of 256 wrong |
| `atomicAdd` | `atom.global.add.u32` (new ISA op) | counter 1256 = 1000+256, no lost update |
| `template <typename T>` | textual, T = float | 0 of 256 wrong |
| float literals | `1.5f` → `0f3FC00000` | pinned in the gate |

Four bugs found by building it, all of the silent-wrongness class: `int *a` loaded as `ld.global.f32` (element type
dropped), `ShAddr` emitted `mov.u64` into a 32-bit register (`218 INVALID_PTX`), `float4` would have used a 4-byte
stride, and a vector value was evaluated as a scalar before the assignment target was examined.

Gone since the last tick attempt, each with its own finding: division and modulo for float and integer (float `%` is
fmod via `cvt.rzi.f32.f32`, verified against negatives), the whole atomic family (`add` u32/f32, `exch`, `max`,
`min`, `cas` — CAS elects exactly 1 winner of 256 racers), `float4` component arithmetic, templates with any number
of parameters including `-DT=int` instantiations, and isolated `threadIdx.x` / `blockIdx.x` / `blockDim.x` through
new `tid.x` / `ctaid.x` / `ntid.x` opcodes.

Now also done and verified on hardware (0 wrong against a CPU reference in each case): `else`, `break`, `continue`,
`do/while`, shifts `<< >>`, bitwise `& | ^`, compound assignment `+= *= -=`, and `__ballot_sync`.

**Multiple functions are now in too**: any number of `__device__` helpers plus one `__global__` kernel, inlined at
each call site with alpha-renamed locals, helper-calling-helper verified on hardware against a CPU reference.

**Also done since**: the **preprocessor** (`#include "local"` with `-I` and `#pragma once`, `#define` object- and
function-like, `#ifdef`/`#if`/`#elif`/`#else` with a real integer-expression evaluator, `#error`, line
continuations, the predefined macros nvrtc supplies), **declaration skipping** (function-pointer `typedef`s,
`extern "C" {}`, prototypes — skipped *and recorded in the program log*), variadic/anonymous template packs,
`template <>`, unnamed parameters, `float&&`, `noexcept`, `__host__`, `__launch_bounds__`, and C's usual promotion of
an integer operand in float arithmetic (which had been emitting `mul.f32` with a `%r` operand — invalid PTX).

**Struct types are in, with the ABI's own layout.** `struct`/`union`/`enum`/`typedef`, field access through `->`,
array fields, and offsets computed the way the ABI does. `tests/struct_layout_test.sh` compares our layout with gcc's
`offsetof` for the same header — 14 of 14 lines agree for a `ggml_tensor`-shaped struct, `sizeof 328`, `_Alignof 8` —
and the runtime gate has a kernel read a host-laid-out struct back correctly (`ne[0]=4096 nb[1]=144 flags=33 op=22`).

**Still refused, so the module is not ticked.** The probe's current stop over 40 real files is the diagnostic calls
inside header helpers (`ggml_abort("...")`): **string constants**, which needs a constant data section. Then `half2`
(438), `switch` (118), `extern` (99), `typedef` (83, partly done), `union` (3). `goto` is refused and **never used**.
Gate: `tests/pipeline_test.sh` compiles and runs a kernel using each added feature; output must equal a CPU
reference exactly.

**B2. Our own disassembler. Kepler half ✅ DONE; sm_80 half pending.**
`ocgen disasm` decodes every format our encoder can produce (MOV32I, S2R, BAR.SYNC, EXIT, NOP) and re-encodes it,
refusing to guess at anything else. Gate `tests/sass35_disasm_test.sh`:

| assertion | result |
|---|---|
| the five measured vendor words round-trip | **5/5 identical**, including the two `ptxas` words from `spec/oc-0016` |
| a cubin with no `.text` | **refused, exit 2** — claims nothing rather than reporting 0 % success |
| an sm_80 cubin | **refused, exit 3** — Kepler words are 8 bytes, sm_80 words are 16, and reading one as the other produces a tidy, meaningless count |

Two bugs were found by building it, both in the *gate's own* assumptions: `e_flags & 0xffff` gave "sm_1360" for an
sm_80 cubin (the arch is in the **high** half, `e_flags >> 16` — our own documented rule), and the first version had
no arch check at all, so it would have scanned 16-byte instructions in 8-byte steps.

The sm_80 half still needs the encoder, which is A1/A2.

**B3. `onvrtc` surface. ✅ DONE** — `tests/onvrtc_options_test.sh`
The bug this closed was already in the code: `nvrtcCompileProgram` logged `options accepted: --gpu-architecture=sm_35`
and then emitted PTX for **sm_80**. A silent ignore with a receipt, and worse than a refusal because the log asserts
the opposite of what happened.

| option | what it does now | proven by |
|---|---|---|
| `-arch=sm_XX`, `--gpu-architecture=sm_XX` | **sets `.target`** in the emitted PTX | `.target sm_80` → `.target sm_35` |
| `-arch=sm_120` (unsupported) | refused, names the option | `NVRTC_ERROR_INVALID_OPTION` + log |
| `-D NAME[=VALUE]` | **substituted into the source** before parsing | `-DN=8` and `-DN=16` give different PTX, and the same source without `-D` fails with `unknown variable N` |
| `-I`, `--fmad`, `--std`, `-G`, `-lineinfo`, `--use_fast_math`, unknown flags | refused **by name with a reason** | each returns 8 and the log names it |

Two frontend gaps the gate found by failing first, recorded rather than routed around:
* **float literals are not lexed** — `1.5f` becomes `Num(1) '.' Ident("5f")`, because the lexer takes `[0-9uU]`
  only (`ocgen/src/cu.rs`). A real gap, not a test artifact.
* **`threadIdx.x` used on its own is rejected** ("isolated builtin"); only the
  `threadIdx.x + blockIdx.x * blockDim.x` idiom is accepted.

**B4. Profiler. ✅ DONE** — `tests/profiler_test.sh`
The gate asked for a report that *explains* a figure above the HBM peak instead of reporting it as a discovery. The
gate does not take the explanation on trust: it measures the same kernel twice and requires the numbers to behave
the way the explanation predicts.

| working set | Q4_K dp4a | vs 273 GB/s HBM peak | verdict the gate prints |
|---|---|---|---|
| **9.4 MB** (fits the 24 MB L2) | **380.9 GB/s** | above peak | cache-resident, **not** a discovery |
| **37.7 MB** (exceeds L2) | **247.2 GB/s** (91 % of peak) | below peak | HBM-bound, as it must be |

Paired ratio **1.541, spread 0.32 %** over four rounds. The second row is the actual test: a working set larger than
L2 that still reported more than the peak would mean one of the numbers is wrong, and the gate fails rather than
printing an impossibility.

**Both limits this entry used to carry have been removed, and the way they were removed is the finding:**

1. *"timing is a host wall clock, not a device timer."* `ocrt` now records a **cuEvent pair in the stream**
   (`oc_ev_*`), resolved by `dlsym` over a `dlopen` of the driver — no link-time dependency added. The gate now
   **refuses a host-clock reading** (exit 3) instead of reporting host time as if it were device time.
2. *"the HBM figure moves between runs (151–248 GB/s), so a band is reported."* The movement was the **experiment's**
   fault: the two working-set sizes were measured in **separate processes**, so a single hiccup landed on one side of
   the comparison and became a 12 % difference. Measured paired — both sizes in one process, alternating — the ratio
   holds to **0.32 %**. The 151 GB/s was a first-run cold clock, discarded as warm-up and *said* to be discarded.
   A band is what you report when the experiment is wrong.

---

## Phase C — domain libraries (L6)

Sequenced by what real applications need first. Each library follows the same recipe:
**RE the entry points → write `spec/re/<lib>.md` → implement from the spec alone → gate on llama.cpp or a
public reference workload.**

| order | library | minimum viable surface | gate |
|---|---|---|---|
| C1 | **cuBLASLt** | already 186/186 surface, transform 12.5× faster than cuBLAS | done |
| C2 | **cuBLAS** | done to 93.7 %; close the last 6 % (tile 128×128, 2 stages, swizzle) | ≥97 % of cuBLAS at 1024³, exact |
| C3 | **cuDNN** (inference subset) | convolution (implicit GEMM), pooling, softmax, activation, batchnorm | a small CNN forward matches a CPU reference within 1e-4 |
| C4 | **cuRAND** | Philox4_32_10 generator, `float`/`double` uniform and normal | our stream matches the published Philox vectors exactly |
| C5 | **cuSPARSE** | SpMV CSR, SpMM CSR×dense | matches CPU reference exactly on integer data |
| C6 | **cuFFT** | 1D/2D complex FFT, power-of-two and mixed-radix | matches CPU DFT within 1e-5 for n ≤ 4096 |
| C7 | **cuSOLVER** | LU, Cholesky, triangular solve | residual ‖Ax−b‖ within 1e-6 on random well-conditioned systems |
| C8 | **NCCL** | ring all-reduce over 2 GPUs, single node | numerical equality with CPU reduction; measured bandwidth reported honestly |
| C9 | **TensorRT** | *do not start.* It is a graph compiler, not a library; it needs every layer above complete | — |

---

## Phase D — frameworks (L7)

**D1. llama.cpp, end to end, no CUDA toolkit present.** The decode path is already ours; the rest of the build
still expects CUDA headers.
Gate: `llama-cli` builds and runs a GGUF model on the GT 710 with `LD_PRELOAD=libocblas.so libocudart.so`
and **no** `/usr/local/cuda` present. Tokens/second reported with the working set stated.

**D2. PyTorch CUDA backend.** PyTorch links cuBLAS, cuDNN, cuRAND, cuFFT, NCCL, cuSPARSE, cuSOLVER and the
driver API. Every one of C1–C8 must be complete first, and `torch.cuda.is_available()` exercises the driver
path independently.
Gate: `torch.matmul`, `nn.Conv2d` forward, `torch.randn`, `torch.fft.fft`, `torch.linalg.solve` each match a
CPU reference on a small tensor; then a ResNet-18 forward pass matches CPU within tolerance.

**D3. JAX/XLA and ONNX Runtime.** Same shape of work: XLA FFI (custom call) into our GEMM; ORT EP that routes
`Gemm`/`Conv`/`Softmax` to us.
Gate: their own test suites' CUDA-backend subsets pass on our stack.

---

## Phase E — ecosystem completeness (what "full NVIDIA software ecosystem" also means)

| step | what | gate |
|---|---|---|
| E1 | **Driver packaging**: DKMS module, `nvidia-smi`-equivalent (`ocsmi`) reporting the same fields | `ocsmi -q` fields match `nvidia-smi -q` on the same card |
| E2 | **Container runtime hooks**: the `nvidia-container-cli` contract so images that request GPUs work | an unmodified CUDA container runs a compute workload |
| E3 | **Versioned symbol sets**: `libcublas.so.12`/`.13`, `libcudart.so.12`, `_v2` spellings, and the ABI shims applications dlopen by soname | each soname resolves and the versioned symbol set matches `nm -D` of the vendor file |
| E4 | **Multi-GPU**: P2P is firmware-blocked on consumer cards (documented in `nvdriver`); treat SLI/P2P as out of scope on consumer silicon and say so | — |
| E5 | **Debugging**: a `cuda-gdb` subset (breakpoints on device code, register/memory reads) | set a breakpoint in an `otxas`-assembled kernel and inspect registers |
| E6 | **Numerical conformance**: a test matrix of operations × dtypes × shapes against CPU references | a single command runs the matrix and prints pass/fail per cell, never an aggregate that hides a cell |

---

## Ordering, dependencies, and honest sizing

```
A1 → A2 → (A3 ∥ A4)                     native code paths
B1, B2 ← A1                             toolchain (B2 needs A1's opcode naming)
B3, B4  independent                      can run in parallel with A
C2 → C3 → C4 → C5 → C6 → C7 → C8        libraries, in that dependency order
D1 ← C2                                 llama.cpp needs only GEMM today
D2 ← C1..C8, A3/A4                      PyTorch needs nearly everything
D3 ← D2                                                          
E* ← D2                                 ecosystem polish
```

Rough effort, from what each step has already cost (not from optimism):

| phase | work | confidence |
|---|---|---|
| A1–A2 | 40–80 instruction encodings, each measured and hardware-verified | high — the method works |
| A3–A4 | needs open-driver hardware and the USERD adapter | medium — blocked on a machine, not on ideas |
| B1–B4 | a real compiler backend, disassembler, profiler | medium-high |
| C2 | last 6 % of cuBLAS | high, incremental |
| C3–C8 | one library at a time, each weeks | medium |
| D2 | the widest surface in the ecosystem | medium-low: every C-library gap shows up at once |
| E1–E6 | packaging and conformance | medium |

**What is not realistically achievable and should be stated rather than attempted:** tensor-core performance
parity without the vendor's own scheduling knowledge (we are at 93.7 % on SGEMM, which is the honest ceiling to
aim for); multi-GPU P2P on consumer silicon; anything requiring NVIDIA's proprietary compiler internals.

---

## Immediate next actions (pick from the top)

1. **A1**: name opcode `0x72` (the most frequent, 17 400×) by building a kernel that isolates it. Start from
   the anchors; the container is proven, so only the bytes are unknown.
2. **B2 (Kepler half)**: write the decoder that inverts `ocgen/src/sass.rs`; it makes every future encoder
   change auditable and costs little because we already encode those words.
3. **C2**: one more GEMM tile step toward 97 % — measure, keep only what is faster (§R4).
4. **A3**: build the `MemWrite` adapter over USERD and try `libocuda` against `nvidia_rs.ko` if a machine can
   run it.

---

## Resuming after context loss

```sh
cd opencuda
git log --oneline -10                    # what landed recently
python3 tests/gen_reproducibility_doc.py  # rebuild the file index if anything moved
bash tests/reproducibility_test.sh        # R11: nothing tracked is undocumented
cat STATUS.md                            # what is claimed, per component
cat docs/ROADMAP.md                      # this file: what is next
bash tests/no_nvidia_toolchain_test.sh    # R1 still holds?
bash tests/otxas_arch_test.sh             # cubin path healthy on both cards?
bash tests/sm80_container_test.sh         # container layer healthy?
bash tests/q4k_otx_test.sh                # decode path healthy?
bash tests/ocblas_shape_gate.sh           # no GEMM shape returns a wrong answer?
python3 tests/sass80_anchors.py /tmp/cubins_local/cubin_sm80_*.bin   # format survey
```

If a gate fails, **that** is the next task, ahead of anything listed above. A red gate invalidates every
claim that depends on it, and the roadmap step that introduced it is where to look.

Extraction tooling to rebuild after a fresh machine (§ no vendor tool needed):
`tests/fatbin_extract.py` (cubins out of a CUDA library), `tests/sm80_reserialize.py` (parse/emit a cubin),
`tests/sass80_survey.sh` / `sass80_fields.py` / `sass80_anchors.py` (instruction format), `tests/cubin_load.c`
(minimal dlopen loader), `otxas/` (our cubin writer).
