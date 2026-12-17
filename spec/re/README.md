# `spec/re/` — reverse-engineering notes, one document per binary

Every binary gets **its own file**, written by the dirty team (RE) and consumed by the clean team as a
specification. Corrections stay in place with their reasoning; nothing is quietly deleted.

| # | binary | size | exports | notes | machine-measured tables |
|---:|---|---:|---:|---|---|
| 1 | `libcudart.so.13.1.80` | 757 KB | 445 | [`libcudart.md`](libcudart.md) §1–28 | [`libcudart-symbols.txt`](libcudart-symbols.txt), [`libcudart-profile.txt`](libcudart-profile.txt) |
| 2 | `libcublas.so.13.2.1.1` | 54 MB | 757 | [`libcublas.md`](libcublas.md) §1–13 | [`libcublas-exports.txt`](libcublas-exports.txt), [`libcublas-graph.txt`](libcublas-graph.txt) |
| 3 | `libcuda.so.620.73.04` | 101 MB | 766 | [`libcuda.md`](libcuda.md) §1–17 | [`libcuda-abi.txt`](libcuda-abi.txt), [`libcuda-errors.txt`](libcuda-errors.txt), [`libcuda-minpath.txt`](libcuda-minpath.txt) |
| 4 | `libcublasLt.so.13.2.1.1` | 502 MB | 186 | [`libcublaslt.md`](libcublaslt.md) §1–10 | [`libcublaslt-exports.txt`](libcublaslt-exports.txt), [`libcublaslt-full.txt`](libcublaslt-full.txt) |
| 5 | `libnvrtc.so.13.1.115` | 114 MB | 26 | [`libnvrtc.md`](libnvrtc.md) §1–6 | — (census with sizes is in the `.md`) |

## Artifact formats (as opposed to libraries)

The same rule applies to artefacts we reverse: one document per format, method first, evidence always.

| format | document | what it pins down |
|---|---|---|
| cubin ELF container | [`cubin-elf-format.md`](cubin-elf-format.md) | header fields, section types/flags, the three program headers, symbol forms, the `e_flags` rule, and the six fields that used to be wrong |
| fatbin storage | [`fatbin-container.md`](fatbin-container.md) | how cubins sit inside a library, the size rule that makes extraction exact, and the measured arch census |
| `.nv.info` records | [`nvinfo-eiattr.md`](nvinfo-eiattr.md) | the TLV grammar (`fmt 0x01/0x03/0x04`), decoded attributes with a confidence per row, and the 27/27 population check |
| SGEMM kernel inventory | [`libcublas-gemm-kernels.md`](libcublas-gemm-kernels.md) | the 482 sm_80 cubins, per-kernel resource tables, and the 12 544-byte shared-memory budget our tile reproduces |
| open kernel driver | [`nvdriver-integration.md`](nvdriver-integration.md) | the USERD doorbell at `+0x8c`, the `MemWrite` seam, and the 553-line patch |
| `.cu` subset ocgen accepts | [`ocgen-cu-subset.md`](ocgen-cu-subset.md) | 30 constructs: 17 accepted and proven to lower as declared, 13 refused by name; float literals added |
| `local-memory-state-space.md` | The local state space on driver 620: `cvta.local` faults, `mov.u64` works, and a `.local` declaration must precede the body's instructions. |
| `sass-re-methods-2026.md` | The public SASS RE field (EoSS, SASSquatch, nvdisasm-re, sass-isa-tables, cubit, redplait, launchprobe): what each recovers, and what we can take without an NVIDIA tool. |
| `sass-ground-truth-compute-cache.md` | The driver's compute cache as a labelled SASS corpus for our own kernels: STG is `79 86`, and three patch experiments prove it by effect. Corrects the "dest bits 0–7" claim. |
| nvrtc option surface | [`nvrtc-option-surface.md`](nvrtc-option-surface.md) | every option either changes the PTX or is refused by name — the log used to say sm_35 while the PTX said sm_80 |
| bandwidth report method | [`bandwidth-report-method.md`](bandwidth-report-method.md) | device clock + paired measurement: 380.9 GB/s L2-resident vs 247.2 GB/s HBM-bound (91 % of peak) |
| one kernel on three ISAs | [`crossarch-isen.md`](crossarch-isen.md) | 27 kernels built for sm_70/75/80 from identical source: 63 of 76 opcodes (83 %) are shared, and the per-ISA deltas are listed |
| sm_80 instruction format | [`sm80-sass-encoding.md`](sm80-sass-encoding.md) | 16-byte stride, control word location, opcode field, `EXIT`, anchors, and the two refuted hypotheses |
| SASS control word (scheduling) | [`sass-control-word.md`](sass-control-word.md) | the published 23-bit map (stall/yield/barriers/reuse) with corroboration, the 3-bit field nvcc never emits and what it implies for `C2`, and the machine description inside `nvdisasm` — plus the one experiment that needs no vendor tool |

## Documentation rule for this directory

Every RE finding lands here as **its own `.md`**, and contains, in this order:

1. **Artifact** — pinned by size and hash prefix, so the notes belong to one file and not to "some cubin".
2. **Method** — how the bytes were obtained, including the traps that would make the method produce plausible
   rubbish (the phdr-after-sections trap in `fatbin-container.md` is the canonical example).
3. **Findings** — tables of measured values. Where a value is *derived* rather than measured, the document
   says so in the row (for example `sm_89` `e_flags`).
4. **Evidence** — the independent check that corroborates the table: a hardware result, a population check, or
   a round-trip.
5. **Refutations** — hypotheses tested and killed, kept rather than deleted.
6. **Open** — what is still unknown, stated as unknown.

`tests/spec_re_index_test.sh` fails if a document here is missing from this index or lacks an evidence section,
so the rule is enforced rather than encouraged.

Also here:

- [`campaign-plan.md`](campaign-plan.md) — which binary comes next, why, and what it costs, with the
  measured rate behind every estimate.

## What each document contains

1. **Identity** — exact size and sha256 prefix, so the notes are pinned to one artefact.
2. **Census** — every defined export with its address and size, measured from the symbol table.
3. **Architecture** — how the library stores state and dispatches. These differ *per library* and never
   transfer: per-handle objects (`libcudart`), two globals (`libcublas`), per-API scattered bytes
   (`libcuda`), per-API guard pairs (`libcublasLt`), one process-wide flag (`libnvrtc`).
4. **ABI widths** — measured from prologues, because a width written down wrong is a corruption bug.
5. **Corrections** — kept, with the reasoning that made them necessary. Five in `libcudart`, five in
   `libcublas`, three in `libcuda`, three revisions of one question in `libcublasLt`.

## The rule that produced most of the corrections

**A sample is not a population.** Four separate claims in these documents were wrong because they rested
on 2–3 measurements: the "uniform 16-byte record table", the "uniform `0x40` guard grid", the
`cublasZtrttp` "751 forwarders", and `cuVDPAUCtxCreate`'s "4 881 348 instructions". Each was replaced by
a full-population measurement or a labelled-extent measurement, and the wrong version is still there with
its refutation attached.

## Conventions

- Section numbers are per document. Where a later addition uses a `§NN` label that does not follow the
  document's own numbering (as in `libcudart.md` §26–28), the label is a cross-reference and the section
  says so.
- Every claim about a function's *behaviour* cites the address it was read from.
- Where a question was not answered, the document says so rather than leaving an implied answer.
