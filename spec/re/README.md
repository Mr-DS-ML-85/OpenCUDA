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
