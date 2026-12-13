# OpenCUDA — LEVELS

The NVIDIA ecosystem as a campaign. Every level has:
- **goal** — what it means
- **unlock check** — a command that must pass (no self-assessment)
- **reward** — what the codebase can now do that it could not before

Run `./achievements.sh` to see current progress.

---

## L0 · Bootstrap
**Goal** — the project builds with nothing borrowed.
**Check** — each `Cargo.lock` has exactly 1 package (itself); no `[dependencies]` entries.
**Reward** — the toolbox cannot be broken by an upstream breaking change.

## L1 · Own ISA
**Goal** — stop speaking NVIDIA's language. `.otx` is ours.
**Check** — `ocgen otx vadd` emits `.otx 1`, `.entry`, `.param`, `.reg`, and the parser round-trips it.
**Reward** — a stable source-of-record independent of any vendor format.

## L2 · Own backend
**Goal** — portability layer: `.otx` lowers to a target assembly.
**Check** — `ocgen compile vadd.otx` produces PTX; `ptxas` accepts it (exit 0).
**Reward** — code written in `.otx` executes on real silicon.

## L3 · Own container
**Goal** — a self-describing artifact with integrity checking.
**Check** — `.oc` round-trip passes; flipping one payload byte is detected (CRC-32); unknown sections preserved.
**Reward** — shipping a kernel is one file with a verified checksum.

## L4 · Talk to silicon
**Goal** — first contact with the GPU through our own runtime.
**Check** — `open-furylibcuda` reports device name, compute capability and SM count.
**Reward** — we can enumerate hardware without vendor headers or the CUDA toolkit.

## L5 · First launch
**Goal** — our `.otx` kernel executes on a GPU and computes correctly.
**Check** — `.otx → PTX → .oc → launch` produces `c[i] = a[i] + b[i]` and the harness prints PASS.
**Reward** — a complete compiler→container→runtime→silicon path that works.

## L6 · Fix a real bug ★
**Goal** — beat the vendor at something it refuses to do.
**Check** — on Kepler (GT 710, sm_35), 6/6 cuBLAS `*Ex` calls that return `ARCH_MISMATCH` return OK
with `libocblas` preloaded.
**Reward** — CuBLAS is optional. This is the level where the project stops being a toy.

## L7 · Spec the enemy
**Goal** — reverse engineering to a defensible standard.
**Check** — `spec/cublas-arch-gate.md` contains: observed API matrix, per-arch cubin census, PTX
target census, the interposition experiment, and its positive control.
**Reward** — a clean team can implement from it without ever opening a disassembler.

## L8 · Map the war
**Goal** — know the true size of the target.
**Check** — `spec/ecosystem-re-coverage.md` exists with measured byte counts and an honest coverage %.
**Reward** — planning that is not fantasy; the `gpucomp` wall is visible before we hit it.

## L9 · Zero C
**Goal** — no third-party C/C++ anywhere in the build.
**Check** — dependency policy section exists; no clang/LLVM/CUTLASS/FFTW/nouveau in the tree.
**Reward** — the WireGuard property: an auditable surface.

## L10 · Open driver 🔒
**Goal** — drop `libcuda.so` entirely: a backend speaking DRM ioctls to nouveau, or our own Rust
`no_std` module.
**Check** — `open-furylibcuda` completes L4+L5 with `backend = nouveau`.
**Reward** — the stack becomes open end to end; `libcuda` was the last vendor binary.

## L11 · Own SASS 🔒
**Goal** — replace `libnvidia-gpucomp` (130 MB): a PTX/SASS encoder of our own.
**Check** — a kernel assembled by our code runs with no vendor compiler involved at any stage.
**Reward** — the Tier C wall is breached; this is the terminal level.

---

## Scoring

| levels cleared | rank |
|---|---|
| 0-2 | Tourist |
| 3-5 | Hacker |
| 6-8 | Engineer |
| 9 | Systems programmer |
| 10 | Liberator |
| 11 | Author |

L11 is a research programme, not a sprint. L10 is the last level a small team reasonably reaches.
