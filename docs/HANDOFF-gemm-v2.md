# Handoff prompt — fix the tiled GEMM in OpenCUDA

Copy everything below the line into another agent.

---

You are fixing one defect in a clean-room CUDA reimplementation called OpenCUDA. The
project replaces NVIDIA's user-space stack with its own compiler, ISA and BLAS. You have
the repo, a working build, and three GPUs' worth of measured evidence. Do not trust
summary claims — every fact below is reproducible with a command in this file.

## The goal

`libocblas/gemm_v2.otx` is a 32x32-tiled SGEMM written to the vendor's measured design
(32x32 tile, k-block 32, stride-33 padded shared, 4x4 accumulators over 64 threads, dual
layout so both fills are contiguous). It compiles and runs but produces wrong numbers:
26 of 4096 cells correct at 64x64.

The shipped default kernel (register-blocked, 4x4) is correct to 0.000e+00 and runs at
187 GFLOP/s on an RTX 4060 where cuBLAS reaches 8730 GFLOP/s. The tiled kernel exists to
close that 46.6x gap. It must become exact before it is benchmarked or shipped.

## Constraints — these are hard

- **No NVIDIA toolchain in the build.** No nvcc, no ptxas, no clang, no LLVM. `ocgen`
  compiles `.otx` to PTX; the driver JITs it. `tests/build_ocblas.sh` fails the build if
  `libcudart` or a vendor runtime appears in `ldd`.
- **No third-party source dependencies.** Everything is C and Rust in this repo.
- **Do not modify the shipped default kernel.** `libocblas/gemm.otx` is correct and
  measured. Work on `gemm_v2.otx` only, and keep it out of `build_ocblas.sh` until exact.
- **Honest reporting.** A claim requires a test that can fail. If you have not run it, say
  so. Do not describe a partly-working kernel as working.

## What is already proven — do not re-test these

| fact | evidence |
|---|---|
| Tile fill into stride-33 shared with **scalar** stores is exact | `tests/tiledump.otx`, 0/1024 wrong both tiles |
| Tile fill with `st.shared.v4` loses ~94 % of cells | same probe: 964/1024 wrong — 128-bit stores need 16-byte alignment and stride 33 is odd |
| Scalar `ld.shared` reads of the tile are exact | `tests/accdump.otx`, 0/64 wrong for As, Bs and the product |
| `ld.shared.v4` was a second instance of the same alignment bug | fixing it moved C[0] from 0.00 to 3.94 |
| Store index to C is correct by inspection | `(col0 + c) * ldc + row0 + r` |
| Accumulate read indices are correct by inspection | `As[kk*33 + ty*4 + r]`, `Bs[(tx*4+c)*33 + kk]` |
| Two fill-index bugs were fixed | A fill omitted `k0`, B fill omitted `col0`; C[0] moved 2.94 -> 1.62 against a reference of 0.88 |
| The error is **uniform across blocks** | `tests/gemm_v2_blocks_test.c`: block (0,0)=9, (0,1)=4, (1,0)=6, (1,1)=7 of 1024 |

## What is eliminated, and why that matters

Fifteen probes and four dump kernels already failed to find this. The reason is
**the probes were degenerate**: every one ran with `grid = 1` and `k0 = 0`, the single
configuration in which missing `ctaid`/`k0` terms are exactly zero. A probe that pins the
coordinates the code indexes over cannot fail on them.

So: **any new test must vary `ctaid`, `k0`, and both block dimensions.** Single-block
evidence is not evidence here.

## Ranked suspects — start at 1

1. **`a`/`b` transposition in the FMA block.** 16 pairs of
   `mul.f32 a{r}, b{c} -> vt` / `add.f32 acc{r}{c}, vt -> acc{r}{c}` in
   `libocblas/gemm_v2.otx`. If one is `a{c} * b{r}`, the result is wrong for every thread
   in every block while all addressing stays correct — which is exactly the observed
   signature. **Read these 32 lines before running anything.**
2. **`kk` advance or bound.** `add.u32 kk, one -> kk`, bound `cmp.ge kk, thr` with
   `thr = 32`. A bound of the wrong width, or `kk` not reset per k-block, fits the data.
3. **`one` clobbered** between the prologue (`set.imm 1 -> one`) and the inner loop.
4. Unsigned-overflow or predicate-guard error in the fill's boundary predicates
   (`cmp.ge tmp, m` / `cmp.ge tmp, n`), which would zero-fill edge cells.

Note `acc00` for a **single** k-block was 2.5625 against a reference of 0.1875 — a ratio of
13.67, not an integer. That excludes plain double counting (which gives 2, 3, 4) and
per-iteration reset (which gives < 1). Something is accumulated that is not a scaled
version of the right answer, which is why transposition is the lead hypothesis.

## Environment

Two machines, both have the repo at the same commit:

- **RTX 4060, driver 620.73.04, CUDA 13.1** — local. Use this for correctness runs.
- **GT 710, driver 470.256.02, CUDA 11.4** — `irfan@192.168.0.110`, miniconda at
  `~/miniconda3`. The sm_35 target the vendor numbers come from.

## Reproduce the current state

```sh
cargo build --release -p ocgen
./target/release/ocgen compile libocblas/gemm_v2.otx -o /tmp/v2.ptx

# per-block correctness (this is the test that matters)
python3 - <<'PY'
ptx=open('/tmp/v2.ptx').read()
open('/tmp/v2str.h','w').write('static const char OC_PTX[] = "%s";\n'
    % ptx.replace('\\','\\\\').replace('"','\\"').replace('\n','\\n'))
PY
gcc -O1 -Ilibocblas -I/tmp -o /tmp/v2blk tests/gemm_v2_blocks_test.c \
    libocblas/ocrt.c -Ltarget/release -lopen_furylibcuda \
    -Wl,-rpath,$PWD/target/release -lm
/tmp/v2blk
```

Expected today: `total: 26/4096 correct`, `FAIL`.

## Definition of done

1. `tests/gemm_v2_blocks_test.c` reports **4096/4096 correct** at 64x64, and an equivalent
   run at 128x128 and at a non-multiple-of-32 size (e.g. 100x76) is exact or cleanly
   refused.
2. `gemm_v2.otx` is added to `tests/build_ocblas.sh` and reachable behind
   `OC_GEMM_TILED=1` only after that.
3. A benchmark against the same-card vendor baseline, reported as GFLOP/s for ours and
   cuBLAS and the ratio. Current numbers: 187.4 vs 8730.9 GFLOP/s on the 4060.
4. If the closure is partial, report the number you got and what blocks the rest.

## Reporting format

State, in this order: what you changed, the exact test output, what is now proven, what you
did **not** verify, and the next suspect if the kernel is still wrong. Numbers with their
command. No adjectives.
