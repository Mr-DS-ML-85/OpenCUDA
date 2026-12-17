# OpenCUDA — an open toolkit, runtime and driver path for NVIDIA GPUs

A clean-room replacement for the CUDA stack, built by measuring shipped artefacts instead of using the vendor's
tools. It runs real GEMM and the llama.cpp decode path on two very different cards, and the pieces that do not
work yet are listed with the measurement that shows why.

**Nothing here invokes `nvcc`, `ptxas`, `nvdisasm` or `cuobjdump`.** `tests/no_nvidia_toolchain_test.sh` fails
the build if one appears in code position anywhere in the tree.

---

## What it does today

| | measured | against the vendor |
|---|---|---|
| **SGEMM 1024³** (RTX 4060) | **7 977 GFLOP/s** | **93.7 %** of cuBLAS (8 508) |
| **Q4_K decode**, `dp4a` path (llama.cpp's hot loop) | **410 GB/s** | 98.9 % of the same kernel built by `nvcc` |
| **Q4_K decode**, exact float path | **61 GB/s** | 100.2 % |
| **q8_1 quantiser** | byte-identical to a host reference | — |
| **`otxas` cubin** on a GT 710 (`sm_35`) | `cuModuleLoadData` 0 → launch 0 → sync 0 | loads and executes |
| **`sm_80` container** | re-emitted **20 of 20** cubins byte-identically, and a re-laid-out image the driver loads | ours |
| **our own `sm_80` module** | load 0, resolve 0, launch 0, **sync 0** — our header, sections, symbols, metadata and instruction | built from measurements only |
| **opcode validity, by execution** | **48 of 256** decode with zero operands (`0x03 0x09 0x0b …`), **64** once a destination is set, **0** with a dense operand pattern | measured in 256 launches per sample, not inspected |

Every number above is a command in this repository, not a claim: see [Reproducing it](#reproducing-it).

### Two cards, two code paths

| card | path | state |
|---|---|---|
| **GeForce GT 710** — GK208B, `sm_35`, driver 470 | `otxas` emits a **cubin** containing our own SASS | **executes** |
| **GeForce RTX 4060** — `sm_89`, driver 620, CUDA 13.1 | `ocgen` emits **PTX**, driver JITs it | runs at the figures above |
| **same 4060** | a hand-built **`sm_80` cubin**: our ELF header, section table, symbols, `.nv.info` and instruction | **executes** (`synchronize 0`) |

The same `sm_35` cubin handed to the 4060 gives `209 NO_BINARY_FOR_GPU` — which is the correct answer, and
`tests/otxas_arch_test.sh` asserts it. `otxas --arch sm_89` **refuses** (exit 3) rather than emit Kepler words
under an Ada flag: that image would load and then fault, which is the one thing this project does not ship.

---

## Why the numbers can be trusted

This project has produced wrong claims before, so the discipline is part of the product:

* **A comparison must prove it compares two different things.** Three separate "PASS" results were once a kernel
  compared with itself, or two zeroed buffers, or a stale binary. Guards are now refusals, not reminders.
* **One run is not a measurement** — median of ≥5 runs of ≥50 iterations, `nvidia-smi` checked first. A "6 %
  regression" became **+18 %** when measured properly; the wrong version is still in the spec.
* **Sample ≠ population** — a grammar claimed from two examples was wrong; the one in
  `spec/re/nvinfo-eiattr.md` parses **27 of 27** kernel sections exactly to their end.
* **Error codes come from our own census**, never from memory. `701` is `LAUNCH_OUT_OF_RESOURCES`, `715` is
  `ILLEGAL_INSTRUCTION`, and a throwaway tool of mine had them swapped for several rounds.
* **Corrections stay in the documents**, marked, with the evidence that overturned them.

The full rule list is in [`docs/ROADMAP.md`](docs/ROADMAP.md) — it is the first thing to read.

---

## The four formats

| format | what it is | produced by | status |
|---|---|---|---|
| **`.otx`** | our own ISA: explicit registers, `dp4a`, `shfl.down/xor/idx`, `abs`/`max`/`div`, shared memory | hand-written or generated | the decode path and every shipped kernel |
| **`.ptx`** | PTX text, JIT'd by the driver | `ocgen compile` | the 4060's path |
| **`.cu`** | a defined CUDA C subset | `ocgen` (no `nvcc`) | pointers, scalars, `if`/`for`/`while`, arrays, arithmetic |
| **`.oc`** | our container with a CRC manifest | `ocmc` | works; manifest is informational, not signed |
| **cubin** | ELF64 + SASS | `otxas` (sm_35) | loads and executes on sm_35 |

`ocgen` is one compiler with several front ends; `.ptx` is a backend, not the format.

---

## What is in the box

```
ocgen/          .otx and .cu -> PTX            (Rust)     the only compiler in the loop
otxas/          our SASS -> cubin              (C)        byte-contract code, hence C
libocblas/      cuBLAS + cuBLASLt surface                 GEMM, decode kernels, transforms
libocuda/       driver API (`cu*`), 20 exports            executes real GEMM, 0 of 4096 wrong
libocudart/     runtime API (`cuda*`), 46 exports         zero NVIDIA entries in `ldd`
occublas-core/  cuBLAS behaviour in Rust       (Rust)
ocudart-core/   runtime semantics in Rust       (Rust)
onvrtc/         our NVRTC                      (Rust)
ocdrm/          DRM/GPU probe                  (Rust)
ocring/         user-space submission ring     (Rust)
ocbench/        persistent-kernel dispatch     (Rust)
ocmc/           `.oc` container                (Rust)
py/oc/          Python front end               (Python)
tests/          gates, harnesses, RE tooling              see docs/REPRODUCIBILITY.md
spec/           what was measured and what was refuted
spec/re/        one document per binary and per artefact format
docs/           ROADMAP.md (the plan), REPRODUCIBILITY.md (generated file index)
```

Language split is deliberate: **C where a foreign ABI or a byte layout is the interface, Rust where untrusted
bytes are parsed.** No third-party crates, no LLVM, no CUTLASS, no FFTW.

---

## Reproducing it

```sh
cargo build --release -p ocgen                 # the only compiler in the loop
bash tests/no_nvidia_toolchain_test.sh         # R1: no vendor tool anywhere

bash tests/build_ocblas.sh                     # libocblas.so, "nvcc was never invoked"
bash tests/build_q4k.sh                        # decode kernels from .otx
bash tests/build_ocudart.sh                    # runtime library, 0 NVIDIA entries

bash tests/ocblas_shape_gate.sh                # no GEMM shape returns a wrong answer
bash tests/q4k_otx_test.sh                     # decode vs the CPU oracle: 0 of 4096 rows differ
bash tests/q4k_exact_otx_test.sh               # exact decode, four shapes, bit-identical
bash tests/q8_1_otx_test.sh                    # quantiser byte-identical over 512 blocks
bash tests/libocuda_gemm.sh                    # GEMM through our driver API only

bash tests/build_launch_params.sh              # the driver harness, dlopen only: no CUDA toolkit
bash tests/fetch_vendor_cubins.sh              # vendor images as local RE input (.cache/, gitignored)
bash tests/make_own_cubin.sh                   # or build a corpus from this tree alone
bash tests/sm80_minkernel_test.sh              # our own sm_80 module: load, resolve, launch, sync 0
bash tests/sm80_exit_silicon_test.sh           # which word terminates a kernel, decided by probe not by frequency
bash tests/sm80_onekernel_test.sh              # a single-kernel module we assemble, running our instruction
bash tests/sm80_association_test.sh            # .nv.info <-> .text association, proven by degrading a vendor image
bash tests/sass80_effect_probe.sh              # classify instruction words by observed behaviour
python3 tests/sass80_write_probe.py            # substitute words into a completing kernel, watch the buffer
bash tests/write_channel_test.sh               # device memory filled, passed as a parameter, read back

bash tests/otxas_arch_test.sh                  # cubin contract + sm_89 refusal + both cards
bash tests/sm80_container_test.sh              # 20/20 round-trip, then a re-layout the driver loads
bash tests/sm80_minkernel.py /tmp/m.cubin --shared --reloc <blob>   # our own sm_80 module
python3 tests/nvinfo_decode.py <cubin> --all   # EIATTR grammar on every kernel section

tests/measure_guard.sh /tmp/ocblas_bench 1024 50   # a timing done properly
```

The full file-by-file index — every script, what it proves, how to run it — is
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md), **generated from the tree** and checked in CI so it cannot
go stale.

---

## Reverse engineering: what was actually measured

The toolkit is a clean-room replacement, so the specification comes from shipped binaries. Highlights:

| artefact | finding | document |
|---|---|---|
| `libcudart` / `libcublas` / `libcuda` / `libcublasLt` / `libnvrtc` | export censuses, dispatch architectures, ABI widths, error tables | [`spec/re/`](spec/re/README.md) |
| cuBLAS SGEMM kernels | `128×64` tile, **12 544 bytes** of shared memory = 2×(4096+2048)+256, `k` unrolled 8 deep | [`spec/re/libcublas-gemm-kernels.md`](spec/re/libcublas-gemm-kernels.md) |
| cubin ELF container | the six header fields we had wrong, the `e_flags` rule, `sh_info`'s register-count byte | [`spec/re/cubin-elf-format.md`](spec/re/cubin-elf-format.md) |
| `.nv.info` attributes | the TLV grammar (`fmt 0x01/0x03/0x04`), validated **27 of 27** | [`spec/re/nvinfo-eiattr.md`](spec/re/nvinfo-eiattr.md) |
| sm_80 instructions | 16-byte stride, control word in bits 96–127, **opcode bits 8–15**, `EXIT = 0x7918…` | [`spec/re/sm80-sass-encoding.md`](spec/re/sm80-sass-encoding.md) |
| fatbin storage | how cubins sit inside a library, and the size rule that makes extraction exact | [`spec/re/fatbin-container.md`](spec/re/fatbin-container.md) |
| open kernel driver | the USERD doorbell at `+0x8c`, the `MemWrite` seam, a 556-line patch | [`spec/re/nvdriver-integration.md`](spec/re/nvdriver-integration.md) |

Coverage is stated honestly rather than flattered: **108 of 2 587** CUDA entry points are implemented (4.2 %),
but that set is **100 %** of llama.cpp's measured GEMM need. The metric that matters is what a real program
imports, not how many files were opened — see [`spec/re/campaign-plan.md`](spec/re/campaign-plan.md).

---

## What does not work yet

Stated plainly, with the measurement that shows where it stands:

| not done | state |
|---|---|
| **Native `sm_80+` code from our own assembler** | **Our module now runs**: load 0, resolve 0, launch 0, sync 0, with `MAX_THREADS_PER_BLOCK` read from our own record. What is missing is the *instruction set*: we can encode one terminator (`0x0000794d`, pinned field by field) and nothing else, so the encoder is the active work. Its admission test now exists — `tests/sass80_fuzz.py` classifies every candidate opcode by execution — and `docs/ROADMAP.md` carries a **completion ledger** that marks every phase ✓ or ✗ with the gate that proves it. Two of our own bugs were the whole gap, both recorded: `.nv.constant0`'s pointer must name the `.text` section, and the word we had called `EXIT` (`0x7918`) is padding — the terminator is `0x794d`. |
| **Native backend submission** | Needs `nvidia_rs.ko` running and a `MemWrite` implementation over the channel's USERD page. Both hosts run closed drivers, so every `cuLaunchKernel` here goes through the vendor shim selected by `OC_VENDOR_DRIVER=1`, and the runtime says so on stderr. |
| **cuDNN, cuFFT, cuSPARSE, cuRAND, cuSOLVER, NCCL, TensorRT** | Not started. `docs/ROADMAP.md` phases C and D sequence them, with TensorRT explicitly last because it is a graph compiler that needs everything beneath it. |
| **Doorbell** | `ocring`'s is a mock atomic store; the persistent-dispatch benchmark is a **tie**, not a win. Do not quote it as faster. |
| **PyTorch / JAX** | Blocked on phase C. llama.cpp is the near-term target and is already 100 % covered on the GEMM side. |

---

## The plan

[`docs/ROADMAP.md`](docs/ROADMAP.md) carries the five phases (native code → toolchain → libraries →
frameworks → ecosystem), each step with a gate that fails loudly, an ordering with dependencies, and an explicit
list of what is not realistically achievable (tensor-core parity, consumer P2P, anything needing the vendor's
compiler internals).

It also carries the **mechanisms** every agent working here must use — extract the artefact rather than remember
it, diff the fields a consumer *reads* rather than raw bytes, marker tests that make the consumer tell you which
source won, interrogate the consumer about its own state, population checks instead of samples, error codes from
our own census, and keep a known-good configuration while varying one thing at a time.

---

## Status, corrections, and where to look

* [`STATUS.md`](STATUS.md) — per-component claims with the evidence and the honest status of each.
* [`docs/ROADMAP.md`](docs/ROADMAP.md) — rules R1–R15, mechanisms, phases, gates, and what to do next.
* [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) — generated index of every file.
* [`spec/`](spec/) — measurement documents; superseded claims stay, marked superseded.

Corrections made in the open, because the route to a bug is the most useful artefact: a "6 % regression" that
was +18 %; a swizzle "2× regression" retracted after the card proved to be busy; a Q4_K bandwidth figure
withdrawn; `715` misread as out-of-resources when it is `ILLEGAL_INSTRUCTION`; kernel symbols assumed `GLOBAL`
when every vendor cubin has them `LOCAL`; a harness that "passed" comparing a kernel to itself; and the largest
one — **the word this project called `EXIT` for months is padding**. It is the most common *last* word in a kernel,
which is why a survey picked it, and it terminates nothing. The terminator is `0x794d`, and a *faulting* kernel used
as a probe is what proved it: ending the kernel early is observable, being busy is not.

---

## License

See [`LICENSE`](LICENSE).
