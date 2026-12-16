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
