# otxas

OpenCUDA's own **`.otx` → cubin** packager. Written in C, links nothing from NVIDIA.

```sh
./otxas/build.sh              # builds otxas/otxas
./otxas/otxas out.cubin entry # emit a cubin and try to load it
```

## Why C

The output is consumed by a C ABI loader and its layout is a byte contract: no abstraction to
gain, only bytes to place exactly. The rest of the toolkit (compiler, benchmarks, DRM probe) is
Rust because it parses untrusted input. See the split rationale in the main README.

## Status — **loads and executes on sm_35**

```
GT 710 (sm_35)    cuModuleLoadData 0, cuModuleGetFunction 0, cuLaunchKernel 0, cuCtxSynchronize 0
RTX 4060 (sm_89)  cuModuleLoadData 209 NO_BINARY_FOR_GPU   <- correct: the image is Kepler SASS
```

The image was rejected with `CUDA_ERROR_INVALID_IMAGE` until the ELF contract below was measured
from genuine cubins extracted out of a CUDA 11.5 library (`tests/fatbin_extract.py`, no vendor tool).
The six things that were wrong: `EI_OSABI` 0 → **51**, `EI_ABIVERSION` 0 → **7**, `e_version` 1 →
**0x72**, **no program headers** → 3 of them (after the section headers), every `sh_type` and
`sh_name` **zero** → real types and names, and `.text` flags `0x006` → **`0x100006`**.
Full table and evidence: `spec/oc-0025-otxas-elf-contract.md`.

```sh
./otxas/build.sh                              # builds otxas/otxas
./otxas/otxas out.cubin entry --arch sm_35    # emit; loads and runs on a GT 710
./otxas/otxas out.cubin entry --arch sm_89    # exits 3: no SASS encoder for that arch, by design
bash tests/otxas_arch_test.sh                 # contract + refusal + both cards
```

`--arch sm_89` refuses rather than emitting Kepler words under an Ada flag. The RTX 4060 is served by
the PTX path (`ocgen` → `.ptx` → driver JIT), which is what runs there today.

What is measured and correct (all from vendor cubins, byte-for-byte):

| field | value |
|---|---|
| `e_type` | `ET_EXEC` (2), not `ET_REL` |
| `e_flags` | `(sm << 16) \| 0x0500 \| sm`, measured for sm_35…sm_86: `sm_35` = `0x230523` |
| sections | `ET_EXEC` + `.shstrtab`, `.strtab`, `.symtab`, `.nv.info` (0x30), `.nv.info.<e>` (0x14), `.nv.rel.action` (0xd8), `.nv.constant0.<e>` (0x140), `.text.<e>` |
| kernel symbol | `STO_CUDA_ENTRY` (`st_other = 0x8`) — marks a kernel entry point |
| `EXIT` / `NOP` | `0x18000000001c003c` / `0x85800000001c3c02` — **verified against executable vendor bytes** |

## Next experiment

Bisect the remaining difference one variable at a time (`spec/oc-0023` §23, §26):
match `.shstrtab` string order to the vendor's, then vary `EIATTR` payload widths. Everything a
cubin *shows* already matches, so the fault is in a field `readelf` does not decode.
