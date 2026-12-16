# `spec/re/fatbin-container.md` — how cubins are stored inside CUDA libraries

**Artifact:** any modern CUDA `.so`. Pinned example: `libcublasLt.so.11.5.2.43` (CUDA 11.5).

**Why:** every measurement in this project that touches real SASS or real cubin layout starts by getting a
genuine image out of a shipped library, with no vendor tool. This is that step, documented.

## Method

`tests/fatbin_extract.py`:

1. scan the whole file for `\x7fELF`;
2. parse the ELF header at each hit, keep it if `e_machine == 190` (`EM_CUDA`) and the class/endianness are
   right;
3. compute the image length as **`max(section ends, e_phoff + e_phnum * e_phentsize)`**;
4. deduplicate by `(sm, size, first 64 bytes)` and write one file per distinct image.

## The size rule is the whole trick

Cubins keep their **program header table after the section data**. An extractor that cuts at the end of the
last section silently produces truncated images: they look plausible, parse mostly fine, and then
`cuModuleLoadData` rejects them for reasons that appear unrelated. The first version of this tool did exactly
that, and the correction is the reason the container work went through at all.

## Measured census of one library

`libcublasLt.so.11.5.2.43` yields 20 distinct images:

| shape | count | note |
|---|---|---|
| sm_35…sm_86, 5 sections, 952 bytes | 9 | relocation-only modules: `.symtab` + `.nv.rel.action`, no `.text` |
| sm_75…sm_86, 6 sections, 1 040 bytes | 3 | slight variant of the above |
| sm_70…sm_86, 24 sections, ~150–162 KB | 4 | real kernels, 4 per module |
| sm_80, 97 sections, 539 624 bytes | 1 | real kernels, many |
| sm_80, 117 sections, **1 169 256 bytes** | 1 | the main artefact used for the SASS work |
| sm_70/75, 97 sections, ~536–543 KB | 2 | same shape at older arches |

**A 952-byte image with no `.text` is not proof of anything.** A selector that preferred the exact-arch match
picked one of those and "successfully loaded" it, which validated nothing; sizing first and letting the driver
answer which arch it can run is what fixed that.

## What this enables

| downstream work | needs |
|---|---|
| `otxas` ELF contract | one known-good image per arch (`cubin-elf-format.md`) |
| sm_80 instruction encoding | many instructions from many kernels (`sm80-sass-encoding.md`) |
| `.nv.info` grammar | kernel sections across 27 kernels (`nvinfo-eiattr.md`) |
| container round-trip proof | 20 images with 5–117 sections (`tests/sm80_container_test.sh`) |

## Not done

CUDA 12+ libraries keep their payloads compressed: the same scan finds **0** images in
`libcublasLt.so.13.2.1.1` and in CUDA 12.8. Decompressing them is a separate RE job and is not claimed.

## Method

Scan a CUDA library for `\x7fELF`, keep images with `e_machine == 190`, and cut each at
`max(section ends, e_phoff + e_phnum * e_phentsize)`.

## Evidence

The census of 20 distinct images, and the downstream proofs that depend on it: `otxas` loading on a GT 710,
and a 20/20 byte-identical container round-trip with a re-laid-out image the driver still accepts.
