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

## CUDA 13 stores its cubins compressed — and that is why extraction returns nothing there

Measured on the libraries this project has installed:

| library | `\x7fELF` occurrences | `e_machine` values | first fatbin magic |
|---|---|---|---|
| `libcublas.so.13.2.1.1` | **1** | `62` (host x86-64) | offset 7 172 936 |
| `libcublasLt.so.13.2.1.1` | 12 | `62`, plus 51199 / 65504 / 65535 / 7951 | offset 156 972 536 |

**Not one `EM_CUDA` (190) image in either.** The fatbin container is present — the magic is there — but its cubin
payloads are compressed, so a scan for an ELF header inside the container finds the host object and nothing else.
The extractor therefore returns `total 0 distinct cubins` on CUDA 13 and that is the *correct* answer for this
method, not a failure of it.

**Consequence for the hardware gates.** The cubins they measure come from a machine with an older toolkit
(CUDA 11.x, or a 12.x library whose images are not compressed). `tests/fetch_vendor_cubins.sh` says exactly that. Under R16 those images are local RE input only: they live in `.cache/vendor-cubins/`, are gitignored, never committed and never a build dependency, so a machine without them refuses these gates with exit 3 instead of failing
instead of reporting success, and the gates that need such an image exit 3 — "cannot check here" — rather than
passing quietly.

**Not done, and stated as not done:** decompressing the CUDA 13 payload. It is a real piece of work (the format is
not documented and the images are also arch-restricted), and nothing in the current campaign needs it: the sm_80
images from the CUDA 11.4 machine are what the encoder work is measured against.
