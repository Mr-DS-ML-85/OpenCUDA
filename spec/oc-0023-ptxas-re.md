# Spec oc-0023 — RE of `ptxas`, and the plan for `otxas`

Goal: build **`otxas`**, OpenCUDA's own `.otx` -> SASS assembler, by reverse-engineering
`ptxas` rather than by guessing at the encoding. This file records what the binary is, what the
RE hooks are, and the boundary between *analysing* a vendor tool and *depending* on one.

## 1. What `ptxas` actually is

`/usr/local/cuda-13.1/bin/ptxas`, CUDA 13.1:

| property | value |
|---|---|
| size | **41 357 392 bytes** |
| type | ELF 64-bit PIE **executable**, **stripped** |
| dynamic symbols | **154** |
| sections | 30 |
| dependencies | `libc`, `libpthread`, `libdl`, `libm`, `libgcc_s` — **no NVIDIA libraries** |

The last row is the important one. `ptxas` does not call `libnvidia-ptxjitcompiler` or
`libnvidia-gpucomp`; it is **self-contained**. The PTX->SASS backend is statically inside those
41 MB. `spec/oc-0015` noted `nvrtcGetCUBIN` as a small-API route to the same capability; this
shows `ptxas` carries its own copy with no shared object between them.

## 2. The internal name, and a built-in differential oracle

Strings reveal the backend's codename:

```
<mercury|capmerc|sass>
mercury
capmerc
EIATTR_MERCURY_FINALIZER_OPTIONS
EIATTR_MERCURY_ISA_VERSION
Generate Capsule Mercury
Generate output of capmerc based reconstituted sass only through -self-check
Failure of '%s' section in self-check for capsule mercury. See the Jira confluence page 'MERCSW-125'
```

Two facts follow:

- the SASS encoder is internally **"Mercury"**, its output container **"capsule mercury"
  (capmerc)**, and it carries version attributes in `.nv.info`;
- there is a **`-self-check` mode** that reconstitutes SASS from capmerc and compares. That is a
  vendor-built round-trip oracle — the same test shape `spec/oc-0016` §7 used manually for
  `MOV32I`, but available for whole kernels.

## 3. Architectures this binary can target

```
sm_11 sm_12 sm_20 sm_21 sm_30 sm_32 sm_35 sm_50 sm_53 sm_60 sm_61 sm_72 sm_80
sm_86 sm_87 sm_88 sm_90 sm_90a sm_9f sm_100 sm_100a sm_100f sm_103 sm_103a sm_103f
sm_110 sm_110a sm_110f sm_120 sm_120a sm_120f sm_121 sm_121a sm_121f
```

**`sm_35` is present**, so this same binary can produce the SASS our Kepler work needs — and it
covers the whole range up to `sm_121`, meaning one encoder design can serve every target rather
than one per generation.

## 4. The dependency boundary — this is the rule that makes the project coherent

`otxas` must be dependency-free at **build and run**. That does not forbid *looking* at vendor
output while reverse-engineering it; you cannot replace a black box without observing it. The
line is:

| activity | allowed | why |
|---|---|---|
| running `ptxas` to obtain a SASS sample for encoding analysis | ✅ | this is RE evidence, like `cuobjdump` |
| using its output as a **test vector** in our test suite | ✅ | the vector is data, captured at RE time |
| calling `ptxas` from `build_*.sh` | ❌ | build dependency |
| calling `ptxas` at runtime from `libocblas`/`libocudart`/`ocgen` | ❌ | runtime dependency |
| treating "`ptxas` accepted our PTX" as our correctness proof | ❌ | borrows the toolchain instead of replacing it |

That last row is the mistake corrected in `spec/oc-0022` §7. The replacement for it is `ocgen`'s
own `check_labels`, and the same principle governs `otxas`: **every check needed to trust our own
output belongs in our own tools.**

## 5. `otxas` — scope, in build order

| stage | deliverable | blocker |
|---|---|---|
| **1. cubin writer** | produce a loadable `.cubin` (ELF64, `.text`, `.nv.info`, `.nv.info.<entry>`) around bytes we already know how to emit | none — ELF layout is documented and we already read it in `tests/harvest_sass.py` |
| **2. instruction encoders** | extend `ocgen/src/sass.rs` beyond the 5 verified formats | needs measured vectors per format |
| **3. control/scheduling bits** | the control word every 8th slot carries | not started; the hardest part |
| **4. register allocation** | map the unlimited virtual registers of `.otx` onto 255 physical | no work started |
| **5. differential validation** | encode -> disassemble -> assert byte-identical | via the vector method of `oc-0016` |

Stage 5 is what `-self-check` does inside the vendor binary, and stage 1 is worth doing first
because it turns every later stage from "a table of words" into "a kernel that loads".

## 6. Immediately useful next measurements

1. `cuobjdump --dump-elf` on a `ptxas` cubin: the exact `.nv.info` attribute bytes
   (`EIATTR_MERCURY_ISA_VERSION`, `EIATTR_MERCURY_FINALIZER_OPTIONS`) that a loader requires.
   Without these a `.cubin` is structurally valid and still refused.
2. Run `ptxas -self-check` on a kernel we already have a cubin for, and record what it compares.
3. Harvest one measured vector per format for `LDS`, `STS`, `LDG`, `FFMA`, `IMAD`, `BRA`, with
   **two instances each** so the base-consistency rule from `oc-0016` §7 applies.

## 7. Honest position

`otxas` does not exist yet. What exists is 5 of 12 instruction formats encoded and verified
against vendor words (`ocgen/src/sass.rs`, 32 tests), and now a map of the binary to replace:
41 MB, static, stripped, internally named Mercury, covering `sm_35` through `sm_121`.

Reverse-engineering 41 MB of stripped encoder is not one session's work. Stages 1 and 2 are, and
stage 2 already has a working method — the one that produced five vendor-exact formats.
