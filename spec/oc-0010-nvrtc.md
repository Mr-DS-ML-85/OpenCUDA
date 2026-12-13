# Spec oc-0010 — libnvrtc reverse engineering (complete surface)

`libnvrtc.so.11.4.50`, CUDA 11.4.48. Smallest closed compiler component in the toolkit, and the
one `ocgen` claims to replace, so its whole callable surface is enumerated here with nothing
assumed. Measured with `nm -D` and `strings -a`.

## 1. All 17 exports

| export | what it establishes |
|---|---|
| `nvrtcCreateProgram` | program object from source + header array |
| `nvrtcDestroyProgram` | ownership |
| `nvrtcCompileProgram` | compile with an argv-style option list |
| `nvrtcGetPTX` / `nvrtcGetPTXSize` | **PTX output** |
| `nvrtcGetCUBIN` / `nvrtcGetCUBINSize` | **native SASS output** |
| `nvrtcGetNVVM` / `nvrtcGetNVVMSize` | **LLVM IR output** |
| `nvrtcGetProgramLog` / `nvrtcGetProgramLogSize` | diagnostics |
| `nvrtcGetErrorString` | status names |
| `nvrtcAddNameExpression` | register a `<<<>>>` kernel expression for name laundering |
| `nvrtcGetLoweredName` | recover the mangled symbol for that expression |
| `nvrtcVersion` | version |
| `nvrtcGetNumSupportedArchs`, `nvrtcGetSupportedArchs` | arch enumeration |

Full ABI surface: **17 functions**, no opaque descriptors, no callbacks. Every one is either
create/destroy, an option list, or a get/size pair over four output streams.

## 2. Three output formats, not one

This is the finding that matters:

```
nvrtcGetPTX   -> PTX text
nvrtcGetCUBIN -> SASS binary      <-- a native SASS compiler lives inside this .so
nvrtcGetNVVM  -> LLVM IR
```

`nvrtcGetCUBIN` means **the PTX->SASS compiler is in `libnvrtc`**, not only in
`libnvidia-gpucomp` and `ptxas`. `spec/oc-0008` recorded `libnvidia-gpucomp` (130 MB) as the
L13 blocker; that was incomplete. There is a second copy of the same capability behind a 17-function
API that takes *source text* and returns SASS — a far better RE target than a 130 MB blob, because
the interface is small enough to drive and the output is directly diffable against `ptxas`.

Revised L13 route: `nvrtcGetCUBIN` on small kernels, diff the SASS against `ptxas` output for the
same PTX, and recover the scheduling/allocation policy from the deltas.

## 3. The option surface (measured strings)

```
--gpu-architecture        --include-path         --define-macro
--std                     --fmad[=false]         --use_fast_math
--extra-device-vectorization  --maxrregcount[=]  --generate-line-info
--prec-div                --prec-sqrt            --ftz
--restrict                --default-device       --device-as-default-execution-space
--dlink-time-opt
```

That is the entire flag set worth supporting; anything else would be undocumented behaviour.

## 4. Name expressions: the drop-in requirement nobody mentions

`nvrtcAddNameExpression` + `nvrtcGetLoweredName` exist because a template kernel launch
(`kernel<<<...>>>`) has no stable spelling in the emitted binary — the host needs the mangled
symbol to hand to `cuModuleGetFunction`. A compiler that emits correct PTX but mangles names
differently is **not a drop-in**: the host looks up a symbol that is not there.

This is the same class of bug as the ones in `spec/oc-0007` §7 — the code is right, the interface
contract is not.

## 5. ocgen coverage against this surface

| nvrtc capability | ocgen | state |
|---|---|---|
| source -> PTX | `ocgen compile x.otx -o x.ptx` | ✅ verified on GPU |
| source -> CUBIN | — | ❌ needs own SASS backend (L13), now unblocked by §2 |
| source -> NVVM IR | — | ❌ out of scope; we are not building LLVM |
| option list (`--gpu-architecture`, `--fmad`, `--maxrregcount`, …) | arch only | 🔨 one of 18 |
| program log / error strings | stderr diagnostics | 🔨 different shape |
| name expressions / lowering | — | ❌ **real drop-in gap**, see §4 |
| header array | — | ❌ `.cu` subset has no `#include` |

## 6. Consequences

1. `ocgen` is a *capability* replacement for nvrtc, not an ABI replacement, and this table is the
   honest measure of the distance: **1 of 7 capabilities, 1 of 18 options.**
2. Name mangling is the highest-value next feature if anything is to be dropped in unmodified,
   because it fails silently at symbol lookup rather than loudly at compile time.
3. L13's entry point changes from "RE a 130 MB blob" to "drive `nvrtcGetCUBIN` on 20-byte kernels
   and diff against `ptxas`".
