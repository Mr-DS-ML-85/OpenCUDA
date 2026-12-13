# Spec oc-0014 — libcufft, libcurand, libcusolver

Measured with `nm -D` and `cuobjdump --list-elf` on CUDA 11.4.48.

## 1. Census

| library | version | exports | embedded SASS |
|---|---|---:|---|
| `libcufft` | 10.5.0.43 | **57** | **none** — `cuobjdump --list-elf` finds no `sm_*` image at all |
| `libcurand` | 10.2.5.43 | **27** | (see `oc-0008`: cubins present, PTX for one arch) |
| `libcusolver` | 11.2.0.43 | **911** | (see `oc-0008`: sm_86 PTX only) |

## 2. `libcusolver` is the largest library in the toolkit

911 exports against cuBLAS's 490. The solver interface is generic-typed at the ABI level: every
decomposition, factorization and solve is exported per primitive type, and most exist in both a
host-pointer and a device-pointer form. That multiplicative expansion — algorithm × type × memory
space — is what produces 911 names from perhaps 40 distinct algorithms.

Not in scope, and now with a number attached to why: replacing the solver suite means either
implementing every combination or a dispatch layer plus a handful of real algorithms. Neither is a
small addition hidden behind a big library.

## 3. `libcufft` ships without embedded SASS

`cuobjdump --list-elf` on `libcufft.so.10.5.0.43` lists **no `sm_*` cubin**. The FFT kernels are
therefore reached by JIT from PTX, or generated at runtime. This is a sharper version of the
`oc-0008` finding (cublas ships SASS for many arches and PTX for one): cuFFT ships no SASS at all.

Consequence for this project: a cuFFT replacement cannot be built by inspecting vendor SASS the way
`oc-0007` did for SGEMM, because there is none to inspect. The FFT algorithms would have to come
from the literature (radix decomposition, Stockham autosort), not from the vendor binary. That is a
different kind of work, and it is why cuFFT is out of scope rather than "not yet done".

## 4. `libcurand` at 27 exports

The generator API is tiny by comparison: create/destroy generator, set seed/offset, generate for
uniform/normal/poisson/log-normal in host and device flavours. A replacement is genuinely small, but
no consumer in this repo calls it, so under the `oc-0009` §3 rule it stays unimplemented.

## 5. Totals across every library measured

| library | exports | specs |
|---|---:|---|
| `libcusolver` | 911 | this file |
| `libcuda` | 550 | `oc-0012` |
| `libcublas` | 490 | `oc-0007`, `oc-0008`, `oc-0009` |
| `libcudart` | 373 | `oc-0013` |
| `libcublasLt` | 161 | `oc-0011` |
| `libcufft` | 57 | this file |
| `libcurand` | 27 | this file |
| `libnvrtc` | 18 | `oc-0010` |
| **total** | **2587** | |

OpenCUDA exports 55 of 2587 = **2.1 %** of the toolkit's callable surface, covering 100 % of what
the measured consumer (`llama.cpp` on sm_35) actually calls for GEMM. Both numbers belong in the same
sentence, and until this file existed only the first one was written down.
