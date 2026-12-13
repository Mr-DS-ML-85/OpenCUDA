# Spec oc-0024 — RE campaign: all binaries first, then clean-room implementations

User's instruction, restated exactly: **reverse-engineer everything first, then write the
clean-room implementations in Rust and C.** Not implement-then-check. Not "the part I feel
confident about". All of it, then build.

Tooling: the **REA** skill (reverse-engineer-anything v42, 207 tools) drives Ghidra/radare2 and
returns Evidence records with declared coverage and limitations.

## Hard constraint restored — no `libcuda.so`

`dependency-free` means **no NVIDIA user-space at all**, including the driver library. The current
`open-furylibcuda` `dlopen`s `libcuda.so` (verified: `src/lib.rs:36`), so every benchmark number
reported so far rides on NVIDIA's driver. That is a compatibility shim, not the product.

| layer | must be ours |
|---|---|
| kernels | `.otx` → cubin (`otxas`) |
| math | `libocblas` |
| driver submission | DRM ioctls, **not** `libcuda.so` |
| memory/VM | DRM buffer objects, **not** `cuMemAlloc` |

`ocdrm` already opens `/dev/dri/renderD*` and issues `DRM_IOCTL_*` with no vendor library — it is
the correct starting point and is currently a probe, not a backend.

## Method per binary

1. `open_binary` → sha256, format, arch (recorded; this is the evidence identity).
2. `binary_overview` for shape, then **targeted** tools — not whole-program decompilation.
3. Dirty team writes `spec/re/<binary>.md`: exported surface, call sequences, structures,
   constants, observed behaviour. **No code.**
4. Clean team implements from the spec alone, in C for ABI surfaces and Rust for parsers/tools.
5. Validate against measured behaviour, not against vendor acceptance.

## First measurement — and a real limitation

`libcublas.so.13.2.1.1`, sha256 `f88d93a46abe3f03805c310b4d820d17398a90067080dd54acfd3a21d1415799`,
ELF x86_64 — opened successfully. `binary_overview` **timed out at 60 s**: libcublas is large enough
that whole-program analysis exceeds the tool budget.

Consequence for the campaign: work per-symbol and per-family, never whole-binary. The entry points
that matter are already enumerated (`spec/oc-0009`..`oc-0014`: 2587 exports, llama.cpp's real
requirement is 90 symbols). Reverse those 90 first — they are the ones that must be replaced, and
the remaining 2497 are archived coverage, not work.

## Order

1. `libcudart` (374) — llama.cpp uses 45; smallest surface that unblocks a real workload.
2. `libcublas` + `libcublasLt` (490 + 162) — the 90 measured symbols.
3. `libcuda` (550) — only the 17 entry points measured in `spec/oc-0012`, since the native path
   replaces it rather than reimplementing it.
4. Compilers (`ptxas`, `nvrtc`, `gpucomp`) — `otxas` continuation.
5. Everything else (`cusolver` 911, `cufft` 57, `curand` 27) — archived, and cuFFT is out of scope
   by `spec/oc-0014` (no vendor SASS to derive from).

## Status

- REA connected; first target opened; overview timed out → switch to per-symbol workflow.
- **0 of 141 binaries written up.** Implementation has not started, by design and by instruction.
