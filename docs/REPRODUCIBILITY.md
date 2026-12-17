# Reproducibility index

Every tracked file, what it is, and how to reproduce its result. **Generated** by
`python3 tests/gen_reproducibility_doc.py` from the tree itself, and checked in CI by
`tests/reproducibility_test.sh`, so it cannot go stale without failing.

Conventions in this table:

* **needs GPU** — a working driver and card; `OC_VENDOR_DRIVER=1` selects the vendor shim locally.
* **needs vendor library** — a CUDA library to extract cubins from; `CUDA_LIB` overrides the path.
* every kernel reproducible here is built by `ocgen`, never by a vendor compiler (R1).

## Quick reproduction

```sh
cargo build --release -p ocgen                     # the only compiler in the loop
bash tests/no_nvidia_toolchain_test.sh              # R1 holds
bash tests/build_ocblas.sh                          # GEMM library, no nvcc
bash tests/build_q4k.sh                             # decode kernels, no nvcc
bash tests/q4k_otx_test.sh                          # decode vs CPU oracle
bash tests/q4k_exact_otx_test.sh                    # exact decode, four shapes
bash tests/q8_1_otx_test.sh                         # quantiser byte-identical
bash tests/ocblas_shape_gate.sh                     # no wrong GEMM answer, any shape
bash tests/otxas_arch_test.sh                       # cubin loads on sm_35, refused on sm_89
bash tests/sm80_container_test.sh                   # container round-trip + re-layout
bash tests/sass80_survey.sh                         # sm_80 instruction format
python3 tests/nvinfo_decode.py <cubin> --all        # EIATTR grammar on every kernel
tests/measure_guard.sh /tmp/ocblas_bench 1024 50    # a timing done properly
```

## Build and run the shipped libraries

| file | purpose |
|---|---|
| `tests/llamacpp_compile_probe.py` | feeds real llama.cpp CUDA files to libonvrtc and classifies where each stops |
| `tests/llamacpp_scope_census.py` | counts what llama.cpp CUDA sources actually use, so the subset boundary is measured |
| `tests/struct_layout_test.sh` | GATE: our struct field offsets must equal gcc offsetof for the same header |
| `tests/fixtures/ggml_tensor_probe.h` | the ggml_tensor-shaped struct both sides of the layout gate measure |
| `tests/cu_subset_test.c` | B1: 55 constructs - accepted ones checked against the PTX they must produce, refused ones against the message |
| `tests/cu_subset_test.sh` | B1 gate: builds libonvrtc and runs the subset conformance table |
| `tests/intrinsics_test.c` | B1 runtime: shared, vectors, atomics, shuffles, ballot, division and control flow vs a CPU reference |
| `tests/intrinsics_test.sh` | B1 runtime gate on hardware |
| `tests/build_ocblas.sh` | Builds libocblas.so from .otx with ocgen only; prints "nvcc was never invoked" |
| `tests/build_q4k.sh` | Builds the decode kernels (dp4a, exact float, q8_1, fp32 control) from .otx |
| `tests/build_ocudart.sh` | Builds libocudart and checks no NVIDIA entry appears in ldd |
| `tests/build_onvrtc.sh` | Builds libonvrtc (our runtime compiler) and runs its 24 checks |
| `libocudart/build_native.sh` | Builds the native libocudart variant and prints its export count |
| `otxas/build.sh` | Builds otxas, our cubin writer |

## Gates: a failing one is the next task

| file | purpose |
|---|---|
| `tests/no_nvidia_toolchain_test.sh` | R1: fails if nvcc/ptxas/nvdisasm/cuobjdump appear in code position |
| `tests/q4k_otx_test.sh` | Q4_K x q8_1 decode kernel vs the CPU oracle |
| `tests/q4k_exact_otx_test.sh` | exact float decode vs the CPU oracle, four shapes |
| `tests/q8_1_otx_test.sh` | q8_1 quantiser, byte-compared with a host reference |
| `tests/ocblas_shape_gate.sh` | no GEMM shape returns a wrong answer, including odd ldc |
| `tests/otxas_arch_test.sh` | cubin ELF contract, the sm_89 refusal, and both cards |
| `tests/sm80_container_test.sh` | cubin round-trip 20/20 then a re-laid-out image loaded by the driver |
| `tests/ocrt_cubin_test.sh` | our runtime loads a cubin for this GPU arch |
| `tests/otx_shfl_test.sh` | shfl.down reduces across a warp, on silicon |
| `tests/otx_dp4a_test.sh` | dp4a computes 30 for 0x01020304 squared-byte probe, on silicon |
| `tests/libocuda_gemm.sh` | GEMM executed through our driver API only, 0 of 4096 wrong |
| `tests/libocuda_run.sh` | libocuda executes a kernel |
| `tests/libocuda_test.sh` | driver API contract; refuses when there is no executor |
| `tests/lt_surface_test.sh` | cuBLASLt surface, 186 of 186 |
| `tests/pipeline_test.sh` | CUDA C through our own nvrtc to PTX to the GPU |
| `tests/nvdriver_escape_test.sh` | the 0xda escape protocol against a mock kernel |
| `tests/measure_guard.sh` | wrapper that refuses to report a benchmark taken on a busy card |
| `tests/reproducibility_test.sh` | this document lists every tracked file |

## MEASUREMENT tooling (no vendor tool, no GPU needed unless stated)

| file | purpose |
|---|---|
| `tests/fatbin_extract.py` | pull genuine cubins out of a CUDA library by parsing the container |
| `tests/sm80_reserialize.py` | parse and re-emit a cubin; --shift re-lays it out at new offsets |
| `tests/sm80_patch_text.py` | replace one .text with our own instructions, keeping the metadata |
| `tests/sass80_survey.sh` | instruction stride, control-word location, EXIT encoding |
| `tests/sass80_survey.py` | the survey itself |
| `tests/sass80_fields.py` | byte-cardinality survey that locates the opcode field |
| `tests/sass80_anchors.py` | instructions that recur across many kernels, and the field hypothesis test |
| `tests/nvinfo_decode.py` | EIATTR record decoder; --all asserts the grammar on every kernel section |
| `tests/cubin_bindiff.py` | structural bin diff of the fields a driver reads, for one kernel |
| `tests/sm80_minkernel.py` | build a minimal sm_80 cubin from measurements: our metadata, our instructions |
| `tests/sm80_patch_shdr.py` | rewrite one section-header field of a cubin (in place, refusing to shift the file) |
| `tests/sm80_patch_kernel_nvinfo.py` | rewrite one .nv.info record of a kernel, to degrade a working image |
| `tests/sm80_association_test.sh` | the .nv.info -> .text association, proven by degrading a vendor image |
| `tests/sm80_patch_text_bytes.py` | write instruction bytes into a cubin section without touching any header |
| `tests/sm80_minkernel_test.sh` | A1a gate: the driver reads OUR metadata; launch is still refused 701 |
| `tests/sm80_exit_silicon_test.sh` | our EXIT word runs to completion on hardware, with a garbage control |
| `tests/sm80_extract_kernel.py` | cut one kernel out of a cubin and re-emit a complete single-kernel module |
| `tests/helpers/launch_params.c` | the load/resolve/attribute/launch harness; dlopen, no CUDA toolkit |
| `tests/build_launch_params.sh` | build that harness into build/launch_params |
| `tests/make_own_cubin.sh` | build a corpus from this tree with otxas, no vendor images needed |
| `tests/control_field_census.py` | count stall/yield/barrier/reuse fields across every .text word in a corpus |
| `tests/two_kernels_test.sh` | one module, two kernels: both resolve and both run on hardware |
| `tests/aggregate_param_test.sh` | a by-value uint2 parameter reads both halves from the right offsets |
| `tests/fetch_vendor_cubins.sh` | vendor images as local RE input in .cache/ (gitignored, never committed) |
| `tests/no_nvidia_headers_test.sh` | R16: no vendor header is read, no vendor image is a dependency |
| `tests/write_channel_test.sh` | device memory filled, passed as parameters and read back (the write channel) |
| `tests/fixtures/rel16_zero.bin` | a 16-byte empty .nv.rel.action: its presence is load-critical, its content is not |
| `tests/sm80_onekernel_test.sh` | a module WE assemble loads, launches and syncs 0 with our instruction in it |
| `tests/sass80_effect_probe.sh` | classify an instruction word by what it does to a faulting kernel |
| `tests/sass80_harvest_words.py` | one real .text instruction word per opcode, with frequencies |
| `tests/sass80_write_probe.py` | substitute words into a completing kernel and watch a device buffer for writes |
| `tests/sass35_disasm_test.sh` | B2: our decoder round-trips every format we encode, and refuses what it cannot read |
| `tests/sass80_fuzz.py` | classify every candidate opcode by execution: accepted / 715 / 719 / loop |
| `tests/sm80_terminator_form_test.sh` | the terminator's exact form, with the near-miss forms refuted |
| `tests/onvrtc_options_test.c` | B3: each nvrtc option either changes the compiled output or is refused by name |
| `tests/onvrtc_options_test.sh` | B3: builds libonvrtc and runs the option gate |
| `tests/profiler_test.sh` | B4: a bandwidth report that explains itself by measuring two working-set sizes |
| `tests/crossarch_census.py` | the same kernel on three ISAs: instruction counts and opcode sets per arch |
| `tests/sass80_family_census.py` | occurrence and target statistics for the control-transfer opcode families |
| `tests/sass80_unguard.py` | map which instructions execute, by corrupting one at a time, and remove guards |
| `tests/spec_re_index_test.sh` | R13: every spec/re document is indexed and states method + evidence |
| `tests/gen_reproducibility_doc.py` | generates docs/REPRODUCIBILITY.md from the tree |
| `tests/cubin_load.c` | minimal dlopen driver loader: does the driver accept this image? |
| `tests/ocrt_cubin_test.c` | loads a cubin through our own runtime |

## Kernel generators (.otx), one per shipped kernel

| file | purpose |
|---|---|
| `tests/gen_q4k_otx.py` | Q4_K x q8_1 dp4a matvec, warp per row with shfl.down |
| `tests/gen_q4k_exact_otx.py` | exact float Q4_K matvec, mirrors the CUDA twin line for line |
| `tests/gen_q8_1_quantize_otx.py` | q8_1 activation quantiser |
| `tests/gen_fp32_matvec_otx.py` | plain fp32 matvec, the bandwidth control |
| `tests/gen_gemm_wide3_otx.py` | widest SGEMM tile |
| `tests/gen_gemm_wide2_otx.py` | mid SGEMM tile |
| `tests/gen_gemm_wide_edge_otx.py` | any-shape guarded GEMM |
| `tests/gen_gemm_f16_otx.py` | f16-input GEMM variants |

## Reference and measurement programs

| file | purpose |
|---|---|
| `tests/cublas_ref.c` | the cuBLAS baseline; needs three disciplines to be trustworthy |
| `tests/q4k_dp4a_bench.c` | decode microbenchmark, dp4a vs exact |
| `tests/q4k_gemv_test.c` | decode vs a CPU reference |
| `tests/ocblas_shape_gate_test.c` | the shape gate body |
| `tests/otx_shfl_test.c` | shfl reduction check |
| `tests/q8_1_otx_test.c` | quantiser byte comparison |
| `tests/q4k_otx_test.c` | decode comparison against the CPU oracle |
| `tests/q4k_exact_otx_test.c` | exact decode comparison, four shapes |
| `tests/otx_shfl_test.otx` | the shfl test kernel in our ISA |
| `tests/otx_dp4a_run.c` | dp4a probe runner |

## Libraries

| file | purpose |
|---|---|
| `libocblas/ocrt.c` | our runtime: module load, launch, copies, quantiser entry points |
| `libocblas/ocrt.h` | runtime interface used by every kernel harness |
| `libocblas/ocblas_host.c` | cuBLAS entry points on top of ocrt |
| `libocblas/ocblas_launch.c` | GEMM launch and dispatch chain |
| `libocblas/ocblas_lt.c` | cuBLASLt surface |
| `libocblas/ocq4k_host.c` | decode kernels: loads three ocgen modules and nothing else |
| `libocblas/ocquant.h` | Q4_K block layout and the CPU dequantiser used as the oracle |
| `libocblas/ocabi.h` | the cuBLAS ABI we export |
| `otxas/otxas.c` | cubin writer: ELF64 from SASS words, arch-parametric, refuses what it cannot encode |

## Specs (what is measured, and what was refuted)

| file | purpose |
|---|---|
| `spec/oc-0025-otxas-elf-contract.md` | the cubin ELF contract, container proof, sm_80 format, EIATTR grammar |
| `spec/oc-0023-llamacpp-hot-path.md` | the decode path: probes, dp4a, the misaligned-byte defect, shfl |
| `spec/oc-0022-*.md` | GEMM: four bugs, vendor RE, pipeline, swizzle, retraction |
| `docs/ROADMAP.md` | the plan, the rules, and what to do next |
| `STATUS.md` | what is claimed per component, with the evidence |

## Tracked files not covered by a group above

| file | first header line |
|---|---|
| `.github/workflows/ci.yml` | CI: build the workspace with zero third-party crates, then run every gate that does not need a GPU. Hardware checks live in STATUS.md and skip themsel |
| `achievements.sh` | achievements.sh — verify OpenCUDA levels by running real checks. Every level must be PROVEN here; nothing is self-assessed. |
| `libocblas/fp32_matvec.otx` | fp32 row dot product - the bandwidth control for the decode benchmarks. Generated by tests/gen_fp32_matvec_otx.py; built by tests/build_q4k.sh; no NVI |
| `libocblas/gemm.otx` | Register-blocked SGEMM (4x4 per thread) - the always-exact fallback. Built by tests/build_ocblas.sh. Every other GEMM tile falls back to this one when |
| `libocblas/gemm_fh.otx` | f16 x f32 -> f32 GEMM. Built by tests/build_ocblas.sh; exact including odd shapes (spec/oc-0021). |
| `libocblas/gemm_hf.otx` | f32 x f16 -> f32 GEMM. Built by tests/build_ocblas.sh; exact including odd shapes. |
| `libocblas/gemm_hh.otx` | f16 x f16 -> f32 GEMM. Built by tests/build_ocblas.sh; exact including odd shapes. |
| `libocblas/gemm_tiled.otx` | Tiled 32x32 shared-memory SGEMM, the first correct tiled kernel. Built by tests/build_ocblas.sh; exact at 64^3 and 128^3 (spec/oc-0020). |
| `libocblas/gemm_v2.otx` | Tiled v2, 32x32 tile: exact, and the default for shapes the wide kernels refuse. Built by tests/build_ocblas.sh; gate: tests/ocblas_shape_gate.sh. |
| `libocblas/gemm_wide.otx` | 64x64 tile SGEMM. Built by tests/build_ocblas.sh. Four real bugs were found in its first draft (spec/oc-0022); the dispatch chain refuses to use it fo |
| `libocblas/gemm_wide2.otx` | 128x64 tile, k-block 32, one stage. Built by tests/build_ocblas.sh. An earlier '6% regression' claim about this kernel was retracted: ten runs of 50 s |
| `libocblas/gemm_wide3.otx` | 128x64 tile, k-block 8, two stages, conflict-free B mapping - the fastest GEMM. Built by tests/build_ocblas.sh. Measured 7977 GFLOP/s at 1024^3 on the |
| `libocblas/gemm_wide_edge.otx` | Guarded any-shape SGEMM: scalar bounds-checked fills, guarded stores, k rounded up. Built by tests/build_ocblas.sh; exact at 1x1x1, 100x76x100, 127x63 |
| `libocblas/ocq4k_kernel.cu` | NOT BUILT. This file is not compiled by anything in this tree and must not be: the shipped Q4_K kernels are libocblas/q4k_dp4a.otx, q4k_exact.otx, q8_ |
| `libocblas/q4k_dp4a.otx` | Q4_K x q8_1 matvec with dp4a - llama.cpp's decode hot path. One warp per row, lane-strided, five shfl.down steps, no shared memory. Built by tests/bui |
| `libocblas/q4k_exact.otx` | Exact float Q4_K matvec - the same algorithm without quantising the activations. Mirrors the CUDA twin line for line so the two can be diffed. Built b |
| `libocblas/q8_1.otx` | q8_1 activation quantiser: amax via xor butterfly, d = amax/127, lrintf, four bytes per word. Built by tests/build_q4k.sh; gate: tests/q8_1_otx_test.s |
| `libocblas/tiledump.otx` | Diagnostic: dumps a tile of the input so a GEMM's A fill can be checked against the host. Developer tool, built by tests/build_ocblas.sh. Not part of  |
| `libocblas/transform.otx` | cuBLASLt matrixTransform equivalent. Built by tests/build_ocblas.sh; measured 12.5x faster than cublasLtMatrixTransform (0.21 vs 2.56 ms). |
| `libocuda/build.sh` | Build libocuda — the dependency-free CUDA driver API replacement. The C file is a symbol table; all rules live in ocuda-core (Rust). |
| `libocuda/ocuda_abi.c` | libocuda — OpenCUDA's dependency-free replacement for the CUDA driver API. |
| `libocuda/ocuda_escape_client.c` | ocuda_escape_client.c — userspace client for the OpenCUDA escape (0xda) we patched into nvdriver. |
| `libocuda/ocuda_exec.c` | ocuda_exec.c — the execute backend for libocuda. |
| `libocuda/ocuda_exec.h` | ifndef OCUDA_EXEC_H define OCUDA_EXEC_H |
| `libocuda/opencuda_escape.h` | opencuda_escape.h — the userspace side of the OpenCUDA kernel-driver escape. |
| `libocuda/run_tests.sh` | Build libocuda and run its contract test. |
| `libocudart/cuda_device_prop.h` | cuda_device_prop.h - OUR definition of CUDA's public cudaDeviceProp. |
| `libocudart/oc_devattr.h` | oc_devattr.h - CUdevice_attribute ids, PARSED FROM cuda.h, not recalled. Mapped so our driver and the caller agree on which question a number asks. |
| `libocudart/oc_submit_stub.c` | oc_submit_stub.c — kernel-submission half of ocrt, for the ZERO-NVIDIA build. |
| `libocudart/ocudart.c` | ocudart — libcudart-compatible runtime implemented over ocrt. |
| `libocudart/ocudart.h` | ocudart — a libcudart-compatible runtime over ocrt. |
| `libocudart/ocudart_graph.c` | ocudart_graph.c — stream graph capture, instantiation and replay. |
| `libocudart/ocudart_int.h` | Internal types shared by ocudart.c and ocudart_graph.c. Not installed, not public: a caller sees cudaStream_t as void*, exactly as libcudart presents  |
| `ocbench/src/main.rs` | ! ocbench-launch — behavioural spec of the CUDA driver API by measurement. ! |
| `ocbench/src/sched.rs` | ! ocsched-demo — dispatch work to a *persistent* kernel. No launch per dispatch. ! |
| `occublas-core/src/context.rs` | ! Global, flag-gated state — from `spec/re/libcublas.md` §12 only. ! |
| `occublas-core/src/dispatch.rs` | ! The retry loop and global callback hook, from `spec/re/libcublas.md` §13 only. ! |
| `occublas-core/src/lib.rs` | ! occublas-core — clean-room semantics for `libcublas`, in Rust. ! |
| `occublas-core/src/lt.rs` | ! cuBLASLt descriptor core — from `spec/re/libcublaslt.md` only. ! |
| `occublas-core/src/sgemm.rs` | ! SGEMM semantics — from `spec/re/libcublas.md` §1, §2 and §8 only. ! |
| `occublas-core/src/stream.rs` | ! Stream association — from `spec/re/libcublas.md` §8 and §12 only. ! |
| `ocdrm/src/main.rs` | ! ocdrm-probe — talk to the kernel graphics driver directly, no vendor library. ! |
| `ocgen/src/cu.rs` | ! `.cu` frontend — a hand-written parser+lowering for a defined CUDA subset, ! producing our own `.otx` IR (never PTX directly, never clang/LLVM). |
| `ocgen/src/lib.rs` | ! ocgen — a pure-Rust PTX emitter. ! |
| `ocgen/src/main.rs` | ! ocgen CLI — `.otx` source of record, PTX as an optional backend. ! |
| `ocgen/src/otx.rs` | ! `.otx` — OpenCUDA Target eXecutable, our own textual ISA (v1). ! |
| `ocgen/src/sass.rs` | ! Clean-room Kepler (sm_35) SASS encoder. ! |
| `ocmc/src/lib.rs` | ! `.oc` container — OpenCUDA interchange format, v1. ! |
| `ocmc/src/main.rs` | ! ocmc — OpenCUDA `.oc` toolchain CLI. ! |
| `ocring/src/lib.rs` | ! ocring — user-space GPU submission ring. ! |
| `ocring/src/main.rs` | ! ocring-bench — what does a submission actually cost on the CPU? ! |
| `ocuda-core/src/abi.rs` | ! The measured calling convention for the 17 minimal-path entry points. ! |
| `ocuda-core/src/capi.rs` | ! C ABI facade over `ocuda-core`. ! |
| `ocuda-core/src/context.rs` | ! Context and attribute entry points — from `spec/re/libcuda.md` §11, §16 and the ABI table. ! |
| `ocuda-core/src/device.rs` | ! Device enumeration — from `spec/re/libcuda.md` §12 only. ! |
| `ocuda-core/src/entry.rs` | ! The universal driver entry protocol — from `spec/re/libcuda.md` §11 only. ! |
| `ocuda-core/src/lib.rs` | ! ocuda-core — clean-room semantics for `libcuda`, in Rust. ! |
| `ocuda-core/src/memory.rs` | ! The memory family — from `spec/re/libcuda.md` §11, §15, §16 only. ! |
| `ocuda-core/src/module.rs` | ! Modules and kernel launch — from `spec/re/libcuda.md` §11, §16 and `spec/re/libcuda-abi.txt`. ! |
| `ocuda-core/src/state.rs` | ! The universal state accessor — from `spec/re/libcuda.md` §15 only. ! |
| `ocudart-core/src/capi.rs` | ! C ABI facade over the clean-room core. ! |
| `ocudart-core/src/capture.rs` | ! Clean-room stream-capture semantics, from `spec/re/libcudart.md` §10 only. ! |
| `ocudart-core/src/event.rs` | ! Clean-room event semantics, from `spec/re/libcudart.md` §15–16 only. ! |
| `ocudart-core/src/gate.rs` | ! The shared API gate, from `spec/re/libcudart.md` §11 only. ! |
| `ocudart-core/src/handle.rs` | ! The three-level runtime object model, from `spec/re/libcudart.md` §13 only. ! |
| `ocudart-core/src/launch.rs` | ! Kernel launch argument shapes, from `spec/re/libcudart.md` §19 only. ! |
| `ocudart-core/src/lib.rs` | ! ocudart-core — clean-room runtime semantics for OpenCUDA, in Rust. ! |
| `ocudart-core/src/lifecycle.rs` | ! Lifecycle and query entry points, from `spec/re/libcudart.md` §20 only. ! |
| `ocudart-core/src/memcpy.rs` | ! Clean-room `cudaMemcpy` semantics for OpenCUDA. ! |
| `onvrtc/src/lib.rs` | ! Clean-room `libnvrtc` — runtime compilation of `.cu` with **OpenCUDA's own compiler**. ! |
| `open-furylibcuda/src/lib.rs` | ! open-furylibcuda — OpenCUDA driver-API runtime. ! |
| `open-furylibcuda/src/native.rs` | ! Native backend — talks to the GPU through the kernel graphics driver, with **no NVIDIA ! user-space library**. This is the backend that makes OpenCU |
| `otxas/otxas` | (binary) |
| `py/oc/__init__.py` | oc — Python authoring frontend for OpenCUDA. |
| `py/oc/__main__.py` | oc: the Python front end. `python3 -m oc <file>` compiles .otx/.cu to a runnable form. |
| `py/oc/__pycache__/__init__.cpython-314.pyc` | (binary) |
| `py/oc/__pycache__/__main__.cpython-314.pyc` | (binary) |
| `py/selftest.py` | Emit every Python-authored kernel as .otx, then prove `ocgen` accepts it. |
| `tests/__pycache__/sass80_write_probe.cpython-314.pyc` | (binary) |
| `tests/__pycache__/sm80_reserialize.cpython-314.pyc` | (binary) |
| `tests/abi_gen.py` | Generate an ABI check from libocblas/ocabi.h. |
| `tests/accdump.otx` | Diagnostic: writes the accumulator tile so a GEMM's partial sums can be compared on the host. Diagnostic kernel: not part of any shipped path, kept fo |
| `tests/aggregate_param_test.c` | Does a by-value `uint2` parameter read its two halves from the right places? |
| `tests/bench_wide.c` | Timing for oc_gemm_wide vs oc_gemm_v2 on the same driver path. include <stdio.h> |
| `tests/cu_ops.cu` | Exercises the .cu frontend additions: float subtraction, register-register integer multiply, `while` with a `<=` condition, and float reassignment. |
| `tests/cu_ops_test.c` | GPU test for tests/cu_ops.cu, compiled by our ocgen. usage: cu_ops_test <cu_ops.ptx> |
| `tests/cubin_write.c` | cubin_write — otxas stage 1. Emits a loadable cubin from encoded instruction words. Every byte here is either encoded by ocgen/src/sass.rs or measured |
| `tests/dropin_test.cu` | Drop-in test: this file is written against NVIDIA's headers and calls the vendor API. It is compiled ONCE, linked against the real -lcublas, and never |
| `tests/dynamic_shared_test.sh` | `extern __shared__ T smem[];` with TWO aliased pointers into the same window, dereferenced through the pointers. Two things had to be got right for th |
| `tests/embed_ptx.py` | Embed a PTX file as a NUL-terminated C string that oc_module_load can accept. |
| `tests/fixtures/aggregate_param.cu` | Two aggregate cases that both used to be wrong, in ONE module (which is itself the multi-kernel feature). |
| `tests/fixtures/local_array.cu` | A local array indexed at RUNTIME. This used to be refused ("the ISA has no local memory"): the array lived in registers, so only a constant index coul |
| `tests/fixtures/two_kernels.cu` | *(no header comment)* |
| `tests/gemm_abdump.otx` | Diagnostic: dumps both A and B tiles after staging, to find a fill that ignores its block offset. Diagnostic kernel: not part of any shipped path, kep |
| `tests/gemm_acc4.otx` | Diagnostic: four-accumulator variant, kept because it measured slower and was reverted (spec/oc-0022). Diagnostic kernel: not part of any shipped path |
| `tests/gemm_acc_dump.otx` | Diagnostic: accumulator dump used while bisecting the wide-tile bugs. Diagnostic kernel: not part of any shipped path, kept for bisecting. |
| `tests/gemm_fill2.otx` | Diagnostic: shared-memory fill probe for the 64x64 tile. Diagnostic kernel: not part of any shipped path, kept for bisecting. |
| `tests/gemm_traj.otx` | Diagnostic: records the accumulation trajectory, used to prove the k-block indexing bug. Diagnostic kernel: not part of any shipped path, kept for bis |
| `tests/gemm_v2_bench.c` | include <stdio.h> include <stdlib.h> |
| `tests/gemm_v2_blocks_test.c` | gemm_v2 with PER-BLOCK error reporting. |
| `tests/gemm_wide2_test.sh` | oc_gemm_wide2: the vendor's 128x64 tile. Exactness first, then timing at a size where the measurement is stable (50 iterations x several runs - a sing |
| `tests/gemm_wide_edge_test.sh` | oc_gemm_wide_edge must be exact for ANY shape, including 1x1x1. The grid must be a CEILING: 100/64 is 1, and truncating it drops a tile while looking  |
| `tests/gemm_wide_test.c` | oc_gemm_wide, the 64x64 / 8x8-accumulator kernel, checked against a CPU reference. The tile-level harness (gemm_wide_tile.sh) already proves the fills |
| `tests/gemm_wide_test.sh` | Verify oc_gemm_wide end to end. Run gemm_wide_tile.sh first when it fails: that says whether the fills or the product are at fault. |
| `tests/gemm_wide_tile.sh` | Localise oc_gemm_wide's error: dump the shared tiles and compare cell-by-cell. |
| `tests/gemm_wide_tile_test.c` | oc_gemm_wide TILE DUMP test (spec/oc-0022 section 8, step 1). |
| `tests/gen_gemm_otx.py` | Generate libocblas/gemm.otx — a 4x4 register-blocked GEMM in OpenCUDA's ISA. |
| `tests/gen_gemm_tiled_otx.py` | Generate libocblas/gemm_tiled.otx — shared-memory tiled SGEMM in OpenCUDA's ISA. |
| `tests/gen_gemm_v2_otx.py` | Generate libocblas/gemm_v2.otx — SGEMM to the vendor SASS spec (oc-0007 section 5). |
| `tests/gen_gemm_wide_dump.py` | oc_gemm_wide - 64x64 tile, 8x8 accumulators per thread, 64 threads (spec/oc-0022). |
| `tests/gen_gemm_wide_edge_v4_otx.py` | oc_gemm_wide_edge - the 64x64 tile with 8x8 accumulators, for ANY m, n and k. |
| `tests/gen_gemm_wide_otx.py` | oc_gemm_wide - 64x64 tile, 8x8 accumulators per thread, 64 threads (spec/oc-0022). |
| `tests/gen_q4k_otx_nored.py` | oc_q4k_matvec_otx - the Q4_K x q8_1 matvec in our own ISA, so the decode path needs no nvcc. |
| `tests/libocuda_gemm_test.c` | A REAL GEMM THROUGH OUR DRIVER API. |
| `tests/libocuda_run_test.c` | libocuda EXECUTES: our driver API, a kernel compiled by our compiler, checked against a CPU reference. |
| `tests/libocuda_test.c` | Proves libocuda answers the measured contract without any NVIDIA library. |
| `tests/link_ptx.py` | Link several ocgen-emitted PTX files into one module. |
| `tests/local_array_test.sh` | A local array with a RUNTIME index must live in local memory and be correct on hardware. Expects 30 = 0+1+4+9+16. A register-file array would have to  |
| `tests/local_struct_array_test.sh` | `struct { float v[4]; } c;` - a struct with an ARRAY member. It cannot live in a register (four words, any index), so it gets a LOCAL frame and every  |
| `tests/lt_batched_transform_test.c` | Batched cublasLtMatrixTransform: A and C batched, B shared across batches. Previously ANY batch_count > 1 was refused, which is most real framework us |
| `tests/lt_device_scalar_test.c` | cublasLtMatmul with alpha/beta in DEVICE memory. llama.cpp always passes host scalars, but a framework that keeps its scales on the device got NOT_SUP |
| `tests/lt_transform_bench.c` | Device vs host transform, on the same data, with the path that actually ran reported rather than assumed. |
| `tests/lt_transform_test.c` | cublasLtMatrixTransform: layout conversion with transpose, alpha and beta. Before this existed the call returned NOT_SUPPORTED, so any framework handi |
| `tests/lt_validate_test.c` | cublasLtMatmul's validation ORDER, taken from the vendor assembly (spec/re/libcublaslt.md §7): handle, then compute descriptor, then alpha, then layou |
| `tests/ocblas_abi_test.c` | Exercises the cuBLAS ABI through OUR header and OUR runtime. No NVIDIA headers, no libcudart, no libcublas in the link line. |
| `tests/ocblas_bench.c` | Throughput of our own GEMM, plus a long run so utilisation can be sampled. include <stdio.h> |
| `tests/ocblas_f16_test.c` | Half-precision-input GEMM through cublasGemmEx (oc_gemm_hh/_fh/_hf): A/B may be f16, accumulation and C are f32. Exact dyadic test values, so the |
| `tests/ocuda_escape_client_test.c` | The 0xda escape protocol, exercised against a mock kernel — no GPU, no nvidia_rs.ko. |
| `tests/ocudart_graph_test.c` | Graph capture -> instantiate -> replay. This is the path llama.cpp takes (spec/oc-0013 §2), and before this it was a hard gap. |
| `tests/ocudart_kernel_capture_test.c` | Kernel launches must be capturable and replayable, not only copies. This is the part of graph capture llama.cpp actually uses. Argument values are cop |
| `tests/ocudart_native_test.c` | libocudart with NO NVIDIA library at all. |
| `tests/ocudart_pinned_test.c` | Pinned host memory must be real: cudaHostGetDevicePointer has to return a device address for it, and transfers should not be slower than malloc'd memo |
| `tests/ocudart_test.c` | ocudart: events, streams, memory and occupancy over our own runtime. include <stdio.h> |
| `tests/onvrtc_test.c` | Does our nvrtc actually compile CUDA C with NO NVIDIA compiler? |
| `tests/opencuda_escape_test.c` | Layout assertion for the OpenCUDA kernel escape parameter block. |
| `tests/otx_fault_bisect.c` | Same sequence as the failing test, step by step, with a DtoH after each stage. include <stdio.h> |
| `tests/pipeline_test.c` | THE WHOLE CHAIN, END TO END, WITH NO NVIDIA COMPILER ANYWHERE: |
| `tests/probe_one.py` | Compile ONE real .cu through libonvrtc and print the first error with its source text. |
| `tests/prop_layout_test.c` | Does OUR cudaDeviceProp agree with NVIDIA's, field for field? |
| `tests/q4k_bench.c` | Q4_K GEMV throughput vs an fp32 GEMV, using our runtime only. include <stdio.h> |
| `tests/q4k_gen.c` | Deterministic block generator + OUR dequantisation (libocblas/ocquant.h). Writes raw block bytes to argv[1] and prints our float bits to stdout. |
| `tests/q4k_oracle.c` | BLACK-BOX ORACLE ONLY — never shipped, never linked into libocblas. Reads the same block bytes and dequantises them with the reference |
| `tests/re_manifest.sh` | Enumerate every NVIDIA binary in a tree and record identifying, hashable facts. Tool-grade inventory: size, SHA-256, ELF class/type, section and symbo |
| `tests/run_cu_ops_test.sh` | .cu frontend GPU test: our ocgen compiles tests/cu_ops.cu (float sub, int reg-reg mul, while, <=) to PTX; our runtime launches it. No nvcc/clang. |
| `tests/sass80_harvest_store.py` | Name a memory-WRITING instruction by its effect, without synthesising an encoding. |
| `tests/sass_from_compute_cache.py` | READ SASS FOR OUR OWN KERNELS: the driver's compute cache is a labelled corpus. |
| `tests/shared_multidim_test.sh` | `__shared__ float tile[2][4][5];` - a MULTI-DIMENSIONAL shared array, and a PARTIAL index used as a pointer (`const float * p = (const float *) tile[0 |
| `tests/tiledump.otx` | Diagnostic: tile dump for the tiled v2 kernel. Diagnostic kernel: not part of any shipped path, kept for bisecting. |
| `tests/two_kernels_test.c` | Two kernels in ONE module: does our PTX with two `.entry` blocks load, and can BOTH be launched? |
| `tests/vadd_capture.otx` | Diagnostic: vadd that writes its inputs as well as its output, so a harness bug can be told from a kernel bug. Diagnostic kernel: not part of any ship |
| `tests/vendor_sgemm_bench.cpp` | Baseline: the vendor's own cuBLAS SGEMM, same sizes, same machine. Host-only, so g++ is enough. This is the number any claim must be measured |

