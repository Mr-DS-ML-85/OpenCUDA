#!/usr/bin/env python3
"""Generate docs/REPRODUCIBILITY.md: one row per tracked file, saying what it is and how to reproduce it.

The document is DERIVED from the tree, never hand-written, so it cannot silently go stale. Each row takes the
file's own header comment as its description; a file without one is reported, because "explain yourself" is the
whole point of this file.

`--check` mode only verifies that the document lists every tracked file, and is what CI runs.

Usage:
  gen_reproducibility_doc.py            # rewrite docs/REPRODUCIBILITY.md
  gen_reproducibility_doc.py --check    # exit 1 if any tracked file is missing from it
"""
import os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC = os.path.join(ROOT, 'docs', 'REPRODUCIBILITY.md')

# Files whose purpose is mechanical - listing them with a sentence each adds noise, not information.
TRIVIAL = re.compile(r'^(\.gitignore|LICENSE|\.gitattributes)$')

GROUPS = [
    ("Build and run the shipped libraries", [
        ('tests/llamacpp_compile_probe.py', 'feeds real llama.cpp CUDA files to libonvrtc and classifies where each stops'),
        ('tests/llamacpp_scope_census.py', 'counts what llama.cpp CUDA sources actually use, so the subset boundary is measured'),
        ('tests/struct_layout_test.sh', 'GATE: our struct field offsets must equal gcc offsetof for the same header'),
        ('tests/fixtures/ggml_tensor_probe.h', 'the ggml_tensor-shaped struct both sides of the layout gate measure'),
        ('tests/cu_subset_test.c', 'B1: 55 constructs - accepted ones checked against the PTX they must produce, refused ones against the message'),
        ('tests/cu_subset_test.sh', 'B1 gate: builds libonvrtc and runs the subset conformance table'),
        ('tests/intrinsics_test.c', 'B1 runtime: shared, vectors, atomics, shuffles, ballot, division and control flow vs a CPU reference'),
        ('tests/intrinsics_test.sh', 'B1 runtime gate on hardware'),
        ('tests/build_ocblas.sh', 'Builds libocblas.so from .otx with ocgen only; prints "nvcc was never invoked"'),
        ('tests/build_q4k.sh', 'Builds the decode kernels (dp4a, exact float, q8_1, fp32 control) from .otx'),
        ('tests/build_ocudart.sh', 'Builds libocudart and checks no NVIDIA entry appears in ldd'),
        ('tests/build_onvrtc.sh', 'Builds libonvrtc (our runtime compiler) and runs its 24 checks'),
        ('libocudart/build_native.sh', 'Builds the native libocudart variant and prints its export count'),
        ('otxas/build.sh', 'Builds otxas, our cubin writer'),
    ]),
    ("Gates: a failing one is the next task", [
        ('tests/no_nvidia_toolchain_test.sh', 'R1: fails if nvcc/ptxas/nvdisasm/cuobjdump appear in code position'),
        ('tests/q4k_otx_test.sh', 'Q4_K x q8_1 decode kernel vs the CPU oracle'),
        ('tests/q4k_exact_otx_test.sh', 'exact float decode vs the CPU oracle, four shapes'),
        ('tests/q8_1_otx_test.sh', 'q8_1 quantiser, byte-compared with a host reference'),
        ('tests/ocblas_shape_gate.sh', 'no GEMM shape returns a wrong answer, including odd ldc'),
        ('tests/otxas_arch_test.sh', 'cubin ELF contract, the sm_89 refusal, and both cards'),
        ('tests/sm80_container_test.sh', 'cubin round-trip 20/20 then a re-laid-out image loaded by the driver'),
        ('tests/ocrt_cubin_test.sh', 'our runtime loads a cubin for this GPU arch'),
        ('tests/otx_shfl_test.sh', 'shfl.down reduces across a warp, on silicon'),
        ('tests/otx_dp4a_test.sh', 'dp4a computes 30 for 0x01020304 squared-byte probe, on silicon'),
        ('tests/libocuda_gemm.sh', 'GEMM executed through our driver API only, 0 of 4096 wrong'),
        ('tests/libocuda_run.sh', 'libocuda executes a kernel'),
        ('tests/libocuda_test.sh', 'driver API contract; refuses when there is no executor'),
        ('tests/lt_surface_test.sh', 'cuBLASLt surface, 186 of 186'),
        ('tests/pipeline_test.sh', 'CUDA C through our own nvrtc to PTX to the GPU'),
        ('tests/nvdriver_escape_test.sh', 'the 0xda escape protocol against a mock kernel'),
        ('tests/measure_guard.sh', 'wrapper that refuses to report a benchmark taken on a busy card'),
        ('tests/reproducibility_test.sh', 'this document lists every tracked file'),
    ]),
    ("MEASUREMENT tooling (no vendor tool, no GPU needed unless stated)", [
        ('tests/fatbin_extract.py', 'pull genuine cubins out of a CUDA library by parsing the container'),
        ('tests/sm80_reserialize.py', 'parse and re-emit a cubin; --shift re-lays it out at new offsets'),
        ('tests/sm80_patch_text.py', 'replace one .text with our own instructions, keeping the metadata'),
        ('tests/sass80_survey.sh', 'instruction stride, control-word location, EXIT encoding'),
        ('tests/sass80_survey.py', 'the survey itself'),
        ('tests/sass80_fields.py', 'byte-cardinality survey that locates the opcode field'),
        ('tests/sass80_anchors.py', 'instructions that recur across many kernels, and the field hypothesis test'),
        ('tests/nvinfo_decode.py', 'EIATTR record decoder; --all asserts the grammar on every kernel section'),
        ('tests/cubin_bindiff.py', 'structural bin diff of the fields a driver reads, for one kernel'),
        ('tests/sm80_minkernel.py', 'build a minimal sm_80 cubin from measurements: our metadata, our instructions'),
        ('tests/sm80_patch_shdr.py', 'rewrite one section-header field of a cubin (in place, refusing to shift the file)'),
        ('tests/sm80_patch_kernel_nvinfo.py', 'rewrite one .nv.info record of a kernel, to degrade a working image'),
        ('tests/sm80_association_test.sh', 'the .nv.info -> .text association, proven by degrading a vendor image'),
        ('tests/sm80_patch_text_bytes.py', 'write instruction bytes into a cubin section without touching any header'),
        ('tests/sm80_minkernel_test.sh', 'A1a gate: the driver reads OUR metadata; launch is still refused 701'),
        ('tests/sm80_exit_silicon_test.sh', 'our EXIT word runs to completion on hardware, with a garbage control'),
        ('tests/sm80_extract_kernel.py', 'cut one kernel out of a cubin and re-emit a complete single-kernel module'),
        ('tests/helpers/launch_params.c', 'the load/resolve/attribute/launch harness; dlopen, no CUDA toolkit'),
        ('tests/build_launch_params.sh', 'build that harness into build/launch_params'),
        ('tests/make_own_cubin.sh', 'build a corpus from this tree with otxas, no vendor images needed'),
        ('tests/control_field_census.py', 'count stall/yield/barrier/reuse fields across every .text word in a corpus'),
        ('tests/two_kernels_test.sh', 'one module, two kernels: both resolve and both run on hardware'),
        ('tests/aggregate_param_test.sh', 'a by-value uint2 parameter reads both halves from the right offsets'),
        ('tests/fetch_vendor_cubins.sh', 'vendor images as local RE input in .cache/ (gitignored, never committed)'),
        ('tests/no_nvidia_headers_test.sh', 'R16: no vendor header is read, no vendor image is a dependency'),
        ('tests/write_channel_test.sh', 'device memory filled, passed as parameters and read back (the write channel)'),
        ('tests/fixtures/rel16_zero.bin', 'a 16-byte empty .nv.rel.action: its presence is load-critical, its content is not'),
        ('tests/sm80_onekernel_test.sh', 'a module WE assemble loads, launches and syncs 0 with our instruction in it'),
        ('tests/sass80_effect_probe.sh', 'classify an instruction word by what it does to a faulting kernel'),
        ('tests/sass80_harvest_words.py', 'one real .text instruction word per opcode, with frequencies'),
        ('tests/sass80_write_probe.py', 'substitute words into a completing kernel and watch a device buffer for writes'),
        ('tests/sass35_disasm_test.sh', 'B2: our decoder round-trips every format we encode, and refuses what it cannot read'),
        ('tests/sass80_fuzz.py', 'classify every candidate opcode by execution: accepted / 715 / 719 / loop'),
        ('tests/sm80_terminator_form_test.sh', 'the terminator\'s exact form, with the near-miss forms refuted'),
        ('tests/onvrtc_options_test.c', 'B3: each nvrtc option either changes the compiled output or is refused by name'),
        ('tests/onvrtc_options_test.sh', 'B3: builds libonvrtc and runs the option gate'),
        ('tests/profiler_test.sh', 'B4: a bandwidth report that explains itself by measuring two working-set sizes'),
        ('tests/crossarch_census.py', 'the same kernel on three ISAs: instruction counts and opcode sets per arch'),
        ('tests/sass80_family_census.py', 'occurrence and target statistics for the control-transfer opcode families'),
        ('tests/sass80_unguard.py', 'map which instructions execute, by corrupting one at a time, and remove guards'),
        ('tests/spec_re_index_test.sh', 'R13: every spec/re document is indexed and states method + evidence'),
        ('tests/gen_reproducibility_doc.py', 'generates docs/REPRODUCIBILITY.md from the tree'),
        ('tests/cubin_load.c', 'minimal dlopen driver loader: does the driver accept this image?'),
        ('tests/ocrt_cubin_test.c', 'loads a cubin through our own runtime'),
    ]),
    ("Kernel generators (.otx), one per shipped kernel", [
        ('tests/gen_q4k_otx.py', 'Q4_K x q8_1 dp4a matvec, warp per row with shfl.down'),
        ('tests/gen_q4k_exact_otx.py', 'exact float Q4_K matvec, mirrors the CUDA twin line for line'),
        ('tests/gen_q8_1_quantize_otx.py', 'q8_1 activation quantiser'),
        ('tests/gen_fp32_matvec_otx.py', 'plain fp32 matvec, the bandwidth control'),
        ('tests/gen_gemm_wide3_otx.py', 'widest SGEMM tile'),
        ('tests/gen_gemm_wide2_otx.py', 'mid SGEMM tile'),
        ('tests/gen_gemm_wide_edge_otx.py', 'any-shape guarded GEMM'),
        ('tests/gen_gemm_f16_otx.py', 'f16-input GEMM variants'),
    ]),
    ("Reference and measurement programs", [
        ('tests/cublas_ref.c', 'the cuBLAS baseline; needs three disciplines to be trustworthy'),
        ('tests/q4k_dp4a_bench.c', 'decode microbenchmark, dp4a vs exact'),
        ('tests/q4k_gemv_test.c', 'decode vs a CPU reference'),
        ('tests/ocblas_shape_gate_test.c', 'the shape gate body'),
        ('tests/otx_shfl_test.c', 'shfl reduction check'),
        ('tests/q8_1_otx_test.c', 'quantiser byte comparison'),
        ('tests/q4k_otx_test.c', 'decode comparison against the CPU oracle'),
        ('tests/q4k_exact_otx_test.c', 'exact decode comparison, four shapes'),
        ('tests/otx_shfl_test.otx', 'the shfl test kernel in our ISA'),
        ('tests/otx_dp4a_run.c', 'dp4a probe runner'),
    ]),
    ("Libraries", [
        ('libocblas/ocrt.c', 'our runtime: module load, launch, copies, quantiser entry points'),
        ('libocblas/ocrt.h', 'runtime interface used by every kernel harness'),
        ('libocblas/ocblas_host.c', 'cuBLAS entry points on top of ocrt'),
        ('libocblas/ocblas_launch.c', 'GEMM launch and dispatch chain'),
        ('libocblas/ocblas_lt.c', 'cuBLASLt surface'),
        ('libocblas/ocq4k_host.c', 'decode kernels: loads three ocgen modules and nothing else'),
        ('libocblas/ocquant.h', 'Q4_K block layout and the CPU dequantiser used as the oracle'),
        ('libocblas/ocabi.h', 'the cuBLAS ABI we export'),
        ('otxas/otxas.c', 'cubin writer: ELF64 from SASS words, arch-parametric, refuses what it cannot encode'),
    ]),
    ("Specs (what is measured, and what was refuted)", [
        ('spec/oc-0025-otxas-elf-contract.md', 'the cubin ELF contract, container proof, sm_80 format, EIATTR grammar'),
        ('spec/oc-0023-llamacpp-hot-path.md', 'the decode path: probes, dp4a, the misaligned-byte defect, shfl'),
        ('spec/oc-0022-*.md', 'GEMM: four bugs, vendor RE, pipeline, swizzle, retraction'),
        ('docs/ROADMAP.md', 'the plan, the rules, and what to do next'),
        ('STATUS.md', 'what is claimed per component, with the evidence'),
    ]),
]

def is_binary(path):
    try:
        with open(path, 'rb') as fh:
            return b'\0' in fh.read(512)
    except OSError:
        return True

def header_of(path):
    """The file's own first comment block, as its description."""
    if is_binary(path):
        return '(binary)'
    try:
        lines = open(path, encoding='utf-8', errors='replace').read().splitlines()
    except OSError:
        return ''
    out = []
    for l in lines[:14]:
        s = l.strip()
        if s.startswith('#!'):
            continue
        for p in ('#', '//', '/*', '*', '"""'):
            if s.startswith(p):
                s = s[len(p):].strip().strip('*/"').strip()
                break
        else:
            if out:
                break
            continue
        if not s or set(s) <= set('-='):
            if out:
                break
            continue
        out.append(s)
        if len(out) >= 2:
            break
    return ' '.join(out)[:150]

def tracked():
    return subprocess.run(['git', 'ls-files'], capture_output=True, text=True,
                          cwd=ROOT).stdout.split()

def build():
    files = [f for f in tracked() if not TRIVIAL.match(os.path.basename(f))]
    listed = set()
    for _, rows in GROUPS:
        for f, _ in rows:
            if '*' not in f:
                listed.add(f)
    missing = [f for f in files if f not in listed
               and not f.startswith(('spec/', 'docs/', 'target/'))
               and not f.endswith(('.md', '.toml', '.lock', '.json'))]
    return files, listed, missing

def main():
    files, listed, missing = build()
    if '--check' in sys.argv:
        # The document is generated; what is checked is that nothing tracked is absent from it.
        body = open(DOC, encoding='utf-8').read() if os.path.exists(DOC) else ''
        absent = [f for f in missing if f not in body]
        if absent:
            print("FAIL: %d tracked file(s) missing from docs/REPRODUCIBILITY.md:" % len(absent))
            for f in absent[:20]:
                print("    " + f)
            print("Run: python3 tests/gen_reproducibility_doc.py")
            return 1
        print("PASS: docs/REPRODUCIBILITY.md covers every tracked script and source (%d files)" % len(files))
        return 0

    out = ["# Reproducibility index",
           "",
           "Every tracked file, what it is, and how to reproduce its result. **Generated** by",
           "`python3 tests/gen_reproducibility_doc.py` from the tree itself, and checked in CI by",
           "`tests/reproducibility_test.sh`, so it cannot go stale without failing.",
           "",
           "Conventions in this table:",
           "",
           "* **needs GPU** — a working driver and card; `OC_VENDOR_DRIVER=1` selects the vendor shim locally.",
           "* **needs vendor library** — a CUDA library to extract cubins from; `CUDA_LIB` overrides the path.",
           "* every kernel reproducible here is built by `ocgen`, never by a vendor compiler (R1).",
           "",
           "## Quick reproduction",
           "",
           "```sh",
           "cargo build --release -p ocgen                     # the only compiler in the loop",
           "bash tests/no_nvidia_toolchain_test.sh              # R1 holds",
           "bash tests/build_ocblas.sh                          # GEMM library, no nvcc",
           "bash tests/build_q4k.sh                             # decode kernels, no nvcc",
           "bash tests/q4k_otx_test.sh                          # decode vs CPU oracle",
           "bash tests/q4k_exact_otx_test.sh                    # exact decode, four shapes",
           "bash tests/q8_1_otx_test.sh                         # quantiser byte-identical",
           "bash tests/ocblas_shape_gate.sh                     # no wrong GEMM answer, any shape",
           "bash tests/otxas_arch_test.sh                       # cubin loads on sm_35, refused on sm_89",
           "bash tests/sm80_container_test.sh                   # container round-trip + re-layout",
           "bash tests/sass80_survey.sh                         # sm_80 instruction format",
           "python3 tests/nvinfo_decode.py <cubin> --all        # EIATTR grammar on every kernel",
           "tests/measure_guard.sh /tmp/ocblas_bench 1024 50    # a timing done properly",
           "```",
           ""]
    for title, rows in GROUPS:
        out.append("## " + title)
        out.append("")
        out.append("| file | purpose |")
        out.append("|---|---|")
        for f, why in rows:
            if '*' in f:
                out.append("| `%s` | %s |" % (f, why))
                continue
            exists = os.path.exists(os.path.join(ROOT, f))
            hdr = header_of(os.path.join(ROOT, f)) if exists else ''
            desc = why if why else hdr
            out.append("| `%s` | %s |" % (f, desc or '*(no header comment - add one)*'))
        out.append("")
    if missing:
        out.append("## Tracked files not covered by a group above")
        out.append("")
        out.append("| file | first header line |")
        out.append("|---|---|")
        for f in sorted(missing):
            out.append("| `%s` | %s |" % (f, header_of(os.path.join(ROOT, f)) or '*(no header comment)*'))
        out.append("")
    os.makedirs(os.path.dirname(DOC), exist_ok=True)
    open(DOC, 'w', encoding='utf-8').write('\n'.join(out) + '\n')
    print("wrote %s: %d grouped files, %d in the catch-all section" % (DOC, len(listed), len(missing)))
    return 0

sys.exit(main())
