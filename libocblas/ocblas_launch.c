// ocblas_launch.c — PTX module management and kernel dispatch.
// Our runtime only: no NVIDIA headers, no libcudart, no libcublas.
#include "ocabi.h"
#include "ocrt.h"

#include <stdlib.h>   // getenv

// generated at build time from ocblas_kernel.cu by tests/embed_ptx.py
#include "ocblas_ptx.h"

static oc_module *g_mod;
static void *g_ff, *g_hh, *g_fh, *g_hf, *g_trsm, *g_v2, *g_wide, *g_w2, *g_w3, *g_we, *g_tr;

static int load_once(void) {
    if (g_mod) return 0;
    g_mod = oc_module_load(OC_BLAS_PTX, sizeof(OC_BLAS_PTX) - 1);
    if (!g_mod) return 1;
    // f32 GEMM is mandatory. The f16 variants and the triangular solve are not
    // built yet, so their absence is tolerated here and reported as
    // CUBLAS_STATUS_NOT_SUPPORTED at call time — never silently mis-computed.
    g_ff   = oc_module_fn(g_mod, "oc_gemm_ff");
    g_hh   = oc_module_fn(g_mod, "oc_gemm_hh");
    g_fh   = oc_module_fn(g_mod, "oc_gemm_fh");
    g_hf   = oc_module_fn(g_mod, "oc_gemm_hf");
    // The 32x32 shared-memory tiled kernel (gemm_v2.otx) is present but NOT
    // selected by default: opt in with OC_GEMM_TILED=1. It supersedes the old
    // 16x16 oc_gemm_tiled_ff, whose combined kernel stored 0 (spec/oc-0006,
    // oc-0007); that entry point is no longer dispatched. gemm_v2 is exact
    // (tests/gemm_v2_blocks_test.c, spec/oc-0020) but only under its shape
    // gate in ocblas_dispatch below; other shapes fall back, never miscompute.
    g_v2 = oc_module_fn(g_mod, "oc_gemm_v2");
    // The 64x64 tile, 8x8 accumulators (spec/oc-0022). Exact at 64/128/256/512 and ~1.2x faster than
    // v2 at 1024^3, so it is tried FIRST. Its gate is wider-but-different: m and n must be multiples of
    // the 64 tile and k a multiple of the 32 k-block. Outside that gate it is simply not selected -
    // a refusal, never a mis-computation.
    g_wide = oc_module_fn(g_mod, "oc_gemm_wide");
    if (g_wide && getenv("OC_GEMM_WIDE_OFF")) g_wide = NULL;
    // The same tile with scalar, bounds-checked fills and guarded stores: correct for ANY m, n, k, so it
    // replaces the 32x32 kernel for every shape the fast kernel cannot take (spec/oc-0022 section 11).
    // 128x64 tile, 128 threads: the vendor's shape (spec/re/libcublas-gemm-kernels.md section 2).
    g_w2 = oc_module_fn(g_mod, "oc_gemm_wide2");
    // DEFAULT. 1024^3 over 10 runs of 50 iterations: median 6141 GFLOP/s vs 5178 for the 64x64 tile,
    // +18%. The first verdict on this kernel was "6% slower" - a single run of 20 iterations, which is
    // inside this machine's noise. spec/oc-0022 section 15 records both numbers and why.
    if (g_w2 && getenv("OC_GEMM_W2_OFF")) g_w2 = NULL;
    // 128x64 tile, k-block 8, two stages: the vendor's pipeline (spec/oc-0022 section 16).
    g_w3 = oc_module_fn(g_mod, "oc_gemm_wide3");
    // DEFAULT. 1024^3, 5 runs of 50 iterations: median 6934 GFLOP/s vs 6223 for wide2 (+11%) and
    // 5375 for the 64x64 kernel. OC_GEMM_W3_OFF steps back one.
    if (g_w3 && getenv("OC_GEMM_W3_OFF")) g_w3 = NULL;
    g_we = oc_module_fn(g_mod, "oc_gemm_wide_edge");
    if (g_we && getenv("OC_GEMM_EDGE_OFF")) g_we = NULL;
    // v2 is the default now that it is exact (spec/oc-0017 section 42);
    // OC_GEMM_RB=1 forces the old register-blocked kernel for comparison.
    if (g_v2 && getenv("OC_GEMM_RB")) g_v2 = NULL;
    g_trsm = oc_module_fn(g_mod, "oc_trsm_kernel");
    // Optional: if the container lacks the transform kernel the caller falls back to
    // the host path, so a missing entry is not an error.
    g_tr   = oc_module_fn(g_mod, "oc_transform");
    // Those four are optional; their absence is reported at call time as
    // NOT_SUPPORTED. Clear the error so a caller is not shown a 500 from a lookup
    // we deliberately tolerate.
    if (g_ff) oc_clear_error();
    return g_ff ? 0 : 1;
}

int ocblas_ready(void) { return load_once(); }

// Report the kernel that will actually run, so a benchmark cannot silently
// measure a fallback and be believed.
const char *ocblas_gemm_kernel(void) {
    if (load_once()) return "none (module load failed)";
    // Order matters for honesty: this reports what the DISPATCHER will pick first, not what happens to
    // be loaded. wide2 is the default, so it is named first.
    if (g_w3) return "wide3 (128x64, k-block 8, two stages, default; OC_GEMM_W3_OFF steps back)";
    if (g_w2) return "wide2 (128x64 tile, 128 threads, default; OC_GEMM_W2_OFF steps back)";
    if (g_wide) return "wide (64x64 tile; fast path for m%64==0 and n%64==0, edge path otherwise)";
    if (g_v2) return "tiled v2 (shared memory 32x32; OC_GEMM_RB=1 for the old one)";
    if (g_ff) return "register-blocked (4x4)";
    return "none";
}

// 0 = ok, 1 = launch/runtime failure, 2 = dtype we refuse to fake.
int ocblas_dispatch(const void *A, int ta, const void *B, int tb, void *C,
                    int m, int n, int k, int lda, int ldb, int ldc,
                    float alpha, float beta, int dtype_a, int dtype_b) {
    if (load_once()) return 1;

    const int a_f32 = (dtype_a == CUDA_R_32F), a_f16 = (dtype_a == CUDA_R_16F);
    const int b_f32 = (dtype_b == CUDA_R_32F), b_f16 = (dtype_b == CUDA_R_16F);
    void *fn = NULL;
    // Shared-memory tiled v2 (32x32 tile, 8x8 threads, 4x4 accumulators),
    // reachable only behind OC_GEMM_TILED=1. Its shape gate is a hard
    // correctness requirement of the kernel, not a tuning choice: it has no
    // store bounds checks, and its .v4 fills must not cross a matrix edge or
    // be misaligned, so m, n and k must be multiples of the 32 tile and lda,
    // ldb multiples of 4. Shapes outside the gate fall through to the
    // register-blocked kernel below (clean refusal of v2, exact result).
    if (a_f32 && b_f32 && g_w3 && ta == 0 && tb == 0 &&
        m % 128 == 0 && n % 64 == 0 && k % 8 == 0 &&
        lda % 4 == 0 && ldb % 4 == 0 && ldc % 4 == 0) {
        void *t3[11];
        t3[0] = (void *)&A; t3[1] = (void *)&B; t3[2] = (void *)&C;
        t3[3] = (void *)&m; t3[4] = (void *)&n; t3[5] = (void *)&k;
        t3[6] = (void *)&lda; t3[7] = (void *)&ldb; t3[8] = (void *)&ldc;
        t3[9] = (void *)&alpha; t3[10] = (void *)&beta;
        if (oc_run3(g_w3, (unsigned)n / 64u, (unsigned)m / 128u, 1, 8, 16, 1, 0, t3)) return 1;
        return 0;
    }
    // 128x64 tile: the vendor's own shape. m must be a multiple of 128 now, not 64.
    if (a_f32 && b_f32 && g_w2 && ta == 0 && tb == 0 &&
        m % 128 == 0 && n % 64 == 0 && k % 32 == 0 &&
        lda % 4 == 0 && ldb % 4 == 0 && ldc % 4 == 0) {
        void *targs2[11];
        targs2[0] = (void *)&A;    targs2[1] = (void *)&B;    targs2[2] = (void *)&C;
        targs2[3] = (void *)&m;    targs2[4] = (void *)&n;    targs2[5] = (void *)&k;
        targs2[6] = (void *)&lda;  targs2[7] = (void *)&ldb;  targs2[8] = (void *)&ldc;
        targs2[9] = (void *)&alpha; targs2[10] = (void *)&beta;
        if (oc_run3(g_w2, (unsigned)n / 64u, (unsigned)m / 128u, 1, 8, 16, 1, 0, targs2)) return 1;
        return 0;
    }
    if (a_f32 && b_f32 && g_wide && ta == 0 && tb == 0 &&
        m % 64 == 0 && n % 64 == 0 && k % 32 == 0 && lda % 4 == 0 && ldb % 4 == 0 &&
        // ldc % 4: the epilogue stores 8 contiguous rows with two 128-bit writes (spec/oc-0022 §14),
        // which is only legal when a C row starts 16-byte aligned. Without this the fast kernel would
        // silently mis-store on an odd ldc, so the shape simply is not selected.
        ldc % 4 == 0) {
        void *wargs[11];
        wargs[0] = (void *)&A;    wargs[1] = (void *)&B;    wargs[2] = (void *)&C;
        wargs[3] = (void *)&m;    wargs[4] = (void *)&n;    wargs[5] = (void *)&k;
        wargs[6] = (void *)&lda;  wargs[7] = (void *)&ldb;  wargs[8] = (void *)&ldc;
        wargs[9] = (void *)&alpha; wargs[10] = (void *)&beta;
        const unsigned wx = (unsigned)n / 64u;   // columns
        const unsigned wy = (unsigned)m / 64u;   // rows
        if (oc_run3(g_wide, wx, wy, 1, 8, 8, 1, 0, wargs)) return 1;
        return 0;
    }
    // Edge path: any m, n and k. Scalar loads in the fills mean no alignment requirement beyond a
    // 4-byte float either, which is why this covers almost every shape (spec/oc-0022 section 11).
    if (a_f32 && b_f32 && g_we && ta == 0 && tb == 0) {
        void *ears[11];
        ears[0] = (void *)&A;    ears[1] = (void *)&B;    ears[2] = (void *)&C;
        ears[3] = (void *)&m;    ears[4] = (void *)&n;    ears[5] = (void *)&k;
        ears[6] = (void *)&lda;  ears[7] = (void *)&ldb;  ears[8] = (void *)&ldc;
        ears[9] = (void *)&alpha; ears[10] = (void *)&beta;
        const unsigned ex = (unsigned)((n + 63) / 64);   // CEILING: truncation would drop a tile
        const unsigned ey = (unsigned)((m + 63) / 64);
        if (oc_run3(g_we, ex, ey, 1, 8, 8, 1, 0, ears)) return 1;
        return 0;
    }
    if (a_f32 && b_f32 && g_v2 && ta == 0 && tb == 0 &&
        m % 32 == 0 && n % 32 == 0 && k % 32 == 0 &&
        lda % 4 == 0 && ldb % 4 == 0 && m / 32 <= 65535) {
        void *targs[11];
        targs[0] = (void *)&A;    targs[1] = (void *)&B;    targs[2] = (void *)&C;
        targs[3] = (void *)&m;    targs[4] = (void *)&n;    targs[5] = (void *)&k;
        targs[6] = (void *)&lda;  targs[7] = (void *)&ldb;  targs[8] = (void *)&ldc;
        targs[9] = (void *)&alpha; targs[10] = (void *)&beta;
        const unsigned gx = (unsigned)n / 32u;   // columns
        const unsigned gy = (unsigned)m / 32u;   // rows
        if (oc_run3(g_v2, gx, gy, 1, 8, 8, 1, 0, targs)) return 1;
        return 0;
    }
    if (a_f32 && b_f32)       fn = g_ff;
    else if (a_f16 && b_f16)  fn = g_hh;
    else if (a_f32 && b_f16)  fn = g_fh;
    else if (a_f16 && b_f32)  fn = g_hf;
    else return 2;   // bf16 / f64 / int8: refuse loudly rather than compute nonsense
    if (!fn) return 2;          // dtype recognised but no kernel built yet

    // The .otx kernel takes exactly these eleven parameters. Passing a longer
    // array is not harmless: the driver reads positionally, so an extra slot in
    // front shifts alpha/beta out and every result comes back multiplied by zero.
    // That is precisely the bug this comment replaced.
    if (ta != 0 || tb != 0) return 2;   // only op(A)=A, op(B)=B is implemented
    // The register-blocked kernel owns a 4x4 tile per thread and clamps the last
    // tile by overlap, which requires at least one full tile in each direction.
    if (m < 4 || n < 4) return 2;

    void *args[11];
    args[0] = (void *)&A;    args[1] = (void *)&B;    args[2] = (void *)&C;
    args[3] = (void *)&m;    args[4] = (void *)&n;    args[5] = (void *)&k;
    args[6] = (void *)&lda;  args[7] = (void *)&ldb;  args[8] = (void *)&ldc;
    args[9] = (void *)&alpha; args[10] = (void *)&beta;

    // Each thread computes a 4x4 tile of C. 256 threads (the kernel's block size)
    // therefore cover 1024 columns, and grid.y walks those column bands; grid.x
    // walks row tiles.
    const unsigned threads = 256;
    const unsigned cols_per_band = threads * 4u;
    const unsigned gx = ((unsigned)m + 3u) / 4u;
    const unsigned gy = ((unsigned)n + cols_per_band - 1u) / cols_per_band;
    if (oc_run3(fn, gx, gy, 1, threads, 1, 1, 0, args)) return 1;
    return 0;
}

int ocblas_trsm(const void *A, void *B, int m, int n, float alpha, int lda, int ldb,
                int batch, long long bstride, int lower, int unit_diag, int transpose) {
    if (load_once()) return 1;
    if (!g_trsm) return 2;      // triangular solve not implemented yet
    void *args[12];
    args[0] = (void *)&A;  args[1] = (void *)&B;
    args[2] = (void *)&m;  args[3] = (void *)&n;
    args[4] = (void *)&alpha; args[5] = (void *)&lda; args[6] = (void *)&ldb;
    args[7] = (void *)&batch; args[8] = (void *)&bstride;
    args[9] = (void *)&lower; args[10] = (void *)&unit_diag; args[11] = (void *)&transpose;
    if (oc_run(g_trsm, (unsigned)batch, 64u, 0, args)) return 1;
    return 0;
}

// Device-side cublasLtMatrixTransform. Returns 0 when the kernel ran, non-zero when
// the caller must fall back to the host path.
int ocblas_transform_dev(const void *A, const void *B, void *C,
                         unsigned R, unsigned Cn, unsigned nb, unsigned flags,
                         unsigned ldA, unsigned ldB, unsigned ldC,
                         unsigned strideA, unsigned strideB, unsigned strideC,
                         float alpha, float beta) {
    if (load_once()) return 1;
    if (!g_tr) return 2;
    unsigned gx = (R + 31u) / 32u;
    unsigned rv = R, fv = flags, la = ldA, lb = ldB, lc = ldC;
    unsigned sa = strideA, sb = strideB, sc = strideC;
    void *args[13] = { (void *)&A, (void *)&B, (void *)&C, &rv, &fv, &la, &lb, &lc,
                       &sa, &sb, &sc, &alpha, &beta };
    return oc_run3(g_tr, gx ? gx : 1, Cn ? Cn : 1, nb ? nb : 1, 32, 1, 1, 0, args) ? 1 : 0;
}
