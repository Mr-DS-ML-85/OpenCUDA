// ocblas_launch.c — PTX module management and kernel dispatch.
// Our runtime only: no NVIDIA headers, no libcudart, no libcublas.
#include "ocabi.h"
#include "ocrt.h"

// generated at build time from ocblas_kernel.cu by tests/embed_ptx.py
#include "ocblas_ptx.h"

static oc_module *g_mod;
static void *g_ff, *g_hh, *g_fh, *g_hf, *g_trsm;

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
    g_trsm = oc_module_fn(g_mod, "oc_trsm_kernel");
    // Those four are optional; their absence is reported at call time as
    // NOT_SUPPORTED. Clear the error so a caller is not shown a 500 from a lookup
    // we deliberately tolerate.
    if (g_ff) oc_clear_error();
    return g_ff ? 0 : 1;
}

int ocblas_ready(void) { return load_once(); }

// 0 = ok, 1 = launch/runtime failure, 2 = dtype we refuse to fake.
int ocblas_dispatch(const void *A, int ta, const void *B, int tb, void *C,
                    int m, int n, int k, int lda, int ldb, int ldc,
                    float alpha, float beta, int dtype_a, int dtype_b) {
    if (load_once()) return 1;

    const int a_f32 = (dtype_a == CUDA_R_32F), a_f16 = (dtype_a == CUDA_R_16F);
    const int b_f32 = (dtype_b == CUDA_R_32F), b_f16 = (dtype_b == CUDA_R_16F);
    void *fn = NULL;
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
