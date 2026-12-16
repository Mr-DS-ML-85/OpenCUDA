// ocq4k_host.c — host side of the Q4_K matvec.
//
// Every kernel here was generated from a .otx file by ocgen, our own code generator. There is no nvcc in
// this build and no NVIDIA kernel in this file: the three modules below are the entire decode path.
//
//   libocblas/q4k_dp4a.otx  -> oc_q4k_matvec_otx        (q8_1 + dp4a, the fast path)
//   libocblas/q4k_exact.otx -> oc_q4k_matvec_exact_otx  (exact float path)
//   libocblas/q8_1.otx      -> oc_q8_1_quantize_otx     (activation quantiser)
//
// The only runtime in the link line is ours (ocrt -> libopen_furylibcuda).
#include "ocrt.h"
#include "ocq4k_otx_ptx.h"
#include "ocq4k_exact_otx_ptx.h"
#include "ocq8_1_otx_ptx.h"
#include "ocfp32_otx_ptx.h"

#include <string.h>
#include <stdlib.h>

static oc_module *g_mod_dp4a;
static oc_module *g_mod_exact;
static oc_module *g_mod_q8;
static oc_module *g_mod_fp32;
static void      *g_dp4a;
static void      *g_exact;
static void      *g_quant;
static void      *g_fp32;

static int ensure_loaded(void) {
    if (g_exact) return 0;
    g_mod_exact = oc_module_load(OC_Q4K_EXACT_OTX_PTX, sizeof(OC_Q4K_EXACT_OTX_PTX) - 1);
    if (g_mod_exact) g_exact = oc_module_fn(g_mod_exact, "oc_q4k_matvec_exact_otx");
    g_mod_dp4a = oc_module_load(OC_Q4K_OTX_PTX, sizeof(OC_Q4K_OTX_PTX) - 1);
    if (g_mod_dp4a) g_dp4a = oc_module_fn(g_mod_dp4a, "oc_q4k_matvec_otx");
    g_mod_q8 = oc_module_load(OC_Q8_1_OTX_PTX, sizeof(OC_Q8_1_OTX_PTX) - 1);
    if (g_mod_q8) g_quant = oc_module_fn(g_mod_q8, "oc_q8_1_quantize_otx");

    g_mod_fp32 = oc_module_load(OC_FP32_OTX_PTX, sizeof(OC_FP32_OTX_PTX) - 1);
    if (g_mod_fp32) g_fp32 = oc_module_fn(g_mod_fp32, "oc_fp32_matvec_otx");

    // All three or nothing: a partially loaded library would quietly produce wrong numbers rather than
    // refuse, and a refusal is what the caller can act on.
    return (g_exact && g_dp4a && g_quant) ? 0 : 1;
}

// Which generated kernel the library is serving. Both are ours now; the flags exist so a test can state
// which one it exercised instead of assuming, and so a future vendor path cannot appear unnoticed.
int oc_q4k_dp4a_is_otx(void) { return ensure_loaded() == 0; }
int oc_q4k_exact_is_otx(void) { return ensure_loaded() == 0; }
int oc_q8_1_quantize_is_otx(void) { return ensure_loaded() == 0; }

// Exact float decode. One warp per row, 8 warps per block: geometry travels with the kernel, and a caller
// that changes it gets wrong numbers with no error from any API.
int oc_q4k_matvec(uint64_t W, uint64_t x, uint64_t y, int rows, int nb, int threads) {
    (void)threads;   // fixed by the kernel's geometry now
    if (!W || !x || !y || rows <= 0 || nb <= 0) return 1;
    if (ensure_loaded()) return 1;
    void *args[5] = { &W, &x, &y, &rows, &nb };
    unsigned blocks = (unsigned)((rows + 7) / 8);
    int rc = oc_run(g_exact, blocks, 256u, 0, args);
    return rc ? rc : oc_sync();
}

// q8_1 activations + dp4a. x is quantised once by oc_q8_1_quantize, then the matvec runs on int8.
int oc_q4k_matvec_dp4a(uint64_t W, uint64_t xq, uint64_t y, int rows, int nb) {
    if (!W || !xq || !y || rows <= 0 || nb <= 0) return 1;
    if (ensure_loaded()) return 1;
    void *args[5] = { &W, &xq, &y, &rows, &nb };
    unsigned blocks = (unsigned)((rows + 7) / 8);
    int rc = oc_run(g_dp4a, blocks, 256u, 0, args);
    return rc ? rc : oc_sync();
}

// One warp per 32-element block, so the grid is the block count and the block is one warp.
int oc_q8_1_quantize(uint64_t x, uint64_t xq, int nblocks) {
    if (!x || !xq || nblocks <= 0) return 1;
    if (ensure_loaded()) return 1;
    void *args[3] = { &x, &xq, &nblocks };
    int rc = oc_run(g_quant, (unsigned)nblocks, 32u, 0, args);
    return rc ? rc : oc_sync();
}

// Plain fp32 row dot product: the bandwidth control for the decode benchmarks. Same traffic, no decode.
int oc_fp32_matvec(uint64_t W, uint64_t x, uint64_t y, int rows, int cols) {
    if (!W || !x || !y || rows <= 0 || cols <= 0) return 1;
    if (ensure_loaded() || !g_fp32) return 1;
    void *args[5] = { &W, &x, &y, &rows, &cols };
    unsigned blocks = (unsigned)((rows + 7) / 8);
    int rc = oc_run(g_fp32, blocks, 256u, 0, args);
    return rc ? rc : oc_sync();
}
