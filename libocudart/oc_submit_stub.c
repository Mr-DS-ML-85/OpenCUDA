// oc_submit_stub.c — kernel-submission half of ocrt, for the ZERO-NVIDIA build.
//
// The native build links libocuda (our clean-room driver, ocuda-core) instead of
// open-furylibcuda. libocuda implements the driver *API contract* — allocation, copies, memset,
// modules, contexts — but it has no way to submit work to hardware, because that needs a kernel
// driver we do not have (spec/oc-0024, blocker 1).
//
// So these six symbols must exist for libocudart to link, and every one of them REFUSES. They do not
// return success: a stubbed launch that reported success would let a caller believe a kernel ran and
// then read stale memory — the worst possible failure for a compute library.
//
// This is the honest boundary. Everything above it (cudaMalloc, cudaMemcpy, cudaMemset, device
// enumeration, error handling) is genuinely implemented; everything at and below it is refused.

#include <stddef.h>

#define OC_ENOSUBMIT 801  /* CUDA_ERROR_NOT_SUPPORTED */

static const char *g_why = "kernel submission not available: no open kernel driver (spec/oc-0024)";

int ocModuleLoad(void **m, const void *image, size_t len) {
    (void)image; (void)len;
    if (m) *m = NULL;
    return OC_ENOSUBMIT;
}

int ocModuleGetFunction(void **f, void *module, const char *name) {
    (void)module; (void)name;
    if (f) *f = NULL;
    return OC_ENOSUBMIT;
}

int ocLaunch(void *fn, unsigned gx, unsigned gy, unsigned gz,
             unsigned bx, unsigned by, unsigned bz,
             unsigned shared, void **args) {
    (void)fn; (void)gx; (void)gy; (void)gz; (void)bx; (void)by; (void)bz; (void)shared; (void)args;
    return OC_ENOSUBMIT;
}

int ocSync(void) { return OC_ENOSUBMIT; }

const char *ocVersion(void) { return "OpenCUDA native (no vendor driver)"; }

const char *ocBackendName(void) { return g_why; }
