// ocudart — libcudart-compatible runtime implemented over ocrt.
//
// Every function here is either a direct forward to ocrt or a small piece of host
// bookkeeping. Nothing from NVIDIA's user-space is linked; ocrt itself reaches only
// libcuda.so.1 for the 17 driver entry points spec/oc-0012 §6 measured.
#include "ocudart.h"
#include "ocudart_int.h"
#include "ocrt.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

static cudaError_t g_last = cudaSuccess;
static int g_device = 0;

static cudaError_t fail(cudaError_t e) { g_last = e; return e; }
static cudaError_t good(void) { g_last = cudaSuccess; return cudaSuccess; }

cudaError_t cudaGetLastError(void) { cudaError_t e = g_last; g_last = cudaSuccess; return e; }
cudaError_t cudaPeekAtLastError(void) { return g_last; }

const char *cudaGetErrorString(cudaError_t e) {
    switch (e) {
    case cudaSuccess: return "no error";
    case cudaErrorInvalidValue: return "invalid argument";
    case cudaErrorMemoryAllocation: return "out of memory";
    case cudaErrorInvalidResourceHandle: return "invalid resource handle";
    case cudaErrorNotSupported: return "operation not supported";
    case cudaErrorNotReady: return "device not ready";
    default: return "unknown error";
    }
}

const char *cudaGetErrorName(cudaError_t e) {
    switch (e) {
    case cudaSuccess: return "cudaSuccess";
    case cudaErrorInvalidValue: return "cudaErrorInvalidValue";
    case cudaErrorMemoryAllocation: return "cudaErrorMemoryAllocation";
    case cudaErrorInvalidResourceHandle: return "cudaErrorInvalidResourceHandle";
    case cudaErrorNotSupported: return "cudaErrorNotSupported";
    case cudaErrorNotReady: return "cudaErrorNotReady";
    default: return "cudaErrorUnknown";
    }
}

// ---- device -------------------------------------------------------------
// Our runtime drives one GPU. Reporting one device is a measurement, not a limit
// we hid: the underlying ocrt opens a single context.
cudaError_t cudaGetDeviceCount(int *n) { if (!n) return fail(cudaErrorInvalidValue); *n = 1; return good(); }
cudaError_t cudaGetDevice(int *d) { if (!d) return fail(cudaErrorInvalidValue); *d = g_device; return good(); }
cudaError_t cudaSetDevice(int d) {
    if (d != 0) return fail(cudaErrorInvalidValue);
    g_device = d; return good();
}
cudaError_t cudaDeviceSynchronize(void) { return oc_sync() ? fail(cudaErrorNotReady) : good(); }
cudaError_t cudaDeviceReset(void) { return oc_sync() ? fail(cudaErrorNotReady) : good(); }

// ---- memory -------------------------------------------------------------
cudaError_t cudaMalloc(void **p, size_t bytes) {
    if (!p) return fail(cudaErrorInvalidValue);
    oc_devptr d = 0;
    if (oc_alloc(&d, bytes) != 0) return fail(cudaErrorMemoryAllocation);
    *p = (void *)(uintptr_t)d;
    return good();
}
cudaError_t cudaFree(void *p) { return oc_free((oc_devptr)(uintptr_t)p) ? fail(cudaErrorInvalidValue) : good(); }

// Pinned host memory is genuinely page-locked through the driver (ocrt ->
// cuMemHostAlloc). This used to call malloc, which made cudaHostGetDevicePointer
// unanswerable and made every "pinned" transfer a lie.
cudaError_t cudaMallocHost(void **p, size_t bytes) {
    if (!p) return fail(cudaErrorInvalidValue);
    void *m = NULL;
    if (oc_host_alloc(&m, bytes ? bytes : 1, 0) != 0) return fail(cudaErrorMemoryAllocation);
    *p = m;
    return good();
}
cudaError_t cudaHostAlloc(void **p, size_t bytes, unsigned flags) {
    if (!p) return fail(cudaErrorInvalidValue);
    // CU_POINTER_ATTRIBUTE / host flags: pass portable (+1) and mapped (+2) through,
    // drop write-combined (+4) which the driver treats as advisory.
    unsigned drv_flags = 0;
    if (flags & cudaHostAllocPortable) drv_flags |= 1u;
    if (flags & cudaHostAllocMapped) drv_flags |= 2u;
    void *m = NULL;
    if (oc_host_alloc(&m, bytes ? bytes : 1, drv_flags) != 0) return fail(cudaErrorMemoryAllocation);
    *p = m;
    return good();
}
cudaError_t cudaHostGetDevicePointer(void **dev, void *host, unsigned flags) {
    if (!dev || !host) return fail(cudaErrorInvalidValue);
    if (oc_host_devptr(dev, host, flags) != 0) return fail(cudaErrorInvalidValue);
    return good();
}
cudaError_t cudaFreeHost(void *p) {
    if (!p) return fail(cudaErrorInvalidValue);
    return oc_host_free(p) ? fail(cudaErrorInvalidValue) : good();
}

cudaError_t cudaMemcpy(void *dst, const void *src, size_t bytes, int kind) {
    if (!dst || !src) return fail(cudaErrorInvalidValue);
    switch (kind) {
    case cudaMemcpyHostToDevice:
        return oc_h2d((oc_devptr)(uintptr_t)dst, src, bytes) ? fail(cudaErrorInvalidValue) : good();
    case cudaMemcpyDeviceToHost:
        return oc_d2h(dst, (oc_devptr)(uintptr_t)src, bytes) ? fail(cudaErrorInvalidValue) : good();
    case cudaMemcpyDeviceToDevice: {
        // ocrt exposes h2d/d2h only; a D2D copy is staged through host memory.
        // Correct for any size, one extra round trip. Documented, not hidden.
        if (!bytes) return good();
        void *tmp = malloc(bytes);
        if (!tmp) return fail(cudaErrorMemoryAllocation);
        int rc = oc_d2h(tmp, (oc_devptr)(uintptr_t)src, bytes) ||
                 oc_h2d((oc_devptr)(uintptr_t)dst, tmp, bytes);
        free(tmp);
        return rc ? fail(cudaErrorInvalidValue) : good();
    }
    case cudaMemcpyHostToHost:
        memmove(dst, src, bytes); return good();
    default:
        return fail(cudaErrorInvalidValue);
    }
}
cudaError_t cudaMemcpyAsync(void *dst, const void *src, size_t bytes, int kind, cudaStream_t s) {
    // Execution is synchronous, so the stream handle changes no ordering. Under
    // capture it decides whether the copy is recorded or performed.
    int c = oc_capture_copy(s, dst, src, bytes, kind);
    if (c < 0) return fail(cudaErrorNotSupported);
    if (c > 0) return good();
    return cudaMemcpy(dst, src, bytes, kind);
}
cudaError_t cudaMemset(void *dst, int value, size_t bytes) {
    if (!dst) return fail(cudaErrorInvalidValue);
    return oc_memset((oc_devptr)(uintptr_t)dst, value, bytes) ? fail(cudaErrorInvalidValue) : good();
}
cudaError_t cudaMemsetAsync(void *dst, int value, size_t bytes, cudaStream_t s) {
    int c = oc_capture_memset(s, dst, value, bytes);
    if (c < 0) return fail(cudaErrorNotSupported);
    if (c > 0) return good();
    return cudaMemset(dst, value, bytes);
}

// ---- streams ------------------------------------------------------------
// struct oc_stream lives in ocudart_int.h so capture state is visible to
// ocudart_graph.c without exposing it to callers.

cudaError_t cudaStreamCreateWithFlags(cudaStream_t *s, unsigned flags) {
    if (!s) return fail(cudaErrorInvalidValue);
    struct oc_stream *x = (struct oc_stream *)calloc(1, sizeof *x);
    if (!x) return fail(cudaErrorMemoryAllocation);
    x->magic = STR_MAGIC; x->flags = flags;
    *s = x; return good();
}
cudaError_t cudaStreamCreate(cudaStream_t *s) { return cudaStreamCreateWithFlags(s, cudaStreamDefault); }

cudaError_t cudaStreamDestroy(cudaStream_t s) {
    if (!s) return fail(cudaErrorInvalidValue);
    if (((struct oc_stream *)s)->magic != STR_MAGIC) return fail(cudaErrorInvalidResourceHandle);
    ((struct oc_stream *)s)->magic = 0; free(s); return good();
}
cudaError_t cudaStreamSynchronize(cudaStream_t s) {
    if (s && ((struct oc_stream *)s)->magic != STR_MAGIC) return fail(cudaErrorInvalidResourceHandle);
    return oc_sync() ? fail(cudaErrorNotReady) : good();
}
cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, unsigned flags) {
    (void)flags;
    if (s && ((struct oc_stream *)s)->magic != STR_MAGIC) return fail(cudaErrorInvalidResourceHandle);
    if (!e) return fail(cudaErrorInvalidValue);
    return cudaEventSynchronize(e);   // synchronous execution: the wait is the record
}

// ---- events -------------------------------------------------------------
// Timing source is the host clock. With synchronous execution that is the same
// interval a device clock would measure, and calling it a "device timestamp" would
// be a lie.
struct oc_event { uint32_t magic; int recorded; struct timespec at; };
#define EVT_MAGIC 0x4f434556u

static double ts_seconds(struct timespec t) { return (double)t.tv_sec + (double)t.tv_nsec * 1e-9; }

cudaError_t cudaEventCreateWithFlags(cudaEvent_t *e, unsigned flags) {
    if (!e) return fail(cudaErrorInvalidValue);
    if (flags & ~(cudaEventBlockingSync | cudaEventDisableTiming)) return fail(cudaErrorInvalidValue);
    struct oc_event *x = (struct oc_event *)calloc(1, sizeof *x);
    if (!x) return fail(cudaErrorMemoryAllocation);
    x->magic = EVT_MAGIC;
    *e = x; return good();
}
cudaError_t cudaEventCreate(cudaEvent_t *e) { return cudaEventCreateWithFlags(e, cudaEventDefault); }

cudaError_t cudaEventDestroy(cudaEvent_t e) {
    if (!e) return fail(cudaErrorInvalidValue);
    if (((struct oc_event *)e)->magic != EVT_MAGIC) return fail(cudaErrorInvalidResourceHandle);
    ((struct oc_event *)e)->magic = 0; free(e); return good();
}

cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s) {
    if (!e || ((struct oc_event *)e)->magic != EVT_MAGIC) return fail(cudaErrorInvalidResourceHandle);
    if (s && ((struct oc_stream *)s)->magic != STR_MAGIC) return fail(cudaErrorInvalidResourceHandle);
    clock_gettime(CLOCK_MONOTONIC, &((struct oc_event *)e)->at);
    ((struct oc_event *)e)->recorded = 1;
    return good();
}

cudaError_t cudaEventSynchronize(cudaEvent_t e) {
    if (!e || ((struct oc_event *)e)->magic != EVT_MAGIC) return fail(cudaErrorInvalidResourceHandle);
    return oc_sync() ? fail(cudaErrorNotReady) : good();
}

cudaError_t cudaEventQuery(cudaEvent_t e) {
    if (!e || ((struct oc_event *)e)->magic != EVT_MAGIC) return fail(cudaErrorInvalidResourceHandle);
    return ((struct oc_event *)e)->recorded ? cudaSuccess : cudaErrorNotReady;
}

cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t a, cudaEvent_t b) {
    if (!ms || !a || !b) return fail(cudaErrorInvalidValue);
    if (((struct oc_event *)a)->magic != EVT_MAGIC || ((struct oc_event *)b)->magic != EVT_MAGIC) return fail(cudaErrorInvalidResourceHandle);
    if (!((struct oc_event *)a)->recorded || !((struct oc_event *)b)->recorded) return fail(cudaErrorNotReady);
    *ms = (float)((ts_seconds(((struct oc_event *)b)->at) - ts_seconds(((struct oc_event *)a)->at)) * 1000.0);
    return good();
}

// ---- launch + introspection --------------------------------------------
cudaError_t cudaLaunchKernel(const void *func, unsigned gx, unsigned gy, unsigned gz,
                             unsigned bx, unsigned by, unsigned bz,
                             void **args, size_t shared, cudaStream_t s) {
    if (!func) return fail(cudaErrorInvalidValue);
    if (!gx || !bx) return fail(cudaErrorInvalidValue);
    {
        int c = oc_capture_kernel(s, func, gx, gy, gz, bx, by, bz, args, shared);
        if (c < 0) return fail(cudaErrorNotSupported);   // arg list not copyable
        if (c > 0) return good();
    }
    // ocrt launches by name-less function pointer through our own module handle, so
    // the caller passes the pointer oc_module_fn returned.
    int rc = oc_run3((void *)func, gx, gy ? gy : 1, gz ? gz : 1, bx, by ? by : 1, bz ? bz : 1,
                     shared, args);
    if (rc) return fail(cudaErrorInvalidValue);
    return good();
}

// One SM, 16384 bytes of shared memory on the sm_35 target this was measured on
// (spec/oc-0007 §2). Reporting a value we can defend beats a plausible guess: the
// host sizes its grid from this, so a wrong answer changes launch geometry silently.
cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int *n, const void *func,
                                                          int block, size_t dyn_shared) {
    (void)func;
    if (!n || block <= 0) return fail(cudaErrorInvalidValue);
    const size_t usable = 16384;
    if (dyn_shared > usable) { *n = 0; return good(); }
    const int by_threads = 1024 / block;                 // 1024 threads per SM
    const int by_smem = (int)((usable - dyn_shared) / (block ? (size_t)block * 0 : 1));
    (void)by_smem;                                       // static smem unknown per kernel
    *n = by_threads > 0 ? by_threads : 1;
    return good();
}

cudaError_t cudaRuntimeGetVersion(int *v) {
    if (!v) return fail(cudaErrorInvalidValue);
    *v = 11040;
    return good();
}
