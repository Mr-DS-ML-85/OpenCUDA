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
cudaError_t cudaGetDeviceCount(int *n) {
    // This used to return a hardcoded 1. That was a fabricated measurement: it made a machine with no
    // usable GPU look like it had one, and it hid a driver that failed to enumerate. The count now
    // comes from the driver, and 0 is a legitimate answer.
    if (!n) return fail(cudaErrorInvalidValue);
    int cnt = 0;
    if (oc_device_count(&cnt)) { *n = 0; return fail(cudaErrorUnknown); }
    *n = cnt;
    return good();
}

// Fill a caller-owned cudaDeviceProp. Every value comes from the driver's attribute table; anything the
// driver does not know stays ZERO rather than being invented.
cudaError_t cudaGetDeviceProperties(cudaDeviceProp *prop, int dev) {
    if (!prop) return fail(cudaErrorInvalidValue);
    memset(prop, 0, sizeof *prop);
    extern int oc_devattr(int attr, int dev, int *out);
    struct { int attr; int *slot; } map[] = {
        {OC_ATTR_COMPUTE_CAPABILITY_MAJOR,   &prop->major},
        {OC_ATTR_COMPUTE_CAPABILITY_MINOR,   &prop->minor},
        {OC_ATTR_MULTIPROCESSOR_COUNT,       &prop->multiProcessorCount},
        {OC_ATTR_MAX_THREADS_PER_BLOCK,      &prop->maxThreadsPerBlock},
        {OC_ATTR_MAX_THREADS_PER_MULTIPROCESSOR, &prop->maxThreadsPerMultiProcessor},
        {OC_ATTR_WARP_SIZE,                  &prop->warpSize},
        {OC_ATTR_MAX_REGISTERS_PER_BLOCK,    &prop->regsPerBlock},
        {OC_ATTR_CONCURRENT_KERNELS,         &prop->concurrentKernels},
        {OC_ATTR_ECC_ENABLED,                &prop->ECCEnabled},
        {OC_ATTR_PCI_BUS_ID,                 &prop->pciBusID},
        {OC_ATTR_PCI_DEVICE_ID,             &prop->pciDeviceID},
        {OC_ATTR_TCC_DRIVER,                 &prop->tccDriver},
        {OC_ATTR_ASYNC_ENGINE_COUNT,         &prop->asyncEngineCount},
        {OC_ATTR_UNIFIED_ADDRESSING,         &prop->unifiedAddressing},
        {OC_ATTR_GLOBAL_MEMORY_BUS_WIDTH,    &prop->memoryBusWidth},
        {OC_ATTR_L2_CACHE_SIZE,              &prop->l2CacheSize},
        {OC_ATTR_INTEGRATED,                 &prop->integrated},
        {OC_ATTR_MANAGED_MEMORY,             &prop->managedMemory},
    };
    for (size_t i = 0; i < sizeof map / sizeof map[0]; i++) {
        int v = 0;
        if (oc_devattr(map[i].attr, dev, &v) == 0) *map[i].slot = v;
    }
    // The size_t-typed fields cannot share the int map: an attribute is a 32-bit int and a size_t is
    // 64 bits with different alignment, so writing through the wrong pointer type is a real aliasing
    // bug even where the value fits.
    { int v = 0; if (oc_devattr(OC_ATTR_MAX_SHARED_MEMORY_PER_BLOCK, dev, &v) == 0) prop->sharedMemPerBlock = (size_t)(unsigned)v; }
    { int v = 0; if (oc_devattr(OC_ATTR_TEXTURE_ALIGNMENT, dev, &v) == 0) prop->textureAlignment = (size_t)(unsigned)v; }
    { int v = 0; if (oc_devattr(OC_ATTR_TEXTURE_PITCH_ALIGNMENT, dev, &v) == 0) prop->texturePitchAlignment = (size_t)(unsigned)v; }
    { int v = 0; if (oc_devattr(OC_ATTR_TOTAL_CONSTANT_MEMORY, dev, &v) == 0) prop->totalConstMem = (size_t)(unsigned)v; }
    { int v = 0; if (oc_devattr(OC_ATTR_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, dev, &v) == 0) prop->sharedMemPerMultiprocessor = (size_t)(unsigned)v; }

    // Array-shaped attributes need the per-component ids.
    int dim[3] = {0, 0, 0};
    static const int block_ids[3] = {OC_ATTR_MAX_BLOCK_DIM_X, OC_ATTR_MAX_BLOCK_DIM_Y, OC_ATTR_MAX_BLOCK_DIM_Z};
    static const int grid_ids[3]  = {OC_ATTR_MAX_GRID_DIM_X,  OC_ATTR_MAX_GRID_DIM_Y,  OC_ATTR_MAX_GRID_DIM_Z};
    for (int i = 0; i < 3; i++) if (oc_devattr(block_ids[i], dev, &dim[i]) != 0) dim[i] = 0;
    memcpy(prop->maxThreadsDim, dim, sizeof dim);
    for (int i = 0; i < 3; i++) if (oc_devattr(grid_ids[i], dev, &dim[i]) != 0) dim[i] = 0;
    memcpy(prop->maxGridSize, dim, sizeof dim);
    // Sizes that are not attributes.
    size_t tm = 0;
    if (oc_device_total_mem(&tm, dev) == 0) prop->totalGlobalMem = tm;
    if (oc_device_name(prop->name, (int)sizeof prop->name, dev) != 0) prop->name[0] = 0;
    return good();
}

cudaError_t cudaDeviceGetAttribute(int *v, int attr, int dev) {
    if (!v) return fail(cudaErrorInvalidValue);
    *v = 0;
    if (oc_devattr(attr, dev, v)) return fail(cudaErrorInvalidValue);
    return good();
}

cudaError_t cudaMemGetInfo(size_t *freeb, size_t *total) {
    // No allocator accounting exists in the clean-room driver, so free memory is not knowable. The
    // total is real; reporting total as free would be a lie that lets a caller over-commit.
    if (total) *total = 0;
    if (freeb) *freeb = 0;
    size_t tm = 0;
    if (oc_device_total_mem(&tm, 0) != 0) return fail(cudaErrorUnknown);
    if (total) *total = tm;
    if (freeb) *freeb = 0;
    return good();
}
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
    case cudaMemcpyDeviceToDevice:
        // A real device-to-device copy through the driver. This used to stage through
        // host memory, which was two transfers where one belongs.
        return oc_d2d((oc_devptr)(uintptr_t)dst, (oc_devptr)(uintptr_t)src, bytes)
                   ? fail(cudaErrorInvalidValue) : good();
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
