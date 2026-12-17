// ocrt.c — implementation of ocrt.h on top of our own runtime.
//
// The only external symbols are the ones exported by libopen_furylibcuda.so,
// which is our clean-room Rust runtime. It reaches the GPU through libcuda.so.1,
// the one binary driver interface that cannot be replaced without our own kernel
// driver (see spec/l10-open-driver-findings.md).
//
// Deliberately absent: libcudart. Nothing here needs it, and a binary that links
// it has not really left NVIDIA's user-space stack.
#define _POSIX_C_SOURCE 199309L
#include "ocrt.h"

#include <stdio.h>
#include <string.h>
#include <dlfcn.h>
#include <time.h>
#include <stdlib.h>

// ---- our runtime's exported ABI (declared by us, not by a vendor header) ----
extern int cuInit(unsigned flags);
extern int cuDeviceGetCount(int *count);
extern int cuDeviceGetAttribute(int *out, int attr, int dev);
extern int cuDeviceGetName(char *name, int len, int dev);
// WEAK on purpose. These three exist only in libocuda (the clean-room driver). libocblas links
// open-furylibcuda instead, so a hard reference broke that build outright - which it should not:
// lacking a memory-info query is a missing FEATURE, not a broken link. Each use site checks for
// NULL, so an absent implementation degrades honestly instead of failing at link time.
extern int cuDeviceTotalMem_v2(size_t *bytes, int dev) __attribute__((weak));
extern int ocMemInfo(unsigned long long *freeb, unsigned long long *total) __attribute__((weak));
extern int ocSetDeviceProfile(int major, int minor, int sm, long long total_mem,
                              int shared_per_block, int warp_size, int max_threads_per_block) __attribute__((weak));
extern int cuCtxCreate_v2(void **ctx, unsigned flags, int dev);
extern int cuMemAlloc_v2(uint64_t *ptr, size_t bytes);
extern int cuMemHostAlloc(void **pp, size_t bytes, unsigned flags);
extern int cuMemHostGetDevicePointer_v2(uint64_t *pdptr, void *p, unsigned flags);
extern int cuMemFreeHost(void *p);
extern int cuMemFree_v2(uint64_t ptr);
extern int cuMemcpyHtoD_v2(uint64_t dst, const void *src, size_t bytes);
extern int cuMemcpyDtoD_v2(uint64_t dst, uint64_t src, size_t bytes);
extern int cuMemcpyDtoH_v2(void *dst, uint64_t src, size_t bytes);
extern int ocModuleLoad(void **module, const void *image, size_t len);
extern int ocModuleGetFunction(void **f, void *module, const char *name);
extern int ocLaunch(void *f, unsigned gx, unsigned gy, unsigned gz,
                    unsigned bx, unsigned by, unsigned bz,
                    unsigned shared, void **args);
extern int ocSync(void);
extern const char *ocVersion(void);
extern const char *ocBackendName(void);

static char g_err[192];
static int  g_ready;

static int fail(const char *what, int rc) {
    snprintf(g_err, sizeof g_err, "%s failed (rc=%d)", what, rc);
    return rc ? rc : 1;
}

const char *oc_last_error(void) { return g_err[0] ? g_err : "ok"; }
void oc_clear_error(void) { g_err[0] = 0; }

int oc_init(void) {
    if (g_ready) return 0;
    int rc = cuInit(0);
    if (rc) return fail("cuInit", rc);
    int n = 0;
    rc = cuDeviceGetCount(&n);
    if (rc) return fail("cuDeviceGetCount", rc);
    if (n < 1) return fail("no CUDA-capable device", 1);
    void *ctx = NULL;
    rc = cuCtxCreate_v2(&ctx, 0, 0);
    if (rc) return fail("cuCtxCreate", rc);
    g_ready = 1;
    return 0;
}

int oc_device_count(int *out) {
    if (!out) return fail("oc_device_count: null out", 1);
    int n = 0;
    // Implicit initialisation, because the vendor runtime does it too: cudaGetDeviceCount on a fresh
    // process answers without the caller calling cudaFree(0) or similar first. Initialising is safe -
    // it creates no context and allocates nothing.
    cuInit(0);
    int rc = cuDeviceGetCount(&n);
    if (rc) { *out = 0; return fail("cuDeviceGetCount", rc); }
    *out = n;
    return 0;
}

int oc_device_total_mem(size_t *out, int dev) {
    if (!out) return fail("oc_device_total_mem: null out", 1);
    *out = 0;
    if (!cuDeviceTotalMem_v2) return fail("cuDeviceTotalMem not provided by this driver backend", 1);
    int rc = cuDeviceTotalMem_v2(out, dev);
    return rc ? fail("cuDeviceTotalMem", rc) : 0;
}

int oc_device_name(char *name, int len, int dev) {
    if (!name || len <= 0) return fail("oc_device_name: bad buffer", 1);
    name[0] = 0;
    int rc = cuDeviceGetName(name, len, dev);
    return rc ? fail("cuDeviceGetName", rc) : 0;
}

int oc_mem_info(size_t *freeb, size_t *total) {
    unsigned long long f = 0, t = 0;
    if (!ocMemInfo) {
        if (freeb) *freeb = 0;
        if (total) *total = 0;
        return fail("ocMemInfo not provided by this driver backend", 1);
    }
    int rc = ocMemInfo(&f, &t);
    if (rc) {
        if (freeb) *freeb = 0;
        if (total) *total = 0;
        return fail("ocMemInfo", rc);
    }
    if (freeb) *freeb = (size_t)f;
    if (total) *total = (size_t)t;
    return 0;
}

int oc_devattr(int attr, int dev, int *out) {
    if (oc_init()) return 1;
    int rc = cuDeviceGetAttribute(out, attr, dev);
    return rc ? fail("cuDeviceGetAttribute", rc) : 0;
}

int oc_set_profile(int major, int minor, int sm, long long total_mem,
                   int shared_per_block, int warp_size, int max_threads_per_block) {
    if (!ocSetDeviceProfile) return fail("ocSetDeviceProfile not provided by this driver backend", 1);
    int rc = ocSetDeviceProfile(major, minor, sm, total_mem,
                                shared_per_block, warp_size, max_threads_per_block);
    return rc ? fail("ocSetDeviceProfile", rc) : 0;
}

int oc_alloc(oc_devptr *out, size_t bytes) {
    if (!out) return fail("oc_alloc: null out", 1);
    // Auto-initialise: requiring every caller to call oc_init() first is a
    // foot-gun that fails as a silent garbage pointer, not a clear error.
    if (oc_init()) return 1;
    int rc = cuMemAlloc_v2(out, bytes);
    return rc ? fail("cuMemAlloc", rc) : 0;
}

int oc_free(oc_devptr p) {
    int rc = cuMemFree_v2(p);
    return rc ? fail("cuMemFree", rc) : 0;
}

int oc_h2d(oc_devptr dst, const void *src, size_t bytes) {
    int rc = cuMemcpyHtoD_v2(dst, src, bytes);
    return rc ? fail("cuMemcpyHtoD", rc) : 0;
}

int oc_d2h(void *dst, oc_devptr src, size_t bytes) {
    int rc = cuMemcpyDtoH_v2(dst, src, bytes);
    return rc ? fail("cuMemcpyDtoH", rc) : 0;
}

int oc_memset(oc_devptr dst, int byte, size_t bytes) {
    // Prefer the driver's own memset. This used to fill a 4096-byte host buffer and
    // push it over PCIe in a loop, which measured 1.1 GB/s where the device can do an
    // order of magnitude more. Resolved from RTLD_DEFAULT so it comes from
    // libcuda.so.1 - the one binary interface this project does not replace.
    static int (*sym)(uint64_t, unsigned char, size_t) = NULL;
    static int tried = 0;
    if (!tried) {
        tried = 1;
        // Resolve the PLAIN symbol first. If libocuda is the linked driver this binds to our own
        // memset; if open-furylibcuda is linked it binds to its re-export. Only when neither is
        // present AND the vendor shim was explicitly requested do we open libcuda.so.1 - opening it
        // unconditionally was a hidden dependency on NVIDIA user-space in a "dependency free" build,
        // and it defeated the OC_VENDOR_DRIVER gate (spec/oc-0024).
        sym = (int (*)(uint64_t, unsigned char, size_t))dlsym(RTLD_DEFAULT, "cuMemsetD8_v2");
        if (!sym) sym = (int (*)(uint64_t, unsigned char, size_t))dlsym(RTLD_DEFAULT, "cuMemsetD8");
        if (!sym) {
            const char *v = getenv("OC_VENDOR_DRIVER");
            if (v && v[0] == '1') {
                void *h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
                if (h) dlerror();
                sym = (int (*)(uint64_t, unsigned char, size_t))dlsym(RTLD_DEFAULT, "cuMemsetD8_v2");
                if (!sym) sym = (int (*)(uint64_t, unsigned char, size_t))dlsym(RTLD_DEFAULT, "cuMemsetD8");
            }
        }
    }
    if (sym && bytes) {
        int (*fn)(uint64_t, unsigned char, size_t) =
            (int (*)(uint64_t, unsigned char, size_t))sym;
        int rc = fn(dst, (unsigned char)byte, bytes);
        if (!rc) return 0;
    }
    unsigned char buf[4096];
    memset(buf, byte, sizeof buf);
    size_t done = 0;
    while (done < bytes) {
        size_t n = bytes - done < sizeof buf ? bytes - done : sizeof buf;
        int rc = cuMemcpyHtoD_v2(dst + done, buf, n);
        if (rc) return fail("cuMemcpyHtoD (memset)", rc);
        done += n;
    }
    return 0;
}

oc_module *oc_module_load(const char *ptx, size_t len) {
    if (oc_init()) return NULL;
    if (!ptx || len == 0) {
        fail("oc_module_load: empty PTX image", 1);
        return NULL;
    }
    void *m = NULL;
    int rc = ocModuleLoad(&m, ptx, len);
    if (rc) {
        fail("ocModuleLoad", rc);
        return NULL;
    }
    return (oc_module *)m;
}

void *oc_module_fn(oc_module *m, const char *kernel_name) {
    void *f = NULL;
    int rc = ocModuleGetFunction(&f, (void *)m, kernel_name);
    if (rc) {
        fail("ocModuleGetFunction", rc);
        return NULL;
    }
    return f;
}

int oc_run3(void *fn, unsigned gx, unsigned gy, unsigned gz,
            unsigned bx, unsigned by, unsigned bz, unsigned shared, void **args) {
    if (!fn) return fail("oc_run3: null function", 1);
    int rc = ocLaunch(fn, gx, gy, gz, bx, by, bz, shared, args);
    return rc ? fail("ocLaunch", rc) : 0;
}

int oc_run(void *fn, unsigned grid, unsigned block, unsigned shared, void **args) {
    if (!fn) return fail("oc_run: null function", 1);
    int rc = ocLaunch(fn, grid, 1, 1, block, 1, 1, shared, args);
    return rc ? fail("ocLaunch", rc) : 0;
}

int oc_sync(void) {
    int rc = ocSync();
    return rc ? fail("ocSync", rc) : 0;
}

/* ---- device-side timing: a cuEvent pair, resolved the same way the rest of this file resolves the driver ---- */
typedef void *oc_ev_h;
static oc_ev_h ev_a, ev_b;
static int ev_state;    /* 0 = untried, 1 = ok, -1 = unavailable */
static double ev_ms = -1.0;

static int (*p_ev_create)(oc_ev_h *, unsigned);
static int (*p_ev_record)(oc_ev_h, void *);
static int (*p_ev_sync)(oc_ev_h);
static int (*p_ev_elapsed)(float *, oc_ev_h, oc_ev_h);

static void ev_resolve(void) {
    if (ev_state) return;
    ev_state = -1;
    /* RTLD_DEFAULT first: if whatever loaded the driver put its symbols in the global scope, that is them. It is
     * not, under this runtime - the shim opens the driver privately - so fall back to opening the driver ourselves.
     * Both paths are dlsym over a handle; neither adds a link-time dependency. */
    void *h = RTLD_DEFAULT;
    p_ev_create = (int (*)(oc_ev_h *, unsigned))dlsym(h, "cuEventCreate");
    if (!p_ev_create) {
        void *own = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!own) own = dlopen("libcuda.so", RTLD_NOW | RTLD_LOCAL);
        if (!own) return;
        h = own;
        p_ev_create = (int (*)(oc_ev_h *, unsigned))dlsym(h, "cuEventCreate");
        if (!p_ev_create) return;
    }
    p_ev_record = (int (*)(oc_ev_h, void *))dlsym(h, "cuEventRecord");
    p_ev_sync = (int (*)(oc_ev_h))dlsym(h, "cuEventSynchronize");
    p_ev_elapsed = (int (*)(float *, oc_ev_h, oc_ev_h))dlsym(h, "cuEventElapsedTime");
    if (!p_ev_record || !p_ev_sync || !p_ev_elapsed) return;
    if (p_ev_create(&ev_a, 0) || p_ev_create(&ev_b, 0)) return;
    ev_state = 1;
}

int oc_ev_available(void) { ev_resolve(); return ev_state == 1; }
int oc_ev_start(void) { ev_resolve(); if (ev_state != 1) return 1; return p_ev_record(ev_a, NULL) ? 1 : 0; }
int oc_ev_stop(void) {
    float f = 0.0f;
    ev_resolve();
    if (ev_state != 1) return 1;
    if (p_ev_record(ev_b, NULL)) return 1;
    if (p_ev_sync(ev_b)) return 1;
    if (p_ev_elapsed(&f, ev_a, ev_b)) return 1;
    ev_ms = (double)f;
    return 0;
}
double oc_ev_ms(void) { return ev_ms; }

double oc_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

// Device-to-device copy. The driver has had this all along (oc-0012 lists
// cuMemcpyDtoD_v2 in the measured call sequence); the runtime layer used to stage
// these through host memory, which was two copies and a waste.
int oc_d2d(oc_devptr dst, oc_devptr src, size_t bytes) {
    if (!bytes) return 0;
    int rc = cuMemcpyDtoD_v2(dst, src, bytes);
    return rc ? fail("cuMemcpyDtoD", rc) : 0;
}

// ---- pinned host memory --------------------------------------------------
// Page-locked through the driver, so the pointer is real pinned memory and
// cuMemHostGetDevicePointer can map it. Refusing is better than silently handing
// back ordinary malloc'd memory, which is what the runtime layer used to do.
int oc_host_alloc(void **host, size_t bytes, unsigned flags) {
    if (!host) return fail("oc_host_alloc", -1);
    void *p = 0;
    int rc = cuMemHostAlloc(&p, bytes, flags);
    if (rc) return fail("cuMemHostAlloc", rc);
    *host = p;
    return 0;
}

int oc_host_free(void *host) {
    if (!host) return 0;
    int rc = cuMemFreeHost(host);
    return rc ? fail("cuMemFreeHost", rc) : 0;
}

int oc_host_devptr(void **dev, void *host, unsigned flags) {
    if (!dev || !host) return fail("oc_host_devptr", -1);
    uint64_t d = 0;
    int rc = cuMemHostGetDevicePointer_v2(&d, host, flags);
    if (rc) return fail("cuMemHostGetDevicePointer", rc);
    *dev = (void *)(uintptr_t)d;
    return 0;
}
