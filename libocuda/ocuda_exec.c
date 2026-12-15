/*
 * ocuda_exec.c — the execute backend for libocuda.
 *
 * WHY THIS EXISTS
 *
 * libocuda answered every submission with CUDA_ERROR_NOT_SUPPORTED, which is honest but useless: a
 * caller cannot run anything. This file gives it a real execution path, and states plainly which one
 * ran.
 *
 * Two backends, chosen once at cuInit:
 *
 *   nvdriver   our own escape (0xda) on an OPEN kernel driver, nvidia_rs.ko. This is the target:
 *              no NVIDIA user-space AND no NVIDIA kernel code.
 *   shim       open-furylibcuda's proven PTX load/launch path, which reaches the vendor kernel driver.
 *              Used when the open driver is absent, and ANNOUNCED on stderr.
 *
 * The rule that has to survive: a caller must never be told a kernel ran when it did not. So the backend
 * name is queryable (ocuda_exec_backend) and printed by every test, and when neither backend can execute,
 * submission still refuses rather than returning success.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <stdint.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include "opencuda_escape.h"

/* The escape client's protocol logic is in ocuda_escape_client.c and is tested against a mock kernel. */
typedef int (*oc_ioctl_fn)(int fd, unsigned long request, void *arg);
typedef struct { uint32_t version, flags, max_commands, align; } ocuda_escape_caps;
extern int ocuda_escape_probe(oc_ioctl_fn fn, int fd, ocuda_escape_caps *out);
extern int ocuda_escape_submit(oc_ioctl_fn fn, int fd, uint64_t commands, uint32_t len, uint32_t flags);

static int raw_ioctl(int fd, unsigned long request, void *arg) { return ioctl(fd, request, arg); }

/* ---- the shim backend's ABI (declared by us, resolved at run time) ---- */
/* The shim exports the CUDA ABI names for device/memory and its own oc* names for module load and
 * launch, so this binding is a straight ABI match - no translation layer, nothing to get wrong. */
typedef int (*fn_init)(unsigned);
typedef int (*fn_alloc)(unsigned long long *out, size_t bytes);
typedef int (*fn_free)(unsigned long long p);
typedef int (*fn_h2d)(unsigned long long dst, const void *src, size_t bytes);
typedef int (*fn_d2h)(void *dst, unsigned long long src, size_t bytes);
/* Out-param form, matching open-furylibcuda exactly: returning a pointer where the caller passes one
 * produced a crash, not a wrong answer. */
typedef int (*fn_modload)(void **module, const void *image, size_t len);
typedef int (*fn_modfn)(void **fn, void *module, const char *name);
typedef int (*fn_run3)(void *fn, unsigned gx, unsigned gy, unsigned gz,
                       unsigned bx, unsigned by, unsigned bz,
                       unsigned shared, void **args);
typedef int (*fn_sync)(void);
typedef int (*fn_ctx)(void **ctx, unsigned flags, int dev);

static struct {
    void *h;
    fn_init init; fn_alloc alloc; fn_free free; fn_h2d h2d; fn_d2h d2h;
    fn_modload modload; fn_modfn modfn; fn_run3 run3; fn_sync sync; fn_ctx ctx;
    int ready;
} g;

/* 0 = unknown, 1 = shim, 2 = nvdriver escape */
static int g_backend = 0;

static const char *SHIM_SO = "libopen_furylibcuda.so";

int ocuda_exec_init(void) {
    if (g.ready) return 0;

    /* The vendor shim is only opened when explicitly requested. Loading it silently was the exact
     * defect fixed in ocrt.c: a "dependency free" path that quietly opened libcuda.so. */
    const char *v = getenv("OC_VENDOR_DRIVER");
    if (v && v[0] == '1') {
        g.h = dlopen(SHIM_SO, RTLD_NOW | RTLD_GLOBAL);
        if (g.h) {
            g.init    = (fn_init)   dlsym(g.h, "cuInit");
            g.alloc   = (fn_alloc)  dlsym(g.h, "cuMemAlloc_v2");
            g.free    = (fn_free)   dlsym(g.h, "cuMemFree_v2");
            g.h2d     = (fn_h2d)    dlsym(g.h, "cuMemcpyHtoD_v2");
            g.d2h     = (fn_d2h)    dlsym(g.h, "cuMemcpyDtoH_v2");
            g.modload = (fn_modload)dlsym(g.h, "ocModuleLoad");
            g.modfn   = (fn_modfn)  dlsym(g.h, "ocModuleGetFunction");
            g.run3    = (fn_run3)   dlsym(g.h, "ocLaunch");
            g.sync    = (fn_sync)   dlsym(g.h, "ocSync");
            g.ctx     = (fn_ctx)    dlsym(g.h, "cuCtxCreate_v2");
            if (g.init && g.alloc && g.free && g.h2d && g.d2h && g.modload && g.modfn &&
                g.run3 && g.sync && g.init(0) == 0) {
                /* The shim's oc_init() creates a context; binding cu* directly bypasses it, and
                 * without a context every allocation fails. Creating it here is what makes this
                 * backend actually work rather than merely load. */
                if (g.ctx) {
                    void *c = NULL;
                    if (g.ctx(&c, 0, 0) != 0) return 1;
                }
                g.ready = 1;
                g_backend = 1;
                fprintf(stderr, "[libocuda] backend: shim (open-furylibcuda -> vendor kernel driver). "
                                "Not vendor-free; OC_VENDOR_DRIVER=1 was set.\n");
                return 0;
            }
        }
    }

    /*
     * The open kernel driver (nvidia_rs.ko, patched with our 0xda escape).
     *
     * We negotiate here, and we stop at negotiate. The kernel side reports its wire version, flags,
     * ceiling and alignment; it deliberately does NOT accept command words yet, because submission on
     * this driver belongs to its existing channel path (spec/re/nvdriver-integration.md section 9).
     *
     * So backend 2 means "the open driver is present and speaking our protocol", and ocuda_exec_ready()
     * stays 0 - meaning submission still refuses rather than pretending. When the channel-side wiring
     * lands, this is the branch that starts returning 1.
     */
    const char *node = getenv("OCUDA_NODE");
    if (!node) node = "/dev/nvidiactl";
    int fd = open(node, O_RDWR | O_CLOEXEC);
    if (fd >= 0) {
        ocuda_escape_caps caps;
        if (ocuda_escape_probe(raw_ioctl, fd, &caps) == 0) {
            g_backend = 2;
            fprintf(stderr, "[libocuda] nvdriver escape 0xda answered: version %u, flags 0x%x, "
                            "ceiling %u, align %u. Negotiated only - submission follows the driver's "
                            "channel path, so execution still refuses.\n",
                    caps.version, caps.flags, caps.max_commands, caps.align);
            close(fd);
            return 1;
        }
        close(fd);
    }

    return 1;
}

const char *ocuda_exec_backend(void) {
    switch (g_backend) {
        case 1: return "shim (open-furylibcuda -> vendor kernel driver)";
        case 2: return "nvdriver (0xda escape negotiated; execution not wired)";
        default: return "none";
    }
}

int ocuda_exec_ready(void) { return g.ready; }

int ocuda_exec_alloc(void **out, size_t bytes) {
    unsigned long long p = 0;
    if (!g.ready || !g.alloc) return 1;
    int rc = g.alloc(&p, bytes);
    if (!rc && out) *out = (void *)(uintptr_t)p;
    return rc;
}
int ocuda_exec_free(void *p) { return (g.ready && g.free) ? g.free((unsigned long long)(uintptr_t)p) : 1; }
int ocuda_exec_h2d(void *dst, const void *src, size_t n) { return (g.ready && g.h2d) ? g.h2d((unsigned long long)(uintptr_t)dst, src, n) : 1; }
int ocuda_exec_d2h(void *dst, const void *src, size_t n) { return (g.ready && g.d2h) ? g.d2h(dst, (unsigned long long)(uintptr_t)src, n) : 1; }
int ocuda_exec_sync(void) { return (g.ready && g.sync) ? g.sync() : 1; }

void *ocuda_exec_module_load(const char *ptx) {
    void *m = NULL;
    if (!g.ready || !g.modload || !ptx) return NULL;
    if (g.modload(&m, ptx, strlen(ptx)) != 0) return NULL;
    return m;
}

void *ocuda_exec_module_fn(void *m, const char *name) {
    void *f = NULL;
    if (!g.ready || !g.modfn) return NULL;
    if (g.modfn(&f, m, name) != 0) return NULL;
    return f;
}

int ocuda_exec_launch(void *fn, unsigned gx, unsigned gy, unsigned gz,
                      unsigned bx, unsigned by, unsigned bz, unsigned shared, void **args) {
    if (!g.ready || !g.run3) return 1;
    return g.run3(fn, gx, gy, gz, bx, by, bz, shared, args);
}
