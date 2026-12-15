// Proves libocuda answers the measured contract without any NVIDIA library.
//
// Loaded with dlopen so the absence of libcuda.so is a runtime fact, not a link-time assumption.
#include <stdio.h>
#include <dlfcn.h>
#include <string.h>
#include <stdint.h>

typedef int (*fn_i)(unsigned);
typedef int (*fn_pi)(int *);
typedef int (*fn_piii)(int *, int, int);
typedef int (*fn_pu)(unsigned long long *);
typedef int (*fn_u64)(unsigned long long);
typedef int (*fn_puu)(unsigned long long *, unsigned long long);
typedef int (*fn_pch)(char *, int, int);
typedef int (*fn_pp)(void **, unsigned int, int);
typedef int (*fn_ph)(void **, const void *);
typedef int (*fn_ghi)(void **, void *, const char *);

static int fails = 0;
static void ck(const char *what, int got, int want) {
    if (got != want) { printf("  FAIL %-34s got %d want %d\n", what, got, want); fails++; }
    else printf("  ok   %-34s %d\n", what, got);
}

int main(void) {
    void *h = dlopen("/tmp/ocuda/libocuda.so", RTLD_NOW);
    if (!h) { printf("dlopen failed: %s\n", dlerror()); return 1; }
    printf("loaded libocuda.so\n");

    const char *(*bname)(void) = dlsym(h, "ocuda_backend_name");
    printf("backend: %s\n\n", bname ? bname() : "(none)");

    fn_i  init   = dlsym(h, "cuInit");
    fn_pi devcnt = dlsym(h, "cuDeviceGetCount");
    fn_puu alloc = dlsym(h, "cuMemAlloc_v2");
    fn_u64 freev = dlsym(h, "cuMemFree_v2");
    fn_pch name  = dlsym(h, "cuDeviceGetName");
    fn_pp  ctx   = dlsym(h, "cuCtxCreate_v2");
    fn_piii attr  = dlsym(h, "cuDeviceGetAttribute");
    fn_ph  mload = dlsym(h, "cuModuleLoadData");
    fn_ghi gfn   = dlsym(h, "cuModuleGetFunction");
    if (!init || !devcnt || !alloc || !freev || !name || !ctx || !attr || !mload || !gfn) {
        printf("missing symbol\n"); return 1;
    }

    printf("-- uninitialised behaviour (measured: 999, never success) --\n");
    int n = -1;
    int before = devcnt(&n);
    ck("cuDeviceGetCount before cuInit", before, 999);

    printf("\n-- after cuInit --\n");
    ck("cuInit", init(0), 0);
    ck("cuDeviceGetCount", devcnt(&n), 0);
    printf("     device count = %d\n", n);

    char nm[64]; memset(nm, 0, sizeof nm);
    ck("cuDeviceGetName", name(nm, sizeof nm, 0), 0);
    printf("     name = %s\n", nm);

    int v = -1;
    ck("cuDeviceGetAttribute(75)", attr(&v, 75, 0), 0);
    if (v < 0) { printf("  FAIL attribute value\n"); fails++; }

    unsigned long long p = 0;
    ck("cuMemAlloc_v2(4096)", alloc(&p, 4096), 0);
    printf("     ptr = 0x%llx\n", p);
    ck("cuMemAlloc_v2(NULL out)", alloc(NULL, 4096), 1);
    ck("cuMemAlloc_v2(0 bytes)", alloc(&p, 0), 1);
    unsigned long long q = 0;
    ck("cuMemAlloc_v2(1 byte)", alloc(&q, 1), 0);
    ck("cuMemFree_v2(valid)", freev(q), 0);
    ck("cuMemFree_v2(again = invalid)", freev(q), 1);

    printf("\n-- zero length is a no-op, zero size is not (memset @0x7bd10 has no size test) --\n");
    {
        // NOTE: `p` was zeroed by the failed cuMemAlloc_v2(&p, 0) above - that is the measured
        // output-zeroing behaviour, and it is why these checks allocate a fresh pointer.
        unsigned long long fresh = 0;
        ck("alloc fresh for zero-length checks", alloc(&fresh, 256), 0);
        typedef int (*fn_cp)(unsigned long long, unsigned long long, unsigned long long);
        fn_cp cp = dlsym(h, "cuMemcpyDtoD_v2");
        ck("cuMemcpyDtoD_v2(0 bytes)", cp ? cp(fresh, fresh, 0) : -1, 0);
        typedef int (*fn_ms)(unsigned long long, unsigned char, unsigned long long);
        fn_ms ms = dlsym(h, "cuMemsetD8_v2");
        ck("cuMemsetD8_v2(0 bytes)", ms ? ms(fresh, 0, 0) : -1, 0);
        ck("cuMemsetD8_v2(null dst)", ms ? ms(0, 0, 16) : -1, 1);
    }

    void *c = NULL;
    ck("cuCtxCreate_v2", ctx(&c, 0, 0), 0);
    ck("cuCtxCreate_v2(neg dev)", ctx(&c, 0, -1), 101);

    printf("\n-- unknown attribute must be refused, not defaulted --\n");
    int u = -1;
    ck("cuDeviceGetAttribute(9999)", attr(&u, 9999, 0), 1);
    if (u != 0) { printf("  FAIL output not zeroed (got %d)\n", u); fails++; }

    printf("\n-- module path --\n");
    void *mod = NULL;
    ck("cuModuleLoadData(NULL image)", mload(&mod, NULL), 200);
    const char img[] = "oc-image";
    /* No executor configured in this build => 801, and NOT 0. A module handle that cannot run would
     * make the first launch look successful while producing nothing. */
    ck("cuModuleLoadData (no executor -> 801)", mload(&mod, img), 801);
    void *fn = NULL;
    ck("cuModuleGetFunction (no executor -> 801)", gfn(&fn, mod, "kernel"), 801);
    if (fn != NULL) { printf("  FAIL no function handle produced\n"); fails++; } else printf("  ok   no function handle produced\n");

    printf("\n%s (%d failures)\n", fails ? "FAILED" : "PASS", fails);
    return fails ? 1 : 0;
}
