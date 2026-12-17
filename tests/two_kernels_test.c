// Two kernels in ONE module: does our PTX with two `.entry` blocks load, and can BOTH be launched?
//
// This is the proof for the multi-kernel work. Emitting a second `.entry` is only correct if the driver accepts
// the module and resolves both symbols - a module that loads but cannot resolve k2 would be a structural pass and
// a functional failure, which is exactly the class of bug this project keeps finding.
//
// Exit 0 pass, 1 fail, 3 refused (no PTX file, no driver, no GPU).
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int (*fn_init)(unsigned);
typedef int (*fn_getdev)(int *, int);
typedef int (*fn_ctxcreate)(void **, unsigned, int, unsigned);
typedef int (*fn_modload)(void **, const void *);
typedef int (*fn_getfn)(void **, void *, const char *);   /* CUresult cuModuleGetFunction(CUfunction*, CUmodule, const char*) */
typedef int (*fn_memalloc)(void **, size_t);
typedef int (*fn_memcpy)(void *, const void *, size_t, int);
typedef int (*fn_launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);
typedef int (*fn_sync)(void);

int main(int argc, char **argv) {
    const char *ptx = argc > 1 ? argv[1] : "build/two.ptx";
    FILE *f = fopen(ptx, "rb");
    if (!f) { printf("REFUSED: no PTX at %s (build it with: ocgen cu tests/fixtures/two_kernels.cu -o %s)\n", ptx, ptx); return 3; }
    static char img[1 << 16];
    size_t n = fread(img, 1, sizeof img - 1, f);
    fclose(f);

    void *h = dlopen("libcuda.so.1", RTLD_NOW);
    if (!h) h = dlopen("libcuda.so", RTLD_NOW);
    if (!h) { printf("REFUSED: no driver\n"); return 3; }
    fn_init init = (fn_init)dlsym(h, "cuInit");
    fn_getdev getdev = (fn_getdev)dlsym(h, "cuDeviceGet");
    fn_ctxcreate mkctx = (fn_ctxcreate)dlsym(h, "cuCtxCreate_v2");
    fn_modload load = (fn_modload)dlsym(h, "cuModuleLoadData");
    fn_getfn getfn = (fn_getfn)dlsym(h, "cuModuleGetFunction");
    fn_memalloc alloc = (fn_memalloc)dlsym(h, "cuMemAlloc_v2");
    fn_memcpy copy = (fn_memcpy)dlsym(h, "cuMemcpyDtoH_v2");
    fn_launch launch = (fn_launch)dlsym(h, "cuLaunchKernel");
    fn_sync sync = (fn_sync)dlsym(h, "cuCtxSynchronize");
    if (!init || !getdev || !mkctx || !load || !getfn || !alloc || !copy || !launch || !sync) {
        printf("REFUSED: driver is missing an entry point this test needs\n");
        return 3;
    }
    if (init(0) != 0) { printf("REFUSED: cuInit failed (no GPU?)\n"); return 3; }
    int dev = 0;
    if (getdev(&dev, 0) != 0) { printf("REFUSED: no device\n"); return 3; }
    void *ctx = NULL;
    if (mkctx(&ctx, 0, dev, 0) != 0) { printf("REFUSED: cannot create a context\n"); return 3; }

    void *mod = NULL;
    int rc = load(&mod, img);
    printf("  %s cuModuleLoadData = %d\n", rc ? "FAIL" : "ok  ", rc);
    if (rc) return 1;

    void *k1 = NULL, *k2 = NULL;
    int r1 = getfn(&k1, mod, "k1"), r2 = getfn(&k2, mod, "k2");
    printf("  %s resolves k1 (rc=%d)\n", r1 ? "FAIL" : "ok  ", r1);
    printf("  %s resolves k2 (rc=%d)\n", r2 ? "FAIL" : "ok  ", r2);
    if (r1 || r2) return 1;

    int fails = 0;
    struct { void *fn; int v; int want; const char *name; } cases[] = {
        { k1, 41, 42, "k1" }, { k2, 4, 40, "k2" },
    };
    for (int c = 0; c < 2; c++) {
        void *d = NULL;
        if (alloc(&d, 4) != 0) { printf("  FAIL alloc\n"); return 1; }
        int zero = 0, got = -1;
        void *args[] = { &d, &cases[c].v };
        rc = launch(cases[c].fn, 1, 1, 1, 1, 1, 1, 0, NULL, args, NULL);
        int rs = rc ? rc : sync();
        copy(&got, d, 4, 1);
        printf("  %s %s(.., %d) -> %d (want %d)\n", (rs || got != cases[c].want) ? "FAIL" : "ok  ",
               cases[c].name, cases[c].v, got, cases[c].want);
        if (got != cases[c].want) fails++;
        (void)zero;
    }
    printf("%s\n", fails ? "FAILED" : "PASS: two kernels in one module load, resolve and run");
    return fails ? 1 : 0;
}
