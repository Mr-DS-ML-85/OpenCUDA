// Does a by-value `uint2` parameter read its two halves from the right places?
//
// The frontend reads members out of the parameter space with `ld.param` at their own offsets, and an 8-byte
// aggregate can also live in one 64-bit register, where `.y` is the HIGH half. Both paths once returned the low
// half - a wrong answer with no error - so this runs the kernel and checks the arithmetic.
//
// Exit 0 pass, 1 fail, 3 refused (no PTX, no driver, no GPU).
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>

typedef int (*fn_init)(unsigned);
typedef int (*fn_getdev)(int *, int);
typedef int (*fn_ctx)(void **, unsigned, int, unsigned);
typedef int (*fn_load)(void **, const void *);
typedef int (*fn_getfn)(void **, void *, const char *);
typedef int (*fn_alloc)(void **, size_t);
typedef int (*fn_copy)(void *, const void *, size_t, int);
typedef int (*fn_launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                         void *, void **, void **);
typedef int (*fn_sync)(void);

int main(int argc, char **argv) {
    const char *ptx = argc > 1 ? argv[1] : "build/aggregate_param.ptx";
    FILE *f = fopen(ptx, "rb");
    if (!f) { printf("REFUSED: no PTX at %s\n", ptx); return 3; }
    static char img[1 << 16];
    size_t got_bytes = fread(img, 1, sizeof img - 1, f);
    fclose(f);
    (void)got_bytes;
    void *h = dlopen("libcuda.so.1", RTLD_NOW);
    if (!h) { printf("REFUSED: no driver\n"); return 3; }
    fn_init ini = (fn_init)dlsym(h, "cuInit");
    fn_getdev gd = (fn_getdev)dlsym(h, "cuDeviceGet");
    fn_ctx cc = (fn_ctx)dlsym(h, "cuCtxCreate_v2");
    fn_load ml = (fn_load)dlsym(h, "cuModuleLoadData");
    fn_getfn gf = (fn_getfn)dlsym(h, "cuModuleGetFunction");
    fn_alloc ma = (fn_alloc)dlsym(h, "cuMemAlloc_v2");
    fn_copy cp = (fn_copy)dlsym(h, "cuMemcpyDtoH_v2");
    fn_launch lc = (fn_launch)dlsym(h, "cuLaunchKernel");
    fn_sync sy = (fn_sync)dlsym(h, "cuCtxSynchronize");
    if (!ini || !gd || !cc || !ml || !gf || !ma || !cp || !lc || !sy) { printf("REFUSED: driver too old\n"); return 3; }
    if (ini(0) != 0) { printf("REFUSED: no GPU\n"); return 3; }
    int dev = 0;
    gd(&dev, 0);
    void *ctx = NULL;
    if (cc(&ctx, 0, dev, 0) != 0) { printf("REFUSED: no context\n"); return 3; }
    void *mod = NULL;
    if (ml(&mod, img) != 0) { printf("  FAIL cuModuleLoadData\n"); return 1; }
    void *k = NULL, *k2 = NULL;
    if (gf(&k, mod, "kv") != 0) { printf("  FAIL cannot resolve kv\n"); return 1; }
    if (gf(&k2, mod, "ka") != 0) { printf("  FAIL cannot resolve ka\n"); return 1; }
    void *dev_out = NULL;
    ma(&dev_out, 4);
    unsigned v[2] = { 1u, 2u };
    unsigned got = 0;
    void *args[] = { v, &dev_out };
    if (lc(k, 1, 1, 1, 1, 1, 1, 0, NULL, args, NULL) != 0 || sy() != 0) {
        printf("  FAIL launch\n");
        return 1;
    }
    cp(&got, dev_out, 4, 1);
    int ok = got == 102u;
    printf("  %s kv: v.x*100 + v.y = %u (want 102)\n", ok ? "ok  " : "FAIL", got);

    // the 12-byte aggregate: made in a helper, returned, held in a local, then read member by member
    unsigned got2 = 0;
    void *args2[] = { &dev_out };
    if (lc(k2, 1, 1, 1, 1, 1, 1, 0, NULL, args2, NULL) != 0 || sy() != 0) {
        printf("  FAIL launch ka\n");
        return 1;
    }
    cp(&got2, dev_out, 4, 1);
    int ok2 = got2 == 507u;
    printf("  %s ka: t.x*100 + t.z = %u (want 507)\n", ok2 ? "ok  " : "FAIL", got2);
    printf("%s\n", (ok && ok2) ? "PASS: aggregate members come from the right offsets, 2- and 3-member"
                               : "FAILED: an aggregate member was read from the wrong place");
    return (ok && ok2) ? 0 : 1;
}
