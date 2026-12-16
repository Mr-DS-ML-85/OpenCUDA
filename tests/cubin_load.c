// Load and launch an .otx cubin through the driver API, using dlopen only.
// No CUDA toolkit, no headers, no nvcc: this is the same vendor-driver interface the local shim uses.
#include <stdio.h>
#include <stdlib.h>
#include <dlfcn.h>
#include <stdint.h>

typedef int (*fn_i)(unsigned);
typedef int (*fn_ip)(int *, int);
typedef int (*fn_ipp)(void **, unsigned, int);
typedef int (*fn_ppv)(void **, const void *);
typedef int (*fn_pmod)(void **, void *, const char *);
typedef int (*fn_launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                         unsigned, void *, void **, void **);
typedef int (*fn_sync)(void);

static const char *ename(int rc) {
    switch (rc) {
        case 0:   return "CUDA_SUCCESS";
        case 1:   return "INVALID_VALUE";
        case 200: return "INVALID_IMAGE";
        case 209: return "NO_BINARY_FOR_GPU";
        case 222: return "UNSUPPORTED_PTX_VERSION";
        case 400: return "INVALID_HANDLE";
        case 700: return "ILLEGAL_ADDRESS";
        case 719: return "LAUNCH_FAILED";
        default:  return "?";
    }
}

int main(int argc, char **argv) {
    if (argc < 3) { printf("usage: %s cubin entry\n", argv[0]); return 2; }
    void *h = dlopen("libcuda.so.1", RTLD_NOW);
    if (!h) h = dlopen("libcuda.so", RTLD_NOW);
    if (!h) { printf("no libcuda: %s\n", dlerror()); return 2; }

    fn_i cuInit = (fn_i)dlsym(h, "cuInit");
    fn_ip cuDeviceGet = (fn_ip)dlsym(h, "cuDeviceGet");
    fn_ipp cuCtxCreate = (fn_ipp)dlsym(h, "cuCtxCreate_v2");
    if (!cuCtxCreate) cuCtxCreate = (fn_ipp)dlsym(h, "cuCtxCreate");
    fn_ppv cuModuleLoadData = (fn_ppv)dlsym(h, "cuModuleLoadData");
    fn_pmod cuModuleGetFunction = (fn_pmod)dlsym(h, "cuModuleGetFunction");
    fn_launch cuLaunchKernel = (fn_launch)dlsym(h, "cuLaunchKernel");
    fn_sync cuCtxSynchronize = (fn_sync)dlsym(h, "cuCtxSynchronize");

    int rc = cuInit(0);
    printf("cuInit          %d %s\n", rc, ename(rc));
    if (rc) return 1;
    int dev = 0;
    rc = cuDeviceGet(&dev, 0);
    printf("cuDeviceGet     %d %s (dev=%d)\n", rc, ename(rc), dev);
    void *ctx = NULL;
    rc = cuCtxCreate(&ctx, 0, dev);
    printf("cuCtxCreate     %d %s\n", rc, ename(rc));
    if (rc) return 1;

    FILE *f = fopen(argv[1], "rb");
    if (!f) { printf("cannot open %s\n", argv[1]); return 2; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    void *img = malloc((size_t)n);
    if (fread(img, 1, (size_t)n, f) != (size_t)n) return 2;
    fclose(f);

    void *mod = NULL;
    rc = cuModuleLoadData(&mod, img);
    printf("cuModuleLoadData %d %s   <<< the question\n", rc, ename(rc));
    if (rc) return 1;

    void *fn = NULL;
    rc = cuModuleGetFunction(&fn, mod, argv[2]);
    printf("cuModuleGetFunc %d %s (fn=%p)\n", rc, ename(rc), fn);
    if (rc) return 1;

    rc = cuLaunchKernel(fn, 1,1,1, 1,1,1, 0, NULL, NULL, NULL);
    printf("cuLaunchKernel  %d %s\n", rc, ename(rc));
    rc = cuCtxSynchronize();
    printf("cuCtxSynchronize %d %s\n", rc, ename(rc));

    int ok = (rc == 0);
    printf("%s\n", ok ? "PASS: our own cubin was loaded and executed by the driver"
                      : "FAIL: load or launch refused");
    return ok ? 0 : 1;
}
