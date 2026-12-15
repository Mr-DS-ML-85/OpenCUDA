// libocuda EXECUTES: our driver API, a kernel compiled by our compiler, checked against a CPU reference.
//
// This is the difference between "OpenCUDA refuses" and "OpenCUDA works". Every call below goes through
// libocuda's own cu* exports; the backend it used is printed, so a green result cannot hide which
// executor ran.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <dlfcn.h>

typedef int (*fn_i)(unsigned);
typedef int (*fn_pu)(unsigned long long *, size_t);
typedef int (*fn_u64)(unsigned long long);
typedef int (*fn_h2d)(unsigned long long, const void *, size_t);
typedef int (*fn_d2h)(void *, unsigned long long, size_t);
typedef int (*fn_modload)(void **, const void *);
typedef int (*fn_modfn)(void **, void *, const char *);
typedef int (*fn_launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                         unsigned, void *, void **, void **);
typedef const char *(*fn_name)(void);

static int fails = 0;
static void ck(const char *w, int cond) { if (!cond) { printf("  FAIL %s\n", w); fails++; } else printf("  ok   %s\n", w); }

int main(int argc, char **argv) {
    const char *ptxfile = argc > 1 ? argv[1] : "/tmp/addk.ptx";
    void *h = dlopen("/tmp/ocuda/libocuda.so", RTLD_NOW);
    if (!h) { printf("dlopen: %s\n", dlerror()); return 1; }

    fn_i init = dlsym(h, "cuInit");
    fn_pu alloc = dlsym(h, "cuMemAlloc_v2");
    fn_u64 freep = dlsym(h, "cuMemFree_v2");
    fn_h2d h2d = dlsym(h, "cuMemcpyHtoD_v2");
    fn_d2h d2h = dlsym(h, "cuMemcpyDtoH_v2");
    fn_modload mload = dlsym(h, "cuModuleLoadData");
    fn_modfn mfn = dlsym(h, "cuModuleGetFunction");
    fn_launch launch = dlsym(h, "cuLaunchKernel");
    fn_name bname = dlsym(h, "ocuda_backend_name");
    if (!init || !alloc || !freep || !h2d || !d2h || !mload || !mfn || !launch || !bname) {
        printf("  FAIL symbols\n"); return 1;
    }

    printf("[1/5] cuInit\n");
    ck("cuInit", init(0) == 0);
    printf("      backend: %s\n", bname());

    FILE *f = fopen(ptxfile, "rb");
    if (!f) { printf("  FAIL cannot open %s (run ocgen first)\n", ptxfile); return 1; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *ptx = (char *)malloc((size_t)n + 1);
    if (fread(ptx, 1, (size_t)n, f) != (size_t)n) { printf("  FAIL read\n"); return 1; }
    ptx[n] = 0; fclose(f);

    printf("[2/5] allocate + upload\n");
    const int N = 256;
    float *A = (float *)malloc(sizeof(float) * N), *B = (float *)malloc(sizeof(float) * N);
    float *C = (float *)malloc(sizeof(float) * N), *ref = (float *)malloc(sizeof(float) * N);
    for (int i = 0; i < N; i++) { A[i] = (float)(i % 13) * 0.75f; B[i] = (float)(i % 5) * 2.0f; C[i] = -1.f; }
    for (int i = 0; i < N; i++) ref[i] = A[i] + B[i];

    unsigned long long dA = 0, dB = 0, dC = 0;
    ck("cuMemAlloc_v2 A", alloc(&dA, sizeof(float) * N) == 0 && dA != 0);
    ck("cuMemAlloc_v2 B", alloc(&dB, sizeof(float) * N) == 0 && dB != 0);
    ck("cuMemAlloc_v2 C", alloc(&dC, sizeof(float) * N) == 0 && dC != 0);
    ck("cuMemcpyHtoD A", h2d(dA, A, sizeof(float) * N) == 0);
    ck("cuMemcpyHtoD B", h2d(dB, B, sizeof(float) * N) == 0);

    printf("[3/5] cuModuleLoadData (PTX %ld bytes)\n", n);
    void *mod = NULL;
    ck("cuModuleLoadData", mload(&mod, ptx) == 0 && mod != NULL);
    void *fn = NULL;
    ck("cuModuleGetFunction(addk)", mfn(&fn, mod, "addk") == 0 && fn != NULL);

    printf("[4/5] cuLaunchKernel\n");
    void *args[] = { &dA, &dB, &dC };
    ck("cuLaunchKernel", launch(fn, (unsigned)(N / 64), 1, 1, 64, 1, 1, 0, NULL, args, NULL) == 0);

    printf("[5/5] read back + verify\n");
    ck("cuMemcpyDtoH C", d2h(C, dC, sizeof(float) * N) == 0);
    float worst = 0; int wrong = 0;
    for (int i = 0; i < N; i++) {
        float e = fabsf(C[i] - ref[i]);
        if (e > worst) worst = e;
        if (e > 1e-5f) wrong++;
    }
    printf("      %d of %d wrong, worst error %.3e\n", wrong, N, worst);
    ck("result matches CPU reference", wrong == 0);

    freep(dA); freep(dB); freep(dC);
    printf("\n%s (%d failures)\n", fails ? "FAILED" : "PASS", fails);
    return fails ? 1 : 0;
}
