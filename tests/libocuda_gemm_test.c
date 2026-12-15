// A REAL GEMM THROUGH OUR DRIVER API.
//
// oc_gemm_v2 is our own kernel (32x32 shared-memory tile, 8x8 threads, 4x4 accumulators, 3216 GFLOP/s
// on the RTX 4060). Here it is loaded and launched entirely through libocuda's cu* exports, and the
// result is checked against a CPU reference.
//
// Column-major, no transposes, m/n/k multiples of the 32 tile - the kernel's own shape gate, which is a
// correctness requirement (it has no store bounds checks), not a tuning choice.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <dlfcn.h>

typedef int (*fn_i)(unsigned);
typedef int (*fn_pu)(unsigned long long *, size_t);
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
    const char *ptxfile = argc > 1 ? argv[1] : "/tmp/oc-blas-build/gemm_v2.ptx";
    const int M = 64, N = 64, K = 64;
    const float alpha = 1.0f, beta = 0.0f;

    void *h = dlopen("/tmp/ocuda/libocuda.so", RTLD_NOW);
    if (!h) { printf("dlopen: %s\n", dlerror()); return 1; }
    fn_i init = dlsym(h, "cuInit");
    fn_pu alloc = dlsym(h, "cuMemAlloc_v2");
    fn_h2d h2d = dlsym(h, "cuMemcpyHtoD_v2");
    fn_d2h d2h = dlsym(h, "cuMemcpyDtoH_v2");
    fn_modload mload = dlsym(h, "cuModuleLoadData");
    fn_modfn mfn = dlsym(h, "cuModuleGetFunction");
    fn_launch launch = dlsym(h, "cuLaunchKernel");
    fn_name bname = dlsym(h, "ocuda_backend_name");
    if (!init || !alloc || !h2d || !d2h || !mload || !mfn || !launch || !bname) { printf("  FAIL symbols\n"); return 1; }

    printf("[1/4] cuInit\n");
    ck("cuInit", init(0) == 0);
    printf("      backend: %s\n", bname());

    FILE *f = fopen(ptxfile, "rb");
    if (!f) { printf("  FAIL cannot open %s\n", ptxfile); return 1; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *ptx = (char *)malloc((size_t)n + 1);
    if (fread(ptx, 1, (size_t)n, f) != (size_t)n) { printf("  FAIL read\n"); return 1; }
    ptx[n] = 0; fclose(f);

    float *A = (float *)malloc(sizeof(float) * M * K);
    float *B = (float *)malloc(sizeof(float) * K * N);
    float *C = (float *)malloc(sizeof(float) * M * N);
    float *ref = (float *)malloc(sizeof(float) * M * N);
    for (int c = 0; c < K; c++) for (int r = 0; r < M; r++) A[r + c * M] = (float)((r * 7 + c * 3) % 11) * 0.25f;
    for (int c = 0; c < N; c++) for (int r = 0; r < K; r++) B[r + c * K] = (float)((r * 5 + c * 2) % 9) * 0.5f;
    memset(C, 0, sizeof(float) * M * N);
    // Reference: C = A*B, column-major, alpha=1 beta=0.
    for (int c = 0; c < N; c++)
        for (int r = 0; r < M; r++) {
            float acc = 0;
            for (int t = 0; t < K; t++) acc += A[r + t * M] * B[t + c * K];
            ref[r + c * M] = alpha * acc;
        }

    printf("[2/4] allocate + upload (%dx%dx%d, column-major)\n", M, N, K);
    unsigned long long dA = 0, dB = 0, dC = 0;
    ck("cuMemAlloc A", alloc(&dA, sizeof(float) * M * K) == 0 && dA);
    ck("cuMemAlloc B", alloc(&dB, sizeof(float) * K * N) == 0 && dB);
    ck("cuMemAlloc C", alloc(&dC, sizeof(float) * M * N) == 0 && dC);
    ck("cuMemcpyHtoD A", h2d(dA, A, sizeof(float) * M * K) == 0);
    ck("cuMemcpyHtoD B", h2d(dB, B, sizeof(float) * K * N) == 0);

    printf("[3/4] load oc_gemm_v2 + launch\n");
    void *mod = NULL;
    ck("cuModuleLoadData", mload(&mod, ptx) == 0 && mod != NULL);
    void *fn = NULL;
    ck("cuModuleGetFunction(oc_gemm_v2)", mfn(&fn, mod, "oc_gemm_v2") == 0 && fn != NULL);

    int mi = M, ni = N, ki = K, lda = M, ldb = K, ldc = M;
    void *args[] = { &dA, &dB, &dC, &mi, &ni, &ki, &lda, &ldb, &ldc,
                     (void *)&alpha, (void *)&beta };
    const unsigned gx = (unsigned)N / 32u, gy = (unsigned)M / 32u;   // the kernel's own tiling
    ck("cuLaunchKernel(grid n/32, m/32, block 8x8)", launch(fn, gx, gy, 1, 8, 8, 1, 0, NULL, args, NULL) == 0);

    printf("[4/4] verify\n");
    ck("cuMemcpyDtoH C", d2h(C, dC, sizeof(float) * M * N) == 0);
    float worst = 0; int wrong = 0;
    for (int i = 0; i < M * N; i++) {
        float e = fabsf(C[i] - ref[i]);
        if (e > worst) worst = e;
        if (e > 1e-4f) wrong++;
    }
    printf("      %d of %d wrong, worst error %.4e\n", wrong, M * N, worst);
    ck("GEMM matches the CPU reference", wrong == 0);

    printf("\n%s (%d failures)\n", fails ? "FAILED" : "PASS", fails);
    return fails ? 1 : 0;
}
