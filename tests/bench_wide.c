// Timing for oc_gemm_wide vs oc_gemm_v2 on the same driver path.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <dlfcn.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(int argc, char **argv) {
    const int D = argc > 1 ? atoi(argv[1]) : 1024;
    const int ITERS = argc > 2 ? atoi(argv[2]) : 20;
    void *h = dlopen("/tmp/ocuda/libocuda.so", RTLD_NOW);
    int (*init)(unsigned) = dlsym(h, "cuInit");
    int (*alloc)(unsigned long long *, size_t) = dlsym(h, "cuMemAlloc_v2");
    int (*h2d)(unsigned long long, const void *, size_t) = dlsym(h, "cuMemcpyHtoD_v2");
    int (*mload)(void **, const void *) = dlsym(h, "cuModuleLoadData");
    int (*mfn)(void **, void *, const char *) = dlsym(h, "cuModuleGetFunction");
    int (*launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                  void *, void **, void **) = dlsym(h, "cuLaunchKernel");
    // Without a synchronise the launches are asynchronous and the clock measures the submission,
    // not the kernel - the first version of this benchmark "measured" 1 970 000 GFLOP/s.
    int (*sync)(void) = dlsym(h, "cuCtxSynchronize");
    int (*d2h)(void *, unsigned long long, size_t) = dlsym(h, "cuMemcpyDtoH_v2");
    float *hostC = malloc(4 * (size_t)D * D);   // read-back forces completion on a shim that does not block
    if (!init) { printf("libocuda missing\n"); return 1; }
    init(0);

    struct { const char *name, *entry; int tile, blk; } K[2] = {
        { "oc_gemm_wide (64x64 tile, 8x8 acc)", "oc_gemm_wide", 64, 8 },
        { "oc_gemm_v2   (32x32 tile, 4x4 acc)", "oc_gemm_v2",   32, 8 },
    };
    float *A = malloc(4 * (size_t)D * D), *B = malloc(4 * (size_t)D * D);
    for (long i = 0; i < (long)D * D; i++) { A[i] = (float)(i % 7) * 0.125f; B[i] = (float)(i % 5) * 0.25f; }
    unsigned long long dA, dB, dC;
    alloc(&dA, 4 * (size_t)D * D); alloc(&dB, 4 * (size_t)D * D); alloc(&dC, 4 * (size_t)D * D);
    h2d(dA, A, 4 * (size_t)D * D); h2d(dB, B, 4 * (size_t)D * D);
    int m = D, n = D, k = D, lda = D, ldb = D, ldc = D; float alpha = 1.f, beta = 0.f;
    void *args[] = { &dA, &dB, &dC, &m, &n, &k, &lda, &ldb, &ldc, (void *)&alpha, (void *)&beta };

    for (int i = 0; i < 2; i++) {
        FILE *f = fopen(i ? "/tmp/oc-blas-build/gemm_v2.ptx" : "/tmp/wide.ptx", "rb");
        if (!f) { printf("%s: no ptx\n", K[i].name); continue; }
        fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
        char *ptx = malloc((size_t)sz + 1);
        if (fread(ptx, 1, (size_t)sz, f) != (size_t)sz) return 1;
        ptx[sz] = 0; fclose(f);
        void *mod = NULL, *fn = NULL;
        if (mload(&mod, ptx) != 0) { printf("%s: module load failed\n", K[i].name); continue; }
        if (mfn(&fn, mod, K[i].entry) != 0) { printf("%s: entry missing\n", K[i].name); continue; }
        unsigned gx = (unsigned)(n / K[i].tile), gy = (unsigned)(m / K[i].tile);
        if (launch(fn, gx, gy, 1, (unsigned)K[i].blk, (unsigned)K[i].blk, 1, 0, NULL, args, NULL) != 0) {
            printf("%s: launch failed\n", K[i].name); continue;
        }
        // Batch timing: N launches, then ONE read-back, divide by N.
        //
        // Per-iteration timing was tried first and produced 0.001 ms (1 970 000 GFLOP/s): this
        // shim's narrow copies return before the kernel retires, so only a copy issued after the
        // whole batch is guaranteed to wait for all of it.
        if (sync) sync();
        double t0 = now();
        for (int it = 0; it < ITERS; it++)
            launch(fn, gx, gy, 1, (unsigned)K[i].blk, (unsigned)K[i].blk, 1, 0, NULL, args, NULL);
        d2h(hostC, dC, 4 * (size_t)D * D);
        double best = (now() - t0) / ITERS;
        double gf = 2.0 * (double)D * D * D / best / 1e9;
        printf("%-38s %dx%d grid %ux%u  best %.3f ms  %8.1f GFLOP/s\n",
               K[i].name, D, D, gx, gy, best * 1e3, gf);
    }
    return 0;
}
