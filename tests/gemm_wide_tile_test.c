// oc_gemm_wide TILE DUMP test (spec/oc-0022 section 8, step 1).
//
// The wide kernel reported 16324 of 16384 wrong. This harness localises WHERE: it runs a generator
// variant that dumps the shared tiles into C instead of the product, and compares them cell-by-cell
// against the CPU. That turns "the kernel is wrong" into "the fill is wrong", which is a different and
// much smaller problem.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <dlfcn.h>

int main(int argc, char **argv) {
    const char *ptxfile = argc > 1 ? argv[1] : "/tmp/wide_dump.ptx";
    const int M = 64, N = 64, K = 32;      // one tile
    const int AS_FLOATS = 32 * 65;         // KL * PAD_A
    const int BS_FLOATS = 64 * 33;         // T  * PAD_B
    void *h = dlopen("/tmp/ocuda/libocuda.so", RTLD_NOW);
    if (!h) { printf("dlopen: %s\n", dlerror()); return 1; }
    int (*init)(unsigned) = dlsym(h, "cuInit");
    int (*alloc)(unsigned long long *, size_t) = dlsym(h, "cuMemAlloc_v2");
    int (*h2d)(unsigned long long, const void *, size_t) = dlsym(h, "cuMemcpyHtoD_v2");
    int (*d2h)(void *, unsigned long long, size_t) = dlsym(h, "cuMemcpyDtoH_v2");
    int (*mload)(void **, const void *) = dlsym(h, "cuModuleLoadData");
    int (*mfn)(void **, void *, const char *) = dlsym(h, "cuModuleGetFunction");
    int (*launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                  void *, void **, void **) = dlsym(h, "cuLaunchKernel");
    init(0);

    FILE *f = fopen(ptxfile, "rb");
    if (!f) { printf("cannot open %s\n", ptxfile); return 1; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *ptx = (char *)malloc((size_t)n + 1);
    if (fread(ptx, 1, (size_t)n, f) != (size_t)n) return 1;
    ptx[n] = 0; fclose(f);

    float *A = malloc(4 * M * K), *B = malloc(4 * K * N);
    float *ref = calloc(AS_FLOATS + BS_FLOATS, 4), *got = malloc(4 * (AS_FLOATS + BS_FLOATS));
    for (int c = 0; c < K; c++) for (int r = 0; r < M; r++) A[r + c * M] = (float)((r * 3 + c * 7) % 13) * 0.25f;
    for (int c = 0; c < N; c++) for (int r = 0; r < K; r++) B[r + c * K] = (float)((r * 5 + c * 2) % 9) * 0.5f;
    for (int k = 0; k < K; k++) for (int r = 0; r < M; r++) ref[k * 65 + r] = A[k * M + r];
    for (int c = 0; c < N; c++) for (int k = 0; k < K; k++) ref[AS_FLOATS + c * 33 + k] = B[c * K + k];   /* (k, col) is at col*ldb + k */

    unsigned long long dA, dB, dC;
    alloc(&dA, 4 * M * K); alloc(&dB, 4 * K * N); alloc(&dC, 4 * (AS_FLOATS + BS_FLOATS));
    h2d(dA, A, 4 * M * K); h2d(dB, B, 4 * K * N);
    void *mod = NULL, *fn = NULL;
    if (mload(&mod, ptx) != 0) { printf("module load failed\n"); return 1; }
    if (mfn(&fn, mod, "oc_gemm_wide") != 0) { printf("entry missing\n"); return 1; }
    int mi = M, ni = N, ki = K, lda = M, ldb = K, ldc = M; float alpha = 1.f, beta = 0.f;
    void *args[] = { &dA, &dB, &dC, &mi, &ni, &ki, &lda, &ldb, &ldc, (void *)&alpha, (void *)&beta };
    int rc = launch(fn, 1, 1, 1, 8, 8, 1, 0, NULL, args, NULL);
    d2h(got, dC, 4 * (AS_FLOATS + BS_FLOATS));

    int wrongA = 0, wrongB = 0; float wA = 0, wB = 0;
    for (int k = 0; k < K; k++) for (int r = 0; r < M; r++) {
        float e = fabsf(got[k * 65 + r] - ref[k * 65 + r]); if (e > wA) wA = e; if (e > 1e-6f) wrongA++;
    }
    for (int c = 0; c < N; c++) for (int k = 0; k < K; k++) {
        float e = fabsf(got[AS_FLOATS + c * 33 + k] - ref[AS_FLOATS + c * 33 + k]);
        if (e > wB) wB = e; if (e > 1e-6f) wrongB++;
    }
    if (getenv("OC_DUMP_BIN")) {
        FILE *g1 = fopen("/tmp/got.bin", "wb");
        fwrite(got, 4, (size_t)(AS_FLOATS + BS_FLOATS), g1);
        fclose(g1);
        FILE *g2 = fopen("/tmp/ref.bin", "wb");
        fwrite(ref, 4, (size_t)(AS_FLOATS + BS_FLOATS), g2);
        fclose(g2);
    }
    printf("launch rc=%d\n", rc);
    printf("As fill: %d of %d wrong, worst %.4e\n", wrongA, K * M, wA);
    printf("Bs fill: %d of %d wrong, worst %.4e\n", wrongB, N * K, wB);
    printf("%s\n", (wrongA || wrongB) ? "FILL STAGE IS WRONG" : "fills are correct - look at accumulate/store");
    return (wrongA || wrongB) ? 1 : 0;
}
