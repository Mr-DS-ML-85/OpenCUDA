// oc_gemm_wide, the 64x64 / 8x8-accumulator kernel, checked against a CPU reference.
// The tile-level harness (gemm_wide_tile.sh) already proves the fills; this proves the product.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <dlfcn.h>

int main(int argc, char **argv) {
    const char *ptxfile = argc > 1 ? argv[1] : "/tmp/wide.ptx";
    const char *entry = argc > 5 ? argv[5] : "oc_gemm_wide";
    // tile rows x cols, so a 128x64 kernel can be checked with the same harness
    int tileR = 64, tileC = 64;
    if (argc > 6) sscanf(argv[6], "%dx%d", &tileR, &tileC);
    // Size overridable, because "is the body right?" and "is the k-loop right?" are different
    // questions: K=32 exercises exactly one k-block.
    int M = argc > 2 ? atoi(argv[2]) : 128;
    int N = argc > 3 ? atoi(argv[3]) : M;
    int K = argc > 4 ? atoi(argv[4]) : M;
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
    char *ptx = malloc((size_t)n + 1);
    if (fread(ptx, 1, (size_t)n, f) != (size_t)n) return 1;
    ptx[n] = 0; fclose(f);

    float *A = malloc(4 * M * K), *B = malloc(4 * K * N), *C = malloc(4 * M * N), *ref = malloc(4 * M * N);
    for (int c = 0; c < K; c++) for (int r = 0; r < M; r++) A[r + c * M] = (float)((r * 7 + c * 3) % 11) * 0.25f;
    for (int c = 0; c < N; c++) for (int r = 0; r < K; r++) B[r + c * K] = (float)((r * 5 + c * 2) % 9) * 0.5f;
    for (int c = 0; c < N; c++) for (int r = 0; r < M; r++) {
        float acc = 0;
        for (int t = 0; t < K; t++) acc += A[r + t * M] * B[t + c * K];
        ref[r + c * M] = acc;
    }
    memset(C, 0, 4 * M * N);
    unsigned long long dA, dB, dC;
    alloc(&dA, 4 * M * K); alloc(&dB, 4 * K * N); alloc(&dC, 4 * M * N);
    h2d(dA, A, 4 * M * K); h2d(dB, B, 4 * K * N);
    void *mod = NULL, *fn = NULL;
    if (mload(&mod, ptx) != 0) { printf("module load failed\n"); return 1; }
    if (mfn(&fn, mod, entry) != 0) { printf("entry missing\n"); return 1; }
    int mi = M, ni = N, ki = K, lda = M, ldb = K, ldc = M; float alpha = 1.f, beta = 0.f;
    void *args[] = { &dA, &dB, &dC, &mi, &ni, &ki, &lda, &ldb, &ldc, (void *)&alpha, (void *)&beta };
    // 64x64 tile, 8x8 threads.
    // CEILING, not truncation: 100/64 is 1, which would silently never launch the second tile and
    // made a correct edge kernel look 3504-of-7600 wrong.
    const unsigned bx = (unsigned)((N + tileC - 1) / tileC), by = (unsigned)((M + tileR - 1) / tileR);
    int rc = launch(fn, bx, by, 1, 8, (unsigned)(tileR / 8), 1, 0, NULL, args, NULL);
    d2h(C, dC, 4 * M * N);
    int wrong = 0; float worst = 0;
    for (int i = 0; i < M * N; i++) {
        float e = fabsf(C[i] - ref[i]);
        if (e > worst) worst = e;
        if (e > 1e-3f) wrong++;
    }
    if (getenv("OC_SHOW")) {
        printf("C[0]=%.4f  partial sums of A[0][t]*B[t][0]:\n", C[0]);
        for (int up = 32; up <= K; up += 32) {
            double acc = 0;
            for (int t = 0; t < up; t++) acc += A[0 + t * M] * B[t + 0 * K];
            printf("   first %3d k: %.4f\n", up, acc);
        }
    }
    if (getenv("OC_SHOW")) {
        int shown = 0;
        for (int c = 0; c < N && shown < 8; c++)
            for (int r = 0; r < M && shown < 8; r++) {
                int i = r + c * M;
                if (fabsf(C[i] - ref[i]) > 1e-3f) {
                    printf("   wrong row=%d col=%d got %.4f exp %.4f\n", r, c, C[i], ref[i]);
                    shown++;
                }
            }
        printf("   wrong by region: rows<64&cols<64 %d, cols>=64 %d, rows>=64 %d\n",
               (0), (0), (0));
    }
    printf("%s %dx%dx%d (64x64 tile) rc=%d  %d of %d wrong, worst %.4e\n", entry, M, N, K, rc, wrong, M * N, worst);
    printf("%s\n", wrong == 0 ? "PASS" : "FAIL");
    return wrong == 0 ? 0 : 1;
}
