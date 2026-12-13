// GPU test for tests/cu_ops.cu, compiled by our ocgen.
// usage: cu_ops_test <cu_ops.ptx>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "ocrt.h"

int main(int argc, char **argv) {
    if (argc < 2) { printf("usage: %s <ptx>\n", argv[0]); return 2; }
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) { printf("open %s failed\n", argv[1]); return 1; }
    fseek(fp, 0, SEEK_END);
    long len = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    char *ptx = malloc(len + 1);
    if (fread(ptx, 1, len, fp) != (size_t)len) { printf("read failed\n"); return 1; }
    ptx[len] = 0;
    fclose(fp);

    const int N = 1000, REPS = 3, STRIDE = 3;
    float *A = malloc(N * 4), *B = malloc(N * 4), *C = malloc((size_t)N * STRIDE * 4);
    for (int i = 0; i < N; i++) {
        A[i] = (float)((i % 13) - 6) * 0.5f;
        B[i] = (float)((i % 7) - 3) * 0.25f;
    }
    for (int i = 0; i < N * STRIDE; i++) C[i] = -999.f;

    oc_init(); oc_devptr da, db, dc;
    oc_alloc(&da, N * 4); oc_alloc(&db, N * 4); oc_alloc(&dc, (size_t)N * STRIDE * 4);
    oc_h2d(da, A, N * 4); oc_h2d(db, B, N * 4);
    oc_h2d(dc, C, (size_t)N * STRIDE * 4);

    oc_module *m = oc_module_load(ptx, len);
    if (!m) { printf("load: %s\n", oc_last_error()); return 1; }
    void *f = oc_module_fn(m, "cuops");
    if (!f) { printf("fn: %s\n", oc_last_error()); return 1; }

    int n = N, reps = REPS, stride = STRIDE;
    void *args[6] = {&da, &db, &dc, &n, &reps, &stride};
    int rc = oc_run(f, (N + 63) / 64, 64, 0, args);
    if (rc) { printf("launch: %s\n", oc_last_error()); return 1; }
    oc_d2h(C, dc, (size_t)N * STRIDE * 4);

    int wrong = 0;
    for (int i = 0; i < N; i++) {
        float want = A[i] * B[i] - A[i] + (float)(REPS + 1) * B[i];
        if (fabsf(C[i * STRIDE] - want) > 1e-4f) {
            if (wrong < 5) printf("  i=%d got %.4f want %.4f\n", i, C[i * STRIDE], want);
            wrong++;
        }
    }
    for (int i = 0; i < N; i++)
        for (int s = 1; s < STRIDE; s++)
            if (C[i * STRIDE + s] != -999.f) wrong++;   // strided index must not touch neighbours
    printf("cuops (f32 sub, int mul, while <=): rc=%d  %d wrong of %d\n", rc, wrong, N);
    printf(wrong ? "FAIL\n" : "PASS\n");
    return wrong ? 1 : 0;
}
