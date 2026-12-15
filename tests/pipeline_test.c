// THE WHOLE CHAIN, END TO END, WITH NO NVIDIA COMPILER ANYWHERE:
//
//   CUDA C  ->  our nvrtc (libonvrtc)  ->  PTX  ->  our runtime (ocrt)  ->  module load
//           ->  launch  ->  result read back  ->  verified against a CPU reference
//
// The only vendor component in the loop is the kernel driver that actually executes the PTX. That is
// the honest boundary and the test prints which backend it used, so a green result cannot be mistaken
// for a vendor-free one when it is not.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <dlfcn.h>
#include "ocabi.h"
#include "ocrt.h"
extern const char *ocBackendName(void);   /* provided by open-furylibcuda */

typedef int nvrtcResult;
typedef void *nvrtcProgram;
typedef nvrtcResult (*fn_create)(nvrtcProgram *, const char *, const char *, int, const char *const *, const char *const *);
typedef nvrtcResult (*fn_compile)(nvrtcProgram, int, const char *const *);
typedef nvrtcResult (*fn_size)(nvrtcProgram, size_t *);
typedef nvrtcResult (*fn_get)(nvrtcProgram, char *);
typedef nvrtcResult (*fn_destroy)(nvrtcProgram *);

static int fails = 0;
static void ck(const char *w, int cond) { if (!cond) { printf("  FAIL %s\n", w); fails++; } else printf("  ok   %s\n", w); }

static const char *SRC =
    "__global__ void addk(float *a, float *b, float *c) {\n"
    "  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
    "  c[i] = a[i] + b[i];\n"
    "}\n";

int main(void) {
    const int N = 256;
    printf("[1/5] compile CUDA C with our own nvrtc\n");
    void *h = dlopen("libonvrtc.so", RTLD_NOW);
    if (!h) { printf("  FAIL dlopen libonvrtc\n"); return 1; }
    fn_create create = dlsym(h, "nvrtcCreateProgram");
    fn_compile compile = dlsym(h, "nvrtcCompileProgram");
    fn_size ptxsize = dlsym(h, "nvrtcGetPTXSize");
    fn_get ptxget = dlsym(h, "nvrtcGetPTX");
    fn_destroy destroy = dlsym(h, "nvrtcDestroyProgram");
    if (!create || !compile || !ptxsize || !ptxget || !destroy) { printf("  FAIL symbols\n"); return 1; }

    nvrtcProgram p = NULL;
    ck("create", create(&p, SRC, "addk.cu", 0, NULL, NULL) == 0);
    ck("compile", compile(p, 0, NULL) == 0);
    size_t n = 0;
    ck("ptx size", ptxsize(p, &n) == 0 && n > 64);
    char *ptx = (char *)malloc(n);
    ck("ptx fetch", ptxget(p, ptx) == 0);
    printf("      PTX %zu bytes\n", n);
    destroy(&p);

    printf("[2/5] initialise our runtime + allocate\n");
    if (oc_init() != 0) { printf("  FAIL oc_init: %s\n", oc_last_error()); return 1; }
    printf("      backend: %s\n", ocBackendName());

    float *A = (float *)malloc(sizeof(float) * N);
    float *B = (float *)malloc(sizeof(float) * N);
    float *C = (float *)malloc(sizeof(float) * N);
    float *ref = (float *)malloc(sizeof(float) * N);
    for (int i = 0; i < N; i++) { A[i] = (float)(i % 17) * 0.5f; B[i] = (float)(i % 7) * 1.25f; C[i] = -1.0f; }
    for (int i = 0; i < N; i++) ref[i] = A[i] + B[i];

    oc_devptr dA, dB, dC;
    ck("alloc A", oc_alloc(&dA, sizeof(float) * N) == 0);
    ck("alloc B", oc_alloc(&dB, sizeof(float) * N) == 0);
    ck("alloc C", oc_alloc(&dC, sizeof(float) * N) == 0);
    ck("h2d A", oc_h2d(dA, A, sizeof(float) * N) == 0);
    ck("h2d B", oc_h2d(dB, B, sizeof(float) * N) == 0);

    printf("[3/5] load the PTX we generated\n");
    oc_module *m = oc_module_load(ptx, n - 1);
    ck("module load", m != NULL);
    if (!m) { printf("  error: %s\n", oc_last_error()); return 1; }
    void *fn = oc_module_fn(m, "addk");
    ck("get function addk", fn != NULL);

    printf("[4/5] launch\n");
    void *args[] = { &dA, &dB, &dC };
    int rc = oc_run(fn, N / 64, 64, 0, args);
    ck("launch", rc == 0);
    if (rc) printf("  error: %s\n", oc_last_error());

    printf("[5/5] read back and verify\n");
    ck("d2h C", oc_d2h(C, dC, sizeof(float) * N) == 0);
    float worst = 0;
    int wrong = 0;
    for (int i = 0; i < N; i++) {
        float e = fabsf(C[i] - ref[i]);
        if (e > worst) worst = e;
        if (e > 1e-5f) wrong++;
    }
    printf("      %d of %d wrong, worst error %.3e\n", wrong, N, worst);
    ck("result matches the CPU reference", wrong == 0);

    free(ptx); free(A); free(B); free(C); free(ref);
    printf("\n%s (%d failures)\n", fails ? "FAILED" : "PASS", fails);
    return fails ? 1 : 0;
}
