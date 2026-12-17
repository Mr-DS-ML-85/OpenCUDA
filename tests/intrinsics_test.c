// B1 gate, second half: the intrinsics this subset accepts must RUN and MATCH a CPU reference.
//
// Compiling them was never the claim. `__dp4a`, `__shfl_down_sync` and `__syncthreads()` each get a kernel, a launch
// on real hardware, and a comparison against a reference computed on the CPU - so a lowering that compiles but
// computes something else fails here.
//
// The barrier kernel proves only that a barrier in the middle does not change the arithmetic; the card here exposes
// no way to observe the synchronisation itself from outside, and that limit is printed rather than implied.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <dlfcn.h>
#include <stdint.h>
#include "ocabi.h"
#include "ocrt.h"
extern const char *ocBackendName(void);

typedef int nvrtcResult;
typedef void *nvrtcProgram;
static nvrtcResult (*create_)(nvrtcProgram *, const char *, const char *, int, const char *const *, const char *const *);
static nvrtcResult (*compile_)(nvrtcProgram, int, const char *const *);
static nvrtcResult (*ptxsize_)(nvrtcProgram, size_t *);
static nvrtcResult (*ptxget_)(nvrtcProgram, char *);
static nvrtcResult (*logsize_)(nvrtcProgram, size_t *);
static nvrtcResult (*logget_)(nvrtcProgram, char *);
static nvrtcResult (*destroy_)(nvrtcProgram *);

static int fails = 0;
static void ck(const char *w, int cond) { if (!cond) { printf("  FAIL %s\n", w); fails++; } else printf("  ok   %s\n", w); }

/* compile -> PTX (heap), returns 0 on success */
static int to_ptx(const char *src, char **ptx, size_t *len) {
    nvrtcProgram p = NULL;
    if (create_(&p, src, "k.cu", 0, NULL, NULL) || !p) return 1;
    int rc = compile_(p, 0, NULL);
    size_t sz = 0;
    if (rc != 0) {
        size_t lz = 0;
        if (logsize_(p, &lz) == 0 && lz) {
            char *l = calloc(1, lz + 1);
            logget_(p, l);
            printf("      compile log: %s\n", l);
            free(l);
        }
        destroy_(&p);
        return 2;
    }
    if (ptxsize_(p, &sz) != 0 || sz == 0) { destroy_(&p); return 3; }
    *ptx = malloc(sz + 1);
    if (ptxget_(p, *ptx) != 0) { destroy_(&p); return 4; }
    *len = sz - 1;                    /* the measured vendor adds 1 for the NUL */
    destroy_(&p);
    return 0;
}

static int launch(const char *src, const char *entry, void **args, unsigned grid, unsigned block) {
    char *ptx = NULL; size_t n = 0;
    if (to_ptx(src, &ptx, &n)) { printf("  FAIL compile %s\n", entry); return 1; }
    oc_module *m = oc_module_load(ptx, n);
    if (!m) { printf("  FAIL module load %s: %s\n", entry, oc_last_error()); free(ptx); return 1; }
    void *fn = oc_module_fn(m, entry);
    if (!fn) { printf("  FAIL function %s\n", entry); return 1; }
    int rc = oc_run(fn, grid, block, 0, args);
    if (rc) printf("  FAIL launch %s: %s\n", entry, oc_last_error());
    if (oc_sync()) { printf("  FAIL sync %s: %s\n", entry, oc_last_error()); rc = 1; }
    free(ptx);
    return rc;
}

int main(void) {
    void *h = dlopen("libonvrtc.so", RTLD_NOW);
    if (!h) { printf("dlopen failed: %s\n", dlerror()); return 3; }
    create_ = dlsym(h, "nvrtcCreateProgram");   compile_ = dlsym(h, "nvrtcCompileProgram");
    ptxsize_ = dlsym(h, "nvrtcGetPTXSize");     ptxget_ = dlsym(h, "nvrtcGetPTX");
    logsize_ = dlsym(h, "nvrtcGetProgramLogSize"); logget_ = dlsym(h, "nvrtcGetProgramLog");
    destroy_ = dlsym(h, "nvrtcDestroyProgram");
    if (!create_ || !compile_ || !ptxsize_ || !ptxget_ || !logsize_ || !logget_ || !destroy_) {
        printf("libonvrtc is missing an entry point\n"); return 3;
    }
    if (oc_init() != 0) { printf("oc_init: %s\n", oc_last_error()); return 3; }
    printf("  backend: %s\n", ocBackendName());

    const int N = 256;

    /* ---------------- __dp4a: c[i] = dp4a(a[i], b[i], c[i]) ---------------- */
    printf("  __dp4a\n");
    {
        const char *src =
            "__global__ void d4(int *a, int *b, int *c) {\n"
            "  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
            "  c[i] = __dp4a(a[i], b[i], c[i]);\n"
            "}\n";
        int *A = malloc(N * sizeof(int)), *B = malloc(N * sizeof(int)), *C = malloc(N * sizeof(int));
        int *ref = malloc(N * sizeof(int));
        for (int i = 0; i < N; i++) {
            /* bytes chosen to stay positive so the unsigned dp4a and the reference cannot disagree on sign */
            A[i] = 0x01020304 ^ (i & 0x0f0f0f0f);
            B[i] = 0x05060708 & 0x0f0f0f0f;
            C[i] = i;
            int acc = C[i];
            for (int k = 0; k < 4; k++) {
                unsigned ab = ((unsigned)A[i] >> (8 * k)) & 0xff, bb = ((unsigned)B[i] >> (8 * k)) & 0xff;
                acc += (int)(ab * bb);
            }
            ref[i] = acc;
        }
        oc_devptr dA, dB, dC;
        int ok = oc_alloc(&dA, N * 4) == 0 && oc_alloc(&dB, N * 4) == 0 && oc_alloc(&dC, N * 4) == 0
              && oc_h2d(dA, A, N * 4) == 0 && oc_h2d(dB, B, N * 4) == 0 && oc_h2d(dC, C, N * 4) == 0;
        ck("dp4a buffers", ok);
        void *args[] = { &dA, &dB, &dC };
        if (launch(src, "d4", args, N / 64, 64) == 0) {
            ck("dp4a d2h", oc_d2h(C, dC, N * 4) == 0);
            int wrong = 0;
            for (int i = 0; i < N; i++) if (C[i] != ref[i]) wrong++;
            printf("      %d of %d wrong\n", wrong, N);
            ck("dp4a matches the CPU reference exactly", wrong == 0);
        } else fails++;
        free(A); free(B); free(C); free(ref);
    }

    /* ---------------- __shfl_down_sync: warp lane i reads lane i+16 ---------------- */
    printf("  __shfl_down_sync\n");
    {
        const char *src =
            "__global__ void sh(int *a) {\n"
            "  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
            "  int v = a[i];\n"
            "  int s = __shfl_down_sync(4294967295u, v, 16);\n"
            "  a[i] = s;\n"
            "}\n";
        int *A = malloc(N * sizeof(int)), *ref = malloc(N * sizeof(int));
        for (int i = 0; i < N; i++) A[i] = 1000 + i;
        for (int i = 0; i < N; i++) {
            int lane = i % 32, warpbase = i - lane;
            ref[i] = (lane + 16 <= 31) ? A[warpbase + lane + 16] : A[i];
        }
        oc_devptr dA;
        ck("shfl buffer", oc_alloc(&dA, N * 4) == 0 && oc_h2d(dA, A, N * 4) == 0);
        void *args[] = { &dA };
        if (launch(src, "sh", args, N / 64, 64) == 0) {
            ck("shfl d2h", oc_d2h(A, dA, N * 4) == 0);
            int wrong = 0;
            for (int i = 0; i < N; i++) if (A[i] != ref[i]) wrong++;
            printf("      %d of %d wrong\n", wrong, N);
            ck("shfl_down matches the CPU reference exactly", wrong == 0);
        } else fails++;
        free(A); free(ref);
    }

    /* ---------------- __syncthreads(): arithmetic unchanged across the barrier ---------------- */
    printf("  __syncthreads\n");
    {
        const char *src =
            "__global__ void bar(float *a) {\n"
            "  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
            "  a[i] = a[i] + 1.0f;\n"
            "  __syncthreads();\n"
            "  a[i] = a[i] * 2.0f;\n"
            "}\n";
        float *A = malloc(N * sizeof(float)), *ref = malloc(N * sizeof(float));
        for (int i = 0; i < N; i++) { A[i] = (float)(i % 13); ref[i] = (A[i] + 1.0f) * 2.0f; }
        oc_devptr dA;
        ck("barrier buffer", oc_alloc(&dA, N * 4) == 0 && oc_h2d(dA, A, N * 4) == 0);
        void *args[] = { &dA };
        if (launch(src, "bar", args, N / 64, 64) == 0) {
            ck("barrier d2h", oc_d2h(A, dA, N * 4) == 0);
            int wrong = 0;
            for (int i = 0; i < N; i++) if (fabsf(A[i] - ref[i]) > 1e-6f) wrong++;
            printf("      %d of %d wrong\n", wrong, N);
            ck("barrier kernel matches the CPU reference exactly", wrong == 0);
        } else fails++;
        printf("      limit: this proves a barrier mid-kernel does not change the arithmetic; it cannot observe the\n"
               "             synchronisation itself, because nothing here reads a cross-thread ordering\n");
        free(A); free(ref);
    }

    /* ---------------- __shared__: float and int shared arrays ---------------- */
    printf("  __shared__ float\n");
    {
        const char *src =
            "__global__ void shr(float *a) {\n"
            "  __shared__ float s[256];\n"
            "  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
            "  s[i] = a[i] * 2.0f;\n"
            "  __syncthreads();\n"
            "  a[i] = s[i] + 1.0f;\n"
            "}\n";
        float *A = malloc(N * sizeof(float)), *ref = malloc(N * sizeof(float));
        for (int i = 0; i < N; i++) { A[i] = (float)(i % 29) * 0.5f; ref[i] = A[i] * 2.0f + 1.0f; }
        oc_devptr dA;
        ck("shared float buffer", oc_alloc(&dA, N * 4) == 0 && oc_h2d(dA, A, N * 4) == 0);
        void *args[] = { &dA };
        if (launch(src, "shr", args, N / 64, 64) == 0) {
            ck("shared float d2h", oc_d2h(A, dA, N * 4) == 0);
            int wrong = 0;
            for (int i = 0; i < N; i++) if (fabsf(A[i] - ref[i]) > 1e-6f) wrong++;
            printf("      %d of %d wrong\n", wrong, N);
            ck("__shared__ float round-trips through the shared window", wrong == 0);
        } else fails++;
        free(A); free(ref);
    }

    printf("  __shared__ int\n");
    {
        const char *src =
            "__global__ void shi(int *n) {\n"
            "  __shared__ int t[256];\n"
            "  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
            "  t[i] = n[i] + 3;\n"
            "  __syncthreads();\n"
            "  n[i] = t[i] * 2;\n"
            "}\n";
        int *A = malloc(N * sizeof(int)), *ref = malloc(N * sizeof(int));
        for (int i = 0; i < N; i++) { A[i] = i; ref[i] = (A[i] + 3) * 2; }
        oc_devptr dA;
        ck("shared int buffer", oc_alloc(&dA, N * 4) == 0 && oc_h2d(dA, A, N * 4) == 0);
        void *args[] = { &dA };
        if (launch(src, "shi", args, N / 64, 64) == 0) {
            ck("shared int d2h", oc_d2h(A, dA, N * 4) == 0);
            int wrong = 0;
            for (int i = 0; i < N; i++) if (A[i] != ref[i]) wrong++;
            printf("      %d of %d wrong\n", wrong, N);
            ck("__shared__ int round-trips (needed the new ld.shared.u32/st.shared.u32)", wrong == 0);
        } else fails++;
        free(A); free(ref);
    }

    /* ---------------- float4: 128-bit copy, 16-byte stride ---------------- */
    printf("  float4\n");
    {
        const char *src =
            "__global__ void v4c(float4 *a, float4 *c) {\n"
            "  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
            "  float4 v = a[i];\n"
            "  c[i] = v;\n"
            "}\n";
        const int NV = 64;                      /* 64 float4 = 256 floats */
        float *A = malloc(NV * 4 * sizeof(float)), *C = malloc(NV * 4 * sizeof(float)),
              *ref = malloc(NV * 4 * sizeof(float));
        for (int i = 0; i < NV * 4; i++) { A[i] = (float)i * 0.25f; C[i] = -7.0f; ref[i] = A[i]; }
        oc_devptr dA, dC;
        ck("float4 buffers", oc_alloc(&dA, NV * 16) == 0 && oc_alloc(&dC, NV * 16) == 0
                             && oc_h2d(dA, A, NV * 16) == 0 && oc_h2d(dC, C, NV * 16) == 0);
        void *args[] = { &dA, &dC };
        if (launch(src, "v4c", args, NV / 64, 64) == 0) {
            ck("float4 d2h", oc_d2h(C, dC, NV * 16) == 0);
            int wrong = 0;
            for (int i = 0; i < NV * 4; i++) if (C[i] != ref[i]) wrong++;
            printf("      %d of %d wrong\n", wrong, NV * 4);
            ck("float4 copy is exact (a 4-byte stride would read overlapping quarters)", wrong == 0);
        } else fails++;
        free(A); free(C); free(ref);
    }

    /* ---------------- atomicAdd: a race that must not lose updates ---------------- */
    printf("  atomicAdd\n");
    {
        const char *src =
            "__global__ void cnt(int *n) {\n"
            "  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
            "  atomicAdd(n, 1);\n"
            "}\n";
        int start = 1000, got = 0;
        oc_devptr dN;
        ck("atomic buffer", oc_alloc(&dN, 4) == 0 && oc_h2d(dN, &start, 4) == 0);
        void *args[] = { &dN };
        if (launch(src, "cnt", args, 4, 64) == 0) {          /* 4 x 64 = 256 increments */
            ck("atomic d2h", oc_d2h(&got, dN, 4) == 0);
            printf("      counter %d, expected %d\n", got, start + 256);
            ck("atomicAdd lost no update across 256 threads", got == start + 256);
        } else fails++;
        printf("      limit: this proves the instruction and its atomicity against contended increments;\n"
               "             it does not measure throughput under contention\n");
    }

    /* ---------------- template kernel: the float instantiation must run ---------------- */
    printf("  template <typename T>\n");
    {
        const char *src =
            "template <typename T>\n"
            "__global__ void tk(T *a) {\n"
            "  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
            "  a[i] = a[i] * 2.0f;\n"
            "}\n";
        float *A = malloc(N * sizeof(float)), *ref = malloc(N * sizeof(float));
        for (int i = 0; i < N; i++) { A[i] = (float)(i % 11) * 0.5f; ref[i] = A[i] * 2.0f; }
        oc_devptr dA;
        ck("template buffer", oc_alloc(&dA, N * 4) == 0 && oc_h2d(dA, A, N * 4) == 0);
        void *args[] = { &dA };
        if (launch(src, "tk", args, N / 64, 64) == 0) {
            ck("template d2h", oc_d2h(A, dA, N * 4) == 0);
            int wrong = 0;
            for (int i = 0; i < N; i++) if (fabsf(A[i] - ref[i]) > 1e-6f) wrong++;
            printf("      %d of %d wrong\n", wrong, N);
            ck("a templated kernel runs as its float instantiation", wrong == 0);
        } else fails++;
        printf("      limit: T is substituted as float; another instantiation needs -DT=..., not a second template\n");
        free(A); free(ref);
    }

    /* ---------------- division and modulo: float and integer, signed values included ---------------- */
    printf("  / and %\n");
    {
        const char *sf =
            "__global__ void fd(float *a, float *c) {\n"
            "  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
            "  c[i] = a[i] / 3.0f;\n"
            "}\n";
        const char *sm =
            "__global__ void fm(float *a, float *c) {\n"
            "  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
            "  c[i] = a[i] % 3.0f;\n"
            "}\n";
        const char *si =
            "__global__ void idiv(int *n) {\n"
            "  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
            "  n[i] = n[i] / 7;\n"
            "}\n";
        const char *sr =
            "__global__ void imod(int *n) {\n"
            "  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
            "  n[i] = n[i] % 7;\n"
            "}\n";
        float *A = malloc(N * sizeof(float)), *C = malloc(N * sizeof(float)), *ref = malloc(N * sizeof(float));
        int *I = malloc(N * sizeof(int)), *Iref = malloc(N * sizeof(int));
        for (int i = 0; i < N; i++) {
            A[i] = ((float)(i % 41) - 20.0f) * 1.5f;      /* negatives included: fmod's sign follows the dividend */
            I[i] = 1000 + i * 37;
            Iref[i] = I[i] % 7;
        }
        int *I0 = malloc(N * sizeof(int));
        memcpy(I0, I, N * sizeof(int));
        oc_devptr dA, dC, dI;
        ck("arith buffers", oc_alloc(&dA, N * 4) == 0 && oc_alloc(&dC, N * 4) == 0 && oc_alloc(&dI, N * 4) == 0
                            && oc_h2d(dA, A, N * 4) == 0 && oc_h2d(dI, I, N * 4) == 0);
        void *a1[] = { &dA, &dC };
        if (launch(sf, "fd", a1, N / 64, 64) == 0) {
            oc_d2h(C, dC, N * 4);
            int wrong = 0;
            for (int i = 0; i < N; i++) { ref[i] = A[i] / 3.0f; if (fabsf(C[i] - ref[i]) > 1e-6f) wrong++; }
            printf("      float /: %d of %d wrong\n", wrong, N);
            ck("float division matches the CPU", wrong == 0);
        } else fails++;
        if (launch(sm, "fm", a1, N / 64, 64) == 0) {
            oc_d2h(C, dC, N * 4);
            int wrong = 0;
            for (int i = 0; i < N; i++) { ref[i] = fmodf(A[i], 3.0f); if (fabsf(C[i] - ref[i]) > 1e-6f) wrong++; }
            printf("      float %%: %d of %d wrong (fmod sign follows the dividend)\n", wrong, N);
            ck("float remainder matches fmodf, negatives included", wrong == 0);
        } else fails++;
        void *a2[] = { &dI };
        if (launch(si, "idiv", a2, N / 64, 64) == 0) {
            oc_d2h(I, dI, N * 4);
            int wrong = 0;
            for (int i = 0; i < N; i++) if (I[i] != (1000 + i * 37) / 7) wrong++;
            printf("      int /: %d of %d wrong\n", wrong, N);
            ck("integer division matches the CPU", wrong == 0);
        } else fails++;
        /* Re-upload: `idiv` divided the buffer IN PLACE, so without this the remainder kernel would mod the divided
         * values and the comparison would fail for a reason that has nothing to do with the generated code. The
         * first version of this test did exactly that and reported 220 of 256 wrong. */
        oc_h2d(dI, I0, N * 4);
        if (launch(sr, "imod", a2, N / 64, 64) == 0) {
            oc_d2h(I, dI, N * 4);
            int wrong = 0;
            for (int i = 0; i < N; i++) if (I[i] != Iref[i]) wrong++;
            printf("      int %%: %d of %d wrong\n", wrong, N);
            ck("integer remainder matches the CPU", wrong == 0);
        } else fails++;
        free(A); free(C); free(ref); free(I); free(Iref); free(I0);
    }

    /* ---------------- float4 arithmetic on components ---------------- */
    printf("  float4 arithmetic\n");
    {
        const char *src =
            "__global__ void v4a(float4 *a, float4 *c) {\n"
            "  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
            "  float4 v = a[i];\n"
            "  float4 w;\n"
            "  w.x = v.x * 2.0f;\n"
            "  w.y = v.y + v.z;\n"
            "  w.z = v.w - 1.0f;\n"
            "  w.w = v.x / 4.0f;\n"
            "  c[i] = w;\n"
            "}\n";
        const int NV = 64;
        float *A = malloc(NV * 4 * sizeof(float)), *C = malloc(NV * 4 * sizeof(float)),
              *ref = malloc(NV * 4 * sizeof(float));
        for (int i = 0; i < NV * 4; i++) { A[i] = (float)(i % 23) * 0.5f; C[i] = -9.0f; }
        for (int i = 0; i < NV; i++) {
            ref[i * 4 + 0] = A[i * 4 + 0] * 2.0f;
            ref[i * 4 + 1] = A[i * 4 + 1] + A[i * 4 + 2];
            ref[i * 4 + 2] = A[i * 4 + 3] - 1.0f;
            ref[i * 4 + 3] = A[i * 4 + 0] / 4.0f;
        }
        oc_devptr dA, dC;
        ck("float4 arith buffers", oc_alloc(&dA, NV * 16) == 0 && oc_alloc(&dC, NV * 16) == 0
                                   && oc_h2d(dA, A, NV * 16) == 0 && oc_h2d(dC, C, NV * 16) == 0);
        void *args[] = { &dA, &dC };
        if (launch(src, "v4a", args, NV / 64, 64) == 0) {
            oc_d2h(C, dC, NV * 16);
            int wrong = 0;
            for (int i = 0; i < NV * 4; i++) if (fabsf(C[i] - ref[i]) > 1e-6f) wrong++;
            printf("      %d of %d wrong\n", wrong, NV * 4);
            ck("float4 component arithmetic matches the CPU", wrong == 0);
        } else fails++;
        free(A); free(C); free(ref);
    }

    /* ---------------- the atomic family: max, min, exch, cas, float add ---------------- */
    printf("  atomics: max/min/exch/cas/f32 add\n");
    {
        const char *smax = "__global__ void amax(int *n) {\n  int i = threadIdx.x + blockIdx.x * blockDim.x;\n  atomicMax(n, i);\n}\n";
        const char *smin = "__global__ void amin(int *n) {\n  int i = threadIdx.x + blockIdx.x * blockDim.x;\n  atomicMin(n, i);\n}\n";
        const char *sexc = "__global__ void aexc(int *n) {\n  int i = threadIdx.x + blockIdx.x * blockDim.x;\n  atomicExch(n, i);\n}\n";
        const char *scas = "__global__ void acas(int *n, int *wins) {\n"
                           "  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
                           "  int old = atomicCAS(n, 0, 1);\n"
                           "  if (old == 0) { atomicAdd(wins, 1); }\n}\n";
        const char *sfadd = "__global__ void afadd(float *n) {\n  int i = threadIdx.x + blockIdx.x * blockDim.x;\n  atomicAdd(n, 1.0f);\n}\n";
        oc_devptr dN, dW;
        int v = 0, got = 0, win = 0, winr = 0;
        void *a1[] = { &dN };
        ck("atomic family buffers", oc_alloc(&dN, 4) == 0 && oc_alloc(&dW, 4) == 0);

        v = 0; oc_h2d(dN, &v, 4);
        if (launch(smax, "amax", a1, 4, 64) == 0) {
            oc_d2h(&got, dN, 4);
            printf("      max: %d (expected 255)\n", got);
            ck("atomicMax keeps the largest of 256 racers", got == 255);
        } else fails++;

        v = 100000; oc_h2d(dN, &v, 4);
        if (launch(smin, "amin", a1, 4, 64) == 0) {
            oc_d2h(&got, dN, 4);
            printf("      min: %d (expected 0)\n", got);
            ck("atomicMin keeps the smallest of 256 racers", got == 0);
        } else fails++;

        v = -1; oc_h2d(dN, &v, 4);
        if (launch(sexc, "aexc", a1, 4, 64) == 0) {
            oc_d2h(&got, dN, 4);
            printf("      exch: %d (must be one of 0..255)\n", got);
            ck("atomicExch left exactly one racer's value", got >= 0 && got <= 255);
        } else fails++;

        win = 0; v = 0; oc_h2d(dN, &v, 4); oc_h2d(dW, &win, 4);
        void *a2[] = { &dN, &dW };
        if (launch(scas, "acas", a2, 4, 64) == 0) {
            oc_d2h(&winr, dW, 4);
            printf("      cas: %d winner(s) of 256 (expected 1)\n", winr);
            ck("atomicCAS elected exactly one winner", winr == 1);
        } else fails++;

        float fv = 0.0f, fgot = 0.0f;
        oc_h2d(dN, &fv, 4);
        if (launch(sfadd, "afadd", a1, 4, 64) == 0) {
            oc_d2h(&fgot, dN, 4);
            printf("      f32 add: %.1f (expected 256.0)\n", fgot);
            ck("float atomicAdd sums 256 increments exactly", fabsf(fgot - 256.0f) < 1e-4f);
        } else fails++;
    }

    /* ---------------- isolated builtins: blockIdx.x on its own ---------------- */
    printf("  isolated builtins\n");
    {
        const char *sb = "__global__ void bi(int *n) {\n"
                         "  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
                         "  n[i] = blockIdx.x;\n"
                         "}\n";
        const char *st = "__global__ void ti2(int *n) {\n"
                         "  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
                         "  n[i] = threadIdx.x;\n"
                         "}\n";
        int *A = malloc(N * sizeof(int));
        oc_devptr dA;
        ck("builtin buffer", oc_alloc(&dA, N * 4) == 0);
        void *args[] = { &dA };
        if (launch(sb, "bi", args, 4, 64) == 0) {
            oc_d2h(A, dA, N * 4);
            int wrong = 0;
            for (int i = 0; i < N; i++) if (A[i] != i / 64) wrong++;
            printf("      blockIdx.x: %d of %d wrong\n", wrong, N);
            ck("blockIdx.x alone is the block index, not the composite", wrong == 0);
        } else fails++;
        if (launch(st, "ti2", args, 4, 64) == 0) {
            oc_d2h(A, dA, N * 4);
            int wrong = 0;
            for (int i = 0; i < N; i++) if (A[i] != i % 64) wrong++;
            printf("      threadIdx.x: %d of %d wrong\n", wrong, N);
            ck("threadIdx.x alone is the lane index", wrong == 0);
        } else fails++;
        free(A);
    }

    /* ---------------- language: else, break, continue, do/while, shifts, bitwise, compound, ballot ---------------- */
    printf("  language: else / break / continue / do-while / shifts / bitwise / compound / ballot\n");
    {
        const char *selse = "__global__ void le(int *n) {\n  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
                            "  if (n[i] % 2 == 0) { n[i] = 1; } else { n[i] = 2; }\n}\n";
        const char *sbrk = "__global__ void lb(int *n) {\n  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
                           "  for (int j = 0; j < 8; j++) { if (j > n[i]) { break; } n[i] = n[i] + 1; }\n}\n";
        const char *scon = "__global__ void lc(int *n) {\n  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
                           "  for (int j = 0; j < 8; j++) { if (j == 2) { continue; } n[i] = n[i] + 1; }\n}\n";
        const char *sdow = "__global__ void ld(int *n) {\n  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
                           "  do { n[i] = n[i] + 1; } while (n[i] < 5);\n}\n";
        const char *sbit = "__global__ void lx(int *n) {\n  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
                           "  int v = n[i];\n  int a = v << 2;\n  int b = v >> 1;\n  int c = (a ^ b) & 255;\n"
                           "  n[i] = (c | 3);\n}\n";
        const char *scmp = "__global__ void lk(int *n) {\n  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
                           "  n[i] += 5;\n  n[i] *= 2;\n  n[i] -= 1;\n}\n";
        const char *sbal = "__global__ void lv(int *n) {\n  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
                           "  int pred = i % 64;\n  n[i] = __ballot_sync(4294967295u, pred < 16);\n}\n";
        int *A = malloc(N * sizeof(int)), *ref = malloc(N * sizeof(int));
        oc_devptr dA;
        ck("language buffer", oc_alloc(&dA, N * 4) == 0);
        void *args[] = { &dA };

        for (int i = 0; i < N; i++) { A[i] = i; ref[i] = (i % 2 == 0) ? 1 : 2; }
        oc_h2d(dA, A, N * 4);
        if (launch(selse, "le", args, 4, 64) == 0) {
            oc_d2h(A, dA, N * 4);
            int w = 0; for (int i = 0; i < N; i++) if (A[i] != ref[i]) w++;
            printf("      else: %d wrong\n", w); ck("if/else takes the right branch", w == 0);
        } else fails++;

        for (int i = 0; i < N; i++) { A[i] = i % 5; int v = A[i]; for (int j = 0; j < 8; j++) { if (j > v) break; v++; } ref[i] = v; }
        oc_h2d(dA, A, N * 4);
        if (launch(sbrk, "lb", args, 4, 64) == 0) {
            oc_d2h(A, dA, N * 4);
            int w = 0; for (int i = 0; i < N; i++) if (A[i] != ref[i]) w++;
            printf("      break: %d wrong\n", w); ck("break leaves the loop at the right iteration", w == 0);
        } else fails++;

        for (int i = 0; i < N; i++) { A[i] = i % 3; int v = A[i]; for (int j = 0; j < 8; j++) { if (j == 2) continue; v++; } ref[i] = v; }
        oc_h2d(dA, A, N * 4);
        if (launch(scon, "lc", args, 4, 64) == 0) {
            oc_d2h(A, dA, N * 4);
            int w = 0; for (int i = 0; i < N; i++) if (A[i] != ref[i]) w++;
            printf("      continue: %d wrong (it must still run the loop step)\n", w);
            ck("continue skips one iteration but not the step", w == 0);
        } else fails++;

        for (int i = 0; i < N; i++) { A[i] = i % 9; int v = A[i]; do { v++; } while (v < 5); ref[i] = v; }
        oc_h2d(dA, A, N * 4);
        if (launch(sdow, "ld", args, 4, 64) == 0) {
            oc_d2h(A, dA, N * 4);
            int w = 0; for (int i = 0; i < N; i++) if (A[i] != ref[i]) w++;
            printf("      do/while: %d wrong\n", w); ck("do/while runs the body before testing", w == 0);
        } else fails++;

        for (int i = 0; i < N; i++) { A[i] = i; int v = A[i]; int c = ((v << 2) ^ (v >> 1)) & 255; ref[i] = c | 3; }
        oc_h2d(dA, A, N * 4);
        if (launch(sbit, "lx", args, 4, 64) == 0) {
            oc_d2h(A, dA, N * 4);
            int w = 0; for (int i = 0; i < N; i++) if (A[i] != ref[i]) w++;
            printf("      shifts/bitwise: %d wrong\n", w); ck("shifts, xor, and, or match the CPU", w == 0);
        } else fails++;

        for (int i = 0; i < N; i++) { A[i] = i; ref[i] = ((i + 5) * 2) - 1; }
        oc_h2d(dA, A, N * 4);
        if (launch(scmp, "lk", args, 4, 64) == 0) {
            oc_d2h(A, dA, N * 4);
            int w = 0; for (int i = 0; i < N; i++) if (A[i] != ref[i]) w++;
            printf("      compound assignment: %d wrong\n", w); ck("+=, *= and -= lower to the right arithmetic", w == 0);
        } else fails++;

        oc_h2d(dA, A, N * 4);
        if (launch(sbal, "lv", args, 4, 64) == 0) {
            oc_d2h(A, dA, N * 4);
            /* A ballot is PER WARP. With pred = (i % 64) < 16, lanes 0-15 of each warp are true and the rest are
             * not, so warp 0 sees 0x0000FFFF and warp 1 (lanes 32-63) sees 0. The first version of this reference
             * expected 0xFFFF everywhere and reported 128 of 256 wrong for a kernel that was right. */
            int w = 0;
            for (int i = 0; i < N; i++) {
                int expect = ((i % 64) < 32) ? 0x0000FFFF : 0;
                if (A[i] != (unsigned)expect) w++;
            }
            printf("      ballot: %d of %d lanes disagree with the per-warp mask\n", w, N);
            ck("__ballot_sync builds the predicate mask of each warp", w == 0);
        } else fails++;
        free(A); free(ref);
    }

    /* ---------------- multiple functions: __device__ helpers inlined ---------------- */
    printf("  __device__ helpers\n");
    {
        const char *src =
            "static __device__ __forceinline__ float mix2(float a, float b) {\n"
            "  return a * 2.0f + b;\n"
            "}\n"
            "static __device__ float twice(float x) {\n"
            "  float y = mix2(x, 1.0f);\n"
            "  return y * 2.0f;\n"
            "}\n"
            "__global__ void hk(float *a, float *c) {\n"
            "  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
            "  c[i] = twice(a[i]) + mix2(a[i], a[i]);\n"
            "}\n";
        float *A = malloc(N * sizeof(float)), *C = malloc(N * sizeof(float)), *ref = malloc(N * sizeof(float));
        for (int i = 0; i < N; i++) { A[i] = (float)(i % 19) * 0.25f; C[i] = -1.0f; }
        for (int i = 0; i < N; i++) {
            float mix = A[i] * 2.0f + 1.0f;
            ref[i] = (mix * 2.0f) + (A[i] * 2.0f + A[i]);
        }
        oc_devptr dA, dC;
        ck("helper buffers", oc_alloc(&dA, N * 4) == 0 && oc_alloc(&dC, N * 4) == 0
                             && oc_h2d(dA, A, N * 4) == 0 && oc_h2d(dC, C, N * 4) == 0);
        void *args[] = { &dA, &dC };
        if (launch(src, "hk", args, N / 64, 64) == 0) {
            oc_d2h(C, dC, N * 4);
            int wrong = 0;
            for (int i = 0; i < N; i++) if (fabsf(C[i] - ref[i]) > 1e-5f) wrong++;
            printf("      %d of %d wrong\n", wrong, N);
            ck("helpers inline correctly, including a helper calling a helper", wrong == 0);
        } else fails++;
        free(A); free(C); free(ref);
    }

    /* ---------------- structs: our offsets must be the host compiler's offsets ---------------- */
    printf("  structs: field offsets vs the host ABI\n");
    {
        /* The SAME struct the kernel will see, laid out by this C compiler. The kernel reads fields through our
         * computed offsets; if any offset were wrong the values would come back scrambled. */
        struct hdr_tensor {
            int type;
            void *buffer;
            int64_t ne[4];
            int64_t nb[4];
            int op;
            int32_t flags;
            void *data;
        };
        const char *src =
            "struct tensor {\n"
            "  int type;\n"
            "  void * buffer;\n"
            "  int64_t ne[4];\n"
            "  int64_t nb[4];\n"
            "  int op;\n"
            "  int32_t flags;\n"
            "  void * data;\n"
            "};\n"
            "__global__ void rd(struct tensor * t, int64_t * out) {\n"
            "  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
            "  if (i == 0) {\n"
            "    out[0] = t->ne[0];\n"
            "    out[1] = t->ne[2];\n"
            "    out[2] = t->nb[1];\n"
            "    out[3] = t->flags;\n"
            "    out[4] = t->op;\n"
            "  }\n"
            "}\n";
        struct hdr_tensor h;
        memset(&h, 0, sizeof h);
        h.type = 11; h.op = 22; h.flags = 33;
        h.ne[0] = 4096; h.ne[2] = 512; h.nb[1] = 144;
        oc_devptr dT, dO;
        ck("struct buffers", oc_alloc(&dT, sizeof h) == 0 && oc_alloc(&dO, 5 * 8) == 0
                              && oc_h2d(dT, &h, sizeof h) == 0);
        void *args[] = { &dT, &dO };
        if (launch(src, "rd", args, 1, 64) == 0) {
            int64_t got[5] = {0};
            oc_d2h(got, dO, 5 * 8);
            printf("      ne[0]=%lld ne[2]=%lld nb[1]=%lld flags=%lld op=%lld\n",
                   (long long)got[0], (long long)got[1], (long long)got[2], (long long)got[3], (long long)got[4]);
            int okay = got[0] == 4096 && got[1] == 512 && got[2] == 144 && got[3] == 33 && got[4] == 22;
            ck("struct field offsets agree with the host compiler", okay);
        } else fails++;
    }

    /* ---------------- switch: arms, break and default ---------------- */
    printf("  switch\n");
    {
        const char *src =
            "__global__ void sw(int *n) {\n"
            "  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
            "  int v = n[i] % 4;\n"
            "  switch (v) {\n"
            "    case 0: n[i] = 10; break;\n"
            "    case 1: n[i] = 20; break;\n"
            "    case 2: n[i] = 30;\n"
            "    default: n[i] = 40; break;\n"
            "  }\n"
            "}\n";
        int *A = malloc(N * sizeof(int)), *ref = malloc(N * sizeof(int));
        for (int i = 0; i < N; i++) {
            A[i] = i;
            int v = i % 4;
            /* case 2 falls through to default, exactly as C specifies */
            ref[i] = (v == 0) ? 10 : (v == 1) ? 20 : 40;
        }
        oc_devptr dA;
        ck("switch buffer", oc_alloc(&dA, N * 4) == 0 && oc_h2d(dA, A, N * 4) == 0);
        void *args[] = { &dA };
        if (launch(src, "sw", args, N / 64, 64) == 0) {
            oc_d2h(A, dA, N * 4);
            int w = 0;
            for (int i = 0; i < N; i++) if (A[i] != ref[i]) w++;
            printf("      %d of %d wrong; first four: %d %d %d %d (expected %d %d %d %d)\n",
                   w, N, A[0], A[1], A[2], A[3], ref[0], ref[1], ref[2], ref[3]);
            ck("switch picks the right arm and falls through like C", w == 0);
        } else fails++;
        free(A); free(ref);
    }

    printf("\n%s (%d failures)\n", fails ? "FAILED" : "PASS", fails);
    return fails ? 1 : 0;
}
