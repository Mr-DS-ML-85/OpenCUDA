// Does our nvrtc actually compile CUDA C with NO NVIDIA compiler?
//
// The source below is a real kernel. The assertion is not "it returned 0" — it is that the PTX that
// comes back is real PTX for a real entry point.
#include <stdio.h>
#include <string.h>
#include <dlfcn.h>
#include <stdlib.h>

typedef int nvrtcResult;
typedef void *nvrtcProgram;

typedef nvrtcResult (*fn_create)(nvrtcProgram *, const char *, const char *, int, const char *const *, const char *const *);
typedef nvrtcResult (*fn_compile)(nvrtcProgram, int, const char *const *);
typedef nvrtcResult (*fn_size)(nvrtcProgram, size_t *);
typedef nvrtcResult (*fn_get)(nvrtcProgram, char *);
typedef nvrtcResult (*fn_destroy)(nvrtcProgram *);
typedef nvrtcResult (*fn_version)(int *, int *);
typedef const char *(*fn_errstr)(nvrtcResult);

static int fails = 0;
static void ck(const char *w, int cond) { if (!cond) { printf("  FAIL %s\n", w); fails++; } else printf("  ok   %s\n", w); }

static const char *SRC =
    "__global__ void addk(float *a, float *b, float *c) {\n"
    "  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
    "  c[i] = a[i] + b[i];\n"
    "}\n";

int main(void) {
    void *h = dlopen("libonvrtc.so", RTLD_NOW);
    if (!h) h = dlopen("../target/release/libonvrtc.so", RTLD_NOW);
    if (!h) h = dlopen("target/release/libonvrtc.so", RTLD_NOW);
    if (!h) { printf("dlopen failed: %s\n", dlerror()); return 1; }

    fn_create  create  = dlsym(h, "nvrtcCreateProgram");
    fn_compile compile = dlsym(h, "nvrtcCompileProgram");
    fn_size    ptxsize = dlsym(h, "nvrtcGetPTXSize");
    fn_get     ptxget  = dlsym(h, "nvrtcGetPTX");
    fn_size    logsize = dlsym(h, "nvrtcGetProgramLogSize");
    fn_get     logget  = dlsym(h, "nvrtcGetProgramLog");
    fn_destroy destroy = dlsym(h, "nvrtcDestroyProgram");
    fn_version version = dlsym(h, "nvrtcVersion");
    fn_errstr  errstr  = dlsym(h, "nvrtcGetErrorString");
    ck("all symbols resolved", create && compile && ptxsize && ptxget && logsize && logget &&
                                destroy && version && errstr);

    int maj = 0, min = 0;
    ck("nvrtcVersion", version(&maj, &min) == 0);
    printf("     version %d.%d\n", maj, min);
    ck("NULL out-pointer is invalid input", version(NULL, &min) == 3);
    ck("error string is not empty", errstr(3) != NULL);

    nvrtcProgram p = NULL;
    ck("create refuses NULL out", create(NULL, SRC, "k.cu", 0, NULL, NULL) == 3);
    ck("nvrtcCreateProgram", create(&p, SRC, "k.cu", 0, NULL, NULL) == 0 && p != NULL);

    ck("nvrtcCompileProgram", compile(p, 0, NULL) == 0);

    size_t n = 0;
    if (logsize(p, &n) == 0 && n > 1) {
        char log[512]; memset(log, 0, sizeof log);
        if (n < sizeof log && logget(p, log) == 0 && log[0]) printf("     log: %s", log);
    }

    ck("nvrtcGetPTXSize", ptxsize(p, &n) == 0 && n > 64);
    char *ptx = (char *)malloc(n);
    ck("nvrtcGetPTX", ptxget(p, ptx) == 0);
    printf("     PTX: %zu bytes\n", n);
    ck("output looks like PTX", strstr(ptx, ".version") != NULL);
    ck("declares an entry point", strstr(ptx, ".entry") != NULL);
    ck("entry is our kernel", strstr(ptx, "addk") != NULL);
    printf("     --- first line: %.40s\n", ptx);
    free(ptx);

    ck("nvrtcDestroyProgram", destroy(&p) == 0);
    ck("double destroy refused", destroy(&p) == 3);

    printf("\n%s (%d failures)\n", fails ? "FAILED" : "PASS", fails);
    return fails ? 1 : 0;
}
