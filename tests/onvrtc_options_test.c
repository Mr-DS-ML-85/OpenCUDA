/* B3 gate: every nvrtc option either changes what is compiled, or is refused by name.
 *
 * The bug this test exists to catch is the one this module shipped with: the log said
 * "options accepted: --gpu-architecture=sm_35" and the PTX went out for sm_80 anyway. That is a silent ignore with a
 * receipt, and it is worse than a refusal because a caller cannot tell.
 *
 * So each case below asserts one of two things and nothing else counts:
 *   - the PTX CHANGED in a way that names the option (arch -> .target, -D -> a different constant in the code), or
 *   - the call FAILED and the log NAMES the option.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>

/* dlopen, like the other harnesses here: no link-time dependency, and the library under test is the one that
 * happens to be built right now rather than a stale copy on a search path. */
typedef int nvrtcResult;
typedef void *nvrtcProgram;
static nvrtcResult (*create_)(nvrtcProgram *, const char *, const char *, int, const char *const *, const char *const *);
static nvrtcResult (*compile_)(nvrtcProgram, int, const char *const *);
static nvrtcResult (*ptxsize_)(nvrtcProgram, size_t *);
static nvrtcResult (*ptxget_)(nvrtcProgram, char *);
static nvrtcResult (*logsize_)(nvrtcProgram, size_t *);
static nvrtcResult (*logget_)(nvrtcProgram, char *);
static nvrtcResult (*destroy_)(nvrtcProgram *);

/* Two sources, because one cannot do both jobs: the baseline must compile with no options at all, and the -D case
 * must contain a name that only exists when it is defined. Sharing one source made the baseline fail and the test
 * reported "no PTX" rather than "the macro is missing", which is the wrong diagnosis. */
/* The supported idiom, not a fixture that only this test understands: the frontend rejects `threadIdx.x` used
 * alone ("isolated builtin") and rejects `1.5f`, because its lexer takes integer literals only. Both were found by
 * this test failing first, and are recorded as gaps rather than papered over with a source that compiles. */
static const char *SRC =
    "__global__ void kern(float *a, float *b, float *c) {\n"
    "  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
    "  c[i] = a[i] + b[i];\n"
    "}\n";
static const char *SRC_N =
    "__global__ void kern(float *a, float *b, float *c) {\n"
    "  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
    "  c[i] = a[i + N] + b[i];\n"
    "}\n";

static int compile_with_src(const char *src, const char *const *opts, int n, char **ptx, char **log, int *rc) {
    nvrtcProgram p;
    if (create_(&p, src, "k.cu", 0, NULL, NULL) || p == NULL) return -1;
    *rc = (opts ? compile_(p, n, opts) : compile_(p, 0, NULL));
    size_t sz = 0, lz = 0;
    *ptx = NULL; *log = NULL;
    if (logsize_(p, &lz) == 0 && lz > 0) {
        *log = calloc(1, lz + 1);
        logget_(p, *log);
    }
    if (*rc == 0 && ptxsize_(p, &sz) == 0 && sz > 0) {
        *ptx = calloc(1, sz + 1);
        ptxget_(p, *ptx);
    }
    destroy_(&p);
    return 0;
}

static int compile_with(const char *const *opts, int n, char **ptx, char **log, int *rc) {
    return compile_with_src(SRC, opts, n, ptx, log, rc);
}

int main(void) {
    void *h = dlopen("libonvrtc.so", RTLD_NOW);
    if (!h) h = dlopen("target/release/libonvrtc.so", RTLD_NOW);
    if (!h) { printf("dlopen failed: %s\n", dlerror()); return 3; }
    create_ = dlsym(h, "nvrtcCreateProgram");   compile_ = dlsym(h, "nvrtcCompileProgram");
    ptxsize_ = dlsym(h, "nvrtcGetPTXSize");     ptxget_ = dlsym(h, "nvrtcGetPTX");
    logsize_ = dlsym(h, "nvrtcGetProgramLogSize"); logget_ = dlsym(h, "nvrtcGetProgramLog");
    destroy_ = dlsym(h, "nvrtcDestroyProgram");
    if (!create_ || !compile_ || !ptxsize_ || !ptxget_ || !logsize_ || !logget_ || !destroy_) {
        printf("libonvrtc.so is missing an entry point\n"); return 3;
    }
    char *base = NULL, *log = NULL;
    int rc = 0, fail = 0;
    compile_with(NULL, 0, &base, &log, &rc);
    if (!base) { printf("FAIL: the no-option compile produced no PTX (rc=%d log=%s)\n", rc, log ? log : "(none)"); return 1; }
    printf("  baseline .target: %s", strstr(base, ".target ") ? "" : "(none)\n");
    { char *t = strstr(base, ".target "); if (t) printf("%.*s\n", (int)strcspn(t, "\n"), t); }

    /* 1. -arch changes the emitted .target */
    { const char *o[] = {"-arch=sm_35"};
      char *ptx = NULL, *l = NULL; int r = 0; compile_with(o, 1, &ptx, &l, &r);
      if (r == 0 && ptx && strstr(ptx, ".target sm_35")) printf("  PASS  -arch=sm_35 emitted .target sm_35\n");
      else { printf("  FAIL  -arch=sm_35 did not change .target (rc=%d)\n", r); fail = 1; }
      free(ptx); free(l); }

    /* 2. an arch this backend cannot emit for is REFUSED by name, not mislabelled */
    { const char *o[] = {"--gpu-architecture=sm_120"};
      char *ptx = NULL, *l = NULL; int r = 0; compile_with(o, 1, &ptx, &l, &r);
      if (r != 0 && l && strstr(l, "--gpu-architecture=sm_120")) printf("  PASS  sm_120 refused by name: %s", l);
      else { printf("  FAIL  sm_120 was not refused by name (rc=%d log=%s)\n", r, l ? l : "(none)"); fail = 1; }
      free(ptx); free(l); }

    /* 3. -D changes the compiled constant: two values must produce two different PTX bodies */
    { const char *a[] = {"-DN=8"}, *b[] = {"-DN=16"};
      char *pa = NULL, *pb = NULL, *la = NULL, *lb = NULL; int ra = 0, rb = 0;
      compile_with_src(SRC_N, a, 1, &pa, &la, &ra); compile_with_src(SRC_N, b, 1, &pb, &lb, &rb);
      if (ra == 0 && rb == 0 && pa && pb && strcmp(pa, pb) != 0)
          printf("  PASS  -DN=8 and -DN=16 produce different PTX\n");
      else { printf("  FAIL  -D had no effect on the compiled output (rc=%d/%d)\n", ra, rb); fail = 1; }
      free(pa); free(pb); free(la); free(lb); }

    /* 4. -I is IMPLEMENTED now: it is accepted and the preprocessor uses it. An -I with no directory is refused. */
    { const char *o[] = {"-I"};
      char *ptx = NULL, *l = NULL; int r = 0; compile_with(o, 1, &ptx, &l, &r);
      if (r != 0 && l && strstr(l, "-I")) printf("  PASS  -I without a directory is refused by name\n");
      else { printf("  FAIL  -I without a directory was not refused (rc=%d)\n", r); fail = 1; }
      free(ptx); free(l); }

    /* 5-8. options we do not implement are refused BY NAME with a reason */
    { struct { const char *opt; const char *what; } cases[] = {
        {"--fmad=false", "fmad"}, {"--std=c++17", "--std=c++17"},
        {"--not-a-real-option", "--not-a-real-option"} };
      for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
          const char *o[] = {cases[i].opt};
          char *ptx = NULL, *l = NULL; int r = 0; compile_with(o, 1, &ptx, &l, &r);
          if (r != 0 && l && strstr(l, cases[i].what)) printf("  PASS  %s refused by name\n", cases[i].opt);
          else { printf("  FAIL  %s was not refused by name (rc=%d log=%s)\n", cases[i].opt, r, l ? l : "(none)"); fail = 1; }
          free(ptx); free(l); }
    }

    free(base); free(log);
    if (fail) { printf("FAIL B3: an option was accepted without a visible effect\n"); return 1; }
    printf("PASS B3: every option either changes the output or is refused by name\n");
    return 0;
}
