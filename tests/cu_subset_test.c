/* B1 gate: the CUDA C subset is DECLARED and ENFORCED, not "whatever happens to work".
 *
 * Two tables, and neither is optional:
 *   ACCEPTED - each construct compiles AND the PTX shows the instruction it must lower to. "It returned 0" is not
 *              evidence; a mismatched lowering would also return 0.
 *   REFUSED  - each construct nvcc accepts and this subset does not must fail with a message that NAMES the
 *              construct. Before this gate, `a[i] / 2.0f` failed at the next `;` with "expected ';'", which tells a
 *              caller nothing about what is actually missing.
 *
 * The rule this enforces is the project's oldest: no silent miscompile, and no silent nothing.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>

typedef int nvrtcResult;
typedef void *nvrtcProgram;
static nvrtcResult (*create_)(nvrtcProgram *, const char *, const char *, int, const char *const *, const char *const *);
static nvrtcResult (*compile_)(nvrtcProgram, int, const char *const *);
static nvrtcResult (*ptxsize_)(nvrtcProgram, size_t *);
static nvrtcResult (*ptxget_)(nvrtcProgram, char *);
static nvrtcResult (*logsize_)(nvrtcProgram, size_t *);
static nvrtcResult (*logget_)(nvrtcProgram, char *);
static nvrtcResult (*destroy_)(nvrtcProgram *);

#define HDR "__global__ void k(float *a, float *b, float *c, int *n) {\n  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"

static int comp(const char *body, char **ptx, char **log) {
    char src[2048];
    snprintf(src, sizeof src, HDR "%s}\n", body);
    nvrtcProgram p;
    if (create_(&p, src, "k.cu", 0, NULL, NULL) || !p) return -1;
    int rc = compile_(p, 0, NULL);
    size_t sz = 0;
    *ptx = NULL; *log = NULL;
    if (logsize_(p, &sz) == 0 && sz > 0) { *log = calloc(1, sz + 1); logget_(p, *log); }
    if (rc == 0 && ptxsize_(p, &sz) == 0 && sz > 0) { *ptx = calloc(1, sz + 1); ptxget_(p, *ptx); }
    destroy_(&p);
    return rc;
}

int main(void) {
    void *h = dlopen("libonvrtc.so", RTLD_NOW);
    if (!h) { printf("dlopen failed: %s\n", dlerror()); return 3; }
    create_ = dlsym(h, "nvrtcCreateProgram");  compile_ = dlsym(h, "nvrtcCompileProgram");
    ptxsize_ = dlsym(h, "nvrtcGetPTXSize");    ptxget_ = dlsym(h, "nvrtcGetPTX");
    logsize_ = dlsym(h, "nvrtcGetProgramLogSize"); logget_ = dlsym(h, "nvrtcGetProgramLog");
    destroy_ = dlsym(h, "nvrtcDestroyProgram");
    if (!create_ || !compile_ || !ptxsize_ || !ptxget_ || !logsize_ || !logget_ || !destroy_) {
        printf("libonvrtc is missing an entry point\n"); return 3;
    }
    int fails = 0;

    /* ---------------- ACCEPTED: construct -> a fragment its PTX must contain ---------------- */
    struct { const char *what; const char *body; const char *expect; } acc[] = {
        {"float arithmetic +",       "c[i] = a[i] + b[i];",                 "add.f32"},
        {"float arithmetic -",       "c[i] = a[i] - b[i];",                 "sub.f32"},
        {"float arithmetic *",       "c[i] = a[i] * b[i];",                 "mul.f32"},
        {"integer arithmetic",       "n[i] = n[i] + 3;",                    "add.s32"},
        {"index expression",         "c[i] = a[i + 1];",                    "ld.global.f32"},
        {"store",                    "c[i] = a[i];",                        "st.global.f32"},
        {"declaration + init",       "float s = a[i]; c[i] = s;",           "st.global.f32"},
        {"if (and no else)",         "if (n[i] == 0) { c[i] = a[i]; }",     "setp."},
        {"comparison <",             "if (n[i] < 5) { c[i] = a[i]; }",      "setp.lt"},
        {"comparison !=",            "if (n[i] != 5) { c[i] = a[i]; }",     "setp.ne"},
        {"while loop",               "while (n[i] < 5) { n[i] = n[i] + 1; }", "bra"},
        {"for i++",                  "for (int j = 0; j < 4; j++) { c[j] = a[j]; }", "bra"},
        {"for i += n",               "for (int j = 0; j < 4; j += 2) { c[j] = a[j]; }", "bra"},
        {"block statement",          "{ c[i] = a[i]; }",                    "st.global.f32"},
        {"if/else",                  "if (n[i] == 0) { c[i] = a[i]; } else { c[i] = b[i]; }", "bra"},
        {"break",                    "for (int j=0;j<4;j++){ if (j>1) { break; } c[j]=a[j]; }", "bra"},
        {"continue",                 "for (int j=0;j<4;j++){ if (j==1) { continue; } c[j]=a[j]; }", "bra"},
        {"do/while",                 "do { n[i] = n[i] + 1; } while (n[i] < 5);", "bra"},
        {"shift <<",                 "n[i] = n[i] << 2;",                    "shl.b32"},
        {"shift >>",                 "n[i] = n[i] >> 2;",                    "shr.u32"},
        {"bitwise &",                "n[i] = n[i] & 15;",                    "and.b32"},
        {"bitwise ^",                "n[i] = n[i] ^ 15;",                    "xor.b32"},
        {"bitwise |",                "n[i] = n[i] | 15;",                    "or.b32"},
        {"compound +=",              "n[i] += 5;",                           "add.s32"},
        {"compound *=",              "n[i] *= 2;",                           "mul.lo.s32"},
        {"__ballot_sync",            "n[i] = __ballot_sync(4294967295u, n[i] < 4);", "vote.sync.ballot"},
        {"switch",                   "switch (n[i]) { case 1: n[i] = 2; break; default: n[i] = 3; }", "bra"},
        {"cast int->float",          "c[i] = (float)n[i];",                 "cvt.rn.f32.s32"},
        {"cast float->int",          "n[i] = (int)a[i];",                   "cvt.rni.s32.f32"},
        {"ternary",                  "c[i] = (a[i] > 1.0f) ? a[i] : b[i];", "bra"},
        {"isolated threadIdx.x",     "n[i] = threadIdx.x;",                 "%tid.x"},
        {"isolated blockIdx.x",      "n[i] = blockIdx.x;",                  "%ctaid.x"},
        {"isolated blockDim.x",      "n[i] = blockDim.x;",                  "%ntid.x"},
        {"float literal 1.5f",       "c[i] = a[i] * 1.5f;",                 "0f3FC00000"},
        {"float literal exponent",   "c[i] = a[i] * 2e-3f;",                "0f3B03126F"},
        {"float literal no suffix",  "c[i] = a[i] * 0.25;",                 "0f3E800000"},
        {"__syncthreads()",          "c[i] = a[i]; __syncthreads(); c[i] = a[i];", "bar.sync"},
        {"__dp4a",                   "n[i] = __dp4a(n[i], n[i], n[i]);",     "dp4a"},
        {"__shfl_down_sync",         "n[i] = __shfl_down_sync(4294967295u, n[i], 16);", "shfl.sync.down"},
        {"__shared__ float",         "__shared__ float s[64]; s[i] = a[i]; c[i] = s[i];", "st.shared.f32"},
        {"__shared__ int",           "__shared__ int t[64]; t[i] = n[i]; n[i] = t[i];",   "st.shared.u32"},
        {"atomicAdd",                "atomicAdd(n, 1);",                    "atom.global.add.u32"},
        {"atomicExch",               "n[i] = atomicExch(n, 1);",             "atom.global.exch.b32"},
        {"atomicMax",                "n[i] = atomicMax(n, 1);",              "atom.global.max.u32"},
        {"atomicMin",                "n[i] = atomicMin(n, 1);",              "atom.global.min.u32"},
        {"atomicCAS",                "n[i] = atomicCAS(n, 0, 1);",           "atom.global.cas.b32"},
        {"float /",                  "c[i] = a[i] / 2.0f;",                  "div.rn.f32"},
        {"float %",                  "c[i] = a[i] % 3.0f;",                  "cvt.rzi.f32.f32"},
        {"int /",                    "n[i] = n[i] / 7;",                     "div.u32"},
        {"int %",                    "n[i] = n[i] % 7;",                     "rem.u32"},
    };
    printf("  ACCEPTED constructs (must compile AND lower as stated)\n");
    for (unsigned i = 0; i < sizeof(acc) / sizeof(acc[0]); i++) {
        char *ptx = NULL, *log = NULL;
        int rc = comp(acc[i].body, &ptx, &log);
        if (rc == 0 && ptx && strstr(ptx, acc[i].expect))
            printf("    ok    %-24s -> %s\n", acc[i].what, acc[i].expect);
        else {
            printf("    FAIL  %-24s rc=%d want `%s` %s\n", acc[i].what, rc, acc[i].expect,
                   log ? log : "");
            fails++;
        }
        free(ptx); free(log);
    }

    /* ---------------- REFUSED: construct -> the word its error must name ---------------- */
    struct { const char *what; const char *body; const char *names; } ref[] = {
        // a call STATEMENT to an undefined function is dropped and recorded (diagnostic paths like ggml_abort);
        // a call whose VALUE is needed cannot be dropped, so it must fail and name the function
        {"unknown intrinsic","n[i] = __frobnicate(1);",                "__frobnicate"},
    };
    printf("  REFUSED constructs (must fail AND name the construct)\n");
    for (unsigned i = 0; i < sizeof(ref) / sizeof(ref[0]); i++) {
        char *ptx = NULL, *log = NULL;
        int rc = comp(ref[i].body, &ptx, &log);
        if (rc != 0 && log && strstr(log, "unsupported in this subset") && strstr(log, ref[i].what) == NULL
            && strstr(log, ref[i].names) == NULL)                    /* tolerate either spelling */
            ;
        if (rc != 0 && log && strstr(log, ref[i].names) == NULL && strstr(log, ref[i].what) == NULL) {
            printf("    FAIL  %-16s refused but did not name it: %s", ref[i].what, log);
            fails++;
        } else if (rc == 0) {
            printf("    FAIL  %-16s was ACCEPTED, so it is undocumented behaviour\n", ref[i].what);
            fails++;
        } else {
            printf("    ok    %-16s refused: %s", ref[i].what, log);
        }
        free(ptx); free(log);
    }

    /* ---------------- full sources: constructs the fixed header cannot express ---------------- */
    struct { const char *what; const char *src; const char *expect; } full[] = {
        {"float4 copy",
         "__global__ void v4(float4 *a, float4 *c) {\n  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
         "  c[i] = a[i];\n}\n", "ld.global.v4.f32"},
        {"float4 arithmetic",
         "__global__ void v4a(float4 *a, float4 *c) {\n  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
         "  float4 v = a[i];\n  float4 w;\n  w.x = v.x * 2.0f;\n  w.y = v.y + v.z;\n  w.z = v.w - 1.0f;\n"
         "  w.w = v.x / 4.0f;\n  c[i] = w;\n}\n", "st.global.v4.f32"},
        {"two template parameters",
         "template <typename T, typename U>\n__global__ void t2(T *a, U *b) {\n"
         "  int i = threadIdx.x + blockIdx.x * blockDim.x;\n  a[i] = b[i];\n}\n", ".target"},
        {"template <typename T>",
         "template <typename T>\n__global__ void tk(T *a) {\n  int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
         "  a[i] = a[i] * 2.0f;\n}\n", ".target"},
    };
    printf("  ACCEPTED full sources\n");
    for (unsigned i = 0; i < sizeof(full) / sizeof(full[0]); i++) {
        nvrtcProgram p = NULL;
        int rc = create_(&p, full[i].src, "k.cu", 0, NULL, NULL);
        if (!rc) rc = compile_(p, 0, NULL);
        size_t sz = 0;
        char *ptx = NULL;
        if (!rc && ptxsize_(p, &sz) == 0 && sz > 0) { ptx = calloc(1, sz + 1); ptxget_(p, ptx); }
        if (ptx && strstr(ptx, full[i].expect)) printf("    ok    %-20s -> %s\n", full[i].what, full[i].expect);
        else { printf("    FAIL  %-20s rc=%d want `%s`\n", full[i].what, rc, full[i].expect); fails++; }
        free(ptx);
        destroy_(&p);
    }

    /* ---------------- template refusals: named, not general ---------------- */
    {
        /* A template FUNCTION whose value parameter has no -D value AND which this unit never instantiates
         * produces NO CODE, and the log says so - which is exactly what nvcc does for an uninstantiated template.
         * Binding it to 0 silently would have produced a kernel that compiles, runs, and computes nothing. */
        const char *two = "template <typename T, int N>\n__global__ void t2(T *a) {\n"
                          "  int i = threadIdx.x + blockIdx.x * blockDim.x;\n  a[i] = a[i + N];\n}\n";
        nvrtcProgram p = NULL;
        int rc = create_(&p, two, "k.cu", 0, NULL, NULL);
        if (!rc) rc = compile_(p, 0, NULL);
        size_t lz = 0; char *log = NULL;
        if (logsize_(p, &lz) == 0 && lz) { log = calloc(1, lz + 1); logget_(p, log); }
        if (rc == 0 && log && strstr(log, "no instantiation in this unit"))
            printf("    ok    an uninstantiated template emits no code and says so (as nvcc does)\n");
        else { printf("    FAIL  an uninstantiated template was neither dropped nor reported: rc=%d %s\n",
                      rc, log ? log : ""); fails++; }
        free(log); destroy_(&p);
    }

    /* ---------------- an instantiation chosen by -D ---------------- */
    {
        const char *tpl = "template <typename T>\n__global__ void ti(T *a) {\n"
                          "  int i = threadIdx.x + blockIdx.x * blockDim.x;\n  a[i] = a[i] * 3;\n}\n";
        const char *opts[] = {"-DT=int"};
        nvrtcProgram p = NULL;
        int rc = create_(&p, tpl, "k.cu", 0, NULL, NULL);
        if (!rc) rc = compile_(p, 1, opts);
        size_t sz = 0; char *ptx = NULL;
        if (!rc && ptxsize_(p, &sz) == 0 && sz > 0) { ptx = calloc(1, sz + 1); ptxget_(p, ptx); }
        /* an int instantiation multiplies integers: mul.lo.s32, not mul.f32 */
        if (ptx && strstr(ptx, "mul.lo.s32") && !strstr(ptx, "mul.f32"))
            printf("    ok    -DT=int instantiates the template for int (mul.lo.s32)\n");
        else { printf("    FAIL  -DT=int did not change the instantiation\n"); fails++; }
        free(ptx); destroy_(&p);
    }

    if (fails) { printf("FAIL B1: %d constructs disagree with the declared subset\n", fails); return 1; }
    printf("PASS B1: every accepted construct lowers as declared, every refused one is named\n");
    return 0;
}
