/* launch_params.c - the load/resolve/attribute/launch harness the hardware gates use.
 *
 * WHY THIS IS IN THE REPOSITORY AND NOT IN /tmp: every gate that proves something on silicon drives the driver
 * through this program, so it is part of the test contract. A harness that lives in a temporary directory is a
 * harness that disappears, and a gate that then "skips" is a gate nobody notices has stopped testing anything.
 *
 * WHAT IT DOES, in the order a driver user does it, printing each step so a refusal is attributable:
 *     cuInit -> cuDeviceGet -> cuCtxCreate -> cuModuleLoadData -> cuModuleGetFunction
 *     -> cuFuncGetAttribute for ids 0..10 -> cuLaunchKernel -> cuCtxSynchronize
 * It prints every result code, because "which call refused" is the measurement (R2: a refused call beats a
 * fake success). Kernel parameters are a zeroed buffer by default; pass "0" as the sixth argument to pass a
 * NULL parameter array instead, which is how a kernel that declares no parameters is exercised.
 *
 * BUILD: bash tests/build_launch_params.sh        (writes build/launch_params, no CUDA toolkit needed -
 *        it dlopen()s the driver at run time, so nothing here links against the vendor)
 * RUN:   build/launch_params <cubin> <kernel-symbol> [block-threads] [dynamic-shared] [params-0-or-1]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
typedef int (*fn_i)(unsigned);
typedef int (*fn_ip)(int*, int);
typedef int (*fn_ctx)(void**, unsigned, int);
typedef int (*fn_mod)(void**, const void*);
typedef int (*fn_getf)(void**, void*, const char*);
typedef int (*fn_launch)(void*, unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void*,void**,void**);
typedef int (*fn_sync)(void);
static const char* en(int r){
    switch(r){
        case 0: return "SUCCESS";
        case 1: return "INVALID_VALUE";
        case 98: return "INVALID_DEVICE_FUNCTION";
        case 200: return "INVALID_IMAGE";
        case 209: return "NO_BINARY_FOR_GPU";
        case 400: return "INVALID_HANDLE";
        case 700: return "ILLEGAL_ADDRESS";
        case 701: return "LAUNCH_OUT_OF_RESOURCES";
        case 702: return "LAUNCH_TIMEOUT";
        case 709: return "CONTEXT_IS_DESTROYED";
        case 710: return "ASSERT";
        case 715: return "ILLEGAL_INSTRUCTION";
        case 716: return "MISALIGNED_ADDRESS";
        case 717: return "INVALID_ADDRESS_SPACE";
        case 718: return "INVALID_PC";
        case 719: return "LAUNCH_FAILED";
        default: return "?";
    }
}
int main(int argc, char** argv) {
    void *h = dlopen("libcuda.so.1", RTLD_NOW); if (!h) { printf("no libcuda\n"); return 2; }
    fn_i cuInit = (fn_i)dlsym(h,"cuInit"); fn_ip cuDeviceGet=(fn_ip)dlsym(h,"cuDeviceGet");
    fn_ctx cuCtxCreate=(fn_ctx)dlsym(h,"cuCtxCreate_v2"); fn_mod cuModuleLoadData=(fn_mod)dlsym(h,"cuModuleLoadData");
    fn_getf cuModuleGetFunction=(fn_getf)dlsym(h,"cuModuleGetFunction");
    fn_launch cuLaunchKernel=(fn_launch)dlsym(h,"cuLaunchKernel"); fn_sync cuCtxSynchronize=(fn_sync)dlsym(h,"cuCtxSynchronize");
    int rc = cuInit(0); if (rc) { printf("cuInit %d\n", rc); return 2; }
    int dev=0; cuDeviceGet(&dev,0); void* ctx=NULL; rc=cuCtxCreate(&ctx,0,dev);
    if (rc) { printf("ctx %d\n", rc); return 2; }
    FILE* f=fopen(argv[1],"rb"); if(!f){printf("open\n");return 2;}
    fseek(f,0,SEEK_END); long n=ftell(f); fseek(f,0,SEEK_SET);
    void* img=malloc(n); if(fread(img,1,n,f)!=(size_t)n) return 2; fclose(f);
    void* mod=NULL; rc=cuModuleLoadData(&mod,img);
    printf("module load     %3d %s\n", rc, en(rc)); if (rc) return 1;
    void* fn=NULL; rc=cuModuleGetFunction(&fn,mod,argv[2]);
    printf("get function    %3d %s\n", rc, en(rc)); if (rc) return 1;
    { typedef int (*fn_attr)(int*, int, void*);
      fn_attr cuFuncGetAttribute = (fn_attr)dlsym(h, "cuFuncGetAttribute");
      const char *nm[] = {"MAX_THREADS_PER_BLOCK","SHARED_SIZE_BYTES","CONST_SIZE_BYTES","LOCAL_SIZE_BYTES",
                          "NUM_REGS","PTX_VERSION","BINARY_VERSION","CACHE_MODE_CA","MAX_DYNAMIC_SHARED_SIZE_BYTES",
                          "PREFERRED_SHARED_MEMORY_CARVEOUT","CLUSTER_SIZE" };
      printf("  kernel attributes:\n");
      for (int a = 0; a <= 10; a++) { int v = -1; int rcc = cuFuncGetAttribute(&v, a, fn);
          printf("    %-32s %d%s\n", nm[a], v, rcc ? "  (query failed)" : ""); } }
    /* 128 slots = 1 KiB. It must be at least as large as the parameter size the kernel DECLARES, because the driver
     * copies that many bytes from here: a kernel declaring 504 bytes and a 256-byte block reads past the end. */
    static unsigned long long params[128];
    void* args[1] = { params };
    unsigned bs = 32, shm = 0, bufbytes = 0;
    /* explicit per-slot overrides are applied after the buffer fill, just before the launch */
    int nullargs = 0, ptrfill = 1;
    /* Per-slot overrides, applied after the buffer fill and just before the launch. A kernel whose parameter is a
     * LENGTH must not receive a device address there: filling every slot with the buffer (the default with --buf)
     * makes it loop over an enormous range and fault - which is what happened before this existed. */
    static int argset[128];
    static unsigned long long argsval[128];
    static char argsref[128][8];        /* "@buf" / "@buf2" / "" - resolved once the buffers exist */
    unsigned buf2bytes = 0;
    unsigned long long argpos = 0, argval = 0;
    /* Flags. The positional form (threads, shared, params-flag) still works, because every earlier measurement
     * was taken with it and a harness that silently changes meaning invalidates its own history. */
    for (int a = 3; a < argc; a++) {
        if (!strcmp(argv[a], "--buf") && a + 1 < argc) { bufbytes = (unsigned)strtoul(argv[++a], NULL, 0); }
        else if (!strcmp(argv[a], "--threads") && a + 1 < argc) { bs = (unsigned)atoi(argv[++a]); }
        else if (!strcmp(argv[a], "--nullargs")) { nullargs = 1; }
        else if (!strcmp(argv[a], "--fill") && a + 1 < argc) { ptrfill = strcmp(argv[++a], "cd") != 0; }
        else if (!strcmp(argv[a], "--buf2") && a + 1 < argc) { buf2bytes = (unsigned)strtoul(argv[++a], NULL, 0); }
        else if (!strcmp(argv[a], "--arg") && a + 1 < argc) {
            /* --arg N=VALUE sets ONE parameter slot. A kernel whose parameter is a LENGTH needs a small number,
             * not a device address: filling every slot with the buffer (the default with --buf) makes it loop
             * over an enormous range and fault, which is exactly what happened before this existed. */
            char* spec = argv[++a];
            char* eq = strchr(spec, '=');
            if (eq) {
                *eq = 0;
                int ix = atoi(spec);
                if (ix >= 0 && ix < 128) {
                    argset[ix] = 1;
                    if (eq[1] == '@') { snprintf(argsref[ix], sizeof argsref[ix], "%s", eq + 1); }
                    else { argsval[ix] = strtoull(eq + 1, NULL, 0); }
                }
            }
        }
        else if (a == 3) bs = (unsigned)atoi(argv[a]);
        else if (a == 4) shm = (unsigned)atoi(argv[a]);
        else if (a == 5 && atoi(argv[a]) == 0) nullargs = 1;
    }

    /* THE WRITE CHANNEL. A device buffer is allocated, filled with a known pattern and passed as parameter 0,
     * then read back after synchronize. Without it a probe can only see whether a kernel returned - which cannot
     * distinguish an add from a load from a no-op. With it, "what did this instruction do to memory" becomes a
     * measurement. The pattern is 0xCD per byte on purpose: it is not a plausible result of anything. */
    void* dbuf = NULL;
    void* buf2 = NULL;
    unsigned char* fill = NULL;
    { typedef int (*fn_alloc)(void**, size_t); typedef int (*fn_cpy)(void*, const void*, size_t);
      fn_alloc cuMemAlloc = (fn_alloc)dlsym(h, "cuMemAlloc_v2");
      fn_cpy cuMemcpyHtoD = (fn_cpy)dlsym(h, "cuMemcpyHtoD_v2");
      fn_cpy cuMemcpyDtoH = (fn_cpy)dlsym(h, "cuMemcpyDtoH_v2");
      if (bufbytes) {
          rc = cuMemAlloc(&dbuf, bufbytes);
          if (rc) { printf("cuMemAlloc %d %s\n", rc, en(rc)); return 2; }
          /* The fill pattern matters more than it looks. Filling with 0xCD makes every pointer the kernel reads
           * OUT OF the buffer a garbage address, so a struct-of-pointers kernel faults before writing anything -
           * which is exactly what happened. Filling every 8-byte slot with the buffer's own address makes those
           * pointers point back at valid memory, so a kernel can walk one level of indirection. --fill cd asks
           * for the old pattern, which is still the clearest way to see whether anything was written. */
          fill = malloc(bufbytes);
          for (unsigned i = 0; i + 8 <= bufbytes; i += 8) {
              unsigned long long self = (unsigned long long)(size_t)dbuf;
              memcpy(fill + i, &self, 8);
          }
          if (ptrfill == 0) memset(fill, 0xCD, bufbytes);
          rc = cuMemcpyHtoD(dbuf, fill, bufbytes);
          if (rc) { printf("cuMemcpyHtoD %d %s\n", rc, en(rc)); return 2; }
          /* EVERY parameter slot gets the buffer address, not just the first. These kernels take a STRUCT of
           * pointers (SparseTensorsParams and friends), so filling slot 0 alone leaves the others null and the
           * kernel faults on the first field it touches - which is what the first version measured. */
          for (int i = 0; i < 32; i++) params[i] = (unsigned long long)(size_t)dbuf;
          if (buf2bytes) {
              void* dbuf2 = NULL;
              rc = cuMemAlloc(&dbuf2, buf2bytes);
              if (rc) { printf("cuMemAlloc buf2 %d %s\n", rc, en(rc)); return 2; }
              unsigned* small = calloc(buf2bytes / 4 + 1, sizeof(unsigned));
              for (unsigned k = 0; k < buf2bytes / 4; k++) small[k] = k % 64;   /* small indices, in range */
              cuMemcpyHtoD(dbuf2, small, buf2bytes);
              free(small);
              buf2 = dbuf2;
              printf("input buffer    %u-byte device buffer at %p, filled with small indices 0..63\n", buf2bytes, dbuf2);
          }
          for (int i = 0; i < 128; i++) {
              if (!argset[i] || !argsref[i][0]) continue;
              if (!strcmp(argsref[i], "@buf"))  argsval[i] = (unsigned long long)(size_t)dbuf;
              if (!strcmp(argsref[i], "@buf2")) argsval[i] = (unsigned long long)(size_t)buf2;
          }
          printf("write channel   %u-byte device buffer at %p, filled %s\n", bufbytes, dbuf,
                 ptrfill ? "with its own address (so pointer fields point back at valid memory)" : "0xCD");
      }
      (void)cuMemcpyDtoH; }
    // opt in to large dynamic shared memory, as applications do for these kernels
    { typedef int (*fn_setattr)(void*, int, int);
      fn_setattr cuFuncSetAttribute = (fn_setattr)dlsym(h, "cuFuncSetAttribute");
      if (cuFuncSetAttribute && shm > 48*1024) cuFuncSetAttribute(fn, 8, (int)shm); }
    for (int i = 0; i < 32; i++) if (argset[i]) params[i] = argsval[i];
    rc = cuLaunchKernel(fn, 1,1,1, bs,1,1, shm, NULL, args, NULL);
    printf("block size      %u   dynamic shared %u\n", bs, shm);
    printf("launch          %3d %s\n", rc, en(rc)); if (rc) return 1;
    rc = cuCtxSynchronize();
    printf("synchronize     %3d %s\n", rc, en(rc));

    if (bufbytes && dbuf) {
        typedef int (*fn_cpy)(void*, const void*, size_t);
        fn_cpy cuMemcpyDtoH = (fn_cpy)dlsym(h, "cuMemcpyDtoH_v2");
        unsigned char* got = malloc(bufbytes);
        memset(got, 0, bufbytes);
        int r2 = cuMemcpyDtoH(got, dbuf, bufbytes);
        if (r2) { printf("readback       %3d %s\n", r2, en(r2)); }
        else {
            int changed = memcmp(got, fill, bufbytes) != 0;
            printf("buffer         %s\n", changed ? "CHANGED by the kernel" : "unchanged (matches the fill pattern)");
            printf("readback[0..31]");
            for (unsigned i = 0; i < 32 && i < bufbytes; i++) printf(" %02x", got[i]);
            printf("\n");
            /* the first word that differs, and its value: this is the number an encoder test compares */
            for (unsigned i = 0; i + 8 <= bufbytes; i += 8) {
                unsigned long long v; memcpy(&v, got + i, 8);
                if (v != 0xCDCDCDCDCDCDCDCDULL && memcmp(got + i, fill + i, 8) != 0) {
                    printf("first non-pattern u64 at byte %u: 0x%016llx (%llu)\n", i, v, v);
                    break;
                }
            }
        }
        free(got);
    }
    printf("%s\n", rc ? "FAIL (kernel faulted)" : "PASS (our instructions ran)");
    return rc ? 1 : 0;
}
