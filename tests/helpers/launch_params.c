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
    static unsigned long long params[128];            // zeroed parameter space
    void* args[1] = { params };
    if (argc > 5 && atoi(argv[5]) == 0) args[0] = NULL;   // some kernels declare no parameters at all
    unsigned bs = (argc > 3) ? (unsigned)atoi(argv[3]) : 32;
    unsigned shm = (argc > 4) ? (unsigned)atoi(argv[4]) : 0;
    // opt in to large dynamic shared memory, as applications do for these kernels
    { typedef int (*fn_setattr)(void*, int, int);
      fn_setattr cuFuncSetAttribute = (fn_setattr)dlsym(h, "cuFuncSetAttribute");
      if (cuFuncSetAttribute && shm > 48*1024) cuFuncSetAttribute(fn, 8, (int)shm); }
    rc = cuLaunchKernel(fn, 1,1,1, bs,1,1, shm, NULL, args, NULL);
    printf("block size      %u   dynamic shared %u\n", bs, shm);
    printf("launch          %3d %s\n", rc, en(rc)); if (rc) return 1;
    rc = cuCtxSynchronize();
    printf("synchronize     %3d %s\n", rc, en(rc));
    printf("%s\n", rc ? "FAIL (kernel faulted)" : "PASS (our instructions ran)");
    return rc ? 1 : 0;
}
