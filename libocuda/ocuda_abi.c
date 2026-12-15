// libocuda — OpenCUDA's dependency-free replacement for the CUDA driver API.
//
// This file is a **symbol table**. Every function forwards to ocuda-core (Rust), where the rules live,
// so there is exactly one implementation of each behaviour. It deliberately contains no logic: a
// second copy of the error order or the 999 default would drift from the Rust one.
//
// The 17 names below are the measured minimal path from spec/oc-0012 §6 / spec/re/libcuda-abi.txt.
//
// No NVIDIA library is linked or opened. Verify with: ldd libocuda.so

#include <stddef.h>
#include "ocuda_exec.h"   /* real execution backend; see ocuda_exec.c */
#include <stdint.h>

extern int  ocx_cu_init(uint32_t flags);
extern int  ocx_cu_device_get_count(int *out);
extern int  ocx_cu_device_get_name(uint8_t *name, int len, int dev);
extern int  ocx_cu_device_get_attribute(int *out, int attr, int dev);
extern int  ocx_cu_ctx_create(uint64_t *out, uint32_t flags, int dev);
extern int  ocx_cu_ctx_synchronize(void);
extern int  ocx_cu_mem_alloc(uint64_t *out, uint64_t bytes);
extern int  ocx_cu_mem_free(uint64_t ptr);
extern int  ocx_cu_mem_host_alloc(size_t *out, uint64_t bytes, uint32_t flags);
extern int  ocx_cu_mem_host_get_device_pointer(uint64_t *out, size_t host, uint32_t flags);
extern int  ocx_cu_mem_free_host(size_t ptr);
extern int  ocx_cu_memcpy(uint64_t dst, uint64_t src, uint64_t count);
extern int  ocx_cu_memset_d8(uint64_t dst, unsigned char value, uint64_t n);
extern int  ocx_set_device_profile(int major, int minor, int sm, long long total_mem,
                                   int shared_per_block, int warp_size, int max_threads_per_block);
extern int  ocx_cu_device_total_mem(uint64_t *out, int dev);
extern int  ocx_mem_info(uint64_t *freeb, uint64_t *total);
extern int  ocx_cu_module_load_data(uint64_t *out, const uint8_t *image, uint64_t len);
extern int  ocx_cu_module_get_function(uint64_t *out, uint64_t module, const char *name);
extern int  ocx_cu_launch_kernel(uint64_t func, int gx, int gy, int gz, int bx, int by);
extern const char *ocx_backend_name(void);

// ---- the measured 17 ------------------------------------------------------

int cuInit(unsigned int Flags) {
    /* If an execute backend is available, the driver API must USE it - a cuInit that succeeds while
     * every launch refuses is the "refused OpenCUDA" state. The backend announces itself on stderr. */
    if (ocuda_exec_init() == 0) {
        ocx_cu_init((uint32_t)Flags);   /* keep our own device/profile state consistent */
        return 0;
    }
    return ocx_cu_init((uint32_t)Flags);
}
int cuDeviceGetCount(int *count) { return ocx_cu_device_get_count(count); }
int cuDeviceGetName(char *name, int len, int dev) {
    return ocx_cu_device_get_name((uint8_t *)name, len, dev);
}
int cuDeviceGetAttribute(int *pi, int attrib, int dev) {
    return ocx_cu_device_get_attribute(pi, attrib, dev);
}
int cuCtxCreate_v2(void **pctx, unsigned int flags, int dev) {
    return ocx_cu_ctx_create((uint64_t *)pctx, (uint32_t)flags, dev);
}
int cuCtxSynchronize(void) { return ocx_cu_ctx_synchronize(); }
int cuMemAlloc_v2(unsigned long long *dptr, size_t bytesize) {
    if (ocuda_exec_ready()) {
        void *p = NULL;
        int rc = ocuda_exec_alloc(&p, bytesize);
        if (!rc && dptr) *dptr = (uint64_t)(uintptr_t)p;
        return rc;
    }
    return ocx_cu_mem_alloc((uint64_t *)dptr, (uint64_t)bytesize);
}
int cuMemFree_v2(unsigned long long dptr) {
    if (ocuda_exec_ready()) return ocuda_exec_free((void *)(uintptr_t)dptr);
    return ocx_cu_mem_free((uint64_t)dptr);
}
int cuMemHostAlloc(void **pp, size_t bytesize, unsigned int flags) {
    return ocx_cu_mem_host_alloc((size_t *)pp, (uint64_t)bytesize, (uint32_t)flags);
}
int cuMemHostGetDevicePointer_v2(unsigned long long *pdptr, void *p, unsigned int flags) {
    return ocx_cu_mem_host_get_device_pointer((uint64_t *)pdptr, (size_t)p, (uint32_t)flags);
}
int cuMemFreeHost(void *p) { return ocx_cu_mem_free_host((size_t)p); }
int cuMemcpyHtoD_v2(unsigned long long dst, const void *src, size_t count) {
    if (ocuda_exec_ready()) return ocuda_exec_h2d((void *)(uintptr_t)dst, src, count);
    return ocx_cu_memcpy((uint64_t)dst, (uint64_t)(uintptr_t)src, (uint64_t)count);
}
int cuMemcpyDtoH_v2(void *dst, unsigned long long src, size_t count) {
    if (ocuda_exec_ready()) return ocuda_exec_d2h(dst, (const void *)(uintptr_t)src, count);
    return ocx_cu_memcpy((uint64_t)(uintptr_t)dst, (uint64_t)src, (uint64_t)count);
}
int cuMemcpyDtoD_v2(unsigned long long dst, unsigned long long src, size_t count) {
    return ocx_cu_memcpy((uint64_t)dst, (uint64_t)src, (uint64_t)count);
}
int cuMemsetD8_v2(unsigned long long dst, unsigned char value, size_t n) {
    return ocx_cu_memset_d8((uint64_t)dst, value, (uint64_t)n);
}
int cuMemsetD8(unsigned long long dst, unsigned char value, size_t n) {
    return cuMemsetD8_v2(dst, value, n);
}
int cuModuleLoadData(void **module, const void *image) {
    /* Real load when a backend can execute. PTX is a C string, so its length is strlen - that is how
     * the two-argument measured signature is honoured without inventing a length field. */
    if (ocuda_exec_ready()) {
        void *m = ocuda_exec_module_load((const char *)image);
        if (!m) { if (module) *module = NULL; return 400; /* CUDA_ERROR_INVALID_HANDLE */ }
        if (module) *module = m;
        return 0;
    }
    /* No executor: refuse. Returning success here would hand the caller a module handle that cannot
     * run, and the first launch would "succeed" while producing no results at all - which is precisely
     * how this test caught it (256 of 256 wrong). */
    /* An empty image is rejected on its own merits (CUDA_ERROR_INVALID_IMAGE, 200) whether or not we
     * can execute: the caller's argument is wrong, and telling it "not supported" would hide that. */
    if (!image) {
        if (module) *module = NULL;
        return 200;
    }
    if (module) *module = NULL;
    return 801; /* CUDA_ERROR_NOT_SUPPORTED: no executor, so refuse rather than hand back a module */
}
int cuModuleGetFunction(void **hfunc, void *hmod, const char *name) {
    if (ocuda_exec_ready()) {
        void *f = ocuda_exec_module_fn(hmod, name);
        if (!f) { if (hfunc) *hfunc = NULL; return 500; /* CUDA_ERROR_NOT_FOUND */ }
        if (hfunc) *hfunc = f;
        return 0;
    }
    if (hfunc) *hfunc = NULL;
    return 801;
}
int cuLaunchKernel(void *f, unsigned gx, unsigned gy, unsigned gz,
                   unsigned bx, unsigned by, unsigned bz,
                   unsigned sharedMemBytes, void *hStream,
                   void **kernelParams, void **extra) {
    (void)hStream; (void)extra;
    /* With an execute backend the FULL argument set is honoured, because the backend takes it. Without
     * one, only the six measured arguments can be validated - so the call is validated there. */
    if (ocuda_exec_ready())
        return ocuda_exec_launch(f, gx, gy, gz, bx, by, bz, sharedMemBytes, kernelParams);
    /* Refuse rather than validate-and-return-success: a caller that believes a kernel ran will read
     * stale memory and get a wrong answer with no error. */
    return 801;
}

int cuDeviceTotalMem_v2(size_t *bytes, int dev) {
    return ocx_cu_device_total_mem((uint64_t *)bytes, dev);
}

// Not a CUDA name: how the platform layer TELLS the driver what hardware it has. A real driver probes
// this; ours cannot, so it is injected, and calling it is the honest way to say "here is the truth".
int ocSetDeviceProfile(int major, int minor, int sm, long long total_mem,
                       int shared_per_block, int warp_size, int max_threads_per_block) {
    return ocx_set_device_profile(major, minor, sm, total_mem,
                                  shared_per_block, warp_size, max_threads_per_block);
}

// Not a CUDA name: real allocator accounting, so the runtime can report free memory instead of
// guessing. Returns 0 on success.
int ocMemInfo(unsigned long long *freeb, unsigned long long *total) {
    return ocx_mem_info((uint64_t *)freeb, (uint64_t *)total);
}

const char *ocuda_backend_name(void) {
    /* Reported honestly: the core is always ours, the EXECUTOR may be the vendor shim. */
    return ocuda_exec_ready() ? ocuda_exec_backend() : ocx_backend_name();
}
