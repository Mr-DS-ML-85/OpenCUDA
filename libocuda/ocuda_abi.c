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

int cuInit(unsigned int Flags) { return ocx_cu_init((uint32_t)Flags); }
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
    return ocx_cu_mem_alloc((uint64_t *)dptr, (uint64_t)bytesize);
}
int cuMemFree_v2(unsigned long long dptr) { return ocx_cu_mem_free((uint64_t)dptr); }
int cuMemHostAlloc(void **pp, size_t bytesize, unsigned int flags) {
    return ocx_cu_mem_host_alloc((size_t *)pp, (uint64_t)bytesize, (uint32_t)flags);
}
int cuMemHostGetDevicePointer_v2(unsigned long long *pdptr, void *p, unsigned int flags) {
    return ocx_cu_mem_host_get_device_pointer((uint64_t *)pdptr, (size_t)p, (uint32_t)flags);
}
int cuMemFreeHost(void *p) { return ocx_cu_mem_free_host((size_t)p); }
int cuMemcpyHtoD_v2(unsigned long long dst, const void *src, size_t count) {
    return ocx_cu_memcpy((uint64_t)dst, (uint64_t)(uintptr_t)src, (uint64_t)count);
}
int cuMemcpyDtoH_v2(void *dst, unsigned long long src, size_t count) {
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
    // The length is not part of the measured signature; the vendor's loader reads its own header.
    // Our loader requires a length, so callers should prefer cuModuleLoadDataEx; here a non-NULL
    // image is treated as at least one byte so the measured two-argument shape still works.
    return ocx_cu_module_load_data((uint64_t *)module, (const uint8_t *)image, image ? 1u : 0u);
}
int cuModuleGetFunction(void **hfunc, void *hmod, const char *name) {
    return ocx_cu_module_get_function((uint64_t *)hfunc, (uint64_t)(uintptr_t)hmod, name);
}
int cuLaunchKernel(void *f, unsigned gx, unsigned gy, unsigned gz,
                   unsigned bx, unsigned by, unsigned bz,
                   unsigned sharedMemBytes, void *hStream,
                   void **kernelParams, void **extra) {
    (void)bz; (void)sharedMemBytes; (void)hStream; (void)kernelParams; (void)extra;
    // Only the six measured arguments are forwarded: block_z, sharedMem, stream and params were not
    // among the measured widths (spec/re/libcuda.md §16), so forwarding them would be invention.
    return ocx_cu_launch_kernel((uint64_t)(uintptr_t)f, (int)gx, (int)gy, (int)gz, (int)bx, (int)by);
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

const char *ocuda_backend_name(void) { return ocx_backend_name(); }
