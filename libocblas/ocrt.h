// ocrt.h — OpenCUDA runtime ABI for host code.
//
// This header includes NOTHING from NVIDIA. No <cuda_runtime.h>, no <cublas_v2.h>.
// Device code needs no header at all: __global__, threadIdx and friends are
// compiler builtins, not library types.
//
// Everything here is implemented by ocrt.c on top of libopen_furylibcuda.so —
// our own clean-room runtime — so a program built against this header links
// against exactly one shared object, and that object is ours.
//
// Kernel launch replaces the `<<<grid, block>>>` syntax, which is an nvcc
// extension that expands into NVIDIA runtime calls. Here the PTX module is loaded
// explicitly and launched through oc_run().
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- device memory -------------------------------------------------------
// Device addresses are opaque 64-bit values, not host pointers: dereferencing one
// on the CPU is a bug, and the type makes that visible.
typedef uint64_t oc_devptr;

// Q4_K matvec, two contracts (spec/oc-0023):
//   oc_q4k_matvec        exact float decode, ~61 GB/s, bit-exact vs the CPU reference
//   oc_q4k_matvec_dp4a   q8_1 activations + __dp4a, ~414 GB/s, ~2e-4 relative error - what llama.cpp does
int  oc_q4k_matvec(uint64_t W, uint64_t x, uint64_t y, int rows, int nb, int threads);
int  oc_q8_1_quantize(uint64_t x, uint64_t xq, int nblocks);
int  oc_q4k_matvec_dp4a(uint64_t W, uint64_t xq, uint64_t y, int rows, int nb);
int  oc_init(void);
int  oc_device_count(int *out);
int  oc_device_total_mem(size_t *out, int dev);
int  oc_device_name(char *name, int len, int dev);
int  oc_mem_info(size_t *freeb, size_t *total);
int  oc_devattr(int attr, int dev, int *out);
int  oc_set_profile(int major, int minor, int sm, long long total_mem,
                    int shared_per_block, int warp_size, int max_threads_per_block);                                    // 0 on success
int  oc_alloc(oc_devptr *out, size_t bytes);
int  oc_free(oc_devptr p);
int  oc_h2d(oc_devptr dst, const void *src, size_t bytes);
int  oc_d2h(void *dst, oc_devptr src, size_t bytes);
int  oc_memset(oc_devptr dst, int byte, size_t bytes);
int  oc_d2d(oc_devptr dst, oc_devptr src, size_t bytes);

// ---- pinned host memory --------------------------------------------------
// Page-locked host memory via cuMemHostAlloc. cudaHostAlloc returning malloc'd
// memory would make cudaHostGetDevicePointer impossible to answer honestly.
int  oc_host_alloc(void **host, size_t bytes, unsigned flags);
int  oc_host_free(void *host);
int  oc_host_devptr(void **dev, void *host, unsigned flags);
int  oc_sync(void);

// ---- modules and launch --------------------------------------------------
typedef struct oc_module oc_module;

// Load PTX. The bytes must be NUL-terminated (the driver API requires it); the
// embedder adds the terminator, so callers pass the length excluding it.
oc_module *oc_module_load(const char *ptx, size_t len);
void      *oc_module_fn(oc_module *m, const char *kernel_name);

// 1-D convenience for the common case.
int oc_run(void *fn, unsigned grid, unsigned block, unsigned shared, void **args);

// Full 3-D form. A tiled GEMM addresses rows with blockIdx.y, so a 1-D-only API
// cannot express it — the grid must be passed through rather than flattened.
int oc_run3(void *fn, unsigned gx, unsigned gy, unsigned gz,
            unsigned bx, unsigned by, unsigned bz, unsigned shared, void **args);

// ---- timing --------------------------------------------------------------
// Device-side timing. This was a stated limit for one turn ("our events are host wall time"), and it is now fixed:
// a cuEvent pair is recorded IN THE STREAM around the launches, so the figure is device elapsed time and the host
// side of the launch is not inside it. oc_ev_available() returns 0 when the driver in use does not supply the
// entry points, and every caller must then say so rather than silently falling back to the host clock.
int    oc_ev_available(void);
int    oc_ev_start(void);
int    oc_ev_stop(void);        /* records, synchronises, computes elapsed */
double oc_ev_ms(void);          /* device milliseconds of the last start/stop pair; <0 if unavailable */

// Monotonic host clock. Replaces cudaEvent, which is only a GPU-side stopwatch
// around work the host already knows it submitted.
double oc_now_ms(void);

// ---- diagnostics ---------------------------------------------------------
const char *oc_last_error(void);
void        oc_clear_error(void);   // forget a handled error (e.g. an optional symbol)

#ifdef __cplusplus
}
#endif
