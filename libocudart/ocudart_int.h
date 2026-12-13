// Internal types shared by ocudart.c and ocudart_graph.c. Not installed, not public:
// a caller sees cudaStream_t as void*, exactly as libcudart presents it.
#ifndef OCUDART_INT_H
#define OCUDART_INT_H

#include <stddef.h>
#include <stdint.h>

#define STR_MAGIC 0x4f435354u
#define GRF_MAGIC 0x4f434752u
#define GEX_MAGIC 0x4f434758u

// A kernel launch can be captured directly only if its argument list can be copied.
// libcudart resolves parameter sizes from the module's metadata; we have no such
// table here, so capture copies at most OC_MAX_ARGS values of at most 8 bytes each
// and REFUSES anything wider rather than replaying garbage pointers.
#define OC_MAX_ARGS 16

enum oc_node_kind { OC_NODE_COPY = 0, OC_NODE_MEMSET = 1, OC_NODE_KERNEL = 2 };

struct oc_node {
    int kind;
    void *dst;
    void *src;
    size_t bytes;
    int ival;                    // memset value, or memcpy direction
    const void *func;            // kernel
    unsigned gx, gy, gz, bx, by, bz;
    size_t shared;
    int nargs;
    unsigned long long argval[OC_MAX_ARGS];
};

struct oc_graph {
    uint32_t magic;
    int nnodes;
    int cap;
    struct oc_node *nodes;
};

struct oc_stream {
    uint32_t magic;
    unsigned flags;
    int capturing;
    struct oc_graph *capture;
};

// Capture hooks (ocudart_graph.c). Each returns 1 when the operation was captured,
// 0 when the caller should execute it normally, or -1 on a capture error.
int oc_capture_copy(void *stream, void *dst, const void *src, size_t bytes, int kind);
int oc_capture_memset(void *stream, void *dst, int value, size_t bytes);
int oc_capture_kernel(void *stream, const void *func, unsigned gx, unsigned gy, unsigned gz,
                      unsigned bx, unsigned by, unsigned bz, void **args, size_t shared);
void oc_replay(const struct oc_graph *g);

#endif
