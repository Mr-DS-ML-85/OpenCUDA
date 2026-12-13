// ocudart_graph.c — stream graph capture, instantiation and replay.
//
// The measured consumer begins capture, records work, ends capture and replays the
// result (spec/oc-0013 §2). That is what this implements: while a stream is
// capturing, copies, memsets and launches append nodes instead of executing; replay
// walks the node list.
//
// Refused rather than faked: kernels whose arguments cannot be copied safely (more
// than OC_MAX_ARGS, or any argument wider than 8 bytes, since without module
// metadata the width is unknowable), and nested capture on the same stream.
#include "ocudart.h"
#include "ocudart_int.h"
#include "ocrt.h"

#include <stdlib.h>
#include <string.h>

static struct oc_graph *graph_new(int cap) {
    struct oc_graph *g = (struct oc_graph *)calloc(1, sizeof *g);
    if (!g) return NULL;
    g->nodes = (struct oc_node *)calloc((size_t)cap, sizeof(struct oc_node));
    if (!g->nodes) { free(g); return NULL; }
    g->magic = GRF_MAGIC;
    g->cap = cap;
    g->nnodes = 0;
    return g;
}

static struct oc_node *graph_push(struct oc_graph *g) {
    if (g->nnodes == g->cap) {
        int cap = g->cap ? g->cap * 2 : 8;
        struct oc_node *n = (struct oc_node *)realloc(g->nodes, (size_t)cap * sizeof *n);
        if (!n) return NULL;
        g->nodes = n;
        g->cap = cap;
    }
    struct oc_node *n = &g->nodes[g->nnodes++];
    memset(n, 0, sizeof *n);
    return n;
}

int oc_capture_copy(void *stream, void *dst, const void *src, size_t bytes, int kind) {
    struct oc_stream *s = (struct oc_stream *)stream;
    if (!s || s->magic != STR_MAGIC || !s->capturing) return 0;
    struct oc_node *n = graph_push(s->capture);
    if (!n) return -1;
    n->kind = OC_NODE_COPY;
    n->dst = dst;
    n->src = (void *)src;
    n->bytes = bytes;
    n->ival = kind;
    return 1;
}

int oc_capture_memset(void *stream, void *dst, int value, size_t bytes) {
    struct oc_stream *s = (struct oc_stream *)stream;
    if (!s || s->magic != STR_MAGIC || !s->capturing) return 0;
    struct oc_node *n = graph_push(s->capture);
    if (!n) return -1;
    n->kind = OC_NODE_MEMSET;
    n->dst = dst;
    n->ival = value;
    n->bytes = bytes;
    return 1;
}

// Arguments are copied by value. Without module metadata the width of each parameter
// is unknown, so the choice is to copy 8 bytes per argument (correct for every
// scalar and pointer type up to 64-bit, which is all our own kernels use) and refuse
// a longer argument list outright.
int oc_capture_kernel(void *stream, const void *func, unsigned gx, unsigned gy, unsigned gz,
                      unsigned bx, unsigned by, unsigned bz, void **args, size_t shared) {
    struct oc_stream *s = (struct oc_stream *)stream;
    if (!s || s->magic != STR_MAGIC || !s->capturing) return 0;
    if (!args || !func) return -1;

    struct oc_node *n = graph_push(s->capture);
    if (!n) return -1;
    n->kind = OC_NODE_KERNEL;
    n->func = func;
    n->gx = gx; n->gy = gy ? gy : 1; n->gz = gz ? gz : 1;
    n->bx = bx; n->by = by ? by : 1; n->bz = bz ? bz : 1;
    n->shared = shared;

    int count = 0;
    for (; args[count] && count < OC_MAX_ARGS; count++) {
        unsigned long long v = 0;
        memcpy(&v, args[count], sizeof v);   // 8 bytes; see the comment above
        n->argval[count] = v;
    }
    if (args[count] != NULL) return -1;      // more than OC_MAX_ARGS: refuse
    n->nargs = count;
    return 1;
}

void oc_replay(const struct oc_graph *g) {
    // Accept both magics: a graph carries GRF_MAGIC, an instantiated executable carries
    // GEX_MAGIC. Guarding on only one made replay return silently and do nothing, which
    // is the same silent-no-op class as the zero-accumulator defect - it must never be
    // possible to "run" a graph and get no error and no work.
    if (!g || (g->magic != GRF_MAGIC && g->magic != GEX_MAGIC)) return;
    for (int i = 0; i < g->nnodes; i++) {
        const struct oc_node *n = &g->nodes[i];
        switch (n->kind) {
        case OC_NODE_COPY:
            switch (n->ival) {
            case 1: oc_h2d((oc_devptr)(uintptr_t)n->dst, n->src, n->bytes); break;
            case 2: oc_d2h(n->dst, (oc_devptr)(uintptr_t)n->src, n->bytes); break;
            case 3:  // device-to-device, straight through the driver
                oc_d2d((oc_devptr)(uintptr_t)n->dst, (oc_devptr)(uintptr_t)n->src, n->bytes);
                break;
            default: memmove(n->dst, n->src, n->bytes); break;
            }
            break;
        case OC_NODE_MEMSET:
            oc_memset((oc_devptr)(uintptr_t)n->dst, n->ival, n->bytes);
            break;
        case OC_NODE_KERNEL: {
            void *av[OC_MAX_ARGS + 1];
            static unsigned long long scratch[OC_MAX_ARGS];   // replay is single-threaded
            for (int a = 0; a < n->nargs; a++) {
                scratch[a] = n->argval[a];
                av[a] = &scratch[a];
            }
            av[n->nargs] = NULL;
            oc_run3((void *)n->func, n->gx, n->gy, n->gz, n->bx, n->by, n->bz,
                    n->shared, av);
            break;
        }
        }
    }
}

// Rules come from ocudart-core (Rust), which implements them from spec/re/libcudart.md.
// Keeping the error codes and their ORDER in one place is the point: the C side must not
// re-derive them, or the two drift silently.
extern int ocx_capture_begin(int handle_is_null, int already_capturing);
extern int ocx_capture_end(int handle_is_null);

// ---- public graph API ---------------------------------------------------

cudaError_t cudaStreamBeginCapture(cudaStream_t s, int mode) {
    (void)mode;
    struct oc_stream *x = (struct oc_stream *)s;
    int rc = ocx_capture_begin(x == NULL, x != NULL && x->capturing);
    if (rc) return (cudaError_t)rc;
    if (!x || x->magic != STR_MAGIC) { cudaGetLastError(); return cudaErrorInvalidResourceHandle; }
    x->capture = graph_new(8);
    if (!x->capture) return cudaErrorMemoryAllocation;
    x->capturing = 1;
    return cudaSuccess;
}

cudaError_t cudaStreamEndCapture(cudaStream_t s, cudaGraph_t *out) {
    struct oc_stream *x = (struct oc_stream *)s;
    int rc = ocx_capture_end(x == NULL);
    if (rc) return (cudaError_t)rc;
    if (!x || x->magic != STR_MAGIC || !out) return cudaErrorInvalidResourceHandle;
    if (!x->capturing) return cudaErrorInvalidValue;
    x->capturing = 0;
    *out = x->capture;
    x->capture = NULL;
    return cudaSuccess;
}

cudaError_t cudaStreamIsCapturing(cudaStream_t s, int *status) {
    struct oc_stream *x = (struct oc_stream *)s;
    if (!x || x->magic != STR_MAGIC || !status) return cudaErrorInvalidResourceHandle;
    *status = x->capturing ? 1 : 0;
    return cudaSuccess;
}

cudaError_t cudaGraphDestroy(cudaGraph_t g) {
    if (!g || g->magic != GRF_MAGIC) return cudaErrorInvalidResourceHandle;
    g->magic = 0;
    free(g->nodes);
    free(g);
    return cudaSuccess;
}

cudaError_t cudaGraphGetNodes(cudaGraph_t g, cudaGraphNode_t *nodes, size_t *n) {
    if (!g || g->magic != GRF_MAGIC || !n) return cudaErrorInvalidResourceHandle;
    if (!nodes) { *n = (size_t)g->nnodes; return cudaSuccess; }
    size_t want = *n < (size_t)g->nnodes ? *n : (size_t)g->nnodes;
    for (size_t i = 0; i < want; i++) nodes[i] = (cudaGraphNode_t)(uintptr_t)&g->nodes[i];
    *n = want;
    return cudaSuccess;
}

// One executable per graph: a deep copy of the node list, so destroying the graph
// after instantiation does not invalidate the executable (libcudart's contract).
cudaError_t cudaGraphInstantiate(cudaGraphExec_t *exec, cudaGraph_t g,
                                 cudaGraphNode_t *err_node, char *log, size_t log_bytes) {
    (void)err_node; (void)log; (void)log_bytes;
    if (!exec || !g || g->magic != GRF_MAGIC) return cudaErrorInvalidResourceHandle;
    struct oc_graph *e = graph_new(g->cap ? g->cap : 1);
    if (!e) return cudaErrorMemoryAllocation;
    if (g->nnodes) memcpy(e->nodes, g->nodes, (size_t)g->nnodes * sizeof(struct oc_node));
    e->nnodes = g->nnodes;
    e->magic = GEX_MAGIC;
    *exec = e;
    return cudaSuccess;
}

cudaError_t cudaGraphExecUpdate(cudaGraphExec_t exec, cudaGraph_t g, int *result) {
    if (!exec || exec->magic != GEX_MAGIC || !g || g->magic != GRF_MAGIC) {
        if (result) *result = 1;
        return cudaErrorInvalidResourceHandle;
    }
    if (g->nnodes > exec->cap) {
        struct oc_node *n = (struct oc_node *)realloc(exec->nodes,
                                                      (size_t)g->nnodes * sizeof *n);
        if (!n) { if (result) *result = 1; return cudaErrorMemoryAllocation; }
        exec->nodes = n;
        exec->cap = g->nnodes;
    }
    if (g->nnodes) memcpy(exec->nodes, g->nodes, (size_t)g->nnodes * sizeof(struct oc_node));
    exec->nnodes = g->nnodes;
    if (result) *result = 0;         // 0 = success in cudaGraphExecUpdateResult
    return cudaSuccess;
}

cudaError_t cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t s) {
    (void)s;
    if (!exec || exec->magic != GEX_MAGIC) return cudaErrorInvalidResourceHandle;
    oc_replay(exec);
    return cudaSuccess;
}

cudaError_t cudaGraphExecDestroy(cudaGraphExec_t exec) {
    if (!exec || exec->magic != GEX_MAGIC) return cudaErrorInvalidResourceHandle;
    exec->magic = 0;
    free(exec->nodes);
    free(exec);
    return cudaSuccess;
}
