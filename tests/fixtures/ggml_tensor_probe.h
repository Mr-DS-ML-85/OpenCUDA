/* The fields of ggml_tensor this frontend can represent, copied from ggml.h with the macros expanded, plus the
 * offsets a real C compiler computes for them. The comparison in tests/struct_layout_test.sh is the gate: a guessed
 * offset compiles cleanly and reads the wrong number. */
#include <stddef.h>
#include <stdio.h>
#include <stdint.h>

#define GGML_MAX_DIMS 4
#define GGML_MAX_OP_PARAMS 64
#define GGML_MAX_SRC 10
#define GGML_MAX_NAME 64

struct ggml_tensor;

struct ggml_tensor {
    enum { GGML_TYPE_F32_, GGML_TYPE_COUNT_ } type;
    struct ggml_backend_buffer * buffer;
    int64_t ne[GGML_MAX_DIMS];
    size_t  nb[GGML_MAX_DIMS];
    enum { GGML_OP_NONE_ } op;
    int32_t op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];
    int32_t flags;
    struct ggml_tensor * src[GGML_MAX_SRC];
    struct ggml_tensor * view_src;
    size_t               view_offs;
    void * data;
    char name[GGML_MAX_NAME];
    void * extra;
};
