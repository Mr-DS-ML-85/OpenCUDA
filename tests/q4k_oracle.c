// BLACK-BOX ORACLE ONLY — never shipped, never linked into libocblas.
// Reads the same block bytes and dequantises them with the reference
// implementation, so our decoder's claim can be falsified.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "ggml-quants.h"

// ggml-quants.c references a handful of symbols that live in ggml.c (20k lines we
// have no reason to compile). Only validation/error paths touch these, so the oracle
// stubs them. This keeps the oracle at one file plus the vendor's quants module.
void ggml_abort(const char *file, int line, const char *fmt, ...) {
    (void)file; (void)line; (void)fmt;
    fprintf(stderr, "ggml_abort called by oracle stub\n");
    exit(3);
}
size_t ggml_row_size(enum ggml_type type, int64_t ne) { (void)type; return (size_t)ne; }
size_t ggml_type_size(enum ggml_type type) { (void)type; return 1; }
const char *ggml_type_name(enum ggml_type type) { (void)type; return "stub"; }

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "/tmp/q4k_block.bin";
    FILE *f = fopen(path, "rb");
    if (!f) { perror("open block file"); return 2; }
    block_q4_K b; float y[QK_K];
    while (fread(&b, sizeof b, 1, f) == 1) {
        dequantize_row_q4_K(&b, y, QK_K);
        for (int i = 0; i < QK_K; i++) {
            uint32_t u; memcpy(&u, &y[i], 4); printf("%08x\n", u);
        }
    }
    fclose(f);
    return 0;
}
