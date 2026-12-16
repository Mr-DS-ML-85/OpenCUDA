// Same sequence as the failing test, step by step, with a DtoH after each stage.
#include <stdio.h>
#include <stdlib.h>
#include "ocrt.h"
#include "ocquant.h"
int oc_q8_1_quantize(uint64_t x, uint64_t xq, int nblocks);
int oc_q4k_matvec_dp4a(uint64_t W, uint64_t xq, uint64_t y, int rows, int nb);
int oc_q4k_matvec(uint64_t W, uint64_t x, uint64_t y, int rows, int nb, int threads);
static int chk(const char *what, oc_devptr y, float *h) {
    int rc = oc_d2h(h, y, 16384);
    printf("  after %-22s d2h 16KB rc=%d%s\n", what, rc, rc ? "  <-- FAIL" : "");
    return rc;
}
int main(void){
    if (oc_init()) { printf("init: %s\n", oc_last_error()); return 1; }
    const int rows = 4096, nb = 16, cols = nb * OC_QK_K;
    oc_q4k_block *hW = calloc((size_t)rows * nb, sizeof(oc_q4k_block));
    for (size_t i = 0; i < (size_t)rows * nb; i++) {
        hW[i].d = 0x2c00; hW[i].dmin = 0x2400;
        for (int j = 0; j < 128; j++) hW[i].qs[j] = (uint8_t)((i + j * 13) & 0xFF);
    }
    float *x = calloc(cols, 4);
    oc_devptr dW, dx, dxq, y1, y2; float *h = malloc(16384);
    oc_alloc(&dW, (size_t)rows * nb * 144); oc_alloc(&dx, cols * 4);
    oc_alloc(&dxq, (size_t)(cols / 32) * 40); oc_alloc(&y1, 16384); oc_alloc(&y2, 16384);
    oc_h2d(dW, hW, (size_t)rows * nb * 144); oc_h2d(dx, x, cols * 4);
    chk("allocations", y1, h);
    if (oc_q8_1_quantize(dx, dxq, cols / 32)) printf("  quantize: %s\n", oc_last_error());
    chk("q8_1 quantize", y1, h);
    if (oc_q4k_matvec_dp4a(dW, dxq, y1, rows, nb)) printf("  dp4a: %s\n", oc_last_error());
    chk("dp4a matvec", y1, h);
    if (oc_q4k_matvec(dW, dx, y2, rows, nb, 256)) printf("  exact: %s\n", oc_last_error());
    chk("exact matvec", y2, h);
    // now the .otx kernel, loaded through ocrt exactly as the failing test does
    FILE *f = fopen("/tmp/q4k_nored.ptx", "rb");
    if (!f) { printf("  no .otx ptx\n"); return 0; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *ptx = malloc((size_t)n + 1);
    if (fread(ptx, 1, (size_t)n, f) != (size_t)n) return 1;
    ptx[n] = 0; fclose(f);
    oc_module *m = oc_module_load(ptx, (size_t)n);
    if (!m) { printf("  module load: %s\n", oc_last_error()); return 0; }
    void *fn = oc_module_fn(m, "oc_q4k_matvec_otx");
    int ri = rows, nbi = nb;
    void *args[] = { &dW, &dxq, &y2, &ri, &nbi };
    chk("module load", y1, h);
    // one row first: if the corruption is row-dependent it is an index bug, if not it is structural
    int one = 1;
    void *args1[] = { &dW, &dxq, &y2, &one, &nbi };
    printf("  otx launch rows=1 rc=%d\n", oc_run(fn, 1u, 128u, 0, args1));
    chk("otx launch rows=1", y2, h);
    oc_devptr y4; oc_alloc(&y4, 16384); oc_memset(y4, 0, 16384);
    chk("fresh alloc after rows=1", y4, h);
    printf("  otx launch rc=%d (%s)\n", oc_run(fn, (unsigned)rows, 128u, 0, args), oc_last_error());
    chk("otx launch", y2, h);
    oc_sync();
    chk("otx launch + sync", y2, h);
    oc_devptr y3; oc_alloc(&y3, 16384);
    chk("a NEW allocation", y3, h);
    return 0;
}
