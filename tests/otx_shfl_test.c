// shfl.down in .otx: a warp reduction with no shared memory and no barriers.
// Expected value for warp W = sum of its own lanes 32W..32W+31 = 1024*W + 496.
#include <stdio.h>
#include <stdlib.h>
#include "ocrt.h"
int main(int argc, char **argv) {
    if (argc < 2) { printf("usage: %s <ptx>\n", argv[0]); return 1; }
    if (oc_init()) { printf("init: %s\n", oc_last_error()); return 1; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { printf("open %s failed\n", argv[1]); return 1; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *ptx = malloc((size_t)n + 1);
    if (fread(ptx, 1, (size_t)n, f) != (size_t)n) return 1;
    ptx[n] = 0; fclose(f);
    oc_module *m = oc_module_load(ptx, (size_t)n);
    if (!m) { printf("module load: %s\n", oc_last_error()); return 1; }
    void *fn = oc_module_fn(m, "shfl_test");
    if (!fn) { printf("entry missing\n"); return 1; }
    oc_devptr d, junk;
    if (oc_alloc(&d, 256) || oc_alloc(&junk, 256)) { printf("alloc: %s\n", oc_last_error()); return 1; }
    oc_memset(d, 0, 256);
    unsigned nw = 8;
    void *args[] = { &junk, &d, &nw };
    if (oc_run(fn, 1u, 256u, 0, args)) { printf("run: %s\n", oc_last_error()); return 1; }
    if (oc_sync()) { printf("sync: %s\n", oc_last_error()); return 1; }
    float h[8] = {0};
    if (oc_d2h(h, d, 32)) { printf("d2h: %s\n", oc_last_error()); return 1; }
    int bad = 0;
    for (int w = 0; w < 8; w++) {
        const float want = (float)(1024 * w + 496);
        if (h[w] != want) { bad++; printf("  warp%d = %f (expect %f)\n", w, h[w], want); }
    }
    printf("%s\n", bad == 0 ? "PASS: 8 warps reduced 0..31 (per warp) with shfl only, no shared memory"
                            : "FAIL");
    return bad != 0;
}
