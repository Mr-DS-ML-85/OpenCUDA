// q8_1 quantiser: our .otx kernel vs a host reference, compared BYTE FOR BYTE over the whole struct.
// The decode path depends on these bytes exactly, so an approximate comparison would be meaningless.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "ocrt.h"
#include "ocquant.h"
int oc_q8_1_quantize(uint64_t x, uint64_t xq, int nblocks);

int main(int argc, char **argv) {
    if (argc < 2) { printf("usage: %s <ptx> [nblocks]\n", argv[0]); return 1; }
    if (oc_init()) { printf("init: %s\n", oc_last_error()); return 1; }
    const int nb = (argc > 2) ? atoi(argv[2]) : 512;
    const int n  = nb * OC_QK_K;               // 32 float per q8_1 block

    float *h = calloc(n, 4);
    unsigned seed = 12345u;
    for (int i = 0; i < n; i++) {
        seed = seed * 1664525u + 1013904223u;
        h[i] = ((float)(int)(seed >> 8) / 16777216.0f - 0.5f) * (float)(1 + (i % 97));
    }
    // include some zeros and exact ties: amax == 0 is the branch the quantiser takes to avoid 0/0
    for (int i = 0; i < 32 && i < n; i++) h[i] = 0.0f;

    oc_devptr dx, dref, dotx;
    if (oc_alloc(&dx, (size_t)n * 4) || oc_alloc(&dref, (size_t)nb * 40) || oc_alloc(&dotx, (size_t)nb * 40)) {
        printf("alloc: %s\n", oc_last_error()); return 1;
    }
    oc_h2d(dx, h, (size_t)n * 4);
    oc_memset(dref, 0xAA, (size_t)nb * 40);
    oc_memset(dotx, 0xAA, (size_t)nb * 40);

    // Reference: the same arithmetic in C on the host. Independent of the kernel and of any NVIDIA toolchain.
    oc_q8_1 *href = calloc((size_t)nb, sizeof(oc_q8_1));
    for (int bi = 0; bi < nb; bi++) {
        const float *xb = h + 32 * bi;
        float amax = 0.f;
        for (int i = 0; i < 32; i++) if (fabsf(xb[i]) > amax) amax = fabsf(xb[i]);
        const float d = amax / 127.0f;
        int sum = 0;
        for (int i = 0; i < 32; i++) {
            const int qv = d > 0.f ? (int)lrintf(xb[i] / d) : 0;
            ((int8_t *)href[bi].qs)[i] = (int8_t)qv;
            sum += qv;
        }
        href[bi].d = d; href[bi].s = sum;
    }
    oc_h2d(dref, href, (size_t)nb * 40);

    FILE *f = fopen(argv[1], "rb");
    if (!f) { printf("open %s failed\n", argv[1]); return 1; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    char *ptx = malloc((size_t)sz + 1);
    if (fread(ptx, 1, (size_t)sz, f) != (size_t)sz) return 1;
    ptx[sz] = 0; fclose(f);
    oc_module *m = oc_module_load(ptx, (size_t)sz);
    if (!m) { printf("module load: %s\n", oc_last_error()); return 1; }
    void *fn = oc_module_fn(m, "oc_q8_1_quantize_otx");
    if (!fn) { printf("entry missing\n"); return 1; }
    int nbi = nb;
    void *args[] = { &dx, &dotx, &nbi };
    if (oc_run(fn, (unsigned)nb, 32u, 0, args)) { printf("run: %s\n", oc_last_error()); return 1; }
    if (oc_sync()) { printf("sync: %s\n", oc_last_error()); return 1; }

    unsigned char *a = malloc((size_t)nb * 40), *b = malloc((size_t)nb * 40);
    if (oc_d2h(a, dref, (size_t)nb * 40)) { printf("d2h ref: %s\n", oc_last_error()); return 1; }
    if (oc_d2h(b, dotx, (size_t)nb * 40)) { printf("d2h otx: %s\n", oc_last_error()); return 1; }

    // Guard against comparing two unwritten buffers: the REFERENCE must be real.
    double mag = 0;
    for (int i = 0; i < nb; i++) mag += fabs(((const oc_q8_1 *)a)[i].d);
    if (mag < 1e-6) { printf("REFUSED: reference quantiser produced no scales\n"); return 2; }
    // and show the first difference in full, because "N bytes differ" hides which field is wrong
    for (int i = 0; i < nb; i++) {
        if (memcmp(a + i * 40, b + i * 40, 40) != 0) {
            printf("  first differing block %d\n", i);
            printf("   ref:"); for (int k = 0; k < 40; k++) printf(" %02x", (unsigned char)a[i*40+k]); printf("\n");
            printf("   otx:"); for (int k = 0; k < 40; k++) printf(" %02x", (unsigned char)b[i*40+k]); printf("\n");
            break;
        }
    }

    int bad_bytes = 0, bad_blocks = 0;
    for (int i = 0; i < nb; i++) {
        if (memcmp(a + i * 40, b + i * 40, 40) != 0) {
            bad_blocks++;
            for (int k = 0; k < 40; k++) if (a[i * 40 + k] != b[i * 40 + k]) bad_bytes++;
        }
    }
    const oc_q8_1 *r = (const oc_q8_1 *)a, *o = (const oc_q8_1 *)b;
    printf("  blocks=%d  block0: cpu d=%.8f s=%d qs[0]=0x%08x | otx d=%.8f s=%d qs[0]=0x%08x\n",
           nb, r[0].d, r[0].s, r[0].qs[0], o[0].d, o[0].s, o[0].qs[0]);
    printf("  %d of %d blocks differ, %d of %d bytes\n", bad_blocks, nb, bad_bytes, nb * 40);
    printf("%s\n", bad_blocks == 0 ? "PASS: quantiser is byte-identical to the CPU reference" : "FAIL");
    return bad_blocks != 0;
}
