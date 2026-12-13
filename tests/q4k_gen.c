// Deterministic block generator + OUR dequantisation (libocblas/ocquant.h).
// Writes raw block bytes to argv[1] and prints our float bits to stdout.
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include "ocquant.h"

static uint32_t s = 0x12345678u;
static uint32_t rnd(void) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "/tmp/q4k_block.bin";
    FILE *bf = fopen(path, "wb");
    if (!bf) { perror("open block file"); return 2; }
    oc_q4k_block b;
    for (int n = 0; n < 4; n++) {
        s = 0x12345678u + (uint32_t)n * 7919u;
        b.d    = (uint16_t)(0x3000 + (rnd() % 0x400));   // plausible f16 magnitudes
        b.dmin = (uint16_t)(0x2800 + (rnd() % 0x400));
        for (int i = 0; i < 12; i++) b.scales[i] = (uint8_t)(rnd() & 0xFF);
        for (int i = 0; i < 128; i++) b.qs[i] = (uint8_t)(rnd() & 0xFF);
        fwrite(&b, sizeof b, 1, bf);
        float y[OC_QK_K];
        oc_q4k_dequant(&b, y);
        for (int i = 0; i < OC_QK_K; i++) {
            uint32_t u; memcpy(&u, &y[i], 4); printf("%08x\n", u);
        }
    }
    fclose(bf);
    return 0;
}
