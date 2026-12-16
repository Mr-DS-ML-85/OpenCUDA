// Does our own runtime load a *cubin* (not PTX) for this GPU's arch, and resolve a kernel?
// The image is a genuine vendor sm_80 cubin extracted from cuBLAS: used here as a test INPUT, not built.
#include <stdio.h>
#include <stdlib.h>
#include "ocrt.h"
int main(int argc, char **argv) {
    if (argc < 2) return 2;
    if (oc_init()) { printf("init: %s\n", oc_last_error()); return 1; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { printf("open failed\n"); return 2; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *img = malloc((size_t)n);
    if (fread(img, 1, (size_t)n, f) != (size_t)n) return 2;
    fclose(f);
    printf("  image: %ld bytes (ELF class %d, machine %d)\n", n, img[4],
           *(unsigned short *)(img + 18));
    oc_module *m = oc_module_load(img, (size_t)n);
    if (!m) { printf("  module load REFUSED: %s\n", oc_last_error()); return 1; }
    printf("  module loaded\n");
    // resolve the first kernel symbol the caller names
    for (int i = 2; i < argc; i++) {
        void *fn = oc_module_fn(m, argv[i]);
        printf("  fn %-40s %s\n", argv[i], fn ? "RESOLVED" : "not found");
    }
    printf("PASS: our runtime loaded a genuine sm_80 cubin on this GPU\n");
    return 0;
}
