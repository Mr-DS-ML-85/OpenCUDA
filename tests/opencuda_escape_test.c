// Layout assertion for the OpenCUDA kernel escape parameter block.
//
// The same struct appears in two repositories: our userspace header and nvdriver's
// kernel-open/nvidia/rmapi_node.c. If they drift, ioctl() silently misreads fields, so the size and
// every offset are asserted here rather than assumed.
#include <stdio.h>
#include <stddef.h>
#include "../libocuda/opencuda_escape.h"

static int fails = 0;
#define CK(expr, want) do { if ((expr) != (want)) { \
    printf("  FAIL %s = %zu, want %zu\n", #expr, (size_t)(expr), (size_t)(want)); fails++; } \
    else printf("  ok   %-46s %zu\n", #expr, (size_t)(expr)); } while (0)

int main(void) {
    CK(sizeof(nv_rs_opencuda_submit_t), NV_RS_OPENCUDA_SUBMIT_SIZE);
    CK(offsetof(nv_rs_opencuda_submit_t, magic), 0);
    CK(offsetof(nv_rs_opencuda_submit_t, version), 4);
    CK(offsetof(nv_rs_opencuda_submit_t, commands), 8);
    CK(offsetof(nv_rs_opencuda_submit_t, commands_len), 16);
    CK(offsetof(nv_rs_opencuda_submit_t, flags), 20);
    CK(offsetof(nv_rs_opencuda_submit_t, status), 24);
    CK(offsetof(nv_rs_opencuda_submit_t, reserved), 28);
    CK(NV_RS_ESC_OPENCUDA, 0xda);
    CK(NV_RS_OPENCUDA_MAGIC, 0x4143554fu);
    // 0xda must not collide with any escape nvdriver already uses (0x52, 0xc9, 0xce, 0xcf, 0xd5, 0xd8, 0xd9).
    int used[] = {0x52, 0xc9, 0xce, 0xcf, 0xd5, 0xd8, 0xd9};
    int clash = 0;
    for (unsigned i = 0; i < sizeof used / sizeof used[0]; i++) if (used[i] == NV_RS_ESC_OPENCUDA) clash = 1;
    CK(clash, 0);
    printf("\n%s (%d failures)\n", fails ? "FAILED" : "PASS", fails);
    return fails ? 1 : 0;
}
