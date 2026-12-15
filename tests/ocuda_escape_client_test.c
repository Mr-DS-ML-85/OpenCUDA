// The 0xda escape protocol, exercised against a mock kernel — no GPU, no nvidia_rs.ko.
//
// This is the part of the open-driver path that can be proved today: exactly what we send, and how every
// conceivable reply is treated.
#include <stdio.h>
#include <string.h>
#include "../libocuda/opencuda_escape.h"

typedef int (*oc_ioctl_fn)(int fd, unsigned long request, void *arg);
typedef struct { uint32_t version, flags, max_commands, align; } ocuda_escape_caps;
extern int ocuda_escape_probe(oc_ioctl_fn fn, int fd, ocuda_escape_caps *out);
extern int ocuda_escape_submit(oc_ioctl_fn fn, int fd, unsigned long long commands, unsigned int len, unsigned int flags);

static int fails = 0;
static void ck(const char *w, int got, int want) {
    if (got != want) { printf("  FAIL %-46s got %d want %d\n", w, got, want); fails++; }
    else printf("  ok   %-46s %d\n", w, got);
}

/* ---- the mock kernel ---- */
static int g_mode;              /* 0 ok, 1 refuse ioctl, 2 bad magic, 3 bad version, 4 zero ceiling */
static nv_rs_opencuda_submit_t g_seen;   /* what we received */
static unsigned long g_req;

static int mock(int fd, unsigned long request, void *arg) {
    nv_rs_opencuda_submit_t *r = (nv_rs_opencuda_submit_t *)arg;
    (void)fd;
    g_seen = *r;
    g_req = request;
    switch (g_mode) {
        case 1: return -1;
        case 2: r->magic = 0xdeadbeef; return 0;
        case 3: r->version = 99; r->status = 0; r->commands_len = NV_RS_OPENCUDA_MAX_CMDS; return 0;
        case 4: r->version = NV_RS_OPENCUDA_VERSION; r->status = 0; r->commands_len = 0; return 0;
        default:
            r->version = NV_RS_OPENCUDA_VERSION;
            r->flags = NV_RS_OPENCUDA_ISA_OTX;
            r->commands_len = NV_RS_OPENCUDA_MAX_CMDS;   /* ceiling */
            r->reserved = 512;                            /* alignment */
            r->status = 0;
            return 0;
    }
}

int main(void) {
    ocuda_escape_caps caps;
    memset(&caps, 0, sizeof caps);

    printf("-- probe --\n");
    g_mode = 0;
    ck("probe succeeds on a patched driver", ocuda_escape_probe(mock, 3, &caps), 0);
    ck("  request was the OpenCUDA escape", (int)g_req, 0xda);
    ck("  magic sent", (int)g_seen.magic, (int)NV_RS_OPENCUDA_MAGIC);
    ck("  version sent", (int)g_seen.version, 1);
    ck("  probe carries no buffer", (int)g_seen.commands, 0);
    ck("  and no length", (int)g_seen.commands_len, 0);
    ck("  ceiling learned", (int)caps.max_commands, (int)NV_RS_OPENCUDA_MAX_CMDS);
    ck("  alignment learned", (int)caps.align, 512);
    ck("  isa flag understood", (int)caps.flags, (int)NV_RS_OPENCUDA_ISA_OTX);

    printf("\n-- every refusal is distinct --\n");
    g_mode = 1; ck("ioctl refused -> not supported", ocuda_escape_probe(mock, 3, &caps), -2);
    g_mode = 2; ck("answered by something else", ocuda_escape_probe(mock, 3, &caps), -3);
    g_mode = 3; ck("unknown wire version refused", ocuda_escape_probe(mock, 3, &caps), -5);
    g_mode = 4; ck("zero ceiling means 'cannot accept work'", ocuda_escape_probe(mock, 3, &caps), -6);
    ck("bad fd refused", ocuda_escape_probe(mock, -1, &caps), -1);

    printf("\n-- submit --\n");
    g_mode = 0;
    ck("submit accepted", ocuda_escape_submit(mock, 3, 0x1000, 512, NV_RS_OPENCUDA_ISA_OTX), 0);
    ck("  pointer sent intact", (int)(g_seen.commands == 0x1000), 1);
    ck("  length sent", (int)g_seen.commands_len, 512);
    ck("null pointer refused", ocuda_escape_submit(mock, 3, 0, 512, 0), -1);
    ck("zero length refused", ocuda_escape_submit(mock, 3, 0x1000, 0, 0), -1);
    ck("oversized refused", ocuda_escape_submit(mock, 3, 0x1000, NV_RS_OPENCUDA_MAX_CMDS + 1, 0), -1);

    printf("\n%s (%d failures)\n", fails ? "FAILED" : "PASS", fails);
    return fails ? 1 : 0;
}
