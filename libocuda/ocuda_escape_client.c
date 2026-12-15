/*
 * ocuda_escape_client.c — userspace client for the OpenCUDA escape (0xda) we patched into nvdriver.
 *
 * The point of this file is that the PROTOCOL is testable without a GPU and without nvidia_rs.ko loaded:
 * the ioctl call is injected, so a mock can stand in for the kernel and assert byte-for-byte what we
 * send and how we interpret every reply.
 *
 * Honesty rules encoded here:
 *   - a probe that is not answered is NOT "supported";
 *   - a version we do not recognise is refused, not assumed compatible;
 *   - submission returns the kernel's refusal instead of translating it into success.
 */
#include <string.h>
#include <stdint.h>
#include "opencuda_escape.h"

/* Injected so the protocol can be exercised without a kernel module. */
typedef int (*oc_ioctl_fn)(int fd, unsigned long request, void *arg);

/* What a successful probe told us. */
typedef struct {
    uint32_t version;
    uint32_t flags;
    uint32_t max_commands;
    uint32_t align;
} ocuda_escape_caps;

static void fill_probe(nv_rs_opencuda_submit_t *r) {
    memset(r, 0, sizeof *r);
    r->magic = NV_RS_OPENCUDA_MAGIC;
    r->version = NV_RS_OPENCUDA_VERSION;
    /* commands = 0 and commands_len = 0 is the probe: no buffer, nothing to submit. */
}

/* 0 = the open driver answered and is usable. */
int ocuda_escape_probe(oc_ioctl_fn fn, int fd, ocuda_escape_caps *out) {
    nv_rs_opencuda_submit_t r;
    if (!fn || fd < 0) return -1;

    fill_probe(&r);
    if (fn(fd, NV_RS_ESC_OPENCUDA, &r) != 0) return -2;   /* not an nvdriver, or not patched */
    if (r.magic != NV_RS_OPENCUDA_MAGIC) return -3;       /* answered by something else */
    if (r.status != 0) return -4;                         /* driver refused the probe */
    /* The kernel echoes the version it accepts. Anything but ours is refused: guessing compatibility
     * with an unknown wire version is how fields get misread. */
    if (r.version != NV_RS_OPENCUDA_VERSION) return -5;
    if (r.commands_len == 0) return -6;                   /* a ceiling of 0 means it cannot accept work */
    if (out) {
        out->version = r.version;
        out->flags = r.flags;
        out->max_commands = r.commands_len;   /* the ceiling travels in commands_len on a probe */
        out->align = r.reserved;              /* and the required alignment in reserved */
    }
    return 0;
}

/* 0 = the kernel took the submission, otherwise its refusal code. */
int ocuda_escape_submit(oc_ioctl_fn fn, int fd, uint64_t commands, uint32_t len, uint32_t flags) {
    nv_rs_opencuda_submit_t r;
    if (!fn || fd < 0 || commands == 0 || len == 0) return -1;
    if (len > NV_RS_OPENCUDA_MAX_CMDS) return -1;

    memset(&r, 0, sizeof r);
    r.magic = NV_RS_OPENCUDA_MAGIC;
    r.version = NV_RS_OPENCUDA_VERSION;
    r.commands = commands;
    r.commands_len = len;
    r.flags = flags;
    if (fn(fd, NV_RS_ESC_OPENCUDA, &r) != 0) return -2;
    /* status is the kernel's own word. A zero status means taken; anything else is passed up as-is
     * rather than being normalised, because the caller may want to know why. */
    return (int)r.status;
}
