/* opencuda_escape.h — the userspace side of the OpenCUDA kernel-driver escape.
 *
 * This mirrors the parameter block defined in nvdriver's kernel-open/nvidia/rmapi_node.c
 * (spec/re/nvdriver-patch/opencuda-escape.patch). It exists so our driver API can talk to an OPEN
 * kernel driver instead of libcuda.so, which is the blocker named in OPEN-CUDA-COMPLETE.md step 4.
 *
 * Why a mirrored struct and not a shared header: the kernel side is Rust/C in another repository. A
 * mirror that is ASSERTED at build time (opencuda_escape_test.c) is safer than trusting two copies to
 * stay in step — the assertion fails the build the moment either side moves.
 *
 * Layout rules here are hard: fixed-width types, no bitfields, no padding surprises. This crosses a
 * user/kernel boundary.
 */
#ifndef OPENCUDA_ESCAPE_H
#define OPENCUDA_ESCAPE_H

#include <stdint.h>
#include <stddef.h>

#define NV_RS_ESC_OPENCUDA     0xda
#define NV_RS_OPENCUDA_MAGIC   0x4143554fu   /* "OUCA" */
#define NV_RS_OPENCUDA_VERSION 1u
#define NV_RS_OPENCUDA_MAX_CMDS (1u << 20)

/* flags */
#define NV_RS_OPENCUDA_ISA_OTX 0x1u   /* command words came from .otx */

typedef struct nv_rs_opencuda_submit {
    uint32_t magic;
    uint32_t version;
    uint64_t commands;      /* user pointer to command words */
    uint32_t commands_len;  /* bytes */
    uint32_t flags;
    uint32_t status;        /* out */
    uint32_t reserved;
} nv_rs_opencuda_submit_t;

/* Expected size, asserted in opencuda_escape_test.c so a layout change is a build failure. */
#define NV_RS_OPENCUDA_SUBMIT_SIZE 32u

#endif
