#!/usr/bin/env python3
"""Emit the q8_1 activation quantiser in our own .otx ISA.

This is the last kernel in the llama.cpp decode path that the library still took from an nvcc build:
oc_q8_1_quantize_kernel. With it ported, nothing in the shipped decode path needs the NVIDIA toolchain.

Mirrors the CUDA kernel exactly, including the ordering, so the output words can be compared byte for byte:
one warp per 32-element block, amax via an xor butterfly, d = amax/127, q = lrintf(v/d), four lanes' bytes
packed per word by shfl.idx, and the int sum of q written to `s`.

Usage: gen_q8_1_quantize_otx.py     (writes the .otx to stdout)
"""
import sys

P = []


def e(x):
    P.append("  " + x)


def prog():
    e("tid.x -> t")
    e("and.u32 t, 31 -> lane")
    e("ctaid.x -> b")
    e("cmp.ge b, nblocks -> p")
    e("branch.if p, eexit")

    # v = x[b*32 + lane]
    e("mul.u32 b, 32 -> t3")
    e("add.u32 t3, lane -> t3")
    e("mul.wide t3, 4 -> off")
    e("add.ptr X, off -> xp")
    e("load.f32 xp -> v")

    # amax over the warp: xor butterfly, so EVERY lane ends with the maximum (no broadcast step needed)
    e("abs.f32 v -> amax")
    e("shfl.xor amax, 16 -> ft"); e("max.f32 amax, ft -> amax")
    e("shfl.xor amax, 8 -> ft");  e("max.f32 amax, ft -> amax")
    e("shfl.xor amax, 4 -> ft");  e("max.f32 amax, ft -> amax")
    e("shfl.xor amax, 2 -> ft");  e("max.f32 amax, ft -> amax")
    e("shfl.xor amax, 1 -> ft");  e("max.f32 amax, ft -> amax")

    # Must be a real division: amax * (1/127) differs from amax / 127.0f by one ULP in about 5 % of blocks,
    # which showed up as 25 of 512 blocks differing in exactly one byte - the low byte of d.
    e("setf 127.0 -> f127")
    e("div.f32 amax, f127 -> d")
    e("zero.f32 -> qf")
    e("setf 0.0 -> fzero")
    e("cmp.gt.f32 d, fzero -> p2")
    e("branch.unless p2, skipq")
    e("div.f32 v, d -> qf")
    e("label skipq")
    e("cvt.rni.s32.f32 qf -> q")     # lrintf, not a truncation

    # pack four lanes' bytes into one word: w |= ((q_of_lane(base+k)) & 0xFF) << (8k)
    e("and.u32 lane, 3 -> t3")
    e("sub.u32 lane, t3 -> base")     # base = lane & ~3
    e("set.imm 0 -> w")
    for k in range(4):
        e("add.u32 base, %d -> src" % k)
        e("shfl.idx q, src -> o")
        e("and.u32 o, 255 -> o")
        if k:
            # No shl.u32 in the ISA; multiply by 2^(8k). Exact for o <= 255, which is guaranteed by the mask.
            e("mul.u32 o, %d -> o" % (1 << (8 * k)))
        e("or.u32 w, o -> w")
    e("and.u32 lane, 3 -> t3")
    e("set.imm 0 -> one")
    e("cmp.eq t3, one -> p3")
    e("branch.unless p3, skipst")

    # y[b].qs[lane>>2] = w  ;  qs sits at offset 8 in { float d; int s; uint qs[8]; }
    e("shr.u32 lane, 2 -> t3")
    e("mul.u32 t3, 4 -> t3")
    e("set.imm 8 -> t2")
    e("add.u32 t3, t2 -> t3")
    e("mul.u32 b, 40 -> t2")          # sizeof(oc_q8_1) = 40
    e("add.u32 t3, t2 -> t3")
    e("mul.wide t3, 1 -> off")
    e("add.ptr Y, off -> pb")
    e("st.u32 pb, w")
    e("label skipst")

    # s = sum of q over the warp, then d and s are written by lane 0
    e("set.imm 0 -> sq")
    e("add.u32 q, 0 -> sq")
    e("shfl.xor sq, 16 -> o"); e("add.u32 sq, o -> sq")
    e("shfl.xor sq, 8 -> o");  e("add.u32 sq, o -> sq")
    e("shfl.xor sq, 4 -> o");  e("add.u32 sq, o -> sq")
    e("shfl.xor sq, 2 -> o");  e("add.u32 sq, o -> sq")
    e("shfl.xor sq, 1 -> o");  e("add.u32 sq, o -> sq")

    e("set.imm 0 -> one")
    e("cmp.eq lane, one -> p4")
    e("branch.unless p4, eexit")

    e("mul.u32 b, 40 -> t2")
    e("mul.wide t2, 1 -> off")
    e("add.ptr Y, off -> pb")
    e("store.f32 pb, d")
    e("add.ptr pb, 4 -> pb")
    e("st.u32 pb, sq")
    e("label eexit")
    e("ret")


regs = """.reg t u32
.reg lane u32
.reg b u32
.reg base u32
.reg src u32
.reg o u32
.reg w u32
.reg q u32
.reg sq u32
.reg t2 u32
.reg t3 u32
.reg one u32
.reg off u64
.reg xp u64
.reg pb u64
.reg v f32
.reg amax f32
.reg d f32
.reg qf f32
.reg ft f32
.reg fzero f32
.reg f127 f32
.pred p
.pred p2
.pred p3
.pred p4
"""

prog()
out = [".otx 1", ".arch sm_89", ".entry oc_q8_1_quantize_otx",
       ".param X u64", ".param Y u64", ".param nblocks u32"]
sys.stdout.write("\n".join(out + regs.strip("\n").split("\n") + P) + "\n")
