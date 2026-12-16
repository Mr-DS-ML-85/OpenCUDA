#!/usr/bin/env python3
"""Emit the exact (float) Q4_K matvec in our own .otx ISA.

This is the last kernel in the llama.cpp decode path that still needed nvcc. It mirrors
`oc_q4k_matvec_warp_kernel` in libocblas/ocq4k_kernel.cu exactly: one warp per row, lane-strided over
nb*16 half-sub-blocks, four 32-bit words per chunk with four bytes each, and a five-step shfl.down
reduction.

Deliberately the same expression order as the CUDA twin, so the two can be compared numerically instead
of eyeballed: p += (d1 * nib - m1) * x0[i], i ascending.

Usage: gen_q4k_exact_otx.py            (writes the .otx to stdout)
"""
import sys

P = []


def e(x):
    P.append("  " + x)


def prog():
    # ---- threads: one warp per row, 8 warps per block ----
    e("tid.x -> t")
    e("and.u32 t, 31 -> c")          # lane; the chunk loop starts here and strides by one warp
    e("shr.u32 t, 5 -> t3")          # warp index in the block
    e("ctaid.x -> row")
    e("mul.u32 row, 8 -> row")
    e("add.u32 row, t3 -> row")
    e("cmp.ge row, rows -> pexit")
    e("branch.if pexit, eexit")

    e("mul.u32 nb, 16 -> nchunk")    # nb*16 half-sub-blocks of 16 weights
    e("zero.f32 -> acc")
    e("set.imm 252645135 -> mask")   # 0x0F0F0F0F; the parser takes no hex literals
    e("set.imm 4 -> four")
    e("set.imm 8 -> eight")
    e("set.imm 1 -> one")

    e("label outer")
    e("cmp.ge c, nchunk -> p")
    e("branch.if p, done")

    # b = c >> 4 ; h = c & 15 ; j = h >> 1 ; half = h & 1 ; nibhi = j & 1
    e("shr.u32 c, 4 -> b")
    e("and.u32 c, 15 -> h")
    e("shr.u32 h, 1 -> j")
    e("and.u32 h, 1 -> half")
    e("and.u32 j, 1 -> nibhi")

    # weight block pointer: W + (row*nb + b) * 144
    e("mul.u32 row, nb -> t3")
    e("add.u32 t3, b -> t3")
    e("mul.u32 t3, 144 -> t3")
    e("mul.wide t3, 1 -> off")
    e("add.ptr W, off -> wb")

    # ---- scale / min: 6-bit unpack, aligned 16-bit reads (byte fields at odd addresses are a fault) ----
    e("and.u32 j, 1 -> t3")
    e("mul.u32 t3, 8 -> bshift")
    e("and.u32 j, 1 -> t3")
    e("sub.u32 j, t3 -> je")
    e("set.imm 8 -> t3")
    e("add.u32 t3, je -> t3")
    e("mul.wide t3, 1 -> off")
    e("add.ptr wb, off -> pb")
    e("ld.global.u16 pb -> kv")
    e("shr.u32 kv, bshift -> k4")
    e("and.u32 k4, 255 -> k4")
    e("set.imm 4 -> t3")
    e("add.u32 t3, je -> t3")
    e("mul.wide t3, 1 -> off")
    e("add.ptr wb, off -> pb")
    e("ld.global.u16 pb -> kv")
    e("shr.u32 kv, bshift -> kj")
    e("and.u32 kj, 255 -> kj")
    e("add.u32 je, 0 -> t3")
    e("mul.wide t3, 1 -> off")
    e("add.ptr wb, off -> pb")
    e("ld.global.u16 pb -> kv")
    e("shr.u32 kv, bshift -> km4")
    e("and.u32 km4, 255 -> km4")

    e("cmp.lt j, four -> p2")
    e("branch.if p2, lowsc")
    e("and.u32 k4, 15 -> sc")
    e("shr.u32 km4, 6 -> t3")
    e("mul.u32 t3, 16 -> t3")
    e("or.u32 sc, t3 -> sc")
    e("shr.u32 k4, 4 -> mn")
    e("shr.u32 kj, 6 -> t3")
    e("mul.u32 t3, 16 -> t3")
    e("or.u32 mn, t3 -> mn")
    e("branch scdone")
    e("label lowsc")
    e("and.u32 kj, 63 -> sc")
    e("and.u32 k4, 63 -> mn")
    e("label scdone")

    e("ld.global.u16 wb -> k4")      # f16 d at +0
    e("cvt.f32.f16 k4 -> fd")
    e("set.imm 2 -> t3")
    e("mul.wide t3, 1 -> off")
    e("add.ptr wb, off -> pb")
    e("ld.global.u16 pb -> k4")      # f16 dmin at +2
    e("cvt.f32.f16 k4 -> fdm")
    e("cvt.f32.u32 sc -> fs")
    e("mul.f32 fd, fs -> d1")
    e("cvt.f32.u32 mn -> fm")
    e("mul.f32 fdm, fm -> m1")

    # ---- q32 pointer: qs at +16, 32 bytes per (j>>1), +16 for the high half ----
    e("shr.u32 j, 1 -> t3")
    e("mul.u32 t3, 32 -> t3")
    e("mul.u32 half, 16 -> t2")
    e("add.u32 t3, t2 -> t3")
    e("set.imm 16 -> t2")
    e("add.u32 t3, t2 -> t3")
    e("mul.wide t3, 1 -> off")
    e("add.ptr wb, off -> qp")

    # ---- x pointer: X + (b*OC_QK_K + 32*j + 16*half) floats ----
    # OC_QK_K is 256, not 32: `b*32` skipped one block per block and still agreed for nb=1, which is exactly
    # how a shape-dependent pointer bug hides. Found by running nb=1 (bit-exact) against nb=2 (16/16 wrong).
    e("mul.u32 b, 256 -> t3")
    e("mul.u32 j, 32 -> t2")
    e("add.u32 t3, t2 -> t3")
    e("mul.u32 half, 16 -> t2")
    e("add.u32 t3, t2 -> t3")
    e("mul.wide t3, 4 -> off")
    e("add.ptr X, off -> xp")

    e("zero.f32 -> pacc")
    e("set.imm 0 -> nibshift")
    e("add.u32 nibhi, 0 -> t3")
    e("mul.u32 t3, 4 -> nibshift")   # 0 for the low nibble, 4 for the high one

    # ---- 4 words x 4 bytes, in ascending order like the CUDA twin ----
    for t in range(4):
        e("set.imm %d -> t3" % (4 * t))
        e("mul.wide t3, 1 -> off")
        e("add.ptr qp, off -> pb")
        e("ld.global.u32 pb -> v")
        for u in range(4):
            e("shr.u32 v, %d -> by" % (8 * u))
            e("and.u32 by, 255 -> by")
            e("shr.u32 by, nibshift -> nib")
            e("and.u32 nib, 15 -> nib")
            e("cvt.f32.u32 nib -> fnib")
            e("mul.f32 d1, fnib -> ft")
            e("sub.f32 ft, m1 -> ft")
            e("load.f32 xp -> fx")
            e("mul.f32 ft, fx -> ft")
            e("add.f32 pacc, ft -> pacc")
            e("add.ptr xp, 4 -> xp")

    e("add.f32 acc, pacc -> acc")
    e("add.u32 c, 32 -> c")
    e("branch outer")
    e("label done")

    # ---- the reduction the .otx version could not do before shfl existed ----
    e("shfl.down acc, 16 -> fb"); e("add.f32 acc, fb -> acc")
    e("shfl.down acc, 8 -> fb");  e("add.f32 acc, fb -> acc")
    e("shfl.down acc, 4 -> fb");  e("add.f32 acc, fb -> acc")
    e("shfl.down acc, 2 -> fb");  e("add.f32 acc, fb -> acc")
    e("shfl.down acc, 1 -> fb");  e("add.f32 acc, fb -> acc")
    e("and.u32 t, 31 -> t3")
    e("set.imm 0 -> one")
    e("cmp.eq t3, one -> p")
    e("branch.unless p, eexit")
    e("mul.wide row, 4 -> off")
    e("add.ptr Y, off -> pb")
    e("store.f32 pb, acc")
    e("label eexit")
    e("ret")


regs = """.reg t u32
.reg row u32
.reg nchunk u32
.reg c u32
.reg b u32
.reg h u32
.reg j u32
.reg half u32
.reg nibhi u32
.reg nibshift u32
.reg t2 u32
.reg t3 u32
.reg sc u32
.reg mn u32
.reg k4 u32
.reg kj u32
.reg km4 u32
.reg kv u32
.reg bshift u32
.reg je u32
.reg mask u32
.reg one u32
.reg four u32
.reg eight u32
.reg v u32
.reg by u32
.reg nib u32
.reg off u64
.reg wb u64
.reg pb u64
.reg qp u64
.reg xp u64
.reg acc f32
.reg pacc f32
.reg d1 f32
.reg m1 f32
.reg fd f32
.reg fdm f32
.reg fs f32
.reg fm f32
.reg fnib f32
.reg ft f32
.reg fx f32
.reg fb f32
.pred p
.pred p2
.pred pexit
"""

prog()
out = [".otx 1", ".arch sm_89", ".entry oc_q4k_matvec_exact_otx",
       ".param W u64", ".param X u64", ".param Y u64", ".param rows u32", ".param nb u32"]
sys.stdout.write("\n".join(out + regs.strip("\n").split("\n") + P) + "\n")
