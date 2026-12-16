#!/usr/bin/env python3
"""Emit the plain fp32 matvec (row dot product) in our own .otx ISA.

Used as the bandwidth control in the Q4_K benchmarks: same traffic, no quantisation, so it says whether a
decode figure is limited by memory or by the decode itself. It used to come from nvcc; it does not now.

Usage: gen_fp32_matvec_otx.py     (writes the .otx to stdout)
"""
import sys

P = []


def e(x):
    P.append("  " + x)


def prog():
    e("tid.x -> t")
    e("and.u32 t, 31 -> lane")
    e("shr.u32 t, 5 -> t3")
    e("ctaid.x -> row")
    e("mul.u32 row, 8 -> row")           # 8 warps per block, one row each
    e("add.u32 row, t3 -> row")
    e("cmp.ge row, rows -> pexit")
    e("branch.if pexit, eexit")

    # base of this row: W + row*cols floats
    e("mul.u32 row, cols -> t3")
    e("mul.wide t3, 4 -> off")
    e("add.ptr W, off -> wb")

    e("zero.f32 -> acc")
    e("add.u32 lane, 0 -> i")
    e("label outer")
    e("cmp.ge i, cols -> p")
    e("branch.if p, done")

    e("mul.wide i, 4 -> off")
    e("add.ptr wb, off -> pb")
    e("load.f32 pb -> fw")
    e("add.ptr X, off -> pb")
    e("load.f32 pb -> fx")
    e("mul.f32 fw, fx -> ft")
    e("add.f32 acc, ft -> acc")
    e("set.imm 32 -> t2")
    e("add.u32 i, t2 -> i")
    e("branch outer")
    e("label done")

    e("shfl.down acc, 16 -> fb"); e("add.f32 acc, fb -> acc")
    e("shfl.down acc, 8 -> fb");  e("add.f32 acc, fb -> acc")
    e("shfl.down acc, 4 -> fb");  e("add.f32 acc, fb -> acc")
    e("shfl.down acc, 2 -> fb");  e("add.f32 acc, fb -> acc")
    e("shfl.down acc, 1 -> fb");  e("add.f32 acc, fb -> acc")

    e("set.imm 0 -> one")
    e("and.u32 t, 31 -> t3")
    e("cmp.eq t3, one -> p")
    e("branch.unless p, eexit")
    e("mul.wide row, 4 -> off")
    e("add.ptr Y, off -> pb")
    e("store.f32 pb, acc")
    e("label eexit")
    e("ret")


regs = """.reg t u32
.reg lane u32
.reg row u32
.reg i u32
.reg t2 u32
.reg t3 u32
.reg one u32
.reg off u64
.reg wb u64
.reg pb u64
.reg acc f32
.reg fw f32
.reg fx f32
.reg ft f32
.reg fb f32
.pred p
.pred pexit
"""

prog()
out = [".otx 1", ".arch sm_89", ".entry oc_fp32_matvec_otx",
       ".param W u64", ".param X u64", ".param Y u64", ".param rows u32", ".param cols u32"]
sys.stdout.write("\n".join(out + regs.strip("\n").split("\n") + P) + "\n")
