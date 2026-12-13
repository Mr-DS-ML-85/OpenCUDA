#!/usr/bin/env python3
"""Generate the half-precision-input GEMM kernels in libocblas/.

  gemm_hh.otx  oc_gemm_hh   A f16, B f16
  gemm_fh.otx  oc_gemm_fh   A f32, B f16
  gemm_hf.otx  oc_gemm_hf   A f16, B f32

All three accumulate in f32 and write f32 C, with the same thread mapping,
clamp-by-overlap edge handling, and launch geometry as the shipped f32
kernel gemm.otx: a 4x4 tile per thread, row tiles along ctaid.x, 1024-column
bands along ctaid.y, 256 threads per block. A half operand is loaded with
ld.global.u16 into a u16 register and widened with cvt.f32.f16 — the IEEE 754
binary16 format, converted by the PTX cvt we emit from our own .otx ISA.

Requires m >= 4 and n >= 4 (the overlap clamp needs one full tile), enforced
by ocblas_dispatch. usage: gen_gemm_f16_otx.py [outdir]   (default libocblas)
"""
import os
import sys

PARAMS = ["A u64", "B u64", "C u64", "m u32", "n u32", "k u32",
          "lda u32", "ldb u32", "ldc u32", "alpha f32", "beta f32"]


def gen(entry, a16, b16):
    bpa = 2 if a16 else 4
    bpb = 2 if b16 else 4
    o = []
    add = o.append
    add(".otx 1\n.arch sm_35\n.entry " + entry)
    for p in PARAMS:
        add(f".param {p}")
    for r in range(4):
        add(f".reg va{r} f32")
    for r in range(4):
        add(f".reg vb{r} f32")
    if a16:
        for r in range(4):
            add(f".reg ha{r} u16")
    if b16:
        for r in range(4):
            add(f".reg hb{r} u16")
    for r in range(4):
        for c in range(4):
            add(f".reg acc{r}{c} f32")
    for name in ["pa0", "pa1", "pa2", "pa3", "pb0", "pb1", "pb2", "pb3"]:
        add(f".reg {name} u64")
    for name, ty in [("row0", "u32"), ("col0", "u32"), ("row0o", "u32"), ("col0o", "u32"), ("maskfc", "u32"),
                     ("t", "u32"), ("one", "u32"),
                     ("four", "u32"), ("cblk", "u32"), ("idx", "u32"), ("ctmp", "u32"),
                     ("stepA", "u64"), ("stepB", "u64"), ("off", "u64"), ("ptr", "u64"),
                     ("vtmp", "f32"), ("vold", "f32")]:
        add(f".reg {name} {ty}")
    add(".pred p\n.pred pbig")
    add("---")

    add("; ---- which 4x4 tile of C this thread owns (same clamp as gemm.otx) ----")
    add("set.imm 1 -> one")
    add("set.imm 4 -> four")
    add("set.imm 0 -> maskfc")
    add("sub.u32 maskfc, four -> maskfc      ; ~3, for floor-to-4 ownership guards")
    add("ctaid.x -> row0")
    add("mul.u32 row0, four -> row0")
    add("mov.u32 row0 -> row0o             ; unclamped origin, for store guards")
    add("sub.u32 m, four -> ctmp")
    add("cmp.lt row0, ctmp -> pbig")
    add("branch.if pbig, rowok")
    add("mov.u32 ctmp -> row0")
    add("label rowok")
    add("")
    add("; ---- column base: 4 per thread, 1024 threads' worth per grid.y block ----")
    add("tid.x -> col0")
    add("mul.u32 col0, four -> col0")
    add("set.imm 4096 -> ctmp")
    add("ctaid.y -> cblk")
    add("mul.u32 cblk, ctmp -> cblk")
    add("add.u32 col0, cblk -> col0")
    add("mov.u32 col0 -> col0o             ; unclamped origin, for store guards")
    add("sub.u32 n, four -> ctmp")
    add("cmp.lt col0, ctmp -> pbig")
    add("branch.if pbig, colok")
    add("mov.u32 ctmp -> col0")
    add("label colok")
    add("")
    add("; ---- strides (bytes per k-step; operand width differs per dtype) --------")
    add(f"mul.wide lda, {bpa} -> stepA")
    add(f"set.imm {bpb} -> stepB")
    add("")
    add("; ---- starting addresses -------------------------------------------------")
    for r in range(4):
        add(f"add.u32 row0, {r} -> idx")
        add(f"mul.wide idx, {bpa} -> off")
        add(f"add.ptr A, off -> pa{r}")
    for c in range(4):
        add(f"add.u32 col0, {c} -> idx")
        add("mul.u32 idx, ldb -> idx")
        add(f"mul.wide idx, {bpb} -> off")
        add(f"add.ptr B, off -> pb{c}")
    add("")
    add("; ---- accumulate: 4 A loads + 4 B loads feed 16 multiply-adds ------------")
    for r in range(4):
        for c in range(4):
            add(f"zero.f32 -> acc{r}{c}")
    add("set.imm 0 -> t")
    add("label kloop")
    add("cmp.ge t, k -> p")
    add("branch.if p, kdone")
    for r in range(4):
        if a16:
            add(f"ld.global.u16 pa{r} -> ha{r}")
            add(f"cvt.f32.f16 ha{r} -> va{r}")
        else:
            add(f"load.f32 pa{r} -> va{r}")
    for c in range(4):
        if b16:
            add(f"ld.global.u16 pb{c} -> hb{c}")
            add(f"cvt.f32.f16 hb{c} -> vb{c}")
        else:
            add(f"load.f32 pb{c} -> vb{c}")
    for r in range(4):
        for c in range(4):
            add(f"mul.f32 va{r}, vb{c} -> vtmp")
            add(f"add.f32 acc{r}{c}, vtmp -> acc{r}{c}")
    for r in range(4):
        add(f"add.ptr pa{r}, stepA -> pa{r}")
    for c in range(4):
        add(f"add.ptr pb{c}, stepB -> pb{c}")
    add("add.u32 t, one -> t")
    add("branch kloop")
    add("label kdone")
    add("")
    add("; ---- store alpha*acc + beta*C (C is always f32), guarded by the")
    add("; unclamped origin so each cell has exactly one writer (no beta race")
    add("; between clamp-overlapped duplicate tiles, as in gemm.otx).")
    for r in range(4):
        for c in range(4):
            add(f"add.u32 row0, {r} -> idx")
            add("and.u32 idx, maskfc -> idx")
            add("cmp.ne idx, row0o -> p")
            add(f"branch.if p, stskip{r}{c}")
            add(f"add.u32 col0, {c} -> idx")
            add("and.u32 idx, maskfc -> idx")
            add("cmp.ne idx, col0o -> p")
            add(f"branch.if p, stskip{r}{c}")
            add(f"add.u32 col0, {c} -> idx")
            add("mul.u32 idx, ldc -> idx")
            add("add.u32 idx, row0 -> idx")
            if r:
                add(f"add.u32 idx, {r} -> idx")
            add("mul.wide idx, 4 -> off")
            add("add.ptr C, off -> ptr")
            add(f"mul.f32 acc{r}{c}, alpha -> vtmp")
            add("load.f32 ptr -> vold")
            add("mul.f32 vold, beta -> vold")
            add("add.f32 vtmp, vold -> vtmp")
            add("store.f32 ptr, vtmp")
            add(f"label stskip{r}{c}")
    add("ret")
    return "\n".join(o) + "\n"


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else "libocblas"
    for entry, a16, b16, fname in [
        ("oc_gemm_hh", True, True, "gemm_hh.otx"),
        ("oc_gemm_fh", False, True, "gemm_fh.otx"),
        ("oc_gemm_hf", True, False, "gemm_hf.otx"),
    ]:
        path = os.path.join(outdir, fname)
        with open(path, "w") as f:
            f.write(gen(entry, a16, b16))
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
