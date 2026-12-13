#!/usr/bin/env python3
"""Generate libocblas/gemm.otx — a 4x4 register-blocked GEMM in OpenCUDA's ISA.

Register blocking: each thread computes a 4x4 tile of C, so a k-step loads 4 A
values and 4 B values and does 16 multiply-adds. Global traffic drops 4x versus
one thread per output element (8 loads per 16 results instead of 32).

Committed as generated source: the .otx is the artefact, this script documents
how it was laid out. Run: python3 tests/gen_gemm_otx.py > libocblas/gemm.otx
"""
R = 4  # rows per thread
C4 = 4 # cols per thread

def regs():
    out = []
    for r in range(R):
        out.append(f".reg va{r} f32")
    for c in range(C4):
        out.append(f".reg vb{c} f32")
    for r in range(R):
        for c in range(C4):
            out.append(f".reg acc{r}{c} f32")
    for r in range(R):
        out.append(f".reg pa{r} u64")
    for c in range(C4):
        out.append(f".reg pb{c} u64")
    out += [
        ".reg row0 u32", ".reg col0 u32", ".reg row0o u32", ".reg col0o u32", ".reg maskfc u32",
        ".reg t u32", ".reg one u32",
        ".reg four u32", ".reg cblk u32", ".reg idx u32", ".reg ctmp u32",
        ".reg stepA u64", ".reg stepB u64", ".reg off u64", ".reg ptr u64", ".reg offr u64",
        ".reg vtmp f32", ".reg vold f32", ".pred p", ".pred pbig",
    ]
    return "\n".join(out)

def body():
    L = []
    a = L.append
    a("; ---- which 4x4 tile of C this thread owns -------------------------------")
    a("set.imm 1 -> one                      ; loop increment")
    a("set.imm 4 -> four")
    a("set.imm 0 -> maskfc")
    a("sub.u32 maskfc, four -> maskfc          ; ~3, for floor-to-4 ownership guards")
    a("ctaid.x -> row0")
    a("mul.u32 row0, four -> row0            ; row0 = ctaid.x * 4")
    a("mov.u32 row0 -> row0o                 ; unclamped origin, for store guards")
    a("; Clamp the LAST tile so it starts at m-4 and overlaps its neighbour. That")
    a("; avoids per-element bounds checks on LOADS: overlapping work recomputes")
    a("; identical values instead of reading past the end of the matrix. Loads")
    a("; use the clamped origin; STORES are guarded by the unclamped origin")
    a("; below, so each cell has exactly one writer. Without the guard, every")
    a("; duplicate overlapped thread races the beta*C load of the others. The")
    a("; guard is ownership by clamped coordinate: slot r stores iff")
    a("; floor4(row0+r) == row0o (and likewise for columns), which for a")
    a("; clamped tile keeps exactly the slots whose rows it owns.")
    a("; Requires m >= 4 and n >= 4, which the host enforces.")
    a("sub.u32 m, four -> ctmp               ; ctmp = m - 4")
    a("cmp.lt row0, ctmp -> pbig")
    a("branch.if pbig, rowok")
    a("mov.u32 ctmp -> row0")
    a("label rowok")
    a("")
    a("; ---- column base: 4 per thread, 1024 threads' worth per grid.y block ----")
    a("tid.x -> col0")
    a("mul.u32 col0, four -> col0")
    a("set.imm 4096 -> ctmp                  ; 1024 threads * 4 columns")
    a("ctaid.y -> cblk")
    a("mul.u32 cblk, ctmp -> cblk")
    a("add.u32 col0, cblk -> col0")
    a("mov.u32 col0 -> col0o                 ; unclamped origin, for store guards")
    a("sub.u32 n, four -> ctmp               ; clamp the last column tile too")
    a("cmp.lt col0, ctmp -> pbig")
    a("branch.if pbig, colok")
    a("mov.u32 ctmp -> col0")
    a("label colok")
    a("")
    a("; ---- strides ------------------------------------------------------------")
    a("mul.wide lda, 4 -> stepA              ; A(row,t): t advances lda elements")
    a("set.imm 4 -> stepB                    ; B(t,col): t advances ONE element")
    a("")
    a("; ---- starting addresses ------------------------------------------------")
    for r in range(R):
        a(f"add.u32 row0, {r} -> idx")
        a("mul.wide idx, 4 -> off")
        a(f"add.ptr A, off -> pa{r}")
    for c in range(C4):
        a(f"add.u32 col0, {c} -> idx")
        a("mul.u32 idx, ldb -> idx")
        a("mul.wide idx, 4 -> off")
        a(f"add.ptr B, off -> pb{c}")
    a("")
    a("; ---- accumulate: 4 A loads + 4 B loads feed 16 multiply-adds ------------")
    for r in range(R):
        for c in range(C4):
            a(f"zero.f32 -> acc{r}{c}")
    a("set.imm 0 -> t")
    a("label kloop")
    a("cmp.ge t, k -> p")
    a("branch.if p, kdone")
    for r in range(R):
        a(f"load.f32 pa{r} -> va{r}")
    for c in range(C4):
        a(f"load.f32 pb{c} -> vb{c}")
    for r in range(R):
        for c in range(C4):
            a(f"mul.f32 va{r}, vb{c} -> vtmp")
            a(f"add.f32 acc{r}{c}, vtmp -> acc{r}{c}")
    for r in range(R):
        a(f"add.ptr pa{r}, stepA -> pa{r}")
    for c in range(C4):
        a(f"add.ptr pb{c}, stepB -> pb{c}")
    a("add.u32 t, one -> t")
    a("branch kloop")
    a("label kdone")
    a("")
    a("; ---- store alpha*acc + beta*C, guarded by the unclamped origin ----------")
    a("; One writer per cell: a clamped duplicate tile stores nothing, and a")
    a("; partially out-of-range tile stores only its in-range elements.")
    for r in range(R):
        for c in range(C4):
            a(f"add.u32 row0, {r} -> idx")
            a("and.u32 idx, maskfc -> idx")
            a("cmp.ne idx, row0o -> p")
            a(f"branch.if p, stskip{r}{c}")
            a(f"add.u32 col0, {c} -> idx")
            a("and.u32 idx, maskfc -> idx")
            a("cmp.ne idx, col0o -> p")
            a(f"branch.if p, stskip{r}{c}")
            a(f"add.u32 col0, {c} -> idx")
            a("mul.u32 idx, ldc -> idx")
            a("add.u32 idx, row0 -> idx")
            if r:
                a(f"add.u32 idx, {r} -> idx")
            a("mul.wide idx, 4 -> off")
            a("add.ptr C, off -> ptr")
            a(f"mul.f32 acc{r}{c}, alpha -> vtmp")
            a("load.f32 ptr -> vold")
            a("mul.f32 vold, beta -> vold")
            a("add.f32 vtmp, vold -> vtmp")
            a("store.f32 ptr, vtmp")
            a(f"label stskip{r}{c}")
    a("ret")
    return "\n".join(L)

print(".otx 1")
print(".arch sm_35")
print(".entry oc_gemm_ff")
for p in ["A u64", "B u64", "C u64", "m u32", "n u32", "k u32",
          "lda u32", "ldb u32", "ldc u32", "alpha f32", "beta f32"]:
    print(f".param {p}")
print(regs())
print("---")
print(body())
