#!/usr/bin/env python3
"""Generate libocblas/gemm_tiled.otx — shared-memory tiled SGEMM in OpenCUDA's ISA.

Why this is faster than register blocking alone: a 16x16 tile of C needs a 16x16
slab of A and a 16x16 slab of B. Loading them into shared memory once per k-step
means each element of A and B is read from global memory once and reused by 16
threads, instead of every thread re-reading its own column and row.

    global traffic drops from O(N^3) to O(N^2) per tile.

Grid: (ceil(n/16), ceil(m/16)); block: (16, 16).
Run:  python3 tests/gen_gemm_tiled_otx.py > libocblas/gemm_tiled.otx
"""
T = 16

def decls():
    out = [
        ".reg tx u32", ".reg ty u32", ".reg row u32", ".reg col u32",
        ".reg kk u32", ".reg kx u32", ".reg tmp u32", ".reg idx u32",
        ".reg sixteen u32", ".reg one u32",
        ".reg sa u64", ".reg sb u64", ".reg pa u64", ".reg pb u64",
        ".reg pc u64", ".reg off u64", ".reg stepA u64", ".reg stepB u64",
        ".reg four u64", ".reg sixty4 u64",
        ".reg va f32", ".reg vb f32", ".reg vt f32", ".reg acc f32",
        ".reg vold f32",
        ".pred pr", ".pred pcok",
    ]
    return "\n".join(out)

def body():
    a = []
    add = a.append
    add("; ---- thread and output tile --------------------------------------------")
    add("set.imm 1 -> one")
    add("set.imm 16 -> sixteen")
    add("tid.x -> tx")
    add("tid.y -> ty")
    add("ctaid.y -> row")
    add(f"mul.u32 row, sixteen -> row             ; row = ctaid.y*16 + ty")
    add("add.u32 row, ty -> row")
    add("ctaid.x -> col")
    add(f"mul.u32 col, sixteen -> col")
    add("add.u32 col, tx -> col")
    add("")
    add("; ---- byte strides ------------------------------------------------------")
    add("mul.wide lda, 4 -> stepA               ; A(row,t): t advances lda elements")
    add("set.imm 4 -> stepB                     ; B(t,col): t advances 1 element")
    add("set.imm 4 -> four")
    add("set.imm 64 -> sixty4                   ; Bs row stride = 16 floats")
    add("")
    add("; ---- shared memory base + this thread's slot in each tile --------------")
    add("; Two different slots, and conflating them is the classic tiled-GEMM bug:")
    add(";   the STORE slot is As[ty][tx] (this thread's own element of the tile),")
    add(";   but the MULTIPLY walk must start at As[ty][0] (this thread's whole row)")
    add(";   and Bs[0][tx] (this thread's whole column).")
    add("shared.addr As -> sa")
    add("mul.u32 ty, sixteen -> idx")
    add("mul.wide idx, 4 -> off")
    add("add.ptr sa, off -> pa                  ; &As[ty][0]  <- row start")
    add("shared.addr Bs -> sb")
    add("mul.u32 tx, 4 -> idx")
    add("mul.wide idx, 4 -> off                 ; tx*4 floats*4 bytes = tx*16 bytes")
    add("add.ptr sb, off -> pb                  ; &Bs[0][tx]  <- column start")
    add("")
    add("zero.f32 -> acc")
    add("set.imm 0 -> kk")
    add("label kloop")
    add("cmp.ge kk, k -> pr")
    add("branch.if pr, kdone")
    add("")
    add("; ---- load one column of A into As, one row of B into Bs ----------------")
    add("; A[row][kk+tx]: bounds-checked, zero outside the matrix")
    add("zero.f32 -> va")
    add("cmp.ge row, m -> pr")
    add("branch.if pr, skipA")
    add("add.u32 kk, tx -> kx")
    add("cmp.ge kx, k -> pr")
    add("branch.if pr, skipA")
    add("mul.u32 kx, lda -> idx")
    add("add.u32 idx, row -> idx")
    add("mul.wide idx, 4 -> off")
    add("add.ptr A, off -> pc")
    add("load.f32 pc -> va")
    add("label skipA")
    add("shared.addr As -> sa")
    add("mul.u32 ty, sixteen -> idx")
    add("add.u32 idx, tx -> idx")
    add("mul.wide idx, 4 -> off")
    add("add.ptr sa, off -> pc                  ; &As[ty][tx]")
    add("st.shared pc, va")
    add("")
    add("; B[kk+ty][col]")
    add("zero.f32 -> vb")
    add("cmp.ge col, n -> pr")
    add("branch.if pr, skipB")
    add("add.u32 kk, ty -> kx")
    add("cmp.ge kx, k -> pr")
    add("branch.if pr, skipB")
    add("mul.u32 col, ldb -> idx")
    add("add.u32 idx, kx -> idx")
    add("mul.wide idx, 4 -> off")
    add("add.ptr B, off -> pc")
    add("load.f32 pc -> vb")
    add("label skipB")
    add("shared.addr Bs -> sb")
    add("mul.u32 ty, sixteen -> idx")
    add("add.u32 idx, tx -> idx")
    add("mul.wide idx, 4 -> off")
    add("add.ptr sb, off -> pc                  ; &Bs[ty][tx]")
    add("st.shared pc, vb")
    add("bar.sync")
    add("")
    add("; ---- multiply the two tiles: 16 shared reads per thread ----------------")
    for _ in range(T):
        add("ld.shared pa -> va")
        add("ld.shared pb -> vb")
        add("mul.f32 va, vb -> vt")
        add("add.f32 acc, vt -> acc")
        add("add.ptr pa, four -> pa")
        add("add.ptr pb, sixty4 -> pb")
        pass
    add("bar.sync")
    add("")
    add("; ---- next k step: restore the tile pointers, advance kk ----------------")
    add("add.u32 kk, sixteen -> kk")
    add(f"mul.wide kk, 4 -> off")
    # pa back to &As[ty][tx]
    add("shared.addr As -> sa")
    add("mul.u32 ty, sixteen -> idx")
    add("mul.wide idx, 4 -> off")
    add("add.ptr sa, off -> pa")
    add("shared.addr Bs -> sb")
    add("mul.u32 tx, 4 -> idx")
    add("mul.wide idx, 4 -> off")
    add("add.ptr sb, off -> pb")
    add("branch kloop")
    add("label kdone")
    add("")
    add("; ---- store: C[row][col] = alpha*acc + beta*C --------------------------")
    add("cmp.ge row, m -> pr")
    add("branch.if pr, done")
    add("cmp.ge col, n -> pr")
    add("branch.if pr, done")
    add("mul.u32 col, ldc -> idx")
    add("add.u32 idx, row -> idx")
    add("mul.wide idx, 4 -> off")
    add("add.ptr C, off -> pc")
    add("mul.f32 acc, alpha -> va")
    add("load.f32 pc -> vold")
    add("mul.f32 vold, beta -> vold")
    add("add.f32 va, vold -> va")
    add("store.f32 pc, va")
    add("label done")
    add("ret")
    return "\n".join(a)

print(".otx 1")
print(".arch sm_35")
print(".entry oc_gemm_tiled_ff")
for p in ["A u64", "B u64", "C u64", "m u32", "n u32", "k u32",
          "lda u32", "ldb u32", "ldc u32", "alpha f32", "beta f32"]:
    print(f".param {p}")
print(f".shared As {T*T*4}")
print(f".shared Bs {T*T*4}")
print(decls())
print("---")
print(body())
