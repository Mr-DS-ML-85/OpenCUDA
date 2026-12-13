#!/usr/bin/env python3
"""Generate libocblas/gemm_v2.otx — SGEMM to the vendor SASS spec (oc-0007 section 5).

Pinned by measurement, not taste:
  tile            32x32            (vendor sgemm_32x32x32)
  k-block         32
  shared stride   33 floats        (33 mod 32 == 1 -> conflict free)
  registers       4x4 acc/thread   (vendor uses REG:153; large blocking)
  vector access   128-bit global   (vendor LDS.U.128 / STS.128)

Layout chosen so BOTH fills are 128-bit:
  As[k][row]  index = k*33 + row     A fill: rows contiguous in global and shared
  Bs[col][k]  index = col*33 + k     B fill: k contiguous in global and shared
  accumulate:  As row read is 4 scalar loads at As[k][ty*4+r]; Bs column read is
               4 scalar loads at stride 33, and (k*33 + row) mod 32 = (k + row)
               mod 32 keeps banks distinct across k.

Shared stores/loads are SCALAR, not .v4: stride 33 is odd, so half the vectors
would be 16-byte misaligned (measured: ~94% of cells lost with st.shared.v4).
Global fills stay .v4 — global addresses are 16-byte aligned under the host gate.

Threads: 64 as (8,8). Thread (tx,ty) owns rows ty*4..+4 and cols tx*4..+4.

Fill origins are the BLOCK origin (brow = ctaid.y*32, bcol = ctaid.x*32), not
the thread's own C-tile origin (row0/col0). Using row0/col0 in the fills was
the measured defect: threads with ty!=0 / tx!=0 filled shifted rows/columns,
so both tiles were wrong in every block while accumulate/store stayed exact
for the (wrong) tiles. See spec/oc-0020-gemm-v2-origin-fix.md.

Requires m%32==0, n%32==0, k%32==0 (no store bounds checks; v4 fills must not
cross a matrix edge) and lda%4==0, ldb%4==0 (v4 alignment). The host enforces
this and falls back to the register-blocked kernel otherwise.
"""
T, PAD, NTH = 32, 33, 8
PER = T // NTH

def decls():
    o = [".reg tx u32",".reg ty u32",".reg lt u32",".reg row0 u32",".reg col0 u32",
         ".reg brow u32",".reg bcol u32",
         ".reg k0 u32",".reg kk u32",".reg gi u32",".reg g u32",".reg cc u32",
         ".reg idx u32",".reg tmp u32",".reg one u32",".reg four u32",
         ".reg thr u32",".reg t33 u32",".reg s8 u32",".reg s64 u32",
         ".reg sa u64",".reg sb u64",".reg pa u64",".reg pb u64",".reg ga u64",
         ".reg off u64",".reg fourr u64",
         ".reg a0 f32",".reg a1 f32",".reg a2 f32",".reg a3 f32",
         ".reg b0 f32",".reg b1 f32",".reg b2 f32",".reg b3 f32",".reg vt f32",
         ".reg vold f32",".reg rv f32"]
    for r in range(PER):
        for c in range(PER):
            o.append(f".reg acc{r}{c} f32")
    o += [".pred p", ".pred p2"]
    return "\n".join(o)

def body():
    a=[];add=a.append
    add("set.imm 1 -> one")
    add("set.imm 4 -> four")
    add("set.imm 32 -> thr")
    add("set.imm 33 -> t33")
    add("set.imm 8 -> s8")
    add("set.imm 64 -> s64")
    add("set.imm 4 -> fourr")
    add("")
    add("; ---- this thread's 4x4 tile of C ----------------------------------------")
    add("tid.x -> tx")
    add("tid.y -> ty")
    add(f"mul.u32 ty, 8 -> lt")
    add("add.u32 lt, tx -> lt                 ; linear tid 0..63")
    add("ctaid.y -> brow")
    add("mul.u32 brow, thr -> brow            ; block row origin = ctaid.y*32")
    add(f"mul.u32 ty, four -> row0")
    add("add.u32 row0, brow -> row0           ; row0 = brow + ty*4")
    add("ctaid.x -> bcol")
    add("mul.u32 bcol, thr -> bcol            ; block col origin = ctaid.x*32")
    add(f"mul.u32 tx, four -> col0")
    add("add.u32 col0, bcol -> col0           ; col0 = bcol + tx*4")
    add("")
    for r in range(PER):
        for c in range(PER):
            add(f"zero.f32 -> acc{r}{c}")
    add("set.imm 0 -> k0")
    add("label kloop")
    add("cmp.ge k0, k -> p")
    add("branch.if p, kdone")
    add("")
    add("; ---- fill As: 4 vectors per thread, gi selects which -------------------")
    add("shared.addr As -> sa")
    add("shared.addr Bs -> sb")
    add("set.imm 0 -> gi")
    add("label fillA")
    add("cmp.ge gi, four -> p")
    add("branch.if p, fillAdone")
    add("mul.u32 gi, s64 -> g")
    add("add.u32 g, lt -> g                   ; g = gi*64 + tid, 0..255")
    add("shr.u32 g, 3 -> cc                   ; k index in block = g/8")
    add("and.u32 g, 7 -> idx")
    add("mul.u32 idx, four -> idx             ; row offset in block = (g%8)*4")
    add("zero.f32 -> a0")
    add("zero.f32 -> a1")
    add("zero.f32 -> a2")
    add("zero.f32 -> a3")
    add("add.u32 k0, cc -> tmp")
    add("cmp.ge tmp, k -> p2")             # k0+cc >= k -> zeros
    add("branch.if p2, skipA")
    add("add.u32 brow, idx -> tmp")
    add("cmp.ge tmp, m -> p2")             # brow+idx >= m -> zeros
    add("branch.if p2, skipA")
    add("add.u32 k0, cc -> tmp")
    add("mul.u32 tmp, lda -> g")
    add("add.u32 brow, idx -> tmp")
    add("add.u32 g, tmp -> g")
    add("mul.wide g, 4 -> off")
    add("add.ptr A, off -> ga")
    add("ld.global.v4 ga -> a0, a1, a2, a3")
    add("label skipA")
    add("mul.u32 cc, t33 -> g                 ; As[cc][idx]")
    add("add.u32 g, idx -> g")
    for r in range(PER):
        if r:
            add("add.u32 g, one -> g")
        add("mul.wide g, 4 -> off")
        add("add.ptr sa, off -> pa")
        add(f"st.shared pa, a{r}")
    add("add.u32 gi, one -> gi")
    add("branch fillA")
    add("label fillAdone")
    add("")
    add("; ---- fill Bs: column-major global -> Bs[col][k] ------------------------")
    add("set.imm 0 -> gi")
    add("label fillB")
    add("cmp.ge gi, four -> p")
    add("branch.if p, fillBdone")
    add("mul.u32 gi, s64 -> g")
    add("add.u32 g, lt -> g")
    add("shr.u32 g, 3 -> cc                   ; column in block")
    add("and.u32 g, 7 -> idx")
    add("mul.u32 idx, four -> idx             ; k offset in block")
    add("zero.f32 -> b0")
    add("zero.f32 -> b1")
    add("zero.f32 -> b2")
    add("zero.f32 -> b3")
    add("add.u32 bcol, cc -> tmp")
    add("cmp.ge tmp, n -> p2")
    add("branch.if p2, skipB")
    add("add.u32 k0, idx -> tmp")
    add("cmp.ge tmp, k -> p2")
    add("branch.if p2, skipB")
    add("add.u32 bcol, cc -> g")
    add("mul.u32 g, ldb -> g")
    add("add.u32 k0, idx -> tmp")
    add("add.u32 g, tmp -> g")
    add("mul.wide g, 4 -> off")
    add("add.ptr B, off -> ga")
    add("ld.global.v4 ga -> b0, b1, b2, b3")
    add("label skipB")
    add("mul.u32 cc, t33 -> g                 ; Bs[cc][idx]")
    add("add.u32 g, idx -> g")
    for r in range(PER):
        if r:
            add("add.u32 g, one -> g")
        add("mul.wide g, 4 -> off")
        add("add.ptr sb, off -> pb")
        add(f"st.shared pb, b{r}")
    add("add.u32 gi, one -> gi")
    add("branch fillB")
    add("label fillBdone")
    add("bar.sync")
    add("")
    add("; ---- accumulate this k-block -------------------------------------------")
    add("set.imm 0 -> kk")
    add("label acc")
    add("cmp.ge kk, thr -> p")
    add("branch.if p, accdone")
    add("mul.u32 kk, t33 -> idx")
    add("mul.u32 ty, four -> tmp")
    add("add.u32 idx, tmp -> g                ; As[kk][ty*4]")
    for r in range(PER):
        if r:
            add("add.u32 g, one -> g")
        add("mul.wide g, 4 -> off")
        add("add.ptr sa, off -> pa")
        add(f"ld.shared pa -> a{r}")
    for c in range(PER):
        add(f"mul.u32 tx, four -> tmp")
        if c:
            add(f"add.u32 tmp, {c} -> tmp")
        add("mul.u32 tmp, t33 -> g")
        add("add.u32 g, kk -> g")
        add("mul.wide g, 4 -> off")
        add("add.ptr sb, off -> pb")
        add(f"ld.shared pb -> b{c}")
    for r in range(PER):
        for c in range(PER):
            add(f"mul.f32 a{r}, b{c} -> vt")
            add(f"add.f32 acc{r}{c}, vt -> acc{r}{c}")
    add("add.u32 kk, one -> kk")
    add("branch acc")
    add("label accdone")
    add("bar.sync")
    add("add.u32 k0, thr -> k0")
    add("branch kloop")
    add("label kdone")
    add("")
    add("; ---- store: C = alpha*acc + beta*C ------------------------------------")
    for r in range(PER):
        for c in range(PER):
            add(f"add.u32 col0, {c} -> idx")
            add("mul.u32 idx, ldc -> idx")
            add("add.u32 idx, row0 -> idx")
            if r:
                add(f"add.u32 idx, {r} -> idx")
            add("mul.wide idx, 4 -> off")
            add("add.ptr C, off -> pb")
            add(f"mul.f32 acc{r}{c}, alpha -> vt")
            add("load.f32 pb -> vold")
            add("mul.f32 vold, beta -> vold")
            add("add.f32 vt, vold -> vt")
            add("store.f32 pb, vt")
    add("ret")
    return "\n".join(a)

print(".otx 1\n.arch sm_35\n.entry oc_gemm_v2")
for p in ["A u64","B u64","C u64","m u32","n u32","k u32","lda u32","ldb u32","ldc u32","alpha f32","beta f32"]:
    print(f".param {p}")
print(f".shared As {T*PAD*4}\n.shared Bs {T*PAD*4}")
print(decls())
print("---")
print(body())
