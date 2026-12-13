#!/usr/bin/env python3
"""oc_gemm_wide - 64x64 tile, 8x8 accumulators per thread, 64 threads (spec/oc-0022).

Per inner iteration: 16 shared loads feed 128 FLOP (was 8 loads for 32 FLOP).
Scalar shared accesses only: stride 65 and 33 are both odd, so a .v4 store or load
there is silently dropped (spec/oc-0017 §34).
"""
T, KL, NT = 64, 32, 8          # tile, k-block, threads per side
PAD_A, PAD_B = 65, 33
AC = T // NT                   # 8 accumulators per side
P = []

def e(x): P.append("  " + x)

def regs():
    o = [".reg tx u32", ".reg ty u32", ".reg lt u32", ".reg gi u32", ".reg g u32",
         ".reg cidx u32", ".reg roff u32", ".reg idx u32", ".reg tmp u32",
         ".reg one u32", ".reg four u32", ".reg s64 u32", ".reg r16 u32",
         ".reg ty8 u32", ".reg tx8 u32", ".reg thr u32", ".reg kk2 u32",
         ".reg sa u64", ".reg sb u64", ".reg pa u64", ".reg pb u64", ".reg off u64",
         ".reg a0 f32"]
    o += [f".reg a{i} f32" for i in range(1, AC)]
    o += [f".reg b{i} f32" for i in range(AC)]
    o += [".reg vt f32", ".reg vold f32", ".reg zero f32"]
    o += [f".reg acc{i}{j} f32" for i in range(AC) for j in range(AC)]
    o += [".pred p", ".pred p2"]
    return "\n".join(o)

def body():
    e("set.imm 1 -> one"); e("set.imm 4 -> four"); e("set.imm 64 -> s64")
    e("set.imm 16 -> r16"); e("set.imm 32 -> thr"); e("zero.f32 -> zero")
    e("tid.x -> tx"); e("tid.y -> ty")
    e("mul.u32 ty, 8 -> lt"); e("add.u32 lt, tx -> lt")
    e("mul.u32 ty, 8 -> ty8"); e("mul.u32 tx, 8 -> tx8")
    # row0/col0 folded into ns/idx inside the fills; keep as ty8/tx8 + ctaid
    e("ctaid.y -> g"); e("mul.u32 g, 64 -> g"); e("add.u32 g, ty8 -> idx")  # row0
    e("ctaid.x -> g"); e("mul.u32 g, 64 -> g"); e("add.u32 g, tx8 -> tmp")  # col0
    for i in range(AC):
        for j in range(AC):
            e(f"zero.f32 -> acc{i}{j}")
    e("shared.addr As -> sa"); e("shared.addr Bs -> sb")
    e("set.imm 0 -> cidx")            # k0
    e("label kloop"); e("cmp.ge cidx, k -> p"); e("branch.if p, kdone")
    # ---- fill As[k][row]: 512 v4-groups, 8 per thread ----
    e("set.imm 0 -> gi")
    e("label fa")
    e("cmp.ge gi, 8 -> p"); e("branch.if p, fad")
    e("mul.u32 gi, s64 -> g"); e("add.u32 g, lt -> g")     # 0..511
    e("and.u32 g, 15 -> roff"); e("mul.u32 roff, 4 -> roff")
    e("shr.u32 g, 4 -> tmp")                                # k index 0..31
    for i in range(4):
        e(f"zero.f32 -> a{i}")
    e("add.u32 cidx, tmp -> g"); e("cmp.ge g, k -> p2"); e("branch.if p2, ska")
    e("add.u32 idx, roff -> g"); e("cmp.ge g, m -> p2"); e("branch.if p2, ska")
    e("add.u32 cidx, tmp -> g"); e("mul.u32 g, lda -> g")
    e("add.u32 g, idx -> g"); e("add.u32 g, roff -> g")
    e("mul.wide g, 4 -> off"); e("add.ptr A, off -> pa")
    e("ld.global.v4 pa -> a0, a1, a2, a3")
    e("label ska")
    e("mul.u32 tmp, %d -> g" % PAD_A); e("add.u32 g, roff -> g")
    e("mul.wide g, 4 -> off"); e("add.ptr sa, off -> pa")
    for i in range(4):
        e(f"st.shared pa, a{i}")
        if i < 3:
            e("add.u32 g, one -> g"); e("mul.wide g, 4 -> off"); e("add.ptr sa, off -> pa")
    e("add.u32 gi, one -> gi"); e("branch fa")
    e("label fad")
    # ---- fill Bs[col][k]: 512 v4-groups ----
    e("set.imm 0 -> gi")
    e("label fb")
    e("cmp.ge gi, 8 -> p"); e("branch.if p, fbd")
    e("mul.u32 gi, s64 -> g"); e("add.u32 g, lt -> g")
    e("and.u32 g, 63 -> tmp")                               # col 0..63
    e("shr.u32 g, 6 -> roff"); e("mul.u32 roff, 4 -> roff")  # k offset 0..28
    for i in range(4):
        e(f"zero.f32 -> a{i}")
    e("add.u32 cidx, roff -> kk2")
    e("cmp.ge kk2, k -> p2"); e("branch.if p2, skb")
    e("mul.u32 tmp, ldb -> g"); e("add.u32 g, kk2 -> g")
    e("mul.wide g, 4 -> off"); e("add.ptr B, off -> pb")
    e("ld.global.v4 pb -> a0, a1, a2, a3")
    e("label skb")
    e("mul.u32 tmp, %d -> g" % PAD_B); e("add.u32 g, roff -> g")
    e("mul.wide g, 4 -> off"); e("add.ptr sb, off -> pb")
    for i in range(4):
        e(f"st.shared pb, a{i}")
        if i < 3:
            e("add.u32 g, one -> g"); e("mul.wide g, 4 -> off"); e("add.ptr sb, off -> pb")
    e("add.u32 gi, one -> gi"); e("branch fb")
    e("label fbd")
    e("bar.sync")
    # ---- accumulate ----
    e("set.imm 0 -> g")                                     # g = kk
    e("label acc")
    e("cmp.ge g, thr -> p"); e("branch.if p, accd")
    e("mul.u32 g, %d -> idx" % PAD_A)
    for r in range(AC):
        e("add.u32 idx, ty8 -> tmp")
        if r:
            e(f"add.u32 tmp, {r} -> tmp")
        e("mul.wide tmp, 4 -> off"); e("add.ptr sa, off -> pa")
        e(f"ld.shared pa -> a{r}")
    for c in range(AC):
        e("add.u32 tx8, %d -> tmp" % c)
        e("mul.u32 tmp, %d -> tmp" % PAD_B)
        e("add.u32 tmp, g -> tmp")
        e("mul.wide tmp, 4 -> off"); e("add.ptr sb, off -> pb")
        e(f"ld.shared pb -> b{c}")
    for r in range(AC):
        for c in range(AC):
            e(f"mul.f32 a{r}, b{c} -> vt")
            e(f"add.f32 acc{r}{c}, vt -> acc{r}{c}")
    e("add.u32 g, one -> g"); e("branch acc")
    e("label accd")
    e("bar.sync")
    e("add.u32 cidx, thr -> cidx")
    e("branch kloop")
    e("label kdone")
    # ---- store ----
    for r in range(AC):
        for c in range(AC):
            e("add.u32 tmp, %d -> tmp" % 0) if False else None
            e("ctaid.x -> tmp"); e("mul.u32 tmp, 64 -> tmp")
            e("add.u32 tmp, tx8 -> tmp"); e("add.u32 tmp, %d -> tmp" % c)
            e("mul.u32 tmp, ldc -> tmp")
            e("ctaid.y -> g"); e("mul.u32 g, 64 -> g")
            e("add.u32 g, ty8 -> g"); e("add.u32 g, %d -> g" % r)
            e("add.u32 tmp, g -> tmp")
            e("mul.wide tmp, 4 -> off"); e("add.ptr C, off -> pb")
            e(f"mul.f32 acc{r}{c}, alpha -> vt")
            e("load.f32 pb -> vold"); e("mul.f32 vold, beta -> vold")
            e("add.f32 vt, vold -> vt"); e("store.f32 pb, vt")
    e("ret")
    return "\n".join(P)

out = [".otx 1", ".arch sm_35", ".entry oc_gemm_wide"]
for nm, ty in [("A","u64"),("B","u64"),("C","u64"),("m","u32"),("n","u32"),("k","u32"),
               ("lda","u32"),("ldb","u32"),("ldc","u32"),("alpha","f32"),("beta","f32")]:
    out.append(f".param {nm} {ty}")
out.append(f".shared As {KL*PAD_A*4}")
out.append(f".shared Bs {T*PAD_B*4}")
out.append(regs()); out.append("---"); out.append(body())
print("\n".join(out))
