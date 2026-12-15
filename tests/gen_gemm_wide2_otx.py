#!/usr/bin/env python3
"""oc_gemm_wide2 - 128x64 tile, 8x8 accumulators per thread, 128 threads.

Every parameter is copied from the vendor measurement in `spec/re/libcublas-gemm-kernels.md`:

    ampere_sgemm_128x64_nn   REG 122   SHARED 12 544 = 2 x (A 128x8x4 + B 64x8x4 = 6144) + 256
    64 accumulators per thread = (128*64)/128
    inner loop: vector shared loads, 4 per 64 FFMA (LDS.128 in the vendor's SASS)

Differences from `oc_gemm_wide` (64x64), and nothing else:

    rows per tile    64 -> 128    half as many row blocks, so half the global A traffic
    threads          64 -> 128    16 in y, 8 in x
    rows per thread   8 ->   8
    shared         16 KB -> 24 KB A 32x128 (16 KB), B 32x64 (8 KB)

The k-block stays 32 and buffering stays single. Double buffering is the next vendor-specified step and it
needs a pipeline rather than a constant change; leaving it out keeps this change measurable on its own.
"""
TR, TC, KL = 128, 64, 32
TX, TY = 8, 16
AC = 8
PA, PB = TR, TC          # shared strides, both 16-byte aligned
P = []

def e(x):
    P.append("  " + x)

def regs():
    o = [".reg tx u32", ".reg ty u32", ".reg lt u32", ".reg gi u32", ".reg g u32",
         ".reg roff u32", ".reg idx u32", ".reg c0 u32", ".reg kk2 u32", ".reg tmp u32",
         ".reg n1 u32", ".reg n2 u32", ".reg n3 u32",
         ".reg one u32", ".reg four u32", ".reg s128 u32", ".reg thr u32",
         ".reg it u32", ".reg kn u32", ".reg ty8 u32", ".reg tx8 u32",
         ".reg sa u64", ".reg sb u64", ".reg pa u64", ".reg pb u64", ".reg pc u64", ".reg off u64",
         ".reg a0 f32"]
    o += [f".reg a{i} f32" for i in range(1, 8)]
    o += [f".reg b{i} f32" for i in range(8)]
    o += [".reg vt f32", ".reg zero f32"]
    o += [f".reg acc{i}{j} f32" for i in range(AC) for j in range(AC)]
    o += [".pred p", ".pred p2"]
    return "\n".join(o)

def body():
    e("set.imm 1 -> one"); e("set.imm 4 -> four"); e("set.imm 128 -> s128"); e("set.imm 32 -> thr")
    e("zero.f32 -> zero")
    e("tid.x -> tx"); e("tid.y -> ty")
    e("mul.u32 ty, 8 -> lt"); e("add.u32 lt, tx -> lt")
    e("mul.u32 ty, 8 -> ty8"); e("mul.u32 tx, 8 -> tx8")
    e("ctaid.y -> g"); e("mul.u32 g, 128 -> g"); e("add.u32 g, 0 -> idx")
    e("ctaid.x -> g"); e("mul.u32 g, 64 -> g"); e("add.u32 g, 0 -> c0")
    for i in range(AC):
        for j in range(AC):
            e(f"zero.f32 -> acc{i}{j}")
    e("shared.addr As -> sa"); e("shared.addr Bs -> sb")
    e("shr.u32 k, 5 -> kn")
    e("set.imm 0 -> it")
    e("label kloop")
    e("cmp.ge it, kn -> p"); e("branch.if p, kdone")
    e("mul.u32 it, thr -> kk2")

    # ---- fill As[k][row]: 1024 v4 groups, 8 per thread ----
    e("set.imm 0 -> gi")
    e("label fa")
    e("cmp.ge gi, 8 -> p"); e("branch.if p, fad")
    e("mul.u32 gi, s128 -> g"); e("add.u32 g, lt -> g")
    e("and.u32 g, 31 -> roff"); e("mul.u32 roff, 4 -> roff")
    e("shr.u32 g, 5 -> n1")                     # k within this block
    e("mul.u32 n1, %d -> n2" % PA)              # destination base
    for i in range(4):
        e(f"zero.f32 -> a{i}")
    e("add.u32 kk2, n1 -> n3"); e("cmp.ge n3, k -> p2"); e("branch.if p2, fa_st")
    e("add.u32 idx, roff -> tmp"); e("add.u32 tmp, 3 -> tmp")
    e("cmp.ge tmp, m -> p2"); e("branch.if p2, fa_st")
    e("mul.u32 n3, lda -> n3"); e("add.u32 n3, idx -> n3"); e("add.u32 n3, roff -> n3")
    e("mul.wide n3, 4 -> off"); e("add.ptr A, off -> pa")
    e("ld.global.v4 pa -> a0, a1, a2, a3")
    e("label fa_st")
    for i in range(4):
        e("add.u32 n2, roff -> n3")
        if i:
            e(f"add.u32 n3, {i} -> n3")
        e("mul.wide n3, 4 -> off"); e("add.ptr sa, off -> pa")
        e(f"st.shared pa, a{i}")
    e("add.u32 gi, one -> gi"); e("branch fa")
    e("label fad")

    # ---- fill Bs[k][col]: 512 v4 groups, 4 per thread ----
    e("set.imm 0 -> gi")
    e("label fb")
    e("cmp.ge gi, 4 -> p"); e("branch.if p, fbd")
    e("mul.u32 gi, s128 -> g"); e("add.u32 g, lt -> g")
    e("and.u32 g, 63 -> n1")                    # column within tile
    e("shr.u32 g, 6 -> n2"); e("mul.u32 n2, 4 -> roff")   # k offset within block
    for i in range(4):
        e(f"zero.f32 -> a{i}")
    e("add.u32 kk2, roff -> n3"); e("cmp.ge n3, k -> p2"); e("branch.if p2, fb_st")
    e("add.u32 n1, c0 -> tmp"); e("mul.u32 tmp, ldb -> tmp"); e("add.u32 tmp, n3 -> tmp")
    e("mul.wide tmp, 4 -> off"); e("add.ptr B, off -> pb")
    e("ld.global.v4 pb -> a0, a1, a2, a3")
    e("label fb_st")
    for i in range(4):
        e("add.u32 roff, %d -> n3" % i)
        e("mul.u32 n3, %d -> n3" % PB); e("add.u32 n3, n1 -> n3")
        e("mul.wide n3, 4 -> off"); e("add.ptr sb, off -> pb")
        e(f"st.shared pb, a{i}")
    e("add.u32 gi, one -> gi"); e("branch fb")
    e("label fbd")
    e("bar.sync")

    # ---- accumulate: four LDS.128 per 64 FFMA, as the vendor's SASS does ----
    e("set.imm 0 -> g")
    e("label acc")
    e("cmp.ge g, thr -> p"); e("branch.if p, accd")
    e("mul.u32 g, %d -> n1" % PA)
    e("add.u32 n1, ty8 -> n3")
    e("mul.wide n3, 4 -> off"); e("add.ptr sa, off -> pa")
    e("ld.shared.v4 pa -> a0, a1, a2, a3")
    e("add.u32 n3, four -> n3")
    e("mul.wide n3, 4 -> off"); e("add.ptr sa, off -> pa")
    e("ld.shared.v4 pa -> a4, a5, a6, a7")
    e("mul.u32 g, %d -> n1" % PB)
    e("add.u32 n1, tx8 -> n3")
    e("mul.wide n3, 4 -> off"); e("add.ptr sb, off -> pb")
    e("ld.shared.v4 pb -> b0, b1, b2, b3")
    e("add.u32 n3, four -> n3")
    e("mul.wide n3, 4 -> off"); e("add.ptr sb, off -> pb")
    e("ld.shared.v4 pb -> b4, b5, b6, b7")
    for r in range(AC):
        for c in range(AC):
            e(f"mul.f32 a{r}, b{c} -> vt")
            e(f"add.f32 acc{r}{c}, vt -> acc{r}{c}")
    e("add.u32 g, one -> g"); e("branch acc")
    e("label accd")
    e("bar.sync")
    e("add.u32 it, one -> it"); e("branch kloop")
    e("label kdone")

    # ---- store: 8 contiguous rows per column, two 128-bit accesses each ----
    for c in range(AC):
        e("add.u32 c0, tx8 -> tmp"); e("add.u32 tmp, %d -> tmp" % c)
        e("mul.u32 tmp, ldc -> tmp"); e("add.u32 tmp, idx -> tmp"); e("add.u32 tmp, ty8 -> tmp")
        e("mul.wide tmp, 4 -> off"); e("add.ptr C, off -> pb")
        e("ld.global.v4 pb -> a0, a1, a2, a3")
        e("add.u32 tmp, four -> tmp")
        e("mul.wide tmp, 4 -> off"); e("add.ptr C, off -> pc")
        e("ld.global.v4 pc -> a4, a5, a6, a7")
        for r in range(AC):
            e(f"mul.f32 acc{r}{c}, alpha -> vt")
            e(f"mul.f32 a{r}, beta -> a{r}")
            e(f"add.f32 vt, a{r} -> a{r}")
        e("sub.u32 tmp, four -> tmp")
        e("mul.wide tmp, 4 -> off"); e("add.ptr C, off -> pb")
        e("st.global.v4 pb, a0, a1, a2, a3")
        e("add.u32 tmp, four -> tmp")
        e("mul.wide tmp, 4 -> off"); e("add.ptr C, off -> pb")
        e("st.global.v4 pb, a4, a5, a6, a7")
    e("ret")
    return "\n".join(P)

out = [".otx 1", ".arch sm_35", ".entry oc_gemm_wide2"]
for nm, ty in [("A", "u64"), ("B", "u64"), ("C", "u64"), ("m", "u32"), ("n", "u32"), ("k", "u32"),
               ("lda", "u32"), ("ldb", "u32"), ("ldc", "u32"), ("alpha", "f32"), ("beta", "f32")]:
    out.append(f".param {nm} {ty}")
out.append(f".shared As {KL*PA*4}")
out.append(f".shared Bs {KL*PB*4}")
out.append(regs()); out.append("---"); out.append(body())
print("\n".join(out))
