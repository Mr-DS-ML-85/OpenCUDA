#!/usr/bin/env python3
"""oc_gemm_wide3 - 128x64 tile, k-block 8, two-stage double buffering, conflict-free B mapping.

THE B MAPPING (spec/oc-0022 section 17). A warp issues 8 threads x 16 B = 128 B = exactly one bank cycle,
so its eight addresses must cover eight DISTINCT 16 B groups. Owning columns 8tx..8tx+7 gives groups 2tx -
four distinct, a 2-way conflict. Owning 4tx..4tx+3 and 4tx+32..4tx+35 gives groups tx - all eight.
Paired A/B on identical conditions, three runs each: 3746/3739/3694 vs 3307/3286/3286 GFLOP/s, +13%.

This is the last structural parameter copied from the vendor measurement in
`spec/re/libcublas-gemm-kernels.md`:

    ampere_sgemm_128x64_nn  SHARED 12 544 == 2 x (A 128x8x4 = 4096 + B 8x64x4 = 2048 = 6144) + 256
    FFMA 520 == 512 + 8  ->  k unrolled 8 deep inside one stage
    LDGSTS 0             ->  no cp.async: global loads stage through REGISTERS, then STS

So the pipeline is the classic one, and it is what the vendor's SASS actually does:

    prologue:  LDG block 0 -> registers -> STS -> buffer 0 -> bar.sync
    loop:      LDG block kb -> registers        (in flight during the compute below)
               FFMA on buffer cur               (8 k-steps, unrolled, 512 FFMA)
               STS registers -> buffer cur^1
               bar.sync; cur ^= 1
    tail:      FFMA on the last buffer

The prefetched tile lives in 12 registers (A: 2 x v4, B: 1 x v4) rather than in shared, which is why this
fits in 12 KB of shared where our single-buffered k-block-32 kernel needs 24 KB.

Gate (stricter than wide2): m % 128 == 0, n % 64 == 0, k % 8 == 0, and 16-byte-aligned strides. The dispatch
keeps `wide2` for the shapes this refuses, so nothing regresses.
"""
TR, TC, KL = 128, 64, 8      # tile rows/cols, k per STAGE
TX, TY = 8, 16               # threads in x (cols), in y (rows)
AC = 8                       # 8x8 accumulators per thread
PA, PB = TR, TC              # shared strides (floats)
STAGE_A = KL * PA            # 1024 floats = 4 KB per A stage
STAGE_B = KL * PB            # 512 floats  = 2 KB per B stage
P = []

def e(x):
    P.append("  " + x)

def regs():
    ints = [".reg tx u32", ".reg ty u32", ".reg lt u32", ".reg g u32", ".reg roff u32",
            ".reg kq u32", ".reg idx u32", ".reg c0 u32", ".reg col u32",
            ".reg kkb u32", ".reg kb u32", ".reg nkb u32", ".reg cur u32", ".reg nxt u32",
            ".reg boff u64", ".reg tmp u32", ".reg n1 u32", ".reg n2 u32",
            ".reg abas u32", ".reg bbas u32",
            ".reg one u32", ".reg four u32", ".reg s128 u32", ".reg thr u32", ".reg eighth u32",
            ".reg ty8 u32", ".reg tx8 u32"]
    fl = [".reg a0 f32"] + [f".reg a{i} f32" for i in range(1, 8)]
    fl += [f".reg b{i} f32" for i in range(8)]
    fl += [f".reg p{i} f32" for i in range(8)]      # prefetched A (2 x v4)
    fl += [f".reg q{i} f32" for i in range(4)]      # prefetched B (1 x v4)
    fl += [".reg vt f32", ".reg zero f32"]
    fl += [f".reg acc{i}{j} f32" for i in range(AC) for j in range(AC)]
    ptrs = [".reg sa u64", ".reg sb u64", ".reg pa u64", ".reg pb u64", ".reg pc u64", ".reg off u64"]
    return "\n".join(ints + fl + ptrs + [".pred p", ".pred p2"])

def ldg_block():
    """LDG stage `kb` into p0..p7 (A) and q0..q3 (B). Called with kb in a register."""
    e("mul.u32 kb, eighth -> kkb")                       # kb * 8 = absolute k offset
    for gi in (0, 1):
        e("add.u32 lt, 0 -> g")
        if gi:
            e("add.u32 g, s128 -> g")
        e("and.u32 g, 31 -> roff"); e("mul.u32 roff, 4 -> roff")
        e("shr.u32 g, 5 -> kq")
        e("add.u32 kkb, kq -> n1")
        e("mul.u32 n1, lda -> n2"); e("add.u32 n2, idx -> n2"); e("add.u32 n2, roff -> n2")
        e("mul.wide n2, 4 -> off"); e("add.ptr A, off -> pa")
        e("ld.global.v4 pa -> p%d, p%d, p%d, p%d" % (4*gi, 4*gi+1, 4*gi+2, 4*gi+3))
    # B: one group per thread
    e("and.u32 lt, 63 -> col")
    e("shr.u32 lt, 6 -> kq"); e("mul.u32 kq, 4 -> kq")
    e("add.u32 kkb, kq -> n1")
    e("add.u32 col, c0 -> n2")
    e("mul.u32 n2, ldb -> n2"); e("add.u32 n2, n1 -> n2")
    e("mul.wide n2, 4 -> off"); e("add.ptr B, off -> pb")
    e("ld.global.v4 pb -> q0, q1, q2, q3")

def sts_block():
    """Store p/q into the buffer selected by `nxt` (0 or 1).

    A and B are DIFFERENT shared arrays, so each stage base is scaled by its own array's stage size.
    Scaling both by STAGE_A - as the first draft did - put every odd B stage past the end of Bs.
    """
    e("mul.u32 nxt, %d -> abas" % STAGE_A)
    e("mul.u32 nxt, %d -> bbas" % STAGE_B)
    for gi in (0, 1):
        e("add.u32 lt, 0 -> g")
        if gi:
            e("add.u32 g, s128 -> g")
        e("and.u32 g, 31 -> roff"); e("mul.u32 roff, 4 -> roff")
        e("shr.u32 g, 5 -> kq")
        e("mul.u32 kq, %d -> n1" % PA)                    # kq * 128
        e("add.u32 n1, roff -> n1")
        e("add.u32 n1, abas -> n1")                       # + A stage base (floats)
        for i in range(4):
            e("add.u32 n1, %d -> n2" % i)
            e("mul.wide n2, 4 -> off"); e("add.ptr sa, off -> pa")
            e("st.shared pa, p%d" % (4*gi + i))
    e("and.u32 lt, 63 -> col")
    e("shr.u32 lt, 6 -> kq"); e("mul.u32 kq, 4 -> kq")
    e("add.u32 bbas, 0 -> n1")                        # B has its own array and its own base
    for i in range(4):
        e("add.u32 kq, %d -> n2" % i)
        e("mul.u32 n2, %d -> n2" % PB); e("add.u32 n2, col -> n2")
        e("add.u32 n2, n1 -> n2")
        e("mul.wide n2, 4 -> off"); e("add.ptr sb, off -> pb")
        e("st.shared pb, q%d" % i)

def compute():
    """8 k-steps, unrolled: 8 x (4 LDS.128 + 64 FFMA) = 512 FFMA per stage, as the vendor has."""
    e("mul.u32 cur, %d -> abas" % STAGE_A)
    e("mul.u32 cur, %d -> bbas" % STAGE_B)
    for k in range(KL):
        e("add.u32 abas, %d -> n1" % (k * PA))            # + k*128 within the A stage
        e("add.u32 n1, ty8 -> n1")
        e("mul.wide n1, 4 -> off"); e("add.ptr sa, off -> pa")
        e("ld.shared.v4 pa -> a0, a1, a2, a3")
        e("add.u32 n1, four -> n1")
        e("mul.wide n1, 4 -> off"); e("add.ptr sa, off -> pa")
        e("ld.shared.v4 pa -> a4, a5, a6, a7")
        e("add.u32 bbas, %d -> n1" % (k * PB))
        e("add.u32 n1, tx8 -> n1")                        # columns 4tx .. 4tx+3
        e("mul.wide n1, 4 -> off"); e("add.ptr sb, off -> pb")
        e("ld.shared.v4 pb -> b0, b1, b2, b3")
        e("add.u32 n1, thr -> n1")                        # + 32: columns 4tx+32 .. 4tx+35
        e("mul.wide n1, 4 -> off"); e("add.ptr sb, off -> pb")
        e("ld.shared.v4 pb -> b4, b5, b6, b7")
        for r in range(AC):
            for c in range(AC):
                e(f"mul.f32 a{r}, b{c} -> vt")
                e(f"add.f32 acc{r}{c}, vt -> acc{r}{c}")

def body():
    e("set.imm 1 -> one"); e("set.imm 4 -> four"); e("set.imm 8 -> eighth")
    e("set.imm 128 -> s128"); e("set.imm 32 -> thr")
    e("zero.f32 -> zero")
    e("tid.x -> tx"); e("tid.y -> ty")
    e("mul.u32 ty, 8 -> lt"); e("add.u32 lt, tx -> lt")
    e("mul.u32 ty, 8 -> ty8"); e("mul.u32 tx, 4 -> tx8")   # tx8 = tx*4: conflict-free B map
    e("ctaid.y -> g"); e("mul.u32 g, 128 -> g"); e("add.u32 g, 0 -> idx")
    e("ctaid.x -> g"); e("mul.u32 g, 64 -> g"); e("add.u32 g, 0 -> c0")
    for i in range(AC):
        for j in range(AC):
            e(f"zero.f32 -> acc{i}{j}")
    e("shared.addr As -> sa"); e("shared.addr Bs -> sb")
    e("add.u32 k, 7 -> nkb"); e("shr.u32 nkb, 3 -> nkb")   # ceil(k / 8)
    # ---- prologue: block 0 into buffer 0 ----
    e("set.imm 0 -> kb"); ldg_block()
    e("set.imm 0 -> cur"); e("set.imm 0 -> nxt"); sts_block()
    e("bar.sync")
    e("set.imm 1 -> kb")
    e("label ploop")
    e("cmp.ge kb, nkb -> p"); e("branch.if p, ptail")
    ldg_block()                                            # in flight during the compute
    compute()
    e("set.imm 1 -> nxt"); e("sub.u32 nxt, cur -> nxt")     # nxt = 1 - cur
    sts_block()
    e("bar.sync")
    e("set.imm 1 -> nxt"); e("sub.u32 nxt, cur -> nxt")
    e("add.u32 nxt, 0 -> cur")
    e("add.u32 kb, one -> kb")
    e("branch ploop")
    e("label ptail")
    compute()
    # ---- epilogue: 8 contiguous rows per column, two 128-bit accesses each ----
    for c in range(AC):
        # column mapping must match the accumulate exactly: 4tx+c, then 4tx+32+(c-4)
        e("add.u32 c0, tx8 -> tmp"); e("add.u32 tmp, %d -> tmp" % (c if c < 4 else 32 + c - 4))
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

out = [".otx 1", ".arch sm_35", ".entry oc_gemm_wide3"]
for nm, ty in [("A", "u64"), ("B", "u64"), ("C", "u64"), ("m", "u32"), ("n", "u32"), ("k", "u32"),
               ("lda", "u32"), ("ldb", "u32"), ("ldc", "u32"), ("alpha", "f32"), ("beta", "f32")]:
    out.append(f".param {nm} {ty}")
out.append(f".shared As {2 * STAGE_A * 4}")
out.append(f".shared Bs {2 * STAGE_B * 4}")
out.append(regs()); out.append("---"); out.append(body())
print("\n".join(out))
