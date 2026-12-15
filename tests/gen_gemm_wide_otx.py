#!/usr/bin/env python3
"""oc_gemm_wide - 64x64 tile, 8x8 accumulators per thread, 64 threads (spec/oc-0022).

Per inner iteration: 16 shared loads feed 128 FLOP (was 8 loads for 32 FLOP).
Scalar shared accesses only: stride 65 and 33 are both odd, so a .v4 store or load
there is silently dropped (spec/oc-0017 §34).
"""
T, KL, NT = 64, 32, 8          # tile, k-block, threads per side
# Strides are 64, not 65/33. RE finding (spec/re/libcublas-gemm-kernels.md section 3): cuBLAS issues
# LDS.128 in the inner loop - ~52 of them for 520 FFMA - while we issued 16 SCALAR LDS for 64 FFMA.
# An odd stride cannot be 16-byte aligned, so vectorised shared loads were impossible by construction.
PAD_A, PAD_B = 64, 64
AC = T // NT                   # 8 accumulators per side
P = []

def e(x): P.append("  " + x)

def regs():
    o = [".reg tx u32", ".reg ty u32", ".reg lt u32", ".reg gi u32", ".reg g u32",
         ".reg cidx u32", ".reg roff u32", ".reg idx u32", ".reg tmp u32",
         ".reg one u32", ".reg four u32", ".reg s64 u32", ".reg r16 u32",
         ".reg ty8 u32", ".reg tx8 u32", ".reg thr u32", ".reg kk2 u32",
         ".reg it u32", ".reg kn u32", ".reg c0 u32",
         ".reg sa u64", ".reg sb u64", ".reg pc u64", ".reg pa u64", ".reg pb u64", ".reg off u64",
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
    # THE FIX (spec/oc-0022 section 9): the A-fill row base is the tile's absolute row0 =
    # ctaid.y*64. It must NOT include ty8: the group index g already selects the row quad
    # (roff = (g&15)*4), so mixing in ty8 double-counted the thread and left rows 32..63
    # never written, while other rows were written by four different threads.
    e("ctaid.y -> g"); e("mul.u32 g, 64 -> g"); e("add.u32 g, 0 -> idx")  # row0
    # c0 = the tile's absolute column base. Without it every x-block read B from tile 0, so the
    # first tile was right and every other one was a copy of it. (spec/oc-0022 section 9)
    e("ctaid.x -> g"); e("mul.u32 g, 64 -> g"); e("add.u32 g, 0 -> c0")      # col base
    e("ctaid.x -> g"); e("mul.u32 g, 64 -> g"); e("add.u32 g, tx8 -> tmp")  # col0
    for i in range(AC):
        for j in range(AC):
            e(f"zero.f32 -> acc{i}{j}")
    e("shared.addr As -> sa"); e("shared.addr Bs -> sb")
    # A COUNTED loop (iteration vs k-block count) rather than "offset vs k". The previous form ran
    # the body exactly once and then stopped, which read as an exact answer for the first k-block
    # and nothing after it - the most expensive kind of wrong (spec/oc-0022 section 9).
    e("shr.u32 k, 5 -> kn")           # k-blocks; k is a multiple of 32 under the shape gate
    e("set.imm 0 -> cidx")            # k0 offset
    e("set.imm 0 -> it")              # iteration
    e("label kloop"); e("cmp.ge it, kn -> p"); e("branch.if p, kdone")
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
    # THE FIX: As is [k][row] with the row ABSOLUTE within the tile (0..63), and the
    # accumulate reads As[kk][ty8 + r]. The store therefore needs idx (= ctaid.y*64 + ty8),
    # not just roff - without it every thread in a row band wrote the same rows and the
    # last writer won. (spec/oc-0022 section 9)
    e("mul.u32 tmp, %d -> g" % PAD_A); e("add.u32 g, roff -> g")
    e("mul.wide g, 4 -> off"); e("add.ptr sa, off -> pa")
    for i in range(4):
        e(f"st.shared pa, a{i}")
        if i < 3:
            e("add.u32 g, one -> g"); e("mul.wide g, 4 -> off"); e("add.ptr sa, off -> pa")
    e("add.u32 gi, one -> gi"); e("branch fa")
    e("label fad")
    # ---- fill Bs[k][col]: transposed on the way in, so the accumulate reads 8 contiguous floats ----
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
    e("add.u32 tmp, c0 -> g"); e("mul.u32 g, ldb -> g"); e("add.u32 g, kk2 -> g")
    e("mul.wide g, 4 -> off"); e("add.ptr B, off -> pb")
    e("ld.global.v4 pb -> a0, a1, a2, a3")
    e("label skb")
    # Bs[k][col]: four scalar stores down a k-column. Stores are cheap relative to the inner loop's
    # loads, and this transposition is what lets the accumulate issue LDS.128.
    for i in range(4):
        e("add.u32 roff, %d -> g" % i)
        e("mul.u32 g, %d -> g" % PAD_B); e("add.u32 g, tmp -> g")
        e("mul.wide g, 4 -> off"); e("add.ptr sb, off -> pb")
        e("st.shared pb, a%d" % i)
    e("add.u32 gi, one -> gi"); e("branch fb")
    e("label fbd")
    e("bar.sync")
    # ---- accumulate ----
    e("set.imm 0 -> g")                                     # g = kk
    e("label acc")
    e("cmp.ge g, thr -> p"); e("branch.if p, accd")
    # Scratch must NOT be idx: idx is the A-fill row base (ctaid.y*64) and the accumulate runs
    # BEFORE the next iteration's fill. Using it here meant every iteration after the first saw
    # idx = 31*65, failed the row bounds check, and filled the tile with zeros - so the loop ran
    # kn times and still contributed only the first k-block. (spec/oc-0022 section 9)
    e("mul.u32 g, %d -> kk2" % PAD_A)          # k * 64: this k row's base, and 64 floats is 16B aligned
    # A: the 8 rows this thread owns are contiguous in [k][row], so two 128-bit loads cover them.
    e("add.u32 kk2, ty8 -> tmp")
    e("mul.wide tmp, 4 -> off"); e("add.ptr sa, off -> pa")
    e("ld.shared.v4 pa -> a0, a1, a2, a3")
    e("add.u32 tmp, four -> tmp")
    e("mul.wide tmp, 4 -> off"); e("add.ptr sa, off -> pa")
    e("ld.shared.v4 pa -> a4, a5, a6, a7")
    # B: [k][col], so the same eight columns are contiguous too.
    e("add.u32 kk2, tx8 -> tmp")
    e("mul.wide tmp, 4 -> off"); e("add.ptr sb, off -> pb")
    e("ld.shared.v4 pb -> b0, b1, b2, b3")
    e("add.u32 tmp, four -> tmp")
    e("mul.wide tmp, 4 -> off"); e("add.ptr sb, off -> pb")
    e("ld.shared.v4 pb -> b4, b5, b6, b7")
    for r in range(AC):
        for c in range(AC):
            e(f"mul.f32 a{r}, b{c} -> vt")
            e(f"add.f32 acc{r}{c}, vt -> acc{r}{c}")
    e("add.u32 g, one -> g"); e("branch acc")
    e("label accd")
    e("bar.sync")
    e("add.u32 it, one -> it"); e("add.u32 cidx, thr -> cidx")
    e("branch kloop")
    e("label kdone")
    # ---- store: vectorised epilogue ----
    # 8 rows per thread are CONTIGUOUS in column-major C, so each column is two 128-bit loads and two
    # 128-bit stores instead of 8 scalar pairs, and the address arithmetic is hoisted out of the r loop
    # (64 recomputations of ctaid became 8). Requires ldc % 4 == 0, which the dispatch gate enforces.
    for c in range(AC):
        e("add.u32 c0, tx8 -> tmp"); e("add.u32 tmp, %d -> tmp" % c)   # absolute column
        e("mul.u32 tmp, ldc -> tmp")
        e("add.u32 tmp, idx -> tmp"); e("add.u32 tmp, ty8 -> tmp")     # + absolute row
        e("mul.wide tmp, 4 -> off"); e("add.ptr C, off -> pb")
        e("ld.global.v4 pb -> a0, a1, a2, a3")
        e("add.u32 tmp, four -> tmp")
        e("mul.wide tmp, 4 -> off"); e("add.ptr C, off -> pc")
        e("ld.global.v4 pc -> a4, a5, a6, a7")
        for r in range(AC):
            e(f"mul.f32 acc{r}{c}, alpha -> vt")
            e(f"mul.f32 a{r}, beta -> a{r}")
            e(f"add.f32 vt, a{r} -> a{r}")
        e("add.u32 tmp, 0 -> tmp") if False else None
        e("sub.u32 tmp, four -> tmp")
        e("mul.wide tmp, 4 -> off"); e("add.ptr C, off -> pb")
        e("st.global.v4 pb, a0, a1, a2, a3")
        e("add.u32 tmp, four -> tmp")
        e("mul.wide tmp, 4 -> off"); e("add.ptr C, off -> pb")
        e("st.global.v4 pb, a4, a5, a6, a7")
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
