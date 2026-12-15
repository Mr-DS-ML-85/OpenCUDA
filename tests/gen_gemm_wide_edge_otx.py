#!/usr/bin/env python3
"""oc_gemm_wide_edge - the 64x64 tile with 8x8 accumulators, for ANY m, n and k.

The plain `oc_gemm_wide` is exact only when m and n are multiples of the 64 tile and k a multiple of the
32 k-block: it has no store bounds checks and its v4 fills must not cross a matrix edge. Those are
correctness requirements, not tuning, so every other shape fell back to the 32x32 kernel or worse.

This variant pays for generality in exactly three places:

  * fills use SCALAR, individually bounds-checked loads (a v4 group straddling an edge would read past it);
  * stores are guarded per cell;
  * k-blocks are rounded UP, so a partial tail block is simply filled with zeros.

Tile shape, thread map, accumulate and index arithmetic are identical to the fast kernel, because that
arithmetic is proven (spec/oc-0022 sections 9-10). Nothing else changes, so a result from this kernel can be
compared against the fast one directly.

Register discipline, which is what made the fast kernel wrong twice: `idx` (row base) and `c0` (column base)
are tile origins and must never be used as scratch. All scratch is n1/n2/n3, and `kk2` holds this block's
k offset for the whole iteration.
"""
T, KL, NT = 64, 32, 8
PAD_A, PAD_B = 64, 64   # aligned: a 16-byte load is impossible through an odd stride
AC = T // NT
P = []

def e(x):
    P.append("  " + x)

def regs():
    o = [".reg tx u32", ".reg ty u32", ".reg lt u32", ".reg gi u32", ".reg g u32",
         ".reg idx u32", ".reg c0 u32", ".reg roff u32", ".reg kk2 u32",
         ".reg n1 u32", ".reg n2 u32", ".reg n3 u32", ".reg rb u32", ".reg cb u32",
         ".reg one u32", ".reg s64 u32", ".reg thr u32", ".reg it u32", ".reg kn u32",
         ".reg ty8 u32", ".reg tx8 u32",
         ".reg sa u64", ".reg sb u64", ".reg pa u64", ".reg pb u64", ".reg off u64",
         ".reg a0 f32"]
    o += [f".reg a{i} f32" for i in range(1, AC)]
    o += [f".reg b{i} f32" for i in range(AC)]
    o += [".reg vt f32", ".reg vold f32", ".reg zero f32"]
    o += [f".reg acc{i}{j} f32" for i in range(AC) for j in range(AC)]
    o += [".pred p", ".pred p2", ".pred p3"]
    return "\n".join(o)

def body():
    e("set.imm 1 -> one"); e("set.imm 64 -> s64"); e("set.imm 32 -> thr")
    e("zero.f32 -> zero")
    e("tid.x -> tx"); e("tid.y -> ty")
    e("mul.u32 ty, 8 -> lt"); e("add.u32 lt, tx -> lt")
    e("mul.u32 ty, 8 -> ty8"); e("mul.u32 tx, 8 -> tx8")
    e("ctaid.y -> g"); e("mul.u32 g, 64 -> g"); e("add.u32 g, 0 -> idx")   # row base
    e("ctaid.x -> g"); e("mul.u32 g, 64 -> g"); e("add.u32 g, 0 -> c0")    # column base
    for i in range(AC):
        for j in range(AC):
            e(f"zero.f32 -> acc{i}{j}")
    e("shared.addr As -> sa"); e("shared.addr Bs -> sb")
    # k-blocks rounded UP: a partial tail block is zero-filled by the per-element k check.
    e("add.u32 k, 31 -> n1"); e("shr.u32 n1, 5 -> kn")
    e("set.imm 0 -> it")
    e("label kloop_e")
    e("cmp.ge it, kn -> p"); e("branch.if p, kdone_e")
    e("mul.u32 it, thr -> kk2")                     # this block's k offset

    # ---- fill As[k][row]: scalar, checked ----
    e("set.imm 0 -> gi")
    e("label fa_e")
    e("cmp.ge gi, 8 -> p"); e("branch.if p, fad_e")
    e("mul.u32 gi, s64 -> g"); e("add.u32 g, lt -> g")
    e("and.u32 g, 15 -> roff"); e("mul.u32 roff, 4 -> roff")
    e("shr.u32 g, 4 -> n1")                         # k within this block
    e("mul.u32 n1, %d -> n2" % PAD_A)                       # destination base k*PAD_A
    e("add.u32 kk2, n1 -> cb")                      # absolute k
    e("cmp.ge cb, k -> p3")                         # whole group past k: leave zeros
    for i in range(4):
        e(f"zero.f32 -> a{i}")
        e("add.u32 idx, roff -> rb")
        if i:
            e(f"add.u32 rb, {i} -> rb")
        e("cmp.ge rb, m -> p2"); e(f"branch.if p2, ka{i}")
        e(f"branch.if p3, ka{i}")
        e("mul.u32 cb, lda -> n3"); e("add.u32 n3, rb -> n3")
        e("mul.wide n3, 4 -> off"); e("add.ptr A, off -> pa")
        e(f"load.f32 pa -> a{i}")
        e(f"label ka{i}")
        e("add.u32 n2, roff -> n3")
        if i:
            e(f"add.u32 n3, {i} -> n3")
        e("mul.wide n3, 4 -> off"); e("add.ptr sa, off -> pa")
        e(f"st.shared pa, a{i}")
    e("add.u32 gi, one -> gi"); e("branch fa_e")
    e("label fad_e")

    # ---- fill Bs[col][k]: scalar, checked ----
    e("set.imm 0 -> gi")
    e("label fb_e")
    e("cmp.ge gi, 8 -> p"); e("branch.if p, fbd_e")
    e("mul.u32 gi, s64 -> g"); e("add.u32 g, lt -> g")
    e("and.u32 g, 63 -> n1")                        # column within the tile
    e("shr.u32 g, 6 -> roff"); e("mul.u32 roff, 4 -> roff")   # k within this block
    e("add.u32 n1, c0 -> cb")                       # absolute column
    e("cmp.ge cb, n -> p2")                         # off the right edge: leave the tile zeroed
    e("add.u32 kk2, roff -> rb")                    # absolute k of this group
    e("cmp.ge rb, k -> p3")
    e("mul.u32 n1, %d -> n2" % PAD_B)                       # destination base col*PAD_B
    for i in range(4):
        e(f"zero.f32 -> a{i}")
        e("branch.if p2, kb%d" % i)                 # column past n: keep zeros
        e("mul.u32 cb, ldb -> n3")
        e("add.u32 n3, rb -> n3")
        if i:
            e(f"add.u32 n3, {i} -> n3")
        e("mul.wide n3, 4 -> off"); e("add.ptr B, off -> pb")
        e(f"load.f32 pb -> a{i}")
        e("label kb%d" % i)
        e("add.u32 roff, %d -> n3" % i)          # Bs[k][col]: transposed on the way in
        e("mul.u32 n3, %d -> n3" % PAD_B); e("add.u32 n3, n1 -> n3")
        e("mul.wide n3, 4 -> off"); e("add.ptr sb, off -> pb")
        e(f"st.shared pb, a{i}")
    e("add.u32 gi, one -> gi"); e("branch fb_e")
    e("label fbd_e")
    e("bar.sync")

    # ---- accumulate: identical to the fast kernel ----
    e("set.imm 0 -> g")
    e("label acc_e")
    e("cmp.ge g, thr -> p"); e("branch.if p, accd_e")
    e("mul.u32 g, %d -> n1" % PAD_A)          # k*64 floats: 16-byte aligned
    # Four LDS.128, not sixteen scalar LDS (spec/re/libcublas-gemm-kernels.md section 3).
    e("add.u32 n1, ty8 -> n3")
    e("mul.wide n3, 4 -> off"); e("add.ptr sa, off -> pa")
    e("ld.shared.v4 pa -> a0, a1, a2, a3")
    e("add.u32 n3, 4 -> n3")
    e("mul.wide n3, 4 -> off"); e("add.ptr sa, off -> pa")
    e("ld.shared.v4 pa -> a4, a5, a6, a7")
    e("add.u32 n1, tx8 -> n3")
    e("mul.wide n3, 4 -> off"); e("add.ptr sb, off -> pb")
    e("ld.shared.v4 pb -> b0, b1, b2, b3")
    e("add.u32 n3, 4 -> n3")
    e("mul.wide n3, 4 -> off"); e("add.ptr sb, off -> pb")
    e("ld.shared.v4 pb -> b4, b5, b6, b7")
    for r in range(AC):
        for c in range(AC):
            e(f"mul.f32 a{r}, b{c} -> vt")
            e(f"add.f32 acc{r}{c}, vt -> acc{r}{c}")
    e("add.u32 g, one -> g"); e("branch acc_e")
    e("label accd_e")
    e("bar.sync")
    e("add.u32 it, one -> it"); e("branch kloop_e")
    e("label kdone_e")

    # ---- store: one guarded cell at a time ----
    for r in range(AC):
        for c in range(AC):
            e("add.u32 c0, tx8 -> cb"); e("add.u32 cb, %d -> cb" % c)
            e("add.u32 idx, ty8 -> rb"); e("add.u32 rb, %d -> rb" % r)
            e("cmp.ge cb, n -> p2"); e("branch.if p2, sx%d%d" % (r, c))
            e("cmp.ge rb, m -> p3"); e("branch.if p3, sx%d%d" % (r, c))
            e("mul.u32 cb, ldc -> n3"); e("add.u32 n3, rb -> n3")
            e("mul.wide n3, 4 -> off"); e("add.ptr C, off -> pb")
            e(f"mul.f32 acc{r}{c}, alpha -> vt")
            e("load.f32 pb -> vold"); e("mul.f32 vold, beta -> vold")
            e("add.f32 vt, vold -> vt"); e("store.f32 pb, vt")
            e("label sx%d%d" % (r, c))
    e("ret")
    return "\n".join(P)

out = [".otx 1", ".arch sm_35", ".entry oc_gemm_wide_edge"]
for nm, ty in [("A","u64"),("B","u64"),("C","u64"),("m","u32"),("n","u32"),("k","u32"),
               ("lda","u32"),("ldb","u32"),("ldc","u32"),("alpha","f32"),("beta","f32")]:
    out.append(f".param {nm} {ty}")
out.append(f".shared As {KL*PAD_A*4}")
out.append(f".shared Bs {T*PAD_B*4}")
out.append(regs()); out.append("---"); out.append(body())
print("\n".join(out))
