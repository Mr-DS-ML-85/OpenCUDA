#!/usr/bin/env python3
"""oc_q4k_matvec_otx - the Q4_K x q8_1 matvec in our own ISA, so the decode path needs no nvcc.

This is the kernel that matters for llama.cpp: one token, quantised weights. Its CUDA twin
(`ocq4k_kernel.cu`, `oc_q4k_matvec_dp4a_kernel`) is the reference, and both use the two things the RE found:
q8_1 activations and `dp4a`, which does four int8 multiply-adds per instruction.

Two differences forced by the ISA, both stated rather than hidden:

  * **no warp shuffle**, so the reduction is a shared-memory tree. Float addition is not associative, so this
    kernel will not be bit-identical to the CUDA one; it is compared with a tolerance instead.
  * **branchless nibble select**: `choose_hi * 4` is the shift amount, so high and low nibbles do not need a
    branch at all.

Layouts, from the format specs (oc-0004) and ggml's q8_1:
  oc_q4k_block  144 bytes: d@0 (f16), dmin@2 (f16), scales@4 (12 bytes), qs@16 (128 bytes)
  oc_q8_1        40 bytes: d@0 (f32), s@4 (i32 sum), qs@8 (32 int8 = 8 words)
  sub-block j of a block: bytes qs + 32*(j>>1), nibble set chosen by j&1
"""
P = []

def e(x):
    P.append("  " + x)

def prog():
    # ---- setup ----
    e("tid.x -> t")
    e("and.u32 t, 31 -> s")           # lane: the sub-block loop starts here and strides by one warp
    e("shr.u32 t, 5 -> t3")           # warp index within the block
    e("ctaid.x -> row")
    e("mul.u32 row, 8 -> row")        # 8 warps per block, one row each
    e("add.u32 row, t3 -> row")
    e("cmp.ge row, rows -> pexit")    # a warp past the last row must do nothing at all
    e("branch.if pexit, eexit")
    e("mul.u32 nb, 8 -> nsub")          # sub-blocks per row
    e("zero.f32 -> acc")
    e("set.imm 1 -> one")
    e("set.imm 4 -> four")
    e("set.imm 8 -> eight")
    e("set.imm 252645135 -> mask")   # 0x0F0F0F0F: hex immediates are not accepted by the parser
    e("set.imm 32 -> bdim")           # warp stride, as the CUDA twin does
    e("label outer")
    e("cmp.ge s, nsub -> p"); e("branch.if p, done")

    # b = s >> 3 ; j = s & 7
    e("shr.u32 s, 3 -> b")
    e("and.u32 s, 7 -> j")
    # byte offset of the block inside W: (row*nb + b) * 144
    e("mul.u32 row, nb -> tmp"); e("add.u32 tmp, b -> tmp")
    e("mul.u32 tmp, 144 -> tmp")
    e("mul.wide tmp, 1 -> off"); e("add.ptr W, off -> wb")

    # ---- scale / min: 6-bit unpack ----
    #
    # THE BUG THIS REPLACED: scales[] entries are BYTES, and this ISA has no ld.global.u8, so they were read
    # with ld.global.u16 - which is misaligned for every odd j (byte 4+j is then odd). The driver reports that
    # as 716 CUDA_ERROR_MISALIGNED_ADDRESS on LAUNCH, and the context is sticky afterwards, so it looked like
    # the copy path was broken. RE found it: the ptxas-assembled cubin faulted identically, proving a runtime
    # misalignment rather than a JIT quirk.
    #
    # Fix: read an aligned 16-bit word at (index & ~1) and select the byte with a shift.
    e("and.u32 j, 1 -> t3"); e("mul.u32 t3, 8 -> bshift")     # byte shift inside the word: 0 or 8
    e("and.u32 j, 1 -> t3"); e("sub.u32 j, t3 -> je")         # je = j & ~1, so je and je+1 are one word
    # scales[j + 4] lives at byte 8 + j
    e("set.imm 8 -> t3"); e("add.u32 t3, je -> t3")
    e("mul.wide t3, 1 -> off"); e("add.ptr wb, off -> pb")
    e("ld.global.u16 pb -> kv"); e("shr.u32 kv, bshift -> k4"); e("and.u32 k4, 255 -> k4")
    # scales[j] lives at byte 4 + j
    e("set.imm 4 -> t3"); e("add.u32 t3, je -> t3")
    e("mul.wide t3, 1 -> off"); e("add.ptr wb, off -> pb")
    e("ld.global.u16 pb -> kv"); e("shr.u32 kv, bshift -> kj"); e("and.u32 kj, 255 -> kj")
    # scales[j - 4] lives at byte j
    e("add.u32 je, 0 -> t3")
    e("mul.wide t3, 1 -> off"); e("add.ptr wb, off -> pb")
    e("ld.global.u16 pb -> kv"); e("shr.u32 kv, bshift -> km4"); e("and.u32 km4, 255 -> km4")

    e("set.imm 63 -> m6")
    e("cmp.lt j, four -> p2"); e("branch.if p2, lowsc")
    # high: sc = (k4 & 0x0F) | ((k[j-4] >> 6) * 16) ; mn = (k4 >> 4) | ((k[j] >> 6) * 16)
    e("and.u32 k4, 15 -> sc")
    e("shr.u32 km4, 6 -> t3"); e("mul.u32 t3, 16 -> t3"); e("or.u32 sc, t3 -> sc")
    e("shr.u32 k4, 4 -> mn")
    e("shr.u32 kj, 6 -> t3"); e("mul.u32 t3, 16 -> t3"); e("or.u32 mn, t3 -> mn")
    e("branch scdone")
    e("label lowsc")
    e("and.u32 kj, 63 -> sc")
    e("and.u32 k4, 63 -> mn")
    e("label scdone")

    # ---- d1 = f16(d) * sc ; m1 = f16(dmin) * mn ----
    e("ld.global.u16 wb -> dh")
    e("mul.wide 2, 1 -> off"); e("add.ptr wb, off -> pb")
    e("ld.global.u16 pb -> dmh")
    e("cvt.f32.f16 dh -> fd")
    e("cvt.f32.u32 sc -> fs")
    e("mul.f32 fd, fs -> d1")
    e("cvt.f32.f16 dmh -> fdm")
    e("cvt.f32.u32 mn -> fm")
    e("mul.f32 fdm, fm -> m1")

    # ---- quant pointer: qs at 16 + 32*(j>>1) ----
    e("shr.u32 j, 1 -> t3"); e("mul.u32 t3, 32 -> t3"); e("add.u32 t3, 16 -> t3")
    e("mul.wide t3, 1 -> off"); e("add.ptr wb, off -> qp")
    # ---- activation pointer: xq + (b*8 + j)*40 ----
    e("mul.u32 b, 8 -> t3"); e("add.u32 t3, j -> t3"); e("mul.u32 t3, 40 -> t3")
    e("mul.wide t3, 1 -> off"); e("add.ptr XQ, off -> xp")
    e("mul.wide 8, 1 -> off"); e("add.ptr xp, off -> aq")     # qs of q8_1 (32 bytes)

    # shift amount for the nibble select: (j & 1) * 4
    e("and.u32 j, 1 -> t3"); e("mul.u32 t3, 4 -> nibshift")
    e("set.imm 0 -> isum")

    # ---- 8 x dp4a: 32 weights in 8 instructions ----
    # Offsets are u32, pointers are u64: each access converts with mul.wide and add.ptr. Mixing the two
    # (add.u32 into a pointer register) does not compile, which is how this was caught.
    for t in range(8):
        e("set.imm %d -> qo" % (4 * t))
        e("mul.wide qo, 1 -> off"); e("add.ptr qp, off -> pb")
        e("ld.global.u32 pb -> qw")
        e("shr.u32 qw, nibshift -> nib")
        e("and.u32 nib, mask -> nib")
        e("set.imm %d -> qo" % (4 * t))
        e("mul.wide qo, 1 -> off"); e("add.ptr aq, off -> pb")
        e("ld.global.u32 pb -> qi")
        e("dp4a nib, qi, isum -> isum")

    # ---- acc += dq * (d1*isum - m1*sq) ----
    e("cvt.f32.s32 isum -> fis")
    e("mul.f32 d1, fis -> fa")
    e("ld.global.u32 xp -> sq")                   # q8_1 sum is at +4
    e("mul.wide 4, 1 -> off"); e("add.ptr xp, off -> pb")
    e("ld.global.u32 pb -> sq")
    e("set.imm 0 -> zero_i"); e("sub.u32 zero_i, sq -> sqn")
    e("cvt.f32.s32 sqn -> fsq")
    e("mul.f32 m1, fsq -> fb")
    e("add.f32 fa, fb -> fsum")
    e("load.f32 xp -> fdq")                        # q8_1 scale at +0
    e("mul.f32 fdq, fsum -> ft")
    e("add.f32 acc, ft -> acc")

    e("add.u32 s, bdim -> s")
    e("branch outer")
    e("label done")

    # ---- warp reduction with shfl.down, 5 steps, no shared memory and no barriers ----
    # This is what the CUDA twin does and what the shared-memory version could not: the ISA gained
    # shfl.down for exactly this reduction (validated by tests/otx_shfl_test.sh before use here).
    e("shfl.down acc, 16 -> fb"); e("add.f32 acc, fb -> acc")
    e("shfl.down acc, 8 -> fb");  e("add.f32 acc, fb -> acc")
    e("shfl.down acc, 4 -> fb");  e("add.f32 acc, fb -> acc")
    e("shfl.down acc, 2 -> fb");  e("add.f32 acc, fb -> acc")
    e("shfl.down acc, 1 -> fb");  e("add.f32 acc, fb -> acc")
    e("and.u32 t, 31 -> t3")
    e("set.imm 0 -> one")
    e("cmp.eq t3, one -> p"); e("branch.unless p, eexit")   # only lane 0 holds the row total
    e("mul.wide row, 4 -> off"); e("add.ptr Y, off -> pb")
    e("store.f32 pb, acc")
    e("label eexit")
    e("ret")

regs = """.reg t u32
.reg row u32
.reg nsub u32
.reg s u32
.reg b u32
.reg j u32
.reg tmp u32
.reg t2 u32
.reg t3 u32
.reg sc u32
.reg mn u32
.reg k4 u32
.reg kj u32
.reg km4 u32
.reg dh u32
.reg dmh u32
.reg m6 u32
.reg one u32
.reg four u32
.reg eight u32
.reg mask u32
.reg nibshift u32
.reg qw u32
.reg nib u32
.reg qi u32
.reg isum s32
.reg sq u32
.reg sqn u32
.reg zero_i u32
.reg stride u32
.reg bdim u32
.pred pexit
.reg bshift u32
.reg je u32
.reg kv u32
.reg t4 u32
.reg qo u32
.reg d1 f32
.reg m1 f32
.reg fd f32
.reg fs f32
.reg fdm f32
.reg fm f32
.reg fa f32
.reg fb f32
.reg fis f32
.reg fsq f32
.reg fsum f32
.reg fdq f32
.reg ft f32
.reg acc f32
.reg zero f32
.reg wb u64
.reg qp u64
.reg xp u64
.reg aq u64
.reg pb u64
.reg ra u64
.reg off u64
.pred p
.pred p2"""

out = [".otx 1", ".arch sm_89", ".entry oc_q4k_matvec_otx"]
for nm, ty in [("W", "u64"), ("XQ", "u64"), ("Y", "u64"), ("rows", "u32"), ("nb", "u32")]:
    out.append(f".param {nm} {ty}")
out.append(".shared red 512")
out.append(regs)
out.append("---")
out.append("")
prog()
out.append("\n".join(P))
open("/tmp/gen_q4k_otx.out", "w").write("\n".join(out))
print("\n".join(out))
