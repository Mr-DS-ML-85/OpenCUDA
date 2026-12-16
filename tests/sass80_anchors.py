#!/usr/bin/env python3
"""Find anchor instructions: 16-byte patterns that recur across MANY different kernels.

If the same instruction appears in 26 of 27 unrelated kernels, its semantics are constrained by what every
kernel must do (read the thread id, load a kernel parameter, return, pad). Those are the anchors an encoder
can be grown from, each verified by its ubiquity rather than by a guess about the opcode field.

Usage: sass80_anchors.py <cubin>
"""
import struct, sys, collections

d = open(sys.argv[1], 'rb').read()
shoff = struct.unpack_from('<Q', d, 0x28)[0]
shnum, shstrndx = struct.unpack_from('<HH', d, 0x3c)
shs = [struct.unpack_from('<IIQQQQIIQQ', d, shoff + i*64) for i in range(shnum)]
strtab = d[shs[shstrndx][4]:shs[shstrndx][4] + shs[shstrndx][5]]
def nm(s):
    e = strtab.find(b'\0', s[0]); return strtab[s[0]:e].decode('latin1')

sections = [(nm(s), d[s[4]:s[4]+s[5]]) for s in shs if nm(s).startswith('.text.')]
# every instruction of every kernel, for the field hypothesis test at the end
ins_all = [body[i*16:(i+1)*16] for name, body in sections for i in range(len(body)//16)]
print("%d kernels\n" % len(sections))

# Which instructions appear in how many DISTINCT kernels, and at which offset within the kernel.
where = collections.defaultdict(set)
for k, (name, body) in enumerate(sections):
    for i in range(len(body)//16):
        where[body[i*16:(i+1)*16]].add(k)

common = sorted(where.items(), key=lambda kv: -len(kv[1]))
print("instructions present in the most kernels:")
for ins, ks in common[:10]:
    w = struct.unpack('<IIII', ins)
    print("  %dx  %08x %08x %08x %08x" % (len(ks), *w))

print("\nfirst instruction of each kernel (the prologue):")
firsts = collections.Counter(body[:16] for name, body in sections if len(body) >= 16)
for ins, c in firsts.most_common(5):
    print("  x%-3d %08x %08x %08x %08x" % ((c,) + struct.unpack('<IIII', ins)))

print("\nsecond instruction of each kernel:")
seconds = collections.Counter(body[16:32] for name, body in sections if len(body) >= 32)
for ins, c in seconds.most_common(5):
    print("  x%-3d %08x %08x %08x %08x" % ((c,) + struct.unpack('<IIII', ins)))

print("\ninstruction immediately before EXIT, per kernel:")
EXIT = bytes.fromhex('0000791800000000000000 0000 0fc000'.replace(' ', ''))
before = collections.Counter()
for name, body in sections:
    ins = [body[i*16:(i+1)*16] for i in range(len(body)//16)]
    for j, b in enumerate(ins):
        if b == EXIT and j > 0:
            before[ins[j-1]] += 1
for ins, c in before.most_common(5):
    print("  x%-3d %08x %08x %08x %08x" % ((c,) + struct.unpack('<IIII', ins)))

# ---- hypothesis test: bits 8-15 = opcode, bits 0-7 and 16-23/24-31 = registers ----
print("\nhypothesis: bits 8-15 is the opcode, bits 0-7 a destination register, bits 16-23/24-31 sources")
ops = collections.Counter(b[1] for b in ins_all)
print("  distinct opcode-byte values: %d" % len(ops))
for op, cnt in ops.most_common(8):
    sub = [b for b in ins_all if b[1] == op]
    d0 = collections.Counter(b[0] for b in sub)
    s1 = collections.Counter(b[2] for b in sub)
    print("    op 0x%02x x%-5d  dest(bits0-7): %3d distinct, max 0x%02x | src(bits16-23): %3d distinct, max 0x%02x"
          % (op, cnt, len(d0), max(d0), len(s1), max(s1)))
print("  (register fields must stay inside 0..0xff and skew low; a displacement or immediate field would")
print("   produce much larger values spread over the whole range)")
