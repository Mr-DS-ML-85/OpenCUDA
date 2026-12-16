#!/usr/bin/env python3
"""Survey an extracted sm_80 cubin's .text: instruction stride, control-field delineation, EXIT pattern.

Pure parsing of a vendor artefact. No vendor tool, no disassembler: the point is to establish what can be
measured before anyone writes an encoder for the 128-bit encoding.

Usage: sass80_survey.py <cubin>
"""
import struct, sys, collections

d = open(sys.argv[1], 'rb').read()
shoff = struct.unpack_from('<Q', d, 0x28)[0]
shnum, shstrndx = struct.unpack_from('<HH', d, 0x3c)
shs = [struct.unpack_from('<IIQQQQIIQQ', d, shoff + i*64) for i in range(shnum)]
strtab = d[shs[shstrndx][4]:shs[shstrndx][4] + shs[shstrndx][5]]
def nm(s):
    e = strtab.find(b'\0', s[0]); return strtab[s[0]:e].decode('latin1')

texts = [(nm(s), s) for s in shs if nm(s).startswith('.text.')]
print("%d .text sections" % len(texts))
bad = [t for t in texts if t[1][5] % 16]
print("  sizes %% 16 != 0: %d  ->  instruction stride is %s" % (len(bad), "NOT 16" if bad else "16 bytes (128 bits)"))

# Survey the biggest section.
name, s = max(texts, key=lambda t: t[1][5])
body = d[s[4]:s[4]+s[5]]
n = len(body) // 16
ins = [body[i*16:(i+1)*16] for i in range(n)]
print("\nlargest: %s  %d bytes = %d instructions" % (name[:64], len(body), n))

def words(b):
    return struct.unpack('<IIII', b)

# 1. How much of the encoding is the instruction, and how much is scheduling control?
low12 = collections.Counter(b[0:12] for b in ins)          # 96 bits
print("  distinct low 96 bits: %d of %d instructions (%.1f%%)" %
      (len(low12), n, 100.0*len(low12)/n))
top = collections.Counter(struct.unpack('<I', b[12:16])[0] for b in ins)
print("  distinct top 32 bits : %d  (most common 0x%08x x%d)" % (len(top), top.most_common(1)[0][0], top.most_common(1)[0][1]))

# 2. The control word is bits 96..127 on Volta+. Test: instructions sharing the low 96 bits but differing above.
groups = collections.defaultdict(set)
for b in ins:
    groups[b[0:12]].add(struct.unpack('<I', b[12:16])[0])
differ = sum(1 for k, v in groups.items() if len(v) > 1)
print("  low-96 patterns seen with >1 top word: %d of %d  -> top word varies independently of the operation"
      % (differ, len(groups)))

# 3. Stall/yield bits live in the top word. Show the most common top words and their bit spread.
print("  top 5 control words:")
for v, c in top.most_common(5):
    print("    0x%08x  x%-5d bits31-24=0x%02x 23-16=0x%02x 15-8=0x%02x 7-0=0x%02x"
          % (v, c, v >> 24, (v >> 16) & 0xff, (v >> 8) & 0xff, v & 0xff))

# 4. The last instruction of a kernel is EXIT (or BRX for a trap). Report the tail of the largest section.
print("  last 3 instructions:")
for b in ins[-3:]:
    w = words(b)
    print("    0x%08x %08x %08x %08x" % w)

# 5. Look for the constant a plain EXIT must produce: the same 16 bytes at the end of every kernel.
tails = collections.Counter()
for name2, s2 in texts:
    body2 = d[s2[4]:s2[4]+s2[5]]
    if len(body2) >= 16:
        tails[body2[-16:]] += 1
print("  distinct final instructions across %d sections: %d" % (len(texts), len(tails)))
for t, c in tails.most_common(3):
    print("    x%-3d 0x%08x %08x %08x %08x" % ((c,) + struct.unpack('<IIII', t)))
