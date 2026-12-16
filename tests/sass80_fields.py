#!/usr/bin/env python3
"""Locate the opcode field in the 128-bit sm_80 instruction by measuring byte cardinality.

An opcode field must have few distinct values with a heavy skew; operand and register fields spread out.
This is measurement of a vendor artefact, not a guess: every number below is counted, and the candidate is
printed with its evidence so it can be refuted.

Usage: sass80_fields.py <cubin>
"""
import struct, sys, collections

d = open(sys.argv[1], 'rb').read()
shoff = struct.unpack_from('<Q', d, 0x28)[0]
shnum, shstrndx = struct.unpack_from('<HH', d, 0x3c)
shs = [struct.unpack_from('<IIQQQQIIQQ', d, shoff + i*64) for i in range(shnum)]
strtab = d[shs[shstrndx][4]:shs[shstrndx][4] + shs[shstrndx][5]]
def nm(s):
    e = strtab.find(b'\0', s[0]); return strtab[s[0]:e].decode('latin1')

body = b''
for s in shs:
    if nm(s).startswith('.text.') and s[5] > len(body):
        body = d[s[4]:s[4]+s[5]]
n = len(body) // 16
ins = [body[i*16:(i+1)*16] for i in range(n)]
print("%d instructions (16-byte), control word excluded from the survey\n" % n)

print("byte position -> distinct values, and the top value's share")
rows = []
for p in range(12):                      # bytes 12..15 are the control word, already measured
    c = collections.Counter(b[p] for b in ins)
    top, cnt = c.most_common(1)[0]
    rows.append((len(c), 100.0*cnt/n, p, top, cnt))
for distinct, share, p, top, cnt in sorted(rows):
    print("  bits %3d-%3d : %4d distinct, top 0x%02x = %5.1f%%" %
          (p*8, p*8+7, distinct, top, share))

# The opcode candidate: the byte with the fewest distinct values AND a strongly dominant value.
cand = min(rows, key=lambda r: (r[0] - r[1]/2.0))
p = cand[2]
print("\ncandidate opcode field: bits %d-%d (%d distinct values, top = %.1f%%)" % (p*8, p*8+7, cand[0], cand[1]))

print("\nthe 12 most frequent values of that field:")
c = collections.Counter(b[p] for b in ins)
for v, cnt in c.most_common(12):
    print("  0x%02x  x%-5d  example: %s" % (v, cnt, ins[[i for i,b in enumerate(ins) if b[p]==v][0]].hex()))

EXIT = bytes.fromhex('0000791800000000000000000 00fc000'.replace(' ',''))
print("\nEXIT measured earlier: %s" % EXIT.hex())
print("  its byte at bits %d-%d = 0x%02x, which is %s among the frequent values" %
      (p*8, p*8+7, EXIT[p], "PRESENT" if EXIT[p] in c else "ABSENT"))
