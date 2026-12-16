#!/usr/bin/env python3
"""Harvest one real 16-byte instruction word for each opcode found in a cubin.

Why this exists: naming an opcode by inventing an encoding tests the invention, not the instruction. This prints
words that vendor code actually contains, with the frequency of the opcode, so a behaviour probe measures real
encodings. Output format is the probe's input format:

    <opcode-hex> <frequency> <32 hex chars of the instruction word>

Opcode is bits 8-15 of the low word here, which is the field measured in spec/re/sm80-sass-encoding.md; if that
field is ever revised, this file must change with it.

Usage: sass80_harvest_words.py <cubin> [max-opcodes]
"""
import struct
import sys
from collections import Counter


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 1
    limit = int(argv[2]) if len(argv) > 2 else 40
    d = open(argv[1], 'rb').read()
    shoff = struct.unpack_from('<Q', d, 0x28)[0]
    shnum, shx = struct.unpack_from('<HH', d, 0x3c)
    S = [struct.unpack_from('<IIQQQQIIQQ', d, shoff + i * 64) for i in range(shnum)]
    sn = S[shx]
    names = d[sn[4]:sn[4] + sn[5]]

    def nm(off):
        e = names.find(b'\0', off)
        return bytes(names[off:e]).decode('latin1')

    first = {}
    freq = Counter()
    for i, s in enumerate(S):
        # ONLY .text sections. The first version scanned every SHT_PROGBITS section, which includes
        # .nv.constant0 - a constant bank is data, so most of its "instructions" came back 715 invalid and the
        # table measured nothing. Instruction words must come from where instructions live.
        if not nm(s[0]).startswith('.text.') or s[5] == 0:
            continue
        t = d[s[4]:s[4] + s[5]]
        for i in range(len(t) // 16):
            w = t[i * 16:(i + 1) * 16]
            op = (struct.unpack_from('<I', w, 0)[0] >> 8) & 0xff
            freq[op] += 1
            first.setdefault(op, w.hex())

    print('# opcode frequency word  (harvested from %s)' % argv[1].split('/')[-1])
    for op, n in freq.most_common(limit):
        print('%02x %6d %s' % (op, n, first[op]))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
