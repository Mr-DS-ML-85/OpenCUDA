#!/usr/bin/env python3
"""Census of the control-transfer opcode families across every .text section of every cubin given.

Answers three questions with counts rather than impressions:
  * how often does each family appear, and what share of all instructions is it
  * does the instruction carry a value in its THIRD word (bits 64-95), which is where the offset lives
  * how many DISTINCT such values are there - a few means branches to a small set of join points, many means a
    general conditional

Usage: sass80_family_census.py [cubin-dir] [opcodes like 09,79,89,b9]
"""
import glob
import os
import struct
import sys
from collections import defaultdict


def _r16_refusal():
    sys.stderr.write(
        "REFUSED: no corpus to measure.\n"
        "  Vendor images are allowed only as LOCAL RE INPUT in .cache/ (gitignored, never committed,\n"
        "  never a build dependency). Supply them with tests/fetch_vendor_cubins.sh, or point\n"
        "  OC_CUBIN_CACHE at our own artefacts from tests/make_own_cubin.sh. Nothing is measured\n"
        "  and nothing is claimed until then.\n")
    sys.exit(3)


def main(argv):
    d_in = argv[1] if len(argv) > 1 else os.environ.get('OC_CUBIN_CACHE', '.cache/vendor-cubins')
    ops = [int(x, 16) for x in (argv[2] if len(argv) > 2 else '09,79,89,b9').split(',')]
    per = defaultdict(lambda: {'n': 0, 'zero': 0, 'offs': [], 'pos': []})
    total = 0
    corpus = sorted(glob.glob(os.path.join(d_in, '*.bin')))
    if not corpus:
        _r16_refusal()
    for f in corpus:
        d = open(f, 'rb').read()
        if d[:4] != b'\x7fELF':
            continue
        shoff = struct.unpack_from('<Q', d, 0x28)[0]
        shnum, shx = struct.unpack_from('<HH', d, 0x3c)
        if not shoff or not shnum:
            continue
        S = [struct.unpack_from('<IIQQQQIIQQ', d, shoff + i * 64) for i in range(shnum)]
        names = d[S[shx][4]:S[shx][4] + S[shx][5]]
        for x in S:
            e = names.find(b'\0', x[0])
            # .text ONLY: a constant bank is data, and counting its words as instructions is how an earlier
            # census produced a table that classified nothing.
            if not names[x[0]:e].decode('latin1').startswith('.text.') or x[5] == 0:
                continue
            t = d[x[4]:x[4] + x[5]]
            n = len(t) // 16
            total += n
            for j in range(n):
                w = t[j * 16:(j + 1) * 16]
                op = (struct.unpack_from('<I', w, 0)[0] >> 8) & 0xff
                if op not in ops:
                    continue
                v = per[op]
                v['n'] += 1
                off = struct.unpack_from('<I', w, 8)[0]
                if off == 0:
                    v['zero'] += 1
                else:
                    v['offs'].append(off)
                v['pos'].append(j / n if n else 0)
    print('instructions scanned: %d' % total)
    for op in ops:
        v = per[op]
        if not v['n']:
            print('  0x%02x: not present' % op)
            continue
        p = sorted(v['pos'])
        print('  0x%02x: %5d (%.2f%%)  third word zero in %d  distinct non-zero %d  median position %.2f'
              % (op, v['n'], 100.0 * v['n'] / total, v['zero'], len(set(v['offs'])), p[len(p) // 2]))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
