#!/usr/bin/env python3
"""Compare the SAME kernel compiled for different architectures: instruction counts and opcode sets per ISA.

Why this is worth having: 27 kernels in this set are built for sm_70, sm_75 and sm_80 from identical source. That
is a controlled experiment nobody had to set up - one variable changes (the ISA), everything else does not. It
answers three questions cheaply:

  * how stable is the opcode space across three generations
  * which opcodes are arch-specific, and in which direction
  * how much code changes when only the ISA changes (the word-count delta)

Usage: crossarch_census.py [cubin-dir] [--archs 70,75,80]
"""
import glob
import os
import struct
import sys
from collections import Counter, defaultdict


def load(path):
    d = open(path, 'rb').read()
    if d[:4] != b'\x7fELF':
        return None
    shoff = struct.unpack_from('<Q', d, 0x28)[0]
    shnum, shx = struct.unpack_from('<HH', d, 0x3c)
    if not shoff or not shnum:
        return None
    S = [struct.unpack_from('<IIQQQQIIQQ', d, shoff + i * 64) for i in range(shnum)]
    names = d[S[shx][4]:S[shx][4] + S[shx][5]]
    sn = [names[x[0]:names.find(b'\0', x[0])].decode('latin1') for x in S]
    # the arch is in the HIGH half of e_flags; the low half is not the arch (see spec/re/cubin-elf-format.md)
    sm = (struct.unpack_from('<I', d, 0x30)[0] >> 16) & 0xffff
    k = {}
    for i, x in enumerate(S):
        if sn[i].startswith('.text.') and x[5] > 0:
            k[sn[i][6:]] = d[x[4]:x[4] + x[5]]
    return sm, k


def _r16_refusal():
    sys.stderr.write(
        "REFUSED: no corpus to measure.\n"
        "  Vendor images are allowed only as LOCAL RE INPUT in .cache/ (gitignored, never committed,\n"
        "  never a build dependency). Supply them with tests/fetch_vendor_cubins.sh, or point\n"
        "  OC_CUBIN_CACHE at our own artefacts from tests/make_own_cubin.sh. Nothing is measured\n"
        "  and nothing is claimed until then.\n")
    sys.exit(3)


def main(argv):
    d_in = argv[1] if len(argv) > 1 and not argv[1].startswith('--') else os.environ.get('OC_CUBIN_CACHE',
                                                                                         '.cache/vendor-cubins')
    if '--archs' in argv:
        archs = [int(x) for x in argv[argv.index('--archs') + 1].split(',')]
    else:
        archs = [70, 75, 80]

    corpus = sorted(glob.glob(os.path.join(d_in, '*.bin')))
    if not corpus:
        # An empty corpus used to print "0 kernels built" and return 2, which reads like a result. It is a refusal:
        # nothing was measured. Say so, and say why the corpus cannot be NVIDIA's any more (R16).
        _r16_refusal()
    per = defaultdict(dict)
    for f in corpus:
        r = load(f)
        if not r:
            continue
        sm, kernels = r
        for n, t in kernels.items():
            per[n][sm] = t

    common = [n for n, v in per.items() if set(archs) <= set(v)]
    print('kernels built for all of %s: %d' % (archs, len(common)))
    if not common:
        print('nothing to compare: no kernel appears in every requested architecture')
        return 2

    sets = {}
    for sm in archs:
        ops = Counter()
        words = 0
        for n in common:
            t = per[n][sm]
            words += len(t) // 16
            for j in range(len(t) // 16):
                ops[(struct.unpack_from('<I', t[j * 16:j * 16 + 4], 0)[0] >> 8) & 0xff] += 1
        sets[sm] = set(ops)
        print('  sm_%-3d  %7d instructions, %d distinct opcodes' % (sm, words, len(ops)))

    for i in range(len(archs)):
        for j in range(i + 1, len(archs)):
            a, b = archs[i], archs[j]
            only_a = sets[a] - sets[b]
            only_b = sets[b] - sets[a]
            print('\n  sm_%d vs sm_%d  only-in-%d: %s | only-in-%d: %s'
                  % (a, b, a, ' '.join('0x%02x' % o for o in sorted(only_a)) or 'none',
                     b, ' '.join('0x%02x' % o for o in sorted(only_b)) or 'none'))

    union = set().union(*sets.values())
    inter = set.intersection(*sets.values())
    print('\n  in every architecture: %d of %d opcodes (%.0f%%)' % (len(inter), len(union), 100.0 * len(inter) / len(union)))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
