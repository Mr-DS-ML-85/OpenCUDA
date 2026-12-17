#!/usr/bin/env python3
"""Name a memory-WRITING instruction by its effect, without synthesising an encoding.

The synthetic sweep (tests/sass80_write_probe.py) tried every opcode value with one operand pattern and found no
writer: the address must arrive from the right source register, and that field is the part of the encoding we do
not know. Changing the angle: take a kernel that is ALREADY observed to write the buffer, replace one word at a
time with a benign word, and see which replacement makes the write disappear. A word whose removal stops the write
is on the write's data path - and the first of those is usually the store itself.

What this does NOT prove: which register held the address, or that the word has no second effect. It names a
candidate the encoder can test.

Exit 3 (never 0) without a GPU, a vendor image or the harness - R16: images are local RE input only.
"""
import glob
import os
import struct
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sass80_write_probe import sections, kernels, run, LOADER  # noqa: E402

BENIGN = bytes.fromhex('18790000' + '00000000' + '00000000' + '00c00f00')  # the padding word: 0x00007918 0 0 0x000fc000


def main(argv):
    cubin = argv[1] if len(argv) > 1 else os.path.join(
        os.environ.get('OC_CUBIN_CACHE', '.cache/vendor-cubins'), 'cubin_sm80_97_539624B.bin')
    if not os.path.exists(LOADER):
        print('SKIP: no harness at %s' % LOADER)
        return 3
    corpus = glob.glob(os.path.join(os.environ.get('OC_CUBIN_CACHE', '.cache/vendor-cubins'), '*.bin'))
    if not corpus:
        print('REFUSED (R16): no vendor image corpus at .cache/vendor-cubins (local RE input only)')
        sys.exit(3)
    if not os.path.exists(cubin):
        print('REFUSED (R16): no vendor image at %s (local RE input only)' % cubin)
        return 3
    d = open(cubin, 'rb').read()
    S, sn = sections(d)
    writer = None
    for k in kernels(d, S):
        sy, bf, val = run(cubin, k)
        if sy == '0' and bf == 'CHANGED':
            writer, base = k, val
            break
    if writer is None:
        print('SKIP: no kernel in this image is observed to change the buffer')
        return 3
    print('writing kernel: %s   baseline first-value %s' % (writer[:56], base))
    ti = sn.index('.text.' + writer)
    text = d[S[ti][4]:S[ti][4] + S[ti][5]]
    n = len(text) // 16
    print('text: %d words' % n)

    hits = []
    for j in range(n):
        img = bytearray(d)
        img[S[ti][4] + 16 * j:S[ti][4] + 16 * j + 16] = BENIGN
        open('/tmp/oc_hs.cubin', 'wb').write(img)
        sy, bf, val = run('/tmp/oc_hs.cubin', writer)
        if not (sy == '0' and bf == 'CHANGED'):
            w = struct.unpack_from('<4I', text, 16 * j)
            hits.append((j, w, sy, bf))
            print('  word %3d  %08x %08x %08x %08x  opcode 0x%02x  -> write GONE (%s/%s)'
                  % (j, w[0], w[1], w[2], w[3], (w[0] >> 8) & 0xFF, sy, bf))

    print('\n%d of %d words are on the write path' % (len(hits), n))
    if hits:
        j, w, _, _ = hits[0]
        print('the first is word %d: opcode 0x%02x, control 0x%08x - a store CANDIDATE to confirm in our own module'
              % (j, (w[0] >> 8) & 0xFF, w[3]))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
