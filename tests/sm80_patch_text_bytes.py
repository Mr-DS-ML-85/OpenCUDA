#!/usr/bin/env python3
"""Overwrite the first N bytes of one named section of a cubin, leaving every header untouched.

Why: our container is refused, our instructions are unproven. Writing OUR instruction bytes into a vendor
container that already loads and launches separates the two questions — if the vendor module runs our bytes, the
encoding is right and the container is the only remaining difference.

Usage: sm80_patch_text_bytes.py <in.cubin> <out.cubin> <section-substring> <hex-bytes>

The section's size, its symbol, its register count and every other header are left alone on purpose: nothing but
the instruction words changes, so a refusal cannot be blamed on bookkeeping.
"""
import struct
import sys

SHDR = '<IIQQQQIIQQ'


def main(a):
    if len(a) < 5:
        print(__doc__)
        return 1
    src, dst, sub, hexs = a[1], a[2], a[3], a[4]
    payload = bytes.fromhex(hexs.replace('0x', '').replace(' ', ''))
    d = bytearray(open(src, 'rb').read())
    shoff = struct.unpack_from('<Q', d, 0x28)[0]
    shnum, shstrndx = struct.unpack_from('<HH', d, 0x3c)
    shs = [struct.unpack_from(SHDR, d, shoff + i * 64) for i in range(shnum)]
    s = shs[shstrndx]
    names = d[s[4]:s[4] + s[5]]

    for i, sh in enumerate(shs):
        end = names.find(b'\0', sh[0])
        nm = bytes(names[sh[0]:end]).decode('latin1')
        if nm.startswith(sub) and sh[1] == 1:
            if len(payload) > sh[5]:
                print('payload (%d) exceeds the section (%d); refusing' % (len(payload), sh[5]), file=sys.stderr)
                return 3
            d[sh[4]:sh[4] + len(payload)] = payload
            print('section %d (%s): wrote %d bytes at offset 0, size stays %d'
                  % (i, nm[:52], len(payload), sh[5]))
            open(dst, 'wb').write(d)
            print('wrote %s (%d bytes)' % (dst, len(d)))
            return 0
    print('no allocated section matching %s' % sub, file=sys.stderr)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv))
