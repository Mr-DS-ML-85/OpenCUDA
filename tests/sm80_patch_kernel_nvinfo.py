#!/usr/bin/env python3
"""Patch one field in a vendor cubin's kernel .nv.info and write a new image.

Why this exists: building our own module up until the driver honours its attributes is a blind search. Degrading
a *working* image one field at a time is a directed one, because every step either keeps the attributes honoured
(the field is not the association key) or loses them (it is). This tool does the first half: it rewrites the
MAX_THREADS record of a named kernel and leaves everything else byte-identical.

Usage:
  sm80_patch_kernel_nvinfo.py <in.cubin> <out.cubin> <kernel-substring> <attr-hex> <new-u32> [<index>]

  attr-hex   the record attribute to patch, e.g. 05 for MAX_THREADS
  new-u32    the decimal value for the first payload word
  index      which matching record to patch, default 0

Exit 2 means "no such record", which is a refusal, not a crash.
"""
import struct
import sys

SHDR = '<IIQQQQIIQQ'


def sections(d):
    shoff = struct.unpack_from('<Q', d, 0x28)[0]
    shnum, shstrndx = struct.unpack_from('<HH', d, 0x3c)
    shs = [struct.unpack_from(SHDR, d, shoff + i * 64) for i in range(shnum)]
    s = shs[shstrndx]
    names = d[s[4]:s[4] + s[5]]
    return shs, names


def name_of(names, off):
    end = names.find(b'\0', off)
    return names[off:end].decode('latin1')


def records(body):
    """Yield (offset_of_payload, attr, fmt, word, payload) for each record."""
    i = 0
    while i + 4 <= len(body):
        fmt, attr = body[i], body[i + 1]
        word = struct.unpack_from('<H', body, i + 2)[0]
        if fmt in (1, 3):
            yield i + 2, attr, fmt, word, b''
            i += 4
        else:
            yield i + 2, attr, fmt, word, body[i + 4:i + 4 + word]
            i += 4 + word


def main(argv):
    if len(argv) < 6:
        print(__doc__)
        return 1
    src, dst, kernel = argv[1], argv[2], argv[3]
    attr = int(argv[4], 16)
    value = int(argv[5])
    want = int(argv[6]) if len(argv) > 6 else 0

    d = bytearray(open(src, 'rb').read())
    shs, names = sections(d)
    target = '.nv.info.' + kernel
    hit = None
    for i, s in enumerate(shs):
        n = name_of(names, s[0])
        if n.startswith(target):
            hit = i
            break
    if hit is None:
        print('no section beginning %s' % target, file=sys.stderr)
        return 2

    base, size = shs[hit][4], shs[hit][5]
    body = d[base:base + size]
    seen = 0
    for off, a, fmt, word, payload in records(body):
        if a != attr:
            continue
        if seen != want:
            seen += 1
            continue
        if fmt != 4 or len(payload) < 4:
            print('record attr 0x%02x is fmt %d, not a sized payload' % (a, fmt), file=sys.stderr)
            return 2
        old = struct.unpack_from('<I', payload, 0)[0]
        struct.pack_into('<I', d, base + off + 2, value)
        print('%s: attr 0x%02x [%d] %d -> %d (section %d, %d bytes)'
              % (name_of(names, shs[hit][0]), attr, want, old, value, hit, size))
        break
    else:
        print('no record with attr 0x%02x' % attr, file=sys.stderr)
        return 2

    open(dst, 'wb').write(d)
    print('wrote %s (%d bytes, otherwise unchanged)' % (dst, len(d)))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
