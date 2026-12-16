#!/usr/bin/env python3
"""Rewrite one section-header field (or the name) of a cubin and write a new image.

Used to degrade a WORKING vendor image one field at a time: every step either keeps the driver honouring the
kernel's metadata (that field is not the association key) or loses it (it is). Building our own image up until it
works is a blind search; this is a directed one.

Usage: sm80_patch_shdr.py <in.cubin> <out.cubin> <section-substring> <field> <value-or-name>
  field: type | flags | addr | size | link | info | align | entsize | name
  value: a decimal or 0x-hex integer, or a new string for `name`
"""
import struct
import sys

SHDR = '<IIQQQQIIQQ'
# explicit BYTE offsets inside the 64-byte header: name 0, type 4, flags 8, addr 16, offset 24, size 32,
# link 40, info 44, align 48, entsize 56. Indexing a field list by 8 is wrong for the 4-byte ones, and getting
# it wrong silently patched the wrong field (sh_info read back as 0 when it was 63).
FIELDS = {'name': 0, 'type': 4, 'flags': 8, 'addr': 16, 'size': 32, 'link': 40, 'info': 44, 'align': 48,
          'entsize': 56}
WIDE = {'flags', 'addr', 'size', 'align', 'entsize'}


def main(a):
    if len(a) < 6:
        print(__doc__)
        return 1
    src, dst, sub, field, val = a[1], a[2], a[3], a[4], a[5]
    if field not in FIELDS:
        print('unknown field %s' % field, file=sys.stderr)
        return 2
    d = bytearray(open(src, 'rb').read())
    shoff = struct.unpack_from('<Q', d, 0x28)[0]
    shnum, shstrndx = struct.unpack_from('<HH', d, 0x3c)
    shs = [struct.unpack_from(SHDR, d, shoff + i * 64) for i in range(shnum)]
    s = shs[shstrndx]
    names_at, names_len = s[4], s[5]
    names = d[names_at:names_at + names_len]

    def nm(o):
        e = names.find(b'\0', o)
        return bytes(names[o:e]).decode('latin1')

    hit = None
    for i, sh in enumerate(shs):
        if sub in nm(sh[0]) and sh[1] != 2 and sh[1] != 3:
            hit = i
            break
    if hit is None:
        print('no section matching %s' % sub, file=sys.stderr)
        return 2

    at = shoff + hit * 64 + FIELDS[field]
    if field == 'name':
        # Overwrite IN PLACE and pad with NULs. Appending to the name table shifts every byte after it and
        # corrupts the image - which is what the first version did, and the module then failed to load at all.
        old = nm(shs[hit][0])
        if len(val) > len(old):
            print('new name (%d) does not fit in the old one (%d); refusing rather than shifting the file'
                  % (len(val), len(old)), file=sys.stderr)
            return 3
        at_name = shs[hit][0]
        d[at_name:at_name + len(old) + 1] = val.encode().ljust(len(old) + 1, b'\0')
        print('section %d renamed %s -> %s (in place)' % (hit, old[:44], val))
    else:
        wide = field in WIDE
        old = struct.unpack_from('<Q' if wide else '<I', d, at)[0]
        struct.pack_into('<Q' if wide else '<I', d, at, int(val, 0))
        print('section %d (%s) %s: %s -> %s' % (hit, nm(shs[hit][0])[:40], field, old, int(val, 0)))
    open(dst, 'wb').write(d)
    print('wrote %s (%d bytes)' % (dst, len(d)))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
