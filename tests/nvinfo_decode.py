#!/usr/bin/env python3
"""Decode the EIATTR records in .nv.info / .nv.info.<kernel> of a cubin.

THE RECORD GRAMMAR (measured: it is the only reading that walks a real section exactly to its end):

    fmt = header byte 0, attr = header byte 1, word = bytes 2..3
    fmt 0x01  -> no payload at all            (4 bytes total)
    fmt 0x03  -> `word` IS the value          (4 bytes total), not a length
    fmt 0x04  -> `word` is a size, payload follows (4 + size bytes)

Reading it as "size is always at +2" fails four records into a 80-byte section, which is how it was found.

Usage: nvinfo_decode.py <cubin> [--kernel <substr>] [--all]
"""
import struct, sys

# attr ids whose meaning is established by the value they carry in kernels we can check
ATTR = {
    0x04: "MAX_THREADS",      0x05: "MAXREG_COUNT",
    0x0a: "KPARAM_INFO",      0x12: "PARAM_CBANK",
    0x17: "MAX_STACK_SIZE",   0x19: "PARAM_CBANK?",
    0x1b: "REGCOUNT",         0x1c: "STACK?",
    0x23: "MAX_STACK_SIZE?",  0x2f: "EIATTR",
    0x37: "API_VERSION",      0x35: "USES_CTAIDZ?",
    0x11: "SW_SYNC?",         0x1f: "WAR?",
}

d = open(sys.argv[1], 'rb').read()
want = sys.argv[sys.argv.index('--kernel') + 1] if '--kernel' in sys.argv else None
do_all = '--all' in sys.argv

shoff = struct.unpack_from('<Q', d, 0x28)[0]
shnum, shstrndx = struct.unpack_from('<HH', d, 0x3c)
shs = [struct.unpack_from('<IIQQQQIIQQ', d, shoff + i*64) for i in range(shnum)]
strtab = d[shs[shstrndx][4]:shs[shstrndx][4] + shs[shstrndx][5]]
def nm(s):
    e = strtab.find(b'\0', s[0]); return strtab[s[0]:e].decode('latin1')

def walk(name, body, quiet=False):
    if not quiet:
        print("\n%s  (%d bytes)" % (name, len(body)))
    out = []
    off, i = 0, 0
    while off + 4 <= len(body):
        fmt, attr = body[off], body[off+1]
        word = struct.unpack_from('<H', body, off+2)[0]
        if fmt == 0x01:
            pay, total = b'', 4
        elif fmt == 0x03:
            pay, total = b'', 4
        elif fmt == 0x04:
            pay, total = body[off+4:off+4+word], 4 + word
        else:
            pay, total = body[off+4:off+4+word], 4 + word
        tag = ATTR.get(attr, "attr 0x%02x" % attr)
        if fmt == 0x03:
            desc = "value=0x%04x (%d)" % (word, word)
        elif fmt == 0x01:
            desc = "(no payload)"
        else:
            desc = "size=%-2d %s" % (word, pay[:16].hex())
            if word == 4:
                v = struct.unpack('<I', pay)[0]
                desc += "  -> %d" % v
            elif word == 8:
                a, b = struct.unpack('<II', pay)
                desc += "  -> {%d, %d}" % (a, b)
            elif word == 12:
                t = struct.unpack('<III', pay)
                desc += "  -> {%d, %d, %d}" % t
        if not quiet:
            print("  [%2d] fmt=0x%02x %-16s %s" % (i, fmt, tag, desc))
        out.append((attr, fmt, word, pay))
        off += total
        i += 1
    if off != len(body) and not quiet:
        print("  !! stopped at %d of %d - grammar does not fit this section" % (off, len(body)))
    return out, off == len(body)

for s in shs:
    n = nm(s)
    if n == '.nv.info' and not do_all:
        walk(n, d[s[4]:s[4]+s[5]])
    elif n.startswith('.nv.info.') and want and want in n and not do_all:
        walk('.nv.info.<' + n[9:48] + '...>', d[s[4]:s[4]+s[5]])
        break
if do_all:
    ok = tot = 0
    for s in shs:
        n = nm(s)
        if n.startswith('.nv.info.'):
            _, clean = walk(n, d[s[4]:s[4]+s[5]], quiet=True)
            tot += 1; ok += 1 if clean else 0
    print("%d of %d kernel .nv.info sections parse exactly to their end" % (ok, tot))
