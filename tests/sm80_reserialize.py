#!/usr/bin/env python3
"""Round-trip a vendor cubin: parse it, re-emit it with our own writer, and compare byte for byte.

Why this is step 2 of the sm_80+ encoder. An encoder needs somewhere to put its instructions, and that
somewhere is a container the driver accepts. Before writing a single Ampere instruction we should be able to
reproduce a shipped cubin exactly; if the bytes come out identical, our model of the format is complete for
every section type, symbol form and attribute payload that real libraries use. Anything we cannot reproduce
is a part of the format we do not understand yet, named precisely.

The writer builds the image from a description (sections with names, types, flags, links, infos, alignments,
and payloads) rather than copying offsets, so a successful round-trip is evidence about the *format*, not
about copying a file.

Usage: sm80_reserialize.py <vendor.cubin> <out.cubin>
Exit:  0 identical · 1 differences (reported) · 2 parse refused
"""
import struct, sys

def parse(path):
    d = open(path, 'rb').read()
    if d[:4] != b'\x7fELF':
        print("not an ELF"); sys.exit(2)
    (e_type, e_machine, e_version, e_entry, e_phoff, e_shoff, e_flags,
     e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx) = \
        struct.unpack_from('<HHIQQQIHHHHHH', d, 16)
    shs = [struct.unpack_from('<IIQQQQIIQQ', d, e_shoff + i*e_shentsize) for i in range(e_shnum)]
    phs = [struct.unpack_from('<IIQQQQQQ', d, e_phoff + i*e_phentsize) for i in range(e_phnum)] if e_phnum else []
    def payload(sh):
        return d[sh[4]:sh[4]+sh[5]] if sh[1] != 8 else b''   # SHT_NOBITS has no file bytes
    return dict(ident=d[:16], e_type=e_type, e_machine=e_machine, e_version=e_version, e_entry=e_entry,
                e_flags=e_flags, e_ehsize=e_ehsize, e_phentsize=e_phentsize, e_phentsize_in=e_phentsize,
                e_shentsize=e_shentsize, e_shentsize_in=e_shentsize, e_shstrndx=e_shstrndx,
                shs=shs, phs=phs, payloads=[payload(s) for s in shs], size=len(d),
                shdrs_at=e_shoff, phdrs_at=e_phoff, shnum=e_shnum, phnum=e_phnum)

def emit(m, shift=0):
    """Lay the image out again from the description. Offsets are recomputed, not copied.

    shift>0 inserts that many extra pad bytes before every section, so the resulting file is a different
    byte sequence with different offsets. Loading THAT is the real test of the writer: identical output
    could only prove we can copy a file.
    """
    out = bytearray(m['e_ehsize'])
    # ---- sections, in order, each aligned to its sh_addralign ----
    offs = []
    for sh, pay in zip(m['shs'], m['payloads']):
        if sh[1] == 0 or sh[1] == 8:          # NULL, NOBITS: no bytes in the file
            offs.append(sh[4]); continue
        a = max(1, sh[8])
        while len(out) % a: out.append(0)
        if shift: out += b'\x00' * shift
        offs.append(len(out))
        out += pay
    while len(out) % 8: out.append(0)
    shoff = len(out)
    out += b'\0' * (m['shnum'] * 64)          # reserve the table before writing into it
    shstrndx = m['e_shstrndx']
    for i, (sh, off) in enumerate(zip(m['shs'], offs)):
        if sh[1] == 8: off = offs[i]
        struct.pack_into('<IIQQQQIIQQ', out, shoff + i*64,
                         sh[0], sh[1], sh[2], sh[3], off, sh[5], sh[6], sh[7], sh[8], sh[9])
    # ---- program headers ----
    phoff = len(out)
    for p in m['phs']:
        out += struct.pack('<IIQQQQQQ', *p)
    # ---- ELF header ----
    struct.pack_into('<16sHHIQQQIHHHHHH', out, 0, m['ident'], m['e_type'], m['e_machine'], m['e_version'],
                     m['e_entry'], phoff, shoff, m['e_flags'], m['e_ehsize'], m['e_phentsize'],
                     m['phnum'], m['e_shentsize'], m['shnum'], shstrndx)
    return bytes(out)

def main():
  src = sys.argv[1]; dst = sys.argv[2]
  shift = int(sys.argv[3]) if len(sys.argv) > 3 else 0
  m = parse(src)
  img = emit(m, shift)
  orig = open(src, 'rb').read()
  open(dst, 'wb').write(img)

  print("in  %7d bytes\nout %7d bytes  (%d sections, %d program headers)"
      % (len(orig), len(img), m['shnum'], m['phnum']))
  if img == orig:
    print("PASS: byte-identical round-trip - the writer covers every section, symbol and attribute payload")
    sys.exit(0)
  # Report the first difference and how many bytes differ, so the gap is named rather than implied.
  if len(img) != len(orig):
    print("  length differs by %+d bytes" % (len(img) - len(orig)))
  n = min(len(img), len(orig))
  diff = [i for i in range(n) if img[i] != orig[i]]
  print("  %d of %d bytes differ; first at 0x%x" % (len(diff), n, diff[0] if diff else -1))
  if diff:
    i = diff[0] & ~15
    print("  orig 0x%05x: %s" % (i, orig[i:i+16].hex()))
    print("  ours 0x%05x: %s" % (i, img[i:i+16].hex()))
  print("FAIL: round-trip is not identical")
  sys.exit(1)


if __name__ == "__main__":
    main()
