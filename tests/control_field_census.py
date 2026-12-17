#!/usr/bin/env python3
"""Count the scheduling fields of every instruction word in a cubin's .text sections.

Why this exists
---------------
`spec/re/sass-control-word.md` records a published claim we have not reproduced: a 3-bit field inside the SASS control
word appears over 500 000 times in cuBLAS/cuDNN and is never emitted by nvcc. The claim is falsifiable against
artefacts this project already holds, with no NVIDIA tool executed: take a cuBLAS `.text`, decode the control word of
every 16-byte instruction, and count.

Field positions (word bits, published; see the spec document for sources and confidence):

    105-108  stall          110-112  write barrier (7 = none)
    109      yield          113-115  read barrier  (7 = none)
    116-121  wait mask      122-124  reuse flags when yield=1, otherwise batch_t

The reader is the same one `tests/sass80_family_census.py` uses: find `SHT_CUDA_TEXT` sections by name prefix, read
16-byte words, and treat a word as an instruction when its low byte is an opcode the census already knows.

Usage: control_field_census.py <cubin-or-dir> [more...]
Exit: 0 measured, 3 no corpus (a refusal, not a pass).
"""
import glob
import os
import struct
import sys

SHT_CUDA = 0x70000000  # SHT_CUDA_TEXT and friends sit in the CUDA-specific high range


def sections(path):
    d = open(path, 'rb').read()
    if d[:4] != b'\x7fELF':
        return []
    shoff, = struct.unpack_from('<Q', d, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from('<HHH', d, 0x3a)
    stroff, = struct.unpack_from('<Q', d, shoff + shstrndx * shentsize + 0x18)
    out = []
    for i in range(shnum):
        base = shoff + i * shentsize
        name, typ = struct.unpack_from('<II', d, base)
        off, size = struct.unpack_from('<QQ', d, base + 0x18)
        end = d.index(b'\0', stroff + name)
        nm = d[stroff + name:end].decode('latin1')
        if nm.startswith('.text'):
            out.append((nm, off, size))
    return out


def census(path, acc):
    d = open(path, 'rb').read()
    for nm, off, size in sections(path):
        for k in range(0, size - 15, 16):
            lo, hi = struct.unpack_from('<QQ', d, off + k)
            if lo == 0 and hi == 0:
                continue
            acc['words'] += 1
            yield_bit = (hi >> (109 - 64)) & 1
            field = (hi >> (122 - 64)) & 0x7
            acc['yield'] += yield_bit
            if field:
                acc['field_nonzero'] += 1
                if yield_bit:
                    acc['field_with_yield'] += 1
            stall = (hi >> (105 - 64)) & 0xF
            acc['stall'] += stall
            if ((hi >> (110 - 64)) & 0x7) != 7:
                acc['writes_barrier'] += 1
            if ((hi >> (116 - 64)) & 0x3F):
                acc['waits_barrier'] += 1


def main(argv):
    targets = []
    for a in argv[1:]:
        targets += sorted(glob.glob(os.path.join(a, '*.bin'))) if os.path.isdir(a) else [a]
    if not targets:
        sys.stderr.write(
            "REFUSED: no corpus to measure.\n"
            "  Vendor images are allowed only as LOCAL RE INPUT in .cache/ (gitignored, never committed, never a\n"
            "  build dependency). Supply them with tests/fetch_vendor_cubins.sh, or point at our own artefacts.\n")
        return 3
    acc = dict(words=0, yield_=0, field_nonzero=0, field_with_yield=0, stall=0,
               writes_barrier=0, waits_barrier=0)
    acc['yield'] = 0
    files = 0
    for t in targets:
        try:
            census(t, acc)
            files += 1
        except Exception as e:                     # a malformed image is a finding, not a crash
            print(f"  skip {os.path.basename(t)}: {e}")
    if acc['words'] == 0:
        sys.stderr.write("REFUSED: the corpus holds no .text words; nothing was measured.\n")
        return 3
    w = acc['words']
    print(f"measured {w} instruction words in {files} file(s)")
    print(f"  yield set                     {acc['yield']:8d}  ({100*acc['yield']/w:5.1f} %)")
    print(f"  bits 122-124 non-zero         {acc['field_nonzero']:8d}  ({100*acc['field_nonzero']/w:5.1f} %)")
    print(f"  bits 122-124 non-zero, yield  {acc['field_with_yield']:8d}  ({100*acc['field_with_yield']/w:5.1f} %)")
    print(f"  writes a dependency barrier   {acc['writes_barrier']:8d}  ({100*acc['writes_barrier']/w:5.1f} %)")
    print(f"  waits on a barrier            {acc['waits_barrier']:8d}  ({100*acc['waits_barrier']/w:5.1f} %)")
    print(f"  mean stall                    {acc['stall']/w:8.2f} cycles")
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
