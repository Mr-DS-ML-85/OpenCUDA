#!/usr/bin/env python3
"""Extract cubins from a fatbin-bearing ELF, with no vendor tool.

Scans for \x7fELF at any offset, parses the ELF header, and if e_machine is 190 (EM_CUDA) computes the
image size from the section header table, so the dump is exactly one cubin and not a slice of whatever
follows it. Reports the arch from e_flags (low byte = SM number).
"""
import struct, sys, os

def cubin_at(data, off):
    if data[off:off+4] != b'\x7fELF' or off + 64 > len(data):
        return None
    ei_class = data[off+4]
    if ei_class != 2:
        return None
    le = data[off+5] == 1
    if not le:
        return None
    (e_type, e_machine, e_version, e_entry, e_phoff, e_shoff, e_flags,
     e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx) = struct.unpack_from('<HHIQQQIHHHHHH', data, off+16)
    if e_machine != 190:      # EM_CUDA
        return None
    if not (0 < e_shnum < 200 and 0 < e_shentsize < 200):
        return None
    if e_shoff == 0 or off + e_shoff + e_shnum*e_shentsize > len(data):
        return None
    end = 0
    for i in range(e_shnum):
        base = off + e_shoff + i*e_shentsize
        (sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link, sh_info,
         sh_addralign, sh_entsize) = struct.unpack_from('<IIQQQQIIQQ', data, base)
        end = max(end, e_shoff + e_shnum*e_shentsize)
        if sh_type != 8:      # SHT_NOBITS
            end = max(end, sh_offset + sh_size)
    # the program header table sits AFTER the section data in real cubins, so it is part of the image
    end = max(end, e_phoff + e_phnum * e_phentsize)
    if end <= 0 or off + end > len(data):
        return None
    return data[off:off+end], e_flags, e_shnum

def main():
    path = sys.argv[1]
    outdir = sys.argv[2] if len(sys.argv) > 2 else "/tmp/cubins"
    os.makedirs(outdir, exist_ok=True)
    data = open(path, 'rb').read()
    seen, n = set(), 0
    off = 0
    while True:
        off = data.find(b'\x7fELF', off)
        if off < 0: break
        r = cubin_at(data, off)
        if r:
            img, flags, shnum = r
            sm = flags & 0xFF
            key = (sm, len(img), img[:64])
            if key not in seen:
                seen.add(key)
                p = os.path.join(outdir, "cubin_sm%d_%d_%dB.bin" % (sm, shnum, len(img)))
                if not os.path.exists(p):
                    open(p, 'wb').write(img)
                n += 1
                if n <= 12:
                    print("  sm_%-3d flags=0x%06x sections=%2d size=%6d  %s" % (sm, flags, shnum, len(img), p))
        off += 4
    print("total %d distinct cubins -> %s" % (n, outdir))

main()
