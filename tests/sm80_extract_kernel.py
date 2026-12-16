#!/usr/bin/env python3
"""Cut one kernel out of a vendor cubin and re-emit it as a complete, self-contained cubin.

Why: adding to our own container until it launches has been slow, and every added field was a guess. Subtraction
from a working image is the opposite direction and it is exact — the result is a one-kernel cubin that the driver
accepts, so it becomes the *specification* for what a minimal launchable module must contain.

What is kept: the module-level `.nv.info` (filtered to this kernel's records, with section indices rebased), the
relocation block (content not load-critical, presence is), the kernel's quad
`.nv.info.<k>` / `.nv.constant0.<k>` / `.text.<k>` / `.nv.shared.<k>`, and a symbol table holding the null symbol,
the kernel entry and the section symbols the pointers reference.

Usage: sm80_extract_kernel.py <in.cubin> <out.cubin> <kernel-name>
"""
import struct
import sys

SHDR = '<IIQQQQIIQQ'
ENTRY = 16                       # sizeof(Elf64_Shdr)
NV_INFO, NV_REL = 0x70000000, 0x7000000b


def parse(d):
    shoff = struct.unpack_from('<Q', d, 0x28)[0]
    shnum, shx = struct.unpack_from('<HH', d, 0x3c)
    S = [struct.unpack_from(SHDR, d, shoff + i * 64) for i in range(shnum)]
    sn = S[shx]
    shstr = d[sn[4]:sn[4] + sn[5]]
    symtab = [i for i, x in enumerate(S) if x[1] == 2][0]
    st = S[symtab]
    strtab = S[st[6]]
    symstr = d[strtab[4]:strtab[4] + strtab[5]]

    def name(tab, off):
        e = tab.find(b'\0', off)
        return bytes(tab[off:e]).decode('latin1')

    names = [name(shstr, x[0]) for x in S]
    syms = []
    for j in range(st[5] // 24):
        n, info, other, idx, val, sz = struct.unpack_from('<IBBHQQ', d, st[4] + 24 * j)
        syms.append([name(symstr, n) if n else '', info, other, idx, val, sz])
    return S, names, syms, symtab


def records(body):
    i = 0
    while i + 4 <= len(body):
        fmt, attr = body[i], body[i + 1]
        w = struct.unpack_from('<H', body, i + 2)[0]
        if fmt in (1, 3):
            yield (attr, body[i:i + 4]); i += 4
        else:
            yield (attr, body[i:i + 4 + w]); i += 4 + w


def main(a):
    if len(a) < 4:
        print(__doc__)
        return 1
    src, dst, kernel = a[1], a[2], a[3]
    d = open(src, 'rb').read()
    S, names, syms, symtab = parse(d)

    idx = {n: i for i, n in enumerate(names)}
    want = ['.nv.info.' + kernel, '.nv.constant0.' + kernel, '.text.' + kernel, '.nv.shared.' + kernel]
    # .nv.shared is optional: a kernel that uses no shared memory has none, and the driver accepts that
    want = [w for w in want if w in idx]
    for required in ('.nv.info.' + kernel, '.text.' + kernel):
        if required not in idx:
            print('missing section %s' % required, file=sys.stderr)
            return 2
    i_info, i_text = idx[want[0]], idx['.text.' + kernel]
    i_c0 = idx.get('.nv.constant0.' + kernel, i_text)
    i_shared = idx.get('.nv.shared.' + kernel, i_text)

    # the entry symbol is the one whose shndx is the .text section and which carries STO_CUDA_ENTRY
    entry_sym = [j for j, s in enumerate(syms) if s[3] == i_text and s[2] == 0x10 and s[5] > 0]
    if not entry_sym:
        print('no entry symbol for %s' % kernel, file=sys.stderr)
        return 2
    entry_sym = entry_sym[0]

    # ---- section plan: name, type, flags, payload, link->name, info, align, entsize
    plan = []
    payload = {}

    def add(nm, typ, flags, data, link=0, info=0, align=1, entsize=0):
        plan.append([nm, typ, flags, link, info, align, entsize])
        payload[nm] = data

    add('.shstrtab', 3, 0, b'')                    # rebuilt last
    add('.strtab', 3, 0, b'')
    add('.symtab', 2, 0, b'', link='.strtab', info=0, align=8, entsize=24)
    add('.nv.info', NV_INFO, 0, b'', link='.symtab', align=4)
    add('.nv.rel.action', NV_REL, 0, d[S[idx['.nv.rel.action']][4]:S[idx['.nv.rel.action']][4] +
                                       S[idx['.nv.rel.action']][5]], align=8)
    add(want[0], NV_INFO, 0, d[S[i_info][4]:S[i_info][4] + S[i_info][5]], link='.symtab', align=4)
    if '.nv.constant0.' + kernel in idx:
        add('.nv.constant0.' + kernel, 1, 0x2, d[S[i_c0][4]:S[i_c0][4] + S[i_c0][5]], align=4)
    add('.text.' + kernel, 1, 0x200006, d[S[i_text][4]:S[i_text][4] + S[i_text][5]], link='.symtab', align=128)
    if '.nv.shared.' + kernel in idx:
        add('.nv.shared.' + kernel, 8, 0x3, b'', align=16)

    sec_index = {p[0]: i for i, p in enumerate(plan)}

    # module .nv.info: keep only the records that name this kernel's sections, with the indices rebased
    keep = []
    for attr, rec in records(d[S[idx['.nv.info']][4]:S[idx['.nv.info']][4] + S[idx['.nv.info']][5]]):
        if attr in (0x2f, 0x11, 0x12):
            w = struct.unpack_from('<H', rec, 2)[0]
            body = rec[4:4 + w]
            if len(body) == 8:
                first = struct.unpack_from('<I', body, 0)[0]
                if first in (i_info, i_c0, i_text, i_shared):
                    k = {i_info: '.nv.info.' + kernel, i_c0: '.nv.constant0.' + kernel,
                         i_text: '.text.' + kernel, i_shared: '.nv.shared.' + kernel}[first]
                    if k not in sec_index:
                        continue
                    body = struct.pack('<I', sec_index[k]) + body[4:]
                    keep.append(bytes([4, attr]) + struct.pack('<H', len(body)) + body)
    payload['.nv.info'] = b''.join(keep) or bytes(16)

    # symbol table: null, entry, then a section symbol per kept section
    entry_name = syms[entry_sym][0]
    if entry_name.startswith('.text.'):
        entry_name = entry_name[len('.text.'):]
    strtab = b'\0' + entry_name.encode() + b'\0'      # offset 1 is the entry name
    syms_out = [struct.pack('<IBBHQQ', 0, 0, 0, 0, 0, 0)]
    text_payload = payload['.text.' + kernel]
    entry_i = len(syms_out)
    syms_out.append(struct.pack('<IBBHQQ', 1, syms[entry_sym][1], 0x10, sec_index[want[2]], 0, len(text_payload)))
    sec_sym = {}
    for w in want:
        off = len(strtab); strtab += w.encode() + b'\0'
        sec_sym[w] = len(syms_out)
        syms_out.append(struct.pack('<IBBHQQ', off, 0x03, 0, sec_index[w], 0, 0))
    payload['.strtab'] = strtab
    payload['.symtab'] = b''.join(syms_out)

    # fix the pointers that must name sections (info/shared) and the symbol index in .text
    regs = S[i_text][7] >> 24
    for p in plan:
        if p[0] in ('.nv.info.' + kernel, '.nv.constant0.' + kernel, '.nv.shared.' + kernel):
            p[4] = sec_index['.text.' + kernel]        # siblings point at the .text section index
        if p[0] == '.text.' + kernel:
            p[4] = (regs << 24) | entry_i             # .text carries (regcount << 24) | symbol index
        if p[3]:
            p[3] = sec_index[p[3]]
    plan[2][4] = len(syms_out)                        # .symtab sh_info past the last (all local) symbol

    payload['.shstrtab'] = b'\0' + b''.join(p[0].encode() + b'\0' for p in plan)
    # rebuild the name offsets now that the table is final
    off, noff = 1, []
    for p in plan:
        noff.append(off); off += len(p[0]) + 1

    # ---- lay out the file
    out = bytearray(64)
    out += b'\0' * (4 * ENTRY)                        # 3 program headers, as the measured contract requires
    body_at = []
    for p in plan:
        data = payload[p[0]]
        out += b'\0' * ((-len(out)) % max(p[5], 1))
        body_at.append(len(out))
        out += data
    out += b'\0' * ((-len(out)) % 8)
    shoff = len(out)
    for i, p in enumerate(plan):
        out += struct.pack(SHDR, noff[i], p[1], p[2], 0, body_at[i], len(payload[p[0]]),
                           p[3], p[4], p[5], p[6])
    # ---- ELF header. e_shstrndx is 0 because .shstrtab is section 0 in this plan.
    e_flags = struct.unpack_from('<I', d, 0x30)[0]
    hdr = struct.pack('<16sHHIQQQIHHHHHH',
                      b'\x7fELF\x02\x01\x01\x33' + b'\0' * 8,   # e_ident, EI_OSABI 51 EI_ABIVERSION 7
                      1, 190, 0x72,                    # ET_REL, EM_CUDA, e_version 0x72 (measured)
                      0, 64, shoff,                    # entry, phoff (right after the header), shoff
                      e_flags, 64, 56, 3, 64, len(plan), 0)
    out[0:64] = hdr
    # three program headers, copied from the source image: the measured contract requires PT_PHDR + two PT_LOAD
    phoff_src = struct.unpack_from('<Q', d, 0x20)[0]
    phnum_src = struct.unpack_from('<H', d, 0x38)[0]
    if phoff_src and phnum_src:
        out[64:64 + 56 * min(3, phnum_src)] = d[phoff_src:phoff_src + 56 * min(3, phnum_src)]
    open(dst, 'wb').write(bytes(out))
    print('wrote %s: %d bytes, %d sections, kernel %s' % (dst, len(out), len(plan), kernel[:48]))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
