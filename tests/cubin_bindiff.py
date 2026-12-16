#!/usr/bin/env python3
"""Structural bin diff between two cubins, for one kernel: what the driver parses, field by field.

A raw byte diff is useless here - our module legitimately has different names and sizes. What matters is
whether every field the driver reads is *consistent*, so this prints the same set of facts for both images and
marks the ones that differ.

Usage: cubin_bindiff.py <ours.cubin> <vendor.cubin> <vendor-kernel-substring> [ours-entry-name]
"""
import struct, sys

def parse(path):
    d = open(path, 'rb').read()
    shoff = struct.unpack_from('<Q', d, 0x28)[0]
    shnum, shstrndx = struct.unpack_from('<HH', d, 0x3c)
    phoff = struct.unpack_from('<Q', d, 0x20)[0]
    phnum = struct.unpack_from('<H', d, 0x38)[0]
    shs = [struct.unpack_from('<IIQQQQIIQQ', d, shoff + i*64) for i in range(shnum)]
    st = d[shs[shstrndx][4]:shs[shstrndx][4]+shs[shstrndx][5]]
    def nm(sh):
        e = st.find(b'\0', sh[0]); return st[sh[0]:e].decode('latin1')
    syms = []
    for sh in shs:
        if sh[1] == 2:
            strs = d[shs[sh[6]][4]:shs[sh[6]][4]+shs[sh[6]][5]]
            for j in range(sh[5]//24):
                n2, info, other, idx, val, sz = struct.unpack_from('<IBBHQQ', d, sh[4]+j*24)
                e = strs.find(b'\0', n2)
                syms.append(dict(i=j, name=strs[n2:e].decode('latin1'), info=info, other=other,
                                 shndx=idx, value=val, size=sz))
    return dict(d=d, shs=shs, nm=nm, syms=syms, phnum=phnum,
                hdr=dict(e_ident=d[:16].hex(), e_version=struct.unpack_from('<I', d, 0x14)[0],
                         e_flags=struct.unpack_from('<I', d, 0x30)[0], shnum=shnum, phnum=phnum))

def facts(m, entry):
    out = {}
    for sh in m['shs']:
        n = m['nm'](sh)
        if not n:
            continue
        for kind in ('.text.', '.nv.info.', '.nv.constant0.', '.nv.shared.'):
            if n.startswith(kind) and (kind != '.nv.info.' or entry in n):
                key = kind.rstrip('.')
                out[key] = dict(type=hex(sh[1]), flags=hex(sh[2]), addr=hex(sh[3]), size=sh[5],
                                link=sh[6], **{'info': hex(sh[7])}, align=sh[8], entsize=sh[9])
    for sh in m['shs']:
        n = m['nm'](sh)
        if n == '.nv.info':
            out['.nv.info (module)'] = dict(type=hex(sh[1]), size=sh[5], link=sh[6], **{'info': hex(sh[7])})
        if n == '.nv.rel.action':
            out['.nv.rel.action'] = dict(type=hex(sh[1]), size=sh[5], align=sh[8], entsize=sh[9])
    for s in m['syms']:
        if s['name'] == entry:
            out['kernel symbol'] = dict(info=hex(s['info']), other=hex(s['other']), shndx=s['shndx'],
                                        value=s['value'], size=s['size'], index=s['i'])
    return out

ours_path, vend_path, needle = sys.argv[1], sys.argv[2], sys.argv[3]
ours_entry = sys.argv[4] if len(sys.argv) > 4 else None
o, v = parse(ours_path), parse(vend_path)
vname = next((s['name'] for s in v['syms'] if needle.encode() in s['name'].encode() and s['other'] == 0x10 and s['size']), None)
if not vname: print("vendor kernel %r not found" % needle); sys.exit(2)
ours_entry = ours_entry or next(s['name'] for s in o['syms'] if s['other'] == 0x10)
fo, fv = facts(o, ours_entry), facts(v, vname)
print("ours   : %s  entry %s" % (ours_path, ours_entry))
print("vendor : %s  entry %s\n" % (vend_path, vname[:60]))
keys = [k for k in fv] + [k for k in fo if k not in fv]
for k in keys:
    a, b = fo.get(k, {}), fv.get(k, {})
    same = a == b
    print("%s %s" % ("  " if same else "! ", k))
    for f in sorted(set(list(a) + list(b))):
        av, bv = a.get(f, '-'), b.get(f, '-')
        if av != bv:
            print("      %-8s ours=%-10s vendor=%-10s   <-- differs" % (f, av, bv))
        elif av != '-':
            print("      %-8s %s" % (f, av))
