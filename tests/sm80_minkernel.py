#!/usr/bin/env python3
"""Build a minimal sm_80 cubin from scratch: our metadata, our instructions.

Why: naming an opcode requires running one instruction and observing its effect, which needs a kernel whose
`.text` we control. Patching a vendor kernel cannot do it — every attempt answers 715 LAUNCH_OUT_OF_RESOURCES
because a warp-specialised kernel with its code replaced is internally inconsistent (spec/oc-0025).

So this builds the whole module: ELF header, string/symbol tables, `.nv.info` records written from the grammar
measured in spec/re/nvinfo-eiattr.md, a constant bank, and a `.text` that is `EXIT` until we hand it something
else.

Usage:
  sm80_minkernel.py out.cubin [--entry name] [--arch 80|86] [--threads 128] [--word <32 hex>]...
  sm80_minkernel.py out.cubin --words '0x... 0x...'    # instruction halves, 8 hex digits each, 4 per word

Every value that is not obvious carries the measurement it came from.
"""
import struct, sys

# ---- measured constants (spec/re/cubin-elf-format.md) ----
EI_OSABI, EI_ABIVERSION, E_VERSION = 51, 7, 0x72
SHT_PROGBITS, SHT_SYMTAB, SHT_STRTAB, SHT_NOBITS = 1, 2, 3, 8
SHF_ALLOC = 0x2
TEXT_FLAGS = 0x200006   # measured on the sm_80 image; the sm_70 image used 0x100006          # measured: SHF_ALLOC|SHF_EXECINSTR plus the CUDA 0x100000 marker
NV_INFO_TYPE = 0x70000000      # .nv.info, measured
NV_RELOCINFO_TYPE = 0x7000000b # .nv.rel.action, measured
STO_CUDA_ENTRY = 0x10          # sm_70+, measured (Kepler uses 0x8)
REGS = 24                      # registers this kernel needs; also encoded in .text sh_info
TEXT_IDX = 8                   # index of .text.<entry>
# Measured 27 of 27 on a vendor image and confirmed on hardware: .nv.info/.nv.constant0/.nv.shared all carry the
# index of their kernel's .text SECTION. This is the default now; --ginfo/--gconst/--gshared override one at a time.
GROUP_BY_TEXT_SECTION = True
# Three independent pointers, because the driver validates them separately. Defaults are the configuration that
# loads AND resolves; the measured rule (info/shared -> .text section index, constant0 -> bank symbol index) is
# reachable a field at a time so one wrong pointer cannot hide behind another.
G_INFO = G_SHARED = G_CONST = None
CBANK = 0x310                  # constant bank size, measured (vendor kernels use 0x310; our first try was 0x140)
# The measured word is 0x00007918 00000000 00000000 000fc000; the bytes IN THE IMAGE are little-endian, so the
# literal must be written already reversed (18 79 00 00 ...). It was written in word order, which byte-swapped
# every padding instruction: one good EXIT followed by 63 illegal ones, and the driver validates the whole .text,
# so a perfect first instruction still answered 715. Verified against the vendor's own last 16 bytes.
# CORRECTED. 0x00007918 is the most common FINAL word in a kernel, which is why the first survey picked it - it
# is padding, not a terminator. Placing it first in a kernel that faults on its (null) parameters leaves the
# fault intact, so it does not end the kernel. 0x0000794d does: on six kernels that fault 700 with zeroed
# parameters, writing it as instruction 0 makes all six synchronise 0. So the terminator is
EXIT = bytes.fromhex('4d790000' '00000000' '00008003' '00ea0f00')
assert len(EXIT) == 16, len(EXIT)

def eflags(sm):                # measured for sm_35..sm_86, derived for the rest
    return (sm << 16) | 0x0500 | sm

# ---- EIATTR records, grammar from spec/re/nvinfo-eiattr.md ----
def rec_value(attr, value):            # fmt 0x03: the word IS the value
    return struct.pack('<BBH', 0x03, attr, value & 0xffff)
def rec_empty(attr):                   # fmt 0x01: no payload
    return struct.pack('<BBH', 0x01, attr, 0)
def rec_payload(attr, payload):        # fmt 0x04: the word is a length
    return struct.pack('<BBH', 0x04, attr, len(payload)) + payload

def build(entry, sm, threads, words, reloc=b'', shared=False, mod_info=None, kern_info=None, regs=None,
          text_regs=None, textinfo=None, paramrec=False, shpair=False, minimal_nvinfo=True,
          vendor_layout=False):
    text = b''.join(words) if words else EXIT
    text += EXIT * ((1024 - len(text) % 1024) // 16 % 64)   # pad to a multiple of 1 KiB, at most 1 KiB-16
    cbank = bytes(CBANK)

    # .nv.info.<entry>: only what a kernel needs to be launchable, each record measured.
    # Record ids taken from a vendor kernel's own .nv.info, in the order the vendor emits them:
    #   0x37 API version, 0x35 flag, 0x1b REGCOUNT, 0x04 flag, 0x05 MAX_THREADS {x,y,z}
    # MAX_THREADS is 0x05 and carries {128,1,1}; 0x04 is an EMPTY flag. Getting that pair the wrong way round
    # was one of the reasons this module was refused.
    # Measured by dropping one record at a time from a VENDOR set that the driver accepts: only 0x05
    # (MAX_THREADS) is load-bearing - removing it alone drops the attribute to the default 1024, and removing
    # any other record changes nothing. So the minimal set is those 16 bytes, and everything else is optional.
    # Note the vendor's 0x37 is fmt 0x04 carrying a 4-byte payload (113), NOT fmt 0x03 with a value; emitting
    # the wrong FORM for a record that is optional is a plausible cause of the 200 INVALID_IMAGE our set got.
    ninfo_k  = rec_payload(0x05, struct.pack('<III', threads, 1, 1))  # MAX_THREADS
    if not minimal_nvinfo:
        ninfo_k  = rec_value(0x37, E_VERSION) + rec_empty(0x35) + \
                   rec_value(0x1b, regs if regs is not None else REGS) + \
                   rec_empty(0x04) + ninfo_k
    if paramrec:
        # The vendor's constant-bank records: 0x0a carries {cbank, offset, size} and 0x19 carries the same size
        # on its own. Our module was reporting CONST_SIZE_BYTES = 0 where the vendor reports 256, which is
        # exactly what these records would explain.
        ninfo_k += rec_payload(0x0a, struct.pack('<IHH', 5, 0x160, 0x1f8))
        ninfo_k += rec_value(0x19, 0x1f8)

    # module .nv.info: the vendor's carries one record per kernel; ours carries the version record alone and
    # we test whether that is sufficient rather than assuming it.
    # Module .nv.info, measured: the vendor emits exactly three kinds of record, all 8-byte payloads:
    #   0x2f x N (one per kernel) with {.nv.shared section index, shared bytes}
    #   0x11 / 0x12 x M in pairs, {section index, byte offset}
    # The first is the one every kernel needs. Ours names OUR .nv.shared section, not theirs - copying the
    # vendor blob pointed it at section indices 98/100/94/96, which do not exist in a 9-section module, which
    # is why a copied module .nv.info loaded but could not launch.
    # (built below, once the section indices are known)
    if kern_info is not None:
        ninfo_k = kern_info

    # Two layouts. The default is ours; `--vendorlayout` reproduces, section for section, the single-kernel
    # container the driver actually accepts, measured from one we assembled out of vendor sections: NO null
    # section at all (.shstrtab is section 0), .nv.rel.action BEFORE the kernel .nv.info, and no .nv.shared when
    # the kernel uses none. Every section index below is derived from this list, never hardcoded - the earlier
    # hardcoded 7/8/9 are exactly what made a layout experiment silently patch the wrong section.
    if vendor_layout:
        names = ['.shstrtab', '.strtab', '.symtab', '.nv.info', '.nv.rel.action',
                 '.nv.info.' + entry, '.nv.constant0.' + entry, '.text.' + entry]
    else:
        names = ['', '.shstrtab', '.strtab', '.symtab', '.nv.info', '.nv.info.' + entry,
                 '.nv.rel.action', '.nv.constant0.' + entry, '.text.' + entry]
    if shared:
        names.append('.nv.shared.' + entry)
    I = {n: i for i, n in enumerate(names) if n}
    TEXT_IDX = I['.text.' + entry]
    C0_IDX = I['.nv.constant0.' + entry]
    SH_IDX = I.get('.nv.shared.' + entry, C0_IDX)
    # Module .nv.info: 0x2f names this kernel's .nv.shared section, so it can only be built once that index is
    # known. Omitting the record entirely when the kernel has no shared section is what the working single-kernel
    # container does.
    ninfo_m = rec_payload(0x2f, struct.pack('<II', SH_IDX, 0)) if shared else b''
    if mod_info is not None:
        ninfo_m = mod_info
    shstr = b'\0'
    offs = {}
    for n in names:
        if not n: continue
        offs[n] = len(shstr); shstr += n.encode() + b'\0'
    # the constant-bank symbol is named "$<kernel>", so the string table carries both spellings
    strtab = b'\0' + entry.encode() + b'\0'
    text_sym_name = len(strtab)          # ".text.<entry>", the name the vendor gives its entry symbol
    strtab += ('.text.' + entry).encode() + b'\0'
    c0_sym_name = len(strtab)            # ".nv.constant0.<entry>"
    strtab += ('.nv.constant0.' + entry).encode() + b'\0'
    sh_sym_name = len(strtab)            # ".nv.shared.<entry>"
    strtab += ('.nv.shared.' + entry).encode() + b'\0'
    bank_name_off = len(strtab)
    strtab += ('$' + entry).encode() + b'\0'

    # Symbol order measured from the vendor: null, then the KERNEL function symbol at index 1, then the
    # section symbols. `.text` sh_info's low 24 bits point at the kernel symbol, so its index matters.
    syms = [struct.pack('<IBBHQQ', 0, 0, 0, 0, 0, 0)]
    func_sym = 1
    # The kernel symbol is STB_LOCAL (bind 0) with STO_CUDA_ENTRY, measured from the vendor: its kernel symbol
    # is `bind=0 type=2 other=0x10 shndx=63`. Binding it GLOBAL (what we did first) is wrong, and the vendor's
    # whole symbol table is local - its sh_info points past the last symbol.
    # The entry symbol's BINDING is not cosmetic. In the working single-kernel container built from vendor
    # sections the entry is info=0x12 (STB_GLOBAL | STT_FUNC); ours was 0x02 (STB_LOCAL). The big xmma cubin
    # happens to use LOCAL entries, so both forms exist in the wild - but this is the one field that differs
    # between a container that runs our EXIT and one that answers 715 for the same instruction.
    syms.append(struct.pack('<IBBHQQ', text_sym_name, (1 << 4) | 2, STO_CUDA_ENTRY, TEXT_IDX, 0, len(text)))
    syms.append(struct.pack('<IBBHQQ', text_sym_name, 0x03, 0, TEXT_IDX, 0, 0))
    # The vendor's .nv.constant0/.nv.shared `sh_info` point at a SYMBOL, not a section (0x59 = a symbol index in
    # the image this was measured on), so each of those sections needs its own named section symbol to point at.
    syms.append(struct.pack('<IBBHQQ', c0_sym_name, 0x03, 0, C0_IDX, 0, 0))
    syms.append(struct.pack('<IBBHQQ', sh_sym_name, 0x03, 0, SH_IDX, 0, 0))
    # the constant-bank symbol the .nv.constant0 sh_info points at, named "$<kernel>" as the vendor names it
    syms.append(struct.pack('<IBBHQQ', bank_name_off, (0 << 4) | 1, 0, C0_IDX, 0, 0))  # STB_LOCAL STT_OBJECT
    symtab = b''.join(syms)

    payloads = {'.shstrtab': shstr, '.strtab': strtab, '.symtab': symtab,
                '.nv.info': ninfo_m, '.nv.info.' + entry: ninfo_k,
                '.nv.rel.action': reloc, '.nv.constant0.' + entry: cbank, '.text.' + entry: text}
    if shared:
        payloads['.nv.shared.' + entry] = b''

    out = bytearray(64)
    layout = {}
    for n in names:
        if not n: continue
        pay = payloads[n]
        align = 128 if n.startswith('.text.') else (8 if n in ('.symtab', '.nv.rel.action') else 4)
        while len(out) % align: out.append(0)
        layout[n] = (len(out), len(pay))
        out += pay
    while len(out) % 8: out.append(0)
    shoff = len(out)
    out += bytes(len(names) * 64)
    phoff = len(out)
    ph = [(6, 5, phoff, 3*56, 3*56, 8), (1, 5, 0, 0, 0, 8), (1, 6, 0, 0, 0, 8)]
    for t, fl, off, fsz, msz, al in ph:
        out += struct.pack('<IIQQQQQQ', t, fl, off, 0, 0, fsz, msz, al)

    def shdr(i, name, typ, flags, off, size, link, info, align, entsize=0, addr=0):
        struct.pack_into('<IIQQQQIIQQ', out, shoff + i*64, offs.get(name, 0) if name else 0,
                         typ, flags, addr, off, size, link, info, align, entsize)

    shdr(I['.shstrtab'], '.shstrtab', SHT_STRTAB, 0, *layout['.shstrtab'], 0, 0, 1)
    shdr(I['.strtab'], '.strtab', SHT_STRTAB, 0, *layout['.strtab'], 0, 0, 1)
    shdr(I['.symtab'], '.symtab', SHT_SYMTAB, 0, *layout['.symtab'], I['.strtab'], 1, 8, 24)
    shdr(I['.nv.info'], '.nv.info', NV_INFO_TYPE, 0, *layout['.nv.info'], I['.symtab'], 0, 4)
    grp = TEXT_IDX if GROUP_BY_TEXT_SECTION else func_sym
    gi = G_INFO if G_INFO is not None else grp
    # The measurement is that .nv.constant0.<k> also carries its .text SECTION index (7 of 7 checked, 27 of 27
    # in the bigger image). This defaulted to func_sym, which is NOT what the vendor does, and a working
    # single-kernel image built from vendor sections shows the difference plainly: info 7 there, 1 here.
    gc = G_CONST if G_CONST is not None else grp
    gs = G_SHARED if G_SHARED is not None else grp     # 5 = .nv.shared section symbol
    shdr(I['.nv.info.' + entry], '.nv.info.' + entry, NV_INFO_TYPE, 0, *layout['.nv.info.' + entry],
         I['.symtab'], gi, 4)
    shdr(I['.nv.rel.action'], '.nv.rel.action', NV_RELOCINFO_TYPE, 0, *layout['.nv.rel.action'], 0, 0, 8, 8)
    shdr(C0_IDX, '.nv.constant0.' + entry, SHT_PROGBITS, SHF_ALLOC, *layout['.nv.constant0.' + entry], 0, gc, 4)
    # .text sh_info = (register count << 24) | kernel symbol index. Measured: the vendor's values are
    # 0x1e000001, 0x50000027, 0xff000057 ... - the high byte tracks each kernel's register usage, the low
    # 24 bits are its symbol index. Writing a bare symbol index gives the driver no register count.
    shdr(TEXT_IDX, '.text.' + entry, SHT_PROGBITS, TEXT_FLAGS, *layout['.text.' + entry], I['.symtab'],
         textinfo if textinfo is not None else (((text_regs if text_regs is not None else REGS) << 24) | func_sym), 128)
    if shared:
        shdr(SH_IDX, '.nv.shared.' + entry, SHT_NOBITS, 0x3, *layout['.nv.shared.' + entry], 0, gs, 16)

    struct.pack_into('<16sHHIQQQIHHHHHH', out, 0,
                     b'\x7fELF' + bytes([2, 1, 1, EI_OSABI, EI_ABIVERSION, 0, 0, 0, 0, 0, 0, 0]),
                     2, 190, E_VERSION, 0, phoff, shoff, eflags(sm),
                     64, 56, 3, 64, len(names), I['.shstrtab'])
    return bytes(out)

def main():
    out_path = sys.argv[1]
    entry = 'oc_min_sm80'
    sm, threads, words = 80, 128, []
    reloc, shared, mod_info, kern_info = b'', False, None, None
    regs = text_regs = textinfo = None
    paramrec = False
    shpair = False
    full_nvinfo = False
    vendor_layout = False
    i = 2
    while i < len(sys.argv):
        a = sys.argv[i]
        if a == '--entry': entry = sys.argv[i+1]; i += 2
        elif a == '--arch': sm = int(sys.argv[i+1]); i += 2
        elif a == '--threads': threads = int(sys.argv[i+1]); i += 2
        elif a == '--paramrec': paramrec = True; i += 1
        elif a == '--fullnvinfo': full_nvinfo = True; i += 1
        elif a == '--vendorlayout': vendor_layout = True; i += 1
        elif a == '--exitcount':
            n = int(sys.argv[i + 1])
            words = [bytes.fromhex('18790000000000000000000000c00f00')] * n
            i += 2
        elif a == '--shpair': shpair = True; i += 1
        elif a in ('--ginfo', '--gconst', '--gshared'):
            globals()[{'--ginfo': 'G_INFO', '--gconst': 'G_CONST', '--gshared': 'G_SHARED'}[a]] = int(sys.argv[i + 1], 0)
            i += 2
        elif a == '--textinfo': textinfo = int(sys.argv[i+1], 0); i += 2
        elif a == '--regs': regs = int(sys.argv[i+1]); i += 2
        elif a == '--textregs': text_regs = int(sys.argv[i+1]); i += 2
        elif a == '--modinfo': mod_info = open(sys.argv[i+1], 'rb').read(); i += 2
        elif a == '--kerninfo': kern_info = open(sys.argv[i+1], 'rb').read(); i += 2
        elif a == '--reloc': reloc = open(sys.argv[i+1], 'rb').read(); i += 2
        elif a == '--shared': shared = True; i += 1
        elif a == '--textfile':
            blob = open(sys.argv[i+1], 'rb').read()
            words = [blob[j:j+16] for j in range(0, len(blob) - 15, 16)]; i += 2
        elif a == '--word':
            h = sys.argv[i+1].replace('0x', '')
            words.append(bytes.fromhex(h.zfill(32))); i += 2
        else: i += 1
    img = build(entry, sm, threads, words, reloc, shared, mod_info, kern_info, regs, text_regs, textinfo, paramrec, shpair, not full_nvinfo, vendor_layout)
    open(out_path, 'wb').write(img)
    print("wrote %s: %d bytes, entry %s, sm_%d, e_flags 0x%06x, %d instruction(s), thread limit %d"
          % (out_path, len(img), entry, sm, eflags(sm), len(words) or 1, threads))

if __name__ == '__main__':
    main()
