#!/usr/bin/env python3
"""Rewrite one .text section of a cubin with our own instruction words, keeping everything else intact.

This is the harness for naming opcodes: the container, .nv.info, symbols and constant bank all stay as the
vendor shipped them, so the ONLY thing under test is the instruction word we hand it.

Usage: sm80_patch_text.py <in.cubin> <out.cubin> <kernel-substring> [word-words...]
Words are 32 hex digits (128-bit, little-endian halves). Without words the section is filled with EXIT.
"""
import struct, sys
sys.path.insert(0, 'tests')
from sm80_reserialize import parse, emit

src, dst, match = sys.argv[1], sys.argv[2], sys.argv[3]
words = [bytes.fromhex(w) for w in sys.argv[4:]]
EXIT = bytes.fromhex('00007918' '00000000' '00000000' '000fc000')
assert len(EXIT) == 16

m = parse(src)
strtab = m['payloads'][1]                    # .shstrtab is section 1 in every cubin we have
def nm_of(sh):
    e = strtab.find(b'\0', sh[0]); return strtab[sh[0]:e].decode('latin1')

targets = [i for i, sh in enumerate(m['shs']) if nm_of(sh).startswith('.text.') and match in nm_of(sh)]
if not targets:
    print("no .text section matches %r" % match); sys.exit(2)
i = targets[0]
sh = m['shs'][i]
n = sh[5] // 16
body = b''.join(words) + EXIT * (n - len(words))
assert len(body) == sh[5], "instruction count must not change the section size"
m['payloads'][i] = body
img = emit(m)
open(dst, 'wb').write(img)
print("patched section %d (%s): %d instructions, %d replaced, %d EXITs"
      % (i, nm_of(sh)[:52], n, len(words), n - len(words)))
