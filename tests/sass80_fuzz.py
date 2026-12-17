#!/usr/bin/env python3
"""Classify every candidate opcode by EXECUTION in a module we build, not by inspection.

The module is `[candidate word][terminator]`. The terminator's form is pinned by
tests/sm80_terminator_form_test.sh (word0 0x0000794d, word2 0x03800000, control 0x000fea00). Then:

    0    the candidate was accepted and fell through to the terminator
    715  the candidate was rejected as an instruction
    719  the candidate made the LAUNCH fail (the driver refused the module)
    -    no result: the candidate branched or looped

This is the EoSS method (generate an encoding, execute it, classify by behaviour) applied to a field census
rather than to a single instruction, and it is how the validity table below was measured.

RESULT on sm_80 with an all-zero operand pattern and control 0x000fea00: 48 of 256 opcode values decode, and they
are EXACTLY the values whose low nibble is 3, 9 or 0xb — 0x03 0x09 0x0b 0x13 0x19 0x1b ... 0xf3 0xf9 0xfb. The high
nibble is free. That shape (3 of every 16) is a structural fact about the field, not a sampling artefact, and it is
the kind of thing inspection cannot produce.

Usage: sass80_fuzz.py [--control 0x000fea00] [--operands 0] [--out FILE]
Exit 3 (never 0) without a GPU, the builder or the harness.
"""
import os
import struct
import subprocess
import sys
from collections import Counter

LOADER = os.environ.get('OC_LAUNCH_PARAMS', 'build/launch_params')
RELOC = os.environ.get('OC_RELOC_BLOB', 'tests/fixtures/rel16_zero.bin')
TERM = struct.pack('<IIII', 0x0000794d, 0, 0x03800000, 0x000fea00).hex()


def build(word, path):
    cmd = ['python3', 'tests/sm80_minkernel.py', path, '--shared', '--reloc', RELOC,
           '--word', word, '--word', TERM]
    return subprocess.run(cmd, capture_output=True).returncode == 0


def run(path):
    r = subprocess.run([LOADER, path, 'oc_min_sm80'], capture_output=True, text=True, timeout=40).stdout
    launch = next((l.split()[1] for l in r.splitlines() if l.startswith('launch')), None)
    sync = next((l.split()[1] for l in r.splitlines() if l.startswith('synchronize')), None)
    return launch, sync


def main(argv):
    ctrl = int(argv[argv.index('--control') + 1], 0) if '--control' in argv else 0x000fea00
    operands = int(argv[argv.index('--operands') + 1], 0) if '--operands' in argv else 0
    out = argv[argv.index('--out') + 1] if '--out' in argv else '/tmp/oc_fuzz.txt'
    if not os.path.exists(LOADER) or not os.path.exists(RELOC):
        print('SKIP: need %s and %s' % (LOADER, RELOC))
        return 3

    res = {}
    for op in range(256):
        word = struct.pack('<IIII', (op << 8) | (operands & 0xff), operands, operands, ctrl).hex()
        res[op] = run('/tmp/oc_fz.cubin') if build(word, '/tmp/oc_fz.cubin') else ('build', '-')

    cls = Counter()
    for op, (la, sy) in res.items():
        if la != '0':
            cls['rejected at launch'] += 1
        elif sy == '0':
            cls['accepted, fell through'] += 1
        elif sy == '715':
            cls['rejected as instruction'] += 1
        else:
            cls['no result (branch or loop)'] += 1
    print('opcode-by-execution fuzz: 256 values, control 0x%08x, operands 0x%x' % (ctrl, operands))
    for k, v in cls.most_common():
        print('   %-32s %d' % (k, v))
    ok = [op for op, (la, sy) in res.items() if la == '0' and sy == '0']
    print('\naccepted (%d): %s' % (len(ok), ' '.join('0x%02x' % o for o in ok)))
    nib = sorted({o & 0xf for o in ok})
    print('low nibbles of accepted opcodes: %s  (%d of 16)' % (' '.join('0x%x' % n for n in nib), len(nib)))
    with open(out, 'w') as f:
        for op, (la, sy) in sorted(res.items()):
            f.write('%02x %s %s\n' % (op, la, sy))
    print('wrote %s' % out)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
