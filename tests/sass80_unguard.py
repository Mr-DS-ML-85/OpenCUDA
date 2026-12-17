#!/usr/bin/env python3
"""Walk the LIVE path of a vendor kernel by neutralising its guard branches, and watch a device buffer.

The problem this solves: a library kernel returns immediately when its parameters are not what it expects, so a
probe sees "it completed" and learns nothing about the code behind the guard. Corrupting one instruction at a
time and seeing whether the kernel still completes tells you which instructions EXECUTE - that is the measurement
this is built on. Where execution stops, the instruction just before is a guard.

Findings it depends on, both measured:
  * `0x7919` is a conditional branch; its bits 16-47 carry an offset (the guards in this kernel have 0x2100, 0x2600)
  * `0x7918` is the padding word, and writing it does nothing - which is exactly what is wanted from a guard

Method, per iteration:
  1 corrupt instruction at a probe position with 0xFFFFFFFF...; if the kernel faults 715, that instruction EXECUTED
  2 bisect the boundary between the last executed instruction and the first that is not
  3 replace the instruction just before the boundary with the no-op word
  4 re-run with the device buffer and report whether anything was written
Repeat until the whole section is reached or no progress is made. Every step is printed, so the walk is auditable
and a stop is as informative as a step.

Usage: sass80_unguard.py <cubin> <kernel> [--max-steps N] [--buf BYTES]
Exit 3 (never 0) without a GPU, the cubin or the harness.
"""
import os
import struct
import subprocess
import sys

LOADER = os.environ.get('OC_LAUNCH_PARAMS', 'build/launch_params')
CUBIN = os.environ.get('OC_VENDOR_CUBIN',
                       os.path.join(os.environ.get('OC_CUBIN_CACHE', '.cache/vendor-cubins'),
                                    'cubin_sm80_97_539624B.bin'))
RELOC = os.environ.get('OC_RELOC_BLOB', 'tests/fixtures/rel16_zero.bin')
NOP = bytes.fromhex('18790000000000000000000000c00f00')      # measured: does nothing
TERM = bytes.fromhex('4d790000000000000000800300ea0f00')     # measured: terminates the kernel
BAD = b'\xff' * 16


def sections(d):
    shoff = struct.unpack_from('<Q', d, 0x28)[0]
    shnum, shx = struct.unpack_from('<HH', d, 0x3c)
    S = [struct.unpack_from('<IIQQQQIIQQ', d, shoff + i * 64) for i in range(shnum)]
    names = d[S[shx][4]:S[shx][4] + S[shx][5]]
    return S, [names[x[0]:names.find(b'\0', x[0])].decode('latin1') for x in S]


def build_module(text, out):
    """Our own container, with the vendor's instruction bytes as the body."""
    open('/tmp/oc_ug_body.bin', 'wb').write(text)
    r = subprocess.run(['python3', 'tests/sm80_minkernel.py', out, '--shared', '--reloc', RELOC,
                        '--paramrec', '--textfile', '/tmp/oc_ug_body.bin'], capture_output=True, text=True)
    return r.returncode == 0


def run(cubin, buf):
    cmd = [LOADER, cubin, 'oc_min_sm80']
    if buf:
        cmd += ['--buf', str(buf)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=90).stdout
    sy = next((l.split()[1] for l in r.splitlines() if l.startswith('synchronize')), 'hang')
    bf = next((l.split()[1] for l in r.splitlines() if l.startswith('buffer')), '-')
    val = next((l.split()[4] for l in r.splitlines() if l.startswith('first non-pattern')), '')
    return sy, bf, val


def find_guard(text, last_executed):
    """The guard is the last BRANCH at or before the last executed instruction.

    A guard branch is word 0x79?? with a non-zero offset in bits 64-95; the padding word 0x7918 has that field zero,
    which is exactly why it is a safe thing to write over a guard. Scanning backwards means the innermost guard is
    the one removed, so each step advances by the smallest amount and the walk stays auditable.
    """
    for pos in range(last_executed, -1, -1):
        w = bytes(text[16 * pos:16 * pos + 16])
        if len(w) < 16:
            continue
        lo_word = struct.unpack_from('<I', w, 0)[0]
        if (lo_word >> 8) & 0xff != 0x79:
            continue
        # The offset of a 0x79?? branch sits in the THIRD word (bits 64-95), not the second. Reading bits 16-47
        # found zeroes and made the heuristic skip the real guards, which is why the boundary would not move.
        off = struct.unpack_from('<I', w, 8)[0]
        if off != 0:
            return pos
    return last_executed


def reached(cubin, text, pos, buf):
    """Does execution reach instruction `pos`? Corrupt it and see whether the kernel faults."""
    t = bytearray(text)
    t[16 * pos:16 * pos + 16] = BAD
    if not build_module(bytes(t), cubin):
        return None
    sy, _, _ = run(cubin, buf)
    return sy != '0'


def _r16_refusal():
    sys.stderr.write(
        "REFUSED: no corpus to measure.\n"
        "  Vendor images are allowed only as LOCAL RE INPUT in .cache/ (gitignored, never committed,\n"
        "  never a build dependency). Supply them with tests/fetch_vendor_cubins.sh, or point\n"
        "  OC_CUBIN_CACHE at our own artefacts from tests/make_own_cubin.sh. Nothing is measured\n"
        "  and nothing is claimed until then.\n")
    sys.exit(3)


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 1
    src, kern = argv[1], argv[2]
    max_steps = int(argv[argv.index('--max-steps') + 1]) if '--max-steps' in argv else 12
    buf = int(argv[argv.index('--buf') + 1]) if '--buf' in argv else 4096

    if not os.path.exists(LOADER) or not os.path.exists(src):
        print('SKIP: need %s and %s' % (LOADER, src))
        return 3

    d = open(src, 'rb').read()
    S, sn = sections(d)
    ti = sn.index('.text.' + kern)
    text = bytearray(d[S[ti][4]:S[ti][4] + S[ti][5]])
    total = len(text) // 16
    text += TERM
    print('kernel: %s' % kern[:60])
    print('body: %d instructions, then a terminator' % total)

    for step in range(max_steps + 1):
        if not build_module(bytes(text), '/tmp/oc_ug.cubin'):
            print('  build failed'); return 1
        sy, bf, val = run('/tmp/oc_ug.cubin', buf)
        print('  step %-2d sync %-6s buffer %-10s %s' % (step, sy, bf, val))
        if bf == 'CHANGED':
            print('  >>> the kernel WROTE to the device buffer')
            return 0
        if step == max_steps:
            break
        # bisect the boundary between executed and not-executed
        lo, hi = 0, total - 1
        if reached('/tmp/oc_ug.cubin', bytes(text), lo, buf) is not True:
            print('  execution does not even reach instruction 0; stopping'); break
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            r = reached('/tmp/oc_ug.cubin', bytes(text), mid, buf)
            if r is None:
                print('  probe build failed at %d' % mid); break
            if r:
                lo = mid
            else:
                hi = mid
        if not reached('/tmp/oc_ug.cubin', bytes(text), hi, buf):
            # The guard is the BRANCH, not the last instruction before the boundary. Neutralising the wrong one
            # produced a 715 on the first attempt: the word at hi-1 was ordinary code, and skipping the branch
            # that used to jump over it exposed a region that does not decode when entered directly.
            g = find_guard(bytes(text), lo)
            w = bytes(text[16 * g:16 * g + 16])
            print('  boundary: executes to %d, stops before %d; guard candidate %d (%s)'
                  % (lo, hi, g, w.hex(' ')))
            if w == NOP:
                print('  that instruction is already the no-op word; no further progress'); break
            text[16 * g:16 * g + 16] = NOP
        else:
            print('  every instruction up to %d executes; stopping' % total)
            break

    print('stopped at step limit; see the per-step lines above')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
