#!/usr/bin/env python3
"""Find words that WRITE to memory, by substituting them into a kernel that observes a device buffer.

Setup: a kernel that completes (synchronize 0) and leaves a device buffer untouched. Every parameter slot points at
that buffer, so registers inside the kernel hold valid writable addresses. Substitute one instruction with a
candidate word at several POSITIONS and launch again. If the buffer changes, the candidate wrote through a live
address - which makes it a memory-writing instruction and shows the value it wrote.

POSITION MATTERS and the first version of this probe did not know it. At instruction 0 no register holds anything,
so a store there faults instead of writing; a relative branch lands in different code at different offsets. The
same word therefore answers differently at offset 0, 8 and 16, and the sweep is the difference between testing a
word and testing one occurrence of it.

What a CHANGED verdict does NOT prove: which register supplied the address, or that the write is the word's only
effect (it may also clobber a register the body later uses). It says "this word can write memory", which is the
fact the encoder needs before admitting it.

Usage: sass80_write_probe.py [cubin] [positions like 0,8,16] [max-opcodes]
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


def sections(d):
    shoff = struct.unpack_from('<Q', d, 0x28)[0]
    shnum, shx = struct.unpack_from('<HH', d, 0x3c)
    S = [struct.unpack_from('<IIQQQQIIQQ', d, shoff + i * 64) for i in range(shnum)]
    names = d[S[shx][4]:S[shx][4] + S[shx][5]]
    sn = [names[x[0]:names.find(b'\0', x[0])].decode('latin1') for x in S]
    return S, sn


def kernels(d, S):
    """Kernel names come from the SYMBOL string table (.symtab's sh_link), never from .shstrtab."""
    st = [i for i, x in enumerate(S) if x[1] == 2][0]
    ss = S[S[st][6]]
    strs = d[ss[4]:ss[4] + ss[5]]
    out = []
    for j in range(S[st][5] // 24):
        n, info, other, idx, val, sz = struct.unpack_from('<IBBHQQ', d, S[st][4] + 24 * j)
        if other != 0x10 or sz == 0:
            continue
        nm = strs[n:strs.find(b'\0', n)].decode('latin1')
        nm = nm[len('.text.'):] if nm.startswith('.text.') else nm
        if nm and nm not in out:
            out.append(nm)
    return out


def run(path, kern):
    r = subprocess.run([LOADER, path, kern, '--buf', '4096'], capture_output=True, text=True, timeout=60).stdout
    sy = next((l.split()[1] for l in r.splitlines() if l.startswith('synchronize')), 'hang')
    bf = next((l.split()[1] for l in r.splitlines() if l.startswith('buffer')), '-')
    val = next((l.split()[4] for l in r.splitlines() if l.startswith('first non-pattern')), '')
    return sy, bf, val


def _r16_refusal():
    sys.stderr.write(
        "REFUSED: no corpus to measure.\n"
        "  Vendor images are allowed only as LOCAL RE INPUT in .cache/ (gitignored, never committed,\n"
        "  never a build dependency). Supply them with tests/fetch_vendor_cubins.sh, or point\n"
        "  OC_CUBIN_CACHE at our own artefacts from tests/make_own_cubin.sh. Nothing is measured\n"
        "  and nothing is claimed until then.\n")
    sys.exit(3)


def main(argv):
    cubin = argv[1] if len(argv) > 1 else CUBIN
    positions = [int(x) for x in (argv[2] if len(argv) > 2 else '0,8,16').split(',')]
    limit = int(argv[3]) if len(argv) > 3 else 8

    if not os.path.exists(LOADER):
        print('SKIP: no harness at %s - bash tests/build_launch_params.sh' % LOADER)
        return 3
    if not os.path.exists(cubin):
        print('REFUSED (R16): no cubin at %s - this tree will not read NVIDIA\'s; build one with tests/make_own_cubin.sh' % cubin)
        return 3
    if not subprocess.run(['sh', '-c', 'command -v nvidia-smi >/dev/null && nvidia-smi -L 2>/dev/null | grep -q .']).returncode == 0:
        print('SKIP: no GPU visible')
        return 3

    d = open(cubin, 'rb').read()
    S, sn = sections(d)
    names = kernels(d, S)

    obs = None
    for k in names:
        sy, bf, _ = run(cubin, k)
        if sy == '0' and bf == 'unchanged':
            obs = k
            break
    if obs is None:
        print('SKIP: no kernel both completes and leaves the buffer untouched')
        return 3
    ti = sn.index('.text.' + obs)
    print('observation kernel: %s' % obs[:58])
    print('baseline: %s' % (run(cubin, obs),))

    # harvest one real word per opcode from .text ONLY - a constant bank is data, not instructions
    first = {}
    for i, x in enumerate(S):
        if not sn[i].startswith('.text.') or x[5] == 0:
            continue
        t = d[x[4]:x[4] + x[5]]
        for j in range(len(t) // 16):
            w = t[j * 16:(j + 1) * 16]
            first.setdefault((struct.unpack_from('<I', w, 0)[0] >> 8) & 0xff, w)

    print('\n  %-7s %s' % ('opcode', '  '.join('pos %-2d' % p for p in positions)))
    hits = 0
    for op in sorted(first)[:limit]:
        w = first[op]
        cells = []
        for p in positions:
            img = bytearray(d)
            img[S[ti][4] + 16 * p:S[ti][4] + 16 * p + 16] = w
            path = '/tmp/oc_wp.cubin'
            open(path, 'wb').write(img)
            sy, bf, val = run(path, obs)
            if bf == 'CHANGED':
                hits += 1
                cells.append('%s/WROTE' % sy)
            else:
                cells.append('%s/%s' % (sy, bf[:6] if bf != '-' else '-'))
        print('  0x%02x    %s' % (op, '  '.join('%-10s' % c for c in cells)))

    print('\nwords that wrote to the buffer: %d' % hits)
    print('A WROTE cell means the word reached memory through a live address. It does not say which register held')
    print('the address, nor that the write is the word\'s only effect.')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
