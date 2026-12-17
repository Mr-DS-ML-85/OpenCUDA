#!/usr/bin/env python3
"""READ SASS FOR OUR OWN KERNELS: the driver's compute cache is a labelled corpus.

The driver JIT-compiles the PTX we emit and keeps the result in `~/.nv/ComputeCache` as an **ELF cubin**. That is
SASS whose meaning we already know, because we wrote the PTX: `o[0] = 42.0f;` is one store of one constant. No
NVIDIA tool is involved - the driver produced it in the normal course of running our kernel - so this does not
touch R1, and it is the first ground truth we have had for sm_80-family encodings.

METHOD: record the cache, compile and run one kernel through our own runtime, diff the cache, read the new ELF.
Every word is then tied to a construct whose semantics are known by construction.

This is a *labelled corpus*, not a disassembler: it says what these particular words do, and it does not generalise
a field map on its own. `--diff A B` takes two kernels and prints the words that differ, which is how a store was
separated from a load: the store word disappears when the kernel stops storing.

Usage: sass_from_compute_cache.py <file.cu> <kernel> [nfloats]
       sass_from_compute_cache.py --diff <a.cu:kernelA> <b.cu:kernelB>
Exit 3 (never 0) without a GPU or the runtime harness.
"""
import glob
import os
import struct
import subprocess
import sys

CACHE = os.path.expanduser('~/.nv/ComputeCache')
RT = os.environ.get('OC_RUN', '/tmp/run')


def cache_set():
    return set(glob.glob(os.path.join(CACHE, '*', '*.bin')))


def words(path):
    d = open(path, 'rb').read()
    shoff = struct.unpack_from('<Q', d, 0x28)[0]
    shnum, shx = struct.unpack_from('<HH', d, 0x3c)
    S = [struct.unpack_from('<IIQQQQIIQQ', d, shoff + i * 64) for i in range(shnum)]
    names = d[S[shx][4]:S[shx][4] + S[shx][5]]
    out = {}
    for i, x in enumerate(S):
        nm = names[x[0]:names.find(b'\0', x[0])].decode('latin1')
        if nm.startswith('.text') and x[5]:
            t = d[x[4]:x[4] + x[5]]
            out[nm] = [struct.unpack_from('<4I', t, 16 * j) for j in range(len(t) // 16)]
    return out


def compile_and_run(cu, kern, nfloats=1):
    """Compile with our own frontend, run through the runtime, and return the SASS the driver cached."""
    import ctypes
    L = ctypes.CDLL('target/release/libonvrtc.so')
    src = open(cu, 'rb').read()
    p = ctypes.c_void_p()
    L.nvrtcCreateProgram(ctypes.byref(p), src, os.path.basename(cu).encode(), 0, None, None)
    rc = L.nvrtcCompileProgram(p, 0, None)
    if rc:
        log = ctypes.create_string_buffer(4096)
        L.nvrtcGetProgramLog(p, log)
        print('compile failed:', log.value.decode()[:200])
        return None
    n = ctypes.c_size_t()
    L.nvrtcGetPTXSize(p, ctypes.byref(n))
    b = ctypes.create_string_buffer(n.value + 1)
    L.nvrtcGetPTX(p, b)
    open('/tmp/occ.ptx', 'wb').write(b.value)
    before = cache_set()
    r = subprocess.run([RT, '/tmp/occ.ptx', kern, str(nfloats)], capture_output=True, text=True, timeout=120)
    after = cache_set()
    new = sorted(after - before)
    if not new:
        print('no new cache entry; the driver may reuse one. stdout:', r.stdout.strip()[:120])
        return None
    return new[-1]


def show(path):
    for sec, ws in words(path).items():
        print('%s: %d words' % (sec, len(ws)))
        for j, w in enumerate(ws):
            print('  %2d  %08x %08x %08x %08x   hi8 0x%02x lo8 0x%02x'
                  % (j, w[0], w[1], w[2], w[3], (w[0] >> 8) & 0xFF, w[0] & 0xFF))


def main(argv):
    if not os.path.isdir(CACHE):
        print('SKIP: no driver compute cache at %s' % CACHE)
        return 3
    if not os.path.exists(RT):
        print('SKIP: no runtime harness at %s' % RT)
        return 3
    if len(argv) > 3 and argv[1] == '--diff':
        got = {}
        for spec in argv[2:4]:
            cu, kern = spec.rsplit(':', 1)
            p = compile_and_run(cu, kern)
            if not p:
                return 3
            got[kern] = [w for ws in words(p).values() for w in ws]
        a, b = got[argv[2].rsplit(':', 1)[1]], got[argv[3].rsplit(':', 1)[1]]
        sa = {'%08x %08x %08x %08x' % w for w in a}
        sb = {'%08x %08x %08x %08x' % w for w in b}
        print('words only in %s:' % argv[2].rsplit(':', 1)[1])
        for w in sorted(sa - sb):
            print('   ', w)
        print('words only in %s:' % argv[3].rsplit(':', 1)[1])
        for w in sorted(sb - sa):
            print('   ', w)
        return 0
    if len(argv) < 3:
        print(__doc__)
        return 2
    p = compile_and_run(argv[1], argv[2], int(argv[3]) if len(argv) > 3 else 1)
    if not p:
        return 3
    print('cache entry: %s' % p)
    show(p)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
