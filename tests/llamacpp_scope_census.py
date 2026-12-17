#!/usr/bin/env python3
"""Which constructs do llama.cpp's CUDA sources actually use?

B1's scope should be measured, not asserted. This counts the language features used by ggml-cuda's .cu/.cuh files so
the subset can be closed against evidence: a construct the sources use and this frontend refuses is a real gap; a
construct they never use is a boundary that costs nothing.

Usage: llamacpp_scope_census.py [ggml-cuda-dir]
"""
import os
import re
import sys
from collections import Counter


def strip_comments(s):
    s = re.sub(r'/\*.*?\*/', ' ', s, flags=re.S)
    s = re.sub(r'//[^\n]*', ' ', s)
    return s


FEATURES = [
    ("shared memory",   r'__shared__'),
    ("__syncthreads",   r'__syncthreads\s*\('),
    ("atomicAdd",       r'atomicAdd\s*\('),
    ("other atomics",   r'atomic(?:CAS|Exch|Max|Min|And|Or|Xor|Inc|Dec|Add)\s*\('),
    ("__shfl_*",        r'__shfl_(?:down|up|xor|idx)?_?sync?\s*\('),
    ("__ballot_sync",   r'__ballot_sync\s*\(|__ballot\s*\('),
    ("__dp4a",          r'__dp4a\s*\('),
    ("float4",          r'\bfloat4\b'),
    ("half2",           r'\bhalf2\b'),
    ("template",        r'\btemplate\s*<'),
    ("else",            r'\belse\b'),
    ("switch",          r'\bswitch\s*\('),
    ("do/while",        r'\bdo\s*\{'),
    ("break",           r'\bbreak\s*;'),
    ("continue",        r'\bcontinue\s*;'),
    ("goto",            r'\bgoto\b'),
    ("struct",          r'\bstruct\b'),
    ("union",           r'\bunion\b'),
    ("typedef",         r'\btypedef\b'),
    ("static",          r'\bstatic\b'),
    ("extern",          r'\bextern\b'),
    ("division /",      r'[^/*]/[^/*=]'),
    ("modulo %",        r'[^%]%[^%=]'),
    ("shift << >>",     r'<<|>>'),
    ("bitwise & | ^",   r'&(?!&)|\|(?!\|\|)|\^(?!\^)'),
    ("compound op",     r'\+=|-=|\*=|/=|%=|&=|\|=|\^=|<<=|>>='),
]


def main(argv):
    d = argv[1] if len(argv) > 1 else '/run/media/irfan/models/build/llama.cpp/ggml/src/ggml-cuda'
    if not os.path.isdir(d):
        print(f"no llama.cpp CUDA sources at {d}")
        return 3
    files = []
    for root, _, names in os.walk(d):
        for n in names:
            if n.endswith('.cu') or n.endswith('.cuh'):
                files.append(os.path.join(root, n))
    counts = Counter()
    per_file = {}
    for f in files:
        try:
            src = strip_comments(open(f, errors='ignore').read())
        except OSError:
            continue
        hits = {}
        for name, pat in FEATURES:
            c = len(re.findall(pat, src))
            if c:
                hits[name] = c
                counts[name] += c
        if hits:
            per_file[f] = hits
    print(f"llama.cpp CUDA sources: {len(files)} files under {d}\n")
    print(f"  {'construct':16s} {'occurrences':>11s}  files")
    for name, _ in FEATURES:
        if counts[name]:
            nf = sum(1 for h in per_file.values() if name in h)
            print(f"  {name:16s} {counts[name]:11d}  {nf}")
    missing = [n for n, _ in FEATURES if not counts[n]]
    if missing:
        print("\n  never used by these sources: " + ", ".join(missing))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
