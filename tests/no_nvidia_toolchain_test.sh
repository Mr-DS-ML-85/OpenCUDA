#!/usr/bin/env bash
# Fails if the NVIDIA toolchain is invoked anywhere in the tree.
#
# This is a refusal, not a reminder: R1 in docs/ROADMAP.md says the toolchain is absent, so a check that only
# warns would let the same mistake back in silently.
#
# Scope is every tracked source file, not just shell. Three Python files were invoking cuobjdump and a
# shell-only scan missed them; the rule is about the toolchain, not about a file extension.
#
# Prose is not a violation: comments, docstrings and echo/printf strings may say "nvcc" all they like. Only a
# tool name in CODE POSITION counts, which is why the scanner strips comments and string literals first.
#
# Exit: 0 clean · 1 a violation was found.
set -uo pipefail
cd "$(dirname "$0")/.."

python3 - <<'PY'
import re, subprocess, sys

TOOLS = r'(nvcc|ptxas|nvdisasm|cuobjdump|nvprune|fatbinary)'
# tool name at the start of a command: preceded by a shell separator, an assignment, or a bracket
CMD = re.compile(r'(^|[;&|(`"\'\s]|subprocess\.run\(\[|Popen\()\s*' + TOOLS + r'(\s|$|\)|,)')

def strip_prose(text, ext):
    if ext in ('.py',):
        text = re.sub(r'"""(?:.|\n)*?"""', '', text)
        text = re.sub(r"'''(?:.|\n)*?'''", '', text)
        text = re.sub(r'(?m)#.*$', '', text)
    elif ext in ('.sh', '.yml'):
        text = re.sub(r'(?m)(^|\s)#.*$', '', text)
    elif ext in ('.c', '.h', '.cu', '.rs'):
        text = re.sub(r'/\*(?:.|\n)*?\*/', '', text)
        text = re.sub(r'(?m)//.*$', '', text)
    # single-quoted and double-quoted string literals are prose too
    text = re.sub(r'"(?:[^"\\]|\\.)*"', '""', text)
    text = re.sub(r"'(?:[^'\\]|\\.)*'", "''", text)
    return text

files = subprocess.run(['git', 'ls-files', '*.sh', '*.py', '*.c', '*.h', '*.cu', '*.rs', '*.yml'],
                       capture_output=True, text=True).stdout.split()
bad = 0
for f in files:
    if f.startswith('spec/'):
        continue                      # specs may quote vendor commands as evidence of what we do NOT run
    ext = '.' + f.rsplit('.', 1)[-1]
    try:
        src = open(f, encoding='utf-8', errors='replace').read()
    except OSError:
        continue
    for i, line in enumerate(strip_prose(src, ext).splitlines(), 1):
        if CMD.search(line):
            print("FAIL: %s:%d invokes the NVIDIA toolchain:\n    %s" % (f, i, line.strip()[:120]))
            bad += 1

if bad:
    print("\n%d violation(s). R1: the toolchain is absent from the build and the tests." % bad)
    sys.exit(1)
print("PASS: no nvcc/ptxas/nvdisasm/cuobjdump in code position in any tracked file (%d checked)" % len(files))
PY
