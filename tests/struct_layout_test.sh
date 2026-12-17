#!/usr/bin/env bash
# Gate: the struct layout this frontend computes must equal the layout a C compiler computes from the same header.
#
# This is what makes `p->ne[0]` mean what llama.cpp means by it. Both sides are produced mechanically: `ocgen layout`
# prints our offsets, gcc prints `offsetof` for the same struct, and the two are compared line by line. A guessed
# offset compiles cleanly and reads the wrong field - the failure mode this project keeps meeting.
set -u
cd "$(dirname "$0")/.."
HDR=tests/fixtures/ggml_tensor_probe.h
[ -f "$HDR" ] || { echo "FAIL: $HDR missing"; exit 3; }
cargo build -q --release -p ocgen 2>/dev/null || { echo "FAIL: ocgen did not build"; exit 3; }

python3 - "$HDR" <<'PY' > /tmp/oc_layout_src.cu
import re, sys
src = open(sys.argv[1]).read()
body = re.search(r'struct ggml_tensor \{(.*?)\n\};', src, re.S).group(1)
body = body.replace('enum { GGML_TYPE_F32_, GGML_TYPE_COUNT_ }', 'int')
body = body.replace('enum { GGML_OP_NONE_ }', 'int')
# The #defines matter: `int64_t ne[GGML_MAX_DIMS]` folds to 0 if the macro is missing, and a zero-length array is a
# silently wrong layout. They are emitted first so the array sizes are real.
for line in src.splitlines():
    if line.startswith('#define'):
        print(line)
print('struct ggml_tensor {' + body + '\n};')
print('__global__ void dummy(void) { }')
PY

./target/release/ocgen layout /tmp/oc_layout_src.cu > /tmp/oc_ours.txt 2>/tmp/oc_layout.err || {
    echo "FAIL: ocgen layout: $(cat /tmp/oc_layout.err)"; exit 1; }

python3 - "$HDR" <<'PY' > /tmp/oc_off.c
import re, sys
hdr = sys.argv[1]
src = open(hdr).read()
body = re.search(r'struct ggml_tensor \{(.*?)\n\};', src, re.S).group(1)
names = []
for line in body.splitlines():
    line = line.split('//')[0].strip()
    if not line or not line.endswith(';'):
        continue
    # `enum { A, B } type;` -> the field name is what follows the closing brace
    line = re.sub(r'enum\s*\{[^}]*\}', 'int', line)
    m = re.match(r'.*?([A-Za-z_][A-Za-z0-9_]*)\s*(\[[^\]]*\])?\s*;$', line)
    if m:
        names.append(m.group(1))
print(f'#include "{hdr}"')
print('#include <stdio.h>')
print('int main(void) {')
print('    printf("struct ggml_tensor %zu %zu\\n", sizeof(struct ggml_tensor), _Alignof(struct ggml_tensor));')
for n in names:
    print(f'    printf("  {n} %zu %zu\\n", offsetof(struct ggml_tensor, {n}), sizeof(((struct ggml_tensor *)0)->{n}));')
print('    return 0;\n}')
PY

cc -O0 -o /tmp/oc_off /tmp/oc_off.c 2>/tmp/oc_off.err || { echo "FAIL: gcc probe:"; head -5 /tmp/oc_off.err; exit 3; }
/tmp/oc_off > /tmp/oc_abi.txt

sort /tmp/oc_ours.txt > /tmp/oc_ours_s.txt
sort /tmp/oc_abi.txt  > /tmp/oc_abi_s.txt
if diff -u /tmp/oc_abi_s.txt /tmp/oc_ours_s.txt > /tmp/oc_diff.txt; then
    echo "PASS: our struct layout equals gcc's offsetof layout ($(wc -l < /tmp/oc_ours_s.txt) lines compared)"
    exit 0
fi
echo "FAIL: our layout differs from the ABI the header declares"
head -25 /tmp/oc_diff.txt
exit 1
