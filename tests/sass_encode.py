import re, subprocess, os
CUOBJ = next((p for p in ['/usr/local/cuda/bin/cuobjdump','/home/irfan/miniconda3/bin/cuobjdump'] if os.path.exists(p)), 'cuobjdump')
s = subprocess.run([CUOBJ,'-sass','/tmp/b_cvta.cubin'],capture_output=True,text=True).stdout
items=[]
for line in s.splitlines():
    m = re.search(r'/\*([0-9a-f]{4})\*/\s+(.*?);', line)
    mw = re.search(r'(0x[0-9a-f]{16})', line)
    if m and mw: items.append((m.group(1), m.group(2).strip(), int(mw.group(1),16)))

DST_BIT, DST_W = 2, 8
IMM_BIT, IMM_W = 23, 32
dst_mask = ((1<<DST_W)-1) << DST_BIT
imm_mask = ((1<<IMM_W)-1) << IMM_BIT

print("MOV32I re-encode: base(dst=0,imm=0) | dst<<2 | imm<<23  ==  measured word?")
ok=bad=0
for a,b,w in items:
    m = re.match(r'MOV32I\s+R(\d+),\s*(0x[0-9a-f]+)', b)
    if not m: continue
    dst, imm = int(m.group(1)), int(m.group(2),16)
    base = w & ~dst_mask & ~imm_mask
    re_enc = base | (dst<<DST_BIT) | (imm<<IMM_BIT)
    same = (re_enc == w)
    ok += same; bad += (not same)
    print(f"  {a} {b:26s} measured 0x{w:016x}  re-encoded 0x{re_enc:016x}  {'OK' if same else 'MISMATCH'}")
    if same:
        print(f"       base 0x{base:016x}  dst<<2 0x{dst<<DST_BIT:016x}  imm<<23 0x{imm<<IMM_BIT:016x}")

print(f"\nMOV32I: {ok} reproduced exactly, {bad} mismatched")
# The same base must serve every MOV32I, which is the real test of the field split.
bases = set()
for a,b,w in items:
    m = re.match(r'MOV32I\s+R(\d+),\s*(0x[0-9a-f]+)', b)
    if m: bases.add(w & ~dst_mask & ~imm_mask)
print("distinct bases across MOV32I instances:", [f"0x{x:016x}" for x in bases], "->", "CONSISTENT" if len(bases)==1 else "INCONSISTENT")
