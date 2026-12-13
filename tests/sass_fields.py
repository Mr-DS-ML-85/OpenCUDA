import re, subprocess, os
CUOBJ = next((p for p in ['/usr/local/cuda/bin/cuobjdump','/home/irfan/miniconda3/bin/cuobjdump'] if os.path.exists(p)), 'cuobjdump')
s = subprocess.run([CUOBJ,'-sass','/tmp/b_cvta.cubin'],capture_output=True,text=True).stdout
items=[]
for line in s.splitlines():
    m = re.search(r'/\*([0-9a-f]{4})\*/\s+(.*?);', line)
    if not m: continue
    addr, body = m.group(1), m.group(2).strip()
    # word appears after the instruction text in cuobjdump output
    mw = re.search(r'(0x[0-9a-f]{16})', line)
    if mw: items.append((addr, body, int(mw.group(1),16)))

def fld(w, bit, width=8): return (w >> bit) & ((1<<width)-1)

print(f"{'addr':5s} {'instruction':42s} {'b2':>4s} {'b10':>4s} {'b23':>4s} {'b28':>4s}")
for addr, body, w in items:
    print(f"{addr:5s} {body[:42]:42s} {fld(w,2):4d} {fld(w,10):4d} {fld(w,23):4d} {fld(w,28):4d}")

# hypothesis: bits 2-9 hold the destination register when the text starts "OP Rn,"
ok=bad=0
for addr, body, w in items:
    m = re.match(r'([A-Z][A-Z0-9._]+)\s+R(\d+)', body)
    if not m: continue
    want = int(m.group(2)); got = fld(w,2)
    if want==got: ok+=1
    else:
        bad+=1; print(f"  MISMATCH {m.group(1)} dst R{want} vs field {got}")

print(f"\ndst at bits 2-9: {ok} match, {bad} mismatch")
