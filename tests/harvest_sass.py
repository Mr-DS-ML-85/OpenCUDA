import glob, re, struct, subprocess, collections
cands = glob.glob('/home/irfan/cublas-probe/build/*.cubin') + glob.glob('/tmp/*.cubin')
if not cands:
    print("NO CUBIN FOUND")
    raise SystemExit
f = cands[0]
print("cubin:", f)
# .text size from readelf section headers
out = subprocess.run(['readelf','-SW',f],capture_output=True,text=True).stdout
text = None
for line in out.splitlines():
    m = re.search(r'\]\s+(\.text\S*)\s+\w+\s+[0-9a-f]+\s+[0-9a-f]+\s+([0-9a-f]+)', line)
    if m and m.group(1) == '.text':
        text = int(m.group(2), 16); break
CUOBJ = next((p for p in ['/usr/local/cuda/bin/cuobjdump','/home/irfan/miniconda3/bin/cuobjdump','/usr/bin/cuobjdump'] if __import__('os').path.exists(p)), 'cuobjdump')
sass = subprocess.run([CUOBJ,'-sass',f],capture_output=True,text=True).stdout
instr = re.findall(r'/\*([0-9a-f]{4})\*/\s+(@!?P\d\s+)?([A-Z][A-Z0-9._]+)', sass)
print(f".text bytes = {text}, instructions = {len(instr)}")
if text and instr:
    print(f"bytes per instruction = {text/len(instr):.2f}   (8.00 => 64-bit words, model holds)")
# measured encodings: hex word per mnemonic
words = re.findall(r'/\*[0-9a-f]{4}\*/\s+(@!?P\d\s+)?([A-Z][A-Z0-9._]+)[^\n]*?(0x[0-9a-f]{16})', sass)
sample = collections.OrderedDict()
for _pred, mn, w in words:
    if mn not in sample:
        sample[mn] = int(w, 16)
print(f"distinct mnemonics with encodings: {len(sample)}")
for mn, w in list(sample.items())[:28]:
    print(f"  {mn:12s} 0x{w:016x}")
