# What the public SASS reverse-engineering field has, and what we can take

## Method

Read the public work published up to this point (2026), state what each one actually recovers, and decide per item
whether we can use it **without** running an NVIDIA tool (rule R1: no `nvcc`, `ptxas`, `nvdisasm`, `cuobjdump`).
Nothing below was executed; the sources are cited so a reader can check them.

## Evidence

| Work | What it recovers | Method it uses | Usable under R1? |
|---|---|---|---|
| **EoSS** (ASPLOS '27, pp. 317–332) | machine-readable ISA specs for SM70–SM121, 539–1338 runtime-valid **instruction classes** per target | extract the *Rosetta String* from NVIDIA tooling, generate encodings, execute them by **binary patching** on real hardware | **yes, the idea**: patch-and-execute needs no tool |
| **SASSquatch** (Feb 2026) | which opcode values the hardware accepts per generation, plus undocumented PTX↔SASS combinations | Phase 3 **patches the opcode field of a real cubin and executes every value**, classifying Valid / Illegal / Wrong-output / Load-failed | **yes** — it is exactly the probe we can run on a cubin *we* assemble |
| **nvdisasm-re** (Oct 2026) | the embedded per-arch **machine descriptions**, turned into an assembler, two disassemblers and an operand-semantics table (registers read/written, pipes, latencies) | decrypts `nvdisasm`'s own data (below) | partly — the *format* is public, the extraction needs the tool |
| **sass-isa-tables** (Aug 2026) | the same tables as plaintext, SM75–SM121, with sizes and cross-arch identity facts | starts `nvdisasm`, breaks inside the decipher, reads the plaintext out | yes as **published data** (we may cite the facts, not ship the tool) |
| **cubit** ISA discovery | per-bit field boundaries for one opcode class | **flip each of the 128 bits** and diff the disassembler's text output | yes, with our own encoder as the "disassembler" |
| **redplait**, Mar 2025 | the *ENCODING* grammar of the machine descriptions, and the Kepler control-qword layout (one control qword per 3 instructions on Maxwell+) | reading the extracted tables, debugger | **yes** — it is the key to our own control-word work |
| **cicuvc/nvidia-sass-document** incl. `launchprobe/` | the **kernel-launch protocol**: driver↔GPU command traffic, hand-built QMD/command segments launching a cubin from userspace | tracing + hand-building command segments | **yes** — this is the missing piece for `backend 2` |

**The cipher, as published by two independent projects** (they agree byte for byte): the tables are a stream cipher
over a linear congruential keystream with a 256-byte S-box —

```
state = key                       # 32-bit
al    = (~key) & 0xFF             # chain register
for each cipher byte c:
    if the keystream word is empty:
        state = (state * 0x41C64E6D + 0x3039) & 0xFFFFFFFF
    plain = SBOX[(al ^ c) & 0xFF] ^ (keystream & 0xFF)
    al    = c                     # the chain takes the CIPHER byte
```

and the plaintext is a chunked LZ4 container, `[u32 raw_len][u32 comp_len][data]`, with blocks **linked** so each
block needs the previous 64 KB as dictionary. NVIDIA moves the table offset, the compressed size and the key between
releases, so a static decoder is not durable — which is why both projects run the tool instead.

**Two cross-architecture facts worth having, because they cost nothing to check against our own census:**
`SM101` and `SM110` tables are **byte-identical**, and `ptxas` gives both the profile code `0x9001`; `SM107` is new in
CUDA 13.4 and carries the 5th-generation tensor path (`UTCCP`, `UTCHMMA`, `LDTM`, `STTM`).

**What we adopt.**

1. **Opcode probing by execution, on a cubin we assemble** (SASSquatch Phase 3 / EoSS, without their tooling):
   patch the opcode field of *our own* module and let the GPU classify it. This is A1's method and it needs nothing
   from NVIDIA. `tests/sass80_opcode_probe.py` does this.
2. **Bit-flip field discovery against our own encoder** (cubit's method inverted): we already have an encoder, so a
   field boundary is a bit whose flip changes what we *decode*, not what someone else's disassembler prints.
3. **The launch-protocol work (`launchprobe`)** is the missing piece for `backend 2`: a hand-built command segment
   is what a real `MemWrite` over the channel's USERD page would replace. Recorded as the next step there.
4. **The cipher** is recorded for completeness only. Using it needs the tool, so it stays a citation, not a plan.

## Not claimed

None of the published numbers above were reproduced here. They are other people's populations, on other chips
(DGX Spark GB10, sm_121 among them), and this document does not turn them into our measurements.
