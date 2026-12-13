# Spec oc-0015 — where the "locked" capability actually lives

Searched after the observation that the missing piece might be hidden and locked like
the driver. Three findings, each with what it does and does not unblock for this
project. Nothing here is implemented yet.

## 1. The SASS encoding is publicly documented — this is the L13 unblock

**KeplerAs** (`xiuxiazhang/KeplerAs`, MIT, 2017): an open-source **sm_35 Kepler SASS
assembler**. `lib/KeplerAs/KeplerAsGrammar.pm` is a bit-level table of the Kepler
instruction encoding: a 64-bit base opcode per instruction in a `%grammar` hash, plus
`%operands` mapping register, predicate and immediate slots to bit positions.

Documented structure, from its own reference material:

| fact | value |
|---|---|
| instruction width | 64-bit words |
| control grouping | every 8th slot carries control info for the preceding 7 |
| register slots | `r0` bit 2, `r8` bit 10, `r20` bit 23, `r28` bit 28, `r39` bit 42 |
| `RZ` (zero register) | encoded `0xff` |
| predicates | `P0`-`P6` by index, `PT` encoded `7` |
| sibling projects | Maxas (Maxwell/Pascal), CuAssembler — same method, other ISAs |

**What this unblocks:** `spec/oc-0008` recorded the PTX->SASS compiler as locked behind
`libnvidia-gpucomp` (130 MB, 0 % RE). It is not locked; the encoding is documented by
public reverse-engineering research. L13 becomes an encoder we write from a published
table, not a blob we disassemble.

**What is still ours to do:** the table is Perl and we are writing Rust; the encoding
is documentation, not our measurement. Round-trip validation is mandatory: take a
cubin we already have, disassemble it, re-encode it, and require byte-identical
`.text`. Until that passes on our own hardware this stays a plan, not a result. A first
attempt at that check on the GT 710 aborted before producing a number.

## 2. nvdriver is the clean-room kernel driver — but not for Kepler

**nvdriver** (`nvdriver/nvdriver`, MIT): a `#![no_std]` **Rust** NVIDIA kernel driver,
`nvidia_rs.ko`, explicitly built to work with **unmodified NVIDIA userspace**
(`libcuda.so`, PyTorch, `llama.cpp`) while removing what it calls the artificial
software locks of the closed driver. Live-verified on 8x V100 only; its supported range
starts at **Maxwell** and runs to Rubin.

**Why it does not solve our blocker:** our open-driver work (`spec/l10-open-driver-findings.md`)
is blocked on the **GT 710 — GK208, Kepler, sm_35**. nvdriver's oldest tier is Maxwell;
Kepler is not in its support table. So for the machine that matters here it is not a
route, and adopting it would also violate the zero-third-party-dependency rule for a
project that ships its own driver.

**What it does establish:** the premise of L10 is sound. A clean-room kernel driver
that keeps vendor userspace working is a shipped, MIT-licensed reality, not a
speculation. If the Kepler box is ever replaced by a Maxwell-or-newer card, that is the
proven path, and the honest ordering is: change the hardware, then reuse the research.

## 3. CMP 170HX unlock: real, and out of scope by our own rules

The 170HX unlock is genuine and well documented (cmp.wiki; Kate Land's GA100 voltage
fault injection; permanent RIR/FF fuse burns; 70 -> ~120 SMs, 8 GB -> 80 GB layout).
Two reasons it is not applicable here:

1. It is **permanent fuse burning and physical modification** — the "no physical
   flashing/soldering" rule this project set. The 80 GB result required a glitch rig on
   the board.
2. It targets **GA100 silicon**. A GK208 has a different fuse map, and no equivalent
   research exists for it.

One transferable insight, worth keeping because it explains a whole class of vendor
locking: on these parts the driver loads firmware into the Falcon cores, and the DMEM
payloads (power tables, fan curves) are cleartext with only a whole-image signature
over them — which is why a *driver-side* override reaches further than any VBIOS edit.
Locked does not mean unchangeable; it means changeable only from the layer that hands
the firmware over.

## 4. Revised answer to "is it hidden and locked?"

| capability we wanted | where it actually is | status |
|---|---|---|
| PTX -> SASS encoding | **public research** (KeplerAs/Maxas/CuAssembler), MIT | **unblocked as a plan**; needs round-trip proof |
| own kernel driver (L10) | nvdriver, MIT, Maxwell+ | blocked for Kepler by its support floor |
| locked GPU features (SMs, memory) | fuse burn + glitch, GA100 only | out of scope by our own rules |

The pattern: what looked locked was mostly **undocumented**, and documentation exists
for the part we need; what is genuinely fuse-locked is on hardware we do not have and
would not modify.
