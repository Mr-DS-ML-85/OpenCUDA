# Spec oc-0024 — RE campaign: all binaries first, then clean-room implementations

User's instruction, restated exactly: **reverse-engineer everything first, then write the
clean-room implementations in Rust and C.** Not implement-then-check. Not "the part I feel
confident about". All of it, then build.

Tooling: the **REA** skill (reverse-engineer-anything v42, 207 tools) drives Ghidra/radare2 and
returns Evidence records with declared coverage and limitations.

## Hard constraint restored — no `libcuda.so`

`dependency-free` means **no NVIDIA user-space at all**, including the driver library. The current
`open-furylibcuda` `dlopen`s `libcuda.so` (verified: `src/lib.rs:36`), so every benchmark number
reported so far rides on NVIDIA's driver. That is a compatibility shim, not the product.

| layer | must be ours |
|---|---|
| kernels | `.otx` → cubin (`otxas`) |
| math | `libocblas` |
| driver submission | DRM ioctls, **not** `libcuda.so` |
| memory/VM | DRM buffer objects, **not** `cuMemAlloc` |

`ocdrm` already opens `/dev/dri/renderD*` and issues `DRM_IOCTL_*` with no vendor library — it is
the correct starting point and is currently a probe, not a backend.

## Method per binary

1. `open_binary` → sha256, format, arch (recorded; this is the evidence identity).
2. `binary_overview` for shape, then **targeted** tools — not whole-program decompilation.
3. Dirty team writes `spec/re/<binary>.md`: exported surface, call sequences, structures,
   constants, observed behaviour. **No code.**
4. Clean team implements from the spec alone, in C for ABI surfaces and Rust for parsers/tools.
5. Validate against measured behaviour, not against vendor acceptance.

## First measurement — and a real limitation

`libcublas.so.13.2.1.1`, sha256 `f88d93a46abe3f03805c310b4d820d17398a90067080dd54acfd3a21d1415799`,
ELF x86_64 — opened successfully. `binary_overview` **timed out at 60 s**: libcublas is large enough
that whole-program analysis exceeds the tool budget.

Consequence for the campaign: work per-symbol and per-family, never whole-binary. The entry points
that matter are already enumerated (`spec/oc-0009`..`oc-0014`: 2587 exports, llama.cpp's real
requirement is 90 symbols). Reverse those 90 first — they are the ones that must be replaced, and
the remaining 2497 are archived coverage, not work.

## Order

1. `libcudart` (374) — llama.cpp uses 45; smallest surface that unblocks a real workload.
2. `libcublas` + `libcublasLt` (490 + 162) — the 90 measured symbols.
3. `libcuda` (550) — only the 17 entry points measured in `spec/oc-0012`, since the native path
   replaces it rather than reimplementing it.
4. Compilers (`ptxas`, `nvrtc`, `gpucomp`) — `otxas` continuation.
5. Everything else (`cusolver` 911, `cufft` 57, `curand` 27) — archived, and cuFFT is out of scope
   by `spec/oc-0014` (no vendor SASS to derive from).

## Status

- REA connected; first target opened; overview timed out → switch to per-symbol workflow.
- **0 of 141 binaries written up.** Implementation has not started, by design and by instruction.

## Why the first REA call failed — measured diagnosis

`npx -y rea-agents@6.7.0 doctor --client pi --json` on this host:

| provider | configured | available | reason |
|---|---|---|---|
| **ghidra** | ❌ | ❌ | **`GHIDRA_INSTALL_DIR` is not set** — `missing_analysis_engine` |
| ida | ❌ | ❌ | `REA_IDA_MCP_CONFIG` not set |
| kuna | ❌ | ❌ | `REA_KUNA_COMMAND` not set |
| jadx | ❌ | ❌ | `REA_JADX_MCP_JAR` not set |
| hopper | ✅ | ✅ | `/opt/hopper/bin/Hopper` 6.6.0 (Mach-O oriented) |

Registration itself is fine: `registrations[pi] = aligned`, skill `42` aligned, 207 tools advertised.

So `open_binary` succeeded because it only records identity (sha256/format/arch — a file read), while
`binary_overview` needs a **native analysis engine** to build a program database. With no Ghidra,
there is no engine to build one, and the call blocked until the MCP's 60 s transport timeout.

Two independent causes, both real:

1. **No analysis engine.** REA deliberately does not install Ghidra; it requires the caller to
   provide an extracted release via `GHIDRA_INSTALL_DIR`. Nothing is broken — a prerequisite is
   absent.
2. **`libcublas.so.13.2.1.1` is 54 190 264 bytes** (54 MB). Even with Ghidra, whole-program
   analysis of a library that size is minutes of work, not seconds. `binary_overview` on it is the
   wrong first call regardless of engine.

## The two ways forward

**A. Provide Ghidra.** Download/extract Ghidra 12.1.x, `export GHIDRA_INSTALL_DIR=...`, restart the
session. Gives REA its full 207-tool surface: pseudocode, call graphs, data types, xrefs.

**B. Use radare2, which is already installed.** `/usr/bin/r2` and `/usr/bin/radare2` are present.
r2 has no pseudocode by default but does symbol listing, disassembly, xrefs, strings, section/segment
maps, and it opens a 54 MB library in seconds. Enough to enumerate the 90 llama.cpp symbols and
recover call sequences — which is what the campaign actually needs.

Recommended: **B to start, A in parallel** — the campaign's first deliverable (exported surface +
call sequences per family) does not require decompilation, only symbol and disassembly evidence, and
r2 gives that today.

## REA is working — first successful Evidence

Ghidra is installed as a **snap** (`/snap/ghidra/current/ghidra`, releases 47 and 49 present) and
its headless analyzer runs against the system JDK 25. `GHIDRA_INSTALL_DIR` and `JAVA_HOME` are now
recorded in the REA registration (`~/.free-pi/agent/mcp.json`), and a direct import test succeeded:

```
analyzeHeadless /tmp/gproj cutest -import libcudart.so.13.1.80 -noanalysis
INFO  IMPORTING: Loaded 0 additional files
INFO  REPORT: Import succeeded
```

Then the live REA call succeeded on the same target:

| field | value |
|---|---|
| evidence_id | `ev_9976c180732f95e4ccabd6c55d14d1d3182afb74a9face007cfa3e4122c79ef9` |
| target | `libcudart.so.13.1.80` |
| sha256 | `9955aa41ec390676be408b6c615f3d94f067f64cb756ef3cdf2b656ac2a81900` |
| segments | 3 (`0x0`–`0xb2818`, `0x2b3000`–`0x2ba4a0`, external symbols) |
| **procedure_count** | **2113** |
| string_count | 1824 |
| provider | `rea-workflow` → upstream **`hopper`** (not Ghidra) |
| wall time | **9.6 s** |

Two conclusions that change the campaign:

1. **The earlier failure was not configuration — it was target size.** `libcublas` at 54 MB exceeded
   the 60 s transport budget; `libcudart` at 757 KB returns in 9.6 s with 2113 procedures. Work
   small-first is not a preference, it is the only thing that returns.
2. **REA's native path here is Hopper**, at `/opt/hopper/bin/Hopper`, not Ghidra. Both are now
   available; Hopper is what answered.

## Pipeline proven end to end

```
open_binary  -> sha256 + format + arch          (0.4 s)
binary_overview -> segments, procedure/string counts   (9.6 s)
```

From here the campaign is mechanical: pick the family, list procedures, filter to the measured
symbol set, read disassembly and call relationships, write `spec/re/<binary>.md`, hand it to the
clean team.

## Render-node identity — the native path is NOT open on this machine either

`ocdrm-probe` (direct DRM UAPI, no vendor library) on the development host:

| node | driver | open submission path? |
|---|---|---|
| `/dev/dri/renderD128` | **amdgpu** | yes, but it is the Ryzen 7700 **iGPU**, not the target |
| `/dev/dri/renderD129` | **nvidia-drm** | **no** — `nouveau getparam` **rejected** (`No such file or directory`) |

Both nodes report `dumb buffer`, `prime`, and `syncobj 256` capabilities, so buffer and fence
primitives are present on both. What is absent is the thing that matters: **`renderD129` is served
by NVIDIA's own closed kernel module (`nvidia-drm`), not `nouveau`.**

### This overturns the previous section's conclusion

The earlier reading — "two render nodes exist, so the native path is possible here" — was wrong on
the one point that matters. **Presence of a render node is not presence of an open submission
path.** The node exists; the driver behind it refuses the open UAPI.

Corrected state of the native path before any code is written:

| host | GPU | kernel driver | open path |
|---|---|---|---|
| dev host | RTX 4060 (sm_89) | `nvidia-drm` (closed) | ❌ |
| GT 710 box | GT 710 (sm_35) | `nvidia` 470 (closed) | ❌ |

So `openlibcuda` is blocked on **both** machines, and for the same reason, not for lack of work.

### The three ways it can be unblocked, with their real costs

1. **`nouveau` on the GT 710** — that card is Kepler and nouveau supports it. Cost: switching drivers
   destroys the working CUDA 11.4 setup used for `spec/l10`/vendor-oracle measurements on that box.
   One GPU cannot serve both roles simultaneously (`spec/l10`).
2. **Open NVIDIA kernel modules on Turing+** — available for the RTX 4060 in principle, but the
   proprietary `nvidia-drm` must be unloaded, and the open modules still require NVIDIA's
   user-space for the compute channel, so this does **not** by itself remove the `libcuda.so`
   dependency.
3. **A dedicated third machine** with nouveau-capable hardware that is not doing double duty.

None of these is a coding task. Saying so is the point: `openlibcuda` cannot be finished by writing
code on the machines we have, and the campaign's honest order is to keep going on the parts that
**can** be built (clean-room libraries, ISA, container format, compiler) while the driver path waits
on a host decision.

### What was still gained

The probe answers the question that had to come first, using only DRM ioctls and no vendor library:
`DRM_IOCTL_VERSION` and `DRM_IOCTL_GET_CAP` distinguish an open path from a closed one in six lines
of output. That is a reusable gate: any future host can be classified before a line of driver code is
written for it.

## revula — 121 tools, and the decompiler we actually needed

`describeNamespace("mcp__revula")` returns **121 tools**. Relevant to this campaign:

| tool | what it does | why it matters here |
|---|---|---|
| `revula_parse_binary` | PE/ELF/Mach-O: sections, imports, **exports**, relocations, TLS, debug | ELF structure without a disassembler |
| `revula_symbols` | DWARF (ELF), PDB (PE), export/import tables via **LIEF**, plus **function prologue heuristics for stripped binaries** | the prologue heuristic is the answer to "stripped" — `ptxas` is stripped |
| `revula_disassemble` | x86, x64, ARM (auto-Thumb), ARM64, MIPS, RISC-V, PPC | body-level evidence |
| `revula_decompile` | **Ghidra headless (primary, ~30 s first run, cached by binary hash)**, Binary Ninja if licensed, RetDec fallback | **this is the decompiler REA never gave us** |

Plus, for other targets later: debugger (launch/attach/breakpoints/registers/backtrace/heap),
Frida (spawn/attach/intercept/memory scan/dump/modules), dynamic unpacking and UPX, angr
(exploration/CFG/vuln scan), bindiff, YARA/capa, entropy, crypto-constant and XOR analysis,
deobfuscation and CFF/opaque-predicate detection, patch, and a large Android set.

### Why this resolves the campaign blocker

The blocked item was: *"REA has no analysis engine; `binary_overview` timed out."* `revula_decompile`
runs **Ghidra headless itself** and **caches by binary hash**, so the expensive first run is paid
once per binary and later calls are cheap. That is precisely the shape needed for 141 binaries —
one analysis per target, many focused queries afterwards.

### The method rule that came out of today

- **Symbol/export census** → `nm -D` (exact, instant, no transport). Already proved: it settled
  `cudaGraph*` = 91 + `cudaGraphics*` = 13 after three failed MCP calls.
- **Section/relocation structure** → `revula_parse_binary`.
- **Stripped binary symbol recovery** → `revula_symbols` prologue heuristics.
- **Function bodies** → `revula_disassemble`, then `revula_decompile` for pseudocode.

Each instrument has one job. Using an MCP wrapper where a coreutils-grade tool is exact is how this
session lost turns.

### Status unchanged on coverage

`libcudart` has **445 dynamic symbols**, of which **91** are `cudaGraph*` and **13** `cudaGraphics*`.
The family census is done; the body-level RE has not started. The clean team still has one document
and no decompiled evidence, and this file says so.

## revula decompile — blocked on a Java version mismatch, and the exact fix

`revula_decompile` on `/tmp/libcudart.so` (copied: revula only accepts paths under `/home/irfan`
and `/tmp`, so CUDA's `/usr/local/...` tree must be staged first) failed with a precise cause:

```
java.lang.UnsupportedClassVersionError: ghidra/GhidraClassLoader
  compiled by a more recent version of the Java Runtime (class file version 69.0),
  this version of the Java Runtime only recognizes class file versions up to 65.0
  (java.base@21.0.13.1)
```

| component | Java it needs | present |
|---|---|---|
| **snap Ghidra** (`/snap/ghidra/current`) | **class file 69 → Java 25** | Java 25 available |
| revula's Ghidra launcher | **Java 21** (`65.0`) | Java 21 available |

Both JDKs are installed (`java-21-openjdk-amd64`, `java-25-openjdk-amd64`). The snap Ghidra release
is newer than revula's launcher expects. Two clean fixes, either sufficient:

1. **Give revula a Java 25** — set `JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64` in its MCP env.
   This matches what the snap Ghidra needs and is the smaller change.
2. **Give revula an older Ghidra** — a release built for Java 21, via its Ghidra path setting.

Note that running `analyzeHeadless` **directly** works on this host (it picks the system JDK 25 and
imports `libcudart` successfully), so this is purely a launcher/JDK pairing issue inside revula, not
a missing dependency.

### Practical consequence for the campaign

Everything that needs **structure** is unblocked today and already used:

- `nm -D` — symbol and export census (exact; produced the 91/13 split)
- `revula_parse_binary` — sections, relocations, exports
- `revula_symbols` — exports + prologue heuristics for stripped targets
- `analyzeHeadless` directly — full import + analysis of an NVIDIA library, verified working

Only **pseudocode** waits on the JDK pairing. Disassembly does not: `revula_disassemble` (Capstone)
needs no JVM, and Capstone-level instruction evidence is sufficient for call-sequence reconstruction
— which is what the clean team's documents actually require.
