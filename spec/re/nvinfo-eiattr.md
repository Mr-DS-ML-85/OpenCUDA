# `spec/re/nvinfo-eiattr.md` — the `.nv.info` attribute records, measured

**Artifact:** `.nv.info` and `.nv.info.<kernel>` sections of any cubin. Pinned examples: sm_80
`0x500550` from `libcublasLt.so.11.5.2.43` — module section 1 404 bytes, kernel sections 80–156 bytes;
sm_35 `0x230523` 952-byte image (no `.nv.info`, which is itself a datum: a relocation-only module has none).

**Why:** kernel metadata is what the driver needs in order to launch a kernel — block limits, register count,
parameter layout. `otxas` writes it for sm_35; a harness for sm_80 needs to write it too.

## Method

`tests/nvinfo_decode.py` walks the records. The grammar was determined empirically: the reading below is the
only one that walks a real section **exactly to its end**.

```
header:  [0] fmt   [1] attr   [2..3] word

fmt 0x01  -> no payload at all                      (record is 4 bytes)
fmt 0x03  -> `word` IS the value                    (record is 4 bytes)   <-- not a length
fmt 0x04  -> `word` is a size, payload follows       (record is 4 + size bytes)
```

**The obvious reading is wrong.** Treating `word` as a size always dies four records into an 80-byte section,
because `fmt 0x03` puts a *value* where a length would be: `EIATTR_REGCOUNT = 0x01f8` read as a 504-byte
payload runs past the end of the section.

## Decoded attributes (a warp-specialised xmma kernel)

| attr | fmt | payload | reading | confidence |
|---|---|---|---|---|
| `0x37` | 04 | `0x00000071` | API/toolkit version | high — 0x71 = 11.3, matches the library |
| `0x04` MAX_THREADS | 04 | `{128, 0, 0}` | max block **128** threads | **confirmed on hardware** |
| `0x0a` | 04 | `{5, 0x01f80160}` | parameter / constant-bank layout | medium |
| `0x17` | 04 | 12 bytes | stack/frame related | low |
| `0x19` | 03 | `0x01f8` (504) | constant-bank offset | medium |
| `0x1b` REGCOUNT | 03 | `255` | registers allocated | high |
| `0x1c` | 04 | `{0xe50, 0xe70}` = {3664, 3696} | stack sizes | low |
| `0x05` MAXREG_COUNT | 04 | 12 bytes | `{128, 1, 1}` | medium |

Confidence is stated per row on purpose: an attribute whose *value* is corroborated by an independent
observation is not in the same class as one whose id was matched from memory.

**Correction.** An earlier revision of this table listed MAX_THREADS as attr `0x04`. It is `0x05`, and `0x04` is
an empty flag: the vendor emits `01 04 00 00` (no payload) immediately before `04 05 0c 00 80 00 00 00 …`. Reading
`0x04` as MAX_THREADS is what produced the first version of our own metadata, and it is one of the reasons the
module was refused with `INVALID_IMAGE`. The correction is here rather than deleted.

### The corroboration that matters

`MAX_THREADS = 128` was read out of the metadata **after** the hardware had already refused 256- and 512-thread
launches with `CUDA_ERROR_INVALID_VALUE` while accepting 128. Two independent measurements agreeing is worth
more than either alone, and it retired a wrong hypothesis (that the failure was about shared memory).

## Population check

**27 of 27** kernel `.nv.info` sections in the sm_80 image parse exactly to their end. A wrong grammar
essentially never lands byte-exactly on the end of every section, so this is the strongest single check
available without a vendor tool.

```
python3 tests/nvinfo_decode.py <cubin> --all      # prints "27 of 27 ... parse exactly to their end"
```

## Open, not guessed

Why an `EXIT`-only `.text` in a patched vendor kernel answers `715 LAUNCH_OUT_OF_RESOURCES` is **not**
explained. The metadata above tells us that kernel is warp-specialised and asks for 128 threads; it does not
explain the code. Recorded as open.
