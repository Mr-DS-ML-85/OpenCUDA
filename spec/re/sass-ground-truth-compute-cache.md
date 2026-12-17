# Ground-truth SASS for our own kernels: the driver's compute cache

## Method

The driver JIT-compiles the PTX we emit and keeps the result in `~/.nv/ComputeCache/<xx>/<sha>.bin`. Those files are
**ELF cubins** containing real SASS. That is the first labelled corpus this project has had: the kernel whose PTX we
wrote has a known meaning, so every word in its `.text` is tied to a construct we chose. No NVIDIA tool runs at any
point — the driver produced the image in the ordinary course of launching our kernel — so this does not touch R1.

`tests/sass_from_compute_cache.py <file.cu> <kernel>` records the cache, compiles and runs one kernel through our own
runtime, diffs the cache, and prints the words of the new entry. `--diff` compares two kernels.

## Evidence

`ks2`: `__global__ void ks2(float * o) { o[0] = 1.0f; o[1] = 2.0f; }` — the driver's image for it:

| # | word 0 | word 1 | word 2 | control | opcode hi8/lo8 | what it does (known by construction) |
|---|---|---|---|---|---|---|
| 0 | `00017a02` | `00000a00` | `00000f00` | `000fe400` | `7a`/`02` | address arithmetic, first half |
| 1 | `00057802` | `3f800000` | `00000f00` | `000fe200` | `78`/`02` | materialises **1.0f** (`0x3f800000`) |
| 2 | `ff027624` | `00005800` | `078e00ff` | `000fe200` | `76`/`24` | loads the kernel **parameter** (bank offset `0x58`) |
| 3 | `00037a02` | `00005900` | `00000f00` | `000fe200` | `7a`/`02` | address arithmetic, second half |
| 4 | `ff077424` | `40000000` | `078e00ff` | `000fe200` | `74`/`24` | materialises **2.0f** (`0x40000000`) |
| 5 | `00047ab9` | `00004600` | `00000a00` | `000fc600` | `7a`/`b9` | address arithmetic for the second element |
| **6** | `02007986` | `00000005` | `0c101904` | `000fe800` | `79`/`86` | **store of 1.0f** (the `o[0] = 1.0f;`) |
| **7** | `02007986` | `00000407` | `0c101904` | `000fe200` | `79`/`86` | **store of 2.0f** (the `o[1] = 2.0f;`) |
| 8 | `0000794d` | `00000000` | `03800000` | `000fea00` | `79`/`4d` | **EXIT** (already pinned by our own module) |
| 9 | `00007947` | `fffffff0` | `0383ffff` | `000fc000` | `79`/`47` | **BRA**, relative **-16** |
| 10+ | `00007918` | `00000000` | `00000000` | `000fc000` | `79`/`18` | **NOP / padding** |

Two stores in the source, **two** `0x7986` words in the image, and a one-store kernel has exactly one. That is a
population statement, not a coincidence.

**Naming it by effect.** Take the driver's own cubin for `ks2` and patch it (`build/launch_params … --buf 4096`
reports the buffer state after `cuCtxSynchronize`):

| patch | buffer | verdict |
|---|---|---|
| none (baseline) | **CHANGED** | the kernel writes |
| both `0x7986` words → the `0x7918` padding word | **unchanged** | the writes are **gone** — these two words are the stores |
| only the first `0x7986` word → padding | **CHANGED** | the second store still writes |
| keep the words, change **only** the opcode byte `0x79` → `0x78` | **715 (illegal instruction)** | the opcode field really is the instruction selector, and `0x78` is not that instruction |

**A correction to an earlier claim (kept, not deleted).** `spec/re/sm80-sass-encoding.md` said "opcode bits 8–15,
dest bits 0–7". The low byte is **not** a destination register: `0x86` is not a register number, and `0xb9` in word 5
cannot be one either. The low 8 bits belong to the **instruction encoding**: `79 4d` = EXIT, `79 18` = NOP, `79 47` =
BRA, `79 86` = STG all share hi8 `0x79` and differ in lo8. So the discriminator is 16 bits wide (`w0 & 0xffff`), and
the destination register lives elsewhere in the word. The earlier statement was a hypothesis drawn from a census;
this is a check against a kernel whose source we wrote, which is why it wins.

## Not claimed

The operand fields are **not** decoded: we know these two words store 1.0f and 2.0f at `o[0]` and `o[1]`, not which
bits carry the address register. Encoding a store from our own assembler needs that, and it is the next step (A2).
Nothing here says anything about any architecture other than the ones we ran (sm_89 JIT of sm_80-targeted PTX).
