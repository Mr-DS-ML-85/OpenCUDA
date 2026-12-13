# Spec oc-0019 — the sm_35 SGEMM kernel catalogue (measured)

Produced by step 4 of `oc-0018`: `cuobjdump --dump-resource-usage -arch sm_35` against
`libcublas.so.11.5.2.43`. This is the complete fp32 GEMM kernel set the vendor ships for
Kepler, with register and shared-memory footprints. Not sampled, not inferred — every row
is a `--dump-resource-usage` line.

## 1. The catalogue

| kernel | REG | SHARED | LOCAL |
|---|---:|---:|---:|
| `sgemm_sm35_ldg_nn_128x16x64x16x16` | 114 | 12 564 | 0 |
| `sgemm_sm35_ldg_nn_128x8x128x16x16` | 127 | 8 340 | 0 |
| `sgemm_sm35_ldg_nn_64x16x128x8x32` | 115 | 12 564 | 0 |
| `sgemm_sm35_ldg_nn_64x16x64x16x16` | 71 | 8 468 | 0 |
| `sgemm_sm35_ldg_nt_128x16x64x16x16` | 114 | 12 308 | 0 |
| `sgemm_sm35_ldg_nt_128x8x128x16x16` | 127 | 8 212 | 0 |
| `sgemm_sm35_ldg_nt_64x16x128x8x32` | 115 | 12 308 | 0 |
| `sgemm_sm35_ldg_nt_64x16x64x16x16` | 71 | 8 212 | 0 |
| `sgemm_sm35_ldg_tn_128x8x256x16x32` | 127 | 12 436 | 0 |
| `sgemm_sm35_ldg_tn_32x16x64x8x16` | 77 | 6 676 | 0 |
| `sgemm_sm35_ldg_tn_64x16x128x8x32` | 115 | 12 820 | 0 |
| `sgemm_sm35_ldg_tt_128x8x256x16x32` | 127 | 12 308 | 0 |
| `sgemm_sm35_ldg_tt_32x16x64x8x16` | 75 | 6 420 | 0 |
| `sgemm_sm35_ldg_tt_64x16x128x8x32` | 115 | 12 564 | 0 |
| `sgemm_sm_heavy_nn_ldg` | 255 | 32 768 | 0 |
| `sgemm_sm_heavy_nt_gld` | 255 | 32 768 | 0 |
| `sgemm_sm_heavy_nt_ldg` | 255 | 32 768 | 0 |
| `sgemm_strided_batched_sm35_ldg_nn_128x16x64x16x16` | 114 | 12 564 | 0 |

## 2. What the names encode (hypothesis, stated as such)

`sgemm_sm35_ldg_<AB layout>_<a>x<b>x<c>x<d>x<e>` appears to be
`M_tile x N_tile x K_tile x blockDim.x x blockDim.y`.

Supporting: `nc`/`tn`/`tt`/`nn` match the transpose combinations; `ldg` = load-global path;
`64x16x64x16x16` would be 16x16 = 256 threads, consistent with 16 KB shared and 71
registers. **Not confirmed** — verifying it needs `cuobjdump --dump-elf` block sizes for a
specific kernel, which has not been done.

## 3. A number that does not match the naive model

For `128x16x64`: a naive single-buffered tile needs `(128*64 + 64*16) * 4 = 36 864` bytes.
Measured shared is **12 564**. For `128x8x128`: naive is `(128*128 + 128*8) * 4 = 69 632`,
measured **8 340**.

So the shared allocation is far smaller than the tile implies. Two candidates, neither
verified:

1. the digits are not (M_tile, N_tile, K_tile) in that order, or
2. the kernel streams k in sub-blocks and never holds a full k-tile in shared.

`oc-0007` measured `sgemm_32x32x32_TT_vec` at 16 912 bytes = exactly `2 * (2 * 32 * 33 *
4)`, a clean double-buffered 32x32 tile. That one matched perfectly. These do not, which
means either the naming or the tiling differs between families. **Recording the
discrepancy rather than picking the explanation I prefer.**

## 4. What this gives the GEMM work directly

- 14 tile configurations for fp32, from 32x16x64 up to 128x8x256, plus three
  `sm_heavy` variants at the register ceiling (255 regs, 32 KB shared — the maximum the
  SM allows).
- Every one is `LOCAL:0`, so the vendor keeps everything in registers and shared with no
  spilling even at 127 registers.
- The three `sm_heavy` kernels use **255 registers and 32 768 bytes of shared** — the hard
  ceiling of the architecture. That is the shape of a kernel written to leave nothing on
  the table, and it is the shape ours has to reach to close a 46.6x gap.

## 5. Status

Catalogue complete for this library and arch. Tile-geometry decode is a hypothesis with a
recorded counter-example. Next per `oc-0018` step 4: the same extraction for
`libcublasLt` (which carries its own copies per `oc-0011` §3) and for `libcufft`.
