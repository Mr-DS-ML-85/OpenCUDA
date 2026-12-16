# Is the memory bandwidth locked? No — and the measurement that looked like it was L2

Raised as a question: our dp4a Q4_K kernel measured **414 GB/s** on a card whose HBM peak is **272-273 GB/s**,
which is impossible for a stream from memory. Two candidate explanations: an L2 artefact, or a platform lock
being bypassed. Measured, it is the first, and the second is documented elsewhere and does not apply here.

## 1. The measurement is size-dependent, and that settles it

`tests/q4k_dp4a_bench.c` now takes the matrix size, so the same kernel can be run inside and outside L2
(RTX 4060: 24 MB L2, 272 GB/s HBM).

| weights | fits in 24 MB L2? | exact float `q4_k` | **q8_1 + dp4a** |
|---|---|---|---|
| 9.4 MB | yes | 61.0 GB/s | **413.3 GB/s** |
| 37.7 MB | no | 61.1 GB/s | **221.6 GB/s** |
| 75.5 MB | no | 63.6 GB/s | **244.8 GB/s** |

**245 GB/s = 90 % of the 273 GB/s spec** once the working set leaves L2. There is no cap to lift: the
apparent 414 GB/s was the matrix sitting in cache, which is a real effect and worth having, but it is not
bandwidth.

Cross-check from our own tree: `libocuda`'s device-to-device copy measures **124.84 GB/s per direction**, and
a copy reads *and* writes, so its total traffic is ~249.7 GB/s — the same number, from a completely different
kernel.

## 2. What the `nvdriver/nvdriver` project documents as locked (and what it does not)

The repository is a clean-room `#![no_std]` Rust replacement for NVIDIA's closed kernel driver, built by
reverse-engineering `nv-kernel.o_binary` (580.178.04). Its
[`docs/blog-nvidia-artificial-restrictions.md`](https://github.com/nvdriver/nvdriver/blob/master/docs/blog-nvidia-artificial-restrictions.md)
enumerates the artificial restrictions it found:

| restriction | detail |
|---|---|
| GPU-to-GPU P2P | hardcoded lookup-table rule blocks direct P2P on RTX 3090 / 4090 / 5090, forcing traffic through CPU RAM |
| **BAR1 window** | consumer cards left at a **256 MiB** window even when the board supports full-VRAM Resizable BAR |
| architecture gate | `arch <= 0x15` excludes Maxwell/Pascal/Volta from the open driver |
| VM / cloud detection | CPUID hypervisor checks, per-provider PCI ID allowlist, hardcoded 20-minute and 24-hour throttle timers for unlicensed virtual GPUs |
| NVENC / brand caps | session caps, hidden encoder telemetry, workstation capability masking, frame-sync stripped on GeForce |

**Memory bandwidth is not on that list**, and the same project's
[`docs/40-series-notes.md`](https://github.com/nvdriver/nvdriver/blob/master/docs/40-series-notes.md) reports
for the *exact same card we are using* (RTX 4060, `AD107`, 8 GiB):

```
STREAM Triad     nvidia_rs.ko 253.61 GB/s   vs   stock 580.196.07 253.76 GB/s   (99.9 %)
D2D copy         nvidia_rs.ko 251.25 GB/s   vs   stock            251.20 GB/s   (100 %)
PCIe H2D / D2H   13.15 / 13.20 GB/s         vs   13.17 / 13.21 GB/s  (100 %)
```

So on this card the vendor driver and a clean-room replacement deliver **the same bandwidth**, both ~253 GB/s,
both ~93 % of the 273 GB/s spec. There is nothing being held back, and nothing for us to unlock: our 245 GB/s
sits exactly where the hardware and both drivers sit.

## 3. The locks that *do* matter for this project

Not bandwidth, but two of the documented items are relevant later:

1. **BAR1 at 256 MiB.** Any plan that maps weights into host-visible apertures or does zero-copy reads is
   capped at 256 MiB until Resizable BAR is enabled. Our kernels stream from device memory, so this is
   currently irrelevant — but it would bite a mapped-ring or host-pinned design.
2. **The V100 HBM2 unlock** (`v100_hbm_ndiv=82`, 1107 MHz, +26 % bandwidth) shows the one case where memory
   bandwidth genuinely *is* restricted by firmware: datacenter HBM running below a factory-supported speed.
   That is a clock/VBIOS matter on GV100, not a consumer-card bandwidth cap, and it does not apply here.

## 4. The rule this leaves behind

A GB/s figure above the datasheet peak is not a discovery, it is a working set that fits in cache. Every
performance claim in this tree now states its size, because the same kernel legitimately reports 413 GB/s
(L2-resident, 9.4 MB) and 245 GB/s (HBM, 75 MB) and only the second one is bandwidth.
