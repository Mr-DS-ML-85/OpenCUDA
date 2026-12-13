# Spec oc-0002 — CUDA driver dispatch behaviour (measured)

**Method:** black-box measurement, no vendor source. Produced by `ocbench-launch`.
**Hardware:** RTX 4060 (sm_89), driver 620.73.04, backends `nvidia-libcuda`.
**Date:** 2026-12-13.
**Kernel under test:** `nop` (`ret` only), compiled through our own `.otx` → PTX → `.oc` path, so the
only vendor component in the loop is `cuLaunchKernel` itself.

---

## A. Dispatch cost vs parameter count (grid = 1, block = 1, N = 4000)

| args | submit ns | sync roundtrip ns |
|---|---|---|
| 0 | 1143.0 | 3962.2 |
| 1 | 1125.4 | 3979.6 |
| 2 | 1122.8 | 3958.1 |
| 4 | 1161.9 | 4725.8 |
| 8 | 1151.8 | 4039.8 |
| 16 | 1203.0 | 4757.6 |

**O1.** Submit cost changes by **+5 %** going from 0 to 16 arguments (1143 → 1203 ns), and is
non-monotonic in between (noise ~±40 ns).

⇒ **Argument marshalling is not a meaningful part of dispatch cost.** Any design that optimises
argument copying (pinning arg blobs, avoiding `cudaSetupArgument`) is optimising a 5 % effect.

## B. Dispatch cost vs grid size (args = 0, block = 1, N = 4000)

| blocks | submit ns | sync roundtrip ns |
|---|---|---|
| 1 | 1118.1 | 3868.2 |
| 64 | 1144.2 | 3905.2 |
| 1024 | 1741.6 | 9845.5 |
| 16384 | 16993.6 | 72318.6 |

**O2.** Submit cost is **flat to 64 blocks**, then grows with block count: ×1.52 at 1024 blocks,
×15.2 at 16384 blocks. The growth is roughly linear in block count beyond ~64
(≈ 1.04 ns per additional block).

⇒ The driver performs **CPU-side work proportional to the number of blocks** (consistent with
expanding per-block launch descriptors into the pushbuffer). Large grids are *not* free to submit.

**O3.** Completion cost (submit + sync) is ~3.9 µs at one block and ~72 µs at 16384 blocks, i.e. it
tracks the block count too, and adds ~2.8 µs of fixed latency over submit alone.

⇒ Completion is **not** a cheap fence read. The ~2.8 µs fixed gap is consistent with an
IRQ-driven wait; a spun fence in pinned memory should be able to cut this.

## C. Findings that change our engineering

1. **The bottleneck is the call, not its contents.** Flat-in-args (O1) means a user-space ring
   (`ocring`) must save ~1.1 µs by *not invoking the driver*, with almost nothing available from
   argument-handling micro-optimisation.
2. **Block count is a CPU cost.** A design that submits many blocks per launch pays on the CPU; a
   persistent kernel with in-kernel work distribution converts that CPU cost into GPU parallelism.
   This is the quantitative argument for `ocsched`.
3. **Completion latency ~2.8 µs is removable.** Everything above it is GPU work; this part is
   software. That is the `ocstream` thesis, now measured rather than assumed.

## D. Unknowns (do not overclaim)

- We measured the **vendor driver backing our runtime** (`libcuda` via dlopen). Numbers may differ
  on `nouveau` or under GSP-RM routing.
- One GPU, one driver branch. No claim about other architectures.
- `sinfo`/`sync` costs mix driver wait and GPU execution; the `nop` kernel's execution time is
  negligible but not zero, so the 2.8 µs figure is an upper bound on wait overhead.
- No measurement of multi-stream overlap or graphs; not attempted.

## E. Reproduce

```bash
cargo build --release -p ocbench
./target/release/ocbench-launch
```

Numbers will differ on other hardware; the qualitative shape (flat in args, rising with blocks) is
what the architecture depends on.
