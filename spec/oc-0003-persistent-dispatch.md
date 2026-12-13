# Spec oc-0003 — persistent kernel dispatch, measured

**Produced by:** `ocsched-demo`
**Hardware:** RTX 4060 (sm_89), driver 620.73.04
**Date:** 2026-12-13
**Kernel:** `pring` — written in our own `.otx`, lowered by our own backend, shipped in `.oc`

## What was built

A persistent kernel is launched **once** and then services work by polling a flag in host-mapped
memory. No kernel launch occurs per work item. In our ISA:

```otx
.param flag u64          ; host-mapped u32
.param ack  u64          ; host-mapped u32
.param max_it u32        ; hard safety cap
label loop
add.u32 k, one     -> k
cmp.ge k, max_it   -> pge
branch.if pge, end       ; cannot spin forever, even if the host dies
ld.volatile flag   -> cur
cmp.ne cur, last   -> pne
branch.unless pne, loop  ; nothing new -> keep polling
mov.u32 cur        -> last
st.u32 ack, cur          ; acknowledge this work item
cmp.eq cur, sent   -> peq
branch.if peq, end       ; graceful shutdown
branch loop
label end
ret
```

The `.otx` v2 control flow needed for this was added for the purpose: `set.imm`, `mov.u32`,
`add.u32`, `cmp.ne`, `cmp.eq`, `ld.volatile`, `st.u32`, `branch`, `branch.unless`.

## Result

| metric | value |
|---|---|
| work items dispatched | **200 / 200** (0 timeouts) |
| latency min | **810 ns** |
| latency p50 | **1110 ns** |
| latency p95 | **1380 ns** |
| latency mean | **1179 ns** |
| vendor `cuLaunchKernel` for comparison | **1174 ns** |
| kernel launches used | **1** for all 200 items |

**So: persistent dispatch ≈ the launch path (1.00×) on this hardware.** The mechanism is proven —
one resident kernel served 200 work items with no launches — but it is **not faster**.

## Why it is not faster (the real finding)

The flag and ack live in **host memory reached over PCIe**, because that is the only memory the host
can write and the GPU can read without an open driver. Every dispatch therefore costs:

```
host write flag  ──PCIe──▶  GPU polls it (volatile load)
GPU writes ack   ──PCIe──▶  host polls it
```

That is two PCIe round trips, which costs about the same as one driver-mediated launch. We removed
the driver call and **replaced it with a worse round trip**.

The architecture's premise holds only if the doorbell is **device-resident** (a BAR1-mapped page),
where a host store lands in GPU-visible memory without a PCIe read-modify-write pattern:

| doorbell location | expected latency | available today? |
|---|---|---|
| host memory over PCIe (this test) | ~1200 ns | ✅ measured |
| device BAR1 page (mapped via open driver) | target < 300 ns | 🔒 needs L10a/L10b |

## Batched signalling: where it *does* win

A second kernel (`pringb`) takes a `batch` parameter: one host write triggers `batch` items of
device-side work before a **single** ack. The work is register-only, so it adds no PCIe traffic —
this isolates the signalling cost.

| batch | per-generation | per item | vs 1174 ns launch |
|---:|---:|---:|---:|
| 1 | 1090 ns | 1090.0 ns | 1.1x |
| 8 | 1090 ns | 136.2 ns | **8.6x** |
| 64 | 1080 ns | 16.9 ns | **69.6x** |
| 256 | 1090 ns | 4.3 ns | **275.7x** |
| 1024 | 1080 ns | 1.1 ns | **1113.1x** |

**Per-generation cost is flat at ~1080–1090 ns regardless of batch size.** That flat line is the
result: it is the PCIe round trip, and it does not move. Everything beyond it is free.

So the corrected statement of the architecture's value is:

> Persistent dispatch does not reduce the cost of *one* signal — it makes the number of signals
> irrelevant. Cost per work item = `round_trip / batch`, and `round_trip` is a hardware floor.

This is why the regime matters more than the mechanism. A launch-per-item design pays 1174 ns
*every* item, forever. A persistent design with batching pays ~1090 ns per *generation* of items.

**Caveat, stated plainly:** the batch work in this test is register arithmetic. It measures
signalling amortisation, not throughput on real kernels — a real GEMM batch would be dominated by
its own arithmetic time, and the signalling win would shrink to insignificance. The finding is about
*dispatch overhead specifically*, and it should not be quoted as a kernel-speed claim.

## Correction to the roadmap

`spec/architecture-zero-overhead.md` §6 claimed `ocsched` was the biggest available win. **Measured,
that is wrong** on hardware where we cannot map a device doorbell: it is a tie. The honest ordering
is now:

1. **device-resident doorbell** (L10a/L10b) — the prerequisite for *any* dispatch win
2. `ocstream` (spun completion) — the ~2.8 µs gap is still real and still not addressed
3. `ocsched` — valuable for *batching* (amortise one flag write over many items), not for single-item
   latency

## What this proves regardless

- Our ISA can express a real persistent kernel with volatile memory polling and a termination cap.
- Our container + runtime can launch and then *interact* with a running kernel for 200 round trips.
- The I to the GPU path can carry host↔device signalling — so the mechanism is available the moment
  a device doorbell exists.
- A kernel we compile can be controlled from the host without the CUDA runtime API.

## Reproduce

```bash
cargo build --release -p ocgen -p ocbench
./target/release/ocsched-demo
```
