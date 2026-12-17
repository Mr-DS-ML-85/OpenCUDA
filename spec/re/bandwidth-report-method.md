# How a bandwidth figure is reported here, and the two limits that were removed

## Artifact

The Q4_K decode (`libocblas/q4k_dp4a.otx`, q8_1 activations + `dp4a`), measured through
`tests/q4k_dp4a_bench.c` on an RTX 4060 (sm_89, 273 GB/s HBM, 24 MB L2). Gate: `tests/profiler_test.sh`.

## Method

The question a bandwidth figure has to answer is *which regime it belongs to*. A decode that reads 9.4 MB of
weights repeatedly never touches HBM, so comparing it to the HBM peak is a category error — and quoting it as a
discovery is the mistake this method exists to prevent.

So the gate measures **two working sets** and requires the physics to hold:

| working set | must be | because |
|---|---|---|
| 9.4 MB — fits the 24 MB L2 | above the HBM peak is expected and is labelled **cache-resident** | the data is served from L2 |
| 37.7 MB — exceeds L2 | **below** the peak | it must come from HBM |

The second row is the actual test: an "HBM-bound" figure above the peak means one of the numbers is wrong, and the
gate fails instead of printing an impossibility.

## The two limits, and how each was removed rather than re-described

**1. The clock was the host's.** The first version timed launches with `CLOCK_MONOTONIC` around a synchronised
launch and said so. `ocrt` now records a **cuEvent pair in the stream** (`oc_ev_start` / `oc_ev_stop` /
`oc_ev_ms`), resolved by `dlsym` over a `dlopen` of the driver — no link-time dependency is added, and the gate
now **exits 3 rather than report host time as device time**.

*Measured consequence:* launch overhead (host minus device) is ≈ 0.000 ms/iteration on this runtime, because each
launch already synchronises. The old number was therefore not wrong by much — but it was unverified, which is the
part that mattered.

**2. The figure moved between runs (151–248 GB/s), so a "band" was reported.** The movement was the *experiment*,
not the card: the two working-set sizes were measured in **separate processes**, so a single hiccup landed on one
side of the comparison and became a 12 % difference. Measured **paired** — both sizes in one process, alternating
round by round — the ratio holds to **0.32 %**.

## Results

| quantity | value |
|---|---|
| 9.4 MB working set | **380.9 GB/s** (0.55 % spread) |
| 37.7 MB working set | **247.2 GB/s** = **91 % of the 273 GB/s peak** (0.20 % spread) |
| paired ratio | **1.541**, spread **0.32 %** |
| launch overhead, host − device | ≈ 0.000 ms/iteration |

Round 1 of every paired run is a **warm-up** (cold clocks) and is discarded — and the gate says so instead of
averaging it in and quietly making the result worse.

A finding that fell out of pairing and would have stayed hidden in unpaired runs: the small-set figure drops from
**411 → 381 GB/s** when the 37.7 MB stream is also resident, because the larger set evicts part of the smaller one
from L2. The reported number is the paired one, since that is the condition a real workload is in.

## Refutations

* **"412 GB/s beats the 273 GB/s peak, so our kernel exceeds the memory system."** No: 412 GB/s was L2-resident and
  *effortlessly* so; the same kernel at an HBM-sized working set runs at 91 % of the peak. The first figure measures
  the cache, not the memory system.
* **"Max-minus-min measures stability."** It does not, and this gate learned it the hard way: across six runs of the
  *same* paired ratio, max−min was 0.5 %, 2 %, 4.5 %, 9.6 %, 14 % and 19 % while the median absolute deviation stayed
  inside **0.13–1.07 %**. Max−min is the distance between the luckiest and unluckiest single samples; a gate that
  asserts on it fails for reasons that have nothing to do with the kernel. The gate now asserts on **MAD ≤ 2 %**
  (just above the worst measured) and reports max−min without asserting on it.
* **"The measurement is noisy, so report a range."** It was not noisy; the comparison was unpaired. This is the
  general lesson: instability in a measurement is a hypothesis about the method first, and about the machine second.

## Open

* Device-side counters (sectors read, L2 hit rate) are not available through the interfaces used here, so "cache
  resident" is inferred from the working-set size and corroborated by the two-point measurement, not observed
  directly.
* The 91 %-of-peak figure at 37.7 MB is for this shapes/thread-count; whether it holds at other tile shapes is not
  measured.
