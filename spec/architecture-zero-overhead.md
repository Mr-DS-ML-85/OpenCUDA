# Zero-overhead GPU architecture

**Goal:** dispatch work and move data with as little software between the application and the silicon
as physically possible. Every layer adds latency and steals bandwidth; this document names each one,
quantifies it, and removes it.

The premise: the CUDA stack is not slow because GPUs are slow. It is slow because a single
`kernel<<<>>>` traverses **user code → libcudart → libcuda → ioctl → GSP firmware → RM → pushbuffer →
doorbell → GPU**, with an interrupt coming back the other way. Our architecture collapses that to
**user code → store to a mapped ring → doorbell write → GPU**.

---

## 1. Where the time and bandwidth actually go

| overhead | typical cost | why it exists | our fix |
|---|---|---|---|
| kernel launch (warm) | 2-5 µs | libcudart validation → libcuda → pushbuffer | ring submit, ~0.2 µs |
| launch via RM/GSP (Turing+) | +5-20 µs cold | channel setup, RM round-trip to GSP firmware | channel built once, never re-entered |
| context switch / stream sync | 5-50 µs | implicit sync, legacy default-stream semantics | explicit fences only |
| per-launch allocation | 1-10 µs + page faults | caching allocator, VA churn | slab BOs, pre-mapped, never freed in hot path |
| smem carveout change | ~100 µs (pipeline drain) | dynamic shared memory reconfiguration | static per-kernel budget, no reconfig |
| H2D/D2H copy | ~60-70 % of peak | pageable staging, small transfers | pinned ring staging, 128-bit vector, batched |
| interrupt-driven completion | ~10-20 µs | driver waits on IRQ | spin on a 64-bit sequence in pinned memory |
| kernel tail / launch gaps | 5-15 % duty cycle | serialization between dependent kernels | persistent kernels + predicated graph |

**Design target:** < 500 ns per dispatch in steady state, ≥ 90 % of measured peak bandwidth on large
transfers, zero syscalls per dispatch.

---

## 2. The architecture — five components

```
        application
             │  (writes commands into a mapped ring; no syscall)
             ▼
 ┌───────────────────────┐
 │  ocring               │  user-space submission ring + doorbell MMIO
 ├───────────────────────┤
 │  ocalloc              │  slab BOs, pre-mapped VA, 2 MB pages, no hot-path alloc
 ├───────────────────────┤
 │  ocsched              │  persistent kernels + predicated graphs (no launch at all)
 ├───────────────────────┤
 │  ocstream             │  fence/sequence sync, spin in user space
 ├───────────────────────┤
 │  otx kernels          │  static reg/smem budget, no reconfiguration
 └───────────────────────┘
             │  one MMIO doorbell store
             ▼
       GPU front-end
```

### 2.1 `ocring` — the submission ring (this is the whole trick)

A page-aligned ring buffer in **pinned, device-mapped** memory, shared between user space and the
channel. The application builds commands directly into it:

```rust
// hot path — no syscall, no allocation, no lock
let slot = ring.reserve(1)?;          // SPSC head/tail, atomic
slot.write_cmd(Cmd::Launch { fn_id, grid, block, args_ptr });
ring.commit(1);                        // release-store tail
doorbell.write(ring.tail);             // one 32-bit MMIO store
```

Cost: two atomic ops + one MMIO store. This is how `io_uring` beats `read()`/`write()`, and how
NVK/Zink-class drivers submit batches. It is *not* new physics — it is removing a driver stack that
exists for other reasons (multi-tenant safety, legacy compatibility, telemetry).

Rules:
- Ring is a fixed power-of-two size (default 64 KiB). Never reallocated.
- A full ring is the only back-pressure; the CPU blocks on the tail, not on an ioctl.
- Commands are fixed-size 32-byte records, so slot addressing is a shift, not a lookup.

### 2.2 `ocalloc` — allocation off the critical path

Every `cudaMalloc` in a hot loop is a page-fault generator. Instead:

- **Slab allocator**: one large VA reservation per pool, bump-allocated. Free is a bitmap set.
- **Pre-mapped**: all BOs are mapped into the channel at pool creation, never at use time.
- **2 MB pages**: fewer TLB entries → higher effective bandwidth on strided access.
- **No reuse hazards**: a BO in flight is tagged with its fence value; recycling waits on the
  sequence, never on the whole device.

### 2.3 `ocsched` — persistent kernels and predicated graphs

Launch overhead is only worth optimising if you launch many kernels. So: **don't launch**.

- **Persistent kernel**: one cooperative kernel per SM, resident for the session, polling a work
  queue descriptor in device memory. Dispatching a tile = writing a descriptor + a fence. No
  kernel launch at all. This is how real inference engines avoid launch tax for small ops.
- **Predicated graph**: for a fixed DAG (a model), record the whole thing once into a command
  stream; per-token work is one ring submit of a pre-built buffer.
- **Device-side enqueue**: a kernel can push the *next* kernel's command with no CPU involvement.

### 2.4 `ocstream` — synchronization without interrupts

- Completion = the GPU writes a monotonically increasing 64-bit sequence to pinned memory.
- The CPU **spins** (`_mm_pause` loop) for short waits and only falls back to blocking if the wait
  exceeds a threshold (~20 µs). IRQ-driven wakeup is the slow path, not the default.
- No implicit synchronization anywhere. There is no "default stream" with legacy semantics.

### 2.5 `otx` kernels — no reconfiguration, ever

The cheap thing to change at runtime is the expensive thing to change at runtime. So the ISA and the
container enforce it:

- register count, shared-memory bytes and block size are **declared in the `.otx` header**;
- a kernel whose budget differs from the resident configuration is a **compile error**, not a
  pipeline drain;
- shared memory is allocated statically per kernel family, so carveout never changes mid-run.

---

## 3. Bandwidth: how we actually reach peak

Bandwidth is lost to (a) copies that shouldn't exist, (b) access patterns that waste sectors,
(c) sync that empties the pipes.

| technique | effect |
|---|---|
| weights stay resident; never re-uploaded per token | removes 100 % of per-step H2D for static tensors |
| pinned + device-mapped staging ring for transfers | removes the pageable staging copy (the ~60-70 % case) |
| 128-bit vector loads/stores (`ld.global.v4.f32`) in `.otx` | 4× fewer memory instructions, same sectors |
| coalesced-only access patterns enforced by the `.otx` assembler | no wasted 32 B sectors |
| async chunked prefetch of next layer while current layer computes | overlaps compute with transfer |
| double-buffered KV/tile staging | hides latency instead of stalling |
| fence-based overlap of H2D, compute, D2H | three pipelines busy at once |

Measured ceiling to beat (GT 710, this project): **13.8 GB/s D2D** against a 40 GB/s spec sheet.
The gap is copy-path overhead, not silicon.

---

## 4. What we specifically do better than the NVIDIA stack

Honest list — every item is a real overhead in the vendor path, not a claim about their engineers:

| vendor behaviour | why it costs | our choice |
|---|---|---|
| libcudart validates every argument per launch | 2-3 µs of the 3-5 µs launch | validation at build time (`.oc` manifest), not per dispatch |
| implicit default-stream sync | stalls pipelines between unrelated work | explicit fences; no default stream |
| caching allocator with hidden free/malloc | unpredictable multi-ms stalls | slab, deterministic, off the hot path |
| GSP/RM round-trip on channel ops (Turing+) | 5-20 µs cold latency | channel constructed once at session start |
| telemetry/profiling hooks always mounted | constant small overhead | `ocprof` opt-in, zero cost when off |
| dynamic smem carveout switching | ~100 µs pipeline drain | static budget enforced by the assembler |

**We do not claim to beat NVIDIA's *kernel* code.** Their GEMM is better tuned than ours and will
stay that way. The claim is narrower and defensible: **the path from user code to kernel start, and
the path from memory to SM, can be made shorter.**

---

## 5. How this is proven (numbers required, not prose)

| benchmark | metric | target |
|---|---|---|
| empty kernel dispatch | ns/dispatch, steady state | < 500 ns (vs 2-5 µs CUDA) |
| 1k dependent tiny kernels | total time | linear in kernel time, not launch time |
| D2D copy, 1 GiB | GB/s | ≥ 90 % of measured peak |
| H2D, pinned ring vs pageable | GB/s | ≥ 2× pageable |
| persistent-kernel tile dispatch | ns/tile | < 100 ns |
| full model step (0.5B) | tok/s | within 10 % of cuBLAS-equivalent |

Each row becomes a level in `LEVELS.md`. An architecture that cannot state its numbers is a wish.

---

## 6. Implementation order (smallest thing that proves the thesis)

1. **`ocring` + empty-kernel bench** — first number that matters: dispatch latency. Days.
2. **`ocalloc`** — then the same bench without page faults in the loop.
3. **`ocstream` spin-wait** — removes IRQ from the loop; measure again.
4. **Persistent kernel dispatch** — the endgame for small-op workloads.
5. **Bandwidth suite** — vector loads, staging, overlap.

Steps 1-3 are where 80 % of the win lives, and none of them requires the open driver (L10) to
demonstrate — because our backend already owns the submission path.

---

## 7. Honest limits

- On Turing+ the **GSP firmware** sits below us. We can avoid *entering* RM in steady state, but
  channel creation still pays it once. That's a lower bound, not something we can remove.
- `libnvidia-gpucomp` (130 MB) remains the SASS compiler; until L11 we pass PTX through it.
- Bandwidth is bounded by the card. The GT 710's 40 GB/s is a wall; we can only stop wasting it.

---

## 8. Measured baseline — RTX 4060, driver 620.73.04 (2026-12-13)

Produced by `open-furylibcuda` + a `nop` kernel compiled through our own `.otx` → PTX → `.oc` path,
5,000 dispatches, 10 D2D repetitions.

| metric | measured | notes |
|---|---|---|
| async submit (no inline sync) | **1174 ns/dispatch** | floor set by the vendor `cuLaunchKernel` we forward to |
| submit + sync roundtrip | **3883 ns** | IRQ-driven completion is most of this |
| D2D 256 MiB | **125.5 GB/s naive → ≈251 GB/s moved** | copy reads *and* writes: 512 MiB in 2.1 ms |
| effective fraction of spec peak | **≈92 %** of 272 GB/s | bandwidth is *already* near peak — copies are not the problem |

### What these numbers mean

1. **Bandwidth is not our bottleneck on this card.** D2D already reaches ~92 % of spec. The losses
   described in §3 apply to *pageable* transfers and small/odd-sized copies, not to large D2D.
2. **Dispatch is the whole problem.** 1174 ns submit / 3883 ns roundtrip, against a target of 500 ns.
3. **Our wrapper is not the overhead.** The ≈1.17 µs is spent inside the vendor `cuLaunchKernel`.
   No amount of tightening our own code moves it — which is precisely why `ocring` (L10) exists:
   the only way below 500 ns is to stop calling `libcuda` per dispatch.

That converts the architecture from a design argument into a concrete engineering claim:
**we must remove the vendor driver from the hot path, not optimise around it.**

---

## 9. `ocring` measured — the CPU floor (2026-12-13)

`ocring-bench`, 3,000,000 iterations, ring capacity 1024 × 32 B, `lto` + `opt-level=3`:

| scenario | ns/op | vs vendor 1174 ns |
|---|---|---|
| push only (reserve + 32 B write + release store) | **2.1** | **553×** |
| submit, doorbell 1:1 | **3.5** | **338×** |
| submit, doorbell 1:64 | **2.6** | **450×** |
| consumer pop | 0.5 | — |
| full loop (submit + pop) | **4.0** | — |

### The honest caveat that matters

The mock doorbell is an **atomic store (~1.4 ns)**. A real doorbell is an **uncached MMIO write**,
typically 100-300 ns on PCIe. So the realistic steady-state dispatch floor is:

```
2-4 ns (ring) + 100-300 ns (MMIO doorbell) ≈ 100-300 ns per dispatch
```

That still meets the < 500 ns design target with margin, and it is **4-10× better than the 1174 ns
vendor path** — but the win comes from *removing the driver stack*, not from the ring being free.

### Why the vendor number is 1174 ns and not lower

Our current runtime forwards each dispatch to `cuLaunchKernel`, which validates arguments, touches
the channel, and (on Turing+) can route through GSP/RM. The ring proves that **none of that work is
required to express a launch** — it is required only because the vendor API is the only door we have
today. `ocring` is the door we intend to own.

### Status

| element | state |
|---|---|
| ring (SPSC, 32 B fixed commands, power-of-two mask) | ✅ implemented, 5 tests |
| back-pressure (full ring = only blocking condition) | ✅ |
| batching (1 doorbell per N) | ✅ measured |
| mock doorbell | ✅ |
| **MMIO doorbell** | 🔒 needs L10 (mapped doorbell page from the open driver) |
| device-side consumer | 🔒 needs L10 |
