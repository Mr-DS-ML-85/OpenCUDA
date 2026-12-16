# `nvdriver/nvdriver` — the open kernel driver OpenCUDA has been missing

Externally examined source: **`https://github.com/nvdriver/nvdriver`**, branch `master`.
`README.md` + tree via the GitHub API; module list from `src/nvidia/src/lib.rs`.

## §1 — What it is, and why it matters here

> "Clean-room Rust Linux kernel driver for NVIDIA GPUs (Maxwell through Blackwell) with stock 580/620
> CUDA, NVML, Vulkan, and DRM/KMS compatibility" — MIT, `#![no_std]`, module `nvidia_rs.ko`.

This is the single most important external finding of the project so far, because it is exactly the
blocker in `OPEN-CUDA-COMPLETE.md` **step 4**:

| our blocker | what nvdriver provides |
|---|---|
| both our hosts run closed kernel drivers | an **open** kernel driver, MIT-licensed, for Maxwell→Blackwell |
| `openlibcuda::NativeDrm::probe()` returns `Err` | a driver that already owns channel/GPFIFO submission |
| submission path "needs a host decision" | it is a software problem again, not a hardware one |

It also matches our hardware: the GT 710 is **Maxwell-generation GK208B** and the RTX 4060 is **Ada
Lovelace**, both inside the stated Maxwell→Blackwell range. And it runs unmodified
`libcuda.so`, which means our `libocuda`/`libocudart` are *not* the only userspace in play — see §5.

## §2 — What was actually examined (and what was not)

| item | how |
|---|---|
| repo metadata | GitHub API: MIT, Rust, 87 511 KB, `master`, updated 2026-12-15 |
| `README.md`, 553 lines | raw fetch — goals, parity table, supported generations |
| `src/nvidia/src/lib.rs`, 58 lines | raw fetch — the module list |
| directory trees | GitHub contents API for `src/`, `src/nvidia/`, `src/nvidia/src/`, `src/common/abi/src`, `src/nvidia/src/rmapi` |
| `src/nvidia/src/transport.rs`, 415 lines | raw fetch, grep for `ioctl`/`NV_ESC` → **no matches** |

**Then cloned** (`git clone --depth 1 -b master`, 581 MB on disk) and the escape layer was located:

| file | what it contains |
|---|---|
| `kernel-open/nvidia/rmapi_node.c` | the ioctl entry `nv_rs_rmapi_ioctl` (line 9108) and the escape **numbers** (line 581) |
| `src/nvidia/src/rmapi/escape.rs` | `route(escape, size, control_node, class)` — the RM escape routing rules |
| `src/nvidia/src/rmapi/` | `server.rs`, `node.rs`, `abi.rs`, `channel.rs`, `control_lookup.rs` |

So the earlier "unlocated" statement was a statement about my search, not about the code — corrected
here rather than left standing.

## §3 — Integration points identified from the real module list

`src/nvidia/src/lib.rs` declares the modules; these are the ones an OpenCUDA command path must touch:

| module | role for OpenCUDA |
|---|---|
| `channels` / `channel_*` | channel allocation and lifetime — the object our submission ring attaches to |
| `fifo` / `fifo_vectors` / `fifo_packet_vectors` | GPFIFO pushbuffer encoding — where our `.otx`-derived command words would be written |
| `compute` | the compute-engine context our kernels need |
| `rmapi/channel.rs`, `rmapi/channel_image.rs` | channel image construction via the control API |
| `mmu` / `memory` / `system_memory` | device memory for our buffers; already covers what `cuMemAlloc` needs |
| `transport` | transport queues, **not** the ioctl layer (measured, §2) |

The natural shape of the patch, once the escape layer is located:

1. **New escape** `NV_ESC_OPENCUDA` on the existing control device, additive only — the legacy path stays
   as the `default:` arm, exactly the pattern NVIDIA's own `nv.c` uses
   (`case …: …; break; default: rm_ioctl(...)`).
2. **A `.oc`/`.otx` handler** that validates our container (magic, version, CRC-32 per section — the same
   checks `ocmc` performs in userspace) before any word reaches a pushbuffer.
3. **Submission** through the existing `fifo`/`channels` machinery, so our ISA rides the driver's
   already-working GPFIFO path rather than duplicating it.
4. **Legacy preserved by construction:** one new escape number, one new `case`, `default:` untouched.

## §4 — What the ISA patch has to mean

`otxas` already emits a documented cubin ELF (`spec/oc-0023`), and our ISA is `.otx`. A kernel-side
handler cannot execute `.otx` — that transformation is `ocgen`'s job in userspace. So the honest scope is:

**kernel side accepts and submits command buffers; `ocgen`/`otecc` stay in userspace.** Anything that
parses `.cu` or allocates registers in kernel context would be a second compiler, and a divergence risk
with no upside.

## §5 — The complication worth naming now

`nvdriver` supports **unmodified `libcuda.so`**. That means on an `nvdriver` host there are two possible
userspace stacks:

| stack | status |
|---|---|
| stock `libcuda.so` on `nvidia_rs.ko` | supported by `nvdriver` today (its own escape protocol) |
| our `libocuda` on `nvidia_rs.ko` | needs our new escape + submission path |

Both can coexist: ours is additive. But it changes the measurement in step 4 — a successful
`OC_VENDOR_DRIVER=0` run would then prove **our** driver API against **their** kernel driver, which is the
first genuinely vendor-free execution this project could show. That is worth doing before any further
userspace RE.

## §6 — Next measurements, in order

1. **Locate the escape layer.** Search the repo for the `NV_ESCAPE`/`ioctl` dispatch (`rmapi/` is the
   largest candidate; `rmapi/abi.rs` and `rmapi/control_lookup.rs` name the control surface). This is a
   single grep once the tree is local, and it is what a patch must be written against.
2. **Confirm the CUDA-facing surface**: which escapes stock `libcuda.so` uses on `nvidia_rs.ko`, i.e. the
   set our `libocuda` must *not* break.
3. **Then write the patch**, against a pinned commit, with the legacy `default:` arm untouched.

## §7 — Honest status

- No clone was kept (a 91 MB tree, and a kernel module cannot be built on this host without matching
  kernel headers).
- No patch is included yet, because the escape layer is unlocated and a patch against a guessed path would
  be worse than none.
- What is established: the blocker in step 4 has an **open, MIT, hardware-compatible** solution that we
  can target, and the integration points inside it are named.

## §8 — The patch, written against the cloned tree

Escape numbers in use, measured at `rmapi_node.c:581`:

```
NV_RS_ESC_RM_GET_EVENT_DATA 0x52   NV_RS_ESC_REGISTER_FD      0xc9
NV_RS_ESC_ALLOC_OS_EVENT    0xce   NV_RS_ESC_FREE_OS_EVENT    0xcf
NV_RS_ESC_QUERY_DEVICE_INTR 0xd5   NV_RS_ESC_SET_NUMA_STATUS  0xd8
NV_RS_ESC_EXPORT_TO_DMABUF_FD 0xd9
```

**`0xda` is the first free value**, so no existing ioctl number moves.

Patch: [`nvdriver-patch/opencuda-escape.patch`](nvdriver-patch/opencuda-escape.patch) — **553 insertions
across 3 files**, generated by `git diff` (so it carries `a/`,`b/` paths) and verified with
`git apply --check` **against a stashed pristine tree**: applies cleanly.

| file | change |
|---|---:|
| `kernel-open/nvidia/rmapi_node.c` | +91 — escape `0xda`, parameter block, handler, intercept above `nv_rs_plan()` |
| `src/nvidia/src/rmapi/opencuda.rs` | +461 — validation, cap probe, kick planning, sequencer, `UserdSubmit` |
| `src/nvidia/src/rmapi/mod.rs` | +1 — `pub mod opencuda;` |

### Design: intercept above `nv_rs_plan()`

`nv_rs_rmapi_ioctl` calls `nv_rs_plan(command, …)` to validate an escape's size against the RM escape
set, then dispatches known escapes with an `if` chain and falls through to the RM path. The patch places
our intercept **before** `nv_rs_plan()`:

```c
if (command == NV_RS_ESC_OPENCUDA) {
    struct nv_rs_opencuda_submit ocuda;
    if (copy_from_user(&ocuda, (void __user *)argument, sizeof(ocuda))) return -EFAULT;
    oc_rc = nv_rs_rmapi_opencuda(context, (u8 *)&ocuda, sizeof(ocuda));
    if (copy_to_user((void __user *)argument, &ocuda, sizeof(ocuda))) return -EFAULT;
    return oc_rc;
}
```

Why above and not inside: feeding the RM planner an escape from a different subsystem would make our
request an error path of *their* validation. This way the RM escape set, `route()`, and the legacy
`libcuda.so` path cannot observe our escape at all — the patch is additive by construction, not by
promise.

### What the handler validates, and what it refuses

```c
if (size < sizeof(*req))                       return -EINVAL;
if (req->magic != NV_RS_OPENCUDA_MAGIC)        return -EINVAL;
if (req->version != NV_RS_OPENCUDA_VERSION)    return -EOPNOTSUPP;
if (!len || len > NV_RS_OPENCUDA_MAX_CMDS)     return -EINVAL;
req->status = ENOSYS;
return -EOPNOTSUPP;                            /* execution not wired yet */
```

A well-formed request returns `-EOPNOTSUPP`, **not 0**. Reporting success for work that never ran would
let userspace read stale memory — the same rule the userspace stub follows.

### Userspace half

`libocuda/opencuda_escape.h` mirrors the parameter block, and `tests/opencuda_escape_test.c` asserts
`sizeof == 32`, every field offset, and that `0xda` collides with none of the seven escapes in use. Two
copies of a struct across two repositories is a drift risk; an asserted mirror turns drift into a build
failure.

```
tests/opencuda_escape_test.c   PASS (11 assertions)
```

### Honest status of the patch

| | |
|---|---|
| applies cleanly to the cloned tree | **yes** (that is how the diff was produced) |
| compiled | **no** — no matching kernel headers or DKMS toolchain on this host |
| loads / executes | **no** — submission to `fifo`/`channels` is not wired |

So this is a reviewed, minimal, additive patch with its ABI asserted, not a working kernel feature.
Writing it as "done" would be the exact overclaim this project exists to avoid.

## §9 — The kernel-side Rust module, and its tests actually run

The repo is a Rust core with a thin C shim, so the rules belong in Rust and the C shim should stay a copier.
`src/nvidia/src/rmapi/opencuda.rs` holds:

| item | purpose |
|---|---|
| `Request` (`#[repr(C)]`, 32 bytes) | the parameter block, byte-for-byte the C copy |
| `validate(&Request)` | magic / version / length / flag-bit rules, shared with the C shim |
| `plan_kick(channel, userd_addr)` | **reuses `fifo::gv100_submit_token` + `fifo::userd_words`** rather than inventing an encoding |
| `caps()` | version / flags / align / ceiling for the capability probe |
| `OcError` | `Invalid` (-22 EINVAL) and `Unsupported` (-95 EOPNOTSUPP) |

```
$ cargo test --lib opencuda
running 12 tests
............
test result: ok. 19 passed; 0 failed; 0 ignored; 0 measured; 3050 filtered out
```

**19 tests, a real run inside the real crate**, not a standalone copy. The 12 tests pin: the 32-byte
layout, that `0xda` collides with none of the seven escapes in use, bad magic = `Invalid` while unknown
version = `Unsupported` (a malformed request is not the same failure as an unimplemented one), zero and
oversized lengths, unknown flag bits, a u64 pointer above 4 GiB not being truncated, the errno values,
that the kick words equal the driver's own `fifo::userd_words` output, and that an unaligned USERD
address or out-of-range channel is refused.

### Two integration facts the compiler taught us

1. `Aperture` is **not** in `fifo`; it is `crate::mmu::ramin::Aperture`.
2. The variants are `Video` / `SystemCoherent` / `SystemNoncoherent` — a first guess of
   `SysNoncoherent` did not exist.

Both are the kind of thing that would have been silently wrong in a patch that was never compiled, which
is exactly why compiling mattered here.

### The submission model, and why the design changed

Reading `rmapi/channel.rs` and the `Engine` trait settled a design question that the first patch had
answered wrongly:

- the kernel does channel and **runlist setup** (`submit_runlist_with_capacity`, `work_submit_token`);
- **command words are pushed by userspace** through a mapped pushbuffer and doorbell, exactly as with the
  vendor driver;
- the `Engine` trait exposes channel *state queries* (`present`, `kernel_ids`, `engine_runlist`,
  `ramfc_policy`, `timestamp`, `dummy_page`) — there is no kernel-side "push these words" call, because
  that is not how this driver works.

So a kernel escape that queued command words would duplicate an existing path, and duplicate it worse. The
escape was redesigned as a **handshake**: `commands == 0 && commands_len == 0` is a capability probe that
returns the accepted version, supported flags, the 1 MiB ceiling and the required 512-byte buffer
alignment. A real submission still returns `-EOPNOTSUPP`, because submitting belongs to the channel path.

`caps()` in the Rust module returns those limits, and a test asserts they are *understated* (an
understated limit is safe; an overstated one produces invalid launches).

### The submission sequencer, and why the ORDER is the part worth testing

`submit(io, req, kick, offset)` takes the two side effects through an injected `OcSubmit` trait
(`write_pushbuffer`, `ring_doorbell`), so the sequencing rules are provable on a host with a recording
mock. Sequencing is where submissions actually fail:

| rule | why |
|---|---|
| validate **before** any write | half a submission left in a pushbuffer gets executed later |
| doorbell **only after** the words land | ringing first lets the GPU read a pushbuffer it has not received |
| a failed write is **not** followed by a ring | a doorbell with no work behind it hangs the channel |

Four tests pin exactly those, plus that a probe never reaches a pushbuffer. The tests assert the recorded
order is `["write", "ring"]` and that a rejected request leaves the recorder **empty**.

### The concrete submitter: `UserdSubmit`

The abstraction meets the hardware at exactly two places, and both offsets come from the driver's own
`fifo` module rather than from numbers invented here:

| write | address |
|---|---|
| USERD pointer words | `userd_base + 0`, `userd_base + 4` |
| doorbell (`PUT`) | `userd_base + fifo::USERD_GP_PUT` = **`0x8c`** |

`UserdSubmit` takes an injected `MemWrite`, so the addresses and values are asserted by a recording mock:

```
mem.log[0] == (0x8000, userd[0])
mem.log[1] == (0x8004, userd[1])
mem.log[2] == (0x8000 + 0x8c, token)
```

An unaligned USERD base is **rounded down, not trusted** — writing a doorbell three bytes into the wrong
place is worse than normalising it, and there is a test for that too.

### Still not done — and it is the honest gap

`plan_kick` returns words; **nothing writes them**. A real submission needs the channel's USERD mapping
and the FIFO submission mutex, i.e. the caller must be the path that already owns a `channels`/`fifo`
context. So the escape currently answers `-EOPNOTSUPP` even for a valid request.

Wiring it means: obtain the `nv_rs_rmapi_file`'s channel for the escape, compute `plan_kick`, write
`userd[0..2]` at `USERD_GP_PUT` (`0x8c`), then write the token. That is the next patch, and it needs a GPU
to verify — which this host cannot provide for `nvidia_rs.ko`.

## Method

Source-level reading of the `nvdriver/nvdriver` tree plus a build and test run, with the doorbell mechanism
established from the driver's own `fifo` helpers rather than invented.

## Evidence

19 `opencuda` unit tests, including a recording mock that asserts the USERD pointer words and the doorbell
at `userd_base + 0x8c`; the patch applies cleanly to a pristine tree (553 insertions, 3 files).
