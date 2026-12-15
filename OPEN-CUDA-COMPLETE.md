# OpenCUDA — the step-by-step path to complete

This file exists because "complete" needs a definition that can be checked, not asserted. Each step has
an **acceptance criterion** that is a command, so any reader can re-run it.

Run everything:

```bash
bash tests/pipeline_test.sh      # the whole chain, one command
```

---

## Step 1 — Compile CUDA C with no NVIDIA compiler  ✅ DONE

`libonvrtc` (Rust, over `ocgen`) compiles `.cu` → PTX.

```bash
bash tests/build_onvrtc.sh
# vendor exports 24   ours 24   missing 0
# PTX: 710 bytes   .version 7.4   .target sm_80   .entry addk
```

**Acceptance:** `nvrtcCompileProgram` returns 0 and the PTX contains `.entry addk`. ✅

## Step 2 — Load and run that PTX  ✅ DONE

```bash
bash tests/pipeline_test.sh
# [1/5] compile  PTX 710 bytes
# [3/5] module load, get function addk
# [4/5] launch
# [5/5] 0 of 256 wrong, worst error 0.000e+00
# PASS
```

**Acceptance:** a kernel compiled by our own compiler produces results matching a CPU reference to
`0.000e+00`. ✅

> **Honest boundary.** The test prints its backend: `nvidia-libcuda`. The **compiler** is ours; the
> **executor** is the vendor kernel driver. Step 4 is the one that removes it, and it is blocked on
> hardware, not on code.

## Step 3 — Replace the runtime API surface  ✅ DONE (5 libraries)

| library | exports | state |
|---|---:|---|
| `libocudart` (cuda*) | 46 | ✅ zero-vendor build passes |
| `libocuda` (cu*) | 21 | ✅ zero-vendor build passes |
| `libocblas` (cublas*) | 65 | ✅ GEMM exact, 3216 GFLOP/s |
| `libocblas` (cublasLt*) | **186 / 186** | ✅ complete surface |
| `libonvrtc` (nvrtc*) | **24 / 24** | ✅ compiles real CUDA C |

**Acceptance:** `bash tests/lt_surface_test.sh` → `missing 0`. ✅

## Step 4a — `libocuda` EXECUTES and does real work  ✅ DONE

Beyond a toy kernel, a **real GEMM** now runs through our driver API — our kernel, offload and all:

```bash
bash tests/libocuda_gemm.sh
# [3/4] cuModuleLoadData, cuModuleGetFunction(oc_gemm_v2)
#       cuLaunchKernel(grid n/32, m/32, block 8x8)
# [4/4] 0 of 4096 wrong, worst error 0.0000e+00
# PASS
```

`oc_gemm_v2` is the tiled 32x32 kernel (3216 GFLOP/s on the RTX 4060). The launch geometry is the
kernel's own (`n/32`, `m/32`, block 8x8), and the shape gate is a correctness requirement, not a tuning
choice — the kernel has no store bounds checks, so m/n/k must be multiples of the tile.

This is the loop users care about: **our compiler's kernel, our driver API, verified numbers.**

---

## Step 4a2 — the underlying execution path  ✅ DONE

`libocuda` used to answer every submission with `CUDA_ERROR_NOT_SUPPORTED`. That was honest but useless:
nothing could run. It now has a real execution backend, chosen once at `cuInit` and **printed**:

```bash
bash tests/libocuda_run.sh
# [1/5] cuInit   backend: shim (open-furylibcuda -> vendor kernel driver)
# [3/5] cuModuleLoadData (PTX 709 bytes)
# [4/5] cuLaunchKernel
# [5/5] 0 of 256 wrong, worst error 0.000e+00
# PASS
```

So the driver API works: allocate, upload, load our PTX, launch, read back, verified against a CPU
reference.

Three defects were found by making it execute, and all three were the same class — **reporting success
without doing the work**:

| defect | symptom | fix |
|---|---|---|
| no backend, yet `cuModuleLoadData` returned 0 | a module handle that cannot run | no executor ⇒ `801`, never a fake handle |
| no backend, yet `cuLaunchKernel` returned 0 | launch "succeeded", results 256/256 wrong | no executor ⇒ `801` |
| `ocModuleLoad` bound as returning a pointer | **segfault** | bound in its real out-param form |

The contract test now pins the refusal (`801` when no executor) instead of the old fake success.

## Step 4b — Negotiate with the open kernel driver  ✅ DONE (protocol proven without hardware)

`libocuda` now probes the `0xda` escape on `/dev/nvidiactl` (or `$OCUDA_NODE`) before it considers the
shim. The protocol logic lives in `libocuda/ocuda_escape_client.c` with the ioctl **injected**, so it is
provable with no kernel module loaded:

```bash
bash tests/nvdriver_escape_test.sh     # PASS — mock kernel, 19 assertions
```

What the mock proves, byte for byte: we send escape `0xda`, magic `0x4143554f`, version `1`, and a probe
carries **no buffer**; and every failure mode is distinct rather than collapsed —

| reply from the kernel | our verdict |
|---|---|
| ioctl refused | `-2` not supported |
| magic echoed wrong | `-3` answered by something else |
| unknown wire version | `-5` refused, never assumed compatible |
| ceiling of zero | `-6` cannot accept work |

On a real node the probe negotiates and **stops there**, printing what it learned. Backend 2 is reported
as *"nvdriver (0xda escape negotiated; execution not wired)"* and `ocuda_exec_ready()` stays 0, so
submission still refuses instead of pretending. That is the honest state until the channel-side wiring
lands in nvdriver.

## Step 4c — Kernel-side submission sequencer  ✅ DONE (order-tested, not hardware-tested)

The nvdriver patch now contains a submission sequencer with injected side effects:

```rust
pub fn submit(io: &mut dyn OcSubmit, req: &Request, kick: &Kick, offset: u64) -> Result<u32, OcError>
```

Rules, each with a test: validate **before** any write; doorbell **only after** the words land; a failed
write is **not** followed by a ring; a probe never reaches a pushbuffer. The recording mock asserts the
order is `["write", "ring"]` and that a rejected request leaves the recorder **empty**.

```
cargo test --lib opencuda      17 passed; 0 failed; 3050 filtered out
git apply --check              applies cleanly (462 insertions, 3 files)
```

The concrete submitter now exists: `UserdSubmit` writes the USERD pointer words at `base + 0` / `base + 4`
and the doorbell at `base + fifo::USERD_GP_PUT` (**`0x8c`**), with a recording mock asserting the exact
addresses and values, and an unaligned base rounded down rather than trusted.

What remains is the **adapter**: something that supplies a real `MemWrite` over the channel's USERD page.
That is the driver's existing mapping code, and verifying it needs a GPU running `nvidia_rs.ko`.

## Step 4d — Execute with no NVIDIA kernel code  ⛔ BLOCKED ON HARDWARE

The code side is ready: `libocuda` + `libocudart` build with **0 NVIDIA linkage** and pass contract
tests. What is missing is a kernel driver that accepts our submissions:

| host | kernel driver | `nouveau` | result |
|---|---|---|---|
| local (RTX 4060) | `nvidia-drm` closed | rejected | no open submission path |
| homecloud (GT 710) | `nvidia` 470 closed | rejected | no open submission path |

`openlibcuda::NativeDrm::probe()` returns `Err` on both, and a unit test **asserts** it does — so the gap
cannot silently close or silently open.

**Acceptance (when a host with an open driver exists):**
```bash
OC_VENDOR_DRIVER=0 ./tests/pipeline_test.sh    # must PASS with backend != nvidia-libcuda
```

## Step 5 — Loadable CUBIN, so no driver JIT is needed  ⛔ BLOCKED, precise cause known

`otxas` emits a structurally correct ELF cubin: `ET_EXEC`, `e_flags 0x230523`, 9 sections with per-kernel
naming, `STO_CUDA_ENTRY`, metadata sections typed `0x70000000`/`0x7000000b`, and `EXIT`/`NOP`
instructions verified **bit-identical** against a vendor cubin the driver executes.

`cuModuleLoadData` on it faults inside `libcuda.so.1`. Ten attempts; every `readelf`-visible field now
matches a working vendor cubin. Remaining suspects, in order:

1. **`EIATTR` payload widths** — attribute records are TLV; a width mismatch shifts every later record
   with no visible symptom until the loader dereferences garbage.
2. **`.nv.constant0` semantics** — our 0x140-byte section may need parameter/KernelParam ordering.
3. **`.nv.rel.action`** — 0xd8 bytes; a relocation record the loader walks before entry.

**Next concrete action:** dump `EIATTR` payloads from ours vs vendor with `cuobjdump --dump-elf` and
diff record-by-record. That is a mechanical comparison, not another guess — which is why the previous
ten attempts using "every field visible to `readelf`" ran out of signal.

**Acceptance:** `cuModuleLoadData` returns 0 on our cubin and the kernel produces `0.000e+00` error.

## Step 6 — Performance parity

Current GEMM is 3216 GFLOP/s vs cuBLAS 8731 on the RTX 4060 (**2.72×** gap, down from 46.6×). Target:
5200–6100 GFLOP/s from the 64×64-tile `oc_gemm_wide` kernel, which currently loads and launches
(`rc=0`) but computes wrong (16324/16384 at N=128). Not shipped; the tiled v2 kernel stays default.

**Acceptance:** `oc_gemm_wide` is 100 % correct **before** any timing is quoted.

---

## The one-line status

**Steps 1–3 are done and verified today.** Step 4 needs hardware nobody in this repo controls. Step 5
needs a record-level `EIATTR` diff that is well-defined but not yet done. Step 6 is optimisation on an
already-exact baseline.

Nothing above is claimed beyond what a command in this repository produces.
