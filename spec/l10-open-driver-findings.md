# L10 findings — is an open submission path possible?

Measured with `ocdrm-probe` on RTX 4060, driver 620.73.04, kernel 7.0.0-48, 2026-12-13.

## 1. Probe output

```
── /dev/dri/renderD128
   driver : amdgpu
   info   : AMD GPU 3.64.0
   cap dumb buffer  : 1
   cap prime        : 1
   cap monolithic ts: 1
   cap syncobj      : 256
   nouveau getparam : accepted (value 0)        ← not meaningful, amdgpu ignores it

── /dev/dri/renderD129
   driver : nvidia-drm
   info   : NVIDIA DRM driver 0.0.0
   cap dumb buffer  : 1
   cap prime        : 1
   cap syncobj      : 256
   nouveau getparam : rejected (No such file or directory)
```

Character devices present:

```
/dev/nvidiactl      195,255     ← the real compute submission ABI
/dev/nvidia0        195,0
/dev/nvidia-uvm     506,0
/dev/nvidia-modeset 195,254
```

`nouveau` is not loaded (`lsmod | grep -c nouveau` = 0). `renderD129` is owned by `nvidia`.

## 2. The finding

**`nvidia-drm`'s render node does not expose compute submission.** It provides dumb buffers, PRIME
and syncobj — buffer and modeset management. Work submission goes through `/dev/nvidiactl`, whose
ioctl ABI is undocumented (this is exactly what `nvdriver` v0.1 reverse-engineered from the
580-series driver).

So "open the DRM node and push commands" — the plan L10 was written around — **does not work on
this machine.** The probe says so in one line: `nouveau getparam: rejected`.

## 3. Two viable paths, by hardware

| path | hardware | mechanism | cost | risk |
|---|---|---|---|---|
| **A. nouveau user channel** | Kepler/Maxwell (GT 710) | `DRM_IOCTL_NOUVEAU_*` → NVIF channel, push buffer, mapped doorbell | weeks | nouveau Kepler compute support is partial; signed firmware still required for some engines |
| **B. `/dev/nvidiactl` ABI reimplementation** | Turing+ (RTX 4060) | RE the ioctl ABI, reimplement in Rust (`nvdriver`-style) | months | ABI changes between driver branches; GSP firmware still underneath |

Path A is the one that matches this project's Kepler target and is the reason `nouveau` remains the
recommended driver tier for the GT 710. Path B is a research programme, not a sprint.

## 4. Consequence for the zero-overhead architecture

The `< 500 ns` dispatch target requires a mapped doorbell. Today:

| tier | dispatch cost | what removes it |
|---|---|---|
| vendor `cuLaunchKernel` (current) | **1174 ns** measured | path A or B |
| `ocring` CPU side | **2-4 ns** measured | already done |
| **gap** | **~1170 ns** | the driver boundary |

`ocring` is ready; the doorbell page is not. Nothing else in the architecture is blocked by this —
compiler, container, GEMM and runtime all work.

## 5. Recommendation

1. Keep `libocuda`'s vendor backend for Turing+ (`open-furylibcuda` is not worse than `libcuda`,
   and it works today).
2. Implement path A on the GT 710 when the goal is a *fully open* stack — that is the only route
   where every layer below our code is open source.
3. Do not attempt path B until the Kepler path is finished; it is a different order of effort.

L10 therefore splits: **L10a (nouveau, Kepler)** is achievable; **L10b (`nvidiactl`, Turing+)** is a
programme. Naming them separately prevents the roadmap from lying about difficulty.

## Blocker found 2026-12: `nouveau` is not merely absent, it is *excluded*

Probed `irfan@192.168.0.110` (GT 710, GK208B) with `lspci -nnk`, `lsmod`, and the DRM sysfs nodes:

```
01:00.0 VGA compatible controller: NVIDIA GK208B [GeForce GT 710] [10de:128b]
        Kernel driver in use: nvidia
        Kernel modules:     nvidiafb, nouveau, nvidia_drm, nvidia
loaded: nvidia_uvm, nvidia_drm, nvidia_modeset, nvidia
/dev/dri: card0 only — no renderD* node
/sys/module/nouveau/version: nouveau NOT loaded
```

The box runs the **proprietary NVIDIA 470 driver**. `nouveau` is listed as an available module but is
not bound to the device, and there is no render node at all.

### Why this matters more than it looks

L10a needs a nouveau **user channel** — `DRM_IOCTL_NOUVEAU_*` ioctls against a render node whose
driver is nouveau. On this machine that can only happen by **unbinding nvidia-470 and letting
nouveau take the GPU**. But nvidia-470 is exactly what makes the *other* verification possible:

| what we can test | needs nvidia-470 | needs nouveau |
|---|---|---|
| `libocblas` `*Ex` fix on `sm_35` (L6) | ✅ | ✗ |
| vendor CUDA 11.4 build of the GEMM kernels | ✅ | ✗ |
| open doorbell / user channel (L10a) | ✗ | ✅ |

**One GPU cannot be both.** Switching drivers would restore L10a and simultaneously destroy the
ability to verify L6 and to build `sm_35` kernels — trading a *verified working component* for an
*unverified experiment*. That is a bad trade, so it was not made.

### What would actually unblock the doorbell

1. **A second GPU** — any Kepler/Maxwell card, or any spare card, dedicated to nouveau. Cleanest.
2. **A second machine** with a card we are willing to run nouveau on.
3. **L10b instead** — attack the `/dev/nvidiactl` ABI on the RTX 4060 where the vendor driver is
   already present and nothing needs rebinding. Higher effort, no hardware cost.

Until one of those exists, `ocring`'s doorbell stays a mock and `ocsched`'s round trip stays on PCIe.
That is a hardware-availability limit, not an unresolved engineering question — and the batched
measurement in `spec/oc-0003` shows the design still wins by up to 1113x per item *without* it,
precisely because batching removes the need for a fast doorbell in the first place.
