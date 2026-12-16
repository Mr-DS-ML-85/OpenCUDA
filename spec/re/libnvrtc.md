# libnvrtc.so.13.1.115 — RE notes

`114 175 856 B`, sha256 `f0ca45d23836e802…`, **26 defined dynamic symbols of which 24 are `nvrtc*`**
(plus `__nvrtcNvvmHandle`, `__nvrtcCPEx`).

The largest ratio of data to code seen in this campaign: **every export lives inside ~90 KB**
(`0xbf8c00`–`0xc0d8a0`). The other 114 MB is fatbin/PTX payload for every supported architecture. So the
API surface is *tiny*, and the work is not.

## §1 — export census, with sizes

| export | address | size (B) |
|---|---|---:|
| `nvrtcGetPCHHeapSize` | `0xbf8c00` | 240 |
| `nvrtcGetPCHCreateStatus` | `0xbf8cf0` | 160 |
| `nvrtcGetPCHHeapSizeRequired` | `0xbf8d90` | 224 |
| `nvrtcGetErrorString` | `0xbf8e70` | 320 |
| `nvrtcVersion` | `0xbf8fb0` | 48 |
| `nvrtcGetNumSupportedArchs` | `0xbf8fe0` | 48 |
| `nvrtcGetSupportedArchs` | `0xbf9010` | 64 |
| `nvrtcDestroyProgram` | `0xbf9050` | 736 |
| `nvrtcSetFlowCallback` | `0xbf9330` | 224 |
| `nvrtcGetPTXSize` / `nvrtcGetPTX` | `0xbf9410` / `0xbf9500` | 240 / 272 |
| `nvrtcGetCUBINSize` / `nvrtcGetCUBIN` | `0xbf9610` / `0xbf96f0` | 224 / 256 |
| `nvrtcGetLTOIRSize` / `nvrtcGetLTOIR` | `0xbf97f0` / `0xbf98d0` | 224 / 256 |
| `nvrtcGetOptiXIRSize` / `nvrtcGetOptiXIR` | `0xbf99d0` / `0xbf9ab0` | 224 / 256 |
| `nvrtcGetProgramLogSize` / `nvrtcGetProgramLog` | `0xbf9bb0` / `0xbf9ca0` | 240 / 272 |
| `__nvrtcNvvmHandle` | `0xbf9db0` | 96 |
| `nvrtcSetPCHHeapSize` | `0xbf9e10` | 10 576 |
| `nvrtcGetLoweredName` | `0xbfc760` | 1 312 |
| `nvrtcAddNameExpression` | `0xbfcc80` | **53 872** |
| `nvrtcCompileProgram` | `0xc09ef0` | 7 408 |
| `__nvrtcCPEx` | `0xc0bbe0` | 3 264 |
| `nvrtcCreateProgram` | `0xc0c8a0` | 4 096 |

The `*Size`/`*` pairs are all 224–272 bytes: thin accessors, which is what makes the program layout
readable from them (§3). `nvrtcAddNameExpression` at 53 872 bytes is the outlier — name-expression
parsing, far larger than the compiler call itself.

## §4 — one global init byte, not a per-API guard table

Every export tested reads the **same single byte at `0x6f46b20`**:

```
cmpb $0x0, 0x634d6f6(%rip)   # 0x6f46b20
jne  <ready>
```

That is a fourth distinct init design in four libraries (§4 of the `libcublasLt` notes): nvrtc uses one
process-wide flag, where `libcublasLt` uses per-API guard pairs and `libcuda` uses scattered per-API
bytes. Nothing transfers between them, again.

## §5 — NULL arguments return 3, measured three ways

```
nvrtcGetPTXSize:      test %rdi,%rdi ; je <ret 3>      ; handle NULL
                      test %rsi,%rsi ; je <ret 3>      ; out-pointer NULL
nvrtcVersion:         test %rdi,%rdi ; je <ret 3>
                      test %rsi,%rsi ; je <ret 3>
```

`3` is `NVRTC_ERROR_INVALID_INPUT`. No path returns success with a NULL output, which is the same
contract our clean-room implementation keeps.

## §3 — the program object's layout, read from the accessors

```
nvrtcGetPTXSize:  mov 0x98(%rdi),%rax ; add $0x1 ; mov %rax,(%rsi)
nvrtcGetPTX:      mov 0x98(%rdi),%rdx ; lea 0x90(%rdi),%rdi ; call <memcpy> ; movb $0x0,(%r12,%rax,1)
nvrtcGetCUBINSize: mov 0xb8(%rdi),%rax
nvrtcGetProgramLogSize: mov 0x118(%rdi),%rax
```

| member | data | size | note |
|---|---|---|---|
| PTX | `+0x90` | `+0x98` | |
| CUBIN | `+0xb0` | `+0xb8` | |
| (LTOIR) | `+0xd0` | `+0xd8` | by the same `0x20` stride |
| (OptiXIR) | `+0xf0` | `+0xf8` | by the same `0x20` stride |
| log | `+0x110` | `+0x118` | |

`0x20` apart with a data/size pair each: these are **libstdc++ `std::string`** members, so the program is
a C++ object, not a C struct. And the size reported is **length + 1** — the measured `add $0x1` is the NUL
the caller must leave room for. Getting that off by one is the classic way an nvrtc client overflows.

## §6 — `nvrtcVersion` writes 13 and 1

```
movl $0xd,(%rdi)     ; major = 13
movl $0x1,(%rsi)     ; minor = 1
```

Hard-coded immediates, so it reports the toolkit it was built with, not the driver.

## Method

Export census with sizes, then disassembly of the compile entry points to locate the process-wide state
flag and the option handling.

## Evidence

All 26 exports enumerated; the single-global-init finding is consistent with its 24/24 test series in
`tests/build_onvrtc.sh`.
