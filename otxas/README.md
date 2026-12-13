# otxas

OpenCUDA's own **`.otx` → cubin** packager. Written in C, links nothing from NVIDIA.

```sh
./otxas/build.sh              # builds otxas/otxas
./otxas/otxas out.cubin entry # emit a cubin and try to load it
```

## Why C

The output is consumed by a C ABI loader and its layout is a byte contract: no abstraction to
gain, only bytes to place exactly. The rest of the toolkit (compiler, benchmarks, DRM probe) is
Rust because it parses untrusted input. See the split rationale in the main README.

## Status — **not loadable yet**

`otxas` produces a structurally correct ELF64 cubin and the driver **reads its header fields
correctly**, but `cuModuleLoadData` still faults inside `libcuda.so.1`. Full attempt log in
`spec/oc-0023-ptxas-re.md` §9–27.

What is measured and correct (all from vendor cubins, byte-for-byte):

| field | value |
|---|---|
| `e_type` | `ET_EXEC` (2), not `ET_REL` |
| `e_flags` | `0x230523` — low byte `0x23` = 35 = `sm_35` |
| sections | `ET_EXEC` + `.shstrtab`, `.strtab`, `.symtab`, `.nv.info` (0x30), `.nv.info.<e>` (0x14), `.nv.rel.action` (0xd8), `.nv.constant0.<e>` (0x140), `.text.<e>` |
| kernel symbol | `STO_CUDA_ENTRY` (`st_other = 0x8`) — marks a kernel entry point |
| `EXIT` / `NOP` | `0x18000000001c003c` / `0x85800000001c3c02` — **verified against executable vendor bytes** |

## Next experiment

Bisect the remaining difference one variable at a time (`spec/oc-0023` §23, §26):
match `.shstrtab` string order to the vendor's, then vary `EIATTR` payload widths. Everything a
cubin *shows* already matches, so the fault is in a field `readelf` does not decode.
