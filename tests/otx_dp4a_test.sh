#!/bin/sh
# The .otx ISA can express the Q4_K decode: dp4a + a signed conversion.
#
# These had to be added, and each one failed in a way that named nothing useful:
#   1. no dp4a instruction at all;
#   2. no s32 type - PTX will not take a .b32 register in dp4a;
#   3. .version 7.4 declared with .target sm_89 - the driver rejects the pair as "load failed";
#   4. cvt.f32.s32 without a rounding modifier - ptxas says "Rounding modifier required".
# The check below pins all four: dp4a(0x01020304, itself) must be 4*4 + 3*3 + 2*2 + 1*1 = 30.
set -e
cd "$(dirname "$0")/.."
cargo build --release -p ocgen >/dev/null 2>&1
cat > /tmp/dp4a_check.otx <<'OTX'
.otx 1
.arch sm_89
.entry dp4a_check
.param A u64
.param C u64
.reg b u32
.reg s s32
.reg f f32
---
  ld.global.u32 A -> b
  set.imm 0 -> s
  dp4a b, b, s -> s
  cvt.f32.s32 s -> f
  store.f32 C, f
  ret
OTX
./target/release/ocgen compile /tmp/dp4a_check.otx -o /tmp/dp4a_check.ptx
# the vendor assembler is used HERE ONLY as a syntax oracle, never in a build path
if command -v nvcc >/dev/null 2>&1; then
    nvcc -cubin -arch=sm_89 /tmp/dp4a_check.ptx -o /dev/null 2>&1 | head -2
fi
[ -f /tmp/ocuda/libocuda.so ] || bash libocuda/build.sh >/dev/null 2>&1
gcc -O2 -o /tmp/dp4a_run tests/otx_dp4a_run.c -ldl -lm
LD_LIBRARY_PATH="$PWD/target/release:${LD_LIBRARY_PATH}" OC_VENDOR_DRIVER=${OC_VENDOR_DRIVER:-1} /tmp/dp4a_run /tmp/dp4a_check.ptx
