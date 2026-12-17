#!/usr/bin/env bash
# Build a test corpus FROM THIS TREE ONLY.
#
# The corpus used to be downloaded NVIDIA images. R16 forbids that: no vendor code of any kind, compiled or not.
# So the corpus is now whatever `otxas` - our own .otx -> cubin packager - can emit, and where it cannot emit
# something, the tests that need it REFUSE (exit 3) instead of borrowing NVIDIA's file.
#
#   .cache/own/sm35.cubin   a real cubin that loads and launches on the GT 710
#   .cache/own/sm80.cubin   NOT PRODUCED: this tree has no Ampere SASS encoder (otxas refuses sm != 35 by design,
#                           rather than emitting Kepler words under an Ada flag)
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
out=${1:-.cache/own}
mkdir -p "$out"
bash otxas/build.sh >/dev/null 2>&1 || { echo "make_own_cubin: otxas did not build" >&2; exit 3; }
if [ ! -x otxas/otxas ]; then
    echo "make_own_cubin: no otxas binary" >&2
    exit 3
fi
./otxas/otxas "$out/sm35.cubin" oc_entry --arch sm_35 >"$out/sm35.log" 2>&1
rc=$?
# exit 2 means "written, but this host's driver could not verify it" - the artefact is what the tests need.
if [ -f "$out/sm35.cubin" ]; then
    echo "make_own_cubin: $out/sm35.cubin ($(stat -c%s "$out/sm35.cubin") bytes, otxas rc=$rc)"
    exit 0
fi
echo "make_own_cubin: otxas produced no cubin (rc=$rc); see $out/sm35.log" >&2
exit 3
