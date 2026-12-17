#!/usr/bin/env bash
# Gate B4: a bandwidth report that EXPLAINS its own numbers, at two working-set sizes.
#
# The claim this gate exists to stop: quoting "412 GB/s" for the Q4_K decode against a 273 GB/s HBM peak as if it
# were a discovery. The honest explanation is that 9.4 MB fits in the card's 24 MB L2, so the kernel never reaches
# HBM. This gate does not take that on trust - it MEASURES the same kernel twice, once below the L2 size and once
# above it, and requires the numbers to behave the way the explanation predicts:
#
#   working set < L2   -> a figure ABOVE the HBM peak is expected and is labelled cache-resident
#   working set > L2   -> the figure must fall BELOW the HBM peak; if it does not, one of the numbers is wrong and
#                         the gate fails rather than reporting an impossibility
#
# That second row is the real test. A single measurement can always be explained away; two points either agree
# with the L2 story or they do not.
#
# Exit 3 (never 0) without a GPU or without the bench binary.
set -u
cd "$(dirname "$0")/.."
BENCH=${OC_DP4A_BENCH:-/tmp/oc-q4k-build/q4k_dp4a_bench}
PEAK=273          # RTX 4060 HBM, datasheet figure, quoted so the comparison is checkable
L2MB=24
[ -x "$BENCH" ] || { echo "SKIP: no dp4a bench at $BENCH - build it with tests/build_q4k.sh"; exit 3; }
command -v nvidia-smi >/dev/null && nvidia-smi -L 2>/dev/null | grep -q . || { echo "SKIP: no GPU visible"; exit 3; }
export OC_VENDOR_DRIVER=1

rows=4096
run() {  # run <nb> -> prints the dp4a GB/s
    "$BENCH" "$rows" "$1" 2>/dev/null | awk '/dp4a/{for(i=1;i<=NF;i++) if($i=="GB/s") print $(i-1)}' | tail -1
}
ws() { python3 -c "print('%.1f' % ($rows*$1*144/1e6))"; }

nb_small=16 ; nb_large=64
ws_small=$(ws $nb_small); ws_large=$(ws $nb_large)
g_small=$(run $nb_small); g_large=$(run $nb_large)
[ -n "$g_small" ] && [ -n "$g_large" ] || { echo "FAIL: the bench produced no bandwidth figure"; exit 1; }

echo "  Q4_K decode (q8_1 + dp4a), rows=$rows, median of the bench's own iterations"
printf "    working set %-6s MB  (%s vs L2 %s MB)  ->  %s GB/s\n" "$ws_small" "below" "$L2MB" "$g_small"
printf "    working set %-6s MB  (%s vs L2 %s MB)  ->  %s GB/s\n" "$ws_large" "above" "$L2MB" "$g_large"
echo "    HBM datasheet peak: $PEAK GB/s"

fail=0
python3 - "$ws_small" "$L2MB" "$g_small" "$g_large" "$ws_large" "$PEAK" <<'PY' || fail=1
import sys
ws_s, l2, g_s, g_l, ws_l, peak = (float(x) for x in sys.argv[1:7])
ok = True
if ws_s <= l2:
    if g_s > peak:
        print("    PASS  %.1f GB/s at %.1f MB is ABOVE the %.0f GB/s peak, and the working set fits in L2 - "
              "the figure is cache-resident, not a discovery" % (g_s, ws_s, peak))
    else:
        print("    NOTE  small-set figure %.1f GB/s is below peak (%.0f); nothing to explain" % (g_s, peak))
else:
    print("    FAIL  the 'small' working set (%.1f MB) does not fit L2 (%.0f MB); the test is not testing" % (ws_s, l2))
    ok = False
if ws_l > l2:
    if g_l < peak:
        print("    PASS  %.1f GB/s at %.1f MB, a working set LARGER than L2: below the peak, as an HBM-bound "
              "kernel must be (%.0f%% of peak)" % (g_l, ws_l, 100.0 * g_l / peak))
    else:
        print("    FAIL  %.1f GB/s at %.1f MB with a working set larger than L2 (%.0f MB) claims MORE than the "
              "%.0f GB/s peak. One of these numbers is wrong." % (g_l, ws_l, l2, peak))
        ok = False
else:
    print("    FAIL  the 'large' working set (%.1f MB) fits L2, so it cannot test the HBM regime" % ws_l)
    ok = False
sys.exit(0 if ok else 1)
PY

[ "$fail" = 0 ] && { echo "PASS B4: the report explains its figures by measuring both regimes, and the HBM-bound point obeys the peak"; exit 0; }
echo "FAIL: the numbers do not support the explanation"; exit 1
