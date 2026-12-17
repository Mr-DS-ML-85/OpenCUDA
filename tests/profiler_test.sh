#!/usr/bin/env bash
# Gate B4: a bandwidth report that EXPLAINS its own numbers, on a DEVICE clock, with a PAIRED comparison.
#
# Three limits this gate used to carry in its own text, all closed here:
#
#  1. "the timing is this runtime's HOST wall clock, not a device timer."  ocrt now records a cuEvent pair in the
#     stream (libocblas/ocrt.h: oc_ev_*). This gate REFUSES a host-clock reading: if the driver supplies no event
#     entry points it exits 3 rather than reporting host time as if it were device time.
#  2. "the HBM-bound figure moves between runs (151-248 GB/s), so a band is reported."  The movement was the
#     EXPERIMENT's fault, not the card's: the two working-set sizes were measured in separate processes, so a single
#     hiccup landed on one side of a comparison and became a 12 % difference. Both sizes are now measured in ONE
#     process, alternating round by round, and the quantity reported is the RATIO between the two regimes.
#  3. the first round is a warm-up (cold clocks). It is discarded and SAID to be discarded, rather than averaged
#     into the result and quietly making it worse.
#
# The physics the report must survive: cache-resident when the working set fits L2, HBM-bound when it does not, and
# no figure above the HBM peak in the HBM-bound regime.
#
# Exit 3 (never 0) without a GPU, or without the bench binary, or without a device clock.
set -u
cd "$(dirname "$0")/.."
BENCH=${OC_DP4A_BENCH:-/tmp/oc-q4k-build/q4k_dp4a_bench}
PEAK=273          # RTX 4060 HBM, datasheet figure, quoted so the comparison is checkable
L2MB=24
[ -x "$BENCH" ] || { echo "SKIP: no dp4a bench at $BENCH - build it with tests/build_q4k.sh"; exit 3; }
command -v nvidia-smi >/dev/null && nvidia-smi -L 2>/dev/null | grep -q . || { echo "SKIP: no GPU visible"; exit 3; }
export OC_VENDOR_DRIVER=1

rows=4096
nb_small=16 ; nb_large=64
ws_small=$(python3 -c "print('%.1f' % ($rows*$nb_small*144/1e6))")
ws_large=$(python3 -c "print('%.1f' % ($rows*$nb_large*144/1e6))")

out=$("$BENCH" "$rows" "$nb_small" --pair "$nb_large" 2>/dev/null)
echo "$out" | grep -q "DEVICE clock" || { echo "SKIP: no device clock (driver has no event entry points)"; exit 3; }
echo "  Q4_K decode (q8_1 + dp4a), rows=$rows, 5 paired rounds x 10 iterations, device clock"
echo "$out" | grep "^  pair " | nl -w4 -s'  ' | sed 's/^/  round/'

# round 1 is a warm-up: cold clocks, and it is always the round that disagrees
echo "$out" | grep "^  pair " | tail -n +2 | awk '{print $2, $4, $7}' > /tmp/oc_prof_pairs.txt
n=$(wc -l < /tmp/oc_prof_pairs.txt)
[ "$n" -ge 3 ] || { echo "FAIL: only $n usable paired rounds"; exit 1; }

python3 - "$n" "$ws_small" "$L2MB" "$ws_large" "$PEAK" <<'PY'
import sys
n, ws_s, l2, ws_l, peak = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
rows = [l.split() for l in open('/tmp/oc_prof_pairs.txt') if l.strip()]
small = sorted(float(r[0]) for r in rows)
large = sorted(float(r[1]) for r in rows)
ratio = sorted(float(r[2]) for r in rows)
med = lambda v: v[len(v) // 2]
sp = lambda v: 100.0 * (max(v) - min(v)) / max(v)
ok = True
print("    %d paired rounds after discarding the warm-up" % n)
print("    working set %-5s MB (fits L2 %s MB)     median %6.1f GB/s  spread %.2f%%" % (ws_s, l2, med(small), sp(small)))
print("    working set %-5s MB (exceeds L2 %s MB)  median %6.1f GB/s  spread %.2f%%" % (ws_l, l2, med(large), sp(large)))
print("    ratio per round %s  median %.3f  spread %.2f%%" % (' '.join('%.3f' % r for r in ratio), med(ratio), sp(ratio)))
# A ROBUST stability statistic, because max-min is not one: across six gate runs the max-min spread of the same
# ratio was 0.5 % to 8.7 % while its MAD stayed inside 1.1 %. max-min is the distance between the two luckiest and
# unluckiest single samples; the median and the MAD are what the ratio is. Measured MAD over six runs:
# 0.16 / 0.20 / 0.30 / 0.20 / 1.07 / 0.13 %, so the threshold below is 2 % - just above the worst measured.
import statistics as st
m = st.median(ratio)
mad = st.median([abs(r - m) for r in ratio])
madp = 100.0 * mad / m
print("    ratio median %.3f, MAD %.2f%% (spread max-min %.1f%% is reported, not asserted: it is two outliers, "
      "not a stability measure)" % (m, madp, sp(ratio)))
if madp > 2.0:
    print("    FAIL  the paired ratio's MAD is %.1f%%, above the 2%% the six-run measurement supports: these are "
          "not stable enough to conclude from" % madp); ok = False
else:
    print("    PASS  the paired ratio holds to %.2f%% (MAD): the two regimes are distinguishable, not noise" % madp)
if ws_s <= l2 and med(small) > peak:
    print("    PASS  %.1f GB/s at %.1f MB is ABOVE the %.0f GB/s peak while the working set fits L2 - "
          "cache-resident, NOT a discovery" % (med(small), ws_s, peak))
elif ws_s <= l2:
    print("    NOTE  small-set figure %.1f GB/s is below the peak; nothing to explain" % med(small))
else:
    print("    FAIL  the 'small' working set does not fit L2, so the test is not testing"); ok = False
if ws_l > l2 and med(large) < peak:
    print("    PASS  %.1f GB/s at %.1f MB (larger than L2) is below the peak, as an HBM-bound kernel must be "
          "(%.0f%% of peak)" % (med(large), ws_l, 100.0 * med(large) / peak))
elif ws_l > l2:
    print("    FAIL  %.1f GB/s exceeds the %.0f GB/s peak with a working set larger than L2 - one of these numbers "
          "is wrong" % (med(large), peak)); ok = False
else:
    print("    FAIL  the 'large' working set fits L2, so it cannot test the HBM regime"); ok = False
sys.exit(0 if ok else 1)
PY
rc=$?
[ $rc = 0 ] && { echo "PASS B4: explained across two regimes, device clock, paired, warm-up discarded and said so"; exit 0; }
echo "FAIL B4"; exit 1
