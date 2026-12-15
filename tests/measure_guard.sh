#!/bin/sh
# Run a benchmark and RECORD the GPU conditions alongside the result.
#
# Three separate measurement errors this session came from the same thing: timing a kernel while an
# unrelated process held the card at 100%. A number without its conditions is not a measurement, so this
# wrapper prints utilisation and the competing processes before and after, and refuses to call the run
# clean if the card was busy.
#
#   tests/measure_guard.sh /tmp/ocblas_bench 1024 50
set -e
util() { nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader 2>/dev/null | tr -dc '0-9'; }
busy() { nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | wc -l; }
U0=$(util); B0=$(busy)
echo "== conditions: ${U0}% utilisation, ${B0} compute apps =="
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | sed 's/^/   app: /'
"$@"
U1=$(util); B1=$(busy)
echo "== after: ${U1}% utilisation, ${B1} compute apps =="
if [ "${U0:-100}" -gt 10 ] || [ "${U1:-100}" -gt 10 ]; then
    echo "WARNING: the card was NOT idle - these numbers are not a clean measurement."
    exit 2
fi
echo "clean measurement"
