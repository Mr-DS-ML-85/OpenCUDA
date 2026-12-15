#!/bin/sh
# Asserts libocblas exports every libcublasLt symbol the vendor does.
#
# The reference is the mechanically-measured inventory in spec/re/libcublaslt-full.txt, so this runs
# with no CUDA installation present. A missing symbol here is a drop-in break: an application that
# imports cublasLtSSSMatmulAlgoCheck would fail to load, not fail at call time.
set -e
cd "$(dirname "$0")/.."
SO=${1:-/tmp/oc-blas-build/libocblas.so}
REF=spec/re/libcublaslt-full.txt
[ -f "$SO" ] || { echo "FAIL: $SO not built"; exit 1; }

nm -D --defined-only "$SO" | awk '$2=="T"{print $3}' | grep "^cublasLt" | sed 's/@@.*//' \
  | LC_ALL=C sort -u > /tmp/surf_ours.txt
awk '/^# /{sub(/^# /,""); if ($1 ~ /^cublasLt/) print $1}' "$REF" \
  | LC_ALL=C sort -u > /tmp/surf_ref.txt

ours=$(wc -l < /tmp/surf_ours.txt)
ref=$(wc -l < /tmp/surf_ref.txt)
missing=$(LC_ALL=C comm -23 /tmp/surf_ref.txt /tmp/surf_ours.txt | wc -l)
echo "vendor reference: $ref   ours: $ours   missing: $missing"
if [ "$missing" -ne 0 ]; then
    echo "MISSING:"; LC_ALL=C comm -23 /tmp/surf_ref.txt /tmp/surf_ours.txt
    exit 1
fi
echo "PASS: complete libcublasLt surface"
