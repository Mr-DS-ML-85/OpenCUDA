#!/usr/bin/env bash
# Populate .cache/vendor-cubins/ with the vendor cubins the hardware gates measure.
#
# They are NOT committed: they are NVIDIA's bytes, and this project keeps its clean-room discipline by deriving
# everything from artefacts already on the machine rather than by redistributing them. What IS committed is the
# method (tests/fatbin_extract.py) and the hashes the notes are pinned to.
#
# THREE WAYS IN, tried in this order:
#   1 OC_CUBIN_SRC=<dir>   copy *.bin from a directory you already extracted (e.g. on the CUDA 11.4 box)
#   2 OC_VENDOR_LIB=<so>   extract from that library
#   3 the usual library     locations, extracted with the same tool
#
# MEASURED LIMIT, not a bug: CUDA 13 libraries (libcublas.so.13.2.1.1, libcublasLt.so.13.2.1.1) contain a fatbin
# but ZERO uncompressed cubins - scanning them finds one ELF, the host object, with e_machine 62, and no EM_CUDA
# image at all. Their cubins are stored compressed, which this extractor does not decompress. Extraction therefore
# works on older toolkits (11.x, 12.x with uncompressed images) and yields nothing here, and the script says so
# instead of pretending.
#
# Exit 2 without a source, exit 1 if a source was named but produced nothing: a refusal, never a silent pass.
set -u
cd "$(dirname "$0")/.."

OUT=${OC_CUBIN_CACHE:-.cache/vendor-cubins}
mkdir -p "$OUT"

if [ -n "${OC_CUBIN_SRC:-}" ]; then
    [ -d "$OC_CUBIN_SRC" ] || { echo "SKIP: OC_CUBIN_SRC=$OC_CUBIN_SRC is not a directory"; exit 2; }
    n=0
    for f in "$OC_CUBIN_SRC"/*.bin; do [ -f "$f" ] && { cp -f "$f" "$OUT/"; n=$((n+1)); }; done
    [ "$n" -gt 0 ] || { echo "FAIL: no *.bin in $OC_CUBIN_SRC"; exit 1; }
    echo "copied $n cubins from $OC_CUBIN_SRC to $OUT"
    exit 0
fi

candidates=${OC_VENDOR_LIB:-}
for c in /usr/lib/x86_64-linux-gnu/libcublas.so.13 /usr/lib/x86_64-linux-gnu/libcublas.so.12 \
         /usr/local/cuda/lib64/libcublas.so.13 /usr/local/cuda/lib64/libcublas.so.12 \
         /usr/local/cuda/lib64/libcublas.so; do
    candidates="$candidates $c"
done
for c in /usr/lib/x86_64-linux-gnu/libcublas.so* /usr/local/cuda/lib64/libcublas.so*; do
    [ -e "$c" ] && candidates="$candidates $c"
done

tried=""
for lib in $candidates; do
    [ -f "$lib" ] || continue
    case " $tried " in *" $lib "*) continue;; esac
    tried="$tried $lib"
    echo "trying $lib"
    python3 tests/fatbin_extract.py "$lib" "$OUT" 2>&1 | tail -1
    n=$(ls "$OUT"/*.bin 2>/dev/null | wc -l)
    if [ "$n" -gt 0 ]; then echo "wrote $n cubins to $OUT"; exit 0; fi
done

[ -n "$tried" ] || { echo "SKIP: no libcublas found. Set OC_CUBIN_SRC=<dir of extracted *.bin> or OC_VENDOR_LIB=<so>"; exit 2; }
cat <<'MSG'
SKIP: every library tried contains no uncompressed cubin.

  This is the measured behaviour of CUDA 13: its libraries hold a fatbin whose cubin payloads are compressed, so
  a scan finds the host ELF (e_machine 62) and no EM_CUDA image. Extract on a machine with an older toolkit
  (CUDA 11.x, or a 12.x library with uncompressed images) and copy the result in:

      OC_CUBIN_SRC=/path/to/cubins bash tests/fetch_vendor_cubins.sh

  The hardware gates that need these images will SKIP with exit 3 until then. A skip is not a pass.
MSG
exit 2
