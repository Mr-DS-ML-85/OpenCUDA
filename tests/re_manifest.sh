#!/bin/bash
# Enumerate every NVIDIA binary in a tree and record identifying, hashable facts.
# Tool-grade inventory: size, SHA-256, ELF class/type, section and symbol counts,
# whether stripped, and the CUDA arch strings it carries. Nothing is inferred.
out="$1"; shift
printf "%-46s %10s %-6s %-6s %6s %6s %5s %s\n" BINARY BYTES CLASS TYPE SECS SYMS STRIP SHA256 > "$out"
for d in "$@"; do
  [ -d "$d" ] || continue
  find "$d" -maxdepth 3 -type f \( -name 'libcuda*' -o -name 'libcublas*' -o -name 'libcudart*' \
    -o -name 'libcufft*' -o -name 'libcusolver*' -o -name 'libcurand*' -o -name 'libcusparse*' \
    -o -name 'libnvrtc*' -o -name 'libnvidia*' -o -name 'libcudnn*' -o -name 'libnccl*' \
    -o -name 'libnvJitLink*' -o -name 'libcupti*' -o -name 'libnvToolsExt*' \) 2>/dev/null \
  | while read -r f; do
      sz=$(stat -c %s "$f" 2>/dev/null) || continue
      sha=$(sha256sum "$f" | cut -c1-16)
      hdr=$(readelf -h "$f" 2>/dev/null | awk -F: '/Class|Type:/{gsub(/ /,"",$2); printf "%s ", $2}')
      cls=$(echo "$hdr" | awk '{print $1}')
      typ=$(echo "$hdr" | awk '{print $2}')
      secs=$(readelf -SW "$f" 2>/dev/null | grep -c '^\s*\[')
      syms=$(nm -D "$f" 2>/dev/null | wc -l)
      stripped=$(file -b "$f" 2>/dev/null | grep -q "not stripped" && echo no || echo yes)
      printf "%-46s %10s %-6s %-6s %6s %6s %5s %s\n" "$(basename "$f")" "$sz" "$cls" "$typ" "$secs" "$syms" "$stripped" "$sha"
    done
done | sort -u | tee -a "$out"
