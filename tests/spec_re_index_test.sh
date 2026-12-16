#!/usr/bin/env bash
# R13: every RE finding is documented in spec/re/ and indexed there.
#
# Checks: every spec/re/*.md is listed in spec/re/README.md, and every one carries a Method section and an
# Evidence section. Those two sections are what separate a measurement from a story.
set -uo pipefail
cd "$(dirname "$0")/.."
fail=0
for f in spec/re/*.md; do
    base=$(basename "$f")
    [ "$base" = "README.md" ] && continue
    if ! grep -q "$base" spec/re/README.md; then
        echo "  FAIL $f is not listed in spec/re/README.md"; fail=1
    fi
    grep -qiE '^## (Method|How)' "$f" || { echo "  FAIL $f has no Method section"; fail=1; }
    grep -qiE '^## (Evidence|Result|Population check)' "$f" || { echo "  FAIL $f has no Evidence section"; fail=1; }
done
[ $fail -eq 0 ] && echo "PASS: every spec/re document is indexed and states its method and its evidence"
exit $fail
