#!/usr/bin/env bash
# R11: every tracked file is documented and reproducible. Fails if docs/REPRODUCIBILITY.md has gone stale.
set -uo pipefail
cd "$(dirname "$0")/.."
python3 tests/gen_reproducibility_doc.py --check
