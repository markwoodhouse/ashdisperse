#!/usr/bin/env bash
# Remove the Python bytecode and numba caches so the next run compiles cleanly.
#   - __pycache__ next to the sources (.pyc and numba's .nbi/.nbc files)
#   - .pytest_cache (pytest, and the tests' bounds-checked numba cache)
#   - $NUMBA_CACHE_DIR, if set
# Run from anywhere; restart any notebook kernel that has ashdisperse imported.
set -euo pipefail
cd "$(dirname "$0")"

find ashdisperse tests -name __pycache__ -type d -prune -exec rm -rf {} +
rm -rf .pytest_cache
if [ -n "${NUMBA_CACHE_DIR:-}" ]; then
    rm -rf "$NUMBA_CACHE_DIR"
fi
echo "Caches cleared; the next import of ashdisperse recompiles (a minute or two)."
