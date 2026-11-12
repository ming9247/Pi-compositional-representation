#!/usr/bin/env bash
set -euo pipefail
ROOT="${1:-/home/RakSol/pi}"
python3 -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]+'/code_bundle.zip').extractall(sys.argv[1]); print('extracted')" "$ROOT"
echo "--- top ---"
ls -la "$ROOT"
echo "--- pi ---"; ls "$ROOT/pi" 2>&1 | head
echo "--- scripts ---"; ls "$ROOT/scripts" 2>&1 | head
echo "--- deploy ---"; ls "$ROOT/deploy" 2>&1 | head
