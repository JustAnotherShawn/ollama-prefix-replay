#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OLLAMA_LLM_LIBRARY=mlx_metal_v4 LONG20858="${LONG20858:-1}" VECLIB_MAXIMUM_THREADS=2 GOMAXPROCS=2
out="$(mktemp -d "$PWD/metal-schedule.XXXXXX")"
echo "Results in $out"
for mode in stock candidate; do
 export VARIANT="$mode" OLLAMA_MODELS="$out/$mode-models"
 echo "Running synthetic $mode Glimmer + DFlash2"
 ./native/"$mode".test -test.v -test.parallel 1 -test.run '^TestGlimmerReplay20858$' -test.timeout 12m >"$out/$mode.raw" 2>&1 || { tail -16 "$out/$mode.raw";exit 1; }
 grep -q '^PASS$' "$out/$mode.raw"
 grep -q '^BACKEND Metal' "$out/$mode.raw"
 grep -E '^(ROW|PASS|BACKEND)' "$out/$mode.raw" > "$out/$mode.log"
 grep -c '^ROW' "$out/$mode.log"
done
echo "Done. Both scheduler runs complete."
