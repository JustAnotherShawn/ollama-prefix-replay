#!/bin/bash
# Run from the glimmer directory. The optional second path is the matching Metal v4 library folder.
set -euo pipefail
export GOMAXPROCS=3 FIXTURE=vision WEIGHTS="$PWD/weights" SCORES=readout
test -s "$WEIGHTS/vision.f32"
test -s "$WEIGHTS/head.safetensors"
export OUT="$(mktemp -d "$PWD/replay.XXXXXX")"
echo "$OUT"
bash build.sh "$1"
export OLLAMA_LLM_LIBRARY=mlx_cpu
unset REQUIRE_METAL
if [ -n "${2:-}" ];then
 lib="$(cd "$2";pwd -P)"
 test -s "$lib/mlx.metallib" && test -s "$lib/libmlxc.dylib" || exit 1
 ln -sfn "$lib" mlx_metal_v4
 export REQUIRE_METAL=1 OLLAMA_LLM_LIBRARY=mlx_metal_v4
fi
./context.test -test.v -test.run '^TestHistories20858$' -test.timeout 45m 2>&1 | tee "$OUT/run.log"
grep -q '^--- PASS: TestHistories20858' "$OUT/run.log"
if [ "${SMOKE:-}" = 1 ];then exit 0;fi
./context.test -test.v -test.run '^TestHistoryHead20858$' -test.timeout 10m 2>&1 | tee "$OUT/head.log"
grep -q '^--- PASS: TestHistoryHead20858' "$OUT/head.log"
python3 -B summarize.py "$OUT" "$WEIGHTS" "$OUT/results"
