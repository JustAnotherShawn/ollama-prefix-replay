#!/bin/bash
set -euo pipefail
here="$PWD"
top="$(cd "$1";pwd -P)"
mode="$2"
dir="$(mktemp -d "$PWD/run.XXXXXX")"
echo "$dir" > "$mode.temp"
export VARIANT="$mode" LONG20858="${LONG20858:-1}"
export GOMAXPROCS=2 GOWORK=off GOENV=off GOTELEMETRY=off GOPROXY=off GOTOOLCHAIN=local
export GOPATH="$dir/gohome" GOCACHE="$top/gocache" GOMODCACHE="$top/gomodcache" TMPDIR="$dir/tmp" HOME="$dir/home" CFFIXED_USER_HOME="$dir/home"
mkdir -p "$TMPDIR" "$HOME"
ln -s "$top/mlx_cpu" "$dir/mlx_cpu"
python3 -B model.py "$top" "$here" "$dir" "$mode"
(cd "$top/ollama" && go test -p 2 -overlay="$dir/overlay.json" -c -o "$dir/runner.test" ./mlxrunner)
cd "$dir"
export OLLAMA_LLM_LIBRARY=mlx_cpu OLLAMA_MODELS="$dir/models" VECLIB_MAXIMUM_THREADS=2
./runner.test -test.v -test.parallel 1 -test.run '^TestGlimmerReplay20858$' -test.timeout 12m >raw.log 2>&1 || { tail -16 raw.log;exit 1; }
grep -q '^PASS$' raw.log
grep -E '^(ROW|PASS)' raw.log >"$here/$mode.log"
