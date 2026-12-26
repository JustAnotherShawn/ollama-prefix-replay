#!/bin/bash
set -eu
here=$PWD
top="$(cd "$1" && pwd)"
export GOPATH="$here/gopath" GOCACHE="$top/gocache" GOMODCACHE="$top/gomodcache" GOENV=off GOWORK=off GOTELEMETRY=off GOMAXPROCS=3 TMPDIR="$here/tmp"
mkdir -p "$TMPDIR"
ln -sfn "$top/mlx_cpu" mlx_cpu
python3 - "$top" <<'PY'
import sys,json
from pathlib import Path
d=Path(sys.argv[1])/'ollama/mlxrunner/model/glimmer'
overlay={str(d/k.name):str(k.resolve()) for k in Path('src').glob('*.go')}
for k in ['decision20858_test.go','project20858_test.go','width20858_test.go']:
 if (d/k).exists():overlay[str(d/k)]=''
Path("overlay.json").write_text(json.dumps({"Replace":overlay}))
PY
cd "$top/ollama"
go test -c -overlay "$here/overlay.json" -o "$here/context.test" ./mlxrunner/model/glimmer
