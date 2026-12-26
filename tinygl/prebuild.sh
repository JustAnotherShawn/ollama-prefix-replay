#!/bin/bash
# prepare both differential scheduler binaries for an independent Metal run
set -euo pipefail
here="$PWD"
top="$(cd "$1";pwd -P)"
lib="$(cd "$2";pwd -P)"
test -s "$lib/mlx.metallib"
mkdir -p native
ln -sfn "$lib" native/mlx_metal_v4
for mode in stock candidate;do
dir="$(mktemp -d "$PWD/native-build.XXXXXX")"
export GOMAXPROCS=2 GOWORK=off GOENV=off GOTELEMETRY=off GOPROXY=off GOTOOLCHAIN=local
export GOPATH="$dir/gohome" GOCACHE="$top/gocache" GOMODCACHE="$top/gomodcache" TMPDIR="$dir/tmp" HOME="$dir/home" CFFIXED_USER_HOME="$dir/home"
mkdir -p "$TMPDIR" "$HOME"
python3 -B model.py "$top" "$here" "$dir" "$mode"
python3 -B - "$dir" <<'PY'
import json,sys
from pathlib import Path as P
d=P(sys.argv[1]);p=d/'overlay.json';data=json.loads(p.read_text())
for k,v in data['Replace'].items():
 if k.endswith('/tiny_glimmer20858_test.go'):
  s=P(v).read_text()
  before='name := writeRippleDFlash2RunnerModel(t)'
  assert s.count(before)==1
  dest=d/'gpu_test.go'
  dest.write_text(s.replace(before,'''mlxtest.Run(t,func(t *mlxtest.T){
    if !mlx.GPUIsAvailable(){t.Fatal("GPU unavailable")}
    fmt.Println("BACKEND Metal variant",os.Getenv("VARIANT"))
  })
  '''+before))
  data['Replace'][k]=str(dest)
p.write_text(json.dumps(data))
PY
(cd "$top/ollama" && go test -p 2 -overlay="$dir/overlay.json" -c -o "$here/native/$mode.test" ./mlxrunner)
done
