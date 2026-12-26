#!/bin/bash
set -euo pipefail
here="$(cd "$(dirname "$0")";pwd -P)"
top="$(cd "${1:?Pass the path to the pinned v0.40.25 test build}";pwd -P)"
dir="$(mktemp -d "$PWD/test.XXXXXX")"
echo "Scratch $dir"
export GOMAXPROCS=2 GOWORK=off GOENV=off GOTELEMETRY=off GOPROXY=off GOTOOLCHAIN=local
export GOPATH="$dir/gohome" GOCACHE="$top/gocache" GOMODCACHE="$top/gomodcache" TMPDIR="$dir/tmp" HOME="$dir/home" CFFIXED_USER_HOME="$dir/home"
mkdir -p "$TMPDIR" "$HOME"
ln -s "$top/mlx_cpu" "$dir/mlx_cpu"
python3 - "$top" "$here" "$dir" <<'PY'
import json,sys,subprocess,shutil
from pathlib import Path as P
top,here,d=map(P,sys.argv[1:])
o=top/'ollama'
files=[s[6:] for s in (here/'cold-prefill.patch').read_text().splitlines() if s.startswith('--- a/')]
for f in files:
 assert f.startswith('mlxrunner/') and '..' not in P(f).parts
 (d/f).parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(o/f,d/f)
subprocess.run(['patch','-p1','-i',str(here/'cold-prefill.patch')],cwd=d,check=True)
r='mlxrunner/ripple_test.go'
# Set context size and both sliding attention windows for this mock model.
s=(o/r).read_text()
assert s.count('"max_position_embeddings": 64,')==1
s=s.replace('"sliding_window": 3,','"sliding_window": 2048,').replace('"sliding_window": 4,','"sliding_window": 2048,')
assert s.count('"sliding_window": 2048,')==2
(d/r).write_text(s.replace('"max_position_embeddings": 64,','"max_position_embeddings": 32768,'))
m={str(o/f):str(d/f) for f in files+[r]}
test='cold_prefill20858_test.go'
assert not (o/'mlxrunner'/test).exists()
m[str(o/'mlxrunner'/test)]=str(here/test)
(d/'overlay.json').write_text(json.dumps({'Replace':m}))
PY
(cd "$top/ollama" && go test -p 2 -overlay="$dir/overlay.json" -c -o "$dir/scheduler.test" ./mlxrunner)
cd "$dir"
export LONG20858="${LONG20858:-1}" OLLAMA_LLM_LIBRARY=mlx_cpu OLLAMA_MODELS="$dir/models" VECLIB_MAXIMUM_THREADS=2
./scheduler.test -test.v -test.parallel 1 -test.run '^Test(ColdPrefill20858.*|PrefillPlan|PrefixCacheAlignedPrefill.*|PrefixCacheRestoresLastFullPrefillBatch|AdmissionPrefersRestorablePrefillWidth|CheckpointAlignedPrefill)$' -test.timeout 5m >raw.log 2>&1 || { tail -45 raw.log; exit 1; }
grep -q '^PASS$' raw.log
bash "$here/filter.sh" raw.log | tee results.log
python3 -B "$here/verify.py" results.log
