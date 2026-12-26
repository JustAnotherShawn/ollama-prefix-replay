#!/usr/bin/env bash
# macOS arm64. Uses a fresh working directory, local build caches and pinned sources.
# Install Go 1.26.12, CMake 3.31, Ninja and Xcode command line tools first.
set -euo pipefail
testfile="$(cd "$(dirname "$0")" && pwd)/reuse20858_test.go"
test -s "$testfile"
if [ "$#" -ne 1 ] || [ -e "$1" ]; then
  echo "Pass one new output directory, outside a Git checkout." >&2
  exit 2
fi
for tool in go cmake git ninja clang curl tar shasum; do command -v "$tool" >/dev/null; done
mkdir -p "$1"
cd "$1"
top="$PWD"
export GOMAXPROCS=3 GOWORK=off GOPATH="$top/go-home" GOCACHE="$top/gocache" GOMODCACHE="$top/gomodcache"
fetch_source() {
  local project="$1" ref="$2" output="$3" digest="$4"
  curl --fail --show-error --location --silent --retry 2 "https://codeload.github.com/$project/tar.gz/$ref" -o "$output.tar.gz"
  echo "$digest  $output.tar.gz" | shasum -a 256 --check
  mkdir "$output"
  tar xzf "$output.tar.gz" -C "$output" --strip-components 1
}
fetch_source ollama/ollama refs/tags/v0.40.25 ollama 33e9393f443f0fc3c0ce10441a4fe9b5988d61647266755dad2ff5abe6553e6d
fetch_source ml-explore/mlx "$(cat ollama/MLX_VERSION)" mlx 9bd823f0954ee58b08b982b6787b0d3b4ffd45d16e00e70c125f35d000466614
fetch_source ml-explore/mlx-c "$(cat ollama/MLX_C_VERSION)" mlx-c a68e9e5a81ef6444801d5b19523db6418dbe0e9900124902036859ce5ac494f6
for patchfile in "$top"/ollama/mlx/compat/mlx-c/*.patch; do
  (cd mlx-c && git apply "$patchfile")
done
cmake -G Ninja -S ollama/mlx -B build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE='-O1 -DNDEBUG' -DCMAKE_C_FLAGS_RELEASE='-O1 -DNDEBUG' \
  -DMLX_BUILD_METAL=OFF -DMLX_BUILD_CPU=ON -DMLX_BUILD_GGUF=OFF \
  -DFETCHCONTENT_SOURCE_DIR_MLX="$top/mlx" -DFETCHCONTENT_SOURCE_DIR_MLX-C="$top/mlx-c" \
  -DCMAKE_INSTALL_PREFIX="$top/local"
ninja -C build -j 4 mlxc
mkdir mlx_cpu
cp build/_deps/mlx-build/libmlx.dylib build/_deps/mlx-c-build/libmlxc.dylib mlx_cpu/
cp "$testfile" ollama/mlxrunner/cache/
(cd ollama && go test -c -o "$top/cache.test" ./mlxrunner/cache)
OLLAMA_LLM_LIBRARY=mlx_cpu ./cache.test -test.run '^Test(Reuse20858|RotatingKVCacheContinuationPrefillParity|RotatingKVCacheScheduledSnapshotParity)$' -test.count=2 -test.v | tee repeat.log
if grep -q -e '--- SKIP:' repeat.log; then echo "One or more tests were skipped" >&2; exit 1; fi
