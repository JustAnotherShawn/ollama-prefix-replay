# Reproduction guide

The evidence check needs Python 3.10+ and the standard library only. From the repository root, run the following command with assertions enabled.

```sh
python3 -B verify.py
```

It checks run counts, cache offsets, proposal activity, reference digests, score changes and the candidate results. The verifier expects the particular recorded observations. Replaying on a different backend may yield different winners or digests. The raw logits, model weights and executables are excluded.

## Candidate change

The source base is Ollama v0.40.25, MLX commit 30cf178bb981dfe50d6a24ac9def412f16c1bce2. Run the following in a fresh checkout if inspecting the change manually. The automated comparisons instead apply it to temporary source copies with Go overlays. Leave the stock checkout untouched for those tests.

```sh
git apply --check /absolute/path/to/cold-prefill.patch
```

The test machine was an Apple M5 running macOS 27.0. Tools included Xcode command-line tools, Go 1.26.12, CMake 3.31, Ninja, Python 3.12, NumPy 2.5.5 and tokenizers 0.22.2. The Apple Silicon Metal tests used Ollama's matching mlx_metal_v4 payload. The SHA-256 values of libmlx.dylib and mlx.metallib respectively were

```
11be423e37ad7724f8231da6f3b9ebf30e15bc07f5da989e138bf9d6f1740a6f
26e3167edd00f739a4a691574f119412b73a4b40b2da8a159b157ebeec93fa09
```

## Small runner without a model download

Use a prepared build directory containing ollama, mlx_cpu, gomodcache and gocache. The optional controls script fetches pinned source archives and builds the CPU libraries in a new directory. Normal Go dependency downloads require network access during preparation. The isolated test scripts use cached dependencies. If starting from a new build, populate its runner cache first.

```sh
export TOP=/absolute/path/to/new-build
bash controls/reproduce-cpu.sh "$TOP"
(cd "$TOP/ollama" && GOMODCACHE="$TOP/gomodcache" GOCACHE="$TOP/gocache" go test -c -o "$TOP/runner.test" ./mlxrunner)
(cd tinygl && bash run.sh "$TOP" stock && bash run.sh "$TOP" candidate)
```

The tinygl model generator adapts the shape and token definitions in the upstream Ripple fixture to load MuseGlimmerForConditionalGeneration through the Glimmer model factory and DFlash2DraftModel through the draft factory. It sets a small synthetic vocabulary, BF16 weights and the longer windows. The readout observer records the forward widths, logits, selected text and actual cache counts. No actual document input or schema is used in these tests.

Use the complete matching Metal library directory containing libmlxc.dylib, libmlx.dylib and mlx.metallib. Run these commands in a session with an actual Metal device. There is a GPU guard and no silent CPU fallback.

```sh
export LIB=/absolute/path/to/mlx_metal_v4
(cd tinygl && bash prebuild.sh "$TOP" "$LIB" && bash compare-metal.sh)
```

LONG20858=0 omits the 23,244 case for a shorter run. The scheduler and diagnostic subfolders give separate CPU controls using the original small Ripple implementation. The optional extra backend probe can be compiled with clang -fobjc-arc device.m -framework Foundation -framework Metal -o device.

## Full 52-layer decoder

Use an independent fresh copy of the glimmer folder, local original Glimmer 1.5 30B BF16 Safetensors, their index, config and tokenizer, and at least 60 GB of working space. The converter copies tensors into per-layer files. No original file is edited. The synthetic embedded input used here has SHA-256 1e4605f3202fd2e1fe2faed10dec257d442b2b174e2acf2b11b85417bdf21c13 for vision.f32.

```sh
cd glimmer
export N=/absolute/path/to/original-weights
python3 -B all_layers.py
python3 -B inputs.py
python3 -B vision_extract.py
python3 -B visionprobe.py
python3 -B make_input.py
bash full-replay.sh "$TOP" "$LIB"
bash full-replay.sh "$TOP"
```

Each full run uses the existing layer implementation and a separate unembedding stage. All branches use the same pinned, original decoder code. This test compares explicit cache and verification schedules. The patch itself is exercised in the tiny runner, where the scheduler selects the plan. SMOKE=1 limits the decoder to four layers and does not run unembedding. For the recorded study the full commands ran in stages. The consolidated driver was also exercised in four-layer CPU mode. Use a scratch copy for all live runs. Keep raw logs local because paths can appear in them.

## Reading the records

* Cold is a 2,048-row batch followed by 238 prefill rows. Warm reuses 149, then processes 2,048 and 89. Both finish prefill at 2,286.
* Live continues directly into an eight-row verification call. Seed restores immediately before the seed. Four restores with four positions left, then reruns three rows before the same seed. Codec passes the seed snapshot through SnapshotData and RestoreData in memory. The suffix 1 or 8 indicates the final decoder width. Fixed uses a single-row output head on the same wide decoder result.
* Each score digest covers all 202,048 FP32 scores for the first result. The score margins are in native model output units. No sampling or grammar was applied. The value in recorded is the following token in the constructed input sequence.
* The six-page OCR client is independent. See fixture/README.md. It contacts a local server only on the explicit send command. The archived tests used offline mocks. Use the same held-out truth to score both runs.

Assisted by OpenAI Codex
