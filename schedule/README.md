# Preserve cold prefill widths across Glimmer restores

Experimental patch for Ollama v0.40.25. Tested on Apple M5 with the isolated MLX CPU build, synthetic Ripple and DFlash2. The proposed production change opts Glimmer into a fixed prefill schedule. The differential test opts a tiny target into the same policy using a wrapper. No model download is needed once the CPU build is available.

## Results

At 23,244 input tokens with a nine-token budget, the target processed the cold prompt in eleven 2,048-row calls and a final 715-row prefill. The first verification call processed eight rows. DFlash2 made eight selector calls. Each trace covers 45 target readout rows of 19 unmasked scores, including draft verification and extra runner work. The first row also changed on its own.

| History | Original reuse | Original first scores vs cold | Candidate reuse | Candidate scores vs cold |
|---|---:|---|---:|---|
| Cold | 0 | Reference | 0 | Exact |
| After donor sharing 149 | 149 | Different | 0 | Exact |
| Reopened disk checkpoint | 23,240 | Different | 23,243 | Exact |
| Exact live repeat after cold | 0 following warning | Exact | 23,243 | Exact |

The three original score traces for cold, donor and disk differ. Every one of these runs produced the same nine characters, mmmmmmkkk. This is a score-level reproduction with real scheduler and draft calls. It does not establish a change in generated text, document accuracy, a Metal cause or behaviour on the reporter's model. The donor is a 153-token synthetic text request. There are no images or JSON constraints.

The original live repeat in this fixture logged a failed restore at 23,240 and fell back to zero. This differs from a successful four-position live restore. The physical disk test actually restored 23,240. Its test driver deliberately saves the selected snapshot through the production checkpoint writer, closes the checkpoint store, then reopens it with a separate runner in the same process and executes the remaining request. It bypasses automated persistence timing and checkpoint selection for writing. No independent server restart is involved.

## Policy and trade-offs

The patch tags each planned batch width using the existing trie mechanisms, restores only completed boundaries and requests a snapshot immediately before the final prompt token. A partial hit with incompatible widths loses reuse. A changed tail can require recomputing nearly a whole batch. The extra snapshot can cost memory. No speed or memory result is inferred. Draft caches that need one token of lookahead retain the original policy. The DFlash2 fixture uses zero lookahead even though it proposes up to seven tokens. A guard test checks the fallback.

Candidate enablement is by a new method on the Glimmer type in cold-prefill.patch. The tiny fixture uses a prebuilt slot and repeats the policy lookup after applying the observer. Target scores are materialized as float32 before sampling and compared byte for byte. This synchronization makes these runs unsuitable for benchmarking. The included test overlay extends only the mock model's declared context to 32,768 and sets its two sliding-window settings to 2,048. It leaves the model source tree untouched. Original and candidate methods use the same binary with the marker absent or present. The ordinary alignment path remains covered by six upstream tests.

## Reproduce

Run the offline summary checker with Python 3 from this directory.

```sh
python3 -B verify.py
```

To repeat the CPU trial, put Go 1.26.12 on PATH and supply the existing test build with ollama, mlx_cpu, gomodcache and gocache. The build script works from a scratch folder and applies the patch only to temporary copies through a Go overlay. Keep raw.log private as it can include local paths. Only results.log is filtered. A quicker test omits the longest case.

```sh
bash run.sh /absolute/path/to/test-build
LONG20858=0 bash run.sh /absolute/path/to/test-build
```

The Go test checks the cold reference and candidate directly. The Python checker additionally expects the specific original CPU differences captured here. A backend where original scores already match will fail that reproduction check. The score digests cover all target readouts and the first field records equality of the first 19 scores separately. The two disk passes indicate initial capture and actual reopened restore. Each step 1 in a CASE row is an exact follow-up to step 0.

Assisted by OpenAI Codex
