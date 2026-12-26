# Glimmer prefix reuse on Apple Silicon

Candidate patch and reproduction for [Ollama issue 20858](https://github.com/ollama/ollama/issues/20858) · 26 December 2026

**A different prefill boundary changed the winning token on Metal.** Restoring the checkpoint immediately before the final prompt token preserved all 202,048 scores in the tested 30B replay. Separately, an experimental scheduling patch kept the complete score trace consistent on both CPU and Metal in a small Glimmer runner with real DFlash2 calls. The original six-page extraction failure remains unverified.

Start with [cold-prefill.patch](cold-prefill.patch) and the [reproduction steps](REPRODUCE.md). Apply the patch once to a clean Ollama v0.40.25 tree. The copies in schedule and diagnose are identical standalone test inputs. The patch leaves MLX kernels, precision, sampling and model weights unchanged.

## A different next token on the full decoder

On an Apple M5 we held the input embeddings, weights, final position, head width and seven causal followers constant. A 2,287-position synthetic statement passed through all 52 Glimmer 1.5 30B BF16 decoder layers, final normalization and vocabulary projection. The saved prefix of 149 positions came from inside a 2,048-row computation. The two histories have different prefill groupings. Each row below describes the same final input followed by seven fixed rows. Only the first row is scored.

| History | Metal | CPU |
|---|---:|---:|
| Cold, before any reuse | 003 | 003 |
| After 149 positions reused, live calculation | 001 | 003 |
| Same 149 history, restore four positions from the end | 003 | 004 |
| Same 149 history, restore one position from the end | 001 | 003 |

On Metal, replaying the three extra prefill positions changed **201,317 of 202,048** scores relative to that live 149 history. On CPU the count was **198,963**. Replaying only the final prompt token with the same verification width restored each live result byte for byte on both backends. The pre-seed control also matched the cold history when the snapshot came from that history. Passing the snapshot through the in-memory codec at the same offset and width produced identical scores. These checks separate a change in calculation order from a serialization error in this example.

The actual next piece in the synthetic text was 005. None of the winners above matched it. The conclusion is about consistency. Forcing the cold schedule could remove a better answer from a particular warm grouping.

The fixed followers model the shape of a verification call. They were supplied from the synthetic sequence. In the separate one-row control on Metal, replaying the three extra positions still flipped 001 to 003. Speculation is therefore unnecessary for this example. There is also a separate width effect. The same saved warm state gave 177,553 changed Metal scores between one and eight rows, while the winner stayed 001.

Read [Metal scores](evidence/metal/decoder/scores.csv), [paired comparisons](evidence/metal/decoder/pairs.csv), [layer changes](evidence/metal/decoder/layers.csv) and the corresponding [CPU comparisons](evidence/cpu/decoder/pairs.csv). The case was selected because earlier CPU experiments found a narrow decision there. It gives no failure rate.

## Testing the patch in the scheduler

The second test loads a tiny generated BF16 Glimmer graph with a 19-entry vocabulary and a real DFlash2 draft through the Ollama runner. Stock and candidate are distinct builds. The fixture uses three Glimmer layers, two draft layers, 2,048-position windows, a 32,768 context limit, a nine-token output budget and temperature zero. Model weights and text are artificial. Both builds use the same inputs and score observer.

At 23,244 prompt positions the first verification call used eight rows in both builds. All reported reuse counts below are measured. The last prompt token belongs to decode.

| Input history | Stock reused | Candidate reused | What the candidate evaluated |
|---|---:|---:|---|
| Cold | 0 | 0 | 11 batches of 2,048 plus 715 |
| After a donor sharing 149 tokens | 149 | 0 | Same prefill as cold |
| Exact repeat in memory | 0 after a restore warning | 23,243 | No prefill |
| Disk checkpoint reopened on another runner | 23,240 | 23,243 | No prefill |

The stock disk path processed three rows before the seed. The stock donor path ended prefill with 566 rows. Stock produced two distinct complete score traces on Metal and three on CPU. On Metal the first 19 scores agreed across these histories and the donor trace changed later. The live and disk candidate repeats matched cold on all recorded scores. **The tiny model emitted the same text in the matched histories even when stock scores differed.**

Across 197, 2,287, 2,340 and 23,244 positions, all 31 candidate targets on each backend matched that backend's corresponding stock cold scores and generated text, with comparisons grouped by length and draft mode. This count includes the cold controls. Shorter cases also used the logprobs path to park drafting. We observed one-row verification there and no selector calls. The nine-token active cases began at width eight. Logprobs changes other runner work and is a diagnostic only.

These are actual saved and reopened disk records. The test chooses a checkpoint for the writer, closes the store and opens it with a new runner in the same process. It does not test automatic checkpoint selection, server restarts, HTTP, or disk eviction. The synchronizing observer makes throughput comparisons inappropriate.

Read the [Metal stock](evidence/metal/runner/stock.log) and [candidate](evidence/metal/runner/candidate.log) records together with the adjacent events files. Step 0 is the target after a cold start or donor, step 1 is its live repeat and step 2 is a new runner loading the selected checkpoint. The first digest covers the first 19 raw target scores. The second covers all observed target readouts including verification work. Logits are captured before sampling. The matching [CPU controls](evidence/cpu/runner/candidate.log) and [independent Ripple fixture](schedule/README.md) are included.

## Why the change helps

1. Define batch boundaries from the full prompt before looking for a cache match. Preserve the ordinary cold 2,048-row chunks, including existing media constraints.
2. Reuse the runner's width tags and completed-batch restore rules. A partial prefix from an incompatible schedule can be recomputed.
3. Request an additional snapshot at N−1 so an exact repeat can begin with the final prompt token. The policy opts in Glimmer only, with zero cache lookahead. The seven proposed DFlash2 tokens do not require seven positions of cache lookahead.

The live restore warning is a second observation. In the [instrumented Ripple run](diagnose/README.md) at 2,340 positions, some target caches recovered to 2,336 while the drafts were at 2,339. One draft cache could not rewind the extra three positions. The runner dropped the caches. The candidate recovered them together at 2,339. The tiny Glimmer runs logged ten stock restore failures on each backend and zero with the candidate. The original reporter's occasional warning may have another cause.

## Trade-offs and outstanding test

The extra snapshot can cost memory and disk space. Rejecting a partial hit can increase prefill work. In earlier synthetic scheduling controls, changing the fourth-last token at length 23,244 cost 712 extra prefill positions compared with stock and a one-token extension cost 716 extra. Measure those costs on realistic workloads before rollout. Neither the patch nor the tests guarantee deterministic execution under arbitrary request batching, backend variation or draft decisions.

The full-size decoder replay uses synthetic visual features from six 112 × 112 grids prepared with the original vision weights and a separate NumPy implementation. The small scheduler test uses generated text and weights. Neither ran the reporter's specific Ollama artifact, M3 Ultra, six real pages or schema-constrained extraction. The two tests answer different questions and must be read separately. The [six-page synthetic fixture](fixture/README.md) supplies a next test and an automatic row checker. Its generator and scoring controls were checked offline. No model extraction result is claimed for it.

For the reporter's data, repeat cold, 149-prefix, exact in-memory and reopened disk cases with the same prompt, images, schema and settings under both builds. Log actual reuse, warnings, the first differing score and expected versus returned records. Compare document-level accuracy as well as consistency. The reporter's own proposed synthetic reproduction would be the most useful independent check.

Assisted by OpenAI Codex
