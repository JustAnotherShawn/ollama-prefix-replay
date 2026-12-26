# Ollama prefix replay

**Replaying three extra prompt positions changed the next token from `001` to `003` on an Apple M5.** We saw this in a synthetic Glimmer 1.5 30B BF16 decoder replay on Metal. Restoring the same history immediately before the last prompt token matched all 202,048 original scores.

[Candidate patch](cold-prefill.patch) · [Detailed results](RESULTS.md) · [Reproduction guide](REPRODUCE.md) · [Ollama issue #20858](https://github.com/ollama/ollama/issues/20858)

## What changed

Thanks to [@fredfosnacht-cmyk](https://github.com/fredfosnacht-cmyk) for pointing out the 149-token cache hit. That detail gave us a way to compare where Ollama resumes processing a prompt.

We reused 149 positions in a 2,287-position input, then compared two ways of restoring that same history. Both used the same weights, inputs and final eight-row verification call. Here is what changed on Metal.

| How we reached the final prompt token | Winning piece | Scores changed from live |
|---|---:|---:|
| Continued the live calculation | `001` | 0 |
| Restored with four positions left and processed three again | `003` | 201,317 |
| Restored with one position left | `001` | 0 |

The next piece in the synthetic text was `005`. **Consistency and extraction accuracy are separate questions.** We have yet to reproduce the missing JSON rows reported in the issue.

## What the patch does

The [experimental patch for Ollama v0.40.25](cold-prefill.patch) keeps the same prefill batch boundaries as a cold run and requests a checkpoint just before the final prompt token. It targets Glimmer with zero cache lookahead. A partial cache hit can be lost, and the extra checkpoint costs storage.

We tested the patch separately in a **small synthetic Glimmer + DFlash2 runner**. At 23,244 prompt positions, exact repeats from memory and reopened disk reused 23,243 positions and matched each backend’s cold score trace. At that length the 149-token partial hit fell to zero. The [CPU and Metal records](evidence/) include the stock comparisons.

## Check the results

With Python 3.10 or newer, run this from the repository root. The check reads the recorded evidence and needs no model download.

```sh
python3 -B verify.py
```

See the [reproduction guide](REPRODUCE.md) to run the experiments. The [synthetic six-page statements and row checker](fixture/README.md) are for follow-up extraction tests. Only the offline checks have run on those statements.

Assisted by OpenAI Codex
