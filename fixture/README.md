# Six-page synthetic statement for Ollama 20858

This is a fresh test case. It has no private source documents, model files or real account data. The offline checks cover the generator, JSON scoring and a mocked HTTP exchange. Whether these pages trigger the reported behaviour on Metal remains open.

## Offline checks

Use Python 3.10+ with Pillow 10+ and the macOS Arial and Arial Bold fonts. Tested with Python 3.12.16 and Pillow 13.0.0.

```sh
python3 statement.py self-test
python3 statement.py make example-a --rows 10
python3 statement.py make example-b --rows 11
```

Each fresh directory contains six readable PNGs, truth.json, a schema and prompt template without images, and a manifest with six image digests and the digest of the complete request. The default is US Letter at 180 dpi (1,530 × 1,980). Use --dpi 144 or supply both --width 1224 --height 1584. Changing the renderer, fonts or dimensions can change the bytes. Compare request hashes within each condition.

## Optional local model run

Use a dedicated local Ollama process with muse-glimmer-1.5:30b already installed and sufficient memory. Check the model digest, backend and Ollama version in that process. The ticket names v0.40.25, Metal and digest 48d59e0e5f2d. Only the **send** command contacts the loopback service on 127.0.0.1, port 11434 unless --port is supplied. It sends one synthetic request with no retries and saves the response, including any thinking text, locally. It does not change server settings or start or stop any service. The request asks the server to retain the loaded model for 30 minutes. Each output folder must be new.

1. Start with a clean, isolated test cache. Send A twice. Record the server log counts for each call.
2. In a second equally clean process and cache, send B as a donor, then A and A again. Compare the A answers and request digests with step 1.
3. Repeat both sequences from equivalent clean starting states with --probe-logprobs on **each** call. Keep parallelism at one and avoid unrelated requests. The probe adds top-level logprobs=true, top_logprobs=0. In v0.40.25 mlxrunner/speculate.go the logprobs flag parks drafting and keeps draft state current. It also changes scoring work. Treat it as a diagnostic. Compare the actual target widths in an instrumented runner if possible.

```sh
python3 statement.py send a-first --rows 10 --confirm-local
python3 statement.py send a-repeat --rows 10 --confirm-local

# Start the second independent test with a fresh cache before these calls.
python3 statement.py send donor --rows 11 --confirm-local
python3 statement.py send a-after-donor --rows 10 --confirm-local
python3 statement.py send a-after-repeat --rows 10 --confirm-local
```

The prompts and schemas are identical. Page 1 differs between A and B. A short prefix after the donor is a hypothesis. The actual token count and prefix lengths can differ from the reporter's 23,244 and 149. Record observed counts, even when a planned route did not occur. Do not infer cache reuse from timing, output, folder labels or prompt_eval_count. On the matching server log, copy only four integers with their field names. For example, a count check using the reporter's numbers is shown below.

```sh
python3 statement.py route 'total=23244 matched=23244 cached=23240 left=4' > a-repeat/route.json
python3 statement.py score a-repeat/response.json --rows 10
```

Replace that example with the observed line. The route command validates the arithmetic separately from scoring. It cannot distinguish disk and resident restores. Keep any source evidence for that distinction separately. The logged left count includes the last input token.

## Reading a score

Both ledgers have two scalar fields, an ordered array of 10 or 11 signed transactions and six page totals. The schema allows omission of transactions so the reported failure remains observable. The scorer demands every field and both complete arrays, including order, exact references and dates, and decimal-equivalent numeric values. Strings, booleans and duplicate keys fail. A correct score can coexist with a changed content hash if JSON whitespace or number formatting changed. Check finished and done_reason separately to identify truncation. An HTTP success or a completed tool run reports no model-quality verdict on its own.

Assisted by OpenAI Codex
