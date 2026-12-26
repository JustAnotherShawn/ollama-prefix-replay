# Why a live repeat can fall back to zero

This is a trace of the 2,340-token, nine-output mock Ripple + DFlash2 trial. Run from a scratch copy using the same prerequisites as the scheduler test and `bash run.sh /absolute/path/to/test-build`. The overlay adds logging to prefix_cache.go. No installed files change. Trace output is written to trace.log beside the script.

* The original live path attempted 2,339. Wrapped sliding target caches 0 and 2 were freed, then restored at 2,336. Cache 0 could not clamp its later 2,349 snapshot to 2,339. The resulting offsets were 2,336 / 2,339 / 2,336 / 2,339 / 2,339.
* The full target cache 1 could rewind three more rows. Draft cache 3 could not. The runner discarded all five caches. The ordered draft window can only rewind while retaining its complete required history.
* Reopening the original disk snapshot supplied a consistent 2,336 in all five slots. The request processed three prefill rows before verification. The candidate restored 2,339 together in both cases, matching the cold score trace.

This distinguishes alignment failure from width-sensitive scores. The trace establishes this path on synthetic CPU inputs only. It does not identify the origin of any warning on another machine.

Assisted by OpenAI Codex
