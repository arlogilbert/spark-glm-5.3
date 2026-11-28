# Benchmark method

## Speed

**`gr8bench`** is gr8's own benchmark (`bench/bench.py` in the gr8 repo, `series gr8bench-1`). It talks to the
OpenAI-compatible API on the head box. We ran two passes on the patched build (each report's `meta.stages` lists them):

- prefill + correct: cold prefill at 8K, 32K and 128K (one cold run each, then the same prompt again for
  cached TTFT), T=0 replies, count to 200 (3 runs), prompt-cache report, 128K needle at 15% depth.
- decode + concurrency: one-stream decode of 512 tokens for code, prose, structured and counting prompts;
  then 1, 2, 4 and 8 concurrent streams.

Requests use `reasoning_effort` low and temperature 0. Timed stages ran with clocks uncapped; gr8bench locks the
other stages at 1,800 MHz. Cold prefill tok/s is prompt tokens divided by time to first token.

Reports: [results/gr8bench-p8c-prefill-correct.json](../results/gr8bench-p8c-prefill-correct.json),
[results/gr8bench-p8c-decode-concurrency.json](../results/gr8bench-p8c-decode-concurrency.json).
The head box URL is replaced with a placeholder; nothing else is edited.

**`benchmark_glm53.py`** is a separate harness of ours: streaming requests with thinking off, a random salt
prepended so no prompt hits the prefix cache, 3 runs per workload, median reported. Its prefill prompts are 4,160,
32,962 and 131,711 tokens (medians). Summary: [results/benchmark_glm53-p8c-summary.json](../results/benchmark_glm53-p8c-summary.json).
The script is not included because it depends on a local set of reference prompts.

The two harnesses use different prompts and different reasoning settings, so their numbers are not interchangeable.
The headline table uses `gr8bench` because anyone with gr8 can run it.

## Quality

- **Smoke:** `./gr8 glm53 smoke` (gr8's `smoketest/run.sh`), 14 checks.
- **Strict:** [tools/eval_glm53_quality.py](../tools/eval_glm53_quality.py), 18 tests: arithmetic, sorting, two
  Python-evaluation questions, unicode copy, a prompt-injection word count, retrieval at the start, middle and end of
  a document, a tool call, two executable code tasks (Levenshtein, LRU cache), four short math problems with thinking
  on, and retrieval at 64K. Answers must be JSON with the exact expected value and type. Gate: 15/18.
- **gr8bench checks:** count to 200 (3/3 clean), needle at 128K, suspect characters (none).

The strict script is the one used in the sprint with two edits: the server URL comes from `GR8_URL`, and the default
output directory is `./quality-out`.

## Not included

- The standalone attention microbenchmark (`bench_qob.cu`) behind the 1.74x kernel number.
- The `gr8 glm53 smoke` output for P8c (the 14/14 result is from our run notes).
- Per-trial reports for the rejected builds; their numbers come from our run notes.
