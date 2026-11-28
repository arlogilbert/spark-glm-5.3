# results

All from the published build (P8c), 2026-11-27.

| file | what |
|---|---|
| `gr8bench-p8c-prefill-correct.json` | gr8bench prefill + correctness stages: 8K / 32K / 128K cold and cached, count to 200, needle, T=0 replies |
| `gr8bench-p8c-decode-concurrency.json` | gr8bench decode (code, prose, structured, counting) and 1 / 2 / 4 / 8 concurrent streams |
| `benchmark_glm53-p8c-summary.json` | second harness, 3-run medians, 4K / 32K / 128K prefill and decode |
| `strict-quality-p8c.json` | strict suite, 15/18 |

## Strict suite failures

| test | expected | P8c answer | baseline `t5` |
|---|---|---|---|
| `code-reasoning` | `[1, 9, 25]` | `"[1, 9, 25]"` (string) | same failure |
| `code-boundary` | `[9, 6, 3, 0]` | `"[9, 6, 3, 0]"` (string) | same failure |
| `instruction` | `5` | `7` | passed |

The first two are the right value with the wrong JSON type; the scorer is strict about type. The third is a real
miss that the baseline did not have.

## Decode summary (gr8bench)

| | baseline `t5` | P8c |
|---|---:|---:|
| code | 86.0 | 85.2 |
| prose | 38.9 | 41.1 |
| structured | — | 107.0 |
| counting | — | 115.3 |
| C=1 / 2 / 4 / 8 total | 58.8 / 81.4 / 100.6 / — | 60.3 / 84.8 / 116.9 / 119.6 |
