# DGX Spark 4x - GLM 5.3 Full

Prefill patches and launch settings for GLM-5.3 (753B, 4-bit EXLR8 weights) on four NVIDIA DGX Spark (GB10) boxes,
served by [gr8](https://github.com/kindlingai/gr8) `v1.5.0` at tensor parallelism 4.

This is not a fork of gr8 and not an engine. It is one patch against the gr8 `v1.5.0` tag, five one-line runtime
settings, a Compose file and `.env` template, and the measurements behind them. No weights, images or binaries are
included.

## Result

Cold prefill on the same four boxes, same weights, same image, before and after the patch. Baseline is our tuned
gr8 `v1.5.0` launch (`t5`, see [docs/method.md](docs/method.md)); "patched" is the build called P8c in our trial log.

| `gr8bench` (gr8's `bench/bench.py`) | baseline `t5` | patched P8c | change |
|---|---:|---:|---:|
| cold prefill, 8K prompt | 1,547 tok/s | 1,945 tok/s (TTFT 4.19 s) | +25.7% |
| cold prefill, 32K prompt | 1,693 tok/s | 2,362 tok/s (TTFT 13.86 s) | +39.5% |
| cold prefill, 128K prompt | 1,576 tok/s | 2,265 tok/s (TTFT 57.92 s) | +43.7% |
| cached-prompt TTFT, 8K / 32K / 128K | — | 0.13 / 0.09 / 0.15 s | |
| decode, one stream, code | 86.0 tok/s | 85.2 tok/s | |
| decode, one stream, prose | 38.9 tok/s | 41.1 tok/s | |
| concurrent streams, total, C=1 / 2 / 4 / 8 | 58.8 / 81.4 / 100.6 / — | 60.3 / 84.8 / 116.9 / 119.6 | |

Second harness (`benchmark_glm53.py`, 3-repeat median, different prompts): cold prefill 1,291 / 1,654 / 1,566 tok/s
→ 1,695 / 2,271 / 2,226 tok/s at 4K / 32K / 128K.

Quality, patched build:

| check | baseline `t5` | patched P8c |
|---|---|---|
| `gr8 glm53 smoke` | 14/14 | 14/14 |
| strict 18-test suite ([tools/eval_glm53_quality.py](tools/eval_glm53_quality.py)), gate ≥ 15/18 | 16/18 | **15/18** |
| count to 200, greedy | 3/3 | 3/3 |
| needle in a 128K prompt | pass | pass (130,962 tokens) |
| suspect characters | — | 0 |

The patched build loses one strict test the baseline passed (`instruction`: counted 7 words where 5 is correct).
The two tests both builds fail return the right list as a JSON string, which the scorer counts as a fail. Details in
[results/](results/README.md).

Raw reports are in [results/](results/). Decode numbers come from separate single runs of each build; the decode path
itself is not modified by the patch.

## What the patch changes

All five changes are in the prefill path. Decode kernels are untouched.

1. **FP8 tensor-core sparse attention.** A new `core_b_e4m3_half` kernel replaces the FP16 `m16n8k16` path for
   prefill attention: INT4 KV is expanded to an E4M3 table instead of FP16, QK and PV run as `mma.m16n8k32.e4m3`,
   with `ldmatrix` loads and a bank-conflict-free split of the 576-wide latent (512 + 64). In a standalone SM121a
   microbenchmark (R=2048, H=32, T=32768, TOP=2048): 8.015 → 4.601 ms per layer (1.74x), with the
   benchmark's error check at rel_rms 0.0368, max_abs 0.00135.
2. **FP8 collectives over RoCE.** The prefill all-gather (`c1`) and reduce-scatters (`c0`, `c2`) send E4M3 values
   plus one float scale per 32 values: 6,912 bytes per row instead of 12,288 (BF16). The zero-copy (direct) reduce-scatter
   path is kept.
3. **Top-5 routed experts during prefill** (`PF_TOPK=5`). The model routes 8 of 256 experts per token; prefill now
   uses the router's top 5. Decode keeps 8.
4. **Top-512 sparse attention keys during prefill** (`PF_ATTN_TOP=512`). For rows at position ≥ 2048 the indexer's
   2048 selected keys are already sorted by score; attention uses the first 512. Rows below 2048 keep all causal keys.
5. **Strided indexer** (`PF_IDX_STRIDE=4`). At context ≥ 4,096 the sparse-attention indexer scores every 4th row,
   and each group of 4 rows reuses that row's key selection. The attention kernel still drops any key past a row's
   own position.

3, 4 and 5 are approximations: the patched model does not produce bit-identical output to stock gr8. 1 and 2 are
lower precision. The quality checks above are what we used to accept them. Per-file notes are in
[patches/README.md](patches/README.md).

## Hardware and software

- 4x DGX Spark (GB10, 128 GB unified memory each), RoCE between boxes (two rails), GPU clocks uncapped
  (2,333–2,437 MHz observed during prefill).
- gr8 `v1.5.0`, image `ghcr.io/kindlingai/gr8:v1.5.0@sha256:6d40ab08ad3de8c51571b6ab55ea20df5865e7e2adee0c3be259b5b814f50c16`,
  source tag at commit `dd253a4f12a5f6eb46dd6229c5bbba839f5e981c`.
- Weights: [kindlingai/glm-5.3-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/glm-5.3-exlr8-k2-k3-k4) at
  `9e25c28a`, variant `bit400` (4.00 bpw, all experts K4). Drafter:
  [incoai/GLM-5.3-DFlash2](https://huggingface.co/incoai/GLM-5.3-DFlash2) at `8f02251d`.
- `TP=4`, `SHAPE=mesh`, `KV_FORMAT=int4`, `CAP=262144`, `SESS=4`, `MTP=2`, `MOE_UNION_CAP=20`, `MOE_UNION_MODE=1`,
  `GR8_S2_SHARED_WATERFILL=1`, `GR8_SPEC_K0=1`. Full list in [configs/env.example](configs/env.example).

## How to apply

On each box (aarch64, CUDA 13 toolchain as required by gr8's `scripts/build.sh`):

```bash
git clone https://github.com/kindlingai/gr8 && cd gr8
git checkout v1.5.0                       # dd253a4f12a5f6eb46dd6229c5bbba839f5e981c
git apply /path/to/spark-glm-5.3/patches/gr8-v1.5.0-pfopt-p8c.patch
KV_FORMAT=int4 scripts/build.sh bin       # produces bin/g6m4-int4
```

Then:

1. Copy `bin/g6m4-int4` to the same path on all four boxes.
2. Copy the five files in [configs/pf/](configs/pf/) into the directory mounted at `/var/lib/gr8/home` in the
   container (the gr8 work dir) on every box. The patched engine reads them once at startup.
3. Fill in [configs/env.example](configs/env.example) as `.env` and [configs/compose.yaml](configs/compose.yaml)
   next to it, then start the stock gr8 `v1.5.0` image with the patched binary mounted over `/opt/gr8/bin/g6m4-int4`.

See [configs/README.md](configs/README.md) for what each setting does and its default when the file is missing.

## Caveats

- Measured on one cluster, one weight variant (`bit400`), int4 KV, TP4, `CAP=262144`, `SESS=4`. Other variants,
  TP widths, FP8 KV and longer `CAP` were not tested.
- Built and tested against gr8 `v1.5.0` only. gr8 has since released `v1.6.0`; the patch has not been checked against it.
- `gr8bench` prefill figures are one cold run per prompt size. The second harness is a 3-run median.
- The settings are read from hard-coded paths under `/var/lib/gr8/home`, not from gr8's knob system. That is a
  shortcut for the experiment, not how an upstream change should look.
- Strict quality went from 16/18 to 15/18. If that matters for your use, raise `pf_topk.txt` to 8 (stock routing)
  and measure again; we have not published numbers for that combination.
- The DFlash2 drafter is licensed CC BY-NC-ND 4.0 (noncommercial). GLM-5.3 and the EXLR8 weights have their own
  licenses; see their model pages.

## Credit

- [gr8](https://github.com/kindlingai/gr8) by KindlingAI and the gr8 engine contributors
  ([CREDITS.md](https://github.com/kindlingai/gr8/blob/main/CREDITS.md)). Everything here is a small change on top of
  their engine, launcher, benchmark (`bench/bench.py`) and smoke test.
- [kindlingai/glm-5.3-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/glm-5.3-exlr8-k2-k3-k4) for the
  quantized weights, building on [exllamav3](https://github.com/turboderp-org/exllamav3) trellis quantization.
- [zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) for the model.
- [incoai/GLM-5.3-DFlash2](https://huggingface.co/incoai/GLM-5.3-DFlash2) for the drafter.

## License

MIT, see [LICENSE](LICENSE). The patch modifies MIT-licensed gr8 source; gr8's notice is in
[LICENSES/MIT-gr8.txt](LICENSES/MIT-gr8.txt). The license does not cover any model weights.
