# Every trial, including the ones that lost

`gr8bench` cold prefill, tok/s. "—" means not measured (most rejected runs were stopped once they were clearly
slower). Cached TTFT is the same prompt sent a second time.

| trial | change | 8K | 32K | 128K | cached TTFT 8K / 32K / 128K | quality | verdict |
|---|---|---:|---:|---:|---|---|---|
| `t5` | stock gr8 `v1.5.0`, tuned launch | 1,547 | 1,693 | 1,576 | — | 14/14 smoke, 16/18 strict, needle pass | baseline |
| PF-Knob-1 | `GR8_PF_STRIPE=1`, `QP_EARLY=2`, `DTR_PF_COPY=1` | 1,215 | 1,646 | — | — | — | rejected: slower |
| PF-Knob-3 | `--prefill 8192 --pf-lanes 1` | 1,132 | 1,377 | — | — | — | rejected: the 2-lane overlap matters |
| P1 v1 | FP8 attention, scalar loads, bank conflicts | 1,358 | — | — | — | 14/14 smoke | stopped, rewritten |
| P1 v2 | FP8 attention, `ldmatrix`, 2 CTA/SM | 1,634 | 1,855 | 1,737 | 0.17 / 0.17 / 0.26 s | 14/14 smoke, 3/3 count, needle pass | kept |
| P2 | P1 + `-DPF_WT_R=256` | 1,560 | 1,783 | — | — | — | rejected: slower |
| P34a | P1 + FP8 all-gather + `PF_TOPK=8` | 1,609 | 1,865 | 1,739 | 0.12 / 0.19 / 0.16 s | 0 suspect chars | kept |
| P34b | P34a + `PF_TOPK=4` | 1,896 | 2,075 | 1,905 | 0.12 / 0.17 / 0.13 s | 14/14 smoke, **14/18 strict**, needle pass | rejected: strict below 15/18 |
| P34c | P34a + `PF_TOPK=5` | 1,881 | 2,078 | 1,869 | 0.05 / 0.16 / 0.13 s | 14/14 smoke, 15/18 strict, needle pass | kept |
| P5 | P34c + FP8 reduce-scatter via a staging copy | 1,847 | 2,011 | — | — | 14/14 smoke | rejected: lost the zero-copy path, slower |
| P6 | P34c + `PF_ATTN_TOP=512` | 1,787 | 2,354 | 2,128 | 0.11 / 0.16 / 0.25 s | 14/14 smoke, 16/18 strict, needle pass | kept |
| P6b | P34c + `PF_ATTN_TOP=256` | 1,833 | 2,333 | — | — | — | rejected: no faster than 512 |
| P7c | P6 + zero-copy FP8 `c2` and FP8 `c0` reduce-scatter | 2,041 | 2,267 | 2,090 | 0.12 / 0.16 / 0.23 s | 14/14 smoke, 3/3 count, needle pass | kept, superseded by P8c |
| P8b | P6 + `PF_IDX_STRIDE=4` (FP8 reduce-scatter off) | 1,809 | 2,342 | 2,296 | 0.12 / 0.08 / 0.16 s | 14/14 smoke, 15/18 strict, needle pass | kept |
| **P8c** | P8b + FP8 reduce-scatter (`c0`, `c1`, `c2` all FP8) | **1,945** | **2,362** | **2,265** | 0.13 / 0.09 / 0.15 s | 14/14 smoke, 15/18 strict, 3/3 count, needle pass, 0 suspect | **published** |
| P8d | P8c with `PF_TOPK=4` | 2,011 | 2,424 | 2,354 | 0.07 / 0.08 / 0.13 s | **13/18 strict**, needle pass | rejected: strict below 15/18 |

Notes:

- P7c has the best 8K number (2,041) but is slower than P8c at 32K and 128K.
- P8d is the fastest build at every size and was rejected on quality. Fewer experts in prefill is the knob that
  trades accuracy for speed most directly.
- Lowering `PF_ATTN_TOP` below 512 bought nothing.
