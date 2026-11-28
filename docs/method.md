# Method

## Starting point

The baseline (`t5`) is the best decode configuration from an earlier sweep on the same cluster, run on stock gr8
`v1.5.0`: `bit400` weights, int4 KV, `SESS=4`, `CAP=262144`, `MOE_UNION_CAP=20`, `MOE_UNION_MODE=1`,
`GR8_S2_SHARED_WATERFILL=1`, `GR8_SPEC_K0=1`. Its cold prefill was 1,547 / 1,693 / 1,576 tok/s at 8K / 32K / 128K
(`gr8bench`).

Weights stayed at 4.00 bpw throughout. The decode path was not changed.

## Profiling

Clocks first: all four GPUs ran uncapped during prefill, 2,333–2,437 MHz, 78–81 W, 71–77 °C, 96% utilization.

gr8's prefill profiler (`GR8_PF_PROF=2`, one 4K lane at 32K context) put the baseline at 2,851 ms per 4K-token chunk:

| part | ms | |
|---|---:|---|
| router + experts | 966 | compute |
| attention | 877 | compute: FP16 `m16n8k16` `core_b_half` over an FP16 table expanded from int4 KV |
| wait + reduce + norm | 805 | BF16 reduce-scatter / all-gather over RoCE |
| projections + `o_proj` | 162 | |

So the targets were attention compute, collective bytes, and expert work, in that order.

## Changes, in the order they were kept

Each step was measured with `gr8bench` cold prefill and, when kept, the quality checks (smoke, strict suite,
128K needle). Full table in [what-failed.md](what-failed.md).

1. **P1: FP8 attention kernel.** First version (scalar shared-memory loads, bank conflicts) reached 1,358 tok/s at
   8K and was rewritten. Second version (`ldmatrix`, no register spills, 41.4 KB shared memory so 2 CTAs per SM):
   1,634 / 1,855 / 1,737 tok/s. In isolation (`bench_qob.cu`, R=2048, H=32, T=32768, TOP=2048) the kernel went from
   8.015 to 4.601 ms per layer, 625.2 → 358.9 ms over 78 layers.
2. **P34a: FP8 all-gather** (`c1`, 6,912 B/row). 1,609 / 1,865 / 1,739: flat on its own, kept because it frees RoCE
   time for later steps.
3. **P34c: prefill top-5 experts.** 1,881 / 2,078 / 1,869. Strict 15/18.
4. **P6: top-512 attention keys** for rows at position ≥ 2048. 1,787 / 2,354 / 2,128. Strict 16/18.
5. **P8b: strided indexer**, every 4th row at context ≥ 4,096. 1,809 / 2,342 / 2,296. Strict 15/18.
6. **P8c: FP8 reduce-scatters** (`c0`, `c2`) on top of P8b, keeping the zero-copy path. 1,945 / 2,362 / 2,265.
   Strict 15/18. This is the published build.

## Acceptance rule

A step was kept only if prefill improved and the build still passed: 14/14 smoke, at least 15/18 on the strict suite,
and the 128K needle. Two otherwise faster builds (P34b, P8d) were rejected on the strict suite alone.

## Where it stops

Going from 5 to 4 prefill experts on top of P8c (P8d) gave +2.6% at 32K and dropped strict to 13/18. All four GPUs
sit at about 80 W and 96%+ utilization during prefill at P8c.
