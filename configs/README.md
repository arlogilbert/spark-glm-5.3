# Configs

- `env.example`: the gr8 launch settings we measured, with addresses and host paths replaced by placeholders.
- `compose.yaml`: the stock gr8 `v1.5.0` image, pinned by digest, with the patched `g6m4-int4` mounted read-only.
- `pf/`: the five prefill settings read by the patched engine.

## Prefill settings

The patched engine reads each file once, at startup, from `/var/lib/gr8/home/` inside the container, and logs the
value it used to stderr (lines starting `# g6a_idx:`, `# g6a_qo:`, `# bindp:`, `# prefill:`). A missing or invalid
file falls back to the default below.

| file | value used | accepted | default if missing | effect |
|---|---|---|---|---|
| `pf_topk.txt` | 5 | 1–8 | gr8's `GR8_MOE_TOPK` (8) | routed experts per token in prefill |
| `pf_attn_top.txt` | 512 | 64–2048 | 2048 | sparse-attention keys per row in prefill, for rows at position ≥ 2048 |
| `pf_idx_stride.txt` | 4 | 1, 2, 4, 8 | 1 | indexer scores every Nth row when context ≥ 4,096 |
| `pf_c1_e4.txt` | 1 | 0 or 1 | 1 | FP8 all-gather (`c1`) |
| `pf_rs_e4.txt` | 1 | 0 or 1 | 1 | FP8 reduce-scatters (`c0`, `c2`) |

The FP8 attention kernel is controlled by the environment variable `GR8_PF_QOB_E4M3` (default 1; 0 selects the
stock FP16 kernel). We ran with it unset. `pf_attn_top.txt` only takes effect in the FP8 kernel. `pf_idx_stride.txt`
only takes effect when gr8's existing FP8 indexer path is selected (`use_e4_mma` in
`engine/attn/prefill-index-team-rows.cuh`).

Note that with no files at all, the two FP8 collectives and the FP8 attention kernel are on, and the three
approximations (top-k, attention top, stride) are off.

To return to stock behaviour without rebuilding: `pf_topk.txt` = 8, `pf_attn_top.txt` = 2048,
`pf_idx_stride.txt` = 1, `pf_c1_e4.txt` = 0, `pf_rs_e4.txt` = 0, `GR8_PF_QOB_E4M3=0`. Or mount nothing over
`/opt/gr8/bin/g6m4-int4` and the image's own binary runs.
