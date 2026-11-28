# patches

`gr8-v1.5.0-pfopt-p8c.patch` applies with `git apply` to gr8 tag `v1.5.0`
(commit `dd253a4f12a5f6eb46dd6229c5bbba839f5e981c`). 8 files, 757 insertions, 46 deletions.

sha256 `6529dba39ab3f473c3973826e674ef51f1837b88f06b037414155e2f007a9111`

The engine we measured was built from this patch (`bin/g6m4-int4`, sha256
`4abbae28d62cf6c692f7073ca94479bd6f627012df267c7243b6d3558a19b15f`). The binary is not included. A rebuild with a
different CUDA toolkit will not produce the same hash.

| file | +/− | change |
|---|---:|---|
| `engine/attn/prefill-qo-b.cuh` | +291 | new `core_b_e4m3_half` kernel: E4M3 QK and PV with `mma.m16n8k32`, `ldmatrix.x4` / `ldmatrix.x4.trans`, Q quantized per head in shared memory, 512 + 64 split of the latent, top-N cut for score-sorted rows |
| `engine/attn/prefill-qo-bind.cuh` | +58 −9 | selects the E4M3 path (`GR8_PF_QOB_E4M3`), reads `pf_attn_top.txt`, runs the E4M3 KV prepass |
| `engine/attn/prefill-opt.cuh` | +67 | `prepass_opt_e4m3`: INT4 KV latent → E4M3 table with per-row (nope, rope) scales |
| `engine/attn/prefill-index-team-rows.cuh` | +50 | strided indexer: gather every Nth row, score, expand the selection to the group (`pf_idx_stride.txt`) |
| `engine/kernels/bind_prefill.cuh` | +46 −2 | prefill routed-expert count from `pf_topk.txt`; E4M3 reduce-scatter output slots |
| `engine/kernels/bind_prefill_wt.cuh` | +37 | E4M3 output for the zero-copy expert combine (`wt_combine`, `wt_combine_w4`) |
| `engine/runtime/prefill.cuh` | +156 −20 | E4M3 all-gather (`c1`) and reduce-scatter (`c0`, `c2`) payloads, 6,912 B/row; reads `pf_c1_e4.txt`, `pf_rs_e4.txt` |
| `engine/runtime/qp.cuh` | +52 −15 | E4M3 slices in the paired add+norm and slice put used by the reduce-scatter |

## Known rough edges

- Settings are read from fixed paths with `fopen`, cached in function-local statics, not through gr8's knob files
  or `./gr8` options.
- Only the GLM-5.3 int4-KV (`G6_KV4`, `PF_QOBH`) build was exercised. Other models and the FP8-KV build compile the
  same files but were not tested.
- No unit tests were added. Correctness evidence is the end-to-end checks in `../results/` and the standalone
  attention microbenchmark (not included).
