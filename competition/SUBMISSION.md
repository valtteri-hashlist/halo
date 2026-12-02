# Submission

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category: `sft-step-time`
- Reference row: `nemotron-3.5-lightning-sft-lora-ep8`
- Best-use tracks: none
- Team lead: @valtteri-hashlist
- Branch of the public fork that holds the final code: `opt-nemotron`

## What changed and why

In `halo/models/families/nemotron_h.py`, `_document_chunk_scan` previously unpacked packed training rows into a per-document Python loop over `_scan_documents` or ran pure-PyTorch grouped chunk scans in `_grouped_chunk_scan`. That created heavy kernel-launch overhead and intermediate activation traffic across Nemotron-H's Mamba-2 linear attention layers.

`halo/kernels/mamba_ssd.py` implements `ssd_chunk_scan`, a fused Triton Mamba-2 structured state space duality scan with native `seq_idx` document boundary resets and float32 state passing. Forward executes four kernels `_ssd_chunk_cumsum_fwd_kernel`, `_ssd_chunk_state_fwd_kernel`, `_ssd_state_passing_fwd_kernel`, and `_ssd_chunk_scan_fwd_kernel`, zero-initializing chunk boundaries and resetting both intra-chunk and inter-chunk states wherever `seq_idx` changes. Backward computes reverse `da_cumsum` gradients in float64 across `_ssd_bwd_dstates_in_kernel`, `_ssd_state_passing_bwd_kernel`, `_ssd_bwd_row_dc_dda_kernel`, and `_ssd_bwd_col_dx_db_ddt_kernel` without TMEM slice-reduction pitfalls. `_document_chunk_scan` dispatches CUDA bfloat16 and float16 inputs with power-of-two `chunk_size` at least 16, `head_dim` at most 64, and `state_dim` at most 128 to `ssd_chunk_scan`, while keeping float32 on `_grouped_chunk_scan`.

## Result

Measured via `scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-sft-lora-ep8 --base 2ffbfc15639dc288163214618e17a2e76d63c1fa` on 8x NVIDIA B200 across 3 interleaved repeats per side, 25 steps per launch, seed 42:

- Geometric mean across all 11 fitted points: `8,743.6 -> 12,015.3` tokens/s/GPU, a `1.3742x` or `+37.42%` speedup with all 11 points outside noise and zero regressions.
- Peak allocated memory drops on every point, including `76.1 -> 73.1 GiB` at `seq 8k, batch 6` and `76.1 -> 73.2 GiB` at `seq 16k, batch 3`.
- Per-point medians, base to head tokens/s/GPU:
  - `seq 1k, batch 1`: `2,492.0 -> 2,845.7`, `1.142x`
  - `seq 1k, batch 32`: `11,233.9 -> 16,881.8`, `1.503x`
  - `seq 2k, batch 1`: `5,012.5 -> 5,557.7`, `1.109x`
  - `seq 2k, batch 20`: `11,345.8 -> 16,981.5`, `1.497x`
  - `seq 4k, batch 1`: `9,329.3 -> 10,616.5`, `1.138x`
  - `seq 4k, batch 11`: `11,267.8 -> 16,867.5`, `1.497x`
  - `seq 8k, batch 1`: `10,598.0 -> 14,655.3`, `1.383x`
  - `seq 8k, batch 6`: `10,985.0 -> 16,572.4`, `1.509x`
  - `seq 16k, batch 1`: `10,714.4 -> 15,577.9`, `1.454x`
  - `seq 16k, batch 3`: `10,677.0 -> 16,139.9`, `1.512x`
  - `seq 32k, batch 1`: `10,244.2 -> 15,198.4`, `1.484x`
- All checks passed on every repeat: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-lora-ep8 --point 8192x1
```

Requires 8x NVIDIA B200 GPUs on a single node, around 4 minutes per repeat pair.

## What it builds on

Nothing beyond Halo `2ffbfc15639dc288163214618e17a2e76d63c1fa`.

## Limits

Dispatches bfloat16 and float16 CUDA inputs when `chunk_size` is a power of two at least 16, `head_dim` is at most 64, and `state_dim` is at most 128. Float32 inputs stay on Halo's grouped reference path.

## Acknowledgment

- Rules read and accepted by: @valtteri-hashlist, 2026-12-01
