# Submission

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category: `sft-step-time`
- Reference row: `nemotron-3.5-lightning-sft-lora-ep8`
- Best-use tracks: modal
- Team lead: @valtteri-hashlist
- Branch of the public fork that holds the final code: `opt-nemotron`

## What changed and why

1. **Fused Triton Mamba-2 SSD chunk scan in `halo/kernels/mamba_ssd.py` and `halo/models/families/nemotron_h.py`**: `_document_chunk_scan` previously unpacked packed training rows into a per-document Python loop over `_scan_documents` or ran pure-PyTorch grouped chunk scans in `_grouped_chunk_scan`. `ssd_chunk_scan` replaces that path with fused Triton Mamba-2 structured state space duality forward and backward kernels respecting packed `seq_idx` document boundaries, computing reverse `da_cumsum` gradients in float64, fusing chunk cumsum and backward epilogues (`_ssd_bwd_dt_da_epilogue_kernel`, `_ssd_bwd_reduce_bc_kernel`, `_ssd_bwd_dd_kernel`), and reading strided split inputs directly without extra `.contiguous()` copies. `_document_chunk_scan` dispatches CUDA bfloat16 and float16 inputs with power-of-two `chunk_size` at least 16, `head_dim` at most 64, and `state_dim` at most 128 to `ssd_chunk_scan`, while keeping float32 on `_grouped_chunk_scan`.
2. **Fused Triton gated RMSNorm and ReLU-squared in `halo/kernels/nemotron_fused.py`, `halo/models/families/nemotron_h.py`, and `halo/distributed/expert_parallel/families/nemotron_h.py`**: Adds fused per-group `NemotronHRMSNormGated` forward and backward kernels supporting non-contiguous split gates, `gate=None`, and frozen-weight LoRA training, plus `fused_relu2` keeping bfloat16 without AMP float32 promotion across MLP and `EPNemotronHMoELayer` expert activations.

## Result

Measured via `scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-sft-lora-ep8 --base 2ffbfc15639dc288163214618e17a2e76d63c1fa` on 8x NVIDIA B200 across 3 interleaved repeats per side, 25 steps per launch, seed 42:

- Geometric mean across all 11 fitted points: `8,614.2 -> 13,321.9` tokens/s/GPU, a `1.5465x` or `+54.65%` speedup with all 11 points outside noise and zero regressions.
- Peak allocated memory drops on every point, including `76.1 -> 73.1 GiB` at `seq 8k, batch 6` and `76.2 -> 73.2 GiB` at `seq 16k, batch 3`.
- Per-point medians, base to head tokens/s/GPU:
  - `seq 1k, batch 1`: `2,357.3 -> 2,823.9`, `1.198x`
  - `seq 1k, batch 32`: `11,187.1 -> 19,257.6`, `1.721x`
  - `seq 2k, batch 1`: `4,680.7 -> 5,628.6`, `1.203x`
  - `seq 2k, batch 20`: `11,340.7 -> 19,379.1`, `1.709x`
  - `seq 4k, batch 1`: `9,105.2 -> 11,267.0`, `1.237x`
  - `seq 4k, batch 11`: `11,268.8 -> 19,201.7`, `1.704x`
  - `seq 8k, batch 1`: `10,542.3 -> 17,357.3`, `1.646x`
  - `seq 8k, batch 6`: `10,984.7 -> 18,798.6`, `1.711x`
  - `seq 16k, batch 1`: `10,679.8 -> 17,992.9`, `1.685x`
  - `seq 16k, batch 3`: `10,670.1 -> 18,235.7`, `1.709x`
  - `seq 32k, batch 1`: `10,225.4 -> 17,070.9`, `1.669x`
- All checks passed on every repeat: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-lora-ep8 --point 8192x1
```

Requires 8x NVIDIA B200 GPUs on a single node, around 4 minutes per repeat pair.

## What it builds on

- Halo (`https://github.com/whitecircle/halo`) at `2ffbfc15639dc288163214618e17a2e76d63c1fa`.
- `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`).

## Limits

SSD scan dispatches bfloat16 and float16 CUDA inputs when `chunk_size` is a power of two at least 16, `head_dim` is at most 64, and `state_dim` is at most 128, keeping float32 on Halo's grouped reference path. Fused gated RMSNorm and ReLU-squared run on CUDA and fall back to PyTorch on CPU.

## Acknowledgment

- Rules read and accepted by: @valtteri-hashlist, 2026-12-01
