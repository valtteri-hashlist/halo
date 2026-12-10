# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track
- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `muse-glimmer-30b-sft-lora-1gpu`
- Best-use tracks: none
- Team lead: `@valtteri-hashlist`
- Branch of the public fork that holds the final code: `opt-meta`

## What changed and why
`apply_muse_glimmer_patches` (`halo/models/families/muse_glimmer.py`, `halo/model_loading/model_preparation.py`) combines Triton kernels (`halo/kernels/muse_glimmer.py`), adaptive selective gradient checkpointing, and Hopper SM90 multi-tensor `AdamWBF16` (`halo/optimizers/adamw_bf16.py`):
- **SM90 multi-tensor AdamWBF16**: adds Hopper SM90 to `_MULTI_TENSOR_LAUNCH_CAPABILITIES`, coalescing 728 per-parameter Triton launches per step on H100 with bit-for-bit oracle parity.
- **Adaptive selective gradient checkpointing**: uncheckpoints trailing decoder layers within free HBM headroom minus a 9 GiB reserve below 8192 tokens, keeping `8k` and `16k` fully checkpointed.
- **Chunked softcapped Liger cross-entropy**: processes completion tokens in 1024-row chunks over the 202,048-token vocabulary with cached `HeadTransform` and `LigerCrossEntropyLoss`, removing full fp32 logits materialization.
- **Fused layer kernels**: single-pass Triton centered RMSNorm with residual fusion, native `F.rms_norm`, Halo fused GLU MLP, BSHD rotary embeddings with folded `qk_scale_factor`, fused Triton sigmoid gating, `torch.addmm` LoRA projections, and 1-layer FSDP2 prefetching (`halo/distributed/fsdp.py`).

## Result
Measured via `scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu` across 25 steps, 3 interleaved repeats per side, seed 42, and 1 warm-up launch per side on 1x NVIDIA H100 80GB HBM3 (`95c2ce64467ee5d5294e4819b6547773d4a085fc` vs base `d18283633f241412d888c2d9a3c3858698be38bd`):
- Geometric mean across 5 shared points: `2,032.6 -> 3,209.9` tokens/s/GPU, gain `1.5792` (`+57.92%`), all 5 points outside noise, all checks passing (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`).
- `seq 1k, batch 1`: `1,537.2 -> 2,912.4` tokens/s/GPU, speedup `1.895`, peak `61.1 -> 71.1` GiB.
- `seq 1k, batch 6`: `2,263.4 -> 3,328.6` tokens/s/GPU, speedup `1.471`, peak `78.0 -> 74.4` GiB (`3.6` GiB saved).
- `seq 2k, batch 1`: `1,997.5 -> 3,288.8` tokens/s/GPU, speedup `1.646`, peak `64.4 -> 72.0` GiB.
- `seq 2k, batch 3`: `2,245.6 -> 3,291.4` tokens/s/GPU, speedup `1.466`, peak `78.0 -> 74.5` GiB (`3.5` GiB saved).
- `seq 4k, batch 1`: `2,223.1 -> 3,247.2` tokens/s/GPU, speedup `1.461`, peak `71.2 -> 73.6` GiB.
- Unlocked where base fails out of memory: `seq 8k, batch 1` at `3,132.0` tokens/s/GPU (`66.1` GiB) and `seq 16k, batch 1` at `3,092.4` tokens/s/GPU (`74.5` GiB).

## How to reproduce
```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```
Requires 1x H100 GPU and completes in 2 minutes per launch on the Halo container after the model and UltraChat split are cached.

## What it builds on
- Halo (`https://github.com/whitecircle/halo`) Liger Kernel, Triton, FlashAttention-3, and FSDP2 infrastructure.
- `meta-models/Muse-Glimmer-30B` (`https://huggingface.co/meta-models/Muse-Glimmer-30B`).

## Limits
Measured with LoRA rank 64 on text-only UltraChat rows over 1x H100 80GB. Adaptive selective checkpointing uses free HBM headroom up to a 9 GiB reserve below 8192 tokens and keeps `8k` and `16k` fully checkpointed. The `torch.addmm` LoRA path targets single-adapter projections without bias or DoRA variants, and chunked CE targets a plain `nn.Linear` `lm_head` without bias or DTensor sharding. Both fall back cleanly otherwise.

## Acknowledgment
- Rules read and accepted by: @valtteri-hashlist, 2026-12-01
