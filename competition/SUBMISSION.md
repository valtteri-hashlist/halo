# Submission

<!-- One page at most. Keep in step with submission.yaml: state no number here that the manifest does not hold. -->

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `inkling2-mini-sft-lora-1gpu`
- Best-use tracks: modal
- Team lead: `@valtteri-hashlist`
- Branch of the public fork that holds the final code: `opt-inkling`

## What changed and why

1. **Batched FlexAttention (`halo/models/attention/inkling2_relative_flex.py`)**: Replaces the per-row loop with one batched `_compiled_flex` launch using a `B=None` mask for shared `position_ids` or a `B=batch` mask otherwise, caching bias slices and warming `batch == 1` and `batch > 1`.
2. **Fused Triton softcapped SwiGLU (`halo/kernels/fused_glu.py`, `halo/distributed/expert_parallel/families/inkling2.py`)**: Adds fp32 forward and backward `GluCombine.softcapped_silu` in Halo's Triton GLU kernel for `EPInkling2MoELayer` and `EPInkling2LoopMoELayer`.
3. **Fused Triton attention residuals and gates (`halo/kernels/inkling2_fused.py`, `halo/models/families/inkling2.py`)**: Fuses depthwise RMSNorm attention-residual blends and post-loop message gates in fp32 Triton kernels.
4. **Softcapped Liger FLCE (`halo/models/families/inkling2.py`, `halo/trainers/sft.py`)**: Routes `skip_logits=True` SFT passes through softcapped `LigerForCausalLMLoss`, cutting peak VRAM by up to 75.2 GiB and fitting `seq 32k, batch 1` in `103.0 GiB`.

## Result

Measured via `scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base 2ffbfc15639dc288163214618e17a2e76d63c1fa` on 1x NVIDIA B200 across 3 repeats, 25 steps, seed 42:

- Geomean over 9 fitted points: `3,509.6 -> 5,248.1` tokens/s/GPU (`1.4953` / `+49.53%`), all except `seq 1k, batch 1` outside noise, `seq 1k, batch 1` within noise, and `seq 32k, batch 1` unlocked at `4,349.8` tokens/s/GPU in `103.0 GiB` where base OOMs.
- Medians base -> head tokens/s/GPU (`peak GiB`): `1k x 1` `2,138.7 -> 1,959.1` (`53.6 -> 50.9`), `1k x 16` `3,655.3 -> 7,138.2` (`119.1 -> 76.1`), `2k x 1` `3,383.5 -> 4,215.4` (`58.0 -> 52.6`), `2k x 12` `3,817.6 -> 6,968.1` (`154.1 -> 89.5`), `4k x 1` `3,794.4 -> 5,530.2` (`66.7 -> 55.9`), `4k x 7` `3,921.5 -> 6,598.3` (`171.5 -> 96.3`), `8k x 1` `3,836.4 -> 5,737.0` (`84.2 -> 62.7`), `8k x 3` `3,873.7 -> 6,085.6` (`154.1 -> 89.5`), `16k x 1` `3,618.2 -> 5,286.5` (`119.1 -> 76.1`), `32k x 1` `OOM -> 4,349.8` (`103.0`).
- All checks passed: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Requires 1x NVIDIA B200 GPU, roughly 2 minutes per launch.

## What it builds on

- Halo (`https://github.com/whitecircle/halo`) at `2ffbfc15639dc288163214618e17a2e76d63c1fa`.
- `thinkingmachines/Inkling-2-Mini` (`https://huggingface.co/thinkingmachines/Inkling-2-Mini`).

## Limits

Batched FlexAttention accelerates `batch > 1`. Fused softcapped SwiGLU needs CUDA in `EPInkling2MoELayer` or `EPInkling2LoopMoELayer` with `HALO_FUSED_GLU` enabled. Softcapped Liger FLCE requires `skip_logits=True` on single-GPU non-TP/CP/PP SFT runs without `lm_head` bias.

## Acknowledgment

- Rules read and accepted by: @valtteri-hashlist, 2026-12-01
