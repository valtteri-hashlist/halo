# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `inkling2-mini-sft-lora-1gpu`
- Best-use tracks: none
- Team lead: `@valtteri-hashlist`
- Branch of the public fork that holds the final code: `opt-inkling`

## What changed and why

1. **Batched FlexAttention in `halo/models/attention/inkling2_relative_flex.py`**: Replaces the sequential per-row FlexAttention loop with a single batched `_compiled_flex` launch over all `B` rows, caching contiguous relative-bias slices. Unpadded batches sharing one `position_ids` row reuse a single broadcast `B=None` `BlockMask`, while padded or per-row `position_ids` batches build one dynamic `B=batch` `BlockMask`. `warm_inkling2_relative_flex_kernels` warms `batch == 1` plus dynamic `batch > 1` for both shared and per-row layouts in training and forward-only modes so no rank recompiles mid-run.
2. **Fused Triton softcapped SwiGLU in `halo/kernels/fused_glu.py` and `halo/distributed/expert_parallel/families/inkling2.py`**: Adds `GluCombine.softcapped_silu` computing `softcap(gate, gate_cap) * sigmoid(gate) * softcap(up, up_cap)` in fp32 for both forward and analytical backward inside Halo's row-strided Triton GLU kernel across unpacked and packed `[gate | up]` layouts. Wiring it into `EPInkling2MoELayer`, which `EPInkling2LoopMoELayer` inherits, eliminates eager fp32 intermediate buffers across all 48 layer calls and warms inside `_warm_expert_kernels`.
3. **Fused Triton attention residuals and message gates in `halo/kernels/inkling2_fused.py` and `halo/models/families/inkling2.py`**: Fuses the depthwise RMSNorm-weighted attention-residual blend across loop iterations and the post-loop message gate into Triton kernels with fp32 accumulation and backward support.
4. **Softcapped Liger FLCE in `halo/models/families/inkling2.py` and `halo/trainers/sft.py`**: Routes `skip_logits=True` forward passes on `Inkling2` through softcapped `LigerForCausalLMLoss` instead of materializing full vocab logits, cutting peak allocated VRAM by up to 75.2 GiB and fitting `seq 32k, batch 1` in 103.0 GiB on 1x B200.

## Result

Measured via `scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base 2ffbfc15639dc288163214618e17a2e76d63c1fa` on 1x NVIDIA B200 across 3 interleaved repeats per side, 25 steps per launch, seed 42:

- Geometric mean across 9 fitted points: `3,509.6 -> 5,248.1` tokens/s/GPU, `1.4953x` or `+49.53%`, with 8 points outside noise, `seq 1k, batch 1` within noise, zero regressions, and `seq 32k, batch 1` unlocked on head at `4,349.8` tokens/s/GPU in `103.0 GiB` where base runs out of memory.
- Per-point medians in tokens/s/GPU, base -> head:
  - `1k x 1`: `2,138.7 -> 1,959.1`, `1.000x` noise-gated
  - `1k x 16`: `3,655.3 -> 7,138.2`, `1.953x`, `+95.28%`, `119.1 -> 76.1 GiB`
  - `2k x 1`: `3,383.5 -> 4,215.4`, `1.246x`, `+24.59%`, `58.0 -> 52.6 GiB`
  - `2k x 12`: `3,817.6 -> 6,968.1`, `1.825x`, `+82.53%`, `154.1 -> 89.5 GiB`
  - `4k x 1`: `3,794.4 -> 5,530.2`, `1.457x`, `+45.75%`, `66.7 -> 55.9 GiB`
  - `4k x 7`: `3,921.5 -> 6,598.3`, `1.683x`, `+68.26%`, `171.5 -> 96.3 GiB`
  - `8k x 1`: `3,836.4 -> 5,737.0`, `1.495x`, `+49.54%`, `84.2 -> 62.7 GiB`
  - `8k x 3`: `3,873.7 -> 6,085.6`, `1.571x`, `+57.10%`, `154.1 -> 89.5 GiB`
  - `16k x 1`: `3,618.2 -> 5,286.5`, `1.461x`, `+46.11%`, `119.1 -> 76.1 GiB`
  - `32k x 1`: `OOM -> 4,349.8`, `103.0 GiB`
- All checks passed on every repeat: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Requires 1x NVIDIA B200 GPU and takes roughly 2 minutes per launch on the public Halo image.

## What it builds on

Nothing beyond Halo at `2ffbfc15639dc288163214618e17a2e76d63c1fa`.

## Limits

- Batched FlexAttention only accelerates `batch > 1`, while `batch == 1` keeps the single-row path.
- Fused softcapped SwiGLU runs on CUDA in `EPInkling2MoELayer` and `EPInkling2LoopMoELayer` and falls back to eager under `HALO_FUSED_GLU=0` or on CPU.
- Softcapped Liger FLCE via `skip_logits=True` applies on single-GPU non-TP/CP/PP SFT runs without bias on `lm_head`.
- Sequence length 32,768 fits on head in `103.0 GiB` at `4,349.8` tokens/s/GPU on 1x B200, while base runs out of memory.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @valtteri-hashlist, 2026-12-01
