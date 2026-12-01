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

1. **Batched FlexAttention in `halo/models/attention/inkling2_relative_flex.py`**: Replaces the sequential per-row FlexAttention loop with a single batched `_compiled_flex` launch over all `B` rows. Unpadded batches sharing one `position_ids` row reuse a single broadcast `B=None` `BlockMask`, while padded or per-row `position_ids` batches build one dynamic `B=batch` `BlockMask`. `warm_inkling2_relative_flex_kernels` warms `batch == 1` plus dynamic `batch > 1` for both shared and per-row layouts in training and forward-only modes so no rank recompiles mid-run.
2. **Fused Triton softcapped SwiGLU in `halo/kernels/fused_glu.py` and `halo/distributed/expert_parallel/families/inkling2.py`**: Adds `GluCombine.softcapped_silu` computing `softcap(gate, gate_cap) * sigmoid(gate) * softcap(up, up_cap)` in fp32 for both forward and analytical backward inside Halo's row-strided Triton GLU kernel across unpacked and packed `[gate | up]` layouts. Wiring it into `EPInkling2MoELayer`, which `EPInkling2LoopMoELayer` inherits, eliminates the eager fp32 intermediate buffers and elementwise kernel chain across all 48 layer calls on Inkling-2-Mini and Inkling-2-Small, and warms automatically inside `_warm_expert_kernels`.

## Result

Measured via `scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base 2ffbfc15639dc288163214618e17a2e76d63c1fa` on 1x NVIDIA B200 across 3 interleaved repeats per side, 25 steps per launch, seed 42:

- Geometric mean across 9 fitted points: `3,268.6 -> 3,703.8` tokens/s/GPU, `1.1331x` or `+13.31%`, with 7 points outside noise, `seq 1k, batch 1` and `seq 2k, batch 1` within noise, zero regressions, and `32k` out of memory on both base and head.
- Per-point medians in tokens/s/GPU, base -> head:
  - `1k x 1`: `1,426.3 -> 1,458.9`, `1.000x` noise-gated, `+2.29%` raw
  - `1k x 16`: `3,650.7 -> 4,941.0`, `1.353x`, `+35.34%`
  - `2k x 1`: `2,704.2 -> 2,821.9`, `1.000x` noise-gated, `+4.35%` raw
  - `2k x 12`: `3,816.1 -> 4,847.2`, `1.270x`, `+27.02%`
  - `4k x 1`: `3,768.7 -> 4,108.5`, `1.090x`, `+9.02%`
  - `4k x 7`: `3,920.6 -> 4,670.5`, `1.191x`, `+19.13%`
  - `8k x 1`: `3,832.1 -> 4,238.0`, `1.106x`, `+10.59%`
  - `8k x 3`: `3,871.4 -> 4,396.0`, `1.135x`, `+13.55%`
  - `16k x 1`: `3,615.3 -> 3,972.1`, `1.099x`, `+9.87%`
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
- Sequence length 32,768 does not fit in 180 GiB on 1x B200 for either base or head.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @valtteri-hashlist, 2026-12-01
