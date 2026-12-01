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

1. **Batched FlexAttention (`halo/models/attention/inkling2_relative_flex.py`)**: Replaces the sequential per-row FlexAttention loop with a single batched `_compiled_flex` launch over all `B` rows. Unpadded batches sharing one `position_ids` row reuse a single broadcast `B=None` `BlockMask`, while padded or per-row `position_ids` batches build one dynamic `B=batch` `BlockMask`. `warm_inkling2_relative_flex_kernels` warms `batch == 1` plus dynamic `batch > 1` (shared and per-row) in both training and forward-only modes so no rank recompiles mid-run.
2. **Fused Triton softcapped SwiGLU (`halo/kernels/fused_glu.py`, `halo/distributed/expert_parallel/families/inkling2.py`)**: Adds `GluCombine.softcapped_silu` (`softcap(gate, gate_cap) * sigmoid(gate) * softcap(up, up_cap)` in fp32, forward and analytical backward) in Halo's row-strided Triton GLU kernel for both unpacked and packed `[gate | up]` layouts. Wiring it into `EPInkling2MoELayer` (inherited by `EPInkling2LoopMoELayer`) eliminates the eager fp32 intermediate buffers and elementwise kernel chain across all 48 layer calls on Inkling-2-Mini and Inkling-2-Small, and warms automatically inside `_warm_expert_kernels`.

## Result

GPU reference benchmarks (`compare.py run inkling2-mini-sft-lora-1gpu`) have not been run yet; `result` fields in `competition/submission.yaml` remain empty until measured.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Requires 1 GPU on the public Halo image (hardware and wall-clock minutes pending measurement).

## What it builds on

Nothing beyond Halo's existing `inkling2_relative_flex` and `fused_glu` kernels.

## Limits

- Batched FlexAttention only accelerates `batch > 1`; `batch == 1` keeps the single-row path.
- Fused softcapped SwiGLU runs on CUDA in `EPInkling2MoELayer` / `EPInkling2LoopMoELayer` (and falls back to eager under `HALO_FUSED_GLU=0` or on CPU).
- GPU benchmarks and full CUDA parity tests are pending execution on a GPU host.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @valtteri-hashlist, 2026-12-01
