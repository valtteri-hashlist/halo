# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `opt-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Category (optimization tracks): `other`
- Reference row (optimization tracks): `gemma4-26b-a4b-offline-grpo-ep8`
- Best-use tracks: none
- Team lead: `@valtteri-hashlist`
- Branch of the public fork that holds the final code: `opt-gemma`

## What changed and why

On `gemma4-26b-a4b-offline-grpo-ep8`, offline GRPO previously materialized dense completion logits over right-padded microbatches, checkpointed every layer despite spare HBM headroom, looped FlexAttention row by row on sliding layers, used dense SDPA on `head_dim=512` global layers, and launched per-parameter optimizer kernels on H100.

Five optimizations keep backbone token counts unchanged and preserve exact MoE router and step-1 loss parity across 8 EP ranks:

- **Chunked unpadded completion log-probs** (`halo/trainers/grpo/offline/trainer.py`, `halo/trainers/grpo/logprob_scoring.py`): enables `HeadProjector` chunked scoring for `sdpa_flex_sliding` text runs and filters right-padding completion tokens before `lm_head`, scattering real token log-probs back.
- **Consensus selective gradient checkpointing** (`halo/trainers/grpo/offline/trainer.py`): runs a distributed minimum across ranks to leave early layers uncheckpointed inside a safe HBM headroom budget.
- **Batched FlexAttention** (`halo/models/attention/sdpa_flex_sliding.py`): vectorizes `key_intervals`, `interval_block_mask`, and `causal_documents` across batch rows into one `BlockMask` and one compiled FlexAttention launch per sliding layer.
- **Triton Flash-512 varlen attention** (`halo/kernels/flash512_varlen.py`, `halo/models/attention/sdpa_flex_sliding.py`): adds a Triton `head_dim=512` varlen causal kernel for packed and right-padded global attention layers.
- **SM90 multi-tensor AdamWBF16** (`halo/optimizers/adamw_bf16.py`): adds Hopper SM90 to `_MULTI_TENSOR_LAUNCH_CAPABILITIES` to coalesce BF16 optimizer launches on H100.

## Result

Measured via `scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-offline-grpo-ep8 --base d18283633f241412d888c2d9a3c3858698be38bd` on 8x NVIDIA H100 80GB HBM3 (`a3-highgpu-8g`) at commit `adb87343771e2e64ab67c25701da8f03eb509f08` over 100 steps with 1 discarded warm-up launch and 3 interleaved repeats per side at seed 42:

- **Throughput (`seq 6k, batch 8`)**: `5.12 -> 5.75` samples/s/GPU, **`1.1222x`** (`+12.22%`, 1 of 1 points outside noise, noise margin `0.01`).
- **Memory & startup**: peak allocated `51.3 -> 66.9` GiB, median launch-to-step-1 `124.2 -> 127.8` s, median launch-to-window `131.3 -> 134.1` s.
- **Parity & checks**: `finite_loss`, `batch_digests`, `step1_loss` (`0.0012549 -> 0.0012529`), and `loss_mean` passed on every repeat, with step-1 grad norm `14.5 -> 14.5` and `627 / 627` updated parameters matching base. Artifact: `competition/artifacts/gemma4-26b-a4b-offline-grpo-ep8-result.json`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-offline-grpo-ep8 --point 6144x8
```

Runs on 8x H100 in 4 minutes per launch on the Halo container after downloading `google/gemma-4-26B-A4B-it` and `openbmb/UltraFeedback`.

## What it builds on

- Halo (`https://github.com/whitecircle/halo`) offline GRPO trainer, `HeadProjector`, `sdpa_flex_sliding`, PyTorch FlexAttention, Triton, and `AdamWBF16`.
- `google/gemma-4-26B-A4B-it` (`https://huggingface.co/google/gemma-4-26B-A4B-it`).

## Limits

Chunked unpadded completion log-probs activate for offline GRPO text runs on FlashAttention and `sdpa_flex_sliding` models without vision inputs. Consensus selective gradient checkpointing skips checkpointing only when all distributed ranks report sufficient free HBM headroom. Batched FlexAttention targets `batch > 1` sliding and masked layers, and `flash512_varlen` targets `head_dim=512` causal global layers.

## Acknowledgment

- Rules read and accepted by: @valtteri-hashlist, 2026-12-01
