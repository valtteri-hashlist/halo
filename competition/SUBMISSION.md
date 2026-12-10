# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category (optimization tracks): `async-rl`
- Reference row (optimization tracks): `qwen3-4b-offline-grpo-1gpu`
- Best-use tracks: none
- Team lead: `@valtteri-hashlist`
- Branch of the public fork that holds the final code: `opt-hf`

## What changed and why

For dense text Offline GRPO on Hopper GPUs, Halo defaults to padded SDPA batches with full `[B, C, V]` vocabulary logits and full gradient checkpointing on every decoder layer even when HBM sits mostly idle. On `qwen3-4b-offline-grpo-1gpu`, padded batch 8 forwards waste compute on padding tokens across all layers while leaving half of an 80 GB H100 unused.

This change introduces four coordinated optimizations:

- **FlashAttention-3 varlen microbatch packing** (`halo/trainers/grpo/offline/trainer.py`, `halo/trainers/grpo/packed_forward.py`): detects eligible dense text Offline GRPO runs (`kl_beta == 0`, half-precision weights, no VLM/CP/PP), switches padded `sdpa` to the GPU's preferred FlashAttention backend (`flash_attention_3` on Hopper), packs unpadded rows into one contiguous varlen call, and prebuilds `cu_seq_lens_q/k` and `max_length_q/k` once on CPU instead of re-deriving them per layer.
- **Chunked completion log-probs** (`halo/trainers/grpo/offline/trainer.py`): activates `HeadProjector.logprobs` on the packed completion hidden states so the vocabulary projection runs only over real completion tokens.
- **Adaptive selective gradient checkpointing** (`halo/trainers/grpo/offline/trainer.py`): uncheckpoints trailing decoder layers whose estimated packed activation footprint fits inside free HBM headroom minus a 10 GiB reserve, restoring checkpointing in a `finally` block.
- **SM90 multi-tensor AdamWBF16** (`halo/optimizers/adamw_bf16.py`): adds Hopper SM90 to `_MULTI_TENSOR_LAUNCH_CAPABILITIES` so BF16 optimizer runs coalesce per-parameter Triton launches on H100.

## Result

Measured via `scripts/benchmarks/reference/compare.py run qwen3-4b-offline-grpo-1gpu --base d18283633f241412d888c2d9a3c3858698be38bd` on 1x NVIDIA H100 80GB (`a3-highgpu-1g`) over 100 steps with 1 discarded warm-up launch and 3 interleaved repeats per side at seed 42:

- **Geomean throughput**: `6.87 -> 14.1` samples/s/GPU, **`2.0457x`** (`+104.57%`), with 2 of 2 points outside noise.
- **`seq 6k, batch 1`**: `4.26 -> 5.85` samples/s/GPU (`1.3739x`, `+37.39%`, noise margin `0.0147`, peak `31.5 -> 31.5` GiB, step-1 grad norm `3.3 -> 3.3`).
- **`seq 6k, batch 8`**: `11.1 -> 33.8` samples/s/GPU (`3.0459x`, `+204.59%`, noise margin `0.01`, peak `31.6 -> 45.9` GiB, step-1 grad norm `1.4 -> 1.4`).
- **Checks**: `finite_loss`, `batch_digests`, `step1_loss`, and `loss_mean` passed on every repeat, with `398/398` updated parameters matching base.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x8
```

Runs on 1x H100 in roughly 2 minutes per launch on the Halo container after downloading `Qwen/Qwen3-4B-Instruct-2507` and `openbmb/UltraFeedback`.

## What it builds on

- Halo (`https://github.com/whitecircle/halo`) `LogprobScoringMixin`, `HeadProjector`, `build_packed_rows`, and FlashAttention-3 stack.
- `Qwen/Qwen3-4B-Instruct-2507` (`https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507`).

## Limits

Applies to dense text Offline GRPO runs with `kl_beta == 0`, half-precision weights, FlashAttention-2/3/4 support, and no vision inputs or CP/PP. Adaptive selective checkpointing uses extra free HBM (`45.9` GiB vs `31.6` GiB at batch 8 on an 80 GB H100) while preserving a 10 GiB reserve.

## Acknowledgment

- Rules read and accepted by: @valtteri-hashlist, 2026-12-01
