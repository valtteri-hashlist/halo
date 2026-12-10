# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `opt-gpt-oss`
- Model: `unsloth/gpt-oss-20b-BF16`
- Category (optimization tracks): `other`
- Reference row (optimization tracks): `gpt-oss-20b-embedding-ep8`
- Best-use tracks: none
- Team lead: `@valtteri-hashlist`
- Branch of the public fork that holds the final code: `opt-gpt-oss`

## What changed and why

In Halo embedding training with `sentence-transformers`, `PreloadedTransformer` forwarded padded 2D batches through every decoder and MoE layer. On `gpt-oss-20b-embedding-ep8`, variable-length GooAQ questions and answers carry heavy right-padding, so padding tokens consume FlashAttention, linear projection, and DeepEP all-to-all dispatch work across all 8 GPUs.

This change introduces two targeted optimizations:

- **Per-column varlen unpadding** (`halo/trainers/embedding/preloaded_transformer.py`): detects padded 2D batches on FlashAttention backbones, compacts real tokens into a `[1, N]` sequence with `cu_seq_lens_q/k`, `max_length_q/k`, preserved column `position_ids`, and `seq_idx` markers where needed, runs the backbone without padding tokens, and scatters real hidden states back for `Pooling`. Keeping each text column as its own unpadded forward preserves exact step-1 loss parity across all 8 EP ranks.
- **SM90 multi-tensor AdamWBF16** (`halo/optimizers/adamw_bf16.py`, `tests/cpu/optimizers/test_adamw_bf16_fused_launch.py`): adds Hopper SM90 to `_MULTI_TENSOR_LAUNCH_CAPABILITIES` so BF16 optimizer steps coalesce per-parameter Triton kernel launches on H100.

## Result

Measured via `scripts/benchmarks/reference/compare.py run gpt-oss-20b-embedding-ep8 --base d18283633f241412d888c2d9a3c3858698be38bd` on 8x NVIDIA H100 80GB (`a3-highgpu-8g`) over 100 steps with 1 discarded warm-up launch and 3 interleaved repeats per side at seed 42:

- **Geomean throughput**: `41.6 -> 53.3` samples/s/GPU, **`1.2816x`** (`+28.16%`), with 2 of 2 points outside noise.
- **`seq 512, batch 8`**: `23.1 -> 26.7` samples/s/GPU (`1.1568x`, `+15.68%`, noise margin `0.0483`, peak `24.3 -> 24.3` GiB, step-1 grad norm `437.7 -> 418.1`).
- **`seq 512, largest batch that fits (46)`**: `74.9 -> 106.4` samples/s/GPU (`1.4198x`, `+41.98%`, noise margin `0.0199`, peak `40.3 -> 28.9` GiB, step-1 grad norm `228.2 -> 227.5`).
- **Checks**: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, and `signals` passed on every repeat, with `410/410` updated parameters matching base at batch 46 (`398/404` at batch 8).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-embedding-ep8 --point 512x46
```

Runs on 8x H100 in 3 minutes per launch on the Halo container after downloading `unsloth/gpt-oss-20b-BF16` and `sentence-transformers/gooaq`.

## What it builds on

- Halo (`https://github.com/whitecircle/halo`) `PreloadedTransformer`, `segment_markers_for`, FlashAttention-3 varlen path, and `AdamWBF16`.
- `unsloth/gpt-oss-20b-BF16` (`https://huggingface.co/unsloth/gpt-oss-20b-BF16`).

## Limits

Varlen unpadding applies to 2D padded text batches on FlashAttention backbones when `output_hidden_states` is disabled and no `inputs_embeds`, `position_ids`, `token_type_ids`, or `cu_seq_lens_q` are pre-supplied. Unpadded batches and non-FlashAttention backends keep the unmodified padded forward path.

## Acknowledgment

- Rules read and accepted by: @valtteri-hashlist, 2026-12-01
