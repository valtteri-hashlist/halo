# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `opt-mistral`
- Model: `mistralai/Mistral-Small-4-119B-2603`
- Category (optimization tracks): `tokenization`
- Reference row (optimization tracks): `mistral-small-4-tokenization-cpu16`
- Best-use tracks: none
- Team lead: `@valtteri-hashlist`
- Branch of the public fork that holds the final code: `opt-mistral`

## What changed and why

For raw-text preparation with HuggingFace fast tokenizers, Halo routes each row through Python dictionaries and multiprocess `datasets.map` workers with Arrow IPC serialization. `_tokenize_text_fast` in `halo/data/preprocessed/tokenization.py` passes the Arrow string column zero-copy through `awkward` into Halo's pre-installed `gigatoken` bulk Rust BPE encoder after verifying bit-for-bit probe parity against the HF tokenizer, appends EOS tokens with vectorized NumPy insertion into Arrow `ListArray` buffers, skips building `attention_mask` when packing drops it, and falls back to a GIL-free fork pool over `tokenizers.Tokenizer.encode_batch_fast` for tokenizers that do not match on probes.

Alongside tokenization, `coordinated_pack` in `halo/data/pipeline/coordinated_map.py` runs TRL's exact batch packers across a GIL-free fork worker pool using `/dev/shm` Arrow IPC shards, and `load_dataset_from_source` in `halo/data/sources/loading.py` reads local `.parquet` inputs directly through `pyarrow.parquet.read_table`. Both reference rows match baseline outputs bit-for-bit on `content_sha256` and every block digest.

## Result

Measured via `scripts/benchmarks/reference/compare.py run mistral-small-4-tokenization-cpu16 --base 2ffbfc15639dc288163214618e17a2e76d63c1fa` on GCP `a3-highgpu-1g` (1x H100 host, Intel Xeon Platinum 8481C) with 16 map workers pinned to CPUs 0-15 across 3 interleaved repeats per side plus 1 discarded warm-up launch per side:

- `mistral-small-4-tokenization-cpu16`: `3,844,863.5 -> 39,915,756.9` text-tokens/s, `10.3816x` or `+938.16%`, outside the `0.0486` noise margin, with `inputs` and `batch_digests` passing on every repeat.
- `mistral-small-4-data-processing-cpu16`: `3,142.9 -> 12,518.8` rows/s, `3.9832x` or `+298.32%`, outside the `0.0283` noise margin, with `inputs` and `batch_digests` passing on every repeat.
- Per-repeat rates for `mistral-small-4-tokenization-cpu16`: baseline `3,690,585.2`, `3,899,892.9`, and `3,844,863.5` text-tokens/s, and head `39,731,508.6`, `40,314,776.6`, and `39,915,756.9` text-tokens/s.
- Per-repeat rates for `mistral-small-4-data-processing-cpu16`: baseline `3,142.9`, `3,064.0`, and `3,154.7` rows/s, and head `12,648.6`, `12,518.8`, and `12,498.4` rows/s.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

Requires 16 pinned CPUs on the Halo container after the HuggingFace tokenizer and FineWeb-Edu sample are fetched, taking under 1 minute per launch.

## What it builds on

- Halo (`https://github.com/whitecircle/halo`) `awkward`, PyArrow, HuggingFace `tokenizers`, and dataset pipeline infrastructure.
- `mistralai/Mistral-Small-4-119B-2603` (`https://huggingface.co/mistralai/Mistral-Small-4-119B-2603`).
- `gigatoken` (`https://github.com/marcelroed/gigatoken`).

## Limits

`_tokenize_text_fast` targets `mode == "text"` with `tokenizer_backend == "hf"` backed by a Rust `tokenizers.Tokenizer`. Tokenizers that fail `gigatoken` probe parity fall back to the forked HF `encode_batch_fast` pool. Chat rendering, completion-only masking, and slow Python tokenizers fall back to `coordinated_map`. Both CPU preparation rows use 16 pinned CPUs and no GPU compute.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @valtteri-hashlist, 2026-12-01
