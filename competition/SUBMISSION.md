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

For raw-text preparation with HuggingFace fast tokenizers, Halo normally wraps each example in Python dictionaries and executes `datasets.map` across forked workers with Arrow IPC serialization. `_tokenize_text_fast` in `halo/data/preprocessed/tokenization.py` calls Rust `tokenizers.Tokenizer.encode_batch_fast` across GIL-free worker threads when `TOKENIZERS_PARALLELISM` is disabled or Rayon when enabled, packs `input_ids` and vectorized `attention_mask` arrays directly into Arrow tables, and writes cache files atomically through `write_arrow_stream_dataset`.

Alongside the fast tokenization path, `coordinated_pack` in `halo/data/pipeline/coordinated_map.py` replaces forked worker maps with threaded `pa.Table.slice` packing over `_PACK_BATCH_ROWS` batches, and `load_dataset_from_source` in `halo/data/sources/loading.py` reads local `.parquet` inputs straight through `pyarrow.parquet.read_table`. Both reference benchmarks match baseline outputs bit-for-bit on `content_sha256` and block digests.

## Result

Measured via `scripts/benchmarks/reference/compare.py run mistral-small-4-tokenization-cpu16 --base 2ffbfc15639dc288163214618e17a2e76d63c1fa` on GCP `c2-standard-30` Intel Xeon CPU with 16 map workers pinned to CPUs 0-15 across 3 interleaved repeats per side plus 1 discarded warm-up launch per side:

- `mistral-small-4-tokenization-cpu16`: `3,150,057.2 -> 5,964,392.8` text-tokens/s, `1.8934x` or `+89.34%`, outside the `0.0472` noise margin, with `inputs` and `batch_digests` passing on every repeat.
- `mistral-small-4-data-processing-cpu16`: `2,491.2 -> 4,124.6` rows/s, `1.6557x` or `+65.57%`, outside the `0.0685` noise margin, with `inputs` and `batch_digests` passing on every repeat over `22,345` packed rows and `91,192,682` tokens.
- Per-repeat rates for `mistral-small-4-tokenization-cpu16`: baseline `3,150,057.2`, `3,169,609.7`, and `2,995,804.9` text-tokens/s, and head `5,964,392.8`, `5,991,954.7`, and `5,860,574.8` text-tokens/s.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

Requires 16 pinned CPUs, no GPUs, and roughly 1 minute per launch on the Halo container after the HuggingFace tokenizer and FineWeb-Edu sample are fetched.

## What it builds on

Nothing beyond Halo's existing PyArrow, HuggingFace `tokenizers`, and dataset pipeline infrastructure.

## Limits

`_tokenize_text_fast` targets `mode == "text"` with `tokenizer_backend == "hf"` backed by a Rust `tokenizers.Tokenizer`. Chat rendering, completion-only masking, `gigatoken`, and slow Python tokenizers fall back cleanly to Halo's existing `coordinated_map` path. Measured on CPU-only `c2-standard-30` rather than a GPU node.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @valtteri-hashlist, 2026-12-01
