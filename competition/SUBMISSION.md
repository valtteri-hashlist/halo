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

- `mistral-small-4-tokenization-cpu16`: `2,934,813.7 -> 5,920,174.0` text-tokens/s, `2.0172x` or `+101.72%`, outside the `0.0719` noise margin, with `inputs` and `batch_digests` passing on every repeat.
- `mistral-small-4-data-processing-cpu16`: `2,438.3 -> 4,142.3` rows/s, `1.6989x` or `+69.89%`, outside the `0.0253` noise margin, with `inputs` and `batch_digests` passing on every repeat.
- Per-repeat rates for `mistral-small-4-tokenization-cpu16`: baseline `2,934,813.7`, `2,889,821.0`, and `2,995,364.9` text-tokens/s, and head `6,098,401.3`, `5,865,939.8`, and `5,920,174.0` text-tokens/s.
- Per-repeat rates for `mistral-small-4-data-processing-cpu16`: baseline `2,438.3`, `2,377.4`, and `2,438.4` rows/s, and head `4,094.2`, `4,142.3`, and `4,146.6` rows/s.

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
