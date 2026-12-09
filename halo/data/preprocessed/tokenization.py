"""Offline tokenization of a corpus: text and VLM rows to input_ids, attention_mask and baked labels."""

import concurrent.futures
import functools
import logging
import multiprocessing
import os
import tempfile
import uuid
from collections.abc import Callable
from typing import Any

import datasets
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as pa_ipc
import tokenizers
import torch

try:
    import awkward as ak
    import gigatoken
except ImportError:
    ak = None
    gigatoken = None
from datasets import Dataset, Features
from jinja2 import TemplateError
from PIL import UnidentifiedImageError
from PIL.Image import DecompressionBombError
from transformers import AutoConfig, PreTrainedTokenizer

from halo.data.completion_spans import (
    PACKED_SPAN_POLICY,
    PADDED_SPAN_POLICY,
    SpanBounds,
    build_training_labels,
    mask_batch_to_completion_spans,
    resolve_span_bounds,
)
from halo.data.conversation import TEMPLATE_COLUMN_KNOBS, reject_unsupported_media_parts, resolve_json_value
from halo.data.pipeline.coordinated_map import (
    coordinated_filter,
    coordinated_map,
    ensure_cache_dir,
    resolve_map_num_proc,
    run_load_rank_first,
    write_arrow_stream_dataset,
)
from halo.data.pipeline.map_cache_key import map_cache_file_name, stamp_cache_key
from halo.data.pipeline.rejected_rows import is_valid_example, report_rejected_rows
from halo.data.pipeline.text_rows import build_chat_row_processor, build_text_row_processor, text_render_kwargs
from halo.data.pipeline.vlm_rows import build_vlm_history
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template
from halo.data.vlm_render import (
    VLM_GRID_COLUMNS,
    VLM_OUTPUT_FEATURES,
    render_vlm_training_text,
    resolve_image_token_ids,
    run_vlm_processor,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.model_preparation import find_generation_config
from halo.model_loading.tokenizer_backend import install_processor_backend, resolve_tokenizer_backend
from halo.model_loading.tokenizer_setup import (
    record_special_token_id,
    reject_unrendered_reasoning_effort,
    resolve_tokenizer,
)
from halo.runtime.filesystem import is_fs_load_rank
from halo.runtime.ranks import get_global_rank, get_local_world_size

logger = logging.getLogger(__name__)

# Per-row data failures, dropped with a warning. Image errors are named rather than ``OSError``, so a full disk aborts.
_VLM_ROW_DATA_ERRORS = (
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    FileNotFoundError,
    UnidentifiedImageError,
    DecompressionBombError,
    TemplateError,
)

# Rows the fully-masked-labels refusal probes at each end of a baked split.
_LABEL_PROBE_ROWS = 64


def _completion_only_labels(
    input_ids: list[int],
    tokenizer: PreTrainedTokenizer,
    assistant_template: str,
    response_token_ids: list[int],
    eos_token_ids: frozenset[int],
    extra_ignore_token_ids: tuple[int, ...] = (),
    span_policy: dict[str, bool] = PADDED_SPAN_POLICY,
    span_bounds: SpanBounds | None = None,
) -> list[int]:
    """By the span rule every runtime collator labels through, so a baked row masks exactly like an untouched one;
    ``span_policy`` is that collator's, ``extra_ignore_token_ids`` (image tokens) are masked on top."""
    ids = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0)
    batch = {"input_ids": ids, "labels": ids.clone()}
    batch = mask_batch_to_completion_spans(
        batch,
        response_token_ids,
        eos_token_ids,
        train_on_last_assistant_only=False,
        response_prompt_template=assistant_template,
        tokenizer=tokenizer,
        span_policy=span_policy,
        extra_ignore_token_ids=extra_ignore_token_ids,
        span_bounds=span_bounds,
    )
    return batch["labels"][0].tolist()


def resolve_label_eos_token_ids(config: PreprocessingConfig, tokenizer: PreTrainedTokenizer) -> frozenset[int]:
    """The bake's turn terminators, which close a row's last assistant turn and end a completion span: what
    :func:`~halo.data.turn_markers.resolve_eos_token_ids` reads off the checkpoint's model and generation configs, as
    a run reads them off its model once it has recorded an ``eos_token`` override on both. An unreadable model config
    raises: GLM-4's turn terminators are listed only there."""
    hf_config = AutoConfig.from_pretrained(config.model_name_or_path, trust_remote_code=config.trust_remote_code)
    generation_config = find_generation_config(config.model_name_or_path)
    if config.eos_token:
        for level in (hf_config, generation_config):
            if level is not None:
                record_special_token_id(level, "eos_token_id", tokenizer.eos_token_id)
    return resolve_eos_token_ids(tokenizer, hf_config, generation_config)


def _drop_rejected_rows(
    tokenized: Dataset,
    config: PreprocessingConfig,
    split_name: str,
    *,
    stage: str,
    cause: str,
    context: str,
) -> Dataset:
    """Refuses a split that lost every row: a config error, and ``cause`` names the ones that apply to ``stage``."""
    original_len = len(tokenized)
    tokenized = coordinated_filter(
        tokenized,
        is_valid_example,
        desc=f"filtering {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
    )
    filtered_len = len(tokenized)

    if original_len > 0 and filtered_len == 0:
        raise ValueError(
            f"Every example in the '{split_name}' split was dropped during {stage} "
            f"({original_len} → 0). The usual cause is {cause}, not max_length={config.max_length}. "
            f"Inspect one raw example against the config."
        )

    report_rejected_rows(original_len, filtered_len, context)
    return tokenized


def _reject_fully_masked_labels(tokenized: Dataset, split_name: str) -> None:
    """A mistyped assistant template masks everything without tripping the ``input_ids`` filters. Head and tail are
    probed, since an ordered dataset may open with legitimately masked rows."""
    total = len(tokenized)
    if total == 0 or "labels" not in tokenized.column_names:
        return
    indices = list(range(min(total, _LABEL_PROBE_ROWS)))
    if total > _LABEL_PROBE_ROWS:
        indices += list(range(max(total - _LABEL_PROBE_ROWS, _LABEL_PROBE_ROWS), total))
    probe = tokenized.select(indices)
    if all(all(v == LABEL_IGNORE_INDEX for v in row) for row in probe["labels"]):
        raise ValueError(
            f"Every probed label in '{split_name}' ({len(probe)} rows from head and tail) is "
            f"the ignore index ({LABEL_IGNORE_INDEX}): the assistant_message_template never "
            f"matched a rendered assistant turn, so this dataset would train ZERO tokens. "
            f"Check the template against the tokenizer's chat template before re-preprocessing."
        )


def _row_processor(
    config: PreprocessingConfig, tokenizer: PreTrainedTokenizer, eos_token_ids: frozenset[int] | None
) -> Callable:
    """A packed raw-text artifact leaves the overflow to the strategy."""
    if config.mode == "text":
        return build_text_row_processor(
            tokenizer=tokenizer,
            max_length=config.max_length,
            text_field=config.text_field,
            append_eos=config.append_eos,
            truncate=not config.pack_sequences,
        )
    return build_chat_row_processor(
        tokenizer=tokenizer,
        max_length=config.max_length,
        add_generation_prompt=False,
        eos_token_ids=eos_token_ids,
        **text_render_kwargs(config),
    )


def _bake_labels(
    tokenized: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str,
    eos_token_ids: frozenset[int] | None,
) -> Dataset:
    """Baked for good (the artifact's collators only pad): completion-only under the span policy of the collator that
    would have masked them, else none. Stored at ``input_ids``' integer width, which inference would widen."""
    if not config.train_on_completions_only:
        return tokenized
    marker = config.assistant_message_template
    response_token_ids = tokenize_response_template(marker, tokenizer)
    span_bounds = resolve_span_bounds(tokenizer, marker, eos_token_ids)
    span_policy = PACKED_SPAN_POLICY if config.pack_sequences else PADDED_SPAN_POLICY
    return coordinated_map(
        tokenized,
        lambda x: {
            "labels": _completion_only_labels(
                x["input_ids"],
                tokenizer,
                marker,
                response_token_ids,
                eos_token_ids=eos_token_ids,
                span_bounds=span_bounds,
                span_policy=span_policy,
            )
        },
        desc=f"masking completions in {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
        features=Features({**tokenized.features, "labels": tokenized.features["input_ids"]}),
        # Two artifacts of one corpus can differ by the span policy alone.
        cache_key_extras={
            "completion_only": True,
            "assistant_template": marker,
            "eos_token_ids": sorted(eos_token_ids),
            "span_policy": span_policy,
        },
    )


_FAST_TEXT_CHUNK_ROWS = 16
_FORK_MIN_ROWS = 1024
_GIGATOKEN_MIN_ROWS = 256
_FORK_TOKENIZE_STATE: tuple[Any, ...] | None = None
_GIGATOKEN_CACHE: dict[str, Any] = {}
_GIGATOKEN_PROBES = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
)


def _resolve_gigatoken_encoder(tokenizer: PreTrainedTokenizer, backend: tokenizers.Tokenizer) -> Any | None:
    """Return a verified :class:`gigatoken.Tokenizer` matching ``backend`` bit-for-bit on probe strings, or None."""
    if gigatoken is None or ak is None:
        return None
    cache_key = getattr(tokenizer, "name_or_path", "") or str(id(backend))
    if cache_key in _GIGATOKEN_CACHE:
        return _GIGATOKEN_CACHE[cache_key]
    try:
        gt = gigatoken.Tokenizer(tokenizer)
        probes = list(_GIGATOKEN_PROBES)
        specials = [tok for tok in getattr(tokenizer, "all_special_tokens", ()) if isinstance(tok, str)]
        if specials:
            probes.append(" text between ".join(specials[:8]))
        expected = [enc.ids for enc in backend.encode_batch_fast(probes, add_special_tokens=False)]
        actual = gt.encode_batch(probes, parallel=False).tolist()
        verified = gt if actual == expected else None
    except Exception:
        verified = None
    _GIGATOKEN_CACHE[cache_key] = verified
    return verified


def _gigatoken_encode_column(
    text_col: pa.Array,
    gt: Any,
    eos_id: int | None,
    add_eos: bool,
    truncate: bool,
    cap: int,
    *,
    include_mask: bool,
    parallel: bool,
) -> pa.Table:
    """Zero-copy Arrow string column -> gigatoken bulk Rust BPE -> Arrow ``input_ids`` (and optional mask)."""
    non_empty = pc.and_(pc.is_valid(text_col), pc.greater(pc.binary_length(text_col), 0))
    filtered = pc.filter(text_col, non_empty)
    if len(filtered) == 0:
        return _ids_to_arrow([], [], include_mask=include_mask)

    ak_texts = ak.from_arrow(filtered.cast(pa.large_string()))
    gt_ak = gt.encode_batch(ak_texts, parallel=parallel)
    if truncate:
        gt_ak = ak.to_packed(gt_ak[:, :cap])

    layout = gt_ak.layout
    offsets = np.asarray(layout.offsets.data, dtype=np.int64)
    values = np.asarray(layout.content.data, dtype=np.int32)
    if offsets[0] != 0 or int(offsets[-1]) != len(values):
        values = values[int(offsets[0]) : int(offsets[-1])]
        offsets = offsets - offsets[0]

    if add_eos:
        values = np.insert(values, offsets[1:], np.int32(eos_id))
        offsets = offsets + np.arange(len(offsets), dtype=np.int64)
    else:
        lengths = np.diff(offsets)
        if not np.all(lengths > 0):
            keep = lengths > 0
            if not np.any(keep):
                return _ids_to_arrow([], [], include_mask=include_mask)
            offsets = np.concatenate(([0], np.cumsum(lengths[keep], dtype=np.int64)))

    list_cls = pa.LargeListArray if int(offsets[-1]) > 2_147_483_647 else pa.ListArray
    offset_type = pa.int64() if list_cls is pa.LargeListArray else pa.int32()
    offsets_arr = pa.array(offsets, type=offset_type)
    ids_col = list_cls.from_arrays(offsets_arr, pa.array(values, type=pa.int32()))
    if not include_mask:
        return pa.table({"input_ids": ids_col})
    mask_col = list_cls.from_arrays(offsets_arr, pa.array(np.ones(len(values), dtype=np.int8)))
    return pa.table({"input_ids": ids_col, "attention_mask": mask_col})


def _shm_temp_dir(min_free_bytes: int = 2 << 30) -> str:
    if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
        stat = os.statvfs("/dev/shm")
        if stat.f_bavail * stat.f_frsize >= min_free_bytes:
            return "/dev/shm"
    return tempfile.gettempdir()


def _can_fork_pool(workers: int) -> bool:
    if workers <= 1 or "fork" not in multiprocessing.get_all_start_methods():
        return False
    return not multiprocessing.current_process().daemon


def _encodings_to_arrow(
    encodings: list[tokenizers.Encoding],
    eos_id: int | None,
    add_eos: bool,
    truncate: bool,
    cap: int,
    *,
    include_mask: bool = True,
) -> pa.Table:
    """Convert Rust ``Encoding`` objects into an Arrow table matching :func:`build_text_row_processor` and
    :func:`is_valid_example`."""
    ids_batch: list[list[int]] = []
    lengths: list[int] = []
    for enc in encodings:
        ids = enc.ids
        if truncate and len(ids) > cap:
            ids = ids[:cap]
        if add_eos:
            ids.append(eos_id)
        if ids:
            ids_batch.append(ids)
            lengths.append(len(ids))
    return _ids_to_arrow(ids_batch, lengths, include_mask=include_mask)


def _ids_to_arrow(ids_batch: list[list[int]], lengths: list[int], *, include_mask: bool = True) -> pa.Table:
    if not ids_batch:
        cols = {"input_ids": pa.array([], type=pa.list_(pa.int32()))}
        if include_mask:
            cols["attention_mask"] = pa.array([], type=pa.list_(pa.int8()))
        return pa.table(cols)
    ids_col = pa.array(ids_batch, type=pa.list_(pa.int32()))
    if not include_mask:
        return pa.table({"input_ids": ids_col})
    mask_flat = pa.array(np.ones(sum(lengths), dtype=np.int8))
    offsets = pa.array(np.concatenate(([0], np.cumsum(lengths, dtype=np.int64))), type=pa.int32())
    mask_col = pa.ListArray.from_arrays(offsets, mask_flat)
    return pa.table({"input_ids": ids_col, "attention_mask": mask_col})


def _fork_tokenize_slice(bounds: tuple[int, int]) -> str:
    """Encode ``text_col[start:end]`` in Rust ``encode_batch_fast`` (single-threaded per worker, GIL-free across
    forked workers) straight into an Arrow IPC shard."""
    start, end = bounds
    assert _FORK_TOKENIZE_STATE is not None
    text_col, backend, eos_id, add_eos, truncate, cap, include_mask, shm_dir = _FORK_TOKENIZE_STATE
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    texts = [t for t in text_col.slice(start, end - start).to_pylist() if isinstance(t, str) and t]
    if texts:
        encodings = backend.encode_batch_fast(texts, add_special_tokens=False)
        table = _encodings_to_arrow(encodings, eos_id, add_eos, truncate, cap, include_mask=include_mask)
    else:
        table = _ids_to_arrow([], [], include_mask=include_mask)
    path = os.path.join(shm_dir, f"halo-tok-{os.getpid()}-{uuid.uuid4().hex}.arrow")
    ipc_opts = pa_ipc.IpcWriteOptions(use_threads=False)
    with pa.OSFile(path, "wb") as sink, pa_ipc.new_stream(sink, table.schema, options=ipc_opts) as writer:
        writer.write_table(table)
    return path


def _encode_text_chunk_to_arrow(
    texts: list[str],
    backend: tokenizers.Tokenizer,
    eos_id: int | None,
    add_eos: bool,
    truncate: bool,
    cap: int,
    *,
    include_mask: bool = True,
) -> pa.Table:
    """Encode ``texts`` with Rust ``tokenizers`` (releasing the GIL) into an Arrow table."""
    return _encodings_to_arrow(
        backend.encode_batch_fast(texts, add_special_tokens=False),
        eos_id,
        add_eos,
        truncate,
        cap,
        include_mask=include_mask,
    )


def _tokenize_text_fast(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str,
) -> Dataset:
    """Parallel Rust tokenization straight into Arrow, avoiding per-row Python/datasets overhead."""
    global _FORK_TOKENIZE_STATE
    backend: tokenizers.Tokenizer = tokenizer.backend_tokenizer
    original_len = len(dataset)
    eos_id = tokenizer.eos_token_id
    add_eos = bool(config.append_eos and eos_id is not None)
    truncate = not config.pack_sequences
    include_mask = not config.pack_sequences
    cap = config.max_length - 1 if add_eos else config.max_length
    workers = resolve_map_num_proc(config.num_proc)
    cause = (
        "a wrong field name (check conversation_field / text_field) or an "
        "assistant_message_template that does not match the rendered assistant turn"
    )
    context = f"tokenization of '{split_name}' (rows over max_length={config.max_length})"
    cache_file_name = map_cache_file_name(
        "fast_text_tokenize",
        _encode_text_chunk_to_arrow,
        dataset,
        f"tokenizing {split_name}",
        {
            "fn_kwargs": {
                "max_length": config.max_length,
                "text_field": config.text_field,
                "append_eos": config.append_eos,
                "pack_sequences": config.pack_sequences,
                "tokenizer": tokenizer,
            }
        },
    )

    def _build_table() -> pa.Table:
        global _FORK_TOKENIZE_STATE
        src = dataset.data if getattr(dataset, "_indices", None) is None else dataset.with_format("arrow")[:]
        total_rows = len(src)
        if total_rows == 0:
            return _ids_to_arrow([], [], include_mask=include_mask)

        raw_col = src.column(config.text_field)
        is_str_col = pa.types.is_string(raw_col.type) or pa.types.is_large_string(raw_col.type)
        gt = (
            _resolve_gigatoken_encoder(tokenizer, backend)
            if is_str_col and total_rows >= _GIGATOKEN_MIN_ROWS
            else None
        )
        if gt is not None:
            table = _gigatoken_encode_column(
                raw_col.combine_chunks(),
                gt,
                eos_id,
                add_eos,
                truncate,
                cap,
                include_mask=include_mask,
                parallel=workers > 1,
            )
        elif _can_fork_pool(workers) and total_rows >= _FORK_MIN_ROWS:
            text_col = src.column(config.text_field).combine_chunks()
            n_workers = min(workers, total_rows)
            n_chunks = min(total_rows, n_workers * 2)
            step = (total_rows + n_chunks - 1) // n_chunks
            slices = [(i, min(i + step, total_rows)) for i in range(0, total_rows, step)]
            shm_dir = _shm_temp_dir()
            _FORK_TOKENIZE_STATE = (text_col, backend, eos_id, add_eos, truncate, cap, include_mask, shm_dir)
            shard_paths: list[str] = []
            try:
                ctx = multiprocessing.get_context("fork")
                with ctx.Pool(processes=n_workers) as pool:
                    shard_paths = pool.map(_fork_tokenize_slice, slices)
                tables = []
                for path in shard_paths:
                    with pa.OSFile(path, "rb") as source, pa_ipc.open_stream(source) as reader:
                        tables.append(reader.read_all())
                table = pa.concat_tables(tables)
            finally:
                _FORK_TOKENIZE_STATE = None
                for path in shard_paths:
                    if os.path.exists(path):
                        os.unlink(path)
        else:
            texts = src.column(config.text_field).to_pylist()
            valid_texts = [t for t in texts if isinstance(t, str) and t]
            if not valid_texts:
                if original_len > 0:
                    raise ValueError(
                        f"Every example in the '{split_name}' split was dropped during tokenization "
                        f"({original_len} → 0). The usual cause is {cause}, not max_length={config.max_length}. "
                        f"Inspect one raw example against the config."
                    )
                return _ids_to_arrow([], [], include_mask=include_mask)

            chunks = [
                valid_texts[i : i + _FAST_TEXT_CHUNK_ROWS] for i in range(0, len(valid_texts), _FAST_TEXT_CHUNK_ROWS)
            ]
            rayon_off = os.environ.get("TOKENIZERS_PARALLELISM", "true").lower() in ("0", "false", "no", "off")
            if rayon_off and workers > 1 and len(chunks) > 1:
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(chunks))) as pool:
                    tables = list(
                        pool.map(
                            lambda c: _encode_text_chunk_to_arrow(
                                c, backend, eos_id, add_eos, truncate, cap, include_mask=include_mask
                            ),
                            chunks,
                        )
                    )
            else:
                encodings = backend.encode_batch_fast(valid_texts, add_special_tokens=False)
                tables = [
                    _encodings_to_arrow(
                        encodings[i : i + _FAST_TEXT_CHUNK_ROWS],
                        eos_id,
                        add_eos,
                        truncate,
                        cap,
                        include_mask=include_mask,
                    )
                    for i in range(0, len(encodings), _FAST_TEXT_CHUNK_ROWS)
                ]
            table = pa.concat_tables(tables)

        filtered_len = len(table)
        if original_len > 0 and filtered_len == 0:
            raise ValueError(
                f"Every example in the '{split_name}' split was dropped during tokenization "
                f"({original_len} → 0). The usual cause is {cause}, not max_length={config.max_length}. "
                f"Inspect one raw example against the config."
            )
        report_rejected_rows(original_len, filtered_len, context)
        return table

    if not datasets.is_caching_enabled() and get_local_world_size() == 1 and get_global_rank() == 0:
        tokenized = Dataset(_build_table())
        stamp_cache_key(tokenized, cache_file_name)
        return tokenized

    cache_path = os.path.join(ensure_cache_dir(), cache_file_name)

    def _run_or_load() -> Dataset:
        if datasets.is_caching_enabled() and os.path.isfile(cache_path):
            return Dataset.from_file(cache_path)
        if is_fs_load_rank():
            return write_arrow_stream_dataset(_build_table(), cache_path)
        return Dataset.from_file(cache_path)

    tokenized = run_load_rank_first(_run_or_load, f"tokenizing {split_name}")
    stamp_cache_key(tokenized, cache_file_name)
    return tokenized


def tokenize_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str = "train",
    *,
    eos_token_ids: frozenset[int] | None = None,
) -> Dataset:
    """Input_ids and attention_mask, plus labels under ``train_on_completions_only``; resolves unset terminators.
    Refuses ``reasoning_effort_field`` under a template that renders no level, as run setup does, since a run training
    the baked rows renders none of them."""
    reject_unrendered_reasoning_effort(tokenizer, config.reasoning_effort_field)
    tokenizer = resolve_tokenizer_backend(tokenizer, config.tokenizer_backend)
    if config.mode != "text" and eos_token_ids is None:
        eos_token_ids = resolve_label_eos_token_ids(config, tokenizer)

    logger.info(f"Tokenizing {split_name} split ({len(dataset)} examples)...")
    if (
        config.mode == "text"
        and config.tokenizer_backend == "hf"
        and isinstance(getattr(tokenizer, "backend_tokenizer", None), tokenizers.Tokenizer)
        and config.text_field in dataset.column_names
    ):
        tokenized = _tokenize_text_fast(dataset, tokenizer, config, split_name)
        tokenized = _bake_labels(tokenized, tokenizer, config, split_name, eos_token_ids)
        _reject_fully_masked_labels(tokenized, split_name)
        return tokenized

    tokenized = coordinated_map(
        dataset,
        _row_processor(config, tokenizer, eos_token_ids),
        desc=f"tokenizing {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
        # Every source column goes, as at runtime: a source `labels` column would otherwise be baked as targets.
        remove_columns=list(dataset.column_names),
    )
    tokenized = _drop_rejected_rows(
        tokenized,
        config,
        split_name,
        stage="tokenization",
        cause=(
            "a wrong field name (check conversation_field / text_field) or an "
            "assistant_message_template that does not match the rendered assistant turn"
        ),
        context=f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
    )
    tokenized = _bake_labels(tokenized, tokenizer, config, split_name, eos_token_ids)
    _reject_fully_masked_labels(tokenized, split_name)
    return tokenized


def _vision_columns(result: Any) -> dict[str, Any]:
    """Stored form: float16 ``pixel_values`` bytes with their shape, the patch grid as a list."""
    columns = {}
    if "pixel_values" in result:
        pixel_values = result["pixel_values"]
        if hasattr(pixel_values, "numpy"):
            pixel_values = pixel_values.numpy()
        columns["pixel_values"] = pixel_values.astype("float16").tobytes()
        columns["pixel_values_shape"] = list(pixel_values.shape)
    for column in VLM_GRID_COLUMNS:
        if column in result:
            grid = result[column]
            if hasattr(grid, "numpy"):
                grid = grid.numpy()
            columns[column] = grid.tolist() if hasattr(grid, "tolist") else grid
    return columns


def _vlm_labels(
    input_ids: list[int],
    attention_mask: list[int],
    *,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    response_token_ids: list[int] | None,
    image_token_ids: tuple[int, ...],
    eos_token_ids: frozenset[int],
    span_bounds: SpanBounds | None,
) -> list[int]:
    if config.train_on_completions_only:
        return _completion_only_labels(
            input_ids,
            tokenizer,
            config.assistant_message_template,
            response_token_ids,
            extra_ignore_token_ids=image_token_ids,
            eos_token_ids=eos_token_ids,
            span_bounds=span_bounds,
        )
    # The runtime builder, given the row's all-ones mask so its pad-value fallback cannot erase a real EOS at pad==eos.
    return build_training_labels(
        torch.tensor(input_ids, dtype=torch.long),
        tokenizer,
        None,
        False,
        extra_ignore_token_ids=image_token_ids,
        attention_mask=torch.tensor(attention_mask, dtype=torch.long),
    ).tolist()


def tokenize_vlm_row(
    example: dict[str, Any],
    *,
    config: PreprocessingConfig,
    processor: Any,
    tokenizer: PreTrainedTokenizer,
    response_token_ids: list[int] | None,
    image_token_ids: tuple[int, ...],
    eos_token_ids: frozenset[int],
    span_bounds: SpanBounds | None,
) -> dict[str, Any]:
    """Through the runtime VLM path's own builder and renderer, so it tokenizes as an untouched run renders it, its
    last assistant turn closed against ``eos_token_ids`` alike. An empty, over-length or bad-data row becomes the
    all-None row, Arrow-safe because the map pins ``VLM_OUTPUT_FEATURES``. A media part no collator feeds raises
    instead: dropping it would leave an artifact looking whole with those rows gone."""
    reject_unsupported_media_parts(example.get(config.conversation_field), "A row of this VLM bake")
    try:
        raw_conversation = resolve_json_value(example.get(config.conversation_field))
        if not raw_conversation:
            return dict.fromkeys(VLM_OUTPUT_FEATURES)
        history, images = build_vlm_history(
            raw_conversation,
            example.get(config.images_field) if config.images_field else None,
            system_prompt=config.system_prompt,
            model_supports_system_role=config.model_supports_system_role,
        )
        # No truncation: cutting expanded image placeholders desyncs text from vision.
        text = render_vlm_training_text(processor, tokenizer, history, eos_token_ids)
        result = run_vlm_processor(processor, [text], [images], padding=False, truncation=False)
        # Text-only rows may drop such extras, being derivable from input_ids alone.
        unsupported = set(result) - set(VLM_OUTPUT_FEATURES)
        if unsupported and images:
            raise NotImplementedError(
                f"Processor emitted vision keys {sorted(unsupported)} the preprocessed VLM schema "
                "cannot store — train this model family through the runtime VLM path instead."
            )
        input_ids, attention_mask = result["input_ids"], result["attention_mask"]
        input_ids = input_ids[0] if input_ids.dim() == 2 else input_ids
        attention_mask = attention_mask[0] if attention_mask.dim() == 2 else attention_mask
        if input_ids.shape[0] > config.max_length:
            return dict.fromkeys(VLM_OUTPUT_FEATURES)
        output = {
            **dict.fromkeys(VLM_OUTPUT_FEATURES),
            **_vision_columns(result),
            "input_ids": input_ids.tolist(),
            "attention_mask": attention_mask.tolist(),
        }
        output["labels"] = _vlm_labels(
            output["input_ids"],
            output["attention_mask"],
            tokenizer=tokenizer,
            config=config,
            response_token_ids=response_token_ids,
            image_token_ids=image_token_ids,
            eos_token_ids=eos_token_ids,
            span_bounds=span_bounds,
        )
        return output
    except _VLM_ROW_DATA_ERRORS as e:
        logger.warning(f"Dropping VLM example ({type(e).__name__}: {e})")
        return dict.fromkeys(VLM_OUTPUT_FEATURES)


def tokenize_vlm_dataset(
    dataset: Dataset,
    processor: Any,
    config: PreprocessingConfig,
    split_name: str = "train",
    *,
    eos_token_ids: frozenset[int] | None = None,
) -> Dataset:
    """Input_ids with expanded placeholders, attention_mask, labels, fp16 ``pixel_values`` and their patch grid;
    resolves unset terminators."""
    unrendered = [knob for knob in (*TEMPLATE_COLUMN_KNOBS, "interleaved_thinking") if getattr(config, knob)]
    if unrendered:
        raise NotImplementedError(
            f"VLM offline preprocessing does not render {unrendered} — the preprocessed tokenization would silently "
            f"diverge from the runtime render. Train these datasets through the runtime VLM path instead."
        )
    logger.info(f"Tokenizing VLM {split_name} split ({len(dataset)} examples)...")

    processor = install_processor_backend(processor, config.tokenizer_backend)
    tokenizer = resolve_tokenizer(processor)
    if eos_token_ids is None:
        eos_token_ids = resolve_label_eos_token_ids(config, tokenizer)
    tokenize_row = functools.partial(
        tokenize_vlm_row,
        config=config,
        processor=processor,
        tokenizer=tokenizer,
        response_token_ids=(
            tokenize_response_template(config.assistant_message_template, tokenizer)
            if config.train_on_completions_only
            else None
        ),
        # Read once from the full vocab; sorted so the key does not depend on set order.
        image_token_ids=tuple(sorted(resolve_image_token_ids(tokenizer, processor))),
        eos_token_ids=eos_token_ids,
        span_bounds=(
            resolve_span_bounds(tokenizer, config.assistant_message_template, eos_token_ids, template_owner=processor)
            if config.train_on_completions_only
            else None
        ),
    )
    tokenized = coordinated_map(
        dataset,
        tokenize_row,
        desc=f"tokenizing VLM {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
        remove_columns=[col for col in dataset.column_names if col not in VLM_OUTPUT_FEATURES],
        features=VLM_OUTPUT_FEATURES,
        # The key reads ``config`` by type alone, so every field the row reads rides here; the pixel budget lives on
        # the image processor.
        cache_key_extras={
            "max_length": config.max_length,
            "conversation_field": config.conversation_field,
            "system_prompt": config.system_prompt,
            "model_supports_system_role": config.model_supports_system_role,
            "images_field": config.images_field,
            "train_on_completions_only": config.train_on_completions_only,
            "assistant_template": config.assistant_message_template,
            "eos_token_ids": sorted(eos_token_ids),
            "min_pixels": config.min_pixels,
            "max_pixels": config.max_pixels,
        },
    )
    tokenized = _drop_rejected_rows(
        tokenized,
        config,
        split_name,
        stage="VLM tokenization",
        cause=(
            "a wrong field name (check conversation_field), a processor that cannot render the "
            "conversations, or an assistant_message_template that does not match the rendered "
            "assistant turn"
        ),
        context=f"VLM tokenization of '{split_name}'",
    )
    _reject_fully_masked_labels(tokenized, split_name)
    return tokenized
