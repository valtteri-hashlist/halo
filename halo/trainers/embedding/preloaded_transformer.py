"""sentence-transformers adapters. ST's ``Transformer`` reloads from a path, discarding the EP/TP patches, and its
``gradient_checkpointing_*`` lack the keywords transformers' trainer passes."""

import inspect
from contextlib import nullcontext

import torch
from sentence_transformers.base.model import BaseModel
from sentence_transformers.base.modules.input_module import InputModule
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from halo.checkpoint.config_export import finalize_exported_config
from halo.checkpoint.parallel.writing import save_pretrained_on_save_rank
from halo.checkpoint.weights_source import config_schema_source, weights_read_at
from halo.models.attention.sdpa_flex_sliding import (
    SDPA_FLEX_SLIDING,
    _PackedVarlenMask,
    packed_varlen_attention_context,
)
from halo.models.attention.selection import effective_attn_implementation, is_flash_attn_implementation
from halo.models.segment_markers import segment_markers_for

# Private key carried from fused multi-column losses to pool packed varlen hidden states directly.
VARLEN_POOLING_KEY = "_halo_varlen_pooling"
# Pooling modes that reduce packed ``[total_tokens, H]`` directly into ``[N_docs, 1, H]`` without scattering pads.
VARLEN_DIRECT_POOLING_MODES = frozenset({"lasttoken", "cls", "mean"})
# Extra feature keys that require the unmodified padded forward path.
_UNSUPPORTED_VARLEN_KEYS = frozenset({"inputs_embeds", "position_ids", "token_type_ids", "cu_seq_lens_q"})


def _pool_varlen_hidden(flat_hidden: torch.Tensor, cu_seq_lens: torch.Tensor, pooling_mode: str) -> torch.Tensor:
    """Reduce flat ``[total_tokens, H]`` hidden states to ``[N_docs, 1, H]`` matching sentence-transformers' Pooling."""
    if pooling_mode == "lasttoken":
        indices = cu_seq_lens[1:].to(torch.long) - 1
        return flat_hidden.index_select(0, indices).unsqueeze(1)
    if pooling_mode == "cls":
        indices = cu_seq_lens[:-1].to(torch.long)
        return flat_hidden.index_select(0, indices).unsqueeze(1)
    if pooling_mode == "mean":
        lengths = cu_seq_lens.diff().to(torch.long)
        segment_ids = torch.repeat_interleave(
            torch.arange(lengths.numel(), device=flat_hidden.device, dtype=torch.long), lengths
        )
        summed = flat_hidden.new_zeros((lengths.numel(), flat_hidden.size(-1)))
        summed.index_add_(0, segment_ids, flat_hidden)
        return (summed / lengths.unsqueeze(1).to(flat_hidden.dtype)).unsqueeze(1)
    raise ValueError(f"Unsupported varlen direct pooling mode: {pooling_mode!r}")


class PreloadedTransformer(InputModule):
    """sentence-transformers' Transformer module over a pre-loaded backbone, held as ``auto_model``."""

    config_file_name: str = "sentence_bert_config.json"
    config_keys: list = ["max_seq_length", "do_lower_case"]

    def __init__(
        self,
        auto_model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        max_seq_length: int = 512,
        do_lower_case: bool = False,
    ) -> None:
        super().__init__()
        self.auto_model = auto_model
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.do_lower_case = do_lower_case
        self._segment_markers = segment_markers_for(self.auto_model.config)

        forward_params = set(inspect.signature(self.auto_model.forward).parameters)
        self.model_forward_params = forward_params | {
            "input_ids",
            "attention_mask",
            "token_type_ids",
            "inputs_embeds",
        }

    def supports_varlen_unpad(self) -> bool:
        """True when the backbone isolates packed documents via varlen ``cu_seq_lens`` without extra hidden outputs."""
        if getattr(self.auto_model.config, "output_hidden_states", False):
            return False
        attn_impl = effective_attn_implementation(self.auto_model.config)
        return is_flash_attn_implementation(attn_impl) or attn_impl == SDPA_FLEX_SLIDING

    def _run_varlen_backbone(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seq_lens: torch.Tensor,
        max_length: int,
        **kwargs,
    ):
        attn_impl = effective_attn_implementation(self.auto_model.config)
        call_kwargs: dict[str, torch.Tensor | int | bool] = {
            "input_ids": input_ids,
            "position_ids": position_ids,
            "use_cache": False,
        }
        if is_flash_attn_implementation(attn_impl):
            call_kwargs["cu_seq_lens_q"] = call_kwargs["cu_seq_lens_k"] = cu_seq_lens
            call_kwargs["max_length_q"] = call_kwargs["max_length_k"] = max_length
        elif attn_impl == SDPA_FLEX_SLIDING:
            packed_mask = _PackedVarlenMask(cu_seq_lens, max_length)
            layer_types = getattr(self.auto_model.config.get_text_config(), "layer_types", None)
            if layer_types:
                call_kwargs["attention_mask"] = dict.fromkeys(set(layer_types), packed_mask)
        if self._segment_markers.seq_idx:
            doc_ids = torch.arange(cu_seq_lens.numel() - 1, device=cu_seq_lens.device, dtype=torch.int32)
            call_kwargs["seq_idx"] = torch.repeat_interleave(doc_ids, cu_seq_lens.diff()).unsqueeze(0)
        ctx = (
            packed_varlen_attention_context(cu_seq_lens, max_length)
            if attn_impl == SDPA_FLEX_SLIDING
            else nullcontext()
        )
        with ctx:
            return self.auto_model(**call_kwargs, **kwargs, return_dict=True)

    def _forward_prepacked_varlen(self, features: dict[str, torch.Tensor], **kwargs) -> dict[str, torch.Tensor]:
        cu_seq_lens = features.pop("cu_seq_lens_q")
        features.pop("cu_seq_lens_k", None)
        pooling_mode = features.pop(VARLEN_POOLING_KEY)
        outputs = self._run_varlen_backbone(
            features["input_ids"],
            features["position_ids"],
            cu_seq_lens,
            int(features["max_length_q"]),
            **kwargs,
        )
        pooled = _pool_varlen_hidden(outputs[0][0], cu_seq_lens, pooling_mode)
        features["token_embeddings"] = pooled
        features["attention_mask"] = torch.ones((pooled.size(0), 1), dtype=torch.long, device=pooled.device)
        return features

    def _try_forward_unpadded(self, features: dict[str, torch.Tensor], **kwargs) -> dict[str, torch.Tensor] | None:
        if not self.supports_varlen_unpad() or any(k in features for k in _UNSUPPORTED_VARLEN_KEYS):
            return None
        input_ids = features.get("input_ids")
        attention_mask = features.get("attention_mask")
        if (
            not isinstance(input_ids, torch.Tensor)
            or not isinstance(attention_mask, torch.Tensor)
            or input_ids.ndim != 2
            or attention_mask.shape != input_ids.shape
            or input_ids.size(1) < 2
        ):
            return None
        mask_bool = attention_mask.bool()
        lengths = mask_bool.sum(dim=1)
        min_len = int(lengths.min().item())
        total_real = int(lengths.sum().item())
        if min_len < 1 or total_real == input_ids.numel():
            return None
        flat_input_ids = input_ids[mask_bool].unsqueeze(0)
        position_ids = (
            torch.arange(input_ids.size(1), device=input_ids.device, dtype=torch.long)
            .unsqueeze(0)
            .expand_as(input_ids)[mask_bool]
            .unsqueeze(0)
        )
        cu_seq_lens = torch.zeros(input_ids.size(0) + 1, dtype=torch.int32, device=input_ids.device)
        cu_seq_lens[1:] = lengths.cumsum(0, dtype=torch.int32)
        max_len = int(lengths.max().item())
        outputs = self._run_varlen_backbone(flat_input_ids, position_ids, cu_seq_lens, max_len, **kwargs)
        flat_hidden = outputs[0][0]
        token_embeddings = flat_hidden.new_zeros((*input_ids.shape, flat_hidden.size(-1)))
        token_embeddings[mask_bool] = flat_hidden
        features["token_embeddings"] = token_embeddings
        return features

    def forward(self, features: dict[str, torch.Tensor], **kwargs) -> dict[str, torch.Tensor]:
        if VARLEN_POOLING_KEY in features:
            return self._forward_prepacked_varlen(features, **kwargs)
        unpadded = self._try_forward_unpadded(features, **kwargs)
        if unpadded is not None:
            return unpadded
        trans_features = {k: v for k, v in features.items() if k in self.model_forward_params}
        outputs = self.auto_model(**trans_features, **kwargs, return_dict=True)

        token_embeddings = outputs[0]  # last_hidden_state
        features["token_embeddings"] = token_embeddings

        if self.auto_model.config.output_hidden_states and "hidden_states" in outputs:
            features["all_layer_embeddings"] = outputs["hidden_states"]

        return features

    def preprocess(
        self,
        inputs: list[str] | list[dict] | list[tuple[str, str]],
        prompt: str | None = None,
        padding: str | bool = True,
        max_length: int | None = None,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        """As ST's ``Transformer.preprocess``: ``prompt`` prepended to each text (a pair's first), the collator's
        per-batch ``max_length`` over ``max_seq_length``, other hints ignored."""
        if prompt:
            inputs = [(prompt + text[0], *text[1:]) if isinstance(text, tuple) else prompt + text for text in inputs]
        output: dict = {}
        if isinstance(inputs[0], str):
            to_tokenize = [inputs]
        elif isinstance(inputs[0], dict):
            to_tokenize = []
            output["text_keys"] = []
            for lookup in inputs:
                text_key, text = next(iter(lookup.items()))
                to_tokenize.append(text)
                output["text_keys"].append(text_key)
            to_tokenize = [to_tokenize]
        else:
            batch1, batch2 = [], []
            for text_tuple in inputs:
                batch1.append(text_tuple[0])
                batch2.append(text_tuple[1])
            to_tokenize = [batch1, batch2]

        to_tokenize = [[str(s).strip() for s in col] for col in to_tokenize]
        if self.do_lower_case:
            to_tokenize = [[s.lower() for s in col] for col in to_tokenize]

        output.update(
            self.tokenizer(
                *to_tokenize,
                padding=padding,
                truncation="longest_first",
                return_tensors="pt",
                max_length=max_length if max_length is not None else self.max_seq_length,
            )
        )
        return output

    def get_embedding_dimension(self) -> int:
        return self.auto_model.config.get_text_config().hidden_size

    def save(self, output_path: str, **kwargs) -> None:
        """For EP/TP, the trainer handles saving."""
        with save_pretrained_on_save_rank(self.auto_model):
            self.auto_model.save_pretrained(output_path)
        finalize_exported_config(
            self.auto_model.config,
            output_path,
            source=config_schema_source(self.auto_model),
            revision=weights_read_at(self.auto_model),
        )
        self.tokenizer.save_pretrained(output_path)
        self.save_config(output_path)

    @classmethod
    def load(cls, model_name_or_path: str, **kwargs):
        raise NotImplementedError(
            "PreloadedTransformer cannot be loaded standalone. "
            "Use load_distributed_model() and construct the SentenceTransformer manually."
        )

    def __repr__(self) -> str:
        return (
            f"PreloadedTransformer("
            f"{{max_seq_length: {self.max_seq_length}, "
            f"architecture: {self.auto_model.__class__.__name__}}})"
        )


def _transformers_model(self) -> PreTrainedModel:
    model = self.transformers_model
    if model is None:
        raise ValueError("gradient_checkpointing is on, but this SentenceTransformer holds no transformers model")
    return model


def _gradient_checkpointing_enable(
    self, gradient_checkpointing_kwargs=None, every_n_layers: int = 1, offload: bool = False
) -> None:
    _transformers_model(self).gradient_checkpointing_enable(
        gradient_checkpointing_kwargs, every_n_layers=every_n_layers, offload=offload
    )


def _gradient_checkpointing_disable(self) -> None:
    _transformers_model(self).gradient_checkpointing_disable()


def patch_sentence_transformer_gradient_checkpointing() -> None:
    """ST's ``gradient_checkpointing_enable`` / ``_disable`` lack transformers' ``every_n_layers`` and ``offload``, so
    route them to the pipeline's transformers model. Idempotent."""
    BaseModel.gradient_checkpointing_enable = _gradient_checkpointing_enable
    BaseModel.gradient_checkpointing_disable = _gradient_checkpointing_disable
