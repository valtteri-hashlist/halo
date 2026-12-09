"""Toolkit patches for upstream MuseGlimmer: softcapped completion-masked FLCE, native RMSNorm, fused GLU, centered RMSNorm with residual fusion, BSHD RoPE with folded QK scale, sigmoid-gated attention, and fused addmm LoRA."""

from __future__ import annotations

import logging
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.muse_glimmer.modeling_muse_glimmer as muse_glimmer_modeling
from liger_kernel.transformers import LigerCrossEntropyLoss
from peft.tuners.lora.layer import Linear as LoraLinear
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.llama.modeling_llama import eager_attention_forward

from halo.kernels.fused_glu import resolve_fused_glu_mul
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.muse_glimmer import bshd_rotary_pos_emb, centered_rms_norm, sigmoid_gate_mul
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.head_transform import resolve_head_transform
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_PATCHED_ATTR = "_halo_muse_glimmer_patched"
_LORA_PATCHED_ATTR = "_halo_muse_glimmer_lora_patched"
_GLU_MUL_ATTR = "_halo_muse_glimmer_glu_mul"
_ORIG_LORA_FORWARD = LoraLinear.forward
_ORIG_MLP_FORWARD = muse_glimmer_modeling.MuseGlimmerTextMLP.forward
_ORIG_COND_GEN_FORWARD = muse_glimmer_modeling.MuseGlimmerForConditionalGeneration.forward
_LOSS_ONLY_KWARGS = frozenset(
    {"labels", "shift_labels", "logits_to_keep", "num_items_in_batch", "loss_type", "return_loss"}
)
_HEAD_CE_CHUNK_ROWS = 1024
_GC_HEADROOM_RESERVE_BYTES = 8 * (1024**3)
_GC_BYTES_PER_TOKEN_PER_LAYER = 285_000
_GC_MAX_SKIP_TOKENS = 8192
_CE_LOSS_CACHE: dict[float | None, LigerCrossEntropyLoss] = {}
_HEAD_TRANSFORM_CACHE: dict[tuple[type, float | None, float | None], object] = {}


def _select_uncheckpointed_layers(model: nn.Module, tokens: int, device: torch.device) -> list[nn.Module]:
    """Select trailing checkpointed decoder layers whose saved activations fit inside free HBM headroom."""
    if tokens <= 0 or tokens >= _GC_MAX_SKIP_TOKENS or device.type != "cuda" or not torch.is_grad_enabled():
        return []
    language_model = getattr(model, "language_model", None)
    layers = getattr(language_model, "layers", None)
    if not layers:
        return []
    checkpointed = [layer for layer in layers if getattr(layer, "gradient_checkpointing", False)]
    if not checkpointed:
        return []
    total_mem = torch.cuda.get_device_properties(device).total_memory
    allocated = torch.cuda.memory_allocated(device)
    budget = total_mem - allocated - _GC_HEADROOM_RESERVE_BYTES
    per_layer = tokens * _GC_BYTES_PER_TOKEN_PER_LAYER
    if budget < per_layer:
        return []
    n_skip = min(len(checkpointed), int(budget // per_layer))
    return checkpointed[-n_skip:] if n_skip > 0 else []


def _get_liger_ce_loss(softcap: float | None) -> LigerCrossEntropyLoss:
    ce_loss = _CE_LOSS_CACHE.get(softcap)
    if ce_loss is None:
        ce_loss = LigerCrossEntropyLoss(ignore_index=LABEL_IGNORE_INDEX, reduction="sum", softcap=softcap)
        _CE_LOSS_CACHE[softcap] = ce_loss
    return ce_loss


def _cached_head_transform(model: nn.Module):
    text_cfg = getattr(model.config, "text_config", model.config)
    key = (
        type(model),
        getattr(text_cfg, "output_multiplier", None),
        getattr(text_cfg, "final_logit_softcapping", None),
    )
    transform = _HEAD_TRANSFORM_CACHE.get(key)
    if transform is None:
        transform = resolve_head_transform(model)
        _HEAD_TRANSFORM_CACHE[key] = transform
    return transform


class _ChunkedSoftcapCESum(torch.autograd.Function):
    """Chunked softcapped cross-entropy sum using 1024-row chunks to keep lm_head weight HBM reads minimal."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        logit_scale: float | None,
        softcap: float | None,
    ) -> torch.Tensor:
        ce_loss = _get_liger_ce_loss(softcap)
        n_rows = hidden.shape[0]
        need_w_grad = weight.requires_grad
        grad_hidden = torch.empty_like(hidden)
        grad_weight = torch.zeros_like(weight) if need_w_grad else None
        weight_leaf = weight.detach().requires_grad_(need_w_grad)
        total_loss = hidden.new_zeros((), dtype=torch.float32)

        with torch.enable_grad():
            for start in range(0, n_rows, _HEAD_CE_CHUNK_ROWS):
                end = min(start + _HEAD_CE_CHUNK_ROWS, n_rows)
                h_chunk = hidden[start:end].detach().requires_grad_(True)
                h_in = h_chunk if logit_scale is None else h_chunk * logit_scale
                logits = F.linear(h_in, weight_leaf)
                loss_chunk = ce_loss(logits, targets[start:end])
                if need_w_grad:
                    gh, gw = torch.autograd.grad(loss_chunk, (h_chunk, weight_leaf))
                    grad_weight.add_(gw)
                else:
                    (gh,) = torch.autograd.grad(loss_chunk, (h_chunk,))
                grad_hidden[start:end] = gh
                total_loss.add_(loss_chunk.detach().float())

        ctx.save_for_backward(grad_hidden, grad_weight if need_w_grad else hidden.new_empty(0))
        ctx.need_w_grad = need_w_grad
        return total_loss

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grad_hidden, grad_weight = ctx.saved_tensors
        scale = grad_output.to(grad_hidden.dtype)
        dh = grad_hidden * scale
        dw = grad_weight * grad_output.to(grad_weight.dtype) if ctx.need_w_grad else None
        return dh, dw, None, None, None


def _fast_lora_linear_forward(self: LoraLinear, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    if (
        args
        or kwargs
        or type(self) is not LoraLinear
        or self.disable_adapters
        or self.merged
        or len(self.active_adapters) != 1
    ):
        return _ORIG_LORA_FORWARD(self, x, *args, **kwargs)
    adapter = self.active_adapters[0]
    if adapter not in self.lora_A or adapter in self.lora_variant:
        return _ORIG_LORA_FORWARD(self, x, *args, **kwargs)
    lora_a = self.lora_A[adapter]
    lora_b = self.lora_B[adapter]
    if (
        type(lora_a) is not nn.Linear
        or type(lora_b) is not nn.Linear
        or lora_a.bias is not None
        or lora_b.bias is not None
        or not (x.is_cuda and x.dim() >= 2 and lora_a.weight.dtype == lora_b.weight.dtype)
    ):
        return _ORIG_LORA_FORWARD(self, x, *args, **kwargs)
    result = self.base_layer(x)
    if result.dtype != lora_a.weight.dtype:
        return (
            result
            + F.linear(
                F.linear(
                    x if isinstance(self.lora_dropout[adapter], nn.Identity) else self.lora_dropout[adapter](x),
                    lora_a.weight,
                ),
                lora_b.weight,
            )
            * self.scaling[adapter]
        )
    dropout = self.lora_dropout[adapter]
    x_in = x if isinstance(dropout, nn.Identity) else dropout(x)
    if x_in.dtype != lora_a.weight.dtype:
        x_in = x_in.to(lora_a.weight.dtype)
    hidden = F.linear(x_in, lora_a.weight)
    return torch.addmm(
        result.reshape(-1, result.shape[-1]),
        hidden.reshape(-1, hidden.shape[-1]),
        lora_b.weight.t(),
        alpha=float(self.scaling[adapter]),
    ).view_as(result)


def _native_muse_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    weight = self.weight if getattr(self, "with_scale", True) else None
    shape = (hidden_states.shape[-1],)
    eps = getattr(self, "variance_epsilon", None)
    if eps is None:
        eps = self.eps
    if weight is not None and weight.dtype != hidden_states.dtype:
        return F.rms_norm(hidden_states.float(), shape, weight.float(), eps).type_as(hidden_states)
    return F.rms_norm(hidden_states, shape, weight, eps)


def _centered_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return centered_rms_norm(hidden_states, self.weight, self.eps)


def _fused_muse_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    glu_mul = getattr(self, _GLU_MUL_ATTR, False)
    if glu_mul is False:
        glu_mul = resolve_fused_glu_mul(getattr(self, "act_fn", None))
        setattr(self, _GLU_MUL_ATTR, glu_mul)
    if glu_mul is None or not x.is_cuda:
        return _ORIG_MLP_FORWARD(self, x)
    return self.down_proj(glu_mul(self.gate_proj(x), self.up_proj(x)))


def _norm_fusable_without_hooks(module: torch.nn.Module) -> bool:
    return not (
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _qk_norm_contiguous(qk_norm: torch.nn.Module, states_bshd: torch.Tensor) -> torch.Tensor:
    if (
        isinstance(qk_norm, muse_glimmer_modeling.MuseGlimmerRMSNorm)
        and not getattr(qk_norm, "with_scale", True)
        and _norm_fusable_without_hooks(qk_norm)
    ):
        return F.rms_norm(states_bshd, (states_bshd.shape[-1],), None, qk_norm.eps)
    return qk_norm(states_bshd)


@takes_legacy_cache_names
def _muse_glimmer_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    cache=None,
    **kwargs,
):
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states = _qk_norm_contiguous(self.qk_norm, self.q_proj(hidden_states).view(hidden_shape))
    key_states = _qk_norm_contiguous(self.qk_norm, self.k_proj(hidden_states).view(hidden_shape))
    value_states = self.v_proj(hidden_states).view(hidden_shape)

    if position_embeddings is not None:
        cos, sin = position_embeddings
        query_states, key_states = bshd_rotary_pos_emb(query_states, key_states, cos, sin)

    query_states = query_states.transpose(1, 2)
    key_states = key_states.transpose(1, 2)
    value_states = value_states.transpose(1, 2)

    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

    attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, eager_attention_forward
    )

    # Folding `qk_scale_factor` into attention `scaling` avoids multiplying and saving `[B, H, S, D]` Q states.
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling * self.qk_scale_factor,
        sliding_window=self.sliding_window,
        **kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, -1)
    attn_output = sigmoid_gate_mul(attn_output, self.gate_proj(hidden_states))
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


@takes_legacy_cache_names
def _muse_glimmer_decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)
    hidden_states, _ = self.self_attn(
        hidden_states=hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )
    post_attn = self.post_attention_layernorm
    if type(post_attn) is muse_glimmer_modeling.MuseGlimmerTextCenteredRMSNorm and _norm_fusable_without_hooks(
        post_attn
    ):
        hidden_states = centered_rms_norm(hidden_states, post_attn.weight, post_attn.eps, residual)
    else:
        hidden_states = residual + post_attn(hidden_states)

    residual = hidden_states
    hidden_states = self.pre_feedforward_layernorm(hidden_states)
    hidden_states = self.mlp(hidden_states)
    post_mlp = self.post_feedforward_layernorm
    if type(post_mlp) is muse_glimmer_modeling.MuseGlimmerTextCenteredRMSNorm and _norm_fusable_without_hooks(
        post_mlp
    ):
        hidden_states = centered_rms_norm(hidden_states, post_mlp.weight, post_mlp.eps, residual)
    else:
        hidden_states = residual + post_mlp(hidden_states)
    return hidden_states


def _muse_glimmer_cond_gen_forward(self, *args, **kwargs):
    labels = kwargs.get("labels")
    shift_labels = kwargs.get("shift_labels")
    logits_to_keep = kwargs.get("logits_to_keep", 0)
    lm_head = getattr(self, "lm_head", None)
    if (
        args
        or not self.training
        or (labels is None and shift_labels is None)
        or logits_to_keep != 0
        or type(lm_head) is not nn.Linear
        or lm_head.bias is not None
        or hasattr(lm_head.weight, "_local_tensor")
        or not lm_head.weight.is_cuda
    ):
        return _ORIG_COND_GEN_FORWARD(self, *args, **kwargs)

    num_items_in_batch = kwargs.get("num_items_in_batch")
    model_kwargs = {k: v for k, v in kwargs.items() if k not in _LOSS_ONLY_KWARGS}
    input_ids = model_kwargs.get("input_ids")
    inputs_embeds = model_kwargs.get("inputs_embeds")
    tokens = (
        input_ids.numel()
        if isinstance(input_ids, torch.Tensor)
        else (inputs_embeds.shape[0] * inputs_embeds.shape[1] if isinstance(inputs_embeds, torch.Tensor) else 0)
    )
    uncheckpointed = _select_uncheckpointed_layers(self.model, tokens, lm_head.weight.device)
    for layer in uncheckpointed:
        layer.gradient_checkpointing = False
    try:
        outputs = self.model(**model_kwargs)
    finally:
        for layer in uncheckpointed:
            layer.gradient_checkpointing = True
    hidden_states = outputs.last_hidden_state

    if shift_labels is not None:
        shift_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        shift_targets = shift_labels.reshape(-1).to(shift_hidden.device)
    else:
        shift_hidden = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
        shift_targets = labels[:, 1:].reshape(-1).to(shift_hidden.device)

    transform = _cached_head_transform(self)
    weight = lm_head.weight if lm_head.weight.requires_grad else lm_head.weight.detach()
    if shift_targets.numel() <= _HEAD_CE_CHUNK_ROWS:
        ce_sum = _ChunkedSoftcapCESum.apply(
            transform.scale_hidden(shift_hidden),
            weight,
            shift_targets,
            transform.logit_scale,
            transform.softcap,
        )
        if num_items_in_batch is not None:
            denom = (
                num_items_in_batch.to(device=ce_sum.device, dtype=ce_sum.dtype)
                if isinstance(num_items_in_batch, torch.Tensor)
                else float(num_items_in_batch)
            )
        else:
            denom = (shift_targets != LABEL_IGNORE_INDEX).sum().to(ce_sum.dtype).clamp(min=1.0)
        loss = ce_sum / denom
    else:
        valid_idx = torch.nonzero(shift_targets != LABEL_IGNORE_INDEX, as_tuple=False).squeeze(-1)
        if valid_idx.numel() == 0:
            loss = hidden_states.sum() * 0.0
        else:
            valid_hidden = transform.scale_hidden(shift_hidden.index_select(0, valid_idx))
            valid_targets = shift_targets.index_select(0, valid_idx)
            ce_sum = _ChunkedSoftcapCESum.apply(
                valid_hidden,
                weight,
                valid_targets,
                transform.logit_scale,
                transform.softcap,
            )
            if num_items_in_batch is not None:
                denom = (
                    num_items_in_batch.to(device=ce_sum.device, dtype=ce_sum.dtype)
                    if isinstance(num_items_in_batch, torch.Tensor)
                    else float(num_items_in_batch)
                )
            else:
                denom = float(valid_idx.numel())
            loss = ce_sum / denom

    return muse_glimmer_modeling.MuseGlimmerCausalLMOutputWithPast(
        loss=loss,
        logits=None,
        past_key_values=getattr(outputs, "past_key_values", None),
        hidden_states=getattr(outputs, "hidden_states", None),
        attentions=getattr(outputs, "attentions", None),
    )


def apply_muse_glimmer_patches() -> None:
    """Install softcapped completion-masked FLCE, native RMSNorm, fused GLU, centered RMSNorm+residual, BSHD attention, and addmm LoRA."""
    rms_cls = muse_glimmer_modeling.MuseGlimmerRMSNorm
    centered_cls = muse_glimmer_modeling.MuseGlimmerTextCenteredRMSNorm
    mlp_cls = muse_glimmer_modeling.MuseGlimmerTextMLP
    attn_cls = muse_glimmer_modeling.MuseGlimmerTextAttention
    layer_cls = muse_glimmer_modeling.MuseGlimmerTextDecoderLayer
    cond_gen_cls = muse_glimmer_modeling.MuseGlimmerForConditionalGeneration
    if getattr(centered_cls.forward, _PATCHED_ATTR, False):
        return
    patch = "apply_muse_glimmer_patches"
    verify_upstream_parameters(centered_cls.forward, ("self", "x"), patch)
    verify_upstream_parameters(
        attn_cls.forward, ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"), patch
    )
    verify_upstream_parameters(
        layer_cls.forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids", "cache", "kwargs"),
        patch,
    )
    setattr(_centered_rms_norm_forward, _PATCHED_ATTR, True)
    patch_layer_forward(rms_cls, _native_muse_rms_norm_forward)
    patch_layer_forward(centered_cls, _centered_rms_norm_forward)
    patch_layer_forward(mlp_cls, _fused_muse_mlp_forward)
    patch_layer_forward(attn_cls, _muse_glimmer_attention_forward)
    patch_layer_forward(layer_cls, _muse_glimmer_decoder_layer_forward)
    cond_gen_cls.forward = _muse_glimmer_cond_gen_forward
    if not getattr(LoraLinear.forward, _LORA_PATCHED_ATTR, False):
        setattr(_fast_lora_linear_forward, _LORA_PATCHED_ATTR, True)
        LoraLinear.forward = _fast_lora_linear_forward
    # transformers 5.x defines `image_hidden_states` as `self.image_outputs.pooler_output`, which raises on text-only inputs.
    for out_name in ("MuseGlimmerModelOutputWithPast", "MuseGlimmerCausalLMOutputWithPast"):
        out_cls = getattr(muse_glimmer_modeling, out_name, None)
        if out_cls is not None and isinstance(getattr(out_cls, "image_hidden_states", None), property):
            out_cls.image_hidden_states = property(
                lambda self: None if self.image_outputs is None else self.image_outputs.pooler_output
            )
    if is_global_main_process():
        logger.info(
            "Patched MuseGlimmer softcapped FLCE, native RMSNorm, fused GLU, centered RMSNorm+residual, BSHD RoPE, attn gate, and addmm LoRA"
        )
