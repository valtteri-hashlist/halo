"""Sampler Replay in the environmental GRPO loss forward: STE replay of sampler hidden states/logits and ATW."""

import contextlib
import functools
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import nn

from halo.configs.grpo import SamplerReplayConfig
from halo.environments.rollout_config import VLLM_BACKEND
from halo.models.gradient_checkpointing import active_recompute_scope, in_backward_pass
from halo.models.introspection.module_tree import (
    decoder_layers,
    embedding_module,
    find_attr_name,
    hidden_state_backbone,
)
from halo.models.introspection.unwrapping import base_transformers_model, unwrap_framework_wrappers
from halo.runtime.ranks import is_global_main_process
from halo.trainers.grpo.environmental.environmental_rules import reject_unsupported_sampler_replay
from halo.trainers.grpo.environmental.trajectory_tokenize import TurnRow
from halo.trainers.grpo.logprob_scoring import dense_row_spans, host_row_spans
from halo.trainers.grpo.objective.loss_inputs import IMPORTANCE_RATIO_KEY
from halo.trainers.grpo.objective.sampler_replay import (
    SAMPLER_REPLAY_ROW_KEY,
    ATWMetrics,
    ReplayTurnRecord,
    atw_weights_from_distances,
    cosine_distance,
    remove_replay_keys,
    ste_replace_rows,
)
from halo.trainers.grpo.row_span_stash import ROW_SPANS_KEY
from halo.trainers.metrics.token_metrics import effective_loss_mask
from halo.trainers.metrics.world_metrics import WorldMetrics

logger = logging.getLogger(__name__)

_FINAL_NORM_ATTRS = ("norm", "final_layernorm", "ln_f")


@dataclass(frozen=True)
class _CallPlan:
    """Positions within one backbone/head forward call and how its completion positions map back to ``[B, C]``."""

    layer_indices: tuple[torch.Tensor, torch.Tensor] | None
    layer_rec: torch.Tensor | None
    final_indices: tuple[torch.Tensor, torch.Tensor] | None
    final_rec: torch.Tensor | None
    logits_rec: torch.Tensor | None
    comp_in_layer_mask: torch.Tensor | None
    comp_batch_coords: tuple[torch.Tensor, torch.Tensor] | None
    comp_in_final_coords: tuple[torch.Tensor, torch.Tensor] | None


class SamplerReplayRound:
    """Host-held per-turn replay records for a single training round, indexed by ``SAMPLER_REPLAY_ROW_KEY``."""

    def __init__(self, records: list[ReplayTurnRecord | None]):
        self._records = records

    def __len__(self) -> int:
        return len(self._records)

    def record(self, row_id: int) -> ReplayTurnRecord | None:
        if row_id < 0:
            return None
        if row_id >= len(self._records):
            raise IndexError(f"sampler_replay row {row_id} out of range for round of {len(self._records)} rows")
        return self._records[row_id]

    def file_keys(self) -> list[str]:
        return [rec.key for rec in self._records if rec is not None and rec.key is not None]


def _resolve_final_norm(backbone: nn.Module) -> nn.Module:
    attr = find_attr_name(backbone, _FINAL_NORM_ATTRS)
    if attr is None:
        raise ValueError(
            f"{type(backbone).__name__} exposes no final normalization layer under any of {_FINAL_NORM_ATTRS}."
        )
    return getattr(backbone, attr)


def _resolve_vocab_size(unwrapped_model: nn.Module, lm_head: nn.Module) -> int:
    weight = getattr(lm_head, "weight", None)
    if weight is not None:
        return int(weight.shape[0])
    return int(unwrapped_model.config.get_text_config().vocab_size)


def _resolve_hidden_size(unwrapped_model: nn.Module) -> int:
    return int(unwrapped_model.config.get_text_config().hidden_size)


def _plan_chunk_rows(
    round_data: SamplerReplayRound,
    row_ids: Sequence[int],
    spans: list[tuple[int, int]],
    *,
    n_comps: Sequence[int] | None = None,
    mode: str,
    packed: bool,
    dense: bool,
    num_layers: int,
    hidden_size: int,
    vocab_size: int,
    device: torch.device,
) -> _CallPlan:
    """Build indices and loaded sampler tensors for one forward call (packed, dense row, or padded chunk)."""
    layer_b, layer_s, layer_vals, comp_mask_parts = [], [], [], []
    final_b, final_s, final_vals = [], [], []
    logits_vals = []
    comp_out_b, comp_out_c = [], []

    replays_layers = mode == "layers_final"
    replays_final = mode in ("final", "layers_final")
    replays_logits = mode == "logits"

    n_comps_seq = [None] * len(row_ids) if n_comps is None else list(n_comps)
    packed_offset = 0
    for local_b, (row_id, (lo, hi), n_comp) in enumerate(zip(row_ids, spans, n_comps_seq, strict=True)):
        span_len = hi - lo
        rec = round_data.record(int(row_id))
        # Dropped rows (zeroed completion_mask -> n_comp == 0) attend prompt only and carry zero loss.
        if rec is None or rec.completion_len <= 0 or (n_comp is not None and n_comp == 0):
            if packed:
                packed_offset += span_len
            continue
        p_len, c_len = rec.prompt_len, rec.completion_len
        if n_comp is not None and n_comp != c_len:
            raise ValueError(
                f"Sampler replay row {row_id} expects completion_len={c_len}, but batch carries {n_comp} attended completion tokens."
            )
        seq_base = packed_offset if packed else (0 if dense else lo)
        b_idx = 0 if packed else local_b
        if p_len + c_len > span_len:
            raise ValueError(
                f"Sampler replay row {row_id} expects prompt+completion={p_len}+{c_len} tokens, "
                f"but attended span [{lo}, {hi}) has length {span_len}."
            )
        comp_start = seq_base + p_len - 1
        comp_end = comp_start + c_len
        if replays_layers:
            layer_len = p_len + c_len - 1
            layer_seq = torch.arange(seq_base, seq_base + layer_len, dtype=torch.long)
            layer_b.append(torch.full((layer_len,), b_idx, dtype=torch.long))
            layer_s.append(layer_seq)
            layer_vals.append(rec.load_layers(num_layers, hidden_size))
            mask = torch.zeros(layer_len, dtype=torch.bool)
            mask[p_len - 1 : p_len - 1 + c_len] = True
            comp_mask_parts.append(mask)
        if replays_final or replays_logits:
            final_seq = torch.arange(comp_start, comp_end, dtype=torch.long)
            final_b.append(torch.full((c_len,), b_idx, dtype=torch.long))
            final_s.append(final_seq)
            if replays_final:
                final_vals.append(rec.load_final(hidden_size))
            if replays_logits:
                logits_vals.append(rec.load_logits(vocab_size))
        comp_out_b.append(torch.full((c_len,), local_b, dtype=torch.long))
        comp_out_c.append(torch.arange(c_len, dtype=torch.long))
        if packed:
            packed_offset += span_len

    layer_indices = layer_rec = comp_in_layer_mask = None
    if layer_vals:
        layer_indices = (torch.cat(layer_b).to(device), torch.cat(layer_s).to(device))
        layer_rec = torch.cat(layer_vals, dim=0).to(device=device, non_blocking=True)
        comp_in_layer_mask = torch.cat(comp_mask_parts, dim=0).to(device)

    final_indices = final_rec = logits_rec = None
    if final_b:
        final_indices = (torch.cat(final_b).to(device), torch.cat(final_s).to(device))
        if final_vals:
            final_rec = torch.cat(final_vals, dim=0).to(device=device, non_blocking=True)
        if logits_vals:
            logits_rec = torch.cat(logits_vals, dim=0).to(device=device, non_blocking=True)

    comp_coords = None
    if comp_out_b:
        comp_coords = (torch.cat(comp_out_b).to(device), torch.cat(comp_out_c).to(device))

    return _CallPlan(
        layer_indices=layer_indices,
        layer_rec=layer_rec,
        final_indices=final_indices,
        final_rec=final_rec,
        logits_rec=logits_rec,
        comp_in_layer_mask=comp_in_layer_mask,
        comp_batch_coords=comp_coords,
        comp_in_final_coords=comp_coords if replays_final and not replays_layers else None,
    )


class SamplerReplayInjector:
    """Installs STE forward hooks on decoder layers, final norm, and/or LM head and accumulates ATW cosine
    distances across layers during the non-recompute forward pass."""

    def __init__(self, model: nn.Module, config: SamplerReplayConfig):
        unwrapped = unwrap_framework_wrappers(model)
        base = base_transformers_model(unwrapped)
        backbone = hidden_state_backbone(base)
        if backbone is None:
            raise ValueError(f"{type(base).__name__} exposes no hidden_state_backbone for Sampler Replay.")
        layers = decoder_layers(backbone)
        if layers is None or len(layers) == 0:
            raise ValueError(f"{type(backbone).__name__} exposes no decoder layers for Sampler Replay.")
        final_norm = _resolve_final_norm(backbone)
        lm_head = embedding_module(base, "output")
        if config.replays_logits and lm_head is None:
            raise ValueError(f"{type(base).__name__} exposes no output embedding (lm_head) for logits replay.")

        self._config = config
        self._layers = list(layers)
        self._final_norm = final_norm
        self._lm_head = lm_head
        self._num_layers = len(self._layers)
        self._hidden_size = _resolve_hidden_size(unwrapped)
        self._vocab_size = _resolve_vocab_size(unwrapped, lm_head) if lm_head is not None else 0

        self._active = False
        self._paused = False
        self._plans: list[_CallPlan] = []
        self._group_row_offsets: list[int] = []
        self._layer_cursors: list[int] = []
        self._norm_pre_cursor = 0
        self._norm_post_cursor = 0
        self._head_cursor = 0
        self._max_distance: torch.Tensor | None = None
        self._worst_layer: torch.Tensor | None = None
        self._capture_unreplayed_final = False
        self._unreplayed_final: list[torch.Tensor] = []
        self._handles: list = []

        self._install_hooks()

    @property
    def num_layers(self) -> int:
        return self._num_layers

    def _install_hooks(self) -> None:
        if self._config.replays_layers:
            for layer_idx, layer in enumerate(self._layers):
                self._handles.append(
                    layer.register_forward_pre_hook(functools.partial(self._on_layer_pre, layer_idx), with_kwargs=True)
                )
            self._handles.append(
                self._final_norm.register_forward_pre_hook(
                    functools.partial(self._on_layer_pre, self._num_layers), with_kwargs=True
                )
            )
        if self._config.replays_final:
            self._handles.append(self._final_norm.register_forward_hook(self._on_final_post))
        if self._config.replays_logits and self._lm_head is not None:
            self._handles.append(self._lm_head.register_forward_hook(self._on_logits_post, prepend=True))

    def remove_hooks(self) -> None:
        while self._handles:
            self._handles.pop().remove()

    @contextlib.contextmanager
    def paused(self):
        """Temporarily disable replay and ATW tracking (e.g. reference-policy or eval passes)."""
        was_paused = self._paused
        self._paused = True
        try:
            yield
        finally:
            self._paused = was_paused

    def arm(
        self,
        round_data: SamplerReplayRound,
        row_ids: Sequence[int],
        spans: list[tuple[int, int]],
        completion_shape: tuple[int, int],
        *,
        n_comps: Sequence[int] | None = None,
        packed: bool,
        dense: bool,
        batch_chunk_size: int,
        device: torch.device,
        capture_unreplayed_final: bool = False,
    ) -> None:
        """Arm replay for one microbatch; stays armed through backward recomputation until :meth:`disarm`."""
        n_comps_list = [None] * len(row_ids) if n_comps is None else list(n_comps)
        if packed:
            groups = [(row_ids, spans, n_comps_list, 0)]
        elif dense:
            groups = [([row_ids[i]], [spans[i]], [n_comps_list[i]], i) for i in range(len(row_ids))]
        else:
            groups = [
                (
                    row_ids[start : start + batch_chunk_size],
                    spans[start : start + batch_chunk_size],
                    n_comps_list[start : start + batch_chunk_size],
                    start,
                )
                for start in range(0, len(row_ids), batch_chunk_size)
            ]

        self._plans = [
            _plan_chunk_rows(
                round_data,
                g_rows,
                g_spans,
                n_comps=g_ncomps,
                mode=self._config.mode,
                packed=packed,
                dense=dense,
                num_layers=self._num_layers,
                hidden_size=self._hidden_size,
                vocab_size=self._vocab_size,
                device=device,
            )
            for g_rows, g_spans, g_ncomps, _ in groups
        ]
        self._group_row_offsets = [offset for _, _, _, offset in groups]
        self._layer_cursors = [0] * (self._num_layers + 1)
        self._norm_pre_cursor = 0
        self._norm_post_cursor = 0
        self._head_cursor = 0
        self._max_distance = torch.zeros(completion_shape, dtype=torch.float32, device=device)
        self._worst_layer = torch.zeros(completion_shape, dtype=torch.long, device=device)
        self._capture_unreplayed_final = capture_unreplayed_final and self._config.mode == "final"
        self._unreplayed_final = []
        self._active = True

    def disarm(self) -> None:
        """Disarm after backward completes."""
        self._active = False
        self._plans = []
        self._group_row_offsets = []
        self._max_distance = None
        self._worst_layer = None
        self._capture_unreplayed_final = False
        self._unreplayed_final = []

    def drain_unreplayed_final(self) -> list[torch.Tensor]:
        """Return and clear unreplayed final-norm outputs captured during ``final`` mode forward passes."""
        out = self._unreplayed_final
        self._unreplayed_final = []
        return out

    @contextlib.contextmanager
    def replaying(
        self,
        round_data: SamplerReplayRound,
        row_ids: Sequence[int],
        spans: list[tuple[int, int]],
        completion_shape: tuple[int, int],
        *,
        n_comps: Sequence[int] | None = None,
        packed: bool,
        dense: bool,
        batch_chunk_size: int,
        device: torch.device,
    ):
        """Scoped arm/disarm for standalone forward+backward blocks."""
        self.arm(
            round_data,
            row_ids,
            spans,
            completion_shape,
            n_comps=n_comps,
            packed=packed,
            dense=dense,
            batch_chunk_size=batch_chunk_size,
            device=device,
        )
        try:
            yield
        finally:
            self.disarm()

    def drain_atw(self, tau: float | None) -> ATWMetrics | None:
        """Return and clear the microbatch's ATW distances, weights, and worst layers; ``None`` when ATW is off."""
        max_dist, worst_layer = self._max_distance, self._worst_layer
        self._max_distance = None
        self._worst_layer = None
        if tau is None or max_dist is None or worst_layer is None:
            return None
        weights = atw_weights_from_distances(max_dist, tau)
        return ATWMetrics(distance=max_dist.detach(), weight=weights.detach(), worst_layer=worst_layer.detach())

    def _record_atw(
        self,
        trainer_hidden: torch.Tensor,
        sampler_hidden: torch.Tensor,
        batch_coords: tuple[torch.Tensor, torch.Tensor],
        row_offset: int,
        layer_idx: int,
    ) -> None:
        if self._config.atw_threshold is None or self._max_distance is None or self._worst_layer is None:
            return
        with torch.no_grad():
            dist = cosine_distance(sampler_hidden, trainer_hidden)
            b_idx = batch_coords[0] + row_offset
            c_idx = batch_coords[1]
            prev = self._max_distance[b_idx, c_idx]
            worse = dist > prev
            self._max_distance[b_idx, c_idx] = torch.maximum(prev, dist)
            self._worst_layer[b_idx, c_idx] = torch.where(worse, layer_idx, self._worst_layer[b_idx, c_idx])

    def _on_layer_pre(self, layer_idx: int, module: nn.Module, args: tuple, kwargs: dict):
        if not self._active or self._paused:
            return None
        scope = active_recompute_scope()
        is_recompute = (scope is not None and scope.is_recompute) or (scope is None and in_backward_pass())
        slot_name = f"sampler_replay_layer_{layer_idx}"
        if is_recompute:
            if scope is not None:
                plan_idx = scope.slot(self, slot_name).get("plan_idx")
                if plan_idx is None:
                    return None
            elif len(self._plans) == 1:
                plan_idx = 0
            else:
                raise RuntimeError(
                    "SamplerReplayInjector reached backward recomputation without an active RecomputeScope across "
                    f"{len(self._plans)} chunked forward calls."
                )
        else:
            if layer_idx < self._num_layers:
                plan_idx = self._layer_cursors[layer_idx]
                self._layer_cursors[layer_idx] = plan_idx + 1
            else:
                plan_idx = self._norm_pre_cursor
                self._norm_pre_cursor = plan_idx + 1
            if scope is not None:
                scope.slot(self, slot_name)["plan_idx"] = plan_idx

        if plan_idx >= len(self._plans):
            raise RuntimeError(
                f"SamplerReplayInjector layer {layer_idx} call {plan_idx + 1} exceeded planned {len(self._plans)} calls"
            )
        plan = self._plans[plan_idx]
        if plan.layer_indices is None or plan.layer_rec is None:
            return None
        from_kwargs = not args and "hidden_states" in kwargs
        hidden = kwargs["hidden_states"] if from_kwargs else args[0]
        rec_slice = plan.layer_rec[:, layer_idx, :]
        if (
            not is_recompute
            and layer_idx > 0
            and plan.comp_in_layer_mask is not None
            and plan.comp_batch_coords is not None
        ):
            mask = plan.comp_in_layer_mask
            trainer_at_comp = hidden[plan.layer_indices][mask]
            sampler_at_comp = rec_slice[mask]
            self._record_atw(
                trainer_at_comp,
                sampler_at_comp,
                plan.comp_batch_coords,
                self._group_row_offsets[plan_idx],
                layer_idx - 1,
            )
        replaced = ste_replace_rows(hidden, plan.layer_indices, rec_slice)
        if from_kwargs:
            return args, {**kwargs, "hidden_states": replaced}
        return (replaced, *args[1:]), kwargs

    def _on_final_post(self, module: nn.Module, args: tuple, output: torch.Tensor) -> torch.Tensor | None:
        if not self._active or self._paused:
            return None
        plan_idx = self._norm_post_cursor
        self._norm_post_cursor = plan_idx + 1
        if plan_idx >= len(self._plans):
            raise RuntimeError(
                f"SamplerReplayInjector final norm call {plan_idx + 1} exceeded planned {len(self._plans)} calls"
            )
        plan = self._plans[plan_idx]
        if self._capture_unreplayed_final and not in_backward_pass():
            self._unreplayed_final.append(output)
        if plan.final_indices is None or plan.final_rec is None:
            return None
        if plan.comp_in_final_coords is not None:
            trainer_at_comp = output[plan.final_indices]
            self._record_atw(
                trainer_at_comp,
                plan.final_rec,
                plan.comp_in_final_coords,
                self._group_row_offsets[plan_idx],
                self._num_layers,
            )
        return ste_replace_rows(output, plan.final_indices, plan.final_rec)

    def _on_logits_post(self, module: nn.Module, args: tuple, output: torch.Tensor) -> torch.Tensor | None:
        if not self._active or self._paused:
            return None
        plan_idx = self._head_cursor
        self._head_cursor = plan_idx + 1
        if plan_idx >= len(self._plans):
            raise RuntimeError(
                f"SamplerReplayInjector lm_head call {plan_idx + 1} exceeded planned {len(self._plans)} calls"
            )
        plan = self._plans[plan_idx]
        if plan.final_indices is None or plan.logits_rec is None:
            return None
        return ste_replace_rows(output, plan.final_indices, plan.logits_rec)


class SamplerReplayMixin:
    """Mixed into ``DistributedAsyncEnvironmentalGRPOTrainer`` ahead of ``LossForwardImportanceMixin`` and
    ``ScoreCenteringMixin``. Captures per-turn sampler replay handles in step batch assembly, STE-replays them
    during the train loss forward, and applies ATW per-token weights to ``importance_sampling_ratio``."""

    _sampler_replay: SamplerReplayConfig | None = None
    _sampler_replay_injector: SamplerReplayInjector | None = None
    _sampler_replay_round: SamplerReplayRound | None = None
    _sampler_replay_batch: dict | None = None
    _sampler_replay_metrics: WorldMetrics | None = None

    def _configure_sampler_replay(self) -> None:
        self._sampler_replay = self.async_config.build_sampler_replay_config()
        if self._sampler_replay is None:
            return
        reject_unsupported_sampler_replay(
            self._sampler_replay,
            self.async_config,
            self.args,
            misaligned_accumulation=self._misaligned_accumulation,
            is_correction=self._is_correction,
            vllm_backend=VLLM_BACKEND,
        )
        self._sampler_replay_injector = SamplerReplayInjector(self.model, self._sampler_replay)
        self._sampler_replay_metrics = WorldMetrics()
        if is_global_main_process():
            logger.info(
                f"Sampler replay enabled (mode={self._sampler_replay.mode}, "
                f"atw_threshold={self._sampler_replay.atw_threshold}) across "
                f"{self._sampler_replay_injector.num_layers} decoder layers"
            )

    def _assemble_sampler_replay_round(self, rows: list[TurnRow], mode: str) -> SamplerReplayRound | None:
        if self._sampler_replay is None:
            return None
        if mode == "train":
            self._cleanup_sampler_replay_round()
        if mode != "train":
            return None
        records: list[ReplayTurnRecord | None] = []
        missing = 0
        for row in rows:
            trainable = bool(row.loss_mask.any())
            if row.sampler_replay_key is not None:
                p_len = (
                    row.sampler_replay_prompt_tokens
                    if row.sampler_replay_prompt_tokens is not None
                    else int(row.prompt_ids.numel())
                )
                records.append(
                    ReplayTurnRecord(
                        prompt_len=p_len,
                        completion_len=int(row.completion_ids.numel()),
                        key=row.sampler_replay_key,
                    )
                )
            else:
                if trainable:
                    missing += 1
                records.append(None)
        if missing:
            self._batch_errors.record(
                f"sampler_replay_mode={self._sampler_replay.mode!r} but {missing} of {len(rows)} training rows "
                "carry no sampler_replay_key from vLLM."
            )
        self._batch_errors.reject()
        round_data = SamplerReplayRound(records)
        self._sampler_replay_round = round_data
        return round_data

    def _cleanup_sampler_replay_round(self) -> None:
        if self._sampler_replay_round is None:
            return
        keys = self._sampler_replay_round.file_keys()
        self._sampler_replay_round = None
        if keys:
            remove_replay_keys(keys)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if self._sampler_replay_injector is None or not (model.training and isinstance(inputs, dict)):
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )
        batch = dict(inputs)
        self._sampler_replay_batch = batch
        try:
            return super().compute_loss(
                model, batch, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )
        finally:
            self._sampler_replay_batch = None

    def training_step(self, model, inputs, num_items_in_batch=None):
        injector = self._sampler_replay_injector
        try:
            loss = super().training_step(model, inputs, num_items_in_batch)
        finally:
            if injector is not None:
                injector.disarm()
        if self._sampler_replay is not None and self._step % self.args.steps_per_generation == 0:
            if self._sampler_replay_metrics is not None and self._sampler_replay.atw_threshold is not None:
                self._sampler_replay_metrics.flush(self._metrics["train"])
            self._cleanup_sampler_replay_round()
        return loss

    def _get_per_token_logps_and_entropies(self, model, input_ids, attention_mask, logits_to_keep, *args, **kwargs):
        batch = self._sampler_replay_batch
        injector = self._sampler_replay_injector
        round_data = self._sampler_replay_round
        if (
            injector is None
            or batch is None
            or round_data is None
            or not (torch.is_grad_enabled() and kwargs.get("compute_entropy"))
        ):
            ctx = injector.paused() if injector is not None else contextlib.nullcontext()
            with ctx:
                return super()._get_per_token_logps_and_entropies(
                    model, input_ids, attention_mask, logits_to_keep, *args, **kwargs
                )

        row_ids_tensor = batch.get(SAMPLER_REPLAY_ROW_KEY)
        if row_ids_tensor is None:
            raise RuntimeError(
                f"Sampler replay found no {SAMPLER_REPLAY_ROW_KEY!r} in the loss batch: step assembly did not "
                "preserve replay row indices."
            )
        attended = torch.cat([batch["prompt_mask"], batch["completion_mask"]], dim=1)
        stashed = batch.get(ROW_SPANS_KEY)
        spans, n_comps = host_row_spans(stashed) if stashed is not None else dense_row_spans(attended, logits_to_keep)
        dense = getattr(self, "_trains_rows_densely", False)
        packed = getattr(self, "_packs_microbatches", False)
        batch_chunk_size = self._scoring_batch_size()

        injector.arm(
            round_data,
            row_ids_tensor.tolist(),
            spans,
            tuple(batch["completion_ids"].shape),
            n_comps=n_comps,
            packed=packed,
            dense=dense,
            batch_chunk_size=batch_chunk_size,
            device=batch["completion_ids"].device,
            capture_unreplayed_final=getattr(self, "_armed_completion_term", None) is not None,
        )
        scored = super()._get_per_token_logps_and_entropies(
            model, input_ids, attention_mask, logits_to_keep, *args, **kwargs
        )
        atw = injector.drain_atw(self._sampler_replay.atw_threshold)
        if atw is not None:
            target: Mapping = getattr(self, "_loss_forward_seam", None) or batch
            target[IMPORTANCE_RATIO_KEY] = target[IMPORTANCE_RATIO_KEY] * atw.weight
            self._record_atw_metrics(batch, atw)
        return scored

    def _completion_term_hidden(
        self, hidden: torch.Tensor, *, logits_to_keep: int, widths: list[int] | None
    ) -> torch.Tensor:
        """Under ``final`` replay, score armed completion terms (e.g. Causal Env-SDPG) on the trainer's unreplayed
        final hidden states so self-distillation compares same-precision student and teacher without quantization-KL
        leakage, while GRPO log-probs keep exact Theorem-1 STE Score Centering."""
        injector = self._sampler_replay_injector
        if injector is None or self._sampler_replay is None or self._sampler_replay.mode != "final":
            return super()._completion_term_hidden(hidden, logits_to_keep=logits_to_keep, widths=widths)
        unreplayed = injector.drain_unreplayed_final()
        if not unreplayed:
            return super()._completion_term_hidden(hidden, logits_to_keep=logits_to_keep, widths=widths)
        if widths is None:
            if len(unreplayed) != 1:
                raise RuntimeError(
                    f"Expected 1 unreplayed final-norm output for padded completion term, got {len(unreplayed)}."
                )
            return unreplayed[0][:, :-1, :][:, -logits_to_keep:, :]
        if len(unreplayed) != len(widths):
            raise RuntimeError(
                f"Expected {len(widths)} unreplayed final-norm outputs for dense completion term, "
                f"got {len(unreplayed)}."
            )
        return torch.cat([u[0, :-1, :][-w:, :] for u, w in zip(unreplayed, widths, strict=True)])

    def _record_atw_metrics(self, batch: Mapping, atw: ATWMetrics) -> None:
        if self._sampler_replay_metrics is None:
            return
        loss_mask = effective_loss_mask(batch).bool()
        summary = atw.as_summary(loss_mask)
        count = loss_mask.sum()
        for key, val in summary.items():
            if key == "atw/distance_max":
                self._metrics["train"][key].append(float(val.item()))
            else:
                self._sampler_replay_metrics.fraction(key, val * count, count)
