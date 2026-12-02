"""Causal feedback-conditioned multi-turn self-distillation (Causal Env-SDPG): per-turn hindsight teacher prompts,
0/G dead-start rescue gating, and single-pass student + routing-paused teacher OPD loss."""

import functools
import logging
from collections.abc import Sequence
from typing import Any

import torch

from halo.configs.distillation import SDPGArguments
from halo.configs.grpo_environmental import (
    ENV_SDPG_HINT_TEMPLATE,
    EnvSDPGFeedbackScope,
    EnvSDPGFeedbackSource,
    EnvSDPGGateMode,
)
from halo.data.collators.self_distill import privileged_hint
from halo.environments.episodes.episode_keys import ANSWER_KEY, solve_verdict
from halo.environments.episodes.messages import truncate_text
from halo.environments.rollouts.episode_loop import RolloutResult
from halo.model_loading.dtype import resolve_training_dtype
from halo.trainers.distillation.divergences import (
    pooled_token_mean,
    projected_divergence,
    require_divergence,
    token_divergence,
)
from halo.trainers.distillation.opd_term import OPDTermMixin, privileged_teacher_pass
from halo.trainers.grpo.environmental.trajectory_tokenize import TurnRow
from halo.trainers.grpo.logprob_scoring import FULL_LOGITS_BYTES_PER_LOGIT, CompletionTerm, rows_forward_densely
from halo.trainers.head_projection import HeadProjector
from halo.trainers.loop.evaluation import split_rows_head

logger = logging.getLogger(__name__)

TEACHER_PROMPT_IDS_KEY = "teacher_prompt_ids"
TEACHER_PROMPT_MASK_KEY = "teacher_prompt_mask"
OPD_LOSS_MASK_KEY = "opd_loss_mask"
SDPG_FEEDBACK_INFO_KEY = "sdpg_feedback"
OPD_DEAD_GROUP_RESCUED_FRAC_KEY = "opd/dead_group_rescued_frac"
OPD_FEEDBACK_TURN_FRAC_KEY = "opd/feedback_turn_frac"

_FEEDBACK_ROLES = frozenset({"tool", "user"})
_SDPG_TEMPLATE_EXCLUDE = frozenset({"sdpg_hint_template"})
_DIAGNOSTIC_TOP_K_SPANS = 5
_DIAGNOSTIC_SPAN_WIDTH = 8
_BOUNDARY_SENTINEL = "__HALO_SDPG_USER_TURN_BOUNDARY__"


def _resolve_user_turn_boundary_ids(tokenizer) -> list[int] | None:
    """Token IDs closing the user turn and opening the assistant turn (e.g. ``<|end|><|start|>assistant`` or
    ``<turn|>\\n<|turn>model\\n``), derived from ``tokenizer.apply_chat_template`` so hindsight is spliced inside
    the user turn rather than after the assistant header."""
    if not getattr(tokenizer, "chat_template", None) or not hasattr(tokenizer, "apply_chat_template"):
        return None
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": _BOUNDARY_SENTINEL}],
        add_generation_prompt=True,
        tokenize=False,
    )
    if not isinstance(rendered, str):
        return None
    sentinel_end = rendered.rfind(_BOUNDARY_SENTINEL)
    if sentinel_end < 0:
        return None
    prefix_text = rendered[: sentinel_end + len(_BOUNDARY_SENTINEL)]
    full_ids = tokenizer.encode(rendered, add_special_tokens=False)
    prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
    if len(full_ids) <= len(prefix_ids) or full_ids[: len(prefix_ids)] != prefix_ids:
        suffix_ids = tokenizer.encode(rendered[len(prefix_text) :], add_special_tokens=False)
        return suffix_ids or None
    return full_ids[len(prefix_ids) :]


def _splice_hint_into_prompt(
    prompt_ids: torch.Tensor,
    hint_tensor: torch.Tensor,
    boundary_ids: list[int] | None,
) -> torch.Tensor:
    """Insert ``hint_tensor`` right before the first ``boundary_ids`` match (end of the user turn before assistant
    turn 0) so teacher prompts preserve exact chat-template headers and avoid token-0 KL boundary spikes."""
    if boundary_ids and len(boundary_ids) <= int(prompt_ids.numel()):
        haystack = prompt_ids.tolist()
        width = len(boundary_ids)
        first_tok = boundary_ids[0]
        limit = len(haystack) - width + 1
        for pos in range(limit):
            if haystack[pos] == first_tok and haystack[pos : pos + width] == boundary_ids:
                return torch.cat([prompt_ids[:pos], hint_tensor, prompt_ids[pos:]])
    return torch.cat([prompt_ids, hint_tensor])


def _next_edit_assistant_idx(
    result: RolloutResult,
    start_idx: int,
    excluded: frozenset[str],
) -> int | None:
    """Index of the next assistant message at or after ``start_idx`` that is not purely in ``excluded``."""
    trajectory = result.trajectory
    if trajectory is None:
        return None
    messages = trajectory.messages
    for idx in range(start_idx, len(messages)):
        if messages[idx].role != "assistant":
            continue
        if excluded:
            tools = _turn_tool_names(result, idx)
            if tools and all(name in excluded for name in tools):
                continue
        return idx
    return None


def extract_causal_feedback(
    result: RolloutResult,
    turn_msg_idx: int | None,
    max_feedback_chars: int,
    *,
    feedback_scope: EnvSDPGFeedbackScope = "episode",
    exclude_tools: Sequence[str] = (),
) -> str | None:
    """Subsequent environment/tool observations after ``turn_msg_idx`` plus ``trajectory.info['sdpg_feedback']``,
    scoped by ``feedback_scope`` and explicitly capped at ``max_feedback_chars`` characters. Raises ``TypeError`` on a
    non-string info payload."""
    trajectory = result.trajectory
    if trajectory is None:
        return None
    messages = trajectory.messages
    if turn_msg_idx is not None:
        start_idx = turn_msg_idx + 1
    else:
        first_assistant = next((idx for idx, msg in enumerate(messages) if msg.role == "assistant"), None)
        start_idx = len(messages) if first_assistant is None else first_assistant + 1

    excluded = frozenset(exclude_tools)
    next_edit_idx = None if feedback_scope == "episode" else _next_edit_assistant_idx(result, start_idx, excluded)
    if feedback_scope == "final_edit_only" and next_edit_idx is not None:
        return None

    future_messages = messages[start_idx:] if next_edit_idx is None else messages[start_idx:next_edit_idx]
    include_terminal_info = feedback_scope == "episode" or next_edit_idx is None

    parts: list[str] = []
    if include_terminal_info:
        info_feedback = trajectory.info.get(SDPG_FEEDBACK_INFO_KEY)
        if info_feedback is not None:
            if not isinstance(info_feedback, str):
                raise TypeError(
                    f"trajectory.info[{SDPG_FEEDBACK_INFO_KEY!r}] must be str or None, got {type(info_feedback).__name__}"
                )
            if info_feedback.strip():
                parts.append(info_feedback.strip())

    for msg in future_messages:
        if msg.role not in _FEEDBACK_ROLES:
            continue
        text = msg.content.strip()
        if not text:
            continue
        parts.append(f"[{msg.name}] {text}" if msg.role == "tool" and msg.name else text)

    if not parts:
        return None
    return truncate_text("\n".join(parts), max_feedback_chars)


def format_outcome_summary(result: RolloutResult) -> str:
    """Compact episode outcome string for the ``{outcome}`` hindsight placeholder."""
    verdict = solve_verdict(result.metrics)
    if verdict is True:
        return f"solved (reward={result.total_reward:.4g})"
    if verdict is False:
        return f"failed (reward={result.total_reward:.4g})"
    return f"reward={result.total_reward:.4g}"


def format_causal_hindsight_hint(
    template: str,
    *,
    feedback_source: EnvSDPGFeedbackSource,
    answer: Any,
    feedback: str | None,
    outcome: str,
) -> str | None:
    """Rendered hindsight text appended to a turn's teacher prompt, or ``None`` when no allowed hindsight signal is
    available."""
    answer_text = (
        None if feedback_source == "env_feedback" or answer is None or not str(answer).strip() else str(answer).strip()
    )
    feedback_text = (
        None if feedback_source == "answer" or feedback is None or not feedback.strip() else feedback.strip()
    )
    if template == ENV_SDPG_HINT_TEMPLATE:
        if answer_text is None and feedback_text is None:
            return None
        lines = ["", "[Hindsight]", f"Outcome: {outcome}"]
        if feedback_text is not None:
            lines.append(f"Feedback: {feedback_text}")
        if answer_text is not None:
            lines.append(f"Reference answer: {answer_text}")
        lines.append("Do NOT state that you were given this hindsight.")
        return "\n".join(lines) + "\n"
    return privileged_hint(template, answer=answer_text, feedback=feedback_text, outcome=outcome)


def _turn_tool_names(result: RolloutResult, turn_msg_idx: int | None) -> list[str]:
    """Tool names invoked by the assistant message at ``turn_msg_idx`` (empty if none or unavailable)."""
    if turn_msg_idx is None or result.trajectory is None:
        return []
    messages = result.trajectory.messages
    if turn_msg_idx < 0 or turn_msg_idx >= len(messages):
        return []
    names: list[str] = []
    for call in messages[turn_msg_idx].tool_calls or ():
        if not isinstance(call, dict):
            continue
        fn = call.get("function")
        name = fn.get("name") if isinstance(fn, dict) else call.get("name")
        if isinstance(name, str) and name:
            names.append(name)
    return names


def _special_token_ids(tokenizer) -> set[int]:
    """All special/control token IDs registered on ``tokenizer`` (e.g. ``<|end|>``, ``<|channel|>``, ``<channel|>``,
    and non-special added structural delimiters such as Qwen3 ``<think>``, ``</think>``, ``<tool_call>``)."""
    ids: set[int] = set()
    for tid in getattr(tokenizer, "all_special_ids", ()) or ():
        if isinstance(tid, int):
            ids.add(tid)
    added = getattr(tokenizer, "added_tokens_decoder", None)
    if isinstance(added, dict):
        for tid, tok in added.items():
            if not isinstance(tid, int):
                continue
            if getattr(tok, "special", False):
                ids.add(tid)
                continue
            content = getattr(tok, "content", None)
            if isinstance(content, str) and len(content) >= 3 and content.startswith("<") and content.endswith(">"):
                ids.add(tid)
    return ids


def mask_sdpg_control_tokens(
    opd_loss_mask: torch.Tensor,
    completion_ids: torch.Tensor,
    tokenizer,
    *,
    header_prefix_tokens: int = 3,
) -> torch.Tensor:
    """Zero ``opd_loss_mask`` on special chat-template control tokens and on the opening channel header
    (``pos < header_prefix_tokens`` for rows starting with a special token, e.g. ``<|channel|>analysis<|message|>``)."""
    special_ids = _special_token_ids(tokenizer)
    if not special_ids or completion_ids.numel() == 0:
        return opd_loss_mask
    special_tensor = torch.tensor(sorted(special_ids), dtype=completion_ids.dtype, device=completion_ids.device)
    is_special = torch.isin(completion_ids, special_tensor)
    keep = ~is_special
    if header_prefix_tokens > 0 and completion_ids.size(1) > 0:
        starts_special = is_special[:, 0]
        if bool(starts_special.any()):
            prefix_width = min(header_prefix_tokens, completion_ids.size(1))
            keep = keep.clone()
            keep[starts_special, :prefix_width] = False
    if opd_loss_mask.dtype == torch.bool:
        return opd_loss_mask & keep
    return opd_loss_mask * keep.to(opd_loss_mask.dtype)


def build_causal_teacher_prompts(
    rows: list[TurnRow],
    turns_per_traj: list[int],
    rollout_results: list[RolloutResult],
    expanded_contexts: list[dict[str, Any] | None] | None,
    *,
    tokenizer,
    context_limit: int,
    template: str,
    feedback_source: EnvSDPGFeedbackSource,
    max_feedback_chars: int,
    batch_errors,
    exclude_tools: Sequence[str] = (),
    feedback_scope: EnvSDPGFeedbackScope = "episode",
) -> tuple[list[torch.Tensor], list[bool]]:
    """Per-row teacher prompt token tensors (``[prompt + hindsight]``) and hindsight-availability flags. Context
    overflows and context-count mismatches are recorded on ``batch_errors`` so all ranks fail uniformly at the fence."""
    if expanded_contexts is not None and len(expanded_contexts) != len(rollout_results):
        batch_errors.record(
            f"CausalEnvSDPG received {len(expanded_contexts)} contexts for {len(rollout_results)} rollout results, "
            "so teacher prompts would pair with the wrong episodes."
        )
        return [row.prompt_ids for row in rows], [False] * len(rows)

    teacher_prompts: list[torch.Tensor] = []
    has_hindsight: list[bool] = []
    boundary_ids = _resolve_user_turn_boundary_ids(tokenizer)
    excluded = frozenset(exclude_tools)
    offset = 0
    num_episodes = len(rollout_results)
    for ep_idx, turn_count in enumerate(turns_per_traj):
        ep_rows = rows[offset : offset + turn_count]
        offset += turn_count
        if ep_idx >= num_episodes:
            teacher_prompts.extend(row.prompt_ids for row in ep_rows)
            has_hindsight.extend([False] * len(ep_rows))
            continue

        result = rollout_results[ep_idx]
        ctx = None if expanded_contexts is None else expanded_contexts[ep_idx]
        answer = None if ctx is None else ctx.get(ANSWER_KEY)
        outcome = format_outcome_summary(result)

        for row in ep_rows:
            if not bool(row.loss_mask.any()) or row.negative_only:
                teacher_prompts.append(row.prompt_ids)
                has_hindsight.append(False)
                continue
            if excluded:
                turn_tools = _turn_tool_names(result, row.turn_msg_idx)
                if turn_tools and all(name in excluded for name in turn_tools):
                    teacher_prompts.append(row.prompt_ids)
                    has_hindsight.append(False)
                    continue
            feedback = (
                None
                if feedback_source == "answer"
                else extract_causal_feedback(
                    result,
                    row.turn_msg_idx,
                    max_feedback_chars,
                    feedback_scope=feedback_scope,
                    exclude_tools=exclude_tools,
                )
            )
            hint = format_causal_hindsight_hint(
                template,
                feedback_source=feedback_source,
                answer=answer,
                feedback=feedback,
                outcome=outcome,
            )
            if hint is None:
                teacher_prompts.append(row.prompt_ids)
                has_hindsight.append(False)
                continue
            hint_ids = tokenizer.encode(hint, add_special_tokens=False)
            if not hint_ids:
                teacher_prompts.append(row.prompt_ids)
                has_hindsight.append(False)
                continue
            hint_tensor = torch.tensor(hint_ids, dtype=row.prompt_ids.dtype, device=row.prompt_ids.device)
            teacher_prompt = _splice_hint_into_prompt(row.prompt_ids, hint_tensor, boundary_ids)
            total_len = int(teacher_prompt.numel() + row.completion_ids.numel())
            if total_len > context_limit:
                batch_errors.record(
                    f"CausalEnvSDPG teacher row of {total_len} tokens (prompt {row.prompt_ids.numel()} + "
                    f"hindsight {len(hint_ids)} + completion {row.completion_ids.numel()}) exceeds the model "
                    f"context window {context_limit}. Lower sdpg_max_feedback_chars or max_train_row_tokens."
                )
            teacher_prompts.append(teacher_prompt)
            has_hindsight.append(True)

    return teacher_prompts, has_hindsight


def env_sdpg_gate(
    loss_mask: torch.Tensor,
    advantages: torch.Tensor,
    gate_mode: EnvSDPGGateMode,
    *,
    dead_start_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Restrict ``loss_mask`` by ``gate_mode``: ``all_valid``, ``positive_advantage`` (``> 0``),
    ``zero_or_failed`` (``<= 0``), or ``zero_only`` (``0/G`` dead-start groups only, keeping mixed groups on pure
    on-policy GRPO)."""
    if gate_mode == "all_valid":
        return loss_mask
    adv = advantages.unsqueeze(1) if advantages.dim() == 1 else advantages
    if gate_mode == "positive_advantage":
        keep = adv > 0
    elif gate_mode == "zero_or_failed":
        keep = adv <= 0
    elif gate_mode == "zero_only":
        if dead_start_mask is not None:
            keep = dead_start_mask.unsqueeze(1) if dead_start_mask.dim() == 1 else dead_start_mask
        else:
            keep = adv == 0
    else:
        raise ValueError(f"Unsupported sdpg_gate_mode {gate_mode!r}")
    if loss_mask.dtype == torch.bool:
        return loss_mask & keep
    return loss_mask * keep.to(loss_mask.dtype)


def extract_top_kl_spans(
    per_token_kl: torch.Tensor,
    gate: torch.Tensor,
    completion_ids: torch.Tensor,
    tokenizer=None,
    *,
    top_k: int = _DIAGNOSTIC_TOP_K_SPANS,
    span_width: int = _DIAGNOSTIC_SPAN_WIDTH,
) -> list[dict[str, Any]]:
    """Top ``top_k`` highest-divergence contiguous token spans over active ``gate > 0`` positions."""
    kl = per_token_kl.detach().float().cpu()
    active = gate.detach().bool().cpu()
    ids = completion_ids.detach().cpu()
    candidates: list[dict[str, Any]] = []
    for row_idx in range(kl.size(0)):
        row_active = active[row_idx]
        if not bool(row_active.any()):
            continue
        row_kl = torch.where(row_active, kl[row_idx], torch.full_like(kl[row_idx], -1.0))
        width = kl.size(1)
        pos = 0
        while pos < width:
            end = min(pos + span_width, width)
            win_active = row_active[pos:end]
            if bool(win_active.any()):
                win_vals = kl[row_idx, pos:end][win_active]
                span_ids = ids[row_idx, pos:end].tolist()
                candidates.append(
                    {
                        "row": row_idx,
                        "start": pos,
                        "end": end,
                        "mean_kl": float(win_vals.mean().item()),
                        "max_kl": float(row_kl[pos:end].max().item()),
                        "token_ids": span_ids,
                        "text": tokenizer.decode(span_ids) if tokenizer is not None else None,
                    }
                )
            pos = end
    candidates.sort(key=lambda item: (item["max_kl"], item["mean_kl"]), reverse=True)
    return candidates[:top_k]


class CausalEnvSDPGMixin(OPDTermMixin):
    """Causal Env-SDPG objective mixed into ``DistributedAsyncEnvironmentalGRPOTrainer`` ahead of ``GRPOTrainer`` and
    ``ChunkedGRPOLogprobsMixin``. Runs a single student pass via ``CompletionTerm`` and pauses MoE routing replay
    around the privileged teacher pass."""

    _env_sdpg_active: bool = False
    _token_kl_diagnostics: list[dict[str, Any]] | None = None

    def _configure_env_sdpg(self) -> None:
        """Bind ``self.sdpg`` and ``self.sdpg_loss_fn`` from ``self.async_config``."""
        cfg = self.async_config
        self._token_kl_diagnostics = [] if cfg.sdpg_log_token_kl_diagnostics else None
        if not cfg.use_env_sdpg or cfg.sdpg_beta_base == 0.0:
            self.sdpg = SDPGArguments(sdpg_beta_base=0.0)
            self.sdpg_loss_fn = require_divergence(self.sdpg.sdpg_loss, jsd_beta=self.sdpg.sdpg_jsd_beta)
            self._env_sdpg_active = False
            return
        self._adopt_sdpg_arguments(cfg.sdpg_kwargs(exclude=_SDPG_TEMPLATE_EXCLUDE), exclude=_SDPG_TEMPLATE_EXCLUDE)
        self._env_sdpg_active = True

    @property
    def _full_logits_bytes_per_logit(self) -> int:
        """GRPO's plane plus the teacher's plane in the run's training dtype when Causal Env-SDPG is active."""
        if not self._env_sdpg_active:
            return FULL_LOGITS_BYTES_PER_LOGIT
        return FULL_LOGITS_BYTES_PER_LOGIT + resolve_training_dtype(self.args).itemsize

    def _compute_loss(self, model, inputs):
        if not self._env_sdpg_active or self.sdpg.sdpg_beta_base == 0.0:
            return super()._compute_loss(model, inputs)
        missing = [
            key for key in (TEACHER_PROMPT_IDS_KEY, TEACHER_PROMPT_MASK_KEY, OPD_LOSS_MASK_KEY) if key not in inputs
        ]
        if missing:
            raise RuntimeError(
                f"CausalEnvSDPG is active (sdpg_beta_base={self.sdpg.sdpg_beta_base}) but the batch is missing "
                f"{missing}, so the OPD term would be skipped and the step would train plain GRPO. "
                "_build_training_tensors builds these keys; keep them through batch buffering or set "
                "use_env_sdpg: false."
            )

        gate = inputs[OPD_LOSS_MASK_KEY].float()
        prefix = (inputs[TEACHER_PROMPT_IDS_KEY], inputs[TEACHER_PROMPT_MASK_KEY])
        completion = (inputs["completion_ids"], inputs["completion_mask"])

        teacher_hidden = None
        if self._use_chunked_grpo_logprobs:
            unwrapped = self.accelerator.unwrap_model(model)
            # Resolved before privileged_teacher_pass switches model to eval, matching the student's mode-based bound.
            dense = rows_forward_densely(unwrapped, self._scoring_batch_size())
            with privileged_teacher_pass(model), self._routing_replay_paused():
                teacher_hidden = self._chunked_forward_redirection(
                    model, unwrapped, self._teacher_hidden_states, unwrapped, *prefix, *completion, dense
                )

        term = CompletionTerm(gate, functools.partial(self._opd_scores, teacher_hidden))
        with self._scoring_with_completion_term(term):
            loss = super()._compute_loss(model, inputs)
        opd_per_token = self._opd_token_divergence(model, prefix, completion, term)

        real_rows = self.eval_split_rows(gate.size(0))
        real_opd = split_rows_head(opd_per_token, real_rows)
        real_gate = split_rows_head(gate, real_rows)
        opd = pooled_token_mean(real_opd, real_gate)

        beta = self._opd_beta()
        mode = "train" if model.training else "eval"
        metrics = self._opd_metrics(opd, beta)
        if self.async_config.sdpg_log_token_kl_diagnostics:
            metrics.update(
                self._record_token_kl_diagnostics(
                    real_opd, real_gate, split_rows_head(inputs["completion_ids"], real_rows)
                )
            )
        self.store_batch_metrics(metrics, mode, real_rows)

        if model.training:
            opd = opd / self.current_gradient_accumulation_steps
        return loss + beta * opd

    def drain_token_kl_diagnostics(self) -> list[dict[str, Any]]:
        """Return and clear recorded top-divergence token spans since the last drain."""
        if self._token_kl_diagnostics is None:
            return []
        drained = list(self._token_kl_diagnostics)
        self._token_kl_diagnostics.clear()
        return drained

    def _opd_token_divergence(self, model, prefix, completion, term: CompletionTerm) -> torch.Tensor:
        """``[B, C]`` divergence of the student from the teacher off the armed ``CompletionTerm``."""
        completion_ids = completion[0]
        parts = term.per_token or term.logits
        if sum(part.size(0) for part in parts) != completion_ids.size(0) or any(
            part.size(1) != completion_ids.size(1) for part in parts
        ):
            raise RuntimeError(
                f"CausalEnvSDPG reads completion rows off the GRPO loss forward, which handed back "
                f"{[tuple(part.shape[:2]) for part in parts]} for a {tuple(completion_ids.shape)} completion batch: "
                "TRL's _compute_loss no longer scores the policy through _get_per_token_logps_and_entropies, or an "
                "override forwards around it. Keep the loss forward on that scorer, or set use_env_sdpg: false."
            )
        if term.per_token:
            return torch.cat(term.per_token)
        with privileged_teacher_pass(model), self._routing_replay_paused():
            teacher_logits = self._completion_logits(model, *prefix, *completion)
        rows = [part.size(0) for part in term.logits]
        return torch.cat(
            [
                token_divergence(self.sdpg_loss_fn, student, teacher, self.sdpg.sdpg_temperature)
                for student, teacher in zip(term.logits, teacher_logits.split(rows), strict=True)
            ]
        )

    def _opd_scores(
        self,
        teacher_hidden: torch.Tensor,
        head: HeadProjector,
        student: list[torch.Tensor],
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Vocab-projected divergence at ``positions`` of the ``[B, C]`` completion window."""
        teacher = head.head_inputs(teacher_hidden.flatten(0, 1).index_select(0, positions), dropout=False)
        return projected_divergence(
            self.sdpg_loss_fn,
            head.project,
            student,
            head.project,
            teacher,
            self.sdpg.sdpg_temperature,
            vocab=head.width,
        )

    def _teacher_hidden_states(
        self, unwrapped_model, prefix_ids, prefix_mask, completion_ids, completion_mask, dense: bool
    ) -> torch.Tensor:
        """``[B, C, H]`` teacher hidden states aligned to the completion positions."""
        input_ids = torch.cat([prefix_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prefix_mask, completion_mask], dim=1)
        completion_width = completion_ids.size(1)
        if not dense:
            return self._backbone_hidden_state(unwrapped_model, input_ids, attention_mask, completion_width)
        return self._dense_completion_hidden_state(unwrapped_model, input_ids, attention_mask, completion_width)

    def _completion_logits(self, model, prefix_ids, prefix_mask, completion_ids, completion_mask) -> torch.Tensor:
        """``[B, C, V]`` teacher logits aligned on the sequence tail with the student completion."""
        keep = completion_ids.size(1) + 1
        input_ids = torch.cat([prefix_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prefix_mask, completion_mask], dim=1)
        trim = {"logits_to_keep": keep} if "logits_to_keep" in self.model_kwarg_keys else {}
        logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, **trim).logits
        return logits[:, -keep:-1, :]

    def _record_token_kl_diagnostics(
        self,
        per_token_kl: torch.Tensor,
        gate: torch.Tensor,
        completion_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Record top-divergence spans and return scalar token-KL diagnostics (uniform key set across ranks)."""
        active = gate.bool()
        active_vals = per_token_kl.detach().float()[active]
        max_kl = active_vals.max() if active_vals.numel() else torch.zeros((), device=per_token_kl.device)
        p95_kl = (
            torch.quantile(active_vals, 0.95) if active_vals.numel() else torch.zeros((), device=per_token_kl.device)
        )
        if self._token_kl_diagnostics is not None:
            tokenizer = getattr(self, "_tokenizer", None)
            spans = extract_top_kl_spans(per_token_kl, gate, completion_ids, tokenizer=tokenizer)
            if spans:
                top_row = int(spans[0]["row"])
                row_kl = per_token_kl[top_row].detach().float().cpu().tolist()
                row_gate = gate[top_row].detach().float().cpu().tolist()
                row_ids = completion_ids[top_row].detach().cpu().tolist()
                row_tokens = (
                    [tokenizer.decode([tid]) for tid in row_ids]
                    if tokenizer is not None
                    else [str(tid) for tid in row_ids]
                )
                self._token_kl_diagnostics.append(
                    {
                        "step": int(self.state.global_step),
                        "spans": spans,
                        "sample_row": {
                            "row": top_row,
                            "token_ids": row_ids,
                            "tokens": row_tokens,
                            "kl": [round(float(v), 5) for v in row_kl],
                            "gate": [round(float(v), 3) for v in row_gate],
                        },
                    }
                )
        return {"opd/token_kl_max": max_kl, "opd/token_kl_p95": p95_kl}
