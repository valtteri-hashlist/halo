#!/usr/bin/env python
"""Causal Env-SDPG: config parsing/refusals, per-turn hindsight extraction, 0/G dead-start rescue mask separation,
routing-replay pause around the teacher pass, and single-pass student + teacher OPD loss."""

import contextlib
import sys
import types
from unittest import mock

import pytest
import torch
from datasets import Dataset
from torch import nn

from halo.configs.grpo_environmental import ENV_SDPG_HINT_TEMPLATE, AsyncRolloutConfig
from halo.data.collators.self_distill import hint_literal_bytes
from halo.environments.episodes.episode_keys import SOLVE_RATE_KEY
from halo.environments.episodes.messages import Message, Trajectory
from halo.environments.rollouts.episode_loop import RolloutResult
from halo.trainers.distillation.divergences import reverse_kl_loss
from halo.trainers.grpo.environmental.environmental_rules import reject_unsupported_env_sdpg, uses_env_sdpg_answer
from halo.trainers.grpo.environmental.loss.causal_sdpg import (
    OPD_DEAD_GROUP_RESCUED_FRAC_KEY,
    OPD_FEEDBACK_TURN_FRAC_KEY,
    OPD_LOSS_MASK_KEY,
    SDPG_FEEDBACK_INFO_KEY,
    TEACHER_PROMPT_IDS_KEY,
    TEACHER_PROMPT_MASK_KEY,
    build_causal_teacher_prompts,
    env_sdpg_gate,
    extract_causal_feedback,
    format_causal_hindsight_hint,
    mask_sdpg_control_tokens,
)
from halo.trainers.grpo.environmental.step_batch import ZERO_GRADIENT_ROUND_KEY, BatchBuildFence
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from halo.trainers.grpo.environmental.trajectory_tokenize import TurnRow
from tests.common.env_grpo_batch import batch_host
from tests.common.repo import load_script_module


class _CharTokenizer:
    """One token id per character so teacher prompts decode back to exact hindsight text."""

    pad_token_id = 0
    eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(ch) for ch in text]

    def decode(self, token_ids: list[int]) -> str:
        return "".join(chr(t) for t in token_ids if 32 <= t < 127)


def _decode_row(ids: torch.Tensor, mask: torch.Tensor) -> str:
    return "".join(chr(int(t)) for t in ids[mask.bool()].tolist())


def _multi_turn_episode(
    reward: float,
    *,
    solved: bool | None = None,
    info_feedback: str | None = None,
) -> RolloutResult:
    messages = [
        Message.user("Solve problem X"),
        Message.assistant("try 1", token_ids=[11, 12], prompt_token_ids=[65, 66]),
        Message.tool("AssertionError: expected 42, got 0", tool_call_id="c1", name="python"),
        Message.assistant("try 2", token_ids=[13, 14], prompt_token_ids=[65, 66, 67]),
        Message.tool("TimeoutError on test 3", tool_call_id="c2", name="python"),
        Message.assistant("final guess", token_ids=[15, 16], prompt_token_ids=[65, 66, 67, 68]),
    ]
    info = {} if info_feedback is None else {SDPG_FEEDBACK_INFO_KEY: info_feedback}
    metrics = {} if solved is None else {SOLVE_RATE_KEY: 1.0 if solved else 0.0}
    traj = Trajectory(messages=messages, total_reward=reward, done=True, info=info)
    return RolloutResult(prompt="Solve problem X", trajectory=traj, total_reward=reward, metrics=metrics)


def _sdpg_batch_host(
    rows_per_episode: list[list[TurnRow]],
    *,
    num_generations: int = 2,
    use_env_sdpg: bool = True,
    sdpg_beta_base: float = 0.5,
    sdpg_beta_warmup_steps: int = 0,
    sdpg_feedback_source: str = "both",
    sdpg_gate_mode: str = "all_valid",
    sdpg_rescue_degenerate_groups: bool = True,
    drop_degenerate_groups: bool = True,
    zero_gradient_round_limit: int | None = 1,
    context_limit: int = 4096,
    global_step: int = 0,
):
    flat_rows = [r for ep in rows_per_episode for r in ep]
    width = max(len(r.completion_ids) for r in flat_rows)
    host = batch_host(
        flat_rows, torch.full((len(flat_rows), width), -1.0), training=True, num_generations=num_generations
    )
    sdpg_kwargs = (
        {
            "use_env_sdpg": True,
            "sdpg_beta_base": sdpg_beta_base,
            "sdpg_beta_warmup_steps": sdpg_beta_warmup_steps,
            "sdpg_feedback_source": sdpg_feedback_source,
            "sdpg_gate_mode": sdpg_gate_mode,
            "sdpg_rescue_degenerate_groups": sdpg_rescue_degenerate_groups,
        }
        if use_env_sdpg
        else {"use_env_sdpg": False}
    )
    host.async_config = AsyncRolloutConfig(
        train_on_sampled_tokens=True,
        drop_degenerate_groups=drop_degenerate_groups,
        zero_gradient_round_limit=zero_gradient_round_limit,
        **sdpg_kwargs,
    )
    host._tokenizer = _CharTokenizer()
    host._context_limit = lambda: context_limit
    host._tokenize_step_rows = lambda _results: rows_per_episode
    host.state = types.SimpleNamespace(global_step=global_step, max_steps=100)
    host._configure_env_sdpg()
    return host


def test_default_config_leaves_env_sdpg_off_and_rejects_stray_knobs():
    cfg = AsyncRolloutConfig()
    assert cfg.use_env_sdpg is False
    assert not uses_env_sdpg_answer(cfg)

    for knob, value in (
        ("sdpg_beta_base", 0.5),
        ("sdpg_feedback_source", "env_feedback"),
        ("sdpg_gate_mode", "zero_or_failed"),
        ("sdpg_rescue_degenerate_groups", False),
        ("sdpg_max_feedback_chars", 512),
        ("sdpg_hint_template", "Answer: {answer}"),
        ("sdpg_log_token_kl_diagnostics", True),
        ("sdpg_temperature", 2.0),
    ):
        with pytest.raises(ValueError, match="use_env_sdpg off"):
            AsyncRolloutConfig(**{knob: value})


def test_invalid_env_sdpg_knobs_and_template_mismatches_are_refused():
    with pytest.raises(ValueError, match="sdpg_gate_mode"):
        AsyncRolloutConfig(use_env_sdpg=True, sdpg_gate_mode="bogus")
    with pytest.raises(ValueError, match="sdpg_feedback_source"):
        AsyncRolloutConfig(use_env_sdpg=True, sdpg_feedback_source="bogus")
    with pytest.raises(ValueError, match="sdpg_max_feedback_chars"):
        AsyncRolloutConfig(use_env_sdpg=True, sdpg_max_feedback_chars=0)
    with pytest.raises(ValueError, match="sdpg_hint_template"):
        AsyncRolloutConfig(use_env_sdpg=True, sdpg_hint_template="Hint: {unknown_slot}")
    with pytest.raises(ValueError, match="sdpg_feedback_source='env_feedback'"):
        AsyncRolloutConfig(use_env_sdpg=True, sdpg_feedback_source="env_feedback", sdpg_hint_template="{answer}")
    with pytest.raises(ValueError, match="sdpg_feedback_source='answer'"):
        AsyncRolloutConfig(use_env_sdpg=True, sdpg_feedback_source="answer", sdpg_hint_template="{feedback}")


def test_construction_refusals_for_packed_microbatches_and_missing_answer():
    packed = AsyncRolloutConfig(use_env_sdpg=True, packed_microbatch_tokens=4096)
    with pytest.raises(ValueError, match="packed_microbatch_tokens"):
        reject_unsupported_env_sdpg(packed)

    no_answer_ds = Dataset.from_dict({"prompt": ["p"]})
    with_answer_ds = Dataset.from_dict({"prompt": ["p"], "answer": ["42"]})

    both_cfg = AsyncRolloutConfig(use_env_sdpg=True, sdpg_feedback_source="both")
    with pytest.raises(ValueError, match="'answer'"):
        reject_unsupported_env_sdpg(both_cfg, no_answer_ds)
    reject_unsupported_env_sdpg(both_cfg, with_answer_ds)

    env_only_cfg = AsyncRolloutConfig(use_env_sdpg=True, sdpg_feedback_source="env_feedback")
    assert not uses_env_sdpg_answer(env_only_cfg)
    reject_unsupported_env_sdpg(env_only_cfg, no_answer_ds)


def test_declared_row_length_adds_hint_literal_bytes_only_when_active():
    off_cfg = AsyncRolloutConfig(rollout_max_tokens=2048, max_train_row_tokens=4096)
    assert DistributedAsyncEnvironmentalGRPOTrainer.declared_row_length(None, off_cfg) == 4096

    zero_cfg = AsyncRolloutConfig(
        use_env_sdpg=True, sdpg_beta_base=0.0, rollout_max_tokens=2048, max_train_row_tokens=4096
    )
    assert DistributedAsyncEnvironmentalGRPOTrainer.declared_row_length(None, zero_cfg) == 4096

    on_cfg = AsyncRolloutConfig(
        use_env_sdpg=True, sdpg_beta_base=0.5, rollout_max_tokens=2048, max_train_row_tokens=4096
    )
    assert DistributedAsyncEnvironmentalGRPOTrainer.declared_row_length(None, on_cfg) == (
        4096 + hint_literal_bytes(ENV_SDPG_HINT_TEMPLATE)
    )


def test_causal_feedback_extracts_strictly_future_turns_and_info_feedback():
    ep = _multi_turn_episode(0.0, solved=False, info_feedback="Grader: failed case #4")
    # Messages: 0=user, 1=asst(t0), 2=tool(c1), 3=asst(t1), 4=tool(c2), 5=asst(t2)
    fb_t0 = extract_causal_feedback(ep, turn_msg_idx=1, max_feedback_chars=2048)
    fb_t1 = extract_causal_feedback(ep, turn_msg_idx=3, max_feedback_chars=2048)
    fb_t2 = extract_causal_feedback(ep, turn_msg_idx=5, max_feedback_chars=2048)

    assert "[python] AssertionError: expected 42, got 0" in fb_t0
    assert "[python] TimeoutError on test 3" in fb_t0
    assert "Grader: failed case #4" in fb_t0
    assert "try 2" not in fb_t0 and "final guess" not in fb_t0

    assert "AssertionError" not in fb_t1
    assert "[python] TimeoutError on test 3" in fb_t1
    assert "Grader: failed case #4" in fb_t1

    assert fb_t2 == "Grader: failed case #4"

    capped = extract_causal_feedback(ep, turn_msg_idx=1, max_feedback_chars=20)
    assert "[truncated " in capped

    # Compact info['sdpg_feedback'] precedes long tool logs so it survives truncation.
    long_ep = _multi_turn_episode(0.0, solved=False, info_feedback="VERDICT=FAIL | LINT_CAUSE: width mismatch")
    long_ep.trajectory.messages[2] = Message.tool("x" * 4000, tool_call_id="c1", name="run_sim")
    prioritized = extract_causal_feedback(long_ep, turn_msg_idx=1, max_feedback_chars=120)
    assert prioritized.startswith("VERDICT=FAIL | LINT_CAUSE: width mismatch")
    assert "[truncated " in prioritized

    bad_ep = _multi_turn_episode(0.0)
    bad_ep.trajectory.info[SDPG_FEEDBACK_INFO_KEY] = ["not", "a", "string"]
    with pytest.raises(TypeError, match="sdpg_feedback"):
        extract_causal_feedback(bad_ep, turn_msg_idx=1, max_feedback_chars=256)


def test_teacher_prompt_overflow_records_on_batch_errors_fence():
    ep = _multi_turn_episode(0.0, solved=False, info_feedback="detailed verifier failure trace")
    turn_row = TurnRow(
        torch.tensor([65, 66]),
        torch.tensor([11, 12]),
        torch.tensor([1, 1], dtype=torch.bool),
        None,
        None,
        turn_msg_idx=1,
    )
    fence = BatchBuildFence()
    build_causal_teacher_prompts(
        [turn_row],
        [1],
        [ep],
        [{"answer": "42"}],
        tokenizer=_CharTokenizer(),
        context_limit=20,
        template=ENV_SDPG_HINT_TEMPLATE,
        feedback_source="both",
        max_feedback_chars=256,
        batch_errors=fence,
    )
    with pytest.raises(ValueError, match="exceeds the model context window 20"):
        fence.reject()


def test_zero_of_g_dead_start_rescue_preserves_grpo_mask_and_dapo_normalizer():
    """Group A (0/2 dead-start) leaves GRPO tool_mask and DAPO num_items_in_batch untouched while staying active in
    opd_loss_mask and attention-valid in completion_mask."""
    ep_dead_0 = _multi_turn_episode(0.0, solved=False)
    ep_dead_1 = _multi_turn_episode(0.0, solved=False)
    ep_solve = _multi_turn_episode(1.0, solved=True)
    ep_fail = _multi_turn_episode(0.0, solved=False)
    episodes = [ep_dead_0, ep_dead_1, ep_solve, ep_fail]
    contexts = [{"answer": "42"}, {"answer": "42"}, {"answer": "7"}, {"answer": "7"}]

    def make_row(prompt_tok: int, comp_len: int) -> TurnRow:
        return TurnRow(
            torch.tensor([prompt_tok]),
            torch.arange(10, 10 + comp_len),
            torch.ones(comp_len, dtype=torch.bool),
            None,
            None,
            turn_msg_idx=1,
        )

    rows_per_ep = [[make_row(65, 3)], [make_row(66, 4)], [make_row(67, 5)], [make_row(68, 2)]]
    host = _sdpg_batch_host(rows_per_ep, sdpg_rescue_degenerate_groups=True, sdpg_gate_mode="all_valid")
    batch = host._build_training_tensors(episodes, torch.device("cpu"), "train", 0, [[] for _ in episodes], contexts)

    # GRPO tool_mask drops Group A (rows 0, 1) and keeps Group B (rows 2, 3); DAPO normalizer counts only 5 + 2 = 7.
    assert batch["tool_mask"].sum(dim=1).tolist() == [0, 0, 5, 2]
    assert batch["num_items_in_batch"].item() == 7
    assert batch["advantages"][:2].tolist() == [0.0, 0.0]

    # OPD rescues Group A (all 4 rows active) and keeps completion_mask attention-valid for all 4 rows.
    assert batch[OPD_LOSS_MASK_KEY].sum(dim=1).tolist() == [3, 4, 5, 2]
    assert batch["completion_mask"].sum(dim=1).tolist() == [3, 4, 5, 2]
    assert host._metrics["train"][OPD_DEAD_GROUP_RESCUED_FRAC_KEY] == [1.0]
    assert host._metrics["train"][OPD_FEEDBACK_TURN_FRAC_KEY] == [1.0]

    # Teacher prompts carry hindsight and are left-padded.
    assert batch[TEACHER_PROMPT_IDS_KEY].shape == batch[TEACHER_PROMPT_MASK_KEY].shape
    assert batch[TEACHER_PROMPT_MASK_KEY][:, -1].all()
    assert "Reference answer: 42" in _decode_row(batch[TEACHER_PROMPT_IDS_KEY][0], batch[TEACHER_PROMPT_MASK_KEY][0])
    assert "AssertionError" in _decode_row(batch[TEACHER_PROMPT_IDS_KEY][0], batch[TEACHER_PROMPT_MASK_KEY][0])

    # With rescue disabled, Group A leaves BOTH tool_mask and opd_loss_mask and completion_mask.
    no_rescue = _sdpg_batch_host(rows_per_ep, sdpg_rescue_degenerate_groups=False, sdpg_gate_mode="all_valid")
    batch_nr = no_rescue._build_training_tensors(
        episodes, torch.device("cpu"), "train", 0, [[] for _ in episodes], contexts
    )
    assert batch_nr["tool_mask"].sum(dim=1).tolist() == [0, 0, 5, 2]
    assert batch_nr[OPD_LOSS_MASK_KEY].sum(dim=1).tolist() == [0, 0, 5, 2]
    assert batch_nr["completion_mask"].sum(dim=1).tolist() == [0, 0, 5, 2]
    assert batch_nr["num_items_in_batch"].item() == 7
    assert no_rescue._metrics["train"][OPD_DEAD_GROUP_RESCUED_FRAC_KEY] == [0.0]


def test_gate_modes_select_exact_rows():
    mask = torch.ones(4, 2, dtype=torch.bool)
    advantages = torch.tensor([0.0, 0.0, 1.0, -1.0])
    assert env_sdpg_gate(mask, advantages, "all_valid").sum(dim=1).tolist() == [2, 2, 2, 2]
    assert env_sdpg_gate(mask, advantages, "positive_advantage").sum(dim=1).tolist() == [0, 0, 2, 0]
    assert env_sdpg_gate(mask, advantages, "zero_or_failed").sum(dim=1).tolist() == [2, 2, 0, 2]


def test_rescued_all_dead_round_does_not_trip_zero_gradient_round_limit():
    episodes = [_multi_turn_episode(0.0, solved=False), _multi_turn_episode(0.0, solved=False)]
    contexts = [{"answer": "42"}, {"answer": "42"}]
    rows = [
        [
            TurnRow(
                torch.tensor([65]), torch.tensor([11, 12]), torch.ones(2, dtype=torch.bool), None, None, turn_msg_idx=1
            )
        ],
        [
            TurnRow(
                torch.tensor([66]), torch.tensor([13, 14]), torch.ones(2, dtype=torch.bool), None, None, turn_msg_idx=1
            )
        ],
    ]
    host = _sdpg_batch_host(rows, zero_gradient_round_limit=1, sdpg_beta_base=0.5, sdpg_beta_warmup_steps=0)
    batch = host._build_training_tensors(episodes, torch.device("cpu"), "train", 0, [[], []], contexts)
    assert batch["tool_mask"].sum().item() == 0
    assert batch[OPD_LOSS_MASK_KEY].sum().item() == 4
    assert host._metrics["train"][ZERO_GRADIENT_ROUND_KEY] == [0.0]
    assert host._zero_gradient_rounds == 0

    # At warmup step 0, beta == 0 so OPD contributes no gradient and zero_gradient_round_limit=1 still fires.
    cold = _sdpg_batch_host(
        rows, zero_gradient_round_limit=1, sdpg_beta_base=0.5, sdpg_beta_warmup_steps=5, global_step=0
    )
    with pytest.raises(RuntimeError, match="zero_gradient_round_limit=1"):
        cold._build_training_tensors(episodes, torch.device("cpu"), "train", 0, [[], []], contexts)


class _ContextLogitTable(nn.Module):
    """Toy causal LM whose logits depend on prefix length so student and hinted teacher diverge."""

    def __init__(self):
        super().__init__()
        self.table = nn.Parameter(torch.randn(64, 7, generator=torch.Generator().manual_seed(0)))
        self.training_trace: list[tuple[bool, bool]] = []

    def forward(self, input_ids, attention_mask, use_cache=False, logits_to_keep=None):
        self.training_trace.append((self.training, torch.is_grad_enabled()))
        shift = 3 * attention_mask.sum(-1, keepdim=True)
        logits = self.table[(input_ids + shift) % 64]
        if logits_to_keep is not None:
            logits = logits[:, -logits_to_keep:]
        return types.SimpleNamespace(logits=logits)


def test_compute_loss_pauses_routing_replay_during_teacher_pass_and_matches_exact_opd(monkeypatch):
    events: list[str] = []

    class _FakeInjector:
        @contextlib.contextmanager
        def paused(self):
            events.append("pause_enter")
            try:
                yield
            finally:
                events.append("pause_exit")

    model = _ContextLogitTable().train()
    trainer = object.__new__(DistributedAsyncEnvironmentalGRPOTrainer)
    trainer.model = model
    trainer.async_config = AsyncRolloutConfig(
        use_env_sdpg=True, sdpg_beta_base=0.5, sdpg_temperature=1.0, sdpg_log_token_kl_diagnostics=True
    )
    trainer._configure_env_sdpg()
    trainer._use_chunked_grpo_logprobs = False
    trainer._routing_injector = _FakeInjector()
    trainer._tokenizer = _CharTokenizer()
    trainer.state = types.SimpleNamespace(global_step=4, max_steps=10)
    trainer.current_gradient_accumulation_steps = 2
    trainer.model_kwarg_keys = {"logits_to_keep"}
    trainer.eval_split_rows = lambda n: n
    stored = {}
    trainer.store_metrics = lambda metrics, train_eval, rows=1: stored.update(metrics)

    def fake_grpo_loss(self, m, inputs):
        events.append("student_forward")
        with self._capturing_forward_logits(m, inputs["completion_ids"].size(1)):
            self._completion_logits(
                m, inputs["prompt_ids"], inputs["prompt_mask"], inputs["completion_ids"], inputs["completion_mask"]
            )
        return torch.tensor(1.0)

    monkeypatch.setattr("trl.GRPOTrainer._compute_loss", fake_grpo_loss)

    inputs = {
        "prompt_ids": torch.tensor([[0, 1, 2], [3, 4, 5]]),
        "prompt_mask": torch.tensor([[0, 1, 1], [1, 1, 1]], dtype=torch.bool),
        TEACHER_PROMPT_IDS_KEY: torch.tensor([[1, 2, 9, 9], [3, 4, 5, 9]]),
        TEACHER_PROMPT_MASK_KEY: torch.tensor([[1, 1, 1, 1], [1, 1, 1, 1]], dtype=torch.bool),
        "completion_ids": torch.tensor([[65, 66, 67], [68, 69, 0]]),
        "completion_mask": torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool),
        "tool_mask": torch.tensor([[0, 0, 0], [1, 1, 0]], dtype=torch.bool),
        OPD_LOSS_MASK_KEY: torch.tensor([[1, 0, 1], [1, 1, 0]], dtype=torch.bool),
        "advantages": torch.tensor([0.0, 0.5]),
    }

    loss = trainer._compute_loss(model, inputs)

    # Routing replay was paused around the teacher forward, NOT during the student forward.
    assert events == ["student_forward", "pause_enter", "pause_exit"]
    assert model.training_trace == [(True, True), (False, False)]
    assert model.training is True

    with torch.no_grad():
        student = trainer._completion_logits(
            model, inputs["prompt_ids"], inputs["prompt_mask"], inputs["completion_ids"], inputs["completion_mask"]
        )
        teacher = trainer._completion_logits(
            model,
            inputs[TEACHER_PROMPT_IDS_KEY],
            inputs[TEACHER_PROMPT_MASK_KEY],
            inputs["completion_ids"],
            inputs["completion_mask"],
        )
    per_token = reverse_kl_loss(student, teacher, 1.0).sum(-1)
    expected_opd = per_token[inputs[OPD_LOSS_MASK_KEY]].mean()
    torch.testing.assert_close(loss.detach(), 1.0 + 0.5 * expected_opd / 2)
    torch.testing.assert_close(stored["opd_loss"], expected_opd)
    assert stored["opd_beta"] == 0.5
    assert "opd/token_kl_max" in stored and "opd/token_kl_p95" in stored
    diagnostics = trainer.drain_token_kl_diagnostics()
    assert len(diagnostics) == 1 and diagnostics[0]["step"] == 4 and len(diagnostics[0]["spans"]) >= 1
    assert trainer.drain_token_kl_diagnostics() == []


def test_chunked_teacher_pass_holds_routing_replay_paused_and_missing_keys_fail_loud(monkeypatch):
    events: list[str] = []

    class _FakeInjector:
        @contextlib.contextmanager
        def paused(self):
            events.append("pause_enter")
            try:
                yield
            finally:
                events.append("pause_exit")

    trainer = object.__new__(DistributedAsyncEnvironmentalGRPOTrainer)
    trainer.async_config = AsyncRolloutConfig(use_env_sdpg=True, sdpg_beta_base=0.5)
    trainer._configure_env_sdpg()
    with pytest.raises(RuntimeError, match="teacher_prompt_ids"):
        trainer._compute_loss(nn.Linear(2, 2), {"completion_ids": torch.ones(1, 2, dtype=torch.long)})

    # Chunked path: verify routing replay is paused while _teacher_hidden_states runs, and restored before student.
    model = nn.Linear(2, 2).train()
    trainer.model = model
    trainer._use_chunked_grpo_logprobs = True
    trainer._routing_injector = _FakeInjector()
    trainer.accelerator = types.SimpleNamespace(unwrap_model=lambda m: m)
    trainer.args = types.SimpleNamespace(per_device_train_batch_size=1, per_device_eval_batch_size=1)
    trainer.state = types.SimpleNamespace(global_step=1, max_steps=10)
    trainer.current_gradient_accumulation_steps = 1
    trainer.eval_split_rows = lambda n: n
    trainer.store_metrics = lambda *a, **kw: None

    def fake_redirect(_model, _unwrapped, fn, *args):
        events.append(f"teacher_training={model.training}_grad={torch.is_grad_enabled()}")
        return torch.zeros(1, 2, 4)

    def fake_student(self, m, inputs):
        events.append(f"student_training={m.training}_grad={torch.is_grad_enabled()}")
        self._armed_completion_term.per_token.append(torch.tensor([[0.2, 0.4]]))
        return torch.tensor(1.0)

    trainer._forward_redirection = fake_redirect
    monkeypatch.setattr("trl.GRPOTrainer._compute_loss", fake_student)

    inputs = {
        "prompt_ids": torch.tensor([[1, 2]]),
        "prompt_mask": torch.tensor([[1, 1]], dtype=torch.bool),
        TEACHER_PROMPT_IDS_KEY: torch.tensor([[1, 2, 3]]),
        TEACHER_PROMPT_MASK_KEY: torch.tensor([[1, 1, 1]], dtype=torch.bool),
        "completion_ids": torch.tensor([[4, 5]]),
        "completion_mask": torch.tensor([[1, 1]], dtype=torch.bool),
        OPD_LOSS_MASK_KEY: torch.tensor([[1, 1]], dtype=torch.bool),
    }
    loss = trainer._compute_loss(model, inputs)
    assert events == [
        "pause_enter",
        "teacher_training=False_grad=False",
        "pause_exit",
        "student_training=True_grad=True",
    ]
    torch.testing.assert_close(loss, torch.tensor(1.0 + 0.5 * 0.3))


def test_format_causal_hindsight_hint_handles_default_and_custom_templates():
    # Default template omits absent sections cleanly instead of printing blank labels.
    only_ans = format_causal_hindsight_hint(
        ENV_SDPG_HINT_TEMPLATE, feedback_source="both", answer="42", feedback=None, outcome="failed (reward=0)"
    )
    assert "Reference answer: 42" in only_ans and "Feedback:" not in only_ans

    only_fb = format_causal_hindsight_hint(
        ENV_SDPG_HINT_TEMPLATE,
        feedback_source="env_feedback",
        answer="42",
        feedback="err",
        outcome="failed (reward=0)",
    )
    assert "Feedback: err" in only_fb and "Reference answer:" not in only_fb

    neither = format_causal_hindsight_hint(
        ENV_SDPG_HINT_TEMPLATE, feedback_source="env_feedback", answer="42", feedback=None, outcome="failed (reward=0)"
    )
    assert neither is None

    custom = format_causal_hindsight_hint(
        "Ans={answer}; Out={outcome}; Fb={feedback}",
        feedback_source="both",
        answer="42",
        feedback="err",
        outcome="failed",
    )
    assert custom == "Ans=42; Out=failed; Fb=err"


def test_env_grpo_script_refuses_unsupported_env_sdpg_before_any_load(tmp_path):
    script = load_script_module("scripts/training/grpo/environmental.py", "halo_test_env_sdpg_script")
    base = (
        f"model_name_or_path: dummy/model\noutput_dir: {tmp_path / 'out'}\n"
        "bf16: false\nuse_cpu: true\nenvironment_type: native_math\n"
    )
    stray_cfg = tmp_path / "stray.yaml"
    stray_cfg.write_text(base + "sdpg_beta_base: 0.5\n")
    with (
        mock.patch("halo.entrypoints.script.install_log_tee"),
        mock.patch.object(sys, "argv", ["prog", str(stray_cfg)]),
        mock.patch.object(script, "init_training_script", side_effect=AssertionError("reached the load")),
        pytest.raises(ValueError, match="use_env_sdpg"),
    ):
        script.main()

    packed_cfg = tmp_path / "packed.yaml"
    packed_cfg.write_text(base + "use_env_sdpg: true\nsdpg_beta_base: 0.5\npacked_microbatch_tokens: 4096\n")
    with (
        mock.patch("halo.entrypoints.script.install_log_tee"),
        mock.patch.object(sys, "argv", ["prog", str(packed_cfg)]),
        mock.patch.object(script, "init_training_script", side_effect=AssertionError("reached the load")),
        pytest.raises(ValueError, match="packed_microbatch_tokens"),
    ):
        script.main()


def test_build_causal_teacher_prompts_splices_hint_before_assistant_header():
    class _ChatTokenizer(_CharTokenizer):
        chat_template = "dummy"

        def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=False):
            text = "".join(f"<U>{m['content']}</U>" for m in messages)
            if add_generation_prompt:
                text += "<A>"
            return text

    tok = _ChatTokenizer()
    p0 = torch.tensor(tok.encode("<S>sys</S><U>task</U><A>"), dtype=torch.long)
    p1 = torch.tensor(tok.encode("<S>sys</S><U>task</U><A>try1<T>err</T><A>"), dtype=torch.long)
    row0 = TurnRow(
        prompt_ids=p0,
        completion_ids=torch.tensor([1, 2]),
        loss_mask=torch.tensor([1, 1]),
        sampling_logps=None,
        turn_routing=None,
        turn_msg_idx=1,
    )
    row1 = TurnRow(
        prompt_ids=p1,
        completion_ids=torch.tensor([3, 4]),
        loss_mask=torch.tensor([1, 1]),
        sampling_logps=None,
        turn_routing=None,
        turn_msg_idx=3,
    )
    res = _multi_turn_episode(reward=0.0, solved=False, info_feedback="VERDICT: FAIL")
    errors = BatchBuildFence()
    prompts, has_hint = build_causal_teacher_prompts(
        [row0, row1],
        [2],
        [res],
        [{"answer": "gold"}],
        tokenizer=tok,
        context_limit=4096,
        template=ENV_SDPG_HINT_TEMPLATE,
        feedback_source="both",
        max_feedback_chars=256,
        batch_errors=errors,
    )
    assert errors.reason is None
    assert has_hint == [True, True]
    dec0 = "".join(chr(i) for i in prompts[0].tolist())
    dec1 = "".join(chr(i) for i in prompts[1].tolist())
    assert dec0.endswith("</U><A>") and "[Hindsight]" in dec0
    assert dec0.index("[Hindsight]") < dec0.index("</U><A>")
    assert dec1.endswith("<T>err</T><A>") and "[Hindsight]" in dec1
    assert dec1.index("[Hindsight]") < dec1.index("</U><A>")


def test_build_causal_teacher_prompts_excludes_epistemic_tool_turns():
    messages = [
        Message.user("Fix Verilog module"),
        Message.assistant(
            "",
            tool_calls=[{"id": "c1", "type": "function", "function": {"name": "write_rtl", "arguments": "{}"}}],
            token_ids=[11, 12],
            prompt_token_ids=[65, 66],
        ),
        Message.tool("Wrote rtl.sv", tool_call_id="c1", name="write_rtl"),
        Message.assistant(
            "",
            tool_calls=[{"id": "c2", "type": "function", "function": {"name": "run_sim", "arguments": "{}"}}],
            token_ids=[13, 14],
            prompt_token_ids=[65, 66, 67],
        ),
        Message.tool("FAIL mismatch at cycle 5", tool_call_id="c2", name="run_sim"),
        Message.assistant(
            "",
            tool_calls=[
                {"id": "c3", "type": "function", "function": {"name": "write_rtl", "arguments": "{}"}},
                {"id": "c4", "type": "function", "function": {"name": "run_lint", "arguments": "{}"}},
            ],
            token_ids=[15, 16],
            prompt_token_ids=[65, 66, 67, 68],
        ),
    ]
    res = RolloutResult(
        prompt="Fix Verilog module",
        trajectory=Trajectory(
            messages=messages,
            total_reward=0.0,
            done=True,
            info={SDPG_FEEDBACK_INFO_KEY: "VERDICT: FAIL"},
        ),
        total_reward=0.0,
        metrics={SOLVE_RATE_KEY: 0.0},
    )
    rows = [
        TurnRow(torch.tensor([65, 66]), torch.tensor([11, 12]), torch.tensor([1, 1]), None, None, turn_msg_idx=1),
        TurnRow(torch.tensor([65, 66, 67]), torch.tensor([13, 14]), torch.tensor([1, 1]), None, None, turn_msg_idx=3),
        TurnRow(
            torch.tensor([65, 66, 67, 68]), torch.tensor([15, 16]), torch.tensor([1, 1]), None, None, turn_msg_idx=5
        ),
    ]
    errors = BatchBuildFence()
    prompts, has_hint = build_causal_teacher_prompts(
        rows,
        [3],
        [res],
        [None],
        tokenizer=_CharTokenizer(),
        context_limit=4096,
        template=ENV_SDPG_HINT_TEMPLATE,
        feedback_source="env_feedback",
        max_feedback_chars=256,
        batch_errors=errors,
        exclude_tools=["run_lint", "run_sim"],
    )
    assert errors.reason is None
    # Pure write_rtl turn and mixed write_rtl+run_lint turn keep hindsight; pure run_sim turn is masked out.
    assert has_hint == [True, False, True]
    assert torch.equal(prompts[1], rows[1].prompt_ids)
    assert prompts[0].numel() > rows[0].prompt_ids.numel()
    assert prompts[2].numel() > rows[2].prompt_ids.numel()


def test_mask_sdpg_control_tokens_zeros_special_and_channel_header():
    class _SpecialTokenizer(_CharTokenizer):
        all_special_ids = [900, 901, 902]  # e.g. <|channel|>, <|message|>, <|end|>

    # Row 0 starts with special <|channel|> (900), followed by 'analysis' (50), <|message|> (901), body (65, 66), <|end|> (902), body (67).
    # Row 1 has plain tokens (65..70) with a special <|end|> (902) in the middle.
    comp_ids = torch.tensor(
        [
            [900, 50, 901, 65, 66, 902, 67],
            [65, 66, 67, 902, 68, 69, 70],
        ],
        dtype=torch.long,
    )
    mask = torch.ones_like(comp_ids, dtype=torch.bool)
    masked = mask_sdpg_control_tokens(mask, comp_ids, _SpecialTokenizer())
    assert masked[0].tolist() == [False, False, False, True, True, False, True]
    assert masked[1].tolist() == [True, True, True, False, True, True, True]


def test_mask_sdpg_control_tokens_masks_non_special_added_delimiters():
    class _AddedTok:
        def __init__(self, content: str, special: bool = False):
            self.content = content
            self.special = special

    class _Qwen3LikeTokenizer(_CharTokenizer):
        all_special_ids = [151645]  # <|im_end|>
        added_tokens_decoder = {
            151645: _AddedTok("<|im_end|>", special=True),
            151667: _AddedTok("<think>", special=False),
            151668: _AddedTok("</think>", special=False),
            151657: _AddedTok("<tool_call>", special=False),
            151658: _AddedTok("</tool_call>", special=False),
        }

    comp_ids = torch.tensor([[151667, 65, 66, 151668, 151657, 67, 151658, 151645]], dtype=torch.long)
    mask = torch.ones_like(comp_ids, dtype=torch.bool)
    masked = mask_sdpg_control_tokens(mask, comp_ids, _Qwen3LikeTokenizer(), header_prefix_tokens=0)
    assert masked[0].tolist() == [False, True, True, False, False, True, False, False]


def test_env_sdpg_rejects_invalid_exclude_tools():
    with pytest.raises(ValueError, match="sdpg_exclude_tools"):
        AsyncRolloutConfig(use_env_sdpg=True, sdpg_beta_base=0.1, sdpg_exclude_tools=[""])
    with pytest.raises(ValueError, match="use_env_sdpg"):
        AsyncRolloutConfig(use_env_sdpg=False, sdpg_exclude_tools=["run_sim"])


def test_env_sdpg_gate_zero_only_targets_dead_start_groups_only():
    # Group 0: dead-start 0/2 (rewards [0, 0]); Group 1: mixed 1/2 ([1, 0]); Group 2: all-pass 2/2 ([1, 1]).
    episodes = [
        _multi_turn_episode(reward=0.0, solved=False, info_feedback="FAIL 0a"),
        _multi_turn_episode(reward=0.0, solved=False, info_feedback="FAIL 0b"),
        _multi_turn_episode(reward=1.0, solved=True, info_feedback="PASS 1a"),
        _multi_turn_episode(reward=0.0, solved=False, info_feedback="FAIL 1b"),
        _multi_turn_episode(reward=1.0, solved=True, info_feedback="PASS 2a"),
        _multi_turn_episode(reward=1.0, solved=True, info_feedback="PASS 2b"),
    ]
    rows_per_ep = [
        [TurnRow(torch.tensor([65, 66]), torch.tensor([11, 12]), torch.tensor([1, 1]), None, None, turn_msg_idx=1)]
        for _ in episodes
    ]
    host = _sdpg_batch_host(
        rows_per_ep,
        num_generations=2,
        sdpg_feedback_source="env_feedback",
        sdpg_gate_mode="zero_only",
        sdpg_rescue_degenerate_groups=True,
    )
    batch = host._build_training_tensors(
        episodes,
        device=torch.device("cpu"),
        mode="train",
        num_padding=0,
        reasoning_tokens=[[] for _ in episodes],
        expanded_contexts=[None] * len(episodes),
    )
    opd_active = batch[OPD_LOSS_MASK_KEY].any(dim=1).tolist()
    # Only the 0/2 dead-start group (rows 0, 1) gets OPD; mixed (rows 2, 3) and all-pass (rows 4, 5) stay off.
    assert opd_active == [True, True, False, False, False, False]
    # Pure on-policy GRPO stays active on the mixed group (rows 2, 3) only.
    grpo_active = batch["tool_mask"].any(dim=1).tolist()
    assert grpo_active == [False, False, True, True, False, False]


def test_build_causal_teacher_prompts_turn_scoped_next_edit_and_final_edit_only():
    messages = [
        Message.user("Fix Verilog module"),
        Message.assistant(
            "",
            tool_calls=[{"id": "c1", "type": "function", "function": {"name": "write_rtl", "arguments": "{}"}}],
            token_ids=[11, 12],
            prompt_token_ids=[65, 66],
        ),
        Message.tool("Wrote v1", tool_call_id="c1", name="write_rtl"),
        Message.assistant(
            "",
            tool_calls=[{"id": "c2", "type": "function", "function": {"name": "run_lint", "arguments": "{}"}}],
            token_ids=[13, 14],
            prompt_token_ids=[65, 66, 67],
        ),
        Message.tool("LINT_ERR_V1", tool_call_id="c2", name="run_lint"),
        Message.assistant(
            "",
            tool_calls=[{"id": "c3", "type": "function", "function": {"name": "write_rtl", "arguments": "{}"}}],
            token_ids=[15, 16],
            prompt_token_ids=[65, 66, 67, 68],
        ),
        Message.tool("Wrote v2", tool_call_id="c3", name="write_rtl"),
        Message.assistant(
            "",
            tool_calls=[{"id": "c4", "type": "function", "function": {"name": "run_sim", "arguments": "{}"}}],
            token_ids=[17, 18],
            prompt_token_ids=[65, 66, 67, 68, 69],
        ),
        Message.tool("SIM_ERR_V2", tool_call_id="c4", name="run_sim"),
    ]
    res = RolloutResult(
        prompt="Fix Verilog module",
        trajectory=Trajectory(
            messages=messages,
            total_reward=0.0,
            done=True,
            info={SDPG_FEEDBACK_INFO_KEY: "TERMINAL_VERDICT_V2"},
        ),
        total_reward=0.0,
        metrics={SOLVE_RATE_KEY: 0.0},
    )
    rows = [
        TurnRow(torch.tensor([65, 66]), torch.tensor([11, 12]), torch.tensor([1, 1]), None, None, turn_msg_idx=1),
        TurnRow(torch.tensor([65, 66, 67]), torch.tensor([13, 14]), torch.tensor([1, 1]), None, None, turn_msg_idx=3),
        TurnRow(
            torch.tensor([65, 66, 67, 68]), torch.tensor([15, 16]), torch.tensor([1, 1]), None, None, turn_msg_idx=5
        ),
        TurnRow(
            torch.tensor([65, 66, 67, 68, 69]),
            torch.tensor([17, 18]),
            torch.tensor([1, 1]),
            None,
            None,
            turn_msg_idx=7,
        ),
    ]
    errors = BatchBuildFence()
    prompts_next, hint_next = build_causal_teacher_prompts(
        rows,
        [4],
        [res],
        [None],
        tokenizer=_CharTokenizer(),
        context_limit=4096,
        template=ENV_SDPG_HINT_TEMPLATE,
        feedback_source="env_feedback",
        max_feedback_chars=512,
        batch_errors=errors,
        exclude_tools=["run_lint", "run_sim"],
        feedback_scope="next_edit",
    )
    assert errors.reason is None
    assert hint_next == [True, False, True, False]
    dec0 = "".join(chr(i) for i in prompts_next[0].tolist())
    dec2 = "".join(chr(i) for i in prompts_next[2].tolist())
    # Edit 1 sees its own lint failure only, never Edit 2's sim failure or terminal verdict.
    assert "LINT_ERR_V1" in dec0
    assert "SIM_ERR_V2" not in dec0 and "TERMINAL_VERDICT_V2" not in dec0
    # Edit 2 (final edit) sees its own sim failure + terminal verdict, never Edit 1's lint failure.
    assert "SIM_ERR_V2" in dec2 and "TERMINAL_VERDICT_V2" in dec2
    assert "LINT_ERR_V1" not in dec2

    errors_final = BatchBuildFence()
    prompts_final, hint_final = build_causal_teacher_prompts(
        rows,
        [4],
        [res],
        [None],
        tokenizer=_CharTokenizer(),
        context_limit=4096,
        template=ENV_SDPG_HINT_TEMPLATE,
        feedback_source="env_feedback",
        max_feedback_chars=512,
        batch_errors=errors_final,
        exclude_tools=["run_lint", "run_sim"],
        feedback_scope="final_edit_only",
    )
    assert errors_final.reason is None
    assert hint_final == [False, False, True, False]
    assert torch.equal(prompts_final[0], rows[0].prompt_ids)
    assert "TERMINAL_VERDICT_V2" in "".join(chr(i) for i in prompts_final[2].tolist())


def test_env_sdpg_rejects_invalid_feedback_scope():
    with pytest.raises(ValueError, match="sdpg_feedback_scope"):
        AsyncRolloutConfig(use_env_sdpg=True, sdpg_beta_base=0.1, sdpg_feedback_scope="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="use_env_sdpg"):
        AsyncRolloutConfig(use_env_sdpg=False, sdpg_feedback_scope="next_edit")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
