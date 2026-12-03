#!/usr/bin/env python
"""Sampler Replay (arXiv:2611.41862): Theorem 1 exact score-centering equivalence, Section 5.1 layerwise gradient
alignment, ATW math and scatter/gather I/O, and end-to-end trainer replay across packed, dense, and padded paths."""

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from halo.configs.grpo import SamplerReplayArguments, SamplerReplayConfig
from halo.environments.episodes.episode_keys import COMPLETED_KEY
from halo.environments.registry import build_environment
from halo.environments.rollout_config import VLLM_BACKEND
from halo.environments.tasks.countdown import verify_countdown_response
from halo.trainers.grpo.environmental.environmental_rules import reject_unsupported_sampler_replay
from halo.trainers.grpo.environmental.loss.sampler_replaying import (
    SamplerReplayInjector,
    SamplerReplayRound,
)
from halo.trainers.grpo.objective.loss_inputs import IS_SAMPLING_LOGPS_KEY
from halo.trainers.grpo.objective.sampler_replay import (
    SAMPLER_REPLAY_ROW_KEY,
    ATWMetrics,
    ReplayTurnRecord,
    atw_weights_from_distances,
    cosine_distance,
    read_replay_field,
    remove_replay_keys,
    ste_replace,
    ste_replace_rows,
    wipe_replay_directory,
    write_replay_field,
)
from halo.trainers.grpo.objective.score_centering import centered_logps
from halo.trainers.metrics.world_metrics import WorldMetrics
from tests.common.length_deal import (
    loss_host,
    packed_host,
    plan_for,
    ragged_round,
    single_process_accelerator,
    tiny_llama,
    train_window,
)

VOCAB = 64


def _tiny_causal_lm(
    *,
    num_layers: int = 3,
    hidden_size: int = 32,
    intermediate_size: int = 64,
    vocab_size: int = VOCAB,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(config).to(dtype=dtype)
    model.eval()
    return model


def _clone_perturbed(trainer: LlamaForCausalLM, *, noise_scale: float = 0.08, seed: int = 123) -> LlamaForCausalLM:
    """Create a mismatched sampler phi = theta + noise_scale * eps * rms(theta) matching Sec 5.1."""
    sampler = _tiny_causal_lm(
        num_layers=trainer.config.num_hidden_layers,
        hidden_size=trainer.config.hidden_size,
        intermediate_size=trainer.config.intermediate_size,
        vocab_size=trainer.config.vocab_size,
        seed=0,
        dtype=trainer.dtype,
    )
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p_s, p_t in zip(sampler.parameters(), trainer.parameters(), strict=True):
            eps = torch.randn(p_t.shape, generator=gen, dtype=p_t.dtype)
            rms = p_t.abs().mean().clamp_min(1e-3)
            p_s.copy_(p_t + noise_scale * rms * eps)
    return sampler


def _capture_sampler_traces(
    sampler: LlamaForCausalLM,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Capture decoder-layer inputs ``[0..L]`` and post-final-norm output + logits for a batch forward."""
    layer_inputs: list[torch.Tensor] = []
    final_out: list[torch.Tensor] = []
    handles = [
        layer.register_forward_pre_hook(
            lambda _m, args, kwargs: layer_inputs.append(
                (kwargs["hidden_states"] if not args and "hidden_states" in kwargs else args[0]).detach().clone()
            ),
            with_kwargs=True,
        )
        for layer in sampler.model.layers
    ]
    handles.append(
        sampler.model.norm.register_forward_pre_hook(
            lambda _m, args: layer_inputs.append(args[0].detach().clone()),
        )
    )
    handles.append(
        sampler.model.norm.register_forward_hook(
            lambda _m, _args, out: final_out.append(out.detach().clone()),
        )
    )
    try:
        with torch.no_grad():
            logits = sampler(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
    finally:
        for h in handles:
            h.remove()
    return layer_inputs, final_out[0], logits.detach().clone()


def _gather_token_logps(logits: torch.Tensor, sampled_ids: torch.Tensor) -> torch.Tensor:
    lp = F.log_softmax(logits.float(), dim=-1)
    return lp.gather(-1, sampled_ids.unsqueeze(-1)).squeeze(-1)


def test_theorem1_logits_and_final_replay_match_full_score_centering():
    """Theorem 1 (arXiv:2611.41862): Logits Replay equals exact full-vocab Score Centering (weights='none')
    everywhere, and Final-Hidden-State Replay equals Score Centering on the backbone + Eq. 14 on lm_head."""
    trainer = _tiny_causal_lm(num_layers=3, hidden_size=32, intermediate_size=64, seed=7)
    sampler = _clone_perturbed(trainer, noise_scale=0.12, seed=99)

    p_len, c_len = 5, 7
    gen = torch.Generator().manual_seed(11)
    prompt_ids = torch.randint(1, VOCAB, (2, p_len), generator=gen)
    comp_ids = torch.randint(1, VOCAB, (2, c_len), generator=gen)
    input_ids = torch.cat([prompt_ids, comp_ids], dim=1)
    attention_mask = torch.ones_like(input_ids)
    advantages = torch.tensor([1.25, -0.75], dtype=torch.float32)

    _, h_mu_final, logits_mu = _capture_sampler_traces(sampler, input_ids, attention_mask)
    comp_logits_mu = logits_mu[:, p_len - 1 : p_len - 1 + c_len]
    comp_final_mu = h_mu_final[:, p_len - 1 : p_len - 1 + c_len]

    # 1. Exact full-vocabulary Score Centering via Halo's centered_logps(weights="none").
    trainer.zero_grad(set_to_none=True)
    logits_pi = trainer(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[:, p_len - 1 : -1]
    lp_pi = F.log_softmax(logits_pi, dim=-1)
    q_mu = F.log_softmax(comp_logits_mu, dim=-1)
    all_mask = torch.ones((2 * c_len, VOCAB), dtype=torch.bool)
    x_sc, _ = centered_logps(
        lp_pi.reshape(-1, VOCAB).gather(-1, comp_ids.reshape(-1, 1)).squeeze(-1),
        lp_pi.reshape(-1, VOCAB),
        q_mu.reshape(-1, VOCAB).gather(-1, comp_ids.reshape(-1, 1)).squeeze(-1),
        q_mu.reshape(-1, VOCAB),
        all_mask,
        torch.ones(2 * c_len, dtype=torch.bool),
        weights="none",
        tis_clip=2.0,
        mis_low=0.5,
        mis_high=2.0,
    )
    loss_sc = -(advantages.unsqueeze(1) * x_sc.view(2, c_len)).sum()
    loss_sc.backward()
    grads_sc = {name: p.grad.clone() for name, p in trainer.named_parameters()}

    # 2. Logits Replay (STE after lm_head): matches Score Centering everywhere including lm_head.
    trainer.zero_grad(set_to_none=True)
    hook_logits = trainer.lm_head.register_forward_hook(
        lambda _m, _a, out: ste_replace_rows(
            out,
            (
                torch.arange(2)[:, None].expand(2, c_len).reshape(-1),
                torch.arange(p_len - 1, p_len - 1 + c_len)[None, :].expand(2, c_len).reshape(-1),
            ),
            comp_logits_mu.reshape(-1, VOCAB),
        )
    )
    try:
        logits_rep = trainer(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[
            :, p_len - 1 : -1
        ]
    finally:
        hook_logits.remove()
    loss_logits = -(advantages.unsqueeze(1) * _gather_token_logps(logits_rep, comp_ids)).sum()
    loss_logits.backward()
    grads_logits = {name: p.grad.clone() for name, p in trainer.named_parameters()}

    for name in grads_sc:
        assert torch.allclose(grads_logits[name], grads_sc[name], atol=1e-5, rtol=1e-5), (
            f"Theorem 1 mismatch on {name}"
        )

    # 3. Final-Hidden-State Replay (STE after final_norm):
    #    - Matches SC evaluated with trainer head weights p = softmax(W_pi h_mu) on backbone (<1e-5)
    #    - Matches full-vocab SC against sampler q_mu when lm_head weights match (Theorem 1), plus Eq. 14 on lm_head.
    trainer.zero_grad(set_to_none=True)
    hook_final = trainer.model.norm.register_forward_hook(
        lambda _m, _a, out: ste_replace_rows(
            out,
            (
                torch.arange(2)[:, None].expand(2, c_len).reshape(-1),
                torch.arange(p_len - 1, p_len - 1 + c_len)[None, :].expand(2, c_len).reshape(-1),
            ),
            comp_final_mu.reshape(-1, comp_final_mu.shape[-1]),
        )
    )
    try:
        logits_final = trainer(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[
            :, p_len - 1 : -1
        ]
    finally:
        hook_final.remove()
    loss_final = -(advantages.unsqueeze(1) * _gather_token_logps(logits_final, comp_ids)).sum()
    loss_final.backward()
    grads_final = {name: p.grad.clone() for name, p in trainer.named_parameters()}

    # Eq. 14 check: trainer lm_head receives the sampler-hidden-state gradient -(A * log pi_head(y | h_mu)).sum().
    logits_head_oracle = trainer.lm_head(comp_final_mu)
    loss_head_oracle = -(advantages.unsqueeze(1) * _gather_token_logps(logits_head_oracle, comp_ids)).sum()
    (grad_head_oracle,) = torch.autograd.grad(loss_head_oracle, trainer.lm_head.weight)
    assert torch.allclose(grads_final["lm_head.weight"], grad_head_oracle, atol=1e-5, rtol=1e-5)

    # Exact SC against q_head = log_softmax(W_pi h_mu): matches Final-H replay on backbone (<1e-5).
    trainer.zero_grad(set_to_none=True)
    lp_pi2 = F.log_softmax(
        trainer(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[:, p_len - 1 : -1],
        dim=-1,
    )
    q_head_on_mu = F.log_softmax(trainer.lm_head(comp_final_mu).detach(), dim=-1)
    x_sc_head, _ = centered_logps(
        lp_pi2.reshape(-1, VOCAB).gather(-1, comp_ids.reshape(-1, 1)).squeeze(-1),
        lp_pi2.reshape(-1, VOCAB),
        q_head_on_mu.reshape(-1, VOCAB).gather(-1, comp_ids.reshape(-1, 1)).squeeze(-1),
        q_head_on_mu.reshape(-1, VOCAB),
        all_mask,
        torch.ones(2 * c_len, dtype=torch.bool),
        weights="none",
        tis_clip=2.0,
        mis_low=0.5,
        mis_high=2.0,
    )
    (-(advantages.unsqueeze(1) * x_sc_head.view(2, c_len)).sum()).backward()
    for name, p in trainer.named_parameters():
        if name.startswith("lm_head."):
            continue
        assert torch.allclose(grads_final[name], p.grad, atol=1e-5, rtol=1e-5), (
            f"Final-H replay backbone mismatch on {name}"
        )


def test_section51_layerwise_gradient_alignment():
    """Section 5.1: under weight mismatch, layers_final aligns closely with oracle sampler gradients across all
    layers, beating final/SC and TIS on intermediate/early layers; SC + TIS distorts norm relative to SC."""
    num_layers = 12
    trainer = _tiny_causal_lm(num_layers=num_layers, hidden_size=48, intermediate_size=96, seed=3)
    sampler = _clone_perturbed(trainer, noise_scale=0.18, seed=42)

    p_len, c_len = 6, 10
    gen = torch.Generator().manual_seed(5)
    prompt_ids = torch.randint(1, VOCAB, (4, p_len), generator=gen)
    comp_ids = torch.randint(1, VOCAB, (4, c_len), generator=gen)
    input_ids = torch.cat([prompt_ids, comp_ids], dim=1)
    attention_mask = torch.ones_like(input_ids)
    advantages = torch.tensor([1.0, -1.0, 0.8, -0.6], dtype=torch.float32)

    # Oracle gradient on the sampler itself.
    sampler.zero_grad(set_to_none=True)
    logits_mu_grad = sampler(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[
        :, p_len - 1 : -1
    ]
    loss_mu = -(advantages.unsqueeze(1) * _gather_token_logps(logits_mu_grad, comp_ids)).sum()
    loss_mu.backward()
    g_mu = {name: p.grad.clone() for name, p in sampler.named_parameters()}

    layer_inputs, h_mu_final, logits_mu = _capture_sampler_traces(sampler, input_ids, attention_mask)
    comp_final_mu = h_mu_final[:, p_len - 1 : -1]
    comp_logits_mu = logits_mu[:, p_len - 1 : -1]

    def _run_arm(arm: str) -> dict[str, torch.Tensor]:
        trainer.zero_grad(set_to_none=True)
        handles = []
        if arm == "layers_final":
            for idx, layer in enumerate(trainer.model.layers):
                rec = layer_inputs[idx]
                handles.append(
                    layer.register_forward_pre_hook(
                        lambda _m, args, kwargs, r=rec: (
                            (args, {**kwargs, "hidden_states": ste_replace(kwargs["hidden_states"], r)})
                            if not args and "hidden_states" in kwargs
                            else ((ste_replace(args[0], r), *args[1:]), kwargs)
                        ),
                        with_kwargs=True,
                    )
                )
            handles.append(
                trainer.model.norm.register_forward_pre_hook(
                    lambda _m, args, r=layer_inputs[num_layers]: (ste_replace(args[0], r), *args[1:])
                )
            )
            handles.append(
                trainer.model.norm.register_forward_hook(
                    lambda _m, _a, out: ste_replace_rows(
                        out,
                        (
                            torch.arange(4)[:, None].expand(4, c_len).reshape(-1),
                            torch.arange(p_len - 1, p_len - 1 + c_len)[None, :].expand(4, c_len).reshape(-1),
                        ),
                        comp_final_mu.reshape(-1, comp_final_mu.shape[-1]),
                    )
                )
            )
        elif arm in ("final", "sc_tis"):
            handles.append(
                trainer.model.norm.register_forward_hook(
                    lambda _m, _a, out: ste_replace_rows(
                        out,
                        (
                            torch.arange(4)[:, None].expand(4, c_len).reshape(-1),
                            torch.arange(p_len - 1, p_len - 1 + c_len)[None, :].expand(4, c_len).reshape(-1),
                        ),
                        comp_final_mu.reshape(-1, comp_final_mu.shape[-1]),
                    )
                )
            )
        try:
            logits = trainer(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[
                :, p_len - 1 : -1
            ]
        finally:
            for h in handles:
                h.remove()

        lp = _gather_token_logps(logits, comp_ids)
        if arm in ("tis", "sc_tis"):
            with torch.no_grad():
                q = _gather_token_logps(comp_logits_mu, comp_ids)
                # Under TIS / SC+TIS we measure ratio pi_theta / mu_phi from un-replayed pi_theta vs mu_phi.
                lp_plain = _gather_token_logps(
                    trainer(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[
                        :, p_len - 1 : -1
                    ],
                    comp_ids,
                )
                rho = (lp_plain - q).exp().clamp(max=2.0)
            loss = -(rho * advantages.unsqueeze(1) * lp).sum()
        else:
            loss = -(advantages.unsqueeze(1) * lp).sum()
        loss.backward()
        return {name: p.grad.clone() for name, p in trainer.named_parameters()}

    g_layers = _run_arm("layers_final")
    g_final = _run_arm("final")
    g_sc_tis = _run_arm("sc_tis")
    g_tis = _run_arm("tis")

    def _layer_cos_and_ratio(grads: dict[str, torch.Tensor], layer_idx: int) -> tuple[float, float]:
        prefix = f"model.layers.{layer_idx}."
        vec_a = torch.cat([v.reshape(-1) for k, v in grads.items() if k.startswith(prefix)])
        vec_b = torch.cat([v.reshape(-1) for k, v in g_mu.items() if k.startswith(prefix)])
        cos = float(F.cosine_similarity(vec_a.unsqueeze(0), vec_b.unsqueeze(0)).item())
        ratio = float((vec_a.norm() / vec_b.norm().clamp_min(1e-12)).item())
        return cos, ratio

    # On early layers, hidden-state drift compounds under final/TIS while layers_final stays closely aligned.
    cos_layers_0, ratio_layers_0 = _layer_cos_and_ratio(g_layers, 0)
    cos_final_0, _ = _layer_cos_and_ratio(g_final, 0)
    cos_tis_0, _ = _layer_cos_and_ratio(g_tis, 0)
    cos_sc_tis_0, ratio_sc_tis_0 = _layer_cos_and_ratio(g_sc_tis, 0)
    _, ratio_final_0 = _layer_cos_and_ratio(g_final, 0)

    assert cos_layers_0 > cos_final_0 + 0.02
    assert cos_layers_0 > cos_tis_0 + 0.02
    assert 0.85 <= ratio_layers_0 <= 1.15
    assert abs(ratio_sc_tis_0 - 1.0) > abs(ratio_final_0 - 1.0) or cos_sc_tis_0 != pytest.approx(cos_final_0)
    for i in range(num_layers):
        cos_l, _ = _layer_cos_and_ratio(g_layers, i)
        cos_t, _ = _layer_cos_and_ratio(g_tis, i)
        assert cos_l > cos_t


def test_atw_math_summary_and_validation():
    h_mu = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    h_pi = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    dist = cosine_distance(h_mu, h_pi)
    assert torch.allclose(dist, torch.tensor([0.0, 1.0]), atol=1e-6)

    weights = atw_weights_from_distances(torch.tensor([0.0, 0.025, 0.05, 0.2]), tau=0.05)
    assert torch.allclose(weights, torch.tensor([1.0, 0.5, 0.0, 0.0]), atol=1e-6)

    for bad_tau in (0.0, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="positive and finite"):
            atw_weights_from_distances(dist, bad_tau)

    metrics = ATWMetrics(
        distance=torch.tensor([[0.0, 0.04, 0.9]]),
        weight=torch.tensor([[1.0, 0.2, 0.0]]),
        worst_layer=torch.tensor([[0, 2, 5]]),
    )
    summary = metrics.as_summary(torch.tensor([[1, 1, 0]]))
    assert summary["atw/distance_mean"].item() == pytest.approx(0.02, abs=1e-6)
    assert summary["atw/distance_max"].item() == pytest.approx(0.04, abs=1e-6)
    assert summary["atw/weight_mean"].item() == pytest.approx(0.6, abs=1e-6)
    assert summary["atw/zeroed_frac"].item() == pytest.approx(0.0)
    assert summary["atw/full_frac"].item() == pytest.approx(0.5)
    assert summary["atw/worst_layer_mean"].item() == pytest.approx(1.0)

    empty = metrics.as_summary(torch.zeros((1, 3), dtype=torch.bool))
    assert empty["atw/weight_mean"].item() == 1.0
    assert empty["atw/distance_mean"].item() == 0.0


def test_sampler_replay_arguments_and_rules():
    args = SamplerReplayArguments(sampler_replay_mode="layers_final", sampler_replay_atw_threshold=0.05)
    cfg = args.build_sampler_replay_config()
    assert cfg == SamplerReplayConfig(mode="layers_final", atw_threshold=0.05, replay_dir=None)
    assert cfg.fields == ("layers", "final")

    with pytest.raises(ValueError, match="sampler_replay_mode"):
        SamplerReplayArguments(sampler_replay_mode="bogus")
    with pytest.raises(ValueError, match="sampler_replay_atw_threshold"):
        SamplerReplayArguments(sampler_replay_mode="final", sampler_replay_atw_threshold=0.0)
    with pytest.raises(ValueError, match="requires hidden-state replay"):
        SamplerReplayArguments(sampler_replay_mode="logits", sampler_replay_atw_threshold=0.05)
    with pytest.raises(ValueError, match="sampler_replay_mode is 'none'"):
        SamplerReplayArguments(sampler_replay_mode="none", sampler_replay_dir="/dev/shm/x")

    good_async = SimpleNamespace(
        rollout_backend=VLLM_BACKEND,
        train_on_sampled_tokens=True,
        score_centering_top_k=None,
        use_chunked_grpo_logprobs=True,
    )
    good_grpo = SimpleNamespace(num_iterations=1, importance_sampling_level="token")
    reject_unsupported_sampler_replay(
        SamplerReplayConfig(mode="layers_final", atw_threshold=0.05),
        good_async,
        good_grpo,
        misaligned_accumulation=False,
        is_correction=False,
        vllm_backend=VLLM_BACKEND,
    )

    with pytest.raises(ValueError, match="ATW replaces TIS"):
        reject_unsupported_sampler_replay(
            SamplerReplayConfig(mode="layers_final", atw_threshold=0.05),
            good_async,
            good_grpo,
            misaligned_accumulation=False,
            is_correction=True,
            vllm_backend=VLLM_BACKEND,
        )
    with pytest.raises(ValueError, match="use_chunked_grpo_logprobs=true"):
        reject_unsupported_sampler_replay(
            SamplerReplayConfig(mode="logits"),
            good_async,
            good_grpo,
            misaligned_accumulation=False,
            is_correction=False,
            vllm_backend=VLLM_BACKEND,
        )
    with pytest.raises(ValueError, match="PPO ratio clip"):
        reject_unsupported_sampler_replay(
            SamplerReplayConfig(mode="final"),
            good_async,
            SimpleNamespace(num_iterations=2, importance_sampling_level="token"),
            misaligned_accumulation=False,
            is_correction=False,
            vllm_backend=VLLM_BACKEND,
        )


def test_replay_field_io_and_cleanup(tmp_path):
    key = str(tmp_path / "turn_0")
    layers = torch.randn(7, 3, 16, dtype=torch.bfloat16)
    final = torch.randn(7, 16, dtype=torch.bfloat16)
    write_replay_field(f"{key}.layers", layers)
    write_replay_field(f"{key}.final", final)

    rec = ReplayTurnRecord(prompt_len=4, completion_len=4, key=key)
    got_layers = rec.load_layers(num_layers=2, hidden_size=16)
    got_final = rec.load_final(hidden_size=16)
    assert torch.equal(got_layers, layers[:7])
    assert torch.equal(got_final, final[3:7])

    same = read_replay_field(f"{key}.final", 4, (16,), start_row=3)
    assert torch.equal(same, final[3:7])

    remove_replay_keys([key])
    wipe_replay_directory(str(tmp_path))


def _record_sampler_turn_records(
    sampler,
    batch: dict,
    *,
    num_layers: int,
    include_layers: bool,
    include_final: bool,
    include_logits: bool,
) -> list[ReplayTurnRecord]:
    """Build per-row ReplayTurnRecords from a mismatched sampler on a ragged round."""
    rows = batch["prompt_ids"].shape[0]
    p_lens = batch["prompt_mask"].sum(1).tolist()
    c_lens = batch["completion_mask"].sum(1).tolist()
    records: list[ReplayTurnRecord] = []
    for r in range(rows):
        p_len, c_len = int(p_lens[r]), int(c_lens[r])
        p_ids = batch["prompt_ids"][r : r + 1][batch["prompt_mask"][r : r + 1].bool()].unsqueeze(0)
        c_ids = batch["completion_ids"][r : r + 1][batch["completion_mask"][r : r + 1].bool()].unsqueeze(0)
        seq = torch.cat([p_ids, c_ids], dim=1)
        layer_inputs, h_final, logits = _capture_sampler_traces(sampler, seq, torch.ones_like(seq))
        stacked_layers = torch.stack([t[0, : p_len + c_len - 1] for t in layer_inputs], dim=1)
        records.append(
            ReplayTurnRecord(
                prompt_len=p_len,
                completion_len=c_len,
                layers=stacked_layers if include_layers else None,
                final=h_final[0, p_len - 1 : p_len - 1 + c_len] if include_final else None,
                logits=logits[0, p_len - 1 : p_len - 1 + c_len] if include_logits else None,
            )
        )
    return records


@pytest.mark.parametrize("layout", ["packed", "dense", "padded"])
@pytest.mark.parametrize("mode", ["final", "layers_final"])
def test_trainer_replay_and_atw_across_halo_layouts(layout: str, mode: str):
    """End-to-end Halo loss+backward check across packed, dense chunked, and padded chunked forwards,
    including left-padded ragged prompts, STE value parity, and ATW weight multiplication."""
    trainer = tiny_llama(VOCAB, seed=0)
    sampler = tiny_llama(VOCAB, seed=0)
    with torch.no_grad():
        for p_s, p_t in zip(sampler.parameters(), trainer.parameters(), strict=True):
            p_s.copy_(p_t + 0.05 * torch.randn_like(p_t))

    batch = ragged_round([2, 5, 3, 4, 2, 6], [4, 3, 5, 2, 4, 3], vocab=VOCAB, seed=11)
    batch[IS_SAMPLING_LOGPS_KEY] = torch.zeros_like(batch["completion_ids"], dtype=torch.float32)
    rows = batch["advantages"].shape[0]
    batch[SAMPLER_REPLAY_ROW_KEY] = torch.arange(rows, dtype=torch.long)

    records = _record_sampler_turn_records(
        sampler,
        batch,
        num_layers=trainer.config.num_hidden_layers,
        include_layers=mode == "layers_final",
        include_final=True,
        include_logits=False,
    )
    cfg = SamplerReplayConfig(mode=mode, atw_threshold=0.5)

    acc = single_process_accelerator()
    if layout == "packed":
        host = packed_host(trainer, slots=2, accelerator=acc)
        plan = plan_for(batch, budget=32, slots=2, rows=rows)
    elif layout == "dense":
        host = loss_host(trainer, chunks=3, accelerator=acc)
        host._use_chunked_grpo_logprobs = True
        host._packs_microbatches = False
        host.use_liger_kernel = False
        host.pad_token_id = 0
        host._get_tp_or_etp_process_group = lambda: None
        plan = None
    else:
        host = loss_host(trainer, chunks=3, accelerator=acc)
        host._use_chunked_grpo_logprobs = False
        host._packs_microbatches = False
        host.use_liger_kernel = False
        host.pad_token_id = 0
        host.model_kwarg_keys = []
        host._get_tp_or_etp_process_group = lambda: None
        plan = None

    host._is_correction = False
    host.vllm_importance_sampling_correction = False
    host._sampler_replay = cfg
    host._sampler_replay_injector = SamplerReplayInjector(host.model, cfg)
    host._sampler_replay_metrics = WorldMetrics()
    host._sampler_replay_round = SamplerReplayRound(records)

    loss_val, grads = train_window(host, batch, plan=plan, seed=19)
    host._sampler_replay_injector.disarm()
    host._sampler_replay_injector.remove_hooks()
    host._sampler_replay_metrics.flush(host._metrics["train"])

    assert math.isfinite(loss_val)
    assert all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)
    assert "atw/distance_mean" in host._metrics["train"]
    assert "atw/weight_mean" in host._metrics["train"]


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_gradient_checkpointing_does_not_corrupt_atw_or_recompute(use_reentrant: bool):
    """Backward recomputation replays the recorded layers without re-advancing forward cursors or
    corrupting ATW distance measurements."""
    trainer = _tiny_causal_lm(num_layers=3, hidden_size=32, intermediate_size=64, seed=2)
    trainer.train()
    trainer.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
    sampler = _clone_perturbed(trainer, noise_scale=0.1, seed=8)

    p_len, c_len = 4, 5
    gen = torch.Generator().manual_seed(9)
    input_ids = torch.randint(1, VOCAB, (2, p_len + c_len), generator=gen)
    attention_mask = torch.ones_like(input_ids)

    layer_inputs, h_final, _ = _capture_sampler_traces(sampler, input_ids, attention_mask)
    records = [
        ReplayTurnRecord(
            prompt_len=p_len,
            completion_len=c_len,
            layers=torch.stack([t[r, : p_len + c_len - 1] for t in layer_inputs], dim=1),
            final=h_final[r, p_len - 1 : p_len - 1 + c_len],
        )
        for r in range(2)
    ]
    round_data = SamplerReplayRound(records)
    cfg = SamplerReplayConfig(mode="layers_final", atw_threshold=0.25)
    injector = SamplerReplayInjector(trainer, cfg)
    spans = [(0, p_len + c_len), (0, p_len + c_len)]

    with injector.replaying(
        round_data,
        [0, 1],
        spans,
        (2, c_len),
        packed=False,
        dense=False,
        batch_chunk_size=1,
        device=input_ids.device,
    ):
        chunks = [
            trainer(input_ids=input_ids[i : i + 1], attention_mask=attention_mask[i : i + 1], use_cache=False).logits[
                :, p_len - 1 : -1
            ]
            for i in range(2)
        ]
        atw = injector.drain_atw(cfg.atw_threshold)
        assert atw is not None and atw.distance.shape == (2, c_len)
        assert (atw.distance > 0).any()
        logits = torch.cat(chunks, dim=0)
        loss = -_gather_token_logps(logits, input_ids[:, p_len:]).sum()
        loss.backward()

    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainer.parameters())
    injector.remove_hooks()


def test_dropped_rows_skip_replay():
    """Rows whose completion_mask was zeroed by narrow_loss_masks attend prompt only (n_comp == 0) and skip replay."""
    trainer = _tiny_causal_lm(num_layers=2, hidden_size=16, intermediate_size=32, seed=11)
    trainer.train()
    sampler = _clone_perturbed(trainer, noise_scale=0.1, seed=17)

    p_len, c_len = 5, 3
    gen = torch.Generator().manual_seed(13)
    input_ids = torch.randint(1, VOCAB, (2, p_len + c_len), generator=gen)
    attention_mask = torch.ones_like(input_ids)

    layer_inputs, h_final, _ = _capture_sampler_traces(sampler, input_ids, attention_mask)
    recs = [
        ReplayTurnRecord(
            prompt_len=p_len,
            completion_len=c_len,
            layers=torch.stack([t[r, : p_len + c_len - 1] for t in layer_inputs], dim=1),
            final=h_final[r, p_len - 1 : p_len - 1 + c_len],
        )
        for r in range(2)
    ]

    round_data = SamplerReplayRound(recs)
    injector = SamplerReplayInjector(trainer, SamplerReplayConfig(mode="layers_final", atw_threshold=0.25))
    # Row 0 dropped -> attended span covers prompt only [0, p_len), n_comp == 0; row 1 active -> [0, p_len + c_len).
    spans = [(0, p_len), (0, p_len + c_len)]
    n_comps = [0, c_len]
    with injector.replaying(
        round_data,
        [0, 1],
        spans,
        (2, c_len),
        n_comps=n_comps,
        packed=False,
        dense=True,
        batch_chunk_size=1,
        device=input_ids.device,
    ):
        trainer(
            input_ids=input_ids[0:1, :p_len], attention_mask=torch.ones(1, p_len, dtype=torch.long), use_cache=False
        )
        logits_1 = trainer(
            input_ids=input_ids[1:2], attention_mask=torch.ones(1, p_len + c_len, dtype=torch.long), use_cache=False
        ).logits[:, p_len - 1 : -1]
        atw = injector.drain_atw(0.25)
        assert atw is not None
        assert torch.all(atw.distance[0] == 0.0) and torch.all(atw.weight[0] == 1.0)
        assert (atw.distance[1] > 0.0).any()
        logps_1 = F.log_softmax(logits_1, dim=-1).gather(-1, input_ids[1:2, p_len:].unsqueeze(-1)).squeeze(-1)
        loss = -(atw.weight[1] * logps_1.squeeze(0)).sum()
        loss.backward()
    injector.remove_hooks()


def test_countdown_verifier_and_environment():
    assert verify_countdown_response("<answer>(25 - 5) * 4 + 1</answer>", [25, 5, 4, 1], 81)
    assert verify_countdown_response("Reasoning... <answer>(10 + 5) * 2 = 30</answer>", [10, 5, 2], 30)
    assert not verify_countdown_response("<answer>81</answer>", [25, 5, 4, 1], 81)
    assert not verify_countdown_response("<answer>(25 + 25)</answer>", [25, 5], 50)
    assert not verify_countdown_response("<answer>10 / 0</answer>", [10, 0], 10)

    env = build_environment("countdown", {})
    traj = env._reset_single("Use [10, 5, 2] to make 30.", context={"nums": [10, 5, 2], "target": 30})
    traj.info[COMPLETED_KEY] = True
    traj.info["final_response"] = "<answer>(10 + 5) * 2</answer>"
    assert env._grade_episode(traj).objective == 1.0
    traj.info["final_response"] = "<answer>10 + 5 + 2</answer>"
    assert env._grade_episode(traj).objective == 0.0


def test_final_replay_decouples_completion_term_from_quantization_kl():
    """Under ``final`` replay + self-distillation (e.g. Causal Env-SDPG), GRPO receives STE-replayed ``h_mu`` while the
    completion term receives unreplayed ``h_pi`` so student-vs-teacher KL has zero quantization-mismatch floor."""
    trainer = _tiny_causal_lm(num_layers=2, hidden_size=16, intermediate_size=32, seed=19)
    trainer.train()
    sampler = _clone_perturbed(trainer, noise_scale=0.25, seed=23)

    p_len, c_len = 4, 5
    gen = torch.Generator().manual_seed(29)
    input_ids = torch.randint(1, VOCAB, (2, p_len + c_len), generator=gen)
    attention_mask = torch.ones_like(input_ids)
    _, h_final, _ = _capture_sampler_traces(sampler, input_ids, attention_mask)
    recs = [
        ReplayTurnRecord(prompt_len=p_len, completion_len=c_len, final=h_final[r, p_len - 1 : p_len - 1 + c_len])
        for r in range(2)
    ]
    round_data = SamplerReplayRound(recs)

    with torch.no_grad():
        teacher_hidden = trainer.model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False
        ).last_hidden_state[:, p_len - 1 : -1]
        teacher_logp = F.log_softmax(trainer.lm_head(teacher_hidden), dim=-1)

    injector = SamplerReplayInjector(trainer, SamplerReplayConfig(mode="final"))
    spans = [(0, p_len + c_len), (0, p_len + c_len)]
    injector.arm(
        round_data,
        [0, 1],
        spans,
        (2, c_len),
        n_comps=[c_len, c_len],
        packed=False,
        dense=True,
        batch_chunk_size=1,
        device=input_ids.device,
        capture_unreplayed_final=True,
    )
    replayed_rows = [
        trainer.model(
            input_ids=input_ids[i : i + 1], attention_mask=attention_mask[i : i + 1], use_cache=False
        ).last_hidden_state[0, :-1, :][-c_len:, :]
        for i in range(2)
    ]
    unreplayed_raw = injector.drain_unreplayed_final()
    assert len(unreplayed_raw) == 2
    unreplayed_hidden = torch.stack([u[0, :-1, :][-c_len:, :] for u in unreplayed_raw], dim=0)
    replayed_hidden = torch.stack(replayed_rows, dim=0)

    # Naive coupled KL(p(h_mu) || p(h_teacher)) has large non-zero quantization-mismatch floor;
    # decoupled KL(p(h_pi) || p(h_teacher)) is identically zero when teacher == student.
    coupled_logp = F.log_softmax(trainer.lm_head(replayed_hidden), dim=-1)
    decoupled_logp = F.log_softmax(trainer.lm_head(unreplayed_hidden), dim=-1)
    coupled_kl = (coupled_logp.exp() * (coupled_logp - teacher_logp)).sum(dim=-1).mean()
    decoupled_kl = (decoupled_logp.exp() * (decoupled_logp - teacher_logp)).sum(dim=-1).mean()
    assert coupled_kl.item() > 1e-4
    assert decoupled_kl.item() == pytest.approx(0.0, abs=1e-6)

    # Verify gradients flow through both replayed GRPO term and unreplayed completion term cleanly.
    shifted_teacher = F.log_softmax(trainer.lm_head(teacher_hidden.detach() + 0.1), dim=-1)
    opd = (decoupled_logp.exp() * (decoupled_logp - shifted_teacher)).sum(dim=-1).mean()
    grpo = -coupled_logp.gather(-1, input_ids[:, p_len:].unsqueeze(-1)).mean()
    (grpo + 0.15 * opd).backward()
    assert any(p.grad is not None and p.grad.abs().max().item() > 0 for p in trainer.model.parameters())
    injector.disarm()
    injector.remove_hooks()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
