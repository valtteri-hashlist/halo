#!/usr/bin/env python
"""Fused Triton kernels for Inkling 2's attention residuals and message gates: parity with upstream on outputs and
input/parameter gradients across block counts, query counts, and mixed bf16/fp32 inputs."""

import time
from types import SimpleNamespace

import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopForConditionalGeneration,
    Inkling2LoopMessageAttentionResidual,
    Inkling2LoopMessageGate,
)

from halo.kernels.inkling2_fused import (
    _eager_attn_residual,
    _norm_eps,
    fused_attn_residual,
    fused_dual_unweighted_rmsnorm_cat,
    fused_tanh_gate_blend,
)
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages, tiny_inkling2_loop_config
from tests.common.rank_log import log

DEV = "cuda"


def _eager_message_gate(module: Inkling2LoopMessageGate, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    hf, mf = h.float(), m.float()
    gh = torch.cat([module.norm(hf), module.norm(mf)], dim=-1)
    gh = module.down_proj(gh.to(module.down_proj.weight.dtype)).float()
    fg = torch.tanh(module.forget_gate_proj(gh.to(module.forget_gate_proj.weight.dtype)).float())
    mg = torch.tanh(module.message_gate_proj(gh.to(module.message_gate_proj.weight.dtype)).float())
    return (1 - fg) * hf + mg * mf


def _fused_message_gate(module: Inkling2LoopMessageGate, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    gh = fused_dual_unweighted_rmsnorm_cat(h, m, _norm_eps(module.norm), module.down_proj.weight.dtype)
    gh = module.down_proj(gh)
    fg = module.forget_gate_proj(gh.to(module.forget_gate_proj.weight.dtype))
    mg = module.message_gate_proj(gh.to(module.message_gate_proj.weight.dtype))
    return fused_tanh_gate_blend(h, m, fg, mg)


def check_message_attention_residual_parity() -> None:
    cfg = SimpleNamespace(**TINY_INKLING2_LOOP_TEXT, _attn_implementation="eager")
    cfg.hidden_size = 2304
    hidden = cfg.hidden_size
    module = Inkling2LoopMessageAttentionResidual(cfg).to(DEV)
    gen = torch.Generator(device=DEV).manual_seed(7)
    with torch.no_grad():
        module.query.normal_(generator=gen)

    for blocks in (0, 1, 4):
        module.query.grad = None
        b = torch.randn(1, 512, blocks, hidden, device=DEV, dtype=torch.bfloat16, generator=gen).requires_grad_()
        p = torch.randn(1, 512, hidden, device=DEV, dtype=torch.float32, generator=gen).requires_grad_()
        probe = torch.randn(1, 512, 4, hidden, device=DEV, dtype=torch.float32, generator=gen)
        queries = module.query[0]
        eps = _norm_eps(module.norm)

        ref_out = _eager_attn_residual(b, p, queries, eps)
        (ref_out * probe).sum().backward()
        ref_db = b.grad.float().clone() if blocks > 0 else b.grad.clone()
        ref_dp = p.grad.clone()
        ref_dq = module.query.grad.clone()

        b.grad = p.grad = module.query.grad = None
        got_out = fused_attn_residual(b, p, queries, eps)
        (got_out * probe).sum().backward()
        got_db = b.grad.float().clone() if blocks > 0 else b.grad.clone()
        got_dp = p.grad.clone()
        got_dq = module.query.grad.clone()

        torch.testing.assert_close(got_out, ref_out, rtol=1e-4, atol=1e-4)
        if blocks > 0:
            torch.testing.assert_close(got_db, ref_db, rtol=1e-2, atol=2e-2)
        torch.testing.assert_close(got_dp, ref_dp, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(got_dq, ref_dq, rtol=1e-4, atol=2e-4)


def check_message_gate_parity() -> None:
    cfg = SimpleNamespace(**TINY_INKLING2_LOOP_TEXT, rms_norm_eps=1e-6, _attn_implementation="eager")
    cfg.hidden_size = 2304
    hidden = cfg.hidden_size
    module = Inkling2LoopMessageGate(cfg).to(device=DEV, dtype=torch.float32)
    gen = torch.Generator(device=DEV).manual_seed(11)
    with torch.no_grad():
        for p in module.parameters():
            p.normal_(std=0.1, generator=gen)

    h = torch.randn(1, 512, hidden, device=DEV, dtype=torch.bfloat16, generator=gen).requires_grad_()
    m = torch.randn(1, 512, hidden, device=DEV, dtype=torch.float32, generator=gen).requires_grad_()
    probe = torch.randn(1, 512, hidden, device=DEV, dtype=torch.float32, generator=gen)

    ref_out = _eager_message_gate(module, h, m)
    (ref_out * probe).sum().backward()
    ref_grads = (
        h.grad.float().clone(),
        m.grad.clone(),
        *(p.grad.float().clone() for p in module.parameters()),
    )

    h.grad = m.grad = None
    for p in module.parameters():
        p.grad = None
    got_gh = fused_dual_unweighted_rmsnorm_cat(h, m, _norm_eps(module.norm), torch.bfloat16)
    ref_gh = torch.cat([module.norm(h.float()), module.norm(m.float())], dim=-1).to(torch.bfloat16)
    torch.testing.assert_close(got_gh, ref_gh, rtol=1e-2, atol=1e-2)

    fg_test = torch.randn_like(h).requires_grad_()
    mg_test = torch.randn_like(h).requires_grad_()
    h_blend = h.detach().clone().requires_grad_()
    m_blend = m.detach().clone().requires_grad_()
    got_blend = fused_tanh_gate_blend(h_blend, m_blend, fg_test, mg_test)
    (got_blend * probe).sum().backward()
    got_bg = (
        h_blend.grad.float().clone(),
        m_blend.grad.clone(),
        fg_test.grad.float().clone(),
        mg_test.grad.float().clone(),
    )

    h_blend.grad = m_blend.grad = fg_test.grad = mg_test.grad = None
    ref_blend = (1 - torch.tanh(fg_test.float())) * h_blend.float() + torch.tanh(mg_test.float()) * m_blend.float()
    (ref_blend * probe).sum().backward()
    ref_bg = (
        h_blend.grad.float().clone(),
        m_blend.grad.clone(),
        fg_test.grad.float().clone(),
        mg_test.grad.float().clone(),
    )
    torch.testing.assert_close(got_blend, ref_blend, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(got_bg[1], ref_bg[1], rtol=1e-4, atol=1e-4)
    for g_b, r_b in zip((got_bg[0], got_bg[2], got_bg[3]), (ref_bg[0], ref_bg[2], ref_bg[3]), strict=True):
        torch.testing.assert_close(g_b, r_b, rtol=1e-2, atol=1e-2)

    got_out = _fused_message_gate(module, h, m)
    (got_out * probe).sum().backward()
    got_grads = (
        h.grad.float().clone(),
        m.grad.clone(),
        *(p.grad.float().clone() for p in module.parameters()),
    )

    torch.testing.assert_close(got_out, ref_out, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(got_grads[1], ref_grads[1], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(got_grads[0], ref_grads[0], rtol=2e-2, atol=3e-2)
    for got, ref in zip(got_grads[2:], ref_grads[2:], strict=True):
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=2e-4)


def check_skip_logits_softcap_ce_parity() -> None:
    apply_inkling2_patches()
    cfg = tiny_inkling2_loop_config()
    cfg.text_config.final_logit_softcapping = 30.0
    model = Inkling2LoopForConditionalGeneration(cfg).to(device=DEV, dtype=torch.bfloat16).train()
    excite_messages(model)
    for p in model.parameters():
        p.requires_grad_(False)
    for name, p in model.named_parameters():
        if "q_proj" in name or "o_proj" in name:
            p.requires_grad_(True)

    gen = torch.Generator(device=DEV).manual_seed(17)
    input_ids = torch.randint(0, cfg.text_config.unpadded_vocab_size, (2, 64), device=DEV, generator=gen)
    labels = input_ids.clone()
    labels[:, :12] = -100

    out_ref = model(input_ids=input_ids, labels=labels, skip_logits=False, use_cache=False)
    out_ref.loss.backward()
    ref_grads = [p.grad.float().clone() for p in model.parameters() if p.grad is not None]
    model.zero_grad(set_to_none=True)

    out_fused = model(
        input_ids=input_ids,
        labels=labels,
        skip_logits=True,
        return_token_accuracy=True,
        use_cache=False,
    )
    assert out_fused.logits is None
    assert out_fused.token_accuracy is not None
    out_fused.loss.backward()
    fused_grads = [p.grad.float().clone() for p in model.parameters() if p.grad is not None]

    shift_logits = out_ref.logits[:, :-1]
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    ref_acc = ((shift_logits.argmax(dim=-1) == shift_labels) & mask).float().sum() / mask.sum()
    log(
        f"  skip_logits softcap CE: loss_diff={(out_fused.loss - out_ref.loss).abs().item():.3e} "
        f"acc_diff={(out_fused.token_accuracy - ref_acc).abs().item():.3e}"
    )
    torch.testing.assert_close(out_fused.loss, out_ref.loss, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(out_fused.token_accuracy.float(), ref_acc, rtol=1e-3, atol=1e-3)
    for got_g, ref_g in zip(fused_grads, ref_grads, strict=True):
        torch.testing.assert_close(got_g, ref_g, rtol=2e-2, atol=2e-2)


def bench_speedup_4k() -> None:
    hidden, tokens, blocks = 2304, 4096, 3
    q = torch.randn(4, hidden, device=DEV, dtype=torch.float32, requires_grad=True)
    b = torch.randn(1, tokens, blocks, hidden, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    p = torch.randn(1, tokens, hidden, device=DEV, dtype=torch.float32, requires_grad=True)
    probe = torch.randn(1, tokens, 4, hidden, device=DEV, dtype=torch.float32)

    def run_once(fn):
        q.grad = b.grad = p.grad = None
        out = fn(b, p, q, 1e-6)
        (out * probe).sum().backward()

    for _ in range(3):
        run_once(_eager_attn_residual)
        run_once(fused_attn_residual)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(10):
        run_once(_eager_attn_residual)
    torch.cuda.synchronize()
    eager_ms = (time.perf_counter() - t0) * 100

    t1 = time.perf_counter()
    for _ in range(10):
        run_once(fused_attn_residual)
    torch.cuda.synchronize()
    fused_ms = (time.perf_counter() - t1) * 100
    log(
        f"  msg_attn_res 4k x (3+1) x 2304 fwd+bwd: eager {eager_ms:.3f} ms vs fused {fused_ms:.3f} ms "
        f"({eager_ms / fused_ms:.2f}x)"
    )
    assert fused_ms < eager_ms


@gpu_test_main(exact_world_size=1, prefix="inkling2_fused_kernels", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "message_attn_res_parity", check_message_attention_residual_parity)
    record_check(checks, "message_gate_parity", check_message_gate_parity)
    record_check(checks, "skip_logits_softcap_ce_parity", check_skip_logits_softcap_ce_parity)
    record_check(checks, "attn_res_speedup_4k", bench_speedup_4k)
    return {"checks": checks}


if __name__ == "__main__":
    run()
