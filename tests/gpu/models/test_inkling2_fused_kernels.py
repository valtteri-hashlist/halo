#!/usr/bin/env python
"""Fused Triton kernels for Inkling 2's attention residuals and message gates: parity with upstream on outputs and
input/parameter gradients across block counts, query counts, and mixed bf16/fp32 inputs."""

import time
from types import SimpleNamespace

import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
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
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT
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
    module = Inkling2LoopMessageGate(cfg).to(device=DEV, dtype=torch.bfloat16)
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
    got_out = _fused_message_gate(module, h, m)
    (got_out * probe).sum().backward()
    got_grads = (
        h.grad.float().clone(),
        m.grad.clone(),
        *(p.grad.float().clone() for p in module.parameters()),
    )

    torch.testing.assert_close(got_out, ref_out, rtol=1e-3, atol=1e-3)
    for got, ref in zip(got_grads, ref_grads, strict=True):
        torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)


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
    record_check(checks, "attn_res_speedup_4k", bench_speedup_4k)
    return {"checks": checks}


if __name__ == "__main__":
    run()
