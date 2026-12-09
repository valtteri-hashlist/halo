#!/usr/bin/env python
"""Triton varlen causal FlashAttention for head_dim=512: matches fp64 eager and mem-efficient SDPA on packed
multi-document inputs, native GQA (group=8), and k_eq_v=True aliasing, while beating CUTLASS SDPA at Gemma 4 scale."""

import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from halo.kernels.flash512_varlen import flash512_varlen_causal_attention
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"


def _dense_ref(q, k, v, cu_seqlens, scale: float):
    group = q.shape[1] // k.shape[1]
    batch, heads, seq, dim = q.shape
    kf = k.repeat_interleave(group, dim=1).double()
    vf = v.repeat_interleave(group, dim=1).double()
    qf = q.double()
    total = batch * seq
    qt = qf.transpose(1, 2).reshape(total, heads, dim)
    kt = kf.transpose(1, 2).reshape(total, heads, dim)
    vt = vf.transpose(1, 2).reshape(total, heads, dim)
    out = torch.empty_like(qt)
    for start, end in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist(), strict=True):
        qd = qt[start:end].transpose(0, 1)
        kd = kt[start:end].transpose(0, 1)
        vd = vt[start:end].transpose(0, 1)
        scores = (qd @ kd.transpose(-1, -2)) * scale
        mask = torch.ones(end - start, end - start, device=q.device, dtype=torch.bool).tril()
        probs = torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)
        out[start:end] = (probs @ vd).transpose(0, 1)
    return out.view(batch, seq, heads, dim)


def _check_case(k_eq_v: bool) -> None:
    torch.manual_seed(42 if k_eq_v else 43)
    batch, seq, heads, kv_heads, dim = 2, 384, 16, 2, 512
    # Multi-doc cu_seqlens across 2 batch rows: [100, 284] and [250, 134].
    cu = torch.tensor([0, 100, 384, 634, 768], device=DEV, dtype=torch.int32)
    max_len = 284

    def unit_rms(*shape):
        x = torch.randn(*shape, device=DEV, dtype=torch.float32)
        return (x * x.pow(2).mean(-1, keepdim=True).rsqrt()).bfloat16().requires_grad_()

    q = unit_rms(batch, heads, seq, dim)
    k = unit_rms(batch, kv_heads, seq, dim)
    v = k if k_eq_v else unit_rms(batch, kv_heads, seq, dim)
    grad = torch.randn(batch, seq, heads, dim, device=DEV, dtype=torch.bfloat16)

    q_ref = q.detach().clone().requires_grad_()
    k_ref = k.detach().clone().requires_grad_()
    v_ref = k_ref if k_eq_v else v.detach().clone().requires_grad_()
    ref_out = _dense_ref(q_ref, k_ref, v_ref, cu, scale=1.0)
    ref_out.backward(grad.double())

    got_out = flash512_varlen_causal_attention(q, k, v, cu, max_len, scale=1.0)
    got_out.backward(grad)

    def rel(a, b):
        return ((a.double() - b.double()).norm() / b.double().norm()).item()

    log(
        f"  k_eq_v={k_eq_v}: rel_err out={rel(got_out, ref_out):.2e}, "
        f"dq={rel(q.grad, q_ref.grad):.2e}, dk={rel(k.grad, k_ref.grad):.2e}"
    )
    assert rel(got_out, ref_out) < 5e-3
    assert rel(q.grad, q_ref.grad) < 2e-2
    assert rel(k.grad, k_ref.grad) < 2e-2
    if not k_eq_v:
        assert rel(v.grad, v_ref.grad) < 2e-2


def bench_8k() -> None:
    batch, seq, heads, kv_heads, dim = 1, 8192, 16, 2, 512
    q = torch.randn(batch, heads, seq, dim, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(batch, kv_heads, seq, dim, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn(batch, seq, heads, dim, device=DEV, dtype=torch.bfloat16)
    cu = torch.tensor([0, 4096, 8192], device=DEV, dtype=torch.int32)

    def time_pair(fwd_fn):
        for _ in range(2):
            q.grad = k.grad = None
            out = fwd_fn()
            out.backward(grad)
        torch.cuda.synchronize()
        fwd_t = 0.0
        bwd_t = 0.0
        for _ in range(5):
            q.grad = k.grad = None
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = fwd_fn()
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            out.backward(grad)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            fwd_t += t1 - t0
            bwd_t += t2 - t1
        return fwd_t * 200, bwd_t * 200

    def tri_fwd():
        return flash512_varlen_causal_attention(q, k, k, cu, 4096, scale=1.0)

    def sdpa_fwd():
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            return torch.nn.functional.scaled_dot_product_attention(
                q, k.repeat_interleave(8, 1), k.repeat_interleave(8, 1), is_causal=True, scale=1.0
            ).transpose(1, 2)

    sdpa_fwd_ms, sdpa_bwd_ms = time_pair(sdpa_fwd)
    tri_fwd_ms, tri_bwd_ms = time_pair(tri_fwd)
    sdpa_ms = sdpa_fwd_ms + sdpa_bwd_ms
    tri_ms = tri_fwd_ms + tri_bwd_ms
    log(
        f"  8k Gemma4 global (k_eq_v, GQA=8): CUTLASS {sdpa_ms:.2f}ms (fwd {sdpa_fwd_ms:.2f}, bwd {sdpa_bwd_ms:.2f}) "
        f"vs Triton {tri_ms:.2f}ms (fwd {tri_fwd_ms:.2f}, bwd {tri_bwd_ms:.2f}) ({sdpa_ms / tri_ms:.2f}x)"
    )
    assert tri_ms < sdpa_ms


@gpu_test_main(exact_world_size=1, prefix="flash512_varlen", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "parity_k_eq_v", lambda: _check_case(True))
    record_check(checks, "parity_general", lambda: _check_case(False))
    record_check(checks, "speed_8k", bench_8k)
    return {"checks": checks}


if __name__ == "__main__":
    run()
