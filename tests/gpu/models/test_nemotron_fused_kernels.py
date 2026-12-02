#!/usr/bin/env python
"""GPU parity and speedup tests for Nemotron-H fused Triton kernels (group RMSNormGated and relu2)."""

from __future__ import annotations

import copy
import time

import torch
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling

from halo.kernels.nemotron_fused import fused_group_rmsnorm_gated, fused_relu2
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import cos_sim, fro_rel_err, max_abs_rel_err


def _eager_group_rmsnorm_gated(
    x: torch.Tensor, weight: torch.Tensor, gate: torch.Tensor | None, group_size: int, eps: float
):
    input_dtype = x.dtype
    hidden_states = x.to(torch.float32)
    if gate is not None:
        hidden_states = hidden_states * torch.nn.functional.silu(gate.to(torch.float32))
    *prefix_dims, last_dim = hidden_states.shape
    group_count = last_dim // group_size
    hidden_states_group = hidden_states.view(*prefix_dims, group_count, group_size)
    variance = hidden_states_group.pow(2).mean(-1, keepdim=True)
    hidden_states_group = hidden_states_group * torch.rsqrt(variance + eps)
    hidden_states = hidden_states_group.view(*prefix_dims, group_count * group_size)
    return weight * hidden_states.to(input_dtype)


def check_norm_gated_parity(
    device: torch.device,
    *,
    batch: int,
    seq_len: int,
    hidden_size: int = 4096,
    group_size: int = 512,
    use_gate: bool = True,
    split_gate: bool = False,
    weight_grad: bool = True,
) -> None:
    torch.manual_seed(42)
    eps = 1e-5
    x_ref = torch.randn(batch, seq_len, hidden_size, device=device, dtype=torch.bfloat16, requires_grad=True)
    x_fused = x_ref.detach().clone().requires_grad_(True)

    w_ref = torch.randn(hidden_size, device=device, dtype=torch.bfloat16, requires_grad=weight_grad)
    w_fused = w_ref.detach().clone().requires_grad_(weight_grad)

    if use_gate and split_gate:
        proj_ref = torch.randn(
            batch, seq_len, hidden_size + 2112, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        proj_fused = proj_ref.detach().clone().requires_grad_(True)
        g_ref, _ = proj_ref.split([hidden_size, 2112], dim=-1)
        g_fused, _ = proj_fused.split([hidden_size, 2112], dim=-1)
    elif use_gate:
        g_ref = torch.randn(batch, seq_len, hidden_size, device=device, dtype=torch.bfloat16, requires_grad=True)
        g_fused = g_ref.detach().clone().requires_grad_(True)
        proj_ref = g_ref
        proj_fused = g_fused
    else:
        g_ref = g_fused = proj_ref = proj_fused = None

    y_ref = _eager_group_rmsnorm_gated(x_ref, w_ref, g_ref, group_size, eps)
    y_fused = fused_group_rmsnorm_gated(x_fused, w_fused, g_fused, group_size, eps)

    dy = torch.randn_like(y_ref)
    y_ref.backward(dy)
    y_fused.backward(dy)

    if seq_len == 0:
        assert y_fused.shape == y_ref.shape and y_fused.numel() == 0
        assert x_fused.grad.shape == x_ref.grad.shape and x_fused.grad.numel() == 0
        if use_gate:
            assert proj_fused.grad.shape == proj_ref.grad.shape and proj_fused.grad.numel() == 0
        if weight_grad:
            assert torch.equal(w_ref.grad, w_fused.grad)
        return

    assert fro_rel_err(y_fused, y_ref) <= 3e-3, f"y fro={fro_rel_err(y_fused, y_ref)}"
    assert max_abs_rel_err(y_fused, y_ref) <= 1e-2, f"y rel={max_abs_rel_err(y_fused, y_ref)}"
    assert cos_sim(y_fused, y_ref, label="y") >= 0.99999
    assert fro_rel_err(x_fused.grad, x_ref.grad) <= 4e-3, f"dx fro={fro_rel_err(x_fused.grad, x_ref.grad)}"
    assert cos_sim(x_fused.grad, x_ref.grad, label="dx") >= 0.99999
    if use_gate:
        assert fro_rel_err(proj_fused.grad, proj_ref.grad) <= 4e-3, (
            f"dg fro={fro_rel_err(proj_fused.grad, proj_ref.grad)}"
        )
        assert cos_sim(proj_fused.grad, proj_ref.grad, label="dg") >= 0.99999
    if weight_grad:
        assert fro_rel_err(w_fused.grad, w_ref.grad) <= 5e-3, f"dw fro={fro_rel_err(w_fused.grad, w_ref.grad)}"


def check_norm_gated_fp32_exact(device: torch.device) -> None:
    torch.manual_seed(11)
    x_ref = torch.randn(2, 129, 1024, device=device, dtype=torch.float32, requires_grad=True)
    x_fused = x_ref.detach().clone().requires_grad_(True)
    w_ref = torch.randn(1024, device=device, dtype=torch.float32, requires_grad=True)
    w_fused = w_ref.detach().clone().requires_grad_(True)
    g_ref = torch.randn(2, 129, 1024, device=device, dtype=torch.float32, requires_grad=True)
    g_fused = g_ref.detach().clone().requires_grad_(True)
    y_ref = _eager_group_rmsnorm_gated(x_ref, w_ref, g_ref, 512, 1e-5)
    y_fused = fused_group_rmsnorm_gated(x_fused, w_fused, g_fused, 512, 1e-5)
    dy = torch.randn_like(y_ref)
    y_ref.backward(dy)
    y_fused.backward(dy)
    assert (y_ref - y_fused).abs().max().item() <= 1e-5
    assert (x_ref.grad - x_fused.grad).abs().max().item() <= 2e-5
    assert (g_ref.grad - g_fused.grad).abs().max().item() <= 2e-5
    assert (w_ref.grad - w_fused.grad).abs().max().item() <= 5e-4


def check_norm_gated_module_and_relu2_parity(device: torch.device) -> None:
    apply_nemotron_h_patches()
    torch.manual_seed(7)
    cfg = nemotron_modeling.NemotronHConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        layers_block_type=["mamba", "mlp"],
        mamba_num_heads=8,
        mamba_head_dim=32,
        n_groups=4,
        mlp_hidden_act="relu2",
        mlp_bias=False,
    )
    mlp_fused = nemotron_modeling.NemotronHMLP(cfg).to(device=device, dtype=torch.bfloat16)
    mlp_ref = copy.deepcopy(mlp_fused)

    x_ref = torch.randn(2, 129, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    x_fused = x_ref.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_ref = mlp_ref.down_proj(torch.nn.functional.relu(mlp_ref.up_proj(x_ref)).square().to(torch.bfloat16))
        y_fused = mlp_fused(x_fused)
    dy = torch.randn_like(y_ref)
    y_ref.backward(dy)
    y_fused.backward(dy)
    assert (y_ref - y_fused).abs().max().item() <= 2e-2
    assert (x_ref.grad - x_fused.grad).abs().max().item() <= 3e-2
    assert (mlp_ref.up_proj.weight.grad - mlp_fused.up_proj.weight.grad).abs().max().item() <= 5e-2

    empty = torch.empty((0, 1856), device=device, dtype=torch.bfloat16, requires_grad=True)
    out_empty = fused_relu2(empty)
    assert out_empty.shape == (0, 1856)
    out_empty.sum().backward()
    assert empty.grad.shape == (0, 1856)


def check_speedups(device: torch.device) -> float:
    norm = nemotron_modeling.NemotronHRMSNormGated(4096, 512, eps=1e-5).to(device=device, dtype=torch.bfloat16)
    x = torch.randn(1, 8192, 4096, device=device, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(1, 8192, 4096, device=device, dtype=torch.bfloat16, requires_grad=True)

    for _ in range(3):
        y = _eager_group_rmsnorm_gated(x, norm.weight, g, 512, 1e-5)
        y.sum().backward()
        x.grad = g.grad = norm.weight.grad = None
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(40):
        y = _eager_group_rmsnorm_gated(x, norm.weight, g, 512, 1e-5)
        y.sum().backward()
        x.grad = g.grad = norm.weight.grad = None
    torch.cuda.synchronize()
    eager_ms = (time.perf_counter() - t0) / 40 * 1e3

    for _ in range(3):
        y = fused_group_rmsnorm_gated(x, norm.weight, g, 512, 1e-5)
        y.sum().backward()
        x.grad = g.grad = norm.weight.grad = None
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(40):
        y = fused_group_rmsnorm_gated(x, norm.weight, g, 512, 1e-5)
        y.sum().backward()
        x.grad = g.grad = norm.weight.grad = None
    torch.cuda.synchronize()
    fused_ms = (time.perf_counter() - t0) / 40 * 1e3
    speedup = eager_ms / fused_ms
    print(f"NemotronHRMSNormGated 8k fwd+bwd: eager={eager_ms:.3f} ms, fused={fused_ms:.3f} ms ({speedup:.2f}x)")
    assert speedup >= 3.0, f"expected >=3.0x speedup, got {speedup:.2f}x"
    return speedup


@gpu_test_main(exact_world_size=1, prefix="nemotron_fused_kernels")
def run(ctx):
    device = ctx.device
    checks: dict[str, bool] = {}
    record_check(
        checks,
        "norm_gated_split_gate_grad",
        lambda: check_norm_gated_parity(device, batch=2, seq_len=1025, split_gate=True, weight_grad=True),
    )
    record_check(
        checks,
        "norm_gated_lora_no_weight_grad",
        lambda: check_norm_gated_parity(device, batch=2, seq_len=513, split_gate=True, weight_grad=False),
    )
    record_check(
        checks,
        "norm_gated_no_gate",
        lambda: check_norm_gated_parity(device, batch=1, seq_len=257, use_gate=False, weight_grad=True),
    )
    record_check(
        checks,
        "norm_gated_empty",
        lambda: check_norm_gated_parity(device, batch=1, seq_len=0, use_gate=True, weight_grad=True),
    )
    record_check(checks, "norm_gated_fp32_exact", lambda: check_norm_gated_fp32_exact(device))
    record_check(checks, "mlp_and_relu2_parity", lambda: check_norm_gated_module_and_relu2_parity(device))
    speedup_holder: dict[str, float] = {}

    def _run_speedup():
        speedup_holder["norm_gated_speedup_8k"] = check_speedups(device)

    record_check(checks, "norm_gated_speedup_8k", _run_speedup)
    return {"checks": checks, "metrics": speedup_holder}


if __name__ == "__main__":
    run()
