#!/usr/bin/env python
"""Parity and performance checks for the fused Triton Mamba-2 SSD chunk scan against ``nemotron_h._grouped_chunk_scan``."""

from __future__ import annotations

import torch

from halo.kernels.mamba_ssd import ssd_chunk_scan
from halo.models.families import nemotron_h
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err


def _inputs(batch: int, seq_len: int, n_heads: int, head_dim: int, n_groups: int, state_size: int, dtype: torch.dtype):
    gen = torch.Generator(device="cuda").manual_seed(1234 + seq_len)
    hidden = torch.randn(
        batch, seq_len, n_heads, head_dim, device="cuda", dtype=dtype, generator=gen, requires_grad=True
    )
    dt = (torch.randn(batch, seq_len, n_heads, device="cuda", dtype=dtype, generator=gen) - 2.5).requires_grad_(True)
    A = (-0.1 * torch.arange(1, n_heads + 1, device="cuda", dtype=torch.float32)).requires_grad_(True)
    B = torch.randn(
        batch, seq_len, n_groups, state_size, device="cuda", dtype=dtype, generator=gen, requires_grad=True
    )
    C = torch.randn(
        batch, seq_len, n_groups, state_size, device="cuda", dtype=dtype, generator=gen, requires_grad=True
    )
    D = torch.linspace(0.5, 1.5, n_heads, device="cuda", dtype=dtype).requires_grad_(True)
    dt_bias = torch.linspace(-1.0, 1.0, n_heads, device="cuda", dtype=dtype).requires_grad_(True)
    return hidden, dt, A, B, C, D, dt_bias


def _clone_leaf(tensors):
    return tuple(t.detach().clone().requires_grad_(True) for t in tensors)


def test_ssd_matches_grouped_scan_fp32_unaligned():
    tensors = _inputs(2, 200, 8, 32, 2, 32, torch.float32)
    ref_t = _clone_leaf(tensors)
    init = torch.randn(2, 8, 32, 32, device="cuda", dtype=torch.float32, requires_grad=True)
    init_ref = init.detach().clone().requires_grad_(True)

    hidden, dt, A, B, C, D, dt_bias = tensors
    rh, rdt, rA, rB, rC, rD, rbias = ref_t

    out, fin = ssd_chunk_scan(
        hidden, dt, A, B, C, 64, D=D, dt_bias=dt_bias, initial_states=init, dt_softplus=True, return_final_states=True
    )
    rout, rfin = nemotron_h._grouped_chunk_scan(
        rh,
        rdt,
        rA,
        rB,
        rC,
        64,
        D=rD,
        dt_bias=rbias,
        initial_states=init_ref,
        dt_softplus=True,
        dt_limit=(0.0, float("inf")),
    )

    assert fro_rel_err(out, rout) < 1e-4, f"out rel {fro_rel_err(out, rout)}"
    assert fro_rel_err(fin, rfin) < 1e-4, f"fin rel {fro_rel_err(fin, rfin)}"

    g_out = torch.randn_like(out)
    g_fin = torch.randn_like(fin)
    grads = torch.autograd.grad((out * g_out).sum() + (fin * g_fin).sum(), (*tensors, init))
    rgrads = torch.autograd.grad((rout * g_out).sum() + (rfin * g_fin).sum(), (*ref_t, init_ref))
    for idx, (g, rg) in enumerate(zip(grads, rgrads, strict=True)):
        err = fro_rel_err(g, rg)
        assert err < 2e-4, f"grad[{idx}] rel {err}"


def test_ssd_matches_packed_seq_idx_bf16():
    lengths_rows = ((50, 120, 7, 123), (180, 120))
    seq_idx = torch.stack(
        [
            torch.cat([torch.full((ln,), i, device="cuda", dtype=torch.int32) for i, ln in enumerate(row)])
            for row in lengths_rows
        ]
    )
    tensors = _inputs(2, 300, 16, 64, 4, 64, torch.bfloat16)
    ref_t = _clone_leaf(tensors)
    hidden, dt, A, B, C, D, dt_bias = tensors
    rh, rdt, rA, rB, rC, rD, rbias = ref_t

    out = ssd_chunk_scan(hidden, dt, A, B, C, 128, D=D, dt_bias=dt_bias, dt_softplus=True, seq_idx=seq_idx)
    # Reference: run each document alone in fp32
    ref_out = torch.zeros_like(out)
    for r_idx, row in enumerate(lengths_rows):
        off = 0
        for ln in row:
            piece, _ = nemotron_h._grouped_chunk_scan(
                rh[r_idx : r_idx + 1, off : off + ln],
                rdt[r_idx : r_idx + 1, off : off + ln],
                rA,
                rB[r_idx : r_idx + 1, off : off + ln],
                rC[r_idx : r_idx + 1, off : off + ln],
                128,
                D=rD,
                dt_bias=rbias,
                initial_states=None,
                dt_softplus=True,
                dt_limit=(0.0, float("inf")),
            )
            ref_out[r_idx : r_idx + 1, off : off + ln] = piece
            off += ln

    assert fro_rel_err(out, ref_out) < 5e-3, f"packed bf16 out rel {fro_rel_err(out, ref_out)}"
    g_out = torch.randn_like(out)
    grads = torch.autograd.grad((out * g_out).sum(), tensors)
    rgrads = torch.autograd.grad((ref_out * g_out).sum(), ref_t)
    for idx, (g, rg) in enumerate(zip(grads, rgrads, strict=True)):
        err = fro_rel_err(g, rg)
        assert err < 1.5e-2, f"packed bf16 grad[{idx}] rel {err}"


@gpu_test_main(prefix="mamba_ssd", partial_state=False)
def run(ctx):
    checks: dict[str, bool] = {}
    record_check(checks, "ssd_matches_grouped_scan_fp32_unaligned", test_ssd_matches_grouped_scan_fp32_unaligned)
    record_check(checks, "ssd_matches_packed_seq_idx_bf16", test_ssd_matches_packed_seq_idx_bf16)
    return {"checks": checks}


if __name__ == "__main__":
    run()
