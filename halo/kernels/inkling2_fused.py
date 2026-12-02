"""Fused Triton kernels for Inkling 2's attention residuals and looped message gates: block/message attention
residuals compute unweighted RMSNorm, query dot-products, block softmax and weighted aggregation without
materializing stacked fp32 tensors or running small fp32 BMMs, and message gates fuse dual norm-cat and tanh blend."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.env import env_flag

_FUSED_INKLING2_ENABLED = env_flag("HALO_FUSED_INKLING2", True)

_MAX_ATTN_RES_BLOCKS = 16
_MAX_ATTN_RES_QUERIES = 4
_MAX_ATTN_RES_HIDDEN = 8192


def _norm_eps(norm: torch.nn.Module) -> float:
    return float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6)))


def _eager_attn_residual(
    block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float
) -> torch.Tensor:
    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float()
    stacked = stacked * torch.rsqrt(stacked.pow(2).mean(-1, keepdim=True) + eps)
    hidden_size = stacked.shape[-1]
    weights = (stacked @ queries.float().T * (hidden_size**-0.5)).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked


@triton.jit
def _attn_res_fwd_kernel(
    B_ptr,
    P_ptr,
    Q_ptr,
    Out_ptr,
    InvRms_ptr,
    W_ptr,
    stride_bn,
    stride_bm,
    stride_bh,
    stride_pn,
    stride_ph,
    stride_qm,
    stride_qh,
    stride_on,
    stride_oq,
    stride_oh,
    stride_rn,
    stride_rm,
    stride_wn,
    stride_wm,
    stride_wq,
    K,
    M,
    H,
    eps,
    inv_sqrt_h,
    HAS_BLOCKS: tl.constexpr,
    NUM_Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0)
    m_offs = tl.arange(0, BLOCK_M)
    m_valid = m_offs < M
    is_partial = m_offs == K

    sum_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
    d0 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    d1 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    d2 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    d3 = tl.zeros((BLOCK_M,), dtype=tl.float32)

    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        x_p = tl.load(P_ptr + n * stride_pn + h_offs * stride_ph, mask=h_mask, other=0.0).to(tl.float32)
        if HAS_BLOCKS:
            b_mask = (m_offs[:, None] < K) & h_mask[None, :]
            x_b = tl.load(
                B_ptr + n * stride_bn + m_offs[:, None] * stride_bm + h_offs[None, :] * stride_bh,
                mask=b_mask,
                other=0.0,
            ).to(tl.float32)
            x = tl.where(is_partial[:, None], x_p[None, :], x_b)
        else:
            x = tl.where(is_partial[:, None], x_p[None, :], 0.0)

        sum_sq += tl.sum(x * x, axis=1)
        q0 = tl.load(Q_ptr + h_offs * stride_qh, mask=h_mask, other=0.0).to(tl.float32)
        d0 += tl.sum(x * q0[None, :], axis=1)
        if NUM_Q >= 2:
            q1 = tl.load(Q_ptr + stride_qm + h_offs * stride_qh, mask=h_mask, other=0.0).to(tl.float32)
            d1 += tl.sum(x * q1[None, :], axis=1)
        if NUM_Q >= 3:
            q2 = tl.load(Q_ptr + 2 * stride_qm + h_offs * stride_qh, mask=h_mask, other=0.0).to(tl.float32)
            d2 += tl.sum(x * q2[None, :], axis=1)
        if NUM_Q >= 4:
            q3 = tl.load(Q_ptr + 3 * stride_qm + h_offs * stride_qh, mask=h_mask, other=0.0).to(tl.float32)
            d3 += tl.sum(x * q3[None, :], axis=1)

    inv_rms = tl.rsqrt(sum_sq * (1.0 / H) + eps)
    tl.store(InvRms_ptr + n * stride_rn + m_offs * stride_rm, inv_rms, mask=m_valid)

    scale = inv_rms * inv_sqrt_h
    l0 = tl.where(m_valid, d0 * scale, float("-inf"))
    e0 = tl.where(m_valid, tl.exp(l0 - tl.max(l0, axis=0)), 0.0)
    w0 = e0 / tl.sum(e0, axis=0)
    tl.store(W_ptr + n * stride_wn + m_offs * stride_wm, w0, mask=m_valid)
    cw0 = w0 * inv_rms

    cw1 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    cw2 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    cw3 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    if NUM_Q >= 2:
        l1 = tl.where(m_valid, d1 * scale, float("-inf"))
        e1 = tl.where(m_valid, tl.exp(l1 - tl.max(l1, axis=0)), 0.0)
        w1 = e1 / tl.sum(e1, axis=0)
        tl.store(W_ptr + n * stride_wn + m_offs * stride_wm + stride_wq, w1, mask=m_valid)
        cw1 = w1 * inv_rms
    if NUM_Q >= 3:
        l2 = tl.where(m_valid, d2 * scale, float("-inf"))
        e2 = tl.where(m_valid, tl.exp(l2 - tl.max(l2, axis=0)), 0.0)
        w2 = e2 / tl.sum(e2, axis=0)
        tl.store(W_ptr + n * stride_wn + m_offs * stride_wm + 2 * stride_wq, w2, mask=m_valid)
        cw2 = w2 * inv_rms
    if NUM_Q >= 4:
        l3 = tl.where(m_valid, d3 * scale, float("-inf"))
        e3 = tl.where(m_valid, tl.exp(l3 - tl.max(l3, axis=0)), 0.0)
        w3 = e3 / tl.sum(e3, axis=0)
        tl.store(W_ptr + n * stride_wn + m_offs * stride_wm + 3 * stride_wq, w3, mask=m_valid)
        cw3 = w3 * inv_rms

    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        x_p = tl.load(P_ptr + n * stride_pn + h_offs * stride_ph, mask=h_mask, other=0.0).to(tl.float32)
        if HAS_BLOCKS:
            b_mask = (m_offs[:, None] < K) & h_mask[None, :]
            x_b = tl.load(
                B_ptr + n * stride_bn + m_offs[:, None] * stride_bm + h_offs[None, :] * stride_bh,
                mask=b_mask,
                other=0.0,
            ).to(tl.float32)
            x = tl.where(is_partial[:, None], x_p[None, :], x_b)
        else:
            x = tl.where(is_partial[:, None], x_p[None, :], 0.0)

        tl.store(Out_ptr + n * stride_on + h_offs * stride_oh, tl.sum(x * cw0[:, None], axis=0), mask=h_mask)
        if NUM_Q >= 2:
            tl.store(
                Out_ptr + n * stride_on + stride_oq + h_offs * stride_oh,
                tl.sum(x * cw1[:, None], axis=0),
                mask=h_mask,
            )
        if NUM_Q >= 3:
            tl.store(
                Out_ptr + n * stride_on + 2 * stride_oq + h_offs * stride_oh,
                tl.sum(x * cw2[:, None], axis=0),
                mask=h_mask,
            )
        if NUM_Q >= 4:
            tl.store(
                Out_ptr + n * stride_on + 3 * stride_oq + h_offs * stride_oh,
                tl.sum(x * cw3[:, None], axis=0),
                mask=h_mask,
            )


@triton.jit
def _attn_res_bwd_x_kernel(
    B_ptr,
    P_ptr,
    Q_ptr,
    GO_ptr,
    InvRms_ptr,
    W_ptr,
    DB_ptr,
    DP_ptr,
    Coeff_ptr,
    stride_bn,
    stride_bm,
    stride_bh,
    stride_pn,
    stride_ph,
    stride_qm,
    stride_qh,
    stride_gon,
    stride_goq,
    stride_goh,
    stride_rn,
    stride_rm,
    stride_wn,
    stride_wm,
    stride_wq,
    stride_dbn,
    stride_dbm,
    stride_dbh,
    stride_dpn,
    stride_dph,
    stride_cn,
    stride_cm,
    stride_cq,
    K,
    M,
    H,
    inv_sqrt_h,
    HAS_BLOCKS: tl.constexpr,
    WRITE_COEFF: tl.constexpr,
    WRITE_DX: tl.constexpr,
    NUM_Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0)
    m_offs = tl.arange(0, BLOCK_M)
    m_valid = m_offs < M
    is_partial = m_offs == K

    inv_rms = tl.load(InvRms_ptr + n * stride_rn + m_offs * stride_rm, mask=m_valid, other=0.0)
    w0 = tl.load(W_ptr + n * stride_wn + m_offs * stride_wm, mask=m_valid, other=0.0)
    w1 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    w2 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    w3 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    if NUM_Q >= 2:
        w1 = tl.load(W_ptr + n * stride_wn + m_offs * stride_wm + stride_wq, mask=m_valid, other=0.0)
    if NUM_Q >= 3:
        w2 = tl.load(W_ptr + n * stride_wn + m_offs * stride_wm + 2 * stride_wq, mask=m_valid, other=0.0)
    if NUM_Q >= 4:
        w3 = tl.load(W_ptr + n * stride_wn + m_offs * stride_wm + 3 * stride_wq, mask=m_valid, other=0.0)

    dgy0 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    dgy1 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    dgy2 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    dgy3 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    dq0 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    dq1 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    dq2 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    dq3 = tl.zeros((BLOCK_M,), dtype=tl.float32)

    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        x_p = tl.load(P_ptr + n * stride_pn + h_offs * stride_ph, mask=h_mask, other=0.0).to(tl.float32)
        if HAS_BLOCKS:
            b_mask = (m_offs[:, None] < K) & h_mask[None, :]
            x_b = tl.load(
                B_ptr + n * stride_bn + m_offs[:, None] * stride_bm + h_offs[None, :] * stride_bh,
                mask=b_mask,
                other=0.0,
            ).to(tl.float32)
            x = tl.where(is_partial[:, None], x_p[None, :], x_b)
        else:
            x = tl.where(is_partial[:, None], x_p[None, :], 0.0)

        gy0 = tl.load(GO_ptr + n * stride_gon + h_offs * stride_goh, mask=h_mask, other=0.0).to(tl.float32)
        q0 = tl.load(Q_ptr + h_offs * stride_qh, mask=h_mask, other=0.0).to(tl.float32)
        dgy0 += tl.sum(x * gy0[None, :], axis=1)
        dq0 += tl.sum(x * q0[None, :], axis=1)
        if NUM_Q >= 2:
            gy1 = tl.load(
                GO_ptr + n * stride_gon + stride_goq + h_offs * stride_goh, mask=h_mask, other=0.0
            ).to(tl.float32)
            q1 = tl.load(Q_ptr + stride_qm + h_offs * stride_qh, mask=h_mask, other=0.0).to(tl.float32)
            dgy1 += tl.sum(x * gy1[None, :], axis=1)
            dq1 += tl.sum(x * q1[None, :], axis=1)
        if NUM_Q >= 3:
            gy2 = tl.load(
                GO_ptr + n * stride_gon + 2 * stride_goq + h_offs * stride_goh, mask=h_mask, other=0.0
            ).to(tl.float32)
            q2 = tl.load(Q_ptr + 2 * stride_qm + h_offs * stride_qh, mask=h_mask, other=0.0).to(tl.float32)
            dgy2 += tl.sum(x * gy2[None, :], axis=1)
            dq2 += tl.sum(x * q2[None, :], axis=1)
        if NUM_Q >= 4:
            gy3 = tl.load(
                GO_ptr + n * stride_gon + 3 * stride_goq + h_offs * stride_goh, mask=h_mask, other=0.0
            ).to(tl.float32)
            q3 = tl.load(Q_ptr + 3 * stride_qm + h_offs * stride_qh, mask=h_mask, other=0.0).to(tl.float32)
            dgy3 += tl.sum(x * gy3[None, :], axis=1)
            dq3 += tl.sum(x * q3[None, :], axis=1)

    gw0 = dgy0 * inv_rms
    gs0 = w0 * (gw0 - tl.sum(w0 * gw0, axis=0))
    dot_gu_u = w0 * dgy0 + gs0 * inv_sqrt_h * dq0
    if WRITE_COEFF:
        tl.store(Coeff_ptr + n * stride_cn + m_offs * stride_cm, gs0 * inv_rms * inv_sqrt_h, mask=m_valid)

    gs1 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    gs2 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    gs3 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    if NUM_Q >= 2:
        gw1 = dgy1 * inv_rms
        gs1 = w1 * (gw1 - tl.sum(w1 * gw1, axis=0))
        dot_gu_u += w1 * dgy1 + gs1 * inv_sqrt_h * dq1
        if WRITE_COEFF:
            tl.store(
                Coeff_ptr + n * stride_cn + m_offs * stride_cm + stride_cq,
                gs1 * inv_rms * inv_sqrt_h,
                mask=m_valid,
            )
    if NUM_Q >= 3:
        gw2 = dgy2 * inv_rms
        gs2 = w2 * (gw2 - tl.sum(w2 * gw2, axis=0))
        dot_gu_u += w2 * dgy2 + gs2 * inv_sqrt_h * dq2
        if WRITE_COEFF:
            tl.store(
                Coeff_ptr + n * stride_cn + m_offs * stride_cm + 2 * stride_cq,
                gs2 * inv_rms * inv_sqrt_h,
                mask=m_valid,
            )
    if NUM_Q >= 4:
        gw3 = dgy3 * inv_rms
        gs3 = w3 * (gw3 - tl.sum(w3 * gw3, axis=0))
        dot_gu_u += w3 * dgy3 + gs3 * inv_sqrt_h * dq3
        if WRITE_COEFF:
            tl.store(
                Coeff_ptr + n * stride_cn + m_offs * stride_cm + 3 * stride_cq,
                gs3 * inv_rms * inv_sqrt_h,
                mask=m_valid,
            )

    if not WRITE_DX:
        return

    dot_gu_u = dot_gu_u * inv_rms
    inv_rms_sq_mean = inv_rms * inv_rms * dot_gu_u * (1.0 / H)
    gs0_s = gs0 * inv_sqrt_h
    gs1_s = gs1 * inv_sqrt_h
    gs2_s = gs2 * inv_sqrt_h
    gs3_s = gs3 * inv_sqrt_h

    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        x_p = tl.load(P_ptr + n * stride_pn + h_offs * stride_ph, mask=h_mask, other=0.0).to(tl.float32)
        if HAS_BLOCKS:
            b_mask = (m_offs[:, None] < K) & h_mask[None, :]
            x_b = tl.load(
                B_ptr + n * stride_bn + m_offs[:, None] * stride_bm + h_offs[None, :] * stride_bh,
                mask=b_mask,
                other=0.0,
            ).to(tl.float32)
            x = tl.where(is_partial[:, None], x_p[None, :], x_b)
        else:
            x = tl.where(is_partial[:, None], x_p[None, :], 0.0)

        gy0 = tl.load(GO_ptr + n * stride_gon + h_offs * stride_goh, mask=h_mask, other=0.0).to(tl.float32)
        q0 = tl.load(Q_ptr + h_offs * stride_qh, mask=h_mask, other=0.0).to(tl.float32)
        gu = w0[:, None] * gy0[None, :] + gs0_s[:, None] * q0[None, :]
        if NUM_Q >= 2:
            gy1 = tl.load(
                GO_ptr + n * stride_gon + stride_goq + h_offs * stride_goh, mask=h_mask, other=0.0
            ).to(tl.float32)
            q1 = tl.load(Q_ptr + stride_qm + h_offs * stride_qh, mask=h_mask, other=0.0).to(tl.float32)
            gu += w1[:, None] * gy1[None, :] + gs1_s[:, None] * q1[None, :]
        if NUM_Q >= 3:
            gy2 = tl.load(
                GO_ptr + n * stride_gon + 2 * stride_goq + h_offs * stride_goh, mask=h_mask, other=0.0
            ).to(tl.float32)
            q2 = tl.load(Q_ptr + 2 * stride_qm + h_offs * stride_qh, mask=h_mask, other=0.0).to(tl.float32)
            gu += w2[:, None] * gy2[None, :] + gs2_s[:, None] * q2[None, :]
        if NUM_Q >= 4:
            gy3 = tl.load(
                GO_ptr + n * stride_gon + 3 * stride_goq + h_offs * stride_goh, mask=h_mask, other=0.0
            ).to(tl.float32)
            q3 = tl.load(Q_ptr + 3 * stride_qm + h_offs * stride_qh, mask=h_mask, other=0.0).to(tl.float32)
            gu += w3[:, None] * gy3[None, :] + gs3_s[:, None] * q3[None, :]

        grad_x = inv_rms[:, None] * gu - inv_rms_sq_mean[:, None] * x
        if HAS_BLOCKS:
            b_mask = (m_offs[:, None] < K) & h_mask[None, :]
            tl.store(
                DB_ptr + n * stride_dbn + m_offs[:, None] * stride_dbm + h_offs[None, :] * stride_dbh,
                grad_x,
                mask=b_mask,
            )
        grad_p = tl.sum(tl.where(is_partial[:, None], grad_x, 0.0), axis=0)
        tl.store(DP_ptr + n * stride_dpn + h_offs * stride_dph, grad_p, mask=h_mask)


@triton.jit
def _attn_res_bwd_dq_kernel(
    B_ptr,
    P_ptr,
    Coeff_ptr,
    PartialDQ_ptr,
    stride_bn,
    stride_bm,
    stride_bh,
    stride_pn,
    stride_ph,
    stride_cn,
    stride_cm,
    stride_cq,
    stride_dq_split,
    stride_dq_q,
    stride_dq_h,
    N,
    K,
    H,
    SPLIT_N: tl.constexpr,
    HAS_BLOCKS: tl.constexpr,
    NUM_Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    split_id = tl.program_id(0)
    h_pid = tl.program_id(1)
    h_offs = h_pid * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    m_offs = tl.arange(0, BLOCK_M)

    rows_per_split = tl.cdiv(N, SPLIT_N)
    n_start = split_id * rows_per_split
    n_end = tl.minimum(n_start + rows_per_split, N)

    dq0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dq1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dq2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dq3 = tl.zeros((BLOCK_H,), dtype=tl.float32)

    for n in range(n_start, n_end):
        x_p = tl.load(P_ptr + n * stride_pn + h_offs * stride_ph, mask=h_mask, other=0.0).to(tl.float32)
        c0 = tl.load(Coeff_ptr + n * stride_cn + m_offs * stride_cm, mask=m_offs <= K, other=0.0)
        if HAS_BLOCKS:
            b_mask = (m_offs[:, None] < K) & h_mask[None, :]
            x_b = tl.load(
                B_ptr + n * stride_bn + m_offs[:, None] * stride_bm + h_offs[None, :] * stride_bh,
                mask=b_mask,
                other=0.0,
            ).to(tl.float32)
            x = tl.where((m_offs == K)[:, None], x_p[None, :], x_b)
        else:
            x = tl.where((m_offs == K)[:, None], x_p[None, :], 0.0)

        dq0 += tl.sum(x * c0[:, None], axis=0)
        if NUM_Q >= 2:
            c1 = tl.load(Coeff_ptr + n * stride_cn + m_offs * stride_cm + stride_cq, mask=m_offs <= K, other=0.0)
            dq1 += tl.sum(x * c1[:, None], axis=0)
        if NUM_Q >= 3:
            c2 = tl.load(
                Coeff_ptr + n * stride_cn + m_offs * stride_cm + 2 * stride_cq, mask=m_offs <= K, other=0.0
            )
            dq2 += tl.sum(x * c2[:, None], axis=0)
        if NUM_Q >= 4:
            c3 = tl.load(
                Coeff_ptr + n * stride_cn + m_offs * stride_cm + 3 * stride_cq, mask=m_offs <= K, other=0.0
            )
            dq3 += tl.sum(x * c3[:, None], axis=0)

    base = PartialDQ_ptr + split_id * stride_dq_split + h_offs * stride_dq_h
    tl.store(base, dq0, mask=h_mask)
    if NUM_Q >= 2:
        tl.store(base + stride_dq_q, dq1, mask=h_mask)
    if NUM_Q >= 3:
        tl.store(base + 2 * stride_dq_q, dq2, mask=h_mask)
    if NUM_Q >= 4:
        tl.store(base + 3 * stride_dq_q, dq3, mask=h_mask)


class _FusedAttnResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float):
        prefix = partial.shape[:-1]
        n_rows = partial[..., 0].numel()
        num_blocks = block_states.shape[-2]
        total_blocks = num_blocks + 1
        num_queries, hidden = queries.shape

        if n_rows == 0:
            out = partial.new_empty((*prefix, num_queries, hidden), dtype=torch.float32)
            ctx.save_for_backward(block_states, partial, queries, out.new_empty(0), out.new_empty(0))
            ctx.eps = eps
            return out

        blocks_2d = block_states.reshape(n_rows, num_blocks, hidden)
        if blocks_2d.stride(-1) != 1:
            blocks_2d = blocks_2d.contiguous()
        partial_2d = partial.reshape(n_rows, hidden)
        if partial_2d.stride(-1) != 1:
            partial_2d = partial_2d.contiguous()
        queries_2d = queries.contiguous()

        out = torch.empty((n_rows, num_queries, hidden), device=partial.device, dtype=torch.float32)
        inv_rms = torch.empty((n_rows, total_blocks), device=partial.device, dtype=torch.float32)
        weights = torch.empty((n_rows, total_blocks, num_queries), device=partial.device, dtype=torch.float32)

        block_m = triton.next_power_of_2(total_blocks)
        block_h = 256 if block_m >= 8 else 512
        block_h = min(block_h, max(64, triton.next_power_of_2(hidden)))
        _attn_res_fwd_kernel[(n_rows,)](
            blocks_2d,
            partial_2d,
            queries_2d,
            out,
            inv_rms,
            weights,
            blocks_2d.stride(0),
            blocks_2d.stride(1),
            blocks_2d.stride(2),
            partial_2d.stride(0),
            partial_2d.stride(1),
            queries_2d.stride(0),
            queries_2d.stride(1),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            inv_rms.stride(0),
            inv_rms.stride(1),
            weights.stride(0),
            weights.stride(1),
            weights.stride(2),
            num_blocks,
            total_blocks,
            hidden,
            eps,
            1.0 / math.sqrt(hidden),
            HAS_BLOCKS=num_blocks > 0,
            NUM_Q=num_queries,
            BLOCK_M=block_m,
            BLOCK_H=block_h,
            num_warps=4,
        )
        ctx.save_for_backward(blocks_2d, partial_2d, queries_2d, inv_rms, weights)
        ctx.prefix = prefix
        ctx.block_dtype = block_states.dtype
        ctx.partial_dtype = partial.dtype
        ctx.query_dtype = queries.dtype
        ctx.eps = eps
        return out.view(*prefix, num_queries, hidden)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        blocks_2d, partial_2d, queries_2d, inv_rms, weights = ctx.saved_tensors
        need_db, need_dp, need_dq = ctx.needs_input_grad[:3]
        n_rows = partial_2d.shape[0]
        num_blocks = blocks_2d.shape[1]
        num_queries, hidden = queries_2d.shape
        total_blocks = num_blocks + 1

        if n_rows == 0 or not (need_db or need_dp or need_dq):
            return (
                torch.zeros_like(blocks_2d).view(*ctx.prefix, num_blocks, hidden) if need_db else None,
                torch.zeros_like(partial_2d).view(*ctx.prefix, hidden) if need_dp else None,
                torch.zeros_like(queries_2d) if need_dq else None,
                None,
            )

        go_2d = grad_out.reshape(n_rows, num_queries, hidden)
        if go_2d.stride(-1) != 1:
            go_2d = go_2d.contiguous()

        write_dx = need_db or need_dp
        db = (
            torch.empty((n_rows, num_blocks, hidden), device=partial_2d.device, dtype=ctx.block_dtype)
            if write_dx and num_blocks > 0
            else blocks_2d.new_empty((1, 1, 1))
        )
        dp = (
            torch.empty((n_rows, hidden), device=partial_2d.device, dtype=ctx.partial_dtype)
            if write_dx
            else partial_2d.new_empty((1, 1))
        )
        coeff = (
            torch.empty((n_rows, total_blocks, num_queries), device=partial_2d.device, dtype=torch.float32)
            if need_dq
            else weights.new_empty((1, 1, 1))
        )

        block_m = triton.next_power_of_2(total_blocks)
        block_h = 256 if block_m >= 8 else 512
        block_h = min(block_h, max(64, triton.next_power_of_2(hidden)))
        _attn_res_bwd_x_kernel[(n_rows,)](
            blocks_2d,
            partial_2d,
            queries_2d,
            go_2d,
            inv_rms,
            weights,
            db,
            dp,
            coeff,
            blocks_2d.stride(0),
            blocks_2d.stride(1),
            blocks_2d.stride(2),
            partial_2d.stride(0),
            partial_2d.stride(1),
            queries_2d.stride(0),
            queries_2d.stride(1),
            go_2d.stride(0),
            go_2d.stride(1),
            go_2d.stride(2),
            inv_rms.stride(0),
            inv_rms.stride(1),
            weights.stride(0),
            weights.stride(1),
            weights.stride(2),
            db.stride(0),
            db.stride(1),
            db.stride(2),
            dp.stride(0),
            dp.stride(1),
            coeff.stride(0),
            coeff.stride(1),
            coeff.stride(2),
            num_blocks,
            total_blocks,
            hidden,
            1.0 / math.sqrt(hidden),
            HAS_BLOCKS=num_blocks > 0,
            WRITE_COEFF=need_dq,
            WRITE_DX=write_dx,
            NUM_Q=num_queries,
            BLOCK_M=block_m,
            BLOCK_H=block_h,
            num_warps=4,
        )

        grad_queries = None
        if need_dq:
            split_n = min(16, n_rows)
            block_hdq = 128
            partial_dq = torch.empty(
                (split_n, num_queries, hidden), device=partial_2d.device, dtype=torch.float32
            )
            _attn_res_bwd_dq_kernel[(split_n, triton.cdiv(hidden, block_hdq))](
                blocks_2d,
                partial_2d,
                coeff,
                partial_dq,
                blocks_2d.stride(0),
                blocks_2d.stride(1),
                blocks_2d.stride(2),
                partial_2d.stride(0),
                partial_2d.stride(1),
                coeff.stride(0),
                coeff.stride(1),
                coeff.stride(2),
                partial_dq.stride(0),
                partial_dq.stride(1),
                partial_dq.stride(2),
                n_rows,
                num_blocks,
                hidden,
                SPLIT_N=split_n,
                HAS_BLOCKS=num_blocks > 0,
                NUM_Q=num_queries,
                BLOCK_M=block_m,
                BLOCK_H=block_hdq,
                num_warps=4,
            )
            grad_queries = partial_dq.sum(dim=0).to(ctx.query_dtype)

        grad_blocks = (
            db.view(*ctx.prefix, num_blocks, hidden)
            if num_blocks > 0
            else blocks_2d.new_empty(*ctx.prefix, 0, hidden)
        )
        return (
            grad_blocks if need_db else None,
            dp.view(*ctx.prefix, hidden) if need_dp else None,
            grad_queries,
            None,
        )


def fused_attn_residual(
    block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float
) -> torch.Tensor:
    """``[..., num_queries, hidden]`` fp32 attention-residual aggregation over ``block_states`` and ``partial``."""
    total_blocks = block_states.shape[-2] + 1
    num_queries, hidden = queries.shape
    if (
        not _FUSED_INKLING2_ENABLED
        or not partial.is_cuda
        or total_blocks > _MAX_ATTN_RES_BLOCKS
        or not (1 <= num_queries <= _MAX_ATTN_RES_QUERIES)
        or hidden > _MAX_ATTN_RES_HIDDEN
    ):
        return _eager_attn_residual(block_states, partial, queries, eps)
    return _FusedAttnResidual.apply(block_states, partial, queries, eps)


@triton.jit
def _dual_rmsnorm_cat_fwd_kernel(
    H_ptr,
    M_ptr,
    Out_ptr,
    Inv_ptr,
    stride_hn,
    stride_hh,
    stride_mn,
    stride_mh,
    stride_on,
    stride_oh,
    stride_in,
    H,
    eps,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0)
    h_offs = tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    h_val = tl.load(H_ptr + n * stride_hn + h_offs * stride_hh, mask=h_mask, other=0.0).to(tl.float32)
    m_val = tl.load(M_ptr + n * stride_mn + h_offs * stride_mh, mask=h_mask, other=0.0).to(tl.float32)
    inv_h = tl.rsqrt(tl.sum(h_val * h_val, axis=0) * (1.0 / H) + eps)
    inv_m = tl.rsqrt(tl.sum(m_val * m_val, axis=0) * (1.0 / H) + eps)
    tl.store(Inv_ptr + n * stride_in, inv_h)
    tl.store(Inv_ptr + n * stride_in + 1, inv_m)
    tl.store(Out_ptr + n * stride_on + h_offs * stride_oh, h_val * inv_h, mask=h_mask)
    tl.store(Out_ptr + n * stride_on + (H + h_offs) * stride_oh, m_val * inv_m, mask=h_mask)


@triton.jit
def _dual_rmsnorm_cat_bwd_kernel(
    H_ptr,
    M_ptr,
    GO_ptr,
    Inv_ptr,
    DH_ptr,
    DM_ptr,
    stride_hn,
    stride_hh,
    stride_mn,
    stride_mh,
    stride_gon,
    stride_goh,
    stride_in,
    stride_dhn,
    stride_dhh,
    stride_dmn,
    stride_dmh,
    H,
    NEED_H: tl.constexpr,
    NEED_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0)
    h_offs = tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    if NEED_H:
        inv_h = tl.load(Inv_ptr + n * stride_in)
        h_val = tl.load(H_ptr + n * stride_hn + h_offs * stride_hh, mask=h_mask, other=0.0).to(tl.float32)
        go_h = tl.load(GO_ptr + n * stride_gon + h_offs * stride_goh, mask=h_mask, other=0.0).to(tl.float32)
        u_h = h_val * inv_h
        dot_h = tl.sum(go_h * u_h, axis=0)
        tl.store(DH_ptr + n * stride_dhn + h_offs * stride_dhh, inv_h * (go_h - u_h * (dot_h * (1.0 / H))), mask=h_mask)
    if NEED_M:
        inv_m = tl.load(Inv_ptr + n * stride_in + 1)
        m_val = tl.load(M_ptr + n * stride_mn + h_offs * stride_mh, mask=h_mask, other=0.0).to(tl.float32)
        go_m = tl.load(GO_ptr + n * stride_gon + (H + h_offs) * stride_goh, mask=h_mask, other=0.0).to(tl.float32)
        u_m = m_val * inv_m
        dot_m = tl.sum(go_m * u_m, axis=0)
        tl.store(DM_ptr + n * stride_dmn + h_offs * stride_dmh, inv_m * (go_m - u_m * (dot_m * (1.0 / H))), mask=h_mask)


class _FusedDualRMSNormCat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype):
        prefix = hidden.shape[:-1]
        hidden_dim = hidden.shape[-1]
        n_rows = hidden[..., 0].numel()
        h_2d = hidden.reshape(n_rows, hidden_dim)
        m_2d = message.reshape(n_rows, hidden_dim)
        if h_2d.stride(-1) != 1:
            h_2d = h_2d.contiguous()
        if m_2d.stride(-1) != 1:
            m_2d = m_2d.contiguous()
        out = torch.empty((n_rows, 2 * hidden_dim), device=hidden.device, dtype=out_dtype)
        inv = torch.empty((n_rows, 2), device=hidden.device, dtype=torch.float32)
        if n_rows > 0:
            block_h = triton.next_power_of_2(hidden_dim)
            _dual_rmsnorm_cat_fwd_kernel[(n_rows,)](
                h_2d,
                m_2d,
                out,
                inv,
                h_2d.stride(0),
                h_2d.stride(1),
                m_2d.stride(0),
                m_2d.stride(1),
                out.stride(0),
                out.stride(1),
                inv.stride(0),
                hidden_dim,
                eps,
                BLOCK_H=block_h,
                num_warps=8 if block_h >= 2048 else 4,
            )
        ctx.save_for_backward(h_2d, m_2d, inv)
        ctx.prefix = prefix
        ctx.h_dtype = hidden.dtype
        ctx.m_dtype = message.dtype
        return out.view(*prefix, 2 * hidden_dim)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h_2d, m_2d, inv = ctx.saved_tensors
        need_h, need_m = ctx.needs_input_grad[:2]
        n_rows, hidden_dim = h_2d.shape
        if n_rows == 0 or not (need_h or need_m):
            return (
                torch.zeros_like(h_2d, dtype=ctx.h_dtype).view(*ctx.prefix, hidden_dim) if need_h else None,
                torch.zeros_like(m_2d, dtype=ctx.m_dtype).view(*ctx.prefix, hidden_dim) if need_m else None,
                None,
                None,
            )
        go_2d = grad_out.reshape(n_rows, 2 * hidden_dim)
        if go_2d.stride(-1) != 1:
            go_2d = go_2d.contiguous()
        dh = (
            torch.empty((n_rows, hidden_dim), device=h_2d.device, dtype=ctx.h_dtype)
            if need_h
            else h_2d.new_empty((1, 1))
        )
        dm = (
            torch.empty((n_rows, hidden_dim), device=m_2d.device, dtype=ctx.m_dtype)
            if need_m
            else m_2d.new_empty((1, 1))
        )
        block_h = triton.next_power_of_2(hidden_dim)
        _dual_rmsnorm_cat_bwd_kernel[(n_rows,)](
            h_2d,
            m_2d,
            go_2d,
            inv,
            dh,
            dm,
            h_2d.stride(0),
            h_2d.stride(1),
            m_2d.stride(0),
            m_2d.stride(1),
            go_2d.stride(0),
            go_2d.stride(1),
            inv.stride(0),
            dh.stride(0),
            dh.stride(1),
            dm.stride(0),
            dm.stride(1),
            hidden_dim,
            NEED_H=need_h,
            NEED_M=need_m,
            BLOCK_H=block_h,
            num_warps=8 if block_h >= 2048 else 4,
        )
        return (
            dh.view(*ctx.prefix, hidden_dim) if need_h else None,
            dm.view(*ctx.prefix, hidden_dim) if need_m else None,
            None,
            None,
        )


def fused_dual_unweighted_rmsnorm_cat(
    hidden: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    """``cat([rmsnorm(hidden), rmsnorm(message)], dim=-1).to(out_dtype)`` in one pass."""
    hidden_dim = hidden.shape[-1]
    if not _FUSED_INKLING2_ENABLED or not hidden.is_cuda or hidden_dim > 4096:
        h = hidden.float()
        m = message.float()
        h_n = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
        m_n = m * torch.rsqrt(m.pow(2).mean(-1, keepdim=True) + eps)
        return torch.cat([h_n, m_n], dim=-1).to(out_dtype)
    return _FusedDualRMSNormCat.apply(hidden, message, eps, out_dtype)


@triton.jit
def _tanh_gate_blend_fwd_kernel(H_ptr, M_ptr, FG_ptr, MG_ptr, Out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    h = tl.load(H_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(M_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    fg = tanh(tl.load(FG_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    mg = tanh(tl.load(MG_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    tl.store(Out_ptr + offs, (1.0 - fg) * h + mg * m, mask=mask)


@triton.jit
def _tanh_gate_blend_bwd_kernel(
    H_ptr,
    M_ptr,
    FG_ptr,
    MG_ptr,
    GO_ptr,
    DH_ptr,
    DM_ptr,
    DFG_ptr,
    DMG_ptr,
    N,
    NEED_H: tl.constexpr,
    NEED_M: tl.constexpr,
    NEED_FG: tl.constexpr,
    NEED_MG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    go = tl.load(GO_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if NEED_H or NEED_FG:
        fg = tanh(tl.load(FG_ptr + offs, mask=mask, other=0.0).to(tl.float32))
        if NEED_H:
            tl.store(DH_ptr + offs, go * (1.0 - fg), mask=mask)
        if NEED_FG:
            h = tl.load(H_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(DFG_ptr + offs, go * (-h) * (1.0 - fg * fg), mask=mask)
    if NEED_M or NEED_MG:
        mg = tanh(tl.load(MG_ptr + offs, mask=mask, other=0.0).to(tl.float32))
        if NEED_M:
            tl.store(DM_ptr + offs, go * mg, mask=mask)
        if NEED_MG:
            m = tl.load(M_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(DMG_ptr + offs, go * m * (1.0 - mg * mg), mask=mask)


class _FusedTanhGateBlend(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, hidden: torch.Tensor, message: torch.Tensor, fg_logits: torch.Tensor, mg_logits: torch.Tensor
    ):
        shape = hidden.shape
        h_c = hidden.contiguous()
        m_c = message.contiguous()
        fg_c = fg_logits.contiguous()
        mg_c = mg_logits.contiguous()
        out = torch.empty(shape, device=hidden.device, dtype=torch.float32)
        n_elem = hidden.numel()
        if n_elem > 0:
            _tanh_gate_blend_fwd_kernel[(triton.cdiv(n_elem, 1024),)](
                h_c, m_c, fg_c, mg_c, out, n_elem, BLOCK=1024, num_warps=4
            )
        ctx.save_for_backward(h_c, m_c, fg_c, mg_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h_c, m_c, fg_c, mg_c = ctx.saved_tensors
        need_h, need_m, need_fg, need_mg = ctx.needs_input_grad
        n_elem = h_c.numel()
        if n_elem == 0 or not (need_h or need_m or need_fg or need_mg):
            return (
                torch.zeros_like(h_c) if need_h else None,
                torch.zeros_like(m_c) if need_m else None,
                torch.zeros_like(fg_c) if need_fg else None,
                torch.zeros_like(mg_c) if need_mg else None,
            )
        go = grad_out.contiguous()
        dh = torch.empty_like(h_c) if need_h else h_c.new_empty(1)
        dm = torch.empty_like(m_c) if need_m else m_c.new_empty(1)
        dfg = torch.empty_like(fg_c) if need_fg else fg_c.new_empty(1)
        dmg = torch.empty_like(mg_c) if need_mg else mg_c.new_empty(1)
        _tanh_gate_blend_bwd_kernel[(triton.cdiv(n_elem, 1024),)](
            h_c,
            m_c,
            fg_c,
            mg_c,
            go,
            dh,
            dm,
            dfg,
            dmg,
            n_elem,
            NEED_H=need_h,
            NEED_M=need_m,
            NEED_FG=need_fg,
            NEED_MG=need_mg,
            BLOCK=1024,
            num_warps=4,
        )
        return (
            dh if need_h else None,
            dm if need_m else None,
            dfg if need_fg else None,
            dmg if need_mg else None,
        )


def fused_tanh_gate_blend(
    hidden: torch.Tensor, message: torch.Tensor, fg_logits: torch.Tensor, mg_logits: torch.Tensor
) -> torch.Tensor:
    """``(1 - tanh(fg_logits)) * hidden.float() + tanh(mg_logits) * message.float()`` in one pass."""
    if (
        not _FUSED_INKLING2_ENABLED
        or not hidden.is_cuda
        or hidden.shape != message.shape
        or hidden.shape != fg_logits.shape
        or hidden.shape != mg_logits.shape
    ):
        return (1 - torch.tanh(fg_logits.float())) * hidden.float() + torch.tanh(mg_logits.float()) * message.float()
    return _FusedTanhGateBlend.apply(hidden, message, fg_logits, mg_logits)
