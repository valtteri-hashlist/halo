"""Triton varlen causal FlashAttention for head_dim=512 with native GQA and k_eq_v reuse. Splits the 512-wide
head into four 128-wide Tensor Core tiles in registers while keeping QK^T accumulation and softmax in fp32,
avoiding 8x KV head replication and SM80 CUTLASS overhead on Gemma 4's global attention layers."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_LOG2_E = tl.constexpr(1.4426950408889634)
_CHUNK_D = tl.constexpr(128)
_HEAD_DIM = 512


@triton.jit
def _flash512_varlen_fwd_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    LSE_ptr,
    Cu_ptr,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kt,
    stride_kh,
    stride_kd,
    stride_vt,
    stride_vh,
    stride_vd,
    stride_ot,
    stride_oh,
    stride_od,
    stride_lt,
    stride_lh,
    qk_scale,
    NUM_HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    K_EQ_V: tl.constexpr,
    STORE_LSE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_dh = tl.program_id(1)
    doc_id = pid_dh // NUM_HEADS
    h_id = pid_dh % NUM_HEADS
    kv_id = h_id // GROUP

    q_start = tl.load(Cu_ptr + doc_id)
    q_end = tl.load(Cu_ptr + doc_id + 1)
    doc_len = q_end - q_start
    m_start = pid_m * BLOCK_M
    if m_start >= doc_len:
        return

    offs_m = m_start + tl.arange(0, BLOCK_M)
    m_mask = offs_m < doc_len
    offs_d = tl.arange(0, _CHUNK_D)

    q_base = Q_ptr + (q_start + offs_m[:, None]) * stride_qt + h_id * stride_qh + offs_d[None, :] * stride_qd
    q0 = tl.load(q_base, mask=m_mask[:, None], other=0.0)
    q1 = tl.load(q_base + 128 * stride_qd, mask=m_mask[:, None], other=0.0)
    q2 = tl.load(q_base + 256 * stride_qd, mask=m_mask[:, None], other=0.0)
    q3 = tl.load(q_base + 384 * stride_qd, mask=m_mask[:, None], other=0.0)

    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_M, _CHUNK_D), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_M, _CHUNK_D), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_M, _CHUNK_D), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_M, _CHUNK_D), dtype=tl.float32)

    n_limit = tl.minimum(doc_len, m_start + BLOCK_M)
    for n_start in range(0, n_limit, BLOCK_N):
        offs_n = n_start + tl.arange(0, BLOCK_N)
        n_mask = offs_n < doc_len
        k_base = K_ptr + (q_start + offs_n[:, None]) * stride_kt + kv_id * stride_kh + offs_d[None, :] * stride_kd
        k0 = tl.load(k_base, mask=n_mask[:, None], other=0.0)
        qk = tl.dot(q0, tl.trans(k0))
        k1 = tl.load(k_base + 128 * stride_kd, mask=n_mask[:, None], other=0.0)
        qk += tl.dot(q1, tl.trans(k1))
        k2 = tl.load(k_base + 256 * stride_kd, mask=n_mask[:, None], other=0.0)
        qk += tl.dot(q2, tl.trans(k2))
        k3 = tl.load(k_base + 384 * stride_kd, mask=n_mask[:, None], other=0.0)
        qk += tl.dot(q3, tl.trans(k3))

        qk = qk * qk_scale
        if n_start + BLOCK_N > m_start:
            valid = n_mask[None, :] & (offs_m[:, None] >= offs_n[None, :])
            qk = tl.where(valid, qk, float("-inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij
        p_cast = p.to(q0.dtype)

        if K_EQ_V:
            acc0 = acc0 * alpha[:, None] + tl.dot(p_cast, k0)
            acc1 = acc1 * alpha[:, None] + tl.dot(p_cast, k1)
            acc2 = acc2 * alpha[:, None] + tl.dot(p_cast, k2)
            acc3 = acc3 * alpha[:, None] + tl.dot(p_cast, k3)
        else:
            v_base = V_ptr + (q_start + offs_n[:, None]) * stride_vt + kv_id * stride_vh + offs_d[None, :] * stride_vd
            v0 = tl.load(v_base, mask=n_mask[:, None], other=0.0)
            acc0 = acc0 * alpha[:, None] + tl.dot(p_cast, v0)
            v1 = tl.load(v_base + 128 * stride_vd, mask=n_mask[:, None], other=0.0)
            acc1 = acc1 * alpha[:, None] + tl.dot(p_cast, v1)
            v2 = tl.load(v_base + 256 * stride_vd, mask=n_mask[:, None], other=0.0)
            acc2 = acc2 * alpha[:, None] + tl.dot(p_cast, v2)
            v3 = tl.load(v_base + 384 * stride_vd, mask=n_mask[:, None], other=0.0)
            acc3 = acc3 * alpha[:, None] + tl.dot(p_cast, v3)

    inv_l = 1.0 / l_i
    o_base = O_ptr + (q_start + offs_m[:, None]) * stride_ot + h_id * stride_oh + offs_d[None, :] * stride_od
    tl.store(o_base, (acc0 * inv_l[:, None]).to(q0.dtype), mask=m_mask[:, None])
    tl.store(o_base + 128 * stride_od, (acc1 * inv_l[:, None]).to(q0.dtype), mask=m_mask[:, None])
    tl.store(o_base + 256 * stride_od, (acc2 * inv_l[:, None]).to(q0.dtype), mask=m_mask[:, None])
    tl.store(o_base + 384 * stride_od, (acc3 * inv_l[:, None]).to(q0.dtype), mask=m_mask[:, None])
    if STORE_LSE:
        tl.store(LSE_ptr + (q_start + offs_m) * stride_lt + h_id * stride_lh, m_i + tl.math.log2(l_i), mask=m_mask)


@triton.jit
def _flash512_bwd_preprocess_kernel(
    O_ptr,
    DO_ptr,
    Delta_ptr,
    stride_ot,
    stride_oh,
    stride_od,
    stride_dot,
    stride_doh,
    stride_dod,
    stride_dt,
    stride_dh,
    T,
    BLOCK_T: tl.constexpr,
):
    pid_t = tl.program_id(0)
    h_id = tl.program_id(1)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = offs_t < T
    offs_d = tl.arange(0, 512)
    o = tl.load(
        O_ptr + offs_t[:, None] * stride_ot + h_id * stride_oh + offs_d[None, :] * stride_od,
        mask=t_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    do = tl.load(
        DO_ptr + offs_t[:, None] * stride_dot + h_id * stride_doh + offs_d[None, :] * stride_dod,
        mask=t_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    tl.store(Delta_ptr + offs_t * stride_dt + h_id * stride_dh, tl.sum(o * do, axis=1), mask=t_mask)


@triton.jit
def _flash512_varlen_bwd_dq_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    DO_ptr,
    LSE_ptr,
    Delta_ptr,
    DQ_ptr,
    Cu_ptr,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kt,
    stride_kh,
    stride_kd,
    stride_vt,
    stride_vh,
    stride_vd,
    stride_dot,
    stride_doh,
    stride_dod,
    stride_lt,
    stride_lh,
    stride_dt,
    stride_dh,
    stride_dqt,
    stride_dqh,
    stride_dqd,
    scale,
    qk_scale,
    NUM_HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    K_EQ_V: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_dh = tl.program_id(1)
    doc_id = pid_dh // NUM_HEADS
    h_id = pid_dh % NUM_HEADS
    kv_id = h_id // GROUP

    q_start = tl.load(Cu_ptr + doc_id)
    q_end = tl.load(Cu_ptr + doc_id + 1)
    doc_len = q_end - q_start
    m_start = pid_m * BLOCK_M
    if m_start >= doc_len:
        return

    offs_m = m_start + tl.arange(0, BLOCK_M)
    m_mask = offs_m < doc_len
    offs_d = tl.arange(0, _CHUNK_D)

    q_base = Q_ptr + (q_start + offs_m[:, None]) * stride_qt + h_id * stride_qh + offs_d[None, :] * stride_qd
    do_base = DO_ptr + (q_start + offs_m[:, None]) * stride_dot + h_id * stride_doh + offs_d[None, :] * stride_dod
    q0 = tl.load(q_base, mask=m_mask[:, None], other=0.0)
    q1 = tl.load(q_base + 128 * stride_qd, mask=m_mask[:, None], other=0.0)
    q2 = tl.load(q_base + 256 * stride_qd, mask=m_mask[:, None], other=0.0)
    q3 = tl.load(q_base + 384 * stride_qd, mask=m_mask[:, None], other=0.0)
    do0 = tl.load(do_base, mask=m_mask[:, None], other=0.0)
    do1 = tl.load(do_base + 128 * stride_dod, mask=m_mask[:, None], other=0.0)
    do2 = tl.load(do_base + 256 * stride_dod, mask=m_mask[:, None], other=0.0)
    do3 = tl.load(do_base + 384 * stride_dod, mask=m_mask[:, None], other=0.0)

    lse = tl.load(LSE_ptr + (q_start + offs_m) * stride_lt + h_id * stride_lh, mask=m_mask, other=0.0)
    delta = tl.load(Delta_ptr + (q_start + offs_m) * stride_dt + h_id * stride_dh, mask=m_mask, other=0.0)

    dq0 = tl.zeros((BLOCK_M, _CHUNK_D), dtype=tl.float32)
    dq1 = tl.zeros((BLOCK_M, _CHUNK_D), dtype=tl.float32)
    dq2 = tl.zeros((BLOCK_M, _CHUNK_D), dtype=tl.float32)
    dq3 = tl.zeros((BLOCK_M, _CHUNK_D), dtype=tl.float32)

    n_limit = tl.minimum(doc_len, m_start + BLOCK_M)
    for n_start in range(0, n_limit, BLOCK_N):
        offs_n = n_start + tl.arange(0, BLOCK_N)
        n_mask = offs_n < doc_len
        k_base = K_ptr + (q_start + offs_n[:, None]) * stride_kt + kv_id * stride_kh + offs_d[None, :] * stride_kd
        k0 = tl.load(k_base, mask=n_mask[:, None], other=0.0)
        k1 = tl.load(k_base + 128 * stride_kd, mask=n_mask[:, None], other=0.0)
        k2 = tl.load(k_base + 256 * stride_kd, mask=n_mask[:, None], other=0.0)
        k3 = tl.load(k_base + 384 * stride_kd, mask=n_mask[:, None], other=0.0)

        qk = tl.dot(q0, tl.trans(k0)) + tl.dot(q1, tl.trans(k1)) + tl.dot(q2, tl.trans(k2)) + tl.dot(q3, tl.trans(k3))
        p = tl.math.exp2(qk * qk_scale - lse[:, None])
        if n_start + BLOCK_N > m_start:
            valid = m_mask[:, None] & n_mask[None, :] & (offs_m[:, None] >= offs_n[None, :])
            p = tl.where(valid, p, 0.0)
        elif n_start + BLOCK_N > doc_len:
            p = tl.where(m_mask[:, None] & n_mask[None, :], p, 0.0)

        if K_EQ_V:
            dp = (
                tl.dot(do0, tl.trans(k0))
                + tl.dot(do1, tl.trans(k1))
                + tl.dot(do2, tl.trans(k2))
                + tl.dot(do3, tl.trans(k3))
            )
        else:
            v_base = V_ptr + (q_start + offs_n[:, None]) * stride_vt + kv_id * stride_vh + offs_d[None, :] * stride_vd
            v0 = tl.load(v_base, mask=n_mask[:, None], other=0.0)
            v1 = tl.load(v_base + 128 * stride_vd, mask=n_mask[:, None], other=0.0)
            v2 = tl.load(v_base + 256 * stride_vd, mask=n_mask[:, None], other=0.0)
            v3 = tl.load(v_base + 384 * stride_vd, mask=n_mask[:, None], other=0.0)
            dp = (
                tl.dot(do0, tl.trans(v0))
                + tl.dot(do1, tl.trans(v1))
                + tl.dot(do2, tl.trans(v2))
                + tl.dot(do3, tl.trans(v3))
            )

        ds = (p * (dp - delta[:, None]) * scale).to(q0.dtype)
        dq0 += tl.dot(ds, k0)
        dq1 += tl.dot(ds, k1)
        dq2 += tl.dot(ds, k2)
        dq3 += tl.dot(ds, k3)

    dq_base = DQ_ptr + (q_start + offs_m[:, None]) * stride_dqt + h_id * stride_dqh + offs_d[None, :] * stride_dqd
    tl.store(dq_base, dq0.to(q0.dtype), mask=m_mask[:, None])
    tl.store(dq_base + 128 * stride_dqd, dq1.to(q0.dtype), mask=m_mask[:, None])
    tl.store(dq_base + 256 * stride_dqd, dq2.to(q0.dtype), mask=m_mask[:, None])
    tl.store(dq_base + 384 * stride_dqd, dq3.to(q0.dtype), mask=m_mask[:, None])


@triton.jit
def _flash512_varlen_bwd_dkv_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    DO_ptr,
    LSE_ptr,
    Delta_ptr,
    DK_ptr,
    DV_ptr,
    Cu_ptr,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kt,
    stride_kh,
    stride_kd,
    stride_vt,
    stride_vh,
    stride_vd,
    stride_dot,
    stride_doh,
    stride_dod,
    stride_lt,
    stride_lh,
    stride_dt,
    stride_dh,
    stride_dkg,
    stride_dkt,
    stride_dkh,
    stride_dkd,
    stride_dvg,
    stride_dvt,
    stride_dvh,
    stride_dvd,
    scale,
    qk_scale,
    NUM_HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    K_EQ_V: tl.constexpr,
    MERGE_KEQV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_dh = tl.program_id(1)
    doc_id = pid_dh // NUM_HEADS
    h_id = pid_dh % NUM_HEADS
    kv_id = h_id // GROUP
    g_id = h_id % GROUP

    q_start = tl.load(Cu_ptr + doc_id)
    q_end = tl.load(Cu_ptr + doc_id + 1)
    doc_len = q_end - q_start
    n_start = pid_n * BLOCK_N
    if n_start >= doc_len:
        return

    offs_n = n_start + tl.arange(0, BLOCK_N)
    n_mask = offs_n < doc_len
    offs_d = tl.arange(0, _CHUNK_D)

    k_base = K_ptr + (q_start + offs_n[:, None]) * stride_kt + kv_id * stride_kh + offs_d[None, :] * stride_kd
    k0 = tl.load(k_base, mask=n_mask[:, None], other=0.0)
    k1 = tl.load(k_base + 128 * stride_kd, mask=n_mask[:, None], other=0.0)
    k2 = tl.load(k_base + 256 * stride_kd, mask=n_mask[:, None], other=0.0)
    k3 = tl.load(k_base + 384 * stride_kd, mask=n_mask[:, None], other=0.0)

    if not K_EQ_V:
        v_base = V_ptr + (q_start + offs_n[:, None]) * stride_vt + kv_id * stride_vh + offs_d[None, :] * stride_vd
        v0 = tl.load(v_base, mask=n_mask[:, None], other=0.0)
        v1 = tl.load(v_base + 128 * stride_vd, mask=n_mask[:, None], other=0.0)
        v2 = tl.load(v_base + 256 * stride_vd, mask=n_mask[:, None], other=0.0)
        v3 = tl.load(v_base + 384 * stride_vd, mask=n_mask[:, None], other=0.0)

    dk0 = tl.zeros((BLOCK_N, _CHUNK_D), dtype=tl.float32)
    dk1 = tl.zeros((BLOCK_N, _CHUNK_D), dtype=tl.float32)
    dk2 = tl.zeros((BLOCK_N, _CHUNK_D), dtype=tl.float32)
    dk3 = tl.zeros((BLOCK_N, _CHUNK_D), dtype=tl.float32)
    if not MERGE_KEQV:
        dv0 = tl.zeros((BLOCK_N, _CHUNK_D), dtype=tl.float32)
        dv1 = tl.zeros((BLOCK_N, _CHUNK_D), dtype=tl.float32)
        dv2 = tl.zeros((BLOCK_N, _CHUNK_D), dtype=tl.float32)
        dv3 = tl.zeros((BLOCK_N, _CHUNK_D), dtype=tl.float32)

    m_first = (n_start // BLOCK_M) * BLOCK_M
    for m_start in range(m_first, doc_len, BLOCK_M):
        offs_m = m_start + tl.arange(0, BLOCK_M)
        m_mask = offs_m < doc_len
        q_base = Q_ptr + (q_start + offs_m[:, None]) * stride_qt + h_id * stride_qh + offs_d[None, :] * stride_qd
        do_base = DO_ptr + (q_start + offs_m[:, None]) * stride_dot + h_id * stride_doh + offs_d[None, :] * stride_dod
        q0 = tl.load(q_base, mask=m_mask[:, None], other=0.0)
        q1 = tl.load(q_base + 128 * stride_qd, mask=m_mask[:, None], other=0.0)
        q2 = tl.load(q_base + 256 * stride_qd, mask=m_mask[:, None], other=0.0)
        q3 = tl.load(q_base + 384 * stride_qd, mask=m_mask[:, None], other=0.0)
        do0 = tl.load(do_base, mask=m_mask[:, None], other=0.0)
        do1 = tl.load(do_base + 128 * stride_dod, mask=m_mask[:, None], other=0.0)
        do2 = tl.load(do_base + 256 * stride_dod, mask=m_mask[:, None], other=0.0)
        do3 = tl.load(do_base + 384 * stride_dod, mask=m_mask[:, None], other=0.0)

        lse = tl.load(LSE_ptr + (q_start + offs_m) * stride_lt + h_id * stride_lh, mask=m_mask, other=0.0)
        delta = tl.load(Delta_ptr + (q_start + offs_m) * stride_dt + h_id * stride_dh, mask=m_mask, other=0.0)

        qk_t = (
            tl.dot(k0, tl.trans(q0)) + tl.dot(k1, tl.trans(q1)) + tl.dot(k2, tl.trans(q2)) + tl.dot(k3, tl.trans(q3))
        )
        p_t = tl.math.exp2(qk_t * qk_scale - lse[None, :])
        if m_start < n_start + BLOCK_N:
            valid = n_mask[:, None] & m_mask[None, :] & (offs_m[None, :] >= offs_n[:, None])
            p_t = tl.where(valid, p_t, 0.0)
        elif m_start + BLOCK_M > doc_len:
            p_t = tl.where(n_mask[:, None] & m_mask[None, :], p_t, 0.0)

        if K_EQ_V:
            dp_t = (
                tl.dot(k0, tl.trans(do0))
                + tl.dot(k1, tl.trans(do1))
                + tl.dot(k2, tl.trans(do2))
                + tl.dot(k3, tl.trans(do3))
            )
        else:
            dp_t = (
                tl.dot(v0, tl.trans(do0))
                + tl.dot(v1, tl.trans(do1))
                + tl.dot(v2, tl.trans(do2))
                + tl.dot(v3, tl.trans(do3))
            )

        ds_t = (p_t * (dp_t - delta[None, :]) * scale).to(k0.dtype)
        p_t_cast = p_t.to(k0.dtype)

        if MERGE_KEQV:
            dk0 += tl.dot(ds_t, q0) + tl.dot(p_t_cast, do0)
            dk1 += tl.dot(ds_t, q1) + tl.dot(p_t_cast, do1)
            dk2 += tl.dot(ds_t, q2) + tl.dot(p_t_cast, do2)
            dk3 += tl.dot(ds_t, q3) + tl.dot(p_t_cast, do3)
        else:
            dv0 += tl.dot(p_t_cast, do0)
            dv1 += tl.dot(p_t_cast, do1)
            dv2 += tl.dot(p_t_cast, do2)
            dv3 += tl.dot(p_t_cast, do3)
            dk0 += tl.dot(ds_t, q0)
            dk1 += tl.dot(ds_t, q1)
            dk2 += tl.dot(ds_t, q2)
            dk3 += tl.dot(ds_t, q3)

    dk_base = (
        DK_ptr
        + g_id * stride_dkg
        + (q_start + offs_n[:, None]) * stride_dkt
        + kv_id * stride_dkh
        + offs_d[None, :] * stride_dkd
    )
    tl.store(dk_base, dk0.to(k0.dtype), mask=n_mask[:, None])
    tl.store(dk_base + 128 * stride_dkd, dk1.to(k0.dtype), mask=n_mask[:, None])
    tl.store(dk_base + 256 * stride_dkd, dk2.to(k0.dtype), mask=n_mask[:, None])
    tl.store(dk_base + 384 * stride_dkd, dk3.to(k0.dtype), mask=n_mask[:, None])
    if not MERGE_KEQV:
        dv_base = (
            DV_ptr
            + g_id * stride_dvg
            + (q_start + offs_n[:, None]) * stride_dvt
            + kv_id * stride_dvh
            + offs_d[None, :] * stride_dvd
        )
        tl.store(dv_base, dv0.to(k0.dtype), mask=n_mask[:, None])
        tl.store(dv_base + 128 * stride_dvd, dv1.to(k0.dtype), mask=n_mask[:, None])
        tl.store(dv_base + 256 * stride_dvd, dv2.to(k0.dtype), mask=n_mask[:, None])
        tl.store(dv_base + 384 * stride_dvd, dv3.to(k0.dtype), mask=n_mask[:, None])


class _Flash512VarlenCausal(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_th: torch.Tensor,
        k_th: torch.Tensor,
        v_th: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_len: int,
        scale: float,
        k_alias_v: bool,
    ):
        total_tokens, num_heads, _ = q_th.shape
        num_kv_heads = k_th.shape[1]
        group = num_heads // num_kv_heads
        num_docs = cu_seqlens.numel() - 1
        k_eq_v = k_alias_v or (v_th.data_ptr() == k_th.data_ptr() and v_th.stride() == k_th.stride())
        records_grad = any(ctx.needs_input_grad[:3])

        out = torch.empty_like(q_th)
        lse = (
            torch.empty((total_tokens, num_heads), device=q_th.device, dtype=torch.float32)
            if records_grad
            else q_th.new_empty((1, 1), dtype=torch.float32)
        )
        block_m, block_n = 32, 64
        _flash512_varlen_fwd_kernel[(triton.cdiv(max_len, block_m), num_docs * num_heads)](
            q_th,
            k_th,
            v_th,
            out,
            lse,
            cu_seqlens,
            q_th.stride(0),
            q_th.stride(1),
            q_th.stride(2),
            k_th.stride(0),
            k_th.stride(1),
            k_th.stride(2),
            v_th.stride(0),
            v_th.stride(1),
            v_th.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            lse.stride(0),
            lse.stride(1),
            scale * 1.4426950408889634,
            NUM_HEADS=num_heads,
            GROUP=group,
            K_EQ_V=k_eq_v,
            STORE_LSE=records_grad,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=8,
            num_stages=2,
        )
        if records_grad:
            ctx.save_for_backward(q_th, k_th, v_th, out, lse, cu_seqlens)
            ctx.max_len = max_len
            ctx.scale = scale
            ctx.k_eq_v = k_eq_v
            ctx.k_alias_v = k_alias_v
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q_th, k_th, v_th, out, lse, cu_seqlens = ctx.saved_tensors
        need_dq, need_dk, need_dv = ctx.needs_input_grad[:3]
        total_tokens, num_heads, _ = q_th.shape
        num_kv_heads = k_th.shape[1]
        group = num_heads // num_kv_heads
        num_docs = cu_seqlens.numel() - 1
        do_th = grad_out.contiguous()

        delta = torch.empty((total_tokens, num_heads), device=q_th.device, dtype=torch.float32)
        _flash512_bwd_preprocess_kernel[(triton.cdiv(total_tokens, 32), num_heads)](
            out,
            do_th,
            delta,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            do_th.stride(0),
            do_th.stride(1),
            do_th.stride(2),
            delta.stride(0),
            delta.stride(1),
            total_tokens,
            BLOCK_T=32,
            num_warps=4,
        )

        qk_scale = ctx.scale * 1.4426950408889634
        dq = None
        if need_dq:
            dq = torch.empty_like(q_th)
            _flash512_varlen_bwd_dq_kernel[(triton.cdiv(ctx.max_len, 16), num_docs * num_heads)](
                q_th,
                k_th,
                v_th,
                do_th,
                lse,
                delta,
                dq,
                cu_seqlens,
                q_th.stride(0),
                q_th.stride(1),
                q_th.stride(2),
                k_th.stride(0),
                k_th.stride(1),
                k_th.stride(2),
                v_th.stride(0),
                v_th.stride(1),
                v_th.stride(2),
                do_th.stride(0),
                do_th.stride(1),
                do_th.stride(2),
                lse.stride(0),
                lse.stride(1),
                delta.stride(0),
                delta.stride(1),
                dq.stride(0),
                dq.stride(1),
                dq.stride(2),
                ctx.scale,
                qk_scale,
                NUM_HEADS=num_heads,
                GROUP=group,
                K_EQ_V=ctx.k_eq_v,
                BLOCK_M=16,
                BLOCK_N=64,
                num_warps=4,
                num_stages=1,
            )

        dk = dv = None
        if need_dk or need_dv:
            merge_keqv = ctx.k_alias_v and need_dk
            dk_buf = (
                torch.empty((group, *k_th.shape), device=k_th.device, dtype=k_th.dtype)
                if (need_dk or merge_keqv)
                else k_th.new_empty((1, 1, 1, 1))
            )
            dv_buf = (
                k_th.new_empty((1, 1, 1, 1))
                if merge_keqv
                else (
                    torch.empty((group, *v_th.shape), device=v_th.device, dtype=v_th.dtype)
                    if need_dv
                    else v_th.new_empty((1, 1, 1, 1))
                )
            )
            _flash512_varlen_bwd_dkv_kernel[(triton.cdiv(ctx.max_len, 16), num_docs * num_heads)](
                q_th,
                k_th,
                v_th,
                do_th,
                lse,
                delta,
                dk_buf,
                dv_buf,
                cu_seqlens,
                q_th.stride(0),
                q_th.stride(1),
                q_th.stride(2),
                k_th.stride(0),
                k_th.stride(1),
                k_th.stride(2),
                v_th.stride(0),
                v_th.stride(1),
                v_th.stride(2),
                do_th.stride(0),
                do_th.stride(1),
                do_th.stride(2),
                lse.stride(0),
                lse.stride(1),
                delta.stride(0),
                delta.stride(1),
                dk_buf.stride(0),
                dk_buf.stride(1),
                dk_buf.stride(2),
                dk_buf.stride(3),
                dv_buf.stride(0),
                dv_buf.stride(1),
                dv_buf.stride(2),
                dv_buf.stride(3),
                ctx.scale,
                qk_scale,
                NUM_HEADS=num_heads,
                GROUP=group,
                K_EQ_V=ctx.k_eq_v,
                MERGE_KEQV=merge_keqv,
                BLOCK_N=16,
                BLOCK_M=64,
                num_warps=4,
                num_stages=1,
            )
            dk = dk_buf.sum(dim=0, dtype=k_th.dtype) if (need_dk or merge_keqv) else None
            dv = None if (merge_keqv or not need_dv) else dv_buf.sum(dim=0, dtype=v_th.dtype)

        return dq, dk, dv, None, None, None, None


def supports_flash512_varlen(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> bool:
    return (
        query.is_cuda
        and query.dtype in (torch.bfloat16, torch.float16)
        and query.shape[-1] == _HEAD_DIM
        and key.shape[-1] == _HEAD_DIM
        and value.shape[-1] == _HEAD_DIM
        and query.shape[1] % key.shape[1] == 0
    )


def flash512_varlen_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_len: int,
    scale: float,
) -> torch.Tensor:
    """``[B, S, H, 512]`` output for ``[B, H, S, 512]`` Q and ``[B, H_kv, S, 512]`` K/V."""
    batch, heads, seq, dim = query.shape
    k_alias_v = value is key
    q_th = query.transpose(1, 2).contiguous().reshape(batch * seq, heads, dim)
    k_th = key.transpose(1, 2).contiguous().reshape(batch * seq, key.shape[1], dim)
    v_th = k_th if k_alias_v else value.transpose(1, 2).contiguous().reshape(batch * seq, value.shape[1], dim)
    out = _Flash512VarlenCausal.apply(q_th, k_th, v_th, cu_seqlens, max_len, float(scale), k_alias_v)
    return out.view(batch, seq, heads, dim)
