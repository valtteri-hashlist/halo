"""Fused Triton Mamba-2 SSD chunk scan with native ``seq_idx`` document boundaries and fp32 state passing."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["seq_len", "n_chunks"])
def _ssd_chunk_cumsum_fwd_kernel(
    dt_ptr,
    a_ptr,
    dt_bias_ptr,
    dt_out_ptr,
    da_cumsum_ptr,
    seq_len,
    n_chunks,
    stride_dt_b,
    stride_dt_l,
    stride_dt_h,
    stride_out_b,
    stride_out_h,
    stride_out_c,
    stride_out_q,
    HAS_BIAS: tl.constexpr,
    DT_SOFTPLUS: tl.constexpr,
    DT_MIN: tl.constexpr,
    DT_MAX: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    h = tl.program_id(1)
    b = pid_bc // n_chunks
    c = pid_bc % n_chunks

    q = tl.arange(0, CHUNK_SIZE)
    t = c * CHUNK_SIZE + q
    mask = t < seq_len

    dt_val = tl.load(dt_ptr + b * stride_dt_b + t * stride_dt_l + h * stride_dt_h, mask=mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        dt_val = dt_val + tl.load(dt_bias_ptr + h).to(tl.float32)
    if DT_SOFTPLUS:
        safe_dt = tl.where(dt_val > 20.0, 0.0, dt_val)
        dt_val = tl.where(dt_val > 20.0, dt_val, tl.log(1.0 + tl.exp(safe_dt)))
    dt_val = tl.minimum(tl.maximum(dt_val, DT_MIN), DT_MAX)
    dt_val = tl.where(mask, dt_val, 0.0)

    a_val = tl.load(a_ptr + h).to(tl.float32)
    da = tl.where(mask, dt_val * a_val, 0.0)
    da_cs = tl.cumsum(da, axis=0)

    out_off = b * stride_out_b + h * stride_out_h + c * stride_out_c + q * stride_out_q
    tl.store(dt_out_ptr + out_off, dt_val, mask=mask)
    tl.store(da_cumsum_ptr + out_off, da_cs, mask=mask)


@triton.jit(do_not_specialize=["seq_len", "n_chunks", "heads_per_group", "head_dim", "state_size"])
def _ssd_chunk_state_fwd_kernel(
    x_ptr,
    b_ptr,
    dt_ptr,
    da_cs_ptr,
    seq_idx_ptr,
    states_ptr,
    seq_len,
    n_chunks,
    n_heads,
    heads_per_group,
    head_dim,
    state_size,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_b_b,
    stride_b_l,
    stride_b_g,
    stride_b_n,
    stride_cs_b,
    stride_cs_h,
    stride_cs_c,
    stride_cs_q,
    stride_seq_b,
    stride_seq_l,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_p,
    stride_st_n,
    HAS_SEQ_IDX: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
):
    pid_bch = tl.program_id(0)
    pid_pn = tl.program_id(1)
    n_blocks = tl.cdiv(state_size, BLOCK_N)
    pid_p = pid_pn // n_blocks
    pid_n = pid_pn % n_blocks

    b = pid_bch // (n_chunks * n_heads)
    rem = pid_bch % (n_chunks * n_heads)
    c = rem // n_heads
    h = rem % n_heads
    g = h // heads_per_group

    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_p = offs_p < head_dim
    mask_n = offs_n < state_size

    last_t = tl.minimum(c * CHUNK_SIZE + CHUNK_SIZE - 1, seq_len - 1)
    last_q = last_t - c * CHUNK_SIZE
    da_last = tl.load(da_cs_ptr + b * stride_cs_b + h * stride_cs_h + c * stride_cs_c + last_q * stride_cs_q)
    seq_last = 0
    if HAS_SEQ_IDX:
        seq_last = tl.load(seq_idx_ptr + b * stride_seq_b + last_t * stride_seq_l)

    acc = tl.zeros((BLOCK_P, BLOCK_N), dtype=tl.float32)
    cs_base = b * stride_cs_b + h * stride_cs_h + c * stride_cs_c
    for q_start in range(0, CHUNK_SIZE, BLOCK_K):
        offs_q = q_start + tl.arange(0, BLOCK_K)
        t = c * CHUNK_SIZE + offs_q
        mask_t = t < seq_len
        dt_k = tl.load(dt_ptr + cs_base + offs_q * stride_cs_q, mask=mask_t, other=0.0)
        da_k = tl.load(da_cs_ptr + cs_base + offs_q * stride_cs_q, mask=mask_t, other=0.0)
        valid_q = mask_t
        if HAS_SEQ_IDX:
            seq_k = tl.load(seq_idx_ptr + b * stride_seq_b + t * stride_seq_l, mask=mask_t, other=-1)
            valid_q = valid_q & (seq_k == seq_last)
        scale = tl.where(valid_q, dt_k * tl.exp(tl.minimum(da_last - da_k, 0.0)), 0.0)

        x_tile = tl.load(
            x_ptr + b * stride_x_b + t[:, None] * stride_x_l + h * stride_x_h + offs_p[None, :] * stride_x_p,
            mask=mask_t[:, None] & mask_p[None, :],
            other=0.0,
        )
        b_tile = tl.load(
            b_ptr + b * stride_b_b + t[:, None] * stride_b_l + g * stride_b_g + offs_n[None, :] * stride_b_n,
            mask=mask_t[:, None] & mask_n[None, :],
            other=0.0,
        )
        x_scaled = (x_tile.to(tl.float32) * scale[:, None]).to(x_tile.dtype)
        acc += tl.dot(tl.trans(x_scaled), b_tile, out_dtype=tl.float32, input_precision=INPUT_PRECISION)

    st_off = (
        b * stride_st_b
        + c * stride_st_c
        + h * stride_st_h
        + offs_p[:, None] * stride_st_p
        + offs_n[None, :] * stride_st_n
    )
    tl.store(states_ptr + st_off, acc, mask=mask_p[:, None] & mask_n[None, :])


@triton.jit(do_not_specialize=["seq_len", "n_chunks", "pn_size"])
def _ssd_state_passing_fwd_kernel(
    states_ptr,
    da_cs_ptr,
    seq_idx_ptr,
    init_states_ptr,
    states_in_ptr,
    final_states_ptr,
    seq_len,
    n_chunks,
    n_heads,
    pn_size,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_s,
    stride_cs_b,
    stride_cs_h,
    stride_cs_c,
    stride_cs_q,
    stride_seq_b,
    stride_seq_l,
    stride_init_b,
    stride_init_h,
    stride_init_s,
    stride_fin_b,
    stride_fin_h,
    stride_fin_s,
    HAS_INIT: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    RETURN_FINAL: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_s = tl.program_id(1)
    b = pid_bh // n_heads
    h = pid_bh % n_heads
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    mask_s = offs_s < pn_size

    if HAS_INIT:
        state = tl.load(
            init_states_ptr + b * stride_init_b + h * stride_init_h + offs_s * stride_init_s, mask=mask_s, other=0.0
        ).to(tl.float32)
    else:
        state = tl.zeros((BLOCK_S,), dtype=tl.float32)

    for c in range(0, n_chunks):
        tl.store(
            states_in_ptr + b * stride_st_b + c * stride_st_c + h * stride_st_h + offs_s * stride_st_s,
            state,
            mask=mask_s,
        )
        chunk_st = tl.load(
            states_ptr + b * stride_st_b + c * stride_st_c + h * stride_st_h + offs_s * stride_st_s,
            mask=mask_s,
            other=0.0,
        )
        last_t = tl.minimum(c * CHUNK_SIZE + CHUNK_SIZE - 1, seq_len - 1)
        last_q = last_t - c * CHUNK_SIZE
        da_last = tl.load(da_cs_ptr + b * stride_cs_b + h * stride_cs_h + c * stride_cs_c + last_q * stride_cs_q)
        scale = tl.exp(tl.minimum(da_last, 0.0))
        if HAS_SEQ_IDX and c > 0:
            prev_t = c * CHUNK_SIZE - 1
            seq_prev = tl.load(seq_idx_ptr + b * stride_seq_b + prev_t * stride_seq_l)
            seq_last = tl.load(seq_idx_ptr + b * stride_seq_b + last_t * stride_seq_l)
            scale = tl.where(seq_prev == seq_last, scale, 0.0)
        state = chunk_st + scale * state

    if RETURN_FINAL:
        tl.store(final_states_ptr + b * stride_fin_b + h * stride_fin_h + offs_s * stride_fin_s, state, mask=mask_s)


@triton.jit(do_not_specialize=["seq_len", "n_chunks", "heads_per_group", "head_dim", "state_size"])
def _ssd_chunk_scan_fwd_kernel(
    x_ptr,
    b_ptr,
    c_ptr,
    dt_ptr,
    da_cs_ptr,
    states_in_ptr,
    d_ptr,
    seq_idx_ptr,
    out_ptr,
    seq_len,
    n_chunks,
    n_heads,
    heads_per_group,
    head_dim,
    state_size,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_b_b,
    stride_b_l,
    stride_b_g,
    stride_b_n,
    stride_c_b,
    stride_c_l,
    stride_c_g,
    stride_c_n,
    stride_cs_b,
    stride_cs_h,
    stride_cs_c,
    stride_cs_q,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_p,
    stride_st_n,
    stride_seq_b,
    stride_seq_l,
    stride_o_b,
    stride_o_l,
    stride_o_h,
    stride_o_p,
    HAS_D: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_K: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
):
    pid_bch = tl.program_id(0)
    pid_mp = tl.program_id(1)
    p_blocks = tl.cdiv(head_dim, BLOCK_P)
    pid_m = pid_mp // p_blocks
    pid_p = pid_mp % p_blocks

    b = pid_bch // (n_chunks * n_heads)
    rem = pid_bch % (n_chunks * n_heads)
    c = rem // n_heads
    h = rem % n_heads
    g = h // heads_per_group

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    t_m = c * CHUNK_SIZE + offs_m
    mask_m = t_m < seq_len
    mask_p = offs_p < head_dim

    cs_base = b * stride_cs_b + h * stride_cs_h + c * stride_cs_c
    da_m = tl.load(da_cs_ptr + cs_base + offs_m * stride_cs_q, mask=mask_m, other=0.0)
    seq_m = tl.zeros((BLOCK_M,), dtype=tl.int32)
    seq_in = 0
    if HAS_SEQ_IDX:
        seq_m = tl.load(seq_idx_ptr + b * stride_seq_b + t_m * stride_seq_l, mask=mask_m, other=-1)
        prev_t = c * CHUNK_SIZE - 1 if c > 0 else 0
        seq_in = tl.load(seq_idx_ptr + b * stride_seq_b + prev_t * stride_seq_l)

    y_off_acc = tl.zeros((BLOCK_M, BLOCK_P), dtype=tl.float32)
    for k_start in range(0, state_size, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        mask_k = offs_k < state_size
        c_tile = tl.load(
            c_ptr + b * stride_c_b + t_m[:, None] * stride_c_l + g * stride_c_g + offs_k[None, :] * stride_c_n,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        st_tile = tl.load(
            states_in_ptr
            + b * stride_st_b
            + c * stride_st_c
            + h * stride_st_h
            + offs_p[None, :] * stride_st_p
            + offs_k[:, None] * stride_st_n,
            mask=mask_p[None, :] & mask_k[:, None],
            other=0.0,
        ).to(c_tile.dtype)
        y_off_acc += tl.dot(c_tile, st_tile, out_dtype=tl.float32, input_precision=INPUT_PRECISION)

    valid_off = mask_m
    if HAS_SEQ_IDX:
        valid_off = valid_off & (seq_m == seq_in)
    scale_off = tl.where(valid_off, tl.exp(tl.minimum(da_m, 0.0)), 0.0)
    acc = y_off_acc * scale_off[:, None]

    # Causal intra-chunk blocks up to and including diagonal block pid_m.
    m_start = pid_m * BLOCK_M
    for n_start in range(0, m_start + BLOCK_M, BLOCK_N):
        offs_n = n_start + tl.arange(0, BLOCK_N)
        t_n = c * CHUNK_SIZE + offs_n
        mask_n = t_n < seq_len
        cb = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_start in range(0, state_size, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask_k = offs_k < state_size
            c_tile = tl.load(
                c_ptr + b * stride_c_b + t_m[:, None] * stride_c_l + g * stride_c_g + offs_k[None, :] * stride_c_n,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            b_tile = tl.load(
                b_ptr + b * stride_b_b + t_n[:, None] * stride_b_l + g * stride_b_g + offs_k[None, :] * stride_b_n,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            )
            cb += tl.dot(c_tile, tl.trans(b_tile), out_dtype=tl.float32, input_precision=INPUT_PRECISION)

        da_n = tl.load(da_cs_ptr + cs_base + offs_n * stride_cs_q, mask=mask_n, other=0.0)
        dt_n = tl.load(dt_ptr + cs_base + offs_n * stride_cs_q, mask=mask_n, other=0.0)
        valid = (offs_m[:, None] >= offs_n[None, :]) & mask_m[:, None] & mask_n[None, :]
        if HAS_SEQ_IDX:
            seq_n = tl.load(seq_idx_ptr + b * stride_seq_b + t_n * stride_seq_l, mask=mask_n, other=-2)
            valid = valid & (seq_m[:, None] == seq_n[None, :])
        decay = tl.where(valid, tl.exp(tl.where(valid, da_m[:, None] - da_n[None, :], 0.0)), 0.0)
        m_tile = cb * decay * dt_n[None, :]
        x_tile = tl.load(
            x_ptr + b * stride_x_b + t_n[:, None] * stride_x_l + h * stride_x_h + offs_p[None, :] * stride_x_p,
            mask=mask_n[:, None] & mask_p[None, :],
            other=0.0,
        )
        acc += tl.dot(m_tile.to(x_tile.dtype), x_tile, out_dtype=tl.float32, input_precision=INPUT_PRECISION)

    if HAS_D:
        d_val = tl.load(d_ptr + h).to(tl.float32)
        x_m = tl.load(
            x_ptr + b * stride_x_b + t_m[:, None] * stride_x_l + h * stride_x_h + offs_p[None, :] * stride_x_p,
            mask=mask_m[:, None] & mask_p[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += d_val * x_m

    tl.store(
        out_ptr + b * stride_o_b + t_m[:, None] * stride_o_l + h * stride_o_h + offs_p[None, :] * stride_o_p,
        acc,
        mask=mask_m[:, None] & mask_p[None, :],
    )


@triton.jit(do_not_specialize=["seq_len", "n_chunks", "heads_per_group", "head_dim", "state_size"])
def _ssd_bwd_dstates_in_kernel(
    dout_ptr,
    c_ptr,
    da_cs_ptr,
    seq_idx_ptr,
    d_states_in_ptr,
    seq_len,
    n_chunks,
    n_heads,
    heads_per_group,
    head_dim,
    state_size,
    stride_do_b,
    stride_do_l,
    stride_do_h,
    stride_do_p,
    stride_c_b,
    stride_c_l,
    stride_c_g,
    stride_c_n,
    stride_cs_b,
    stride_cs_h,
    stride_cs_c,
    stride_cs_q,
    stride_seq_b,
    stride_seq_l,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_p,
    stride_st_n,
    HAS_SEQ_IDX: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
):
    pid_bch = tl.program_id(0)
    pid_pn = tl.program_id(1)
    n_blocks = tl.cdiv(state_size, BLOCK_N)
    pid_p = pid_pn // n_blocks
    pid_n = pid_pn % n_blocks

    b = pid_bch // (n_chunks * n_heads)
    rem = pid_bch % (n_chunks * n_heads)
    c = rem // n_heads
    h = rem % n_heads
    g = h // heads_per_group

    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_p = offs_p < head_dim
    mask_n = offs_n < state_size

    seq_in = 0
    if HAS_SEQ_IDX:
        prev_t = c * CHUNK_SIZE - 1 if c > 0 else 0
        seq_in = tl.load(seq_idx_ptr + b * stride_seq_b + prev_t * stride_seq_l)

    acc = tl.zeros((BLOCK_P, BLOCK_N), dtype=tl.float32)
    cs_base = b * stride_cs_b + h * stride_cs_h + c * stride_cs_c
    for q_start in range(0, CHUNK_SIZE, BLOCK_K):
        offs_q = q_start + tl.arange(0, BLOCK_K)
        t = c * CHUNK_SIZE + offs_q
        mask_t = t < seq_len
        da_q = tl.load(da_cs_ptr + cs_base + offs_q * stride_cs_q, mask=mask_t, other=0.0)
        valid_q = mask_t
        if HAS_SEQ_IDX:
            seq_q = tl.load(seq_idx_ptr + b * stride_seq_b + t * stride_seq_l, mask=mask_t, other=-1)
            valid_q = valid_q & (seq_q == seq_in)
        scale = tl.where(valid_q, tl.exp(tl.minimum(da_q, 0.0)), 0.0)

        do_tile = tl.load(
            dout_ptr + b * stride_do_b + t[:, None] * stride_do_l + h * stride_do_h + offs_p[None, :] * stride_do_p,
            mask=mask_t[:, None] & mask_p[None, :],
            other=0.0,
        )
        c_tile = tl.load(
            c_ptr + b * stride_c_b + t[:, None] * stride_c_l + g * stride_c_g + offs_n[None, :] * stride_c_n,
            mask=mask_t[:, None] & mask_n[None, :],
            other=0.0,
        )
        do_scaled = (do_tile.to(tl.float32) * scale[:, None]).to(c_tile.dtype)
        acc += tl.dot(tl.trans(do_scaled), c_tile, out_dtype=tl.float32, input_precision=INPUT_PRECISION)

    tl.store(
        d_states_in_ptr
        + b * stride_st_b
        + c * stride_st_c
        + h * stride_st_h
        + offs_p[:, None] * stride_st_p
        + offs_n[None, :] * stride_st_n,
        acc,
        mask=mask_p[:, None] & mask_n[None, :],
    )


@triton.jit(do_not_specialize=["seq_len", "n_chunks", "pn_size"])
def _ssd_state_passing_bwd_kernel(
    states_in_ptr,
    d_states_in_ptr,
    d_final_states_ptr,
    da_cs_ptr,
    seq_idx_ptr,
    d_states_chunk_ptr,
    d_da_pass_ptr,
    d_init_states_ptr,
    seq_len,
    n_chunks,
    n_heads,
    pn_size,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_s,
    stride_cs_b,
    stride_cs_h,
    stride_cs_c,
    stride_cs_q,
    stride_seq_b,
    stride_seq_l,
    stride_fin_b,
    stride_fin_h,
    stride_fin_s,
    stride_init_b,
    stride_init_h,
    stride_init_s,
    stride_dp_b,
    stride_dp_h,
    stride_dp_c,
    stride_dp_k,
    HAS_DFINAL: tl.constexpr,
    HAS_DINIT: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_s = tl.program_id(1)
    b = pid_bh // n_heads
    h = pid_bh % n_heads
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    mask_s = offs_s < pn_size

    if HAS_DFINAL:
        d_state = tl.load(
            d_final_states_ptr + b * stride_fin_b + h * stride_fin_h + offs_s * stride_fin_s, mask=mask_s, other=0.0
        ).to(tl.float32)
    else:
        d_state = tl.zeros((BLOCK_S,), dtype=tl.float32)

    for c_rev in range(0, n_chunks):
        c = n_chunks - 1 - c_rev
        tl.store(
            d_states_chunk_ptr + b * stride_st_b + c * stride_st_c + h * stride_st_h + offs_s * stride_st_s,
            d_state,
            mask=mask_s,
        )
        st_in = tl.load(
            states_in_ptr + b * stride_st_b + c * stride_st_c + h * stride_st_h + offs_s * stride_st_s,
            mask=mask_s,
            other=0.0,
        )
        d_st_in = tl.load(
            d_states_in_ptr + b * stride_st_b + c * stride_st_c + h * stride_st_h + offs_s * stride_st_s,
            mask=mask_s,
            other=0.0,
        )

        last_t = tl.minimum(c * CHUNK_SIZE + CHUNK_SIZE - 1, seq_len - 1)
        last_q = last_t - c * CHUNK_SIZE
        da_last = tl.load(da_cs_ptr + b * stride_cs_b + h * stride_cs_h + c * stride_cs_c + last_q * stride_cs_q)
        scale = tl.exp(tl.minimum(da_last, 0.0))
        if HAS_SEQ_IDX and c > 0:
            prev_t = c * CHUNK_SIZE - 1
            seq_prev = tl.load(seq_idx_ptr + b * stride_seq_b + prev_t * stride_seq_l)
            seq_last = tl.load(seq_idx_ptr + b * stride_seq_b + last_t * stride_seq_l)
            scale = tl.where(seq_prev == seq_last, scale, 0.0)

        d_da_partial = tl.sum(d_state * st_in, axis=0) * scale
        tl.store(
            d_da_pass_ptr + b * stride_dp_b + h * stride_dp_h + c * stride_dp_c + pid_s * stride_dp_k, d_da_partial
        )
        d_state = scale * d_state + d_st_in

    if HAS_DINIT:
        tl.store(
            d_init_states_ptr + b * stride_init_b + h * stride_init_h + offs_s * stride_init_s, d_state, mask=mask_s
        )


@triton.jit(do_not_specialize=["seq_len", "n_chunks", "heads_per_group", "head_dim", "state_size"])
def _ssd_bwd_row_dc_dda_kernel(
    x_ptr,
    b_ptr,
    c_ptr,
    dt_ptr,
    da_cs_ptr,
    states_in_ptr,
    dout_ptr,
    seq_idx_ptr,
    dda_row_ptr,
    dc_heads_ptr,
    seq_len,
    n_chunks,
    n_heads,
    heads_per_group,
    head_dim,
    state_size,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_b_b,
    stride_b_l,
    stride_b_g,
    stride_b_n,
    stride_c_b,
    stride_c_l,
    stride_c_g,
    stride_c_n,
    stride_cs_b,
    stride_cs_h,
    stride_cs_c,
    stride_cs_q,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_p,
    stride_st_n,
    stride_do_b,
    stride_do_l,
    stride_do_h,
    stride_do_p,
    stride_seq_b,
    stride_seq_l,
    stride_dch_b,
    stride_dch_l,
    stride_dch_h,
    stride_dch_n,
    HAS_SEQ_IDX: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_K: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
):
    pid_bch = tl.program_id(0)
    pid_m = tl.program_id(1)
    b = pid_bch // (n_chunks * n_heads)
    rem = pid_bch % (n_chunks * n_heads)
    c = rem // n_heads
    h = rem % n_heads
    g = h // heads_per_group

    m_start = pid_m * BLOCK_M
    offs_m = m_start + tl.arange(0, BLOCK_M)
    t_m = c * CHUNK_SIZE + offs_m
    mask_m = t_m < seq_len
    cs_base = b * stride_cs_b + h * stride_cs_h + c * stride_cs_c
    da_m = tl.load(da_cs_ptr + cs_base + offs_m * stride_cs_q, mask=mask_m, other=0.0)

    seq_m = tl.zeros((BLOCK_M,), dtype=tl.int32)
    seq_in = 0
    if HAS_SEQ_IDX:
        seq_m = tl.load(seq_idx_ptr + b * stride_seq_b + t_m * stride_seq_l, mask=mask_m, other=-1)
        prev_t = c * CHUNK_SIZE - 1 if c > 0 else 0
        seq_in = tl.load(seq_idx_ptr + b * stride_seq_b + prev_t * stride_seq_l)

    valid_in = mask_m & (seq_m == seq_in) if HAS_SEQ_IDX else mask_m
    scale_in = tl.where(valid_in, tl.exp(tl.where(valid_in, da_m, 0.0)), 0.0)

    dda_m = tl.zeros((BLOCK_M,), dtype=tl.float32)

    # First handle dC[m, k] from y_off + update dda_m[m] from y_off.
    for k_start in range(0, state_size, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        mask_k = offs_k < state_size
        dc_off_unscaled = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
        for p_start in range(0, head_dim, BLOCK_P):
            offs_p = p_start + tl.arange(0, BLOCK_P)
            mask_p = offs_p < head_dim
            do_tile = tl.load(
                dout_ptr
                + b * stride_do_b
                + t_m[:, None] * stride_do_l
                + h * stride_do_h
                + offs_p[None, :] * stride_do_p,
                mask=mask_m[:, None] & mask_p[None, :],
                other=0.0,
            )
            st_in = tl.load(
                states_in_ptr
                + b * stride_st_b
                + c * stride_st_c
                + h * stride_st_h
                + offs_p[:, None] * stride_st_p
                + offs_k[None, :] * stride_st_n,
                mask=mask_p[:, None] & mask_k[None, :],
                other=0.0,
            ).to(do_tile.dtype)
            dc_off_unscaled += tl.dot(do_tile, st_in, out_dtype=tl.float32, input_precision=INPUT_PRECISION)
        dc_acc = dc_off_unscaled * scale_in[:, None]
        c_tile = tl.load(
            c_ptr + b * stride_c_b + t_m[:, None] * stride_c_l + g * stride_c_g + offs_k[None, :] * stride_c_n,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        dda_m += tl.sum(dc_acc * c_tile.to(tl.float32), axis=1)
        tl.store(
            dc_heads_ptr
            + b * stride_dch_b
            + t_m[:, None] * stride_dch_l
            + h * stride_dch_h
            + offs_k[None, :] * stride_dch_n,
            dc_acc,
            mask=mask_m[:, None] & mask_k[None, :],
        )

    # Now sweep causal column tiles n_start <= m_start for dC_diag and row-side dda_m.
    for n_start in range(0, m_start + BLOCK_M, BLOCK_N):
        offs_n = n_start + tl.arange(0, BLOCK_N)
        t_n = c * CHUNK_SIZE + offs_n
        mask_n = t_n < seq_len
        da_n = tl.load(da_cs_ptr + cs_base + offs_n * stride_cs_q, mask=mask_n, other=0.0)
        dt_n = tl.load(dt_ptr + cs_base + offs_n * stride_cs_q, mask=mask_n, other=0.0)

        do_xt = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for p_start in range(0, head_dim, BLOCK_P):
            offs_p = p_start + tl.arange(0, BLOCK_P)
            mask_p = offs_p < head_dim
            do_tile = tl.load(
                dout_ptr
                + b * stride_do_b
                + t_m[:, None] * stride_do_l
                + h * stride_do_h
                + offs_p[None, :] * stride_do_p,
                mask=mask_m[:, None] & mask_p[None, :],
                other=0.0,
            )
            x_tile = tl.load(
                x_ptr + b * stride_x_b + t_n[:, None] * stride_x_l + h * stride_x_h + offs_p[None, :] * stride_x_p,
                mask=mask_n[:, None] & mask_p[None, :],
                other=0.0,
            )
            do_xt += tl.dot(do_tile, tl.trans(x_tile), out_dtype=tl.float32, input_precision=INPUT_PRECISION)

        cb = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_start in range(0, state_size, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask_k = offs_k < state_size
            c_tile = tl.load(
                c_ptr + b * stride_c_b + t_m[:, None] * stride_c_l + g * stride_c_g + offs_k[None, :] * stride_c_n,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            b_tile = tl.load(
                b_ptr + b * stride_b_b + t_n[:, None] * stride_b_l + g * stride_b_g + offs_k[None, :] * stride_b_n,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            )
            cb += tl.dot(c_tile, tl.trans(b_tile), out_dtype=tl.float32, input_precision=INPUT_PRECISION)

        valid = (offs_m[:, None] >= offs_n[None, :]) & mask_m[:, None] & mask_n[None, :]
        if HAS_SEQ_IDX:
            seq_n = tl.load(seq_idx_ptr + b * stride_seq_b + t_n * stride_seq_l, mask=mask_n, other=-2)
            valid = valid & (seq_m[:, None] == seq_n[None, :])
        decay = tl.where(valid, tl.exp(tl.where(valid, da_m[:, None] - da_n[None, :], 0.0)), 0.0)
        dcb_tile = do_xt * decay * dt_n[None, :]
        dda_m += tl.sum(dcb_tile * cb, axis=1)

        for k_start in range(0, state_size, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask_k = offs_k < state_size
            b_tile = tl.load(
                b_ptr + b * stride_b_b + t_n[:, None] * stride_b_l + g * stride_b_g + offs_k[None, :] * stride_b_n,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            )
            dc_prev = tl.load(
                dc_heads_ptr
                + b * stride_dch_b
                + t_m[:, None] * stride_dch_l
                + h * stride_dch_h
                + offs_k[None, :] * stride_dch_n,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            dc_prev += tl.dot(dcb_tile.to(b_tile.dtype), b_tile, out_dtype=tl.float32, input_precision=INPUT_PRECISION)
            tl.store(
                dc_heads_ptr
                + b * stride_dch_b
                + t_m[:, None] * stride_dch_l
                + h * stride_dch_h
                + offs_k[None, :] * stride_dch_n,
                dc_prev,
                mask=mask_m[:, None] & mask_k[None, :],
            )

    tl.store(dda_row_ptr + cs_base + offs_m * stride_cs_q, dda_m, mask=mask_m)


@triton.jit(do_not_specialize=["seq_len", "n_chunks", "heads_per_group", "head_dim", "state_size"])
def _ssd_bwd_col_dx_db_ddt_kernel(
    x_ptr,
    b_ptr,
    c_ptr,
    dt_ptr,
    da_cs_ptr,
    dout_ptr,
    d_states_chunk_ptr,
    d_ptr,
    seq_idx_ptr,
    dx_ptr,
    ddt_ptr,
    dda_cs_ptr,
    d_da_st_ptr,
    db_heads_ptr,
    seq_len,
    n_chunks,
    n_heads,
    heads_per_group,
    head_dim,
    state_size,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_b_b,
    stride_b_l,
    stride_b_g,
    stride_b_n,
    stride_c_b,
    stride_c_l,
    stride_c_g,
    stride_c_n,
    stride_cs_b,
    stride_cs_h,
    stride_cs_c,
    stride_cs_q,
    stride_do_b,
    stride_do_l,
    stride_do_h,
    stride_do_p,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_p,
    stride_st_n,
    stride_seq_b,
    stride_seq_l,
    stride_dbh_b,
    stride_dbh_l,
    stride_dbh_h,
    stride_dbh_n,
    stride_dp_b,
    stride_dp_h,
    stride_dp_c,
    stride_dp_k,
    HAS_D: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_K: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
):
    pid_bch = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = pid_bch // (n_chunks * n_heads)
    rem = pid_bch % (n_chunks * n_heads)
    c = rem // n_heads
    h = rem % n_heads
    g = h // heads_per_group

    n_start = pid_n * BLOCK_N
    offs_n = n_start + tl.arange(0, BLOCK_N)
    t_n = c * CHUNK_SIZE + offs_n
    mask_n = t_n < seq_len
    cs_base = b * stride_cs_b + h * stride_cs_h + c * stride_cs_c
    da_n = tl.load(da_cs_ptr + cs_base + offs_n * stride_cs_q, mask=mask_n, other=0.0)
    dt_n = tl.load(dt_ptr + cs_base + offs_n * stride_cs_q, mask=mask_n, other=0.0)

    last_t = tl.minimum(c * CHUNK_SIZE + CHUNK_SIZE - 1, seq_len - 1)
    last_q = last_t - c * CHUNK_SIZE
    da_last = tl.load(da_cs_ptr + cs_base + last_q * stride_cs_q)

    seq_n = tl.zeros((BLOCK_N,), dtype=tl.int32)
    seq_last = 0
    if HAS_SEQ_IDX:
        seq_n = tl.load(seq_idx_ptr + b * stride_seq_b + t_n * stride_seq_l, mask=mask_n, other=-1)
        seq_last = tl.load(seq_idx_ptr + b * stride_seq_b + last_t * stride_seq_l)

    valid_last = mask_n & (seq_n == seq_last) if HAS_SEQ_IDX else mask_n
    scale_last = tl.where(valid_last, tl.exp(tl.where(valid_last, da_last - da_n, 0.0)), 0.0)

    ddt_n = tl.zeros((BLOCK_N,), dtype=tl.float32)
    dda_col = tl.zeros((BLOCK_N,), dtype=tl.float32)

    # Store chunk_state + D contributions to dx and db, then accumulate intra-chunk diag.
    d_val = tl.load(d_ptr + h).to(tl.float32) if HAS_D else 0.0
    dda_st_n = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for p_start in range(0, head_dim, BLOCK_P):
        offs_p = p_start + tl.arange(0, BLOCK_P)
        mask_p = offs_p < head_dim
        dxb_st = tl.zeros((BLOCK_N, BLOCK_P), dtype=tl.float32)
        for k_start in range(0, state_size, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask_k = offs_k < state_size
            b_tile = tl.load(
                b_ptr + b * stride_b_b + t_n[:, None] * stride_b_l + g * stride_b_g + offs_k[None, :] * stride_b_n,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            )
            dst_tile = tl.load(
                d_states_chunk_ptr
                + b * stride_st_b
                + c * stride_st_c
                + h * stride_st_h
                + offs_p[None, :] * stride_st_p
                + offs_k[:, None] * stride_st_n,
                mask=mask_p[None, :] & mask_k[:, None],
                other=0.0,
            ).to(b_tile.dtype)
            dxb_st += tl.dot(b_tile, dst_tile, out_dtype=tl.float32, input_precision=INPUT_PRECISION)

        x_tile = tl.load(
            x_ptr + b * stride_x_b + t_n[:, None] * stride_x_l + h * stride_x_h + offs_p[None, :] * stride_x_p,
            mask=mask_n[:, None] & mask_p[None, :],
            other=0.0,
        ).to(tl.float32)
        dx_acc = dxb_st * (dt_n * scale_last)[:, None]
        ddt_n += tl.sum(dxb_st * x_tile, axis=1) * scale_last
        dda_st_p = tl.sum(dx_acc * x_tile, axis=1)
        dda_col -= dda_st_p
        dda_st_n += dda_st_p
        if HAS_D:
            do_n = tl.load(
                dout_ptr
                + b * stride_do_b
                + t_n[:, None] * stride_do_l
                + h * stride_do_h
                + offs_p[None, :] * stride_do_p,
                mask=mask_n[:, None] & mask_p[None, :],
                other=0.0,
            ).to(tl.float32)
            dx_acc += d_val * do_n

        dx_diag = tl.zeros((BLOCK_N, BLOCK_P), dtype=tl.float32)
        for m_start in range(n_start, CHUNK_SIZE, BLOCK_M):
            offs_m = m_start + tl.arange(0, BLOCK_M)
            t_m = c * CHUNK_SIZE + offs_m
            mask_m = t_m < seq_len
            da_m = tl.load(da_cs_ptr + cs_base + offs_m * stride_cs_q, mask=mask_m, other=0.0)
            bc_t = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
            for k_start in range(0, state_size, BLOCK_K):
                offs_k = k_start + tl.arange(0, BLOCK_K)
                mask_k = offs_k < state_size
                b_tile = tl.load(
                    b_ptr + b * stride_b_b + t_n[:, None] * stride_b_l + g * stride_b_g + offs_k[None, :] * stride_b_n,
                    mask=mask_n[:, None] & mask_k[None, :],
                    other=0.0,
                )
                c_tile = tl.load(
                    c_ptr + b * stride_c_b + t_m[:, None] * stride_c_l + g * stride_c_g + offs_k[None, :] * stride_c_n,
                    mask=mask_m[:, None] & mask_k[None, :],
                    other=0.0,
                )
                bc_t += tl.dot(b_tile, tl.trans(c_tile), out_dtype=tl.float32, input_precision=INPUT_PRECISION)
            valid_t = (offs_m[None, :] >= offs_n[:, None]) & mask_m[None, :] & mask_n[:, None]
            if HAS_SEQ_IDX:
                seq_m = tl.load(seq_idx_ptr + b * stride_seq_b + t_m * stride_seq_l, mask=mask_m, other=-2)
                valid_t = valid_t & (seq_m[None, :] == seq_n[:, None])
            decay_t = tl.where(valid_t, tl.exp(tl.where(valid_t, da_m[None, :] - da_n[:, None], 0.0)), 0.0)
            do_tile = tl.load(
                dout_ptr
                + b * stride_do_b
                + t_m[:, None] * stride_do_l
                + h * stride_do_h
                + offs_p[None, :] * stride_do_p,
                mask=mask_m[:, None] & mask_p[None, :],
                other=0.0,
            )
            m_t = (bc_t * decay_t).to(do_tile.dtype)
            dx_diag += tl.dot(m_t, do_tile, out_dtype=tl.float32, input_precision=INPUT_PRECISION)

        tl.store(
            dx_ptr + b * stride_x_b + t_n[:, None] * stride_x_l + h * stride_x_h + offs_p[None, :] * stride_x_p,
            dx_acc + dx_diag * dt_n[:, None],
            mask=mask_n[:, None] & mask_p[None, :],
        )

    for k_start in range(0, state_size, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        mask_k = offs_k < state_size
        db_acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
        for p_start in range(0, head_dim, BLOCK_P):
            offs_p = p_start + tl.arange(0, BLOCK_P)
            mask_p = offs_p < head_dim
            x_tile = tl.load(
                x_ptr + b * stride_x_b + t_n[:, None] * stride_x_l + h * stride_x_h + offs_p[None, :] * stride_x_p,
                mask=mask_n[:, None] & mask_p[None, :],
                other=0.0,
            )
            x_scaled = (x_tile.to(tl.float32) * (dt_n * scale_last)[:, None]).to(x_tile.dtype)
            dst_tile = tl.load(
                d_states_chunk_ptr
                + b * stride_st_b
                + c * stride_st_c
                + h * stride_st_h
                + offs_p[:, None] * stride_st_p
                + offs_k[None, :] * stride_st_n,
                mask=mask_p[:, None] & mask_k[None, :],
                other=0.0,
            ).to(x_tile.dtype)
            db_acc += tl.dot(x_scaled, dst_tile, out_dtype=tl.float32, input_precision=INPUT_PRECISION)
        tl.store(
            db_heads_ptr
            + b * stride_dbh_b
            + t_n[:, None] * stride_dbh_l
            + h * stride_dbh_h
            + offs_k[None, :] * stride_dbh_n,
            db_acc,
            mask=mask_n[:, None] & mask_k[None, :],
        )

    # Sweep lower triangle row tiles m_start >= n_start for db_diag, ddt_n, dda_col (in [N, M] orientation).
    for m_start in range(n_start, CHUNK_SIZE, BLOCK_M):
        offs_m = m_start + tl.arange(0, BLOCK_M)
        t_m = c * CHUNK_SIZE + offs_m
        mask_m = t_m < seq_len
        da_m = tl.load(da_cs_ptr + cs_base + offs_m * stride_cs_q, mask=mask_m, other=0.0)

        x_dot = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
        for p_start in range(0, head_dim, BLOCK_P):
            offs_p = p_start + tl.arange(0, BLOCK_P)
            mask_p = offs_p < head_dim
            x_tile = tl.load(
                x_ptr + b * stride_x_b + t_n[:, None] * stride_x_l + h * stride_x_h + offs_p[None, :] * stride_x_p,
                mask=mask_n[:, None] & mask_p[None, :],
                other=0.0,
            )
            do_tile = tl.load(
                dout_ptr
                + b * stride_do_b
                + t_m[:, None] * stride_do_l
                + h * stride_do_h
                + offs_p[None, :] * stride_do_p,
                mask=mask_m[:, None] & mask_p[None, :],
                other=0.0,
            )
            x_dot += tl.dot(x_tile, tl.trans(do_tile), out_dtype=tl.float32, input_precision=INPUT_PRECISION)

        bc_t = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
        for k_start in range(0, state_size, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask_k = offs_k < state_size
            b_tile = tl.load(
                b_ptr + b * stride_b_b + t_n[:, None] * stride_b_l + g * stride_b_g + offs_k[None, :] * stride_b_n,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            )
            c_tile = tl.load(
                c_ptr + b * stride_c_b + t_m[:, None] * stride_c_l + g * stride_c_g + offs_k[None, :] * stride_c_n,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            bc_t += tl.dot(b_tile, tl.trans(c_tile), out_dtype=tl.float32, input_precision=INPUT_PRECISION)

        valid_t = (offs_m[None, :] >= offs_n[:, None]) & mask_m[None, :] & mask_n[:, None]
        if HAS_SEQ_IDX:
            seq_m = tl.load(seq_idx_ptr + b * stride_seq_b + t_m * stride_seq_l, mask=mask_m, other=-2)
            valid_t = valid_t & (seq_m[None, :] == seq_n[:, None])
        decay_t = tl.where(valid_t, tl.exp(tl.where(valid_t, da_m[None, :] - da_n[:, None], 0.0)), 0.0)
        p_t = x_dot * decay_t
        pcb_t = p_t * bc_t
        ddt_row = tl.sum(pcb_t, axis=1)
        ddt_n += ddt_row
        dda_col -= ddt_row * dt_n

        for k_start in range(0, state_size, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask_k = offs_k < state_size
            c_tile = tl.load(
                c_ptr + b * stride_c_b + t_m[:, None] * stride_c_l + g * stride_c_g + offs_k[None, :] * stride_c_n,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            db_prev = tl.load(
                db_heads_ptr
                + b * stride_dbh_b
                + t_n[:, None] * stride_dbh_l
                + h * stride_dbh_h
                + offs_k[None, :] * stride_dbh_n,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            )
            db_step = (
                tl.dot(p_t.to(c_tile.dtype), c_tile, out_dtype=tl.float32, input_precision=INPUT_PRECISION)
                * dt_n[:, None]
            )
            tl.store(
                db_heads_ptr
                + b * stride_dbh_b
                + t_n[:, None] * stride_dbh_l
                + h * stride_dbh_h
                + offs_k[None, :] * stride_dbh_n,
                db_prev + db_step,
                mask=mask_n[:, None] & mask_k[None, :],
            )

    dda_prev = tl.load(dda_cs_ptr + cs_base + offs_n * stride_cs_q, mask=mask_n, other=0.0)
    tl.store(dda_cs_ptr + cs_base + offs_n * stride_cs_q, dda_prev + dda_col, mask=mask_n)
    tl.store(ddt_ptr + cs_base + offs_n * stride_cs_q, ddt_n, mask=mask_n)
    tl.store(d_da_st_ptr + cs_base + offs_n * stride_cs_q, tl.where(mask_n, dda_st_n, 0.0), mask=mask_n)


def _pad_chunk_size(chunk_size: int) -> int:
    return max(16, triton.next_power_of_2(chunk_size))


class _SSDChunkScanFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        chunk_size: int,
        D: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        initial_states: torch.Tensor | None,
        dt_softplus: bool,
        dt_limit: tuple[float, float],
        return_final_states: bool,
        seq_idx: torch.Tensor | None,
    ):
        batch, seq_len, n_heads, head_dim = hidden_states.shape
        n_groups, state_size = B.shape[2], B.shape[3]
        heads_per_group = n_heads // n_groups
        n_chunks = (seq_len + chunk_size - 1) // chunk_size

        compute_dtype = (
            hidden_states.dtype if hidden_states.dtype in (torch.bfloat16, torch.float16) else torch.float32
        )
        input_precision = "ieee" if compute_dtype == torch.float32 else "tf32"
        x_c = hidden_states.to(compute_dtype).contiguous()
        b_c = B.to(compute_dtype).contiguous()
        c_c = C.to(compute_dtype).contiguous()
        dt_c = dt.contiguous()
        a_f = A.float().contiguous()
        d_f = D.float().contiguous() if D is not None else None
        bias_f = dt_bias.float().contiguous() if dt_bias is not None else None
        seq_i = seq_idx.to(torch.int32).contiguous() if seq_idx is not None else None

        dt_act = torch.empty((batch, n_heads, n_chunks, chunk_size), device=hidden_states.device, dtype=torch.float32)
        da_cumsum = torch.empty_like(dt_act)

        _ssd_chunk_cumsum_fwd_kernel[(batch * n_chunks, n_heads)](
            dt_c,
            a_f,
            bias_f if bias_f is not None else a_f,
            dt_act,
            da_cumsum,
            seq_len,
            n_chunks,
            dt_c.stride(0),
            dt_c.stride(1),
            dt_c.stride(2),
            dt_act.stride(0),
            dt_act.stride(1),
            dt_act.stride(2),
            dt_act.stride(3),
            HAS_BIAS=bias_f is not None,
            DT_SOFTPLUS=dt_softplus,
            DT_MIN=float(dt_limit[0]),
            DT_MAX=float(dt_limit[1]),
            CHUNK_SIZE=chunk_size,
            num_warps=4,
        )

        states_chunk = torch.empty(
            (batch, n_chunks, n_heads, head_dim, state_size), device=hidden_states.device, dtype=torch.float32
        )
        block_p = min(64, max(16, triton.next_power_of_2(head_dim)))
        block_n = min(64, max(16, triton.next_power_of_2(state_size)))
        block_k = min(64, chunk_size)
        grid_st = (batch * n_chunks * n_heads, triton.cdiv(head_dim, block_p) * triton.cdiv(state_size, block_n))
        _ssd_chunk_state_fwd_kernel[grid_st](
            x_c,
            b_c,
            dt_act,
            da_cumsum,
            seq_i if seq_i is not None else dt_act,
            states_chunk,
            seq_len,
            n_chunks,
            n_heads,
            heads_per_group,
            head_dim,
            state_size,
            x_c.stride(0),
            x_c.stride(1),
            x_c.stride(2),
            x_c.stride(3),
            b_c.stride(0),
            b_c.stride(1),
            b_c.stride(2),
            b_c.stride(3),
            da_cumsum.stride(0),
            da_cumsum.stride(1),
            da_cumsum.stride(2),
            da_cumsum.stride(3),
            seq_i.stride(0) if seq_i is not None else 0,
            seq_i.stride(1) if seq_i is not None else 0,
            states_chunk.stride(0),
            states_chunk.stride(1),
            states_chunk.stride(2),
            states_chunk.stride(3),
            states_chunk.stride(4),
            HAS_SEQ_IDX=seq_i is not None,
            CHUNK_SIZE=chunk_size,
            BLOCK_P=block_p,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            INPUT_PRECISION=input_precision,
            num_warps=4,
        )

        states_in = torch.empty_like(states_chunk)
        final_states = (
            torch.empty((batch, n_heads, head_dim, state_size), device=hidden_states.device, dtype=torch.float32)
            if return_final_states
            else torch.empty(0, device=hidden_states.device, dtype=torch.float32)
        )
        pn_size = head_dim * state_size
        block_s = 256
        init_f = initial_states.float().contiguous() if initial_states is not None else states_chunk
        _ssd_state_passing_fwd_kernel[(batch * n_heads, triton.cdiv(pn_size, block_s))](
            states_chunk,
            da_cumsum,
            seq_i if seq_i is not None else dt_act,
            init_f,
            states_in,
            final_states,
            seq_len,
            n_chunks,
            n_heads,
            pn_size,
            states_chunk.stride(0),
            states_chunk.stride(1),
            states_chunk.stride(2),
            states_chunk.stride(4),
            da_cumsum.stride(0),
            da_cumsum.stride(1),
            da_cumsum.stride(2),
            da_cumsum.stride(3),
            seq_i.stride(0) if seq_i is not None else 0,
            seq_i.stride(1) if seq_i is not None else 0,
            init_f.stride(0),
            init_f.stride(1),
            init_f.stride(3),
            final_states.stride(0) if return_final_states else 0,
            final_states.stride(1) if return_final_states else 0,
            final_states.stride(3) if return_final_states else 0,
            HAS_INIT=initial_states is not None,
            HAS_SEQ_IDX=seq_i is not None,
            RETURN_FINAL=return_final_states,
            CHUNK_SIZE=chunk_size,
            BLOCK_S=block_s,
            num_warps=4,
        )

        out = torch.empty((batch, seq_len, n_heads, head_dim), device=hidden_states.device, dtype=torch.float32)
        block_m = min(64, chunk_size)
        block_n_scan = min(64, chunk_size)
        grid_scan = (batch * n_chunks * n_heads, triton.cdiv(chunk_size, block_m) * triton.cdiv(head_dim, block_p))
        _ssd_chunk_scan_fwd_kernel[grid_scan](
            x_c,
            b_c,
            c_c,
            dt_act,
            da_cumsum,
            states_in,
            d_f if d_f is not None else a_f,
            seq_i if seq_i is not None else dt_act,
            out,
            seq_len,
            n_chunks,
            n_heads,
            heads_per_group,
            head_dim,
            state_size,
            x_c.stride(0),
            x_c.stride(1),
            x_c.stride(2),
            x_c.stride(3),
            b_c.stride(0),
            b_c.stride(1),
            b_c.stride(2),
            b_c.stride(3),
            c_c.stride(0),
            c_c.stride(1),
            c_c.stride(2),
            c_c.stride(3),
            da_cumsum.stride(0),
            da_cumsum.stride(1),
            da_cumsum.stride(2),
            da_cumsum.stride(3),
            states_in.stride(0),
            states_in.stride(1),
            states_in.stride(2),
            states_in.stride(3),
            states_in.stride(4),
            seq_i.stride(0) if seq_i is not None else 0,
            seq_i.stride(1) if seq_i is not None else 0,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            HAS_D=d_f is not None,
            HAS_SEQ_IDX=seq_i is not None,
            CHUNK_SIZE=chunk_size,
            BLOCK_M=block_m,
            BLOCK_N=block_n_scan,
            BLOCK_P=block_p,
            BLOCK_K=min(64, max(16, triton.next_power_of_2(state_size))),
            INPUT_PRECISION=input_precision,
            num_warps=4,
        )

        ctx.save_for_backward(
            x_c,
            dt_c,
            a_f,
            b_c,
            c_c,
            dt_act,
            da_cumsum,
            states_in,
            d_f,
            bias_f,
            seq_i,
        )
        ctx.chunk_size = chunk_size
        ctx.dt_softplus = dt_softplus
        ctx.dt_limit = dt_limit
        ctx.has_init = initial_states is not None
        ctx.return_final_states = return_final_states
        ctx.input_precision = input_precision
        ctx.orig_dtypes = (
            hidden_states.dtype,
            dt.dtype,
            A.dtype,
            B.dtype,
            C.dtype,
            D.dtype if D is not None else None,
            dt_bias.dtype if dt_bias is not None else None,
            initial_states.dtype if initial_states is not None else None,
        )
        return (out, final_states) if return_final_states else out

    @staticmethod
    def backward(ctx, *grad_outputs):
        x_c, dt_c, a_f, b_c, c_c, dt_act, da_cumsum, states_in, d_f, bias_f, seq_i = ctx.saved_tensors
        dout = grad_outputs[0].to(x_c.dtype).contiguous()
        d_final_states = (
            grad_outputs[1].float().contiguous() if ctx.return_final_states and grad_outputs[1] is not None else None
        )

        batch, seq_len, n_heads, head_dim = x_c.shape
        n_groups, state_size = b_c.shape[2], b_c.shape[3]
        heads_per_group = n_heads // n_groups
        chunk_size = ctx.chunk_size
        n_chunks = da_cumsum.shape[2]
        input_precision = ctx.input_precision

        block_p = min(64, max(16, triton.next_power_of_2(head_dim)))
        block_n = min(64, max(16, triton.next_power_of_2(state_size)))
        block_k = min(64, chunk_size)

        d_states_in = torch.empty_like(states_in)
        grid_st = (batch * n_chunks * n_heads, triton.cdiv(head_dim, block_p) * triton.cdiv(state_size, block_n))
        _ssd_bwd_dstates_in_kernel[grid_st](
            dout,
            c_c,
            da_cumsum,
            seq_i if seq_i is not None else dt_act,
            d_states_in,
            seq_len,
            n_chunks,
            n_heads,
            heads_per_group,
            head_dim,
            state_size,
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            dout.stride(3),
            c_c.stride(0),
            c_c.stride(1),
            c_c.stride(2),
            c_c.stride(3),
            da_cumsum.stride(0),
            da_cumsum.stride(1),
            da_cumsum.stride(2),
            da_cumsum.stride(3),
            seq_i.stride(0) if seq_i is not None else 0,
            seq_i.stride(1) if seq_i is not None else 0,
            d_states_in.stride(0),
            d_states_in.stride(1),
            d_states_in.stride(2),
            d_states_in.stride(3),
            d_states_in.stride(4),
            HAS_SEQ_IDX=seq_i is not None,
            CHUNK_SIZE=chunk_size,
            BLOCK_P=block_p,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            INPUT_PRECISION=input_precision,
            num_warps=4,
        )

        pn_size = head_dim * state_size
        block_s = 256
        s_blocks = triton.cdiv(pn_size, block_s)
        d_states_chunk = torch.empty_like(states_in)
        d_da_pass = torch.empty((batch, n_heads, n_chunks, s_blocks), device=x_c.device, dtype=torch.float32)
        d_init_states = (
            torch.empty((batch, n_heads, head_dim, state_size), device=x_c.device, dtype=torch.float32)
            if ctx.has_init
            else torch.empty(0, device=x_c.device, dtype=torch.float32)
        )
        dfin_arg = d_final_states if d_final_states is not None else states_in
        _ssd_state_passing_bwd_kernel[(batch * n_heads, s_blocks)](
            states_in,
            d_states_in,
            dfin_arg,
            da_cumsum,
            seq_i if seq_i is not None else dt_act,
            d_states_chunk,
            d_da_pass,
            d_init_states,
            seq_len,
            n_chunks,
            n_heads,
            pn_size,
            states_in.stride(0),
            states_in.stride(1),
            states_in.stride(2),
            states_in.stride(4),
            da_cumsum.stride(0),
            da_cumsum.stride(1),
            da_cumsum.stride(2),
            da_cumsum.stride(3),
            seq_i.stride(0) if seq_i is not None else 0,
            seq_i.stride(1) if seq_i is not None else 0,
            dfin_arg.stride(0),
            dfin_arg.stride(1),
            dfin_arg.stride(3),
            d_init_states.stride(0) if ctx.has_init else 0,
            d_init_states.stride(1) if ctx.has_init else 0,
            d_init_states.stride(3) if ctx.has_init else 0,
            d_da_pass.stride(0),
            d_da_pass.stride(1),
            d_da_pass.stride(2),
            d_da_pass.stride(3),
            HAS_DFINAL=d_final_states is not None,
            HAS_DINIT=ctx.has_init,
            HAS_SEQ_IDX=seq_i is not None,
            CHUNK_SIZE=chunk_size,
            BLOCK_S=block_s,
            num_warps=4,
        )

        dx = torch.empty((batch, seq_len, n_heads, head_dim), device=x_c.device, dtype=torch.float32)
        ddt_cs = torch.empty_like(dt_act)
        dda_cs = torch.empty_like(da_cumsum)
        dc_heads = torch.empty((batch, seq_len, n_heads, state_size), device=x_c.device, dtype=torch.float32)
        db_heads = torch.empty((batch, seq_len, n_heads, state_size), device=x_c.device, dtype=torch.float32)

        block_m = min(64, chunk_size)
        block_n_q = min(64, chunk_size)
        block_k_state = min(64, max(16, triton.next_power_of_2(state_size)))
        m_tiles = triton.cdiv(chunk_size, block_m)
        n_tiles = triton.cdiv(chunk_size, block_n_q)
        d_da_st = torch.zeros_like(da_cumsum)

        _ssd_bwd_row_dc_dda_kernel[(batch * n_chunks * n_heads, m_tiles)](
            x_c,
            b_c,
            c_c,
            dt_act,
            da_cumsum,
            states_in,
            dout,
            seq_i if seq_i is not None else dt_act,
            dda_cs,
            dc_heads,
            seq_len,
            n_chunks,
            n_heads,
            heads_per_group,
            head_dim,
            state_size,
            x_c.stride(0),
            x_c.stride(1),
            x_c.stride(2),
            x_c.stride(3),
            b_c.stride(0),
            b_c.stride(1),
            b_c.stride(2),
            b_c.stride(3),
            c_c.stride(0),
            c_c.stride(1),
            c_c.stride(2),
            c_c.stride(3),
            da_cumsum.stride(0),
            da_cumsum.stride(1),
            da_cumsum.stride(2),
            da_cumsum.stride(3),
            states_in.stride(0),
            states_in.stride(1),
            states_in.stride(2),
            states_in.stride(3),
            states_in.stride(4),
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            dout.stride(3),
            seq_i.stride(0) if seq_i is not None else 0,
            seq_i.stride(1) if seq_i is not None else 0,
            dc_heads.stride(0),
            dc_heads.stride(1),
            dc_heads.stride(2),
            dc_heads.stride(3),
            HAS_SEQ_IDX=seq_i is not None,
            CHUNK_SIZE=chunk_size,
            BLOCK_M=block_m,
            BLOCK_N=block_n_q,
            BLOCK_P=block_p,
            BLOCK_K=block_k_state,
            INPUT_PRECISION=input_precision,
            num_warps=4,
        )

        _ssd_bwd_col_dx_db_ddt_kernel[(batch * n_chunks * n_heads, n_tiles)](
            x_c,
            b_c,
            c_c,
            dt_act,
            da_cumsum,
            dout,
            d_states_chunk,
            d_f if d_f is not None else a_f,
            seq_i if seq_i is not None else dt_act,
            dx,
            ddt_cs,
            dda_cs,
            d_da_st,
            db_heads,
            seq_len,
            n_chunks,
            n_heads,
            heads_per_group,
            head_dim,
            state_size,
            x_c.stride(0),
            x_c.stride(1),
            x_c.stride(2),
            x_c.stride(3),
            b_c.stride(0),
            b_c.stride(1),
            b_c.stride(2),
            b_c.stride(3),
            c_c.stride(0),
            c_c.stride(1),
            c_c.stride(2),
            c_c.stride(3),
            da_cumsum.stride(0),
            da_cumsum.stride(1),
            da_cumsum.stride(2),
            da_cumsum.stride(3),
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            dout.stride(3),
            d_states_chunk.stride(0),
            d_states_chunk.stride(1),
            d_states_chunk.stride(2),
            d_states_chunk.stride(3),
            d_states_chunk.stride(4),
            seq_i.stride(0) if seq_i is not None else 0,
            seq_i.stride(1) if seq_i is not None else 0,
            db_heads.stride(0),
            db_heads.stride(1),
            db_heads.stride(2),
            db_heads.stride(3),
            d_da_st.stride(0),
            d_da_st.stride(1),
            d_da_st.stride(2),
            d_da_st.stride(3),
            HAS_D=d_f is not None,
            HAS_SEQ_IDX=seq_i is not None,
            CHUNK_SIZE=chunk_size,
            BLOCK_M=block_m,
            BLOCK_N=block_n_q,
            BLOCK_P=block_p,
            BLOCK_K=block_k_state,
            INPUT_PRECISION=input_precision,
            num_warps=4,
        )

        # Add state-passing + chunk-state d_da_last to the last valid token of each chunk, then reverse-cumsum within each chunk.
        d_da_last_total = d_da_pass.sum(dim=-1) + d_da_st.sum(dim=-1)  # [B, H, C]
        last_qs = torch.full((n_chunks,), chunk_size - 1, device=x_c.device, dtype=torch.long)
        last_qs[-1] = (seq_len - 1) % chunk_size
        dda_cs[:, :, torch.arange(n_chunks, device=x_c.device), last_qs] += d_da_last_total
        d_da = torch.flip(torch.cumsum(torch.flip(dda_cs, dims=(-1,)), dim=-1), dims=(-1,))

        ddt_act = ddt_cs + d_da * a_f[None, :, None, None]
        d_a = (d_da * dt_act).sum(dim=(0, 2, 3))

        ddt_flat = ddt_act.permute(0, 2, 3, 1).reshape(batch, n_chunks * chunk_size, n_heads)[:, :seq_len]
        dt_pre = dt_c.float() + (bias_f[None, None, :] if bias_f is not None else 0.0)
        dt_pre_act = torch.nn.functional.softplus(dt_pre) if ctx.dt_softplus else dt_pre
        lo, hi = ctx.dt_limit
        in_range = (dt_pre_act >= lo) & (dt_pre_act <= hi)
        ddt_pre = torch.where(in_range, ddt_flat, 0.0)
        if ctx.dt_softplus:
            ddt_pre = ddt_pre * torch.sigmoid(dt_pre)

        d_bias = ddt_pre.sum(dim=(0, 1)) if bias_f is not None else None
        d_d = (dout.float() * x_c.float()).sum(dim=(0, 1, 3)) if d_f is not None else None
        d_b = db_heads.view(batch, seq_len, n_groups, heads_per_group, state_size).sum(dim=3)
        d_c = dc_heads.view(batch, seq_len, n_groups, heads_per_group, state_size).sum(dim=3)

        dt_x, dt_dt, dt_a, dt_b, dt_c_orig, dt_d, dt_bias_orig, dt_init = ctx.orig_dtypes
        return (
            dx.to(dt_x),
            ddt_pre.to(dt_dt),
            d_a.to(dt_a),
            d_b.to(dt_b),
            d_c.to(dt_c_orig),
            None,
            d_d.to(dt_d) if d_d is not None else None,
            d_bias.to(dt_bias_orig) if d_bias is not None else None,
            d_init_states.to(dt_init) if ctx.has_init else None,
            None,
            None,
            None,
            None,
        )


def ssd_chunk_scan(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    return_final_states: bool = False,
    seq_idx: torch.Tensor | None = None,
):
    """Fused Triton Mamba-2 SSD chunk scan supporting optional ``seq_idx`` document boundaries."""
    return _SSDChunkScanFunction.apply(
        hidden_states,
        dt,
        A,
        B,
        C,
        chunk_size,
        D,
        dt_bias,
        initial_states,
        dt_softplus,
        dt_limit,
        return_final_states,
        seq_idx,
    )
