"""Triton kernels for MuseGlimmer: centered `(1 + w)` RMSNorm (optionally fused with residual add), contiguous `[B, S, H, D]` rotary embedding, and sigmoid-gated attention output multiplication."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_NORM_SINGLE_PASS_MAX = 8192
_NORM_LOOP_BLOCK = 512
_WEIGHT_GRAD_ROWS = 4096
_ELEM_BLOCK = 1024


def _norm_launch_cfg(hidden: int) -> tuple[int, bool, int]:
    if hidden <= _NORM_SINGLE_PASS_MAX:
        block = triton.next_power_of_2(hidden)
        return block, True, 8 if block >= 4096 else 4
    return _NORM_LOOP_BLOCK, False, 4


def _is_triton_ready(*tensors: torch.Tensor) -> bool:
    device = tensors[0].device
    if device.type != "cuda":
        return False
    return all(t.device == device and t.dtype in _SUPPORTED_DTYPES for t in tensors)


@triton.jit
def _centered_norm_fwd_kernel(
    x_ptr,
    weight_ptr,
    residual_ptr,
    out_ptr,
    rstd_ptr,
    hidden,
    eps,
    HAS_RESIDUAL: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    base = row * hidden
    out_dtype = out_ptr.dtype.element_ty
    if SINGLE_PASS:
        cols = tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) / hidden + eps)
        tl.store(rstd_ptr + row, rstd)
        weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
        normed = ((x * rstd) * (1.0 + weight)).to(out_dtype)
        if HAS_RESIDUAL:
            res = tl.load(residual_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            out = (res + normed.to(tl.float32)).to(out_dtype)
        else:
            out = normed
        tl.store(out_ptr + base + cols, out, mask=in_col)
    else:
        squares = tl.zeros((BLOCK,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            x = tl.load(x_ptr + base + cols, mask=cols < hidden, other=0.0).to(tl.float32)
            squares += x * x
        rstd = tl.rsqrt(tl.sum(squares, axis=0) / hidden + eps)
        tl.store(rstd_ptr + row, rstd)
        for start in range(0, hidden, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < hidden
            x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
            normed = ((x * rstd) * (1.0 + weight)).to(out_dtype)
            if HAS_RESIDUAL:
                res = tl.load(residual_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
                out = (res + normed.to(tl.float32)).to(out_dtype)
            else:
                out = normed
            tl.store(out_ptr + base + cols, out, mask=in_col)


@triton.jit
def _centered_norm_bwd_kernel(
    grad_ptr, x_ptr, weight_ptr, rstd_ptr, dx_ptr, hidden, SINGLE_PASS: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    base = row * hidden
    rstd = tl.load(rstd_ptr + row)
    dx_dtype = dx_ptr.dtype.element_ty
    if SINGLE_PASS:
        cols = tl.arange(0, BLOCK)
        in_col = cols < hidden
        grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
        gw = grad * (1.0 + weight)
        coefficient = rstd * rstd * rstd * tl.sum(gw * x, axis=0) / hidden
        dx = gw * rstd - x * coefficient
        tl.store(dx_ptr + base + cols, dx.to(dx_dtype), mask=in_col)
    else:
        dot = tl.zeros((BLOCK,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < hidden
            grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
            dot += grad * (1.0 + weight) * x
        coefficient = rstd * rstd * rstd * tl.sum(dot, axis=0) / hidden
        for start in range(0, hidden, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < hidden
            grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
            dx = grad * (1.0 + weight) * rstd - x * coefficient
            tl.store(dx_ptr + base + cols, dx.to(dx_dtype), mask=in_col)


class _CenteredRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float, residual: torch.Tensor | None) -> torch.Tensor:
        hidden = x.shape[-1]
        x_2d = x.contiguous().view(-1, hidden)
        weight_1d = weight.contiguous().view(hidden)
        has_residual = residual is not None
        res_2d = residual.contiguous().view(-1, hidden) if has_residual else x_2d
        out_2d = torch.empty_like(x_2d)
        rstd = torch.empty(x_2d.shape[0], device=x.device, dtype=torch.float32)
        block, single_pass, num_warps = _norm_launch_cfg(hidden)
        _centered_norm_fwd_kernel[(x_2d.shape[0],)](
            x_2d,
            weight_1d,
            res_2d,
            out_2d,
            rstd,
            hidden,
            eps,
            HAS_RESIDUAL=has_residual,
            SINGLE_PASS=single_pass,
            BLOCK=block,
            num_warps=num_warps,
        )
        ctx.save_for_backward(x_2d, weight_1d, rstd)
        ctx.input_shape = x.shape
        ctx.has_residual = has_residual
        return out_2d.view(x.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, weight_1d, rstd = ctx.saved_tensors
        hidden = x_2d.shape[-1]
        grad_2d = grad_out.contiguous().view(-1, hidden)
        dx_2d = torch.empty_like(x_2d)
        block, single_pass, num_warps = _norm_launch_cfg(hidden)
        _centered_norm_bwd_kernel[(x_2d.shape[0],)](
            grad_2d,
            x_2d,
            weight_1d,
            rstd,
            dx_2d,
            hidden,
            SINGLE_PASS=single_pass,
            BLOCK=block,
            num_warps=num_warps,
        )
        dweight = None
        if ctx.needs_input_grad[1]:
            acc = torch.zeros(hidden, device=x_2d.device, dtype=torch.float32)
            for start in range(0, x_2d.shape[0], _WEIGHT_GRAD_ROWS):
                stop = start + _WEIGHT_GRAD_ROWS
                normalized = x_2d[start:stop].float() * rstd[start:stop, None]
                acc += (grad_2d[start:stop].float() * normalized).sum(0)
            dweight = acc.to(weight_1d.dtype).view(weight_1d.shape)
        dresidual = grad_out if ctx.has_residual and ctx.needs_input_grad[3] else None
        return dx_2d.view(ctx.input_shape), dweight, None, dresidual


def centered_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, residual: torch.Tensor | None = None
) -> torch.Tensor:
    """`(residual +) (x * rsqrt(mean(x^2) + eps) * (1 + weight))` in fp32, returned in `x.dtype`."""
    if (
        _is_triton_ready(x, weight)
        and x.numel() > 0
        and (residual is None or (_is_triton_ready(x, residual) and residual.shape == x.shape))
    ):
        return _CenteredRMSNorm.apply(x, weight, eps, residual)
    normed = F.rms_norm(x.float(), (x.shape[-1],), 1.0 + weight.float(), eps).type_as(x)
    return normed if residual is None else residual + normed


@triton.jit
def _sigmoid_gate_mul_fwd_kernel(x_ptr, gate_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    dtype = out_ptr.dtype.element_ty
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(gate).to(dtype).to(tl.float32)
    tl.store(out_ptr + offsets, (x * sig).to(dtype), mask=mask)


@triton.jit
def _sigmoid_gate_mul_bwd_kernel(grad_ptr, x_ptr, gate_ptr, dx_ptr, dgate_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    dtype = dx_ptr.dtype.element_ty
    grad = tl.load(grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(gate).to(dtype).to(tl.float32)
    tl.store(dx_ptr + offsets, (grad * sig).to(dtype), mask=mask)
    dgate = grad * x * sig * (1.0 - sig)
    tl.store(dgate_ptr + offsets, dgate.to(dtype), mask=mask)


class _SigmoidGateMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        x_flat = x.contiguous()
        gate_flat = gate.contiguous()
        out = torch.empty_like(x_flat)
        numel = x_flat.numel()
        _sigmoid_gate_mul_fwd_kernel[(triton.cdiv(numel, _ELEM_BLOCK),)](
            x_flat, gate_flat, out, numel, BLOCK=_ELEM_BLOCK
        )
        ctx.save_for_backward(x_flat, gate_flat)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_flat, gate_flat = ctx.saved_tensors
        grad_flat = grad_out.contiguous()
        dx = torch.empty_like(x_flat)
        dgate = torch.empty_like(gate_flat)
        numel = x_flat.numel()
        _sigmoid_gate_mul_bwd_kernel[(triton.cdiv(numel, _ELEM_BLOCK),)](
            grad_flat, x_flat, gate_flat, dx, dgate, numel, BLOCK=_ELEM_BLOCK
        )
        return dx, dgate


def sigmoid_gate_mul(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """`x * torch.sigmoid(gate)` fused in one read+write pass without storing `sigmoid(gate)` for backward."""
    if _is_triton_ready(x, gate) and x.dtype == gate.dtype and x.shape == gate.shape and x.numel() > 0:
        return _SigmoidGateMul.apply(x, gate)
    return x * torch.sigmoid(gate)


@triton.jit
def _bshd_rope_kernel(
    q_in_ptr,
    k_in_ptr,
    q_out_ptr,
    k_out_ptr,
    cos_ptr,
    sin_ptr,
    seq_len,
    COS_BROADCAST: tl.constexpr,
    n_qh: tl.constexpr,
    n_kh: tl.constexpr,
    half_dim: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head_dim = 2 * half_dim
    cos_token = (token % seq_len) if COS_BROADCAST else token
    cols = tl.arange(0, BLOCK_HALF)
    mask = cols < half_dim
    cos = tl.load(cos_ptr + cos_token * head_dim + cols, mask=mask, other=0.0).to(tl.float32)
    sin = tl.load(sin_ptr + cos_token * head_dim + cols, mask=mask, other=0.0).to(tl.float32)
    if BACKWARD:
        sin = -sin
    q_dtype = q_out_ptr.dtype.element_ty
    q_token_base = token * n_qh * head_dim
    for h in range(n_qh):
        base = q_token_base + h * head_dim
        x1 = tl.load(q_in_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(q_in_ptr + base + half_dim + cols, mask=mask, other=0.0).to(tl.float32)
        y1 = x1 * cos - x2 * sin
        y2 = x2 * cos + x1 * sin
        tl.store(q_out_ptr + base + cols, y1.to(q_dtype), mask=mask)
        tl.store(q_out_ptr + base + half_dim + cols, y2.to(q_dtype), mask=mask)
    k_dtype = k_out_ptr.dtype.element_ty
    k_token_base = token * n_kh * head_dim
    for h in range(n_kh):
        base = k_token_base + h * head_dim
        x1 = tl.load(k_in_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(k_in_ptr + base + half_dim + cols, mask=mask, other=0.0).to(tl.float32)
        y1 = x1 * cos - x2 * sin
        y2 = x2 * cos + x1 * sin
        tl.store(k_out_ptr + base + cols, y1.to(k_dtype), mask=mask)
        tl.store(k_out_ptr + base + half_dim + cols, y2.to(k_dtype), mask=mask)


class _BshdRotaryPosEmb(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        q = q.contiguous()
        k = k.contiguous()
        cos = cos.contiguous()
        sin = sin.contiguous()
        q_out = torch.empty_like(q)
        k_out = torch.empty_like(k)
        batch, seq_len, n_qh, head_dim = q.shape
        n_kh = k.shape[2]
        half_dim = head_dim // 2
        cos_broadcast = cos.shape[0] == 1 and batch > 1
        _bshd_rope_kernel[(batch * seq_len,)](
            q,
            k,
            q_out,
            k_out,
            cos,
            sin,
            seq_len,
            COS_BROADCAST=cos_broadcast,
            n_qh=n_qh,
            n_kh=n_kh,
            half_dim=half_dim,
            BLOCK_HALF=triton.next_power_of_2(half_dim),
            BACKWARD=False,
        )
        ctx.save_for_backward(cos, sin)
        ctx.cos_broadcast = cos_broadcast
        return q_out, k_out

    @staticmethod
    @once_differentiable
    def backward(ctx, dq: torch.Tensor, dk: torch.Tensor):
        cos, sin = ctx.saved_tensors
        dq = dq.contiguous()
        dk = dk.contiguous()
        dq_out = torch.empty_like(dq)
        dk_out = torch.empty_like(dk)
        batch, seq_len, n_qh, head_dim = dq.shape
        n_kh = dk.shape[2]
        half_dim = head_dim // 2
        _bshd_rope_kernel[(batch * seq_len,)](
            dq,
            dk,
            dq_out,
            dk_out,
            cos,
            sin,
            seq_len,
            COS_BROADCAST=ctx.cos_broadcast,
            n_qh=n_qh,
            n_kh=n_kh,
            half_dim=half_dim,
            BLOCK_HALF=triton.next_power_of_2(half_dim),
            BACKWARD=True,
        )
        return dq_out, dk_out, None, None


def bshd_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotary embedding directly in `[batch, seq, heads, head_dim]` layout without head/seq transposes."""
    if (
        _is_triton_ready(q, k, cos, sin)
        and not cos.requires_grad
        and not sin.requires_grad
        and q.dim() == 4
        and k.dim() == 4
        and q.shape[:2] == k.shape[:2]
        and q.shape[3] == k.shape[3]
        and q.shape[3] % 2 == 0
        and cos.shape == sin.shape
        and cos.dim() == 3
        and cos.shape[0] in (1, q.shape[0])
        and cos.shape[1] == q.shape[1]
        and cos.shape[2] == q.shape[3]
        and q.shape[0] * q.shape[1] > 0
    ):
        return _BshdRotaryPosEmb.apply(q, k, cos, sin)
    cos_u = cos.unsqueeze(2)
    sin_u = sin.unsqueeze(2)
    half = q.shape[-1] // 2
    q1, q2 = q[..., :half], q[..., half:]
    k1, k2 = k[..., :half], k[..., half:]
    q_rot = torch.cat(
        (q1 * cos_u[..., :half] - q2 * sin_u[..., :half], q2 * cos_u[..., half:] + q1 * sin_u[..., half:]), dim=-1
    )
    k_rot = torch.cat(
        (k1 * cos_u[..., :half] - k2 * sin_u[..., :half], k2 * cos_u[..., half:] + k1 * sin_u[..., half:]), dim=-1
    )
    return q_rot, k_rot
