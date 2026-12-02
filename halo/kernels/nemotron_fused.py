"""Fused Triton kernels for Nemotron-H: per-group ``NemotronHRMSNormGated`` and ``relu2`` activation."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.fused_glu import _computes_exactly

_NEMOTRON_FUSED_ENABLED = env_flag("HALO_NEMOTRON_FUSED", True)

_DTYPE_ALIGN_BYTES = 16


def is_relu2_activation(act_fn: object) -> bool:
    """Bit-for-bit probe against ``F.relu(x).square()`` so mock/custom activations keep eager dispatch."""
    return _computes_exactly(act_fn, lambda x: torch.nn.functional.relu(x).square(), "relu2")


def _as_2d_with_row_stride(t: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Flatten leading dimensions into rows while preserving a uniform inner-row stride when possible."""
    last_dim = t.shape[-1]
    if t.ndim == 2:
        return (t, t.stride(0)) if t.stride(1) == 1 else (t.contiguous(), last_dim)
    if t.ndim == 1:
        v = t.unsqueeze(0)
        return (v, last_dim) if t.stride(0) == 1 else (v.contiguous(), last_dim)
    stride_row = t.stride(-2)
    if t.stride(-1) == 1:
        expected = t.shape[-2] * stride_row
        uniform = True
        for i in range(t.ndim - 3, -1, -1):
            if t.stride(i) != expected:
                uniform = False
                break
            expected *= t.shape[i]
        if uniform:
            n_rows = t.numel() // last_dim
            return t.as_strided((n_rows, last_dim), (stride_row, 1)), stride_row
    c = t.contiguous()
    return c.view(-1, last_dim), last_dim


@triton.jit(do_not_specialize=["n_rows", "stride_x_row", "stride_g_row", "stride_y_row"])
def _group_rmsnorm_gated_fwd_kernel(
    x_ptr,
    w_ptr,
    g_ptr,
    y_ptr,
    rstd_ptr,
    n_rows,
    n_groups,
    group_size,
    eps,
    stride_x_row,
    stride_g_row,
    stride_y_row,
    HAS_GATE: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    pid_r = tl.program_id(0).to(tl.int64)
    pid_g = tl.program_id(1).to(tl.int64)

    cols = tl.arange(0, BLOCK_G)
    mask = cols < group_size
    g_col_off = pid_g * group_size + cols

    x = tl.load(x_ptr + pid_r * stride_x_row + g_col_off, mask=mask, other=0.0).to(tl.float32)
    if HAS_GATE:
        g = tl.load(g_ptr + pid_r * stride_g_row + g_col_off, mask=mask, other=0.0).to(tl.float32)
        x = x * (g * tl.sigmoid(g))

    var = tl.sum(x * x, axis=0) / group_size
    rstd = tl.rsqrt(var + eps)
    tl.store(rstd_ptr + pid_r * n_groups + pid_g, rstd)

    # Upstream casts normalized hidden_states back to input_dtype before multiplying self.weight.
    x_hat_cast = (x * rstd).to(x_ptr.dtype.element_ty)
    w = tl.load(w_ptr + g_col_off, mask=mask, other=0.0)
    out = x_hat_cast.to(tl.float32) * w.to(tl.float32)
    tl.store(y_ptr + pid_r * stride_y_row + g_col_off, out.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "n_row_chunks", "chunk_rows", "stride_x_row", "stride_g_row", "stride_dy_row"])
def _group_rmsnorm_gated_bwd_kernel(
    x_ptr,
    w_ptr,
    g_ptr,
    dy_ptr,
    rstd_ptr,
    dx_ptr,
    dg_ptr,
    dw_partial_ptr,
    n_rows,
    n_groups,
    group_size,
    hidden_size,
    n_row_chunks,
    chunk_rows,
    stride_x_row,
    stride_g_row,
    stride_dy_row,
    stride_dx_row,
    stride_dg_row,
    HAS_GATE: tl.constexpr,
    HAS_DX: tl.constexpr,
    HAS_DG: tl.constexpr,
    HAS_DW: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    pid_rc = tl.program_id(0).to(tl.int64)
    pid_g = tl.program_id(1).to(tl.int64)

    cols = tl.arange(0, BLOCK_G)
    mask = cols < group_size
    g_col_off = pid_g * group_size + cols

    w = tl.load(w_ptr + g_col_off, mask=mask, other=0.0).to(tl.float32)
    if HAS_DW:
        dw_acc = tl.zeros([BLOCK_G], dtype=tl.float32)

    r_start = pid_rc * chunk_rows
    r_end = tl.minimum(r_start + chunk_rows, n_rows)

    for r in range(r_start, r_end):
        r64 = r.to(tl.int64)
        x = tl.load(x_ptr + r64 * stride_x_row + g_col_off, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + r64 * stride_dy_row + g_col_off, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + r64 * n_groups + pid_g)

        if HAS_GATE:
            g = tl.load(g_ptr + r64 * stride_g_row + g_col_off, mask=mask, other=0.0).to(tl.float32)
            sig_g = tl.sigmoid(g)
            silu_g = g * sig_g
            u = x * silu_g
        else:
            sig_g = 0.0
            silu_g = 0.0
            g = 0.0
            u = x

        x_hat = u * rstd
        if HAS_DW:
            dw_acc += dy * x_hat

        m = dy * w
        c = tl.sum(m * x_hat, axis=0) / group_size
        du = rstd * (m - c * x_hat)

        if HAS_GATE:
            if HAS_DX:
                dx = du * silu_g
                tl.store(dx_ptr + r64 * stride_dx_row + g_col_off, dx.to(dx_ptr.dtype.element_ty), mask=mask)
            if HAS_DG:
                dsilu = sig_g * (1.0 + g * (1.0 - sig_g))
                dg = du * x * dsilu
                tl.store(dg_ptr + r64 * stride_dg_row + g_col_off, dg.to(dg_ptr.dtype.element_ty), mask=mask)
        elif HAS_DX:
            tl.store(dx_ptr + r64 * stride_dx_row + g_col_off, du.to(dx_ptr.dtype.element_ty), mask=mask)

    if HAS_DW:
        tl.store(dw_partial_ptr + pid_rc * hidden_size + g_col_off, dw_acc, mask=mask)


class _FusedGroupRMSNormGated(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, gate: torch.Tensor | None, group_size: int, eps: float):
        orig_shape = x.shape
        hidden_size = orig_shape[-1]
        n_groups = hidden_size // group_size
        x_2d, stride_x = _as_2d_with_row_stride(x)
        n_rows = x_2d.shape[0]
        out_dtype = torch.promote_types(x.dtype, weight.dtype)

        if n_rows == 0:
            ctx.save_for_backward(x, weight, gate, torch.empty((0, n_groups), device=x.device, dtype=torch.float32))
            ctx.group_size = group_size
            ctx.eps = eps
            ctx.orig_shape = orig_shape
            return torch.empty(orig_shape, device=x.device, dtype=out_dtype)

        if gate is not None:
            g_2d, stride_g = _as_2d_with_row_stride(gate)
            has_gate = True
        else:
            g_2d = x_2d
            stride_g = stride_x
            has_gate = False

        y_2d = torch.empty((n_rows, hidden_size), device=x.device, dtype=out_dtype)
        rstd = torch.empty((n_rows, n_groups), device=x.device, dtype=torch.float32)

        block_g = triton.next_power_of_2(group_size)
        num_warps = 4 if block_g <= 512 else 8
        _group_rmsnorm_gated_fwd_kernel[(n_rows, n_groups)](
            x_2d,
            weight,
            g_2d,
            y_2d,
            rstd,
            n_rows,
            n_groups,
            group_size,
            eps,
            stride_x,
            stride_g,
            hidden_size,
            HAS_GATE=has_gate,
            BLOCK_G=block_g,
            num_warps=num_warps,
        )

        # Save the original strided tensors directly so split views incur zero extra copy.
        ctx.save_for_backward(x, weight, gate, rstd)
        ctx.group_size = group_size
        ctx.eps = eps
        ctx.orig_shape = orig_shape
        return y_2d.view(*orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, weight, gate, rstd = ctx.saved_tensors
        group_size = ctx.group_size
        hidden_size = ctx.orig_shape[-1]
        n_groups = hidden_size // group_size
        has_gate = gate is not None
        has_dx = ctx.needs_input_grad[0]
        has_dw = ctx.needs_input_grad[1]
        has_dg = has_gate and ctx.needs_input_grad[2]

        x_2d, stride_x = _as_2d_with_row_stride(x)
        n_rows = x_2d.shape[0]
        if n_rows == 0:
            return (
                torch.empty_like(x) if has_dx else None,
                torch.zeros_like(weight) if has_dw else None,
                torch.empty_like(gate) if has_dg else None,
                None,
                None,
            )

        dy_2d, stride_dy = _as_2d_with_row_stride(dy)
        if has_gate:
            g_2d, stride_g = _as_2d_with_row_stride(gate)
        else:
            g_2d, stride_g = x_2d, stride_x

        dx_2d = torch.empty((n_rows, hidden_size), device=x.device, dtype=x.dtype) if has_dx else x_2d
        dg_2d = torch.empty((n_rows, hidden_size), device=x.device, dtype=gate.dtype) if has_dg else x_2d

        if has_dw:
            n_row_chunks = min(64, max(1, (n_rows + 31) // 32))
            chunk_rows = (n_rows + n_row_chunks - 1) // n_row_chunks
            dw_partial = torch.empty((n_row_chunks, hidden_size), device=x.device, dtype=torch.float32)
        else:
            n_row_chunks = n_rows
            chunk_rows = 1
            dw_partial = rstd

        block_g = triton.next_power_of_2(group_size)
        num_warps = 4 if block_g <= 512 else 8
        _group_rmsnorm_gated_bwd_kernel[(n_row_chunks, n_groups)](
            x_2d,
            weight,
            g_2d,
            dy_2d,
            rstd,
            dx_2d,
            dg_2d,
            dw_partial,
            n_rows,
            n_groups,
            group_size,
            hidden_size,
            n_row_chunks,
            chunk_rows,
            stride_x,
            stride_g,
            stride_dy,
            hidden_size if has_dx else stride_x,
            hidden_size if has_dg else stride_x,
            HAS_GATE=has_gate,
            HAS_DX=has_dx,
            HAS_DG=has_dg,
            HAS_DW=has_dw,
            BLOCK_G=block_g,
            num_warps=num_warps,
        )

        dx = dx_2d.view(*ctx.orig_shape) if has_dx else None
        dg = dg_2d.view(*ctx.orig_shape) if has_dg else None
        dw = dw_partial.sum(dim=0).to(weight.dtype) if has_dw else None
        return dx, dw, dg, None, None


def can_fuse_group_rmsnorm_gated(
    x: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor | None,
    group_size: int,
) -> bool:
    if not _NEMOTRON_FUSED_ENABLED or not x.is_cuda or not weight.is_cuda:
        return False
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    if weight.ndim != 1 or weight.stride(0) != 1:
        return False
    if x.shape[-1] != weight.shape[0] or group_size <= 0 or x.shape[-1] % group_size != 0 or group_size > 2048:
        return False
    if gate is not None and (not gate.is_cuda or gate.shape != x.shape):
        return False
    return True


def fused_group_rmsnorm_gated(
    x: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor | None,
    group_size: int,
    eps: float,
) -> torch.Tensor:
    return _FusedGroupRMSNormGated.apply(x, weight, gate, group_size, eps)


@triton.jit(do_not_specialize=["n_elements"])
def _relu2_fwd_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.maximum(x, 0.0)
    y = r * r
    tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _relu2_bwd_kernel(x_ptr, dy_ptr, dx_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dx = tl.where(x > 0.0, 2.0 * x * dy, 0.0)
    tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)


class _FusedReLU2Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        x_c = x if x.is_contiguous() else x.contiguous()
        n_elements = x_c.numel()
        y = torch.empty_like(x_c)
        if n_elements > 0:
            block_size = 1024
            _relu2_fwd_kernel[(triton.cdiv(n_elements, block_size),)](
                x_c, y, n_elements, BLOCK_SIZE=block_size, num_warps=4
            )
        ctx.save_for_backward(x_c)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (x_c,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None
        n_elements = x_c.numel()
        if n_elements == 0:
            return torch.empty_like(x_c)
        dy_c = dy if dy.is_contiguous() else dy.contiguous()
        dx = torch.empty_like(x_c)
        block_size = 1024
        _relu2_bwd_kernel[(triton.cdiv(n_elements, block_size),)](
            x_c, dy_c, dx, n_elements, BLOCK_SIZE=block_size, num_warps=4
        )
        return dx


def fused_relu2(x: torch.Tensor) -> torch.Tensor:
    """Fused ``relu(x)^2`` keeping ``x.dtype`` without promoting under autocast or keeping intermediate buffers."""
    if not _NEMOTRON_FUSED_ENABLED or not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return torch.nn.functional.relu(x).square()
    return _FusedReLU2Function.apply(x)
