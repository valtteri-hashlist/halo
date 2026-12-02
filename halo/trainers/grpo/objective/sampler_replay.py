"""Sampler Replay (arXiv:2611.41862) STE replacement, Activation Trust Weighting (ATW), and trajectory I/O."""

import math
import os
import shutil
import subprocess
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

SAMPLER_REPLAY_ROW_KEY = "sampler_replay_row"
REPLAY_FIELDS = ("layers", "final", "logits")

_COPY_CHUNK_BUFFERS = 1024
_LOG10_FLOOR = 1e-12


@dataclass(frozen=True)
class ATWMetrics:
    """Detached per-token Activation Trust Weighting diagnostics."""

    distance: torch.Tensor
    weight: torch.Tensor
    worst_layer: torch.Tensor

    def as_summary(self, loss_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        """Scalar summaries over active ``loss_mask`` positions (zeros when empty)."""
        active = loss_mask.bool()
        count = active.sum()
        if int(count.item()) == 0:
            zero = torch.zeros((), dtype=torch.float32, device=self.distance.device)
            return {
                "atw/distance_mean": zero,
                "atw/distance_log10_mean": zero,
                "atw/distance_max": zero,
                "atw/weight_mean": torch.ones((), dtype=torch.float32, device=self.distance.device),
                "atw/zeroed_frac": zero,
                "atw/full_frac": torch.ones((), dtype=torch.float32, device=self.distance.device),
                "atw/worst_layer_mean": zero,
            }
        d = self.distance[active].float()
        w = self.weight[active].float()
        layers = self.worst_layer[active].float()
        return {
            "atw/distance_mean": d.mean(),
            "atw/distance_log10_mean": d.clamp_min(_LOG10_FLOOR).log10().mean(),
            "atw/distance_max": d.amax(),
            "atw/weight_mean": w.mean(),
            "atw/zeroed_frac": (w == 0).float().mean(),
            "atw/full_frac": (w > 0.99).float().mean(),
            "atw/worst_layer_mean": layers.mean(),
        }


def ste_replace(trainer_tensor: torch.Tensor, sampler_tensor: torch.Tensor) -> torch.Tensor:
    """Straight-through replacement: forward value equals ``sampler_tensor`` bit-for-bit, backward gradient passes
    through ``trainer_tensor`` with identity Jacobian."""
    out = trainer_tensor.clone()
    with torch.no_grad():
        out.copy_(sampler_tensor.to(dtype=trainer_tensor.dtype, device=trainer_tensor.device))
    return out


def ste_replace_rows(
    trainer_tensor: torch.Tensor,
    row_indices: tuple[torch.Tensor, ...],
    sampler_values: torch.Tensor,
) -> torch.Tensor:
    """STE replacement at ``row_indices`` only; other positions keep ``trainer_tensor``'s values and gradients."""
    out = trainer_tensor.clone()
    with torch.no_grad():
        out[row_indices] = sampler_values.to(dtype=trainer_tensor.dtype, device=trainer_tensor.device)
    return out


def cosine_distance(sampler_hidden: torch.Tensor, trainer_hidden: torch.Tensor) -> torch.Tensor:
    """Per-token cosine distance ``max(0, 1 - cos(h_mu, h_pi))`` computed in fp32."""
    cos = F.cosine_similarity(sampler_hidden.float(), trainer_hidden.float(), dim=-1)
    return (1.0 - cos).clamp_min(0.0)


def atw_weights_from_distances(max_distance: torch.Tensor, tau: float) -> torch.Tensor:
    """Linear ATW weight ``max(0, 1 - d_t / tau)``; raises if ``tau`` is not positive and finite."""
    if not math.isfinite(tau) or tau <= 0.0:
        raise ValueError(f"ATW threshold tau must be positive and finite, got {tau}")
    return (1.0 - max_distance.float().clamp_min(0.0) / tau).clamp_min(0.0)


def _as_int16_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Raw 16-bit view for scatter/gather OS I/O (numpy lacks bfloat16)."""
    return tensor.detach().cpu().contiguous().to(torch.bfloat16).view(torch.int16).numpy()


def _move_iov(op, fd: int, buffers: list[np.ndarray], offset: int) -> None:
    views = [memoryview(buf).cast("B") for buf in buffers if buf.nbytes]
    index = 0
    while index < len(views):
        moved = op(fd, views[index : index + _COPY_CHUNK_BUFFERS], offset)
        if moved <= 0:
            raise OSError(f"{op.__name__} moved {moved} bytes at offset {offset}")
        offset += moved
        while index < len(views) and moved >= len(views[index]):
            moved -= len(views[index])
            index += 1
        if moved:
            views[index] = views[index][moved:]


def write_replay_field(path: str, tensor: torch.Tensor, *, start_row: int = 0) -> None:
    """Write ``[rows, ...]`` BF16 tensor into ``path`` starting at ``start_row * row_bytes``."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    arr = _as_int16_numpy(tensor)
    row_bytes = arr.shape[1:]
    stride = 2 * math.prod(row_bytes) if row_bytes else 2
    fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o644)
    try:
        _move_iov(os.pwritev, fd, [arr], start_row * stride)
    finally:
        os.close(fd)


def read_replay_field(
    path: str, num_rows: int, trailing_shape: tuple[int, ...], *, start_row: int = 0
) -> torch.Tensor:
    """Read ``[num_rows, *trailing_shape]`` BF16 tensor from ``path`` starting at ``start_row``."""
    out = torch.empty((num_rows, *trailing_shape), dtype=torch.bfloat16)
    if num_rows == 0:
        return out
    arr = out.view(torch.int16).numpy()
    stride = 2 * math.prod(trailing_shape)
    fd = os.open(path, os.O_RDONLY)
    try:
        _move_iov(os.preadv, fd, [arr], start_row * stride)
    finally:
        os.close(fd)
    return out


def remove_replay_keys(keys: list[str]) -> None:
    """Delete recorded ``.<field>`` files for ``keys`` asynchronously."""
    paths = [f"{key}.{field}" for key in keys for field in REPLAY_FIELDS if os.path.exists(f"{key}.{field}")]
    if paths:
        subprocess.Popen(["rm", "-f", *paths])


def wipe_replay_directory(directory: str) -> None:
    """Rename ``directory`` aside and delete it asynchronously."""
    if not os.path.isdir(directory):
        return
    wiped = f"{directory}.wiped"
    if os.path.isdir(wiped):
        shutil.rmtree(wiped)
    os.rename(directory, wiped)
    subprocess.Popen(["rm", "-rf", wiped])


@dataclass(frozen=True)
class ReplayTurnRecord:
    """One turn's recorded replay source: either in-memory tensors (tests) or a file-key prefix on shared storage."""

    prompt_len: int
    completion_len: int
    key: str | None = None
    layers: torch.Tensor | None = None
    final: torch.Tensor | None = None
    logits: torch.Tensor | None = None

    def load_layers(self, num_layers: int, hidden_size: int) -> torch.Tensor:
        """``[prompt_len + completion_len - 1, num_layers + 1, hidden_size]`` BF16 layer inputs."""
        needed = self.prompt_len + self.completion_len - 1
        if self.layers is not None:
            return self.layers[:needed]
        if self.key is None:
            raise RuntimeError("Sampler replay row has neither in-memory layers nor a file key")
        return read_replay_field(f"{self.key}.layers", needed, (num_layers + 1, hidden_size), start_row=0)

    def load_final(self, hidden_size: int) -> torch.Tensor:
        """``[completion_len, hidden_size]`` BF16 final-norm outputs at completion-predicting positions."""
        if self.final is not None:
            return self.final[: self.completion_len]
        if self.key is None:
            raise RuntimeError("Sampler replay row has neither in-memory final states nor a file key")
        start = max(self.prompt_len - 1, 0)
        return read_replay_field(f"{self.key}.final", self.completion_len, (hidden_size,), start_row=start)

    def load_logits(self, vocab_size: int) -> torch.Tensor:
        """``[completion_len, vocab_size]`` BF16 logits at completion-predicting positions."""
        if self.logits is not None:
            return self.logits[: self.completion_len]
        if self.key is None:
            raise RuntimeError("Sampler replay row has neither in-memory logits nor a file key")
        start = max(self.prompt_len - 1, 0)
        return read_replay_field(f"{self.key}.logits", self.completion_len, (vocab_size,), start_row=start)
