"""Paired task-level comparison of pass@1 between two Halo-RTL trajectory JSONL files.

Inputs: pairs of ``(ref_a, ref_b)`` where each argument is a trajectory ``.jsonl`` file,
an eval output directory containing ``trajectories.jsonl``, or a tag under ``--results-dir``.
Outputs: per-split and combined pass@1 delta (B minus A, percentage points), task W/T/L,
task-clustered bootstrap 95% CI (20,000 resamples), one-sided bootstrap p = P(delta <= 0),
one-sided stratified sign-flip permutation p (50,000 flips), and max(p_boot, p_flip).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

N_BOOT = 20000
N_FLIP = 50000


def resolve_trajectory_path(ref: str, results_dir: Path | None) -> Path:
    path = Path(ref)
    if path.is_file():
        return path
    if path.is_dir():
        cand = path / "trajectories.jsonl"
        if cand.is_file():
            return cand
    if results_dir is not None:
        flat = results_dir / f"{ref}_trajectories.jsonl"
        if flat.is_file():
            return flat
        nested = results_dir / ref / "trajectories.jsonl"
        if nested.is_file():
            return nested
    raise FileNotFoundError(f"Trajectory file not found for {ref!r} (results_dir={results_dir})")


def task_means(ref: str, results_dir: Path | None) -> dict[tuple[str, str], float]:
    by_task: dict[tuple[str, str], list[int]] = {}
    for line in resolve_trajectory_path(ref, results_dir).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        by_task.setdefault((r["split"], r["task_id"]), []).append(int(bool(r["passed"])))
    for key, v in by_task.items():
        if len(v) != 3:
            raise ValueError(f"{ref} {key} has {len(v)} seeds, expected 3")
    return {k: sum(v) / 3.0 for k, v in by_task.items()}


def stats(
    deltas: list[np.ndarray], rng: np.random.Generator
) -> tuple[float, float, float, float, float, tuple[int, int, int]]:
    total = sum(len(d) for d in deltas)
    point = sum(float(d.sum()) for d in deltas) / total
    boot = np.zeros(N_BOOT)
    flip = np.zeros(N_FLIP)
    for d in deltas:
        boot += d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].sum(axis=1) / total
        flip += (d * rng.choice((-1.0, 1.0), size=(N_FLIP, len(d)))).sum(axis=1) / total
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p_boot = float((boot <= 0).mean())
    p_flip = float((flip >= point - 1e-12).mean())
    cat = np.concatenate(deltas)
    wtl = (int((cat > 0).sum()), int((cat == 0).sum()), int((cat < 0).sum()))
    return point, float(lo), float(hi), p_boot, p_flip, wtl


def format_line(name: str, n: int, s: tuple[float, float, float, float, float, tuple[int, int, int]]) -> str:
    point, lo, hi, p_boot, p_flip, (wins, ties, losses) = s
    return (
        f"  {name:16s} n={n:3d}  delta={point * 100:+6.2f}  CI95=[{lo * 100:+6.2f}, {hi * 100:+6.2f}]  "
        f"W/T/L={wins}/{ties}/{losses}  p_boot={p_boot:.4f}  p_flip={p_flip:.4f}  p={max(p_boot, p_flip):.4f}"
    )


def compare(ref_a: str, ref_b: str, results_dir: Path | None, rng: np.random.Generator) -> None:
    a, b = task_means(ref_a, results_dir), task_means(ref_b, results_dir)
    if a.keys() != b.keys():
        raise ValueError(f"Task sets differ between {ref_a} and {ref_b}")
    lines = [f"\n{ref_b}  vs  {ref_a}"]
    splits = sorted({k[0] for k in a})
    deltas = []
    for split in splits:
        d = np.array([b[k] - a[k] for k in a if k[0] == split])
        deltas.append(d)
        lines.append(format_line(split, len(d), stats([d], rng)))
    lines.append(format_line("all", sum(len(d) for d in deltas), stats(deltas, rng)))
    sys.stdout.write("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Paired task-level pass@1 bootstrap and sign-flip test")
    parser.add_argument("--results-dir", type=Path, default=None, help="Optional root directory for tag lookups")
    parser.add_argument("pairs", nargs="+", help="Pairs of trajectory files, eval dirs, or tags: A1 B1 [A2 B2 ...]")
    args = parser.parse_args(argv)
    if len(args.pairs) % 2 != 0:
        raise SystemExit("Expected an even number of arguments: A1 B1 [A2 B2 ...]")
    rng = np.random.default_rng(0)
    for i in range(0, len(args.pairs), 2):
        compare(args.pairs[i], args.pairs[i + 1], args.results_dir, rng)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
