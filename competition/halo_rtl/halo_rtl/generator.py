"""Parameterized deterministic fresh-item generator & contamination checker for Halo RTL RL."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

from .families import ALL_FAMILIES, IN_DIST_FAMILIES, OOD_HELD_OUT_FAMILIES
from .families.common import RTLTask, compute_param_key
from .verifier import format_sdpg_feedback, resolve_eda_tools, verify_rtl

MODES = ("design_from_spec", "debug_repair")
DIFFICULTIES = ("easy", "medium", "hard")


def _select_disjoint_params(
    family_name: str,
    n_train: int,
    n_eval: int,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition a family's enumerated parameter space into strictly disjoint train and eval lists."""
    mod = ALL_FAMILIES[family_name]
    space = list(mod.enumerate_param_space())
    rng.shuffle(space)
    if len(space) < n_train + n_eval:
        raise ValueError(
            f"Family '{family_name}' has {len(space)} unique parameter tuples, "
            f"need at least {n_train + n_eval} for strictly disjoint train/eval splits."
        )
    eval_params = space[:n_eval]
    train_params = space[n_eval : n_eval + n_train]
    return train_params, eval_params


def generate_standard_splits(
    *,
    seed: int = 2026,
    train_per_family: int = 48,
    eval_per_family: int = 12,
    ood_family_count: int = 36,
) -> dict[str, list[RTLTask]]:
    """Generate deterministic train (240), eval (60, disjoint params), and ood_family (36, held-out dsp_pipe)."""
    rng = random.Random(seed)
    train_tasks: list[RTLTask] = []
    eval_tasks: list[RTLTask] = []
    ood_family_tasks: list[RTLTask] = []

    for family_name in IN_DIST_FAMILIES:
        mod = ALL_FAMILIES[family_name]
        train_ps, eval_ps = _select_disjoint_params(family_name, train_per_family, eval_per_family, rng)
        for idx, params in enumerate(train_ps):
            mode = MODES[idx % 2]
            diff = DIFFICULTIES[idx % 3]
            tid = f"train_{family_name}_{idx:03d}"
            train_tasks.append(
                mod.build_task(task_id=tid, split="train", params=params, mode=mode, difficulty=diff, rng=rng)
            )
        for idx, params in enumerate(eval_ps):
            mode = MODES[idx % 2]
            diff = DIFFICULTIES[idx % 3]
            tid = f"eval_{family_name}_{idx:03d}"
            eval_tasks.append(
                mod.build_task(task_id=tid, split="eval", params=params, mode=mode, difficulty=diff, rng=rng)
            )

    # Completely held-out OOD family (dsp_pipe)
    for family_name in OOD_HELD_OUT_FAMILIES:
        mod = ALL_FAMILIES[family_name]
        space = list(mod.enumerate_param_space())
        rng.shuffle(space)
        if len(space) < ood_family_count:
            raise ValueError(
                f"OOD family '{family_name}' has {len(space)} unique parameter tuples, need {ood_family_count}."
            )
        for idx, params in enumerate(space[:ood_family_count]):
            mode = MODES[idx % 2]
            diff = DIFFICULTIES[idx % 3]
            tid = f"oodfam_{family_name}_{idx:03d}"
            ood_family_tasks.append(
                mod.build_task(task_id=tid, split="ood_family", params=params, mode=mode, difficulty=diff, rng=rng)
            )

    check_split_disjointness(train_tasks, eval_tasks, ood_family_tasks)
    return {"train": train_tasks, "eval": eval_tasks, "ood_family": ood_family_tasks}


def generate_fresh_ood(
    *,
    seed: int,
    count: int = 30,
    families: tuple[str, ...] | None = None,
    avoid_spec_hashes: set[str] | None = None,
) -> list[RTLTask]:
    """Generate brand-new unseen tasks from any fresh seed across all (or selected) hardware families."""
    rng = random.Random(seed)
    fam_names = families or tuple(ALL_FAMILIES.keys())
    seen_hashes = set(avoid_spec_hashes or set())
    tasks: list[RTLTask] = []
    for idx in range(count):
        family_name = fam_names[idx % len(fam_names)]
        mod = ALL_FAMILIES[family_name]
        mode = MODES[idx % 2]
        diff = DIFFICULTIES[idx % 3]
        task: RTLTask | None = None
        for _ in range(64):
            params = mod.sample_ood_params(rng)
            cand = mod.build_task(
                task_id=f"ood_s{seed}_{family_name}_{idx:03d}",
                split="ood",
                params=params,
                mode=mode,
                difficulty=diff,
                rng=rng,
            )
            if cand.spec_hash not in seen_hashes:
                task = cand
                seen_hashes.add(cand.spec_hash)
                break
        if task is None:
            raise RuntimeError(f"Could not sample non-colliding OOD task for family '{family_name}' (seed={seed})")
        tasks.append(task)
    return tasks


def check_split_disjointness(
    train_tasks: list[RTLTask],
    eval_tasks: list[RTLTask],
    ood_family_tasks: list[RTLTask],
) -> None:
    """Assert zero spec_hash overlap, zero (family, params) overlap between train/eval, and zero family overlap with ood_family."""
    train_pkeys = {compute_param_key(t.family, t.params) for t in train_tasks}
    eval_pkeys = {compute_param_key(t.family, t.params) for t in eval_tasks}
    overlap_pkeys = train_pkeys & eval_pkeys
    if overlap_pkeys:
        raise AssertionError(f"Train/eval parameter overlap detected: {len(overlap_pkeys)} colliding parameter tuples")

    train_hashes = {t.spec_hash for t in train_tasks}
    eval_hashes = {t.spec_hash for t in eval_tasks}
    ood_hashes = {t.spec_hash for t in ood_family_tasks}
    if (train_hashes & eval_hashes) or (train_hashes & ood_hashes) or (eval_hashes & ood_hashes):
        raise AssertionError("Spec hash contamination detected across splits")

    train_fams = {t.family for t in train_tasks}
    ood_fams = {t.family for t in ood_family_tasks}
    if train_fams & ood_fams:
        raise AssertionError(f"OOD held-out family overlaps with train families: {train_fams & ood_fams}")


def _verify_one_task(record: dict[str, Any]) -> dict[str, Any]:
    tools = resolve_eda_tools()
    gold_rep = verify_rtl(record["gold_rtl"], record["testbench_sv"], record["module_name"], tools=tools)
    starter_rep = verify_rtl(record["starter_code"], record["testbench_sv"], record["module_name"], tools=tools)
    starter_fb = format_sdpg_feedback(starter_rep)
    return {
        "task_id": record["task_id"],
        "family": record["family"],
        "mode": record["mode"],
        "split": record["split"],
        "gold_passed": gold_rep.passed,
        "gold_hygiene_ok": gold_rep.hygiene_ok,
        "gold_lint_passed": gold_rep.lint.passed,
        "gold_sim_passed": gold_rep.sim.passed,
        "gold_synth_passed": gold_rep.synth.passed,
        "gold_cells": gold_rep.synth.total_cells,
        "gold_feedback": "" if gold_rep.passed else format_sdpg_feedback(gold_rep),
        "starter_passed": starter_rep.passed,
        "starter_has_causal_diag": (not starter_rep.passed) and bool(starter_fb.strip()),
        "starter_feedback_preview": starter_fb[:280],
    }


def verify_tasks(tasks: list[RTLTask], *, max_workers: int = 8) -> dict[str, Any]:
    """Run real Verilator + Icarus + Yosys verification on both gold and starter RTL for every task."""
    t0 = time.monotonic()
    records = [t.to_record() for t in tasks]
    results: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as pool:
        for res in pool.map(_verify_one_task, records):
            results.append(res)
    elapsed_s = time.monotonic() - t0

    gold_failures = [r for r in results if not r["gold_passed"]]
    starter_passes = [r for r in results if r["starter_passed"]]
    missing_diag = [r for r in results if not r["starter_has_causal_diag"]]

    by_family: dict[str, dict[str, int]] = {}
    for r in results:
        fam = by_family.setdefault(r["family"], {"total": 0, "gold_pass": 0, "starter_fail": 0})
        fam["total"] += 1
        fam["gold_pass"] += int(r["gold_passed"])
        fam["starter_fail"] += int(not r["starter_passed"])

    return {
        "total_tasks": len(results),
        "gold_pass_count": len(results) - len(gold_failures),
        "gold_pass_rate": (len(results) - len(gold_failures)) / max(1, len(results)),
        "starter_fail_count": len(results) - len(starter_passes),
        "starter_fail_rate": (len(results) - len(starter_passes)) / max(1, len(results)),
        "starter_causal_diag_count": len(results) - len(missing_diag),
        "elapsed_s": round(elapsed_s, 2),
        "by_family": by_family,
        "gold_failures": gold_failures,
        "starter_unexpected_passes": starter_passes,
    }


def write_jsonl(tasks: list[RTLTask], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for t in tasks:
            fh.write(json.dumps(t.to_record(), ensure_ascii=False) + "\n")


def load_spec_hashes(paths: list[Path]) -> set[str]:
    hashes: set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    hashes.add(json.loads(line)["spec_hash"])
    return hashes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Halo RTL parameterized fresh-item generator")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed")
    parser.add_argument("--split", choices=["all", "train", "eval", "ood_family", "ood"], default="all")
    parser.add_argument("--count", type=int, default=30, help="Number of tasks for --split ood")
    parser.add_argument("--out-dir", type=Path, default=Path("datasets"), help="Output directory for --split all")
    parser.add_argument("--out", type=Path, default=None, help="Output JSONL path for single-split mode")
    parser.add_argument(
        "--check-against", type=Path, nargs="*", default=[], help="JSONL files to avoid spec_hash overlap"
    )
    parser.add_argument(
        "--verify", action="store_true", help="Run full Verilator+Icarus+Yosys verification on all generated tasks"
    )
    parser.add_argument("--workers", type=int, default=8, help="Parallel verification workers")
    args = parser.parse_args(argv)

    if args.split == "ood":
        avoid = load_spec_hashes(args.check_against)
        tasks = generate_fresh_ood(seed=args.seed, count=args.count, avoid_spec_hashes=avoid)
        out_path = args.out or (args.out_dir / f"ood_seed{args.seed}.jsonl")
        write_jsonl(tasks, out_path)
        sys.stdout.write(f"Wrote {len(tasks)} fresh OOD tasks (seed={args.seed}) to {out_path}\n")
        if args.verify:
            summary = verify_tasks(tasks, max_workers=args.workers)
            sys.stdout.write(
                json.dumps(
                    {k: v for k, v in summary.items() if k not in ("gold_failures", "starter_unexpected_passes")},
                    indent=2,
                )
                + "\n"
            )
            if summary["gold_failures"] or summary["starter_unexpected_passes"]:
                sys.stdout.write(
                    f"VERIFICATION FAILED: {summary['gold_failures'][:5]} {summary['starter_unexpected_passes'][:5]}\n"
                )
                return 1
        return 0

    splits = generate_standard_splits(seed=args.seed)
    if args.split == "all":
        all_tasks: list[RTLTask] = []
        for name, tlist in splits.items():
            out_path = args.out_dir / f"{name}.jsonl"
            write_jsonl(tlist, out_path)
            sys.stdout.write(f"Wrote {len(tlist):3d} tasks -> {out_path}\n")
            all_tasks.extend(tlist)
        if args.verify:
            summary = verify_tasks(all_tasks, max_workers=args.workers)
            rep_path = args.out_dir / "verification_report.json"
            rep_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            sys.stdout.write(f"Verification report -> {rep_path}\n")
            sys.stdout.write(
                f"Verified {summary['total_tasks']} tasks in {summary['elapsed_s']}s: "
                f"gold_pass={summary['gold_pass_count']}/{summary['total_tasks']} "
                f"starter_fail={summary['starter_fail_count']}/{summary['total_tasks']} "
                f"causal_diag={summary['starter_causal_diag_count']}/{summary['total_tasks']}\n"
            )
            if summary["gold_failures"] or summary["starter_unexpected_passes"]:
                sys.stdout.write(f"GOLD FAILURES: {summary['gold_failures'][:5]}\n")
                sys.stdout.write(f"STARTER PASSES: {summary['starter_unexpected_passes'][:5]}\n")
                return 1
        return 0

    tlist = splits[args.split]
    out_path = args.out or (args.out_dir / f"{args.split}.jsonl")
    write_jsonl(tlist, out_path)
    sys.stdout.write(f"Wrote {len(tlist)} tasks -> {out_path}\n")
    if args.verify:
        summary = verify_tasks(tlist, max_workers=args.workers)
        sys.stdout.write(
            json.dumps(
                {k: v for k, v in summary.items() if k not in ("gold_failures", "starter_unexpected_passes")},
                indent=2,
            )
            + "\n"
        )
        if summary["gold_failures"] or summary["starter_unexpected_passes"]:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
