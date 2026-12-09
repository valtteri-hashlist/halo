"""Reproducible 3-seed evaluation harness for Halo RTL RL.

Evaluates any OpenAI-compatible / vLLM / HF chat-completions model across 3
seeds on both a fixed eval split and a freshly generated `--fresh-seed` OOD split.
Reports pass@1, pass@3, lint-clean rate, synth-clean rate, avg tokens/episode,
avg tool calls/episode, and per-family breakdown as JSON + Markdown table.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .environment import DEFAULT_SYSTEM_PROMPT, RTL_TOOLS_OPENAI_SCHEMA, RTLEpisodeWorkspace
from .generator import generate_fresh_ood, load_spec_hashes
from .verifier import format_sdpg_feedback, resolve_eda_tools


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def pass_at_k(n: int, c: int, k: int) -> float:
    """Exact unbiased pass@k estimator (Chen et al., 2021)."""
    if n < k:
        return 1.0 if c > 0 else 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


class ContextLengthExceededError(RuntimeError):
    """Raised when the OpenAI-compatible server rejects a turn prompt above max_model_len."""


def _call_openai_chat(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    temperature: float,
    seed: int,
    max_tokens: int,
    timeout_s: float,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    if extra_body:
        body.update(extra_body)
    data = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:1000]
        if exc.code == 400 and "maximum context length" in err_body.lower():
            raise ContextLengthExceededError(err_body) from exc
        raise RuntimeError(f"HTTP {exc.code} from {url}: {err_body}") from exc


def run_episode(
    task: dict[str, Any],
    *,
    seed: int,
    backend: str,
    base_url: str,
    api_key: str,
    model: str,
    max_turns: int,
    temperature: float,
    max_tokens: int,
    timeout_s: float,
    extra_body: dict[str, Any] | None = None,
    include_messages: bool = False,
) -> dict[str, Any]:
    """Execute one multi-turn RTL episode in an isolated workspace and grade it."""
    tools = resolve_eda_tools()
    ws = RTLEpisodeWorkspace(
        module_name=task["module_name"],
        testbench_sv=task["testbench_sv"],
        starter_code=task["starter_code"],
        tools=tools,
    )
    prompt_tokens = 0
    completion_tokens = 0
    tool_calls_count = 0
    turns_used = 0
    context_exceeded = False
    t0 = time.monotonic()
    recorded_messages: list[dict[str, Any]] | None = None

    try:
        if backend == "gold":
            ws.write_rtl(task["gold_rtl"])
            ws.run_lint()
            ws.run_sim()
            ws.run_synth()
            ws.submit_rtl()
            tool_calls_count = 5
            turns_used = 5
            completion_tokens = max(1, len(task["gold_rtl"]) // 4)
        elif backend == "starter":
            ws.run_lint()
            ws.run_sim()
            ws.run_synth()
            ws.submit_rtl()
            tool_calls_count = 4
            turns_used = 4
            completion_tokens = 32
        else:
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": task["prompt"]},
            ]
            recorded_messages = messages
            for turn in range(max_turns):
                turns_used = turn + 1
                try:
                    resp = _call_openai_chat(
                        base_url=base_url,
                        api_key=api_key,
                        model=model,
                        messages=messages,
                        tools=RTL_TOOLS_OPENAI_SCHEMA,
                        temperature=temperature,
                        seed=seed,
                        max_tokens=max_tokens,
                        timeout_s=timeout_s,
                        extra_body=extra_body,
                    )
                except ContextLengthExceededError:
                    context_exceeded = True
                    break
                usage = resp.get("usage") or {}
                prompt_tokens += int(usage.get("prompt_tokens", 0))
                completion_tokens += int(usage.get("completion_tokens", 0))
                choice = (resp.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                tcalls = msg.get("tool_calls") or []
                assistant_entry: dict[str, Any] = {
                    "role": "assistant",
                    "content": msg.get("content") or "",
                }
                if tcalls:
                    assistant_entry["tool_calls"] = tcalls
                messages.append(assistant_entry)
                if not tcalls:
                    break
                for tc in tcalls[:5]:
                    tool_calls_count += 1
                    fn = tc.get("function") or {}
                    fn_name = fn.get("name", "")
                    raw_args = fn.get("arguments") or "{}"
                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                        obs = ws.dispatch_tool(fn_name, parsed_args)
                    except Exception as exc:
                        obs = f"Tool error ({fn_name}): {exc}"
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id", f"call_{tool_calls_count}"),
                            "name": fn_name,
                            "content": obs,
                        }
                    )
                if ws.submitted:
                    break

        report = ws.last_report if (ws.submitted and ws.last_report is not None) else ws.grade()
        elapsed_s = time.monotonic() - t0
        rec: dict[str, Any] = {
            "task_id": task["task_id"],
            "family": task["family"],
            "mode": task["mode"],
            "difficulty": task["difficulty"],
            "seed": seed,
            "passed": report.passed,
            "hygiene_ok": report.hygiene_ok,
            "lint_clean": report.lint.passed,
            "sim_passed": report.sim.passed,
            "synth_clean": report.synth.passed,
            "submitted": ws.submitted,
            "context_exceeded": context_exceeded,
            "turns": turns_used,
            "tool_calls": tool_calls_count,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "elapsed_s": round(elapsed_s, 3),
            "sdpg_feedback": format_sdpg_feedback(report),
        }
        if include_messages and recorded_messages is not None:
            rec["messages"] = recorded_messages
            rec["final_rtl"] = ws.current_rtl()
        return rec
    finally:
        ws.close()


def aggregate_split(episodes: list[dict[str, Any]], seeds: list[int]) -> dict[str, Any]:
    """Compute pass@1, pass@3, lint-clean, synth-clean, avg tokens, avg tool calls, and per-family metrics."""
    by_task: dict[str, list[dict[str, Any]]] = {}
    for ep in episodes:
        by_task.setdefault(ep["task_id"], []).append(ep)

    def _stats(ep_list: list[dict[str, Any]]) -> dict[str, Any]:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for e in ep_list:
            grouped.setdefault(e["task_id"], []).append(e)
        n_tasks = len(grouped)
        n_eps = len(ep_list)
        k3 = min(3, len(seeds))
        p1 = sum(pass_at_k(len(v), sum(int(x["passed"]) for x in v), 1) for v in grouped.values()) / max(1, n_tasks)
        p3 = sum(pass_at_k(len(v), sum(int(x["passed"]) for x in v), k3) for v in grouped.values()) / max(1, n_tasks)
        return {
            "tasks": n_tasks,
            "episodes": n_eps,
            "pass_at_1": round(p1, 4),
            "pass_at_3": round(p3, 4),
            "lint_clean_rate": round(sum(int(e["lint_clean"]) for e in ep_list) / max(1, n_eps), 4),
            "synth_clean_rate": round(sum(int(e["synth_clean"]) for e in ep_list) / max(1, n_eps), 4),
            "sim_pass_rate": round(sum(int(e["sim_passed"]) for e in ep_list) / max(1, n_eps), 4),
            "avg_tokens_per_episode": round(sum(e["total_tokens"] for e in ep_list) / max(1, n_eps), 1),
            "avg_tool_calls_per_episode": round(sum(e["tool_calls"] for e in ep_list) / max(1, n_eps), 2),
        }

    overall = _stats(episodes)
    families = sorted({e["family"] for e in episodes})
    per_family = {fam: _stats([e for e in episodes if e["family"] == fam]) for fam in families}
    per_mode = {m: _stats([e for e in episodes if e["mode"] == m]) for m in sorted({e["mode"] for e in episodes})}
    per_difficulty = {
        d: _stats([e for e in episodes if e["difficulty"] == d]) for d in sorted({e["difficulty"] for e in episodes})
    }
    return {"overall": overall, "per_family": per_family, "per_mode": per_mode, "per_difficulty": per_difficulty}


def render_markdown_report(results: dict[str, Any]) -> str:
    lines = [
        f"# Halo RTL 3-Seed Evaluation Report (`{results['model']}`)",
        "",
        f"- Backend: `{results['backend']}` | Seeds: `{results['seeds']}` | Max turns: `{results['max_turns']}`",
        "",
        "## Split Summary",
        "",
        "| Split | Tasks | Episodes | pass@1 | pass@3 | Lint Clean | Synth Clean | Avg Tokens/Ep | Avg Tools/Ep |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split_name, split_data in results["splits"].items():
        o = split_data["overall"]
        lines.append(
            f"| `{split_name}` | {o['tasks']} | {o['episodes']} | "
            f"{o['pass_at_1'] * 100:.1f}% | {o['pass_at_3'] * 100:.1f}% | "
            f"{o['lint_clean_rate'] * 100:.1f}% | {o['synth_clean_rate'] * 100:.1f}% | "
            f"{o['avg_tokens_per_episode']:.1f} | {o['avg_tool_calls_per_episode']:.2f} |"
        )

    all_eps = [ep for eps in results.get("episodes", {}).values() for ep in eps]
    if all_eps:
        total_eps = len(all_eps)
        total_passed = sum(int(bool(e["passed"])) for e in all_eps)
        all_p1 = total_passed / total_eps
        by_task: dict[tuple[str, str], list[bool]] = {}
        for split_name, eps in results.get("episodes", {}).items():
            for e in eps:
                by_task.setdefault((split_name, e["task_id"]), []).append(bool(e["passed"]))
        total_tasks = len(by_task)
        all_p3 = sum(int(any(v)) for v in by_task.values()) / max(1, total_tasks)
        all_lint = sum(int(bool(e["lint_clean"])) for e in all_eps) / total_eps
        all_synth = sum(int(bool(e["synth_clean"])) for e in all_eps) / total_eps
        all_tok = sum(e["total_tokens"] for e in all_eps) / total_eps
        all_tools = sum(e["tool_calls"] for e in all_eps) / total_eps
        lines.append(
            f"| `all-{total_eps} overall` | {total_tasks} | {total_eps} | "
            f"{all_p1 * 100:.2f}% | {all_p3 * 100:.2f}% | "
            f"{all_lint * 100:.2f}% | {all_synth * 100:.2f}% | "
            f"{all_tok:.1f} | {all_tools:.2f} |"
        )
        lines.append("")
        lines.append(
            f"- Combined `all-{total_eps} overall pass@1`: "
            f"`{total_passed}/{total_eps} ({all_p1 * 100:.2f}%)` | `pass@3`: `{all_p3 * 100:.2f}%`"
        )

    for split_name, split_data in results["splits"].items():
        lines += [
            "",
            f"## Per-Family Breakdown (`{split_name}`)",
            "",
            "| Family | Tasks | pass@1 | pass@3 | Lint Clean | Synth Clean | Avg Tools/Ep |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for fam, s in split_data["per_family"].items():
            lines.append(
                f"| `{fam}` | {s['tasks']} | {s['pass_at_1'] * 100:.1f}% | {s['pass_at_3'] * 100:.1f}% | "
                f"{s['lint_clean_rate'] * 100:.1f}% | {s['synth_clean_rate'] * 100:.1f}% | "
                f"{s['avg_tool_calls_per_episode']:.2f} |"
            )
    return "\n".join(lines) + "\n"


def evaluate_task_list(
    tasks: list[dict[str, Any]],
    *,
    seeds: list[int],
    backend: str,
    base_url: str,
    api_key: str,
    model: str,
    max_turns: int,
    temperature: float,
    max_tokens: int,
    timeout_s: float,
    concurrency: int,
    extra_body: dict[str, Any] | None = None,
    include_messages: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    jobs = [(task, seed) for task in tasks for seed in seeds]
    episodes: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [
            pool.submit(
                run_episode,
                task,
                seed=seed,
                backend=backend,
                base_url=base_url,
                api_key=api_key,
                model=model,
                max_turns=max_turns,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_s=timeout_s,
                extra_body=extra_body,
                include_messages=include_messages,
            )
            for task, seed in jobs
        ]
        for fut in concurrent.futures.as_completed(futs):
            episodes.append(fut.result())
    episodes.sort(key=lambda e: (e["task_id"], e["seed"]))
    return aggregate_split(episodes, seeds), episodes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproducible 3-seed Halo RTL evaluation harness")
    parser.add_argument("--backend", choices=["openai", "gold", "starter"], default="openai")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--model", default="served-model")
    parser.add_argument("--eval-jsonl", type=Path, required=True, help="Fixed eval split JSONL")
    parser.add_argument("--ood-family-jsonl", type=Path, default=None, help="Optional held-out OOD family JSONL")
    parser.add_argument("--fresh-seed", type=int, default=None, help="Fresh RNG seed for on-the-fly OOD generation")
    parser.add_argument("--fresh-count", type=int, default=18, help="Number of fresh-seed OOD tasks to generate")
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303], help="3 evaluation seeds")
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on tasks per split for quick smoke runs")
    parser.add_argument("--extra-body", type=str, default=None, help="Optional JSON dict merged into chat requests")
    parser.add_argument(
        "--save-trajectories", type=Path, default=None, help="Optional JSONL path for full transcripts"
    )
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, default=None)
    args = parser.parse_args(argv)
    extra_body = json.loads(args.extra_body) if args.extra_body else None

    splits_input: dict[str, list[dict[str, Any]]] = {}
    eval_rows = load_jsonl(args.eval_jsonl)
    splits_input["fixed_eval"] = eval_rows[: args.limit] if args.limit else eval_rows

    avoid_paths = [args.eval_jsonl]
    if args.ood_family_jsonl is not None:
        ood_fam_rows = load_jsonl(args.ood_family_jsonl)
        splits_input["ood_family"] = ood_fam_rows[: args.limit] if args.limit else ood_fam_rows
        avoid_paths.append(args.ood_family_jsonl)

    if args.fresh_seed is not None:
        avoid_hashes = load_spec_hashes(avoid_paths)
        fresh_tasks = generate_fresh_ood(
            seed=args.fresh_seed,
            count=args.fresh_count,
            avoid_spec_hashes=avoid_hashes,
        )
        fresh_rows = [t.to_record() for t in fresh_tasks]
        splits_input[f"fresh_ood_s{args.fresh_seed}"] = fresh_rows[: args.limit] if args.limit else fresh_rows

    summary_splits: dict[str, Any] = {}
    episode_logs: dict[str, list[dict[str, Any]]] = {}
    traj_rows: list[dict[str, Any]] = []
    for sname, tlist in splits_input.items():
        agg, eps = evaluate_task_list(
            tlist,
            seeds=args.seeds,
            backend=args.backend,
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            max_turns=args.max_turns,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout_s=args.timeout_s,
            concurrency=args.concurrency,
            extra_body=extra_body,
            include_messages=args.save_trajectories is not None,
        )
        summary_splits[sname] = agg
        if args.save_trajectories is not None:
            stripped: list[dict[str, Any]] = []
            for ep in eps:
                traj_rows.append({"split": sname, **ep})
                stripped.append({k: v for k, v in ep.items() if k not in ("messages", "final_rtl")})
            episode_logs[sname] = stripped
        else:
            episode_logs[sname] = eps

    payload = {
        "model": args.model,
        "backend": args.backend,
        "seeds": args.seeds,
        "max_turns": args.max_turns,
        "temperature": args.temperature,
        "splits": summary_splits,
        "episodes": episode_logs,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.save_trajectories is not None:
        args.save_trajectories.parent.mkdir(parents=True, exist_ok=True)
        with args.save_trajectories.open("w", encoding="utf-8") as fh:
            for row in traj_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    md = render_markdown_report(payload)
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
