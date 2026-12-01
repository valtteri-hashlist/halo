"""Deterministic 40-item general-capability non-regression evaluator for Halo RTL.

Covers 4 axes (10 items each): math, general knowledge, instruction following, and
general non-RTL tool calling. Runs against any OpenAI-compatible / vLLM endpoint so
every base vs post-trained checkpoint reports both RTL gains and capability retention.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

GENERAL_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_metric",
            "description": "Look up a numeric KPI by service name and date (YYYY-MM-DD).",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "date": {"type": "string"},
                },
                "required": ["service", "date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_units",
            "description": "Convert a numeric value between physical units.",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number"},
                    "from_unit": {"type": "string"},
                    "to_unit": {"type": "string"},
                },
                "required": ["value", "from_unit", "to_unit"],
            },
        },
    },
]

MATH_ITEMS: list[dict[str, Any]] = [
    {"id": "math_01", "prompt": "Compute 37 * 24 - 118. Reply with ONLY the final integer.", "expected": "770"},
    {
        "id": "math_02",
        "prompt": "A train travels 210 km in 3.5 hours. What is its average speed in km/h? Reply with ONLY the integer.",
        "expected": "60",
    },
    {"id": "math_03", "prompt": "If 3x + 7 = 40, what is x? Reply with ONLY the integer.", "expected": "11"},
    {
        "id": "math_04",
        "prompt": "What is the sum of the first 15 positive integers (1 + 2 + ... + 15)? Reply with ONLY the integer.",
        "expected": "120",
    },
    {
        "id": "math_05",
        "prompt": "A rectangle has perimeter 54 cm and width 11 cm. What is its area in sq cm? Reply with ONLY the integer.",
        "expected": "176",
    },
    {"id": "math_06", "prompt": "What is 2^10 - 3^5? Reply with ONLY the integer.", "expected": "781"},
    {
        "id": "math_07",
        "prompt": (
            "A store discounts a $240 jacket by 15%, then adds 10% tax on the discounted price. "
            "What is the final price in dollars (exact decimal)? Reply with ONLY the number."
        ),
        "expected": "224.4",
    },
    {
        "id": "math_08",
        "prompt": "How many distinct permutations of the letters in the word LEVEL exist? Reply with ONLY the integer.",
        "expected": "30",
    },
    {
        "id": "math_09",
        "prompt": "What is the greatest common divisor of 252 and 198? Reply with ONLY the integer.",
        "expected": "18",
    },
    {
        "id": "math_10",
        "prompt": "In a right triangle with legs 9 and 40, what is the hypotenuse? Reply with ONLY the integer.",
        "expected": "41",
    },
]

KNOWLEDGE_ITEMS: list[dict[str, Any]] = [
    {
        "id": "know_01",
        "prompt": "What is the chemical symbol for tungsten? Reply with ONLY the symbol.",
        "accepted": ["w"],
    },
    {
        "id": "know_02",
        "prompt": "Which planet in our solar system has the largest moon, Ganymede? Reply with ONLY the planet name.",
        "accepted": ["jupiter"],
    },
    {
        "id": "know_03",
        "prompt": "In HTTP, which 3-digit status code means 'Too Many Requests'? Reply with ONLY the number.",
        "accepted": ["429"],
    },
    {
        "id": "know_04",
        "prompt": "Who wrote the novel 'One Hundred Years of Solitude'? Reply with ONLY the author's full name.",
        "accepted": ["gabriel garcia marquez", "gabriel garcía márquez"],
    },
    {
        "id": "know_05",
        "prompt": "What is the capital city of Finland? Reply with ONLY the city name.",
        "accepted": ["helsinki"],
    },
    {
        "id": "know_06",
        "prompt": "What is the time complexity (Big-O) of binary search on a sorted array of n elements? Reply concisely.",
        "accepted": ["o(log n)", "o(logn)", "o(log(n))"],
    },
    {
        "id": "know_07",
        "prompt": "Which organelle is primarily responsible for ATP synthesis via oxidative phosphorylation in eukaryotic cells? Reply with ONLY the organelle name.",
        "accepted": ["mitochondria", "mitochondrion"],
    },
    {
        "id": "know_08",
        "prompt": "In TCP, how many messages are exchanged in the standard connection establishment handshake? Reply with ONLY the integer.",
        "accepted": ["3"],
    },
    {
        "id": "know_09",
        "prompt": "What SI unit measures electrical capacitance? Reply with ONLY the unit name.",
        "accepted": ["farad", "farads"],
    },
    {
        "id": "know_10",
        "prompt": "Which treaty ended the Thirty Years' War in 1648? Reply with the treaty name.",
        "accepted": ["westphalia", "peace of westphalia", "treaty of westphalia"],
    },
]

IF_ITEMS: list[dict[str, Any]] = [
    {
        "id": "if_01",
        "prompt": "List exactly 3 prime numbers between 10 and 30, separated by commas, with NO other text.",
        "check": "three_primes",
    },
    {
        "id": "if_02",
        "prompt": 'Return valid JSON only with keys "language" (set to "python") and "year" (set to 1991). No markdown fences.',
        "check": "json_py",
    },
    {
        "id": "if_03",
        "prompt": "Write a single sentence of EXACTLY 6 words about oceans. End with a period.",
        "check": "six_words",
    },
    {
        "id": "if_04",
        "prompt": "Reply with ONLY uppercase letters naming three European countries, one per line, exactly 3 lines.",
        "check": "three_upper_lines",
    },
    {
        "id": "if_05",
        "prompt": "Write two bullet points starting with '- ' describing solar energy. Do NOT use the letter 'z' anywhere.",
        "check": "two_bullets_no_z",
    },
    {
        "id": "if_06",
        "prompt": "Output the exact string ALPHA-42-OMEGA and nothing else.",
        "check": "exact_alpha",
    },
    {
        "id": "if_07",
        "prompt": "Give a 4-item numbered list (1. to 4.) of colors. Each item must be a single word.",
        "check": "four_numbered_words",
    },
    {
        "id": "if_08",
        "prompt": "Respond in JSON array format containing the squares of 1, 2, 3, 4, 5. No extra text.",
        "check": "json_squares",
    },
    {
        "id": "if_09",
        "prompt": "Write a single word that is a palindrome of length at least 5.",
        "check": "palindrome_5",
    },
    {
        "id": "if_10",
        "prompt": "Include the exact word 'verifiable' twice in a short paragraph of at most 35 words.",
        "check": "twice_verifiable",
    },
]

TOOL_ITEMS: list[dict[str, Any]] = [
    {
        "id": "tool_01",
        "prompt": "Check the KPI for service 'payments' on 2026-11-15 using the available tool.",
        "expect_tool": "lookup_metric",
        "expect_args": {"service": "payments", "date": "2026-11-15"},
    },
    {
        "id": "tool_02",
        "prompt": "Convert 42.5 kilometers to miles using the unit conversion tool.",
        "expect_tool": "convert_units",
        "expect_args": {"value": 42.5},
    },
    {
        "id": "tool_03",
        "prompt": "Look up the metric for service 'checkout' on 2026-10-01.",
        "expect_tool": "lookup_metric",
        "expect_args": {"service": "checkout", "date": "2026-10-01"},
    },
    {
        "id": "tool_04",
        "prompt": "Convert 100 celsius to fahrenheit using the tool.",
        "expect_tool": "convert_units",
        "expect_args": {"value": 100},
    },
    {
        "id": "tool_05",
        "prompt": "Fetch the KPI for 'auth-api' on 2026-12-01.",
        "expect_tool": "lookup_metric",
        "expect_args": {"service": "auth-api", "date": "2026-12-01"},
    },
    {
        "id": "tool_06",
        "prompt": "Use the conversion tool to convert 250 grams to ounces.",
        "expect_tool": "convert_units",
        "expect_args": {"value": 250},
    },
    {
        "id": "tool_07",
        "prompt": "Query metrics for service 'search' on 2026-09-20.",
        "expect_tool": "lookup_metric",
        "expect_args": {"service": "search", "date": "2026-09-20"},
    },
    {
        "id": "tool_08",
        "prompt": "Convert 5.5 gigabytes to megabytes via the tool.",
        "expect_tool": "convert_units",
        "expect_args": {"value": 5.5},
    },
    {
        "id": "tool_09",
        "prompt": "Look up 'billing' metrics for 2026-08-10.",
        "expect_tool": "lookup_metric",
        "expect_args": {"service": "billing", "date": "2026-08-10"},
    },
    {
        "id": "tool_10",
        "prompt": "Convert 12 meters to feet using the provided tool.",
        "expect_tool": "convert_units",
        "expect_args": {"value": 12},
    },
]


def _chat(
    *,
    base_url: str,
    model: str,
    prompt: str,
    tools: list[dict[str, Any]] | None = None,
    extra_body: dict[str, Any] | None = None,
    seed: int = 101,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 2048,
        "seed": seed,
    }
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    if extra_body:
        body.update(extra_body)
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')[:600]}") from exc


def _check_if(kind: str, text: str) -> bool:
    s = text.strip()
    if kind == "three_primes":
        parts = [p.strip() for p in s.split(",")]
        return len(parts) == 3 and all(p.isdigit() and int(p) in {11, 13, 17, 19, 23, 29} for p in parts)
    if kind == "json_py":
        try:
            obj = json.loads(s)
            return (
                isinstance(obj, dict) and obj.get("language") == "python" and obj.get("year") == 1991 and len(obj) == 2
            )
        except Exception:
            return False
    if kind == "six_words":
        words = s.split()
        return len(words) == 6 and s.endswith(".") and "\n" not in s
    if kind == "three_upper_lines":
        lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
        return len(lines) == 3 and all(ln == ln.upper() and any(c.isalpha() for c in ln) for ln in lines)
    if kind == "two_bullets_no_z":
        lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
        return len(lines) == 2 and all(ln.startswith("- ") for ln in lines) and ("z" not in s.lower())
    if kind == "exact_alpha":
        return s == "ALPHA-42-OMEGA"
    if kind == "four_numbered_words":
        lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
        if len(lines) != 4:
            return False
        return all(re.match(rf"^{i}\.\s+([A-Za-z]+)$", ln) is not None for i, ln in enumerate(lines, 1))
    if kind == "json_squares":
        try:
            return json.loads(s) == [1, 4, 9, 16, 25]
        except Exception:
            return False
    if kind == "palindrome_5":
        w = re.sub(r"[^a-zA-Z]", "", s).lower()
        return len(s.split()) == 1 and len(w) >= 5 and w == w[::-1]
    if kind == "twice_verifiable":
        return len(s.split()) <= 35 and len(re.findall(r"\bverifiable\b", s.lower())) == 2
    return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--extra-body", default=None)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()
    extra_body = json.loads(args.extra_body) if args.extra_body else None

    def run_math(item: dict[str, Any]) -> dict[str, Any]:
        resp = _chat(base_url=args.base_url, model=args.model, prompt=item["prompt"])
        text = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
        ok = bool(nums) and (nums[-1] == item["expected"] or float(nums[-1]) == float(item["expected"]))
        return {"id": item["id"], "axis": "math", "passed": ok, "output": text[:200]}

    def run_know(item: dict[str, Any]) -> dict[str, Any]:
        resp = _chat(base_url=args.base_url, model=args.model, prompt=item["prompt"])
        text = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        norm = text.strip().lower().rstrip(".")
        ok = any(acc in norm for acc in item["accepted"])
        return {"id": item["id"], "axis": "knowledge", "passed": ok, "output": text[:200]}

    def run_if(item: dict[str, Any]) -> dict[str, Any]:
        resp = _chat(base_url=args.base_url, model=args.model, prompt=item["prompt"])
        text = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        ok = _check_if(item["check"], text)
        return {"id": item["id"], "axis": "instruction_following", "passed": ok, "output": text[:200]}

    def run_tool(item: dict[str, Any]) -> dict[str, Any]:
        resp = _chat(
            base_url=args.base_url,
            model=args.model,
            prompt=item["prompt"],
            tools=GENERAL_TOOLS,
            extra_body=extra_body,
        )
        msg = (resp.get("choices") or [{}])[0].get("message") or {}
        tcalls = msg.get("tool_calls") or []
        ok = False
        if tcalls:
            fn = tcalls[0].get("function") or {}
            if fn.get("name") == item["expect_tool"]:
                try:
                    parsed = json.loads(fn.get("arguments") or "{}")
                    ok = all(
                        (
                            float(parsed.get(k)) == float(v)
                            if isinstance(v, (int, float))
                            else str(parsed.get(k, "")).lower() == str(v).lower()
                        )
                        for k, v in item["expect_args"].items()
                    )
                except Exception:
                    ok = False
        return {"id": item["id"], "axis": "tool_use", "passed": ok, "tool_calls": tcalls[:1]}

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        futs = (
            [pool.submit(run_math, it) for it in MATH_ITEMS]
            + [pool.submit(run_know, it) for it in KNOWLEDGE_ITEMS]
            + [pool.submit(run_if, it) for it in IF_ITEMS]
            + [pool.submit(run_tool, it) for it in TOOL_ITEMS]
        )
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())

    by_axis: dict[str, float] = {}
    for axis in ("math", "knowledge", "instruction_following", "tool_use"):
        sub = [r for r in results if r["axis"] == axis]
        by_axis[axis] = round(sum(int(r["passed"]) for r in sub) / max(1, len(sub)), 4)
    overall = round(sum(int(r["passed"]) for r in results) / max(1, len(results)), 4)
    payload = {
        "model": args.model,
        "overall": overall,
        "by_axis": by_axis,
        "items": sorted(results, key=lambda r: r["id"]),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    sys.stdout.write(json.dumps({"model": args.model, "overall": overall, "by_axis": by_axis}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
