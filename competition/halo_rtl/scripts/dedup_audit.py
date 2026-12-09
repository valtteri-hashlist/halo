# SPDX-License-Identifier: Apache-2.0
"""Exact and near-duplicate contamination auditor for Halo-RTL datasets.

Checks candidate training datasets against held-out eval/OOD splits for:
1. Held-out OOD family leakage (`dsp_pipe` must never appear in training data)
2. Exact `spec_hash`, `module_name`, `(family, params)`, prompt hash, and gold RTL hash matches
3. Near-duplicate behavioral specification 5-gram Jaccard similarity
4. Near-duplicate normalized Verilog token 6-gram Jaccard similarity
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

HELD_OUT_FAMILIES = frozenset({"dsp_pipe"})
_COMMENT_BLOCK_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_COMMENT_LINE_RE = re.compile(r"//[^\n]*")
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+'[bdhoBDHO][0-9a-fA-F_xXzZ]+|\d+|<=|>=|==|!=|&&|\|\||[^\s]")
_WORD_RE = re.compile(r"[a-z0-9_]+")


def _canon_param_key(family: str, params: dict[str, Any]) -> str:
    encoded = json.dumps({"family": family, "params": params}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _normalize_rtl_tokens(code: str) -> list[str]:
    no_comments = _COMMENT_LINE_RE.sub("", _COMMENT_BLOCK_RE.sub("", code))
    return _TOKEN_RE.findall(no_comments)


def _extract_spec_text(prompt: str) -> str:
    # Strip the generic verification boilerplate so similarity reflects actual spec content.
    marker = "## Verification Constraints"
    core = prompt.split(marker, 1)[0]
    return " ".join(_WORD_RE.findall(core.lower()))


def _ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _jaccard(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def audit_contamination(
    candidate_rows: list[dict[str, Any]],
    heldout_rows: list[dict[str, Any]],
    *,
    prompt_jaccard_threshold: float = 0.75,
    rtl_jaccard_threshold: float = 0.85,
) -> dict[str, Any]:
    held_spec_hashes = {r["spec_hash"]: r["task_id"] for r in heldout_rows if r.get("spec_hash")}
    held_modules = {r["module_name"].lower(): r["task_id"] for r in heldout_rows if r.get("module_name")}
    held_pkeys = {
        _canon_param_key(r["family"], r.get("params") or {}): r["task_id"] for r in heldout_rows if r.get("params")
    }
    held_prompt_hashes = {
        hashlib.sha256(_extract_spec_text(r["prompt"]).encode("utf-8")).hexdigest()[:16]: r["task_id"]
        for r in heldout_rows
    }
    held_rtl_hashes = {
        hashlib.sha256(" ".join(_normalize_rtl_tokens(r["gold_rtl"])).encode("utf-8")).hexdigest()[:16]: r["task_id"]
        for r in heldout_rows
    }

    held_indexed = [
        {
            "task_id": r["task_id"],
            "family": r["family"],
            "prompt_ngrams": _ngrams(_extract_spec_text(r["prompt"]).split(), 5),
            "rtl_ngrams": _ngrams(_normalize_rtl_tokens(r["gold_rtl"]), 6),
        }
        for r in heldout_rows
    ]

    exact_violations: list[dict[str, Any]] = []
    near_duplicates: list[dict[str, Any]] = []
    internal_dups: list[dict[str, Any]] = []

    seen_cand_spec_hashes: dict[str, str] = {}
    seen_cand_modules: dict[str, str] = {}
    max_prompt_sim = 0.0
    max_rtl_sim = 0.0

    for row in candidate_rows:
        tid = row["task_id"]
        fam = row.get("family", "")
        mod = (row.get("module_name") or "").lower()
        sh = row.get("spec_hash", "")
        params = row.get("params") or {}

        if fam in HELD_OUT_FAMILIES:
            exact_violations.append({"task_id": tid, "reason": f"held_out_family:{fam}"})

        if sh in seen_cand_spec_hashes:
            internal_dups.append({"task_id": tid, "collides_with": seen_cand_spec_hashes[sh], "reason": "spec_hash"})
        elif sh:
            seen_cand_spec_hashes[sh] = tid

        if mod in seen_cand_modules:
            internal_dups.append({"task_id": tid, "collides_with": seen_cand_modules[mod], "reason": "module_name"})
        elif mod:
            seen_cand_modules[mod] = tid

        if sh and sh in held_spec_hashes:
            exact_violations.append({"task_id": tid, "heldout_id": held_spec_hashes[sh], "reason": "exact_spec_hash"})
        if mod and mod in held_modules:
            exact_violations.append({"task_id": tid, "heldout_id": held_modules[mod], "reason": "exact_module_name"})
        if params:
            pk = _canon_param_key(fam, params)
            if pk in held_pkeys:
                exact_violations.append(
                    {"task_id": tid, "heldout_id": held_pkeys[pk], "reason": "exact_family_params"}
                )

        spec_txt = _extract_spec_text(row["prompt"])
        ph = hashlib.sha256(spec_txt.encode("utf-8")).hexdigest()[:16]
        if ph in held_prompt_hashes:
            exact_violations.append(
                {"task_id": tid, "heldout_id": held_prompt_hashes[ph], "reason": "exact_prompt_hash"}
            )

        rtl_toks = _normalize_rtl_tokens(row["gold_rtl"])
        rh = hashlib.sha256(" ".join(rtl_toks).encode("utf-8")).hexdigest()[:16]
        if rh in held_rtl_hashes:
            exact_violations.append({"task_id": tid, "heldout_id": held_rtl_hashes[rh], "reason": "exact_rtl_hash"})

        cand_p_ng = _ngrams(spec_txt.split(), 5)
        cand_r_ng = _ngrams(rtl_toks, 6)
        for h in held_indexed:
            psim = _jaccard(cand_p_ng, h["prompt_ngrams"])
            rsim = _jaccard(cand_r_ng, h["rtl_ngrams"])
            if psim > max_prompt_sim:
                max_prompt_sim = psim
            if rsim > max_rtl_sim:
                max_rtl_sim = rsim
            if psim >= prompt_jaccard_threshold or rsim >= rtl_jaccard_threshold:
                near_duplicates.append(
                    {
                        "task_id": tid,
                        "heldout_id": h["task_id"],
                        "heldout_family": h["family"],
                        "prompt_5gram_jaccard": round(psim, 4),
                        "rtl_6gram_jaccard": round(rsim, 4),
                    }
                )

    clean = not exact_violations and not near_duplicates and not internal_dups
    return {
        "clean": clean,
        "candidate_count": len(candidate_rows),
        "heldout_count": len(heldout_rows),
        "exact_violation_count": len(exact_violations),
        "near_duplicate_count": len(near_duplicates),
        "internal_duplicate_count": len(internal_dups),
        "max_prompt_5gram_jaccard": round(max_prompt_sim, 4),
        "max_rtl_6gram_jaccard": round(max_rtl_sim, 4),
        "thresholds": {
            "prompt_5gram_jaccard": prompt_jaccard_threshold,
            "rtl_6gram_jaccard": rtl_jaccard_threshold,
        },
        "exact_violations": exact_violations[:25],
        "near_duplicates": near_duplicates[:25],
        "internal_duplicates": internal_dups[:25],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit candidate RTL JSONL against held-out eval/OOD splits")
    parser.add_argument("--candidate", type=Path, required=True, help="Candidate training JSONL")
    parser.add_argument("--heldout", type=Path, nargs="+", required=True, help="Held-out eval / OOD JSONL files")
    parser.add_argument("--prompt-threshold", type=float, default=0.75)
    parser.add_argument("--rtl-threshold", type=float, default=0.85)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)

    cand_rows = load_jsonl(args.candidate)
    held_rows: list[dict[str, Any]] = []
    for p in args.heldout:
        held_rows.extend(load_jsonl(p))

    report = audit_contamination(
        cand_rows,
        held_rows,
        prompt_jaccard_threshold=args.prompt_threshold,
        rtl_jaccard_threshold=args.rtl_threshold,
    )
    text = json.dumps(report, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
    sys.stdout.write(text + "\n")
    return 0 if report["clean"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
