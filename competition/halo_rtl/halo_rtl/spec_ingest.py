"""Firecrawl-grounded open hardware specification ingestion helper.

Fetches public hardware standard / textbook specification pages via the Firecrawl
v1 Scrape API (or loads cached local markdown) and converts extracted protocol
constraints into grounded Halo RTL task specifications with provenance hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .families import ALL_FAMILIES
from .families.common import RTLTask

FIRECRAWL_SCRAPE_URL = "https://api.firecrawl.dev/v1/scrape"

# Keyword detectors mapping open-spec markdown text to one of the 6 verifiable RTL families.
_FAMILY_SIGNALS: dict[str, tuple[str, ...]] = {
    "protocol_fsm": ("spi", "cpol", "cpha", "mosi", "miso", "uart", "baud", "parity", "start bit", "stop bit"),
    "crc_engine": ("crc", "polynomial", "0x04c11db7", "0x1021", "0x8005", "lfsr", "reflect", "xorout"),
    "skid_pipe": (
        "axi-stream",
        "axi4-stream",
        "tvalid",
        "tready",
        "tkeep",
        "tlast",
        "skid buffer",
        "upsizer",
        "downsizer",
    ),
    "sync_fifo": ("fifo", "first-word fall-through", "fwft", "almost_full", "almost_empty", "overflow", "underflow"),
    "rr_arbiter": ("round-robin", "arbiter", "one-hot", "grant", "priority pointer", "starvation"),
    "dsp_pipe": ("multiply-accumulate", "mac", "fir filter", "symmetric fir", "saturating", "barrel shifter"),
}


@dataclass(frozen=True)
class GroundedSpec:
    source_url: str
    title: str
    family: str
    extracted_params: dict[str, Any]
    spec_excerpt: str
    content_hash: str


def scrape_spec_with_firecrawl(
    url: str,
    *,
    api_key: str | None = None,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Fetch clean markdown for an open hardware specification page via Firecrawl v1 API."""
    key = api_key or os.environ.get("FIRECRAWL_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "FIRECRAWL_API_KEY is not set. Export FIRECRAWL_API_KEY or pass --local-markdown for offline ingestion."
        )
    payload = json.dumps({"url": url, "formats": ["markdown"], "onlyMainContent": True}).encode("utf-8")
    req = urllib.request.Request(
        FIRECRAWL_SCRAPE_URL,
        data=payload,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "User-Agent": "halo-rtl-spec-ingest/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    if not body.get("success", False):
        raise RuntimeError(f"Firecrawl scrape failed for {url}: {body}")
    data = body.get("data") or {}
    markdown = data.get("markdown") or ""
    if not markdown.strip():
        raise RuntimeError(f"Firecrawl returned empty markdown for {url}")
    metadata = data.get("metadata") or {}
    return {
        "url": url,
        "title": metadata.get("title") or url,
        "markdown": markdown,
    }


def classify_family(markdown: str) -> str:
    """Classify scraped hardware documentation into the closest verifiable RTL family."""
    lower = markdown.lower()
    scores: dict[str, int] = {}
    for fam, terms in _FAMILY_SIGNALS.items():
        scores[fam] = sum(lower.count(term) for term in terms)
    best = max(scores, key=lambda k: scores[k])
    if scores[best] == 0:
        raise ValueError("Could not match scraped markdown to any supported RTL family")
    return best


def extract_params_from_markdown(family: str, markdown: str, rng: random.Random) -> dict[str, Any]:
    """Extract concrete hardware parameters mentioned in the open spec, falling back to valid defaults."""
    lower = markdown.lower()
    if family == "protocol_fsm":
        if "uart" in lower or "baud" in lower:
            parity = "even" if "even parity" in lower else ("odd" if "odd parity" in lower else "none")
            stop_bits = 2 if ("2 stop" in lower or "two stop" in lower) else 1
            data_w = 7 if re.search(r"\b7[- ]bit\b", lower) else 8
            return {"protocol": "uart_txrx", "data_w": data_w, "baud_div": 8, "parity": parity, "stop_bits": stop_bits}
        m_cpol = re.search(r"cpol\s*[=:]\s*([01])", lower)
        m_cpha = re.search(r"cpha\s*[=:]\s*([01])", lower)
        cpol = int(m_cpol.group(1)) if m_cpol else 0
        cpha = int(m_cpha.group(1)) if m_cpha else 0
        lsb = "lsb first" in lower or "lsb-first" in lower
        data_w = 16 if re.search(r"\b16[- ]bit\b", lower) else 8
        return {"protocol": "spi_master", "data_w": data_w, "cpol": cpol, "cpha": cpha, "clk_div": 4, "lsb_first": lsb}

    if family == "crc_engine":
        if "0x04c11db7" in lower or "crc-32" in lower or "crc32" in lower:
            return {
                "crc_w": 32,
                "data_w": 8,
                "poly_name": "CRC32_IEEE",
                "poly": 0x04C11DB7,
                "init_val": 0xFFFFFFFF,
                "xor_out": 0xFFFFFFFF,
                "reflect_in": True,
                "reflect_out": True,
                "check_mode": True,
            }
        if "0x1021" in lower or "ccitt" in lower:
            return {
                "crc_w": 16,
                "data_w": 8,
                "poly_name": "CRC16_CCITT",
                "poly": 0x1021,
                "init_val": 0xFFFF,
                "xor_out": 0,
                "reflect_in": False,
                "reflect_out": False,
                "check_mode": True,
            }
        return {
            "crc_w": 8,
            "data_w": 8,
            "poly_name": "CRC8_SMBUS",
            "poly": 0x07,
            "init_val": 0,
            "xor_out": 0,
            "reflect_in": False,
            "reflect_out": False,
            "check_mode": True,
        }

    if family == "skid_pipe":
        if "upsiz" in lower:
            return {
                "variant": "upsizer",
                "in_w": 16,
                "ratio": 2,
                "has_keep": True,
                "has_last": True,
                "big_endian": False,
            }
        if "downsiz" in lower:
            return {
                "variant": "downsizer",
                "in_w": 16,
                "ratio": 2,
                "has_keep": True,
                "has_last": True,
                "big_endian": False,
            }
        return {"variant": "skid", "in_w": 32, "ratio": 1, "has_keep": True, "has_last": True, "big_endian": False}

    if family == "sync_fifo":
        fwft = "fwft" in lower or "fall-through" in lower or "fall through" in lower
        return {"data_w": 16, "depth": 16, "fwft": fwft, "af_thresh": 12, "ae_thresh": 4}

    if family == "rr_arbiter":
        lock = "lock" in lower or "burst" in lower
        return {"n_req": 8, "registered_grant": True, "lock_mode": lock, "mask_en": True}

    return ALL_FAMILIES[family].sample_ood_params(rng)


def ingest_markdown_to_task(
    *,
    source_url: str,
    title: str,
    markdown: str,
    seed: int = 2026,
    mode: str = "design_from_spec",
    difficulty: str = "hard",
) -> tuple[GroundedSpec, RTLTask]:
    """Convert scraped open-spec markdown into a grounded, EDA-verifiable RTLTask."""
    rng = random.Random(seed)
    family = classify_family(markdown)
    params = extract_params_from_markdown(family, markdown, rng)
    excerpt_lines = [ln.strip() for ln in markdown.splitlines() if ln.strip()][:12]
    excerpt = "\n".join(excerpt_lines)[:1200]
    content_hash = hashlib.sha256(markdown.encode("utf-8")).hexdigest()[:16]

    mod = ALL_FAMILIES[family]
    base_task = mod.build_task(
        task_id=f"grounded_{family}_{content_hash[:8]}",
        split="firecrawl_grounded",
        params=params,
        mode=mode,
        difficulty=difficulty,
        rng=rng,
    )
    grounded_prompt = (
        f"Reference specification source: {title} ({source_url}, sha256={content_hash})\n\n"
        f"> Grounded spec excerpt:\n"
        + "\n".join(f"> {ln}" for ln in excerpt.splitlines()[:6])
        + "\n\n"
        + base_task.prompt
    )
    grounded_task = RTLTask(
        task_id=base_task.task_id,
        family=base_task.family,
        mode=base_task.mode,
        difficulty=base_task.difficulty,
        split=base_task.split,
        module_name=base_task.module_name,
        params=base_task.params,
        prompt=grounded_prompt,
        starter_code=base_task.starter_code,
        testbench_sv=base_task.testbench_sv,
        gold_rtl=base_task.gold_rtl,
        spec_hash=base_task.spec_hash,
        bug_tags=base_task.bug_tags,
    )
    spec = GroundedSpec(
        source_url=source_url,
        title=title,
        family=family,
        extracted_params=params,
        spec_excerpt=excerpt,
        content_hash=content_hash,
    )
    return spec, grounded_task


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Firecrawl-grounded open RTL spec ingestion")
    parser.add_argument("--url", required=True, help="Open hardware spec URL")
    parser.add_argument(
        "--local-markdown", type=Path, default=None, help="Optional cached local markdown file (offline mode)"
    )
    parser.add_argument("--title", default=None, help="Optional spec title override")
    parser.add_argument("--mode", choices=["design_from_spec", "debug_repair"], default="design_from_spec")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, required=True, help="Output JSONL path")
    args = parser.parse_args(argv)

    if args.local_markdown is not None:
        md = args.local_markdown.read_text(encoding="utf-8")
        title = args.title or args.local_markdown.stem
    else:
        scraped = scrape_spec_with_firecrawl(args.url)
        md = scraped["markdown"]
        title = args.title or scraped["title"]

    spec, task = ingest_markdown_to_task(
        source_url=args.url,
        title=title,
        markdown=md,
        seed=args.seed,
        mode=args.mode,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    record = task.to_record()
    record["firecrawl_provenance"] = asdict(spec)
    with args.out.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    sys.stdout.write(f"Ingested grounded task {task.task_id} (family={task.family}) -> {args.out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
