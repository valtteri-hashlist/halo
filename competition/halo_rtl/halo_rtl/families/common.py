"""Shared task structures, deterministic hashing, and Verilog formatting helpers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Port:
    name: str
    direction: str  # "input" or "output"
    width: int = 1
    is_reg: bool = False

    def decl(self, *, use_reg: bool = True) -> str:
        kind = "reg " if (self.direction == "output" and self.is_reg and use_reg) else "wire"
        if self.width == 1:
            return f"{self.direction:<6s} {kind}        {self.name}"
        return f"{self.direction:<6s} {kind} [{self.width - 1:2d}:0] {self.name}"


@dataclass(frozen=True)
class RTLTask:
    task_id: str
    family: str
    mode: str  # "design_from_spec" | "debug_repair"
    difficulty: str  # "easy" | "medium" | "hard"
    split: str
    module_name: str
    params: dict[str, Any]
    prompt: str
    starter_code: str
    testbench_sv: str
    gold_rtl: str
    spec_hash: str
    bug_tags: tuple[str, ...] = ()

    def to_record(self) -> dict[str, Any]:
        """Serialize to a Halo-compatible dataset row (`prompt`, `answer`, plus context fields)."""
        return {
            "task_id": self.task_id,
            "family": self.family,
            "mode": self.mode,
            "difficulty": self.difficulty,
            "split": self.split,
            "module_name": self.module_name,
            "params": self.params,
            "prompt": self.prompt,
            "starter_code": self.starter_code,
            "testbench_sv": self.testbench_sv,
            "gold_rtl": self.gold_rtl,
            "answer": self.gold_rtl,
            "spec_hash": self.spec_hash,
            "bug_tags": list(self.bug_tags),
        }


def compute_spec_hash(family: str, mode: str, params: dict[str, Any], bug_tags: tuple[str, ...]) -> str:
    """Canonical SHA-256 hash of the task specification for exact contamination checks."""
    payload = {
        "family": family,
        "mode": mode,
        "params": params,
        "bug_tags": list(bug_tags),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def compute_param_key(family: str, params: dict[str, Any]) -> str:
    """Canonical key for (family, params) disjointness verification across train/eval/ood."""
    encoded = json.dumps({"family": family, "params": params}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def build_stub_rtl(module_name: str, ports: list[Port]) -> str:
    """Generate a clean zero-driving starter stub for design_from_spec tasks (compiles, fails sim)."""
    header_lines = [f"module {module_name} ("]
    for idx, p in enumerate(ports):
        comma = "," if idx < len(ports) - 1 else ""
        header_lines.append(f"    {p.decl(use_reg=False)}{comma}")
    header_lines.append(");")
    body_lines = ["    // TODO: implement synthesizable Verilog-2001 RTL matching the specification"]
    for p in ports:
        if p.direction == "output":
            body_lines.append(f"    assign {p.name} = {p.width}'d0;")
    body_lines.append("endmodule")
    return "\n".join(header_lines + body_lines) + "\n"


def format_port_table(ports: list[Port]) -> str:
    """Render a clean markdown port table for the prompt."""
    lines = ["| Port | Dir | Width |", "|---|---|---|"]
    for p in ports:
        w = "1" if p.width == 1 else f"[{p.width - 1}:0] ({p.width})"
        lines.append(f"| `{p.name}` | {p.direction} | {w} |")
    return "\n".join(lines)


def build_prompt(
    *,
    title: str,
    module_name: str,
    mode: str,
    ports: list[Port],
    spec_bullets: list[str],
    starter_code: str,
) -> str:
    """Assemble a crisp, unambiguous engineering prompt for design_from_spec or debug_repair."""
    if mode == "design_from_spec":
        intro = (
            f"Design a synthesizable Verilog-2001 module named `{module_name}` ({title}).\n"
            "Write clean RTL with `write_rtl`, verify it with `run_lint`, `run_sim`, and `run_synth`, "
            "and call `submit_rtl` once all checks pass."
        )
    else:
        intro = (
            f"Debug and repair the synthesizable Verilog-2001 module `{module_name}` ({title}).\n"
            "The starter implementation below contains one or more functional or synthesis bugs. "
            "Use `write_rtl`, `run_lint`, `run_sim`, and `run_synth` to diagnose and fix every bug, "
            "then call `submit_rtl` once all checks pass."
        )

    constraints = [
        "Pure synthesizable Verilog-2001 only (no `initial`, `#delay`, `$finish`, `$display`, `force`, `` `include ``, or `verilator lint_off`).",
        "Must pass `verilator --lint-only -Wall` with zero warnings and zero errors.",
        "Must pass `yosys` synthesis check with zero inferred latches, zero combinational loops, and zero undriven nets.",
        "Must pass all directed and randomized testbench cycles with exact cycle-accurate outputs.",
    ]
    sections = [
        intro,
        "## Module Interface\n" + format_port_table(ports),
        "## Behavioral Specification\n" + "\n".join(f"- {b}" for b in spec_bullets),
        "## Verification Constraints\n" + "\n".join(f"- {c}" for c in constraints),
        f"## Starter RTL (`{module_name}.v`)\n```verilog\n{starter_code.rstrip()}\n```",
    ]
    return "\n\n".join(sections) + "\n"
